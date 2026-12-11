// models/indic/cuda/audio_in.h: mm_asr_params audio -> mono float32 PCM at 16 kHz for the vck-cuda backend (lane
// indic-cuda). No Python and no external decoder on the request path.
//   MM_AUDIO_IN_PCM_F32  mono float32 at sample_rate (what multimodal-server sends after its own decode)
//   MM_AUDIO_IN_PCM_S16  mono s16le at sample_rate
//   MM_AUDIO_IN_ENCODED  RIFF/WAVE only: integer PCM 8/16/24/32-bit, IEEE float 32/64, WAVE_FORMAT_EXTENSIBLE, any
//                        channel count (mean downmix); other containers -> unsupported_audio_format
// Integer PCM is divided by 2^(bits-1) (PCM16 -> x / 32768: what the vendor pipeline feeds the model). Rates other
// than 16 kHz are resampled with a Kaiser-windowed sinc (a labelled input transform: not part of any exactness gate).
// Every length and offset is bounds-checked.
#pragma once

#include <cmath>
#include <cstdint>
#include <cstring>
#include <string>
#include <vector>

#include "vc/status.h"
#include "multimodal.h"

namespace vc::indic::cuda {

constexpr int kModelRate = 16000;

inline uint16_t rd16(const uint8_t* p) { return uint16_t(p[0] | (p[1] << 8)); }
inline uint32_t rd32(const uint8_t* p) {
  return uint32_t(p[0]) | (uint32_t(p[1]) << 8) | (uint32_t(p[2]) << 16) | (uint32_t(p[3]) << 24);
}

inline Status decode_wav(const uint8_t* p, size_t n, std::vector<float>* out, int* rate_out) {
  if (n < 12 || std::memcmp(p, "RIFF", 4) != 0 || std::memcmp(p + 8, "WAVE", 4) != 0)
    return Status::Error(MM_ERR_UNSUPPORTED_AUDIO_FORMAT, "only WAV (RIFF/WAVE) is decoded in process", "file");
  size_t off = 12;
  int fmt = -1, ch = 0, rate = 0, bits = 0, align = 0;
  const uint8_t* data = nullptr;
  size_t dlen = 0;
  while (off + 8 <= n) {
    const uint32_t clen = rd32(p + off + 4);
    const uint8_t* body = p + off + 8;
    const size_t avail = n - (off + 8);
    const size_t len = clen > avail ? avail : clen;
    if (std::memcmp(p + off, "fmt ", 4) == 0) {
      if (len < 16) return Status::Error(MM_ERR_INVALID_AUDIO, "WAV fmt chunk too short", "file");
      fmt = rd16(body);
      ch = rd16(body + 2);
      rate = int(rd32(body + 4));
      align = rd16(body + 12);
      bits = rd16(body + 14);
      if (fmt == 0xFFFE && len >= 26) fmt = rd16(body + 24);  // WAVE_FORMAT_EXTENSIBLE: sub-format GUID head
    } else if (std::memcmp(p + off, "data", 4) == 0) {
      data = body;
      dlen = len;
      break;
    }
    off += 8 + len + (len & 1);
  }
  if (fmt < 0 || !data) return Status::Error(MM_ERR_INVALID_AUDIO, "WAV without fmt/data chunks", "file");
  if (ch < 1 || ch > 32 || rate < 1000 || rate > 384000)
    return Status::Error(MM_ERR_INVALID_AUDIO, "WAV channels/rate out of range", "file");
  const bool is_int = fmt == 1 && (bits == 8 || bits == 16 || bits == 24 || bits == 32);
  const bool is_flt = fmt == 3 && (bits == 32 || bits == 64);
  if (!is_int && !is_flt) return Status::Error(MM_ERR_UNSUPPORTED_AUDIO_FORMAT, "WAV sample format not supported", "file");
  const int bps = bits / 8;
  if (align != bps * ch) return Status::Error(MM_ERR_INVALID_AUDIO, "WAV block align mismatch", "file");
  const size_t frames = dlen / size_t(align);
  out->assign(frames, 0.f);
  for (size_t f = 0; f < frames; ++f) {
    double acc = 0.0;
    for (int c = 0; c < ch; ++c) {
      const uint8_t* s = data + f * size_t(align) + size_t(c) * size_t(bps);
      double v;
      if (is_flt) {
        if (bits == 32) { float x; std::memcpy(&x, s, 4); v = x; }
        else { double x; std::memcpy(&x, s, 8); v = x; }
      } else if (bits == 8) {
        v = (double(s[0]) - 128.0) / 128.0;
      } else if (bits == 16) {
        v = double(int16_t(rd16(s))) / 32768.0;
      } else if (bits == 24) {
        int32_t x = int32_t(uint32_t(s[0]) << 8 | uint32_t(s[1]) << 16 | uint32_t(s[2]) << 24) >> 8;
        v = double(x) / 8388608.0;
      } else {
        v = double(int32_t(rd32(s))) / 2147483648.0;
      }
      acc += v;
    }
    (*out)[f] = float(ch == 1 ? acc : acc / ch);
  }
  *rate_out = rate;
  return Status::Ok();
}

// Kaiser-windowed sinc resampler (beta 8.6, 32 zero crossings), cutoff at the lower Nyquist.
inline std::vector<float> resample(const std::vector<float>& x, int from, int to) {
  if (from == to || x.empty()) return x;
  auto bessel_i0 = [](double v) {
    double s = 1.0, t = 1.0;
    for (int k = 1; k < 50; ++k) {
      t *= (v / (2.0 * k)) * (v / (2.0 * k));
      s += t;
      if (t < 1e-12 * s) break;
    }
    return s;
  };
  const double kPi = 3.14159265358979323846, beta = 8.6, ratio = double(to) / from;
  const double cut = std::min(1.0, ratio) * 0.97;
  const int zc = 32;
  const double half = zc / cut;
  const size_t n_out = size_t(std::floor(double(x.size()) * ratio));
  std::vector<float> y(n_out);
  const double i0b = bessel_i0(beta);
  for (size_t i = 0; i < n_out; ++i) {
    const double t = double(i) / ratio;
    const long lo = long(std::ceil(t - half)), hi = long(std::floor(t + half));
    double acc = 0.0;
    for (long k = lo; k <= hi; ++k) {
      if (k < 0 || k >= long(x.size())) continue;
      const double d = double(k) - t, u = d / half;
      if (u <= -1.0 || u >= 1.0) continue;
      const double w = bessel_i0(beta * std::sqrt(1.0 - u * u)) / i0b;
      const double a = d * cut;
      const double s = std::fabs(a) < 1e-12 ? 1.0 : std::sin(kPi * a) / (kPi * a);
      acc += x[size_t(k)] * cut * s * w;
    }
    y[i] = float(acc);
  }
  return y;
}

// params -> 16 kHz mono float PCM. *resampled = the input rate was not 16 kHz.
inline Status pcm_from_params(const mm_asr_params& p, std::vector<float>* out, bool* resampled) {
  if (!p.audio || p.audio_len == 0) return Status::Error(MM_ERR_INVALID_AUDIO, "empty audio", "file");
  if (p.audio_len > (size_t(1) << 31)) return Status::Error(MM_ERR_AUDIO_TOO_LONG, "audio larger than 2 GiB", "file");
  int rate = p.sample_rate;
  const auto* b = static_cast<const uint8_t*>(p.audio);
  if (p.input == MM_AUDIO_IN_PCM_F32) {
    if (p.audio_len % 4) return Status::Error(MM_ERR_INVALID_AUDIO, "PCM f32 length not a multiple of 4", "file");
    out->resize(p.audio_len / 4);
    std::memcpy(out->data(), b, p.audio_len);
  } else if (p.input == MM_AUDIO_IN_PCM_S16) {
    if (p.audio_len % 2) return Status::Error(MM_ERR_INVALID_AUDIO, "PCM s16 length not a multiple of 2", "file");
    out->resize(p.audio_len / 2);
    for (size_t i = 0; i < out->size(); ++i) (*out)[i] = float(int16_t(rd16(b + 2 * i))) / 32768.f;
  } else if (p.input == MM_AUDIO_IN_ENCODED) {
    if (p.audio_format && *p.audio_format && std::strcmp(p.audio_format, "wav") != 0)
      return Status::Error(MM_ERR_UNSUPPORTED_AUDIO_FORMAT, "only wav is decoded in process", "file");
    Status s = decode_wav(b, p.audio_len, out, &rate);
    if (!s.ok()) return s;
  } else {
    return Status::Error(MM_ERR_INVALID_REQUEST, "unknown audio input kind", "input");
  }
  if (rate <= 0) return Status::Error(MM_ERR_INVALID_AUDIO, "sample_rate is required for PCM input", "sample_rate");
  for (float v : *out)
    if (!std::isfinite(v)) return Status::Error(MM_ERR_INVALID_AUDIO, "non-finite samples", "file");
  *resampled = rate != kModelRate;
  if (*resampled) *out = resample(*out, rate, kModelRate);
  return Status::Ok();
}

// Vendor detokenisation (model_onnx.py): join the language's pieces, U+2581 -> ' ', str.strip().
inline std::string detok(const int* ids, int n, const std::vector<std::string>& vocab) {
  std::string s;
  for (int i = 0; i < n; ++i)
    if (ids[i] >= 0 && ids[i] < int(vocab.size()) && ids[i] != 256) s += vocab[size_t(ids[i])];
  std::string o;
  o.reserve(s.size());
  for (size_t i = 0; i < s.size();) {
    if (i + 2 < s.size() && uint8_t(s[i]) == 0xE2 && uint8_t(s[i + 1]) == 0x96 && uint8_t(s[i + 2]) == 0x81) {
      o.push_back(' ');
      i += 3;
    } else {
      o.push_back(s[i++]);
    }
  }
  const char* ws = " \t\n\r\f\v";
  const size_t a = o.find_first_not_of(ws);
  if (a == std::string::npos) return {};
  return o.substr(a, o.find_last_not_of(ws) - a + 1);
}

}  // namespace vc::indic::cuda

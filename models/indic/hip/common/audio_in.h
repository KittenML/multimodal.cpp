// IndicConformer plugin input: mm_asr_params audio -> mono float32 PCM at 16 kHz.
//
// Accepted inputs (no Python, no external decoder in the request path):
//   MM_AUDIO_IN_ENCODED  RIFF/WAVE: integer PCM 8/16/24/32-bit, IEEE float 32/64-bit, WAVE_FORMAT_EXTENSIBLE;
//                        any channel count (downmixed by the mean). Other containers -> MM_ERR_UNSUPPORTED_AUDIO_FORMAT
//                        (the server decodes them out of process; implementation owns in-process decoders).
//   MM_AUDIO_IN_PCM_S16  mono s16le at params.sample_rate
//   MM_AUDIO_IN_PCM_F32  mono float32 at params.sample_rate
// Scale: integer PCM is divided by 2^(bits-1) (PCM16 -> x / 32768, exactly what the vendor pipeline and the board
// worker feed the model). Rates other than 16 kHz are resampled with a Kaiser-windowed sinc (a P-tier input
// transform: the resampled-input WER check is its own gate, plan INDIC-25).
// Every length and offset is bounds-checked (fuzz target: models/indic/common/audio_in_fuzz.cc).
#pragma once

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <string>
#include <vector>

#include "vc/status.h"
#include "multimodal.h"

namespace vc::indic {

constexpr int kModelRate = 16000;

struct Pcm {
  std::vector<float> x;  // mono, model scale (PCM16 / 32768)
  int rate = kModelRate;
};

namespace detail {
constexpr double kPi = 3.14159265358979323846;
inline uint16_t rd16(const uint8_t* p) { return uint16_t(p[0] | (p[1] << 8)); }
inline uint32_t rd32(const uint8_t* p) { return uint32_t(p[0]) | (uint32_t(p[1]) << 8) | (uint32_t(p[2]) << 16) | (uint32_t(p[3]) << 24); }
}  // namespace detail

inline Status decode_wav(const uint8_t* p, size_t n, Pcm* out) {
  using detail::rd16;
  using detail::rd32;
  if (n < 12 || std::memcmp(p, "RIFF", 4) != 0 || std::memcmp(p + 8, "WAVE", 4) != 0)
    return Status::Error(MM_ERR_UNSUPPORTED_AUDIO_FORMAT, "only WAV (RIFF/WAVE) input is decoded in process", "file");
  size_t off = 12;
  int fmt = -1, channels = 0, rate = 0, bits = 0, align = 0;
  const uint8_t* data = nullptr;
  size_t data_len = 0;
  while (off + 8 <= n) {
    const uint32_t id_len = rd32(p + off + 4);
    const uint8_t* body = p + off + 8;
    const size_t avail = n - (off + 8);
    const size_t len = id_len > avail ? avail : id_len;  // a truncated last chunk (streamed WAV) is read as is
    if (std::memcmp(p + off, "fmt ", 4) == 0) {
      if (len < 16) return Status::Error(MM_ERR_INVALID_AUDIO, "WAV fmt chunk too short", "file");
      fmt = rd16(body);
      channels = rd16(body + 2);
      rate = int(rd32(body + 4));
      align = rd16(body + 12);
      bits = rd16(body + 14);
      if (fmt == 0xFFFE) {  // WAVE_FORMAT_EXTENSIBLE: the sub-format GUID starts with the format code
        if (len < 40) return Status::Error(MM_ERR_INVALID_AUDIO, "WAV extensible fmt chunk too short", "file");
        fmt = rd16(body + 24);
      }
    } else if (std::memcmp(p + off, "data", 4) == 0) {
      data = body;
      data_len = len;
      break;
    }
    const size_t step = 8 + size_t(id_len) + (id_len & 1);
    if (step > n - off) break;
    off += step;
  }
  if (fmt < 0 || !data) return Status::Error(MM_ERR_INVALID_AUDIO, "WAV without fmt or data chunk", "file");
  const bool is_int = fmt == 1, is_float = fmt == 3;
  if (!(is_int && (bits == 8 || bits == 16 || bits == 24 || bits == 32)) && !(is_float && (bits == 32 || bits == 64)))
    return Status::Error(MM_ERR_UNSUPPORTED_AUDIO_FORMAT, "WAV sample format not supported (PCM 8/16/24/32 or float 32/64)", "file");
  if (channels < 1 || channels > 64 || rate < 1000 || rate > 384000)
    return Status::Error(MM_ERR_INVALID_AUDIO, "WAV channel count or sample rate out of range", "file");
  const int bps = bits / 8;
  if (align != bps * channels) return Status::Error(MM_ERR_INVALID_AUDIO, "WAV block align mismatch", "file");
  const size_t frames = data_len / size_t(align);
  out->rate = rate;
  out->x.assign(frames, 0.f);
  for (size_t i = 0; i < frames; ++i) {
    const uint8_t* s = data + i * size_t(align);
    float acc = 0.f;
    for (int c = 0; c < channels; ++c, s += bps) {
      float v;
      if (is_float) {
        if (bits == 32) { float f; std::memcpy(&f, s, 4); v = f; } else { double d; std::memcpy(&d, s, 8); v = float(d); }
      } else if (bits == 16) {
        v = float(int16_t(rd16(s))) / 32768.f;
      } else if (bits == 8) {
        v = float(int(s[0]) - 128) / 128.f;
      } else if (bits == 24) {
        int32_t x = int32_t(uint32_t(s[0]) << 8 | uint32_t(s[1]) << 16 | uint32_t(s[2]) << 24) >> 8;
        v = float(x) / 8388608.f;
      } else {
        v = float(double(int32_t(rd32(s))) / 2147483648.0);
      }
      acc = channels == 1 ? v : acc + v;
    }
    out->x[i] = channels == 1 ? acc : acc / float(channels);
  }
  return Status::Ok();
}

// Kaiser-windowed sinc resampler (16 zero crossings per side at the cutoff, beta 8.6, cutoff 0.97 of the lower
// Nyquist). Deterministic, single pass; only used when the input is not at 16 kHz.
inline void resample(Pcm* pcm, int to_rate) {
  if (pcm->rate == to_rate || pcm->x.empty()) return;
  const double ratio = double(to_rate) / double(pcm->rate);
  const double fc = 0.5 * std::min(1.0, ratio) * 0.97;  // cycles per input sample
  const double half = 16.0 / (2.0 * fc);                // window half-width in input samples
  const double beta = 8.6;
  auto i0 = [](double x) {  // modified Bessel function of the first kind, order 0
    double s = 1.0, t = 1.0;
    for (int k = 1; k < 40; ++k) { t *= (x / (2.0 * k)) * (x / (2.0 * k)); s += t; if (t < 1e-12 * s) break; }
    return s;
  };
  const double i0b = i0(beta);
  const size_t nin = pcm->x.size();
  const size_t nout = size_t(std::floor(double(nin) * ratio));
  std::vector<float> y(nout);
  for (size_t j = 0; j < nout; ++j) {
    const double t = double(j) / ratio;
    const long lo = long(std::ceil(t - half)), hi = long(std::floor(t + half));
    double acc = 0.0;
    for (long k = std::max(0L, lo); k <= hi && k < long(nin); ++k) {
      const double d = t - double(k);
      const double r = d / half;
      if (r <= -1.0 || r >= 1.0) continue;
      const double w = i0(beta * std::sqrt(1.0 - r * r)) / i0b;
      const double a = 2.0 * fc * d;
      const double sinc = a == 0.0 ? 1.0 : std::sin(detail::kPi * a) / (detail::kPi * a);
      acc += double(pcm->x[size_t(k)]) * 2.0 * fc * sinc * w;
    }
    y[j] = float(acc);
  }
  pcm->x.swap(y);
  pcm->rate = to_rate;
}

// mm_asr_params -> mono PCM at 16 kHz. `resampled` reports whether a rate conversion happened.
inline Status pcm_from_params(const mm_asr_params& p, Pcm* out, bool* resampled) {
  *resampled = false;
  const auto* b = static_cast<const uint8_t*>(p.audio);
  if (!b || !p.audio_len) return Status::Error(MM_ERR_INVALID_AUDIO, "no audio", "file");
  if (p.input == MM_AUDIO_IN_ENCODED) {
    if (p.audio_format && *p.audio_format && std::string(p.audio_format) != "wav")
      return Status::Error(MM_ERR_UNSUPPORTED_AUDIO_FORMAT, "only wav is decoded in process", "file");
    Status s = decode_wav(b, p.audio_len, out);
    if (!s.ok()) return s;
  } else if (p.input == MM_AUDIO_IN_PCM_S16) {
    out->rate = p.sample_rate;
    out->x.resize(p.audio_len / 2);
    for (size_t i = 0; i < out->x.size(); ++i) out->x[i] = float(int16_t(detail::rd16(b + 2 * i))) / 32768.f;
  } else if (p.input == MM_AUDIO_IN_PCM_F32) {
    out->rate = p.sample_rate;
    out->x.resize(p.audio_len / 4);
    std::memcpy(out->x.data(), b, out->x.size() * 4);
  } else {
    return Status::Error(MM_ERR_INVALID_REQUEST, "unknown input kind", "input");
  }
  if (out->rate < 1000 || out->rate > 384000) return Status::Error(MM_ERR_INVALID_REQUEST, "sample_rate out of range", "sample_rate");
  for (float v : out->x)
    if (!std::isfinite(v)) return Status::Error(MM_ERR_INVALID_AUDIO_SIGNAL, "audio contains NaN or Inf", "file");
  if (out->rate != kModelRate) {
    resample(out, kModelRate);
    *resampled = true;
  }
  return Status::Ok();
}

}  // namespace vc::indic

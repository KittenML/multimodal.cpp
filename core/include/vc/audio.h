#pragma once

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <numbers>
#include <numeric>
#include <string>
#include <string_view>
#include <vector>

namespace vc {

inline bool decode_reference_base64(std::string_view input, std::string& bytes) {
  constexpr std::string_view digits = "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
  if (input.empty() || input.size() % 4 != 0 || input.size() > (8u << 20)) return false;
  bytes.reserve(input.size() / 4 * 3);
  for (size_t i = 0; i < input.size(); i += 4) {
    const auto a = digits.find(input[i]), b = digits.find(input[i + 1]);
    const auto c = digits.find(input[i + 2]), d = digits.find(input[i + 3]);
    if (a == digits.npos || b == digits.npos) return false;
    bytes.push_back(static_cast<char>((a << 2) | (b >> 4)));
    if (c == digits.npos)
      return i + 4 == input.size() && input[i + 2] == '=' && input[i + 3] == '=' && (b & 15) == 0;
    bytes.push_back(static_cast<char>((b << 4) | (c >> 2)));
    if (d == digits.npos)
      return i + 4 == input.size() && input[i + 3] == '=' && (c & 3) == 0;
    bytes.push_back(static_cast<char>((c << 6) | d));
  }
  return true;
}

constexpr int kResampleHalf = 16;  // input samples on each side that make one output sample

// Filter weight of the input sample `t` samples before the output position: a sinc under a Hann window.
inline double resample_weight(double t, double cutoff) {
  constexpr double pi = std::numbers::pi_v<double>;
  const double s = std::abs(t) < 1e-9 ? 1.0 : std::sin(pi * t * cutoff) / (pi * t * cutoff);
  return s * (0.5 + 0.5 * std::cos(pi * t / kResampleHalf));
}

// One output sample of the resampler, at position `x` of `in`.
inline float resample_at(const std::vector<float>& in, double x, double cutoff) {
  constexpr int half = kResampleHalf;
  const long c = long(std::floor(x));
  double acc = 0, wsum = 0;
  for (long k = c - half + 1; k <= c + half; ++k) {
    if (k < 0 || k >= long(in.size())) continue;
    const double w = resample_weight(x - double(k), cutoff);
    acc += in[size_t(k)] * w;
    wsum += w;
  }
  return float(wsum != 0 ? acc / wsum : 0);
}

// Linear-phase windowed-sinc resampler for mono PCM.
inline std::vector<float> resample(const std::vector<float>& in, int from, int to) {
  if (from == to || in.empty()) return in;
  const double ratio = double(to) / double(from);
  const size_t n = size_t(std::floor(double(in.size()) * ratio));
  std::vector<float> out(n);
  const double cutoff = std::min(1.0, ratio);
  // Output i sits at input position i*down/up, so only `up` different sets of weights exist: compute each one once,
  // not std::sin and std::cos for every tap of every sample.
  const int gcd = std::gcd(from, to), up = to / gcd, down = from / gcd;
  if (up > 1024) {  // unusual rate pairs, where the table would be large and mostly unused
    for (size_t i = 0; i < n; ++i) out[i] = resample_at(in, double(i) / ratio, cutoff);
    return out;
  }
  constexpr int taps = 2 * kResampleHalf;
  std::vector<double> table(size_t(up) * taps);
  for (int p = 0; p < up; ++p)
    for (int j = 0; j < taps; ++j)
      table[size_t(p) * taps + j] = resample_weight(double(p) / up + (kResampleHalf - 1 - j), cutoff);
  const long long size = static_cast<long long>(in.size());
  for (size_t i = 0; i < n; ++i) {
    const long long position = static_cast<long long>(i) * down;
    const long long first = position / up - kResampleHalf + 1;  // input sample under weight 0
    const double* w = &table[size_t(position % up) * taps];
    double acc = 0, wsum = 0;
    const long long end = std::min<long long>(taps, size - first);  // the ends of the input have fewer samples
    for (long long j = std::max<long long>(0, -first); j < end; ++j) {
      acc += in[size_t(first + j)] * w[j];
      wsum += w[j];
    }
    out[i] = float(wsum != 0 ? acc / wsum : 0);
  }
  return out;
}

// RIFF/WAVE PCM 8/16/24/32-bit int or 32-bit float, any channel count -> mono float. Returns false if not WAV.
// With `channels` set, keeps every channel interleaved instead of averaging them and reports the count. `pcm16`, when
// given, says whether the file holds 16-bit integer samples.
inline bool decode_wav(std::string_view d, std::vector<float>* out, int* rate, std::string* err,
                       int* channels = nullptr, bool* pcm16 = nullptr) {
  err->clear();
  if (d.size() < 12 || d.substr(0, 4) != "RIFF" || d.substr(8, 4) != "WAVE") return false;
  auto u16 = [&](size_t o) { return uint16_t(uint8_t(d[o]) | (uint8_t(d[o + 1]) << 8)); };
  auto u32 = [&](size_t o) { return uint32_t(u16(o) | (uint32_t(u16(o + 2)) << 16)); };
  size_t p = 12;
  int fmt = 0, ch = 0, bits = 0;
  *rate = 0;
  while (p + 8 <= d.size()) {
    const std::string_view id = d.substr(p, 4);
    size_t len = u32(p + 4);
    const size_t body = p + 8;
    if (id == "fmt " && body + 16 <= d.size()) {
      fmt = u16(body);
      ch = u16(body + 2);
      *rate = int(u32(body + 4));
      bits = u16(body + 14);
      if (fmt == 0xFFFE && len >= 40 && body + 26 <= d.size()) fmt = u16(body + 24);  // WAVE_FORMAT_EXTENSIBLE
    } else if (id == "data") {
      if (len == 0xFFFFFFFFu || body + len > d.size()) len = d.size() - body;  // streaming / truncated
      if (ch <= 0 || *rate <= 0 || !(fmt == 1 || fmt == 3)) {
        *err = "unsupported WAV encoding (PCM or float only)";
        out->clear();
        return true;
      }
      const int bps = bits / 8;
      // Only whole-byte sizes the sample reader below implements (found by libFuzzer: 12/20-bit PCM read past
      // the buffer through the 32-bit branch).
      if (fmt == 3 ? bits != 32 : (bits != 8 && bits != 16 && bits != 24 && bits != 32)) {
        *err = "unsupported WAV sample size";
        return true;
      }
      if (pcm16) *pcm16 = fmt == 1 && bits == 16;
      const size_t frames = len / size_t(bps * ch);
      const int kept = channels ? ch : 1;
      if (channels) *channels = ch;
      out->resize(frames * kept);
      for (size_t f = 0; f < frames; ++f) {
        double acc = 0;
        for (int c = 0; c < ch; ++c) {
          const size_t o = body + (f * ch + c) * bps;
          double v;
          if (fmt == 3) {
            float x;
            std::memcpy(&x, d.data() + o, 4);
            v = x;
          } else if (bits == 8) {
            v = (int(uint8_t(d[o])) - 128) / 128.0;
          } else if (bits == 16) {
            v = int16_t(u16(o)) / 32768.0;
          } else if (bits == 24) {
            int32_t x = int32_t(uint32_t(uint8_t(d[o])) << 8 | uint32_t(uint8_t(d[o + 1])) << 16 |
                                uint32_t(uint8_t(d[o + 2])) << 24) >> 8;
            v = x / 8388608.0;
          } else {
            v = int32_t(u32(o)) / 2147483648.0;
          }
          if (channels) (*out)[f * ch + c] = float(v);
          acc += v;
        }
        if (!channels) (*out)[f] = float(acc / ch);
      }
      return true;
    }
    p = body + len + (len & 1);
  }
  *err = "WAV file has no data chunk";
  return true;
}

}  // namespace vc

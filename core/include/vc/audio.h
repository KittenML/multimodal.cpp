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

#include "vc/wav_scan.h"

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

// Resampler for audio that a model encodes as its condition: flat to 0.91 of the lower Nyquist frequency and about 100 dB
// down above it, as soxr HQ is, which publishers load references with. `resample` above is far shorter: with 32 input
// samples at 48 to 16 kHz it already takes 2 dB off at 7 kHz and 4 dB at 7.6 kHz (and lets some of what is above 8 kHz
// fold back). VoxCPM2 given a reference with that top missing added words of its own to what it read.
inline std::vector<float> resample_hq(const std::vector<float>& in, int from, int to) {
  if (from == to || in.empty()) return in;
  constexpr double pi = std::numbers::pi_v<double>, beta = 10.06;  // Kaiser window for 100 dB
  const double lower = std::min(1.0, double(to) / double(from)), cutoff = 0.9565 * lower;
  const int half = int(std::ceil(73.7 / lower)), taps = 2 * half;  // input samples on each side
  const int gcd = std::gcd(from, to), up = to / gcd, down = from / gcd, phases = std::min(up, 1024);
  const auto bessel = [](double x) {  // I0, by its series
    double sum = 1, term = 1;
    for (int k = 1; term > sum * 1e-12; ++k) sum += term *= (x / (2 * k)) * (x / (2 * k));
    return sum;
  };
  // Row p holds the weights for an output that lies p/phases of an input sample after an input sample; each sums to 1.
  std::vector<double> table(size_t(phases + 1) * taps);
  for (int p = 0; p <= phases; ++p) {
    double* row = &table[size_t(p) * taps];
    double sum = 0;
    for (int j = 0; j < taps; ++j) {
      const double t = double(p) / phases + (half - 1 - j), edge = t / half;
      const double sinc = std::abs(t) < 1e-9 ? 1.0 : std::sin(pi * t * cutoff) / (pi * t * cutoff);
      row[j] = sinc * bessel(beta * std::sqrt(std::max(0.0, 1 - edge * edge)));
      sum += row[j];
    }
    for (int j = 0; j < taps; ++j) row[j] /= sum;
  }
  std::vector<float> out(size_t(std::floor(double(in.size()) * double(to) / double(from))));
  const long long size = static_cast<long long>(in.size());
  for (size_t i = 0; i < out.size(); ++i) {
    const long long position = static_cast<long long>(i) * down;
    const long long first = position / up - half + 1;  // input sample under weight 0
    const long long fraction = (position % up) * phases;  // between rows only when `up` is above 1024
    const double* w = &table[size_t(fraction / up) * taps];
    const double between = double(fraction % up) / up;
    const long long begin = std::max<long long>(0, -first), end = std::min<long long>(taps, size - first);
    const auto sum = [&](const double* row) {  // past the ends the input is silent
      double a = 0, b = 0, c = 0, d = 0;
      long long j = begin;
      for (; j + 4 <= end; j += 4) {
        const float* x = &in[size_t(first + j)];
        a += x[0] * row[j], b += x[1] * row[j + 1], c += x[2] * row[j + 2], d += x[3] * row[j + 3];
      }
      for (; j < end; ++j) a += in[size_t(first + j)] * row[j];
      return (a + b) + (c + d);
    };
    const double here = sum(w);
    out[i] = float(between == 0 ? here : here + between * (sum(w + taps) - here));
  }
  return out;
}

namespace detail {
// The sample loop of decode_wav, built once for each format vc_wav_scan accepts: with the format and the sample size
// constant, the compiler does not choose between them again for every sample. Mono and stereo float also get the channel
// count as a constant (kChannels, 0 otherwise); without it clang on Arm decodes them slower.
template <int kFormat, int kBits, int kChannels = 0>
inline void wav_samples(const unsigned char* bytes, vc_wav w, size_t frames, float* out, bool keep) {
  w.format = kFormat;
  w.bits = kBits;
  if constexpr (kChannels != 0) w.channels = kChannels;
  const int ch = w.channels;
  size_t at = 0;
  const unsigned char* frame;
  for (size_t f = 0; f < frames && (frame = vc_wav_next(bytes, &w, &at)) != nullptr; ++f) {
    double acc = 0;
    for (int c = 0; c < ch; ++c) {
      const double v = vc_wav_sample(frame, &w, c);
      if (keep) out[f * ch + c] = float(v);
      acc += v;
    }
    if (!keep) out[f] = float(acc / ch);
  }
}
}  // namespace detail

// RIFF/WAVE PCM 8/16/24/32-bit int or 32-bit float, any channel count -> mono float. Returns false if not WAV.
// With `channels` set, keeps every channel interleaved instead of averaging them and reports the count. `pcm16`, when
// given, says whether the file holds 16-bit integer samples.
inline bool decode_wav(std::string_view d, std::vector<float>* out, int* rate, std::string* err,
                       int* channels = nullptr, bool* pcm16 = nullptr) {
  err->clear();
  const auto* bytes = reinterpret_cast<const unsigned char*>(d.data());
  vc_wav w;
  const vc_wav_status status = vc_wav_scan(bytes, d.size(), &w);
  if (status == VC_WAV_NOT_WAV) return false;
  *rate = w.rate;
  if (status == VC_WAV_ENCODING) {
    *err = "unsupported WAV encoding (PCM or float only)";
    out->clear();
    return true;
  }
  if (status == VC_WAV_SAMPLE_SIZE) {
    *err = "unsupported WAV sample size";
    return true;
  }
  if (status == VC_WAV_NO_DATA) {
    *err = "WAV file has no data chunk";
    return true;
  }
  const int ch = w.channels;
  if (pcm16) *pcm16 = w.format == 1 && w.bits == 16;
  const size_t frames = vc_wav_frames(&w);
  const int kept = channels ? ch : 1;
  if (channels) *channels = ch;
  out->resize(frames * kept);
  float* const dst = out->data();
  const bool keep = channels != nullptr;
  if (w.format == 3 && ch == 1) detail::wav_samples<3, 32, 1>(bytes, w, frames, dst, keep);
  else if (w.format == 3 && ch == 2) detail::wav_samples<3, 32, 2>(bytes, w, frames, dst, keep);
  else if (w.format == 3) detail::wav_samples<3, 32>(bytes, w, frames, dst, keep);
  else if (w.bits == 8) detail::wav_samples<1, 8>(bytes, w, frames, dst, keep);
  else if (w.bits == 16) detail::wav_samples<1, 16>(bytes, w, frames, dst, keep);
  else if (w.bits == 24) detail::wav_samples<1, 24>(bytes, w, frames, dst, keep);
  else detail::wav_samples<1, 32>(bytes, w, frames, dst, keep);
  return true;
}

}  // namespace vc

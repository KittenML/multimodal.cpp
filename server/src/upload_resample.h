// A plain WAV upload at a common rate, brought to 16 kHz mono here instead of in an ffmpeg process. The samples are
// those of `ffmpeg -i pipe:0 -f f32le -ac 1 -ar 16000`, so a model hears what it heard before: the same bits as the
// ffmpeg of the packages on x86-64 and ARM64 built with GCC or Clang. An MSVC build for x86 does not use the fused
// multiply-add, and the last bits of a sample can differ there. Anything else is left to ffmpeg.
//
// FFmpeg's resampler with its default settings: a sinc under a Kaiser window (beta 9) that cuts at 0.97 of the output's
// Nyquist frequency, 32 taps widened by the ratio of the rates, and the recording mirrored at both ends. Each channel is
// resampled, then two channels are added with weight 1/sqrt(2) each.
#pragma once

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <initializer_list>
#include <numbers>
#include <numeric>
#include <string_view>
#include <vector>

#include "vc/wav_scan.h"

#if defined(__aarch64__) || defined(_M_ARM64)
#include <arm_neon.h>
#elif defined(__x86_64__) || defined(_M_X64)
#include <immintrin.h>
#endif

// The server is built with -ffp-contract=off. Apple's compiler built FFmpeg with a multiply and an add of one
// expression fused, so the blocks that repeat FFmpeg's C arithmetic turn that back on.
#if defined(__APPLE__)
#define VC_FUSE_AS_FFMPEG _Pragma("clang fp contract(on)")
#else
#define VC_FUSE_AS_FFMPEG
#endif

namespace vc {
namespace upload {

// The filter of one input rate: for each of the `up` places between two input samples at which an output sample can
// fall, `taps` weights followed by zeros up to `stride`, a multiple of 8.
struct Filter {
  int rate, up, down, taps, stride;
  std::vector<float> weights;
};

// The modified Bessel function of the first kind, order 0, which shapes the Kaiser window.
inline double bessel_i0(double x) {
  VC_FUSE_AS_FFMPEG
  double sum = 1, term = 1;
  for (int k = 1; term > sum * 1e-17; ++k) {
    term *= x * x / 4 / (double(k) * k);
    sum += term;
  }
  return sum;
}

inline Filter make_filter(int rate) {
  VC_FUSE_AS_FFMPEG
  constexpr double pi = std::numbers::pi;
  const int gcd = std::gcd(rate, 16000), up = 16000 / gcd;
  const double factor = std::min(16000 * 0.97 / rate, 1.0);
  const int taps = (int(std::ceil(32 / factor)) + 1) & ~1, stride = (taps + 7) & ~7, center = (taps - 1) / 2;
  Filter f{rate, up, rate / gcd, taps, stride, std::vector<float>(size_t(up + 1) * stride)};
  std::vector<double> set(taps);
  double norm = 0;  // of the first set, which ffmpeg divides every set by
  // With an even number of places, the second half of the sets is the first half mirrored.
  for (int place = 0; place < (up % 2 ? up : up / 2 + 1); ++place) {
    // Upsampling takes the sine from one value with alternating sign, which makes its zeros exact.
    double sine = std::sin(pi * place / up) * (center & 1 ? 1 : -1);
    for (int i = 0; i < taps; ++i, sine = -sine) {
      const double x = pi * (double(i - center) - double(place) / up) * factor;
      const double w = 2.0 * x / (factor * taps * pi);
      set[i] = x == 0 ? 1.0 : (factor == 1.0 ? sine : std::sin(x)) / x;
      set[i] *= bessel_i0(9 * std::sqrt(std::max(1 - w * w, 0.0)));
      if (place == 0) norm += set[i];
    }
    float* const to = &f.weights[size_t(place) * stride];
    for (int i = 0; i < taps; ++i) to[i] = float(set[i] / norm);
    if (up % 2 == 0)
      for (int i = 0; i < taps; ++i) f.weights[size_t(up - place) * stride + taps - 1 - i] = to[i];
  }
  return f;
}

// The filter for an input rate, or null when the rate is left to ffmpeg.
inline const Filter* filter_for(int rate) {
  static const Filter filters[] = {make_filter(8000),  make_filter(22050), make_filter(24000),
                                   make_filter(32000), make_filter(44100), make_filter(48000)};
  for (const Filter& f : filters)
    if (f.rate == rate) return &f;
  return nullptr;
}

// One output sample: the weights against as many input samples. The sums are grouped and fused as in FFmpeg's loop for
// the same kind of processor, which is what makes the rounding its own. `x` and `h` are readable up to the next multiple
// of 8 above `taps`, where `h` is zero.
#if defined(__aarch64__) || defined(_M_ARM64)
inline float dot(const float* x, const float* h, int taps) {
  float32x4_t sums = vdupq_n_f32(0);
  const int whole = taps & ~7;
  for (int i = 0; i < whole; i += 4) sums = vfmaq_f32(sums, vld1q_f32(x + i), vld1q_f32(h + i));
  const float32x4_t pairs = vpaddq_f32(sums, sums);
  float sum = vgetq_lane_f32(vpaddq_f32(pairs, pairs), 0);
  // The weights past the last group of 8: FFmpeg's C loop, which Apple's compiler fuses and GCC does not.
#if defined(__APPLE__)
  for (int i = whole; i < taps; ++i) sum = std::fma(x[i], h[i], sum);
#else
  for (int i = whole; i < taps; ++i) sum += x[i] * h[i];
#endif
  return sum;
}
#elif defined(__x86_64__) || defined(_M_X64)
inline float add_lanes(__m128 v) {
  v = _mm_add_ps(v, _mm_movehl_ps(v, v));
  return _mm_cvtss_f32(_mm_add_ss(v, _mm_shuffle_ps(v, v, 1)));
}
inline float dot_sse(const float* x, const float* h, int taps) {
  __m128 low = _mm_setzero_ps(), high = _mm_setzero_ps();
  for (int i = 0; i < taps; i += 8) {
    low = _mm_add_ps(low, _mm_mul_ps(_mm_loadu_ps(x + i), _mm_loadu_ps(h + i)));
    high = _mm_add_ps(high, _mm_mul_ps(_mm_loadu_ps(x + i + 4), _mm_loadu_ps(h + i + 4)));
  }
  return add_lanes(_mm_add_ps(low, high));
}
#if defined(__GNUC__)
__attribute__((target("avx,fma"))) inline float dot_fma(const float* x, const float* h, int taps) {
  __m256 sums = _mm256_setzero_ps();
  for (int i = 0; i < taps; i += 8) sums = _mm256_fmadd_ps(_mm256_loadu_ps(x + i), _mm256_loadu_ps(h + i), sums);
  return add_lanes(_mm_add_ps(_mm256_castps256_ps128(sums), _mm256_extractf128_ps(sums, 1)));
}
#endif
#else
inline float dot(const float* x, const float* h, int taps) {
  float sums[8] = {};
  for (int i = 0; i < taps; i += 8)
    for (int j = 0; j < 8; ++j) sums[j] += x[i + j] * h[i + j];
  return ((sums[0] + sums[4]) + (sums[2] + sums[6])) + ((sums[1] + sums[5]) + (sums[3] + sums[7]));
}
#endif

using Dot = float (*)(const float*, const float*, int);
inline Dot best_dot() {
#if defined(__x86_64__) || defined(_M_X64)
#if defined(__GNUC__)
  if (__builtin_cpu_supports("avx") && __builtin_cpu_supports("fma")) return dot_fma;
#endif
  return dot_sse;
#else
  return dot;
#endif
}

// Where the "fmt " chunk's fields start in a WAV that is nothing but its format and its samples: one "fmt " and one
// "data" chunk that is all there, and besides them only chunks that describe the recording. 0 for anything unusual,
// which is FFmpeg's to read.
inline size_t plain_format(std::string_view d) {
  const auto* bytes = reinterpret_cast<const unsigned char*>(d.data());
  size_t format = 0;
  bool data = false;
  for (size_t at = 12; at <= d.size() && d.size() - at >= 8;) {
    const std::string_view id = d.substr(at, 4);
    const size_t length = vc_le32(bytes + at + 4), body = at + 8, left = d.size() - body;
    if (length > left) return 0;
    if (id == "fmt ") {
      if (format || data || !(length == 16 || (length == 18 && vc_le16(bytes + body + 16) == 0))) return 0;
      format = body;
    } else if (id == "data") {
      if (!format || data) return 0;
      data = true;
    } else {
      bool known = false;
      for (const char* name : {"LIST", "fact", "JUNK", "PAD ", "PEAK", "bext", "iXML", "cue ", "smpl"})
        known = known || id == name;
      if (!known || (id == "LIST" && length < 4)) return 0;
    }
    at = body + length + (length & 1);
  }
  return data ? format : 0;
}

}  // namespace upload

// Fills `out` with the upload as 16 kHz mono and returns true, for 16-bit or float WAV, mono or stereo, at 8, 22.05,
// 24, 32, 44.1 or 48 kHz. Returns false, leaving `out` alone, for everything else.
inline bool resample_upload(std::string_view d, std::vector<float>* out) {
  const auto* bytes = reinterpret_cast<const unsigned char*>(d.data());
  vc_wav w;
  if (vc_wav_scan(bytes, d.size(), &w) != VC_WAV_OK) return false;
  const size_t format = upload::plain_format(d);
  const bool pcm16 = w.format == 1 && w.bits == 16;
  if (!(pcm16 || w.format == 3) || w.channels > 2) return false;
  const upload::Filter* f = upload::filter_for(w.rate);
  const size_t stride = vc_wav_stride(&w);
  const int64_t frames = int64_t(vc_wav_frames(&w));
  // FFmpeg reads a frame size that disagrees with the channels, or a part of a frame at the end, in its own way, and
  // mirrors a very short recording differently.
  if (!format || !f || vc_le16(bytes + format + 12) != stride || w.data_bytes % stride || frames < 256) return false;

  const int center = (f->taps - 1) / 2;
  // The number of output samples whose first input sample, less `center`, is at most `last`.
  const auto outputs = [&](int64_t last) { return ((last + 1) * f->up - 1) / f->down + 1; };
  // FFmpeg filters what it has, then mirrors half of what is still waiting at the end and filters that too.
  const int64_t whole = outputs(frames - f->taps + center);
  const int64_t waiting = frames - (whole * f->down / f->up - center);
  const int64_t mirrored = (std::min<int64_t>(waiting, f->taps) + 1) / 2;
  const int64_t count = outputs(frames + mirrored - f->taps + center);

  const upload::Dot dot = upload::best_dot();
  // The recording as FFmpeg's filter sees it, from sample `from` on: mirrored before the start and after the end, silent
  // past that. It is converted a block at a time, so that a request needs no memory beyond its output.
  const auto fill = [&](int channel, int64_t from, std::vector<float>& window) {
    const unsigned char* const first = bytes + w.data + size_t(channel) * (size_t(w.bits) / 8);
    const auto sample = [&](int64_t i) {
      const unsigned char* at = first + size_t(i) * stride;
      if (pcm16) return float(int16_t(vc_le16(at))) * (1.0f / 32768);
      float v;
      std::memcpy(&v, at, 4);
      return v;
    };
    const int64_t end = from + int64_t(window.size());
    float* x = window.data();
    int64_t i = from;
    for (; i < std::min<int64_t>(end, 0); ++i) *x++ = sample(-i);
    for (; i < std::min(end, frames); ++i) *x++ = sample(i);
    for (; i < end; ++i) *x++ = i < frames + mirrored ? sample(2 * frames - 1 - i) : 0.0f;
  };

  constexpr int64_t kBlock = 4096;  // the input samples that the outputs of one block start at
  std::vector<float> left(size_t(kBlock + f->stride)), right(w.channels == 2 ? left.size() : 0);
  std::vector<float> result(static_cast<size_t>(count));
  const float weight = float(1 / std::numbers::sqrt2);
  for (int64_t k = 0; k < count;) {
    const int64_t from = k * f->down / f->up - center;
    fill(0, from, left);
    if (w.channels == 2) fill(1, from, right);
    for (; k < count; ++k) {
      const int64_t position = k * f->down, at = position / f->up - center - from;
      if (at >= kBlock) break;
      const float* const h = &f->weights[size_t(position % f->up) * f->stride];
      result[k] = dot(left.data() + at, h, f->taps);
      if (w.channels == 2) {
        VC_FUSE_AS_FFMPEG
        result[k] = weight * result[k] + weight * dot(right.data() + at, h, f->taps);
      }
    }
  }
  out->swap(result);
  return true;
}

}  // namespace vc

#undef VC_FUSE_AS_FFMPEG

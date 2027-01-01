// A plain WAV upload at a common rate, brought to 16 kHz mono here instead of in an ffmpeg process. The samples are
// those of `ffmpeg -i pipe:0 -f f32le -ac 1 -ar 16000`, so a model hears what it heard before: the same bits as the
// ffmpeg of the packages checked on x86-64 and ARM64. Anything else is left to ffmpeg.
//
// A polyphase windowed-sinc resampler. The rates are as up / down: output sample k sits at input time k * down / up, and
// is a weighted sum of the input samples around that time. The weights are a low-pass sinc under a Kaiser window, one
// row of them for each of the `up` fractions of a sample at which an output can sit. The numbers are the documented
// defaults of ffmpeg's resampler (filter_size 32, cutoff 0.97, kaiser_beta 9); what its documentation does not say
// (gain, ends of the recording, output length) was measured on the program's output. Each channel is resampled, then
// two channels are added with weight 1/sqrt(2) each.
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
#if defined(_MSC_VER) && defined(_M_X64)
#include <intrin.h>
#endif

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

// The filter of one input rate.
struct Filter {
  int rate, up, down;          // 16000 / rate = up / down in lowest terms
  int taps, stride;            // input samples per output; `stride` is `taps` rounded up to a multiple of 8
  std::vector<float> weights;  // `up` rows of `stride`: row p is for outputs p/up past an input sample
};

// I0, the modified Bessel function of order 0 that shapes the Kaiser window, by its series sum of ((x/2)^k / k!)^2.
inline double bessel_i0(double x) {
  double term = 1, sum = 1;
  for (int k = 1; term > 1e-17 * sum; ++k) {
    const double factor = x / (2 * k);
    term *= factor * factor;
    sum += term;
  }
  return sum;
}

inline Filter design(int rate) {
  constexpr double kBeta = 9;  // Kaiser: a higher beta lowers the stop band and widens the transition
  const int common = std::gcd(rate, 16000), up = 16000 / common, down = rate / common;
  // The cutoff as a part of the input's Nyquist frequency: 0.97 of the lower of the two Nyquist frequencies.
  const double cutoff = std::min(1.0, 0.97 * up / down);
  // 32 taps where nothing is filtered away; a lower cutoff stretches the sinc, and the filter with it. Even, so that
  // there are as many taps before the output's time as after it.
  int taps = int(std::ceil(32 / cutoff));
  taps += taps & 1;
  const int half = taps / 2, stride = (taps + 7) & ~7;
  const double window_peak = bessel_i0(kBeta);

  // The continuous filter at n/up input samples from its centre: the ideal low-pass sin(pi fc t) / (pi t), windowed.
  const auto impulse = [&](int n) {
    const double t = double(n) / up, cycles = cutoff * t, u = t / half;
    // sin(pi k) is 0 for a whole k, which floating point only comes close to
    const double sinc = n == 0                        ? cutoff
                        : cycles == std::floor(cycles) ? 0.0
                                                       : std::sin(std::numbers::pi * cycles) / (std::numbers::pi * t);
    return sinc * (bessel_i0(kBeta * std::sqrt(1 - u * u)) / window_peak);
  };
  // Tap i of row p weighs the input sample half - 1 - i before the one the output is just past.
  const auto distance = [&](int p, int i) { return p + (half - 1 - i) * up; };

  // One gain for all rows: a constant input comes out unchanged where the output sits on an input sample.
  double sum = 0;
  for (int i = 0; i < taps; ++i) sum += impulse(distance(0, i));

  Filter f{rate, up, down, taps, stride, std::vector<float>(size_t(up) * stride, 0.0f)};
  for (int p = 0; p < up; ++p)
    for (int i = 0; i < taps; ++i) f.weights[size_t(p) * stride + i] = float(impulse(distance(p, i)) / sum);
  return f;
}

// The filters of the rates taken, made at the first use.
inline const Filter* filter_for(int rate) {
  static const Filter filters[] = {design(8000),  design(22050), design(24000),
                                   design(32000), design(44100), design(48000)};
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
#if defined(__GNUC__) || defined(__clang__) || defined(_MSC_VER)
#if defined(__GNUC__) || defined(__clang__)
__attribute__((target("avx,fma")))
#else
// Keep AVX instructions behind the runtime feature check in a baseline MSVC build.
__declspec(noinline)
#endif
inline float dot_fma(const float* x, const float* h, int taps) {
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
#if defined(_MSC_VER) && defined(_M_X64)
  static const bool fma = [] {
    int registers[4];
    __cpuid(registers, 1);
    constexpr unsigned required = (1u << 12) | (1u << 26) | (1u << 27) | (1u << 28);
    // The kernel needs FMA and AVX, and the OS must save both XMM and YMM registers.
    return (unsigned(registers[2]) & required) == required && (_xgetbv(0) & 6) == 6;
  }();
  if (fma) return dot_fma;
#elif defined(__GNUC__)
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
  // Left to ffmpeg: an unusual layout, a frame size that disagrees with the channels, part of a frame at the end, and a
  // recording too short for the length rule to have been checked.
  if (!f || !format || vc_le16(bytes + format + 12) != stride || w.data_bytes % stride || frames < 256) return false;
  const unsigned char* const first = bytes + w.data;
  if (!pcm16) {
    // NaN and infinity propagation depends on the arithmetic used by the packaged decoder.
    for (size_t offset = 0; offset < w.data_bytes; offset += sizeof(float)) {
      constexpr uint32_t exponent = 0x7f800000;
      if ((vc_le32(first + offset) & exponent) == exponent) return false;
    }
  }
  const upload::Dot dot = upload::best_dot();
  const int64_t half = f->taps / 2;
  const int64_t center = half - 1;  // the taps before the input sample the output is just past
  // Where the output ends. `complete` outputs have their whole filter inside the recording; the next one needs its last
  // `held` samples. The recording is continued by reflecting half of that many, rounded up, and the output runs for as
  // long as a whole filter fits in the recording so continued. Found by matching ffmpeg's output lengths.
  const int64_t complete = ((frames - half) * f->up + f->down - 1) / f->down;
  const int64_t held = frames - (complete * f->down / f->up - center);
  const int64_t reflected = (held + 1) / 2;
  const int64_t count = ((frames + reflected - half) * f->up + f->down - 1) / f->down;

  // One channel from input index `from` on. The filter reaches past both ends of the recording, where it is continued by
  // reflection: about its first sample in front (x[-j] = x[j]), and behind about the point half a sample after its last
  // (x[frames - 1 + j] = x[frames - j]), `reflected` samples far. No output reaches further; zeros follow.
  const auto fill = [&](int channel, int64_t from, std::vector<float>& window) {
    const size_t offset = size_t(channel) * (w.bits / 8);
    const auto sample = [&](int64_t i) {
      const unsigned char* at = first + size_t(i) * stride + offset;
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
    for (; i < std::min(end, frames + reflected); ++i) *x++ = sample(2 * frames - 1 - i);
    std::fill(x, window.data() + window.size(), 0.0f);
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

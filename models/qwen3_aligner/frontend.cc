#include "frontend.h"

#include "clones.h"

#include <algorithm>
#include <bit>
#include <cmath>
#include <cstdlib>
#include <numbers>

namespace mm_qwen3_aligner {
namespace {

constexpr int kLanes = 16;       // frames transformed side by side, one per vector lane
constexpr int kHalf = kFft / 2;  // length of the complex transform
constexpr int kRadices[] = {5, 5, 4, 2};

// kLanes floats that are added and multiplied as one.
#if defined(__GNUC__)
using Lanes = float __attribute__((vector_size(kLanes * sizeof(float))));
#define MM_INLINE inline __attribute__((always_inline))
#else
struct Lanes {
  float v[kLanes];
  float& operator[](int i) { return v[i]; }
  float operator[](int i) const { return v[i]; }
};
#define MM_LANES(op)                                              \
  inline Lanes operator op(const Lanes& a, const Lanes& b) {      \
    Lanes c;                                                      \
    for (int i = 0; i < kLanes; ++i) c.v[i] = a.v[i] op b.v[i];   \
    return c;                                                     \
  }                                                               \
  inline Lanes operator op(float a, const Lanes& b) {             \
    Lanes c;                                                      \
    for (int i = 0; i < kLanes; ++i) c.v[i] = a op b.v[i];        \
    return c;                                                     \
  }
MM_LANES(+)
MM_LANES(-)
MM_LANES(*)
#undef MM_LANES
#define MM_INLINE inline
#endif
struct Complex {
  Lanes re, im;
};
using Unit = std::array<float, 2>;

// One decimation-in-frequency Stockham stage: `m` butterflies of kRadix values that lie m * stride apart, `stride` times.
template <int kRadix>
MM_INLINE void stage(const Complex* x, Complex* y, const Unit* twiddle, int m, int stride) {
  for (int p = 0; p < m; ++p, twiddle += kRadix - 1) {
    for (int q = 0; q < stride; ++q) {
      const Complex* in = x + q + stride * p;
      const int apart = stride * m;
      Complex to[kRadix];
      if constexpr (kRadix == 5) {
        constexpr float c1 = 0.30901699437494742f, c2 = -0.80901699437494742f;
        constexpr float s1 = 0.95105651629515357f, s2 = 0.58778525229247313f;
        const Complex &a = in[0], &b = in[apart], &c = in[2 * apart], &d = in[3 * apart], &e = in[4 * apart];
        const Complex p1{b.re + e.re, b.im + e.im}, m1{b.re - e.re, b.im - e.im};
        const Complex p2{c.re + d.re, c.im + d.im}, m2{c.re - d.re, c.im - d.im};
        const Complex u{a.re + c1 * p1.re + c2 * p2.re, a.im + c1 * p1.im + c2 * p2.im};
        const Complex v{a.re + c2 * p1.re + c1 * p2.re, a.im + c2 * p1.im + c1 * p2.im};
        const Complex du{s1 * m1.im + s2 * m2.im, s1 * m1.re + s2 * m2.re};
        const Complex dv{s2 * m1.im - s1 * m2.im, s2 * m1.re - s1 * m2.re};
        to[0] = {a.re + p1.re + p2.re, a.im + p1.im + p2.im};
        to[1] = {u.re + du.re, u.im - du.im};
        to[2] = {v.re + dv.re, v.im - dv.im};
        to[3] = {v.re - dv.re, v.im + dv.im};
        to[4] = {u.re - du.re, u.im + du.im};
      } else if constexpr (kRadix == 4) {
        const Complex &a = in[0], &b = in[apart], &c = in[2 * apart], &d = in[3 * apart];
        const Complex p1{a.re + c.re, a.im + c.im}, m1{a.re - c.re, a.im - c.im};
        const Complex p2{b.re + d.re, b.im + d.im}, m2{b.re - d.re, b.im - d.im};
        to[0] = {p1.re + p2.re, p1.im + p2.im};
        to[1] = {m1.re + m2.im, m1.im - m2.re};
        to[2] = {p1.re - p2.re, p1.im - p2.im};
        to[3] = {m1.re - m2.im, m1.im + m2.re};
      } else {
        static_assert(kRadix == 2);
        const Complex &a = in[0], &b = in[apart];
        to[0] = {a.re + b.re, a.im + b.im};
        to[1] = {a.re - b.re, a.im - b.im};
      }
      Complex* out = y + q + stride * kRadix * p;
      out[0] = to[0];
      for (int j = 1; j < kRadix; ++j) {
        const float wr = twiddle[j - 1][0], wi = twiddle[j - 1][1];
        out[j * stride] = {wr * to[j].re - wi * to[j].im, wi * to[j].re + wr * to[j].im};
      }
    }
  }
}

// Power of the kHalf + 1 bins of kLanes real windows, from the transform of their even and odd samples as one complex number.
// x and y are work space, and x holds the windows.
MM_CLONES void power(Complex* x, Complex* y, const Unit* twiddle, const Unit* split, Lanes* out) {
  int length = kHalf, stride = 1;
  for (const int radix : kRadices) {
    const int m = length / radix;
    if (radix == 5) stage<5>(x, y, twiddle, m, stride);
    else if (radix == 4) stage<4>(x, y, twiddle, m, stride);
    else stage<2>(x, y, twiddle, m, stride);
    twiddle += m * (radix - 1);
    std::swap(x, y);
    length = m;
    stride *= radix;
  }
  for (int k = 0; k <= kHalf; ++k) {
    const Complex &a = x[k % kHalf], &b = x[(kHalf - k) % kHalf];
    const float wr = 0.5f * split[k][0], wi = 0.5f * split[k][1];
    const Complex odd{a.im + b.im, b.re - a.re};
    const Lanes re = 0.5f * (a.re + b.re) + (wr * odd.re - wi * odd.im);
    const Lanes im = 0.5f * (a.im - b.im) + (wi * odd.re + wr * odd.im);
    out[k] = re * re + im * im;
  }
}

// The mel bands of the bins: each is a weighted sum of a few neighbouring ones.
MM_CLONES void bands(const Lanes* bins, const Filter* filters, Lanes* out) {
  for (int m = 0; m < kMels; ++m) {
    const Lanes* from = bins + filters[m].begin;
    Lanes sum = 0.f * from[0];
    for (const float weight : filters[m].weights) sum = sum + weight * *from++;
    out[m] = sum;
  }
}

// Decimal logarithm of positive normal floats, to about one unit in the last place (Cephes' polynomial).
MM_CLONES void logarithm(float* x, size_t count) {
  for (size_t i = 0; i < count; ++i) {
    const uint32_t bits = std::bit_cast<uint32_t>(x[i] > 1e-10f ? x[i] : 1e-10f) - 0x3f3504f3u;  // mantissa in [sqrt(1/2), sqrt(2))
    const float e = static_cast<float>(static_cast<int32_t>(bits) >> 23);
    const float m = std::bit_cast<float>((bits & 0x007fffffu) + 0x3f3504f3u) - 1.0f, z = m * m;
    float p = 7.0376836292e-2f;
    p = p * m - 1.1514610310e-1f;
    p = p * m + 1.1676998740e-1f;
    p = p * m - 1.2420140846e-1f;
    p = p * m + 1.4249322787e-1f;
    p = p * m - 1.6668057665e-1f;
    p = p * m + 2.0000714765e-1f;
    p = p * m - 2.4999993993e-1f;
    p = p * m + 3.3333331174e-1f;
    const float natural = m + (p * m * z - 0.5f * z);
    x[i] = natural * 0.4342944819f + e * 0.3010299957f;
  }
}

MM_CLONES float largest(const float* x, size_t count) {  // count is a multiple of kLanes
  float most[kLanes];
  std::copy_n(x, kLanes, most);
  for (size_t at = kLanes; at < count; at += kLanes) {
    for (int l = 0; l < kLanes; ++l) most[l] = x[at + l] > most[l] ? x[at + l] : most[l];
  }
  return *std::max_element(most, most + kLanes);
}

MM_CLONES void scale(float* x, size_t count, float floor) {
  for (size_t i = 0; i < count; ++i) x[i] = ((x[i] > floor ? x[i] : floor) + 4.f) * 0.25f;
}

}  // namespace

Frontend::Frontend(std::span<const float> window, std::span<const float> filters) {
  std::copy_n(window.begin(), kFft, window_.begin());
  constexpr int kBins = kHalf + 1;
  for (int m = 0; m < kMels; ++m) {
    const float* row = filters.data() + static_cast<size_t>(m) * kBins;
    int begin = 0, end = kBins;
    while (begin < end && row[begin] == 0) ++begin;
    while (end > begin && row[end - 1] == 0) --end;
    filters_[m] = {begin, {row + begin, row + end}};
  }
  const auto unit = [](double turns) {
    const double angle = -2 * std::numbers::pi * turns;
    return Unit{static_cast<float>(std::cos(angle)), static_cast<float>(std::sin(angle))};
  };
  int length = kHalf;
  for (const int radix : kRadices) {
    for (int p = 0; p < length / radix; ++p) {
      for (int j = 1; j < radix; ++j) twiddles_.push_back(unit(static_cast<double>(p) * j / length));
    }
    length /= radix;
  }
  for (int k = 0; k <= kHalf; ++k) split_[k] = unit(static_cast<double>(k) / kFft);
}

std::vector<float> Frontend::features(std::vector<float> pcm) const {
  static_assert(kMels % kLanes == 0);
  const int count = frames(pcm.size()), chunks = (count + kChunk - 1) / kChunk;
  if (pcm.size() < kShortest) pcm.resize(kShortest);
  constexpr size_t kChunkValues = static_cast<size_t>(kChunk) * kMels;
  std::vector<float> out(chunks * kChunkValues);
  Complex x[kHalf], y[kHalf];
  Lanes bins[kHalf + 1], mels[kMels];
  float edge[kLanes][kFft];
  for (int at = 0; at < count; at += kLanes) {
    const float* from[kLanes];
    float* to[kLanes];
    for (int l = 0; l < kLanes; ++l) {
      const int frame = std::min(at + l, count - 1);  // spare lanes repeat the last
      const int64_t start = static_cast<int64_t>(frame) * kHop - kHalf, end = static_cast<int64_t>(pcm.size()) - 1;
      from[l] = pcm.data() + start;
      if (start < 0 || start + kFft > end + 1) {  // past the ends the recording is mirrored
        for (int i = 0; i < kFft; ++i) {
          const int64_t sample = std::abs(start + i);
          edge[l][i] = pcm[sample > end ? 2 * end - sample : sample];
        }
        from[l] = edge[l];
      }
      to[l] = out.data() + frame / kChunk * kChunkValues + frame % kChunk;
    }
    for (int i = 0; i < kHalf; ++i) {
      for (int l = 0; l < kLanes; ++l) x[i].re[l] = from[l][2 * i], x[i].im[l] = from[l][2 * i + 1];
      x[i] = {window_[2 * i] * x[i].re, window_[2 * i + 1] * x[i].im};
    }
    power(x, y, twiddles_.data(), split_.data(), bins);
    bands(bins, filters_.data(), mels);
    for (int m = 0; m < kMels; ++m) {
      for (int l = 0; l < kLanes; ++l) to[l][m * kChunk] = mels[m][l];
    }
  }
  logarithm(out.data(), out.size());
  scale(out.data(), out.size(), largest(out.data(), out.size()) - 8.f);
  if (const int used = count % kChunk) {  // the frames past the end are zeros, not silence
    float* last = out.data() + (chunks - 1) * kChunkValues;
    for (int m = 0; m < kMels; ++m) std::fill(last + m * kChunk + used, last + (m + 1) * kChunk, 0.f);
  }
  return out;
}

}  // namespace mm_qwen3_aligner

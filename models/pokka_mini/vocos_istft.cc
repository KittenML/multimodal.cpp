#include "vocos_istft.h"

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstdint>
#include <numbers>
#include <stdexcept>
#include <utility>

namespace mm_pokka {
namespace {

constexpr std::size_t kSize = VocosIstft::kFftSize;
constexpr std::size_t kHalf = kSize / 2;
constexpr std::size_t kBins = VocosIstft::kBins;
constexpr std::array<std::size_t, 5> kRadices{4, 4, 2, 3, 5};  // 480

struct Complex {
  float re;
  float im;
};

inline Complex operator+(Complex a, Complex b) { return {a.re + b.re, a.im + b.im}; }
inline Complex operator-(Complex a, Complex b) { return {a.re - b.re, a.im - b.im}; }
inline Complex operator*(Complex a, Complex b) { return {a.re * b.re - a.im * b.im, a.re * b.im + a.im * b.re}; }
inline Complex operator*(float s, Complex a) { return {s * a.re, s * a.im}; }
inline Complex times_i(Complex a) { return {-a.im, a.re}; }

Complex unit(double turns) {
  const double angle = 2.0 * std::numbers::pi * turns;
  return {static_cast<float>(std::cos(angle)), static_cast<float>(std::sin(angle))};
}

// e^x and (sin, cos) without a branch or a library call, so that the loop over the spectral bins is vectorized.
// Adding 1.5 * 2^23 rounds a float to the nearest integer and leaves that integer in its low bits.
constexpr float kRounder = 12582912.0f;

inline float fast_exp(float x) {
  const float shifted = x * std::numbers::log2e_v<float> + kRounder;
  const float n = shifted - kRounder;
  const float r = (x - n * 0.693359375f) + n * 2.12194440e-4f;  // x - n ln 2, in two parts
  float p = 1.0f / 5040.0f;
  p = p * r + 1.0f / 720.0f;
  p = p * r + 1.0f / 120.0f;
  p = p * r + 1.0f / 24.0f;
  p = p * r + 1.0f / 6.0f;
  p = p * r + 0.5f;
  p = p * r + 1.0f;
  p = p * r + 1.0f;
  const auto exponent = std::bit_cast<int32_t>(shifted) - std::bit_cast<int32_t>(kRounder);
  return p * std::bit_cast<float>((exponent + 127) << 23);
}

inline void fast_sincos(float x, float& sine, float& cosine) {
  const float shifted = x * (2.0f * std::numbers::inv_pi_v<float>) + kRounder;  // quarter turns
  const float n = shifted - kRounder;
  // x - n pi/2 with pi/2 in three parts, so that a phase of many turns keeps its low bits.
  const float r = ((x - n * 1.5703125f) - n * 4.837512969970703e-4f) - n * 7.549789948768648e-8f;
  const float r2 = r * r;
  const float s = r + r * r2 * (-1.0f / 6.0f + r2 * (1.0f / 120.0f + r2 * (-1.0f / 5040.0f + r2 / 362880.0f)));
  const float c = 1.0f + r2 * (-0.5f + r2 * (1.0f / 24.0f + r2 * (-1.0f / 720.0f + r2 / 40320.0f)));
  const auto quadrant = static_cast<uint32_t>(std::bit_cast<int32_t>(shifted) - std::bit_cast<int32_t>(kRounder)) & 3u;
  // Swap and negate through the bits: a conditional here keeps GCC from vectorizing the loop.
  const uint32_t swap = 0u - (quadrant & 1u);
  const uint32_t s_bits = std::bit_cast<uint32_t>(s), c_bits = std::bit_cast<uint32_t>(c);
  sine = std::bit_cast<float>(((c_bits & swap) | (s_bits & ~swap)) ^ ((quadrant & 2u) << 30));
  cosine = std::bit_cast<float>(((s_bits & swap) | (c_bits & ~swap)) ^ (((quadrant + 1u) & 2u) << 30));
}

// The inverse real transform of 960 points as one complex transform of 480, decimated into radices 4, 4, 2, 3
// and 5 (Stockham: each pass reads one array and writes the other in order, so there is no bit reversal).
struct InverseTransform {
  std::array<Complex, kHalf * 2> twiddles;  // per pass: (radix - 1) factors for each of its sub-transforms
  std::array<Complex, kHalf> split;
  std::array<float, kSize> window;

  InverseTransform() {
    std::size_t at = 0;
    std::size_t n = kHalf;
    for (const auto radix : kRadices) {
      const std::size_t m = n / radix;
      for (std::size_t p = 0; p < m; ++p) {
        for (std::size_t k = 1; k < radix; ++k) twiddles[at++] = unit(static_cast<double>(p * k) / n);
      }
      n = m;
    }
    for (std::size_t k = 0; k < kHalf; ++k) split[k] = unit(static_cast<double>(k) / kSize);
    for (std::size_t i = 0; i < kSize; ++i) {
      // Four overlapping periodic Hann windows sum to 1.5 in squared amplitude.
      window[i] = (0.5f - 0.5f * unit(static_cast<double>(i) / kSize).re) / (1.5f * kSize);
    }
  }

  template <std::size_t Radix>
  static void butterfly(std::array<Complex, Radix>& a) {
    if constexpr (Radix == 2) {
      a = {a[0] + a[1], a[0] - a[1]};
    } else if constexpr (Radix == 3) {
      const Complex sum = a[1] + a[2];
      const Complex mid = a[0] - 0.5f * sum;
      const Complex side = times_i((std::numbers::sqrt3_v<float> / 2.0f) * (a[1] - a[2]));
      a = {a[0] + sum, mid + side, mid - side};
    } else if constexpr (Radix == 4) {
      const Complex t0 = a[0] + a[2], t1 = a[0] - a[2], t2 = a[1] + a[3], t3 = times_i(a[1] - a[3]);
      a = {t0 + t2, t1 + t3, t0 - t2, t1 - t3};
    } else {
      constexpr float c1 = 0.30901699437494742f, c2 = -0.80901699437494742f;
      constexpr float s1 = 0.95105651629515357f, s2 = 0.58778525229247312f;
      const Complex t1 = a[1] + a[4], t2 = a[2] + a[3], t3 = a[1] - a[4], t4 = a[2] - a[3];
      const Complex u1 = a[0] + c1 * t1 + c2 * t2, v1 = times_i(s1 * t3 + s2 * t4);
      const Complex u2 = a[0] + c2 * t1 + c1 * t2, v2 = times_i(s2 * t3 - s1 * t4);
      a = {a[0] + t1 + t2, u1 + v1, u2 + v2, u2 - v2, u1 - v1};
    }
  }

  template <std::size_t Radix>
  static void pass(const Complex* in, Complex* out, std::size_t m, std::size_t stride, const Complex* twiddle) {
    for (std::size_t p = 0; p < m; ++p, twiddle += Radix - 1) {
      for (std::size_t q = 0; q < stride; ++q) {
        std::array<Complex, Radix> a;
        for (std::size_t j = 0; j < Radix; ++j) a[j] = in[q + stride * (p + j * m)];
        butterfly<Radix>(a);
        out[q + stride * Radix * p] = a[0];
        for (std::size_t k = 1; k < Radix; ++k) out[q + stride * (Radix * p + k)] = a[k] * twiddle[k - 1];
      }
    }
  }

  // Unnormalized, with positive exponents; returns whichever of the two arrays holds the result.
  const Complex* run(Complex* data, Complex* scratch) const {
    const Complex* twiddle = twiddles.data();
    std::size_t n = kHalf, stride = 1;
    for (const auto radix : kRadices) {
      const std::size_t m = n / radix;
      switch (radix) {
        case 2: pass<2>(data, scratch, m, stride, twiddle); break;
        case 3: pass<3>(data, scratch, m, stride, twiddle); break;
        case 4: pass<4>(data, scratch, m, stride, twiddle); break;
        default: pass<5>(data, scratch, m, stride, twiddle); break;
      }
      twiddle += (radix - 1) * m;
      n = m;
      stride *= radix;
      std::swap(data, scratch);
    }
    return data;
  }
};

}  // namespace

void VocosIstft::append(std::span<const float> rows, std::vector<float>& output) {
  if (finished_ || rows.size() % kRowSize != 0) {
    throw std::invalid_argument("Pokka Vocos received incomplete spectral rows or a finished stream");
  }

  static const InverseTransform transform;
  std::array<float, kBins> re, im;
  std::array<Complex, kHalf> packed, scratch;
  std::array<float, kSize> samples;
  for (std::size_t row = 0; row < rows.size(); row += kRowSize) {
    const float* magnitude = rows.data() + row;
    const float* phase = magnitude + kBins;
    // Separate loops: GCC vectorizes each of these, and not the three steps in one.
    for (std::size_t i = 0; i < kBins; ++i) re[i] = std::min(std::max(magnitude[i], -12.0f), 6.0f);
    for (std::size_t i = 0; i < kBins; ++i) re[i] = fast_exp(re[i]);
    for (std::size_t i = 0; i < kBins; ++i) {
      float sine, cosine;
      fast_sincos(phase[i], sine, cosine);
      im[i] = re[i] * sine;
      re[i] = re[i] * cosine;
    }
    im[0] = 0.0f;
    im[kHalf] = 0.0f;
    // A real signal of 960 samples is one complex signal of 480: its even samples in the real part, its odd
    // samples in the imaginary part. The two spectra follow from bins k and 480 - k.
    for (std::size_t k = 0; k < kHalf; ++k) {
      const Complex low{re[k], im[k]};
      const Complex high{re[kHalf - k], -im[kHalf - k]};
      packed[k] = (low + high) + times_i((low - high) * transform.split[k]);
    }

    const Complex* time = transform.run(packed.data(), scratch.data());
    for (std::size_t i = 0; i < kHalf; ++i) {
      samples[2 * i] = time[i].re;
      samples[2 * i + 1] = time[i].im;
    }
    const std::size_t before_wrap = kFftSize - head_;
    for (std::size_t i = 0; i < before_wrap; ++i) overlap_[head_ + i] += transform.window[i] * samples[i];
    for (std::size_t i = before_wrap; i < kFftSize; ++i) overlap_[i - before_wrap] += transform.window[i] * samples[i];
    emit_hop(output);
  }
}

void VocosIstft::emit_hop(std::vector<float>& output) {
  const auto first = overlap_.begin() + head_;
  if (skip_ > 0) {
    --skip_;
  } else {
    output.insert(output.end(), first, first + kHopSize);
  }
  std::fill_n(first, kHopSize, 0.0f);
  head_ = (head_ + kHopSize) % kFftSize;
}

void VocosIstft::finish(std::vector<float>& output) {
  if (finished_) return;
  for (std::size_t i = 0; i < kLookaheadHops; ++i) {
    emit_hop(output);
  }
  finished_ = true;
}

void VocosIstft::reset() {
  overlap_.fill(0.0f);
  head_ = 0;
  skip_ = kLookaheadHops;
  finished_ = false;
}

}  // namespace mm_pokka

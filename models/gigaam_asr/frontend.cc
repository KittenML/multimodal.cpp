#include "frontend.h"

#include <algorithm>
#include <bit>
#include <cmath>
#include <numbers>

// One build of the transform per instruction set, picked when the program starts.
#if defined(__x86_64__) && defined(__linux__) && defined(__GNUC__) && !defined(__clang__)
#define MM_GIGAAM_CLONES __attribute__((target_clones("avx512f", "arch=haswell", "default")))
#else
#define MM_GIGAAM_CLONES
#endif

namespace mm_gigaam {
namespace {

constexpr int kLanes = 16;           // frames transformed side by side, one per vector lane
constexpr int kHalf = kFft / 2;      // length of the complex transform
constexpr int kRadices[] = {5, 4, 4, 2};

struct Lanes {
  float v[kLanes];
};
struct Complex {
  Lanes re, im;
};

// Decimation-in-frequency Stockham stages: no bit reversal, and every butterfly works on whole lanes.
MM_GIGAAM_CLONES void transform(Complex* x, Complex* y, const std::array<float, 2>* twiddle) {
  int length = kHalf, stride = 1;
  for (const int radix : kRadices) {
    const int m = length / radix;
    for (int p = 0; p < m; ++p, twiddle += radix - 1) {
      for (int q = 0; q < stride; ++q) {
        const Complex* in[5];
        Complex* out[5];
        for (int j = 0; j < radix; ++j) {
          in[j] = x + q + stride * (p + m * j);
          out[j] = y + q + stride * (radix * p + j);
        }
        for (int l = 0; l < kLanes; ++l) {
          float re[5], im[5];
          if (radix == 5) {
            constexpr float c1 = 0.30901699437494742f, c2 = -0.80901699437494742f;
            constexpr float s1 = 0.95105651629515357f, s2 = 0.58778525229247313f;
            const float ar = in[0]->re.v[l], ai = in[0]->im.v[l];
            const float pr = in[1]->re.v[l] + in[4]->re.v[l], pi = in[1]->im.v[l] + in[4]->im.v[l];
            const float mr = in[1]->re.v[l] - in[4]->re.v[l], mi = in[1]->im.v[l] - in[4]->im.v[l];
            const float rr = in[2]->re.v[l] + in[3]->re.v[l], ri = in[2]->im.v[l] + in[3]->im.v[l];
            const float nr = in[2]->re.v[l] - in[3]->re.v[l], ni = in[2]->im.v[l] - in[3]->im.v[l];
            const float br = ar + c1 * pr + c2 * rr, bi = ai + c1 * pi + c2 * ri;
            const float cr = ar + c2 * pr + c1 * rr, ci = ai + c2 * pi + c1 * ri;
            const float dr = s1 * mi + s2 * ni, di = -(s1 * mr + s2 * nr);
            const float er = s2 * mi - s1 * ni, ei = -(s2 * mr - s1 * nr);
            re[0] = ar + pr + rr, im[0] = ai + pi + ri;
            re[1] = br + dr, im[1] = bi + di;
            re[2] = cr + er, im[2] = ci + ei;
            re[3] = cr - er, im[3] = ci - ei;
            re[4] = br - dr, im[4] = bi - di;
          } else if (radix == 4) {
            const float ar = in[0]->re.v[l] + in[2]->re.v[l], ai = in[0]->im.v[l] + in[2]->im.v[l];
            const float br = in[0]->re.v[l] - in[2]->re.v[l], bi = in[0]->im.v[l] - in[2]->im.v[l];
            const float cr = in[1]->re.v[l] + in[3]->re.v[l], ci = in[1]->im.v[l] + in[3]->im.v[l];
            const float dr = in[1]->im.v[l] - in[3]->im.v[l], di = in[3]->re.v[l] - in[1]->re.v[l];
            re[0] = ar + cr, im[0] = ai + ci;
            re[1] = br + dr, im[1] = bi + di;
            re[2] = ar - cr, im[2] = ai - ci;
            re[3] = br - dr, im[3] = bi - di;
          } else {
            re[0] = in[0]->re.v[l] + in[1]->re.v[l], im[0] = in[0]->im.v[l] + in[1]->im.v[l];
            re[1] = in[0]->re.v[l] - in[1]->re.v[l], im[1] = in[0]->im.v[l] - in[1]->im.v[l];
          }
          out[0]->re.v[l] = re[0], out[0]->im.v[l] = im[0];
          for (int j = 1; j < radix; ++j) {
            const float wr = twiddle[j - 1][0], wi = twiddle[j - 1][1];
            out[j]->re.v[l] = re[j] * wr - im[j] * wi;
            out[j]->im.v[l] = re[j] * wi + im[j] * wr;
          }
        }
      }
    }
    std::swap(x, y);
    length = m;
    stride *= radix;
  }
}

// Natural logarithm of positive normal floats, within one unit in the last place or so of libm's (Cephes' polynomial).
MM_GIGAAM_CLONES void logarithm(float* x, int64_t count) {
  for (int64_t i = 0; i < count; ++i) {
    const uint32_t bits = std::bit_cast<uint32_t>(x[i]) - 0x3f3504f3u;  // so that the mantissa lies in [sqrt(1/2), sqrt(2))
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
    x[i] = m + (p * m * z - 0.5f * z - 2.12194440e-4f * e) + 0.693359375f * e;
  }
}

// Power of the 161 bins of kLanes real windows, from their half-length transform.
MM_GIGAAM_CLONES void power(const Complex* z, const std::array<float, 2>* split, Lanes* out) {
  for (int k = 0; k <= kHalf; ++k) {
    const Complex &a = z[k % kHalf], &b = z[(kHalf - k) % kHalf];
    const float wr = split[k][0], wi = split[k][1];
    for (int l = 0; l < kLanes; ++l) {
      const float er = 0.5f * (a.re.v[l] + b.re.v[l]), ei = 0.5f * (a.im.v[l] - b.im.v[l]);
      const float or_ = 0.5f * (a.im.v[l] + b.im.v[l]), oi = 0.5f * (b.re.v[l] - a.re.v[l]);
      const float re = er + or_ * wr - oi * wi, im = ei + or_ * wi + oi * wr;
      out[k].v[l] = re * re + im * im;
    }
  }
}

MM_GIGAAM_CLONES void accumulate(const Lanes* bins, const float* weights, int count, Lanes& sum) {
  sum = {};
  for (int k = 0; k < count; ++k) {
    for (int l = 0; l < kLanes; ++l) sum.v[l] += bins[k].v[l] * weights[k];
  }
}

}  // namespace

Frontend::Frontend(const float* window, const float* filters) {
  std::copy_n(window, kFft, window_.begin());
  for (int m = 0; m < kMels; ++m) {
    const float* row = filters + static_cast<size_t>(m) * (kFft / 2 + 1);
    int begin = 0, end = kFft / 2 + 1;
    while (begin < end && row[begin] == 0) ++begin;
    while (end > begin && row[end - 1] == 0) --end;
    filters_[m] = {begin, {row + begin, row + end}};
  }
  const auto unit = [](double turns) {
    const double angle = -2 * std::numbers::pi * turns;
    return std::array<float, 2>{static_cast<float>(std::cos(angle)), static_cast<float>(std::sin(angle))};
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

void Frontend::features(const float* pcm, int64_t first, int64_t count, float* out) const {
  static_assert(std::size(kRadices) % 2 == 0, "the transform ends in its first buffer");
  Complex x[kHalf], y[kHalf];
  Lanes bins[kFft / 2 + 1], sum;
  for (int64_t at = 0; at < count; at += kLanes) {
    const int lanes = static_cast<int>(std::min<int64_t>(kLanes, count - at));
    for (int l = 0; l < kLanes; ++l) {
      const float* frame = pcm + (first + at + std::min(l, lanes - 1)) * kHop;  // spare lanes repeat the last frame
      for (int i = 0; i < kHalf; ++i) {
        x[i].re.v[l] = frame[2 * i] * window_[2 * i];
        x[i].im.v[l] = frame[2 * i + 1] * window_[2 * i + 1];
      }
    }
    transform(x, y, twiddles_.data());
    power(x, split_.data(), bins);
    for (int m = 0; m < kMels; ++m) {
      const Filter& filter = filters_[m];
      accumulate(bins + filter.begin, filter.weights.data(), static_cast<int>(filter.weights.size()), sum);
      for (int l = 0; l < lanes; ++l) out[(at + l) * kMels + m] = std::clamp(sum.v[l], 1e-9f, 1e9f);
    }
  }
  logarithm(out, count * kMels);
}

}  // namespace mm_gigaam

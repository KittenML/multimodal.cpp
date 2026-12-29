// Inverse real FFT of n = 2 N points for kLanes spectra at once. The lanes are the innermost loop of every step, so
// the compiler vectorises across spectra on any CPU. One complex FFT of N points does the work (the usual even/odd
// split of a real signal), as a Stockham autosort FFT: radix 4, then the odd primes up to 23 (736 = 32 * 23).
#pragma once

#include <cmath>
#include <cstdint>
#include <stdexcept>
#include <utility>
#include <vector>

namespace mm_zonos3 {

class InverseRfft {
 public:
  static constexpr int kLanes = 16;
  static constexpr int kMaxRadix = 23;

  struct Result {
    const float *even, *odd;  // [N][kLanes]: sample 2j of lane b is even[j * kLanes + b], sample 2j + 1 is odd[..]
  };

  void init(int n) {
    half_ = n / 2;
    const double pi = std::acos(-1.0);
    for (int k = 0; k < half_; ++k) {
      root_re_.push_back(static_cast<float>(std::cos(2 * pi * k / half_)));
      root_im_.push_back(static_cast<float>(std::sin(2 * pi * k / half_)));
      split_re_.push_back(static_cast<float>(std::cos(2 * pi * k / n)));
      split_im_.push_back(static_cast<float>(std::sin(2 * pi * k / n)));
    }
    for (int left = half_, p = 4; left > 1; left /= p) {
      while (left % p) p = p == 4 ? 3 : p + 2;
      if (p > kMaxRadix || n % 2) throw std::invalid_argument("InverseRfft: unsupported size");
      radix_.push_back(p);
    }
  }

  // Lane b's spectrum is re[b * (N + 1) + k], im[..] for k in [0, N]; the imaginary parts of bins 0 and N are taken
  // as zero. The result is numpy.fft.irfft (scaled by 1 / n) and lives in `work` until the next call.
  Result run(const float* re, const float* im, std::vector<float>& work) const {
    constexpr int L = kLanes;
    const int N = half_;
    work.resize(static_cast<size_t>(4 * N * L));
    float *xr = work.data(), *xi = xr + N * L, *yr = xi + N * L, *yi = yr + N * L;
    // Z[k] = E[k] + i O[k], the spectra of the even and odd samples
    for (int k = 0; k < N; ++k) {
      const float c = split_re_[static_cast<size_t>(k)], s = split_im_[static_cast<size_t>(k)];
      for (int b = 0; b < L; ++b) {
        const int64_t col = static_cast<int64_t>(b) * (N + 1);
        const float ar = re[col + k], ai = k ? im[col + k] : 0.0f;
        const float br = re[col + N - k], bi = k ? -im[col + N - k] : 0.0f;  // conj(X[N - k])
        const float er = 0.5f * (ar + br), ei = 0.5f * (ai + bi);
        const float dr = 0.5f * (ar - br), di = 0.5f * (ai - bi);
        xr[k * L + b] = er - (dr * s + di * c);
        xi[k * L + b] = ei + (dr * c - di * s);
      }
    }
    // n values at stride s: butterfly p of them m = n / p apart, twiddle, and write them in order for the next pass
    for (int n = N, s = 1, pass = 0; n > 1; ++pass) {
      const int p = radix_[static_cast<size_t>(pass)], m = n / p;
      const int in_step = s * m * L, out_step = s * L;
      for (int q = 0; q < s; ++q)
        for (int j = 0; j < m; ++j) {
          const int in = (q + s * j) * L, out = (q + s * p * j) * L;
          if (p == 4)
            radix4(xr + in, xi + in, in_step, yr + out, yi + out, out_step);
          else
            odd(p, xr + in, xi + in, in_step, yr + out, yi + out, out_step);
          for (int t = 1; j && t < p; ++t) {  // times exp(2 pi i j t / n); j t s < N
            const float c = root_re_[static_cast<size_t>(j * t * s)], w = root_im_[static_cast<size_t>(j * t * s)];
            float *r = yr + out + t * out_step, *i = yi + out + t * out_step;
            for (int b = 0; b < L; ++b) {
              const float a = r[b];
              r[b] = a * c - i[b] * w;
              i[b] = a * w + i[b] * c;
            }
          }
        }
      std::swap(xr, yr);
      std::swap(xi, yi);
      n = m;
      s *= p;
    }
    const float scale = 1.0f / static_cast<float>(N);
    for (int k = 0; k < N * L; ++k) {
      xr[k] *= scale;
      xi[k] *= scale;
    }
    return {xr, xi};
  }

 private:
  static void radix4(const float* ar, const float* ai, int in, float* br, float* bi, int out) {
    for (int l = 0; l < kLanes; ++l) {
      const float t0r = ar[l] + ar[2 * in + l], t0i = ai[l] + ai[2 * in + l];
      const float t1r = ar[l] - ar[2 * in + l], t1i = ai[l] - ai[2 * in + l];
      const float t2r = ar[in + l] + ar[3 * in + l], t2i = ai[in + l] + ai[3 * in + l];
      const float t3r = ar[in + l] - ar[3 * in + l], t3i = ai[in + l] - ai[3 * in + l];
      br[l] = t0r + t2r;
      bi[l] = t0i + t2i;
      br[out + l] = t1r - t3i;
      bi[out + l] = t1i + t3r;
      br[2 * out + l] = t0r - t2r;
      bi[2 * out + l] = t0i - t2i;
      br[3 * out + l] = t1r + t3i;
      bi[3 * out + l] = t1i - t3r;
    }
  }

  // An odd prime p. Inputs r and p - r share a cosine and have opposite sines, so their sum and difference cost a
  // quarter of the plain p x p complex DFT.
  void odd(int p, const float* ar, const float* ai, int in, float* br, float* bi, int out) const {
    constexpr int L = kLanes, H = kMaxRadix / 2;
    const int h = p / 2;
    float sr[H][L], si[H][L], dr[H][L], di[H][L];
    for (int r = 1; r <= h; ++r)
      for (int l = 0; l < L; ++l) {
        sr[r - 1][l] = ar[r * in + l] + ar[(p - r) * in + l];
        si[r - 1][l] = ai[r * in + l] + ai[(p - r) * in + l];
        dr[r - 1][l] = ar[r * in + l] - ar[(p - r) * in + l];
        di[r - 1][l] = ai[r * in + l] - ai[(p - r) * in + l];
      }
    for (int l = 0; l < L; ++l) {
      float re = ar[l], im = ai[l];
      for (int r = 0; r < h; ++r) {
        re += sr[r][l];
        im += si[r][l];
      }
      br[l] = re;
      bi[l] = im;
    }
    for (int t = 1; t <= h; ++t) {
      float cr[L], ci[L], er[L] = {}, ei[L] = {};
      for (int l = 0; l < L; ++l) {
        cr[l] = ar[l];
        ci[l] = ai[l];
      }
      for (int r = 1; r <= h; ++r) {
        const size_t k = static_cast<size_t>(r * t % p * (half_ / p));
        const float c = root_re_[k], s = root_im_[k];
        for (int l = 0; l < L; ++l) {
          cr[l] += c * sr[r - 1][l];
          ci[l] += c * si[r - 1][l];
          er[l] += s * dr[r - 1][l];
          ei[l] += s * di[r - 1][l];
        }
      }
      for (int l = 0; l < L; ++l) {
        br[t * out + l] = cr[l] - ei[l];
        bi[t * out + l] = ci[l] + er[l];
        br[(p - t) * out + l] = cr[l] + ei[l];
        bi[(p - t) * out + l] = ci[l] - er[l];
      }
    }
  }

  int half_ = 0;
  std::vector<int> radix_;
  std::vector<float> root_re_, root_im_, split_re_, split_im_;  // exp(2 pi i k / N) and exp(2 pi i k / n)
};

}  // namespace mm_zonos3

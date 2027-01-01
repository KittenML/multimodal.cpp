// SPDX-License-Identifier: Apache-2.0
// Host kernels: the few element-wise and dot-product loops ggml's CPU backend runs one value at a time (or not at all).
// AVX2 + FMA on x86-64 (picked at run time), NEON on arm64, plain C++ elsewhere.
#pragma once

#include "vc/platform/cpu_features.h"

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <algorithm>
#include <atomic>
#include <vector>

#if defined(__x86_64__) || defined(_M_X64)
#include <immintrin.h>
#define TA_X86 1
#if defined(__GNUC__) || defined(__clang__)  // clang-cl has no __GNUC__
#define TA_AVX2 __attribute__((target("avx2,fma")))
#define TA_AVX512 __attribute__((target("avx512f")))
#else
#define TA_AVX2
#define TA_AVX512
#endif
#elif defined(__aarch64__) || defined(_M_ARM64)
#include <arm_neon.h>
#define TA_NEON 1
#ifdef __APPLE__
#include <TargetConditionals.h>
#if TARGET_OS_OSX
#include <sys/sysctl.h>
#define TA_SME 1
#endif
#endif
#endif

namespace tinyasr {

inline bool has_avx2() {
  static const bool yes = vc::platform::cpu_features().avx2 && vc::platform::cpu_features().fma;
  return yes;
}

// f(x) = a * softplus(b * x - s) - 0.08 * x - c: Swoosh (a = b = 1) and Swash (a = 1/4, b = 4).
struct Swoosh {
  float a, b, s, c;
};
constexpr Swoosh kSwooshL{1.f, 1.f, 4.f, 0.035f};
constexpr Swoosh kSwooshR{1.f, 1.f, 1.f, 0.3132617f};
constexpr Swoosh kSwash{0.25f, 4.f, 1.f, 0.07831542f};

inline float swoosh_one(float x, const Swoosh& f) {
  const float y = f.b * x - f.s;
  return f.a * ((y > 0 ? y : 0) + std::log1p(std::exp(-std::fabs(y)))) - 0.08f * x - f.c;
}

// softplus(y) = max(y, 0) + log(1 + e^-|y|). e^z is 2^n * a degree 6 polynomial of the rest; log(1 + u), u in (0, 1],
// is 2 atanh(u / (2 + u)), whose series in s = u / (2 + u) <= 1/3 is below 1e-7 after s^11. sigmoid(x) is
// 1 / (1 + e^-x) and tanh(x) is 2 sigmoid(2x) - 1.
#ifdef TA_X86
TA_AVX2 inline __m256 exp8(__m256 z) {  // z in [-87, 87]
  const __m256 n = _mm256_round_ps(_mm256_mul_ps(z, _mm256_set1_ps(1.44269504f)), _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
  __m256 r = _mm256_fnmadd_ps(n, _mm256_set1_ps(0.693359375f), z);
  r = _mm256_fnmadd_ps(n, _mm256_set1_ps(-2.12194440e-4f), r);
  __m256 p = _mm256_set1_ps(1.f / 720);
  for (const float k : {1.f / 120, 1.f / 24, 1.f / 6, 0.5f, 1.f, 1.f}) p = _mm256_fmadd_ps(p, r, _mm256_set1_ps(k));
  const __m256i two_n = _mm256_slli_epi32(_mm256_add_epi32(_mm256_cvtps_epi32(n), _mm256_set1_epi32(127)), 23);
  return _mm256_mul_ps(p, _mm256_castsi256_ps(two_n));
}

TA_AVX2 inline __m256 softplus8(__m256 y) {
  const __m256 sign = _mm256_set1_ps(-0.f);
  const __m256 u = exp8(_mm256_max_ps(_mm256_or_ps(y, sign), _mm256_set1_ps(-87.f)));  // e^-|y|
  const __m256 s = _mm256_div_ps(u, _mm256_add_ps(u, _mm256_set1_ps(2.f)));
  const __m256 s2 = _mm256_mul_ps(s, s);
  __m256 q = _mm256_set1_ps(1.f / 11);
  for (const float k : {1.f / 9, 1.f / 7, 1.f / 5, 1.f / 3, 1.f}) q = _mm256_fmadd_ps(q, s2, _mm256_set1_ps(k));
  return _mm256_add_ps(_mm256_max_ps(y, _mm256_setzero_ps()), _mm256_mul_ps(_mm256_add_ps(s, s), q));
}

TA_AVX2 inline __m256 sigmoid8(__m256 x) {
  const __m256 z = _mm256_min_ps(_mm256_max_ps(_mm256_sub_ps(_mm256_setzero_ps(), x), _mm256_set1_ps(-87.f)), _mm256_set1_ps(87.f));
  return _mm256_div_ps(_mm256_set1_ps(1.f), _mm256_add_ps(_mm256_set1_ps(1.f), exp8(z)));
}

// swoosh16 below on 64 floats: the same polynomials, with scalef for the 2^floor(t).
TA_AVX512 inline size_t swoosh_avx512(const float* x, float* out, size_t n, const Swoosh& f) {
  const __m512 b = _mm512_set1_ps(f.b), ns = _mm512_set1_ps(-f.s), a = _mm512_set1_ps(f.a), nc = _mm512_set1_ps(-f.c);
  size_t i = 0;
  for (; i + 64 <= n; i += 64) {
    __m512 v[4], y[4], e[4], fr[4], t[4], q[4];
#pragma GCC unroll 4
    for (int j = 0; j < 4; ++j) {
      v[j] = _mm512_loadu_ps(x + i + 16 * j);
      y[j] = _mm512_fmadd_ps(v[j], b, ns);
      t[j] = _mm512_max_ps(_mm512_mul_ps(_mm512_abs_ps(y[j]), _mm512_set1_ps(-1.44269504f)), _mm512_set1_ps(-126.f));
      fr[j] = _mm512_sub_ps(t[j], _mm512_roundscale_ps(t[j], _MM_FROUND_TO_NEG_INF | _MM_FROUND_NO_EXC));
      e[j] = _mm512_set1_ps(0.001333355f);
    }
#pragma GCC unroll 5
    for (const float k : {0.009618129f, 0.05550411f, 0.2402265f, 0.6931472f, 1.f}) {
#pragma GCC unroll 4
      for (int j = 0; j < 4; ++j) e[j] = _mm512_fmadd_ps(e[j], fr[j], _mm512_set1_ps(k));
    }
#pragma GCC unroll 4
    for (int j = 0; j < 4; ++j) {
      e[j] = _mm512_scalef_ps(e[j], t[j]);
      q[j] = _mm512_set1_ps(-0.0064526126f);
    }
#pragma GCC unroll 7
    for (const float k : {0.03608452f, -0.09532249f, 0.16764785f, -0.24073076f, 0.33179826f, -0.49987406f, 0.9999964f}) {
#pragma GCC unroll 4
      for (int j = 0; j < 4; ++j) q[j] = _mm512_fmadd_ps(q[j], e[j], _mm512_set1_ps(k));
    }
#pragma GCC unroll 4
    for (int j = 0; j < 4; ++j) {
      const __m512 sp = _mm512_fmadd_ps(e[j], q[j], _mm512_max_ps(y[j], _mm512_setzero_ps()));
      _mm512_storeu_ps(out + i + 16 * j, _mm512_fnmadd_ps(v[j], _mm512_set1_ps(0.08f), _mm512_fmadd_ps(sp, a, nc)));
    }
  }
  return i;
}

TA_AVX2 inline size_t swoosh_avx2(const float* x, float* out, size_t n, const Swoosh& f) {
  const __m256 a = _mm256_set1_ps(f.a), b = _mm256_set1_ps(f.b), s = _mm256_set1_ps(f.s), c = _mm256_set1_ps(f.c);
  size_t i = 0;
  for (; i + 8 <= n; i += 8) {
    const __m256 v = _mm256_loadu_ps(x + i);
    const __m256 sp = softplus8(_mm256_fmsub_ps(b, v, s));
    _mm256_storeu_ps(out + i, _mm256_sub_ps(_mm256_fmsub_ps(a, sp, _mm256_mul_ps(_mm256_set1_ps(0.08f), v)), c));
  }
  return i;
}

TA_AVX2 inline size_t mul_gate_avx2(const float* a, const float* b, float* out, size_t n, bool tanh) {
  const __m256 k = _mm256_set1_ps(tanh ? 2.f : 1.f), m = _mm256_set1_ps(tanh ? 2.f : 1.f), s = _mm256_set1_ps(tanh ? 1.f : 0.f);
  size_t i = 0;
  for (; i + 8 <= n; i += 8) {
    const __m256 g = _mm256_fmsub_ps(m, sigmoid8(_mm256_mul_ps(k, _mm256_loadu_ps(b + i))), s);
    _mm256_storeu_ps(out + i, _mm256_mul_ps(_mm256_loadu_ps(a + i), g));
  }
  return i;
}

TA_AVX2 inline float dot_avx2(const float* a, const float* b, size_t n) {
  __m256 s0 = _mm256_setzero_ps(), s1 = s0, s2 = s0, s3 = s0;
  size_t i = 0;
  for (; i + 32 <= n; i += 32) {
    s0 = _mm256_fmadd_ps(_mm256_loadu_ps(a + i), _mm256_loadu_ps(b + i), s0);
    s1 = _mm256_fmadd_ps(_mm256_loadu_ps(a + i + 8), _mm256_loadu_ps(b + i + 8), s1);
    s2 = _mm256_fmadd_ps(_mm256_loadu_ps(a + i + 16), _mm256_loadu_ps(b + i + 16), s2);
    s3 = _mm256_fmadd_ps(_mm256_loadu_ps(a + i + 24), _mm256_loadu_ps(b + i + 24), s3);
  }
  for (; i + 8 <= n; i += 8) s0 = _mm256_fmadd_ps(_mm256_loadu_ps(a + i), _mm256_loadu_ps(b + i), s0);
  const __m256 s = _mm256_add_ps(_mm256_add_ps(s0, s1), _mm256_add_ps(s2, s3));
  __m128 h = _mm_add_ps(_mm256_castps256_ps128(s), _mm256_extractf128_ps(s, 1));
  h = _mm_add_ps(h, _mm_movehl_ps(h, h));
  float out = _mm_cvtss_f32(_mm_add_ss(h, _mm_shuffle_ps(h, h, 1)));
  for (; i < n; ++i) out += a[i] * b[i];
  return out;
}

// One LSTM cell from its gate inputs g = [i, f, g, o]: c = sig(f) c + sig(i) tanh(g), h = sig(o) tanh(c).
TA_AVX2 inline size_t lstm_cell_avx2(const float* g, float* c, float* h, size_t n) {
  const __m256 two = _mm256_set1_ps(2.f), one = _mm256_set1_ps(1.f);
  size_t j = 0;
  for (; j + 8 <= n; j += 8) {
    const __m256 z = _mm256_loadu_ps(g + 2 * n + j);
    const __m256 cand = _mm256_fmsub_ps(two, sigmoid8(_mm256_add_ps(z, z)), one);
    const __m256 cell = _mm256_fmadd_ps(sigmoid8(_mm256_loadu_ps(g + n + j)), _mm256_loadu_ps(c + j),
                                        _mm256_mul_ps(sigmoid8(_mm256_loadu_ps(g + j)), cand));
    _mm256_storeu_ps(c + j, cell);
    const __m256 t = _mm256_fmsub_ps(two, sigmoid8(_mm256_add_ps(cell, cell)), one);
    _mm256_storeu_ps(h + j, _mm256_mul_ps(sigmoid8(_mm256_loadu_ps(g + 3 * n + j)), t));
  }
  return j;
}

TA_AVX2 inline size_t tanh_add_avx2(const float* a, const float* b, float* out, size_t n) {
  size_t i = 0;
  const __m256 two = _mm256_set1_ps(2.f);
  for (; i + 8 <= n; i += 8) {
    const __m256 x = _mm256_add_ps(_mm256_loadu_ps(a + i), _mm256_loadu_ps(b + i));
    _mm256_storeu_ps(out + i, _mm256_fmsub_ps(two, sigmoid8(_mm256_add_ps(x, x)), _mm256_set1_ps(1.f)));
  }
  return i;
}

TA_AVX2 inline size_t exp_sum_avx2(const float* x, size_t n, float max, float* sum) {
  __m256 s = _mm256_setzero_ps();
  const __m256 m = _mm256_set1_ps(max), lo = _mm256_set1_ps(-87.f);
  size_t i = 0;
  for (; i + 8 <= n; i += 8) s = _mm256_add_ps(s, exp8(_mm256_max_ps(_mm256_sub_ps(_mm256_loadu_ps(x + i), m), lo)));
  __m128 h = _mm_add_ps(_mm256_castps256_ps128(s), _mm256_extractf128_ps(s, 1));
  h = _mm_add_ps(h, _mm_movehl_ps(h, h));
  *sum = _mm_cvtss_f32(_mm_add_ss(h, _mm_shuffle_ps(h, h, 1)));
  return i;
}

TA_AVX2 inline size_t sq_sum_avx2(const float* x, const float* b, size_t n, float* sum) {
  __m256 a[4] = {_mm256_setzero_ps(), _mm256_setzero_ps(), _mm256_setzero_ps(), _mm256_setzero_ps()};
  size_t i = 0;
  for (; i + 32 <= n; i += 32) {
    for (size_t j = 0; j < 4; ++j) {
      __m256 v = _mm256_loadu_ps(x + i + 8 * j);
      if (b) v = _mm256_sub_ps(v, _mm256_loadu_ps(b + i + 8 * j));
      a[j] = _mm256_fmadd_ps(v, v, a[j]);
    }
  }
  const __m256 s = _mm256_add_ps(_mm256_add_ps(a[0], a[1]), _mm256_add_ps(a[2], a[3]));
  __m128 h = _mm_add_ps(_mm256_castps256_ps128(s), _mm256_extractf128_ps(s, 1));
  h = _mm_add_ps(h, _mm_movehl_ps(h, h));
  *sum = _mm_cvtss_f32(_mm_add_ss(h, _mm_shuffle_ps(h, h, 1)));
  return i;
}

TA_AVX2 inline size_t mix_avx2(const float* c, const float* rows, size_t stride, size_t m, float* out, size_t n, bool add) {
  size_t j = 0;
  for (; j + 64 <= n; j += 64) {  // eight independent sums, so both FMA ports stay busy
    __m256 s[8];
    for (int k = 0; k < 8; ++k) s[k] = add ? _mm256_loadu_ps(out + j + 8 * k) : _mm256_setzero_ps();
    for (size_t d = 0; d < m; ++d) {
      const __m256 x = _mm256_set1_ps(c[d]);
      for (int k = 0; k < 8; ++k) s[k] = _mm256_fmadd_ps(x, _mm256_loadu_ps(rows + d * stride + j + 8 * k), s[k]);
    }
    for (int k = 0; k < 8; ++k) _mm256_storeu_ps(out + j + 8 * k, s[k]);
  }
  for (; j + 8 <= n; j += 8) {
    __m256 s = add ? _mm256_loadu_ps(out + j) : _mm256_setzero_ps();
    for (size_t d = 0; d < m; ++d) s = _mm256_fmadd_ps(_mm256_set1_ps(c[d]), _mm256_loadu_ps(rows + d * stride + j), s);
    _mm256_storeu_ps(out + j, s);
  }
  return j;
}
#endif

#ifdef TA_NEON
inline float32x4_t exp4(float32x4_t z) {
  const float32x4_t n = vrndnq_f32(vmulq_n_f32(z, 1.44269504f));
  float32x4_t r = vfmsq_n_f32(z, n, 0.693359375f);
  r = vfmsq_n_f32(r, n, -2.12194440e-4f);
  float32x4_t p = vdupq_n_f32(1.f / 720);
  for (const float k : {1.f / 120, 1.f / 24, 1.f / 6, 0.5f, 1.f, 1.f}) p = vfmaq_f32(vdupq_n_f32(k), p, r);
  const int32x4_t two_n = vshlq_n_s32(vaddq_s32(vcvtq_s32_f32(n), vdupq_n_s32(127)), 23);
  return vmulq_f32(p, vreinterpretq_f32_s32(two_n));
}

inline float32x4_t softplus4(float32x4_t y) {
  const float32x4_t u = exp4(vmaxq_f32(vnegq_f32(vabsq_f32(y)), vdupq_n_f32(-87.f)));
  const float32x4_t s = vdivq_f32(u, vaddq_f32(u, vdupq_n_f32(2.f)));
  const float32x4_t s2 = vmulq_f32(s, s);
  float32x4_t q = vdupq_n_f32(1.f / 11);
  for (const float k : {1.f / 9, 1.f / 7, 1.f / 5, 1.f / 3, 1.f}) q = vfmaq_f32(vdupq_n_f32(k), q, s2);
  return vfmaq_f32(vmaxq_f32(y, vdupq_n_f32(0.f)), vaddq_f32(s, s), q);
}

// swoosh of 16 floats without the division: softplus(y) = max(y, 0) + log(1 + e), e = e^-|y| = 2^t, t = -|y| log2 e,
// with 2^frac(t) a degree 5 polynomial and log(1 + e) on [0, 1] a degree 7 one (both from dkaraush/tinyasr,
// src/kernels.rs swoosh_affine4; error below 1e-6). Four vectors at once keep the FMA pipes busy.
inline void swoosh16(const float* x, float* out, const Swoosh& f) {
  float32x4_t v[4], y[4], e[4], fr[4], whole[4], q[4];
#pragma GCC unroll 4
  for (int j = 0; j < 4; ++j) {
    v[j] = vld1q_f32(x + 4 * j);
    y[j] = vfmaq_n_f32(vdupq_n_f32(-f.s), v[j], f.b);
    const float32x4_t t = vmaxq_f32(vmulq_n_f32(vabsq_f32(y[j]), -1.44269504f), vdupq_n_f32(-126.f));
    whole[j] = vrndmq_f32(t);
    fr[j] = vsubq_f32(t, whole[j]);
    e[j] = vdupq_n_f32(0.001333355f);
  }
#pragma GCC unroll 5
  for (const float k : {0.009618129f, 0.05550411f, 0.2402265f, 0.6931472f, 1.f}) {
#pragma GCC unroll 4
    for (int j = 0; j < 4; ++j) e[j] = vfmaq_f32(vdupq_n_f32(k), e[j], fr[j]);
  }
#pragma GCC unroll 4
  for (int j = 0; j < 4; ++j) {
    const int32x4_t two_t = vshlq_n_s32(vaddq_s32(vcvtq_s32_f32(whole[j]), vdupq_n_s32(127)), 23);
    e[j] = vmulq_f32(e[j], vreinterpretq_f32_s32(two_t));
    q[j] = vdupq_n_f32(-0.0064526126f);
  }
#pragma GCC unroll 7
  for (const float k : {0.03608452f, -0.09532249f, 0.16764785f, -0.24073076f, 0.33179826f, -0.49987406f, 0.9999964f}) {
#pragma GCC unroll 4
    for (int j = 0; j < 4; ++j) q[j] = vfmaq_f32(vdupq_n_f32(k), q[j], e[j]);
  }
#pragma GCC unroll 4
  for (int j = 0; j < 4; ++j) {
    const float32x4_t sp = vfmaq_f32(vmaxq_f32(y[j], vdupq_n_f32(0.f)), e[j], q[j]);
    vst1q_f32(out + 4 * j, vfmsq_n_f32(vfmaq_n_f32(vdupq_n_f32(-f.c), sp, f.a), v[j], 0.08f));
  }
}

inline float32x4_t sigmoid4(float32x4_t x) {
  const float32x4_t z = vminq_f32(vmaxq_f32(vnegq_f32(x), vdupq_n_f32(-87.f)), vdupq_n_f32(87.f));
  return vdivq_f32(vdupq_n_f32(1.f), vaddq_f32(vdupq_n_f32(1.f), exp4(z)));
}
#endif

// out[i] = f(x[i]); x may be out.
inline void swoosh(const float* x, float* out, size_t n, const Swoosh& f) {
  size_t i = 0;
#ifdef TA_X86
  static const bool avx512 = vc::platform::cpu_features().avx512f;
  if (avx512) i = swoosh_avx512(x, out, n, f);
  if (has_avx2()) i += swoosh_avx2(x + i, out + i, n - i, f);
#endif
#ifdef TA_NEON
  for (; i + 16 <= n; i += 16) swoosh16(x + i, out + i, f);
  for (; i + 4 <= n; i += 4) {
    const float32x4_t v = vld1q_f32(x + i);
    const float32x4_t sp = softplus4(vsubq_f32(vmulq_n_f32(v, f.b), vdupq_n_f32(f.s)));
    vst1q_f32(out + i, vsubq_f32(vfmsq_n_f32(vmulq_n_f32(sp, f.a), v, 0.08f), vdupq_n_f32(f.c)));
  }
#endif
  for (; i < n; ++i) out[i] = swoosh_one(x[i], f);
}

// x[i] = e^x[i] / sum, in place, for ARM: ggml's NEON softmax adds every vector of four into a double inside the loop.
// (On x86 ggml's AVX-512 one is faster than an AVX2 version of this.)
inline void softmax(float* x, size_t n) {
  float max = x[0], sum = 0;
  size_t i = 0;
#ifdef TA_NEON
  // by vector: the scalar scan is a chain of compares (GCC keeps it scalar) and cost more than the exponentials
  float32x4_t top = vdupq_n_f32(max);
  for (; i + 4 <= n; i += 4) top = vmaxq_f32(top, vld1q_f32(x + i));
  max = vmaxvq_f32(top);
#endif
  for (; i < n; ++i) max = x[i] > max ? x[i] : max;
  i = 0;
#ifdef TA_NEON
  float32x4_t a[4] = {vdupq_n_f32(0.f), vdupq_n_f32(0.f), vdupq_n_f32(0.f), vdupq_n_f32(0.f)};
  for (; i + 16 <= n; i += 16) {
#pragma GCC unroll 4
    for (size_t j = 0; j < 4; ++j) {
      const float32x4_t e = exp4(vmaxq_f32(vsubq_f32(vld1q_f32(x + i + 4 * j), vdupq_n_f32(max)), vdupq_n_f32(-87.f)));
      vst1q_f32(x + i + 4 * j, e);
      a[j] = vaddq_f32(a[j], e);
    }
  }
  sum = vaddvq_f32(vaddq_f32(vaddq_f32(a[0], a[1]), vaddq_f32(a[2], a[3])));
#endif
  for (; i < n; ++i) {
    x[i] = std::exp(x[i] - max);
    sum += x[i];
  }
  const float scale = 1.f / sum;
  for (size_t k = 0; k < n; ++k) x[k] *= scale;
}

// sum (x[i] - b[i])^2 in float; b may be null.
inline float sq_sum(const float* x, const float* b, size_t n) {
  size_t i = 0;
  float sum = 0;
#ifdef TA_X86
  if (has_avx2()) i = sq_sum_avx2(x, b, n, &sum);
#endif
#ifdef TA_NEON
  float32x4_t a[4] = {vdupq_n_f32(0.f), vdupq_n_f32(0.f), vdupq_n_f32(0.f), vdupq_n_f32(0.f)};
  for (; i + 16 <= n; i += 16) {
#pragma GCC unroll 4
    for (size_t j = 0; j < 4; ++j) {
      float32x4_t v = vld1q_f32(x + i + 4 * j);
      if (b) v = vsubq_f32(v, vld1q_f32(b + i + 4 * j));
      a[j] = vfmaq_f32(a[j], v, v);
    }
  }
  sum = vaddvq_f32(vaddq_f32(vaddq_f32(a[0], a[1]), vaddq_f32(a[2], a[3])));
#endif
  for (; i < n; ++i) {
    const float v = b ? x[i] - b[i] : x[i];
    sum += v * v;
  }
  return sum;
}

// out[i] = a[i] * tanh(b[i]) or a[i] * sigmoid(b[i]).
inline void mul_gate(const float* a, const float* b, float* out, size_t n, bool tanh) {
  size_t i = 0;
#ifdef TA_X86
  if (has_avx2()) i = mul_gate_avx2(a, b, out, n, tanh);
#endif
#ifdef TA_NEON
  for (; i + 4 <= n; i += 4) {
    const float32x4_t g = tanh ? vsubq_f32(vmulq_n_f32(sigmoid4(vmulq_n_f32(vld1q_f32(b + i), 2.f)), 2.f), vdupq_n_f32(1.f))
                               : sigmoid4(vld1q_f32(b + i));
    vst1q_f32(out + i, vmulq_f32(vld1q_f32(a + i), g));
  }
#endif
  for (; i < n; ++i) out[i] = a[i] * (tanh ? std::tanh(b[i]) : 1.f / (1.f + std::exp(-b[i])));
}

// out[j] = (add ? out[j] : 0) + sum over d < m of c[d] * rows[d * stride + j], j < n: one query against many keys, the
// keys stored component by component so that no horizontal sums are needed.
inline void mix(const float* c, const float* rows, size_t stride, size_t m, float* out, size_t n, bool add) {
  size_t j = 0;
#ifdef TA_X86
  if (has_avx2()) j = mix_avx2(c, rows, stride, m, out, n, add);
#endif
#ifdef TA_NEON
  for (; j + 32 <= n; j += 32) {
    float32x4_t s[8];
    for (int k = 0; k < 8; ++k) s[k] = add ? vld1q_f32(out + j + 4 * k) : vdupq_n_f32(0);
    for (size_t d = 0; d < m; ++d) {
      for (int k = 0; k < 8; ++k) s[k] = vfmaq_n_f32(s[k], vld1q_f32(rows + d * stride + j + 4 * k), c[d]);
    }
    for (int k = 0; k < 8; ++k) vst1q_f32(out + j + 4 * k, s[k]);
  }
#endif
  for (; j < n; ++j) {
    float v = add ? out[j] : 0.f;
    for (size_t d = 0; d < m; ++d) v += c[d] * rows[d * stride + j];
    out[j] = v;
  }
}

inline float dot(const float* a, const float* b, size_t n) {
#ifdef TA_X86
  if (has_avx2()) return dot_avx2(a, b, n);
#endif
  size_t i = 0;
  float out = 0;
#ifdef TA_NEON
  float32x4_t s0 = vdupq_n_f32(0), s1 = s0, s2 = s0, s3 = s0;
  for (; i + 16 <= n; i += 16) {
    s0 = vfmaq_f32(s0, vld1q_f32(a + i), vld1q_f32(b + i));
    s1 = vfmaq_f32(s1, vld1q_f32(a + i + 4), vld1q_f32(b + i + 4));
    s2 = vfmaq_f32(s2, vld1q_f32(a + i + 8), vld1q_f32(b + i + 8));
    s3 = vfmaq_f32(s3, vld1q_f32(a + i + 12), vld1q_f32(b + i + 12));
  }
  out = vaddvq_f32(vaddq_f32(vaddq_f32(s0, s1), vaddq_f32(s2, s3)));
#endif
  for (; i < n; ++i) out += a[i] * b[i];
  return out;
}

// out[r] = w[r] . x for four rows.
inline void tanh_add(const float* a, const float* b, float* out, size_t n) {
  size_t i = 0;
#ifdef TA_X86
  if (has_avx2()) i = tanh_add_avx2(a, b, out, n);
#endif
#ifdef TA_NEON
  for (; i + 4 <= n; i += 4) {
    const float32x4_t x = vaddq_f32(vld1q_f32(a + i), vld1q_f32(b + i));
    vst1q_f32(out + i, vsubq_f32(vmulq_n_f32(sigmoid4(vaddq_f32(x, x)), 2.f), vdupq_n_f32(1.f)));
  }
#endif
  for (; i < n; ++i) out[i] = std::tanh(a[i] + b[i]);
}

// sum of exp(x[i] - max), x[i] <= max.
inline float exp_sum(const float* x, size_t n, float max) {
  size_t i = 0;
  float sum = 0;
#ifdef TA_X86
  if (has_avx2()) i = exp_sum_avx2(x, n, max, &sum);
#endif
#ifdef TA_NEON
  float32x4_t s = vdupq_n_f32(0);
  for (; i + 4 <= n; i += 4) s = vaddq_f32(s, exp4(vmaxq_f32(vsubq_f32(vld1q_f32(x + i), vdupq_n_f32(max)), vdupq_n_f32(-87.f))));
  sum = vaddvq_f32(s);
#endif
  for (; i < n; ++i) sum += std::exp(x[i] - max);
  return sum;
}

inline void lstm_cell(const float* g, float* c, float* h, size_t n) {
  size_t j = 0;
#ifdef TA_X86
  if (has_avx2()) j = lstm_cell_avx2(g, c, h, n);
#endif
#ifdef TA_NEON
  const float32x4_t one = vdupq_n_f32(1.f), two = vdupq_n_f32(2.f);
  for (; j + 4 <= n; j += 4) {
    const float32x4_t z = vld1q_f32(g + 2 * n + j);
    const float32x4_t cand = vfmaq_f32(vnegq_f32(one), two, sigmoid4(vaddq_f32(z, z)));  // tanh(z) = 2 sig(2z) - 1
    const float32x4_t cell = vfmaq_f32(vmulq_f32(sigmoid4(vld1q_f32(g + j)), cand), sigmoid4(vld1q_f32(g + n + j)), vld1q_f32(c + j));
    vst1q_f32(c + j, cell);
    const float32x4_t t = vfmaq_f32(vnegq_f32(one), two, sigmoid4(vaddq_f32(cell, cell)));
    vst1q_f32(h + j, vmulq_f32(sigmoid4(vld1q_f32(g + 3 * n + j)), t));
  }
#endif
  const auto sig = [](float x) { return 1.f / (1.f + std::exp(-x)); };
  for (; j < n; ++j) {
    c[j] = sig(g[n + j]) * c[j] + sig(g[j]) * std::tanh(g[2 * n + j]);
    h[j] = sig(g[3 * n + j]) * std::tanh(c[j]);
  }
}

// out[c] = sum_i w[i][c] * x[i][c] for c < n: one output point of a depthwise convolution (i runs over the taps).
#ifdef TA_X86
TA_AVX2 inline size_t taps_sum_avx2(const float* const* w, const float* const* x, int taps, size_t n, float* out) {
  size_t c = 0;
  for (; c + 32 <= n; c += 32) {
    __m256 a0 = _mm256_setzero_ps(), a1 = a0, a2 = a0, a3 = a0;
    for (int i = 0; i < taps; ++i) {
      const float *wi = w[i] + c, *xi = x[i] + c;
      a0 = _mm256_fmadd_ps(_mm256_loadu_ps(wi), _mm256_loadu_ps(xi), a0);
      a1 = _mm256_fmadd_ps(_mm256_loadu_ps(wi + 8), _mm256_loadu_ps(xi + 8), a1);
      a2 = _mm256_fmadd_ps(_mm256_loadu_ps(wi + 16), _mm256_loadu_ps(xi + 16), a2);
      a3 = _mm256_fmadd_ps(_mm256_loadu_ps(wi + 24), _mm256_loadu_ps(xi + 24), a3);
    }
    _mm256_storeu_ps(out + c, a0);
    _mm256_storeu_ps(out + c + 8, a1);
    _mm256_storeu_ps(out + c + 16, a2);
    _mm256_storeu_ps(out + c + 24, a3);
  }
  return c;
}
#endif
inline void taps_sum(const float* const* w, const float* const* x, int taps, size_t n, float* out) {
  size_t c = 0;
#ifdef TA_X86
  if (has_avx2()) c = taps_sum_avx2(w, x, taps, n, out);
#endif
#ifdef TA_NEON
  for (; c + 32 <= n; c += 32) {
    float32x4_t a[8];
    for (float32x4_t& v : a) v = vdupq_n_f32(0);
    for (int i = 0; i < taps; ++i) {
      for (int k = 0; k < 8; ++k) a[k] = vfmaq_f32(a[k], vld1q_f32(w[i] + c + 4 * k), vld1q_f32(x[i] + c + 4 * k));
    }
    for (int k = 0; k < 8; ++k) vst1q_f32(out + c + 4 * k, a[k]);
  }
#endif
  for (; c < n; ++c) {
    float sum = 0;
    for (int i = 0; i < taps; ++i) sum += w[i][c] * x[i][c];
    out[c] = sum;
  }
}

#ifdef TA_NEON
// A 3x3 float convolution with few input channels, P output points at once, each point's 4Q output channels side by
// side: out[p][o] = sum over the 9 taps t and the `in` channels c of w[(t * in + c) * 4Q + o] x[p][t][c]. x[p][t] is the
// input point of tap t (a row of zeros outside the signal), so nothing is copied into an im2col matrix first.
template <int P, int Q>
inline void conv_points(const float* w, int in, const float* const (*x)[9], float* out) {
  float32x4_t acc[P][Q];
#pragma GCC unroll 8
  for (auto& a : acc)
#pragma GCC unroll 8
    for (float32x4_t& v : a) v = vdupq_n_f32(0);
  for (int t = 0; t < 9; ++t) {
    for (int c = 0; c < in; ++c, w += 4 * Q) {
      float32x4_t k[Q];
#pragma GCC unroll 8
      for (int q = 0; q < Q; ++q) k[q] = vld1q_f32(w + 4 * q);
#pragma GCC unroll 8
      for (int p = 0; p < P; ++p) {
        const float v = x[p][t][c];
#pragma GCC unroll 8
        for (int q = 0; q < Q; ++q) acc[p][q] = vfmaq_n_f32(acc[p][q], k[q], v);
      }
    }
  }
#pragma GCC unroll 8
  for (int p = 0; p < P; ++p)
#pragma GCC unroll 8
    for (int q = 0; q < Q; ++q) vst1q_f32(out + 4 * (p * Q + q), acc[p][q]);
}
#endif

// ------------------------------------------------------------------------------------------ the decoder's matrices
// A host matrix packed 16 rows to a panel, column by column (w[panel][column][16]): one load holds one input's weight
// for 16 outputs, so every output sums in its own register lane. x stays f32 and int8 codes are widened on the fly, so
// this is the same sum as a row-by-row dot product.
constexpr size_t kPanel = 16;
constexpr size_t panel_rows(size_t n) { return (n + kPanel - 1) / kPanel * kPanel; }

// An n x k row-major matrix as panels for panel_mm (rows padded to a multiple of 16).
inline std::vector<float> panel_pack(const float* w, size_t n, size_t k) {
  std::vector<float> out(panel_rows(n) * k, 0.f);
  for (size_t i = 0; i < n; ++i) {
    for (size_t c = 0; c < k; ++c) out[i / kPanel * kPanel * k + c * kPanel + i % kPanel] = w[i * k + c];
  }
  return out;
}

// y[j][at + 16 i + r] = sum_c w[i][c][r] x[j][c] for P panels (i) and M rows of x (j) at once: P * M accumulators keep
// the FMA units busy.
#ifdef TA_X86
TA_AVX512 inline __m512 load16(const float* p) { return _mm512_loadu_ps(p); }
TA_AVX512 inline __m512 load16(const int8_t* p) {
  return _mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(_mm_loadu_si128(reinterpret_cast<const __m128i*>(p))));
}
TA_AVX2 inline __m256 load8(const float* p) { return _mm256_loadu_ps(p); }
TA_AVX2 inline __m256 load8(const int8_t* p) {
  return _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_loadl_epi64(reinterpret_cast<const __m128i*>(p))));
}

// (The unroll pragmas are what keep the sums in registers: without them GCC stores and reloads every sum at each c.)
struct Avx512Panels {
  static constexpr int panels(int m) { return m == 1 ? 8 : m == 2 ? 6 : 4; }
  template <int P, int M, typename W>
  TA_AVX512 static void run(const W* w, size_t k, const float* const* x, float* const* y, size_t at) {
    __m512 acc[P][M];
    #pragma GCC unroll 8
    for (auto& a : acc)
      #pragma GCC unroll 8
      for (__m512& v : a) v = _mm512_setzero_ps();
    for (size_t c = 0; c < k; ++c) {
      __m512 b[P];
      #pragma GCC unroll 8
      for (int i = 0; i < P; ++i) b[i] = load16(w + (i * k + c) * kPanel);
      #pragma GCC unroll 8
      for (int j = 0; j < M; ++j) {
        const __m512 v = _mm512_set1_ps(x[j][c]);
        #pragma GCC unroll 8
        for (int i = 0; i < P; ++i) acc[i][j] = _mm512_fmadd_ps(b[i], v, acc[i][j]);
      }
    }
    #pragma GCC unroll 8
    for (int i = 0; i < P; ++i)
      #pragma GCC unroll 8
      for (int j = 0; j < M; ++j) _mm512_storeu_ps(y[j] + at + i * kPanel, acc[i][j]);
  }
};

struct Avx2Panels {
  static constexpr int panels(int m) { return m == 1 ? 3 : m == 2 ? 2 : 1; }
  template <int P, int M, typename W>
  TA_AVX2 static void run(const W* w, size_t k, const float* const* x, float* const* y, size_t at) {
    __m256 acc[P][M][2];
    #pragma GCC unroll 8
    for (auto& a : acc)
      #pragma GCC unroll 8
      for (auto& v : a) v[0] = v[1] = _mm256_setzero_ps();
    for (size_t c = 0; c < k; ++c) {
      __m256 b[P][2];
      #pragma GCC unroll 8
      for (int i = 0; i < P; ++i) {
        b[i][0] = load8(w + (i * k + c) * kPanel);
        b[i][1] = load8(w + (i * k + c) * kPanel + 8);
      }
      #pragma GCC unroll 8
      for (int j = 0; j < M; ++j) {
        const __m256 v = _mm256_set1_ps(x[j][c]);
        #pragma GCC unroll 8
        for (int i = 0; i < P; ++i) {
          acc[i][j][0] = _mm256_fmadd_ps(b[i][0], v, acc[i][j][0]);
          acc[i][j][1] = _mm256_fmadd_ps(b[i][1], v, acc[i][j][1]);
        }
      }
    }
    #pragma GCC unroll 8
    for (int i = 0; i < P; ++i)
      #pragma GCC unroll 8
      for (int j = 0; j < M; ++j) {
        _mm256_storeu_ps(y[j] + at + i * kPanel, acc[i][j][0]);
        _mm256_storeu_ps(y[j] + at + i * kPanel + 8, acc[i][j][1]);
      }
  }
};
#endif
#ifdef TA_NEON
inline void load16(const float* p, float32x4_t* out) {
  #pragma GCC unroll 8
  for (int q = 0; q < 4; ++q) out[q] = vld1q_f32(p + 4 * q);
}
inline void load16(const int8_t* p, float32x4_t* out) {
  const int8x16_t c = vld1q_s8(p);
  const int16x8_t lo = vmovl_s8(vget_low_s8(c)), hi = vmovl_high_s8(c);
  out[0] = vcvtq_f32_s32(vmovl_s16(vget_low_s16(lo)));
  out[1] = vcvtq_f32_s32(vmovl_high_s16(lo));
  out[2] = vcvtq_f32_s32(vmovl_s16(vget_low_s16(hi)));
  out[3] = vcvtq_f32_s32(vmovl_high_s16(hi));
}

struct NeonPanels {
  static constexpr int panels(int m) { return m == 1 ? 3 : m == 2 ? 2 : 1; }
  template <int P, int M, typename W>
  static void run(const W* w, size_t k, const float* const* x, float* const* y, size_t at) {
    float32x4_t acc[P][M][4];
    #pragma GCC unroll 8
    for (auto& a : acc)
      #pragma GCC unroll 8
      for (auto& v : a)
        #pragma GCC unroll 8
        for (float32x4_t& q : v) q = vdupq_n_f32(0);
    for (size_t c = 0; c < k; ++c) {
      float32x4_t b[P][4];
      #pragma GCC unroll 8
      for (int i = 0; i < P; ++i) load16(w + (i * k + c) * kPanel, b[i]);
      #pragma GCC unroll 8
      for (int j = 0; j < M; ++j) {
        const float v = x[j][c];
        #pragma GCC unroll 8
        for (int i = 0; i < P; ++i)
          #pragma GCC unroll 8
          for (int q = 0; q < 4; ++q) acc[i][j][q] = vfmaq_n_f32(acc[i][j][q], b[i][q], v);
      }
    }
    #pragma GCC unroll 8
    for (int i = 0; i < P; ++i)
      #pragma GCC unroll 8
      for (int j = 0; j < M; ++j)
        #pragma GCC unroll 8
        for (int q = 0; q < 4; ++q) vst1q_f32(y[j] + at + i * kPanel + 4 * q, acc[i][j][q]);
  }
};
#endif

struct ScalarPanels {
  static constexpr int panels(int) { return 1; }
  template <int P, int M, typename W>
  static void run(const W* w, size_t k, const float* const* x, float* const* y, size_t at) {
    for (int j = 0; j < M; ++j) {
      float acc[kPanel] = {};
      for (size_t c = 0; c < k; ++c) {
        for (size_t r = 0; r < kPanel; ++r) acc[r] += static_cast<float>(w[c * kPanel + r]) * x[j][c];
      }
      std::memcpy(y[j] + at, acc, sizeof(acc));
    }
  }
};

template <typename K, int M, typename W>
void panel_rows_of(const W* w, size_t np, size_t k, const float* const* x, float* const* y) {
  constexpr int P = K::panels(M);
  size_t i = 0;
  for (; i + P <= np; i += P) K::template run<P, M>(w + i * k * kPanel, k, x, y, i * kPanel);
  for (; i < np; ++i) K::template run<1, M>(w + i * k * kPanel, k, x, y, i * kPanel);
}

template <typename K, typename W>
void panel_with(const W* w, size_t np, size_t k, const float* const* x, int m, float* const* y) {
  switch (m) {
    case 1: return panel_rows_of<K, 1>(w, np, k, x, y);
    case 2: return panel_rows_of<K, 2>(w, np, k, x, y);
    case 3: return panel_rows_of<K, 3>(w, np, k, x, y);
    default: return panel_rows_of<K, 4>(w, np, k, x, y);
  }
}

// panel_pack() of the transpose of v: k rows of n values, `stride` floats apart, giving an n x k matrix for panel_mm.
inline void panel_pack_columns(const float* v, size_t stride, size_t n, size_t k, std::vector<float>& out) {
  out.assign(panel_rows(n) * k, 0.f);
  for (size_t c = 0; c < k; ++c) {
    for (size_t i = 0; i < n; i += kPanel) std::memcpy(&out[i * k + c * kPanel], v + c * stride + i, std::min(kPanel, n - i) * sizeof(float));
  }
}

// y[j] = W x[j] for m <= 4 rows of x (k each); W is np panels of 16 rows, and y[j] has room for all np * 16.
template <typename W>
void panel_mm(const W* w, size_t np, size_t k, const float* const* x, int m, float* const* y) {
#ifdef TA_X86
  static const bool avx512 = vc::platform::cpu_features().avx512f;
  if (avx512) return panel_with<Avx512Panels>(w, np, k, x, m, y);
  if (has_avx2()) return panel_with<Avx2Panels>(w, np, k, x, m, y);
#elif defined(TA_NEON)
  return panel_with<NeonPanels>(w, np, k, x, m, y);
#endif
  panel_with<ScalarPanels>(w, np, k, x, m, y);
}

// ------------------------------------------------------------------------------ int8 weights, 16-bit activations
// Each row of x is quantized to 16 bits and the products are summed in int32, exactly: 3-4x the speed of widening the
// weights to f32, within about 1e-4 of that product.
//   ARM with i8mm (the publisher's `gemm_wide`, src/kernels.rs): a row of x becomes two int8 rows, x ~ (255 hi + lo)
//     max / 32385, and SMMLA multiplies hi and lo against two weight rows at once.
//   x86-64 with AVX-512 VNNI: int16 rows and VPDPWSSD against weights widened to int16 as they are read; a sum is
//     moved to f32 every 512 columns, before 127 * 32767 per column can overflow it.
struct Wide8 {
  // ARM: rows in groups of 8; per group and 8 columns: 4 x (row 2p's 8 weights, row 2p+1's)
  // x86: rows in groups of 16; per group and 2 columns: the 16 rows' 2 weights
  std::vector<int8_t> w;
  std::vector<float> scale;  // one per row, padded to whole groups
  size_t rows = 0, cols = 0;
  static bool usable(size_t cols) {
#ifdef TA_NEON
    static const bool i8mm = vc::platform::cpu_features().i8mm;
    return i8mm && cols % 8 == 0;
#elif defined(TA_X86)
    static const bool vnni = [] {
      const auto& f = vc::platform::cpu_features();
      return f.avx512f && f.avx512bw && f.avx512_vnni;
    }();
    return vnni && cols % 2 == 0;
#else
    (void)cols;
    return false;
#endif
  }
  // rows `ids` (all `n` rows if null) of an n x cols int8 matrix with one scale per row
  static Wide8 pack(const int8_t* q, const float* sc, size_t n, size_t cols, const uint32_t* ids = nullptr) {
    Wide8 m;
    m.rows = n;
    m.cols = cols;
#ifdef TA_X86
    constexpr size_t group = 16;
#else
    constexpr size_t group = 8;
#endif
    const size_t pad = (n + group - 1) / group * group;
    m.scale.assign(pad, 0.f);
    m.w.assign(pad * cols, 0);
    for (size_t i = 0; i < n; ++i) {
      const size_t r = ids ? ids[i] : i;
      m.scale[i] = sc[r];
      for (size_t c = 0; c < cols; ++c) {
#ifdef TA_X86
        m.w[i / 16 * 16 * cols + c / 2 * 32 + i % 16 * 2 + c % 2] = q[r * cols + c];
#else
        m.w[((i / 8) * (cols / 8) + c / 8) * 64 + (i % 8) / 2 * 16 + (i % 2) * 8 + c % 8] = q[r * cols + c];
#endif
      }
    }
    return m;
  }
  // y[j][0 .. rows) = W x[j] (no bias) for j < m <= 4 rows of x.
  void mm(const float* const* x, int m_, float* const* y) const;
#ifdef TA_SME
  // as QMat::sme_mm: many rows at once on SME; returns how many of the n rows it did
  size_t sme_mm(const float* x, size_t xstride, size_t n, float* y, size_t ystride) const;
#endif
};

#ifdef TA_NEON
#if defined(__clang__)
#define TA_I8MM __attribute__((target("i8mm")))
#elif defined(__GNUC__)
#define TA_I8MM __attribute__((target("+i8mm")))
#else
#define TA_I8MM
#endif

// The largest |v[c]| of n values (a multiple of 8). Two running maxima of two vectors each: with one, every step waits
// for the one before it.
inline float absmax_of(const float* v, size_t n) {
  float32x4_t a = vdupq_n_f32(0), b = a, c = a, d = a;
  size_t i = 0;
  for (; i + 16 <= n; i += 16) {
    a = vmaxq_f32(a, vabsq_f32(vld1q_f32(v + i)));
    b = vmaxq_f32(b, vabsq_f32(vld1q_f32(v + i + 4)));
    c = vmaxq_f32(c, vabsq_f32(vld1q_f32(v + i + 8)));
    d = vmaxq_f32(d, vabsq_f32(vld1q_f32(v + i + 12)));
  }
  if (i < n) {
    a = vmaxq_f32(a, vabsq_f32(vld1q_f32(v + i)));
    b = vmaxq_f32(b, vabsq_f32(vld1q_f32(v + i + 4)));
  }
  return vmaxvq_f32(vmaxq_f32(vmaxq_f32(a, b), vmaxq_f32(c, d)));
}

// One row of x as per-8-column pairs of int8 rows (hi, lo); returns the step of its 16-bit codes.
inline float split16(const float* x, size_t n, int8_t* out) {
  const float max = absmax_of(x, n), inv = max > 0 ? 32385.f / max : 0.f;
  const float32x4_t i255 = vdupq_n_f32(1.f / 255.f), lim = vdupq_n_f32(127.f), neg = vdupq_n_f32(-127.f);
  for (size_t c = 0; c < n; c += 8) {
    int32x4_t h[2], l[2];
    for (int i = 0; i < 2; ++i) {
      const float32x4_t v = vmulq_n_f32(vld1q_f32(x + c + 4 * i), inv);
      const float32x4_t hi = vrndaq_f32(vmulq_f32(v, i255));
      h[i] = vcvtq_s32_f32(hi);
      l[i] = vcvtaq_s32_f32(vmaxq_f32(neg, vminq_f32(lim, vfmsq_n_f32(v, hi, 255.f))));
    }
    vst1_s8(out + 2 * c, vmovn_s16(vcombine_s16(vmovn_s32(h[0]), vmovn_s32(h[1]))));
    vst1_s8(out + 2 * c + 8, vmovn_s16(vcombine_s16(vmovn_s32(l[0]), vmovn_s32(l[1]))));
  }
  return max / 32385.f;
}

template <int M>
TA_I8MM void wide_groups(const Wide8& w, const int8_t* const* a, const float* step, float* const* y) {
  const size_t k = w.cols, groups = w.scale.size() / 8;
  for (size_t g = 0; g < groups; ++g) {
    int32x4_t acc[M][4];
    for (auto& r : acc)
      for (int32x4_t& v : r) v = vdupq_n_s32(0);
    const int8_t* b = w.w.data() + g * k * 8;
    for (size_t c = 0; c < k; c += 8, b += 64) {
      const int8x16_t b0 = vld1q_s8(b), b1 = vld1q_s8(b + 16), b2 = vld1q_s8(b + 32), b3 = vld1q_s8(b + 48);
      for (int j = 0; j < M; ++j) {
        const int8x16_t x = vld1q_s8(a[j] + 2 * c);
        acc[j][0] = vmmlaq_s32(acc[j][0], x, b0);  // [hi.w0, hi.w1, lo.w0, lo.w1]
        acc[j][1] = vmmlaq_s32(acc[j][1], x, b1);
        acc[j][2] = vmmlaq_s32(acc[j][2], x, b2);
        acc[j][3] = vmmlaq_s32(acc[j][3], x, b3);
      }
    }
    const size_t n = std::min<size_t>(8, w.rows - g * 8);
    for (int j = 0; j < M; ++j) {
      float out[8];
      for (int p = 0; p < 4; ++p) {
        const float32x4_t f = vcvtq_f32_s32(acc[j][p]);
        const float32x2_t v = vfma_n_f32(vget_high_f32(f), vget_low_f32(f), 255.f);
        vst1_f32(out + 2 * p, vmul_n_f32(vmul_f32(v, vld1_f32(w.scale.data() + g * 8 + 2 * p)), step[j]));
      }
      std::memcpy(y[j] + g * 8, out, n * sizeof(float));
    }
  }
}

inline void Wide8::mm(const float* const* x, int m, float* const* y) const {
  thread_local std::vector<int8_t> act;
  act.resize(static_cast<size_t>(m) * 2 * cols);
  const int8_t* a[4] = {};
  float step[4] = {};
  for (int j = 0; j < m; ++j) {
    a[j] = act.data() + static_cast<size_t>(j) * 2 * cols;
    step[j] = split16(x[j], cols, act.data() + static_cast<size_t>(j) * 2 * cols);
  }
  switch (m) {
    case 1: return wide_groups<1>(*this, a, step, y);
    case 2: return wide_groups<2>(*this, a, step, y);
    case 3: return wide_groups<3>(*this, a, step, y);
    default: return wide_groups<4>(*this, a, step, y);
  }
}

// ------------------------------------------------------------------- integer weights, int8 activations (SMMLA)
// int4 or int8 weights with one scale per `group` values of a row, times activations quantized per row and group to
// int8 (the publisher's integer arithmetic and weight layout, src/kernels.rs). A panel is 8 output rows: for every 8
// inputs, four vectors of 16 bytes, one per pair of outputs ([output 2p: 8 weights | output 2p + 1: 8 weights]).
// int4: one vector for every 16 inputs, low nibbles the first 8, high nibbles the next 8; (v << 4) and (v & 0xf0) are
// the weights times 16, so the scales are kept / 16.
struct QMat {
  std::vector<uint8_t> w;
  std::vector<float> s;  // per panel and group: the 8 rows' scales
  size_t rows = 0, cols = 0, group = 0;
  size_t width = 0;  // values in a row of x, when the matrix is padded with zero columns (else 0: cols)
  bool int4 = false;

  static bool usable(size_t cols, size_t group, bool int4) {
    static const bool i8mm = vc::platform::cpu_features().i8mm;
    return i8mm && group != 0 && group % (int4 ? 16 : 8) == 0 && cols % group == 0;
  }
  size_t panels() const { return (rows + 7) / 8; }
  size_t panel_bytes() const { return cols * (int4 ? 4 : 8); }
  // an empty (all zero) matrix of that shape, to fill row by row
  static QMat shape(size_t n, size_t cols, size_t group, bool int4) {
    QMat m;
    m.rows = n;
    m.cols = cols;
    m.group = group;
    m.int4 = int4;
    m.w.assign(m.panels() * m.panel_bytes(), 0);
    m.s.assign(m.panels() * (cols / group) * 8, 0.f);
    return m;
  }
  // where row i's 8 bytes of each 64 start
  size_t row_offset(size_t i) const { return i / 8 * panel_bytes() + i % 8 / 2 * 16 + i % 2 * 8; }
  float& scale_of(size_t i, size_t g) { return s[(i / 8 * (cols / group) + g) * 8 + i % 8]; }
  // code(i, c): the integer weight of row i, column c; scale(i, g): row i's scale of group g.
  template <typename Code, typename Scale>
  static QMat pack(size_t n, size_t cols, size_t group, bool int4, Code code, Scale scale) {
    QMat m = shape(n, cols, group, int4);
    const size_t ng = cols / group;
    for (size_t i = 0; i < n; ++i) {
      uint8_t* p = m.w.data() + m.row_offset(i);
      for (size_t c = 0; c < cols; ++c) {
        const int v = code(i, c);
        if (!int4) p[c / 8 * 64 + c % 8] = static_cast<uint8_t>(v);
        else p[c / 16 * 64 + c % 8] |= static_cast<uint8_t>(c % 16 < 8 ? v & 15 : (v & 15) << 4);
      }
      for (size_t g = 0; g < ng; ++g) m.scale_of(i, g) = scale(i, g) / (int4 ? 16.f : 1.f);
    }
    return m;
  }
  // y[j][0 .. rows) = W x[j] for j < n <= 8 rows of x (cols values each).
  void mm(const float* const* x, int n, float* const* y) const;
#ifdef TA_SME
  // The same product on SME's int8 outer product (int4, groups of 64, whole blocks of 32 outputs), for rows `xstride` and
  // `ystride` floats apart. Returns how many of the n rows it did: 0 where it does not apply, and short tails are mm's.
  size_t sme_mm(const float* x, size_t xstride, size_t n, float* y, size_t ystride) const;
#endif
};

// For matrices made at run time: m = the int8 matrix of the n float rows x (cols values, `stride` floats apart), each
// quantized per group to max / 127. m's storage is reused.
inline void qmat_from_floats(const float* x, size_t stride, size_t n, size_t cols, size_t group, QMat& m) {
  m.rows = n;
  m.cols = cols;
  m.group = group;
  m.int4 = false;
  const size_t pb = m.panel_bytes(), ng = cols / group;
  m.w.resize(m.panels() * pb);
  m.s.resize(m.panels() * ng * 8);
  for (size_t i = 0; i < n; ++i) {
    int8_t* p = reinterpret_cast<int8_t*>(m.w.data() + i / 8 * pb + i % 8 / 2 * 16 + i % 2 * 8);
    for (size_t g = 0; g < ng; ++g) {
      const float* v = x + i * stride + g * group;
      const float max = absmax_of(v, group), inv = max > 0 ? 127.f / max : 0.f;
      m.s[(i / 8 * ng + g) * 8 + i % 8] = max / 127.f;
      for (size_t c = 0; c < group; c += 8) {
        const int32x4_t l = vcvtaq_s32_f32(vmulq_n_f32(vld1q_f32(v + c), inv));
        const int32x4_t h = vcvtaq_s32_f32(vmulq_n_f32(vld1q_f32(v + c + 4), inv));
        vst1_s8(p + (g * group + c) / 8 * 64, vqmovn_s16(vcombine_s16(vqmovn_s32(l), vqmovn_s32(h))));
      }
    }
  }
}

// Rows a and b of x as int8, max / 127 per group, interleaved 8 and 8; scale[4g .. 4g + 3]: a's step, a's, b's, b's (the
// order of the lanes SMMLA sums into).
inline void pack_act_pair(const float* a, const float* b, size_t cols, size_t group, int8_t* out, float* scale) {
  for (size_t g = 0; g * group < cols; ++g) {
    for (size_t side = 0; side < 2; ++side) {
      const float* x = (side ? b : a) + g * group;
      const float max = absmax_of(x, group), inv = max > 0 ? 127.f / max : 0.f;
      scale[4 * g + 2 * side] = scale[4 * g + 2 * side + 1] = max / 127.f;
      int8_t* at = out + 2 * g * group + 8 * side;
      for (size_t c = 0; c < group; c += 8, at += 16) {
        const int32x4_t l = vcvtaq_s32_f32(vmulq_n_f32(vld1q_f32(x + c), inv));
        const int32x4_t h = vcvtaq_s32_f32(vmulq_n_f32(vld1q_f32(x + c + 4), inv));
        vst1_s8(at, vqmovn_s16(vcombine_s16(vqmovn_s32(l), vqmovn_s32(h))));
      }
    }
  }
}

// The int4 panel for 4 row pairs, by hand: 16 SMMLA sums in v0-v15, the weights of 16 columns in v16-v23, activations in
// v24-v27. The compiler's version of qmat_panel spends about a third more cycles on it (Cortex-X925). sum[r][p] gets the
// scaled float sums, as in qmat_panel.
#if defined(__GNUC__)
TA_I8MM inline void qmat_int4_4(const uint8_t* w, const int8_t* const* act, const float* const* step, const float* ws,
                                size_t groups, size_t iters, float* sum) {
  const int8_t *a0 = act[0], *a1 = act[1], *a2 = act[2], *a3 = act[3];
  const float *s0 = step[0], *s1 = step[1], *s2 = step[2], *s3 = step[3];
  size_t i = 0;
  float* out = nullptr;
  asm volatile(
      ".arch_extension i8mm\n"
      "movi v31.16b, #0xf0\n"
      "1:\n"
      "movi v0.4s, #0\n"
      "movi v1.4s, #0\n"
      "movi v2.4s, #0\n"
      "movi v3.4s, #0\n"
      "movi v4.4s, #0\n"
      "movi v5.4s, #0\n"
      "movi v6.4s, #0\n"
      "movi v7.4s, #0\n"
      "movi v8.4s, #0\n"
      "movi v9.4s, #0\n"
      "movi v10.4s, #0\n"
      "movi v11.4s, #0\n"
      "movi v12.4s, #0\n"
      "movi v13.4s, #0\n"
      "movi v14.4s, #0\n"
      "movi v15.4s, #0\n"
      "mov %[i], %[iters]\n"
      "2:\n"
      "ld1 {v16.16b, v17.16b, v18.16b, v19.16b}, [%[w]], #64\n"
      "shl v20.16b, v16.16b, #4\n"
      "shl v21.16b, v17.16b, #4\n"
      "shl v22.16b, v18.16b, #4\n"
      "shl v23.16b, v19.16b, #4\n"
      "and v16.16b, v16.16b, v31.16b\n"
      "and v17.16b, v17.16b, v31.16b\n"
      "and v18.16b, v18.16b, v31.16b\n"
      "and v19.16b, v19.16b, v31.16b\n"
      "ldp q24, q25, [%[a0]], #32\n"
      "ldp q26, q27, [%[a1]], #32\n"
      "smmla v0.4s, v24.16b, v20.16b\n"
      "smmla v1.4s, v24.16b, v21.16b\n"
      "smmla v2.4s, v24.16b, v22.16b\n"
      "smmla v3.4s, v24.16b, v23.16b\n"
      "smmla v0.4s, v25.16b, v16.16b\n"
      "smmla v1.4s, v25.16b, v17.16b\n"
      "smmla v2.4s, v25.16b, v18.16b\n"
      "smmla v3.4s, v25.16b, v19.16b\n"
      "smmla v4.4s, v26.16b, v20.16b\n"
      "smmla v5.4s, v26.16b, v21.16b\n"
      "smmla v6.4s, v26.16b, v22.16b\n"
      "smmla v7.4s, v26.16b, v23.16b\n"
      "smmla v4.4s, v27.16b, v16.16b\n"
      "smmla v5.4s, v27.16b, v17.16b\n"
      "smmla v6.4s, v27.16b, v18.16b\n"
      "smmla v7.4s, v27.16b, v19.16b\n"
      "ldp q24, q25, [%[a2]], #32\n"
      "ldp q26, q27, [%[a3]], #32\n"
      "smmla v8.4s, v24.16b, v20.16b\n"
      "smmla v9.4s, v24.16b, v21.16b\n"
      "smmla v10.4s, v24.16b, v22.16b\n"
      "smmla v11.4s, v24.16b, v23.16b\n"
      "smmla v8.4s, v25.16b, v16.16b\n"
      "smmla v9.4s, v25.16b, v17.16b\n"
      "smmla v10.4s, v25.16b, v18.16b\n"
      "smmla v11.4s, v25.16b, v19.16b\n"
      "smmla v12.4s, v26.16b, v20.16b\n"
      "smmla v13.4s, v26.16b, v21.16b\n"
      "smmla v14.4s, v26.16b, v22.16b\n"
      "smmla v15.4s, v26.16b, v23.16b\n"
      "smmla v12.4s, v27.16b, v16.16b\n"
      "smmla v13.4s, v27.16b, v17.16b\n"
      "smmla v14.4s, v27.16b, v18.16b\n"
      "smmla v15.4s, v27.16b, v19.16b\n"
      "subs %[i], %[i], #1\n"
      "b.ne 2b\n"
      "ld1r {v24.2d}, [%[ws]], #8\n"
      "ld1r {v25.2d}, [%[ws]], #8\n"
      "ld1r {v26.2d}, [%[ws]], #8\n"
      "ld1r {v27.2d}, [%[ws]], #8\n"
      "mov %[out], %[sum]\n"
      "ldr q28, [%[s0]], #16\n"
      "fmul v29.4s, v28.4s, v24.4s\n"
      "fmul v30.4s, v28.4s, v25.4s\n"
      "fmul v20.4s, v28.4s, v26.4s\n"
      "fmul v21.4s, v28.4s, v27.4s\n"
      "scvtf v0.4s, v0.4s\n"
      "scvtf v1.4s, v1.4s\n"
      "scvtf v2.4s, v2.4s\n"
      "scvtf v3.4s, v3.4s\n"
      "ldp q16, q17, [%[out]]\n"
      "ldp q18, q19, [%[out], #32]\n"
      "fmla v16.4s, v0.4s, v29.4s\n"
      "fmla v17.4s, v1.4s, v30.4s\n"
      "fmla v18.4s, v2.4s, v20.4s\n"
      "fmla v19.4s, v3.4s, v21.4s\n"
      "stp q16, q17, [%[out]], #32\n"
      "stp q18, q19, [%[out]], #32\n"
      "ldr q28, [%[s1]], #16\n"
      "fmul v29.4s, v28.4s, v24.4s\n"
      "fmul v30.4s, v28.4s, v25.4s\n"
      "fmul v20.4s, v28.4s, v26.4s\n"
      "fmul v21.4s, v28.4s, v27.4s\n"
      "scvtf v4.4s, v4.4s\n"
      "scvtf v5.4s, v5.4s\n"
      "scvtf v6.4s, v6.4s\n"
      "scvtf v7.4s, v7.4s\n"
      "ldp q16, q17, [%[out]]\n"
      "ldp q18, q19, [%[out], #32]\n"
      "fmla v16.4s, v4.4s, v29.4s\n"
      "fmla v17.4s, v5.4s, v30.4s\n"
      "fmla v18.4s, v6.4s, v20.4s\n"
      "fmla v19.4s, v7.4s, v21.4s\n"
      "stp q16, q17, [%[out]], #32\n"
      "stp q18, q19, [%[out]], #32\n"
      "ldr q28, [%[s2]], #16\n"
      "fmul v29.4s, v28.4s, v24.4s\n"
      "fmul v30.4s, v28.4s, v25.4s\n"
      "fmul v20.4s, v28.4s, v26.4s\n"
      "fmul v21.4s, v28.4s, v27.4s\n"
      "scvtf v8.4s, v8.4s\n"
      "scvtf v9.4s, v9.4s\n"
      "scvtf v10.4s, v10.4s\n"
      "scvtf v11.4s, v11.4s\n"
      "ldp q16, q17, [%[out]]\n"
      "ldp q18, q19, [%[out], #32]\n"
      "fmla v16.4s, v8.4s, v29.4s\n"
      "fmla v17.4s, v9.4s, v30.4s\n"
      "fmla v18.4s, v10.4s, v20.4s\n"
      "fmla v19.4s, v11.4s, v21.4s\n"
      "stp q16, q17, [%[out]], #32\n"
      "stp q18, q19, [%[out]], #32\n"
      "ldr q28, [%[s3]], #16\n"
      "fmul v29.4s, v28.4s, v24.4s\n"
      "fmul v30.4s, v28.4s, v25.4s\n"
      "fmul v20.4s, v28.4s, v26.4s\n"
      "fmul v21.4s, v28.4s, v27.4s\n"
      "scvtf v12.4s, v12.4s\n"
      "scvtf v13.4s, v13.4s\n"
      "scvtf v14.4s, v14.4s\n"
      "scvtf v15.4s, v15.4s\n"
      "ldp q16, q17, [%[out]]\n"
      "ldp q18, q19, [%[out], #32]\n"
      "fmla v16.4s, v12.4s, v29.4s\n"
      "fmla v17.4s, v13.4s, v30.4s\n"
      "fmla v18.4s, v14.4s, v20.4s\n"
      "fmla v19.4s, v15.4s, v21.4s\n"
      "stp q16, q17, [%[out]], #32\n"
      "stp q18, q19, [%[out]], #32\n"
      "subs %[g], %[g], #1\n"
      "b.ne 1b\n"
      : [w] "+r"(w), [a0] "+r"(a0), [a1] "+r"(a1), [a2] "+r"(a2), [a3] "+r"(a3), [s0] "+r"(s0), [s1] "+r"(s1), [s2] "+r"(s2),
        [s3] "+r"(s3), [ws] "+r"(ws), [g] "+r"(groups), [i] "+r"(i), [out] "+r"(out)
      : [iters] "r"(iters), [sum] "r"(sum)
      : "memory", "cc", "v0", "v1", "v2", "v3", "v4", "v5", "v6", "v7", "v8", "v9", "v10", "v11", "v12", "v13", "v14", "v15", "v16", "v17", "v18", "v19", "v20", "v21", "v22", "v23", "v24", "v25", "v26", "v27", "v28", "v29", "v30", "v31");
}

#endif

// One panel against RP row pairs: y[2r][at + 0..8) and y[2r + 1][at + 0..8).
template <int RP, bool Int4>
TA_I8MM void qmat_panel(const QMat& m, size_t panel, const int8_t* const* act, const float* const* step, float* const* y,
                        size_t at) {
  const size_t ng = m.cols / m.group, per = Int4 ? 16 : 8;
  const uint8_t* w = m.w.data() + panel * m.panel_bytes();
  const float* ws = m.s.data() + panel * ng * 8;
  float32x4_t sum[RP][4];
#pragma GCC unroll 4
  for (auto& r : sum)
#pragma GCC unroll 4
    for (float32x4_t& v : r) v = vdupq_n_f32(0);
#if defined(__GNUC__)
  if constexpr (Int4 && RP == 4) {
    qmat_int4_4(w, act, step, ws, ng, m.group / 16, reinterpret_cast<float*>(sum));
  } else
#endif
  for (size_t g = 0; g < ng; ++g, ws += 8) {
    int32x4_t acc[RP][4];
#pragma GCC unroll 4
    for (auto& r : acc)
#pragma GCC unroll 4
      for (int32x4_t& v : r) v = vdupq_n_s32(0);
    for (size_t c = g * m.group; c < (g + 1) * m.group; c += per, w += 64) {
      int8x16_t lo[4], hi[4];
#pragma GCC unroll 4
      for (int p = 0; p < 4; ++p) {
        const int8x16_t v = vreinterpretq_s8_u8(vld1q_u8(w + 16 * p));
        if constexpr (Int4) {
          lo[p] = vshlq_n_s8(v, 4);
          hi[p] = vandq_s8(v, vdupq_n_s8(static_cast<int8_t>(0xF0)));
        } else {
          lo[p] = v;
        }
      }
#pragma GCC unroll 4
      for (int r = 0; r < RP; ++r) {
        const int8x16_t a = vld1q_s8(act[r] + 2 * c);
#pragma GCC unroll 4
        for (int p = 0; p < 4; ++p) acc[r][p] = vmmlaq_s32(acc[r][p], a, lo[p]);
        if constexpr (Int4) {
          const int8x16_t b = vld1q_s8(act[r] + 2 * c + 16);
#pragma GCC unroll 4
          for (int p = 0; p < 4; ++p) acc[r][p] = vmmlaq_s32(acc[r][p], b, hi[p]);
        }
      }
    }
    float32x4_t wp[4];
#pragma GCC unroll 4
    for (int p = 0; p < 4; ++p) {
      const float32x2_t o = vld1_f32(ws + 2 * p);
      wp[p] = vcombine_f32(o, o);
    }
#pragma GCC unroll 4
    for (int r = 0; r < RP; ++r) {
      const float32x4_t ap = vld1q_f32(step[r] + 4 * g);
#pragma GCC unroll 4
      for (int p = 0; p < 4; ++p) sum[r][p] = vfmaq_f32(sum[r][p], vcvtq_f32_s32(acc[r][p]), vmulq_f32(ap, wp[p]));
    }
  }
#pragma GCC unroll 4
  for (int r = 0; r < RP; ++r) {
#pragma GCC unroll 4
    for (int p = 0; p < 4; ++p) {
      vst1_f32(y[2 * r] + at + 2 * p, vget_low_f32(sum[r][p]));
      vst1_f32(y[2 * r + 1] + at + 2 * p, vget_high_f32(sum[r][p]));
    }
  }
}

template <bool Int4>
void qmat_rows(const QMat& m, int rp, const int8_t* const* act, const float* const* step, float* const* y) {
  for (size_t p = 0; p < m.panels(); ++p) {
    switch (rp) {
      case 1: qmat_panel<1, Int4>(m, p, act, step, y, 8 * p); break;
      case 2: qmat_panel<2, Int4>(m, p, act, step, y, 8 * p); break;
      case 3: qmat_panel<3, Int4>(m, p, act, step, y, 8 * p); break;
      default: qmat_panel<4, Int4>(m, p, act, step, y, 8 * p); break;
    }
  }
}

inline void QMat::mm(const float* const* x, int n, float* const* y) const {
  thread_local std::vector<int8_t> codes;
  thread_local std::vector<float> steps, zero, spill;
  const int rp = (n + 1) / 2;
  const size_t ng = cols / group, pad = panels() * 8;
  codes.resize(static_cast<size_t>(rp) * cols * 2);
  steps.resize(static_cast<size_t>(rp) * ng * 4);
  zero.assign(cols, 0.f);
  spill.resize(8 * pad);
  const int8_t* a[4];
  const float* st[4];
  float* out[8];
  for (int r = 0; r < rp; ++r) {
    int8_t* c = codes.data() + static_cast<size_t>(r) * cols * 2;
    float* s = steps.data() + static_cast<size_t>(r) * ng * 4;
    pack_act_pair(x[2 * r], 2 * r + 1 < n ? x[2 * r + 1] : zero.data(), cols, group, c, s);
    a[r] = c;
    st[r] = s;
  }
  for (int j = 0; j < 2 * rp; ++j) out[j] = j < n && pad == rows ? y[j] : spill.data() + static_cast<size_t>(j) * pad;
  if (int4) qmat_rows<true>(*this, rp, a, st, out);
  else qmat_rows<false>(*this, rp, a, st, out);
  for (int j = 0; j < n; ++j) {
    if (out[j] != y[j]) std::memcpy(y[j], out[j], rows * sizeof(float));
  }
}
#ifdef TA_SME
// --------------------------------------------------------------------- int4 weights on SME (macOS, M4 and later)
// SMOPA adds a 16 x 16 tile of int32 in one instruction: element (r, o) gets the dot product of row r's 4 codes and
// output o's 4 codes. QMat's layout already holds each output's weights 8 in a run, so a lane of 4 bytes is 4 columns of
// one output, and UZP of two panels' vectors lines up 16 outputs for one column quad. Four tiles take 32 rows x 32
// outputs; a group's sums then go to float and are scaled as in qmat_panel (same operations, same values).

// Streaming SVE vectors of 64 bytes, which is what the kernel is written for.
inline bool sme_usable() {
  static const bool yes = [] {
    int has = 0;
    size_t len = sizeof(has);
    if (sysctlbyname("hw.optional.arm.FEAT_SME", &has, &len, nullptr, 0) != 0 || !has) return false;
    uint64_t bytes = 0;
    __asm__(".arch_extension sme\n rdsvl %0, #1" : "=r"(bytes));
    return bytes == 64;
  }();
  return yes;
}

inline bool sme_state_idle() {
  // A private-ZA caller can leave a lazy save in progress. Only enter streaming mode when both SM and ZA are off.
  uint64_t svcr = 0;
  __asm__ volatile(".arch_extension sme\n mrs %0, SVCR" : "=r"(svcr) : : "memory");
  return (svcr & 3) == 0;
}

// The matrix unit is shared by the cores of a cluster: with more than one product in it at a time, requests wait for
// each other while their cores idle. So one thread of the process holds it, with the one set of buffers for the codes;
// the others multiply on their own cores (NEON).
struct SmeUnit {
  std::atomic<bool> busy{false};
  std::vector<int8_t> codes, low;
  std::vector<float> steps, spill;
};
struct SmeClaim {
  SmeUnit* unit = nullptr;
  SmeClaim() {
    static SmeUnit one;
    if (!one.busy.exchange(true, std::memory_order_acquire)) unit = &one;
  }
  ~SmeClaim() {
    if (unit) unit->busy.store(false, std::memory_order_release);
  }
  SmeClaim(const SmeClaim&) = delete;
  SmeClaim& operator=(const SmeClaim&) = delete;
};

// n <= 32 k rows of x as int8, max / 127 per group (as pack_act_pair), in SMOPA's order: per 16 rows, per 4 columns,
// the 16 rows' 4 codes. step[r * groups + g] = row r's step. Rows from n up to the next 32 are zero.
inline void pack_act_rows(const float* x, size_t stride, size_t n, size_t cols, size_t group, int8_t* a, float* step) {
  const size_t ng = cols / group, all = (n + 31) / 32 * 32;
  for (size_t r = 0; r < all; ++r) {
    int8_t* block = a + r / 16 * 16 * cols + r % 16 * 4;
    for (size_t g = 0; g < ng; ++g) {
      const float* v = r < n ? x + r * stride + g * group : nullptr;
      const float max = v ? absmax_of(v, group) : 0.f, inv = max > 0 ? 127.f / max : 0.f;
      step[r * ng + g] = max / 127.f;
      for (size_t c = 0; c < group; c += 8) {
        int8x8_t codes = vdup_n_s8(0);
        if (r < n) {
          const int32x4_t l = vcvtaq_s32_f32(vmulq_n_f32(vld1q_f32(v + c), inv));
          const int32x4_t h = vcvtaq_s32_f32(vmulq_n_f32(vld1q_f32(v + c + 4), inv));
          codes = vqmovn_s16(vcombine_s16(vqmovn_s32(l), vqmovn_s32(h)));
        }
        int8_t* at = block + (g * group + c) / 4 * 64;
        vst1_lane_u32(reinterpret_cast<uint32_t*>(at), vreinterpret_u32_s8(codes), 0);
        vst1_lane_u32(reinterpret_cast<uint32_t*>(at + 64), vreinterpret_u32_s8(codes), 1);
      }
    }
  }
}

struct SmeJob {
  const uint8_t* w;   // QMat::w: panels of 8 outputs
  const float* ws;    // QMat::s
  const int8_t* a;    // pack_act_rows
  const float* step;  // of the rows
  float* y;           // zeroed
  uint64_t panel_bytes, groups, act_bytes, ystride, output_blocks, row_blocks;  // 16 rows' codes; bytes; blocks of 32
};

// y += W x for row_blocks x output_blocks blocks of 32 x 32. Streaming mode starts and ends inside.
__attribute__((noinline)) inline void smopa_int4(const SmeJob* job) {
  __asm__ volatile(
      ".arch_extension sme\n"
      "smstart\n"
      "ptrue p0.b\n"
      "ptrue p2.s, vl8\n"
      "not p3.b, p0/z, p2.b\n"
      "ldr x13, [%[j], #40]\n"   // pb
      "ldr x14, [%[j], #48]\n"   // ng
      "mov x1, #0\n"             // output block
      "10:\n"
      "mov x2, #0\n"             // row block
      "11:\n"
      "ldr x3, [%[j], #0]\n"     // w
      "lsl x4, x1, #2\n"         // first panel
      "madd x3, x4, x13, x3\n"
      "add x4, x3, x13\n"
      "add x5, x4, x13\n"
      "add x6, x5, x13\n"
      "ldr x7, [%[j], #16]\n"    // a
      "ldr x8, [%[j], #56]\n"    // ab
      "lsl x9, x2, #1\n"
      "madd x7, x9, x8, x7\n"    // rows 0-15
      "add x8, x7, x8\n"         // rows 16-31
      "ldr x9, [%[j], #8]\n"     // ws + (4 ob ng) * 32 bytes
      "lsl x10, x1, #2\n"
      "mul x10, x10, x14\n"
      "add x9, x9, x10, lsl #5\n"
      "mov x15, #0\n"            // group
      "12:\n"
      "zero {za}\n"
      "mov x10, #4\n"
      "13:\n"
      "ld1b {z0.b}, p0/z, [x3]\n"
      "ld1b {z1.b}, p0/z, [x4]\n"
      "ld1b {z2.b}, p0/z, [x5]\n"
      "ld1b {z3.b}, p0/z, [x6]\n"
      "add x3, x3, #64\n add x4, x4, #64\n add x5, x5, #64\n add x6, x6, #64\n"
      "lsl z4.b, z0.b, #4\n lsl z5.b, z1.b, #4\n lsl z6.b, z2.b, #4\n lsl z7.b, z3.b, #4\n"
      "and z0.b, z0.b, #0xf0\n and z1.b, z1.b, #0xf0\n and z2.b, z2.b, #0xf0\n and z3.b, z3.b, #0xf0\n"
      "uzp1 z8.s, z4.s, z5.s\n uzp2 z9.s, z4.s, z5.s\n uzp1 z10.s, z0.s, z1.s\n uzp2 z11.s, z0.s, z1.s\n"
      "uzp1 z12.s, z6.s, z7.s\n uzp2 z13.s, z6.s, z7.s\n uzp1 z14.s, z2.s, z3.s\n uzp2 z15.s, z2.s, z3.s\n"
      "ld1b {z16.b}, p0/z, [x7]\n ld1b {z17.b}, p0/z, [x7, #1, mul vl]\n"
      "ld1b {z18.b}, p0/z, [x7, #2, mul vl]\n ld1b {z19.b}, p0/z, [x7, #3, mul vl]\n"
      "ld1b {z20.b}, p0/z, [x8]\n ld1b {z21.b}, p0/z, [x8, #1, mul vl]\n"
      "ld1b {z22.b}, p0/z, [x8, #2, mul vl]\n ld1b {z23.b}, p0/z, [x8, #3, mul vl]\n"
      "add x7, x7, #256\n add x8, x8, #256\n"
      "smopa za0.s, p0/m, p0/m, z16.b, z8.b\n smopa za1.s, p0/m, p0/m, z16.b, z12.b\n"
      "smopa za2.s, p0/m, p0/m, z20.b, z8.b\n smopa za3.s, p0/m, p0/m, z20.b, z12.b\n"
      "smopa za0.s, p0/m, p0/m, z17.b, z9.b\n smopa za1.s, p0/m, p0/m, z17.b, z13.b\n"
      "smopa za2.s, p0/m, p0/m, z21.b, z9.b\n smopa za3.s, p0/m, p0/m, z21.b, z13.b\n"
      "smopa za0.s, p0/m, p0/m, z18.b, z10.b\n smopa za1.s, p0/m, p0/m, z18.b, z14.b\n"
      "smopa za2.s, p0/m, p0/m, z22.b, z10.b\n smopa za3.s, p0/m, p0/m, z22.b, z14.b\n"
      "smopa za0.s, p0/m, p0/m, z19.b, z11.b\n smopa za1.s, p0/m, p0/m, z19.b, z15.b\n"
      "smopa za2.s, p0/m, p0/m, z23.b, z11.b\n smopa za3.s, p0/m, p0/m, z23.b, z15.b\n"
      "subs x10, x10, #1\n"
      "b.ne 13b\n"
      // the weight steps of the 16 outputs of each half: 8 of one panel, 8 of the next
      "lsl x10, x14, #5\n"       // bytes of a panel's steps
      "ld1w {z24.s}, p2/z, [x9]\n"
      "add x11, x9, x10\n sub x11, x11, #32\n"
      "ld1w {z25.s}, p3/z, [x11]\n"
      "orr z24.d, z24.d, z25.d\n"
      "add x11, x9, x10, lsl #1\n"
      "ld1w {z26.s}, p2/z, [x11]\n"
      "add x11, x11, x10\n sub x11, x11, #32\n"
      "ld1w {z25.s}, p3/z, [x11]\n"
      "orr z26.d, z26.d, z25.d\n"
      "add x9, x9, #32\n"
      // rows: ZA row i of each tile -> float, times row step x weight step, added to y
      "ldr x10, [%[j], #32]\n"   // y
      "ldr x11, [%[j], #64]\n"   // ystride
      "lsl x16, x2, #5\n"
      "madd x10, x16, x11, x10\n"
      "add x10, x10, x1, lsl #7\n"  // 32 floats per output block
      "add x17, x10, x11, lsl #4\n"  // rows 16-31
      "ldr x3, [%[j], #24]\n"    // sa + (32 rb + i) ng + g
      "mul x4, x16, x14\n"
      "add x4, x4, x15\n"
      "add x3, x3, x4, lsl #2\n"
      "lsl x4, x14, #2\n"
      "add x5, x3, x4, lsl #4\n"
      "mov w12, #0\n"
      "14:\n"
      "mov z0.s, p0/m, za0h.s[w12, 0]\n mov z1.s, p0/m, za1h.s[w12, 0]\n"
      "mov z2.s, p0/m, za2h.s[w12, 0]\n mov z3.s, p0/m, za3h.s[w12, 0]\n"
      "ld1rw {z4.s}, p0/z, [x3]\n ld1rw {z5.s}, p0/z, [x5]\n"
      "scvtf z0.s, p0/m, z0.s\n scvtf z1.s, p0/m, z1.s\n scvtf z2.s, p0/m, z2.s\n scvtf z3.s, p0/m, z3.s\n"
      "fmul z6.s, z4.s, z24.s\n fmul z7.s, z4.s, z26.s\n fmul z27.s, z5.s, z24.s\n fmul z28.s, z5.s, z26.s\n"
      "ld1w {z29.s}, p0/z, [x10]\n ld1w {z30.s}, p0/z, [x10, #1, mul vl]\n"
      "fmla z29.s, p0/m, z0.s, z6.s\n fmla z30.s, p0/m, z1.s, z7.s\n"
      "st1w {z29.s}, p0, [x10]\n st1w {z30.s}, p0, [x10, #1, mul vl]\n"
      "ld1w {z29.s}, p0/z, [x17]\n ld1w {z30.s}, p0/z, [x17, #1, mul vl]\n"
      "fmla z29.s, p0/m, z2.s, z27.s\n fmla z30.s, p0/m, z3.s, z28.s\n"
      "st1w {z29.s}, p0, [x17]\n st1w {z30.s}, p0, [x17, #1, mul vl]\n"
      "add x10, x10, x11\n add x17, x17, x11\n"
      "add x3, x3, x4\n add x5, x5, x4\n"
      "add w12, w12, #1\n"
      "cmp w12, #16\n"
      "b.ne 14b\n"
      // the weight pointers ran over this group's 4 chunks; so did the activations'
      "ldr x3, [%[j], #0]\n"
      "lsl x4, x1, #2\n"
      "madd x3, x4, x13, x3\n"
      "add x15, x15, #1\n"
      "lsl x4, x15, #8\n"        // 256 bytes of a panel per group
      "add x3, x3, x4\n"
      "add x4, x3, x13\n"
      "add x5, x4, x13\n"
      "add x6, x5, x13\n"
      "cmp x15, x14\n"
      "b.ne 12b\n"
      "add x2, x2, #1\n"
      "ldr x3, [%[j], #80]\n"
      "cmp x2, x3\n"
      "b.ne 11b\n"
      "add x1, x1, #1\n"
      "ldr x3, [%[j], #72]\n"
      "cmp x1, x3\n"
      "b.ne 10b\n"
      "smstop\n"
      :
      : [j] "r"(job)
      : "memory", "cc", "x1", "x2", "x3", "x4", "x5", "x6", "x7", "x8", "x9", "x10", "x11", "x12", "x13", "x14", "x15", "x16",
        "x17", "v0", "v1", "v2", "v3", "v4", "v5", "v6", "v7", "v8", "v9", "v10", "v11", "v12", "v13", "v14", "v15", "v16",
        "v17", "v18", "v19", "v20", "v21", "v22", "v23", "v24", "v25", "v26", "v27", "v28", "v29", "v30", "v31");
}

inline size_t QMat::sme_mm(const float* x, size_t xstride, size_t n, float* y, size_t ystride) const {
  // whole blocks of 32 outputs and rows only; from 12 rows a last block is padded, fewer are left to mm
  if (!int4 || group != 64 || panels() % 4 != 0 || rows != panels() * 8) return 0;
  const size_t done = n / 32 * 32 + (n % 32 >= 12 ? n % 32 : 0);
  if (done == 0 || !sme_usable() || !sme_state_idle()) return 0;
  const SmeClaim claim;
  if (!claim.unit) return 0;
  constexpr size_t kRows = 64;  // packed at a time: 64 x cols bytes of codes
  auto& codes = claim.unit->codes;
  auto& steps = claim.unit->steps;
  auto& spill = claim.unit->spill;
  const size_t ng = cols / group;
  for (size_t at = 0; at < done; at += kRows) {
    const size_t m = std::min(kRows, done - at), blocks = (m + 31) / 32;
    codes.resize(blocks * 32 * cols);
    steps.resize(blocks * 32 * ng);
    pack_act_rows(x + at * xstride, xstride, m, cols, group, codes.data(), steps.data());
    const size_t full = m / 32 * 32;
    for (int part = 0; part < 2; ++part) {  // the whole blocks in place, then a padded one through spill
      const size_t first = part ? full : 0, count = part ? m - full : full;
      if (count == 0) continue;
      float* out = y + (at + first) * ystride;
      size_t stride = ystride;
      if (part) spill.assign(32 * rows, 0.f), out = spill.data(), stride = rows;
      for (size_t r = 0; !part && r < count; ++r) std::memset(out + r * stride, 0, rows * sizeof(float));
      const SmeJob job{w.data(), s.data(), codes.data() + first * cols, steps.data() + first * ng, out,
                       panel_bytes(), ng, 16 * cols, stride * sizeof(float), panels() / 4, (count + 31) / 32};
      smopa_int4(&job);
      for (size_t r = 0; part && r < count; ++r) std::memcpy(y + (at + first + r) * ystride, out + r * stride, rows * sizeof(float));
    }
  }
  return done;
}
// ------------------------------------------------------------------- int8 weights, 16-bit activations (Wide8) on SME
// The same layout of the weights; the activations' hi and lo codes go to two tiles each for 16 rows x 32 outputs, which
// are made one float sum per output (lo + 255 hi, as in wide_groups) after all columns.

// split16 for a block of 16 rows (zero rows from n on), each code set in SMOPA's order; step[r] = row r's step
inline void pack_act_rows16(const float* x, size_t stride, size_t n, size_t cols, int8_t* hi, int8_t* lo, float* step) {
  const float32x4_t i255 = vdupq_n_f32(1.f / 255.f), lim = vdupq_n_f32(127.f), neg = vdupq_n_f32(-127.f);
  for (size_t r = 0; r < (n + 15) / 16 * 16; ++r) {
    const size_t at = r / 16 * 16 * cols + r % 16 * 4;
    const float* row = r < n ? x + r * stride : nullptr;
    const float max = row ? absmax_of(row, cols) : 0.f, inv = max > 0 ? 32385.f / max : 0.f;
    step[r] = max / 32385.f;
    for (size_t c = 0; c < cols; c += 8) {
      int32x4_t h[2] = {vdupq_n_s32(0), vdupq_n_s32(0)}, l[2] = {vdupq_n_s32(0), vdupq_n_s32(0)};
      for (int i = 0; row && i < 2; ++i) {
        const float32x4_t v = vmulq_n_f32(vld1q_f32(row + c + 4 * i), inv);
        const float32x4_t top = vrndaq_f32(vmulq_f32(v, i255));
        h[i] = vcvtq_s32_f32(top);
        l[i] = vcvtaq_s32_f32(vmaxq_f32(neg, vminq_f32(lim, vfmsq_n_f32(v, top, 255.f))));
      }
      const uint32x2_t a = vreinterpret_u32_s8(vmovn_s16(vcombine_s16(vmovn_s32(h[0]), vmovn_s32(h[1]))));
      const uint32x2_t b = vreinterpret_u32_s8(vmovn_s16(vcombine_s16(vmovn_s32(l[0]), vmovn_s32(l[1]))));
      vst1_lane_u32(reinterpret_cast<uint32_t*>(hi + at + c * 16), a, 0);
      vst1_lane_u32(reinterpret_cast<uint32_t*>(hi + at + c * 16 + 64), a, 1);
      vst1_lane_u32(reinterpret_cast<uint32_t*>(lo + at + c * 16), b, 0);
      vst1_lane_u32(reinterpret_cast<uint32_t*>(lo + at + c * 16 + 64), b, 1);
    }
  }
}

struct SmeWideJob {
  const int8_t* w;      // Wide8::w: groups of 8 outputs
  const float* scales;  // Wide8::scale
  const int8_t* hi;     // pack_act_rows16
  const int8_t* lo;
  const float* step;    // of the rows
  float* y;
  uint64_t panel_bytes, chunks, act_bytes, ystride, output_blocks, row_blocks;  // cols / 8; 16 rows' codes; bytes
};

// y = W x for row_blocks blocks of 16 rows x output_blocks blocks of 32 outputs.
__attribute__((noinline)) inline void smopa_wide(const SmeWideJob* job) {
  __asm__ volatile(
      ".arch_extension sme\n"
      "smstart\n"
      "ptrue p0.b\n"
      "mov w4, #0x437f0000\n"  // 255.f
      "dup z30.s, w4\n"
      "ldr x13, [%[j], #48]\n"  // panel_bytes
      "mov x1, #0\n"            // output block
      "20:\n"
      "mov x2, #0\n"            // row block
      "21:\n"
      "ldr x3, [%[j], #0]\n"
      "lsl x4, x1, #2\n"
      "madd x3, x4, x13, x3\n"
      "add x4, x3, x13\n"
      "add x5, x4, x13\n"
      "add x6, x5, x13\n"
      "ldr x9, [%[j], #64]\n"   // act_bytes
      "mul x9, x9, x2\n"
      "ldr x7, [%[j], #16]\n"
      "add x7, x7, x9\n"        // hi
      "ldr x8, [%[j], #24]\n"
      "add x8, x8, x9\n"        // lo
      "zero {za}\n"
      "ldr x10, [%[j], #56]\n"  // chunks of 8 columns
      "22:\n"
      "ld1b {z0.b}, p0/z, [x3]\n ld1b {z1.b}, p0/z, [x4]\n ld1b {z2.b}, p0/z, [x5]\n ld1b {z3.b}, p0/z, [x6]\n"
      "add x3, x3, #64\n add x4, x4, #64\n add x5, x5, #64\n add x6, x6, #64\n"
      "uzp1 z8.s, z0.s, z1.s\n uzp2 z9.s, z0.s, z1.s\n uzp1 z10.s, z2.s, z3.s\n uzp2 z11.s, z2.s, z3.s\n"
      "ld1b {z16.b}, p0/z, [x7]\n ld1b {z17.b}, p0/z, [x7, #1, mul vl]\n"
      "ld1b {z18.b}, p0/z, [x8]\n ld1b {z19.b}, p0/z, [x8, #1, mul vl]\n"
      "add x7, x7, #128\n add x8, x8, #128\n"
      "smopa za0.s, p0/m, p0/m, z16.b, z8.b\n smopa za1.s, p0/m, p0/m, z16.b, z10.b\n"
      "smopa za2.s, p0/m, p0/m, z18.b, z8.b\n smopa za3.s, p0/m, p0/m, z18.b, z10.b\n"
      "smopa za0.s, p0/m, p0/m, z17.b, z9.b\n smopa za1.s, p0/m, p0/m, z17.b, z11.b\n"
      "smopa za2.s, p0/m, p0/m, z19.b, z9.b\n smopa za3.s, p0/m, p0/m, z19.b, z11.b\n"
      "subs x10, x10, #1\n"
      "b.ne 22b\n"
      "ldr x9, [%[j], #8]\n"    // scales of the 32 outputs
      "add x9, x9, x1, lsl #7\n"
      "ld1w {z24.s}, p0/z, [x9]\n ld1w {z25.s}, p0/z, [x9, #1, mul vl]\n"
      "ldr x10, [%[j], #40]\n"  // y
      "ldr x11, [%[j], #72]\n"  // ystride
      "lsl x16, x2, #4\n"
      "madd x10, x16, x11, x10\n"
      "add x10, x10, x1, lsl #7\n"
      "ldr x3, [%[j], #32]\n"   // steps
      "add x3, x3, x16, lsl #2\n"
      "mov w12, #0\n"
      "23:\n"
      "mov z0.s, p0/m, za0h.s[w12, 0]\n mov z1.s, p0/m, za1h.s[w12, 0]\n"
      "mov z2.s, p0/m, za2h.s[w12, 0]\n mov z3.s, p0/m, za3h.s[w12, 0]\n"
      "scvtf z0.s, p0/m, z0.s\n scvtf z1.s, p0/m, z1.s\n scvtf z2.s, p0/m, z2.s\n scvtf z3.s, p0/m, z3.s\n"
      "fmla z2.s, p0/m, z0.s, z30.s\n fmla z3.s, p0/m, z1.s, z30.s\n"  // lo + 255 hi
      "fmul z2.s, z2.s, z24.s\n fmul z3.s, z3.s, z25.s\n"
      "ld1rw {z4.s}, p0/z, [x3]\n"
      "fmul z2.s, z2.s, z4.s\n fmul z3.s, z3.s, z4.s\n"
      "st1w {z2.s}, p0, [x10]\n st1w {z3.s}, p0, [x10, #1, mul vl]\n"
      "add x10, x10, x11\n add x3, x3, #4\n"
      "add w12, w12, #1\n"
      "cmp w12, #16\n"
      "b.ne 23b\n"
      "add x2, x2, #1\n"
      "ldr x3, [%[j], #88]\n"
      "cmp x2, x3\n"
      "b.ne 21b\n"
      "add x1, x1, #1\n"
      "ldr x3, [%[j], #80]\n"
      "cmp x1, x3\n"
      "b.ne 20b\n"
      "smstop\n"
      :
      : [j] "r"(job)
      : "memory", "cc", "x1", "x2", "x3", "x4", "x5", "x6", "x7", "x8", "x9", "x10", "x11", "x12", "x13", "x16",
        "v0", "v1", "v2", "v3", "v4", "v5", "v6", "v7", "v8", "v9", "v10", "v11", "v12", "v13", "v14", "v15", "v16",
        "v17", "v18", "v19", "v20", "v21", "v22", "v23", "v24", "v25", "v26", "v27", "v28", "v29", "v30", "v31");
}

inline size_t Wide8::sme_mm(const float* x, size_t xstride, size_t n, float* y, size_t ystride) const {
  // whole blocks of 32 outputs only; from 6 rows a last block of 16 is padded, fewer are left to mm
  const size_t panels = scale.size() / 8;
  if (panels % 4 != 0 || rows != panels * 8 || cols % 8 != 0) return 0;
  const size_t done = n / 16 * 16 + (n % 16 >= 6 ? n % 16 : 0);
  if (done == 0 || !sme_usable() || !sme_state_idle()) return 0;
  const SmeClaim claim;
  if (!claim.unit) return 0;
  constexpr size_t kRows = 32;  // packed at a time: 64 x cols bytes of codes
  auto& hi = claim.unit->codes;
  auto& lo = claim.unit->low;
  auto& steps = claim.unit->steps;
  auto& spill = claim.unit->spill;
  for (size_t at = 0; at < done; at += kRows) {
    const size_t m = std::min(kRows, done - at), padded = (m + 15) / 16 * 16;
    hi.resize(padded * cols);
    lo.resize(padded * cols);
    steps.resize(padded);
    pack_act_rows16(x + at * xstride, xstride, m, cols, hi.data(), lo.data(), steps.data());
    const size_t full = m / 16 * 16;
    for (int part = 0; part < 2; ++part) {  // the whole blocks in place, then a padded one through spill
      const size_t first = part ? full : 0, count = part ? m - full : full;
      if (count == 0) continue;
      float* out = y + (at + first) * ystride;
      size_t stride = ystride;
      if (part) spill.resize(16 * rows), out = spill.data(), stride = rows;
      const SmeWideJob job{w.data(), scale.data(), hi.data() + first * cols, lo.data() + first * cols, steps.data() + first, out,
                           cols * 8, cols / 8, 16 * cols, stride * sizeof(float), panels / 4, (count + 15) / 16};
      smopa_wide(&job);
      for (size_t r = 0; part && r < count; ++r) std::memcpy(y + (at + first + r) * ystride, out + r * stride, rows * sizeof(float));
    }
  }
  return done;
}
#endif
#elif defined(TA_X86)
#if defined(__GNUC__) || defined(__clang__)
#define TA_VNNI __attribute__((target("avx512f,avx512bw,avx512vnni")))
#else
#define TA_VNNI
#endif

// One row of x as int16 with |code| <= top; returns the step of the codes.
TA_VNNI inline float codes16(const float* x, size_t n, float top, int16_t* out) {
  const auto lanes = [n](size_t i) { return static_cast<__mmask16>(n - i >= 16 ? 0xFFFF : (1u << (n - i)) - 1); };
  __m512 mx = _mm512_setzero_ps();
  for (size_t i = 0; i < n; i += 16) mx = _mm512_max_ps(mx, _mm512_abs_ps(_mm512_maskz_loadu_ps(lanes(i), x + i)));
  const float max = _mm512_reduce_max_ps(mx);
  const __m512 inv = _mm512_set1_ps(max > 0 ? top / max : 0.f);
  for (size_t i = 0; i < n; i += 16) {
    const __m512i q = _mm512_cvtps_epi32(_mm512_mul_ps(_mm512_maskz_loadu_ps(lanes(i), x + i), inv));
    _mm512_mask_cvtsepi32_storeu_epi16(out + i, lanes(i), q);
  }
  return max / top;
}

// Groups g .. g + P - 1 of 16 rows against M rows of x.
template <int P, int M>
TA_VNNI void vnni_run(const Wide8& w, size_t g, const int16_t* const* a, const float* step, float* const* y) {
  constexpr size_t kExact = 512;  // columns an int32 sum holds: 512 * 127 * 32767 < 2^31
  __m512 sum[P][M];
  #pragma GCC unroll 4
  for (auto& r : sum)
    #pragma GCC unroll 4
    for (__m512& v : r) v = _mm512_setzero_ps();
  const int8_t* b = w.w.data() + g * 16 * w.cols;
  for (size_t from = 0; from < w.cols; from += kExact) {
    __m512i acc[P][M];
    #pragma GCC unroll 4
    for (auto& r : acc)
      #pragma GCC unroll 4
      for (__m512i& v : r) v = _mm512_setzero_si512();
    for (size_t c = from; c < std::min(w.cols, from + kExact); c += 2) {
      __m512i bv[P];
      #pragma GCC unroll 4
      for (int i = 0; i < P; ++i) {
        bv[i] = _mm512_cvtepi8_epi16(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(b + static_cast<size_t>(i) * 16 * w.cols + c * 16)));
      }
      #pragma GCC unroll 4
      for (int j = 0; j < M; ++j) {
        int32_t two;
        std::memcpy(&two, a[j] + c, 4);
        const __m512i x = _mm512_set1_epi32(two);
        #pragma GCC unroll 4
        for (int i = 0; i < P; ++i) acc[i][j] = _mm512_dpwssd_epi32(acc[i][j], bv[i], x);
      }
    }
    #pragma GCC unroll 4
    for (int i = 0; i < P; ++i)
      #pragma GCC unroll 4
      for (int j = 0; j < M; ++j) sum[i][j] = _mm512_add_ps(sum[i][j], _mm512_cvtepi32_ps(acc[i][j]));
  }
  #pragma GCC unroll 4
  for (int i = 0; i < P; ++i) {
    const size_t at = (g + static_cast<size_t>(i)) * 16;
    const __mmask16 rows = static_cast<__mmask16>(w.rows - at >= 16 ? 0xFFFF : (1u << (w.rows - at)) - 1);
    const __m512 scale = _mm512_loadu_ps(w.scale.data() + at);
    #pragma GCC unroll 4
    for (int j = 0; j < M; ++j) {
      _mm512_mask_storeu_ps(y[j] + at, rows, _mm512_mul_ps(sum[i][j], _mm512_mul_ps(scale, _mm512_set1_ps(step[j]))));
    }
  }
}

template <int M>
TA_VNNI void vnni_groups(const Wide8& w, const int16_t* const* a, const float* step, float* const* y) {
  const size_t groups = w.scale.size() / 16;
  size_t g = 0;
  for (; g + 4 <= groups; g += 4) vnni_run<4, M>(w, g, a, step, y);
  for (; g < groups; ++g) vnni_run<1, M>(w, g, a, step, y);
}

TA_VNNI inline void Wide8::mm(const float* const* x, int m, float* const* y) const {
  thread_local std::vector<int16_t> act;
  act.resize(static_cast<size_t>(m) * cols);
  const int16_t* a[4] = {};
  float step[4] = {};
  for (int j = 0; j < m; ++j) {
    a[j] = act.data() + static_cast<size_t>(j) * cols;
    step[j] = codes16(x[j], cols, 32767.f, act.data() + static_cast<size_t>(j) * cols);
  }
  switch (m) {
    case 1: return vnni_groups<1>(*this, a, step, y);
    case 2: return vnni_groups<2>(*this, a, step, y);
    case 3: return vnni_groups<3>(*this, a, step, y);
    default: return vnni_groups<4>(*this, a, step, y);
  }
}
#else
inline void Wide8::mm(const float* const*, int, float* const*) const {}  // never packed: usable() is false
#endif

}  // namespace tinyasr

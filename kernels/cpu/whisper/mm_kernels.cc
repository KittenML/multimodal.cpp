// Multimodal.cpp whisper CPU kernels. See mm_kernels.h.
#include "mm_kernels.h"

#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <immintrin.h>
#include <x86intrin.h>

namespace vcw_cpu {

void* aligned_alloc64(size_t bytes) {
  void* p = nullptr;
  if (posix_memalign(&p, 64, bytes ? bytes : 64) != 0) return nullptr;
  return p;
}
void aligned_free(void* p) { free(p); }

GemmTune& gemm_tune() {
  static GemmTune t;
  return t;
}

void widen_f16(const uint16_t* src, float* dst, size_t n) {
  size_t i = 0;
  for (; i + 8 <= n; i += 8)
    _mm256_storeu_ps(dst + i, _mm256_cvtph_ps(_mm_loadu_si128((const __m128i*)(src + i))));
  for (; i < n; ++i) dst[i] = _cvtsh_ss(src[i]);
}

// ---------------------------------------------------------------- vector math
static inline __m256 exp8(__m256 x) {
  // Cephes-style expf: |rel err| ~ 1-2 ulp on [-87, 88]
  const __m256 hi = _mm256_set1_ps(88.3762626647949f), lo = _mm256_set1_ps(-87.3365478515625f);
  x = _mm256_min_ps(_mm256_max_ps(x, lo), hi);
  __m256 fx = _mm256_round_ps(_mm256_mul_ps(x, _mm256_set1_ps(1.44269504088896341f)),
                              _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
  __m256 r = _mm256_fnmadd_ps(fx, _mm256_set1_ps(0.693359375f), x);
  r = _mm256_fnmadd_ps(fx, _mm256_set1_ps(-2.12194440e-4f), r);
  __m256 y = _mm256_set1_ps(1.9875691500E-4f);
  y = _mm256_fmadd_ps(y, r, _mm256_set1_ps(1.3981999507E-3f));
  y = _mm256_fmadd_ps(y, r, _mm256_set1_ps(8.3334519073E-3f));
  y = _mm256_fmadd_ps(y, r, _mm256_set1_ps(4.1665795894E-2f));
  y = _mm256_fmadd_ps(y, r, _mm256_set1_ps(1.6666665459E-1f));
  y = _mm256_fmadd_ps(y, r, _mm256_set1_ps(5.0000001201E-1f));
  y = _mm256_fmadd_ps(y, _mm256_mul_ps(r, r), _mm256_add_ps(r, _mm256_set1_ps(1.0f)));
  __m256i e = _mm256_cvtps_epi32(fx);
  e = _mm256_slli_epi32(_mm256_add_epi32(e, _mm256_set1_epi32(127)), 23);
  return _mm256_mul_ps(y, _mm256_castsi256_ps(e));
}

// PyTorch's AVX2 Vectorized<float>::erf (Abramowitz-Stegun 7.1.26), which ATen's exact GELU uses on CPU.
static inline __m256 erf8(__m256 v) {
  const __m256 neg_zero = _mm256_set1_ps(-0.f), one = _mm256_set1_ps(1.0f);
  const __m256 p = _mm256_set1_ps(0.3275911f), p1 = _mm256_set1_ps(0.254829592f), p2 = _mm256_set1_ps(-0.284496736f),
               p3 = _mm256_set1_ps(1.421413741f), p4 = _mm256_set1_ps(-1.453152027f), p5 = _mm256_set1_ps(1.061405429f);
  __m256 sign = _mm256_and_ps(neg_zero, v);
  __m256 a = _mm256_xor_ps(sign, v);
  __m256 t = _mm256_div_ps(one, _mm256_fmadd_ps(p, a, one));
  __m256 r = _mm256_fmadd_ps(_mm256_fmadd_ps(_mm256_fmadd_ps(_mm256_fmadd_ps(p5, t, p4), t, p3), t, p2), t, p1);
  __m256 e = exp8(_mm256_xor_ps(neg_zero, _mm256_mul_ps(v, v)));
  __m256 y = _mm256_fmadd_ps(_mm256_mul_ps(_mm256_xor_ps(neg_zero, e), t), r, one);
  return _mm256_xor_ps(sign, y);
}

static inline __m256 gelu8(__m256 x) {
  const __m256 half = _mm256_set1_ps(0.5f), one = _mm256_set1_ps(1.0f), a = _mm256_set1_ps(0.70710678118654752440f);
  return _mm256_mul_ps(_mm256_mul_ps(x, half), _mm256_add_ps(one, erf8(_mm256_mul_ps(x, a))));
}

void exp_inplace(float* x, int n) {
  int i = 0;
  for (; i + 8 <= n; i += 8) _mm256_storeu_ps(x + i, exp8(_mm256_loadu_ps(x + i)));
  if (i < n) {
    float t[8] = {0};
    std::memcpy(t, x + i, (n - i) * sizeof(float));
    _mm256_storeu_ps(t, exp8(_mm256_loadu_ps(t)));
    std::memcpy(x + i, t, (n - i) * sizeof(float));
  }
}
float gelu_ref(float x) { return 0.5f * x * (1.0f + std::erf(x * 0.70710678118654752440f)); }
void gelu_inplace(float* x, int n) {
  int i = 0;
  for (; i + 8 <= n; i += 8) _mm256_storeu_ps(x + i, gelu8(_mm256_loadu_ps(x + i)));
  if (i < n) {
    float t[8] = {0};
    std::memcpy(t, x + i, (n - i) * sizeof(float));
    _mm256_storeu_ps(t, gelu8(_mm256_loadu_ps(t)));
    std::memcpy(x + i, t, (n - i) * sizeof(float));
  }
}

// ---------------------------------------------------------------- packing
static void alloc_bias(PackedW& out, const uint16_t* bias_f16) {
  out.bias.resize((size_t)out.NP * 16);
  std::memset(out.bias.data(), 0, sizeof(float) * out.NP * 16);
  out.has_bias = bias_f16 != nullptr;
  if (bias_f16) widen_f16(bias_f16, out.bias.data(), out.N);
}

void pack_weight(PackedW& out, const uint16_t* W, int N, int K, const uint16_t* bias_f16) {
  out.N = N; out.K = K; out.NP = (N + 15) / 16;
  out.w.resize((size_t)out.NP * K * 16);
  uint16_t* w = out.w.data();
  for (int p = 0; p < out.NP; ++p)
    for (int k = 0; k < K; ++k)
      for (int i = 0; i < 16; ++i) {
        int n = p * 16 + i;
        w[((size_t)p * K + k) * 16 + i] = n < N ? W[(size_t)n * K + k] : 0;
      }
  alloc_bias(out, bias_f16);
}

void pack_conv_weight(PackedW& out, const uint16_t* W, int N, int C, const uint16_t* bias_f16) {
  const int K = 3 * C;
  out.N = N; out.K = K; out.NP = (N + 15) / 16;
  out.w.resize((size_t)out.NP * K * 16);
  uint16_t* w = out.w.data();
  for (int p = 0; p < out.NP; ++p)
    for (int kk = 0; kk < 3; ++kk)
      for (int c = 0; c < C; ++c)
        for (int i = 0; i < 16; ++i) {
          int n = p * 16 + i;
          w[((size_t)p * K + kk * C + c) * 16 + i] = n < N ? W[((size_t)n * C + c) * 3 + kk] : 0;
        }
  alloc_bias(out, bias_f16);
}

// ---------------------------------------------------------------- 6x16 micro-kernel
// a: packed A [kc][6]; b: fp32 B [kc][16]; c: tile origin with row stride ldc.
static inline void ukr_6x16(int kc, const float* __restrict a, const float* __restrict b, float* __restrict c,
                            int ldc, bool zero_init, bool last, const float* bias, int epi) {
  __m256 c00, c01, c10, c11, c20, c21, c30, c31, c40, c41, c50, c51;
  if (zero_init) {
    c00 = c01 = c10 = c11 = c20 = c21 = c30 = c31 = c40 = c41 = c50 = c51 = _mm256_setzero_ps();
  } else {
    c00 = _mm256_loadu_ps(c + 0 * ldc); c01 = _mm256_loadu_ps(c + 0 * ldc + 8);
    c10 = _mm256_loadu_ps(c + 1 * ldc); c11 = _mm256_loadu_ps(c + 1 * ldc + 8);
    c20 = _mm256_loadu_ps(c + 2 * ldc); c21 = _mm256_loadu_ps(c + 2 * ldc + 8);
    c30 = _mm256_loadu_ps(c + 3 * ldc); c31 = _mm256_loadu_ps(c + 3 * ldc + 8);
    c40 = _mm256_loadu_ps(c + 4 * ldc); c41 = _mm256_loadu_ps(c + 4 * ldc + 8);
    c50 = _mm256_loadu_ps(c + 5 * ldc); c51 = _mm256_loadu_ps(c + 5 * ldc + 8);
  }
#pragma GCC unroll 4
  for (int k = 0; k < kc; ++k) {
    const __m256 b0 = _mm256_load_ps(b), b1 = _mm256_load_ps(b + 8);
    __m256 av;
    av = _mm256_broadcast_ss(a + 0); c00 = _mm256_fmadd_ps(av, b0, c00); c01 = _mm256_fmadd_ps(av, b1, c01);
    av = _mm256_broadcast_ss(a + 1); c10 = _mm256_fmadd_ps(av, b0, c10); c11 = _mm256_fmadd_ps(av, b1, c11);
    av = _mm256_broadcast_ss(a + 2); c20 = _mm256_fmadd_ps(av, b0, c20); c21 = _mm256_fmadd_ps(av, b1, c21);
    av = _mm256_broadcast_ss(a + 3); c30 = _mm256_fmadd_ps(av, b0, c30); c31 = _mm256_fmadd_ps(av, b1, c31);
    av = _mm256_broadcast_ss(a + 4); c40 = _mm256_fmadd_ps(av, b0, c40); c41 = _mm256_fmadd_ps(av, b1, c41);
    av = _mm256_broadcast_ss(a + 5); c50 = _mm256_fmadd_ps(av, b0, c50); c51 = _mm256_fmadd_ps(av, b1, c51);
    a += 6;
    b += 16;
  }
  if (last) {
    if (bias) {
      const __m256 b0 = _mm256_loadu_ps(bias), b1 = _mm256_loadu_ps(bias + 8);
      c00 = _mm256_add_ps(c00, b0); c01 = _mm256_add_ps(c01, b1);
      c10 = _mm256_add_ps(c10, b0); c11 = _mm256_add_ps(c11, b1);
      c20 = _mm256_add_ps(c20, b0); c21 = _mm256_add_ps(c21, b1);
      c30 = _mm256_add_ps(c30, b0); c31 = _mm256_add_ps(c31, b1);
      c40 = _mm256_add_ps(c40, b0); c41 = _mm256_add_ps(c41, b1);
      c50 = _mm256_add_ps(c50, b0); c51 = _mm256_add_ps(c51, b1);
    }
    if (epi == EPI_GELU) {
      c00 = gelu8(c00); c01 = gelu8(c01); c10 = gelu8(c10); c11 = gelu8(c11);
      c20 = gelu8(c20); c21 = gelu8(c21); c30 = gelu8(c30); c31 = gelu8(c31);
      c40 = gelu8(c40); c41 = gelu8(c41); c50 = gelu8(c50); c51 = gelu8(c51);
    }
  }
  _mm256_storeu_ps(c + 0 * ldc, c00); _mm256_storeu_ps(c + 0 * ldc + 8, c01);
  _mm256_storeu_ps(c + 1 * ldc, c10); _mm256_storeu_ps(c + 1 * ldc + 8, c11);
  _mm256_storeu_ps(c + 2 * ldc, c20); _mm256_storeu_ps(c + 2 * ldc + 8, c21);
  _mm256_storeu_ps(c + 3 * ldc, c30); _mm256_storeu_ps(c + 3 * ldc + 8, c31);
  _mm256_storeu_ps(c + 4 * ldc, c40); _mm256_storeu_ps(c + 4 * ldc + 8, c41);
  _mm256_storeu_ps(c + 5 * ldc, c50); _mm256_storeu_ps(c + 5 * ldc + 8, c51);
}

// Same as ukr_6x16 but A is read in place: row i of the 6-row panel at a + i*lda (no packing pass).
// Every accumulator sees the same a*b products in the same k order, so results are bit-identical.
static inline void ukr_6x16_rows(int kc, const float* __restrict a, size_t lda, const float* __restrict b,
                                 float* __restrict c, int ldc, bool zero_init, bool last, const float* bias, int epi) {
  const float *a0 = a, *a1 = a + lda, *a2 = a + 2 * lda, *a3 = a + 3 * lda, *a4 = a + 4 * lda, *a5 = a + 5 * lda;
  __m256 c00, c01, c10, c11, c20, c21, c30, c31, c40, c41, c50, c51;
  if (zero_init) {
    c00 = c01 = c10 = c11 = c20 = c21 = c30 = c31 = c40 = c41 = c50 = c51 = _mm256_setzero_ps();
  } else {
    c00 = _mm256_loadu_ps(c + 0 * ldc); c01 = _mm256_loadu_ps(c + 0 * ldc + 8);
    c10 = _mm256_loadu_ps(c + 1 * ldc); c11 = _mm256_loadu_ps(c + 1 * ldc + 8);
    c20 = _mm256_loadu_ps(c + 2 * ldc); c21 = _mm256_loadu_ps(c + 2 * ldc + 8);
    c30 = _mm256_loadu_ps(c + 3 * ldc); c31 = _mm256_loadu_ps(c + 3 * ldc + 8);
    c40 = _mm256_loadu_ps(c + 4 * ldc); c41 = _mm256_loadu_ps(c + 4 * ldc + 8);
    c50 = _mm256_loadu_ps(c + 5 * ldc); c51 = _mm256_loadu_ps(c + 5 * ldc + 8);
  }
#pragma GCC unroll 4
  for (int k = 0; k < kc; ++k) {
    const __m256 b0 = _mm256_load_ps(b + (size_t)k * 16), b1 = _mm256_load_ps(b + (size_t)k * 16 + 8);
    __m256 av;
    av = _mm256_broadcast_ss(a0 + k); c00 = _mm256_fmadd_ps(av, b0, c00); c01 = _mm256_fmadd_ps(av, b1, c01);
    av = _mm256_broadcast_ss(a1 + k); c10 = _mm256_fmadd_ps(av, b0, c10); c11 = _mm256_fmadd_ps(av, b1, c11);
    av = _mm256_broadcast_ss(a2 + k); c20 = _mm256_fmadd_ps(av, b0, c20); c21 = _mm256_fmadd_ps(av, b1, c21);
    av = _mm256_broadcast_ss(a3 + k); c30 = _mm256_fmadd_ps(av, b0, c30); c31 = _mm256_fmadd_ps(av, b1, c31);
    av = _mm256_broadcast_ss(a4 + k); c40 = _mm256_fmadd_ps(av, b0, c40); c41 = _mm256_fmadd_ps(av, b1, c41);
    av = _mm256_broadcast_ss(a5 + k); c50 = _mm256_fmadd_ps(av, b0, c50); c51 = _mm256_fmadd_ps(av, b1, c51);
  }
  if (last) {
    if (bias) {
      const __m256 b0 = _mm256_loadu_ps(bias), b1 = _mm256_loadu_ps(bias + 8);
      c00 = _mm256_add_ps(c00, b0); c01 = _mm256_add_ps(c01, b1);
      c10 = _mm256_add_ps(c10, b0); c11 = _mm256_add_ps(c11, b1);
      c20 = _mm256_add_ps(c20, b0); c21 = _mm256_add_ps(c21, b1);
      c30 = _mm256_add_ps(c30, b0); c31 = _mm256_add_ps(c31, b1);
      c40 = _mm256_add_ps(c40, b0); c41 = _mm256_add_ps(c41, b1);
      c50 = _mm256_add_ps(c50, b0); c51 = _mm256_add_ps(c51, b1);
    }
    if (epi == EPI_GELU) {
      c00 = gelu8(c00); c01 = gelu8(c01); c10 = gelu8(c10); c11 = gelu8(c11);
      c20 = gelu8(c20); c21 = gelu8(c21); c30 = gelu8(c30); c31 = gelu8(c31);
      c40 = gelu8(c40); c41 = gelu8(c41); c50 = gelu8(c50); c51 = gelu8(c51);
    }
  }
  _mm256_storeu_ps(c + 0 * ldc, c00); _mm256_storeu_ps(c + 0 * ldc + 8, c01);
  _mm256_storeu_ps(c + 1 * ldc, c10); _mm256_storeu_ps(c + 1 * ldc + 8, c11);
  _mm256_storeu_ps(c + 2 * ldc, c20); _mm256_storeu_ps(c + 2 * ldc + 8, c21);
  _mm256_storeu_ps(c + 3 * ldc, c30); _mm256_storeu_ps(c + 3 * ldc + 8, c31);
  _mm256_storeu_ps(c + 4 * ldc, c40); _mm256_storeu_ps(c + 4 * ldc + 8, c41);
  _mm256_storeu_ps(c + 5 * ldc, c50); _mm256_storeu_ps(c + 5 * ldc + 8, c51);
}

// Edge-safe wrapper: mr x nr valid region.
static inline void ukr_edge(int kc, const float* a, const float* b, float* c, int ldc, int mr, int nr,
                            bool zero_init, bool last, const float* bias, int epi) {
  if (mr == 6 && nr == 16) {
    ukr_6x16(kc, a, b, c, ldc, zero_init, last, bias, epi);
    return;
  }
  alignas(64) float t[6 * 16];
  if (!zero_init) {
    std::memset(t, 0, sizeof(t));
    for (int r = 0; r < mr; ++r) std::memcpy(t + r * 16, c + (size_t)r * ldc, nr * sizeof(float));
  }
  ukr_6x16(kc, a, b, t, 16, zero_init, last, bias, epi);
  for (int r = 0; r < mr; ++r) std::memcpy(c + (size_t)r * ldc, t + r * 16, nr * sizeof(float));
}

// 8x8 transpose of r[0..7] in place: r[k] = (r0[k], r1[k], ..., r7[k]).
static inline void transpose8(__m256 r[8]) {
  __m256 t0 = _mm256_unpacklo_ps(r[0], r[1]), t1 = _mm256_unpackhi_ps(r[0], r[1]);
  __m256 t2 = _mm256_unpacklo_ps(r[2], r[3]), t3 = _mm256_unpackhi_ps(r[2], r[3]);
  __m256 t4 = _mm256_unpacklo_ps(r[4], r[5]), t5 = _mm256_unpackhi_ps(r[4], r[5]);
  __m256 t6 = _mm256_unpacklo_ps(r[6], r[7]), t7 = _mm256_unpackhi_ps(r[6], r[7]);
  __m256 u0 = _mm256_shuffle_ps(t0, t2, 0x44), u1 = _mm256_shuffle_ps(t0, t2, 0xEE);
  __m256 u2 = _mm256_shuffle_ps(t1, t3, 0x44), u3 = _mm256_shuffle_ps(t1, t3, 0xEE);
  __m256 u4 = _mm256_shuffle_ps(t4, t6, 0x44), u5 = _mm256_shuffle_ps(t4, t6, 0xEE);
  __m256 u6 = _mm256_shuffle_ps(t5, t7, 0x44), u7 = _mm256_shuffle_ps(t5, t7, 0xEE);
  r[0] = _mm256_permute2f128_ps(u0, u4, 0x20); r[1] = _mm256_permute2f128_ps(u1, u5, 0x20);
  r[2] = _mm256_permute2f128_ps(u2, u6, 0x20); r[3] = _mm256_permute2f128_ps(u3, u7, 0x20);
  r[4] = _mm256_permute2f128_ps(u0, u4, 0x31); r[5] = _mm256_permute2f128_ps(u1, u5, 0x31);
  r[6] = _mm256_permute2f128_ps(u2, u6, 0x31); r[7] = _mm256_permute2f128_ps(u3, u7, 0x31);
}

// Store the first 6 lanes of t[0..7] to d + k*6 (k = 0..7). Each 8-wide store spills 2 lanes into the next slot,
// overwritten by the next store; the final store spills 2 floats past d + 48 (caller guarantees slack or order).
static inline void store6x8_spill(const __m256 t[8], float* d) {
  for (int k = 0; k < 8; ++k) _mm256_storeu_ps(d + k * 6, t[k]);
}
static inline void store6x8_exact(const __m256 t[8], float* d) {
  for (int k = 0; k < 7; ++k) _mm256_storeu_ps(d + k * 6, t[k]);
  alignas(32) float tmp[8];
  _mm256_store_ps(tmp, t[7]);
  std::memcpy(d + 42, tmp, 6 * sizeof(float));
}

// A rows [r*6, r*6+6) -> ap[k*6 + i], zero rows beyond M.
static void pack_a_panel(const float* A, int lda, int M, int K, int r, float* ap) {
  const float* rows[6];
  int valid = std::min(6, M - r * 6);
  for (int i = 0; i < 6; ++i) rows[i] = i < valid ? A + (size_t)(r * 6 + i) * lda : nullptr;
  if (valid == 6) {
    int k = 0;
    __m256 t[8];
    t[6] = t[7] = _mm256_setzero_ps();
    for (; k + 8 <= K; k += 8) {
      for (int i = 0; i < 6; ++i) t[i] = _mm256_loadu_ps(rows[i] + k);
      t[6] = t[7] = _mm256_setzero_ps();
      transpose8(t);
      if (k + 8 < K) store6x8_spill(t, ap + (size_t)k * 6);
      else store6x8_exact(t, ap + (size_t)k * 6);
    }
    for (; k < K; ++k)
      for (int i = 0; i < 6; ++i) ap[(size_t)k * 6 + i] = rows[i][k];
  } else {
    for (int k = 0; k < K; ++k)
      for (int i = 0; i < 6; ++i) ap[(size_t)k * 6 + i] = rows[i] ? rows[i][k] : 0.f;
  }
}

// ---------------------------------------------------------------- small-M path (decoder)
template <int R>
static inline void small_rows(const float* A, int lda, const uint16_t* wp, int K, float* acc /*R*16*/) {
  __m256 c0[R], c1[R];
  for (int r = 0; r < R; ++r) c0[r] = c1[r] = _mm256_setzero_ps();
  for (int k = 0; k < K; ++k) {
    const __m256 w0 = _mm256_cvtph_ps(_mm_load_si128((const __m128i*)(wp + (size_t)k * 16)));
    const __m256 w1 = _mm256_cvtph_ps(_mm_load_si128((const __m128i*)(wp + (size_t)k * 16 + 8)));
    for (int r = 0; r < R; ++r) {
      const __m256 av = _mm256_broadcast_ss(A + (size_t)r * lda + k);
      c0[r] = _mm256_fmadd_ps(av, w0, c0[r]);
      c1[r] = _mm256_fmadd_ps(av, w1, c1[r]);
    }
  }
  for (int r = 0; r < R; ++r) {
    _mm256_storeu_ps(acc + r * 16, c0[r]);
    _mm256_storeu_ps(acc + r * 16 + 8, c1[r]);
  }
}

static void gemm_small(ThreadPool& tp, const float* A, int lda, int M, const PackedW& W, float* C, int ldc, Epi epi) {
  const int K = W.K, N = W.N, NP = W.NP;
  tp.run([&](int t, int n) {
    int pb, pe;
    ThreadPool::split(NP, t, n, pb, pe);
    alignas(64) float acc[6 * 16];
    for (int p = pb; p < pe; ++p) {
      const uint16_t* wp = W.w.data() + (size_t)p * K * 16;
      const int n0 = p * 16, nr = std::min(16, N - n0);
      for (int m0 = 0; m0 < M; m0 += 6) {
        const int R = std::min(6, M - m0);
        const float* Ar = A + (size_t)m0 * lda;
        switch (R) {
          case 1: small_rows<1>(Ar, lda, wp, K, acc); break;
          case 2: small_rows<2>(Ar, lda, wp, K, acc); break;
          case 3: small_rows<3>(Ar, lda, wp, K, acc); break;
          case 4: small_rows<4>(Ar, lda, wp, K, acc); break;
          case 5: small_rows<5>(Ar, lda, wp, K, acc); break;
          default: small_rows<6>(Ar, lda, wp, K, acc); break;
        }
        const float* bias = W.has_bias ? W.bias.data() + n0 : nullptr;
        for (int r = 0; r < R; ++r) {
          float* crow = C + (size_t)(m0 + r) * ldc + n0;
          float* a = acc + r * 16;
          if (bias)
            for (int i = 0; i < 16; ++i) a[i] += bias[i];
          if (epi == EPI_GELU) gelu_inplace(a, 16);
          if (epi == EPI_RESID) {
            for (int i = 0; i < nr; ++i) crow[i] += a[i];
          } else {
            std::memcpy(crow, a, nr * sizeof(float));
          }
        }
      }
    }
  });
}

// ---------------------------------------------------------------- large-M path (encoder)
void gemm(ThreadPool& tp, GemmScratch& s, const float* A, int lda, int M, const PackedW& W, float* C, int ldc, Epi epi) {
  const GemmTune& tune = gemm_tune();
  if (M <= tune.small_m) {
    gemm_small(tp, A, lda, M, W, C, ldc, epi);
    return;
  }
  const int K = W.K, N = W.N, NP = W.NP;
  const int MP = (M + 5) / 6;
  // shortcut: no-pack needs full 6-row panels and 16-wide N (every Whisper encoder shape); others keep packing
  const bool nopack = tune.nopack && M % 6 == 0 && N % 16 == 0;
  float* ap = nullptr;
  if (!nopack) {
    s.apack.resize((size_t)MP * 6 * K);
    ap = s.apack.data();
    tp.run([&](int t, int n) {
      int b, e;
      ThreadPool::split(MP, t, n, b, e);
      for (int r = b; r < e; ++r) pack_a_panel(A, lda, M, K, r, ap + (size_t)r * 6 * K);
    });
  }
  const int nth = tp.size();
  if ((int)s.bpanel.size() < nth) s.bpanel.resize(nth);
  const int kc = std::max(16, tune.kc);
  const int mcp = std::max(1, tune.mc / 6);
  tp.run([&](int t, int n) {
    int pb, pe;
    ThreadPool::split(NP, t, n, pb, pe);
    if (pb >= pe) return;
    ABuf<float>& bl = s.bpanel[t];
    bl.resize((size_t)kc * 16);
    float* bw = bl.data();
    for (int i0 = 0; i0 < MP; i0 += mcp) {
      const int i1 = std::min(MP, i0 + mcp);
      for (int k0 = 0; k0 < K; k0 += kc) {
        const int kcur = std::min(kc, K - k0);
        const bool first = k0 == 0, last = k0 + kcur == K;
        const bool zero_init = first && epi != EPI_RESID;
        for (int p = pb; p < pe; ++p) {
          widen_f16(W.w.data() + ((size_t)p * K + k0) * 16, bw, (size_t)kcur * 16);
          const int n0 = p * 16, nr = std::min(16, N - n0);
          const float* bias = (last && W.has_bias) ? W.bias.data() + n0 : nullptr;
          for (int ir = i0; ir < i1; ++ir) {
            if (nopack) {
              ukr_6x16_rows(kcur, A + (size_t)ir * 6 * lda + k0, (size_t)lda, bw, C + (size_t)ir * 6 * ldc + n0, ldc,
                            zero_init, last, bias, last ? (int)epi : 0);
              continue;
            }
            const int mr = std::min(6, M - ir * 6);
            ukr_edge(kcur, ap + ((size_t)ir * K + k0) * 6, bw, C + (size_t)ir * 6 * ldc + n0, ldc, mr, nr,
                     zero_init, last, bias, last ? (int)epi : 0);
          }
        }
      }
    }
  });
}

// ---------------------------------------------------------------- LayerNorm
void layer_norm_rows(const float* x, float* y, int M, int D, const float* g, const float* b, float eps) {
  for (int m = 0; m < M; ++m) {
    const float* xr = x + (size_t)m * D;
    float* yr = y + (size_t)m * D;
    __m256 s = _mm256_setzero_ps();
    int i = 0;
    for (; i + 8 <= D; i += 8) s = _mm256_add_ps(s, _mm256_loadu_ps(xr + i));
    alignas(32) float t[8];
    _mm256_store_ps(t, s);
    float sum = 0.f;
    for (int j = 0; j < 8; ++j) sum += t[j];
    for (; i < D; ++i) sum += xr[i];
    const float mean = sum / D;
    __m256 vm = _mm256_set1_ps(mean), v = _mm256_setzero_ps();
    for (i = 0; i + 8 <= D; i += 8) {
      __m256 d = _mm256_sub_ps(_mm256_loadu_ps(xr + i), vm);
      v = _mm256_fmadd_ps(d, d, v);
    }
    _mm256_store_ps(t, v);
    float var = 0.f;
    for (int j = 0; j < 8; ++j) var += t[j];
    for (; i < D; ++i) var += (xr[i] - mean) * (xr[i] - mean);
    var /= D;
    const float rstd = 1.0f / std::sqrt(var + eps);
    __m256 vr = _mm256_set1_ps(rstd);
    for (i = 0; i + 8 <= D; i += 8) {
      __m256 d = _mm256_mul_ps(_mm256_sub_ps(_mm256_loadu_ps(xr + i), vm), vr);
      _mm256_storeu_ps(yr + i, _mm256_fmadd_ps(d, _mm256_loadu_ps(g + i), _mm256_loadu_ps(b + i)));
    }
    for (; i < D; ++i) yr[i] = (xr[i] - mean) * rstd * g[i] + b[i];
  }
}

void layer_norm(ThreadPool& tp, const float* x, float* y, int M, int D, const float* g, const float* b, float eps) {
  if (M < 16) { layer_norm_rows(x, y, M, D, g, b, eps); return; }
  tp.run([&](int t, int n) {
    int rb, re;
    ThreadPool::split(M, t, n, rb, re);
    layer_norm_rows(x + (size_t)rb * D, y + (size_t)rb * D, re - rb, D, g, b, eps);
  });
}

// ---------------------------------------------------------------- attention building blocks
// kt[p][d][i] = K[p*16+i][d] (zero rows >= T); vp[p][j][i] = V[j][p*16+i]. hd must be a multiple of 16.
void pack_head_kv(const float* K, int ldk, const float* V, int ldv, int T, int hd, float* kt, float* vp) {
  const int TP = (T + 15) / 16;
  if (kt)
    for (int p = 0; p < TP; ++p)
      for (int i = 0; i < 16; ++i) {
        const int j = p * 16 + i;
        const float* kr = K + (size_t)j * ldk;
        for (int d = 0; d < hd; ++d) kt[((size_t)p * hd + d) * 16 + i] = j < T ? kr[d] : 0.f;
      }
  if (vp)
    for (int p = 0; p < hd / 16; ++p)
      for (int j = 0; j < T; ++j)
        std::memcpy(vp + ((size_t)p * T + j) * 16, V + (size_t)j * ldv + p * 16, 16 * sizeof(float));
}

static bool g_attn_count = false;
static std::atomic<unsigned long long> g_attn_cyc[4];
void attn_phase_enable(bool on) { g_attn_count = on; for (auto& c : g_attn_cyc) c.store(0); }
void attn_phase_read(unsigned long long out[4]) { for (int i = 0; i < 4; ++i) out[i] = g_attn_cyc[i].load(); }

size_t attn_qblock_scratch(int qn, int T, int hd) {
  const int mp = (qn + 5) / 6, TP = (T + 15) / 16;
  return (size_t)mp * 6 * hd + (size_t)mp * 6 * TP * 16 + (size_t)mp * 6 * T + 128;
}

// One block of qn (<= any) query rows against all T keys of one head (non-causal):
// out[r][0..hd) = softmax((q[r]*qscale) K^T) V. qscale must be exact (power of two).
void attn_qblock(const float* q, int ldq, int qn, float qscale, const float* kt, const float* vp, int T, int hd,
                 float* out, int ldo, float* scratch) {
  const int mp = (qn + 5) / 6, TP = (T + 15) / 16;
  unsigned long long c0 = g_attn_count ? __rdtsc() : 0, c1 = 0, c2 = 0, c3 = 0;
  float* qp = scratch;
  float* sc = qp + (size_t)mp * 6 * hd;
  float* pp = sc + (size_t)mp * 6 * TP * 16;
  for (int r = 0; r < mp; ++r)
    for (int d = 0; d < hd; ++d)
      for (int i = 0; i < 6; ++i) {
        const int qi = r * 6 + i;
        qp[((size_t)r * hd + d) * 6 + i] = qi < qn ? q[(size_t)qi * ldq + d] * qscale : 0.f;
      }
  const int lds = TP * 16;
  if (g_attn_count) c1 = __rdtsc();
  for (int p = 0; p < TP; ++p)
    for (int r = 0; r < mp; ++r)
      ukr_6x16(hd, qp + (size_t)r * hd * 6, kt + (size_t)p * hd * 16, sc + (size_t)r * 6 * lds + p * 16, lds, true,
               false, nullptr, 0);
  // softmax numerators exp(s - rowmax) written straight into packed-P layout [mp][T][6] (6x8 transposes);
  // normalisation by 1/rowsum is applied to the 64-wide output instead of the 1500-wide P.
  if (g_attn_count) c2 = __rdtsc();
  alignas(32) float inv[6 * 64];
  for (int r = 0; r < mp; ++r) {
    const float* srow[6];
    __m256 vmx[6], vs[6];
    for (int i = 0; i < 6; ++i) {
      srow[i] = sc + (size_t)(r * 6 + i) * lds;
      __m256 vm = _mm256_set1_ps(-INFINITY);
      int j = 0;
      for (; j + 8 <= T; j += 8) vm = _mm256_max_ps(vm, _mm256_loadu_ps(srow[i] + j));
      alignas(32) float tt[8];
      _mm256_store_ps(tt, vm);
      float mx = tt[0];
      for (int k = 1; k < 8; ++k) mx = std::max(mx, tt[k]);
      for (; j < T; ++j) mx = std::max(mx, srow[i][j]);
      vmx[i] = _mm256_set1_ps(mx);
      vs[i] = _mm256_setzero_ps();
    }
    float* pr = pp + (size_t)r * T * 6;
    int j = 0;
    __m256 t[8];
    for (; j + 8 <= T; j += 8) {
      for (int i = 0; i < 6; ++i) {
        t[i] = exp8(_mm256_sub_ps(_mm256_loadu_ps(srow[i] + j), vmx[i]));
        vs[i] = _mm256_add_ps(vs[i], t[i]);
      }
      t[6] = t[7] = _mm256_setzero_ps();
      transpose8(t);
      store6x8_spill(t, pr + (size_t)j * 6);  // spill lands in this panel's next slots or the slack after pp
    }
    float sums[6];
    for (int i = 0; i < 6; ++i) {
      alignas(32) float tt[8];
      _mm256_store_ps(tt, vs[i]);
      float sm = 0.f;
      for (int k = 0; k < 8; ++k) sm += tt[k];
      sums[i] = sm;
    }
    if (j < T) {
      alignas(32) float tail[6][8];
      for (int i = 0; i < 6; ++i) {
        alignas(32) float x8[8];
        for (int k = 0; k < 8; ++k) x8[k] = j + k < T ? srow[i][j + k] : -INFINITY;
        __m256 ev = exp8(_mm256_sub_ps(_mm256_load_ps(x8), vmx[i]));
        _mm256_store_ps(tail[i], ev);
        for (int k = 0; j + k < T; ++k) sums[i] += tail[i][k];
      }
      for (int k = 0; j + k < T; ++k)
        for (int i = 0; i < 6; ++i) pr[(size_t)(j + k) * 6 + i] = tail[i][k];
    }
    for (int i = 0; i < 6; ++i) inv[r * 6 + i] = 1.0f / sums[i];
  }
  if (g_attn_count) c3 = __rdtsc();
  const int kcb = 300;
  for (int p = 0; p < hd / 16; ++p)
    for (int k0 = 0; k0 < T; k0 += kcb) {
      const int kcur = std::min(kcb, T - k0);
      for (int r = 0; r < mp; ++r) {
        const int mr = std::min(6, qn - r * 6);
        ukr_edge(kcur, pp + ((size_t)r * T + k0) * 6, vp + ((size_t)p * T + k0) * 16,
                 out + (size_t)(r * 6) * ldo + p * 16, ldo, mr, 16, k0 == 0, false, nullptr, 0);
      }
    }
  for (int qi = 0; qi < qn; ++qi) {
    float* o = out + (size_t)qi * ldo;
    const __m256 v = _mm256_set1_ps(inv[qi]);
    for (int d = 0; d < hd; d += 8) _mm256_storeu_ps(o + d, _mm256_mul_ps(_mm256_loadu_ps(o + d), v));
  }
  if (g_attn_count) {
    unsigned long long c4 = __rdtsc();
    g_attn_cyc[0] += c1 - c0; g_attn_cyc[1] += c2 - c1; g_attn_cyc[2] += c3 - c2; g_attn_cyc[3] += c4 - c3;
  }
}

// ---------------------------------------------------------------- transposed attention (encoder)
// S^T = K Q^T (A = K packed as 6-key micro-panels, B = Q^T as one 16-query panel), softmax down each column
// (pure vertical SIMD, no transposes), O^T = V^T P^T (A = V^T as 6-dim micro-panels, B = P^T = the S^T buffer).
// kp[r][d][i] = K[r*6+i][d]; vt[r][j][i] = V[j][r*6+i] (dims >= hd zero).
static void pack_head_kv_t(const float* K, int ldk, const float* V, int ldv, int T, int hd, float* kp, float* vt) {
  const int KP = (T + 5) / 6, VP = (hd + 5) / 6;
  if (kp)
    for (int r = 0; r < KP; ++r)
      for (int d = 0; d < hd; ++d)
        for (int i = 0; i < 6; ++i) {
          const int j = r * 6 + i;
          kp[((size_t)r * hd + d) * 6 + i] = j < T ? K[(size_t)j * ldk + d] : 0.f;
        }
  if (vt)
    for (int r = 0; r < VP; ++r)
      for (int j = 0; j < T; ++j)
        for (int i = 0; i < 6; ++i) {
          const int d = r * 6 + i;
          vt[((size_t)r * T + j) * 6 + i] = d < hd ? V[(size_t)j * ldv + d] : 0.f;
        }
}

static size_t attn_t_scratch(int T, int hd) { return (size_t)hd * 16 + (size_t)((T + 5) / 6) * 6 * 16 + 6 * 16 + 64; }

// qn <= 16 queries of one head.
static void attn_qblock_t(const float* q, int ldq, int qn, float qscale, const float* kp, const float* vt, int T, int hd,
                          float* out, int ldo, float* scratch) {
  unsigned long long c0 = g_attn_count ? __rdtsc() : 0, c1 = 0, c2 = 0, c3 = 0;
  const int KP = (T + 5) / 6, VP = (hd + 5) / 6;
  float* qt = scratch;                       // [hd][16]
  float* st = qt + (size_t)hd * 16;          // [KP*6][16]
  float* ct = st + (size_t)KP * 6 * 16;      // [6][16] C tile
  for (int d = 0; d < hd; ++d)
    for (int c = 0; c < 16; ++c) qt[d * 16 + c] = c < qn ? q[(size_t)c * ldq + d] * qscale : 0.f;
  if (g_attn_count) c1 = __rdtsc();
  for (int r = 0; r < KP; ++r) ukr_6x16(hd, kp + (size_t)r * hd * 6, qt, st + (size_t)r * 6 * 16, 16, true, false, nullptr, 0);
  if (g_attn_count) c2 = __rdtsc();
  __m256 m0 = _mm256_set1_ps(-INFINITY), m1 = m0;
  for (int j = 0; j < T; ++j) {
    m0 = _mm256_max_ps(m0, _mm256_load_ps(st + j * 16));
    m1 = _mm256_max_ps(m1, _mm256_load_ps(st + j * 16 + 8));
  }
  __m256 s0 = _mm256_setzero_ps(), s1 = s0;
  for (int j = 0; j < T; ++j) {
    const __m256 e0 = exp8(_mm256_sub_ps(_mm256_load_ps(st + j * 16), m0));
    const __m256 e1 = exp8(_mm256_sub_ps(_mm256_load_ps(st + j * 16 + 8), m1));
    _mm256_store_ps(st + j * 16, e0);
    _mm256_store_ps(st + j * 16 + 8, e1);
    s0 = _mm256_add_ps(s0, e0);
    s1 = _mm256_add_ps(s1, e1);
  }
  const __m256 i0 = _mm256_div_ps(_mm256_set1_ps(1.f), s0), i1 = _mm256_div_ps(_mm256_set1_ps(1.f), s1);
  if (g_attn_count) c3 = __rdtsc();
  const int kcb = 300;
  for (int r = 0; r < VP; ++r) {
    for (int k0 = 0; k0 < T; k0 += kcb) {
      const int kcur = std::min(kcb, T - k0);
      ukr_6x16(kcur, vt + ((size_t)r * T + k0) * 6, st + (size_t)k0 * 16, ct, 16, k0 == 0, false, nullptr, 0);
    }
    const int dv = std::min(6, hd - r * 6);
    alignas(32) float t[6][16];
    for (int i = 0; i < dv; ++i) {
      _mm256_store_ps(t[i], _mm256_mul_ps(_mm256_load_ps(ct + i * 16), i0));
      _mm256_store_ps(t[i] + 8, _mm256_mul_ps(_mm256_load_ps(ct + i * 16 + 8), i1));
    }
    for (int c = 0; c < qn; ++c)
      for (int i = 0; i < dv; ++i) out[(size_t)c * ldo + r * 6 + i] = t[i][c];
  }
  if (g_attn_count) {
    unsigned long long c4 = __rdtsc();
    g_attn_cyc[0] += c1 - c0; g_attn_cyc[1] += c2 - c1; g_attn_cyc[2] += c3 - c2; g_attn_cyc[3] += c4 - c3;
  }
}

int& attn_impl() {
  static int v = 1;  // 1 = transposed (S^T) kernel, 0 = row-major kernel
  return v;
}

static void encoder_attention_t(ThreadPool& tp, AttnScratch& s, const float* qkv, int T, int D, int H, float* out) {
  const int hd = D / H, ld = 3 * D;
  const int KP = (T + 5) / 6, VP = (hd + 5) / 6;
  const size_t kp_head = (size_t)KP * 6 * hd, vt_head = (size_t)VP * 6 * T;
  s.kt.resize(kp_head * H);
  s.v.resize(vt_head * H);
  tp.run([&](int t, int n) {
    int b, e;
    ThreadPool::split(2 * H, t, n, b, e);
    for (int job = b; job < e; ++job) {
      const int h = job >> 1;
      if ((job & 1) == 0)
        pack_head_kv_t(qkv + D + h * hd, ld, nullptr, 0, T, hd, s.kt.data() + kp_head * h, nullptr);
      else
        pack_head_kv_t(nullptr, 0, qkv + 2 * D + h * hd, ld, T, hd, nullptr, s.v.data() + vt_head * h);
    }
  });
  const int QB = 16, nqb = (T + QB - 1) / QB, items = H * nqb;
  if ((int)s.per_thread.size() < tp.size()) s.per_thread.resize(tp.size());
  std::atomic<int> next{0};
  tp.run([&](int t, int n) {
    (void)n;
    ABuf<float>& buf = s.per_thread[t];
    buf.resize(attn_t_scratch(T, hd));
    for (;;) {
      const int it = next.fetch_add(1, std::memory_order_relaxed);
      if (it >= items) break;
      const int h = it / nqb, qb = it % nqb, q0 = qb * QB, qn = std::min(QB, T - q0);
      attn_qblock_t(qkv + (size_t)q0 * ld + h * hd, ld, qn, 0.125f, s.kt.data() + kp_head * h, s.v.data() + vt_head * h, T, hd,
                    out + (size_t)q0 * D + h * hd, D, buf.data());
    }
  });
}

// ---------------------------------------------------------------- encoder attention
void encoder_attention(ThreadPool& tp, AttnScratch& s, const float* qkv, int T, int D, int H, float* out) {
  if (attn_impl() == 1 && (D / H) % 8 == 0) { encoder_attention_t(tp, s, qkv, T, D, H, out); return; }
  const int hd = D / H;
  const int ld = 3 * D;
  const int TP = (T + 15) / 16;
  const size_t kt_head = (size_t)TP * hd * 16;
  const size_t v_head = (size_t)(hd / 16) * T * 16;
  s.kt.resize(kt_head * H);
  s.v.resize(v_head * H);
  tp.run([&](int t, int n) {
    int b, e;
    ThreadPool::split(2 * H, t, n, b, e);
    for (int job = b; job < e; ++job) {
      const int h = job >> 1;
      if ((job & 1) == 0)
        pack_head_kv(qkv + D + h * hd, ld, nullptr, 0, T, hd, s.kt.data() + kt_head * h, nullptr);
      else
        pack_head_kv(nullptr, 0, qkv + 2 * D + h * hd, ld, T, hd, nullptr, s.v.data() + v_head * h);
    }
  });
  const int QB = attn_qb();
  const int nqb = (T + QB - 1) / QB;
  const int items = H * nqb;
  const int nth = tp.size();
  if ((int)s.per_thread.size() < nth) s.per_thread.resize(nth);
  std::atomic<int> next{0};
  tp.run([&](int t, int n) {
    (void)n;
    ABuf<float>& buf = s.per_thread[t];
    buf.resize(attn_qblock_scratch(QB, T, hd));
    for (;;) {
      const int it = next.fetch_add(1, std::memory_order_relaxed);
      if (it >= items) break;
      const int h = it / nqb, qb = it % nqb;
      const int q0 = qb * QB, qn = std::min(QB, T - q0);
      attn_qblock(qkv + (size_t)q0 * ld + h * hd, ld, qn, 0.125f, s.kt.data() + kt_head * h, s.v.data() + v_head * h,
                  T, hd, out + (size_t)q0 * D + h * hd, D, buf.data());
    }
  });
}

int& attn_qb() {
  static int qb = 24;
  return qb;
}

}  // namespace vcw_cpu

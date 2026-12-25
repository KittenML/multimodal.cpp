// Multimodal.cpp CPU kernel: skinny GEMM  Y[m][n] = sum_k W[n][k] * X[m][k]
//   W: bf16 weights stored row-major [N][K] (exactly the checkpoint's bf16 values)
//   X: fp32 activations [M][K], Y: fp32 [M][N]
// Arithmetic is fp32 FMA: each bf16 weight is widened to fp32 in registers (exact), so this is
// the reference's fp32 precision class with half the DRAM bytes of an fp32 weight copy.
//
// Determinism contract (batch-invariant + thread-count-invariant):
//   every output element (m, n) is accumulated in the same fixed order for any M and any
//   thread split: two 8-lane partial sums over k (k mod 16 < 8 / >= 8), added, then a fixed
//   horizontal tree. Threads only partition n.
#pragma once
#if defined(__aarch64__)
#include "avx2_neon.h"
#else
#include <immintrin.h>
#endif
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>

namespace mm_kyutai_cpu {

// 8 bf16 -> 8 fp32: zero-extend each 16-bit value to 32 bits, shift into the high half.
static inline __m256 bf16x8_to_f32(const uint16_t* p) {
  __m128i h = _mm_loadu_si128(reinterpret_cast<const __m128i*>(p));
  return _mm256_castsi256_ps(_mm256_slli_epi32(_mm256_cvtepu16_epi32(h), 16));
}

// Fixed-order horizontal sum of 8 lanes.
static inline float hsum8(__m256 v) {
  __m128 lo = _mm256_castps256_ps128(v), hi = _mm256_extractf128_ps(v, 1);
  __m128 s = _mm_add_ps(lo, hi);                       // (0+4, 1+5, 2+6, 3+7)
  __m128 sh = _mm_movehl_ps(s, s);                     // (2+6, 3+7, ..)
  s = _mm_add_ps(s, sh);                               // (0+4+2+6, 1+5+3+7)
  sh = _mm_shuffle_ps(s, s, 0x1);
  s = _mm_add_ss(s, sh);
  return _mm_cvtss_f32(s);
}

// One output row n, MR (1..4) activation rows.  K % 16 == 0.
template <int MR>
static inline void dot_rows(const uint16_t* __restrict w, const float* __restrict x, int64_t ldx,
                            int64_t K, float* __restrict y, int64_t ldy) {
  __m256 a[MR], b[MR];
  for (int m = 0; m < MR; ++m) { a[m] = _mm256_setzero_ps(); b[m] = _mm256_setzero_ps(); }
  for (int64_t k = 0; k < K; k += 16) {
    const __m256 w0 = bf16x8_to_f32(w + k);
    const __m256 w1 = bf16x8_to_f32(w + k + 8);
    for (int m = 0; m < MR; ++m) {
      a[m] = _mm256_fmadd_ps(w0, _mm256_loadu_ps(x + m * ldx + k), a[m]);
      b[m] = _mm256_fmadd_ps(w1, _mm256_loadu_ps(x + m * ldx + k + 8), b[m]);
    }
  }
  for (int m = 0; m < MR; ++m) y[m * ldy] = hsum8(_mm256_add_ps(a[m], b[m]));
}

// Rows [n0, n1) of the output for all M activation rows.
static inline void gemv_bf16_range(const uint16_t* W, int64_t K, const float* X, int64_t ldx, int64_t M,
                                   float* Y, int64_t ldy, int64_t n0, int64_t n1) {
  for (int64_t n = n0; n < n1; ++n) {
    const uint16_t* w = W + n * K;
    int64_t m = 0;
    for (; m + 4 <= M; m += 4) dot_rows<4>(w, X + m * ldx, ldx, K, Y + m * ldy + n, ldy);
    switch (M - m) {
      case 3: dot_rows<3>(w, X + m * ldx, ldx, K, Y + m * ldy + n, ldy); break;
      case 2: dot_rows<2>(w, X + m * ldx, ldx, K, Y + m * ldy + n, ldy); break;
      case 1: dot_rows<1>(w, X + m * ldx, ldx, K, Y + m * ldy + n, ldy); break;
      default: break;
    }
  }
}



// ---------------------------------------------------------------------------------------------------------------
// v2 (updated): register-blocked skinny GEMM for M up to 64+ rows, still batch- and thread-invariant.
// Determinism contract v2: every output (m, n) is ONE 8-lane fp32 accumulator over k = 0, 8, 16, ... (one FMA per
// 8-lane chunk, in k order) followed by the fixed hsum8 tree. The microkernel shape (4 weight rows x 2 activation
// rows) only changes which outputs are computed together, never an output's own operation sequence, so the bits do
// not depend on M, on the blocking or on the thread split (threads partition n). K % 8 == 0.
namespace v2 {

template <int NR, int MR>
static inline void tile(const uint16_t* __restrict W, int64_t K, const float* __restrict X, int64_t ldx,
                        float* __restrict Y, int64_t ldy) {
  __m256 acc[NR][MR];
  for (int i = 0; i < NR; ++i)
    for (int j = 0; j < MR; ++j) acc[i][j] = _mm256_setzero_ps();
  for (int64_t k = 0; k < K; k += 8) {
    __m256 w[NR];
    for (int i = 0; i < NR; ++i) w[i] = bf16x8_to_f32(W + i * K + k);
    for (int j = 0; j < MR; ++j) {
      const __m256 x = _mm256_loadu_ps(X + j * ldx + k);
      for (int i = 0; i < NR; ++i) acc[i][j] = _mm256_fmadd_ps(w[i], x, acc[i][j]);
    }
  }
  for (int i = 0; i < NR; ++i)
    for (int j = 0; j < MR; ++j) Y[j * ldy + i] = hsum8(acc[i][j]);
}

template <int NR>
static inline void tile_rows(const uint16_t* w, int64_t K, const float* X, int64_t ldx, int64_t M, float* Y,
                             int64_t ldy, int64_t n) {
  int64_t m = 0;
  for (; m + 4 <= M; m += 4) tile<NR, 4>(w, K, X + m * ldx, ldx, Y + m * ldy + n, ldy);
  switch (M - m) {
    case 3: tile<NR, 3>(w, K, X + m * ldx, ldx, Y + m * ldy + n, ldy); break;
    case 2: tile<NR, 2>(w, K, X + m * ldx, ldx, Y + m * ldy + n, ldy); break;
    case 1: tile<NR, 1>(w, K, X + m * ldx, ldx, Y + m * ldy + n, ldy); break;
    default: break;
  }
}

// Rows [n0, n1) of Y[M][N] = X[M][K] . W[N][K]^T. Tiles: M == 1 -> 4 weight rows x 1 (DRAM-bound GEMV);
// M >= 2 -> 2 weight rows x up to 4 activation rows (each widened weight vector feeds 4 FMAs).
static inline void gemv_bf16_range(const uint16_t* W, int64_t K, const float* X, int64_t ldx, int64_t M, float* Y,
                                   int64_t ldy, int64_t n0, int64_t n1) {
  int64_t n = n0;
  if (M == 1) {
    for (; n + 4 <= n1; n += 4) tile<4, 1>(W + n * K, K, X, ldx, Y + n, ldy);
    for (; n < n1; ++n) tile<1, 1>(W + n * K, K, X, ldx, Y + n, ldy);
    return;
  }
  for (; n + 2 <= n1; n += 2) tile_rows<2>(W + n * K, K, X, ldx, M, Y, ldy, n);
  for (; n < n1; ++n) tile_rows<1>(W + n * K, K, X, ldx, M, Y, ldy, n);
}

}  // namespace v2


// ---------------------------------------------------------------------------------------------------------------
// P tier (KYUTAI-30, labelled rows only): block-quantised weights, fp32 activations and accumulation.
// Row layout: K/32 blocks of {float d; payload}, q8: 32 x int8 (w = q * d); q4: 16 bytes, element j (< 16) in the
// low nibble of byte j and element j + 16 in its high nibble (w = (nibble - 8) * d).  Same determinism contract as
// v2: one 8-lane accumulator per output over k in order (dequantised weight vector, then one FMA), fixed hsum8.
namespace pq {

static inline int64_t row_bytes(int bits, int64_t K) { return (K / 32) * (bits == 8 ? 36 : 20); }

static inline __m256 deq(const uint8_t* blk, int bits, int c, __m256 d) {
  if (bits == 8) {
    const __m128i b = _mm_loadl_epi64(reinterpret_cast<const __m128i*>(blk + 4 + c * 8));
    return _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(b)), d);
  }
  const __m128i b = _mm_loadl_epi64(reinterpret_cast<const __m128i*>(blk + 4 + (c & 1) * 8));
  __m256i v = _mm256_cvtepu8_epi32(b);
  v = (c < 2) ? _mm256_and_si256(v, _mm256_set1_epi32(15)) : _mm256_srli_epi32(v, 4);
  v = _mm256_sub_epi32(v, _mm256_set1_epi32(8));
  return _mm256_mul_ps(_mm256_cvtepi32_ps(v), d);
}

template <int NR, int MR>
static inline void tile(const uint8_t* __restrict W, int64_t rb, int bits, int64_t K, const float* __restrict X,
                        int64_t ldx, float* __restrict Y, int64_t ldy) {
  __m256 acc[NR][MR];
  for (int i = 0; i < NR; ++i)
    for (int j = 0; j < MR; ++j) acc[i][j] = _mm256_setzero_ps();
  const int64_t bs = bits == 8 ? 36 : 20;
  for (int64_t b = 0; b < K / 32; ++b) {
    __m256 d[NR];
    for (int i = 0; i < NR; ++i) d[i] = _mm256_set1_ps(*reinterpret_cast<const float*>(W + i * rb + b * bs));
    for (int c = 0; c < 4; ++c) {
      const int64_t k = b * 32 + c * 8;
      for (int i = 0; i < NR; ++i) {
        const __m256 w = deq(W + i * rb + b * bs, bits, c, d[i]);
        for (int j = 0; j < MR; ++j) acc[i][j] = _mm256_fmadd_ps(w, _mm256_loadu_ps(X + j * ldx + k), acc[i][j]);
      }
    }
  }
  for (int i = 0; i < NR; ++i)
    for (int j = 0; j < MR; ++j) Y[j * ldy + i] = hsum8(acc[i][j]);
}

static inline void gemv_range(const uint8_t* W, int bits, int64_t K, const float* X, int64_t ldx, int64_t M, float* Y,
                              int64_t ldy, int64_t n0, int64_t n1) {
  const int64_t rb = row_bytes(bits, K);
  int64_t n = n0;
  for (; n + 4 <= n1; n += 4) {
    int64_t m = 0;
    for (; m + 2 <= M; m += 2) tile<4, 2>(W + n * rb, rb, bits, K, X + m * ldx, ldx, Y + m * ldy + n, ldy);
    if (m < M) tile<4, 1>(W + n * rb, rb, bits, K, X + m * ldx, ldx, Y + m * ldy + n, ldy);
  }
  for (; n < n1; ++n) {
    int64_t m = 0;
    for (; m + 2 <= M; m += 2) tile<1, 2>(W + n * rb, rb, bits, K, X + m * ldx, ldx, Y + m * ldy + n, ldy);
    if (m < M) tile<1, 1>(W + n * rb, rb, bits, K, X + m * ldx, ldx, Y + m * ldy + n, ldy);
  }
}

// Quantise one bf16 row (K % 32 == 0) into dst (row_bytes). Symmetric per-block scale from the block's max |w|.
static inline void quantize_row(const uint16_t* w, int64_t K, int bits, uint8_t* dst) {
  const int qmax = bits == 8 ? 127 : 7;
  for (int64_t b = 0; b < K / 32; ++b) {
    float v[32], amax = 0.f;
    for (int i = 0; i < 32; ++i) {
      const uint32_t u = static_cast<uint32_t>(w[b * 32 + i]) << 16;
      std::memcpy(&v[i], &u, 4);
      amax = std::max(amax, std::fabs(v[i]));
    }
    const float d = amax / qmax, id = d > 0.f ? 1.f / d : 0.f;
    uint8_t* o = dst + b * (bits == 8 ? 36 : 20);
    std::memcpy(o, &d, 4);
    int q[32];
    for (int i = 0; i < 32; ++i) q[i] = std::max(bits == 8 ? -127 : -8, std::min(qmax, static_cast<int>(std::nearbyint(v[i] * id))));
    if (bits == 8) {
      for (int i = 0; i < 32; ++i) o[4 + i] = static_cast<uint8_t>(static_cast<int8_t>(q[i]));
    } else {
      for (int i = 0; i < 16; ++i) o[4 + i] = static_cast<uint8_t>((q[i] + 8) | ((q[i + 16] + 8) << 4));
    }
  }
}

}  // namespace pq
}  // namespace mm_kyutai_cpu

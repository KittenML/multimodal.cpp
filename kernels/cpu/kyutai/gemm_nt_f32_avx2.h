// Multimodal.cpp CPU kernel: fp32 "NT" GEMM  Y[n][m] = sum_k X[n][k] * W[m][k]  (activations
// token-major, weights row-major [M][K], e.g. a conv's im2col rows against its [cout][k*cin] weights).
// Determinism contract (same as the bf16 v2 GEMV): each output is ONE 8-lane fp32 accumulator over k = 0, 8, ...
// (one FMA per chunk, in k order) followed by the fixed hsum8 tree, so its bits do not depend on N (how many rows
// or frames share the call), on the microkernel blocking or on the thread split. K % 8 == 0.
#pragma once
#if defined(__aarch64__)
#include "avx2_neon.h"
#else
#include <immintrin.h>
#endif
#include <cstdint>

#include "gemv_bf16_avx2.h"  // hsum8

namespace mm_kyutai_cpu {
namespace nt {

template <int MR, int NR>
static inline void tile(const float* __restrict W, int64_t K, const float* __restrict X, int64_t ldx,
                        float* __restrict Y, int64_t ldy) {
  __m256 acc[MR][NR];
  for (int i = 0; i < MR; ++i)
    for (int j = 0; j < NR; ++j) acc[i][j] = _mm256_setzero_ps();
  for (int64_t k = 0; k < K; k += 8) {
    __m256 w[MR];
    for (int i = 0; i < MR; ++i) w[i] = _mm256_loadu_ps(W + i * K + k);
    for (int j = 0; j < NR; ++j) {
      const __m256 x = _mm256_loadu_ps(X + j * ldx + k);
      for (int i = 0; i < MR; ++i) acc[i][j] = _mm256_fmadd_ps(w[i], x, acc[i][j]);
    }
  }
  for (int j = 0; j < NR; ++j)
    for (int i = 0; i < MR; ++i) Y[j * ldy + i] = hsum8(acc[i][j]);
}

// Outputs Y[n][m] for m in [m0, m1), n in [n0, n1).  ldy = row stride of Y (>= M).
static inline void gemm_nt_range(const float* W, int64_t K, const float* X, int64_t ldx, float* Y, int64_t ldy,
                                 int64_t m0, int64_t m1, int64_t n0, int64_t n1) {
  // Cache blocking: a block of weight rows (<= 256 KB, stays in L2) against every activation row pair (2*K floats,
  // L1), so a big weight (e.g. 14.7 MB for Mimi's first conv) is read once per call instead of once per row pair.
  int64_t mb = (256 * 1024 / (K * 4)) / 4 * 4;
  if (mb < 4) mb = 4;
  for (int64_t b0 = m0; b0 < m1; b0 += mb) {
    const int64_t b1 = b0 + mb < m1 ? b0 + mb : m1;
    int64_t n = n0;
    for (; n + 2 <= n1; n += 2) {
      int64_t m = b0;
      for (; m + 4 <= b1; m += 4) tile<4, 2>(W + m * K, K, X + n * ldx, ldx, Y + n * ldy + m, ldy);
      for (; m < b1; ++m) tile<1, 2>(W + m * K, K, X + n * ldx, ldx, Y + n * ldy + m, ldy);
    }
    if (n < n1) {
      int64_t m = b0;
      for (; m + 4 <= b1; m += 4) tile<4, 1>(W + m * K, K, X + n * ldx, ldx, Y + n * ldy + m, ldy);
      for (; m < b1; ++m) tile<1, 1>(W + m * K, K, X + n * ldx, ldx, Y + n * ldy + m, ldy);
    }
  }
}

}  // namespace nt
}  // namespace mm_kyutai_cpu

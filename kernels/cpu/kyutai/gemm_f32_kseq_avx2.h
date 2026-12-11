// Multimodal.cpp CPU kernel: fp32 GEMM  C[m][n] = sum_k A[m][k] * B[k][n]  (+ C if accumulate)
// with a fixed per-element accumulation order: k = 0, 1, ..., K-1, one fused multiply-add each, starting from 0.
// The order does not depend on N, on the column block or on the thread split (threads split M), so a column's
// result is identical whatever else shares the batch (batch invariance for the Mimi decoder). Scalar tails use
// std::fma, which rounds exactly like one lane of _mm256_fmadd_ps.
#pragma once
#include <immintrin.h>
#include <cmath>
#include <cstdint>

namespace mm_kyutai_cpu {

// Rows [m0, m1) of C. A: [M][K] row-major (lda), B: [K][N] row-major (ldb), C: [M][N] (ldc).
static inline void gemm_f32_kseq_rows(const float* A, int64_t lda, const float* B, int64_t ldb, float* C, int64_t ldc,
                                      int64_t K, int64_t N, int64_t m0, int64_t m1, bool accumulate) {
  int64_t m = m0;
  for (; m + 4 <= m1; m += 4) {
    const float* a0 = A + (m + 0) * lda;
    const float* a1 = A + (m + 1) * lda;
    const float* a2 = A + (m + 2) * lda;
    const float* a3 = A + (m + 3) * lda;
    int64_t n = 0;
    for (; n + 16 <= N; n += 16) {
      __m256 c00, c01, c10, c11, c20, c21, c30, c31;
      if (accumulate) {
        c00 = _mm256_loadu_ps(C + (m + 0) * ldc + n); c01 = _mm256_loadu_ps(C + (m + 0) * ldc + n + 8);
        c10 = _mm256_loadu_ps(C + (m + 1) * ldc + n); c11 = _mm256_loadu_ps(C + (m + 1) * ldc + n + 8);
        c20 = _mm256_loadu_ps(C + (m + 2) * ldc + n); c21 = _mm256_loadu_ps(C + (m + 2) * ldc + n + 8);
        c30 = _mm256_loadu_ps(C + (m + 3) * ldc + n); c31 = _mm256_loadu_ps(C + (m + 3) * ldc + n + 8);
      } else {
        c00 = c01 = c10 = c11 = c20 = c21 = c30 = c31 = _mm256_setzero_ps();
      }
      const float* b = B + n;
      for (int64_t k = 0; k < K; ++k, b += ldb) {
        const __m256 b0 = _mm256_loadu_ps(b), b1 = _mm256_loadu_ps(b + 8);
        __m256 a = _mm256_broadcast_ss(a0 + k);
        c00 = _mm256_fmadd_ps(a, b0, c00); c01 = _mm256_fmadd_ps(a, b1, c01);
        a = _mm256_broadcast_ss(a1 + k);
        c10 = _mm256_fmadd_ps(a, b0, c10); c11 = _mm256_fmadd_ps(a, b1, c11);
        a = _mm256_broadcast_ss(a2 + k);
        c20 = _mm256_fmadd_ps(a, b0, c20); c21 = _mm256_fmadd_ps(a, b1, c21);
        a = _mm256_broadcast_ss(a3 + k);
        c30 = _mm256_fmadd_ps(a, b0, c30); c31 = _mm256_fmadd_ps(a, b1, c31);
      }
      _mm256_storeu_ps(C + (m + 0) * ldc + n, c00); _mm256_storeu_ps(C + (m + 0) * ldc + n + 8, c01);
      _mm256_storeu_ps(C + (m + 1) * ldc + n, c10); _mm256_storeu_ps(C + (m + 1) * ldc + n + 8, c11);
      _mm256_storeu_ps(C + (m + 2) * ldc + n, c20); _mm256_storeu_ps(C + (m + 2) * ldc + n + 8, c21);
      _mm256_storeu_ps(C + (m + 3) * ldc + n, c30); _mm256_storeu_ps(C + (m + 3) * ldc + n + 8, c31);
    }
    for (; n < N; ++n) {
      float c0 = accumulate ? C[(m + 0) * ldc + n] : 0.f, c1 = accumulate ? C[(m + 1) * ldc + n] : 0.f;
      float c2 = accumulate ? C[(m + 2) * ldc + n] : 0.f, c3 = accumulate ? C[(m + 3) * ldc + n] : 0.f;
      const float* b = B + n;
      for (int64_t k = 0; k < K; ++k, b += ldb) {
        const float bv = *b;
        c0 = std::fma(a0[k], bv, c0); c1 = std::fma(a1[k], bv, c1);
        c2 = std::fma(a2[k], bv, c2); c3 = std::fma(a3[k], bv, c3);
      }
      C[(m + 0) * ldc + n] = c0; C[(m + 1) * ldc + n] = c1; C[(m + 2) * ldc + n] = c2; C[(m + 3) * ldc + n] = c3;
    }
  }
  for (; m < m1; ++m) {
    const float* a0 = A + m * lda;
    int64_t n = 0;
    for (; n + 8 <= N; n += 8) {
      __m256 c = accumulate ? _mm256_loadu_ps(C + m * ldc + n) : _mm256_setzero_ps();
      const float* b = B + n;
      for (int64_t k = 0; k < K; ++k, b += ldb) c = _mm256_fmadd_ps(_mm256_broadcast_ss(a0 + k), _mm256_loadu_ps(b), c);
      _mm256_storeu_ps(C + m * ldc + n, c);
    }
    for (; n < N; ++n) {
      float c = accumulate ? C[m * ldc + n] : 0.f;
      const float* b = B + n;
      for (int64_t k = 0; k < K; ++k, b += ldb) c = std::fma(a0[k], *b, c);
      C[m * ldc + n] = c;
    }
  }
}

}  // namespace mm_kyutai_cpu

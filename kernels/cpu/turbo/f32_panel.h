// FP32 packed-panel GEMV/GEMM for x86-64 AVX2+FMA (Zen 2 target), X tier.
//
// Layout. A weight W with K inputs and N outputs is stored as N/16 "panels".
// Panel p holds columns [16p, 16p+16) for every k, k-major:
//   P[p][k][0..15] = W[k][16p + j]          (W viewed as y = x @ W, K x N)
// so one panel is a contiguous K*16*4-byte stream. N must be a multiple of 16
// (callers pad; padded columns are zero and never read back).
//
// Order of operations (the contract, shared by every kernel in this file):
//   for each output (m, n): acc = +0.0f; for k = 0..K-1 ascending:
//       acc = fmaf(x[m][k], W[k][n], acc);
//   y[m][n] = acc (+ bias[n] by the caller's epilogue).
// One FMA chain per output, fixed k order, so a row's result does not depend
// on M (batch size), on how panels are split across threads, or on which
// kernel (GEMV or GEMM tile) computed it: batch- and thread-invariant bits.
#pragma once

#include "android_avx2_compat.h"
#include <cstddef>
#include <cstdint>

namespace vck::cpu::turbo {

inline constexpr int kNR = 16;  // columns per panel (two ymm registers)

// y[0..16*np) for ONE input row x[K], over panels [p0, p0+np) starting at
// panel pointer `P` (= base + p0*K*16). Processes 4 panels per pass so that
// 8 independent FMA chains hide the 5-cycle FMA latency while each output
// keeps its single ascending-k chain.
inline void gemv_panels(const float* __restrict P, const float* __restrict x, int K, int np,
                        float* __restrict y) {
  const size_t ps = static_cast<size_t>(K) * kNR;  // floats per panel
  int p = 0;
  for (; p + 4 <= np; p += 4) {
    const float* a = P + (p + 0) * ps;
    const float* b = P + (p + 1) * ps;
    const float* c = P + (p + 2) * ps;
    const float* d = P + (p + 3) * ps;
    __m256 a0 = _mm256_setzero_ps(), a1 = _mm256_setzero_ps();
    __m256 b0 = _mm256_setzero_ps(), b1 = _mm256_setzero_ps();
    __m256 c0 = _mm256_setzero_ps(), c1 = _mm256_setzero_ps();
    __m256 d0 = _mm256_setzero_ps(), d1 = _mm256_setzero_ps();
    for (int k = 0; k < K; ++k) {
      const __m256 xk = _mm256_broadcast_ss(x + k);
      const size_t o = static_cast<size_t>(k) * kNR;
      a0 = _mm256_fmadd_ps(xk, _mm256_load_ps(a + o), a0);
      a1 = _mm256_fmadd_ps(xk, _mm256_load_ps(a + o + 8), a1);
      b0 = _mm256_fmadd_ps(xk, _mm256_load_ps(b + o), b0);
      b1 = _mm256_fmadd_ps(xk, _mm256_load_ps(b + o + 8), b1);
      c0 = _mm256_fmadd_ps(xk, _mm256_load_ps(c + o), c0);
      c1 = _mm256_fmadd_ps(xk, _mm256_load_ps(c + o + 8), c1);
      d0 = _mm256_fmadd_ps(xk, _mm256_load_ps(d + o), d0);
      d1 = _mm256_fmadd_ps(xk, _mm256_load_ps(d + o + 8), d1);
    }
    float* yy = y + p * kNR;
    _mm256_storeu_ps(yy + 0, a0);  _mm256_storeu_ps(yy + 8, a1);
    _mm256_storeu_ps(yy + 16, b0); _mm256_storeu_ps(yy + 24, b1);
    _mm256_storeu_ps(yy + 32, c0); _mm256_storeu_ps(yy + 40, c1);
    _mm256_storeu_ps(yy + 48, d0); _mm256_storeu_ps(yy + 56, d1);
  }
  for (; p < np; ++p) {
    const float* a = P + p * ps;
    __m256 a0 = _mm256_setzero_ps(), a1 = _mm256_setzero_ps();
    for (int k = 0; k < K; ++k) {
      const __m256 xk = _mm256_broadcast_ss(x + k);
      const size_t o = static_cast<size_t>(k) * kNR;
      a0 = _mm256_fmadd_ps(xk, _mm256_load_ps(a + o), a0);
      a1 = _mm256_fmadd_ps(xk, _mm256_load_ps(a + o + 8), a1);
    }
    _mm256_storeu_ps(y + p * kNR, a0);
    _mm256_storeu_ps(y + p * kNR + 8, a1);
  }
}

// GEMM tile: up to 6 rows of X (row stride ldx) times ONE panel -> Y (row
// stride ldy), columns [0,16) of the panel. Same per-output chain as above.
inline void gemm_tile6(const float* __restrict P, const float* __restrict X, size_t ldx, int K,
                       int mr, float* __restrict Y, size_t ldy) {
  __m256 r00 = _mm256_setzero_ps(), r01 = _mm256_setzero_ps();
  __m256 r10 = _mm256_setzero_ps(), r11 = _mm256_setzero_ps();
  __m256 r20 = _mm256_setzero_ps(), r21 = _mm256_setzero_ps();
  __m256 r30 = _mm256_setzero_ps(), r31 = _mm256_setzero_ps();
  __m256 r40 = _mm256_setzero_ps(), r41 = _mm256_setzero_ps();
  __m256 r50 = _mm256_setzero_ps(), r51 = _mm256_setzero_ps();
  const float* x0 = X;
  const float* x1 = X + (mr > 1 ? 1 : 0) * ldx;
  const float* x2 = X + (mr > 2 ? 2 : 0) * ldx;
  const float* x3 = X + (mr > 3 ? 3 : 0) * ldx;
  const float* x4 = X + (mr > 4 ? 4 : 0) * ldx;
  const float* x5 = X + (mr > 5 ? 5 : 0) * ldx;
  for (int k = 0; k < K; ++k) {
    const __m256 w0 = _mm256_load_ps(P + static_cast<size_t>(k) * kNR);
    const __m256 w1 = _mm256_load_ps(P + static_cast<size_t>(k) * kNR + 8);
    __m256 xb = _mm256_broadcast_ss(x0 + k);
    r00 = _mm256_fmadd_ps(xb, w0, r00); r01 = _mm256_fmadd_ps(xb, w1, r01);
    xb = _mm256_broadcast_ss(x1 + k);
    r10 = _mm256_fmadd_ps(xb, w0, r10); r11 = _mm256_fmadd_ps(xb, w1, r11);
    xb = _mm256_broadcast_ss(x2 + k);
    r20 = _mm256_fmadd_ps(xb, w0, r20); r21 = _mm256_fmadd_ps(xb, w1, r21);
    xb = _mm256_broadcast_ss(x3 + k);
    r30 = _mm256_fmadd_ps(xb, w0, r30); r31 = _mm256_fmadd_ps(xb, w1, r31);
    xb = _mm256_broadcast_ss(x4 + k);
    r40 = _mm256_fmadd_ps(xb, w0, r40); r41 = _mm256_fmadd_ps(xb, w1, r41);
    xb = _mm256_broadcast_ss(x5 + k);
    r50 = _mm256_fmadd_ps(xb, w0, r50); r51 = _mm256_fmadd_ps(xb, w1, r51);
  }
  _mm256_storeu_ps(Y, r00); _mm256_storeu_ps(Y + 8, r01);
  if (mr > 1) { _mm256_storeu_ps(Y + ldy, r10); _mm256_storeu_ps(Y + ldy + 8, r11); }
  if (mr > 2) { _mm256_storeu_ps(Y + 2 * ldy, r20); _mm256_storeu_ps(Y + 2 * ldy + 8, r21); }
  if (mr > 3) { _mm256_storeu_ps(Y + 3 * ldy, r30); _mm256_storeu_ps(Y + 3 * ldy + 8, r31); }
  if (mr > 4) { _mm256_storeu_ps(Y + 4 * ldy, r40); _mm256_storeu_ps(Y + 4 * ldy + 8, r41); }
  if (mr > 5) { _mm256_storeu_ps(Y + 5 * ldy, r50); _mm256_storeu_ps(Y + 5 * ldy + 8, r51); }
}

// Pack W (K x N, row-major "x @ W" layout, as GPT-2 Conv1D stores it) into
// panels. Np = N rounded up to 16; dst holds Np/16 * K * 16 floats.
inline void pack_kn(const float* W, int K, int N, float* dst) {
  const int np = (N + kNR - 1) / kNR;
  for (int p = 0; p < np; ++p)
    for (int k = 0; k < K; ++k)
      for (int j = 0; j < kNR; ++j) {
        const int n = p * kNR + j;
        dst[(static_cast<size_t>(p) * K + k) * kNR + j] = n < N ? W[static_cast<size_t>(k) * N + n] : 0.0f;
      }
}

// Pack W given as N x K (torch nn.Linear weight, y = W x) into the same panels.
inline void pack_nk(const float* W, int N, int K, float* dst) {
  const int np = (N + kNR - 1) / kNR;
  for (int p = 0; p < np; ++p)
    for (int k = 0; k < K; ++k)
      for (int j = 0; j < kNR; ++j) {
        const int n = p * kNR + j;
        dst[(static_cast<size_t>(p) * K + k) * kNR + j] = n < N ? W[static_cast<size_t>(n) * K + k] : 0.0f;
      }
}

}  // namespace vck::cpu::turbo

// VieNeu CPU kernels, AArch64 NEON (+dotprod) twin of vn_kernels.h.
//
// Same API and the same per-output arithmetic order as the AVX2 header, so a row's result does not depend on
// the batch or the thread split, and matches the x86 build wherever libm is not involved:
// 1. gemm_bf16 / gemm_f32: C[M,N] = A[M,K] x W[K,N]; W in 16-column panels [K][16] (bf16 widened exactly by a
//    16-bit left shift). One fused multiply-add per k, k ascending, per output element.
// 2. qgemm_s8dot: exact int32 C = (q_u8 - 128)[M,K] x W8[K,N] with SDOT. W8 packed [N/16][K/4][16 cols][4 k].
//    The caller adds (128 - zero_point) * colsum(W) to get ONNX MatMulInteger's sum((q - zp) * w): integer
//    arithmetic, so the result is bit-identical to the vendor graph and to the x86 vpmaddwd path.
// 3. attn_gqa64: GQA attention for one query token; 8-wide accumulators emulated with two 4-wide halves and the
//    same horizontal-sum tree as hsum256, Cephes exp with the same fused steps as exp256.
#pragma once
#include <arm_neon.h>
#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <mutex>
#include <thread>
#include <vector>
#if defined(__APPLE__)
#define ACCELERATE_NEW_LAPACK
#include <Accelerate/Accelerate.h>
#include <sys/sysctl.h>
#endif

#if !defined(__ARM_FEATURE_DOTPROD)
#error "vn_kernels_neon.h needs -march=armv8.2-a+dotprod (all target phones: Oryon, X4/A720/A520, A78/A55)"
#endif

namespace vn {

static inline float32x4_t bf_lo(uint16x8_t h) { return vreinterpretq_f32_u32(vshll_n_u16(vget_low_u16(h), 16)); }
static inline float32x4_t bf_hi(uint16x8_t h) { return vreinterpretq_f32_u32(vshll_high_n_u16(h, 16)); }

template <int MR>
static inline void mk_bf16(const float* A, size_t lda, const uint16_t* P, int K, float* C, size_t ldc) {
  float32x4_t c[MR][4];
  for (int r = 0; r < MR; ++r)
    for (int j = 0; j < 4; ++j) c[r][j] = vdupq_n_f32(0.0f);
  for (int k = 0; k < K; ++k) {
    uint16x8_t wa = vld1q_u16(P + (size_t)k * 16), wb = vld1q_u16(P + (size_t)k * 16 + 8);
    float32x4_t w0 = bf_lo(wa), w1 = bf_hi(wa), w2 = bf_lo(wb), w3 = bf_hi(wb);
    for (int r = 0; r < MR; ++r) {
      float32x4_t a = vld1q_dup_f32(A + (size_t)r * lda + k);
      c[r][0] = vfmaq_f32(c[r][0], a, w0);
      c[r][1] = vfmaq_f32(c[r][1], a, w1);
      c[r][2] = vfmaq_f32(c[r][2], a, w2);
      c[r][3] = vfmaq_f32(c[r][3], a, w3);
    }
  }
  for (int r = 0; r < MR; ++r)
    for (int j = 0; j < 4; ++j) vst1q_f32(C + (size_t)r * ldc + 4 * j, c[r][j]);
}

// M == 1 (single-stream decode): two panels per pass -> 8 independent FMA chains (the per-column order is unchanged).
static inline void gemv_bf16_2p(const float* A, const uint16_t* P0, const uint16_t* P1, int K, float* C0, float* C1) {
  float32x4_t c[8];
  for (int j = 0; j < 8; ++j) c[j] = vdupq_n_f32(0.0f);
  for (int k = 0; k < K; ++k) {
    uint16x8_t a0 = vld1q_u16(P0 + (size_t)k * 16), b0 = vld1q_u16(P0 + (size_t)k * 16 + 8);
    uint16x8_t a1 = vld1q_u16(P1 + (size_t)k * 16), b1 = vld1q_u16(P1 + (size_t)k * 16 + 8);
    float32x4_t a = vld1q_dup_f32(A + k);
    c[0] = vfmaq_f32(c[0], a, bf_lo(a0));
    c[1] = vfmaq_f32(c[1], a, bf_hi(a0));
    c[2] = vfmaq_f32(c[2], a, bf_lo(b0));
    c[3] = vfmaq_f32(c[3], a, bf_hi(b0));
    c[4] = vfmaq_f32(c[4], a, bf_lo(a1));
    c[5] = vfmaq_f32(c[5], a, bf_hi(a1));
    c[6] = vfmaq_f32(c[6], a, bf_lo(b1));
    c[7] = vfmaq_f32(c[7], a, bf_hi(b1));
  }
  for (int j = 0; j < 4; ++j) { vst1q_f32(C0 + 4 * j, c[j]); vst1q_f32(C1 + 4 * j, c[4 + j]); }
}

// rows [0,M) x panels [p0,p1). C has ldc >= 16*P (padded columns are written).
static inline void gemm_bf16_panels(const float* A, size_t lda, int M, const uint16_t* W, int K, int p0, int p1,
                                    float* C, size_t ldc) {
  if (M == 1) {
    int p = p0;
    for (; p + 2 <= p1; p += 2)
      gemv_bf16_2p(A, W + (size_t)p * K * 16, W + (size_t)(p + 1) * K * 16, K, C + (size_t)p * 16,
                   C + (size_t)(p + 1) * 16);
    if (p < p1) mk_bf16<1>(A, lda, W + (size_t)p * K * 16, K, C + (size_t)p * 16, ldc);
    return;
  }
  for (int p = p0; p < p1; ++p) {
    const uint16_t* P = W + (size_t)p * K * 16;
    float* Cp = C + (size_t)p * 16;
    int m = 0;
    for (; m + 6 <= M; m += 6) mk_bf16<6>(A + (size_t)m * lda, lda, P, K, Cp + (size_t)m * ldc, ldc);
    switch (M - m) {
      case 5: mk_bf16<5>(A + (size_t)m * lda, lda, P, K, Cp + (size_t)m * ldc, ldc); break;
      case 4: mk_bf16<4>(A + (size_t)m * lda, lda, P, K, Cp + (size_t)m * ldc, ldc); break;
      case 3: mk_bf16<3>(A + (size_t)m * lda, lda, P, K, Cp + (size_t)m * ldc, ldc); break;
      case 2: mk_bf16<2>(A + (size_t)m * lda, lda, P, K, Cp + (size_t)m * ldc, ldc); break;
      case 1: mk_bf16<1>(A + (size_t)m * lda, lda, P, K, Cp + (size_t)m * ldc, ldc); break;
      default: break;
    }
  }
}

// Packed-A variant (same arithmetic: one fused multiply-add per k, k ascending, per output): a 6-row block of A is
// stored k-major as Ap[k][8] (6 used), so each k needs 2 contiguous loads instead of 6 broadcast loads, and the
// FMAs take their scalar from a vector lane (fmla by element).
static inline void pack_a6(const float* A, size_t lda, int rows, int K, float* Ap) {
  for (int k = 0; k < K; ++k)
    for (int r = 0; r < 8; ++r) Ap[(size_t)k * 8 + r] = r < rows ? A[(size_t)r * lda + k] : 0.0f;
}
template <int MR>
static inline void mk_bf16_pk(const float* Ap, const uint16_t* P, int K, float* C, size_t ldc) {
  float32x4_t c[6][4];
  for (int r = 0; r < 6; ++r)
    for (int j = 0; j < 4; ++j) c[r][j] = vdupq_n_f32(0.0f);
  for (int k = 0; k < K; ++k) {
    uint16x8_t wa = vld1q_u16(P + (size_t)k * 16), wb = vld1q_u16(P + (size_t)k * 16 + 8);
    float32x4_t w[4] = {bf_lo(wa), bf_hi(wa), bf_lo(wb), bf_hi(wb)};
    float32x4_t a0 = vld1q_f32(Ap + (size_t)k * 8), a1 = vld1q_f32(Ap + (size_t)k * 8 + 4);
    for (int j = 0; j < 4; ++j) {
      c[0][j] = vfmaq_laneq_f32(c[0][j], w[j], a0, 0);
      if (MR > 1) c[1][j] = vfmaq_laneq_f32(c[1][j], w[j], a0, 1);
      if (MR > 2) c[2][j] = vfmaq_laneq_f32(c[2][j], w[j], a0, 2);
      if (MR > 3) c[3][j] = vfmaq_laneq_f32(c[3][j], w[j], a0, 3);
      if (MR > 4) c[4][j] = vfmaq_laneq_f32(c[4][j], w[j], a1, 0);
      if (MR > 5) c[5][j] = vfmaq_laneq_f32(c[5][j], w[j], a1, 1);
    }
  }
  for (int r = 0; r < MR; ++r)
    for (int j = 0; j < 4; ++j) vst1q_f32(C + (size_t)r * ldc + 4 * j, c[r][j]);
}
// Ap: caller scratch >= ceil(M/6) * K * 8 floats. Packs A, then panels x 6-row blocks.
static inline void gemm_bf16_panels_pk(const float* A, size_t lda, int M, const uint16_t* W, int K, int p0, int p1,
                                       float* C, size_t ldc, float* Ap) {
  const int nb = (M + 5) / 6;
  for (int b = 0; b < nb; ++b) pack_a6(A + (size_t)b * 6 * lda, lda, std::min(6, M - 6 * b), K, Ap + (size_t)b * K * 8);
  for (int p = p0; p < p1; ++p) {
    const uint16_t* P = W + (size_t)p * K * 16;
    float* Cp = C + (size_t)p * 16;
    for (int b = 0; b < nb; ++b) {
      const int rows = std::min(6, M - 6 * b);
      const float* a = Ap + (size_t)b * K * 8;
      float* c = Cp + (size_t)b * 6 * ldc;
      switch (rows) {
        case 6: mk_bf16_pk<6>(a, P, K, c, ldc); break;
        case 5: mk_bf16_pk<5>(a, P, K, c, ldc); break;
        case 4: mk_bf16_pk<4>(a, P, K, c, ldc); break;
        case 3: mk_bf16_pk<3>(a, P, K, c, ldc); break;
        case 2: mk_bf16_pk<2>(a, P, K, c, ldc); break;
        default: mk_bf16_pk<1>(a, P, K, c, ldc); break;
      }
    }
  }
}

// Panels [p0,p1) of A already packed by pack_a6 into Ap ([ceil(M/6)][K][8]).
static inline void gemm_bf16_prepacked(const float* Ap, int M, const uint16_t* W, int K, int p0, int p1, float* C,
                                       size_t ldc) {
  const int nb = (M + 5) / 6;
  for (int p = p0; p < p1; ++p) {
    const uint16_t* P = W + (size_t)p * K * 16;
    float* Cp = C + (size_t)p * 16;
    for (int b = 0; b < nb; ++b) {
      const int rows = std::min(6, M - 6 * b);
      const float* a = Ap + (size_t)b * K * 8;
      float* c = Cp + (size_t)b * 6 * ldc;
      switch (rows) {
        case 6: mk_bf16_pk<6>(a, P, K, c, ldc); break;
        case 5: mk_bf16_pk<5>(a, P, K, c, ldc); break;
        case 4: mk_bf16_pk<4>(a, P, K, c, ldc); break;
        case 3: mk_bf16_pk<3>(a, P, K, c, ldc); break;
        case 2: mk_bf16_pk<2>(a, P, K, c, ldc); break;
        default: mk_bf16_pk<1>(a, P, K, c, ldc); break;
      }
    }
  }
}

// Prefill with the bf16 panel widened ONCE per claimed panel into an fp32 scratch (K x 16, L1/L2 resident; exact:
// widening bf16 -> fp32 is a 16-bit shift), then the packed-A kernel reads fp32 B directly. Same FMAs in the same
// k order as mk_bf16_pk, so results are bit-identical; it removes the 4 shift-widen ops per 24 FMAs from the inner
// loop (single-core bench: fp32 B is 12-15% faster than bf16 B on Cortex-X4 / A720). The widening costs K x 16
// conversions per panel, amortised over ceil(M/6) row blocks (30 for a 180-token prompt).
static inline void widen_panel16(const uint16_t* P, int K, float* out) {
  for (int k = 0; k < K; ++k) {
    uint16x8_t a = vld1q_u16(P + (size_t)k * 16), b = vld1q_u16(P + (size_t)k * 16 + 8);
    vst1q_f32(out + (size_t)k * 16, bf_lo(a));
    vst1q_f32(out + (size_t)k * 16 + 4, bf_hi(a));
    vst1q_f32(out + (size_t)k * 16 + 8, bf_lo(b));
    vst1q_f32(out + (size_t)k * 16 + 12, bf_hi(b));
  }
}
template <int MR>
static inline void mk_f32_pk(const float* Ap, const float* Pf, int K, float* C, size_t ldc) {
  float32x4_t c[6][4];
  for (int r = 0; r < 6; ++r)
    for (int j = 0; j < 4; ++j) c[r][j] = vdupq_n_f32(0.0f);
  for (int k = 0; k < K; ++k) {
    const float* pw = Pf + (size_t)k * 16;
    float32x4_t w[4] = {vld1q_f32(pw), vld1q_f32(pw + 4), vld1q_f32(pw + 8), vld1q_f32(pw + 12)};
    float32x4_t a0 = vld1q_f32(Ap + (size_t)k * 8), a1 = vld1q_f32(Ap + (size_t)k * 8 + 4);
    for (int j = 0; j < 4; ++j) {
      c[0][j] = vfmaq_laneq_f32(c[0][j], w[j], a0, 0);
      if (MR > 1) c[1][j] = vfmaq_laneq_f32(c[1][j], w[j], a0, 1);
      if (MR > 2) c[2][j] = vfmaq_laneq_f32(c[2][j], w[j], a0, 2);
      if (MR > 3) c[3][j] = vfmaq_laneq_f32(c[3][j], w[j], a0, 3);
      if (MR > 4) c[4][j] = vfmaq_laneq_f32(c[4][j], w[j], a1, 0);
      if (MR > 5) c[5][j] = vfmaq_laneq_f32(c[5][j], w[j], a1, 1);
    }
  }
  for (int r = 0; r < MR; ++r)
    for (int j = 0; j < 4; ++j) vst1q_f32(C + (size_t)r * ldc + 4 * j, c[r][j]);
}
// Panels [p0,p1) of A already packed by pack_a6 into Ap; scratch >= K * 16 floats (per thread).
static inline void gemm_f32w_prepacked(const float* Ap, int M, const uint16_t* W, int K, int p0, int p1, float* C,
                                       size_t ldc, float* scratch) {
  const int nb = (M + 5) / 6;
  for (int p = p0; p < p1; ++p) {
    widen_panel16(W + (size_t)p * K * 16, K, scratch);
    float* Cp = C + (size_t)p * 16;
    for (int b = 0; b < nb; ++b) {
      const int rows = std::min(6, M - 6 * b);
      const float* a = Ap + (size_t)b * K * 8;
      float* c = Cp + (size_t)b * 6 * ldc;
      switch (rows) {
        case 6: mk_f32_pk<6>(a, scratch, K, c, ldc); break;
        case 5: mk_f32_pk<5>(a, scratch, K, c, ldc); break;
        case 4: mk_f32_pk<4>(a, scratch, K, c, ldc); break;
        case 3: mk_f32_pk<3>(a, scratch, K, c, ldc); break;
        case 2: mk_f32_pk<2>(a, scratch, K, c, ldc); break;
        default: mk_f32_pk<1>(a, scratch, K, c, ldc); break;
      }
    }
  }
}

template <int MR>
static inline void mk_f32(const float* A, size_t lda, const float* P, int K, float* C, size_t ldc) {
  float32x4_t c[MR][4];
  for (int r = 0; r < MR; ++r)
    for (int j = 0; j < 4; ++j) c[r][j] = vdupq_n_f32(0.0f);
  for (int k = 0; k < K; ++k) {
    float32x4_t w0 = vld1q_f32(P + (size_t)k * 16), w1 = vld1q_f32(P + (size_t)k * 16 + 4);
    float32x4_t w2 = vld1q_f32(P + (size_t)k * 16 + 8), w3 = vld1q_f32(P + (size_t)k * 16 + 12);
    for (int r = 0; r < MR; ++r) {
      float32x4_t a = vld1q_dup_f32(A + (size_t)r * lda + k);
      c[r][0] = vfmaq_f32(c[r][0], a, w0);
      c[r][1] = vfmaq_f32(c[r][1], a, w1);
      c[r][2] = vfmaq_f32(c[r][2], a, w2);
      c[r][3] = vfmaq_f32(c[r][3], a, w3);
    }
  }
  for (int r = 0; r < MR; ++r)
    for (int j = 0; j < 4; ++j) vst1q_f32(C + (size_t)r * ldc + 4 * j, c[r][j]);
}

static inline void gemm_f32_panels(const float* A, size_t lda, int M, const float* W, int K, int p0, int p1,
                                   float* C, size_t ldc) {
  for (int p = p0; p < p1; ++p) {
    const float* P = W + (size_t)p * K * 16;
    float* Cp = C + (size_t)p * 16;
    int m = 0;
    for (; m + 6 <= M; m += 6) mk_f32<6>(A + (size_t)m * lda, lda, P, K, Cp + (size_t)m * ldc, ldc);
    switch (M - m) {
      case 5: mk_f32<5>(A + (size_t)m * lda, lda, P, K, Cp + (size_t)m * ldc, ldc); break;
      case 4: mk_f32<4>(A + (size_t)m * lda, lda, P, K, Cp + (size_t)m * ldc, ldc); break;
      case 3: mk_f32<3>(A + (size_t)m * lda, lda, P, K, Cp + (size_t)m * ldc, ldc); break;
      case 2: mk_f32<2>(A + (size_t)m * lda, lda, P, K, Cp + (size_t)m * ldc, ldc); break;
      case 1: mk_f32<1>(A + (size_t)m * lda, lda, P, K, Cp + (size_t)m * ldc, ldc); break;
      default: break;
    }
  }
}

// ---- int8 SDOT GEMM (exact) ----
// x86 pack layout [N/16][K/2][2 groups][8 cols][2 k] -> SDOT layout [N/16][K/4][16 cols][4 k]; colsum[n] = sum_k W.
static inline void repack_i8_sdot(const int8_t* src, int K, int N, std::vector<int8_t>& dst, std::vector<int32_t>& colsum) {
  dst.assign((size_t)K * N, 0);
  colsum.assign((size_t)N, 0);
  for (int k = 0; k < K; ++k)
    for (int n = 0; n < N; ++n) {
      int p = n / 16, g = (n % 16) / 8, c = n % 8, kp = k / 2, kk = k % 2;
      int8_t w = src[(size_t)p * K * 16 + (size_t)kp * 32 + g * 16 + c * 2 + kk];
      dst[(size_t)p * K * 16 + (size_t)(k / 4) * 64 + (n % 16) * 4 + (k % 4)] = w;
      colsum[n] += w;
    }
}

template <int MR>
static inline void mk_s8dot(const int8_t* A, size_t lda, const int8_t* P, int K, int32_t* C, size_t ldc) {
  int32x4_t c[MR][4];
  for (int r = 0; r < MR; ++r)
    for (int j = 0; j < 4; ++j) c[r][j] = vdupq_n_s32(0);
  for (int k = 0; k < K; k += 16) {
    int8x16_t a[MR];
    for (int r = 0; r < MR; ++r) a[r] = vld1q_s8(A + (size_t)r * lda + k);
    const int8_t* w = P + (size_t)(k / 4) * 64;
#define VN_SDOT_Q(q)                                                                              \
    {                                                                                             \
      int8x16_t w0 = vld1q_s8(w + (q) * 64), w1 = vld1q_s8(w + (q) * 64 + 16);                    \
      int8x16_t w2 = vld1q_s8(w + (q) * 64 + 32), w3 = vld1q_s8(w + (q) * 64 + 48);               \
      for (int r = 0; r < MR; ++r) {                                                              \
        c[r][0] = vdotq_laneq_s32(c[r][0], w0, a[r], q);                                          \
        c[r][1] = vdotq_laneq_s32(c[r][1], w1, a[r], q);                                          \
        c[r][2] = vdotq_laneq_s32(c[r][2], w2, a[r], q);                                          \
        c[r][3] = vdotq_laneq_s32(c[r][3], w3, a[r], q);                                          \
      }                                                                                           \
    }
    VN_SDOT_Q(0) VN_SDOT_Q(1) VN_SDOT_Q(2) VN_SDOT_Q(3)
#undef VN_SDOT_Q
  }
  for (int r = 0; r < MR; ++r)
    for (int j = 0; j < 4; ++j) vst1q_s32(C + (size_t)r * ldc + 4 * j, c[r][j]);
}

// A8: (q - 128) int8 rows, K % 16 == 0. Writes raw dot products (caller applies the zero-point correction).
static inline void qgemm_s8dot_panels(const int8_t* A, size_t lda, int M, const int8_t* W, int K, int p0, int p1,
                                      int32_t* C, size_t ldc) {
  for (int p = p0; p < p1; ++p) {
    const int8_t* P = W + (size_t)p * K * 16;
    int32_t* Cp = C + (size_t)p * 16;
    int m = 0;
    for (; m + 4 <= M; m += 4) mk_s8dot<4>(A + (size_t)m * lda, lda, P, K, Cp + (size_t)m * ldc, ldc);
    switch (M - m) {
      case 3: mk_s8dot<3>(A + (size_t)m * lda, lda, P, K, Cp + (size_t)m * ldc, ldc); break;
      case 2: mk_s8dot<2>(A + (size_t)m * lda, lda, P, K, Cp + (size_t)m * ldc, ldc); break;
      case 1: mk_s8dot<1>(A + (size_t)m * lda, lda, P, K, Cp + (size_t)m * ldc, ldc); break;
      default: break;
    }
  }
}

// 4-wide expf, same Cephes steps (and fused ops) as exp256.
static inline float32x4_t exp4(float32x4_t x) {
  x = vminq_f32(vmaxq_f32(x, vdupq_n_f32(-88.3762626647949f)), vdupq_n_f32(88.3762626647949f));
  float32x4_t fx = vfmaq_f32(vdupq_n_f32(0.5f), x, vdupq_n_f32(1.44269504088896341f));
  fx = vrndmq_f32(fx);
  x = vfmsq_f32(x, fx, vdupq_n_f32(0.693359375f));
  x = vfmsq_f32(x, fx, vdupq_n_f32(-2.12194440e-4f));
  float32x4_t z = vmulq_f32(x, x);
  float32x4_t y = vdupq_n_f32(1.9875691500E-4f);
  y = vfmaq_f32(vdupq_n_f32(1.3981999507E-3f), y, x);
  y = vfmaq_f32(vdupq_n_f32(8.3334519073E-3f), y, x);
  y = vfmaq_f32(vdupq_n_f32(4.1665795894E-2f), y, x);
  y = vfmaq_f32(vdupq_n_f32(1.6666665459E-1f), y, x);
  y = vfmaq_f32(vdupq_n_f32(5.0000001201E-1f), y, x);
  y = vfmaq_f32(x, y, z);
  y = vaddq_f32(y, vdupq_n_f32(1.0f));
  int32x4_t e = vshlq_n_s32(vaddq_s32(vcvtq_s32_f32(fx), vdupq_n_s32(127)), 23);
  return vmulq_f32(y, vreinterpretq_f32_s32(e));
}

// hsum of an 8-wide value held as (lo, hi), same tree as hsum256: ((l0+h0)+(l2+h2)) + ((l1+h1)+(l3+h3)).
static inline float hsum8(float32x4_t lo, float32x4_t hi) {
  float32x4_t s = vaddq_f32(lo, hi);
  float32x2_t t = vadd_f32(vget_low_f32(s), vget_high_f32(s));
  return vget_lane_f32(t, 0) + vget_lane_f32(t, 1);
}

template <int G>
static inline void attn_gqa64(const float* q, const float* Kc, const float* Vc, int n, float sh, float* sc,
                              float* out, int out_stride) {
  float32x4_t vsh = vdupq_n_f32(sh);
  float32x4_t qs[G][16];
  for (int g = 0; g < G; ++g)
    for (int i = 0; i < 16; ++i) qs[g][i] = vmulq_f32(vld1q_f32(q + g * 64 + 4 * i), vsh);
  float mx[G];
  for (int g = 0; g < G; ++g) mx[g] = -INFINITY;
  for (int j = 0; j < n; ++j) {
    const float* kr = Kc + (size_t)j * 64;
    float32x4_t lo[G], hi[G];
    for (int g = 0; g < G; ++g) { lo[g] = vdupq_n_f32(0.0f); hi[g] = vdupq_n_f32(0.0f); }
    for (int i = 0; i < 8; ++i) {
      float32x4_t k0 = vmulq_f32(vld1q_f32(kr + 8 * i), vsh), k1 = vmulq_f32(vld1q_f32(kr + 8 * i + 4), vsh);
      for (int g = 0; g < G; ++g) {
        lo[g] = vfmaq_f32(lo[g], qs[g][2 * i], k0);
        hi[g] = vfmaq_f32(hi[g], qs[g][2 * i + 1], k1);
      }
    }
    for (int g = 0; g < G; ++g) {
      float v = hsum8(lo[g], hi[g]);
      sc[g * n + j] = v;
      mx[g] = v > mx[g] ? v : mx[g];
    }
  }
  for (int g = 0; g < G; ++g) {
    float* s = sc + g * n;
    float32x4_t vm = vdupq_n_f32(mx[g]), slo = vdupq_n_f32(0.0f), shi = vdupq_n_f32(0.0f);
    int j = 0;
    for (; j + 8 <= n; j += 8) {
      float32x4_t e0 = exp4(vsubq_f32(vld1q_f32(s + j), vm));
      float32x4_t e1 = exp4(vsubq_f32(vld1q_f32(s + j + 4), vm));
      vst1q_f32(s + j, e0);
      vst1q_f32(s + j + 4, e1);
      slo = vaddq_f32(slo, e0);
      shi = vaddq_f32(shi, e1);
    }
    float sum = hsum8(slo, shi);
    for (; j < n; ++j) { s[j] = std::exp(s[j] - mx[g]); sum += s[j]; }
    float inv = 1.0f / sum;
    for (j = 0; j < n; ++j) s[j] *= inv;
  }
  float32x4_t o[G][16];
  for (int g = 0; g < G; ++g)
    for (int i = 0; i < 16; ++i) o[g][i] = vdupq_n_f32(0.0f);
  for (int j = 0; j < n; ++j) {
    const float* vr = Vc + (size_t)j * 64;
    for (int i = 0; i < 16; ++i) {
      float32x4_t vv = vld1q_f32(vr + 4 * i);
      for (int g = 0; g < G; ++g) o[g][i] = vfmaq_f32(o[g][i], vdupq_n_f32(sc[g * n + j]), vv);
    }
  }
  for (int g = 0; g < G; ++g)
    for (int i = 0; i < 16; ++i) vst1q_f32(out + (size_t)g * out_stride + 4 * i, o[g][i]);
}

static inline void split(int n, int nt, int t, int& a, int& b) {
  a = (int)((int64_t)n * t / nt);
  b = (int)((int64_t)n * (t + 1) / nt);
}

static inline void cpu_relax() { __asm__ __volatile__("yield" ::: "memory"); }

// Spin (bounded by wall time) until a != v. Phones: a short spin keeps the next fork/join (~30-50 us apart
// while a request is running) off the futex path; between requests the pool sleeps on the condvar.
template <class A, class T>
static inline bool wait_change_us(const A& a, T v, long us) {
  auto t0 = std::chrono::steady_clock::now();
  for (;;) {
    for (int i = 0; i < 64; ++i) {
      if (a.load(std::memory_order_acquire) != v) return true;
      cpu_relax();
    }
    if (std::chrono::duration_cast<std::chrono::microseconds>(std::chrono::steady_clock::now() - t0).count() >= us)
      return a.load(std::memory_order_acquire) != v;
  }
}

// Apple chips with SME2 (M4, A19 and later): the Apple-specific defaults apply to these (measured on M6 and A19 Pro).
static inline bool apple_sme2() {
#if defined(__APPLE__)
  static const bool v = [] {
    int x = 0;
    size_t n = sizeof x;
    return sysctlbyname("hw.optional.arm.FEAT_SME2", &x, &n, nullptr, 0) == 0 && x != 0;
  }();
  return v;
#else
  return false;
#endif
}

#if defined(__APPLE__)
// C[0:M, 16 p0 : 16 p1] = A[M][K] x W through Accelerate, which runs on the SME units of the chips apple_sme2() names.
// The bf16 panels [p][k][16] are widened into one row-major fp32 block. One fused multiply-add per k, k ascending, per
// output element, like gemm_bf16_panels (kernel_test checks the bits).
static inline void gemm_accel(const float* A, size_t lda, int M, const uint16_t* W, int K, int p0, int p1, float* C,
                              size_t ldc) {
  static thread_local std::vector<float> w;
  const int n = (p1 - p0) * 16;
  if (w.size() < (size_t)K * n) w.resize((size_t)K * n);
  for (int p = p0; p < p1; ++p)
    for (int k = 0; k < K; ++k) {
      const uint16_t* in = W + ((size_t)p * K + k) * 16;
      float* out = w.data() + (size_t)k * n + (size_t)(p - p0) * 16;
      const uint16x8_t lo = vld1q_u16(in), hi = vld1q_u16(in + 8);
      vst1q_f32(out, bf_lo(lo));
      vst1q_f32(out + 4, bf_hi(lo));
      vst1q_f32(out + 8, bf_lo(hi));
      vst1q_f32(out + 12, bf_hi(hi));
    }
  cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasNoTrans, M, n, K, 1.f, A, (int)lda, w.data(), n, 0.f,
              C + (size_t)p0 * 16, (int)ldc);
}
#endif

static inline long spin_us() {
  // SME2 Apple: idle workers that spin for longer take cores from the SME callers and the codec.
  static long s = [] { const char* e = getenv("VCVN_SPIN_US"); return e ? atol(e) : apple_sme2() ? 200L : 2000L; }();
  return s;
}

// Fork/join pool, thread 0 = caller. run(f, na) uses only threads [0, na): the others are PARKED on their own
// condition variable (no spinning, no wake-ups per phase), so cores given to the pool for prefill can be lent to
// other work (the codec) while single-stream decode runs on a few cores.
class Pool {
 public:
  explicit Pool(const std::vector<int>& cpus) : n_((int)cpus.size()) {
    if (n_ < 1) n_ = 1;
    cpus_ = cpus;
    state_.store(uint64_t(n_));  // job 0: every worker spins until job 1
    for (int t = 1; t < n_; ++t) th_.emplace_back([this, t] { worker(t); });
  }
  ~Pool() {
    {
      std::lock_guard<std::mutex> g(m_);
      stop_ = true;
      state_.fetch_add(1 << 16, std::memory_order_release);
    }
    cv_.notify_all();
    cv_park_.notify_all();
    for (auto& t : th_) t.join();
  }
  int size() const { return n_; }
  void pin_self(int t) const;
  void run(const std::function<void(int, int)>& f) { run(f, n_); }
  void run(const std::function<void(int, int)>& f, int na) {
    if (na < 1) na = 1;
    if (na > n_) na = n_;
    fn_ = &f;
    done_.store(0, std::memory_order_relaxed);
    int prev;
    {
      std::lock_guard<std::mutex> g(m_);
      const uint64_t s = state_.load(std::memory_order_relaxed);
      prev = threads_of(s);
      state_.store(((s >> 16) + 1) << 16 | uint64_t(na), std::memory_order_release);
    }
    if (na > prev) cv_park_.notify_all();
    if (sleeping_.load(std::memory_order_acquire) > 0) cv_.notify_all();
    f(0, na);
    int d;
    while ((d = done_.load(std::memory_order_acquire)) != na - 1) wait_change_us(done_, d, 1L << 40);
  }

 private:
  static int threads_of(uint64_t s) { return int(s & 0xffff); }
  void worker(int t) {
    pin_self(t);
    uint64_t seen = 0;  // number of the last job looked at; 0 so a worker that starts late still takes job 1
    for (;;) {
      uint64_t s = state_.load(std::memory_order_acquire);
      if (t >= threads_of(s)) {
        std::unique_lock<std::mutex> lk(m_);
        cv_park_.wait(lk, [&] {
          s = state_.load(std::memory_order_acquire);
          return stop_ || (threads_of(s) > t && s >> 16 != seen);
        });
      } else {
        while ((s = state_.load(std::memory_order_acquire)) >> 16 == seen) {
          if (wait_change_us(state_, s, spin_us())) continue;
          std::unique_lock<std::mutex> lk(m_);
          sleeping_.fetch_add(1, std::memory_order_acq_rel);
          cv_.wait(lk, [&] { return stop_ || state_.load(std::memory_order_acquire) != s; });
          sleeping_.fetch_sub(1, std::memory_order_acq_rel);
        }
      }
      seen = s >> 16;
      if (stop_) return;
      const int na = threads_of(s);  // from the same word as the job number, never a later job's
      if (t < na) {
        (*fn_)(t, na);
        done_.fetch_add(1, std::memory_order_acq_rel);
      }
    }
  }
  int n_;
  std::vector<int> cpus_;
  std::vector<std::thread> th_;
  std::atomic<uint64_t> state_{0};  // job number << 16 | threads of that job
  std::atomic<int> done_{0};
  std::atomic<int> sleeping_{0};
  const std::function<void(int, int)>* fn_ = nullptr;
  std::mutex m_;
  std::condition_variable cv_, cv_park_;
  bool stop_ = false;
};

}  // namespace vn

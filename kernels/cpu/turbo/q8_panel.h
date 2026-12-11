// Q8_0 packed-panel GEMV/GEMM (weights int8 + one f16 scale per 32 inputs, activations FP32), AVX2+FMA+F16C.
//
// Why: T3 decode at batch 1 streams every weight once per token, so it is memory-bound. The GGUF stores the T3
// matrices as Q8_0 (34 bytes per 32 weights); keeping them in that form reads 1.0625 B per weight instead of 4.
//
// Layout (same panels as f32_panel.h, so the same thread split and epilogues apply). Weight W given as the GGUF
// [N][K] Q8_0 tensor (row n = output n, blocks of 32 along K). Panel p holds columns [16p, 16p+16):
//   Q[p][k][0..15] = q(n = 16p + j, k)               int8, K*16 bytes per panel
//   S[p][k/32][0..15] = d(n = 16p + j, block k/32)   f16 bits, K/2 bytes per panel
// Padded columns (n >= N) have q = 0 and d = 0.
//
// Order of operations: identical to f32_panel.h with w = d * q, which is exact in FP32 (11-bit significand times
// an 8-bit integer), the value turbo_gguf::dequant produces. So every output is bit-identical to the FP32 panel
// kernels run on the dequantised matrix: same single ascending-k FMA chain per output, batch- and thread-invariant.
#pragma once

#include "android_avx2_compat.h"
#include <cstddef>
#include <cstdint>
#include <cstring>

#include "f32_panel.h"

namespace vck::cpu::turbo {

// Pack a GGUF Q8_0 [N][K] tensor (blocks {u16 f16 d; int8 q[32]}) into Q/S panels. K % 32 == 0.
inline void pack_q8_nk(const uint8_t* blocks, int N, int K, int8_t* Q, uint16_t* S) {
  const int np = (N + kNR - 1) / kNR, nb = K / 32;
  const size_t row_bytes = static_cast<size_t>(nb) * 34;
  for (int p = 0; p < np; ++p)
    for (int j = 0; j < kNR; ++j) {
      const int n = p * kNR + j;
      for (int b = 0; b < nb; ++b) {
        uint16_t d = 0;
        const uint8_t* blk = n < N ? blocks + static_cast<size_t>(n) * row_bytes + static_cast<size_t>(b) * 34 : nullptr;
        if (blk) std::memcpy(&d, blk, 2);
        S[(static_cast<size_t>(p) * nb + b) * kNR + j] = d;
        for (int i = 0; i < 32; ++i)
          Q[(static_cast<size_t>(p) * K + b * 32 + i) * kNR + j] = blk ? static_cast<int8_t>(blk[2 + i]) : 0;
      }
    }
}

#if defined(__aarch64__)
// aarch64 NEON bodies (S25 / Android route). Same contract as the AVX2 bodies below: w = d * q in FP32 (exact), one
// ascending-k vfmaq chain per output (fused multiply-add like _mm256_fmadd_ps), so the outputs are bit-identical to the
// FP32 panel kernels on the dequantised matrix and to the x86 build.
namespace q8detail {
// 16 weights of panel row k (columns 0..15) times their scales d0..d3 (4 columns each).
inline void w16(const int8_t* q, float32x4_t d0, float32x4_t d1, float32x4_t d2, float32x4_t d3, float32x4_t& w0,
                float32x4_t& w1, float32x4_t& w2, float32x4_t& w3) {
  const int8x16_t v = vld1q_s8(q);
  const int16x8_t lo = vmovl_s8(vget_low_s8(v)), hi = vmovl_high_s8(v);
  w0 = vmulq_f32(vcvtq_f32_s32(vmovl_s16(vget_low_s16(lo))), d0);
  w1 = vmulq_f32(vcvtq_f32_s32(vmovl_high_s16(lo)), d1);
  w2 = vmulq_f32(vcvtq_f32_s32(vmovl_s16(vget_low_s16(hi))), d2);
  w3 = vmulq_f32(vcvtq_f32_s32(vmovl_high_s16(hi)), d3);
}
// f16 scales of 16 columns -> FP32 (FCVTL is exact, like _mm256_cvtph_ps).
inline void scales(const uint16_t* s, float32x4_t& d0, float32x4_t& d1, float32x4_t& d2, float32x4_t& d3) {
  const float16x8_t a = vreinterpretq_f16_u16(vld1q_u16(s)), b = vreinterpretq_f16_u16(vld1q_u16(s + 8));
  d0 = vcvt_f32_f16(vget_low_f16(a));
  d1 = vcvt_high_f32_f16(a);
  d2 = vcvt_f32_f16(vget_low_f16(b));
  d3 = vcvt_high_f32_f16(b);
}
}  // namespace q8detail

// y[0..16*np) for one input row x[K]: two panels per pass (8 FMA chains), x read 4 k at a time (vfmaq_laneq).
inline void gemv_q8_panels(const int8_t* __restrict Q, const uint16_t* __restrict S, const float* __restrict x,
                           int K, int np, float* __restrict y) {
  using namespace q8detail;
  const size_t qs = static_cast<size_t>(K) * kNR, ss = static_cast<size_t>(K / 32) * kNR;
  int p = 0;
  for (; p + 2 <= np; p += 2) {
    const int8_t* qa = Q + p * qs;
    const int8_t* qb = qa + qs;
    const uint16_t* sa = S + p * ss;
    const uint16_t* sb = sa + ss;
    float32x4_t a0 = vdupq_n_f32(0), a1 = a0, a2 = a0, a3 = a0, b0 = a0, b1 = a0, b2 = a0, b3 = a0;
    for (int kb = 0; kb < K; kb += 32) {
      float32x4_t da0, da1, da2, da3, db0, db1, db2, db3;
      scales(sa + (kb / 32) * kNR, da0, da1, da2, da3);
      scales(sb + (kb / 32) * kNR, db0, db1, db2, db3);
      for (int k = kb; k < kb + 32; k += 4) {
        const float32x4_t xv = vld1q_f32(x + k);
#define MM_Q8_STEP(L)                                                                   \
  {                                                                                     \
    float32x4_t w0, w1, w2, w3;                                                         \
    w16(qa + static_cast<size_t>(k + L) * kNR, da0, da1, da2, da3, w0, w1, w2, w3);     \
    a0 = vfmaq_laneq_f32(a0, w0, xv, L); a1 = vfmaq_laneq_f32(a1, w1, xv, L);           \
    a2 = vfmaq_laneq_f32(a2, w2, xv, L); a3 = vfmaq_laneq_f32(a3, w3, xv, L);           \
    w16(qb + static_cast<size_t>(k + L) * kNR, db0, db1, db2, db3, w0, w1, w2, w3);     \
    b0 = vfmaq_laneq_f32(b0, w0, xv, L); b1 = vfmaq_laneq_f32(b1, w1, xv, L);           \
    b2 = vfmaq_laneq_f32(b2, w2, xv, L); b3 = vfmaq_laneq_f32(b3, w3, xv, L);           \
  }
        MM_Q8_STEP(0) MM_Q8_STEP(1) MM_Q8_STEP(2) MM_Q8_STEP(3)
#undef MM_Q8_STEP
      }
    }
    float* yy = y + p * kNR;
    vst1q_f32(yy + 0, a0);  vst1q_f32(yy + 4, a1);  vst1q_f32(yy + 8, a2);  vst1q_f32(yy + 12, a3);
    vst1q_f32(yy + 16, b0); vst1q_f32(yy + 20, b1); vst1q_f32(yy + 24, b2); vst1q_f32(yy + 28, b3);
  }
  for (; p < np; ++p) {
    const int8_t* qa = Q + p * qs;
    const uint16_t* sa = S + p * ss;
    float32x4_t a0 = vdupq_n_f32(0), a1 = a0, a2 = a0, a3 = a0;
    for (int kb = 0; kb < K; kb += 32) {
      float32x4_t da0, da1, da2, da3;
      scales(sa + (kb / 32) * kNR, da0, da1, da2, da3);
      for (int k = kb; k < kb + 32; ++k) {
        float32x4_t w0, w1, w2, w3;
        w16(qa + static_cast<size_t>(k) * kNR, da0, da1, da2, da3, w0, w1, w2, w3);
        const float xk = x[k];
        a0 = vfmaq_n_f32(a0, w0, xk); a1 = vfmaq_n_f32(a1, w1, xk);
        a2 = vfmaq_n_f32(a2, w2, xk); a3 = vfmaq_n_f32(a3, w3, xk);
      }
    }
    float* yy = y + p * kNR;
    vst1q_f32(yy + 0, a0); vst1q_f32(yy + 4, a1); vst1q_f32(yy + 8, a2); vst1q_f32(yy + 12, a3);
  }
}

// FP32 copy of one panel (K x 16, the f32_panel.h layout): exact d * q, for tiles that reuse a panel many times.
inline void dequant_q8_panel(const int8_t* __restrict Q, const uint16_t* __restrict S, int K, float* __restrict P) {
  using namespace q8detail;
  for (int kb = 0; kb < K; kb += 32) {
    float32x4_t d0, d1, d2, d3;
    scales(S + (kb / 32) * kNR, d0, d1, d2, d3);
    for (int k = kb; k < kb + 32; ++k) {
      float32x4_t w0, w1, w2, w3;
      w16(Q + static_cast<size_t>(k) * kNR, d0, d1, d2, d3, w0, w1, w2, w3);
      float* o = P + static_cast<size_t>(k) * kNR;
      vst1q_f32(o, w0); vst1q_f32(o + 4, w1); vst1q_f32(o + 8, w2); vst1q_f32(o + 12, w3);
    }
  }
}

// Up to 6 rows of X times ONE Q8 panel: each 32-k block is dequantised once into an L1 buffer, then the FP32 6x16
// FMA tile (24 accumulators) runs on it. Same per-output ascending-k chain as gemm_tile6.
inline void gemm_q8_tile6(const int8_t* __restrict Q, const uint16_t* __restrict S, const float* __restrict X,
                          size_t ldx, int K, int mr, float* __restrict Y, size_t ldy) {
  alignas(64) float w[32 * kNR];
  float32x4_t r[6][4];
  for (auto& row : r)
    for (auto& v : row) v = vdupq_n_f32(0);
  const float* xr[6];
  for (int i = 0; i < 6; ++i) xr[i] = X + (mr > i ? i : 0) * ldx;
  for (int kb = 0; kb < K; kb += 32) {
    dequant_q8_panel(Q + static_cast<size_t>(kb) * kNR, S + (kb / 32) * kNR, 32, w);
    for (int k = 0; k < 32; ++k) {
      const float32x4_t w0 = vld1q_f32(w + k * kNR), w1 = vld1q_f32(w + k * kNR + 4), w2 = vld1q_f32(w + k * kNR + 8),
                        w3 = vld1q_f32(w + k * kNR + 12);
      for (int i = 0; i < 6; ++i) {
        const float xk = xr[i][kb + k];
        r[i][0] = vfmaq_n_f32(r[i][0], w0, xk); r[i][1] = vfmaq_n_f32(r[i][1], w1, xk);
        r[i][2] = vfmaq_n_f32(r[i][2], w2, xk); r[i][3] = vfmaq_n_f32(r[i][3], w3, xk);
      }
    }
  }
  for (int i = 0; i < mr; ++i)
    for (int c = 0; c < 4; ++c) vst1q_f32(Y + i * ldy + 4 * c, r[i][c]);
}

// ---- Optional approximation (engine option t3_int8, aarch64 with dotprod only): Q8_0 weights x Q8_0 activations.
// The activation row is quantised per 32-block like ggml's quantize_row_q8_0 (d = amax/127, q = round(x/d)), each
// block's int8 dot runs on SDOT, and the block sums are scaled and accumulated in FP32 in ascending block order.
// NOT bit-identical to the FP32 chain above (int8 activations): quality has to be checked per use.
// Panel layout for SDOT: [p][K/4][16 columns][4 k] (four consecutive k of one column in one 32-bit lane).
inline void q8_panel_to_sdot(int8_t* __restrict Q, int K, int8_t* __restrict tmp /* K*16 bytes */) {
  std::memcpy(tmp, Q, static_cast<size_t>(K) * kNR);
  for (int k = 0; k < K; ++k)
    for (int c = 0; c < kNR; ++c) Q[(static_cast<size_t>(k / 4) * kNR + c) * 4 + k % 4] = tmp[static_cast<size_t>(k) * kNR + c];
}
inline void quant_row_q8(const float* __restrict x, int K, int8_t* __restrict q, float* __restrict d) {
  for (int b = 0; b < K / 32; ++b) {
    const float* xb = x + b * 32;
    float32x4_t m = vdupq_n_f32(0);
    for (int i = 0; i < 32; i += 4) m = vmaxq_f32(m, vabsq_f32(vld1q_f32(xb + i)));
    const float amax = vmaxvq_f32(m), db = amax / 127.0f, id = db != 0.0f ? 1.0f / db : 0.0f;
    d[b] = db;
    for (int i = 0; i < 32; i += 8) {  // round half away from zero (roundf), as ggml
      const int32x4_t a = vcvtaq_s32_f32(vmulq_n_f32(vld1q_f32(xb + i), id));
      const int32x4_t c = vcvtaq_s32_f32(vmulq_n_f32(vld1q_f32(xb + i + 4), id));
      vst1_s8(q + b * 32 + i, vmovn_s16(vcombine_s16(vmovn_s32(a), vmovn_s32(c))));
    }
  }
}
__attribute__((target("dotprod")))
inline void gemv_q8_sdot(const int8_t* __restrict Qd, const uint16_t* __restrict S, const int8_t* __restrict qx,
                         const float* __restrict dx, int K, int np, float* __restrict y) {
  const size_t ps = static_cast<size_t>(K) * kNR, ss = static_cast<size_t>(K / 32) * kNR;
  for (int p = 0; p < np; ++p) {
    const int8_t* w = Qd + p * ps;
    const uint16_t* sp = S + p * ss;
    float32x4_t f0 = vdupq_n_f32(0), f1 = f0, f2 = f0, f3 = f0;
    for (int b = 0; b < K / 32; ++b, w += 32 * kNR) {
      int32x4_t i0 = vdupq_n_s32(0), i1 = i0, i2 = i0, i3 = i0;
      for (int g = 0; g < 2; ++g) {
        const int8x16_t xv = vld1q_s8(qx + b * 32 + g * 16);
        const int8_t* wg = w + g * 4 * 64;
        i0 = vdotq_laneq_s32(i0, vld1q_s8(wg + 0), xv, 0); i1 = vdotq_laneq_s32(i1, vld1q_s8(wg + 16), xv, 0);
        i2 = vdotq_laneq_s32(i2, vld1q_s8(wg + 32), xv, 0); i3 = vdotq_laneq_s32(i3, vld1q_s8(wg + 48), xv, 0);
        i0 = vdotq_laneq_s32(i0, vld1q_s8(wg + 64), xv, 1); i1 = vdotq_laneq_s32(i1, vld1q_s8(wg + 80), xv, 1);
        i2 = vdotq_laneq_s32(i2, vld1q_s8(wg + 96), xv, 1); i3 = vdotq_laneq_s32(i3, vld1q_s8(wg + 112), xv, 1);
        i0 = vdotq_laneq_s32(i0, vld1q_s8(wg + 128), xv, 2); i1 = vdotq_laneq_s32(i1, vld1q_s8(wg + 144), xv, 2);
        i2 = vdotq_laneq_s32(i2, vld1q_s8(wg + 160), xv, 2); i3 = vdotq_laneq_s32(i3, vld1q_s8(wg + 176), xv, 2);
        i0 = vdotq_laneq_s32(i0, vld1q_s8(wg + 192), xv, 3); i1 = vdotq_laneq_s32(i1, vld1q_s8(wg + 208), xv, 3);
        i2 = vdotq_laneq_s32(i2, vld1q_s8(wg + 224), xv, 3); i3 = vdotq_laneq_s32(i3, vld1q_s8(wg + 240), xv, 3);
      }
      float32x4_t d0, d1, d2, d3;
      q8detail::scales(sp + b * kNR, d0, d1, d2, d3);
      const float db = dx[b];
      f0 = vfmaq_f32(f0, vcvtq_f32_s32(i0), vmulq_n_f32(d0, db)); f1 = vfmaq_f32(f1, vcvtq_f32_s32(i1), vmulq_n_f32(d1, db));
      f2 = vfmaq_f32(f2, vcvtq_f32_s32(i2), vmulq_n_f32(d2, db)); f3 = vfmaq_f32(f3, vcvtq_f32_s32(i3), vmulq_n_f32(d3, db));
    }
    vst1q_f32(y + p * kNR, f0); vst1q_f32(y + p * kNR + 4, f1); vst1q_f32(y + p * kNR + 8, f2); vst1q_f32(y + p * kNR + 12, f3);
  }
}

#else  // x86-64 AVX2 bodies

namespace q8detail {
// 8 weights of panel row k, columns [c, c+8): d * q in FP32 (exact).
inline __m256 w8(const int8_t* q, __m256 d) {
  __m128i b;
  std::memcpy(&b, q, 8);  // movq
  return _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(b)), d);
}
inline void scales(const uint16_t* s, __m256& lo, __m256& hi) {
  lo = _mm256_cvtph_ps(_mm_loadu_si128(reinterpret_cast<const __m128i*>(s)));
  hi = _mm256_cvtph_ps(_mm_loadu_si128(reinterpret_cast<const __m128i*>(s + 8)));
}
}  // namespace q8detail

// y[0..16*np) for one input row x[K] over np panels starting at panel pointers Q (= base + p0*K*16) and
// S (= base + p0*(K/32)*16). Two panels per pass: 4 FMA chains plus the dequantisation work per k.
inline void gemv_q8_panels(const int8_t* __restrict Q, const uint16_t* __restrict S, const float* __restrict x,
                           int K, int np, float* __restrict y) {
  using namespace q8detail;
  const size_t qs = static_cast<size_t>(K) * kNR, ss = static_cast<size_t>(K / 32) * kNR;
  int p = 0;
  for (; p + 2 <= np; p += 2) {
    const int8_t* qa = Q + p * qs;
    const int8_t* qb = qa + qs;
    const uint16_t* sa = S + p * ss;
    const uint16_t* sb = sa + ss;
    __m256 a0 = _mm256_setzero_ps(), a1 = _mm256_setzero_ps(), b0 = _mm256_setzero_ps(), b1 = _mm256_setzero_ps();
    for (int kb = 0; kb < K; kb += 32) {
      __m256 da0, da1, db0, db1;
      scales(sa + (kb / 32) * kNR, da0, da1);
      scales(sb + (kb / 32) * kNR, db0, db1);
      for (int k = kb; k < kb + 32; ++k) {
        const __m256 xk = _mm256_broadcast_ss(x + k);
        const size_t o = static_cast<size_t>(k) * kNR;
        a0 = _mm256_fmadd_ps(xk, w8(qa + o, da0), a0);
        a1 = _mm256_fmadd_ps(xk, w8(qa + o + 8, da1), a1);
        b0 = _mm256_fmadd_ps(xk, w8(qb + o, db0), b0);
        b1 = _mm256_fmadd_ps(xk, w8(qb + o + 8, db1), b1);
      }
    }
    float* yy = y + p * kNR;
    _mm256_storeu_ps(yy + 0, a0);  _mm256_storeu_ps(yy + 8, a1);
    _mm256_storeu_ps(yy + 16, b0); _mm256_storeu_ps(yy + 24, b1);
  }
  for (; p < np; ++p) {
    const int8_t* qa = Q + p * qs;
    const uint16_t* sa = S + p * ss;
    __m256 a0 = _mm256_setzero_ps(), a1 = _mm256_setzero_ps();
    for (int kb = 0; kb < K; kb += 32) {
      __m256 da0, da1;
      scales(sa + (kb / 32) * kNR, da0, da1);
      for (int k = kb; k < kb + 32; ++k) {
        const __m256 xk = _mm256_broadcast_ss(x + k);
        const size_t o = static_cast<size_t>(k) * kNR;
        a0 = _mm256_fmadd_ps(xk, w8(qa + o, da0), a0);
        a1 = _mm256_fmadd_ps(xk, w8(qa + o + 8, da1), a1);
      }
    }
    _mm256_storeu_ps(y + p * kNR, a0);
    _mm256_storeu_ps(y + p * kNR + 8, a1);
  }
}

// MR (1..3) rows of X times ONE Q8 panel. Same per-output chain. For 2-3 users decoding together: the 6-row tile
// spent 6 rows of FMAs on them and made a 2-user step compute-bound (q8_selftest: 19.9 vs 11.8 ms on 4 threads).
template <int MR>
inline void gemm_q8_tile(const int8_t* __restrict Q, const uint16_t* __restrict S, const float* __restrict X,
                         size_t ldx, int K, float* __restrict Y, size_t ldy) {
  using namespace q8detail;
  static_assert(MR >= 1 && MR <= 3, "4-6 rows use gemm_q8_tile6_full (the templated loop spills there)");
  __m256 r[MR][2];
  for (int i = 0; i < MR; ++i) r[i][0] = r[i][1] = _mm256_setzero_ps();
  for (int kb = 0; kb < K; kb += 32) {
    __m256 dlo, dhi;
    scales(S + (kb / 32) * kNR, dlo, dhi);
    for (int k = kb; k < kb + 32; ++k) {
      const size_t o = static_cast<size_t>(k) * kNR;
      const __m256 w0 = w8(Q + o, dlo), w1 = w8(Q + o + 8, dhi);
      for (int i = 0; i < MR; ++i) {
        const __m256 xb = _mm256_broadcast_ss(X + i * ldx + k);
        r[i][0] = _mm256_fmadd_ps(xb, w0, r[i][0]);
        r[i][1] = _mm256_fmadd_ps(xb, w1, r[i][1]);
      }
    }
  }
  for (int i = 0; i < MR; ++i) {
    _mm256_storeu_ps(Y + i * ldy, r[i][0]);
    _mm256_storeu_ps(Y + i * ldy + 8, r[i][1]);
  }
}

// 4-6 rows of X (row stride ldx) times ONE Q8 panel -> Y (row stride ldy). Same per-output chain. Always does 6 rows
// of FMAs (rows past mr alias row 0), which is the right trade only when most rows are real.
inline void gemm_q8_tile6_full(const int8_t* __restrict Q, const uint16_t* __restrict S, const float* __restrict X,
                          size_t ldx, int K, int mr, float* __restrict Y, size_t ldy) {
  using namespace q8detail;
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
  for (int kb = 0; kb < K; kb += 32) {
    alignas(32) float d[kNR];
    {
      __m256 lo, hi;
      scales(S + (kb / 32) * kNR, lo, hi);
      _mm256_store_ps(d, lo);
      _mm256_store_ps(d + 8, hi);
    }
    for (int k = kb; k < kb + 32; ++k) {
      const size_t o = static_cast<size_t>(k) * kNR;
      const __m256 w0 = w8(Q + o, _mm256_load_ps(d));
      const __m256 w1 = w8(Q + o + 8, _mm256_load_ps(d + 8));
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
  }
  _mm256_storeu_ps(Y, r00); _mm256_storeu_ps(Y + 8, r01);
  if (mr > 1) { _mm256_storeu_ps(Y + ldy, r10); _mm256_storeu_ps(Y + ldy + 8, r11); }
  if (mr > 2) { _mm256_storeu_ps(Y + 2 * ldy, r20); _mm256_storeu_ps(Y + 2 * ldy + 8, r21); }
  if (mr > 3) { _mm256_storeu_ps(Y + 3 * ldy, r30); _mm256_storeu_ps(Y + 3 * ldy + 8, r31); }
  if (mr > 4) { _mm256_storeu_ps(Y + 4 * ldy, r40); _mm256_storeu_ps(Y + 4 * ldy + 8, r41); }
  if (mr > 5) { _mm256_storeu_ps(Y + 5 * ldy, r50); _mm256_storeu_ps(Y + 5 * ldy + 8, r51); }
}

// Up to 6 rows (mr) times ONE Q8 panel.
inline void gemm_q8_tile6(const int8_t* __restrict Q, const uint16_t* __restrict S, const float* __restrict X,
                          size_t ldx, int K, int mr, float* __restrict Y, size_t ldy) {
  switch (mr) {
    case 1: gemm_q8_tile<1>(Q, S, X, ldx, K, Y, ldy); break;
    case 2: gemm_q8_tile<2>(Q, S, X, ldx, K, Y, ldy); break;
    case 3: gemm_q8_tile<3>(Q, S, X, ldx, K, Y, ldy); break;
    default: gemm_q8_tile6_full(Q, S, X, ldx, K, mr, Y, ldy); break;
  }
}

// FP32 copy of one panel (K x 16, the f32_panel.h layout): exact d * q, for tiles that reuse a panel many times.
inline void dequant_q8_panel(const int8_t* __restrict Q, const uint16_t* __restrict S, int K, float* __restrict P) {
  using namespace q8detail;
  for (int kb = 0; kb < K; kb += 32) {
    __m256 d0, d1;
    scales(S + (kb / 32) * kNR, d0, d1);
    for (int k = kb; k < kb + 32; ++k) {
      _mm256_storeu_ps(P + static_cast<size_t>(k) * kNR, w8(Q + static_cast<size_t>(k) * kNR, d0));
      _mm256_storeu_ps(P + static_cast<size_t>(k) * kNR + 8, w8(Q + static_cast<size_t>(k) * kNR + 8, d1));
    }
  }
}
#endif

}  // namespace vck::cpu::turbo

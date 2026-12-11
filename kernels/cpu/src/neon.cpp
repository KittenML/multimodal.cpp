// AArch64 NEON fp32 microkernels (GEMM 6x16, conv1d 4 co x 16 t). Same packed formats and the
// same fused-multiply-add chains as the AVX2 and scalar kernels: vfmaq is a single-rounding FMA,
// so ARM output bits equal x86 output bits for the same inputs.
//   GEMM:   24 accumulators (6 rows x 4 q-regs) + 4 B + 2 A registers = 30 of 32 v-registers.
//   conv1d: 16 accumulators (4 co x 4 q-regs of 4 steps) + 4 inputs + 1 weight quad (lanes = co).
#include "vc/cpu/kernels.h"

#if defined(__aarch64__)
#include <arm_neon.h>

#include <cstdlib>

#include <cstring>

#include "epilogue.h"

namespace vc::cpu::detail {
namespace {

// Scalar epilogue on a 4-lane vector, lanes < valid are stored.
inline void store_epi(float* dst, float32x4_t v, int valid, const Epilogue* ep, int channel_base, bool per_lane_channel,
                      const float* res) {
  float tmp[4];
  vst1q_f32(tmp, v);
  for (int l = 0; l < 4 && l < valid; ++l) {
    float a = tmp[l];
    if (ep) a = apply_epilogue(a, *ep, per_lane_channel ? channel_base + l : channel_base, res ? res + l : nullptr);
    dst[l] = a;
  }
}

inline float32x4_t load_partial(const float* src, int valid) {
  if (valid >= 4) return vld1q_f32(src);
  float tmp[4] = {0, 0, 0, 0};
  for (int l = 0; l < valid; ++l) tmp[l] = src[l];
  return vld1q_f32(tmp);
}

// Algo 2, co-in-lanes conv tile: R output steps x 4*NQ output channels, R*NQ q-register accumulators. Per
// (ci, tap): NQ weight quads + ceil(R/4) input quads (R consecutive steps of one window row), then
// vfmaq_laneq broadcasts each step from its quad lane. Shapes adopted from the phone lanes: 8x12 (indic-phone
// GEMM tile, 24 acc), 7x12 (mithi-phone, Oryon), 10x8 (kokoro-phone, 20 acc). The initial 4co x 16t tile
// kept only 16 accumulators, too few to cover FMA latency on 4 pipes.
// Software prefetch of the window row PF input channels ahead (screen knob MM_CL_PF, 0 = off): the tile walks one
// window row per input channel and spends only K taps (3 for k3) on it, so the next rows' L2 latency is exposed when
// the hardware prefetcher does not follow the row stride.
inline int cl_pf_rows() {
  static const int v = std::getenv("MM_CL_PF") ? std::atoi(std::getenv("MM_CL_PF")) : 0;
  return v;
}
template <int R, int NQ>
void conv_tile_cl_neon_t(const ConvTileCL& t) {
  constexpr int XQ = (R + 3) / 4;
  constexpr int W = 4 * NQ;
  const int K = t.k, d = t.dilation;
  const int pf = cl_pf_rows();
  const int span = R + (K - 1) * d;  // floats of one window row the tile touches
  alignas(16) float tmp[R][W];
  for (int j0 = 0; j0 < t.t_len; j0 += R) {
    const int rv = t.t_len - j0 < R ? t.t_len - j0 : R;
    float32x4_t acc[R][NQ];
    if (t.accumulate) {
      for (int i = 0; i < R; ++i)
        for (int co = 0; co < W; ++co) tmp[i][co] = (i < rv && co < t.co_valid) ? t.y[int64_t(co) * t.ldy + j0 + i] : 0.0f;
      for (int i = 0; i < R; ++i)
        for (int q = 0; q < NQ; ++q) acc[i][q] = vld1q_f32(&tmp[i][4 * q]);
    } else {
      for (int i = 0; i < R; ++i)
        for (int q = 0; q < NQ; ++q) acc[i][q] = vdupq_n_f32(0.0f);
    }
    const float* wp = t.wp;
    const float* xrow = t.xw + j0;
    for (int ci = 0; ci < t.n_ci; ++ci) {
      if (pf > 0 && ci + pf < t.n_ci) {
        const char* pr = reinterpret_cast<const char*>(xrow + int64_t(pf) * t.tw);
        for (int off = 0; off < span * 4; off += 64) __builtin_prefetch(pr + off, 0, 3);
      }
      for (int k = 0; k < K; ++k) {
        const float* xp = xrow + k * d;
        float32x4_t b[NQ], xv[XQ];
        for (int q = 0; q < NQ; ++q) b[q] = vld1q_f32(wp + 4 * q);
        for (int q = 0; q < XQ; ++q) xv[q] = vld1q_f32(xp + 4 * q);
#define MM_CL_ROW(i)                                                                               \
  if constexpr ((i) < R) {                                                                         \
    for (int q = 0; q < NQ; ++q) acc[i][q] = vfmaq_laneq_f32(acc[i][q], b[q], xv[(i) / 4], (i) % 4); \
  }
        MM_CL_ROW(0) MM_CL_ROW(1) MM_CL_ROW(2) MM_CL_ROW(3) MM_CL_ROW(4) MM_CL_ROW(5)
        MM_CL_ROW(6) MM_CL_ROW(7) MM_CL_ROW(8) MM_CL_ROW(9) MM_CL_ROW(10) MM_CL_ROW(11)
#undef MM_CL_ROW
        wp += W;
      }
      xrow += t.tw;
    }
    for (int i = 0; i < R; ++i)
      for (int q = 0; q < NQ; ++q) vst1q_f32(&tmp[i][4 * q], acc[i][q]);
    for (int co = 0; co < t.co_valid; ++co) {
      float* yr = t.y + int64_t(co) * t.ldy + j0;
      if (t.ep) {
        const float* res = t.ep->residual ? t.ep->residual + int64_t(t.co0 + co) * t.ep->ld_residual + t.t0 + j0 : nullptr;
        for (int i = 0; i < rv; ++i) yr[i] = apply_epilogue(tmp[i][co], *t.ep, t.co0 + co, res ? res + i : nullptr);
      } else {
        for (int i = 0; i < rv; ++i) yr[i] = tmp[i][co];
      }
    }
  }
}

}  // namespace

void conv_tile_cl_neon(const ConvTileCL& t) {
  if (t.w == 12 && t.rows == 8) return conv_tile_cl_neon_t<8, 3>(t);
  if (t.w == 12 && t.rows == 7) return conv_tile_cl_neon_t<7, 3>(t);
  if (t.w == 8 && t.rows == 10) return conv_tile_cl_neon_t<10, 2>(t);
  if (t.w == 8 && t.rows == 8) return conv_tile_cl_neon_t<8, 2>(t);
  if (t.w == 8 && t.rows == 12) return conv_tile_cl_neon_t<12, 2>(t);
  return conv_tile_cl_scalar(t);
}

// 8x12 GEMM tile (from kernels/cpu/indic/gemm12.cpp): 24 accumulators,
// 2 A quads + 3 B quads per k step (5 loads / 24 FMA vs 6 / 24 for 6x16). Vector epilogue for full quads
// (ReLU / none), scalar otherwise; same IEEE operations as apply_epilogue.
void gemm_tile_neon_8x12(const float* ap, const float* bp, int kc, float* c, int64_t ldc, int mr, int nr,
                         bool accumulate, const Epilogue* ep, const float* bias, const float* res, int64_t ldr) {
  constexpr int MR = 8, NR = 12;
  float32x4_t acc[MR][3];
  if (accumulate && mr == MR && nr == NR) {
    for (int r = 0; r < MR; ++r)
      for (int v = 0; v < 3; ++v) acc[r][v] = vld1q_f32(c + r * ldc + 4 * v);
  } else if (accumulate) {
    for (int r = 0; r < MR; ++r)
      for (int v = 0; v < 3; ++v) {
        float tq[4] = {0, 0, 0, 0};
        if (r < mr)
          for (int l = 0; l < 4; ++l)
            if (4 * v + l < nr) tq[l] = c[r * ldc + 4 * v + l];
        acc[r][v] = vld1q_f32(tq);
      }
  } else {
    for (int r = 0; r < MR; ++r)
      for (int v = 0; v < 3; ++v) acc[r][v] = vdupq_n_f32(0.0f);
  }
#if defined(__clang__)
#pragma clang loop unroll_count(4)
#else
#pragma GCC unroll 4
#endif
  for (int k = 0; k < kc; ++k) {
    const float32x4_t a0 = vld1q_f32(ap), a1 = vld1q_f32(ap + 4);
    const float32x4_t b0 = vld1q_f32(bp), b1 = vld1q_f32(bp + 4), b2 = vld1q_f32(bp + 8);
#define K12_ROW(r, a, lane)                                \
  acc[r][0] = vfmaq_laneq_f32(acc[r][0], b0, a, lane);     \
  acc[r][1] = vfmaq_laneq_f32(acc[r][1], b1, a, lane);     \
  acc[r][2] = vfmaq_laneq_f32(acc[r][2], b2, a, lane);
    K12_ROW(0, a0, 0) K12_ROW(1, a0, 1) K12_ROW(2, a0, 2) K12_ROW(3, a0, 3)
    K12_ROW(4, a1, 0) K12_ROW(5, a1, 1) K12_ROW(6, a1, 2) K12_ROW(7, a1, 3)
#undef K12_ROW
    ap += MR;
    bp += NR;
  }
  const bool vec_ok = !ep || ep->act != Act::kLeakyRelu;
  const float32x4_t zero = vdupq_n_f32(0.0f);
  Epilogue e2;
  if (ep) { e2 = *ep; e2.bias = bias; }
  for (int r = 0; r < mr; ++r)
    for (int v = 0; v < 3; ++v) {
      const int valid = nr - 4 * v;
      if (valid <= 0) break;
      float* dst = c + r * ldc + 4 * v;
      const float* rr = (ep && res) ? res + r * ldr + 4 * v : nullptr;
      if (valid >= 4 && vec_ok) {
        float32x4_t a = acc[r][v];
        if (ep) {
          if (bias) a = vaddq_f32(a, vld1q_f32(bias + 4 * v));
          if (rr) a = vaddq_f32(a, vld1q_f32(rr));
          if (ep->act == Act::kRelu) a = vbslq_f32(vcgtq_f32(a, zero), a, zero);
        }
        vst1q_f32(dst, a);
      } else {
        float tq[4];
        vst1q_f32(tq, acc[r][v]);
        for (int l = 0; l < 4 && l < valid; ++l)
          dst[l] = ep ? apply_epilogue(tq[l], e2, 4 * v + l, rr ? rr + l : nullptr) : tq[l];
      }
    }
}

void gemm_tile_neon(const float* ap, const float* bp, int kc, float* c, int64_t ldc, int mr, int nr, bool accumulate,
                    const Epilogue* ep, const float* bias, bool row_bias, int64_t res_off) {
  Epilogue e2;
  if (ep) { e2 = *ep; e2.bias = bias; }
  float32x4_t acc[6][4];
  for (int r = 0; r < 6; ++r)
    for (int v = 0; v < 4; ++v)
      acc[r][v] = (accumulate && r < mr) ? load_partial(c + r * ldc + 4 * v, nr - 4 * v) : vdupq_n_f32(0.0f);
  for (int k = 0; k < kc; ++k) {
    const float32x4_t b0 = vld1q_f32(bp), b1 = vld1q_f32(bp + 4), b2 = vld1q_f32(bp + 8), b3 = vld1q_f32(bp + 12);
    const float32x4_t a03 = vld1q_f32(ap);
    const float32x2_t a45 = vld1_f32(ap + 4);
#define MM_ROW_Q(r, lane)                                  \
  acc[r][0] = vfmaq_laneq_f32(acc[r][0], b0, a03, lane);   \
  acc[r][1] = vfmaq_laneq_f32(acc[r][1], b1, a03, lane);   \
  acc[r][2] = vfmaq_laneq_f32(acc[r][2], b2, a03, lane);   \
  acc[r][3] = vfmaq_laneq_f32(acc[r][3], b3, a03, lane);
#define MM_ROW_D(r, lane)                                  \
  acc[r][0] = vfmaq_lane_f32(acc[r][0], b0, a45, lane);    \
  acc[r][1] = vfmaq_lane_f32(acc[r][1], b1, a45, lane);    \
  acc[r][2] = vfmaq_lane_f32(acc[r][2], b2, a45, lane);    \
  acc[r][3] = vfmaq_lane_f32(acc[r][3], b3, a45, lane);
    MM_ROW_Q(0, 0) MM_ROW_Q(1, 1) MM_ROW_Q(2, 2) MM_ROW_Q(3, 3) MM_ROW_D(4, 0) MM_ROW_D(5, 1)
#undef MM_ROW_Q
#undef MM_ROW_D
    ap += 6;
    bp += 16;
  }
  // Vector epilogue for full quads (indic-phone RFC 0002): the same IEEE operations in the same order as
  // apply_epilogue ((acc + bias) + residual, then ReLU as x > 0 ? x : 0), so results are bit-identical to the
  // scalar path; an empty epilogue stores directly. Partial quads and LeakyReLU keep the scalar path.
  const bool vec_ok = !ep || ep->act == Act::kNone || ep->act == Act::kRelu;
  const float32x4_t zero = vdupq_n_f32(0.0f);
  for (int r = 0; r < mr; ++r)
    for (int v = 0; v < 4; ++v) {
      const int valid = nr - 4 * v;
      if (valid <= 0) break;
      const float* res = (ep && ep->residual) ? ep->residual + res_off + r * ep->ld_residual + 4 * v : nullptr;
      if (valid >= 4 && vec_ok) {
        float32x4_t a = acc[r][v];
        if (ep) {
          if (bias) a = vaddq_f32(a, row_bias ? vdupq_n_f32(bias[r]) : vld1q_f32(bias + 4 * v));
          if (res) a = vaddq_f32(a, vld1q_f32(res));
          if (ep->act == Act::kRelu) a = vbslq_f32(vcgtq_f32(a, zero), a, zero);
        }
        vst1q_f32(c + r * ldc + 4 * v, a);
      } else {
        store_epi(c + r * ldc + 4 * v, acc[r][v], valid, ep ? &e2 : nullptr, row_bias ? r : 4 * v, !row_bias, res);
      }
    }
}

void conv_tile_neon(const ConvTile& t) {
  const int K = t.k, d = t.dilation;
  for (int j0 = 0; j0 < t.t_len; j0 += 16) {
    float32x4_t acc[4][4];
    const int valid = t.t_valid - j0;
    for (int r = 0; r < 4; ++r)
      for (int v = 0; v < 4; ++v)
        acc[r][v] = (t.accumulate && r < t.co_valid) ? load_partial(t.y + int64_t(r) * t.ldy + j0 + 4 * v, valid - 4 * v)
                                                     : vdupq_n_f32(0.0f);
    const float* wp = t.wp;
    const float* xrow = t.xw + j0;
    for (int ci = 0; ci < t.n_ci; ++ci) {
      for (int k = 0; k < K; ++k) {
        const float* xp = xrow + k * d;
        const float32x4_t x0 = vld1q_f32(xp), x1 = vld1q_f32(xp + 4), x2 = vld1q_f32(xp + 8), x3 = vld1q_f32(xp + 12);
        const float32x4_t w = vld1q_f32(wp);
#define MM_CO(r)                                          \
  acc[r][0] = vfmaq_laneq_f32(acc[r][0], x0, w, r);       \
  acc[r][1] = vfmaq_laneq_f32(acc[r][1], x1, w, r);       \
  acc[r][2] = vfmaq_laneq_f32(acc[r][2], x2, w, r);       \
  acc[r][3] = vfmaq_laneq_f32(acc[r][3], x3, w, r);
        MM_CO(0) MM_CO(1) MM_CO(2) MM_CO(3)
#undef MM_CO
        wp += 4;
      }
      xrow += t.tw;
    }
    for (int r = 0; r < t.co_valid; ++r)
      for (int v = 0; v < 4; ++v) {
        const int vv = valid - 4 * v;
        if (vv <= 0) break;
        float* dst = t.y + int64_t(r) * t.ldy + j0 + 4 * v;
        const float* res = (t.ep && t.ep->residual)
                               ? t.ep->residual + int64_t(t.co0 + r) * t.ep->ld_residual + t.t0 + j0 + 4 * v
                               : nullptr;
        if (!t.ep && vv >= 4) vst1q_f32(dst, acc[r][v]);
        else store_epi(dst, acc[r][v], vv, t.ep, t.co0 + r, false, res);
      }
  }
}

// LSTM recurrent GEMV for one 16-unit group: 64 gate rows in 16 q-registers, one weight stream.
void lstm_group_neon(const float* w, const float* h, int H, float* out) {
  float32x4_t a[16];
  for (int i = 0; i < 16; ++i) a[i] = vdupq_n_f32(0.0f);
  for (int k = 0; k < H; ++k) {
    const float32x4_t hk = vdupq_n_f32(h[k]);
    const float* wk = w + 64 * k;
    for (int i = 0; i < 16; ++i) a[i] = vfmaq_f32(a[i], vld1q_f32(wk + 4 * i), hk);
  }
  for (int i = 0; i < 16; ++i) vst1q_f32(out + 4 * i, a[i]);
}

}  // namespace vc::cpu::detail

#else
#include <cmath>
#include <cstdlib>

#include "epilogue.h"
namespace vc::cpu::detail {
void conv_tile_cl_neon(const ConvTileCL&) { std::abort(); }
// Portable twin of the NEON 8x12 tile (same chain), so the nr=12 GEMM driver is tested on x86 too.
void gemm_tile_neon_8x12(const float* ap, const float* bp, int kc, float* c, int64_t ldc, int mr, int nr,
                         bool accumulate, const Epilogue* ep, const float* bias, const float* res, int64_t ldr) {
  Epilogue e2;
  if (ep) { e2 = *ep; e2.bias = bias; }
  for (int r = 0; r < mr; ++r)
    for (int j = 0; j < nr; ++j) {
      float acc = accumulate ? c[r * ldc + j] : 0.0f;
      for (int k = 0; k < kc; ++k) acc = std::fma(ap[k * 8 + r], bp[k * 12 + j], acc);
      c[r * ldc + j] = ep ? apply_epilogue(acc, e2, j, res ? res + r * ldr + j : nullptr) : acc;
    }
}
void lstm_group_neon(const float*, const float*, int, float*) { std::abort(); }
void gemm_tile_neon(const float*, const float*, int, float*, int64_t, int, int, bool, const Epilogue*, const float*, bool,
                    int64_t) {
  std::abort();
}
void conv_tile_neon(const ConvTile&) { std::abort(); }
}  // namespace vc::cpu::detail
#endif

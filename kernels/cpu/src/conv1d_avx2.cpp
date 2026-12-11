// AVX2+FMA direct conv1d microkernel: 4 output channels x 24 output steps (3 ymm) = 12 accumulators,
// + 3 input vectors + 1 broadcast weight = 16 ymm registers. Per (ci, tap): 3 unaligned loads of
// the packed input window (time in vector lanes) and 4 weight broadcasts against 12 FMAs.
// Weights are packed [co/4][ci][k][4], so the 4 broadcasts of one (ci, tap) share a 16-byte line.
// Every lane runs acc = fma(w, x, acc) over ci (outer) then tap (inner): the conv1d_ref chain.
#include "vc/cpu/kernels.h"

#if defined(__x86_64__) || defined(_M_X64)
#include <immintrin.h>

#include <algorithm>

#include "epilogue.h"

namespace vc::cpu::detail {
namespace {

inline __m256i lane_mask(int valid) {
  const __m256i idx = _mm256_setr_epi32(0, 1, 2, 3, 4, 5, 6, 7);
  return _mm256_cmpgt_epi32(_mm256_set1_epi32(valid), idx);
}

inline __m256 epi(__m256 v, const Epilogue& ep, int co, const float* res, __m256i mask) {
  if (ep.bias) v = _mm256_add_ps(v, _mm256_set1_ps(ep.bias[co]));
  if (res) v = _mm256_add_ps(v, _mm256_maskload_ps(res, mask));
  switch (ep.act) {
    case Act::kNone: break;
    case Act::kRelu: v = _mm256_max_ps(v, _mm256_setzero_ps()); break;
    case Act::kLeakyRelu: {
      const __m256 neg = _mm256_mul_ps(v, _mm256_set1_ps(ep.slope));
      v = _mm256_blendv_ps(neg, v, _mm256_cmp_ps(v, _mm256_setzero_ps(), _CMP_GT_OQ));
      break;
    }
  }
  return v;
}

// KT = compile-time tap count (0 = runtime t.k).
template <int KT>
void conv_tile_avx2_k(const ConvTile& t) {
  const int K = KT > 0 ? KT : t.k;
  const int d = t.dilation;
  for (int j0 = 0; j0 < t.t_len; j0 += 24) {
    __m256 a00, a01, a02, a10, a11, a12, a20, a21, a22, a30, a31, a32;
    a00 = a01 = a02 = a10 = a11 = a12 = a20 = a21 = a22 = a30 = a31 = a32 = _mm256_setzero_ps();
    const int valid = t.t_valid - j0;  // may exceed 24
    const __m256i m0 = lane_mask(valid), m1 = lane_mask(valid - 8), m2 = lane_mask(valid - 16);
    if (t.accumulate) {
#define MM_LD(r, v0, v1, v2)                                        \
  if (t.co_valid > r) {                                             \
    const float* yr = t.y + int64_t(r) * t.ldy + j0;                \
    v0 = _mm256_maskload_ps(yr, m0);                                \
    v1 = _mm256_maskload_ps(yr + 8, m1);                            \
    v2 = _mm256_maskload_ps(yr + 16, m2);                           \
  }
      MM_LD(0, a00, a01, a02) MM_LD(1, a10, a11, a12) MM_LD(2, a20, a21, a22) MM_LD(3, a30, a31, a32)
#undef MM_LD
    }
    const float* wp = t.wp;
    const float* xrow = t.xw + j0;
    for (int ci = 0; ci < t.n_ci; ++ci) {
#pragma GCC unroll 11
      for (int k = 0; k < K; ++k) {
        const float* xp = xrow + k * d;
        const __m256 x0 = _mm256_loadu_ps(xp), x1 = _mm256_loadu_ps(xp + 8), x2 = _mm256_loadu_ps(xp + 16);
        __m256 w;
        w = _mm256_broadcast_ss(wp + 0);
        a00 = _mm256_fmadd_ps(w, x0, a00); a01 = _mm256_fmadd_ps(w, x1, a01); a02 = _mm256_fmadd_ps(w, x2, a02);
        w = _mm256_broadcast_ss(wp + 1);
        a10 = _mm256_fmadd_ps(w, x0, a10); a11 = _mm256_fmadd_ps(w, x1, a11); a12 = _mm256_fmadd_ps(w, x2, a12);
        w = _mm256_broadcast_ss(wp + 2);
        a20 = _mm256_fmadd_ps(w, x0, a20); a21 = _mm256_fmadd_ps(w, x1, a21); a22 = _mm256_fmadd_ps(w, x2, a22);
        w = _mm256_broadcast_ss(wp + 3);
        a30 = _mm256_fmadd_ps(w, x0, a30); a31 = _mm256_fmadd_ps(w, x1, a31); a32 = _mm256_fmadd_ps(w, x2, a32);
        wp += 4;
      }
      xrow += t.tw;
    }
    auto store = [&](int r, __m256 v0, __m256 v1, __m256 v2) {
      if (r >= t.co_valid) return;
      float* yr = t.y + int64_t(r) * t.ldy + j0;
      if (t.ep) {
        const float* res =
            t.ep->residual ? t.ep->residual + int64_t(t.co0 + r) * t.ep->ld_residual + t.t0 + j0 : nullptr;
        v0 = epi(v0, *t.ep, t.co0 + r, res, m0);
        v1 = epi(v1, *t.ep, t.co0 + r, res ? res + 8 : nullptr, m1);
        v2 = epi(v2, *t.ep, t.co0 + r, res ? res + 16 : nullptr, m2);
      }
      if (valid >= 24) {
        _mm256_storeu_ps(yr, v0);
        _mm256_storeu_ps(yr + 8, v1);
        _mm256_storeu_ps(yr + 16, v2);
      } else {
        _mm256_maskstore_ps(yr, m0, v0);
        _mm256_maskstore_ps(yr + 8, m1, v1);
        _mm256_maskstore_ps(yr + 16, m2, v2);
      }
    };
    store(0, a00, a01, a02); store(1, a10, a11, a12); store(2, a20, a21, a22); store(3, a30, a31, a32);
  }
}


// Algo 2, co-in-lanes: 6 output steps x 16 output channels = 12 ymm accumulators + 2 weight vectors + 1
// broadcast input (15 of 16 ymm). Per (ci, tap): 2 aligned weight loads + 6 scalar input broadcasts against
// 12 FMAs, and no cache-line-split loads (the time-in-lanes kernel issues 3 unaligned 32-byte input loads per
// step, about half of them line splits). This is the Kokoro CPU backend’s 6x16 tile (tts08 kfused_6x16_rows),
// re-expressed on this library's packed window and fp32 chain (ci outer, tap inner).
// Stores are transposed (time rows -> [co][t] rows) through a 6x16 scratch tile.
template <int KT>
void conv_tile_cl_avx2_k(const ConvTileCL& t) {
  const int K = KT > 0 ? KT : t.k;
  const int d = t.dilation;
  alignas(32) float tmp[6][16];
  for (int j0 = 0; j0 < t.t_len; j0 += 6) {
    const int rv = std::min(6, t.t_len - j0);
    __m256 c00, c01, c10, c11, c20, c21, c30, c31, c40, c41, c50, c51;
    if (t.accumulate) {
      for (int i = 0; i < 6; ++i)
        for (int co = 0; co < 16; ++co) tmp[i][co] = (i < rv && co < t.co_valid) ? t.y[int64_t(co) * t.ldy + j0 + i] : 0.0f;
      c00 = _mm256_load_ps(tmp[0]); c01 = _mm256_load_ps(tmp[0] + 8);
      c10 = _mm256_load_ps(tmp[1]); c11 = _mm256_load_ps(tmp[1] + 8);
      c20 = _mm256_load_ps(tmp[2]); c21 = _mm256_load_ps(tmp[2] + 8);
      c30 = _mm256_load_ps(tmp[3]); c31 = _mm256_load_ps(tmp[3] + 8);
      c40 = _mm256_load_ps(tmp[4]); c41 = _mm256_load_ps(tmp[4] + 8);
      c50 = _mm256_load_ps(tmp[5]); c51 = _mm256_load_ps(tmp[5] + 8);
    } else {
      c00 = c01 = c10 = c11 = c20 = c21 = c30 = c31 = c40 = c41 = c50 = c51 = _mm256_setzero_ps();
    }
    const float* wp = t.wp;
    const float* xrow = t.xw + j0;
    for (int ci = 0; ci < t.n_ci; ++ci) {
#pragma GCC unroll 11
      for (int k = 0; k < K; ++k) {
        const float* xp = xrow + k * d;
        const __m256 b0 = _mm256_load_ps(wp), b1 = _mm256_load_ps(wp + 8);
        __m256 a;
        a = _mm256_broadcast_ss(xp + 0); c00 = _mm256_fmadd_ps(a, b0, c00); c01 = _mm256_fmadd_ps(a, b1, c01);
        a = _mm256_broadcast_ss(xp + 1); c10 = _mm256_fmadd_ps(a, b0, c10); c11 = _mm256_fmadd_ps(a, b1, c11);
        a = _mm256_broadcast_ss(xp + 2); c20 = _mm256_fmadd_ps(a, b0, c20); c21 = _mm256_fmadd_ps(a, b1, c21);
        a = _mm256_broadcast_ss(xp + 3); c30 = _mm256_fmadd_ps(a, b0, c30); c31 = _mm256_fmadd_ps(a, b1, c31);
        a = _mm256_broadcast_ss(xp + 4); c40 = _mm256_fmadd_ps(a, b0, c40); c41 = _mm256_fmadd_ps(a, b1, c41);
        a = _mm256_broadcast_ss(xp + 5); c50 = _mm256_fmadd_ps(a, b0, c50); c51 = _mm256_fmadd_ps(a, b1, c51);
        wp += 16;
      }
      xrow += t.tw;
    }
    _mm256_store_ps(tmp[0], c00); _mm256_store_ps(tmp[0] + 8, c01);
    _mm256_store_ps(tmp[1], c10); _mm256_store_ps(tmp[1] + 8, c11);
    _mm256_store_ps(tmp[2], c20); _mm256_store_ps(tmp[2] + 8, c21);
    _mm256_store_ps(tmp[3], c30); _mm256_store_ps(tmp[3] + 8, c31);
    _mm256_store_ps(tmp[4], c40); _mm256_store_ps(tmp[4] + 8, c41);
    _mm256_store_ps(tmp[5], c50); _mm256_store_ps(tmp[5] + 8, c51);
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

void conv_tile_cl_avx2(const ConvTileCL& t) {
  switch (t.k) {
    case 1: return conv_tile_cl_avx2_k<1>(t);
    case 3: return conv_tile_cl_avx2_k<3>(t);
    case 5: return conv_tile_cl_avx2_k<5>(t);
    case 7: return conv_tile_cl_avx2_k<7>(t);
    case 11: return conv_tile_cl_avx2_k<11>(t);
    default: return conv_tile_cl_avx2_k<0>(t);
  }
}

void conv_tile_avx2(const ConvTile& t) {
  switch (t.k) {
    case 1: return conv_tile_avx2_k<1>(t);
    case 3: return conv_tile_avx2_k<3>(t);
    case 5: return conv_tile_avx2_k<5>(t);
    case 7: return conv_tile_avx2_k<7>(t);
    case 11: return conv_tile_avx2_k<11>(t);
    default: return conv_tile_avx2_k<0>(t);
  }
}

}  // namespace vc::cpu::detail

#else
#include <cstdlib>
namespace vc::cpu::detail {
void conv_tile_avx2(const ConvTile&) { std::abort(); }
void conv_tile_cl_avx2(const ConvTileCL&) { std::abort(); }
}  // namespace vc::cpu::detail
#endif

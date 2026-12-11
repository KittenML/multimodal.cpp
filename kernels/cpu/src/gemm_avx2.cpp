// AVX2+FMA 6x16 fp32 GEMM microkernel (Zen 2 / Haswell). Compiled with -mavx2 -mfma only in this TU.
//
// Registers: 12 accumulators (6 rows x 2 ymm of 8 columns) + 2 B vectors + 1 broadcast A = 15 of 16.
// Per k step: 2 B loads + 6 A broadcasts (load-op) against 12 FMAs. Zen 2 issues 2 FMAs/cycle,
// so the step needs >= 6 cycles of FMA and 8 load uops (2/cycle = 4 cycles): FMA-bound, as wanted.
// Each lane computes acc = fma(a, b, acc) in k order: the same chain as gemm_ref.
#include "vc/cpu/kernels.h"

#if defined(__x86_64__) || defined(_M_X64)
#include <immintrin.h>

#include <cstdlib>

#include "epilogue.h"

namespace vc::cpu::detail {

namespace {
inline __m256i lane_mask(int valid) {  // lanes j < valid
  const __m256i idx = _mm256_setr_epi32(0, 1, 2, 3, 4, 5, 6, 7);
  return _mm256_cmpgt_epi32(_mm256_set1_epi32(valid), idx);
}

// bias_ptr: column bias (vector load) or, with row_bias, a pointer to this row's scalar bias.
inline __m256 epi(__m256 v, const Epilogue& ep, const float* bias_ptr, bool row_bias, const float* res_ptr, __m256i mask) {
  if (bias_ptr) v = _mm256_add_ps(v, row_bias ? _mm256_set1_ps(*bias_ptr) : _mm256_maskload_ps(bias_ptr, mask));
  if (res_ptr) v = _mm256_add_ps(v, _mm256_maskload_ps(res_ptr, mask));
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
}  // namespace

namespace {
// PACKED: a = [kc][6] micro-panel. Otherwise a = row 0 of A with row stride lda, read by broadcast straight from
// the activation rows (no A packing).
// MR = rows computed (1..6), a compile-time constant: a tail tile of M % 6 rows issues only MR x 2 FMAs per k step
// instead of a full 6-row tile with aliased rows (initial wasted up to one full tile per B panel; M = 115 has a
// 1-row tail: 20 tiles of work for 19.17 tiles of output = 4%, the size of the 1-thread gap to MLAS on PL-BERT).
template <bool PACKED, int MR, int PF>
inline void gemm_tile_avx2_impl(const float* ap, int64_t lda, const float* bp, int kc, float* c, int64_t ldc, int nr,
                                bool accumulate, const Epilogue* ep, const float* bias, bool row_bias, int64_t res_off) {
  const __m256i m0 = lane_mask(nr), m1 = lane_mask(nr - 8);
  __m256 c00, c01, c10, c11, c20, c21, c30, c31, c40, c41, c50, c51;
  c00 = c01 = c10 = c11 = c20 = c21 = c30 = c31 = c40 = c41 = c50 = c51 = _mm256_setzero_ps();
  if (accumulate) {
#define MM_LD(r, a0, a1)                                     \
  if constexpr (MR > r) {                                    \
    a0 = _mm256_maskload_ps(c + (r) * ldc, m0);              \
    a1 = _mm256_maskload_ps(c + (r) * ldc + 8, m1);          \
  }
    MM_LD(0, c00, c01) MM_LD(1, c10, c11) MM_LD(2, c20, c21) MM_LD(3, c30, c31) MM_LD(4, c40, c41) MM_LD(5, c50, c51)
#undef MM_LD
  }
#define MM_ROW(r, src, a0, a1)                                                                 \
  if constexpr (MR > r) {                                                                      \
    const __m256 a = _mm256_broadcast_ss(src);                                                 \
    a0 = _mm256_fmadd_ps(a, b0, a0);                                                           \
    a1 = _mm256_fmadd_ps(a, b1, a1);                                                           \
  }
  if constexpr (PACKED) {
#pragma GCC unroll 4
    for (int k = 0; k < kc; ++k) {
      if constexpr (PF > 0) _mm_prefetch(reinterpret_cast<const char*>(bp + 16 * PF), _MM_HINT_T0);
      const __m256 b0 = _mm256_load_ps(bp), b1 = _mm256_load_ps(bp + 8);
      MM_ROW(0, ap + 0, c00, c01) MM_ROW(1, ap + 1, c10, c11) MM_ROW(2, ap + 2, c20, c21)
      MM_ROW(3, ap + 3, c30, c31) MM_ROW(4, ap + 4, c40, c41) MM_ROW(5, ap + 5, c50, c51)
      ap += 6;
      bp += 16;
    }
  } else {
    const float* a0 = ap;
    const float* a1 = ap + (MR > 1 ? lda : 0);
    const float* a2 = ap + (MR > 2 ? 2 * lda : 0);
    const float* a3 = ap + (MR > 3 ? 3 * lda : 0);
    const float* a4 = ap + (MR > 4 ? 4 * lda : 0);
    const float* a5 = ap + (MR > 5 ? 5 * lda : 0);
#pragma GCC unroll 4
    for (int k = 0; k < kc; ++k) {
      if constexpr (PF > 0) _mm_prefetch(reinterpret_cast<const char*>(bp + 16 * PF), _MM_HINT_T0);
      const __m256 b0 = _mm256_load_ps(bp), b1 = _mm256_load_ps(bp + 8);
      MM_ROW(0, a0 + k, c00, c01) MM_ROW(1, a1 + k, c10, c11) MM_ROW(2, a2 + k, c20, c21)
      MM_ROW(3, a3 + k, c30, c31) MM_ROW(4, a4 + k, c40, c41) MM_ROW(5, a5 + k, c50, c51)
      bp += 16;
    }
  }
#undef MM_ROW
  auto store = [&](int r, __m256 v0, __m256 v1) {
    float* cr = c + r * ldc;
    if (ep) {
      const float* res = ep->residual ? ep->residual + res_off + r * ep->ld_residual : nullptr;
      const float* b0 = bias ? (row_bias ? bias + r : bias) : nullptr;
      const float* b1 = bias ? (row_bias ? bias + r : bias + 8) : nullptr;
      v0 = epi(v0, *ep, b0, row_bias, res, m0);
      v1 = epi(v1, *ep, b1, row_bias, res ? res + 8 : nullptr, m1);
    }
    if (nr == 16) {
      _mm256_storeu_ps(cr, v0);
      _mm256_storeu_ps(cr + 8, v1);
    } else {
      _mm256_maskstore_ps(cr, m0, v0);
      _mm256_maskstore_ps(cr + 8, m1, v1);
    }
  };
  store(0, c00, c01);
  if constexpr (MR > 1) store(1, c10, c11);
  if constexpr (MR > 2) store(2, c20, c21);
  if constexpr (MR > 3) store(3, c30, c31);
  if constexpr (MR > 4) store(4, c40, c41);
  if constexpr (MR > 5) store(5, c50, c51);
}

template <bool PACKED, int PF>
inline void gemm_tile_avx2_mr(const float* ap, int64_t lda, const float* bp, int kc, float* c, int64_t ldc, int mr, int nr,
                              bool accumulate, const Epilogue* ep, const float* bias, bool row_bias, int64_t res_off) {
  switch (mr) {
    case 1: return gemm_tile_avx2_impl<PACKED, 1, PF>(ap, lda, bp, kc, c, ldc, nr, accumulate, ep, bias, row_bias, res_off);
    case 2: return gemm_tile_avx2_impl<PACKED, 2, PF>(ap, lda, bp, kc, c, ldc, nr, accumulate, ep, bias, row_bias, res_off);
    case 3: return gemm_tile_avx2_impl<PACKED, 3, PF>(ap, lda, bp, kc, c, ldc, nr, accumulate, ep, bias, row_bias, res_off);
    case 4: return gemm_tile_avx2_impl<PACKED, 4, PF>(ap, lda, bp, kc, c, ldc, nr, accumulate, ep, bias, row_bias, res_off);
    case 5: return gemm_tile_avx2_impl<PACKED, 5, PF>(ap, lda, bp, kc, c, ldc, nr, accumulate, ep, bias, row_bias, res_off);
    default: return gemm_tile_avx2_impl<PACKED, 6, PF>(ap, lda, bp, kc, c, ldc, nr, accumulate, ep, bias, row_bias, res_off);
  }
}
// Software prefetch distance for the B panel stream, in k steps (one 64-byte line per step). Screen knob
// MM_GEMM_PF (0 = none); the default is set from the Zen 2 screens.
inline int pf_distance() {
  static const int pf = std::getenv("MM_GEMM_PF") ? std::atoi(std::getenv("MM_GEMM_PF")) : 0;
  return pf;
}
template <bool PACKED>
inline void gemm_tile_avx2_pf(const float* ap, int64_t lda, const float* bp, int kc, float* c, int64_t ldc, int mr, int nr,
                              bool accumulate, const Epilogue* ep, const float* bias, bool row_bias, int64_t res_off) {
  switch (pf_distance()) {
    case 4: return gemm_tile_avx2_mr<PACKED, 4>(ap, lda, bp, kc, c, ldc, mr, nr, accumulate, ep, bias, row_bias, res_off);
    case 8: return gemm_tile_avx2_mr<PACKED, 8>(ap, lda, bp, kc, c, ldc, mr, nr, accumulate, ep, bias, row_bias, res_off);
    case 16: return gemm_tile_avx2_mr<PACKED, 16>(ap, lda, bp, kc, c, ldc, mr, nr, accumulate, ep, bias, row_bias, res_off);
    default: return gemm_tile_avx2_mr<PACKED, 0>(ap, lda, bp, kc, c, ldc, mr, nr, accumulate, ep, bias, row_bias, res_off);
  }
}
}  // namespace

void gemm_tile_avx2(const float* ap, const float* bp, int kc, float* c, int64_t ldc, int mr, int nr, bool accumulate,
                    const Epilogue* ep, const float* bias, bool row_bias, int64_t res_off) {
  gemm_tile_avx2_pf<true>(ap, 0, bp, kc, c, ldc, mr, nr, accumulate, ep, bias, row_bias, res_off);
}
void gemm_tile_avx2_rows(const float* a, int64_t lda, const float* bp, int kc, float* c, int64_t ldc, int mr, int nr,
                         bool accumulate, const Epilogue* ep, const float* bias, bool row_bias, int64_t res_off) {
  gemm_tile_avx2_pf<false>(a, lda, bp, kc, c, ldc, mr, nr, accumulate, ep, bias, row_bias, res_off);
}

}  // namespace vc::cpu::detail

#else
#include <cstdlib>
namespace vc::cpu::detail {
void gemm_tile_avx2(const float*, const float*, int, float*, int64_t, int, int, bool, const Epilogue*, const float*, bool,
                    int64_t) {
  std::abort();
}
void gemm_tile_avx2_rows(const float*, int64_t, const float*, int, float*, int64_t, int, int, bool, const Epilogue*,
                         const float*, bool, int64_t) {
  std::abort();
}
}  // namespace vc::cpu::detail
#endif

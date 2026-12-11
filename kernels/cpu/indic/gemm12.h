// ARM fp32 GEMM for the IndicConformer phone encoder: 8x12 NEON tile.
//
// Same numerics contract as the core library (multimodal/kernels/cpu/include/vc/cpu/kernels.h): every output is ONE
// fp32 FMA chain over k = 0..K-1 started from +0.0f, then (+ bias), then (+ residual), then the activation. KC
// blocking stores exact fp32 partials, so the result is bit-identical to vc::cpu::gemm_ref and to the core 6x16 path,
// independent of tiling, thread count and ISA (the non-ARM tile is a scalar std::fma loop with the same chain).
//
// Differences from the core driver, chosen for Oryon (Snapdragon 8 Elite) and the Indic shapes (M ~ 50-300 rows):
//   * 8x12 tile: 24 accumulators, 2 A + 3 B quad loads per k step (5 loads / 24 FMA vs 6 / 24 for 6x16);
//   * A is packed ONCE per call (parallel), all tasks share it; tasks = N chunks x M blocks, claimed dynamically,
//     sized for >= 3 tasks per thread so fast (prime) and slower cores finish together;
//   * vector epilogue for full quads.
#pragma once
#include <cstdint>
#include <memory>

#include "vc/cpu/kernels.h"

namespace indic_phone::k12 {

struct PackedB {
  int K = 0, N = 0, n_pad = 0;  // n_pad = N rounded up to 12
  vc::cpu::FloatBuf data;       // [n_pad/12][K][12]
  const float* view = nullptr;  // non-owning: a panel-aligned column window of another PackedB (see window())
  const float* ptr() const { return view ? view : data.get(); }
};
// Columns [col0, col0 + n) of B as a view; col0 must be a multiple of 12.
inline PackedB window(const PackedB& B, int col0, int n) {
  PackedB v;
  v.K = B.K; v.N = n; v.n_pad = (n + 11) / 12 * 12;
  v.view = B.ptr() + size_t(col0 / 12) * B.K * 12;
  return v;
}
// B given as [K][N] (ld = ldb) or, with b_is_nk, as [N][K].
PackedB pack_b(const float* B, int K, int N, int64_t ldb, bool b_is_nk, float scale = 1.0f);

struct Tuning { int kc = 0, nc = 0, mc = 0; };  // 0 = automatic
void gemm(const float* A, int64_t lda, const PackedB& B, float* C, int64_t ldc, int M, const vc::cpu::Epilogue& ep,
          vc::platform::ThreadPool* pool, Tuning t = {});

}  // namespace indic_phone::k12

// Batch-invariant decode GEMMs (experimental, VCW_DEC_GEMM=1): D[M,N] = X[M,K] W[N,K]^T (+ bias), fp16 inputs,
// fp32 accumulation, fp16 output (T0), CUTLASS 3.5.1 2.x device API (sm_80+).
//
// Several tilings, ONE per-element arithmetic: every output element is the chain acc += mma.m16n8k16(k16 chunk) over
// K in increasing order into one fp32 accumulator (warp K = threadblock K, so no sliced-K; no split-K), then
// fp32 (acc + bias) rounded once to fp16. The tiling only decides which CTA computes an element, so a row's bits do
// not depend on how many rows share the GEMM (batch invariance) while small row counts (c1/c4 decode steps: 5-30
// rows) get many CTAs over N to stream the weights at DRAM bandwidth, and large ones get the big tensor-core tiles.
#include <cuda_runtime.h>

#include <cutlass/cutlass.h>
#include <cutlass/epilogue/thread/linear_combination.h>
#include <cutlass/gemm/device/gemm.h>

namespace {

using E = cutlass::half_t;
using Epi = cutlass::epilogue::thread::LinearCombination<E, 8, float, float>;

template <int TBM, int TBN, int TBK, int WM, int WN, int Stages>
using GemmT = cutlass::gemm::device::Gemm<E, cutlass::layout::RowMajor, E, cutlass::layout::ColumnMajor, E,
                                          cutlass::layout::RowMajor, float, cutlass::arch::OpClassTensorOp,
                                          cutlass::arch::Sm80, cutlass::gemm::GemmShape<TBM, TBN, TBK>,
                                          cutlass::gemm::GemmShape<WM, WN, TBK>, cutlass::gemm::GemmShape<16, 8, 16>,
                                          Epi, cutlass::gemm::threadblock::GemmIdentityThreadblockSwizzle<1>, Stages>;

using SmallA = GemmT<16, 32, 64, 16, 32, 4>;    // 1 warp; N <= 1280: 40 CTAs for N = 1280
using SmallB = GemmT<16, 64, 64, 16, 32, 4>;    // 2 warps
using Mid = GemmT<64, 64, 64, 32, 32, 4>;       // 4 warps
using Large = GemmT<128, 128, 32, 64, 64, 4>;   // 4 warps

template <class G>
int run(const void* X, const void* W, const void* bias, void* D, int M, int N, int K, int ldd, cudaStream_t st) {
  const E* b = reinterpret_cast<const E*>(bias);
  E* d = reinterpret_cast<E*>(D);
  // bias: C with row stride 0 and beta 1; no bias: beta 0 (source not read)
  typename G::Arguments args({M, N, K}, {reinterpret_cast<const E*>(X), K}, {reinterpret_cast<const E*>(W), K},
                             {b ? b : d, b ? 0 : ldd}, {d, ldd}, {1.0f, b ? 1.0f : 0.0f}, 1);
  G op;
  if (op.can_implement(args) != cutlass::Status::kSuccess) return -1;
  if (op.initialize(args, nullptr, st) != cutlass::Status::kSuccess) return -2;
  return op(st) == cutlass::Status::kSuccess ? 0 : -3;
}

}  // namespace

// cfg -1: pick by M and N; 0..3: force SmallA, SmallB, Mid, Large (invariance tests and screens). Returns 0 or < 0.
int vcw_dec_gemm(const void* X, const void* W, const void* bias, void* D, int M, int N, int K, int ldd, int cfg,
                 cudaStream_t st) {
  // S0 (RTX 3060, dec_gemm_test): 1-2 slots (5-10 rows) -> SmallA; 3-6 slots (<= 32 rows) -> SmallB, or SmallA for
  // N = 1280; more rows -> Mid (64x64 tiles beat 128x128 up to 320 rows for these shapes).
  if (cfg < 0) cfg = M <= 10 ? 0 : (M <= 32 ? (N <= 1280 ? 0 : 1) : 2);
  switch (cfg) {
    case 0: return run<SmallA>(X, W, bias, D, M, N, K, ldd, st);
    case 1: return run<SmallB>(X, W, bias, D, M, N, K, ldd, st);
    case 2: return run<Mid>(X, W, bias, D, M, N, K, ldd, st);
    case 3: return run<Large>(X, W, bias, D, M, N, K, ldd, st);
    default: return -1;
  }
}

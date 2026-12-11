// Encoder fc1 GEMM with the exact-erf GELU fused into the epilogue (CUTLASS 3.5.1, 2.x device API, sm_80+).
//
// Same arithmetic as the unfused path, element by element: fp16 x fp16 products accumulated in fp32 over K in
// increasing k16 chunks (mma.m16n8k16, no split-K, no sliced-K), + bias in fp32, rounded to fp16 (the reference's
// Linear output), then GELU(x) = x * 0.5 * (1 + erf(x / sqrt(2))) in fp32 on that fp16 value, rounded to fp16. It
// only removes the separate GELU pass over the [M x 5120] activation (one fp16 read + write per element). Built
// with IEEE flags (no fast math). Opt-in until the S0 screen and the golden check promote it (VCW_FUSED_GELU=1).
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <cutlass/cutlass.h>
#include <cutlass/gemm/device/gemm.h>
#include <cutlass/numeric_conversion.h>

namespace {

template <typename ElementOutput_, int Count>
class BiasGeluRounded {
 public:
  using ElementOutput = ElementOutput_;
  using ElementAccumulator = float;
  using ElementCompute = float;
  static int const kCount = Count;
  using FragmentOutput = cutlass::Array<ElementOutput, kCount>;
  using FragmentAccumulator = cutlass::Array<ElementAccumulator, kCount>;
  using FragmentSource = cutlass::Array<ElementOutput, kCount>;
  using FragmentCompute = cutlass::Array<ElementCompute, kCount>;
  static cutlass::FloatRoundStyle const kRound = cutlass::FloatRoundStyle::round_to_nearest;
  static bool const kIsHeavy = true;
  struct Params {
    CUTLASS_HOST_DEVICE Params() {}
  };
  CUTLASS_HOST_DEVICE explicit BiasGeluRounded(Params const&) {}
  CUTLASS_HOST_DEVICE bool is_source_needed() const { return true; }
  CUTLASS_HOST_DEVICE void set_k_partition(int, int) {}
  CUTLASS_HOST_DEVICE static float gelu_erf(float x) { return x * 0.5f * (1.0f + erff(x * 0.70710678118654752440f)); }
  CUTLASS_HOST_DEVICE FragmentOutput operator()(FragmentAccumulator const& acc, FragmentSource const& bias) const {
    FragmentOutput out;
    CUTLASS_PRAGMA_UNROLL
    for (int i = 0; i < kCount; ++i) {
      const float v = acc[i] + float(bias[i]);              // half -> float is exact
      const float x = float(cutlass::half_t(v));             // round to nearest fp16 (the Linear output)
      out[i] = cutlass::half_t(gelu_erf(x));                 // round to nearest fp16
    }
    return out;
  }
  CUTLASS_HOST_DEVICE FragmentOutput operator()(FragmentAccumulator const& acc) const {
    FragmentSource zero;
    zero.clear();
    return (*this)(acc, zero);
  }
};

using Epi = BiasGeluRounded<cutlass::half_t, 8>;

template <int TBM, int TBN, int WM, int WN, int Stages>
using GemmT = cutlass::gemm::device::Gemm<
    cutlass::half_t, cutlass::layout::RowMajor,      // A = X [M, K]
    cutlass::half_t, cutlass::layout::ColumnMajor,   // B = W^T: W is [N, K] row-major
    cutlass::half_t, cutlass::layout::RowMajor,      // C (bias, row stride 0) and D [M, N]
    float, cutlass::arch::OpClassTensorOp, cutlass::arch::Sm80,
    cutlass::gemm::GemmShape<TBM, TBN, 32>, cutlass::gemm::GemmShape<WM, WN, 32>, cutlass::gemm::GemmShape<16, 8, 16>,
    Epi, cutlass::gemm::threadblock::GemmIdentityThreadblockSwizzle<8>, Stages>;

template <class G>
int run_gemm(const void* X, const void* W, const void* bias, void* D, int M, int N, int K, cudaStream_t st) {
  using E = cutlass::half_t;
  typename G::Arguments args({M, N, K}, {reinterpret_cast<E const*>(X), K}, {reinterpret_cast<E const*>(W), K},
                             {reinterpret_cast<E const*>(bias), 0}, {reinterpret_cast<E*>(D), N}, typename Epi::Params(), 1);
  G op;
  if (op.can_implement(args) != cutlass::Status::kSuccess) return -1;
  if (op.initialize(args, nullptr, st) != cutlass::Status::kSuccess) return -2;
  return op(st) == cutlass::Status::kSuccess ? 0 : -3;
}

}  // namespace

// cfg: 0 = 128x256 (3 stages), 1 = 256x128 (3 stages), 2 = 128x128 (4 stages). Returns 0 or < 0.
int vcw_gemm_bias_gelu(const void* X, const void* W, const void* bias, void* D, int M, int N, int K, int cfg,
                       cudaStream_t st) {
  switch (cfg) {
    case 0: return run_gemm<GemmT<128, 256, 64, 64, 3>>(X, W, bias, D, M, N, K, st);
    case 1: return run_gemm<GemmT<256, 128, 64, 64, 3>>(X, W, bias, D, M, N, K, st);
    case 2: return run_gemm<GemmT<128, 128, 64, 64, 4>>(X, W, bias, D, M, N, K, st);
    default: return -1;
  }
}

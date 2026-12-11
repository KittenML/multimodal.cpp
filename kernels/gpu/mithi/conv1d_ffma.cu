// FP32 FFMA implicit-GEMM Conv1d (stride 1, "same" zero padding, any dilation) for the Kokoro/Mithi generator.
//
// out[co, t] = bias[co] + sum_{ci, kk} w[co, ci, kk] * x[ci, t + kk*d - p]
//
// GEMM view: M = Cout, N = L (time), K = Cin * KS. No im2col buffer: a block stages the input window it needs,
// x[ci0:ci0+BK, t0-p : t0+BN+(KS-1)*d-p], in shared memory ONCE and reuses it for all KS taps, so each loaded
// x value feeds KS*BM FMAs (cuDNN's implicit-GEMM fp32 kernels reach ~35% of the 3060's FFMA peak on these shapes).
// Tile: BM=128 output channels x BN=128 time steps per block, 256 threads, 8x8 outputs per thread.
// Numerics: fp32 FMA accumulation in (ci, kk) order. Not bit-identical to cuDNN (different summation order); TF32 is
// never used. X tier ("same precision"), rounding-level differences only.
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>

#define BM 128
#define BN 128
#define BK 4
#define TM 8
#define TN 8

template <int KS>
__global__ void __launch_bounds__(256, 2)
conv1d_ffma_kernel(const float* __restrict__ x, const float* __restrict__ wt, const float* __restrict__ bias,
                   float* __restrict__ out, int Cin, int Cout, int L, int d, int p) {
  // wt layout: [Cin][KS][Cout] (pre-transposed once on the host side)
  extern __shared__ float smem[];
  const int XW = BN + (KS - 1) * d;              // staged input window width
  float* ws = smem;                              // [BK][KS][BM]
  float* xs = smem + BK * KS * BM;               // [BK][XW]
  const int tid = threadIdx.x;
  const int tx = tid % 16, ty = tid / 16;        // 16 x 16 threads -> 128 x 128 tile
  const int co0 = blockIdx.y * BM, t0 = blockIdx.x * BN;
  float acc[TM][TN];
#pragma unroll
  for (int i = 0; i < TM; i++)
#pragma unroll
    for (int j = 0; j < TN; j++) acc[i][j] = 0.f;

  for (int ci0 = 0; ci0 < Cin; ci0 += BK) {
    // stage weights: BK*KS*BM floats, contiguous runs of BM along Cout
    for (int i = tid; i < BK * KS * BM; i += 256) {
      int m = i % BM, r = i / BM;                // r = cil*KS + kk
      int cil = r / KS, kk = r % KS;
      int co = co0 + m, ci = ci0 + cil;
      ws[i] = (co < Cout && ci < Cin) ? wt[((size_t)ci * KS + kk) * Cout + co] : 0.f;
    }
    // stage input window with zero padding
    for (int i = tid; i < BK * XW; i += 256) {
      int cil = i / XW, u = i % XW;
      int ci = ci0 + cil, t = t0 - p + u;
      xs[i] = (ci < Cin && t >= 0 && t < L) ? x[(size_t)ci * L + t] : 0.f;
    }
    __syncthreads();
#pragma unroll
    for (int cil = 0; cil < BK; cil++) {
#pragma unroll
      for (int kk = 0; kk < KS; kk++) {
        float a[TM], b[TN];
        const float* wrow = ws + (cil * KS + kk) * BM + ty * TM;
#pragma unroll
        for (int i = 0; i < TM; i++) a[i] = wrow[i];
        const float* xrow = xs + cil * XW + kk * d + tx;
#pragma unroll
        for (int j = 0; j < TN; j++) b[j] = xrow[j * 16];   // thread's time columns are tx, tx+16, ...
#pragma unroll
        for (int i = 0; i < TM; i++)
#pragma unroll
          for (int j = 0; j < TN; j++) acc[i][j] = fmaf(a[i], b[j], acc[i][j]);
      }
    }
    __syncthreads();
  }
#pragma unroll
  for (int i = 0; i < TM; i++) {
    int co = co0 + ty * TM + i;
    if (co >= Cout) continue;
    float bv = bias ? bias[co] : 0.f;
#pragma unroll
    for (int j = 0; j < TN; j++) {
      int t = t0 + tx + j * 16;
      if (t < L) out[(size_t)co * L + t] = acc[i][j] + bv;
    }
  }
}

torch::Tensor conv1d_ffma(torch::Tensor x, torch::Tensor wt, c10::optional<torch::Tensor> bias, int64_t ks,
                          int64_t dil, int64_t pad) {
  TORCH_CHECK(x.is_cuda() && x.dim() == 3 && x.size(0) == 1 && x.scalar_type() == torch::kFloat);
  auto xc = x.contiguous();
  int Cin = xc.size(1), L = xc.size(2);
  int Cout = wt.size(2);
  TORCH_CHECK(wt.size(0) == Cin && wt.size(1) == ks && wt.is_contiguous());
  TORCH_CHECK(2 * pad == (ks - 1) * dil, "same padding only");
  auto out = torch::empty({1, Cout, L}, x.options());
  dim3 grid((L + BN - 1) / BN, (Cout + BM - 1) / BM);
  size_t sh = (size_t)(BK * ks * BM + BK * (BN + (ks - 1) * dil)) * sizeof(float);
  auto stream = at::cuda::getCurrentCUDAStream();
  const float* bp = bias.has_value() ? bias->data_ptr<float>() : nullptr;
#define LAUNCH(K)                                                                                          \
  case K: {                                                                                                \
    auto kfn = conv1d_ffma_kernel<K>;                                                                       \
    if (sh > 48 * 1024) cudaFuncSetAttribute(kfn, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)sh);    \
    kfn<<<grid, 256, sh, stream>>>(xc.data_ptr<float>(), wt.data_ptr<float>(), bp, out.data_ptr<float>(),  \
                                   Cin, Cout, L, (int)dil, (int)pad);                                       \
    break;                                                                                                  \
  }
  switch (ks) {
    LAUNCH(3)
    LAUNCH(7)
    LAUNCH(11)
    default: TORCH_CHECK(false, "unsupported kernel size");
  }
  return out;
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) { m.def("conv1d_ffma", &conv1d_ffma, "fp32 FFMA implicit-GEMM conv1d"); }

// Fused AdaIN affine + Snake1D for the Kokoro/Mithi generator resblocks (fp32, bit-exact to the eager torch ops).
//
// Eager reference (istftnet.py AdaIN1d.forward + AdaINResBlock1.forward):
//   y   = (1 + gamma) * norm(x) + beta          -> 2 full-size kernels (mul, add)
//   out = y + (1 / a) * (sin(a * y) ** 2)       -> 5 full-size kernels (mul, sin, pow(=x*x), mul, add)
// Each kernel reads and writes the whole [C, L] tensor (memory-bound, ~0.1 ms per pass at stage 1).
// Here: one pass. Every rounding step of the eager sequence is kept: explicit __fmul_rn/__fadd_rn stop nvcc
// from contracting a*b+c into an FMA (which would round once instead of twice), and sinf() is the same
// libdevice routine torch's sin kernel calls (no fast-math). g1 = 1 + gamma and r = 1 / a are computed by torch.
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>

__global__ void adain_snake_kernel(const float* __restrict__ n, const float* __restrict__ g1,
                                   const float* __restrict__ beta, const float* __restrict__ a,
                                   const float* __restrict__ r, float* __restrict__ out, int C, long L) {
  long i = (long)blockIdx.x * blockDim.x + threadIdx.x;
  long total = (long)C * L;
  for (; i < total; i += (long)gridDim.x * blockDim.x) {
    int c = (int)(i / L);
    float y = __fadd_rn(__fmul_rn(g1[c], n[i]), beta[c]);
    float s = sinf(__fmul_rn(a[c], y));
    out[i] = __fadd_rn(y, __fmul_rn(r[c], __fmul_rn(s, s)));
  }
}

torch::Tensor adain_snake(torch::Tensor n, torch::Tensor g1, torch::Tensor beta, torch::Tensor a, torch::Tensor r) {
  TORCH_CHECK(n.is_cuda() && n.scalar_type() == torch::kFloat && n.is_contiguous() && n.dim() == 3 && n.size(0) == 1);
  int C = n.size(1);
  long L = n.size(2);
  auto g1c = g1.contiguous().view({-1}), bc = beta.contiguous().view({-1});
  auto ac = a.contiguous().view({-1}), rc = r.contiguous().view({-1});
  TORCH_CHECK(g1c.numel() == C && bc.numel() == C && ac.numel() == C && rc.numel() == C);
  auto out = torch::empty_like(n);
  long total = (long)C * L;
  int threads = 256;
  long blocks = std::min<long>((total + threads - 1) / threads, 65535L * 4);
  adain_snake_kernel<<<blocks, threads, 0, at::cuda::getCurrentCUDAStream()>>>(
      n.data_ptr<float>(), g1c.data_ptr<float>(), bc.data_ptr<float>(), ac.data_ptr<float>(), rc.data_ptr<float>(),
      out.data_ptr<float>(), C, L);
  return out;
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) { m.def("adain_snake", &adain_snake, "fused AdaIN affine + Snake1D (exact)"); }

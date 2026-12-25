// vck norm helpers for the conv prologue.
//
// AdaIN1d (Kokoro/Mithi): y = (1 + gamma) * InstanceNorm(x) + beta, InstanceNorm over t per (b, c),
// biased variance, eps inside the sqrt. Folded into one FMA per element for the conv prologue:
//   scale = (1 + gamma) * rstd,  shift = beta - mean * scale,  y = x * scale + shift.
// One block per (b, c) row; each thread sums a fixed strided subset in fixed order, then a fixed tree
// over threads: two passes (mean, then sum of squared deviations), fp32. Row results do not depend on B.
#include "../common/vck_runtime.h"
#include "../include/vck/vck.h"

namespace {

constexpr int kNT = 256;

__device__ __forceinline__ float block_sum(float v, float* sh) {
  // fixed order: warp butterfly, then warp 0 reduces the 8 warp sums with the same butterfly
  for (int o = 16; o > 0; o >>= 1) v += VCK_SHFL_XOR(v, o);
  const int w = threadIdx.x >> 5, l = threadIdx.x & 31;
  if (l == 0) sh[w] = v;
  __syncthreads();
  float r = w == 0 && l < kNT / 32 ? sh[l] : 0.f;  // other warps must not read: thread 0 writes sh[0] below
  if (w == 0)
    for (int o = 16; o > 0; o >>= 1) r += VCK_SHFL_XOR(r, o);
  if (threadIdx.x == 0) sh[0] = r;
  __syncthreads();
  r = sh[0];
  __syncthreads();
  return r;
}

__global__ void __launch_bounds__(kNT) adain_fold_k(const float* __restrict__ x, long long xbs, int C, int T,
                                                     const float* __restrict__ gamma, const float* __restrict__ beta,
                                                     float eps, float* __restrict__ scale, float* __restrict__ shift) {
  __shared__ float sh[32];
  const int c = blockIdx.x, b = blockIdx.y;
  const float* xr = x + (size_t)b * xbs + (size_t)c * T;
  float s = 0.f;
  for (int t = threadIdx.x; t < T; t += kNT) s += xr[t];
  const float mean = block_sum(s, sh) / (float)T;
  float q = 0.f;
  for (int t = threadIdx.x; t < T; t += kNT) {
    const float d = xr[t] - mean;
    q = fmaf(d, d, q);
  }
  const float var = block_sum(q, sh) / (float)T;
  if (threadIdx.x == 0) {
    const float rstd = 1.f / sqrtf(var + eps);
    const size_t o = (size_t)b * C + c;
    const float sc = (1.f + gamma[o]) * rstd;
    scale[o] = sc;
    shift[o] = beta[o] - mean * sc;
  }
}

}  // namespace

extern "C" int vck_adain_fold(const float* x, long long x_bstride, int B, int C, int T, const float* gamma,
                              const float* beta, float eps, float* scale, float* shift, void* stream) {
  if (!x || B <= 0 || C <= 0 || T <= 0) return -1;
  adain_fold_k<<<dim3(C, B), kNT, 0, static_cast<cudaStream_t>(stream)>>>(x, x_bstride, C, T, gamma, beta, eps, scale,
                                                                          shift);
  return cudaGetLastError() == cudaSuccess ? 0 : -4;
}

// ---- prologue pre-pass ----------------------------------------------------------------------------
// Applies the conv prologue (AdaIN affine / Snake / leaky) to a whole tensor once, so the following conv
// runs with pre = NONE. Measured (RTX 3060, Kokoro 256ch x 5600, K7 d3): the in-loop prologue added
// ~210 us to a 774 us conv (+27%; +36% at 128ch x 33600 K3), because each staged element is transformed in a
// latency-bound pass between two barriers, and ~2x redundantly across co-tiles; this pass reads + writes
// the tensor once (~35 us there). Same per-element math as conv_v2_k's pre_act (bit-identical result).
namespace {
__device__ __forceinline__ float pre_elem(int pre, float v, float slope, float a, float inv, float sc, float sh) {
  if (pre == VCK_PRE_AFFINE_SNAKE || pre == VCK_PRE_AFFINE_LEAKY) v = fmaf(v, sc, sh);
  if (pre == VCK_PRE_LEAKY || pre == VCK_PRE_AFFINE_LEAKY) return v > 0.f ? v : v * slope;
  if (pre == VCK_PRE_SNAKE || pre == VCK_PRE_AFFINE_SNAKE) {
    const float s = sinf(v * a);
    return v + inv * (s * s);
  }
  return v;
}
__global__ void __launch_bounds__(256) prologue_k(const float* __restrict__ x, long long xbs, float* __restrict__ y,
                                                   long long ybs, int C, int T, int pre, float slope,
                                                   const float* __restrict__ alpha, const float* __restrict__ inv,
                                                   const float* __restrict__ asc, const float* __restrict__ ash) {
  const int c = blockIdx.y, b = blockIdx.z;
  const bool aff = pre == VCK_PRE_AFFINE_SNAKE || pre == VCK_PRE_AFFINE_LEAKY;
  const bool snk = pre == VCK_PRE_SNAKE || pre == VCK_PRE_AFFINE_SNAKE;
  const float a = snk ? alpha[c] : 0.f, iv = snk ? inv[c] : 0.f;
  const float sc = aff ? asc[(size_t)b * C + c] : 1.f, sh = aff ? ash[(size_t)b * C + c] : 0.f;
  const float* xr = x + (size_t)b * xbs + (size_t)c * T;
  float* yr = y + (size_t)b * ybs + (size_t)c * T;
  for (int t = blockIdx.x * blockDim.x + threadIdx.x; t < T; t += gridDim.x * blockDim.x)
    yr[t] = pre_elem(pre, __ldg(xr + t), slope, a, iv, sc, sh);
}
}  // namespace

extern "C" int vck_prologue_apply(const float* x, long long x_bstride, float* y, long long y_bstride, int B, int C,
                                  int T, int pre, float slope, const float* alpha, const float* inv_alpha,
                                  const float* aff_scale, const float* aff_shift, void* stream) {
  if (!x || !y || B <= 0 || C <= 0 || T <= 0) return -1;
  const int gx = (T + 255) / 256 < 64 ? (T + 255) / 256 : 64;
  prologue_k<<<dim3(gx, C, B), 256, 0, static_cast<cudaStream_t>(stream)>>>(x, x_bstride, y, y_bstride, C, T, pre, slope,
                                                                             alpha, inv_alpha, aff_scale, aff_shift);
  return cudaGetLastError() == cudaSuccess ? 0 : -4;
}

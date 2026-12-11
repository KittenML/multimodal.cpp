// Kokoro fused AdaIN1d + activation (Snake or LeakyReLU), fp32, CUDA.
//
// Replaces, per AdaIN call in Kokoro's iSTFTNet generator / decoder / F0-N blocks:
//   h = fc(s); gamma, beta = chunk(h, 2)
//   y = (1 + gamma) * InstanceNorm1d(x) + beta          (InstanceNorm: biased var, eps, optional affine)
//   z = y + (1/alpha) * sin(alpha * y)^2                (Snake, mode SNAKE)
//   z = y > 0 ? y : slope * y                            (LeakyReLU, mode LEAKY)
// In eager PyTorch that chain is ~9 full-tensor kernels (norm stats, norm apply, mul, add,
// mul, sin, pow, mul, add); each re-reads and re-writes the whole activation, so the chain is
// memory-bound. Here it is two kernels: (1) per-row Welford partials over fixed chunks,
// (2) one elementwise pass that merges the partials in a fixed order and writes z.
//
// Ragged batches: x is [B, C, T]; row (b, c) is valid for t < len[b]. Statistics use only
// valid frames, and z is written as exact 0 for t >= len[b], because the next op in Kokoro is
// always a zero-padded conv: zeros there make each row's valid outputs independent of how much
// padding the batch has (batch invariance of the norm; the conv still needs its own check).
//
// Numerics: same fp32 operation order as the PyTorch reference where it is cheap to mirror
// (explicit _rn intrinsics stop nvcc from contracting mul+add into FMA); the statistics differ
// only in reduction order (cuDNN batch-norm vs fixed-chunk Welford). invstd follows PyTorch's
// InvStd: float(1 / sqrt(double(var) + eps)).
#pragma once
#include <cuda_runtime.h>
#include <stdint.h>

namespace kokoro {

enum ActMode : int { ACT_NONE = 0, ACT_SNAKE = 1, ACT_LEAKY = 2 };

constexpr int kStatChunk = 2048;   // frames per stats block
constexpr int kStatThreads = 256;
constexpr int kApplyThreads = 256;
constexpr int kApplyPerThread = 4;
constexpr int kApplyTile = kApplyThreads * kApplyPerThread;   // frames per apply block

struct Welford { float n, mean, m2; };

__device__ __forceinline__ Welford welford_merge(Welford a, Welford b) {
  if (b.n == 0.f) return a;
  if (a.n == 0.f) return b;
  const float n = a.n + b.n;
  const float delta = b.mean - a.mean;
  const float nb_over_n = b.n / n;
  Welford r;
  r.n = n;
  r.mean = a.mean + delta * nb_over_n;
  r.m2 = a.m2 + b.m2 + delta * delta * a.n * nb_over_n;
  return r;
}

// grid: (nchunks, rows). partial: [rows, nchunks] Welford.
__global__ void __launch_bounds__(kStatThreads)
adain_stats_kernel(const float* __restrict__ x, Welford* __restrict__ partial,
                   const int* __restrict__ lengths, int C, int T, int nchunks) {
  const int row = blockIdx.y;
  const int chunk = blockIdx.x;
  const int b = row / C;
  const int L = lengths ? min(lengths[b], T) : T;
  const int t0 = chunk * kStatChunk;
  const int t1 = min(t0 + kStatChunk, L);
  const float* xr = x + (size_t)row * T;
  Welford w{0.f, 0.f, 0.f};
  for (int t = t0 + threadIdx.x; t < t1; t += kStatThreads) {
    const float v = xr[t];
    w.n += 1.f;
    const float d = v - w.mean;
    w.mean += d / w.n;
    w.m2 += d * (v - w.mean);
  }
  // Fixed-order tree: warp shuffle, then warps in index order.
  #pragma unroll
  for (int off = 16; off > 0; off >>= 1) {
    Welford o;
    o.n = __shfl_down_sync(0xffffffffu, w.n, off);
    o.mean = __shfl_down_sync(0xffffffffu, w.mean, off);
    o.m2 = __shfl_down_sync(0xffffffffu, w.m2, off);
    w = welford_merge(w, o);
  }
  __shared__ Welford warps[kStatThreads / 32];
  const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
  if (lane == 0) warps[warp] = w;
  __syncthreads();
  if (threadIdx.x == 0) {
    Welford r = warps[0];
    for (int i = 1; i < kStatThreads / 32; ++i) r = welford_merge(r, warps[i]);
    partial[(size_t)row * nchunks + chunk] = r;
  }
}

// grid: (ceil(T / kApplyTile), rows).
// gb: [B, 2C] = fc(s) (gamma = gb[:, :C], beta = gb[:, C:]); norm_w/norm_b: [C] or null;
// alpha: [C] (Snake) or null.
template <int MODE>
__global__ void __launch_bounds__(kApplyThreads)
adain_apply_kernel(const float* __restrict__ x, float* __restrict__ y,
                   const Welford* __restrict__ partial, const int* __restrict__ lengths,
                   const float* __restrict__ norm_w, const float* __restrict__ norm_b,
                   const float* __restrict__ gb, const float* __restrict__ alpha,
                   float slope, double eps, int C, int T, int nchunks) {
  const int row = blockIdx.y;
  const int b = row / C, c = row - b * C;
  const int L = lengths ? min(lengths[b], T) : T;
  __shared__ float s_mean, s_invstd;
  if (threadIdx.x == 0) {
    Welford r = partial[(size_t)row * nchunks];
    for (int i = 1; i < nchunks; ++i) r = welford_merge(r, partial[(size_t)row * nchunks + i]);
    const float var = r.n > 0.f ? r.m2 / r.n : 0.f;   // biased variance, as InstanceNorm
    s_mean = r.mean;
    s_invstd = (float)(1.0 / sqrt((double)var + eps));
  }
  __syncthreads();
  const float mean = s_mean, invstd = s_invstd;
  const float w = norm_w ? norm_w[c] : 1.f;
  const float bb = norm_b ? norm_b[c] : 0.f;
  const float g1 = __fadd_rn(1.f, gb[(size_t)b * 2 * C + c]);
  const float beta = gb[(size_t)b * 2 * C + C + c];
  float a = 1.f, inv_a = 1.f;
  if (MODE == ACT_SNAKE) { a = alpha[c]; inv_a = __fdiv_rn(1.f, a); }
  const float* xr = x + (size_t)row * T;
  float* yr = y + (size_t)row * T;
  const int base = blockIdx.x * kApplyTile + threadIdx.x;
  #pragma unroll
  for (int k = 0; k < kApplyPerThread; ++k) {
    const int t = base + k * kApplyThreads;
    if (t >= T) break;
    float z = 0.f;
    if (t < L) {
      float n = __fmul_rn(__fsub_rn(xr[t], mean), invstd);
      if (norm_w) n = __fadd_rn(__fmul_rn(n, w), bb);
      float v = __fadd_rn(__fmul_rn(g1, n), beta);
      if (MODE == ACT_SNAKE) {
        const float s = sinf(__fmul_rn(a, v));
        v = __fadd_rn(v, __fmul_rn(inv_a, __fmul_rn(s, s)));
      } else if (MODE == ACT_LEAKY) {
        v = v > 0.f ? v : __fmul_rn(v, slope);
      }
      z = v;
    }
    yr[t] = z;
  }
}

inline int adain_nchunks(int T) { return (T + kStatChunk - 1) / kStatChunk; }

// partial must hold rows * adain_nchunks(T) Welford entries.
inline cudaError_t adain_act(const float* x, float* y, Welford* partial, const int* lengths,
                             const float* norm_w, const float* norm_b, const float* gb,
                             const float* alpha, int mode, float slope, double eps,
                             int B, int C, int T, cudaStream_t stream) {
  const int rows = B * C;
  const int nchunks = adain_nchunks(T);
  adain_stats_kernel<<<dim3(nchunks, rows), kStatThreads, 0, stream>>>(x, partial, lengths, C, T, nchunks);
  const dim3 grid((T + kApplyTile - 1) / kApplyTile, rows);
  switch (mode) {
    case ACT_SNAKE:
      adain_apply_kernel<ACT_SNAKE><<<grid, kApplyThreads, 0, stream>>>(
          x, y, partial, lengths, norm_w, norm_b, gb, alpha, slope, eps, C, T, nchunks);
      break;
    case ACT_LEAKY:
      adain_apply_kernel<ACT_LEAKY><<<grid, kApplyThreads, 0, stream>>>(
          x, y, partial, lengths, norm_w, norm_b, gb, alpha, slope, eps, C, T, nchunks);
      break;
    default:
      adain_apply_kernel<ACT_NONE><<<grid, kApplyThreads, 0, stream>>>(
          x, y, partial, lengths, norm_w, norm_b, gb, alpha, slope, eps, C, T, nchunks);
  }
  return cudaGetLastError();
}

}  // namespace kokoro

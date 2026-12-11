// Kokoro iSTFTNet resblock conv: fp32 FFMA implicit-GEMM conv1d with dilation-phase
// decomposition, CUDA sm_80+.
//
//   y[b, co, t] = bias[co] + sum_ci sum_j W[co, ci, j] * x[b, ci, t + (j - h) * d],  h = (K-1)/2
//   (zero padding h*d on both sides, exactly nn.Conv1d(C, C, K, dilation=d, padding=h*d)).
//
// Dilation-phase decomposition: write t = phi + m*d (phi in [0, d)). Then
//   x[t + (j-h)d] = x_phi[m + j - h],   x_phi[u] = x[phi + u*d]
// so a dilated conv is d independent *undilated* convs on the phase subsequences. Each thread
// owns 8 consecutive outputs m..m+7 of one phase; for one input channel the K taps then read
// the sliding window x_phi[m-h .. m+7+h] (7+K values) that sits in registers, instead of 8*K
// shared-memory loads. Each warp owns 8 output channels, so its weight loads are broadcasts.
//
// Block tile: 64 output channels x 256 phase positions, 256 threads (8 warps x 32 lanes),
// thread tile 8 co x 8 m (64 accumulators). Input channels are staged in chunks of CI_T=4
// through a 2-stage cp.async pipeline (zero-fill for the conv padding and the tile edges).
// Weights are pre-transposed once to Wt[ci][j][co] so each (ci, j) row is contiguous.
// Strict fp32 FFMA, no TF32; accumulation order differs from cuDNN (sum over ci-chunks, then
// taps), so results match the reference to fp32 rounding, not bit for bit.
#pragma once
#include <cuda_runtime.h>
#include <stdint.h>

namespace kokoro {

constexpr int PC_CO = 64;      // output channels per block
constexpr int PC_M = 256;      // phase positions per block
constexpr int PC_CI = 4;       // input channels per pipeline stage
constexpr int PC_THREADS = 256;

__device__ __forceinline__ void cp_async4(float* smem, const float* gmem, bool valid) {
  const unsigned s = static_cast<unsigned>(__cvta_generic_to_shared(smem));
  const int bytes = valid ? 4 : 0;   // src-size 0 => zero-fill
  asm volatile("cp.async.ca.shared.global [%0], [%1], 4, %2;\n" :: "r"(s), "l"(gmem), "r"(bytes));
}
__device__ __forceinline__ void cp_async16(float* smem, const float* gmem) {
  const unsigned s = static_cast<unsigned>(__cvta_generic_to_shared(smem));
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" :: "r"(s), "l"(gmem));
}
__device__ __forceinline__ void cp_async_commit() { asm volatile("cp.async.commit_group;\n" ::); }
template <int N>
__device__ __forceinline__ void cp_async_wait() { asm volatile("cp.async.wait_group %0;\n" :: "n"(N)); }

template <int K>
struct PhaseTile {
  static constexpr int H = (K - 1) / 2;
  static constexpr int XW = PC_M + K - 1;                 // staged window per input channel
  static constexpr int XWP = (XW + 3) / 4 * 4 + 4;        // padded row (16B-aligned, +4 slack)
  static constexpr int R = (7 + K + 3) / 4 * 4;           // per-thread register window (float4 multiple)
  static constexpr int XS = PC_CI * XWP;                  // floats per stage
  static constexpr int WS = PC_CI * K * PC_CO;
  static constexpr int STAGE = XS + WS;
  static constexpr size_t SMEM = 2 * STAGE * sizeof(float);
};

// grid: x = m tiles (over the largest phase), y = d * (C_out / 64), z = batch.
// x: [B, C_in, T]; wt: [C_in, K, C_out]; bias: [C_out] or null; res: [B, C_out, T] or null
// (added after bias: y = (conv + bias) + res, the order of `xt = c2(xt); x = xt + x`);
// y: [B, C_out, T]. Requires C_out % 64 == 0.
template <int K>
__global__ void __launch_bounds__(PC_THREADS, 2)
conv1d_phase_kernel(const float* __restrict__ x, const float* __restrict__ wt,
                    const float* __restrict__ bias, const float* __restrict__ res,
                    float* __restrict__ y, int C_in, int C_out, int T, int d) {
  using P = PhaseTile<K>;
  extern __shared__ __align__(16) float smem[];
  const int co_tiles = C_out / PC_CO;
  const int phi = blockIdx.y / co_tiles;
  const int co0 = (blockIdx.y - phi * co_tiles) * PC_CO;
  const int b = blockIdx.z;
  const int M = (T - phi + d - 1) / d;                    // positions in this phase
  const int m0 = blockIdx.x * PC_M;
  if (phi >= d || m0 >= M) return;
  const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
  const float* xb = x + (size_t)b * C_in * T;

  auto stage_load = [&](int buf, int ci0) {
    float* xs = smem + buf * P::STAGE;
    float* ws = xs + P::XS;
    // input window: xs[cc][u] = x_phi[m0 - H + u], zero outside [0, T)
    for (int idx = threadIdx.x; idx < PC_CI * P::XW; idx += PC_THREADS) {
      const int cc = idx / P::XW, u = idx - cc * P::XW;
      const int ci = ci0 + cc;
      const int t = phi + (m0 - P::H + u) * d;
      const bool ok = ci < C_in && t >= 0 && t < T;
      cp_async4(xs + cc * P::XWP + u, ok ? xb + (size_t)ci * T + t : xb, ok);
    }
    // weights: ws[cc][j][co] = wt[ci][j][co0 + co]; rows of 64 floats = 16 x 16 B
    for (int idx = threadIdx.x; idx < PC_CI * K * (PC_CO / 4); idx += PC_THREADS) {
      const int row = idx / (PC_CO / 4), q = idx - row * (PC_CO / 4);
      const int cc = row / K, j = row - cc * K;
      const int ci = min(ci0 + cc, C_in - 1);              // C_in % PC_CI == 0 for Kokoro shapes
      cp_async16(ws + row * PC_CO + q * 4, wt + ((size_t)ci * K + j) * C_out + co0 + q * 4);
    }
    cp_async_commit();
  };

  float acc[8][8];
  #pragma unroll
  for (int c = 0; c < 8; ++c)
    #pragma unroll
    for (int i = 0; i < 8; ++i) acc[c][i] = 0.f;

  const int nchunks = (C_in + PC_CI - 1) / PC_CI;
  stage_load(0, 0);
  for (int ch = 0; ch < nchunks; ++ch) {
    if (ch + 1 < nchunks) {
      stage_load((ch + 1) & 1, (ch + 1) * PC_CI);
      cp_async_wait<1>();
    } else {
      cp_async_wait<0>();
    }
    __syncthreads();
    const float* xs = smem + (ch & 1) * P::STAGE;
    const float* ws = xs + P::XS;
    #pragma unroll
    for (int cc = 0; cc < PC_CI; ++cc) {
      float xr[P::R];
      const float4* xp = reinterpret_cast<const float4*>(xs + cc * P::XWP + lane * 8);
      #pragma unroll
      for (int r = 0; r < P::R / 4; ++r) {
        const float4 v = xp[r];
        xr[4 * r] = v.x; xr[4 * r + 1] = v.y; xr[4 * r + 2] = v.z; xr[4 * r + 3] = v.w;
      }
      #pragma unroll
      for (int j = 0; j < K; ++j) {
        const float4 wa = *reinterpret_cast<const float4*>(ws + (cc * K + j) * PC_CO + warp * 8);
        const float4 wb = *reinterpret_cast<const float4*>(ws + (cc * K + j) * PC_CO + warp * 8 + 4);
        const float wv[8] = {wa.x, wa.y, wa.z, wa.w, wb.x, wb.y, wb.z, wb.w};
        #pragma unroll
        for (int c = 0; c < 8; ++c)
          #pragma unroll
          for (int i = 0; i < 8; ++i) acc[c][i] = fmaf(wv[c], xr[i + j], acc[c][i]);
      }
    }
    __syncthreads();
  }
  // epilogue: (acc + bias) [+ res], strided store along the phase
  #pragma unroll
  for (int c = 0; c < 8; ++c) {
    const int co = co0 + warp * 8 + c;
    const float bv = bias ? bias[co] : 0.f;
    float* yr = y + ((size_t)b * C_out + co) * T;
    const float* rr = res ? res + ((size_t)b * C_out + co) * T : nullptr;
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
      const int m = m0 + lane * 8 + i;
      if (m < M) {
        const int t = phi + m * d;
        float v = __fadd_rn(acc[c][i], bv);
        if (rr) v = __fadd_rn(v, rr[t]);
        yr[t] = v;
      }
    }
  }
}

template <int K>
inline cudaError_t conv1d_phase_launch(const float* x, const float* wt, const float* bias, const float* res,
                                       float* y, int B, int C_in, int C_out, int T, int d, cudaStream_t s) {
  using P = PhaseTile<K>;
  static bool attr_set = false;
  if (!attr_set) {
    cudaError_t e = cudaFuncSetAttribute(conv1d_phase_kernel<K>, cudaFuncAttributeMaxDynamicSharedMemorySize,
                                         (int)P::SMEM);
    if (e != cudaSuccess) return e;
    attr_set = true;
  }
  const int M0 = (T + d - 1) / d;
  const dim3 grid((M0 + PC_M - 1) / PC_M, d * (C_out / PC_CO), B);
  conv1d_phase_kernel<K><<<grid, PC_THREADS, P::SMEM, s>>>(x, wt, bias, res, y, C_in, C_out, T, d);
  return cudaGetLastError();
}

inline cudaError_t conv1d_phase(const float* x, const float* wt, const float* bias, const float* res, float* y,
                                int B, int C_in, int C_out, int T, int K, int d, cudaStream_t s) {
  switch (K) {
    case 3: return conv1d_phase_launch<3>(x, wt, bias, res, y, B, C_in, C_out, T, d, s);
    case 7: return conv1d_phase_launch<7>(x, wt, bias, res, y, B, C_in, C_out, T, d, s);
    case 11: return conv1d_phase_launch<11>(x, wt, bias, res, y, B, C_in, C_out, T, d, s);
    default: return cudaErrorInvalidValue;
  }
}

}  // namespace kokoro

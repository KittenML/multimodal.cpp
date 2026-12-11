// Kokoro-82M iSTFTNet generator helpers for the CUDA plugin.
//
// The generator runs CHANNEL-MAJOR ([C][T], the PyTorch Conv1d layout) one request at a time with its exact length,
// so the core vck conv family (kernels/gpu/conv/vck_conv1d.cu) can run every conv and ConvTranspose with
// fused bias + residual epilogues. Per-request launches mean no padding, no masks and no cross-request mixing:
// a request's generator bytes do not depend on what else is in the batch (batch-invariant by construction).
// The time-major packed stages (kk_kernels.cuh, shared with the HIP backend) hand over through k_tm2cm_act.
// fp32 X tier: no fast-math; elementwise ops mirror the reference op order.
#pragma once
#include <cuda_runtime.h>
#include <stdint.h>

#include "kk_kernels.cuh"  // kk_cos20 / kk_sin20 / kk_hann20 STFT tables

namespace kc {

// dst[c][t] = act(src[(row0 + t) * lds + c]) for t < L, c < C (time-major -> channel-major), LeakyReLU(slope).
// 32x32 shared-memory tile transpose so both the read and the write are coalesced. grid (ceil(L/32), ceil(C/32)),
// block (32, 8).
__global__ void k_tm2cm_leaky(const float* __restrict__ src, int lds, int row0, int C, int L, float slope,
                              float* __restrict__ dst) {
  __shared__ float tile[32][33];
  const int t0 = blockIdx.x * 32, c0 = blockIdx.y * 32;
  for (int j = threadIdx.y; j < 32; j += 8) {
    const int t = t0 + j, c = c0 + threadIdx.x;
    float v = 0.f;
    if (t < L && c < C) {
      v = src[(size_t)(row0 + t) * lds + c];
      v = v >= 0.f ? v : v * slope;
    }
    tile[j][threadIdx.x] = v;
  }
  __syncthreads();
  for (int j = threadIdx.y; j < 32; j += 8) {
    const int c = c0 + j, t = t0 + threadIdx.x;
    if (t < L && c < C) dst[(size_t)c * L + t] = tile[threadIdx.x][j];
  }
}

// STFT of one request's harmonic source (n_fft 20, hop 5, hann, center, reflect pad), channel-major output
// out[k][f] (k < 11 magnitude, 11 + k phase), f < NF = L/5 + 1. Same arithmetic as kk_kernels.cuh k_stft.
__global__ void k_stft_cm(const float* __restrict__ x, int L, int NF, float* __restrict__ out) {
  const int f = blockIdx.x * blockDim.x + threadIdx.x;
  if (f >= NF) return;
  float xn[20];
  for (int n = 0; n < 20; ++n) {
    int p = 5 * f + n - 10;
    if (p < 0) p = -p;
    if (p >= L) p = 2 * (L - 1) - p;
    xn[n] = x[p] * kk_hann20[n];
  }
  for (int k = 0; k < 11; ++k) {
    float re = 0.f, im = 0.f;
    for (int n = 0; n < 20; ++n) { re += xn[n] * kk_cos20[k][n]; im -= xn[n] * kk_sin20[k][n]; }
    out[(size_t)k * NF + f] = sqrtf(re * re + im * im);
    out[(size_t)(11 + k) * NF + f] = atan2f(im, re);
  }
}

// im2col for noise_convs[0] = Conv1d(22 -> 256, k12, s6, p3): col[(k*22 + ci)][t] = har[ci][6t - 3 + k] (0 outside),
// t < T1 = 20F (the exported weight is (256, 12*22) with column k*22 + ci).
__global__ void k_im2col_nc0_cm(const float* __restrict__ har, int NF, float* __restrict__ col, int T1) {
  const size_t n = (size_t)264 * T1;
  for (size_t i = blockIdx.x * (size_t)blockDim.x + threadIdx.x; i < n; i += (size_t)gridDim.x * blockDim.x) {
    const int q = (int)(i / T1), t = (int)(i % T1);
    const int k = q / 22, ci = q % 22;
    const int j = 6 * t - 3 + k;
    col[i] = (j >= 0 && j < NF) ? har[(size_t)ci * NF + j] : 0.f;
  }
}

// y[c][t] += bias[c]
__global__ void k_bias_cm(float* __restrict__ y, const float* __restrict__ bias, int C, int T) {
  const size_t n = (size_t)C * T;
  for (size_t i = blockIdx.x * (size_t)blockDim.x + threadIdx.x; i < n; i += (size_t)gridDim.x * blockDim.x)
    y[i] += bias[i / T];
}

// dst = a (mode 0) or dst += a (mode 1)
__global__ void k_axpy_cm(float* __restrict__ dst, const float* __restrict__ a, size_t n, int mode) {
  for (size_t i = blockIdx.x * (size_t)blockDim.x + threadIdx.x; i < n; i += (size_t)gridDim.x * blockDim.x)
    dst[i] = mode == 0 ? a[i] : dst[i] + a[i];
}

// x = leaky(x / div, slope)  (reference: x = xs / num_kernels; next op F.leaky_relu)
__global__ void k_div_leaky(float* __restrict__ x, size_t n, float div, float slope) {
  for (size_t i = blockIdx.x * (size_t)blockDim.x + threadIdx.x; i < n; i += (size_t)gridDim.x * blockDim.x) {
    const float v = x[i] / div;
    x[i] = v >= 0.f ? v : v * slope;
  }
}

// Frame 0 of ReflectionPad1d((1, 0)) after ups[1] (ConvTranspose1d K, stride S, padding P): x2[c][0] = convT_out[c][1]
// + bias[c] + xsrc[c][0]. convT_out[c][1] = sum over taps k with (1 + P - k) % S == 0 of in[ci][(1 + P - k) / S] * W.
// W is the exported GEMM layout (K*Cout, Cin): row k*Cout + c. The other frames come from the vck ConvT epilogue.
__global__ void k_reflect_frame0(const float* __restrict__ in, int Cin, int Lin, const float* __restrict__ Wg,
                                 const float* __restrict__ bias, int Cout, int K, int S, int P,
                                 const float* __restrict__ xsrc, int T2, float* __restrict__ x2) {
  const int c = blockIdx.x * blockDim.x + threadIdx.x;
  if (c >= Cout) return;
  float acc = 0.f;
  for (int k = 0; k < K; ++k) {
    const int num = 1 + P - k;
    if (num < 0 || num % S) continue;
    const int i = num / S;
    if (i >= Lin) continue;
    for (int ci = 0; ci < Cin; ++ci) acc = fmaf(in[(size_t)ci * Lin + i], Wg[((size_t)k * Cout + c) * Cin + ci], acc);
  }
  x2[(size_t)c * T2] = (acc + bias[c]) + xsrc[(size_t)c * T2];
}

// conv_post output post[22][NF] (bias included) -> spectrum, time-major spec[f][22] = (re 11 | im 11), as k_spec.
__global__ void k_spec_cm2tm(const float* __restrict__ post, int NF, float* __restrict__ spec) {
  const int f = blockIdx.x * blockDim.x + threadIdx.x;
  if (f >= NF) return;
  float* p = spec + (size_t)f * 22;
  for (int k = 0; k < 11; ++k) {
    const float mag = expf(post[(size_t)k * NF + f]);
    const float ph = sinf(post[(size_t)(11 + k) * NF + f]);
    p[k] = mag * cosf(ph);
    p[11 + k] = mag * sinf(ph);
  }
}

// iSTFT (n_fft 20, hop 5, hann, center) of one request: out[n], n < S = 5 * (NF - 1). Same arithmetic as
// kk_kernels.cuh k_istft (one segment).
__global__ void k_istft1(const float* __restrict__ X, int N, int S, float* __restrict__ out) {
  const int t = blockIdx.x * blockDim.x + threadIdx.x;
  if (t >= S) return;
  const int p = t + 10;
  const int f1 = min(N - 1, p / 5);
  const int f0 = max(0, (p - 19 + 4) / 5);
  float acc = 0.f, env = 0.f;
  for (int f = f0; f <= f1; ++f) {
    const int m = p - 5 * f;
    const float* q = X + (size_t)f * 22;
    float v = q[0] + ((m & 1) ? -q[10] : q[10]);
    float sum = 0.f;
    for (int k = 1; k < 10; ++k) sum += q[k] * kk_cos20[k][m] - q[11 + k] * kk_sin20[k][m];
    v = (v + 2.f * sum) * (1.f / 20.f);
    const float w = kk_hann20[m];
    acc += v * w;
    env += w * w;
  }
  out[t] = env > 1e-11f ? acc / env : acc;
}

// vck persistent LSTM adapters (opt-in lstm mode 1). Packed time-major rows with gaps <-> vck's per-row padded layout.
// gin[s][t][c] = G[(start[s] + t) * 2048 + c] + bias[c] for t < len[s], else 0 (c < 2048: fwd i f g o | bwd i f g o).
__global__ void k_lstm_gather(const float* __restrict__ G, const float* __restrict__ bias, const int* __restrict__ start,
                              const int* __restrict__ len, int Tmax, float* __restrict__ gin) {
  const int s = blockIdx.y, t = blockIdx.x;
  float* dst = gin + ((size_t)s * Tmax + t) * 2048;
  if (t >= len[s]) {
    for (int c = threadIdx.x; c < 2048; c += blockDim.x) dst[c] = 0.f;
    return;
  }
  const float* src = G + (size_t)(start[s] + t) * 2048;
  for (int c = threadIdx.x; c < 2048; c += blockDim.x) dst[c] = src[c] + bias[c];
}
// out[(start[s] + t) * ldo + c] = vout[s][c][t] (c < 512, t < len[s]); 32x32 tile transpose. grid (ceil(Tmax/32), 16, n)
__global__ void k_lstm_scatter(const float* __restrict__ vout, const int* __restrict__ start, const int* __restrict__ len,
                               int Tmax, float* __restrict__ out, int ldo) {
  __shared__ float tile[32][33];
  const int s = blockIdx.z, t0 = blockIdx.x * 32, c0 = blockIdx.y * 32, L = len[s];
  const float* src = vout + (size_t)s * 512 * Tmax;
  for (int j = threadIdx.y; j < 32; j += 8) {
    const int c = c0 + j, t = t0 + threadIdx.x;
    tile[j][threadIdx.x] = t < Tmax ? src[(size_t)c * Tmax + t] : 0.f;
  }
  __syncthreads();
  for (int j = threadIdx.y; j < 32; j += 8) {
    const int t = t0 + j, c = c0 + threadIdx.x;
    if (t < L) out[(size_t)(start[s] + t) * ldo + c] = tile[threadIdx.x][j];
  }
}

inline int nblk(size_t n) { return (int)((n + 255) / 256 < 65535 ? (n + 255) / 256 : 65535); }

}  // namespace kc

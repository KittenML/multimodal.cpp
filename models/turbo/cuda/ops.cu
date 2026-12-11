// Turbo CUDA engine: fp32 building blocks (see ops.h). Every op keeps the reference's fp32 operation order where it
// is cheap to do so; GEMMs and convolutions use cuBLAS (pedantic fp32) and cuDNN (FMA math), never TF32.
#include <cuda_runtime.h>

#include <cmath>

#include "ops.h"

namespace turbo {
namespace {

constexpr int kThreads = 256;
inline int blocks_for(size_t n, int t = kThreads) {
  size_t b = (n + t - 1) / t;
  return (int)(b > 65535u * 8u ? 65535u * 8u : b);
}

__device__ __forceinline__ float act_f(float x, int act, float slope) {
  switch (act) {
    case ACT_SILU: return x / (1.0f + expf(-x));
    case ACT_GELU_ERF: return 0.5f * x * (1.0f + erff(x * 0.70710678118654752440f));
    case ACT_MISH: return x * tanhf(log1pf(expf(x)));
    case ACT_LEAKY: return x > 0.f ? x : x * slope;
    case ACT_ELU: return x > 0.f ? x : expm1f(x);
    case ACT_TANH: return tanhf(x);
    case ACT_ABS: return fabsf(x);
    default: return x;
  }
}

__global__ void k_bias_act(float* y, int M, int N, int ldy, const float* __restrict__ bias, int act, float slope) {
  const size_t total = (size_t)M * N;
  for (size_t i = blockIdx.x * (size_t)blockDim.x + threadIdx.x; i < total; i += (size_t)gridDim.x * blockDim.x) {
    const int r = (int)(i / N), c = (int)(i % N);
    float v = y[(size_t)r * ldy + c];
    if (bias) v = v + bias[c];
    y[(size_t)r * ldy + c] = act_f(v, act, slope);
  }
}

__global__ void k_bias_residual(float* __restrict__ y, const float* __restrict__ t, const float* __restrict__ bias,
                                int M, int N) {
  const size_t total = (size_t)M * N;
  for (size_t i = blockIdx.x * (size_t)blockDim.x + threadIdx.x; i < total; i += (size_t)gridDim.x * blockDim.x) {
    const int c = (int)(i % N);
    const float a = bias ? t[i] + bias[c] : t[i];
    y[i] = a + y[i];
  }
}

// One warp per row; C % 32 == 0, C <= 1024.
template <int CPL>
__global__ void k_layernorm_rows(const float* __restrict__ x, float* __restrict__ y, int M, int C,
                                 const float* __restrict__ g, const float* __restrict__ b, float eps) {
  const int warp = (blockIdx.x * blockDim.x + threadIdx.x) >> 5, lane = threadIdx.x & 31;
  if (warp >= M) return;
  const float* xr = x + (size_t)warp * C;
  float v[CPL];
  float s = 0.f;
#pragma unroll
  for (int i = 0; i < CPL; ++i) {
    v[i] = xr[lane + 32 * i];
    s += v[i];
  }
#pragma unroll
  for (int m = 16; m; m >>= 1) s += __shfl_xor_sync(0xffffffffu, s, m);
  const float mean = s / C;
  float q = 0.f;
#pragma unroll
  for (int i = 0; i < CPL; ++i) {
    const float d = v[i] - mean;
    q += d * d;
  }
#pragma unroll
  for (int m = 16; m; m >>= 1) q += __shfl_xor_sync(0xffffffffu, q, m);
  const float rstd = rsqrtf(q / C + eps);
  float* yr = y + (size_t)warp * C;
#pragma unroll
  for (int i = 0; i < CPL; ++i) {
    const int c = lane + 32 * i;
    yr[c] = (v[i] - mean) * rstd * g[c] + b[c];
  }
}

// [B,C,T]: LayerNorm over C at each (b,t), Mish, mask. Block (32 t, 8 c-groups); C <= 512, C % 8 == 0.
__global__ void k_ln_ch_mish_mask(const float* __restrict__ x, float* __restrict__ y, int C, int T,
                                  const float* __restrict__ g, const float* __restrict__ bb, float eps,
                                  const int* __restrict__ lens) {
  __shared__ float red[8][33];
  const int b = blockIdx.y;
  const int t = blockIdx.x * 32 + threadIdx.x;
  const int cg = threadIdx.y;
  const bool ok = t < T;
  const float* xb = x + (size_t)b * C * T;
  float s = 0.f;
  if (ok)
    for (int c = cg; c < C; c += 8) s += xb[(size_t)c * T + t];
  red[cg][threadIdx.x] = s;
  __syncthreads();
  float tot = 0.f;
  for (int i = 0; i < 8; ++i) tot += red[i][threadIdx.x];
  const float mean = tot / C;
  __syncthreads();
  float q = 0.f;
  if (ok)
    for (int c = cg; c < C; c += 8) {
      const float d = xb[(size_t)c * T + t] - mean;
      q += d * d;
    }
  red[cg][threadIdx.x] = q;
  __syncthreads();
  float qt = 0.f;
  for (int i = 0; i < 8; ++i) qt += red[i][threadIdx.x];
  const float rstd = rsqrtf(qt / C + eps);
  if (!ok) return;
  const float m = t < lens[b] ? 1.f : 0.f;
  float* yb = y + (size_t)b * C * T;
  for (int c = cg; c < C; c += 8) {
    const float v = (xb[(size_t)c * T + t] - mean) * rstd * g[c] + bb[c];
    yb[(size_t)c * T + t] = (v * tanhf(log1pf(expf(v)))) * m;
  }
}

// [B, R, Cc] -> [B, Cc, R]
__global__ void k_transpose(const float* __restrict__ x, float* __restrict__ y, int R, int Cc) {
  __shared__ float tile[32][33];
  const int b = blockIdx.z;
  const float* xb = x + (size_t)b * R * Cc;
  float* yb = y + (size_t)b * R * Cc;
  int r = blockIdx.y * 32 + threadIdx.y, c = blockIdx.x * 32 + threadIdx.x;
  for (int i = 0; i < 32; i += 8)
    if (r + i < R && c < Cc) tile[threadIdx.y + i][threadIdx.x] = xb[(size_t)(r + i) * Cc + c];
  __syncthreads();
  r = blockIdx.y * 32 + threadIdx.x;
  c = blockIdx.x * 32 + threadIdx.y;
  for (int i = 0; i < 32; i += 8)
    if (c + i < Cc && r < R) yb[(size_t)(c + i) * R + r] = tile[threadIdx.x][threadIdx.y + i];
}

__global__ void k_mask_bct(float* x, int C, int T, const int* __restrict__ lens, size_t total) {
  for (size_t i = blockIdx.x * (size_t)blockDim.x + threadIdx.x; i < total; i += (size_t)gridDim.x * blockDim.x) {
    const int t = (int)(i % T);
    const int b = (int)(i / ((size_t)C * T));
    if (t >= lens[b]) x[i] = 0.f;
  }
}
__global__ void k_mask_btc(float* x, int T, int C, const int* __restrict__ lens, size_t total) {
  for (size_t i = blockIdx.x * (size_t)blockDim.x + threadIdx.x; i < total; i += (size_t)gridDim.x * blockDim.x) {
    const int t = (int)((i / C) % T);
    const int b = (int)(i / ((size_t)C * T));
    if (t >= lens[b]) x[i] = 0.f;
  }
}
__global__ void k_add(float* y, const float* __restrict__ x, size_t n) {
  for (size_t i = blockIdx.x * (size_t)blockDim.x + threadIdx.x; i < n; i += (size_t)gridDim.x * blockDim.x)
    y[i] = x[i] + y[i];
}
__global__ void k_axpy(float* y, const float* __restrict__ x, float a, size_t n) {
  for (size_t i = blockIdx.x * (size_t)blockDim.x + threadIdx.x; i < n; i += (size_t)gridDim.x * blockDim.x)
    y[i] = y[i] + a * x[i];
}
__global__ void k_scale(float* y, float a, size_t n) {
  for (size_t i = blockIdx.x * (size_t)blockDim.x + threadIdx.x; i < n; i += (size_t)gridDim.x * blockDim.x)
    y[i] = y[i] * a;
}
__global__ void k_act(float* y, size_t n, int act, float slope) {
  for (size_t i = blockIdx.x * (size_t)blockDim.x + threadIdx.x; i < n; i += (size_t)gridDim.x * blockDim.x)
    y[i] = act_f(y[i], act, slope);
}
__global__ void k_chan_bias(float* x, const float* __restrict__ cb, int C, int T, size_t total) {
  for (size_t i = blockIdx.x * (size_t)blockDim.x + threadIdx.x; i < total; i += (size_t)gridDim.x * blockDim.x) {
    const size_t bc = i / T;  // b*C + c
    x[i] = x[i] + cb[bc];
  }
}
__global__ void k_conv_bias(float* x, const float* __restrict__ bias, int C, int T, size_t total) {
  for (size_t i = blockIdx.x * (size_t)blockDim.x + threadIdx.x; i < total; i += (size_t)gridDim.x * blockDim.x) {
    const int c = (int)((i / T) % C);
    x[i] = x[i] + bias[c];
  }
}
// Snake (reference op order: inv = 1/(alpha + 1e-9); x + inv * sin(x * alpha)^2)
__global__ void k_snake(const float* __restrict__ x, float* __restrict__ y, const float* __restrict__ alpha, int C,
                        int T) {
  const int c = blockIdx.y;
  const float a = alpha[c];
  const float inv = 1.0f / (a + 1e-9f);
  const float* xr = x + (size_t)c * T;
  float* yr = y + (size_t)c * T;
  for (int t = blockIdx.x * blockDim.x + threadIdx.x; t < T; t += gridDim.x * blockDim.x) {
    const float v = xr[t];
    const float s = sinf(v * a);
    yr[t] = v + inv * (s * s);
  }
}

// ---- estimator attention ----
#define FA_BM 64
#define FA_BN 64
#define FA_D 64
__global__ void __launch_bounds__(128, 2)
k_attn_simt(const float* __restrict__ Q, const float* __restrict__ K, const float* __restrict__ V,
            float* __restrict__ O, const int* __restrict__ lens, int T, int H, long sqb, long sqh, long sqt, long skb,
            long skh, long skt, long svb, long svh, long svt, long sob, long soh, long sot) {
  extern __shared__ __align__(16) float smem[];
  float(*sQ)[FA_D] = reinterpret_cast<float(*)[FA_D]>(smem);
  float(*sK)[FA_D + 4] = reinterpret_cast<float(*)[FA_D + 4]>(smem + FA_BM * FA_D);
  float(*sV)[FA_D] = reinterpret_cast<float(*)[FA_D]>(smem + FA_BM * FA_D + FA_BN * (FA_D + 4));
  const int tid = threadIdx.x;
  const int m0 = blockIdx.x * FA_BM;
  const int b = blockIdx.y / H, h = blockIdx.y % H;
  const int nk = lens[b];
  const float* q = Q + b * sqb + h * sqh;
  const float* k = K + b * skb + h * skh;
  const float* v = V + b * svb + h * svh;
  for (int i = tid; i < FA_BM * FA_D / 4; i += 128) {
    int r = i / (FA_D / 4), c4 = i % (FA_D / 4);
    float4 val = make_float4(0.f, 0.f, 0.f, 0.f);
    if (m0 + r < T) val = *reinterpret_cast<const float4*>(q + (long)(m0 + r) * sqt + c4 * 4);
    *reinterpret_cast<float4*>(&sQ[r][c4 * 4]) = val;
  }
  const int qr = tid / 8, kc = tid % 8;
  float m[4], l[4], acc[4][8];
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    m[i] = -INFINITY;
    l[i] = 0.f;
#pragma unroll
    for (int j = 0; j < 8; ++j) acc[i][j] = 0.f;
  }
  for (int n0 = 0; n0 < nk; n0 += FA_BN) {
    __syncthreads();
    for (int i = tid; i < FA_BN * FA_D / 4; i += 128) {
      int r = i / (FA_D / 4), c4 = i % (FA_D / 4);
      float4 kv = make_float4(0.f, 0.f, 0.f, 0.f), vv = kv;
      if (n0 + r < nk) {
        kv = *reinterpret_cast<const float4*>(k + (long)(n0 + r) * skt + c4 * 4);
        vv = *reinterpret_cast<const float4*>(v + (long)(n0 + r) * svt + c4 * 4);
      }
      *reinterpret_cast<float4*>(&sK[r][c4 * 4]) = kv;
      *reinterpret_cast<float4*>(&sV[r][c4 * 4]) = vv;
    }
    __syncthreads();
    float s[4][8];
#pragma unroll
    for (int i = 0; i < 4; ++i)
#pragma unroll
      for (int j = 0; j < 8; ++j) s[i][j] = 0.f;
#pragma unroll 4
    for (int d = 0; d < FA_D; d += 4) {
      float4 qa[4], kb[8];
#pragma unroll
      for (int i = 0; i < 4; ++i) qa[i] = *reinterpret_cast<const float4*>(&sQ[qr * 4 + i][d]);
#pragma unroll
      for (int j = 0; j < 8; ++j) kb[j] = *reinterpret_cast<const float4*>(&sK[kc + 8 * j][d]);
#pragma unroll
      for (int i = 0; i < 4; ++i)
#pragma unroll
        for (int j = 0; j < 8; ++j) {
          s[i][j] = fmaf(qa[i].x, kb[j].x, s[i][j]);
          s[i][j] = fmaf(qa[i].y, kb[j].y, s[i][j]);
          s[i][j] = fmaf(qa[i].z, kb[j].z, s[i][j]);
          s[i][j] = fmaf(qa[i].w, kb[j].w, s[i][j]);
        }
    }
    float p[4][8];
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      float mx = -INFINITY;
#pragma unroll
      for (int j = 0; j < 8; ++j) {
        float xx = (n0 + kc + 8 * j < nk) ? s[i][j] * 0.125f : -INFINITY;
        s[i][j] = xx;
        mx = fmaxf(mx, xx);
      }
#pragma unroll
      for (int o = 1; o < 8; o <<= 1) mx = fmaxf(mx, __shfl_xor_sync(0xffffffff, mx, o));
      float mn = fmaxf(m[i], mx);
      float alpha = expf(m[i] - mn);
      float sum = 0.f;
#pragma unroll
      for (int j = 0; j < 8; ++j) {
        p[i][j] = expf(s[i][j] - mn);
        sum += p[i][j];
      }
#pragma unroll
      for (int o = 1; o < 8; o <<= 1) sum += __shfl_xor_sync(0xffffffff, sum, o);
      l[i] = l[i] * alpha + sum;
      m[i] = mn;
#pragma unroll
      for (int j = 0; j < 8; ++j) acc[i][j] *= alpha;
    }
    __syncthreads();
#pragma unroll
    for (int i = 0; i < 4; ++i)
#pragma unroll
      for (int j = 0; j < 8; ++j) sK[qr * 4 + i][kc + 8 * j] = p[i][j];
    __syncthreads();
#pragma unroll 4
    for (int kk = 0; kk < FA_BN; kk += 4) {
      float4 pa[4];
#pragma unroll
      for (int i = 0; i < 4; ++i) pa[i] = *reinterpret_cast<const float4*>(&sK[qr * 4 + i][kk]);
#pragma unroll
      for (int t = 0; t < 4; ++t) {
        float4 v0 = *reinterpret_cast<const float4*>(&sV[kk + t][kc * 8]);
        float4 v1 = *reinterpret_cast<const float4*>(&sV[kk + t][kc * 8 + 4]);
#pragma unroll
        for (int i = 0; i < 4; ++i) {
          float pv = (t == 0) ? pa[i].x : (t == 1) ? pa[i].y : (t == 2) ? pa[i].z : pa[i].w;
          acc[i][0] = fmaf(pv, v0.x, acc[i][0]);
          acc[i][1] = fmaf(pv, v0.y, acc[i][1]);
          acc[i][2] = fmaf(pv, v0.z, acc[i][2]);
          acc[i][3] = fmaf(pv, v0.w, acc[i][3]);
          acc[i][4] = fmaf(pv, v1.x, acc[i][4]);
          acc[i][5] = fmaf(pv, v1.y, acc[i][5]);
          acc[i][6] = fmaf(pv, v1.z, acc[i][6]);
          acc[i][7] = fmaf(pv, v1.w, acc[i][7]);
        }
      }
    }
  }
  float* o = O + b * sob + h * soh;
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    int r = m0 + qr * 4 + i;
    if (r < T) {
      float inv = 1.f / l[i];
      float4 o0 = make_float4(acc[i][0] * inv, acc[i][1] * inv, acc[i][2] * inv, acc[i][3] * inv);
      float4 o1 = make_float4(acc[i][4] * inv, acc[i][5] * inv, acc[i][6] * inv, acc[i][7] * inv);
      *reinterpret_cast<float4*>(o + (long)r * sot + kc * 8) = o0;
      *reinterpret_cast<float4*>(o + (long)r * sot + kc * 8 + 4) = o1;
    }
  }
}

// one block (256 threads) per (h, i) score row
__global__ void k_relpos_softmax(float* __restrict__ ac, const float* __restrict__ bd, int T, int ldbd, int len,
                                 float scale) {
  __shared__ float red[32];
  const int i = blockIdx.x, h = blockIdx.y;
  float* row = ac + ((size_t)h * T + i) * T;
  const float* brow = bd + ((size_t)h * T + i) * ldbd;
  float mx = -INFINITY;
  for (int j = threadIdx.x; j < T; j += blockDim.x) {
    float s = j < len ? (row[j] + brow[T - 1 - i + j]) * scale : -INFINITY;
    row[j] = s;
    mx = fmaxf(mx, s);
  }
  for (int m = 16; m; m >>= 1) mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, m));
  if ((threadIdx.x & 31) == 0) red[threadIdx.x >> 5] = mx;
  __syncthreads();
  mx = red[0];
  for (int w = 1; w < (int)(blockDim.x >> 5); ++w) mx = fmaxf(mx, red[w]);
  __syncthreads();
  float sum = 0.f;
  for (int j = threadIdx.x; j < T; j += blockDim.x) {
    const float e = j < len ? expf(row[j] - mx) : 0.f;
    row[j] = e;
    sum += e;
  }
  for (int m = 16; m; m >>= 1) sum += __shfl_xor_sync(0xffffffffu, sum, m);
  if ((threadIdx.x & 31) == 0) red[threadIdx.x >> 5] = sum;
  __syncthreads();
  sum = 0.f;
  for (int w = 0; w < (int)(blockDim.x >> 5); ++w) sum += red[w];
  for (int j = threadIdx.x; j < T; j += blockDim.x) row[j] = row[j] / sum;
}

// Philox4x32-10 (counter-based; per element counter, so draws do not depend on launch geometry)
__device__ __forceinline__ uint4 philox(uint4 c, uint2 k) {
#pragma unroll
  for (int r = 0; r < 10; ++r) {
    const unsigned long long p0 = (unsigned long long)0xD2511F53u * c.x;
    const unsigned long long p1 = (unsigned long long)0xCD9E8D57u * c.z;
    c = make_uint4((uint32_t)(p1 >> 32) ^ c.y ^ k.x, (uint32_t)p1, (uint32_t)(p0 >> 32) ^ c.w ^ k.y, (uint32_t)p0);
    k.x += 0x9E3779B9u;
    k.y += 0xBB67AE85u;
  }
  return c;
}
__global__ void k_normal(float* x, size_t n, uint64_t seed, uint64_t off) {
  for (size_t i = blockIdx.x * (size_t)blockDim.x + threadIdx.x; i < n; i += (size_t)gridDim.x * blockDim.x) {
    const uint64_t ctr = off + i;
    const uint4 r = philox(make_uint4((uint32_t)ctr, (uint32_t)(ctr >> 32), 0x6e6f726du, 0u),
                           make_uint2((uint32_t)seed, (uint32_t)(seed >> 32)));
    const float u1 = ((float)(r.x >> 8) + 1.0f) * (1.0f / 16777217.0f);  // (0, 1]
    const float u2 = (float)(r.y >> 8) * (1.0f / 16777216.0f);
    x[i] = sqrtf(-2.0f * logf(u1)) * cospif(2.0f * u2);
  }
}
__global__ void k_uniform(float* x, size_t n, uint64_t seed, uint64_t off) {
  for (size_t i = blockIdx.x * (size_t)blockDim.x + threadIdx.x; i < n; i += (size_t)gridDim.x * blockDim.x) {
    const uint64_t ctr = off + i;
    const uint4 r = philox(make_uint4((uint32_t)ctr, (uint32_t)(ctr >> 32), 0x756e6966u, 0u),
                           make_uint2((uint32_t)seed, (uint32_t)(seed >> 32)));
    x[i] = (float)(r.x >> 8) * (1.0f / 16777216.0f);
  }
}

}  // namespace

void linear(Gpu& g, const float* x, int M, int K, const float* W, int N, const float* bias, float* y, Act act,
            float slope, int ldx, int ldy) {
  if (M <= 0) return;
  if (ldx < 0) ldx = K;
  if (ldy < 0) ldy = N;
  const float one = 1.f, zero = 0.f;
  TB_CUBLAS(cublasSgemm(g.blas, CUBLAS_OP_T, CUBLAS_OP_N, N, M, K, &one, W, K, x, ldx, &zero, y, ldy));
  if (bias || act != ACT_NONE)
    k_bias_act<<<blocks_for((size_t)M * N), kThreads, 0, g.st>>>(y, M, N, ldy, bias, act, slope);
}

void linear_residual(Gpu& g, const float* x, int M, int K, const float* W, int N, const float* bias, float* y) {
  // tmp = x W^T ; y = (tmp + bias) + y   (reference order: Linear output, then the residual add)
  static thread_local DBuf tmp;
  float* t = tmp.get((size_t)M * N);
  const float one = 1.f, zero = 0.f;
  TB_CUBLAS(cublasSgemm(g.blas, CUBLAS_OP_T, CUBLAS_OP_N, N, M, K, &one, W, K, x, K, &zero, t, N));
  k_bias_residual<<<blocks_for((size_t)M * N), kThreads, 0, g.st>>>(y, t, bias, M, N);
}

void bias_act(cudaStream_t st, float* y, int M, int N, int ldy, const float* bias, Act act, float slope) {
  k_bias_act<<<blocks_for((size_t)M * N), kThreads, 0, st>>>(y, M, N, ldy, bias, act, slope);
}

void layernorm_rows(cudaStream_t st, const float* x, float* y, int M, int C, const float* g, const float* b, float eps) {
  const int warps_per_block = 8;
  const int grid = (M + warps_per_block - 1) / warps_per_block;
  switch (C) {
    case 256: k_layernorm_rows<8><<<grid, 256, 0, st>>>(x, y, M, C, g, b, eps); break;
    case 512: k_layernorm_rows<16><<<grid, 256, 0, st>>>(x, y, M, C, g, b, eps); break;
    case 1024: k_layernorm_rows<32><<<grid, 256, 0, st>>>(x, y, M, C, g, b, eps); break;
    default: throw Error("layernorm_rows: unsupported C " + std::to_string(C));
  }
}

void ln_ch_mish_mask(cudaStream_t st, const float* x, float* y, int B, int C, int T, const float* g, const float* b,
                     float eps, const int* lens) {
  dim3 grid((T + 31) / 32, B), block(32, 8);
  k_ln_ch_mish_mask<<<grid, block, 0, st>>>(x, y, C, T, g, b, eps, lens);
}

void transpose_bct_btc(cudaStream_t st, const float* x, float* y, int B, int C, int T) {
  dim3 grid((T + 31) / 32, (C + 31) / 32, B), block(32, 8);
  k_transpose<<<grid, block, 0, st>>>(x, y, C, T);
}
void transpose_btc_bct(cudaStream_t st, const float* x, float* y, int B, int T, int C) {
  dim3 grid((C + 31) / 32, (T + 31) / 32, B), block(32, 8);
  k_transpose<<<grid, block, 0, st>>>(x, y, T, C);
}
void mask_bct(cudaStream_t st, float* x, int B, int C, int T, const int* lens) {
  const size_t n = (size_t)B * C * T;
  k_mask_bct<<<blocks_for(n), kThreads, 0, st>>>(x, C, T, lens, n);
}
void mask_btc(cudaStream_t st, float* x, int B, int T, int C, const int* lens) {
  const size_t n = (size_t)B * C * T;
  k_mask_btc<<<blocks_for(n), kThreads, 0, st>>>(x, T, C, lens, n);
}
void add_inplace(cudaStream_t st, float* y, const float* x, size_t n) { k_add<<<blocks_for(n), kThreads, 0, st>>>(y, x, n); }
void axpy_inplace(cudaStream_t st, float* y, const float* x, float a, size_t n) {
  k_axpy<<<blocks_for(n), kThreads, 0, st>>>(y, x, a, n);
}
void scale_inplace(cudaStream_t st, float* y, float a, size_t n) { k_scale<<<blocks_for(n), kThreads, 0, st>>>(y, a, n); }
void add_channel_bias(cudaStream_t st, float* x, const float* cb, int B, int C, int T) {
  const size_t n = (size_t)B * C * T;
  k_chan_bias<<<blocks_for(n), kThreads, 0, st>>>(x, cb, C, T, n);
}
void act_inplace(cudaStream_t st, float* y, size_t n, Act act, float slope) {
  k_act<<<blocks_for(n), kThreads, 0, st>>>(y, n, act, slope);
}
void snake(cudaStream_t st, const float* x, float* y, const float* alpha, int C, int T) {
  dim3 grid((T + 255) / 256 > 64 ? 64 : (T + 255) / 256, C);
  k_snake<<<grid, 256, 0, st>>>(x, y, alpha, C, T);
}

void attn_simt(cudaStream_t st, const float* q, const float* k, const float* v, float* o, const int* lens, int B,
               int H, int T, long sqb, long sqh, long sqt, long skb, long skh, long skt, long svb, long svh, long svt,
               long sob, long soh, long sot) {
  static bool configured = false;
  const int smem = (FA_BM * FA_D + FA_BN * (FA_D + 4) + FA_BN * FA_D) * sizeof(float);
  if (!configured) {
    TB_CUDA(cudaFuncSetAttribute(k_attn_simt, cudaFuncAttributeMaxDynamicSharedMemorySize, smem));
    configured = true;
  }
  dim3 grid((T + FA_BM - 1) / FA_BM, B * H);
  k_attn_simt<<<grid, 128, smem, st>>>(q, k, v, o, lens, T, H, sqb, sqh, sqt, skb, skh, skt, svb, svh, svt, sob, soh,
                                       sot);
}

void relpos_softmax(cudaStream_t st, float* ac, const float* bd, int H, int T, int ldbd, int len, float scale) {
  dim3 grid(T, H);
  k_relpos_softmax<<<grid, 256, 0, st>>>(ac, bd, T, ldbd, len, scale);
}

void normal_fill(cudaStream_t st, float* x, size_t n, uint64_t seed, uint64_t offset) {
  k_normal<<<blocks_for(n), kThreads, 0, st>>>(x, n, seed, offset);
}
void uniform_fill(cudaStream_t st, float* x, size_t n, uint64_t seed, uint64_t offset) {
  k_uniform<<<blocks_for(n), kThreads, 0, st>>>(x, n, seed, offset);
}

// ---------------- cuDNN convolution ----------------
int Conv::out_len(const ConvSpec& s, int T) {
  if (s.transposed) return (T - 1) * s.stride - 2 * s.pad + s.dil * (s.k - 1) + 1;
  return (T + 2 * s.pad - s.dil * (s.k - 1) - 1) / s.stride + 1;
}

Conv::~Conv() {
  for (auto& kv : plans_) {
    cudnnDestroyTensorDescriptor(kv.second.xd);
    cudnnDestroyTensorDescriptor(kv.second.yd);
    cudnnDestroyTensorDescriptor(kv.second.bd);
    cudnnDestroyFilterDescriptor(kv.second.wd);
    cudnnDestroyConvolutionDescriptor(kv.second.cd);
  }
}

void Conv::run(Gpu& g, const ConvSpec& s, const float* w, const float* bias, const float* x, int N, int T, float* y) {
  auto key = std::make_tuple(s.cin, s.cout, s.k, s.stride, s.pad, s.dil, (int)s.transposed, N, T);
  auto it = plans_.find(key);
  if (it == plans_.end()) {
    Plan p{};
    TB_CUDNN(cudnnCreateTensorDescriptor(&p.xd));
    TB_CUDNN(cudnnCreateTensorDescriptor(&p.yd));
    TB_CUDNN(cudnnCreateTensorDescriptor(&p.bd));
    TB_CUDNN(cudnnCreateFilterDescriptor(&p.wd));
    TB_CUDNN(cudnnCreateConvolutionDescriptor(&p.cd));
    TB_CUDNN(cudnnSetConvolution2dDescriptor(p.cd, 0, s.pad, 1, s.stride, 1, s.dil, CUDNN_CROSS_CORRELATION,
                                             CUDNN_DATA_FLOAT));
    TB_CUDNN(cudnnSetConvolutionMathType(p.cd, CUDNN_FMA_MATH));
    p.tout = out_len(s, T);
    TB_CUDNN(cudnnSetTensor4dDescriptor(p.bd, CUDNN_TENSOR_NCHW, CUDNN_DATA_FLOAT, 1, s.cout, 1, 1));
    if (!s.transposed) {
      TB_CUDNN(cudnnSetTensor4dDescriptor(p.xd, CUDNN_TENSOR_NCHW, CUDNN_DATA_FLOAT, N, s.cin, 1, T));
      TB_CUDNN(cudnnSetFilter4dDescriptor(p.wd, CUDNN_DATA_FLOAT, CUDNN_TENSOR_NCHW, s.cout, s.cin, 1, s.k));
      int n, c, h, wd;
      TB_CUDNN(cudnnGetConvolution2dForwardOutputDim(p.cd, p.xd, p.wd, &n, &c, &h, &wd));
      TB_CHECK(wd == p.tout && c == s.cout, "conv output shape mismatch");
      TB_CUDNN(cudnnSetTensor4dDescriptor(p.yd, CUDNN_TENSOR_NCHW, CUDNN_DATA_FLOAT, N, s.cout, 1, p.tout));
      // One fixed algorithm (implicit precomputed GEMM, FMA math) when supported: batch-invariant and no
      // per-shape autotuning; otherwise the heuristic's first FMA-math choice.
      size_t ws = 0;
      if (cudnnGetConvolutionForwardWorkspaceSize(g.dnn, p.xd, p.wd, p.cd, p.yd,
                                                  CUDNN_CONVOLUTION_FWD_ALGO_IMPLICIT_PRECOMP_GEMM, &ws) ==
          CUDNN_STATUS_SUCCESS) {
        p.algo = CUDNN_CONVOLUTION_FWD_ALGO_IMPLICIT_PRECOMP_GEMM;
        p.ws = ws;
      } else {
        cudnnConvolutionFwdAlgoPerf_t perf[8];
        int got = 0;
        TB_CUDNN(cudnnGetConvolutionForwardAlgorithm_v7(g.dnn, p.xd, p.wd, p.cd, p.yd, 8, &got, perf));
        int pick = -1;
        for (int i = 0; i < got; ++i)
          if (perf[i].status == CUDNN_STATUS_SUCCESS && perf[i].mathType == CUDNN_FMA_MATH) { pick = i; break; }
        TB_CHECK(pick >= 0, "no FMA-math cuDNN forward algorithm");
        p.algo = perf[pick].algo;
        p.ws = perf[pick].memory;
      }
    } else {
      // ConvTranspose1d = backward-data of the conv cout -> cin. Filter [cin(K), cout(C), 1, k].
      TB_CUDNN(cudnnSetTensor4dDescriptor(p.xd, CUDNN_TENSOR_NCHW, CUDNN_DATA_FLOAT, N, s.cin, 1, T));   // dy
      TB_CUDNN(cudnnSetFilter4dDescriptor(p.wd, CUDNN_DATA_FLOAT, CUDNN_TENSOR_NCHW, s.cin, s.cout, 1, s.k));
      TB_CUDNN(cudnnSetTensor4dDescriptor(p.yd, CUDNN_TENSOR_NCHW, CUDNN_DATA_FLOAT, N, s.cout, 1, p.tout));  // dx
      cudnnConvolutionBwdDataAlgoPerf_t perf[8];
      int got = 0;
      TB_CUDNN(cudnnGetConvolutionBackwardDataAlgorithm_v7(g.dnn, p.wd, p.xd, p.cd, p.yd, 8, &got, perf));
      int pick = -1;
      for (int i = 0; i < got; ++i)
        if (perf[i].status == CUDNN_STATUS_SUCCESS && perf[i].mathType == CUDNN_FMA_MATH &&
            perf[i].determinism == CUDNN_DETERMINISTIC) { pick = i; break; }
      TB_CHECK(pick >= 0, "no deterministic FMA-math cuDNN backward-data algorithm");
      p.algo = perf[pick].algo;
      p.ws = perf[pick].memory;
    }
    it = plans_.emplace(key, p).first;
  }
  Plan& p = it->second;
  void* ws = p.ws ? ws_.get((p.ws + 3) / 4) : nullptr;
  const float one = 1.f, zero = 0.f;
  if (!s.transposed)
    TB_CUDNN(cudnnConvolutionForward(g.dnn, &one, p.xd, x, p.wd, w, p.cd, (cudnnConvolutionFwdAlgo_t)p.algo, ws, p.ws,
                                     &zero, p.yd, y));
  else
    TB_CUDNN(cudnnConvolutionBackwardData(g.dnn, &one, p.wd, w, p.xd, x, p.cd, (cudnnConvolutionBwdDataAlgo_t)p.algo,
                                          ws, p.ws, &zero, p.yd, y));
  if (bias) {
    const size_t n = (size_t)N * s.cout * p.tout;
    k_conv_bias<<<blocks_for(n), kThreads, 0, g.st>>>(y, bias, s.cout, p.tout, n);
  }
}

}  // namespace turbo

namespace turbo {
namespace {
__global__ void k_pad_mask(const float* __restrict__ x, float* __restrict__ y, int C, int T, int left, int right,
                           const int* __restrict__ lens, size_t total) {
  const int To = T + left + right;
  for (size_t i = blockIdx.x * (size_t)blockDim.x + threadIdx.x; i < total; i += (size_t)gridDim.x * blockDim.x) {
    const int to = (int)(i % To);
    const size_t bc = i / To;
    const int b = (int)(bc / C);
    const int t = to - left;
    float v = 0.f;
    if (t >= 0 && t < T && (!lens || t < lens[b])) v = x[bc * T + t];
    y[i] = v;
  }
}
__global__ void k_embed_rows(const int* __restrict__ tok, const float* __restrict__ table, float* __restrict__ y, int T,
                             int D, const int* __restrict__ lens, size_t total) {
  for (size_t i = blockIdx.x * (size_t)blockDim.x + threadIdx.x; i < total; i += (size_t)gridDim.x * blockDim.x) {
    const size_t row = i / D;
    const int d = (int)(i % D);
    const int b = (int)(row / T), t = (int)(row % T);
    y[i] = (!lens || t < lens[b]) ? table[(size_t)tok[row] * D + d] : 0.f;
  }
}
__global__ void k_up2_pad(const float* __restrict__ x, float* __restrict__ y, int T, int left, size_t total) {
  const int To = 2 * T + left;
  for (size_t i = blockIdx.x * (size_t)blockDim.x + threadIdx.x; i < total; i += (size_t)gridDim.x * blockDim.x) {
    const int to = (int)(i % To);
    const size_t bc = i / To;
    const int t = to - left;
    y[i] = t >= 0 ? x[bc * T + t / 2] : 0.f;
  }
}
__global__ void k_concat_xmsc(const float* __restrict__ x, const float* __restrict__ mu, const float* __restrict__ spk,
                              const float* __restrict__ cond, float* __restrict__ y, int T, size_t total) {
  for (size_t i = blockIdx.x * (size_t)blockDim.x + threadIdx.x; i < total; i += (size_t)gridDim.x * blockDim.x) {
    const int t = (int)(i % T);
    const int c = (int)((i / T) % 320);
    const int b = (int)(i / ((size_t)320 * T));
    const int part = c / 80, cc = c % 80;
    const size_t src = ((size_t)b * 80 + cc) * T + t;
    float v;
    if (part == 0) v = x[src];
    else if (part == 1) v = mu[src];
    else if (part == 2) v = spk[(size_t)b * 80 + cc];
    else v = cond[src];
    y[i] = v;
  }
}
__global__ void k_concat2(const float* __restrict__ a, const float* __restrict__ bsrc, float* __restrict__ y, int C,
                          int T, size_t total) {
  for (size_t i = blockIdx.x * (size_t)blockDim.x + threadIdx.x; i < total; i += (size_t)gridDim.x * blockDim.x) {
    const int t = (int)(i % T);
    const int c = (int)((i / T) % (2 * C));
    const int b = (int)(i / ((size_t)2 * C * T));
    y[i] = c < C ? a[((size_t)b * C + c) * T + t] : bsrc[((size_t)b * C + (c - C)) * T + t];
  }
}
__global__ void k_head_bias(const float* __restrict__ q, const float* __restrict__ bias, float* __restrict__ y, int T,
                            int HD, int ldq, size_t total) {
  for (size_t i = blockIdx.x * (size_t)blockDim.x + threadIdx.x; i < total; i += (size_t)gridDim.x * blockDim.x) {
    const int t = (int)(i / HD), c = (int)(i % HD);
    y[i] = q[(size_t)t * ldq + c] + bias[c];
  }
}
inline int nb(size_t n) {
  size_t b = (n + 255) / 256;
  return (int)(b > 65535u * 8u ? 65535u * 8u : b);
}
}  // namespace

void gemm_rm(Gpu& g, bool ta, bool tb, int M, int N, int K, const float* A, int lda, long long sA, const float* B,
             int ldb, long long sB, float* C, int ldc, long long sC, int batch, float beta) {
  const float one = 1.f;
  TB_CUBLAS(cublasSgemmStridedBatched(g.blas, tb ? CUBLAS_OP_T : CUBLAS_OP_N, ta ? CUBLAS_OP_T : CUBLAS_OP_N, N, M, K,
                                      &one, B, ldb, sB, A, lda, sA, &beta, C, ldc, sC, batch));
}
void pad_mask_bct(cudaStream_t st, const float* x, float* y, int B, int C, int T, int left, int right, const int* lens) {
  const size_t n = (size_t)B * C * (T + left + right);
  k_pad_mask<<<nb(n), 256, 0, st>>>(x, y, C, T, left, right, lens, n);
}
void embed_rows(cudaStream_t st, const int* tok, const float* table, float* y, int B, int T, int D, const int* lens) {
  const size_t n = (size_t)B * T * D;
  k_embed_rows<<<nb(n), 256, 0, st>>>(tok, table, y, T, D, lens, n);
}
void upsample2_pad_bct(cudaStream_t st, const float* x, float* y, int B, int C, int T, int left) {
  const size_t n = (size_t)B * C * (2 * T + left);
  k_up2_pad<<<nb(n), 256, 0, st>>>(x, y, T, left, n);
}
void concat_xmsc(cudaStream_t st, const float* x, const float* mu, const float* spk, const float* cond, float* y,
                 int B, int T) {
  const size_t n = (size_t)B * 320 * T;
  k_concat_xmsc<<<nb(n), 256, 0, st>>>(x, mu, spk, cond, y, T, n);
}
void concat2_bct(cudaStream_t st, const float* a, const float* b, float* y, int B, int C, int T) {
  const size_t n = (size_t)B * 2 * C * T;
  k_concat2<<<nb(n), 256, 0, st>>>(a, b, y, C, T, n);
}
void add_head_bias(cudaStream_t st, const float* q, const float* bias, float* y, int T, int H, int ldq) {
  const size_t n = (size_t)T * H * 64;
  k_head_bias<<<nb(n), 256, 0, st>>>(q, bias, y, T, H * 64, ldq, n);
}
}  // namespace turbo

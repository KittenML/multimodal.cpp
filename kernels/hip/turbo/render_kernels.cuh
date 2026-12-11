// Chatterbox Turbo S3Gen render kernels (UpsampleConformerEncoder, meanflow ConditionalDecoder, HiFT), FP32.
//
// X tier: every op is FP32 like the reference (no TF32, no bf16, no fast-math; build with -ffp-contract=off so
// a*b+c is never fused unless written as fmaf). The GEMMs (linear layers, im2col convs, attention matmuls) run in
// rocBLAS SGEMM with atomics disabled; everything else is here. Each request renders alone on its worker's
// stream, so a request's bytes never depend on other requests (batch invariance by construction).
//
// Layouts: encoder/estimator activations are time-major [T][C] (a linear layer is one GEMM with M = T);
// HiFT activations are channel-major [C][L] (the conv layout of the core vck conv family).
#pragma once
#include <stdint.h>
#if defined(MM_HIP)
#include <hip/hip_fp16.h>
#else
#include <cuda_fp16.h>
#endif

#if defined(MM_HIP)
#define VCR_SHFL_XOR(v, m) __shfl_xor((v), (m), 32)
#else
#define VCR_SHFL_XOR(v, m) __shfl_xor_sync(0xffffffffu, (v), (m), 32)
#endif

namespace vcr {

// GGUF Q8_0 blocks {f16 d; int8 q[32]} -> FP32 d * q (one rounding: the host dequantiser's value). n = elements.
__global__ void k_dequant_q8(const uint8_t* __restrict__ q, long long n, float* __restrict__ out) {
  const long long i = (long long)blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= n) return;
  const uint8_t* blk = q + (i >> 5) * 34;
  out[i] = __half2float(__ushort_as_half(*reinterpret_cast<const unsigned short*>(blk))) * (float)(signed char)blk[2 + (i & 31)];
}

enum Act { ACT_NONE = 0, ACT_GELU = 1, ACT_SILU = 2, ACT_LEAKY = 3, ACT_ELU = 4, ACT_MISH = 5, ACT_ABS = 6 };

__device__ __forceinline__ float act_apply(float v, int act, float slope) {
  switch (act) {
    case ACT_GELU: return v * 0.5f * (1.0f + erff(v * 0.70710678118654752440f));  // torch gelu (erf)
    case ACT_SILU: return v / (1.0f + expf(-v));                                   // torch silu
    case ACT_LEAKY: return v > 0.f ? v : v * slope;
    case ACT_ELU: return v > 0.f ? v : expm1f(v);                                   // alpha 1
    case ACT_MISH: return v * tanhf(log1pf(expf(v)));                               // torch mish
    case ACT_ABS: return fabsf(v);
    default: return v;
  }
}

// y[m][n] = act(y[m][n] + bias[n]) (+ res[m][n]). The GEMM wrote y = x W^T; this is the Linear epilogue in the
// reference's order: (acc + bias), activation, then the residual add of the block.
__global__ void k_epilogue(float* __restrict__ y, int M, int N, int ldy, const float* __restrict__ bias, int act,
                           float slope, const float* __restrict__ res, int ldr) {
  const long long i = (long long)blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= (long long)M * N) return;
  const int m = (int)(i / N), n = (int)(i % N);
  float v = y[(size_t)m * ldy + n];
  if (bias) v = v + bias[n];
  v = act_apply(v, act, slope);
  if (res) v = v + res[(size_t)m * ldr + n];
  y[(size_t)m * ldy + n] = v;
}

// out[m][n] = act(y[m][n] + bias[n]) (+ res[m][n]): the Linear epilogue written to a separate output (in-place safe
// when out == y).
__global__ void k_epilogue2(const float* __restrict__ y, int M, int N, int ldy, const float* __restrict__ bias, int act,
                            float slope, const float* __restrict__ res, int ldr, float* out, int ldo) {
  const long long i = (long long)blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= (long long)M * N) return;
  const int m = (int)(i / N), n = (int)(i % N);
  float v = y[(size_t)m * ldy + n];
  if (bias) v = v + bias[n];
  v = act_apply(v, act, slope);
  if (res) v = v + res[(size_t)m * ldr + n];
  out[(size_t)m * ldo + n] = v;
}

// ReflectionPad1d((1, 0)) after the last ConvTranspose wrote columns 1..: column 0 = column 2.
__global__ void k_fix_reflect(float* y, int C, int Lo) {
  const int c = blockIdx.x * blockDim.x + threadIdx.x;
  if (c < C) y[(size_t)c * Lo] = y[(size_t)c * Lo + 2];
}

// Fixed-order block sum over 256 threads (8 waves of 32): deterministic.
__device__ __forceinline__ float block_sum256(float v, float* red) {
#pragma unroll
  for (int o = 16; o > 0; o >>= 1) v += VCR_SHFL_XOR(v, o);
  const int w = threadIdx.x >> 5, l = threadIdx.x & 31;
  __syncthreads();
  if (l == 0) red[w] = v;
  __syncthreads();
  float s = 0.f;
#pragma unroll
  for (int i = 0; i < 8; ++i) s += red[i];
  return s;
}

// LayerNorm over C per row (two-pass mean / biased variance, as torch), then optional activation (mish for the
// estimator's CausalBlock1D) and an optional broadcast add (the resnet time projection: h = mish(LN) + tv).
// 256 threads per row, C <= 2048.
__global__ void __launch_bounds__(256) k_layernorm(const float* __restrict__ x, int ldx, int C,
                                                   const float* __restrict__ w, const float* __restrict__ b, float eps,
                                                   float* __restrict__ y, int ldy, int act,
                                                   const float* __restrict__ addv) {
  __shared__ float red[8];
  const int row = blockIdx.x;
  const float* xr = x + (size_t)row * ldx;
  float v[8];
  int n = 0;
  float s = 0.f;
  for (int c = threadIdx.x; c < C; c += 256) { v[n] = xr[c]; s += v[n]; ++n; }
  const float mean = block_sum256(s, red) / (float)C;
  float q = 0.f;
  for (int i = 0; i < n; ++i) { const float d = v[i] - mean; q += d * d; }
  const float var = block_sum256(q, red) / (float)C;
  const float rstd = 1.0f / sqrtf(var + eps);
  float* yr = y + (size_t)row * ldy;
  n = 0;
  for (int c = threadIdx.x; c < C; c += 256, ++n) {
    float o = (v[n] - mean) * rstd * w[c] + b[c];
    if (act) o = act_apply(o, act, 0.f);
    if (addv) o = o + addv[c];
    yr[c] = o;
  }
}

// In-place row softmax (max-subtracted, as torch), one block of 256 per row.
__global__ void __launch_bounds__(256) k_softmax(float* __restrict__ S, int n) {
  __shared__ float red[8];
  float* r = S + (size_t)blockIdx.x * n;
  float mx = -INFINITY;
  for (int j = threadIdx.x; j < n; j += 256) mx = fmaxf(mx, r[j]);
#pragma unroll
  for (int o = 16; o > 0; o >>= 1) mx = fmaxf(mx, VCR_SHFL_XOR(mx, o));
  const int w = threadIdx.x >> 5, l = threadIdx.x & 31;
  if (l == 0) red[w] = mx;
  __syncthreads();
  mx = red[0];
#pragma unroll
  for (int i = 1; i < 8; ++i) mx = fmaxf(mx, red[i]);
  float s = 0.f;
  for (int j = threadIdx.x; j < n; j += 256) { const float e = expf(r[j] - mx); r[j] = e; s += e; }
  const float tot = block_sum256(s, red);
  for (int j = threadIdx.x; j < n; j += 256) r[j] = r[j] / tot;
}

// Rel-pos attention scores (espnet RelPositionMultiHeadedAttention): S[h][i][j] = (AC[h][i][j] + BD[h][i][T-1-i+j]) / 8
// (rel_shift of matrix_bd; / sqrt(d_k) with d_k = 64). AC is S on entry.
__global__ void k_relpos_combine(float* __restrict__ S, const float* __restrict__ BD, int H, int T) {
  const long long i = (long long)blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= (long long)H * T * T) return;
  const int h = (int)(i / ((long long)T * T));
  const int r = (int)((i / T) % T), j = (int)(i % T);
  const float bd = BD[((size_t)h * T + r) * (2 * T - 1) + (T - 1 - r + j)];
  S[i] = (S[i] + bd) / 8.0f;
}

// qu = q + pos_bias_u, qv = q + pos_bias_v (per head, flattened [512]).
__global__ void k_posbias(const float* __restrict__ qkv, int T, int ldq, const float* __restrict__ u,
                          const float* __restrict__ v, float* __restrict__ qu, float* __restrict__ qv) {
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= T * 512) return;
  const int t = i / 512, c = i % 512;
  const float q = qkv[(size_t)t * ldq + c];
  qu[i] = q + u[c];
  qv[i] = q + v[c];
}

// Time-major im2col: col[t][k*C + c] = xin(t + k*dil - padl)[c], where xin(p) = x[p / up] for 0 <= p < T*up
// (up = 2 is the encoder's nearest x2 upsample before its conv), else 0.
__global__ void k_im2col(const float* __restrict__ x, int T, int C, int ldx, int K, int dil, int padl, int up,
                         int Tout, float* __restrict__ col) {
  const long long i = (long long)blockIdx.x * blockDim.x + threadIdx.x;
  const long long KC = (long long)K * C;
  if (i >= (long long)Tout * KC) return;
  const int t = (int)(i / KC);
  const int kc = (int)(i % KC);
  const int k = kc / C, c = kc % C;
  const int p = t + k * dil - padl;
  float v = 0.f;
  if (p >= 0 && p < T * up) v = x[(size_t)(p / up) * ldx + c];
  col[i] = v;
}

__global__ void k_gather_rows(const int* __restrict__ ids, int n, const float* __restrict__ table, int C,
                              float* __restrict__ out) {
  const long long i = (long long)blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= (long long)n * C) return;
  const int r = (int)(i / C), c = (int)(i % C);
  out[i] = table[(size_t)ids[r] * C + c];
}

__global__ void k_scale(float* __restrict__ x, long long n, float s) {
  const long long i = (long long)blockIdx.x * blockDim.x + threadIdx.x;
  if (i < n) x[i] = x[i] * s;
}

__global__ void k_add(float* __restrict__ y, const float* __restrict__ x, long long n) {
  const long long i = (long long)blockIdx.x * blockDim.x + threadIdx.x;
  if (i < n) y[i] = y[i] + x[i];
}

// Estimator input [T][320] = [x | mu | spks | cond], cond = prompt mel for t < Tp else 0.
__global__ void k_est_input(const float* __restrict__ x, const float* __restrict__ mu, const float* __restrict__ spks,
                            const float* __restrict__ pfeat, int T, int Tp, float* __restrict__ X) {
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= T * 320) return;
  const int t = i / 320, c = i % 320;
  float v;
  if (c < 80) v = x[t * 80 + c];
  else if (c < 160) v = mu[t * 80 + c - 80];
  else if (c < 240) v = spks[c - 160];
  else v = t < Tp ? pfeat[t * 80 + c - 240] : 0.f;
  X[i] = v;
}

// [T][a] ++ [T][b] -> [T][a+b]
__global__ void k_concat(const float* __restrict__ A, int a, const float* __restrict__ B, int b, int T,
                         float* __restrict__ out) {
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  const int w = a + b;
  if (i >= T * w) return;
  const int t = i / w, c = i % w;
  out[i] = c < a ? A[t * a + c] : B[t * b + c - a];
}

// Euler update x = x + dt * d (two roundings, as torch: the product, then the sum).
__global__ void k_euler(float* __restrict__ x, const float* __restrict__ d, float dt, int n) {
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < n) {
    const float p = __fmul_rn(dt, d[i]);
    x[i] = __fadd_rn(x[i], p);
  }
}

// out[c][r] = in[r][c]
__global__ void k_transpose(const float* __restrict__ in, int R, int C, float* __restrict__ out, int ldo) {
  const long long i = (long long)blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= (long long)R * C) return;
  const int r = (int)(i / C), c = (int)(i % C);
  out[(size_t)c * ldo + r] = in[i];
}

// ---- fused FP32 attention for the estimator (online softmax, no T x T score matrix in memory) ----
// Port of turbo-cuda's SIMT kernel (models/turbo/cuda/ops.cu k_attn_simt; same tiling): 64 queries x 64 keys per
// tile, head dim 64, 128 threads; thread (qr = tid/8, kc = tid%8) owns 4 query rows x 8 key columns of a tile and
// 4 rows x 8 output dims. qkv is the [T][1536] buffer (q | k | v, 8 heads x 64), out is [T][512]. scale 1/8.
#define VCR_FA_BM 64
#define VCR_FA_BN 64
#define VCR_FA_D 64
constexpr int kFaSmemFloats = VCR_FA_BM * VCR_FA_D + VCR_FA_BN * (VCR_FA_D + 4) + VCR_FA_BN * VCR_FA_D;
__global__ void __launch_bounds__(128) k_attn_fused(const float* __restrict__ qkv, int T, float* __restrict__ out) {
  extern __shared__ __align__(16) float fa_smem[];
  float(*sQ)[VCR_FA_D] = reinterpret_cast<float(*)[VCR_FA_D]>(fa_smem);
  float(*sK)[VCR_FA_D + 4] = reinterpret_cast<float(*)[VCR_FA_D + 4]>(fa_smem + VCR_FA_BM * VCR_FA_D);
  float(*sV)[VCR_FA_D] = reinterpret_cast<float(*)[VCR_FA_D]>(fa_smem + VCR_FA_BM * VCR_FA_D + VCR_FA_BN * (VCR_FA_D + 4));
  const int tid = threadIdx.x;
  const int m0 = blockIdx.x * VCR_FA_BM;
  const int h = blockIdx.y;
  const float* q = qkv + h * 64;
  const float* k = qkv + 512 + h * 64;
  const float* v = qkv + 1024 + h * 64;
  for (int i = tid; i < VCR_FA_BM * VCR_FA_D / 4; i += 128) {
    const int r = i / (VCR_FA_D / 4), c4 = i % (VCR_FA_D / 4);
    float4 val = make_float4(0.f, 0.f, 0.f, 0.f);
    if (m0 + r < T) val = *reinterpret_cast<const float4*>(q + (size_t)(m0 + r) * 1536 + c4 * 4);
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
  for (int n0 = 0; n0 < T; n0 += VCR_FA_BN) {
    __syncthreads();
    for (int i = tid; i < VCR_FA_BN * VCR_FA_D / 4; i += 128) {
      const int r = i / (VCR_FA_D / 4), c4 = i % (VCR_FA_D / 4);
      float4 kv = make_float4(0.f, 0.f, 0.f, 0.f), vv = kv;
      if (n0 + r < T) {
        kv = *reinterpret_cast<const float4*>(k + (size_t)(n0 + r) * 1536 + c4 * 4);
        vv = *reinterpret_cast<const float4*>(v + (size_t)(n0 + r) * 1536 + c4 * 4);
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
    for (int d = 0; d < VCR_FA_D; d += 4) {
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
        const float xx = (n0 + kc + 8 * j < T) ? s[i][j] * 0.125f : -INFINITY;
        s[i][j] = xx;
        mx = fmaxf(mx, xx);
      }
#pragma unroll
      for (int o = 1; o < 8; o <<= 1) mx = fmaxf(mx, VCR_SHFL_XOR(mx, o));
      const float mn = fmaxf(m[i], mx);
      const float alpha = expf(m[i] - mn);
      float sum = 0.f;
#pragma unroll
      for (int j = 0; j < 8; ++j) {
        p[i][j] = expf(s[i][j] - mn);
        sum += p[i][j];
      }
#pragma unroll
      for (int o = 1; o < 8; o <<= 1) sum += VCR_SHFL_XOR(sum, o);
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
    for (int kk = 0; kk < VCR_FA_BN; kk += 4) {
      float4 pa[4];
#pragma unroll
      for (int i = 0; i < 4; ++i) pa[i] = *reinterpret_cast<const float4*>(&sK[qr * 4 + i][kk]);
#pragma unroll
      for (int t = 0; t < 4; ++t) {
        const float4 v0 = *reinterpret_cast<const float4*>(&sV[kk + t][kc * 8]);
        const float4 v1 = *reinterpret_cast<const float4*>(&sV[kk + t][kc * 8 + 4]);
#pragma unroll
        for (int i = 0; i < 4; ++i) {
          const float pv = (t == 0) ? pa[i].x : (t == 1) ? pa[i].y : (t == 2) ? pa[i].z : pa[i].w;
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
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    const int r = m0 + qr * 4 + i;
    if (r < T) {
      const float inv = 1.f / l[i];
      float* o = out + (size_t)r * 512 + h * 64 + kc * 8;
      *reinterpret_cast<float4*>(o) = make_float4(acc[i][0] * inv, acc[i][1] * inv, acc[i][2] * inv, acc[i][3] * inv);
      *reinterpret_cast<float4*>(o + 4) = make_float4(acc[i][4] * inv, acc[i][5] * inv, acc[i][6] * inv, acc[i][7] * inv);
    }
  }
}

// ---- noise: Philox4x32-10 (seed, stream) counter-based normals (Box-Muller), index -> value, batch-invariant ----
__device__ __forceinline__ uint4 philox(uint4 c, uint2 k) {
#pragma unroll
  for (int i = 0; i < 10; ++i) {
    const uint32_t hi0 = __umulhi(0xD2511F53u, c.x), lo0 = 0xD2511F53u * c.x;
    const uint32_t hi1 = __umulhi(0xCD9E8D57u, c.z), lo1 = 0xCD9E8D57u * c.z;
    c = make_uint4(hi1 ^ c.y ^ k.x, lo1, hi0 ^ c.w ^ k.y, lo0);
    k.x += 0x9E3779B9u;
    k.y += 0xBB67AE85u;
  }
  return c;
}
__device__ __forceinline__ float u01_open(uint32_t u) { return ((float)(u >> 8) + 0.5f) * (1.0f / 16777216.0f); }

// out[i] = scale * N(0,1) for i in [0, n): element i uses counter (i/2, stream) so values depend only on (seed,
// stream, i). Box-Muller in fp32 with accurate logf/sqrtf/sincosf.
__global__ void k_randn(float* __restrict__ out, long long n, uint64_t seed, uint32_t stream, float scale) {
  const long long i = (long long)blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= n) return;
  const long long pair = i >> 1;
  const uint4 r = philox(make_uint4((uint32_t)pair, (uint32_t)(pair >> 32), stream, 0x7475726Bu),
                         make_uint2((uint32_t)seed, (uint32_t)(seed >> 32)));
  const float u1 = u01_open(r.x), u2 = u01_open(r.y);
  const float rad = sqrtf(-2.0f * logf(u1));
  const float th = 6.28318530717958647692f * u2;
  out[i] = scale * ((i & 1) ? rad * sinf(th) : rad * cosf(th));
}

// ---------------------------------------------------------------------------------------------------------
// HiFT source (SineGen + SourceModuleHnNSF), STFT/iSTFT (n_fft 16, hop 4, periodic hann), misc.

// Per-harmonic phase accumulator at segment starts (f0 is nearest-upsampled by `up` samples per frame, so the
// cumulative sum of f0*(h+1)/sr is piecewise linear): cum[h][s] = sum_{s' < s} up * F_h(s'), in double.
__global__ void k_sine_cum(const float* __restrict__ f0, int Tg, int up, float sr, int H, double* __restrict__ cum) {
  const int h = threadIdx.x;
  if (h >= H) return;
  double c = 0.0;
  for (int s = 0; s < Tg; ++s) {
    cum[(size_t)h * (Tg + 1) + s] = c;
    const float F = f0[s] * (float)(h + 1) / sr;
    c += (double)up * (double)F;
  }
  cum[(size_t)h * (Tg + 1) + Tg] = c;
}

// sine_merge[n] = tanh(lin_b + sum_h lin_w[h] * (sine_h[n] * uv + noise_h[n])), the reference SineGen with
// harmonics h = 0..H-1, phase_vec[0] = 0, phase_vec[h>0] ~ U(-pi, pi), noise ~ N(0,1) * noise_amp.
__global__ void k_sinegen(const float* __restrict__ f0, int Tg, int up, float sr, int H, const double* __restrict__ cum,
                          const float* __restrict__ phase, float sine_amp, float noise_std, float vthr,
                          const float* __restrict__ lin_w, const float* __restrict__ lin_b, uint64_t seed,
                          const float* __restrict__ ext_noise, float* __restrict__ out) {
  const long long n = (long long)blockIdx.x * blockDim.x + threadIdx.x;
  const long long L = (long long)Tg * up;
  if (n >= L) return;
  const int s = (int)(n / up), k = (int)(n % up);
  const float f = f0[s];
  const float uv = f > vthr ? 1.0f : 0.0f;
  const float namp = uv * noise_std + (1.0f - uv) * sine_amp / 3.0f;
  float acc = 0.f;
  for (int h = 0; h < H; ++h) {
    const float F = f * (float)(h + 1) / sr;
    const double c = cum[(size_t)h * (Tg + 1) + s] + (double)(k + 1) * (double)F;
    const float frac = (float)(c - floor(c));
    const float theta = 6.283185307179586f * frac;
    const float sw = sine_amp * sinf(theta + phase[h]);
    // noise for (h, n): counter n, stream 0x1000 + h (or the injected draw, parity tests)
    float z;
    if (ext_noise) {
      z = ext_noise[(size_t)h * L + n];
    } else {
      const uint4 r = philox(make_uint4((uint32_t)(n >> 1), (uint32_t)(n >> 33), 0x1000u + (uint32_t)h, 0x68696674u),
                             make_uint2((uint32_t)seed, (uint32_t)(seed >> 32)));
      const float u1 = u01_open(r.x), u2 = u01_open(r.y);
      const float rad = sqrtf(-2.0f * logf(u1));
      const float th = 6.28318530717958647692f * u2;
      z = (n & 1) ? rad * sinf(th) : rad * cosf(th);
    }
    const float v = sw * uv + namp * z;
    acc = acc + lin_w[h] * v;
  }
  out[n] = tanhf(acc + lin_b[0]);
}

// STFT, n_fft 16, hop 4, center=True (reflect pad 8), onesided: out[0..8][f] = real, out[9..17][f] = imag.
__global__ void k_stft16(const float* __restrict__ s, int L, const float* __restrict__ win, int F, float* __restrict__ out) {
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= F * 9) return;
  const int f = i / 9, k = i % 9;
  float re = 0.f, im = 0.f;
  for (int m = 0; m < 16; ++m) {
    int p = f * 4 + m - 8;
    if (p < 0) p = -p;
    if (p >= L) p = 2 * (L - 1) - p;
    const float v = s[p] * win[m];
    const int km = (k * m) & 15;
    float sn, cs;
    sincospif((float)km / 8.0f, &sn, &cs);
    re = re + v * cs;
    im = im - v * sn;
  }
  out[(size_t)k * F + f] = re;
  out[(size_t)(9 + k) * F + f] = im;
}

// y[c][0] = x[c][1], y[c][t+1] = x[c][t]  (ReflectionPad1d((1, 0)))
__global__ void k_reflect_left1(const float* __restrict__ x, int C, int L, float* __restrict__ y) {
  const long long i = (long long)blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= (long long)C * (L + 1)) return;
  const int c = (int)(i / (L + 1)), t = (int)(i % (L + 1));
  y[i] = t == 0 ? x[(size_t)c * L + 1] : x[(size_t)c * L + t - 1];
}

// Direct strided conv for few input channels (HiFT source_downs: cin 18): y[co][t] = b + sum_{k,ci} w[co][k][ci] x[ci][t*st + k - pad]
__global__ void k_conv_small_cin(const float* __restrict__ x, int Cin, int Lin, const float* __restrict__ w,
                                 const float* __restrict__ b, int Cout, int K, int st, int pad, int Lout,
                                 float* __restrict__ y) {
  const long long i = (long long)blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= (long long)Cout * Lout) return;
  const int co = (int)(i / Lout), t = (int)(i % Lout);
  float acc = 0.f;
  for (int k = 0; k < K; ++k) {
    const int p = t * st + k - pad;
    if (p < 0 || p >= Lin) continue;
    const float* wr = w + ((size_t)co * K + k) * Cin;
    for (int ci = 0; ci < Cin; ++ci) acc = acc + wr[ci] * x[(size_t)ci * Lin + p];
  }
  y[i] = acc + b[co];
}

// xs = (xs + r) or (xs + r) / 3 (the resblock branch mean, in the reference's order)
__global__ void k_branch_acc(float* __restrict__ xs, const float* __restrict__ r, long long n, int last) {
  const long long i = (long long)blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= n) return;
  const float v = xs[i] + r[i];
  xs[i] = last ? v / 3.0f : v;
}

// iSTFT (n_fft 16, hop 4, hann, center) of mag = exp(x[0..8]) clipped at 100 and phase = sin(x[9..17]),
// then clamp to [-lim, lim] and the trim fade on the first `nfade` samples. out has 4*(F-1) samples.
__global__ void k_istft16(const float* __restrict__ x, int F, const float* __restrict__ win, float lim,
                          const float* __restrict__ fade, int nfade, float* __restrict__ out) {
  const long long n = (long long)blockIdx.x * blockDim.x + threadIdx.x;
  const long long N = 4LL * (F - 1);
  if (n >= N) return;
  const long long p = n + 8;  // position in the padded signal
  float num = 0.f, den = 0.f;
  const int f_lo = (int)((p - 15 + 3) / 4) > 0 ? (int)((p - 15 + 3) / 4) : 0;
  const int f_hi = (int)(p / 4) < F - 1 ? (int)(p / 4) : F - 1;
  for (int f = f_lo; f <= f_hi; ++f) {
    const int m = (int)(p - 4LL * f);
    // irfft of the 9 bins at time index m (imag of DC / Nyquist ignored, as C2R does)
    float acc = 0.f;
    for (int k = 0; k <= 8; ++k) {
      float mag = expf(x[(size_t)k * F + f]);
      mag = fminf(mag, 100.0f);
      const float ph = sinf(x[(size_t)(9 + k) * F + f]);
      const float re = mag * cosf(ph), im = mag * sinf(ph);
      const int km = (k * m) & 15;
      float sn, cs;
      sincospif((float)km / 8.0f, &sn, &cs);
      const float term = (k == 0 || k == 8) ? re * cs : 2.0f * (re * cs - im * sn);
      acc = acc + term;
    }
    const float w = win[m];
    num = num + (acc / 16.0f) * w;
    den = den + w * w;
  }
  float v = den > 1e-11f ? num / den : 0.f;
  v = fminf(fmaxf(v, -lim), lim);
  if (n < nfade) v = v * fade[n];
  out[n] = v;
}

}  // namespace vcr

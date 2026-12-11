// Mithi CUDA kernels. See mk.h for the contracts. Compiled with nvcc defaults (FMA contraction on, like the
// reference's ATen kernels) except where an explicit __fmul_rn/__fadd_rn keeps two reference ops unfused.
#include "mk.h"

#include <curand_kernel.h>

#include <algorithm>
#include <cmath>
#include <cstdio>

namespace mk {
namespace {

constexpr float kPiF = 3.14159265358979323846f;  // torch.pi as a float scalar (3.14159274f)

inline int cdiv(int a, int b) { return (a + b - 1) / b; }

__device__ __forceinline__ float gelu_erf(float x) {  // ATen GeluCUDAKernelImpl (approximate='none')
  return x * 0.5f * (1.0f + erff(x * 0.70710678118654752440f));
}

__device__ __forceinline__ float act_apply(int act, float v) {
  if (act == ACT_RELU) return v > 0.f ? v : 0.f;
  if (act == ACT_GELU) return gelu_erf(v);
  if (act == ACT_LEAKY02) return v > 0.f ? v : v * 0.2f;
  return v;
}

// ------------------------------------------------------------------------------------------------- GEMM
// 256 threads (16 x 16), BMxBN tile, BK = 16. Output (m, n) = sum over K chunks of kChunk (ascending), each chunk an
// fmaf chain over its k from 0; the chunk partials are added in ascending order; then + bias, act, + residual.
// gemm_k computes all chunks itself; gemm_part_k computes one chunk per blockIdx.z into a workspace and
// gemm_reduce_k adds the partials in the same order: both give the same bytes for any M, tile or split
// (row-wise batch invariance), and the split form fills the GPU when M is small (prefill of a few pieces).
constexpr int kChunk = 256;

template <int BM, int BN>
__global__ void __launch_bounds__(256) gemm_k(const float* __restrict__ X, int ldx, const int* __restrict__ rows,
                                               const float* __restrict__ W, const float* __restrict__ bias,
                                               float* __restrict__ Y, int ldy, int M, int N, int K, int act,
                                               const float* __restrict__ R, int ldr, float* __restrict__ P,
                                               int kc0, int kc1) {
  constexpr int BK = 16, TM = BM / 16, TN = BN / 16;
  __shared__ float As[BK][BM + 1];
  __shared__ float Bs[BK][BN + 1];
  const int tid = threadIdx.x, tx = tid & 15, ty = tid >> 4;
  const int m0 = blockIdx.y * BM, n0 = blockIdx.x * BN;
  // P != nullptr: this block computes chunk blockIdx.z only and writes the raw partial to P[z][m][n]
  const int z = blockIdx.z;
  const int kbeg = P ? z * kChunk : 0;
  const int kend = P ? min(K, (z + 1) * kChunk) : K;
  float acc[TM][TN], tot[TM][TN];
#pragma unroll
  for (int i = 0; i < TM; ++i)
#pragma unroll
    for (int j = 0; j < TN; ++j) acc[i][j] = 0.f, tot[i][j] = 0.f;
  (void)kc0;
  (void)kc1;
  for (int k0 = kbeg; k0 < kend; k0 += BK) {
    if (!P && k0 > 0 && k0 % kChunk == 0) {   // chunk boundary: fold the finished chunk into the total
#pragma unroll
      for (int i = 0; i < TM; ++i)
#pragma unroll
        for (int j = 0; j < TN; ++j) {
          tot[i][j] = k0 == kChunk ? acc[i][j] : __fadd_rn(tot[i][j], acc[i][j]);
          acc[i][j] = 0.f;
        }
    }
    for (int e = tid; e < BM * BK; e += 256) {
      const int r = e / BK, c = e % BK, m = m0 + r, k = k0 + c;
      float v = 0.f;
      if (m < M && k < kend) {
        const int xr = rows ? rows[m] : m;
        v = X[(size_t)xr * ldx + k];
      }
      As[c][r] = v;
    }
    for (int e = tid; e < BN * BK; e += 256) {
      const int r = e / BK, c = e % BK, n = n0 + r, k = k0 + c;
      Bs[c][r] = (n < N && k < kend) ? W[(size_t)n * K + k] : 0.f;
    }
    __syncthreads();
    const int kn = min(BK, kend - k0);
    for (int kk = 0; kk < kn; ++kk) {
      float a[TM], b[TN];
#pragma unroll
      for (int i = 0; i < TM; ++i) a[i] = As[kk][ty + 16 * i];
#pragma unroll
      for (int j = 0; j < TN; ++j) b[j] = Bs[kk][tx + 16 * j];
#pragma unroll
      for (int i = 0; i < TM; ++i)
#pragma unroll
        for (int j = 0; j < TN; ++j) acc[i][j] = fmaf(a[i], b[j], acc[i][j]);
    }
    __syncthreads();
  }
#pragma unroll
  for (int i = 0; i < TM; ++i) {
    const int m = m0 + ty + 16 * i;
    if (m >= M) continue;
#pragma unroll
    for (int j = 0; j < TN; ++j) {
      const int n = n0 + tx + 16 * j;
      if (n >= N) continue;
      if (P) {
        P[((size_t)z * M + m) * N + n] = acc[i][j];
        continue;
      }
      float v = K > kChunk ? __fadd_rn(tot[i][j], acc[i][j]) : acc[i][j];
      if (bias) v = __fadd_rn(v, bias[n]);
      v = act_apply(act, v);
      if (R) v = __fadd_rn(v, R[(size_t)m * ldr + n]);
      Y[(size_t)m * ldy + n] = v;
    }
  }
}

__global__ void gemm_reduce_k(const float* __restrict__ P, int S, const float* __restrict__ bias, float* Y, int ldy,
                              int M, int N, int act, const float* R, int ldr) {
  const size_t i = blockIdx.x * (size_t)blockDim.x + threadIdx.x;
  if (i >= (size_t)M * N) return;
  const int m = (int)(i / N), n = (int)(i % N);
  float v = P[i];
  for (int z = 1; z < S; ++z) v = __fadd_rn(v, P[(size_t)z * M * N + i]);
  if (bias) v = __fadd_rn(v, bias[n]);
  v = act_apply(act, v);
  if (R) v = __fadd_rn(v, R[(size_t)m * ldr + n]);
  Y[(size_t)m * ldy + n] = v;
}

float* g_ws = nullptr;
size_t g_ws_floats = 0;

void gemm_launch(cudaStream_t s, const float* X, int ldx, const int* rows, const float* W, const float* bias, float* Y,
                 int ldy, int M, int N, int K, int act, const float* R, int ldr) {
  if (M <= 0 || N <= 0) return;
  const int S = (K + kChunk - 1) / kChunk;
  // split form when the plain grid would leave the GPU mostly idle and the workspace holds the partials
  const long blocks32 = (long)((N + 31) / 32) * ((M + 31) / 32);
  if (S > 1 && blocks32 < 256 && g_ws && (size_t)S * M * N <= g_ws_floats) {
    if (M <= 16)
      gemm_k<16, 32><<<dim3(cdiv(N, 32), cdiv(M, 16), S), 256, 0, s>>>(X, ldx, rows, W, nullptr, nullptr, 0, M, N, K, 0,
                                                                        nullptr, 0, g_ws, 0, 0);
    else
      gemm_k<32, 32><<<dim3(cdiv(N, 32), cdiv(M, 32), S), 256, 0, s>>>(X, ldx, rows, W, nullptr, nullptr, 0, M, N, K, 0,
                                                                        nullptr, 0, g_ws, 0, 0);
    gemm_reduce_k<<<cdiv(M * N, 256), 256, 0, s>>>(g_ws, S, bias, Y, ldy, M, N, act, R, ldr);
    return;
  }
  // Tile choice only changes how many blocks run, never the per-element order, so every choice gives the same bytes.
  if (M <= 16) {
    gemm_k<16, 32><<<dim3(cdiv(N, 32), cdiv(M, 16)), 256, 0, s>>>(X, ldx, rows, W, bias, Y, ldy, M, N, K, act, R, ldr,
                                                                   nullptr, 0, 0);
  } else if (M <= 256 || N <= 1024) {
    gemm_k<32, 32><<<dim3(cdiv(N, 32), cdiv(M, 32)), 256, 0, s>>>(X, ldx, rows, W, bias, Y, ldy, M, N, K, act, R, ldr,
                                                                   nullptr, 0, 0);
  } else {
    gemm_k<64, 64><<<dim3(cdiv(N, 64), cdiv(M, 64)), 256, 0, s>>>(X, ldx, rows, W, bias, Y, ldy, M, N, K, act, R, ldr,
                                                                   nullptr, 0, 0);
  }
}

// ------------------------------------------------------------------------------------------------- LayerNorm
__global__ void layernorm_k(const float* __restrict__ X, int ldx, float* __restrict__ Y, int ldy, int M, int N,
                            const float* __restrict__ g, const float* __restrict__ b, float eps) {
  const int row = blockIdx.x * 4 + (threadIdx.x >> 5), lane = threadIdx.x & 31;
  if (row >= M) return;
  const float* x = X + (size_t)row * ldx;
  float s = 0.f;
  for (int i = lane; i < N; i += 32) s += x[i];
  for (int o = 16; o > 0; o >>= 1) s += __shfl_xor_sync(0xffffffffu, s, o);
  const float mean = s / (float)N;
  float q = 0.f;
  for (int i = lane; i < N; i += 32) {
    const float d = x[i] - mean;
    q = fmaf(d, d, q);
  }
  for (int o = 16; o > 0; o >>= 1) q += __shfl_xor_sync(0xffffffffu, q, o);
  const float rstd = 1.f / sqrtf(q / (float)N + eps);
  float* y = Y + (size_t)row * ldy;
  for (int i = lane; i < N; i += 32) y[i] = (x[i] - mean) * rstd * g[i] + b[i];
}

__global__ void layernorm_ch_leaky_k(const float* __restrict__ X, float* __restrict__ Y, int C, int T,
                                     const float* __restrict__ g, const float* __restrict__ b, float eps, float slope) {
  const int t = blockIdx.x * blockDim.x + threadIdx.x;
  if (t >= T) return;
  float s = 0.f;
  for (int c = 0; c < C; ++c) s += X[(size_t)c * T + t];
  const float mean = s / (float)C;
  float q = 0.f;
  for (int c = 0; c < C; ++c) {
    const float d = X[(size_t)c * T + t] - mean;
    q = fmaf(d, d, q);
  }
  const float rstd = 1.f / sqrtf(q / (float)C + eps);
  for (int c = 0; c < C; ++c) {
    float v = (X[(size_t)c * T + t] - mean) * rstd * g[c] + b[c];
    Y[(size_t)c * T + t] = v > 0.f ? v : v * slope;
  }
}

// ------------------------------------------------------------------------------------------------- attention
__device__ __forceinline__ float block_max128(float v, float* red) {
  for (int o = 16; o > 0; o >>= 1) v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, o));
  const int w = threadIdx.x >> 5, l = threadIdx.x & 31;
  __syncthreads();
  if (l == 0) red[w] = v;
  __syncthreads();
  float r = fmaxf(fmaxf(red[0], red[1]), fmaxf(red[2], red[3]));
  return r;
}
__device__ __forceinline__ float block_sum128(float v, float* red) {
  for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
  const int w = threadIdx.x >> 5, l = threadIdx.x & 31;
  __syncthreads();
  if (l == 0) red[w] = v;
  __syncthreads();
  return ((red[0] + red[1]) + red[2]) + red[3];
}

constexpr int kMaxKeys = 1024;

// One (query, head) per block; 128 threads; head dim 64. Scores in shared memory, exact softmax, then out[d].
__device__ void attn_core(const float* __restrict__ q, const float* __restrict__ Kb, long long kstride,
                          const float* __restrict__ Vb, long long vstride, int n, float* __restrict__ out) {
  __shared__ float qs[64];
  __shared__ float sc[kMaxKeys];
  __shared__ float red[8];
  const int tid = threadIdx.x;
  if (tid < 64) qs[tid] = q[tid];
  __syncthreads();
  float mx = -INFINITY;
  for (int j = tid; j < n; j += 128) {
    const float4* kr = reinterpret_cast<const float4*>(Kb + (long long)j * kstride);
    float a = 0.f;
#pragma unroll
    for (int d4 = 0; d4 < 16; ++d4) {
      const float4 k4 = kr[d4];
      a = fmaf(qs[4 * d4 + 0], k4.x, a);
      a = fmaf(qs[4 * d4 + 1], k4.y, a);
      a = fmaf(qs[4 * d4 + 2], k4.z, a);
      a = fmaf(qs[4 * d4 + 3], k4.w, a);
    }
    a *= 0.125f;
    sc[j] = a;
    mx = fmaxf(mx, a);
  }
  mx = block_max128(mx, red);
  float s = 0.f;
  for (int j = tid; j < n; j += 128) {
    const float e = expf(sc[j] - mx);
    sc[j] = e;
    s += e;
  }
  s = block_sum128(s, red + 4);
  __syncthreads();
  if (tid < 64) {
    float o = 0.f;
    for (int j = 0; j < n; ++j) o = fmaf(sc[j], Vb[(long long)j * vstride + tid], o);
    out[tid] = o / s;
  }
}

__global__ void __launch_bounds__(128) attn_full_k(const float* __restrict__ qkv, float* __restrict__ out,
                                                    const int* __restrict__ off, const int* __restrict__ seg, int D) {
  const int t = blockIdx.x, h = blockIdx.y;
  const int sg = seg[t], s0 = off[sg], n = off[sg + 1] - s0;
  const long long D3 = 3LL * D;
  attn_core(qkv + t * D3 + h * 64, qkv + s0 * D3 + D + h * 64, D3, qkv + s0 * D3 + 2 * D + h * 64, D3, n,
            out + (long long)t * D + h * 64);
}

__global__ void __launch_bounds__(128) attn_step_k(const float* __restrict__ q, int ldq, const float* K, long long kbs,
                                                    const float* V, long long vbs, const int* __restrict__ len,
                                                    float* __restrict__ out, int ldo, int D,
                                                    const float* __restrict__ ak, const float* __restrict__ av, int lda,
                                                    float* Kw, float* Vw) {
  const int b = blockIdx.x, h = blockIdx.y, tid = threadIdx.x;
  const int n = len[b];
  if (ak && tid < 64) {
    const long long o = b * kbs + (long long)(n - 1) * D + h * 64 + tid;
    Kw[o] = ak[(long long)b * lda + h * 64 + tid];
    Vw[o] = av[(long long)b * lda + h * 64 + tid];
  }
  __syncthreads();
  attn_core(q + (long long)b * ldq + h * 64, K + b * kbs + h * 64, D, V + b * vbs + h * 64, D, n,
            out + (long long)b * ldo + h * 64);
}

// ------------------------------------------------------------------------------------------------- torch RNG
// torch 2.8 CUDA distributions: thread idx = curand_init(seed, idx, offset); each curand4 call = 4 uint32.
__device__ __forceinline__ float torch_uniform_x(unsigned long long seed, unsigned long long sub,
                                                 unsigned long long off) {
  curandStatePhilox4_32_10_t st;
  curand_init(seed, sub, off, &st);
  return curand_uniform4(&st).x;
}
// multinomial(p, 1) = argmax(p / q), q = empty_like(p).exponential_(1): element i, j-th call -> (i, 4j), x lane
__device__ __forceinline__ float torch_expo(unsigned long long seed, unsigned long long i, unsigned long long off) {
  const float v = torch_uniform_x(seed, i, off);
  const float eps = 1.1920928955078125e-07f;
  const float lg = v >= 1.0f - eps / 2 ? -eps / 2 : logf(v);
  return (-1.0f / 1.0f) * lg;
}

__global__ void expo_table_k(unsigned long long seed, int jbase, int C, float* out) {
  const int j = blockIdx.x, i = threadIdx.x;
  if (i < C) out[(size_t)j * C + i] = torch_expo(seed, i, 4ULL * (jbase + j));
}

// ------------------------------------------------------------------------------------------------- writer step
__global__ void step_input_k(StepState st, const float* __restrict__ H, const float* __restrict__ tok_emb,
                             float* __restrict__ x, int D) {
  const int b = blockIdx.x;
  const float* hr = H + ((size_t)b * st.emax + st.encpos[b]) * D;
  const float* te = tok_emb + (size_t)st.tok[b] * D;
  const float* pe = st.prev_e + (size_t)b * D;
  for (int d = threadIdx.x; d < D; d += blockDim.x) x[(size_t)b * D + d] = __fadd_rn(__fadd_rn(hr[d], te[d]), pe[d]);
}

// torch softmax_warp_forward (persistent warp softmax, dim <= 1024) replicated for one row in warp 0.
__device__ void torch_warp_softmax(const float* z, int C, float* p) {
  const int lane = threadIdx.x & 31;
  int pow2 = 1;
  while (pow2 < C) pow2 <<= 1;
  const int WS = pow2 < 32 ? pow2 : 32;
  const int IT = pow2 / WS;
  if (lane >= WS) return;
  float e[8];
  for (int it = 0; it < IT; ++it) {
    const int i = lane + it * WS;
    e[it] = i < C ? z[i] : -INFINITY;
  }
  float mx = e[0];
  for (int it = 1; it < IT; ++it) mx = (mx > e[it]) ? mx : e[it];
  const unsigned mask = WS == 32 ? 0xffffffffu : ((1u << WS) - 1u);
  for (int o = WS / 2; o > 0; o >>= 1) {
    const float b = __shfl_xor_sync(mask, mx, o, WS);
    mx = mx < b ? b : mx;
  }
  float sum = 0.f;
  for (int it = 0; it < IT; ++it) {
    e[it] = expf(e[it] - mx);
    sum += e[it];
  }
  for (int o = WS / 2; o > 0; o >>= 1) sum += __shfl_xor_sync(mask, sum, o, WS);
  for (int it = 0; it < IT; ++it) {
    const int i = lane + it * WS;
    if (i < C) p[i] = e[it] / sum;
  }
}

// One head's decision for row b (256 threads): sample / argmax, code rules, acc += code_emb[a], esum += code_emb[a].
// lg = the row's C logits (shared or global memory).
__device__ __forceinline__ void decide_row(StepState st, const float* lg, int b, int k, int C,
                                           const float* __restrict__ emb, float inv_temp, int D) {
  const int tid = threadIdx.x;
  __shared__ float z[256], p[256], sp[256], ratio[256];
  __shared__ int idx[256], ridx[256];
  __shared__ int s_a;
  int* row = st.row + b * 16;
  if (k == 0 && tid == 0) st.jtmp[b] = st.jrng[b];
  __syncthreads();
  const bool argmax_head = (k >= 1 && k <= 3);
  const bool skip = (k >= 2 && k <= 8) && row[1] == 0;
  if (skip) {
    if (tid == 0) s_a = (k >= 4) ? 81 : 0;  // PITCH_NONE for pitch heads, 0 for uv0/uv1
  } else if (argmax_head) {
    // first maximum (ATen argmax tie rule)
    float v = tid < C ? lg[tid] : -INFINITY;
    int i = tid < C ? tid : 0x7fffffff;
    ratio[tid] = v;
    ridx[tid] = i;
    __syncthreads();
    for (int s = 128; s > 0; s >>= 1) {
      if (tid < s) {
        const float v2 = ratio[tid + s];
        const int i2 = ridx[tid + s];
        if (v2 > ratio[tid] || (v2 == ratio[tid] && i2 < ridx[tid])) {
          ratio[tid] = v2;
          ridx[tid] = i2;
        }
      }
      __syncthreads();
    }
    if (tid == 0) s_a = ridx[0];
  } else {
    if (tid < C) z[tid] = lg[tid] * inv_temp;  // logits / temp = logits * (1/temp) (ATen div by a CPU scalar)
    __syncthreads();
    if (tid < 32) torch_warp_softmax(z, C, p);
    __syncthreads();
    // descending sort, ties by index (stable)
    if (tid < C) {
      const float pi = p[tid];
      int r = 0;
      for (int j = 0; j < C; ++j) {
        const float pj = p[j];
        r += (pj > pi) || (pj == pi && j < tid);
      }
      sp[r] = pi;
      idx[r] = tid;
    }
    __syncthreads();
    if (tid == 0) {
      const float top_p = 1.0f;  // writer_top_p = 1.0 and breath head top_p = 1.0
      float c = 0.f, S = 0.f;
      for (int r = 0; r < C; ++r) {
        const float inc = c + sp[r];
        const float excl = inc - sp[r];
        c = inc;
        if (!(excl < top_p)) sp[r] = 0.f;
      }
      for (int r = 0; r < C; ++r) S += sp[r];
      ratio[255] = S;
    }
    __syncthreads();
    const float S = ratio[255];
    __syncthreads();
    const unsigned long long seed = st.seed[b];
    const unsigned long long off = 4ULL * (unsigned long long)st.jtmp[b];
    float v = -INFINITY;
    int i = 0x7fffffff;
    if (tid < C) {
      const float pr = sp[tid] / S;
      const float q = torch_expo(seed, tid, off);
      v = pr / q;
      i = tid;
    }
    ratio[tid] = v;
    ridx[tid] = i;
    __syncthreads();
    for (int s = 128; s > 0; s >>= 1) {
      if (tid < s) {
        const float v2 = ratio[tid + s];
        const int i2 = ridx[tid + s];
        if (v2 > ratio[tid] || (v2 == ratio[tid] && i2 < ridx[tid])) {
          ratio[tid] = v2;
          ridx[tid] = i2;
        }
      }
      __syncthreads();
    }
    if (tid == 0) {
      const int c = idx[ridx[0]];
      st.jtmp[b] += 1;
      int a = c;
      if (k >= 4 && k <= 8) {
        const int base = k == 4 ? st.prev_p5[b] : row[k - 1];
        a = min(max(base + c - 80, 0), 80);
      } else if (k >= 9 && k <= 11) {
        const int base = k == 9 ? st.prev_e3[b] : row[k - 1];
        a = min(max(base + c - 64, 0), 64);
      }
      if (k == 12) {
        const int tok = st.tok[b];
        const bool allowed = st.pause[tok & 255] && tok != st.breath_id && st.encpos[b] < st.enc_len[b] - 1;
        if (!allowed) a = 0;
      }
      s_a = a;
    }
  }
  __syncthreads();
  const int a = s_a;
  if (tid == 0) row[k] = a;
  const float* e = emb + (size_t)a * D;
  float* ac = st.acc + (size_t)b * D;
  float* es = st.esum + (size_t)b * D;
  for (int d = tid; d < D; d += blockDim.x) {
    ac[d] = __fadd_rn(ac[d], e[d]);
    es[d] = k == 0 ? e[d] : __fadd_rn(es[d], e[d]);
  }
}

__global__ void __launch_bounds__(256) head_decide_k(StepState st, const float* __restrict__ logits, int ldl, int k,
                                                      int C, const float* __restrict__ emb, float inv_temp, int D,
                                                      const float* __restrict__ hid, int ldh,
                                                      const unsigned short* __restrict__ W2,
                                                      const float* __restrict__ b2) {
  const int b = blockIdx.x, tid = threadIdx.x;
  __shared__ float lgs[256], hs[256];
  const float* lg = logits + (size_t)b * ldl;
  if (W2) {
    // logits[c] = dot(hid[b], W2[c]) + b2[c], K = 256: warp (c % 8), lane l owns k = l + 32 i, ascending i, then the
    // xor butterfly -- the same order as gemv_rows_bf16_k<8>
    hs[tid] = hid[(size_t)b * ldh + tid];
    __syncthreads();
    const int lane = tid & 31, wp = tid >> 5;
    for (int c = wp; c < C; c += 8) {
      const unsigned short* wr = W2 + (size_t)c * 256;
      float a = 0.f;
#pragma unroll
      for (int i = 0; i < 8; ++i) a = fmaf(hs[lane + 32 * i], __uint_as_float((unsigned)__ldg(wr + lane + 32 * i) << 16), a);
#pragma unroll
      for (int o = 16; o > 0; o >>= 1) a += __shfl_xor_sync(0xffffffffu, a, o);
      if (lane == 0) lgs[c] = __fadd_rn(a, __ldg(b2 + c));
    }
    __syncthreads();
    lg = lgs;
  }
  decide_row(st, lg, b, k, C, emb, inv_temp, D);
}

// Small-B path (B <= 2): the logits GEMV (bf16 weights, K = 256, exactly gemv_rows_bf16_k<8>'s order) in
// cdiv(C, 8) blocks of 8 warps; the last block to finish (atomic ticket) makes the decision for every row.
// Same numbers as gemv_rows_bf16 + head_decide_k, one launch fewer per head.
__global__ void __launch_bounds__(256) head_logits_lb_k(StepState st, const float* __restrict__ hid, int ldh,
                                                         const unsigned short* __restrict__ W2,
                                                         const float* __restrict__ b2, float* logits, int ldl, int B,
                                                         int k, int C, const float* __restrict__ emb, float inv_temp,
                                                         int D, int* counter) {
  const int tid = threadIdx.x, lane = tid & 31, wp = tid >> 5;
  const int c = blockIdx.x * 8 + wp;
  __shared__ int s_last;
  __shared__ float lgs[256];
  if (c < C) {
    float w[8];
    const unsigned short* wr = W2 + (size_t)c * 256;
#pragma unroll
    for (int i = 0; i < 8; ++i) w[i] = __uint_as_float((unsigned)__ldg(wr + lane + 32 * i) << 16);
    const float bn = __ldg(b2 + c);
    for (int m = 0; m < B; ++m) {
      const float* xr = hid + (size_t)m * ldh;
      float a = 0.f;
#pragma unroll
      for (int i = 0; i < 8; ++i) a = fmaf(xr[lane + 32 * i], w[i], a);
#pragma unroll
      for (int o = 16; o > 0; o >>= 1) a += __shfl_xor_sync(0xffffffffu, a, o);
      if (lane == 0) logits[(size_t)m * ldl + c] = __fadd_rn(a, bn);
    }
  }
  __threadfence();
  __syncthreads();
  if (tid == 0) s_last = atomicAdd(counter + k, 1) == (int)gridDim.x - 1;
  __syncthreads();
  if (!s_last) return;
  __threadfence();
  for (int b = 0; b < B; ++b) {
    if (tid < C) lgs[tid] = __ldcg(logits + (size_t)b * ldl + tid);
    __syncthreads();
    decide_row(st, lgs, b, k, C, emb, inv_temp, D);
    __syncthreads();
  }
  if (tid == 0) counter[k] = 0;
}

__global__ void step_finish_k(StepState st, int D) {
  const int b = blockIdx.x, tid = threadIdx.x;
  const int act = st.active[b];
  __syncthreads();
  if (!act) return;
  for (int d = tid; d < D; d += blockDim.x) st.prev_e[(size_t)b * D + d] = st.esum[(size_t)b * D + d];
  if (tid == 0) {
    const int* row = st.row + b * 16;
    const int tt = st.t[b];
    int* co = st.codes_out + ((size_t)b * st.tmax + tt) * 13;
    for (int k = 0; k < 13; ++k) co[k] = row[k];
    st.dec_ids_out[(size_t)b * st.tmax + tt] = st.tok[b];
    st.dec_map_out[(size_t)b * st.tmax + tt] = st.encpos[b];
    if (row[1] == 1) st.prev_p5[b] = row[8];
    st.prev_e3[b] = row[11];
    const bool breath = row[12] == 1;
    const int ep = st.encpos[b];
    const int np = breath ? ep : ep + 1;
    const int ntok = breath ? st.breath_id : (np < st.enc_len[b] ? st.enc_ids[(size_t)b * st.emax + np] : 0);
    st.encpos[b] = np;
    st.tok[b] = ntok;
    st.t[b] = tt + 1;
    st.jrng[b] = st.jtmp[b];
    st.n_out[b] = tt + 1;
    st.active[b] = (np < st.enc_len[b]) && (tt + 1 < st.tmax);
  }
}

// ------------------------------------------------------------------------------------------------- glue
__global__ void writer_embed_k(const int* ids, const int* has, const int* wrow, const float* tok_emb,
                               const float* wordp, const float* no_word, const float* spk_emb, const float* lang_emb,
                               const int* seg, const int* seg_spk, const int* seg_lang, float* x, int D) {
  const int t = blockIdx.x;
  const int sg = seg[t];
  const float* te = tok_emb + (size_t)ids[t] * D;
  const float* wp = has[t] ? wordp + (size_t)wrow[t] * D : no_word;
  const float* se = spk_emb + (size_t)seg_spk[sg] * D;
  const float* le = lang_emb + (size_t)seg_lang[sg] * D;
  for (int d = threadIdx.x; d < D; d += blockDim.x)
    x[(size_t)t * D + d] = __fadd_rn(__fadd_rn(te[d], wp[d]), __fadd_rn(se[d], le[d]));
}

__global__ void writer_pos_k(const float* x, float* y, const float* w, const float* b, const int* off, const int* seg,
                             int D) {
  const int t = blockIdx.x;
  const int sg = seg[t], s0 = off[sg], s1 = off[sg + 1];
  for (int d = threadIdx.x; d < D; d += blockDim.x) {
    float a = 0.f;
    for (int k = 0; k < 7; ++k) {
      const int tt = t - 3 + k;
      if (tt >= s0 && tt < s1) a = fmaf(w[d * 7 + k], x[(size_t)tt * D + d], a);
    }
    a = __fadd_rn(a, b[d]);
    y[(size_t)t * D + d] = __fadd_rn(x[(size_t)t * D + d], a);
  }
}

__global__ void bert_embed_k(const int* ids, const int* off, const int* seg, const float* word, const float* type0,
                             const float* pos, float* out, int E) {
  const int t = blockIdx.x;
  const int p = t - off[seg[t]];
  for (int d = threadIdx.x; d < E; d += blockDim.x)
    out[(size_t)t * E + d] = __fadd_rn(__fadd_rn(word[(size_t)ids[t] * E + d], type0[d]), pos[(size_t)p * E + d]);
}

__global__ void word_pool_k(const float* h, const int* owner, int Ttok, float* out, int D) {
  const int w = blockIdx.x;
  for (int d = threadIdx.x; d < D; d += blockDim.x) {
    float s = 0.f, c = 0.f;
    for (int t = 0; t < Ttok; ++t)
      if (owner[t] == w) {
        s = __fadd_rn(s, h[(size_t)t * D + d]);
        c += 1.f;
      }
    out[(size_t)w * D + d] = s / fmaxf(c, 1.f);
  }
}

__global__ void embed_cm_k(const int* ids, const float* emb, float* out, int T, int C) {
  const int t = blockIdx.x * blockDim.x + threadIdx.x;
  const int c = blockIdx.y;
  if (t < T) out[(size_t)c * T + t] = emb[(size_t)ids[t] * C + c];
}

__global__ void expand_frames_k(const float* x, int Tin, const int* tof, float* out, int F) {
  const int f = blockIdx.x * blockDim.x + threadIdx.x, c = blockIdx.y;
  if (f < F) out[(size_t)c * F + f] = x[(size_t)c * Tin + tof[f]];
}

__global__ void conv1_k3s2_k(const float* in, int Lin, const float* w, const float* b, float* out, int Lout) {
  const int t = blockIdx.x * blockDim.x + threadIdx.x;
  if (t >= Lout) return;
  float a = 0.f;
  for (int k = 0; k < 3; ++k) {
    const int i = 2 * t - 1 + k;
    if (i >= 0 && i < Lin) a = fmaf(w[k], in[i], a);
  }
  out[t] = __fadd_rn(a, b[0]);
}

__global__ void copy_ch_k(const float* src, float* dst, int T, int c0) {
  const int t = blockIdx.x * blockDim.x + threadIdx.x, c = blockIdx.y;
  if (t < T) dst[(size_t)(c0 + c) * T + t] = src[(size_t)c * T + t];
}

__device__ __forceinline__ float bsum256(float v, float* sh) {
  for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
  const int w = threadIdx.x >> 5, l = threadIdx.x & 31;
  __syncthreads();
  if (l == 0) sh[w] = v;
  __syncthreads();
  float r = 0.f;
  for (int i = 0; i < 8; ++i) r += sh[i];
  return r;
}

__global__ void __launch_bounds__(256) adain_fold_affine_k(const float* x, int C, int T, const float* gamma,
                                                            const float* beta, const float* w_in, const float* b_in,
                                                            float eps, float* scale, float* shift) {
  __shared__ float sh[8];
  const int c = blockIdx.x;
  const float* xr = x + (size_t)c * T;
  float s = 0.f;
  for (int t = threadIdx.x; t < T; t += 256) s += xr[t];
  const float mean = bsum256(s, sh) / (float)T;
  float q = 0.f;
  for (int t = threadIdx.x; t < T; t += 256) {
    const float d = xr[t] - mean;
    q = fmaf(d, d, q);
  }
  const float var = bsum256(q, sh) / (float)T;
  if (threadIdx.x == 0) {
    const float rstd = 1.f / sqrtf(var + eps);
    const float g1 = 1.f + gamma[c];
    const float rw = rstd * w_in[c];
    scale[c] = g1 * rw;
    shift[c] = g1 * (b_in[c] - mean * rw) + beta[c];
  }
}

__global__ void affine_leaky_k(const float* x, float* y, int T, const float* sc, const float* sh, float slope) {
  const int t = blockIdx.x * blockDim.x + threadIdx.x, c = blockIdx.y;
  if (t >= T) return;
  const float v = fmaf(x[(size_t)c * T + t], sc[c], sh[c]);
  y[(size_t)c * T + t] = v > 0.f ? v : v * slope;
}

__global__ void dwconvT_k3s2_k(const float* x, float* y, int T, const float* w, const float* b) {
  const int o = blockIdx.x * blockDim.x + threadIdx.x, c = blockIdx.y;
  if (o >= 2 * T) return;
  const float* xr = x + (size_t)c * T;
  const float* wc = w + c * 3;
  float a;
  const int m = o >> 1;
  if ((o & 1) == 0) {
    a = wc[1] * xr[m];
  } else {
    a = wc[2] * xr[m];
    if (m + 1 < T) a = fmaf(wc[0], xr[m + 1], a);
  }
  y[(size_t)c * 2 * T + o] = __fadd_rn(a, b[c]);
}

__global__ void upsample2_k(const float* x, float* y, int T) {
  const int o = blockIdx.x * blockDim.x + threadIdx.x, c = blockIdx.y;
  if (o < 2 * T) y[(size_t)c * 2 * T + o] = x[(size_t)c * T + (o >> 1)];
}

__global__ void conv_strided_k(const float* x, int cin, int lin, const float* w, const float* b, float* y, int lout,
                               int K, int stride, int pad) {
  const int o = blockIdx.x * blockDim.x + threadIdx.x, co = blockIdx.y;
  if (o >= lout) return;
  const float* wc = w + (size_t)co * cin * K;
  float a = 0.f;
  for (int ci = 0; ci < cin; ++ci)
    for (int k = 0; k < K; ++k) {
      const int i = o * stride - pad + k;
      if (i >= 0 && i < lin) a = fmaf(wc[ci * K + k], x[(size_t)ci * lin + i], a);
    }
  y[(size_t)co * lout + o] = __fadd_rn(a, b[co]);
}

__global__ void reflpad1_add_k(const float* x, float* y, int T, const float* r) {
  const int o = blockIdx.x * blockDim.x + threadIdx.x, c = blockIdx.y;
  if (o > T) return;
  const float v = o == 0 ? x[(size_t)c * T + 1] : x[(size_t)c * T + o - 1];
  y[(size_t)c * (T + 1) + o] = __fadd_rn(v, r[(size_t)c * (T + 1) + o]);
}

__global__ void add3_scale_k(const float* a, const float* b, const float* c, float* y, size_t n, float scale) {
  for (size_t i = blockIdx.x * (size_t)blockDim.x + threadIdx.x; i < n; i += (size_t)gridDim.x * blockDim.x)
    y[i] = __fmul_rn(__fadd_rn(__fadd_rn(a[i], b[i]), c[i]), scale);
}
__global__ void add_inplace_k(float* y, const float* x, size_t n) {
  for (size_t i = blockIdx.x * (size_t)blockDim.x + threadIdx.x; i < n; i += (size_t)gridDim.x * blockDim.x)
    y[i] = __fadd_rn(y[i], x[i]);
}

// ------------------------------------------------------------------------------------------------- SineGen
__global__ void sg_rad_k(SineGenArgs a, float scale_n, float inv_sr) {
  const int t = blockIdx.x * blockDim.x + threadIdx.x;
  if (t >= a.L) return;
  int src = (int)floorf((float)t * scale_n);
  src = min(src, a.F2 - 1);
  const float f0u = a.f0[src];
  a.uv[t] = f0u > 10.f ? 1.f : 0.f;
  for (int h = 0; h < 9; ++h) {
    const float fn = __fmul_rn(f0u, (float)(h + 1));
    float r = fmodf(__fmul_rn(fn, inv_sr), 1.0f);
    if (t == 0 && h > 0) {
      float u = torch_uniform_x(a.seed, h, a.off0);
      u = (u == 1.0f) ? 0.0f : u;  // uniform_kernel reverses curand's (0,1] to [0,1)
      r = __fadd_rn(r, u);
    }
    a.rad[(size_t)h * a.L + t] = r;
  }
}

// downsample (linear, align_corners=False, scale 1/300) + sequential cumsum over frames, x2, x pi, x300
__global__ void sg_phase_k(SineGenArgs a) {
  const int h = threadIdx.x;
  if (h >= 9) return;
  const float rw = 300.0f;  // float(1.0 / (1/300))
  const float* r = a.rad + (size_t)h * a.L;
  float acc = 0.f;
  for (int f = 0; f < a.F2; ++f) {
    float src = rw * (f + 0.5f) - 0.5f;
    src = src < 0.f ? 0.f : src;
    const int w1 = (int)src;
    const int w1p = (w1 < a.L - 1) ? 1 : 0;
    const float l1 = src - w1;
    const float l0 = 1.0f - l1;
    const float v = l0 * r[w1] + l1 * r[w1 + w1p];
    acc = __fadd_rn(acc, v);
    const float ph = __fmul_rn(__fmul_rn(acc, 2.0f), kPiF);
    a.phase_ds[(size_t)h * a.F2 + f] = __fmul_rn(ph, 300.0f);
  }
}

// upsample (linear, scale 300) -> sin -> *0.1 -> *uv + noise -> l_linear(9->1) -> tanh
__global__ void sg_merge_k(SineGenArgs a, float rw, unsigned long long off1, int grid) {
  const int t = blockIdx.x * blockDim.x + threadIdx.x;
  if (t >= a.L) return;
  float src = rw * (t + 0.5f) - 0.5f;
  src = src < 0.f ? 0.f : src;
  const int w1 = (int)src;
  const int w1p = (w1 < a.F2 - 1) ? 1 : 0;
  const float l1 = src - w1;
  const float l0 = 1.0f - l1;
  const float uv = a.uv[t];
  const float namp = __fadd_rn(__fmul_rn(uv, 0.003f), __fmul_rn(__fmul_rn(1.0f - uv, 0.1f), 1.0f / 3.0f));
  const long long S = 256LL * grid;
  const long long L = a.L;
  float acc = 0.f;
  for (int h = 0; h < 9; ++h) {
    const float* p = a.phase_ds + (size_t)h * a.F2;
    const float up = l0 * p[w1] + l1 * p[w1 + w1p];
    const float sine = __fmul_rn(sinf(up), 0.1f);
    // randn_like(sine_waves): memory order [h][t], li = h*L + t; grid-stride: li = idx + n*4S + ii*S
    const long long li = (long long)h * L + t;
    const long long n = li / (4 * S);
    const long long rr = li - n * 4 * S;
    const int ii = (int)(rr / S);
    const long long idx = rr - (long long)ii * S;
    curandStatePhilox4_32_10_t st;
    curand_init(a.seed, (unsigned long long)idx, off1 + 4ULL * (unsigned long long)n, &st);
    const float4 g = curand_normal4(&st);
    const float z = ii == 0 ? g.x : ii == 1 ? g.y : ii == 2 ? g.z : g.w;
    const float sw = __fadd_rn(__fmul_rn(sine, uv), __fmul_rn(namp, z));
    acc = fmaf(a.l_w[h], sw, acc);
  }
  a.har_src[t] = tanhf(__fadd_rn(acc, a.l_b[0]));
}

// ------------------------------------------------------------------------------------------------- STFT
__constant__ float c_cos20[20], c_sin20[20];

__global__ void stft20_k(const float* x, int L, const float* win, float* har, int frames) {
  const int f = blockIdx.x * blockDim.x + threadIdx.x;
  if (f >= frames) return;
  float v[20];
  for (int n = 0; n < 20; ++n) {
    int i = 5 * f + n - 10;
    if (i < 0) i = -i;
    if (i >= L) i = 2 * (L - 1) - i;
    v[n] = __fmul_rn(x[i], win[n]);
  }
  // Samples are paired around n = 10 (cos/sin of n = 10 +- j are equal / opposite for an integer bin k), so a frame
  // that is symmetric about its centre (frame 0 under reflect padding) gets an imaginary part of exactly +0, as the
  // reference FFT does: its phase is then 0 or +pi, never -pi (a 2*pi jump in the noise-conv input).
  for (int k = 0; k <= 10; ++k) {
    float re = v[0];
    re = fmaf(v[10], c_cos20[(10 * k) % 20], re);
    float im = 0.f;
    for (int j = 1; j < 10; ++j) {
      const int m = (k * (10 + j)) % 20;
      re = fmaf(v[10 + j] + v[10 - j], c_cos20[m], re);
      im = fmaf(-(v[10 + j] - v[10 - j]), c_sin20[m], im);
    }
    har[(size_t)k * frames + f] = hypotf(re, im);
    har[(size_t)(11 + k) * frames + f] = atan2f(im, re);
  }
}

// frames of irfft(n=20) * window, written per frame: tmp[f][n]
__global__ void istft_frames_k(const float* x, int frames, const float* win, float* tmp) {
  const int f = blockIdx.x * blockDim.x + threadIdx.x;
  if (f >= frames) return;
  float re[11], im[11];
  for (int k = 0; k <= 10; ++k) {
    const float mag = expf(x[(size_t)k * frames + f]);
    const float ph = sinf(x[(size_t)(11 + k) * frames + f]);
    re[k] = mag * cosf(ph);
    im[k] = mag * sinf(ph);
  }
  for (int n = 0; n < 20; ++n) {
    float s = re[0];
    s = __fadd_rn(s, (n & 1) ? -re[10] : re[10]);
    float t2 = 0.f;
    for (int k = 1; k <= 9; ++k) {
      const int m = (k * n) % 20;
      t2 = fmaf(re[k], c_cos20[m], t2);
      t2 = fmaf(-im[k], c_sin20[m], t2);
    }
    s = fmaf(2.f, t2, s);
    tmp[(size_t)f * 20 + n] = __fmul_rn(s * (1.0f / 20.0f), win[n]);
  }
}

__global__ void istft_ola_k(const float* tmp, int frames, const float* win, float* out, int nout) {
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= nout) return;
  const int s = i + 10;  // padded coordinate
  int f0 = (s - 19 + 4) / 5;
  if (f0 < 0) f0 = 0;
  float y = 0.f, e = 0.f;
  for (int f = f0; f < frames && 5 * f <= s; ++f) {
    const int n = s - 5 * f;
    if (n < 0 || n >= 20) continue;
    y = __fadd_rn(y, tmp[(size_t)f * 20 + n]);
    e = __fadd_rn(e, __fmul_rn(win[n], win[n]));
  }
  out[i] = y / e;
}


// ------------------------------------------------------------------------------------------------- batch GEMV
// Y[m][n] = act(dot(X[m], W[n]) + bias[n]) + R[m][n] for M <= 64 rows: one warp per output column n holds W[n] in
// registers (lane l owns k = l + 32 i) and loops over the rows. Per (m, n): lane partial sums in ascending i, then a
// fixed xor-butterfly over the 32 lanes. The order depends only on K, never on M: rows are batch-invariant.
template <int KPL>
__global__ void __launch_bounds__(128) gemv_rows_k(const float* __restrict__ X, int ldx, const float* __restrict__ W,
                                                    const float* __restrict__ bias, float* Y, int ldy, int M, int N,
                                                    int K, int act, const float* R, int ldr) {
  const int lane = threadIdx.x & 31;
  const int n = blockIdx.x * 4 + (threadIdx.x >> 5);
  if (n >= N) return;
  float w[KPL];
  const float* wr = W + (size_t)n * K;
#pragma unroll
  for (int i = 0; i < KPL; ++i) {
    const int k = lane + 32 * i;
    w[i] = k < K ? __ldg(wr + k) : 0.f;
  }
  const float bn = bias ? __ldg(bias + n) : 0.f;
  for (int m = 0; m < M; ++m) {
    const float* xr = X + (size_t)m * ldx;
    float a = 0.f;
#pragma unroll
    for (int i = 0; i < KPL; ++i) {
      const int k = lane + 32 * i;
      if (k < K) a = fmaf(xr[k], w[i], a);
    }
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) a += __shfl_xor_sync(0xffffffffu, a, o);
    if (lane == 0) {
      float v = bias ? __fadd_rn(a, bn) : a;
      v = act_apply(act, v);
      if (R) v = __fadd_rn(v, R[(size_t)m * ldr + n]);
      Y[(size_t)m * ldy + n] = v;
    }
  }
}

// Same GEMV with bf16-stored weights widened exactly in registers (the writer checkpoint is bf16: load_state_dict
// widens it to fp32 exactly, so the products and their order are identical to the fp32 kernel; half the bytes).
template <int KPL>
__global__ void __launch_bounds__(128) gemv_rows_bf16_k(const float* __restrict__ X, int ldx,
                                                         const unsigned short* __restrict__ W,
                                                         const float* __restrict__ bias, float* Y, int ldy, int M,
                                                         int N, int K, int act, const float* R, int ldr) {
  const int lane = threadIdx.x & 31;
  const int n = blockIdx.x * 4 + (threadIdx.x >> 5);
  if (n >= N) return;
  float w[KPL];
  const unsigned short* wr = W + (size_t)n * K;
#pragma unroll
  for (int i = 0; i < KPL; ++i) {
    const int k = lane + 32 * i;
    w[i] = k < K ? __uint_as_float((unsigned)__ldg(wr + k) << 16) : 0.f;
  }
  const float bn = bias ? __ldg(bias + n) : 0.f;
  for (int m = 0; m < M; ++m) {
    const float* xr = X + (size_t)m * ldx;
    float a = 0.f;
#pragma unroll
    for (int i = 0; i < KPL; ++i) {
      const int k = lane + 32 * i;
      if (k < K) a = fmaf(xr[k], w[i], a);
    }
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) a += __shfl_xor_sync(0xffffffffu, a, o);
    if (lane == 0) {
      float v = bias ? __fadd_rn(a, bn) : a;
      v = act_apply(act, v);
      if (R) v = __fadd_rn(v, R[(size_t)m * ldr + n]);
      Y[(size_t)m * ldy + n] = v;
    }
  }
}

// LayerNorm(x[m]) fused into the GEMV: every warp recomputes the row statistics with exactly layernorm_k's operation
// order (lane-strided sums, the same xor butterfly, (x - mean) * rstd * g + b), so the result is bit-identical to
// layernorm + gemv_rows_bf16 with one launch fewer. K must equal the LayerNorm width (<= 32 * KPL).
template <int KPL>
__global__ void __launch_bounds__(128) gemv_ln_rows_bf16_k(const float* __restrict__ X, int ldx,
                                                            const float* __restrict__ g, const float* __restrict__ gb,
                                                            float eps, const unsigned short* __restrict__ W,
                                                            const float* __restrict__ bias, float* Y, int ldy, int M,
                                                            int N, int K, int act) {
  const int lane = threadIdx.x & 31;
  const int n = blockIdx.x * 4 + (threadIdx.x >> 5);
  if (n >= N) return;
  float w[KPL], gg[KPL], bb[KPL];
  const unsigned short* wr = W + (size_t)n * K;
#pragma unroll
  for (int i = 0; i < KPL; ++i) {
    const int k = lane + 32 * i;
    w[i] = k < K ? __uint_as_float((unsigned)__ldg(wr + k) << 16) : 0.f;
    gg[i] = k < K ? __ldg(g + k) : 0.f;
    bb[i] = k < K ? __ldg(gb + k) : 0.f;
  }
  const float bn = bias ? __ldg(bias + n) : 0.f;
  for (int m = 0; m < M; ++m) {
    const float* xr = X + (size_t)m * ldx;
    float xv[KPL];
    float s = 0.f;
#pragma unroll
    for (int i = 0; i < KPL; ++i) {
      const int k = lane + 32 * i;
      xv[i] = k < K ? xr[k] : 0.f;
      if (k < K) s += xv[i];
    }
    for (int o = 16; o > 0; o >>= 1) s += __shfl_xor_sync(0xffffffffu, s, o);
    const float mean = s / (float)K;
    float q = 0.f;
#pragma unroll
    for (int i = 0; i < KPL; ++i) {
      const int k = lane + 32 * i;
      if (k < K) {
        const float d = xv[i] - mean;
        q = fmaf(d, d, q);
      }
    }
    for (int o = 16; o > 0; o >>= 1) q += __shfl_xor_sync(0xffffffffu, q, o);
    const float rstd = 1.f / sqrtf(q / (float)K + eps);
    float a = 0.f;
#pragma unroll
    for (int i = 0; i < KPL; ++i) {
      const int k = lane + 32 * i;
      if (k < K) {
        const float h = (xv[i] - mean) * rstd * gg[i] + bb[i];
        a = fmaf(h, w[i], a);
      }
    }
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) a += __shfl_xor_sync(0xffffffffu, a, o);
    if (lane == 0) {
      float v = bias ? __fadd_rn(a, bn) : a;
      Y[(size_t)m * ldy + n] = act_apply(act, v);
    }
  }
}

// step bookkeeping: lenself[b] = t[b] + 1 (self-attention length incl. the current token)
__global__ void step_len_k(StepState st, int* lenself, int B) {
  const int b = blockIdx.x * blockDim.x + threadIdx.x;
  if (b < B) {
    const int t = st.t[b];
    lenself[b] = t + 1 <= st.tmax ? t + 1 : st.tmax;
  }
}


// ---- cuFFT-based STFT pieces (the reference's torch.stft / torch.istft call cuFFT; same inputs -> same FFT bits)
// frames[f][n] = x_reflect_padded[5f + n] * win[n]   (torch.stft center=True, pad_mode="reflect")
__global__ void stft_frames_k(const float* x, int L, const float* win, float* fr, int frames) {
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= frames * 20) return;
  const int f = i / 20, n = i % 20;
  int j = 5 * f + n - 10;
  if (j < 0) j = -j;
  if (j >= L) j = 2 * (L - 1) - j;
  fr[i] = __fmul_rn(x[j], win[n]);
}
// har[k][f] = |X|, har[11 + k][f] = angle(X) from the r2c output X[f][k] (torch.abs / torch.angle)
__global__ void polar_k(const float2* X, float* har, int frames) {
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= frames * 11) return;
  const int f = i / 11, k = i % 11;
  const float2 z = X[i];
  har[(size_t)k * frames + f] = hypotf(z.x, z.y);
  har[(size_t)(11 + k) * frames + f] = atan2f(z.y, z.x);
}
// istft input: Z[f][k] = exp(x[k][f]) * (cos(sin(x[11+k][f])), sin(sin(x[11+k][f])))
__global__ void spec_k(const float* x, float2* Z, int frames) {
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= frames * 11) return;
  const int f = i / 11, k = i % 11;
  const float mag = expf(x[(size_t)k * frames + f]);
  const float ph = sinf(x[(size_t)(11 + k) * frames + f]);
  Z[i] = make_float2(__fmul_rn(mag, cosf(ph)), __fmul_rn(mag, sinf(ph)));
}
// c2r output y[f][n] (unnormalised) -> overlap-add of (y * (1/20)) * win, / sum(win^2), centre trimmed
__global__ void istft_ola2_k(const float* y, int frames, const float* win, float* out, int nout) {
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= nout) return;
  const int s = i + 10;
  int f0 = (s - 19 + 4) / 5;
  if (f0 < 0) f0 = 0;
  float acc = 0.f, e = 0.f;
  for (int f = f0; f < frames && 5 * f <= s; ++f) {
    const int n = s - 5 * f;
    if (n < 0 || n >= 20) continue;
    acc = __fadd_rn(acc, __fmul_rn(__fmul_rn(y[(size_t)f * 20 + n], 0.05f), win[n]));
    e = __fadd_rn(e, __fmul_rn(win[n], win[n]));
  }
  out[i] = acc / e;
}

}  // namespace

// ================================================================================================= host API
void set_gemm_workspace(float* p, size_t floats) {
  g_ws = p;
  g_ws_floats = floats;
}
void gemm(cudaStream_t s, const float* X, int ldx, const float* W, const float* bias, float* Y, int ldy, int M, int N,
          int K, int act, const float* R, int ldr) {
  gemm_launch(s, X, ldx, nullptr, W, bias, Y, ldy, M, N, K, act, R, ldr);
}
void gemm_rows(cudaStream_t s, const float* X, int ldx, const int* rows, const float* W, const float* bias, float* Y,
               int ldy, int M, int N, int K, int act) {
  gemm_launch(s, X, ldx, rows, W, bias, Y, ldy, M, N, K, act, nullptr, 0);
}
void layernorm(cudaStream_t s, const float* X, int ldx, float* Y, int ldy, int M, int N, const float* g, const float* b,
               float eps) {
  if (M > 0) layernorm_k<<<cdiv(M, 4), 128, 0, s>>>(X, ldx, Y, ldy, M, N, g, b, eps);
}
void layernorm_ch_leaky(cudaStream_t s, const float* X, float* Y, int C, int T, const float* g, const float* b,
                        float eps, float slope) {
  layernorm_ch_leaky_k<<<cdiv(T, 128), 128, 0, s>>>(X, Y, C, T, g, b, eps, slope);
}
void attn_full(cudaStream_t s, const float* qkv, float* out, const int* off, const int* seg, int T, int D, int H) {
  if (T > 0) attn_full_k<<<dim3(T, H), 128, 0, s>>>(qkv, out, off, seg, D);
}
void attn_step(cudaStream_t s, const float* q, int ldq, const float* K, long long kbs, const float* V, long long vbs,
               const int* len, float* out, int ldo, int B, int D, int H, const float* append_k, const float* append_v,
               int lda, float* Kw, float* Vw) {
  attn_step_k<<<dim3(B, H), 128, 0, s>>>(q, ldq, K, kbs, V, vbs, len, out, ldo, D, append_k, append_v, lda, Kw, Vw);
}
void step_input(cudaStream_t s, const StepState& st, const float* H, const float* tok_emb, float* x, int B, int D) {
  step_input_k<<<B, 128, 0, s>>>(st, H, tok_emb, x, D);
}
void head_decide(cudaStream_t s, const StepState& st, const float* logits, int ldl, int k, int C,
                 const float* code_emb, float inv_temp, int B, int D) {
  head_decide_k<<<B, 256, 0, s>>>(st, logits, ldl, k, C, code_emb, inv_temp, D, nullptr, 0, nullptr, nullptr);
}
void head_logits_lb(cudaStream_t s, const StepState& st, const float* hid, int ldh, const unsigned short* W2,
                    const float* b2, float* logits, int ldl, int k, int C, const float* code_emb, float inv_temp, int B,
                    int D, int* counter) {
  head_logits_lb_k<<<cdiv(C, 8), 256, 0, s>>>(st, hid, ldh, W2, b2, logits, ldl, B, k, C, code_emb, inv_temp, D,
                                               counter);
}
void head_logits_decide(cudaStream_t s, const StepState& st, const float* hid, int ldh, const unsigned short* W2,
                        const float* b2, int k, int C, const float* code_emb, float inv_temp, int B, int D) {
  head_decide_k<<<B, 256, 0, s>>>(st, nullptr, 0, k, C, code_emb, inv_temp, D, hid, ldh, W2, b2);
}
void gemv_ln_rows_bf16(cudaStream_t s, const float* X, int ldx, const float* g, const float* gb, float eps,
                       const unsigned short* W, const float* bias, float* Y, int ldy, int M, int N, int K, int act) {
  if (M <= 0 || N <= 0) return;
  const dim3 grid(cdiv(N, 4));
  const int kpl = cdiv(K, 32);
  if (kpl <= 12) gemv_ln_rows_bf16_k<12><<<grid, 128, 0, s>>>(X, ldx, g, gb, eps, W, bias, Y, ldy, M, N, K, act);
  else gemv_ln_rows_bf16_k<24><<<grid, 128, 0, s>>>(X, ldx, g, gb, eps, W, bias, Y, ldy, M, N, K, act);
}
void step_finish(cudaStream_t s, const StepState& st, int B, int D) { step_finish_k<<<B, 128, 0, s>>>(st, D); }
void gemv_rows(cudaStream_t s, const float* X, int ldx, const float* W, const float* bias, float* Y, int ldy, int M,
               int N, int K, int act, const float* R, int ldr) {
  if (M <= 0 || N <= 0) return;
  const dim3 g(cdiv(N, 4));
  const int kpl = cdiv(K, 32);
  if (kpl <= 4) gemv_rows_k<4><<<g, 128, 0, s>>>(X, ldx, W, bias, Y, ldy, M, N, K, act, R, ldr);
  else if (kpl <= 8) gemv_rows_k<8><<<g, 128, 0, s>>>(X, ldx, W, bias, Y, ldy, M, N, K, act, R, ldr);
  else if (kpl <= 12) gemv_rows_k<12><<<g, 128, 0, s>>>(X, ldx, W, bias, Y, ldy, M, N, K, act, R, ldr);
  else if (kpl <= 24) gemv_rows_k<24><<<g, 128, 0, s>>>(X, ldx, W, bias, Y, ldy, M, N, K, act, R, ldr);
  else if (kpl <= 48) gemv_rows_k<48><<<g, 128, 0, s>>>(X, ldx, W, bias, Y, ldy, M, N, K, act, R, ldr);
  else gemm_launch(s, X, ldx, nullptr, W, bias, Y, ldy, M, N, K, act, R, ldr);  // K > 1536: not used by Mithi
}
void gemv_rows_bf16(cudaStream_t s, const float* X, int ldx, const unsigned short* W, const float* bias, float* Y,
                    int ldy, int M, int N, int K, int act, const float* R, int ldr) {
  if (M <= 0 || N <= 0) return;
  const dim3 g(cdiv(N, 4));
  const int kpl = cdiv(K, 32);
  if (kpl <= 4) gemv_rows_bf16_k<4><<<g, 128, 0, s>>>(X, ldx, W, bias, Y, ldy, M, N, K, act, R, ldr);
  else if (kpl <= 8) gemv_rows_bf16_k<8><<<g, 128, 0, s>>>(X, ldx, W, bias, Y, ldy, M, N, K, act, R, ldr);
  else if (kpl <= 12) gemv_rows_bf16_k<12><<<g, 128, 0, s>>>(X, ldx, W, bias, Y, ldy, M, N, K, act, R, ldr);
  else if (kpl <= 24) gemv_rows_bf16_k<24><<<g, 128, 0, s>>>(X, ldx, W, bias, Y, ldy, M, N, K, act, R, ldr);
  else gemv_rows_bf16_k<48><<<g, 128, 0, s>>>(X, ldx, W, bias, Y, ldy, M, N, K, act, R, ldr);
}
void step_len(cudaStream_t s, const StepState& st, int* lenself, int B) {
  step_len_k<<<cdiv(B, 64), 64, 0, s>>>(st, lenself, B);
}

void expo_table(cudaStream_t s, unsigned long long seed, int jbase, int rows, int C, float* out) {
  expo_table_k<<<rows, 256, 0, s>>>(seed, jbase, C, out);
}
void writer_embed_ex(cudaStream_t s, const int* ids, const int* has, const int* wrow, const float* tok_emb,
                     const float* wordp, const float* no_word, const float* spk_emb, const float* lang_emb,
                     const int* seg, const int* seg_spk, const int* seg_lang, float* x, int T, int D) {
  if (T > 0)
    writer_embed_k<<<T, 128, 0, s>>>(ids, has, wrow, tok_emb, wordp, no_word, spk_emb, lang_emb, seg, seg_spk,
                                     seg_lang, x, D);
}
void writer_pos(cudaStream_t s, const float* x, float* y, const float* w, const float* b, const int* off,
                const int* seg, int T, int D) {
  if (T > 0) writer_pos_k<<<T, 128, 0, s>>>(x, y, w, b, off, seg, D);
}
void bert_embed(cudaStream_t s, const int* ids, const int* off, const int* seg, const float* word, const float* type0,
                const float* pos, float* out, int T, int E) {
  if (T > 0) bert_embed_k<<<T, 128, 0, s>>>(ids, off, seg, word, type0, pos, out, E);
}
void word_pool(cudaStream_t s, const float* h, const int* owner, int Ttok, float* out, int W, int D) {
  if (W > 0) word_pool_k<<<W, 256, 0, s>>>(h, owner, Ttok, out, D);
}
void embed_cm(cudaStream_t s, const int* ids, const float* emb, float* out, int T, int C) {
  embed_cm_k<<<dim3(cdiv(T, 128), C), 128, 0, s>>>(ids, emb, out, T, C);
}
void expand_frames(cudaStream_t s, const float* x, int Tin, const int* tof, float* out, int C, int F) {
  expand_frames_k<<<dim3(cdiv(F, 128), C), 128, 0, s>>>(x, Tin, tof, out, F);
}
void conv1_k3s2(cudaStream_t s, const float* in, int Lin, const float* w, const float* b, float* out, int Lout) {
  conv1_k3s2_k<<<cdiv(Lout, 128), 128, 0, s>>>(in, Lin, w, b, out, Lout);
}
void copy_ch(cudaStream_t s, const float* src, float* dst, int C, int T, int c0) {
  copy_ch_k<<<dim3(cdiv(T, 128), C), 128, 0, s>>>(src, dst, T, c0);
}
void adain_fold_affine(cudaStream_t s, const float* x, int C, int T, const float* gamma, const float* beta,
                       const float* w_in, const float* b_in, float eps, float* scale, float* shift) {
  adain_fold_affine_k<<<C, 256, 0, s>>>(x, C, T, gamma, beta, w_in, b_in, eps, scale, shift);
}
void affine_leaky(cudaStream_t s, const float* x, float* y, int C, int T, const float* sc, const float* sh,
                  float slope) {
  affine_leaky_k<<<dim3(cdiv(T, 256), C), 256, 0, s>>>(x, y, T, sc, sh, slope);
}
void dwconvT_k3s2(cudaStream_t s, const float* x, float* y, int C, int T, const float* w, const float* b) {
  dwconvT_k3s2_k<<<dim3(cdiv(2 * T, 256), C), 256, 0, s>>>(x, y, T, w, b);
}
void upsample2(cudaStream_t s, const float* x, float* y, int C, int T) {
  upsample2_k<<<dim3(cdiv(2 * T, 256), C), 256, 0, s>>>(x, y, T);
}
void conv_strided(cudaStream_t s, const float* x, int cin, int lin, const float* w, const float* b, float* y, int cout,
                  int lout, int K, int stride, int pad) {
  conv_strided_k<<<dim3(cdiv(lout, 128), cout), 128, 0, s>>>(x, cin, lin, w, b, y, lout, K, stride, pad);
}
void reflpad1_add(cudaStream_t s, const float* x, float* y, int C, int T, const float* r) {
  reflpad1_add_k<<<dim3(cdiv(T + 1, 256), C), 256, 0, s>>>(x, y, T, r);
}
void add3_scale(cudaStream_t s, const float* a, const float* b, const float* c, float* y, size_t n, float scale) {
  add3_scale_k<<<std::min<size_t>(4096, (n + 255) / 256), 256, 0, s>>>(a, b, c, y, n, scale);
}
void add_inplace(cudaStream_t s, float* y, const float* x, size_t n) {
  add_inplace_k<<<std::min<size_t>(4096, (n + 255) / 256), 256, 0, s>>>(y, x, n);
}

void sinegen_source(cudaStream_t s, const SineGenArgs& a) {
  const float scale_n = (float)(1.0 / 300.0);  // nearest upsample scale (float of 1/scale_factor)
  const float inv_sr = 1.0f / 24000.0f;       // f0 / 24000 = f0 * (1/24000) (ATen div by a CPU scalar)
  sg_rad_k<<<cdiv(a.L, 256), 256, 0, s>>>(a, scale_n, inv_sr);
  sg_phase_k<<<1, 32, 0, s>>>(a);
  // torch.rand(1, 9) consumed counter_offset 4; randn_like(sine_waves) numel 9L with torch's grid policy
  const long long numel = 9LL * a.L;
  long long grid = (numel + 255) / 256;
  const long long cap = (long long)a.sm_count * (a.max_threads_per_sm / 256);
  if (grid > cap) grid = cap;
  sg_merge_k<<<cdiv(a.L, 256), 256, 0, s>>>(a, (float)(1.0 / 300.0), a.off0 + 4, (int)grid);
}

// DFT tables for n_fft = 20. Multiples of pi/2 are exact (0, +-1) so the DC and Nyquist bins of a real input get an
// exactly zero imaginary part (+0), as an FFT does; the phase (atan2) of those bins is then 0 or pi, never -pi.
static void init_tables_impl() {
  float c[20], sn[20];
  for (int m = 0; m < 20; ++m) {
    c[m] = (float)std::cos(2.0 * M_PI * m / 20.0);
    sn[m] = (float)std::sin(2.0 * M_PI * m / 20.0);
    if (m % 5 == 0) {
      const int q = m / 5;  // quarter turns
      c[m] = q == 0 ? 1.f : q == 2 ? -1.f : 0.f;
      sn[m] = q == 1 ? 1.f : q == 3 ? -1.f : 0.f;
    }
  }
  cudaMemcpyToSymbol(c_cos20, c, sizeof(c));
  cudaMemcpyToSymbol(c_sin20, sn, sizeof(sn));
}
void init_tables() { init_tables_impl(); }

void stft20(cudaStream_t s, const float* x, int L, const float* window, float* har, int frames) {
  stft20_k<<<cdiv(frames, 128), 128, 0, s>>>(x, L, window, har, frames);
}

void istft20(cudaStream_t s, const float* x, int frames, const float* window, float* out) {
  // scratch for the windowed frames lives right after `out` (caller allocates 5*(frames-1) + 20*frames floats)
  float* tmp = out + 5 * (frames - 1);
  istft_frames_k<<<cdiv(frames, 128), 128, 0, s>>>(x, frames, window, tmp);
  const int nout = 5 * (frames - 1);
  istft_ola_k<<<cdiv(nout, 256), 256, 0, s>>>(tmp, frames, window, out, nout);
}

void stft_frames(cudaStream_t s, const float* x, int L, const float* win, float* fr, int frames) {
  stft_frames_k<<<cdiv(frames * 20, 256), 256, 0, s>>>(x, L, win, fr, frames);
}
void stft_polar(cudaStream_t s, const void* X, float* har, int frames) {
  polar_k<<<cdiv(frames * 11, 256), 256, 0, s>>>(static_cast<const float2*>(X), har, frames);
}
void istft_spec(cudaStream_t s, const float* x, void* Z, int frames) {
  spec_k<<<cdiv(frames * 11, 256), 256, 0, s>>>(x, static_cast<float2*>(Z), frames);
}
void istft_ola(cudaStream_t s, const float* y, int frames, const float* win, float* out) {
  const int nout = 5 * (frames - 1);
  istft_ola2_k<<<cdiv(nout, 256), 256, 0, s>>>(y, frames, win, out, nout);
}

void to_pcm16_host(const float* x, size_t n, int16_t* out) {
  for (size_t i = 0; i < n; ++i) {
    float v = x[i];
    v = v < -1.f ? -1.f : (v > 1.f ? 1.f : v);
    double d = std::nearbyint((double)v * 32768.0);
    d = d < -32768.0 ? -32768.0 : (d > 32767.0 ? 32767.0 : d);
    out[i] = (int16_t)d;
  }
}

}  // namespace mk

// kernels/gpu/vieneu/vn_codec.cu: fp32 kernels for the MOSS-Audio-Tokenizer-Nano decoder (plan item VIENEU-34).
// Bottleneck addressed (initial profile): the vendor streaming codec costs ~40 ms + ~4 ms per *reserved* slot per
// call (frame-by-frame loop, a full cat+copy of each layer's context cache, per-row host syncs). Here a call decodes
// k frames of n live rows in one pass per layer, keys live in a per-slot ring written in place, and the windowed
// causal attention reads the ring directly (no gather, no cat). Built with -fmad=false so element-wise maths
// rounds like torch's eager kernels (one rounding per op).
#include <cuda_runtime.h>

#include <cfloat>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>

#include "vn_kernels.h"

namespace vn {
namespace {

__global__ void k_rlfq_sum(const int* __restrict__ codes, int nq, const float* __restrict__ table,
                           float* __restrict__ z) {
  const int t = blockIdx.x;
  for (int d = threadIdx.x; d < 512; d += blockDim.x) {
    float acc = 0.f;
    for (int q = 0; q < nq; ++q) acc = acc + table[((size_t)q * 1024 + codes[t * 16 + q]) * 512 + d];
    z[(size_t)t * 512 + d] = acc;
  }
}

// out[l*h + j][c] = in[l][c*h + j] (+ bias[c*h + j])  (PatchedPretransform.decode in token-major layout)
__global__ void k_unpatch(const float* __restrict__ in, const float* __restrict__ bias, int ntok, int cin, int h,
                          float* __restrict__ out) {
  const size_t n = (size_t)ntok * cin;
  const int cout = cin / h;
  for (size_t e = blockIdx.x * (size_t)blockDim.x + threadIdx.x; e < n; e += (size_t)gridDim.x * blockDim.x) {
    const size_t l = e / cin;
    const int ci = (int)(e % cin);
    const int c = ci / h, j = ci % h;
    float v = in[e];
    if (bias) v = v + bias[ci];
    out[(l * h + j) * cout + c] = v;
  }
}

__device__ __forceinline__ float wsum(float v) {
#pragma unroll
  for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
  return v;
}

// LayerNorm over D (256): one warp per row; mean, biased variance, (x-mean)*rsqrt(var+eps)*w + b
__global__ void k_layernorm(const float* __restrict__ x, const float* __restrict__ w, const float* __restrict__ b,
                            float* __restrict__ y, int M, int D, float eps) {
  const int row = blockIdx.x * 4 + (threadIdx.x >> 5), lane = threadIdx.x & 31;
  if (row >= M) return;
  const float* xr = x + (size_t)row * D;
  float s = 0.f;
  for (int d = lane; d < D; d += 32) s += xr[d];
  const float mean = wsum(s) / (float)D;
  float v = 0.f;
  for (int d = lane; d < D; d += 32) {
    const float t = xr[d] - mean;
    v += t * t;
  }
  const float rs = rsqrtf(wsum(v) / (float)D + eps);
  for (int d = lane; d < D; d += 32) y[(size_t)row * D + d] = (xr[d] - mean) * rs * w[d] + b[d];
}

// RoPE (interleaved pairs, vendor apply_rope) on q and k, write k and v into each row's ring at pos % cap.
// Thread per (token, head, pair).
__global__ void k_rope_write(CodecAttnArgs a, float* __restrict__ qbuf) {
  const int H = 4, D = 64;
  const size_t total = (size_t)a.n * a.T * H * (D / 2);
  const float c = (float)(-std::log((double)a.max_period) * 2.0 / D);
  for (size_t e = blockIdx.x * (size_t)blockDim.x + threadIdx.x; e < total; e += (size_t)gridDim.x * blockDim.x) {
    const int i = (int)(e % (D / 2));
    const int h = (int)((e / (D / 2)) % H);
    const size_t tok = e / ((D / 2) * H);
    const int b = (int)(tok / a.T), t = (int)(tok % a.T);
    const int slot = a.slots[b];
    const long pos = (long)a.fdone[slot] * a.tpf + t;
    const float* row = a.qkv + tok * 768;
    float qr = row[h * D + 2 * i], qi = row[h * D + 2 * i + 1];
    float kr = row[256 + h * D + 2 * i], ki = row[256 + h * D + 2 * i + 1];
    if (a.max_period > 0.f) {
      const float freq = expf((float)i * c);
      const float ang = freq * (float)pos;
      const float rr = cosf(ang), ri = sinf(ang);
      const float qor = qr * rr - qi * ri, qoi = qr * ri + qi * rr;
      const float kor = kr * rr - ki * ri, koi = kr * ri + ki * rr;
      qr = qor; qi = qoi; kr = kor; ki = koi;
    }
    qbuf[tok * 256 + h * D + 2 * i] = qr;
    qbuf[tok * 256 + h * D + 2 * i + 1] = qi;
    const size_t rbase = (size_t)slot * a.slot_stride + ((size_t)h * a.cap + (size_t)(pos % a.cap)) * D;
    a.kring[rbase + 2 * i] = kr;
    a.kring[rbase + 2 * i + 1] = ki;
    a.vring[rbase + 2 * i] = row[512 + h * D + 2 * i];
    a.vring[rbase + 2 * i + 1] = row[512 + h * D + 2 * i + 1];
  }
}

// Windowed causal attention over the ring: one THREAD per query. Block = (row b, head h, up to 128 consecutive
// queries); the block streams the union of its queries' windows through shared memory in tiles of 32 keys (one
// read of K/V per (row, head) when all of a row's queries fit one block, as at the 400 Hz stage: 4 frames x 32).
// Each thread keeps q[64] and o[64] in registers; K/V tile reads are warp-broadcast (no bank conflicts); online
// softmax per tile. Query at position pq sees keys pk with 0 <= pq - pk < ctx and pk >= 0.
constexpr int TQ = 128, TK = 32;
__global__ void __launch_bounds__(TQ) k_codec_attn(CodecAttnArgs a, const float* __restrict__ qbuf) {
  const int b = blockIdx.x, h = blockIdx.y, q0 = blockIdx.z * TQ;
  const int tid = threadIdx.x;
  __shared__ __align__(16) float Ks[TK][64];
  __shared__ __align__(16) float Vs[TK][64];
  const int slot = a.slots[b];
  const long p0 = (long)a.fdone[slot] * a.tpf;
  const int nq = min(TQ, a.T - q0);
  const bool live = tid < nq;
  const long pq = p0 + q0 + tid;
  float q[64], o[64];
  {
    const float4* qr = reinterpret_cast<const float4*>(qbuf + ((size_t)b * a.T + q0 + (live ? tid : 0)) * 256 + h * 64);
#pragma unroll
    for (int i = 0; i < 16; ++i) {
      const float4 v = qr[i];
      q[4 * i] = v.x * 0.125f; q[4 * i + 1] = v.y * 0.125f; q[4 * i + 2] = v.z * 0.125f; q[4 * i + 3] = v.w * 0.125f;
    }
  }
#pragma unroll
  for (int d = 0; d < 64; ++d) o[d] = 0.f;
  float m = -FLT_MAX, l = 0.f;
  const long kfirst = max(0L, p0 + q0 - a.ctx + 1);
  const long klast = p0 + q0 + nq - 1;
  const float* kr = a.kring + (size_t)slot * a.slot_stride + (size_t)h * a.cap * 64;
  const float* vr = a.vring + (size_t)slot * a.slot_stride + (size_t)h * a.cap * 64;
  for (long kb = kfirst; kb <= klast; kb += TK) {
    __syncthreads();
    for (int e = tid; e < TK * 16; e += TQ) {
      const int r = e >> 4, c4 = e & 15;
      const long pk = kb + r;
      float4 kv = make_float4(0.f, 0.f, 0.f, 0.f), vv = kv;
      if (pk <= klast) {
        const size_t ri = (size_t)(pk % a.cap) * 64;
        kv = reinterpret_cast<const float4*>(kr + ri)[c4];
        vv = reinterpret_cast<const float4*>(vr + ri)[c4];
      }
      reinterpret_cast<float4*>(&Ks[r][0])[c4] = kv;
      reinterpret_cast<float4*>(&Vs[r][0])[c4] = vv;
    }
    __syncthreads();
    float s[TK];
    float tmax = -FLT_MAX;
#pragma unroll
    for (int j = 0; j < TK; ++j) {
      const long pk = kb + j;
      const float4* k4 = reinterpret_cast<const float4*>(&Ks[j][0]);
      float a0 = 0.f, a1 = 0.f, a2 = 0.f, a3 = 0.f;
#pragma unroll
      for (int i = 0; i < 16; ++i) {
        const float4 kv = k4[i];
        a0 = fmaf(q[4 * i], kv.x, a0);
        a1 = fmaf(q[4 * i + 1], kv.y, a1);
        a2 = fmaf(q[4 * i + 2], kv.z, a2);
        a3 = fmaf(q[4 * i + 3], kv.w, a3);
      }
      const bool ok = live && pk <= klast && pq - pk >= 0 && pq - pk < a.ctx;
      s[j] = ok ? (a0 + a1) + (a2 + a3) : -FLT_MAX;
      tmax = fmaxf(tmax, s[j]);
    }
    if (tmax == -FLT_MAX) continue;  // no visible key in this tile for this query (uniform per thread)
    const float mn = fmaxf(m, tmax);
    const float corr = (m == -FLT_MAX) ? 0.f : expf(m - mn);
    l *= corr;
#pragma unroll
    for (int d = 0; d < 64; ++d) o[d] *= corr;
#pragma unroll
    for (int j = 0; j < TK; ++j) {
      const float p = s[j] == -FLT_MAX ? 0.f : expf(s[j] - mn);
      l += p;
      const float4* v4 = reinterpret_cast<const float4*>(&Vs[j][0]);
#pragma unroll
      for (int i = 0; i < 16; ++i) {
        const float4 vv = v4[i];
        o[4 * i] = fmaf(p, vv.x, o[4 * i]);
        o[4 * i + 1] = fmaf(p, vv.y, o[4 * i + 1]);
        o[4 * i + 2] = fmaf(p, vv.z, o[4 * i + 2]);
        o[4 * i + 3] = fmaf(p, vv.w, o[4 * i + 3]);
      }
    }
    m = mn;
  }
  if (live) {
    const float inv = 1.f / l;
    float4* outr = reinterpret_cast<float4*>(a.out + ((size_t)b * a.T + q0 + tid) * 256 + h * 64);
#pragma unroll
    for (int i = 0; i < 16; ++i)
      outr[i] = make_float4(o[4 * i] * inv, o[4 * i + 1] * inv, o[4 * i + 2] * inv, o[4 * i + 3] * inv);
  }
}

__global__ void k_scale_add(float* __restrict__ x, const float* __restrict__ y, const float* __restrict__ sc, int M,
                            int D) {
  const size_t n = (size_t)M * D;
  for (size_t e = blockIdx.x * (size_t)blockDim.x + threadIdx.x; e < n; e += (size_t)gridDim.x * blockDim.x) {
    const float t = sc[e % D] * y[e];
    x[e] = x[e] + t;
  }
}
__global__ void k_gelu(float* __restrict__ x, size_t n) {
  for (size_t e = blockIdx.x * (size_t)blockDim.x + threadIdx.x; e < n; e += (size_t)gridDim.x * blockDim.x) {
    const float v = x[e];
    x[e] = 0.5f * v * (1.f + erff(v * 0.70710678118654752440f));
  }
}
__global__ void k_stereo_mean(const float* __restrict__ f, int n, float* __restrict__ m) {
  for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += gridDim.x * blockDim.x)
    m[i] = (f[2 * i] + f[2 * i + 1]) / 2.f;
}
__global__ void k_fdone_add(int* fdone, const int* slots, int n, int k) {
  const int i = threadIdx.x;
  if (i < n) fdone[slots[i]] += k;
}

__global__ void k_gather_codes(const int16_t* ring, int R, const int* slots, const int* first, int k, int* out) {
  const int b = blockIdx.x, q = threadIdx.x & 15, j = threadIdx.x >> 4;
  if (j < k) out[((size_t)b * k + j) * 16 + q] = ring[((size_t)slots[b] * R + (first[b] + j) % R) * 16 + q];
}

// fp32 GEMM Y[M][N] = X[M][K] * W[N][K]^T (both row-major), split over K in fixed chunks of 256.
// Block = 64x64 outputs, 256 threads (4x4 each), K steps of 8 through shared memory with the next step prefetched
// into registers. Each output is the sum, in chunk order, of fmaf chains over k in order inside each 256-wide
// chunk: the split depends only on K, never on M or on the other rows, so a codec row's audio does not depend on
// what else is in the call (batch-invariant; cuBLAS does not promise that across M). No TF32 (X tier).
constexpr int kSplitK = 256;
__global__ void __launch_bounds__(256) k_sgemm_nt(const float* __restrict__ X, const float* __restrict__ W,
                                                  float* __restrict__ P, int M, int N, int K) {
  __shared__ float As[8][68];
  __shared__ float Bs[8][68];
  const int tid = threadIdx.x, tx = tid & 15, ty = tid >> 4;
  const int m0 = blockIdx.y * 64, n0 = blockIdx.x * 64, kc = blockIdx.z;
  const int kb = kc * kSplitK, ke = min(K, kb + kSplitK);
  float acc[4][4];
#pragma unroll
  for (int i = 0; i < 4; ++i)
#pragma unroll
    for (int j = 0; j < 4; ++j) acc[i][j] = 0.f;
  // loader: 256 threads x 2 floats = 64 rows x 8 k for A and for B
  const int lr = tid >> 2, lk = (tid & 3) * 2;
  const bool am = m0 + lr < M, bn = n0 + lr < N;
  const float* xa = X + (size_t)(am ? m0 + lr : 0) * K + lk;
  const float* wb = W + (size_t)(bn ? n0 + lr : 0) * K + lk;
  float2 a = am ? *reinterpret_cast<const float2*>(xa + kb) : make_float2(0.f, 0.f);
  float2 b = bn ? *reinterpret_cast<const float2*>(wb + kb) : make_float2(0.f, 0.f);
  for (int k0 = kb; k0 < ke; k0 += 8) {
    As[lk][lr] = a.x; As[lk + 1][lr] = a.y;
    Bs[lk][lr] = b.x; Bs[lk + 1][lr] = b.y;
    __syncthreads();
    if (k0 + 8 < ke) {  // prefetch the next k step while this one is multiplied
      a = am ? *reinterpret_cast<const float2*>(xa + k0 + 8) : make_float2(0.f, 0.f);
      b = bn ? *reinterpret_cast<const float2*>(wb + k0 + 8) : make_float2(0.f, 0.f);
    }
#pragma unroll
    for (int kk = 0; kk < 8; ++kk) {
      const float4 av = *reinterpret_cast<const float4*>(&As[kk][ty * 4]);
      const float4 bv = *reinterpret_cast<const float4*>(&Bs[kk][tx * 4]);
      const float ar[4] = {av.x, av.y, av.z, av.w}, br[4] = {bv.x, bv.y, bv.z, bv.w};
#pragma unroll
      for (int i = 0; i < 4; ++i)
#pragma unroll
        for (int j = 0; j < 4; ++j) acc[i][j] = fmaf(ar[i], br[j], acc[i][j]);
    }
    __syncthreads();
  }
  float* out = P + (size_t)kc * M * N;
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    const int m = m0 + ty * 4 + i;
    if (m >= M) continue;
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      const int n = n0 + tx * 4 + j;
      if (n < N) out[(size_t)m * N + n] = acc[i][j];
    }
  }
}
__global__ void k_sum_split(const float* __restrict__ P, float* __restrict__ Y, size_t MN, int S) {
  for (size_t e = blockIdx.x * (size_t)blockDim.x + threadIdx.x; e < MN; e += (size_t)gridDim.x * blockDim.x) {
    float v = P[e];
    for (int s = 1; s < S; ++s) v = v + P[(size_t)s * MN + e];
    Y[e] = v;
  }
}
float* g_split_ws = nullptr;  // engine-provided workspace for the K-split partials (sgemm_set_workspace)
size_t g_split_ws_floats = 0;

int grid_for(size_t n) {
  size_t g = (n + 255) / 256;
  return (int)(g > 4096 ? 4096 : (g == 0 ? 1 : g));
}

}  // namespace

void sgemm_set_workspace(float* ws, size_t floats) {
  g_split_ws = ws;
  g_split_ws_floats = floats;
}
void sgemm_nt(const float* X, const float* W, float* Y, int M, int N, int K, cudaStream_t s) {
  const int S = (K + kSplitK - 1) / kSplitK;
  const dim3 grid((N + 63) / 64, (M + 63) / 64, S);
  if (S == 1) {
    k_sgemm_nt<<<grid, 256, 0, s>>>(X, W, Y, M, N, K);
    return;
  }
  if (!g_split_ws || (size_t)S * M * N > g_split_ws_floats) {
    std::fprintf(stderr, "vn sgemm_nt: split workspace too small (%d x %d x %d)\n", S, M, N);
    std::abort();
  }
  k_sgemm_nt<<<grid, 256, 0, s>>>(X, W, g_split_ws, M, N, K);
  k_sum_split<<<grid_for((size_t)M * N), 256, 0, s>>>(g_split_ws, Y, (size_t)M * N, S);
}
void rlfq_sum(const int* codes, int ntok, int nq, const float* table, float* z, cudaStream_t s) {
  k_rlfq_sum<<<ntok, 128, 0, s>>>(codes, nq, table, z);
}
void add_bias_unpatch(const float* in, const float* bias, int ntok, int cin, int h, float* out, cudaStream_t s) {
  k_unpatch<<<grid_for((size_t)ntok * cin), 256, 0, s>>>(in, bias, ntok, cin, h, out);
}
void unpatch(const float* in, int ntok, int cin, int h, float* out, cudaStream_t s) {
  k_unpatch<<<grid_for((size_t)ntok * cin), 256, 0, s>>>(in, nullptr, ntok, cin, h, out);
}
void layernorm(const float* x, const float* w, const float* b, float* y, int M, int D, float eps, cudaStream_t s) {
  k_layernorm<<<(M + 3) / 4, 128, 0, s>>>(x, w, b, y, M, D, eps);
}
void codec_rope_write(const CodecAttnArgs& a, float* qbuf, cudaStream_t s) {
  k_rope_write<<<grid_for((size_t)a.n * a.T * 4 * 32), 256, 0, s>>>(a, qbuf);
}
void codec_attn(const CodecAttnArgs& a, const float* qbuf, cudaStream_t s) {
  k_codec_attn<<<dim3(a.n, 4, (a.T + TQ - 1) / TQ), TQ, 0, s>>>(a, qbuf);
}
void scale_add(float* x, const float* y, const float* scale, int M, int D, cudaStream_t s) {
  k_scale_add<<<grid_for((size_t)M * D), 256, 0, s>>>(x, y, scale, M, D);
}
void gelu(float* x, size_t n, cudaStream_t s) { k_gelu<<<grid_for(n), 256, 0, s>>>(x, n); }
void stereo_mean(const float* flat, int nsamp, float* mono, cudaStream_t s) {
  k_stereo_mean<<<grid_for((size_t)nsamp), 256, 0, s>>>(flat, nsamp, mono);
}
void gather_codes(const int16_t* ring, int R, const int* slots, const int* first, int n, int k, int* out,
                  cudaStream_t s) {
  k_gather_codes<<<n, 64, 0, s>>>(ring, R, slots, first, k, out);
}
void fdone_add(int* fdone, const int* slots, int n, int k, cudaStream_t s) {
  k_fdone_add<<<1, 128, 0, s>>>(fdone, slots, n, k);
}

}  // namespace vn

extern "C" void vn_kreg_codec_attn(void) {}

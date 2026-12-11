// Chatterbox Turbo T3 (GPT-2 medium speech-token LM) kernels, FP32 throughout (X tier: the reference runs FP32).
//
// One source for HIP (RX 7900 XTX, gfx1100, wave32) and CUDA (development checks). Every kernel is
// batch-invariant: a row's output bits never depend on which other rows share the launch, because each output
// element is reduced in one fixed order (fixed K order per thread, fixed tree across threads, no atomics in
// float accumulations, split counts fixed per weight shape and never per batch size).
//
// Layouts (all row-major, fp32):
//   hidden h[row][1024]; HF GPT-2 Conv1D weights W[in][out] (y = x @ W + b);
//   K/V caches: shared voice prefix kp/vp[pos][1024] per layer; per-request positions live in a paged pool
//   kc/vc[page][64][1024] per layer, page = pt[slot*mps + t/64], t = pos - prefix_len (pages handed out by the host);
//   a 1024-wide row is 16 heads x 64 dims, head-major, as GPT-2 splits it.
#pragma once
#include <cuda_fp16.h>
#include <stdint.h>

#if defined(MM_HIP)
#define MM_SHFL_XOR(v, m) __shfl_xor((v), (m), 32)
#define MM_LDCG(p) (*(p))  // after __threadfence(), which invalidates AMD's non-coherent L0/L1
#else
#define MM_SHFL_XOR(v, m) __shfl_xor_sync(0xffffffffu, (v), (m), 32)
#define MM_LDCG(p) __ldcg(p)  // L2 load, never a stale L1 line
#endif

namespace vct3 {

constexpr int D = 1024;      // n_embd
constexpr int NH = 16;       // heads
constexpr int HD = 64;       // head dim
constexpr int FF = 4096;     // MLP width
constexpr int NL = 24;       // layers
constexpr int VS = 6563;     // speech vocab (6561 codes + start + stop)
constexpr int VS_PAD = 6592; // head columns padded to a multiple of 32 (zero weights, never sampled)
constexpr int START_TOK = 6561;
constexpr int STOP_TOK = 6562;
constexpr int MAXL = 2048;   // max attended positions (prefix + suffix)
constexpr int PRES_WORDS = (VS + 31) / 32;
constexpr int PAGE = 64;     // KV positions per page

// One row of a ragged step. Prefill rows of a request and decode rows of other requests share one launch.
struct RowDesc {
  int slot;  // request slot; -1 = the shared voice prefix
  int pos;   // absolute position (prefix included); GPT-2 adds wpe[pos]
  int kind;  // 0 text token, 1 speech token `tok`, 2 speech token next_tok[slot], 3 external embedding row `tok`
  int tok;
};

// Per-slot sampling state (device arrays indexed by slot).
struct SlotState {
  int* next_tok;       // last sampled token
  int* gen_count;      // tokens sampled so far
  int* done;           // 1 after stop token or cap
  int* max_new;        // cap on sampled tokens (reference: 1 + max_gen_len 1000 = 1001)
  uint32_t* presence;  // [slot][PRES_WORDS] repetition-penalty set
  float* temperature;
  int* top_k;
  float* top_p;
  float* rep_penalty;
  uint64_t* seed;
};

// GEMM epilogues.
enum EpiMode : int { EPI_STORE = 0, EPI_RESID = 1, EPI_GELU = 2, EPI_QKV = 3 };
struct Epi {
  int mode;
  const float* bias;  // [N]
  float* out;         // EPI_STORE/EPI_RESID/EPI_GELU: out[m*ldo + n]
  int ldo;
  // EPI_QKV only
  float* q;           // [M][D]
  float* kc; float* vc;   // this layer's page pools [pages][PAGE][D]
  float* kp; float* vp;   // this layer's prefix caches [P][D]
  const RowDesc* rows;
  const int* pt;          // page table [slot][mps]
  int P, mps;
};

__device__ __forceinline__ size_t kv_row(const int* pt, int mps, int slot, int t) {  // t = pos - P >= 0
  return ((size_t)pt[slot * mps + (t >> 6)] * PAGE + (t & (PAGE - 1))) * D;
}

__device__ __forceinline__ float gelu_new(float x) {
  // HF NewGELUActivation: 0.5*x*(1+tanh(sqrt(2/pi)*(x+0.044715*x^3)))
  const float c = 0.7978845608028654f;
  return 0.5f * x * (1.0f + tanhf(c * (x + 0.044715f * (x * x * x))));
}

__device__ __forceinline__ void epi_apply(const Epi& e, int m, int n, float acc) {
  float v = acc + e.bias[n];
  if (e.mode == EPI_STORE) {
    e.out[(size_t)m * e.ldo + n] = v;
  } else if (e.mode == EPI_RESID) {
    float* p = e.out + (size_t)m * e.ldo + n;
    *p = *p + v;
  } else if (e.mode == EPI_GELU) {
    e.out[(size_t)m * e.ldo + n] = gelu_new(v);
  } else {  // EPI_QKV
    if (n < D) {
      e.q[(size_t)m * D + n] = v;
    } else {
      const int which = n >= 2 * D;  // 0: K, 1: V
      const int c = n - D - which * D;
      const RowDesc r = e.rows[m];
      float* base;
      if (r.slot < 0) base = (which ? e.vp : e.kp) + (size_t)r.pos * D;
      else base = (which ? e.vc : e.kc) + kv_row(e.pt, e.mps, r.slot, r.pos - e.P);
      base[c] = v;
    }
  }
}

// y[m][n] = sum_k x[m][k] * W[k][n], then the epilogue (or a split-K partial).
// grid (N/32, splits), block 256. Thread cq = tid&7 owns 4 columns; kg = tid>>3 owns the contiguous k range
// [kbeg + kg*KPT, kbeg + (kg+1)*KPT) of this split. Its W values are loaded once into registers and reused for
// every 8-row tile of x, so weights are read from DRAM once per step whatever the batch size.
// Reduction order of every output, independent of M: ascending k inside a thread, then k-groups 0..31 in order
// (through shared memory), then splits 0..S-1 in order (by the last block of the tile, below).
template <int KPT>
__global__ __launch_bounds__(256) void k_gemm(const float* __restrict__ x, int M, int K,
                                              const float* __restrict__ W, int N,
                                              float* __restrict__ part, unsigned* __restrict__ tile_count, Epi e) {
  __shared__ float red[32][8][33];
  __shared__ int s_last;
  const int tid = threadIdx.x, cq = tid & 7, kg = tid >> 3;
  const int nblk = blockIdx.x * 32;
  const int n0 = nblk + cq * 4;
  const int split = blockIdx.y;
  const int k0 = split * (32 * KPT) + kg * KPT;
  float4 w[KPT];
#pragma unroll
  for (int j = 0; j < KPT; ++j) w[j] = *reinterpret_cast<const float4*>(W + (size_t)(k0 + j) * N + n0);
  for (int m0 = 0; m0 < M; m0 += 8) {
    const int mrows = min(8, M - m0);
    float acc[8][4];
#pragma unroll
    for (int r = 0; r < 8; ++r) acc[r][0] = acc[r][1] = acc[r][2] = acc[r][3] = 0.f;
#pragma unroll
    for (int r = 0; r < 8; ++r) {
      if (r < mrows) {
        const float4* xr = reinterpret_cast<const float4*>(x + (size_t)(m0 + r) * K + k0);
#pragma unroll
        for (int j4 = 0; j4 < KPT / 4; ++j4) {
          const float4 xv = xr[j4];
          const float xs[4] = {xv.x, xv.y, xv.z, xv.w};
#pragma unroll
          for (int q = 0; q < 4; ++q) {
            const float4 ww = w[4 * j4 + q];
            acc[r][0] = fmaf(xs[q], ww.x, acc[r][0]);
            acc[r][1] = fmaf(xs[q], ww.y, acc[r][1]);
            acc[r][2] = fmaf(xs[q], ww.z, acc[r][2]);
            acc[r][3] = fmaf(xs[q], ww.w, acc[r][3]);
          }
        }
      }
    }
#pragma unroll
    for (int r = 0; r < 8; ++r) {
      red[kg][r][cq * 4 + 0] = acc[r][0];
      red[kg][r][cq * 4 + 1] = acc[r][1];
      red[kg][r][cq * 4 + 2] = acc[r][2];
      red[kg][r][cq * 4 + 3] = acc[r][3];
    }
    __syncthreads();
    {
      const int r = tid >> 5, c = tid & 31;
      if (r < mrows) {
        float s = 0.f;
#pragma unroll 8
        for (int g = 0; g < 32; ++g) s += red[g][r][c];
        const int m = m0 + r, n = nblk + c;
        if (part) part[((size_t)split * M + m) * N + n] = s;
        else epi_apply(e, m, n, s);
      }
    }
    __syncthreads();
  }
  if (!part) return;
  // Split-K: the last block to finish this 32-column tile sums the splits in order 0..S-1 and runs the epilogue
  // (same order as a separate reduce kernel, one launch fewer). The counter is reset for the next GEMM.
  __threadfence();
  __syncthreads();
  if (tid == 0) {
    const unsigned prev = atomicAdd(&tile_count[blockIdx.x], 1u);
    s_last = (prev == gridDim.y - 1);
  }
  __syncthreads();
  if (!s_last) return;
  __threadfence();
  const int S = gridDim.y;
  for (int o = tid; o < M * 32; o += 256) {
    const int m = o >> 5, n = nblk + (o & 31);
    float s = 0.f;
    for (int sp = 0; sp < S; ++sp) s += MM_LDCG(&part[((size_t)sp * M + m) * N + n]);
    epi_apply(e, m, n, s);
  }
  if (tid == 0) tile_count[blockIdx.x] = 0u;
}

// k_gemm with the weights kept in the GGUF's Q8_0 layout: Wq is [N][K/32] blocks of {f16 d; int8 q[32]} (row n of
// the [out][in] GGML tensor). Each thread rebuilds exactly the FP32 values the host dequantiser makes (d * q, one
// rounding) for its KPT x 4 weights, then runs the same FMA order as k_gemm, so outputs are bit-identical to k_gemm
// on the dequantised tensor while reading 34 bytes per 32 weights instead of 128.
template <int KPT>
__global__ __launch_bounds__(256) void k_gemm_q8(const float* __restrict__ x, int M, int K,
                                                 const uint8_t* __restrict__ Wq, int N,
                                                 float* __restrict__ part, unsigned* __restrict__ tile_count, Epi e) {
  __shared__ float red[32][8][33];
  __shared__ int s_last;
  const int tid = threadIdx.x, cq = tid & 7, kg = tid >> 3;
  const int nblk = blockIdx.x * 32;
  const int n0 = nblk + cq * 4;
  const int split = blockIdx.y;
  const int k0 = split * (32 * KPT) + kg * KPT;
  const size_t row_bytes = (size_t)(K / 32) * 34;
  float wv[4][KPT];
#pragma unroll
  for (int c = 0; c < 4; ++c) {
    const uint8_t* blk = Wq + (size_t)(n0 + c) * row_bytes + (size_t)(k0 / 32) * 34;
    const float d = __half2float(__ushort_as_half(*reinterpret_cast<const unsigned short*>(blk)));
    const unsigned short* q2 = reinterpret_cast<const unsigned short*>(blk + 2 + (k0 & 31));  // 2-byte aligned
#pragma unroll
    for (int j = 0; j < KPT / 2; ++j) {
      const unsigned short u = q2[j];
      wv[c][2 * j] = d * (float)(signed char)(u & 0xff);
      wv[c][2 * j + 1] = d * (float)(signed char)(u >> 8);
    }
  }
  float4 w[KPT];
#pragma unroll
  for (int j = 0; j < KPT; ++j) w[j] = make_float4(wv[0][j], wv[1][j], wv[2][j], wv[3][j]);
  for (int m0 = 0; m0 < M; m0 += 8) {
    const int mrows = min(8, M - m0);
    float acc[8][4];
#pragma unroll
    for (int r = 0; r < 8; ++r) acc[r][0] = acc[r][1] = acc[r][2] = acc[r][3] = 0.f;
#pragma unroll
    for (int r = 0; r < 8; ++r) {
      if (r < mrows) {
        const float4* xr = reinterpret_cast<const float4*>(x + (size_t)(m0 + r) * K + k0);
#pragma unroll
        for (int j4 = 0; j4 < KPT / 4; ++j4) {
          const float4 xv = xr[j4];
          const float xs[4] = {xv.x, xv.y, xv.z, xv.w};
#pragma unroll
          for (int q = 0; q < 4; ++q) {
            const float4 ww = w[4 * j4 + q];
            acc[r][0] = fmaf(xs[q], ww.x, acc[r][0]);
            acc[r][1] = fmaf(xs[q], ww.y, acc[r][1]);
            acc[r][2] = fmaf(xs[q], ww.z, acc[r][2]);
            acc[r][3] = fmaf(xs[q], ww.w, acc[r][3]);
          }
        }
      }
    }
#pragma unroll
    for (int r = 0; r < 8; ++r) {
      red[kg][r][cq * 4 + 0] = acc[r][0];
      red[kg][r][cq * 4 + 1] = acc[r][1];
      red[kg][r][cq * 4 + 2] = acc[r][2];
      red[kg][r][cq * 4 + 3] = acc[r][3];
    }
    __syncthreads();
    {
      const int r = tid >> 5, c = tid & 31;
      if (r < mrows) {
        float s = 0.f;
#pragma unroll 8
        for (int g = 0; g < 32; ++g) s += red[g][r][c];
        const int m = m0 + r, n = nblk + c;
        if (part) part[((size_t)split * M + m) * N + n] = s;
        else epi_apply(e, m, n, s);
      }
    }
    __syncthreads();
  }
  if (!part) return;
  __threadfence();
  __syncthreads();
  if (tid == 0) {
    const unsigned prev = atomicAdd(&tile_count[blockIdx.x], 1u);
    s_last = (prev == gridDim.y - 1);
  }
  __syncthreads();
  if (!s_last) return;
  __threadfence();
  const int S = gridDim.y;
  for (int o = tid; o < M * 32; o += 256) {
    const int m = o >> 5, n = nblk + (o & 31);
    float s = 0.f;
    for (int sp = 0; sp < S; ++sp) s += MM_LDCG(&part[((size_t)sp * M + m) * N + n]);
    epi_apply(e, m, n, s);
  }
  if (tid == 0) tile_count[blockIdx.x] = 0u;
}

// Block-wide sum/max over 256 threads (8 waves of 32), identical bits in every thread.
__device__ __forceinline__ float block_sum256(float v, float* sh) {
#pragma unroll
  for (int m = 16; m; m >>= 1) v += MM_SHFL_XOR(v, m);
  __syncthreads();
  if ((threadIdx.x & 31) == 0) sh[threadIdx.x >> 5] = v;
  __syncthreads();
  float t = 0.f;
#pragma unroll
  for (int i = 0; i < 8; ++i) t += sh[i];
  return t;
}

// h[r] = emb(row r) + wpe[pos]   (GPT2Model: inputs_embeds + position_embeds)
// text_q8 (optional): text_emb kept as GGUF Q8_0 rows [vocab][D/32 blocks of {f16 d; int8 q[32]}]; the value d * q is
// the host dequantiser's FP32 value, so h is bit-identical.
__global__ void k_embed(const RowDesc* __restrict__ rows, const float* __restrict__ text_emb,
                        const float* __restrict__ speech_emb, const float* __restrict__ ext,
                        const int* __restrict__ next_tok, const float* __restrict__ wpe, float* __restrict__ h,
                        const uint8_t* __restrict__ text_q8 = nullptr) {
  const int r = blockIdx.x;
  const RowDesc d = rows[r];
  if (d.kind == 0 && text_q8) {
    const uint8_t* row = text_q8 + (size_t)d.tok * (D / 32) * 34;
    const float* p = wpe + (size_t)d.pos * D;
    for (int i = threadIdx.x; i < D; i += blockDim.x) {
      const uint8_t* blk = row + (size_t)(i >> 5) * 34;
      const float sc = __half2float(__ushort_as_half(*reinterpret_cast<const unsigned short*>(blk)));
      h[(size_t)r * D + i] = sc * (float)(signed char)blk[2 + (i & 31)] + p[i];
    }
    return;
  }
  const float* e;
  if (d.kind == 0) e = text_emb + (size_t)d.tok * D;
  else if (d.kind == 1) e = speech_emb + (size_t)d.tok * D;
  else if (d.kind == 2) e = speech_emb + (size_t)next_tok[d.slot] * D;
  else e = ext + (size_t)d.tok * D;
  const float* p = wpe + (size_t)d.pos * D;
  for (int i = threadIdx.x; i < D; i += blockDim.x) h[(size_t)r * D + i] = e[i] + p[i];
}

// out[i] = LayerNorm(h[map ? map[i] : i]) * g + b, eps 1e-5, biased variance (torch.nn.LayerNorm).
__global__ __launch_bounds__(256) void k_layernorm(const float* __restrict__ h, const int* __restrict__ map,
                                                   const float* __restrict__ g, const float* __restrict__ b,
                                                   float* __restrict__ out) {
  __shared__ float sh[8];
  const int i = blockIdx.x;
  const int src = map ? map[i] : i;
  const float4 v = reinterpret_cast<const float4*>(h + (size_t)src * D)[threadIdx.x];
  const float mean = block_sum256((v.x + v.y) + (v.z + v.w), sh) * (1.0f / D);
  const float dx = v.x - mean, dy = v.y - mean, dz = v.z - mean, dw = v.w - mean;
  const float var = block_sum256((dx * dx + dy * dy) + (dz * dz + dw * dw), sh) * (1.0f / D);
  const float rs = rsqrtf(var + 1e-5f);
  const float4 gg = reinterpret_cast<const float4*>(g)[threadIdx.x];
  const float4 bb = reinterpret_cast<const float4*>(b)[threadIdx.x];
  float4 o;
  o.x = dx * rs * gg.x + bb.x;
  o.y = dy * rs * gg.y + bb.y;
  o.z = dz * rs * gg.z + bb.z;
  o.w = dw * rs * gg.w + bb.w;
  reinterpret_cast<float4*>(out + (size_t)i * D)[threadIdx.x] = o;
}

// Chunked causal attention ("flash-decoding" with fixed 64-position chunks, aligned to KV pages).
// Pass 1, grid (rows, heads, MAXL/64), block 64: chunk c of a row covers positions [64c, min(64c+64, pos+1));
// it writes its max m, sum l and unnormalised sum of p*v. Pass 2, grid (rows, heads), block 64: merges the
// chunks in order 0..C-1. Chunking depends only on the row's own length, so results are batch-invariant.
constexpr int ACH = 64;
constexpr int MAXC = MAXL / ACH;
__global__ __launch_bounds__(64) void k_attn_chunk(const RowDesc* __restrict__ rows, const float* __restrict__ q,
                                                   const float* __restrict__ kc, const float* __restrict__ vc,
                                                   const float* __restrict__ kp, const float* __restrict__ vp,
                                                   const int* __restrict__ pt, int P, int mps,
                                                   float* __restrict__ pm, float* __restrict__ pl,
                                                   float* __restrict__ pacc, int fc) {
  __shared__ float qs[HD];
  __shared__ float ps[ACH];
  __shared__ float sh[2];
  const int r = blockIdx.x, hh = blockIdx.y, c = blockIdx.z, tid = threadIdx.x;
  const RowDesc d = rows[r];
  const int L = d.pos + 1;
  const int t0 = c * ACH;
  if (t0 >= L) return;
  if (c < fc && t0 + ACH <= L) return;  // a full shared-prefix chunk: computed by k_attn_prefix
  const int cnt = min(ACH, L - t0);
  const int sl = d.slot < 0 ? 0 : d.slot;
  qs[tid] = q[(size_t)r * D + hh * HD + tid];
  __syncthreads();
  const int t = t0 + tid;
  float s = -INFINITY;
  if (tid < cnt) {
    const float* kr = (t < P) ? (kp + (size_t)t * D + hh * HD) : (kc + kv_row(pt, mps, sl, t - P) + hh * HD);
    const float4* k4 = reinterpret_cast<const float4*>(kr);
    float a = 0.f;
#pragma unroll
    for (int i = 0; i < HD / 4; ++i) {
      const float4 kv = k4[i];
      a = fmaf(qs[4 * i + 0], kv.x, a);
      a = fmaf(qs[4 * i + 1], kv.y, a);
      a = fmaf(qs[4 * i + 2], kv.z, a);
      a = fmaf(qs[4 * i + 3], kv.w, a);
    }
    s = a * 0.125f;
  }
  float m = s;
#pragma unroll
  for (int o = 16; o; o >>= 1) m = fmaxf(m, MM_SHFL_XOR(m, o));
  if ((tid & 31) == 0) sh[tid >> 5] = m;
  __syncthreads();
  m = fmaxf(sh[0], sh[1]);
  const float p = (tid < cnt) ? expf(s - m) : 0.f;
  ps[tid] = p;
  float l = p;
#pragma unroll
  for (int o = 16; o; o >>= 1) l += MM_SHFL_XOR(l, o);
  __syncthreads();
  if ((tid & 31) == 0) sh[tid >> 5] = l;
  __syncthreads();
  l = sh[0] + sh[1];
  float acc = 0.f;  // thread = one of the 64 head dims
  for (int j = 0; j < cnt; ++j) {
    const int tj = t0 + j;
    const float* vr = (tj < P) ? (vp + (size_t)tj * D + hh * HD) : (vc + kv_row(pt, mps, sl, tj - P) + hh * HD);
    acc = fmaf(ps[j], vr[tid], acc);
  }
  const size_t base = ((size_t)r * NH + hh) * MAXC + c;
  pacc[base * HD + tid] = acc;
  if (tid == 0) { pm[base] = m; pl[base] = l; }
}

// Shared-prefix pass (cascade attention): chunks c < fc lie entirely inside the shared voice prefix (64c + 64 <= P),
// so their K/V are the same for every row. One block per (head, chunk, 8 rows) loads the chunk's K and V into shared
// memory once and computes the partials of 8 rows, 4 rows at a time (one 64-thread group per row). Per row the
// arithmetic is exactly k_attn_chunk's (same dot-product order, same shuffle trees, same p*v order), so the partials
// are bit-identical and the result stays batch-invariant; only the K/V traffic changes (once per 8 rows, not per row).
constexpr int APG = 4;  // row groups per block (64 threads each)
constexpr int ARB = 8;  // rows per block
__global__ __launch_bounds__(256) void k_attn_prefix(const RowDesc* __restrict__ rows, int n, const float* __restrict__ q,
                                                     const float* __restrict__ kp, const float* __restrict__ vp,
                                                     float* __restrict__ pm, float* __restrict__ pl,
                                                     float* __restrict__ pacc) {
  __shared__ __align__(16) float sk[ACH][HD + 4];  // +4: row stride 68 floats, conflict-free 128-bit row reads
  __shared__ __align__(16) float sv[ACH][HD];
  __shared__ float qs[APG][HD];
  __shared__ float ps[APG][ACH];
  __shared__ float sh[APG][2];
  const int hh = blockIdx.x, c = blockIdx.y, r0 = blockIdx.z * ARB;
  const int t0 = c * ACH;
  for (int i = threadIdx.x; i < ACH * HD / 4; i += 256) {
    const int t = i / (HD / 4), c4 = i % (HD / 4);
    *reinterpret_cast<float4*>(&sk[t][c4 * 4]) = reinterpret_cast<const float4*>(kp + (size_t)(t0 + t) * D + hh * HD)[c4];
    *reinterpret_cast<float4*>(&sv[t][c4 * 4]) = reinterpret_cast<const float4*>(vp + (size_t)(t0 + t) * D + hh * HD)[c4];
  }
  const int g = threadIdx.x >> 6, tid = threadIdx.x & 63;
  for (int it = 0; it < ARB / APG; ++it) {  // uniform trip count: every thread reaches every __syncthreads
    const int r = r0 + it * APG + g;
    const bool ok = r < n && rows[r].pos + 1 >= t0 + ACH;
    qs[g][tid] = ok ? q[(size_t)r * D + hh * HD + tid] : 0.f;
    __syncthreads();
    const float4* k4 = reinterpret_cast<const float4*>(&sk[tid][0]);
    float a = 0.f;
#pragma unroll
    for (int i = 0; i < HD / 4; ++i) {
      const float4 kv = k4[i];
      a = fmaf(qs[g][4 * i + 0], kv.x, a);
      a = fmaf(qs[g][4 * i + 1], kv.y, a);
      a = fmaf(qs[g][4 * i + 2], kv.z, a);
      a = fmaf(qs[g][4 * i + 3], kv.w, a);
    }
    const float s = a * 0.125f;
    float m = s;
#pragma unroll
    for (int o = 16; o; o >>= 1) m = fmaxf(m, MM_SHFL_XOR(m, o));
    if ((tid & 31) == 0) sh[g][tid >> 5] = m;
    __syncthreads();
    m = fmaxf(sh[g][0], sh[g][1]);
    const float p = expf(s - m);
    ps[g][tid] = p;
    float l = p;
#pragma unroll
    for (int o = 16; o; o >>= 1) l += MM_SHFL_XOR(l, o);
    __syncthreads();
    if ((tid & 31) == 0) sh[g][tid >> 5] = l;
    __syncthreads();
    l = sh[g][0] + sh[g][1];
    float acc = 0.f;
    for (int j = 0; j < ACH; ++j) acc = fmaf(ps[g][j], sv[j][tid], acc);
    if (ok) {
      const size_t base = ((size_t)r * NH + hh) * MAXC + c;
      pacc[base * HD + tid] = acc;
      if (tid == 0) { pm[base] = m; pl[base] = l; }
    }
    __syncthreads();  // qs/ps/sh are reused by the next 4 rows
  }
}

__global__ __launch_bounds__(64) void k_attn_merge(const RowDesc* __restrict__ rows, const float* __restrict__ pm,
                                                   const float* __restrict__ pl, const float* __restrict__ pacc,
                                                   float* __restrict__ out) {
  const int r = blockIdx.x, hh = blockIdx.y, tid = threadIdx.x;
  const int C = (rows[r].pos + 1 + ACH - 1) / ACH;
  const size_t base = ((size_t)r * NH + hh) * MAXC;
  float M = -INFINITY;
  for (int c = 0; c < C; ++c) M = fmaxf(M, pm[base + c]);
  float l = 0.f, acc = 0.f;
  for (int c = 0; c < C; ++c) {
    const float w = expf(pm[base + c] - M);
    l = fmaf(w, pl[base + c], l);
    acc = fmaf(w, pacc[(base + c) * HD + tid], acc);
  }
  out[(size_t)r * D + hh * HD + tid] = acc / l;
}

// ---------------------------------------------------------------------------------------------------------
// Sampler: the reference's HF processor chain, in its order: temperature -> top-k -> top-p -> repetition
// penalty (applied to the already-filtered logits) -> softmax -> one draw. The draw uses Philox4x32-10 keyed
// by the request seed with the sample index as counter, so it is independent of batch composition.
__device__ __forceinline__ uint4 philox4x32_10(uint4 c, uint2 k) {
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

__device__ __forceinline__ uint32_t f2key(float f) {  // ascending float order -> ascending uint order
  const uint32_t u = __float_as_uint(f);
  return (u & 0x80000000u) ? ~u : (u | 0x80000000u);
}

// Ascending bitonic sort of n2 (power of two, <= 2048) (value, index) pairs with 1024 threads; ties by index.
__device__ void bitonic_sort(float* v, int* ix, int n2) {
  for (int size = 2; size <= n2; size <<= 1) {
    for (int stride = size >> 1; stride > 0; stride >>= 1) {
      for (int t = threadIdx.x; t < n2 / 2; t += blockDim.x) {
        const int lo = 2 * t - (t & (stride - 1));
        const int hi = lo + stride;
        const bool up = ((lo & size) == 0);
        const float a = v[lo], b = v[hi];
        const int ia = ix[lo], ib = ix[hi];
        const bool gt = (a > b) || (a == b && ia > ib);
        if (gt == up) { v[lo] = b; v[hi] = a; ix[lo] = ib; ix[hi] = ia; }
      }
      __syncthreads();
    }
  }
}

// Inclusive prefix sum over n (<= 2048) floats with 1024 threads, fixed order (Hillis-Steele in place, 2 bufs).
__device__ void scan_inclusive(float* a, float* tmp, int n) {
  for (int off = 1; off < n; off <<= 1) {
    for (int t = threadIdx.x; t < n; t += blockDim.x) tmp[t] = a[t] + (t >= off ? a[t - off] : 0.f);
    __syncthreads();
    for (int t = threadIdx.x; t < n; t += blockDim.x) a[t] = tmp[t];
    __syncthreads();
  }
}

__device__ float block_reduce1024(float v, float* sh, bool is_max) {
#pragma unroll
  for (int m = 16; m; m >>= 1) {
    const float o = MM_SHFL_XOR(v, m);
    v = is_max ? fmaxf(v, o) : v + o;
  }
  __syncthreads();
  if ((threadIdx.x & 31) == 0) sh[threadIdx.x >> 5] = v;
  __syncthreads();
  float t = sh[0];
  for (int i = 1; i < 32; ++i) t = is_max ? fmaxf(t, sh[i]) : t + sh[i];
  __syncthreads();
  return t;
}

// grid = number of sampling rows, block 1024. samp_rows[i] = step row whose logits are logits[i].
// Shared memory stays under 48 KB (CUDA static limit): after compaction the logits array is reused as scratch.
__global__ __launch_bounds__(1024) void k_sample(const float* __restrict__ logits, int ldl,
                                                 const RowDesc* __restrict__ rows, const int* __restrict__ samp_rows,
                                                 SlotState st, int* __restrict__ out /*[i][3] slot,tok,done*/) {
  __shared__ float v[VS];
  __shared__ float sv[2048];
  __shared__ int si[2048];
  __shared__ int hist[256];
  __shared__ float shr[32];
  __shared__ int s_sel, s_cnt, s_j0, s_pick, s_tok;
  const int i = blockIdx.x, tid = threadIdx.x;
  const int slot = rows[samp_rows[i]].slot;
  if (st.done[slot]) {
    if (tid == 0) { out[3 * i] = slot; out[3 * i + 1] = -1; out[3 * i + 2] = 1; }
    return;
  }
  const float temp = st.temperature[slot];
  const int gen = st.gen_count[slot];
  uint32_t* pres = st.presence + (size_t)slot * PRES_WORDS;
  for (int j = tid; j < VS; j += 1024) v[j] = logits[(size_t)i * ldl + j] / temp;
  __syncthreads();

  // ---- top-k threshold: key of the k-th largest value (radix select, MSB first) ----
  int kk = min(st.top_k[slot], VS);
  uint32_t prefix = 0, pmask = 0;
  for (int shift = 24; shift >= 0; shift -= 8) {
    for (int b = tid; b < 256; b += 1024) hist[b] = 0;
    __syncthreads();
    for (int j = tid; j < VS; j += 1024) {
      const uint32_t key = f2key(v[j]);
      if ((key & pmask) == prefix) atomicAdd(&hist[(key >> shift) & 255u], 1);
    }
    __syncthreads();
    if (tid == 0) {
      int cum = 0, b = 255;
      for (; b > 0; --b) {
        if (cum + hist[b] >= kk) break;
        cum += hist[b];
      }
      s_sel = b;
      s_cnt = kk - cum;  // rank still needed inside bin b
    }
    __syncthreads();
    prefix |= (uint32_t)s_sel << shift;
    pmask |= 255u << shift;
    kk = s_cnt;
    __syncthreads();
  }
  const uint32_t thr = prefix;  // survivors: key >= thr (ties with the k-th value are kept, as HF does)

  // ---- compact survivors in index order (deterministic): count per contiguous chunk, scan, write ----
  const int per = (VS + 1023) / 1024;
  const int jb = tid * per, je = min(VS, jb + per);
  int cnt = 0;
  for (int j = jb; j < je; ++j) cnt += f2key(v[j]) >= thr;
  sv[tid] = (float)cnt;  // small integers, exact in float
  __syncthreads();
  scan_inclusive(sv, reinterpret_cast<float*>(si), 1024);
  int w = (int)sv[tid] - cnt;
  const int total = (int)sv[1023];
  __syncthreads();
  const int c = min(total, 2048);
  for (int j = jb; j < je; ++j) {
    if (f2key(v[j]) >= thr) {
      if (w < 2048) { sv[w] = v[j]; si[w] = j; }
      ++w;
    }
  }
  int n2 = 1;
  while (n2 < c) n2 <<= 1;
  for (int j = c + tid; j < n2; j += 1024) { sv[j] = INFINITY; si[j] = 0x7fffffff; }
  __syncthreads();
  bitonic_sort(sv, si, n2);  // ascending, like torch.sort(descending=False) in TopPLogitsWarper
  float* tmp = v;            // logits no longer needed: v[0..2047] = work, v[2048..4095] = scan scratch
  float* scr = v + 2048;

  // ---- top-p: drop the ascending prefix whose cumulative probability <= 1 - top_p (keep >= 1) ----
  const float vmax = sv[c - 1];
  for (int j = tid; j < n2; j += 1024) tmp[j] = (j < c) ? expf(sv[j] - vmax) : 0.f;
  __syncthreads();
  float ls = 0.f;
  for (int j = tid; j < c; j += 1024) ls += tmp[j];
  const float tot = block_reduce1024(ls, shr, false);
  for (int j = tid; j < n2; j += 1024) tmp[j] = tmp[j] / tot;
  __syncthreads();
  scan_inclusive(tmp, scr, n2);
  const float cut = 1.0f - st.top_p[slot];
  int lrem = 0;
  for (int j = tid; j < c; j += 1024) lrem += (tmp[j] <= cut) ? 1 : 0;
  const float remf = block_reduce1024((float)lrem, shr, false);
  if (tid == 0) s_j0 = min((int)remf, c - 1);
  __syncthreads();
  const int j0 = s_j0;

  // ---- repetition penalty on the surviving (already filtered) logits ----
  const float rp = st.rep_penalty[slot];
  for (int j = j0 + tid; j < c; j += 1024) {
    const int tok = si[j];
    if ((pres[tok >> 5] >> (tok & 31)) & 1u) sv[j] = sv[j] < 0.f ? sv[j] * rp : sv[j] / rp;
  }
  __syncthreads();

  // ---- softmax over the kept tokens and one inverse-CDF draw ----
  float lm = -INFINITY;
  for (int j = j0 + tid; j < c; j += 1024) lm = fmaxf(lm, sv[j]);
  const float m2 = block_reduce1024(lm, shr, true);
  const int nk = c - j0;
  int nk2 = 1;
  while (nk2 < nk) nk2 <<= 1;
  for (int j = tid; j < nk2; j += 1024) tmp[j] = (j < nk) ? expf(sv[j0 + j] - m2) : 0.f;
  __syncthreads();
  scan_inclusive(tmp, scr, nk2);
  const uint64_t seed = st.seed[slot];
  const uint4 rnd = philox4x32_10(make_uint4((uint32_t)gen, 0u, 0u, 0u),
                                  make_uint2((uint32_t)seed, (uint32_t)(seed >> 32)));
  const float u = (float)(rnd.x >> 8) * (1.0f / 16777216.0f);
  const float target = u * tmp[nk - 1];
  if (tid == 0) s_pick = nk - 1;
  __syncthreads();
  for (int j = tid; j < nk; j += 1024) {  // first j whose cumulative weight exceeds the target
    const float prev = j ? tmp[j - 1] : 0.f;
    if (tmp[j] > target && prev <= target) atomicMin(&s_pick, j);
  }
  __syncthreads();
  if (tid == 0) {
    const int tok = si[j0 + s_pick];
    s_tok = tok;
    st.next_tok[slot] = tok;
    const int g = gen + 1;
    st.gen_count[slot] = g;
    const int dn = (tok == STOP_TOK) || (g >= st.max_new[slot]);
    st.done[slot] = dn;
    out[3 * i] = slot;
    out[3 * i + 1] = tok;
    out[3 * i + 2] = dn;
  }
  __syncthreads();
  // Repetition set: the first draw saw {start token}; from then on it is the generated tokens.
  if (gen == 0) {
    for (int j = tid; j < PRES_WORDS; j += 1024) pres[j] = 0u;
    __syncthreads();
  }
  if (tid == 0) pres[s_tok >> 5] |= 1u << (s_tok & 31);
}

// Admission: reset one slot's sampler state; the first draw's repetition set is {start token}.
__global__ void k_slot_init(SlotState st, int slot, float temp, int top_k, float top_p, float rep, uint64_t seed,
                            int max_new) {
  uint32_t* pres = st.presence + (size_t)slot * PRES_WORDS;
  for (int j = threadIdx.x; j < PRES_WORDS; j += blockDim.x) pres[j] = 0u;
  __syncthreads();
  if (threadIdx.x == 0) {
    pres[START_TOK >> 5] |= 1u << (START_TOK & 31);
    st.next_tok[slot] = START_TOK;
    st.gen_count[slot] = 0;
    st.done[slot] = 0;
    st.max_new[slot] = max_new;
    st.temperature[slot] = temp;
    st.top_k[slot] = top_k;
    st.top_p[slot] = top_p;
    st.rep_penalty[slot] = rep;
    st.seed[slot] = seed;
  }
}

}  // namespace vct3

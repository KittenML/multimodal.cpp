// Mithi v1 Flash HIP kernels (fp32 compute, X tier).
// Stages: IndicBERT + writer.read prefill (row GEMMs, full attention), the batched KV-cached writer step (one HIP graph per
// step over a fixed set of row slots), the fused 13-head sampler, and torch-exact Philox noise (writer multinomial noise
// and the decoder's SineGen randn), so codes and noise match the HIP reference draw for draw.
#pragma once
#include <hip/hip_runtime.h>
#include <rocrand/rocrand_kernel.h>
#include <stdint.h>

namespace mk {

enum { A_NONE = 0, A_RELU = 1, A_GELU_ERF = 2 };

__device__ __forceinline__ float bf16_to_f(uint16_t v) { return __uint_as_float((uint32_t)v << 16); }
__device__ __forceinline__ float ldw(const float* w, size_t i) { return w[i]; }
__device__ __forceinline__ float ldw(const uint16_t* w, size_t i) { return bf16_to_f(w[i]); }

__device__ __forceinline__ float act_f(float v, int act) {
  if (act == A_RELU) return v > 0.f ? v : 0.f;
  if (act == A_GELU_ERF) return (v * 0.5f) * (1.f + erff(v * 0.70710678118654752f));
  return v;
}

// ------------------------------------------------------------------------------------------------------------------
// Row GEMM with fused LayerNorm prologue and bias/activation/residual epilogue:
//   Y[r, n] = res[r, n] + act( sum_k LN(X)[r, k] * W[n, k] + bias[n] )     for r < M, n < N
// W is PyTorch Linear layout (N, K), fp32 or bf16 storage (bf16 widened exactly). M = *m_dev if m_dev, else m.
// Workgroup: 32 output columns x 64 rows (grid.y tiles of 64 rows); 256 threads = 32 cols x 8 row groups, 8 rows each.
// Y must not alias X (other workgroups read X); res may alias Y (same thread reads then writes the element).
#define MK_GN 32
#define MK_GM 64
#define MK_GK 32
template <typename WT>
__global__ __launch_bounds__(256) void k_gemm_rows(const float* __restrict__ X, int ldx, int m, const int* __restrict__ m_dev,
                                                   const WT* __restrict__ W, int N, int K, const float* __restrict__ bias,
                                                   int act, const float* res, int ldr, float* Y, int ldy,
                                                   const float* __restrict__ ln_g, const float* __restrict__ ln_b, float ln_eps) {
  __shared__ float As[MK_GM][MK_GK + 1];
  __shared__ float Ws[MK_GK][MK_GN + 1];
  __shared__ float mu[MK_GM], rs[MK_GM];
  const int M = m_dev ? *m_dev : m;
  const int r0 = blockIdx.y * MK_GM;
  if (r0 >= M) return;
  const int n0 = blockIdx.x * MK_GN;
  const int t = threadIdx.x, col = t & 31, rg = t >> 5;
  const int rows = min(MK_GM, M - r0);
  if (ln_g) {  // row statistics (two-pass, fp32) for this tile's rows: 4 threads per row
    const int rr = t >> 2, q = t & 3;
    float s = 0.f;
    if (rr < rows)
      for (int k = q; k < K; k += 4) s += X[(size_t)(r0 + rr) * ldx + k];
    s += __shfl_xor(s, 1);
    s += __shfl_xor(s, 2);
    const float mean = s / (float)K;
    float v = 0.f;
    if (rr < rows)
      for (int k = q; k < K; k += 4) { float d = X[(size_t)(r0 + rr) * ldx + k] - mean; v += d * d; }
    v += __shfl_xor(v, 1);
    v += __shfl_xor(v, 2);
    if (q == 0) { mu[rr] = mean; rs[rr] = rsqrtf(v / (float)K + ln_eps); }
    __syncthreads();
  }
  float acc[8];
#pragma unroll
  for (int i = 0; i < 8; ++i) acc[i] = 0.f;
  for (int k0 = 0; k0 < K; k0 += MK_GK) {
    // A tile: 64 rows x 32 k (8 per thread), k fastest
#pragma unroll
    for (int i = 0; i < 8; ++i) {
      const int e = t + i * 256, rr = e >> 5, kk = e & 31, k = k0 + kk;
      float a = 0.f;
      if (rr < rows && k < K) {
        a = X[(size_t)(r0 + rr) * ldx + k];
        if (ln_g) a = (a - mu[rr]) * rs[rr] * ln_g[k] + ln_b[k];
      }
      As[rr][kk] = a;
    }
    // W tile: 32 cols x 32 k (4 per thread), k fastest in memory
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      const int e = t + i * 256, c = e >> 5, kk = e & 31, k = k0 + kk, n = n0 + c;
      Ws[kk][c] = (n < N && k < K) ? ldw(W, (size_t)n * K + k) : 0.f;
    }
    __syncthreads();
#pragma unroll 8
    for (int kk = 0; kk < MK_GK; ++kk) {
      const float w = Ws[kk][col];
#pragma unroll
      for (int i = 0; i < 8; ++i) acc[i] = fmaf(As[rg + 8 * i][kk], w, acc[i]);
    }
    __syncthreads();
  }
  const int n = n0 + col;
  if (n >= N) return;
  const float bb = bias ? bias[n] : 0.f;
#pragma unroll
  for (int i = 0; i < 8; ++i) {
    const int rr = rg + 8 * i;
    if (rr >= rows) break;
    float v = act_f(acc[i] + bb, act);
    if (res) v = res[(size_t)(r0 + rr) * ldr + n] + v;
    Y[(size_t)(r0 + rr) * ldy + n] = v;
  }
}

// Skinny split-K GEMM for the writer step and prefill (M = rows, usually <= 64; N, K <= 3072):
//   Y[r, n] = res[r, n] + act( sum_k LN(X)[r, k] * W[n, k] + bias[n] )     for r < M (M = *m_dev if m_dev, else m)
// One workgroup = 16 rows x 32 columns; the 256 threads form 8 K-groups of 32 lanes, each lane owning a 4x4 micro-tile.
// Group g sums its K-slice [g*kper, (g+1)*kper) in increasing k (4 at a time), then the 8 partials are added in group
// order: a fixed per-output order that depends on neither M nor the tile position -> batch-invariant bytes.
// Many workgroups (N/32 x M/16) and no barrier inside the K loop: the updated profile showed the 64-row tiled kernel
// (k_gemm_rows) at 72 us for a 64x384x384 GEMM (12 workgroups, 12 serial barrier-separated K steps).
// Requirements: K % 4 == 0, ldx % 4 == 0, X/W 16-byte / 8-byte aligned rows (true for every writer/prefill tensor).
template <typename WT>
__device__ __forceinline__ void ldw4(const WT* w, float* o);
template <>
__device__ __forceinline__ void ldw4<float>(const float* w, float* o) {
  const float4 v = *(const float4*)w;
  o[0] = v.x; o[1] = v.y; o[2] = v.z; o[3] = v.w;
}
template <>
__device__ __forceinline__ void ldw4<uint16_t>(const uint16_t* w, float* o) {
  const uint2 v = *(const uint2*)w;
  o[0] = __uint_as_float(v.x << 16); o[1] = __uint_as_float(v.x & 0xffff0000u);
  o[2] = __uint_as_float(v.y << 16); o[3] = __uint_as_float(v.y & 0xffff0000u);
}
#define SK_TM 16
#define SK_TN 32
#define SK_KS 8
template <typename WT>
__global__ __launch_bounds__(256) void k_gemm_sk(const float* __restrict__ X, int ldx, int m, const int* __restrict__ m_dev,
                                                 const WT* __restrict__ W, int N, int K, const float* __restrict__ bias, int act,
                                                 const float* res, int ldr, float* Y, int ldy, const float* __restrict__ ln_g,
                                                 const float* __restrict__ ln_b, float ln_eps) {
  __shared__ float part[SK_KS][SK_TM][SK_TN + 1];
  __shared__ float mu[SK_TM], rs[SK_TM];
  const int M = m_dev ? *m_dev : m;
  const int r0 = blockIdx.y * SK_TM;
  if (r0 >= M) return;
  const int n0 = blockIdx.x * SK_TN;
  const int t = threadIdx.x, g = t >> 5, lane = t & 31;
  const int rows = min(SK_TM, M - r0);
  if (ln_g) {  // per-row LayerNorm statistics, two-pass, 16 threads per row (fixed order)
    const int rr = t >> 4, q = t & 15;
    float s = 0.f;
    if (rr < rows)
      for (int k = q; k < K; k += 16) s += X[(size_t)(r0 + rr) * ldx + k];
    s += __shfl_xor(s, 1); s += __shfl_xor(s, 2); s += __shfl_xor(s, 4); s += __shfl_xor(s, 8);
    const float mean = s / (float)K;
    float v = 0.f;
    if (rr < rows)
      for (int k = q; k < K; k += 16) { const float d = X[(size_t)(r0 + rr) * ldx + k] - mean; v += d * d; }
    v += __shfl_xor(v, 1); v += __shfl_xor(v, 2); v += __shfl_xor(v, 4); v += __shfl_xor(v, 8);
    if (q == 0) { mu[rr] = mean; rs[rr] = rsqrtf(v / (float)K + ln_eps); }
    __syncthreads();
  }
  const int kper = (((K + SK_KS - 1) / SK_KS) + 3) & ~3;
  const int kb = min(K, g * kper), ke = min(K, kb + kper);
  const int rb = (lane >> 3) * 4, cb = (lane & 7) * 4;
  float acc[4][4];
#pragma unroll
  for (int i = 0; i < 4; ++i)
#pragma unroll
    for (int j = 0; j < 4; ++j) acc[i][j] = 0.f;
  const float* xr[4];
  bool rv[4];
#pragma unroll
  for (int i = 0; i < 4; ++i) { rv[i] = rb + i < rows; xr[i] = X + (size_t)(r0 + (rv[i] ? rb + i : 0)) * ldx; }
  const WT* wr[4];
  bool cv[4];
#pragma unroll
  for (int j = 0; j < 4; ++j) { cv[j] = n0 + cb + j < N; wr[j] = W + (size_t)(cv[j] ? n0 + cb + j : 0) * K; }
  for (int k = kb; k < ke; k += 4) {
    float xv[4][4], wv[4][4];
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      if (rv[i]) {
        const float4 v = *(const float4*)(xr[i] + k);
        xv[i][0] = v.x; xv[i][1] = v.y; xv[i][2] = v.z; xv[i][3] = v.w;
        if (ln_g) {
          const float m_ = mu[rb + i], s_ = rs[rb + i];
#pragma unroll
          for (int q = 0; q < 4; ++q) xv[i][q] = (xv[i][q] - m_) * s_ * ln_g[k + q] + ln_b[k + q];
        }
      } else {
#pragma unroll
        for (int q = 0; q < 4; ++q) xv[i][q] = 0.f;
      }
    }
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      if (cv[j]) ldw4<WT>(wr[j] + k, wv[j]);
      else {
#pragma unroll
        for (int q = 0; q < 4; ++q) wv[j][q] = 0.f;
      }
    }
#pragma unroll
    for (int q = 0; q < 4; ++q)
#pragma unroll
      for (int i = 0; i < 4; ++i)
#pragma unroll
        for (int j = 0; j < 4; ++j) acc[i][j] = fmaf(xv[i][q], wv[j][q], acc[i][j]);
  }
#pragma unroll
  for (int i = 0; i < 4; ++i)
#pragma unroll
    for (int j = 0; j < 4; ++j) part[g][rb + i][cb + j] = acc[i][j];
  __syncthreads();
  for (int e = t; e < SK_TM * SK_TN; e += 256) {
    const int rr = e / SK_TN, c = e % SK_TN, n = n0 + c;
    if (rr >= rows || n >= N) continue;
    float v = part[0][rr][c];
#pragma unroll
    for (int q = 1; q < SK_KS; ++q) v += part[q][rr][c];
    v = act_f(v + (bias ? bias[n] : 0.f), act);
    if (res) v = res[(size_t)(r0 + rr) * ldr + n] + v;
    Y[(size_t)(r0 + rr) * ldy + n] = v;
  }
}

// Standalone LayerNorm (post-norm ALBERT): out = LN(x + res) * g + b over C columns, one block (256) per row.
__global__ void k_ln(const float* x, int ldx, const float* res, int ldr, const float* __restrict__ g, const float* __restrict__ b,
                     float eps, float* out, int ldo, int C) {
  __shared__ float sh[256];
  const int r = blockIdx.x, t = threadIdx.x;
  float v[4];
  int n = 0;
  float s = 0.f;
  for (int c = t; c < C; c += 256, ++n) {
    float a = x[(size_t)r * ldx + c];
    if (res) a += res[(size_t)r * ldr + c];
    v[n] = a;
    s += a;
  }
  sh[t] = s;
  __syncthreads();
  for (int st = 128; st > 0; st >>= 1) { if (t < st) sh[t] += sh[t + st]; __syncthreads(); }
  const float mean = sh[0] / (float)C;
  __syncthreads();
  float q = 0.f;
  n = 0;
  for (int c = t; c < C; c += 256, ++n) { float d = v[n] - mean; q += d * d; }
  sh[t] = q;
  __syncthreads();
  for (int st = 128; st > 0; st >>= 1) { if (t < st) sh[t] += sh[t + st]; __syncthreads(); }
  const float rstd = rsqrtf(sh[0] / (float)C + eps);
  n = 0;
  for (int c = t; c < C; c += 256, ++n) out[(size_t)r * ldo + c] = (v[n] - mean) * rstd * g[c] + b[c];
}

// Full (unmasked) multi-head attention over one sequence of S rows, head_dim 64. qkv rows: [q | k | v] at column offsets
// 0, kofs, vofs (+ h*64). out[r, h*64 + d]. grid (H, ceil(S/64)), block 64 (one query row per thread).
__global__ __launch_bounds__(64) void k_mha(const float* __restrict__ qkv, int ld, int kofs, int vofs, int S,
                                            float* __restrict__ out, int ldo) {
  __shared__ float Ks[64][65];
  __shared__ float Vs[64][65];
  const int h = blockIdx.x, t = threadIdx.x, qi = blockIdx.y * 64 + t;
  const bool act = qi < S;
  float q[64], acc[64];
  float mx = -INFINITY, l = 0.f;
  for (int d = 0; d < 64; ++d) { q[d] = act ? qkv[(size_t)qi * ld + h * 64 + d] : 0.f; acc[d] = 0.f; }
  for (int j0 = 0; j0 < S; j0 += 64) {
    const int j = j0 + t;
    if (j < S) {
      const float* kr = qkv + (size_t)j * ld + kofs + h * 64;
      const float* vr = qkv + (size_t)j * ld + vofs + h * 64;
      for (int d = 0; d < 64; ++d) { Ks[t][d] = kr[d]; Vs[t][d] = vr[d]; }
    }
    __syncthreads();
    const int jn = min(64, S - j0);
    if (act) {
      for (int jj = 0; jj < jn; ++jj) {
        float sc = 0.f;
        for (int d = 0; d < 64; ++d) sc = fmaf(q[d], Ks[jj][d], sc);
        sc *= 0.125f;
        const float nm = fmaxf(mx, sc);
        const float corr = expf(mx - nm), p = expf(sc - nm);
        l = l * corr + p;
        for (int d = 0; d < 64; ++d) acc[d] = acc[d] * corr + p * Vs[jj][d];
        mx = nm;
      }
    }
    __syncthreads();
  }
  if (act) {
    const float inv = 1.f / l;
    for (int d = 0; d < 64; ++d) out[(size_t)qi * ldo + h * 64 + d] = acc[d] * inv;
  }
}

// IndicBERT embeddings: out[r, 0:128] = LN((wemb[id] + temb) + pemb[r]), eps 1e-12. block 128.
__global__ void k_ib_embed(const int* __restrict__ ids, const float* __restrict__ wemb, const float* __restrict__ pemb,
                           const float* __restrict__ temb, const float* __restrict__ g, const float* __restrict__ b,
                           float* __restrict__ out) {
  __shared__ float sh[128];
  const int r = blockIdx.x, c = threadIdx.x;
  const float v = (wemb[(size_t)ids[r] * 128 + c] + temb[c]) + pemb[(size_t)r * 128 + c];
  sh[c] = v;
  __syncthreads();
  for (int st = 64; st > 0; st >>= 1) { if (c < st) sh[c] += sh[c + st]; __syncthreads(); }
  const float mean = sh[0] / 128.f;
  __syncthreads();
  const float d = v - mean;
  sh[c] = d * d;
  __syncthreads();
  for (int st = 64; st > 0; st >>= 1) { if (c < st) sh[c] += sh[c + st]; __syncthreads(); }
  out[(size_t)r * 128 + c] = d * rsqrtf(sh[0] / 128.f + 1e-12f) * g[c] + b[c];
}

// word vectors: wv[w, c] = mean of h[r, c] over rows r with owner[r] == w (index_add order: increasing r). block 256.
__global__ void k_word_mean(const float* __restrict__ h, const int* __restrict__ owner, int S, int nw, float* __restrict__ wv) {
  const int w = blockIdx.x;
  for (int c = threadIdx.x; c < 768; c += blockDim.x) {
    float s = 0.f, n = 0.f;
    for (int r = 0; r < S; ++r)
      if (owner[r] == w) { s += h[(size_t)r * 768 + c]; n += 1.f; }
    wv[(size_t)w * 768 + c] = s / fmaxf(n, 1.f);
  }
}

// writer.read input: x[t] = (tok[id] + (tw >= 0 ? wproj[tw] : no_word)) + (spk[s] + lang[l]); D = 384. block 128.
__global__ void k_read_input(const int* __restrict__ ids, const int* __restrict__ tw, const float* __restrict__ tok,
                             const float* __restrict__ wproj, const float* __restrict__ no_word, const float* __restrict__ spk,
                             const float* __restrict__ lang, int s, int l, float* __restrict__ x) {
  const int r = blockIdx.x;
  for (int c = threadIdx.x; c < 384; c += blockDim.x) {
    const float wv = tw[r] >= 0 ? wproj[(size_t)tw[r] * 384 + c] : no_word[c];
    x[(size_t)r * 384 + c] = (tok[(size_t)ids[r] * 384 + c] + wv) + (spk[(size_t)s * 384 + c] + lang[(size_t)l * 384 + c]);
  }
}

// x = x + (depthwise conv k7 pad 3 (x) + b); w (384, 7). y must not alias x. block 128.
__global__ void k_dwconv7_add(const float* __restrict__ x, int S, const float* __restrict__ w, const float* __restrict__ b,
                              float* __restrict__ y) {
  const int r = blockIdx.x;
  for (int c = threadIdx.x; c < 384; c += blockDim.x) {
    float s = 0.f;
    for (int k = 0; k < 7; ++k) {
      const int tt = r + k - 3;
      if (tt >= 0 && tt < S) s = fmaf(w[c * 7 + k], x[(size_t)tt * 384 + c], s);
    }
    y[(size_t)r * 384 + c] = x[(size_t)r * 384 + c] + (s + b[c]);
  }
}

// ------------------------------------------------------------------------------------------------------------------
// Batched writer step. Slots hold one piece each; rows r < n_active map to slots via slot_of_row. All per-slot state lives
// on the device, so one captured graph serves every step regardless of which slots are live.
struct SlotState {
  int S;          // encoder tokens
  int pos;        // next encoder token
  int pend;       // a breath token is queued before pos
  int cur_i;      // encoder index of the current token
  int cur_tok;    // current token id
  int last;       // the current token empties the queue
  int t;          // decoder tokens written
  int done;
  int prev_p5, prev_e3;
  int draws;      // multinomial calls so far (Philox offset = 4 * draws)
  int overflow;
  unsigned long long seed;
};

// x[r] = (H[slot, i] + tok[tk]) + prevc[slot]; pops the device-side token queue. block 128.
__global__ void k_step_input(SlotState* __restrict__ st, const int* __restrict__ slot_of_row, const int* __restrict__ n_active,
                             const int* __restrict__ enc_ids, int Smax, const float* __restrict__ H, const float* __restrict__ tok,
                             const float* __restrict__ prevc, int* __restrict__ dec_ids, int Tmax, int breath_id,
                             float* __restrict__ x) {
  const int r = blockIdx.x;
  if (r >= *n_active) return;
  const int s = slot_of_row[r];
  __shared__ int sh_tk, sh_i, sh_done;
  if (threadIdx.x == 0) {
    SlotState& q = st[s];
    sh_done = q.done;
    if (!q.done) {
      int tk, i;
      if (q.pend) { tk = breath_id; i = q.cur_i; q.pend = 0; }
      else { tk = enc_ids[(size_t)s * Smax + q.pos]; i = q.pos; q.pos += 1; }
      q.cur_tok = tk;
      q.cur_i = i;
      q.last = (q.pos >= q.S) ? 1 : 0;
      dec_ids[(size_t)s * Tmax + q.t] = tk;
    }
    sh_tk = q.cur_tok;
    sh_i = q.cur_i;
  }
  __syncthreads();
  if (sh_done) return;
  const float* hr = H + ((size_t)s * Smax + sh_i) * 384;
  const float* tr = tok + (size_t)sh_tk * 384;
  const float* pr = prevc + (size_t)s * 384;
  for (int c = threadIdx.x; c < 384; c += blockDim.x) x[(size_t)r * 384 + c] = (hr[c] + tr[c]) + pr[c];
}

// Decoder self-attention with KV append. qkv rows (n_active x 1152, bias included). Kc/Vc: [slot][Tmax][384] for this
// layer. The new k/v are written at position t of the slot and attended together with 0..t-1. grid (64, 6), block 64.
__global__ __launch_bounds__(64) void k_dec_self_attn(const float* __restrict__ qkv, const SlotState* __restrict__ st,
                                                      const int* __restrict__ slot_of_row, const int* __restrict__ n_active,
                                                      float* __restrict__ Kc, float* __restrict__ Vc, int Tmax,
                                                      float* __restrict__ out) {
  const int r = blockIdx.x, h = blockIdx.y, t = threadIdx.x;
  if (r >= *n_active) return;
  const int s = slot_of_row[r];
  if (st[s].done) return;
  const int T = st[s].t;  // existing entries
  __shared__ float q[64], kn[64], vn[64];
  __shared__ float sc[1024];
  __shared__ float red[64];
  const float* row = qkv + (size_t)r * 1152;
  q[t] = row[h * 64 + t];
  kn[t] = row[384 + h * 64 + t];
  vn[t] = row[768 + h * 64 + t];
  float* kd = Kc + ((size_t)s * Tmax + T) * 384 + h * 64;
  float* vd = Vc + ((size_t)s * Tmax + T) * 384 + h * 64;
  kd[t] = kn[t];
  vd[t] = vn[t];
  __syncthreads();
  const int L = T + 1;
  float mx = -INFINITY;
  for (int j = t; j < L; j += 64) {
    const float* kr = (j < T) ? Kc + ((size_t)s * Tmax + j) * 384 + h * 64 : kn;
    float a = 0.f;
    for (int d = 0; d < 64; ++d) a = fmaf(q[d], kr[d], a);
    a *= 0.125f;
    sc[j] = a;
    mx = fmaxf(mx, a);
  }
  red[t] = mx;
  __syncthreads();
  for (int o = 32; o > 0; o >>= 1) { if (t < o) red[t] = fmaxf(red[t], red[t + o]); __syncthreads(); }
  mx = red[0];
  __syncthreads();
  float sum = 0.f;
  for (int j = t; j < L; j += 64) { const float e = expf(sc[j] - mx); sc[j] = e; sum += e; }
  red[t] = sum;
  __syncthreads();
  for (int o = 32; o > 0; o >>= 1) { if (t < o) red[t] += red[t + o]; __syncthreads(); }
  const float inv = 1.f / red[0];
  float acc = 0.f;
  for (int j = 0; j < L; ++j) {
    const float v = (j < T) ? Vc[((size_t)s * Tmax + j) * 384 + h * 64 + t] : vn[t];
    acc = fmaf(sc[j] * inv, v, acc);
  }
  out[(size_t)r * 384 + h * 64 + t] = acc;
}

// Decoder cross-attention over the slot's encoder memory. q rows (n_active x 384, bias included); CKV: [slot][Smax][768]
// for this layer (k | v). grid (64, 6), block 64.
__global__ __launch_bounds__(64) void k_dec_cross_attn(const float* __restrict__ q_in, const SlotState* __restrict__ st,
                                                       const int* __restrict__ slot_of_row, const int* __restrict__ n_active,
                                                       const float* __restrict__ CKV, int Smax, float* __restrict__ out) {
  const int r = blockIdx.x, h = blockIdx.y, t = threadIdx.x;
  if (r >= *n_active) return;
  const int s = slot_of_row[r];
  if (st[s].done) return;
  const int L = st[s].S;
  __shared__ float q[64];
  __shared__ float sc[1024];
  __shared__ float red[64];
  q[t] = q_in[(size_t)r * 384 + h * 64 + t];
  __syncthreads();
  const float* base = CKV + (size_t)s * Smax * 768;
  float mx = -INFINITY;
  for (int j = t; j < L; j += 64) {
    const float* kr = base + (size_t)j * 768 + h * 64;
    float a = 0.f;
    for (int d = 0; d < 64; ++d) a = fmaf(q[d], kr[d], a);
    a *= 0.125f;
    sc[j] = a;
    mx = fmaxf(mx, a);
  }
  red[t] = mx;
  __syncthreads();
  for (int o = 32; o > 0; o >>= 1) { if (t < o) red[t] = fmaxf(red[t], red[t + o]); __syncthreads(); }
  mx = red[0];
  __syncthreads();
  float sum = 0.f;
  for (int j = t; j < L; j += 64) { const float e = expf(sc[j] - mx); sc[j] = e; sum += e; }
  red[t] = sum;
  __syncthreads();
  for (int o = 32; o > 0; o >>= 1) { if (t < o) red[t] += red[t + o]; __syncthreads(); }
  const float inv = 1.f / red[0];
  float acc = 0.f;
  for (int j = 0; j < L; ++j) acc = fmaf(sc[j] * inv, base[(size_t)j * 768 + 384 + h * 64 + t], acc);
  out[(size_t)r * 384 + h * 64 + t] = acc;
}

// ------------------------------------------------------------------------------------------------------------------
// torch-exact Philox draws on HIP (torch 2.8 + ROCm: curand_* -> hiprand -> rocrand philox4x32_10).
// Element i of a <=256-element exponential_/uniform_ call at generator offset `off` is the .x of the uniform4 of
// Philox(seed, subsequence i, offset off) (grid = 1 block of 256, unroll 4): tools/check_rng.py verifies this on device.
__device__ __forceinline__ float4 philox_uniform4(unsigned long long seed, unsigned long long subseq, unsigned long long off) {
  rocrand_state_philox4x32_10 s;
  rocrand_init(seed, subseq, off, &s);
  return rocrand_uniform4(&s);
}
// torch transformation::exponential for float on CUDA/HIP (lambda = 1)
__device__ __forceinline__ float torch_exponential(float val) {
  const float lg = val >= 1.f - 1.1920928955078125e-07f / 2.f ? -1.1920928955078125e-07f / 2.f : logf(val);
  return (-1.0f / 1.0f) * lg;
}

#define MK_NHEAD 13
#define MK_HID 256
// Fused depth heads + sampler + slot state update. One workgroup (256) per row.
//   acc = dec_norm(x); per head k: hid = GELU(W1 acc + b1); logits = W2 hid + b2; temperature 0 -> argmax, else
//   softmax(z / T), sort descending (bitonic, ties by lower index), inclusive scan, top-p keep, renormalise,
//   argmax(p / Exp(1) noise) with torch's Philox noise for this draw; absolute codes; acc += code_emb[k][a].
// Then: codes[slot][t] (13), prevc[slot] = sum of the 13 code embeddings, prev_p5/prev_e3, breath queue, t += 1, done.
__device__ __forceinline__ float blk_max(float v, float* red) {
  const int t = threadIdx.x;
  red[t] = v; __syncthreads();
  for (int s = 128; s > 0; s >>= 1) { if (t < s) red[t] = fmaxf(red[t], red[t + s]); __syncthreads(); }
  float r = red[0]; __syncthreads(); return r;
}
__device__ __forceinline__ float blk_sum(float v, float* red) {
  const int t = threadIdx.x;
  red[t] = v; __syncthreads();
  for (int s = 128; s > 0; s >>= 1) { if (t < s) red[t] += red[t + s]; __syncthreads(); }
  float r = red[0]; __syncthreads(); return r;
}
__device__ __forceinline__ int blk_argmax(float v, int idx, float* red, int* redi) {
  const int t = threadIdx.x;
  red[t] = v; redi[t] = idx; __syncthreads();
  for (int s = 128; s > 0; s >>= 1) {
    if (t < s) {
      const float a = red[t], b = red[t + s];
      const int ia = redi[t], ib = redi[t + s];
      if (b > a || (b == a && ib < ia)) { red[t] = b; redi[t] = ib; }
    }
    __syncthreads();
  }
  int r = redi[0]; __syncthreads(); return r;
}
__device__ __forceinline__ int clampi(int v, int hi) { return v < 0 ? 0 : (v > hi ? hi : v); }

struct HeadsParams {
  const uint16_t* W1;   // [13][256][384] bf16 (Linear layout)
  const float* b1;      // [13][256]
  const uint16_t* W2T;  // [13][256][256] bf16, transposed (hid, class), classes padded to 256
  const float* b2;      // [13][256]
  const float* E;       // [13][EPAD][384] code embeddings (fp32)
  int EPAD;
  int ncls[MK_NHEAD];
  float temp[MK_NHEAD];      // 0 = argmax head; logits are divided by it (torch: logits / temp)
  float top_p;
  const float* ln_g;    // dec_norm
  const float* ln_b;
  const unsigned char* is_pause;  // [256]
  int breath_id, D_P, D_E, N_ST, N_E, PITCH_NONE;
};

// One row (slot s, not done): heads + sampler + slot state update; xr = the row's 384 decoder outputs (global or LDS).
// Called by all 256 threads of the workgroup.
__device__ __forceinline__ void heads_row(const float* xr, SlotState* __restrict__ st, int s, const HeadsParams& P,
                                          int* __restrict__ codes, int Tmax, float* __restrict__ prevc) {
  const int t = threadIdx.x;
  __shared__ float acc[384];
  __shared__ float psum[384];
  __shared__ float hid[MK_HID];
  __shared__ float key[256];
  __shared__ int val[256];
  __shared__ float red[256];
  __shared__ int redi[256];
  __shared__ int row[MK_NHEAD];
  __shared__ int s_a;
  // dec_norm (LayerNorm 384, eps 1e-5)
  float v0 = xr[t], v1 = (t < 128) ? xr[256 + t] : 0.f;
  const float mean = blk_sum(v0 + v1, red) / 384.f;
  const float d0 = v0 - mean, d1 = (t < 128) ? v1 - mean : 0.f;
  const float var = blk_sum(d0 * d0 + d1 * d1, red) / 384.f;
  const float rstd = rsqrtf(var + 1e-5f);
  acc[t] = d0 * rstd * P.ln_g[t] + P.ln_b[t];
  if (t < 128) acc[256 + t] = d1 * rstd * P.ln_g[256 + t] + P.ln_b[256 + t];
  for (int j = t; j < 384; j += 256) psum[j] = 0.f;
  const SlotState q0 = st[s];
  int draw = q0.draws;
  int voiced = 1;
  __syncthreads();
  for (int k = 0; k < MK_NHEAD; ++k) {
    const int C = P.ncls[k];
    const float tk = P.temp[k];
    const bool skip = (k >= 2 && k <= 8 && voiced == 0);
    int a = 0;
    if (!skip) {
      const uint16_t* w1 = P.W1 + ((size_t)k * MK_HID + t) * 384;
      float sacc = 0.f;
      for (int j = 0; j < 384; j += 8) {
        const uint4 wv = *(const uint4*)(w1 + j);
        sacc = fmaf(__uint_as_float(wv.x << 16), acc[j + 0], sacc);
        sacc = fmaf(__uint_as_float(wv.x & 0xffff0000u), acc[j + 1], sacc);
        sacc = fmaf(__uint_as_float(wv.y << 16), acc[j + 2], sacc);
        sacc = fmaf(__uint_as_float(wv.y & 0xffff0000u), acc[j + 3], sacc);
        sacc = fmaf(__uint_as_float(wv.z << 16), acc[j + 4], sacc);
        sacc = fmaf(__uint_as_float(wv.z & 0xffff0000u), acc[j + 5], sacc);
        sacc = fmaf(__uint_as_float(wv.w << 16), acc[j + 6], sacc);
        sacc = fmaf(__uint_as_float(wv.w & 0xffff0000u), acc[j + 7], sacc);
      }
      const float hv = sacc + P.b1[k * MK_HID + t];
      hid[t] = (hv * 0.5f) * (1.f + erff(hv * 0.70710678118654752f));
      __syncthreads();
      float lg = -INFINITY;
      if (t < C) {
        const uint16_t* w2 = P.W2T + (size_t)k * MK_HID * 256 + t;
        float s2 = 0.f;
#pragma unroll 8
        for (int j = 0; j < MK_HID; ++j) s2 = fmaf(__uint_as_float((uint32_t)w2[(size_t)j * 256] << 16), hid[j], s2);
        lg = s2 + P.b2[k * 256 + t];
      }
      int c;
      if (tk <= 0.f) {
        c = blk_argmax(t < C ? lg : -INFINITY, t < C ? t : (1 << 30), red, redi);
      } else {
        const float z = (t < C) ? lg / tk : -INFINITY;
        const float m = blk_max(z, red);
        const float e = (t < C) ? expf(z - m) : 0.f;
        const float se = blk_sum(e, red);
        const float p = (t < C) ? e / se : -1.f;
        key[t] = p;
        val[t] = t;
        __syncthreads();
        for (int size = 2; size <= 256; size <<= 1) {
          for (int stride = size >> 1; stride > 0; stride >>= 1) {
            const int partner = t ^ stride;
            if (partner > t) {
              const bool desc = ((t & size) == 0);
              const float ka = key[t], kb = key[partner];
              const int va = val[t], vb = val[partner];
              const bool a_first = (ka > kb) || (ka == kb && va < vb);
              if (desc ? !a_first : a_first) { key[t] = kb; key[partner] = ka; val[t] = vb; val[partner] = va; }
            }
            __syncthreads();
          }
        }
        const float sp = (t < C) ? key[t] : 0.f;
        red[t] = sp;
        __syncthreads();
        for (int off = 1; off < 256; off <<= 1) {
          const float add = (t >= off) ? red[t - off] : 0.f;
          __syncthreads();
          red[t] += add;
          __syncthreads();
        }
        const float cum = red[t];
        __syncthreads();
        const float tp = (k == 12) ? 1.f : P.top_p;
        const bool keep = (t < C) && (cum - sp < tp);
        const float spk = keep ? sp : 0.f;
        const float S = blk_sum(spk, red);
        float xr = -INFINITY;
        if (t < C) {
          const float4 u = philox_uniform4(q0.seed, (unsigned long long)t, 4ull * (unsigned long long)draw);
          xr = (spk / S) / torch_exponential(u.x);
        }
        const int jstar = blk_argmax(xr, t, red, redi);
        c = val[jstar];
        __syncthreads();
        draw += 1;
      }
      if (k == 4) a = clampi(q0.prev_p5 + c - P.D_P, P.N_ST - 1);
      else if (k >= 5 && k <= 8) a = clampi(row[k - 1] + c - P.D_P, P.N_ST - 1);
      else if (k == 9) a = clampi(q0.prev_e3 + c - P.D_E, P.N_E - 1);
      else if (k >= 10 && k <= 11) a = clampi(row[k - 1] + c - P.D_E, P.N_E - 1);
      else a = c;
    } else {
      a = (k >= 4) ? P.PITCH_NONE : 0;
    }
    if (k == 12) {
      const int tk = q0.cur_tok;
      if (!P.is_pause[tk & 255] || tk == P.breath_id || q0.last) a = 0;
    }
    if (t == 0) { row[k] = a; s_a = a; }
    __syncthreads();
    a = s_a;
    if (k == 1) voiced = a;
    const float* e = P.E + ((size_t)k * P.EPAD + a) * 384;
    for (int j = t; j < 384; j += 256) { const float ev = e[j]; acc[j] += ev; psum[j] = (k == 0) ? ev : psum[j] + ev; }
    __syncthreads();
  }
  if (t < MK_NHEAD) codes[((size_t)s * Tmax + q0.t) * MK_NHEAD + t] = row[t];
  for (int j = t; j < 384; j += 256) prevc[(size_t)s * 384 + j] = psum[j];
  if (t == 0) {
    SlotState& q = st[s];
    q.draws = draw;
    if (row[1] == 1) q.prev_p5 = row[8];
    q.prev_e3 = row[11];
    if (row[12] == 1) q.pend = 1;
    q.t = q0.t + 1;
    if (q.pos >= q.S && !q.pend) q.done = 1;
    if (q.t >= Tmax) { q.done = 1; q.overflow = 1; }
  }
}

__global__ __launch_bounds__(256) void k_heads(const float* __restrict__ x, SlotState* __restrict__ st,
                                               const int* __restrict__ slot_of_row, const int* __restrict__ n_active,
                                               HeadsParams P, int* __restrict__ codes, int Tmax, float* __restrict__ prevc) {
  const int r = blockIdx.x;
  if (r >= *n_active) return;
  const int s = slot_of_row[r];
  if (st[s].done) return;
  heads_row(x + (size_t)r * 384, st, s, P, codes, Tmax, prevc);
}

// ------------------------------------------------------------------------------------------------------------------
// Fused writer step, one workgroup per row (the "persistent row" form of MITHI-20): input, 4 pre-norm decoder layers
// (LN + GEMV + KV-cached self-attention + cross-attention + FFN) and the 13 depth heads, all in one kernel with the
// row's activations in LDS. Why: at small batch the split-kernel step is ~34 launches of latency-bound kernels
// (1.06 ms/step at B=1, profile s2/writer-groups); here a step is one launch whose cost is reading the layer weights
// once per row (bf16, ~16.5 MB/step, L2/Infinity-Cache resident at B>1).
// Numerics: every GEMV output is one fixed-order fmaf chain over k (8 per bf16 uint4), attention reduces in a fixed
// lane order: bytes do not depend on the batch.
struct WLayer {
  const uint16_t *qkv, *o, *caq, *cao, *ff1, *ff2;  // bf16 (N x K), PyTorch Linear layout
  const float *qkv_b, *o_b, *caq_b, *cao_b, *ff1_b, *ff2_b;
  const float *n1g, *n1b, *n2g, *n2b, *n3g, *n3b;
};
struct WStep {
  const WLayer* L;       // [4] in device memory (a by-value array indexed at run time crashed the ROCm 7.2.4 inliner)
  const float* tok;      // (n_tok, 384)
  const float* H;        // [slot][Smax][384]
  const int* enc_ids;    // [slot][Smax]
  int* dec_ids;          // [slot][Tmax]
  float* Kc;             // [layer][slot][Tmax][384]
  float* Vc;
  const float* CKV;      // [layer][slot][Smax][768] (k | v)
  int R, Smax, Tmax, breath_id;
};

// y = LN(x) (384, eps 1e-5, two-pass), x and y in LDS
__device__ __forceinline__ void ln384(const float* x, float* y, const float* __restrict__ g, const float* __restrict__ b, float* red) {
  const int t = threadIdx.x;
  const float v0 = x[t], v1 = t < 128 ? x[256 + t] : 0.f;
  const float mean = blk_sum(v0 + v1, red) / 384.f;
  const float d0 = v0 - mean, d1 = t < 128 ? v1 - mean : 0.f;
  const float var = blk_sum(d0 * d0 + d1 * d1, red) / 384.f;
  const float rstd = rsqrtf(var + 1e-5f);
  y[t] = d0 * rstd * g[t] + b[t];
  if (t < 128) y[256 + t] = d1 * rstd * g[256 + t] + b[256 + t];
  __syncthreads();
}

// out[n] = (res ? res[n] : 0) + act(W[n,:] . xin + bias[n]), n < N; xin (K) in LDS; one fmaf chain per output.
__device__ __forceinline__ void gemv_bf16(const float* xin, int K, const uint16_t* __restrict__ W, const float* __restrict__ bias,
                                          int N, float* out, const float* res, int act) {
  for (int n = threadIdx.x; n < N; n += 256) {
    const uint16_t* w = W + (size_t)n * K;
    float a = 0.f;
    for (int k = 0; k < K; k += 8) {
      const uint4 v = *(const uint4*)(w + k);
      a = fmaf(__uint_as_float(v.x << 16), xin[k + 0], a);
      a = fmaf(__uint_as_float(v.x & 0xffff0000u), xin[k + 1], a);
      a = fmaf(__uint_as_float(v.y << 16), xin[k + 2], a);
      a = fmaf(__uint_as_float(v.y & 0xffff0000u), xin[k + 3], a);
      a = fmaf(__uint_as_float(v.z << 16), xin[k + 4], a);
      a = fmaf(__uint_as_float(v.z & 0xffff0000u), xin[k + 5], a);
      a = fmaf(__uint_as_float(v.w << 16), xin[k + 6], a);
      a = fmaf(__uint_as_float(v.w & 0xffff0000u), xin[k + 7], a);
    }
    float r = act_f(a + bias[n], act);
    if (res) r = res[n] + r;
    out[n] = r;
  }
  __syncthreads();
}

// Same contract as gemv_bf16, but 8 lanes per output with interleaved 8-element chunks (lane l reads chunks
// l, l+8, l+16, ... so each 8-lane group loads 128 contiguous bytes per instruction) and a fixed xor-butterfly
// reduction (every lane ends with identical bits): ~8x the loads in flight per output. Requires K % 64 == 0.
__device__ __forceinline__ void gemv_bf16_ks(const float* xin, int K, const uint16_t* __restrict__ W, const float* __restrict__ bias,
                                             int N, float* out, const float* res, int act) {
  const int t = threadIdx.x, g = t >> 3, l = t & 7;
  const int nch = K >> 3;  // 8-element chunks
  for (int n = g; n < N; n += 32) {
    const uint16_t* w = W + (size_t)n * K;
    float a = 0.f;
#pragma unroll 4
    for (int c = l; c < nch; c += 8) {
      const uint4 v = *(const uint4*)(w + c * 8);
      const float* xv = xin + c * 8;
      a = fmaf(__uint_as_float(v.x << 16), xv[0], a);
      a = fmaf(__uint_as_float(v.x & 0xffff0000u), xv[1], a);
      a = fmaf(__uint_as_float(v.y << 16), xv[2], a);
      a = fmaf(__uint_as_float(v.y & 0xffff0000u), xv[3], a);
      a = fmaf(__uint_as_float(v.z << 16), xv[4], a);
      a = fmaf(__uint_as_float(v.z & 0xffff0000u), xv[5], a);
      a = fmaf(__uint_as_float(v.w << 16), xv[6], a);
      a = fmaf(__uint_as_float(v.w & 0xffff0000u), xv[7], a);
    }
    a += __shfl_xor(a, 4, 8);
    a += __shfl_xor(a, 2, 8);
    a += __shfl_xor(a, 1, 8);
    if (l == 0) {
      float r = act_f(a + bias[n], act);
      if (res) r = res[n] + r;
      out[n] = r;
    }
  }
  __syncthreads();
}

// 6-head attention for one query row: wave h (32 lanes) owns head h. Keys/values j < Lc come from (kbase, vbase) with
// row stride ld; j == Lc (if extra) is the row's own new k/v (kn, vn in LDS). out[h*64 + d] (LDS).
// Global keys/values j < Lc and the row's own new k/v (LDS) at j == Lc are handled in separate loops: one pointer
// select across address spaces (global vs LDS) crashed the ROCm 7.2.4 compiler (infer-address-spaces).
__device__ __forceinline__ float dot64_g(const float* __restrict__ q, const float* __restrict__ k) {
  float a = 0.f;
  for (int d = 0; d < 64; d += 4) {
    const float4 kv = *(const float4*)(k + d);
    a = fmaf(q[d], kv.x, a);
    a = fmaf(q[d + 1], kv.y, a);
    a = fmaf(q[d + 2], kv.z, a);
    a = fmaf(q[d + 3], kv.w, a);
  }
  return a;
}
__device__ __forceinline__ float dot64_s(const float* q, const float* k) {
  float a = 0.f;
  for (int d = 0; d < 64; ++d) a = fmaf(q[d], k[d], a);
  return a;
}

__device__ __forceinline__ void attn_row(const float* q, const float* __restrict__ kbase, const float* __restrict__ vbase, size_t ld,
                                         int Lc, const float* kn, const float* vn, bool extra, float* sc, float* out) {
  const int t = threadIdx.x, h = t >> 5, lane = t & 31;
  const int L = Lc + (extra ? 1 : 0);
  float* s_ = sc + (h < 6 ? h : 0) * 1024;
  float inv = 0.f;
  if (h < 6) {  // scores, max, exp, sum: wave h, lanes stride over keys; wave-level shuffles only
    const float* qh = q + h * 64;
    float mx = -INFINITY;
    for (int j = lane; j < Lc; j += 32) {
      const float a = dot64_g(qh, kbase + (size_t)j * ld + h * 64) * 0.125f;
      s_[j] = a;
      mx = fmaxf(mx, a);
    }
    if (extra && (Lc % 32) == lane) {
      const float a = dot64_s(qh, kn + h * 64) * 0.125f;
      s_[Lc] = a;
      mx = fmaxf(mx, a);
    }
    for (int o = 16; o > 0; o >>= 1) mx = fmaxf(mx, __shfl_xor(mx, o, 32));
    float sum = 0.f;
    for (int j = lane; j < L; j += 32) {  // the lane that wrote s_[j] rewrites it: no cross-lane hazard here
      const float e = expf(s_[j] - mx);
      s_[j] = e;
      sum += e;
    }
    for (int o = 16; o > 0; o >>= 1) sum += __shfl_xor(sum, o, 32);
    inv = 1.f / sum;
  }
  __syncthreads();  // every lane's s_[j] visible before P V reads all of them
  if (h < 6) {  // P V: lane owns d = lane and lane + 32 (coalesced over the value row)
    float a0 = 0.f, a1 = 0.f;
    for (int j = 0; j < Lc; ++j) {
      const float p = s_[j] * inv;
      const float* vr = vbase + (size_t)j * ld + h * 64;
      a0 = fmaf(p, vr[lane], a0);
      a1 = fmaf(p, vr[lane + 32], a1);
    }
    if (extra) {
      const float p = s_[Lc] * inv;
      a0 = fmaf(p, vn[h * 64 + lane], a0);
      a1 = fmaf(p, vn[h * 64 + lane + 32], a1);
    }
    out[h * 64 + lane] = a0;
    out[h * 64 + lane + 32] = a1;
  }
  __syncthreads();
}

#ifndef MK_GEMV
#define MK_GEMV 0  // 0 = gemv_bf16 (one lane per output, default: 0.81 ms/step B1), 1 = gemv_bf16_ks (8 lanes/output: 1.03 ms, refuted)
#endif
#if MK_GEMV
#define GEMV gemv_bf16_ks
#else
#define GEMV gemv_bf16
#endif
__global__ __launch_bounds__(256) void k_writer_step_row(WStep W, SlotState* __restrict__ st, const int* __restrict__ slot_of_row,
                                                         const int* __restrict__ n_active, HeadsParams P, int* __restrict__ codes,
                                                         float* __restrict__ prevc) {
  const int r = blockIdx.x, t = threadIdx.x;
  if (r >= *n_active) return;
  const int s = slot_of_row[r];
  if (st[s].done) return;
  __shared__ float x[384], xn[384], qkv[1152], att[384], ff[1536];
  __shared__ float sc[6 * 1024];
  __shared__ float red[256];
  __shared__ int sh_tk, sh_i, sh_T, sh_S;
  if (t == 0) {  // pop the device-side token queue (as k_step_input)
    SlotState& q = st[s];
    int tk, i;
    if (q.pend) { tk = W.breath_id; i = q.cur_i; q.pend = 0; }
    else { tk = W.enc_ids[(size_t)s * W.Smax + q.pos]; i = q.pos; q.pos += 1; }
    q.cur_tok = tk;
    q.cur_i = i;
    q.last = (q.pos >= q.S) ? 1 : 0;
    W.dec_ids[(size_t)s * W.Tmax + q.t] = tk;
    sh_tk = tk;
    sh_i = i;
    sh_T = q.t;
    sh_S = q.S;
  }
  __syncthreads();
  const int T = sh_T, S = sh_S;
  {
    const float* hr = W.H + ((size_t)s * W.Smax + sh_i) * 384;
    const float* tr = W.tok + (size_t)sh_tk * 384;
    const float* pr = prevc + (size_t)s * 384;
    for (int c = t; c < 384; c += 256) x[c] = (hr[c] + tr[c]) + pr[c];
  }
  __syncthreads();
  for (int l = 0; l < 4; ++l) {
    const WLayer Lw = W.L[l];
    float* Kc = W.Kc + (((size_t)l * W.R + s) * W.Tmax) * 384;
    float* Vc = W.Vc + (((size_t)l * W.R + s) * W.Tmax) * 384;
    const float* CK = W.CKV + (((size_t)l * W.R + s) * W.Smax) * 768;
    // self-attention block
    ln384(x, xn, Lw.n1g, Lw.n1b, red);
    GEMV(xn, 384, Lw.qkv, Lw.qkv_b, 1152, qkv, nullptr, A_NONE);
    for (int c = t; c < 384; c += 256) {  // append k, v at position T
      Kc[(size_t)T * 384 + c] = qkv[384 + c];
      Vc[(size_t)T * 384 + c] = qkv[768 + c];
    }
    attn_row(qkv, Kc, Vc, 384, T, qkv + 384, qkv + 768, true, sc, att);
    GEMV(att, 384, Lw.o, Lw.o_b, 384, x, x, A_NONE);
    // cross-attention block
    ln384(x, xn, Lw.n2g, Lw.n2b, red);
    GEMV(xn, 384, Lw.caq, Lw.caq_b, 384, qkv, nullptr, A_NONE);
    attn_row(qkv, CK, CK + 384, 768, S, qkv, qkv, false, sc, att);
    GEMV(att, 384, Lw.cao, Lw.cao_b, 384, x, x, A_NONE);
    // feed-forward block
    ln384(x, xn, Lw.n3g, Lw.n3b, red);
    GEMV(xn, 384, Lw.ff1, Lw.ff1_b, 1536, ff, nullptr, A_RELU);
    GEMV(ff, 1536, Lw.ff2, Lw.ff2_b, 384, x, x, A_NONE);
  }
  heads_row(x, st, s, P, codes, W.Tmax, prevc);
}

// ------------------------------------------------------------------------------------------------------------------
// Generator source with torch-exact SineGen noise (randn_like(sine_waves) at Philox offset noise_off; the [L, 9] tensor is
// filled in memory order m = h * L + t, i.e. element li = m of torch's grid-stride normal kernel: thread li % stride,
// round li / (4 stride), component (li / stride) % 4, stride = 256 * grid). Otherwise identical to mk_kk::k_source.
__global__ void k_source_exact(const float* __restrict__ f0, int ldf, const int* __restrict__ f0_start, const int* __restrict__ f0_len,
                               const float* __restrict__ P, const int* __restrict__ p_start, const int* __restrict__ smp_start,
                               const int* __restrict__ smp_len, int nseg, const unsigned long long* __restrict__ seeds,
                               const unsigned long long* __restrict__ noise_off, const int* __restrict__ nstride,
                               const float* __restrict__ lw, const float* __restrict__ lb, float* __restrict__ har) {
  const int s = blockIdx.y;
  const int t = blockIdx.x * blockDim.x + threadIdx.x;
  if (s >= nseg || t >= smp_len[s]) return;
  const int L2 = f0_len[s], L = smp_len[s];
  const int ni = min((int)floorf((float)t * (1.f / 300.f)), L2 - 1);
  const float f0v = f0[(size_t)(f0_start[s] + ni) * ldf];
  float src = (1.f / 300.f) * ((float)t + 0.5f) - 0.5f;
  if (src < 0.f) src = 0.f;
  const int i0 = (int)src;
  const int ip = (i0 < L2 - 1) ? 1 : 0;
  const float l1 = src - (float)i0, l0 = 1.f - l1;
  const float uv = f0v > 10.f ? 1.f : 0.f;
  const float namp = uv * 0.003f + ((1.f - uv) * 0.1f) / 3.f;
  const unsigned long long stride = (unsigned long long)nstride[s];
  const float* Ps = P + (size_t)p_start[s] * 9;
  float acc = 0.f;
  for (int h = 0; h < 9; ++h) {
    const unsigned long long li = (unsigned long long)h * L + t;
    const unsigned long long idx = li % stride, n = li / (4 * stride), ii = (li / stride) % 4;
    rocrand_state_philox4x32_10 rs;
    rocrand_init(seeds[s], idx, noise_off[s] + 4 * n, &rs);
    const float4 g = rocrand_normal4(&rs);
    const float nz = ii == 0 ? g.x : (ii == 1 ? g.y : (ii == 2 ? g.z : g.w));
    const float ph = l0 * Ps[(size_t)i0 * 9 + h] + l1 * Ps[(size_t)(i0 + ip) * 9 + h];
    float sw = sinf(ph) * 0.1f;
    sw = sw * uv + namp * nz;
    acc += sw * lw[h];
  }
  har[(size_t)smp_start[s] + t] = tanhf(acc + lb[0]);
}

__global__ void k_noop() {}

// Debug/verification: out[k*256 + i] = torch exponential noise for draw k, element i; uni[...] = the uniform; normal
// fill of n elements at offset off with the given stride (memory order).
__global__ void k_rng_probe(unsigned long long seed, int ndraw, float* __restrict__ expo, float* __restrict__ uni) {
  const int k = blockIdx.x, i = threadIdx.x;
  if (k >= ndraw) return;
  const float4 u = philox_uniform4(seed, (unsigned long long)i, 4ull * k);
  uni[(size_t)k * 256 + i] = u.x;
  expo[(size_t)k * 256 + i] = torch_exponential(u.x);
}
__global__ void k_randn_probe(unsigned long long seed, unsigned long long off, unsigned long long n, unsigned long long stride,
                              float* __restrict__ out) {
  const unsigned long long li = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
  if (li >= n) return;
  const unsigned long long idx = li % stride, rnd = li / (4 * stride), ii = (li / stride) % 4;
  rocrand_state_philox4x32_10 rs;
  rocrand_init(seed, idx, off + 4 * rnd, &rs);
  const float4 g = rocrand_normal4(&rs);
  out[li] = ii == 0 ? g.x : (ii == 1 ? g.y : (ii == 2 ? g.z : g.w));
}

}  // namespace mk

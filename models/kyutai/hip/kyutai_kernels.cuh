// kyutai_kernels.cuh: device kernels of the native Kyutai TTS engine (HIP, RDNA3 wave32). Included once, by
// kyutai_engine.hip. Numerics follow the step-program prototype (kc-snapshot mm_kyutai/engine.py, the parity
// reference): bf16 weights/activations with fp32 statistics, accumulation and RoPE; bf16 rounding where the PyTorch
// modules round (compiled RMSNorm / gating / RoPE round once at their output); Mimi entirely in fp32.
#pragma once
#include <hip/hip_runtime.h>
#include <stdint.h>

namespace kyh {

typedef uint16_t bf16;

constexpr int D = 2048;        // backbone width
constexpr int H = 16;          // heads
constexpr int HD = 128;        // head dim
constexpr int NL = 16;         // layers
constexpr int CAP = 500;       // self-attention context (ring capacity)
constexpr int FF = 5632;       // gated FFN hidden
constexpr int NQ = 32;         // audio codebooks
constexpr int NK = 33;         // streams: text + 32 audio
constexpr int CT = 4;          // token delay cache length (max_delay + 2)
constexpr int MAXD = 2;        // max delay
constexpr int TEXT_V = 8000;   // text logits
constexpr int TEXT_IN = 8001;  // text embedding rows (= token_ids.card)
constexpr int CARD = 2048;     // audio vocabulary
constexpr int DD = 1024;       // depformer width
constexpr int NSETS = 11;
// Mimi
constexpr int MD = 512;        // latent / transformer width
constexpr int MH = 8, MHD = 64, ML = 8, MCAP = 250, MFF = 2048;
constexpr int FRAME = 1920;    // samples per 80 ms frame

__device__ __forceinline__ float bf2f(bf16 x) { return __uint_as_float(((uint32_t)x) << 16); }
__device__ __forceinline__ bf16 f2bf(float f) {
  uint32_t u = __float_as_uint(f);
  if ((u & 0x7fffffffu) > 0x7f800000u) return (bf16)0x7fc0;
  u += 0x7fffu + ((u >> 16) & 1u);
  return (bf16)(u >> 16);
}
__device__ __forceinline__ float rnd(float f) { return bf2f(f2bf(f)); }
__device__ __forceinline__ float wsum(float v) {
#pragma unroll
  for (int o = 16; o > 0; o >>= 1) v += __shfl_xor(v, o, 32);
  return v;
}
__device__ __forceinline__ float wmax(float v) {
#pragma unroll
  for (int o = 16; o > 0; o >>= 1) v = fmaxf(v, __shfl_xor(v, o, 32));
  return v;
}
__device__ __forceinline__ int pmod(int a, int m) { int r = a % m; return r < 0 ? r + m : r; }

__device__ __forceinline__ void philox(uint32_t c[4], uint32_t k0, uint32_t k1) {
#pragma unroll
  for (int r = 0; r < 10; r++) {
    const uint64_t p0 = (uint64_t)0xD2511F53u * c[0], p1 = (uint64_t)0xCD9E8D57u * c[2];
    const uint32_t n0 = (uint32_t)(p1 >> 32) ^ c[1] ^ k0, n2 = (uint32_t)(p0 >> 32) ^ c[3] ^ k1;
    c[1] = (uint32_t)p1; c[3] = (uint32_t)p0; c[0] = n0; c[2] = n2;
    k0 += 0x9E3779B9u; k1 += 0xBB67AE85u;
  }
}
__device__ __forceinline__ uint32_t okey(float f) {
  const uint32_t u = __float_as_uint(f);
  return (u & 0x80000000u) ? ~u : (u | 0x80000000u);
}

// ------------------------------------------------------------------------------------------------ backbone
// Input tokens of this step from the per-row delay cache (prototype _main lines 1-4).
__global__ void k_lm_inputs(int b, const int* off, const int* cache, const int* delays, const int* initial, int* inp) {
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= b * NK) return;
  const int r = i / NK, k = i % NK;
  const int o = off[r];
  inp[i] = (o <= delays[k]) ? initial[k] : cache[(r * NK + k) * CT + (o % CT)];
}

// x = sum_cb emb[cb][tok] (bf16, rounded after every add, in codebook order) + text_emb(demux) + cond_sum.
// cond_all: [voices][D] summed conditioning; row_voice[slot] selects the row's voice.
__global__ __launch_bounds__(256) void k_embed(const int* inp, const bf16* emb, const bf16* t1, const bf16* t2,
                                               const bf16* cond_all, const int* row_voice, bf16* X) {
  const int r = blockIdx.x;
  const bf16* cond = cond_all + (size_t)row_voice[r] * D;
  __shared__ int tk[NK];
  if (threadIdx.x < NK) tk[threadIdx.x] = inp[r * NK + threadIdx.x];
  __syncthreads();
  const int tt = tk[0];
  const int tc = tt < 0 ? 0 : tt;
  const int left = tc % TEXT_IN, right = tc / TEXT_IN - 1;
  for (int j = threadIdx.x; j < D; j += 256) {
    float x = 0.f;
    for (int cb = 0; cb < NQ; cb++) {
      const int t = tk[1 + cb];
      const float e = (t == -1) ? 0.f : bf2f(emb[((size_t)cb * (CARD + 1) + (t < 0 ? 0 : t)) * D + j]);
      x = cb == 0 ? e : rnd(x + e);
    }
    float y = bf2f(t1[(size_t)left * D + j]);
    if (right >= 0) y = rnd(y + bf2f(t2[(size_t)right * D + j]));
    if (tt == -1) y = 0.f;
    x = rnd(x + y);
    x = rnd(x + bf2f(cond[j]));
    X[(size_t)r * D + j] = f2bf(x);
  }
}

// Y = bf16(x * alpha * rsqrt(eps + mean(x^2))), fp32 statistics; one row per block (K multiple of 8, <= 8192).
__global__ __launch_bounds__(256) void k_rms(const bf16* X, const float* alpha, float eps, bf16* Y, int K) {
  const int b = blockIdx.x, t = threadIdx.x;
  __shared__ float part[8];
  const bf16* xr = X + (size_t)b * K;
  float ss = 0.f;
  for (int k = t; k < K; k += 256) { const float f = bf2f(xr[k]); ss += f * f; }
  ss = wsum(ss);
  if ((t & 31) == 0) part[t >> 5] = ss;
  __syncthreads();
  float tot = 0.f;
#pragma unroll
  for (int i = 0; i < 8; i++) tot += part[i];
  const float sc = rsqrtf(eps + tot / (float)K);
  for (int k = t; k < K; k += 256) Y[(size_t)b * K + k] = f2bf(bf2f(xr[k]) * (alpha[k] * sc));
}

// LayerNorm on bf16 rows with bf16 weight/bias (fp32 math, one rounding).
__global__ __launch_bounds__(256) void k_ln_bf16(const bf16* X, const bf16* w, const bf16* bi, float eps, bf16* Y,
                                                 int K) {
  const int b = blockIdx.x, t = threadIdx.x;
  __shared__ float part[8];
  __shared__ float stat[2];
  const bf16* xr = X + (size_t)b * K;
  float s = 0.f;
  for (int k = t; k < K; k += 256) s += bf2f(xr[k]);
  s = wsum(s);
  if ((t & 31) == 0) part[t >> 5] = s;
  __syncthreads();
  if (t == 0) { float a = 0.f; for (int i = 0; i < 8; i++) a += part[i]; stat[0] = a / (float)K; }
  __syncthreads();
  const float mean = stat[0];
  float v = 0.f;
  for (int k = t; k < K; k += 256) { const float d = bf2f(xr[k]) - mean; v += d * d; }
  v = wsum(v);
  __syncthreads();
  if ((t & 31) == 0) part[t >> 5] = v;
  __syncthreads();
  if (t == 0) { float a = 0.f; for (int i = 0; i < 8; i++) a += part[i]; stat[1] = rsqrtf(a / (float)K + eps); }
  __syncthreads();
  const float is = stat[1];
  for (int k = t; k < K; k += 256)
    Y[(size_t)b * K + k] = f2bf((bf2f(xr[k]) - mean) * is * bf2f(w[k]) + bf2f(bi[k]));
}

// RoPE (interleaved pairs, fp32, max_period 10000) on q and k of one step; k and v go to the ring slot off % CAP.
// grid (rows, H), 64 threads = 64 pairs.
__global__ __launch_bounds__(64) void k_rope_kv(const bf16* qkv, const int* off, bf16* Kc, bf16* Vc, bf16* Q,
                                                int bmax) {
  const int r = blockIdx.x, h = blockIdx.y, i = threadIdx.x;
  const int o = off[r];
  const float c = (float)(-9.210340371976184 * 2.0 / 128.0);   // -ln(10000) * 2 / D
  const float fr = expf((float)i * c);
  const float ang = (float)o * fr;
  const float cr = cosf(ang), ci = sinf(ang);
  const bf16* q = qkv + (size_t)r * 3 * D + h * HD;
  const bf16* k = q + D;
  const bf16* v = q + 2 * D;
  const float qr = bf2f(q[2 * i]), qi = bf2f(q[2 * i + 1]);
  const float kr = bf2f(k[2 * i]), ki = bf2f(k[2 * i + 1]);
  bf16* qo = Q + (size_t)r * D + h * HD;
  qo[2 * i] = f2bf(qr * cr - qi * ci);
  qo[2 * i + 1] = f2bf(qr * ci + qi * cr);
  const size_t base = (((size_t)r * H + h) * CAP + (o % CAP)) * HD;
  Kc[base + 2 * i] = f2bf(kr * cr - ki * ci);
  Kc[base + 2 * i + 1] = f2bf(kr * ci + ki * cr);
  Vc[base + 2 * i] = v[2 * i];
  Vc[base + 2 * i + 1] = v[2 * i + 1];
}

// One query per (row, head) over keys [0, nkeys) with optional ring validity (self) or all keys (cross).
// 128 threads: 4 waves score keys (lane = 4 dims), then every thread owns one output dim.
// Cross attention (SELF = false): Kc/Vc point at this layer's voice-0 K/V [H][ncross][HD]; voice v is at
// + v * vstride (row_voice[r]).
template <bool SELF>
__global__ __launch_bounds__(128) void k_attn(const bf16* Q, const bf16* Kc, const bf16* Vc, const int* off,
                                              int ncross, size_t vstride, const int* row_voice, int pbf16, bf16* O) {
  const int r = blockIdx.x / H, h = blockIdx.x % H, t = threadIdx.x, lane = t & 31, w = t >> 5;
  __shared__ float q[HD];
  __shared__ float p[1024];
  __shared__ float red[4];
  q[t] = bf2f(Q[(size_t)r * D + h * HD + t]);
  int n;
  const bf16 *kb, *vb;
  if (SELF) {
    const int o = off[r];
    n = o + 1 < CAP ? o + 1 : CAP;            // ring slots holding positions >= 0 (p_j = o - (o - j) mod CAP)
    kb = Kc + ((size_t)r * H + h) * CAP * HD;
    vb = Vc + ((size_t)r * H + h) * CAP * HD;
  } else {
    n = ncross;
    const size_t vo = (size_t)row_voice[r] * vstride;
    kb = Kc + vo + (size_t)h * ncross * HD;
    vb = Vc + vo + (size_t)h * ncross * HD;
  }
  __syncthreads();
  const float scale = 0.08838834764831845f;   // 1/sqrt(128)
  float mx = -INFINITY;
  for (int j = w; j < n; j += 4) {
    const bf16* kr = kb + (size_t)j * HD + lane * 4;
    const uint2 kv = *(const uint2*)kr;
    float s = q[lane * 4] * __uint_as_float(kv.x << 16) + q[lane * 4 + 1] * __uint_as_float(kv.x & 0xffff0000u) +
              q[lane * 4 + 2] * __uint_as_float(kv.y << 16) + q[lane * 4 + 3] * __uint_as_float(kv.y & 0xffff0000u);
    s = wsum(s) * scale;
    if (lane == 0) p[j] = s;
    mx = fmaxf(mx, s);
  }
  if (lane == 0) red[w] = mx;
  __syncthreads();
  mx = fmaxf(fmaxf(red[0], red[1]), fmaxf(red[2], red[3]));
  float z = 0.f;
  for (int j = t; j < n; j += 128) { const float e = __expf(p[j] - mx); p[j] = pbf16 ? rnd(e) : e; z += e; }
  z = wsum(z);
  __syncthreads();
  if (lane == 0) red[w] = z;
  __syncthreads();
  const float iz = 1.f / (red[0] + red[1] + red[2] + red[3]);
  float acc = 0.f;
  for (int j = 0; j < n; j++) acc += p[j] * bf2f(vb[(size_t)j * HD + t]);
  O[(size_t)r * D + h * HD + t] = f2bf(acc * iz);
}

__global__ void k_add_bf16(bf16* X, const bf16* Y, int n) {
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < n) X[i] = f2bf(bf2f(X[i]) + bf2f(Y[i]));
}

// g = bf16(silu(a) * u) for [rows][2*FF] -> [rows][FF] (compiled gating: one rounding)
__global__ void k_silu_gate(const bf16* F, bf16* G, int rows) {
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= rows * FF) return;
  const int r = i / FF, j = i % FF;
  const float a = bf2f(F[(size_t)r * 2 * FF + j]), u = bf2f(F[(size_t)r * 2 * FF + FF + j]);
  G[i] = f2bf(a / (1.f + __expf(-a)) * u);
}

// top-k (ties at the threshold included) + Gumbel-max over softmax(logits / temp), Philox keyed per row
// (seed, step, stream). L: bf16 logits [rows][V]. One row per block.
template <int V>
__global__ __launch_bounds__(256) void k_sample_bf16(const bf16* L, int* out, const unsigned long long* seed,
                                                     const int* step, uint32_t stream, float inv_temp, int topk) {
  const int b = blockIdx.x, t = threadIdx.x;
  __shared__ uint32_t keys[V];
  __shared__ int cnt;
  __shared__ float best[256];
  __shared__ int besti[256];
  const bf16* l = L + (size_t)b * V;
  for (int i = t; i < V; i += 256) keys[i] = okey(bf2f(l[i]));
  uint32_t ans = 0;
  for (int bit = 31; bit >= 0; bit--) {
    const uint32_t cand = ans | (1u << bit);
    if (t == 0) cnt = 0;
    __syncthreads();
    int c = 0;
    for (int i = t; i < V; i += 256) c += keys[i] >= cand;
    if (c) atomicAdd(&cnt, c);
    __syncthreads();
    if (cnt >= topk) ans = cand;
    __syncthreads();
  }
  const unsigned long long sd = seed[b];
  const uint32_t st = (uint32_t)step[b];
  float bv = -INFINITY; int bi = 0;
  for (int i = t; i < V; i += 256) {
    if (keys[i] < ans) continue;
    uint32_t c4[4] = {(uint32_t)i, stream, st, 0x4B595554u};
    philox(c4, (uint32_t)sd, (uint32_t)(sd >> 32));
    const float u = ((c4[0] >> 8) + 0.5f) * (1.f / 16777216.f);
    const float s = bf2f(l[i]) * inv_temp - __logf(-__logf(u));
    if (s > bv) { bv = s; bi = i; }
  }
  best[t] = bv; besti[t] = bi;
  __syncthreads();
  for (int o = 128; o > 0; o >>= 1) {
    if (t < o && (best[t + o] > best[t] || (best[t + o] == best[t] && besti[t + o] < besti[t]))) {
      best[t] = best[t + o]; besti[t] = besti[t + o];
    }
    __syncthreads();
  }
  if (t == 0) out[b] = besti[0];
}

// Depformer text embedding of the (post-FSM, multiplexed) text token: out1(E[left]) + out2(E[right]) (bf16).
__global__ __launch_bounds__(256) void k_dep_text(const int* tok, const bf16* t1, const bf16* t2, bf16* E0) {
  const int r = blockIdx.x;
  const int tt = tok[r];
  const int tc = tt < 0 ? 0 : tt;
  const int left = tc % TEXT_IN, right = tc / TEXT_IN - 1;
  for (int j = threadIdx.x; j < DD; j += 256) {
    float y = bf2f(t1[(size_t)left * DD + j]);
    if (right >= 0) y = rnd(y + bf2f(t2[(size_t)right * DD + j]));
    if (tt == -1) y = 0.f;
    E0[(size_t)r * DD + j] = f2bf(y);
  }
}

// Token bookkeeping after a step (prototype _post): delay mask, offsets += 1, cache write, delayed output frame.
__global__ void k_post(int b, int use_depth, int delay_steps, int* off, int* cache, const int* text_in,
                       const long long* audio, const int* delays, int* frame) {
  const int r = blockIdx.x * blockDim.x + threadIdx.x;
  if (r >= b) return;
  const int o = off[r];
  const int no = o + 1;
  off[r] = no;
  const int pos = no % CT;
  int* c = cache + (size_t)r * NK * CT;
  c[0 * CT + pos] = text_in[r];
  for (int q = 0; q < NQ; q++) {
    int a = use_depth ? (int)audio[(size_t)r * NQ + q] : -1;
    if (o < delays[1 + q] + delay_steps) a = -1;
    c[(1 + q) * CT + pos] = a;
  }
  for (int k = 0; k < NK; k++)
    frame[r * NK + k] = (no <= MAXD) ? -2 : c[k * CT + pmod(no - MAXD + delays[k], CT)];
}

// Reset slots (admission): offsets 0, delay cache = ungenerated.
__global__ void k_reset_rows(const int* slots, int n, int* off, int* cache, int* moff) {
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= n * NK * CT) return;
  const int s = slots[i / (NK * CT)];
  cache[(size_t)s * NK * CT + i % (NK * CT)] = -2;
  if (i % (NK * CT) == 0) { off[s] = 0; moff[s] = 0; }
}

// ------------------------------------------------------------------------------------------------ Mimi (fp32)
// RVQ decode: lat = P1 * cb_first[c0] + P2 * sum_q cb_rest[q][c_q]   (codes = frame[slot][1..32], clamped >= 0)
__global__ __launch_bounds__(256) void k_mimi_q(const int* rowmap, const int* frame, const float* cbf,
                                                const float* cbr, const float* P1, const float* P2, float* lat) {
  const int r = blockIdx.x, t = threadIdx.x;
  const int s = rowmap[r];
  __shared__ float s1[256], s2[256];
  const int* fr = frame + (size_t)s * NK + 1;
  const int c0 = fr[0] < 0 ? 0 : fr[0];
  s1[t] = cbf[(size_t)c0 * 256 + t];
  float a = 0.f;
  for (int q = 1; q < NQ; q++) {
    const int c = fr[q] < 0 ? 0 : fr[q];
    const float v = cbr[((size_t)(q - 1) * CARD + c) * 256 + t];
    a = (q == 1) ? v : a + v;
  }
  s2[t] = a;
  __syncthreads();
  for (int o = t; o < MD; o += 256) {
    float y1 = 0.f, y2 = 0.f;
    const float* p1 = P1 + (size_t)o * 256;
    const float* p2 = P2 + (size_t)o * 256;
    for (int i = 0; i < 256; i++) { y1 += p1[i] * s1[i]; y2 += p2[i] * s2[i]; }
    lat[(size_t)r * MD + o] = y1 + y2;
  }
}

// Depthwise ConvTranspose1d k=4 s=2 (no bias), streaming partial [slot][2][512]; out [rows][2][512].
__global__ void k_mimi_up(int m, const int* rowmap, const float* lat, const float* w, float* partial, float* out) {
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= m * MD) return;
  const int r = i / MD, c = i % MD, s = rowmap[r];
  const float x = lat[i];
  float* pp = partial + (size_t)s * 2 * MD;
  const float f0 = x * w[c * 4 + 0], f1 = x * w[c * 4 + 1], f2 = x * w[c * 4 + 2], f3 = x * w[c * 4 + 3];
  out[((size_t)r * 2 + 0) * MD + c] = f0 + pp[c];
  out[((size_t)r * 2 + 1) * MD + c] = f1 + pp[MD + c];
  pp[c] = f2;
  pp[MD + c] = f3;
}

__global__ __launch_bounds__(256) void k_ln_f32(const float* X, const float* w, const float* bi, float eps, float* Y,
                                                int K) {
  const int b = blockIdx.x, t = threadIdx.x;
  __shared__ float part[8];
  __shared__ float stat[2];
  const float* xr = X + (size_t)b * K;
  float s = 0.f;
  for (int k = t; k < K; k += 256) s += xr[k];
  s = wsum(s);
  if ((t & 31) == 0) part[t >> 5] = s;
  __syncthreads();
  if (t == 0) { float a = 0.f; for (int i = 0; i < 8; i++) a += part[i]; stat[0] = a / (float)K; }
  __syncthreads();
  const float mean = stat[0];
  float v = 0.f;
  for (int k = t; k < K; k += 256) { const float d = xr[k] - mean; v += d * d; }
  v = wsum(v);
  __syncthreads();
  if ((t & 31) == 0) part[t >> 5] = v;
  __syncthreads();
  if (t == 0) { float a = 0.f; for (int i = 0; i < 8; i++) a += part[i]; stat[1] = rsqrtf(a / (float)K + eps); }
  __syncthreads();
  for (int k = t; k < K; k += 256) Y[(size_t)b * K + k] = (xr[k] - mean) * stat[1] * w[k] + bi[k];
}

// Mimi transformer RoPE + ring write for T=2 positions (moff, moff+1) of each row. grid (rows*2, MH), 32 threads.
__global__ __launch_bounds__(32) void k_mimi_rope_kv(const int* rowmap, const float* qkv, const int* moff, float* Kc,
                                                     float* Vc, float* Q) {
  const int rt = blockIdx.x, h = blockIdx.y, i = threadIdx.x;
  const int r = rt >> 1, t = rt & 1, s = rowmap[r];
  const int pos = moff[s] + t;
  const float c = (float)(-9.210340371976184 * 2.0 / 64.0);
  const float fr = expf((float)i * c);
  const float ang = (float)pos * fr;
  const float cr = cosf(ang), ci = sinf(ang);
  const float* q = qkv + (size_t)rt * 3 * MD + h * MHD;
  const float* k = q + MD;
  const float* v = q + 2 * MD;
  float* qo = Q + (size_t)rt * MD + h * MHD;
  qo[2 * i] = q[2 * i] * cr - q[2 * i + 1] * ci;
  qo[2 * i + 1] = q[2 * i] * ci + q[2 * i + 1] * cr;
  const size_t base = (((size_t)s * MH + h) * MCAP + (pos % MCAP)) * MHD;
  Kc[base + 2 * i] = k[2 * i] * cr - k[2 * i + 1] * ci;
  Kc[base + 2 * i + 1] = k[2 * i] * ci + k[2 * i + 1] * cr;
  Vc[base + 2 * i] = v[2 * i];
  Vc[base + 2 * i + 1] = v[2 * i + 1];
}

// Causal ring attention (context 250) for the 2 new positions, after both were written (moshi RingKVCache
// semantics: slot j holds position last - (last - j) mod 250, valid if >= 0 and 0 <= pos_q - p < 250).
// grid (rows*2*MH), 64 threads.
__global__ __launch_bounds__(64) void k_mimi_attn(const int* rowmap, const float* Q, const float* Kc, const float* Vc,
                                                  const int* moff, float* O) {
  const int bid = blockIdx.x, h = bid % MH, rt = bid / MH, r = rt >> 1, t = rt & 1, tid = threadIdx.x;
  const int s = rowmap[r];
  const int last = moff[s] + 1, pq = moff[s] + t;
  __shared__ float q[MHD];
  __shared__ float p[MCAP];
  __shared__ float red[2];
  q[tid] = Q[(size_t)rt * MD + h * MHD + tid];
  __syncthreads();
  const float* kb = Kc + ((size_t)s * MH + h) * MCAP * MHD;
  const float* vb = Vc + ((size_t)s * MH + h) * MCAP * MHD;
  float mx = -INFINITY;
  for (int j = tid; j < MCAP; j += 64) {
    const int pj = last - pmod(last - j, MCAP);
    const int d = pq - pj;
    float sc = -INFINITY;
    if (pj >= 0 && d >= 0 && d < MCAP) {
      const float* kr = kb + (size_t)j * MHD;
      float a = 0.f;
      for (int e = 0; e < MHD; e++) a += q[e] * kr[e];
      sc = a * 0.125f;
    }
    p[j] = sc;
    mx = fmaxf(mx, sc);
  }
  mx = wmax(mx);
  if ((tid & 31) == 0) red[tid >> 5] = mx;
  __syncthreads();
  mx = fmaxf(red[0], red[1]);
  __syncthreads();
  float z = 0.f;
  for (int j = tid; j < MCAP; j += 64) { const float e = p[j] == -INFINITY ? 0.f : __expf(p[j] - mx); p[j] = e; z += e; }
  z = wsum(z);
  if ((tid & 31) == 0) red[tid >> 5] = z;
  __syncthreads();
  const float iz = 1.f / (red[0] + red[1]);
  float acc = 0.f;
  for (int j = 0; j < MCAP; j++) { const float pj = p[j]; if (pj != 0.f) acc += pj * vb[(size_t)j * MHD + tid]; }
  O[(size_t)rt * MD + h * MHD + tid] = acc * iz;
}

__global__ void k_resid_ls(float* X, const float* Y, const float* ls, int n, int C) {
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < n) X[i] = X[i] + ls[i % C] * Y[i];
}
__global__ void k_gelu(float* X, int n) {
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < n) { const float x = X[i]; X[i] = 0.5f * x * (1.f + erff(x * 0.7071067811865476f)); }
}
__global__ void k_moff_advance(int m, const int* rowmap, int* moff) {
  const int r = blockIdx.x * blockDim.x + threadIdx.x;
  if (r < m) moff[rowmap[r]] += 2;
}
__device__ __forceinline__ float elu(float x) { return x > 0.f ? x : expm1f(x); }

// im2col over (prev ++ src) with optional ELU: col[(r*T + t)][k*C + c] = act(padded[t + k][c]), P = K - 1 prev frames.
__global__ void k_im2col(int m, const int* rowmap, const float* src, const float* prev, int T, int C, int K, int elu_on,
                         float* col) {
  const size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  const size_t total = (size_t)m * T * K * C;
  if (i >= total) return;
  const int c = (int)(i % C);
  size_t rest = i / C;
  const int k = (int)(rest % K);
  rest /= K;
  const int t = (int)(rest % T);
  const int r = (int)(rest / T);
  const int P = K - 1;
  const int idx = t + k;
  float v = idx < P ? prev[((size_t)rowmap[r] * P + idx) * C + c] : src[((size_t)r * T + idx - P) * C + c];
  if (elu_on) v = elu(v);
  col[i] = v;
}
// prev <- last P frames of (prev ++ src) (raw values); one thread per (row, channel), ascending j.
__global__ void k_prev_update(int m, const int* rowmap, const float* src, float* prev, int T, int C, int P) {
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= m * C) return;
  const int r = i / C, c = i % C;
  float* pv = prev + (size_t)rowmap[r] * P * C;
  for (int j = 0; j < P; j++) {
    const int idx = T + j;   // index in padded (prev ++ src)
    pv[(size_t)j * C + c] = idx < P ? pv[(size_t)idx * C + c] : src[((size_t)r * T + idx - P) * C + c];
  }
}
__global__ void k_elu(const float* X, float* Y, size_t n) {
  const size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (i < n) Y[i] = elu(X[i]);
}
__global__ void k_fill_bias(float* Y, const float* b, size_t rows, int N) {
  const size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (i < rows * N) Y[i] = b[i % N];
}
__global__ void k_add_f32(float* X, const float* Y, size_t n) {
  const size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (i < n) X[i] = X[i] + Y[i];
}
// Streaming ConvTranspose1d (K = 2S) overlap-add: Z [rows][T][K*Co] (per-input-step contributions), out [rows][T*S][Co],
// partial [slot][S][Co] (bias-free, moshi semantics: partial = (y + b) - b).
__global__ void k_fold_tr(int m, const int* rowmap, const float* Z, const float* bias, float* partial, int T, int S,
                          int Co, float* out) {
  const size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  const size_t total = (size_t)m * T * S * Co;
  if (i >= total) return;
  const int co = (int)(i % Co);
  const size_t rest = i / Co;
  const int j = (int)(rest % ((size_t)T * S));
  const int r = (int)(rest / ((size_t)T * S));
  const int K = 2 * S;
  const float* zr = Z + (size_t)r * T * K * Co;
  float* pp = partial + (size_t)rowmap[r] * S * Co;
  const int t1 = j / S;   // contributions: t = t1 - 1 (k = j - t*S in [S, 2S)) and t = t1 (k = j - t1*S in [0, S))
  float v = 0.f;
  if (t1 - 1 >= 0) v += zr[((size_t)(t1 - 1) * K + (j - (t1 - 1) * S)) * Co + co];
  v += zr[((size_t)t1 * K + (j - t1 * S)) * Co + co];
  v += bias[co];
  if (j < S) {
    v += pp[(size_t)j * Co + co];
    // tail position T*S + j: only t = T-1 contributes (k = S + j); this thread owns partial[j]
    float tail = zr[((size_t)(T - 1) * K + S + j) * Co + co] + bias[co];
    pp[(size_t)j * Co + co] = tail - bias[co];
  }
  out[((size_t)r * T * S + j) * Co + co] = v;
}
__global__ void k_pcm16(const float* X, int16_t* Y, int n) {
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < n) {
    float v = rintf(X[i] * 32768.f);
    v = fminf(fmaxf(v, -32768.f), 32767.f);
    Y[i] = (int16_t)v;
  }
}
__global__ void k_zero_slot_f32(const int* slots, int n, float* buf, size_t per_slot) {
  const size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= (size_t)n * per_slot) return;
  buf[(size_t)slots[i / per_slot] * per_slot + i % per_slot] = 0.f;
}


// ------------------------------------------------------------------------------------------------ GEMMs
// bf16 WMMA GEMM for the backbone (M = rows <= 64, padded to 16): Y[b][n] = sum_k X[b][k] W[n][k], fp32 accumulation.
// One 16-column output tile per block, SPLIT waves split K (fixed order), LDS reduction in a fixed order: a row's result
// depends only on that row and the weights, so every bucket gives identical bytes (batch invariant).
// v_wmma_f32_16x16x16_bf16 operand layout as kdep.hip / engines/tts2 wmma.cuh: lane l supplies row l % 16, k 0..15.
typedef uint32_t w8_t __attribute__((ext_vector_type(8)));
typedef short ab16_t __attribute__((ext_vector_type(16)));
typedef float acc8_t __attribute__((ext_vector_type(8)));
__device__ __forceinline__ w8_t ld_run(const bf16* p) {
  const uint4 v0 = ((const uint4*)p)[0], v1 = ((const uint4*)p)[1];
  w8_t w;
  w[0] = v0.x; w[1] = v0.y; w[2] = v0.z; w[3] = v0.w; w[4] = v1.x; w[5] = v1.y; w[6] = v1.z; w[7] = v1.w;
  return w;
}
__device__ __forceinline__ acc8_t mma16(const w8_t& a, const w8_t& b, const acc8_t& c) {
#if defined(__gfx1100__) || defined(__gfx1101__) || defined(__gfx1102__)
  return __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(__builtin_bit_cast(ab16_t, a), __builtin_bit_cast(ab16_t, b), c);
#elif defined(__CUDA_ARCH__)
  // test-only emulation (tools/cudashim, NVIDIA): lane l holds A row l % 16 and B column l % 16 (16 bf16 each);
  // accumulator element v of lane l is (row 2v + l / 16, column l % 16), as on RDNA3.
  acc8_t r = c;
  const int l = threadIdx.x & 31;
#pragma unroll
  for (int v = 0; v < 8; v++) {
    const int row = 2 * v + (l >> 4);
    float s = 0.f;
#pragma unroll
    for (int w = 0; w < 8; w++) {
      const uint32_t aw = __shfl_sync(0xffffffffu, a[w], row);
      const uint32_t bw = b[w];
      s = fmaf(__uint_as_float(aw << 16), __uint_as_float(bw << 16), s);
      s = fmaf(__uint_as_float(aw & 0xffff0000u), __uint_as_float(bw & 0xffff0000u), s);
    }
    r[v] += s;
  }
  return r;
#else
  __builtin_trap();
  return c;
#endif
}
enum { BG_STORE = 0, BG_RESID = 1, BG_GATED = 2 };
struct BGArgs {
  const bf16* W;   // [N(+half), K] row-major
  const bf16* X;   // [rows padded to 16, K]
  int B;           // valid rows
  bf16* Y;         // STORE / GATED output, row stride ldy
  int ldy;
  bf16* R;         // RESID: residual stream (row stride ldr), updated in place
  int ldr;
  int half;        // GATED: the 'up' half starts at weight row n + half
};
// TREE = false: all waves write partials, waves share the (tile, v) slots and sum q = 0..SPLIT-1 in order.
// TREE = true: fixed-order LDS tree (wave w >= h adds into w - h, h = SPLIT/2 .. 1), half the LDS, so SPLIT 16 fits.
template <int K, int EPI, int SPLIT, bool TREE>
__global__ __launch_bounds__(32 * SPLIT) void k_bgemm(BGArgs a) {
  constexpr int G = (EPI == BG_GATED) ? 2 : 1;
  constexpr int RS = TREE ? (SPLIT / 2 > 0 ? SPLIT / 2 : 1) : SPLIT;
  __shared__ float red[RS][G][4][8][32];
  const int l = threadIdx.x & 31, w = threadIdx.x >> 5;
  const int n0 = blockIdx.x * 16;
  const int nt = (a.B + 15) >> 4;
  acc8_t acc[G][4];
#pragma unroll
  for (int g = 0; g < G; g++)
#pragma unroll
    for (int t = 0; t < 4; t++)
#pragma unroll
      for (int v = 0; v < 8; v++) acc[g][t][v] = 0.f;
  const bf16* wr0 = a.W + (size_t)(n0 + (l & 15)) * K;
  const bf16* wr1 = a.W + (size_t)(n0 + a.half + (l & 15)) * K;
  const bf16* xr = a.X + (size_t)(l & 15) * K;
  constexpr int KP = K / SPLIT;
  static_assert(KP % 16 == 0, "K split must be a multiple of 16");
  for (int k0 = w * KP; k0 < (w + 1) * KP; k0 += 16) {
    const w8_t b0 = ld_run(wr0 + k0);
    w8_t b1;
    if (G == 2) b1 = ld_run(wr1 + k0);
#pragma unroll
    for (int t = 0; t < 4; t++) {
      if (t < nt) {
        const w8_t av = ld_run(xr + (size_t)t * 16 * K + k0);
        acc[0][t] = mma16(av, b0, acc[0][t]);
        if (G == 2) acc[G - 1][t] = mma16(av, b1, acc[G - 1][t]);
      }
    }
  }
  const int n = n0 + (l & 15);
  auto store = [&](int b, float s, float s2) {
    if (EPI == BG_STORE) {
      a.Y[(size_t)b * a.ldy + n] = f2bf(s);
    } else if (EPI == BG_RESID) {
      bf16* rp = a.R + (size_t)b * a.ldr + n;
      *rp = f2bf(bf2f(*rp) + rnd(s));
    } else {
      const float g = rnd(s), u = rnd(s2);
      a.Y[(size_t)b * a.ldy + n] = f2bf(g / (1.f + __expf(-g)) * u);
    }
  };
  if (TREE) {
#pragma unroll
    for (int h = SPLIT / 2; h >= 1; h >>= 1) {
      if (w >= h && w < 2 * h) {
#pragma unroll
        for (int g = 0; g < G; g++)
#pragma unroll
          for (int t = 0; t < 4; t++)
            if (t < nt)
#pragma unroll
              for (int v = 0; v < 8; v++) red[w - h][g][t][v][l] = acc[g][t][v];
      }
      __syncthreads();
      if (w < h) {
#pragma unroll
        for (int g = 0; g < G; g++)
#pragma unroll
          for (int t = 0; t < 4; t++)
            if (t < nt)
#pragma unroll
              for (int v = 0; v < 8; v++) acc[g][t][v] += red[w][g][t][v][l];
      }
      __syncthreads();
    }
    if (w != 0) return;
#pragma unroll
    for (int t = 0; t < 4; t++) {
      if (t >= nt) break;
#pragma unroll
      for (int v = 0; v < 8; v++) {
        const int b = t * 16 + 2 * v + (l >> 4);
        if (b < a.B) store(b, acc[0][t][v], acc[G - 1][t][v]);
      }
    }
    return;
  }
#pragma unroll
  for (int g = 0; g < G; g++)
#pragma unroll
    for (int t = 0; t < 4; t++)
      if (t < nt)
#pragma unroll
        for (int v = 0; v < 8; v++) red[w][g][t][v][l] = acc[g][t][v];
  __syncthreads();
  // every wave finishes a share of the (tile, v) slots; the sum over q is in fixed order
  for (int slot = w; slot < nt * 8; slot += SPLIT) {
    const int t = slot >> 3, v = slot & 7;
    const int b = t * 16 + 2 * v + (l >> 4);
    float s = 0.f, s2 = 0.f;
#pragma unroll
    for (int q = 0; q < SPLIT; q++) { s += red[q][0][t][v][l]; if (G == 2) s2 += red[q][G - 1][t][v][l]; }
    if (b < a.B) store(b, s, s2);
  }
}

// fp32 GEMM for Mimi: C[m][n] (+)= sum_k A[m*lda + k] * B[n*ldb + k] (+ bias[n]). 64x64 tile, BK 16, 256 threads,
// 4x4 outputs per thread, k accumulated in ascending order by one thread (no split-K): batch invariant.
// acc: 0 = overwrite, 1 = add to C.
__global__ __launch_bounds__(256) void k_sgemm_nt(int M, int N, int K, const float* __restrict__ A, int lda,
                                                  const float* __restrict__ Bw, int ldb, float* __restrict__ C,
                                                  int ldc, const float* __restrict__ bias, int acc) {
  __shared__ float As[16][64 + 4];
  __shared__ float Bs[16][64 + 4];
  const int tid = threadIdx.x;
  const int m0 = blockIdx.y * 64, n0 = blockIdx.x * 64;
  const int tx = tid & 15, ty = tid >> 4;   // thread owns rows ty*4..+3, cols tx*4..+3
  float c[4][4];
#pragma unroll
  for (int i = 0; i < 4; i++)
#pragma unroll
    for (int j = 0; j < 4; j++) c[i][j] = 0.f;
  // loader: 256 threads x 4 elements = 64 rows x 16 k
  const int lr = tid >> 2, lk = (tid & 3) * 4;
  for (int k0 = 0; k0 < K; k0 += 16) {
    {
      const int gm = m0 + lr;
#pragma unroll
      for (int e = 0; e < 4; e++) {
        const int gk = k0 + lk + e;
        As[lk + e][lr] = (gm < M && gk < K) ? A[(size_t)gm * lda + gk] : 0.f;
      }
      const int gn = n0 + lr;
#pragma unroll
      for (int e = 0; e < 4; e++) {
        const int gk = k0 + lk + e;
        Bs[lk + e][lr] = (gn < N && gk < K) ? Bw[(size_t)gn * ldb + gk] : 0.f;
      }
    }
    __syncthreads();
#pragma unroll
    for (int kk = 0; kk < 16; kk++) {
      float av[4], bv[4];
#pragma unroll
      for (int i = 0; i < 4; i++) av[i] = As[kk][ty * 4 + i];
#pragma unroll
      for (int j = 0; j < 4; j++) bv[j] = Bs[kk][tx * 4 + j];
#pragma unroll
      for (int i = 0; i < 4; i++)
#pragma unroll
        for (int j = 0; j < 4; j++) c[i][j] = fmaf(av[i], bv[j], c[i][j]);
    }
    __syncthreads();
  }
#pragma unroll
  for (int i = 0; i < 4; i++) {
    const int gm = m0 + ty * 4 + i;
    if (gm >= M) continue;
#pragma unroll
    for (int j = 0; j < 4; j++) {
      const int gn = n0 + tx * 4 + j;
      if (gn >= N) continue;
      float v = c[i][j];
      if (bias) v += bias[gn];
      float* cp = C + (size_t)gm * ldc + gn;
      *cp = acc ? *cp + v : v;
    }
  }
}

}  // namespace kyh

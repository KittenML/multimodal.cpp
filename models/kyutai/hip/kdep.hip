// Kyutai TTS 1.6B depformer frame program for RDNA3 (HIP), v0.
//
// One call runs the 32 dependent codebook sub-steps of one audio frame for B rows:
//   x_k = in_proj[sched[k]](transformer_out) + emb_k(prev token)        (in_proj precomputed by the caller)
//   4 layers: x += O(attn(QKV(rms1(x))));  x += Down(silu(G(rms2(x))) * U(rms2(x)))
//   logits_k = head_k(norm_k(x));  token_k ~ softmax(logits_k / temp) restricted to top-k  (Gumbel-max)
// Why: the upstream PyTorch depformer issues ~6k kernels per frame and is dispatch-bound on the XTX
// (about 33 ms/frame at every B from 1 to 64; graph node cost about 3.2 us). This program issues
// 23 kernels per sub-step (736 per frame), each one a full-width memory-bound pass.
// Numerics (X tier): bf16 weights and activations, fp32 accumulation, fp32 RMSNorm statistics,
// bf16 rounding at the same places as the PyTorch module outputs. Sampling uses Philox4x32-10
// Gumbel noise, so tokens are not the reference's torch.multinomial draws (equal distribution).
#include <hip/hip_runtime.h>
#include <stdint.h>

#include "kdep.h"

typedef uint16_t bf16_t;

namespace {

constexpr int D = 1024;       // depformer width
constexpr int H = 16;         // heads
constexpr int HD = 64;        // head dim
constexpr int NQ = 32;        // codebooks = sub-steps per frame
constexpr int HID = 2048;     // gated FFN hidden
constexpr int CARD = 2048;    // audio vocabulary (logits per codebook)
constexpr int NL = 4;         // layers
constexpr int NSETS = 11;     // weight sets (schedule 0..7, 8x8, 9x8, 10x8)
constexpr int RB = 8;         // activation rows staged in LDS per pass
constexpr int WG = 256;       // threads per GEMV workgroup (8 wave32)
constexpr int ROWS_PER_WG = 8;

__device__ __forceinline__ float bf2f(bf16_t x) { return __uint_as_float(((uint32_t)x) << 16); }
__device__ __forceinline__ bf16_t f2bf(float f) {
  uint32_t u = __float_as_uint(f);
  if ((u & 0x7fffffffu) > 0x7f800000u) return (bf16_t)0x7fc0;
  u += 0x7fffu + ((u >> 16) & 1u);
  return (bf16_t)(u >> 16);
}
__device__ __forceinline__ float rnd(float f) { return bf2f(f2bf(f)); }

__device__ __forceinline__ float wsum(float v) {
#pragma unroll
  for (int o = 16; o > 0; o >>= 1) v += __shfl_xor(v, o, 32);
  return v;
}

__device__ __forceinline__ void unpack8(const uint4 v, float* f) {
  f[0] = __uint_as_float(v.x << 16); f[1] = __uint_as_float(v.x & 0xffff0000u);
  f[2] = __uint_as_float(v.y << 16); f[3] = __uint_as_float(v.y & 0xffff0000u);
  f[4] = __uint_as_float(v.z << 16); f[5] = __uint_as_float(v.z & 0xffff0000u);
  f[6] = __uint_as_float(v.w << 16); f[7] = __uint_as_float(v.w & 0xffff0000u);
}

enum Pro { PRO_NONE = 0, PRO_RMS = 1 };
enum Epi { EPI_STORE = 0, EPI_RESID = 1, EPI_QKV = 2, EPI_GATED = 3, EPI_LOGITS = 4 };

struct GemvArgs {
  const bf16_t* W;      // [N, K] row-major (nn.Linear weight)
  const bf16_t* X;      // [B, K] input rows
  const float* alpha;   // RMSNorm weight [K] (fp32) when PRO_RMS
  float eps;
  int B;
  int nrows;            // output rows handled (pairs for EPI_GATED)
  bf16_t* Y;            // EPI_STORE / EPI_GATED output [B, ldy]
  int ldy;
  bf16_t* R;            // EPI_RESID: residual stream [B, D], updated in place
  bf16_t* Q;            // EPI_QKV: q [B, D]
  bf16_t* Kc;           // EPI_QKV: k cache [B, H, NQ, HD] (this layer)
  bf16_t* Vc;
  int pos;              // EPI_QKV: sub-step index
  float* L;             // EPI_LOGITS: [B, CARD]
};

// y[b, n] = sum_k W[n, k] * pro(x)[b, k]; one output row (or gate/up pair) per wave32.
template <int K, int PRO, int EPI>
__global__ __launch_bounds__(WG) void k_gemv(GemvArgs a) {
  __shared__ __attribute__((aligned(16))) bf16_t xs[RB][K];
  const int lane = threadIdx.x & 31, wave = threadIdx.x >> 5;
  const int n = blockIdx.x * ROWS_PER_WG + wave;
  for (int b0 = 0; b0 < a.B; b0 += RB) {
    const int nb = min(RB, a.B - b0);
    __syncthreads();
    if (PRO == PRO_RMS) {
      if (wave < nb) {
        const bf16_t* xr = a.X + (size_t)(b0 + wave) * K;
        float ss = 0.f;
        for (int k = lane * 8; k < K; k += 256) {
          float f[8]; unpack8(*(const uint4*)(xr + k), f);
#pragma unroll
          for (int i = 0; i < 8; i++) ss += f[i] * f[i];
        }
        ss = wsum(ss);
        const float sc = rsqrtf(a.eps + ss / (float)K);
        for (int k = lane * 8; k < K; k += 256) {
          float f[8]; unpack8(*(const uint4*)(xr + k), f);
#pragma unroll
          for (int i = 0; i < 8; i++) xs[wave][k + i] = f2bf(f[i] * (a.alpha[k + i] * sc));
        }
      }
    } else {
      for (int i = threadIdx.x; i < nb * (K / 8); i += WG) {
        const int r = i / (K / 8), c = (i % (K / 8)) * 8;
        *(uint4*)&xs[r][c] = *(const uint4*)(a.X + (size_t)(b0 + r) * K + c);
      }
    }
    __syncthreads();
    if (n >= a.nrows) continue;
    float acc[RB], acc2[RB];
#pragma unroll
    for (int r = 0; r < RB; r++) { acc[r] = 0.f; acc2[r] = 0.f; }
    const uint4* w1 = (const uint4*)(a.W + (size_t)n * K);
    const uint4* w2 = (const uint4*)(a.W + (size_t)(n + HID) * K);   // EPI_GATED: up row
#pragma unroll
    for (int i = 0; i < K / 256; i++) {
      const int c = (lane + 32 * i);
      float wf[8], wg[8];
      unpack8(w1[c], wf);
      if (EPI == EPI_GATED) unpack8(w2[c], wg);
#pragma unroll
      for (int r = 0; r < RB; r++) {
        if (r < nb) {
          float xf[8]; unpack8(*(const uint4*)&xs[r][c * 8], xf);
#pragma unroll
          for (int j = 0; j < 8; j++) acc[r] += wf[j] * xf[j];
          if (EPI == EPI_GATED) {
#pragma unroll
            for (int j = 0; j < 8; j++) acc2[r] += wg[j] * xf[j];
          }
        }
      }
    }
#pragma unroll
    for (int r = 0; r < RB; r++) {
      if (r >= nb) break;
      const float s = wsum(acc[r]);
      float s2 = 0.f;
      if (EPI == EPI_GATED) s2 = wsum(acc2[r]);
      if (lane != 0) continue;
      const int b = b0 + r;
      if (EPI == EPI_STORE) {
        a.Y[(size_t)b * a.ldy + n] = f2bf(s);
      } else if (EPI == EPI_RESID) {
        bf16_t* rp = a.R + (size_t)b * D + n;
        *rp = f2bf(bf2f(*rp) + rnd(s));
      } else if (EPI == EPI_QKV) {
        const int p = n / D, m = n % D, h = m / HD, d = m % HD;
        const bf16_t v = f2bf(s);
        if (p == 0) a.Q[(size_t)b * D + m] = v;
        else (p == 1 ? a.Kc : a.Vc)[(((size_t)b * H + h) * NQ + a.pos) * HD + d] = v;
      } else if (EPI == EPI_GATED) {
        const float g = rnd(s), u = rnd(s2);
        a.Y[(size_t)b * a.ldy + n] = f2bf(g / (1.f + __expf(-g)) * u);
      } else {
        a.L[(size_t)b * CARD + n] = rnd(s);
      }
    }
  }
}

// x[b] = P[b, set] + (k == 0 ? E0[b] : Ek[prev[b]])  (bf16 add, rounded once)
__global__ __launch_bounds__(256) void k_embed(const bf16_t* P, int set, const bf16_t* E0, const bf16_t* Ek,
                                               const int* prev, bf16_t* X, unsigned long long* ctr, int k) {
  const int b = blockIdx.x;
  if (k == 0 && b == 0 && threadIdx.x == 0) ctr[0] += 1ull;   // new frame: advance the RNG frame counter
  const bf16_t* p = P + ((size_t)b * NSETS + set) * D;
  const bf16_t* e = (k == 0) ? E0 + (size_t)b * D : Ek + (size_t)prev[b] * D;
  for (int j = threadIdx.x; j < D; j += 256) X[(size_t)b * D + j] = f2bf(bf2f(p[j]) + bf2f(e[j]));
}

// causal attention of the current sub-step's query over sub-steps 0..pos of this frame (fp32 math)
// pbf16 = 1: the probabilities enter the P.V product rounded to bf16 and the row sum is applied at the end, as in
// the reference's fused SDPA kernels (bf16 tensor-core P.V); 0: fp32 probabilities (initial behaviour).
__global__ __launch_bounds__(64) void k_attn(const bf16_t* Q, const bf16_t* Kc, const bf16_t* Vc, bf16_t* O,
                                             int pos, float scale, int pbf16) {
  const int b = blockIdx.x / H, h = blockIdx.x % H, t = threadIdx.x;
  __shared__ float q[HD], p[NQ], izs;
  q[t] = bf2f(Q[(size_t)b * D + h * HD + t]);
  __syncthreads();
  const size_t base = ((size_t)b * H + h) * NQ * HD;
  if (t <= pos) {
    const bf16_t* kr = Kc + base + (size_t)t * HD;
    float s = 0.f;
#pragma unroll 8
    for (int d = 0; d < HD; d++) s += q[d] * bf2f(kr[d]);
    p[t] = s * scale;
  }
  __syncthreads();
  if (t == 0) {
    float m = -INFINITY;
    for (int i = 0; i <= pos; i++) m = fmaxf(m, p[i]);
    float z = 0.f;
    for (int i = 0; i <= pos; i++) { const float e = __expf(p[i] - m); z += e; p[i] = pbf16 ? rnd(e) : e; }
    const float iz = 1.f / z;
    if (!pbf16)
      for (int i = 0; i <= pos; i++) p[i] *= iz;
    izs = pbf16 ? iz : 1.f;
  }
  __syncthreads();
  float o = 0.f;
  for (int i = 0; i <= pos; i++) o += p[i] * bf2f(Vc[base + (size_t)i * HD + t]);
  O[(size_t)b * D + h * HD + t] = f2bf(o * izs);
}

// ---------------------------------------------------------------- WMMA path (RDNA3 gfx11, B >= 1 padded to 16)
// v_wmma_f32_16x16x16_bf16 (wave32): lane l supplies row/col i = l % 16, k = 0..15 of A (activations [m][k]) and
// B (weights W[n][k]); lanes 16..31 repeat lanes 0..15. Accumulator element v of lane l: row 2v + l/16, col l % 16.
// Same operand conventions as engines/tts2/include/kt2n/hip/wmma.cuh. A row's result depends only on that row
// and the fixed k order, so this path is batch invariant (identical bytes at every B).
typedef uint32_t w8_t __attribute__((ext_vector_type(8)));
typedef short ab16_t __attribute__((ext_vector_type(16)));
typedef float acc8_t __attribute__((ext_vector_type(8)));

__device__ __forceinline__ w8_t ld_run(const bf16_t* p) {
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

// Xn[b] = bf16(x[b] * alpha * rsqrt(eps + mean(x^2)))  (fp32 statistics; one row per block)
__global__ __launch_bounds__(256) void k_rms(const bf16_t* X, const float* alpha, float eps, bf16_t* Y, int K) {
  const int b = blockIdx.x, t = threadIdx.x;
  __shared__ float part[8];
  const bf16_t* xr = X + (size_t)b * K;
  float ss = 0.f;
  for (int k = t * 8; k < K; k += 2048) {
    float f[8]; unpack8(*(const uint4*)(xr + k), f);
#pragma unroll
    for (int i = 0; i < 8; i++) ss += f[i] * f[i];
  }
  ss = wsum(ss);
  if ((t & 31) == 0) part[t >> 5] = ss;
  __syncthreads();
  float tot = 0.f;
#pragma unroll
  for (int i = 0; i < 8; i++) tot += part[i];
  const float sc = rsqrtf(eps + tot / (float)K);
  for (int k = t * 8; k < K; k += 2048) {
    float f[8]; unpack8(*(const uint4*)(xr + k), f);
#pragma unroll
    for (int i = 0; i < 8; i++) Y[(size_t)b * K + k + i] = f2bf(f[i] * (alpha[k + i] * sc));
  }
}

// D[b, n] = sum_k X[b, k] W[n, k]; one 16-output tile per block, SPLIT waves split K, up to 4 row tiles (B <= 64).
template <int K, int EPI, int SPLIT>
__global__ __launch_bounds__(32 * SPLIT) void k_wgemm(GemvArgs a) {
  constexpr int G = (EPI == EPI_GATED) ? 2 : 1;
  __shared__ float red[SPLIT][G][4][8][32];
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
  const bf16_t* wr0 = a.W + (size_t)(n0 + (l & 15)) * K;
  const bf16_t* wr1 = a.W + (size_t)(n0 + HID + (l & 15)) * K;
  const bf16_t* xr = a.X + (size_t)(l & 15) * K;
  constexpr int KP = K / SPLIT;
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
#pragma unroll
  for (int g = 0; g < G; g++)
#pragma unroll
    for (int t = 0; t < 4; t++)
#pragma unroll
      for (int v = 0; v < 8; v++) red[w][g][t][v][l] = acc[g][t][v];
  __syncthreads();
  if (w != 0) return;
  const int n = n0 + (l & 15);
  for (int t = 0; t < nt; t++) {
#pragma unroll
    for (int v = 0; v < 8; v++) {
      const int b = t * 16 + 2 * v + (l >> 4);
      float s = 0.f, s2 = 0.f;
#pragma unroll
      for (int q = 0; q < SPLIT; q++) { s += red[q][0][t][v][l]; if (G == 2) s2 += red[q][G - 1][t][v][l]; }
      if (b >= a.B) continue;
      if (EPI == EPI_STORE) {
        a.Y[(size_t)b * a.ldy + n] = f2bf(s);
      } else if (EPI == EPI_RESID) {
        bf16_t* rp = a.R + (size_t)b * D + n;
        *rp = f2bf(bf2f(*rp) + rnd(s));
      } else if (EPI == EPI_QKV) {
        const int p = n / D, m = n % D, h = m / HD, d = m % HD;
        const bf16_t val = f2bf(s);
        if (p == 0) a.Q[(size_t)b * D + m] = val;
        else (p == 1 ? a.Kc : a.Vc)[(((size_t)b * H + h) * NQ + a.pos) * HD + d] = val;
      } else if (EPI == EPI_GATED) {
        const float g = rnd(s), u = rnd(s2);
        a.Y[(size_t)b * a.ldy + n] = f2bf(g / (1.f + __expf(-g)) * u);
      } else {
        a.L[(size_t)b * CARD + n] = rnd(s);
      }
    }
  }
}

// Same GEMM with more waves per tile (SPLIT up to 16) and a fixed-order LDS tree reduction (half the LDS of a flat
// reduction): wave w >= h adds into wave w - h for h = SPLIT/2, ..., 1. The order depends only on SPLIT, never on B,
// so the result stays batch invariant. Why: at 64 rows the O and down projections (N = 1024) had only 64 tiles x 4
// waves = 256 waves on 96 CUs, too few to keep the memory system busy (kdep frame 18 ms at 64 rows vs 9.9 at 16).
template <int K, int EPI, int SPLIT>
__global__ __launch_bounds__(32 * SPLIT) void k_wgemm2(GemvArgs a) {
  constexpr int G = (EPI == EPI_GATED) ? 2 : 1;
  constexpr int HALF = SPLIT / 2;
  __shared__ float red[HALF > 0 ? HALF : 1][G][4][8][32];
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
  const bf16_t* wr0 = a.W + (size_t)(n0 + (l & 15)) * K;
  const bf16_t* wr1 = a.W + (size_t)(n0 + HID + (l & 15)) * K;
  const bf16_t* xr = a.X + (size_t)(l & 15) * K;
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
#pragma unroll
  for (int h = HALF; h >= 1; h >>= 1) {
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
  const int n = n0 + (l & 15);
#pragma unroll
  for (int t = 0; t < 4; t++) {
    if (t >= nt) break;
#pragma unroll
    for (int v = 0; v < 8; v++) {
      const int b = t * 16 + 2 * v + (l >> 4);
      if (b >= a.B) continue;
      const float s = acc[0][t][v];
      if (EPI == EPI_STORE) {
        a.Y[(size_t)b * a.ldy + n] = f2bf(s);
      } else if (EPI == EPI_RESID) {
        bf16_t* rp = a.R + (size_t)b * D + n;
        *rp = f2bf(bf2f(*rp) + rnd(s));
      } else if (EPI == EPI_QKV) {
        const int p = n / D, m = n % D, h = m / HD, d = m % HD;
        const bf16_t val = f2bf(s);
        if (p == 0) a.Q[(size_t)b * D + m] = val;
        else (p == 1 ? a.Kc : a.Vc)[(((size_t)b * H + h) * NQ + a.pos) * HD + d] = val;
      } else if (EPI == EPI_GATED) {
        const float g = rnd(s), u = rnd(acc[G - 1][t][v]);
        a.Y[(size_t)b * a.ldy + n] = f2bf(g / (1.f + __expf(-g)) * u);
      } else {
        a.L[(size_t)b * CARD + n] = rnd(s);
      }
    }
  }
}

int g_kdep_mode = 0;   // 0 = k_wgemm SPLIT 4 (initial), 1 = k_wgemm2 (QKV/gated/head SPLIT 8, O/down SPLIT 16)
int g_kdep_pbf16 = 0;  // attention probabilities rounded to bf16 before P.V (reference fused-SDPA numerics)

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

// top-k (ties at the threshold included) + Gumbel-max sampling of softmax(logits / temp); one row per block
__global__ __launch_bounds__(256) void k_sample(const float* L, long long* out, int* prev, int k,
                                                const unsigned long long* ctr, unsigned long long seed,
                                                float inv_temp, int topk) {
  const int b = blockIdx.x, t = threadIdx.x;
  __shared__ uint32_t keys[CARD];
  __shared__ int cnt;
  __shared__ float best[256];
  __shared__ int besti[256];
  const float* l = L + (size_t)b * CARD;
  for (int i = t; i < CARD; i += 256) keys[i] = okey(l[i]);
  uint32_t ans = 0;
  for (int bit = 31; bit >= 0; bit--) {
    const uint32_t cand = ans | (1u << bit);
    if (t == 0) cnt = 0;
    __syncthreads();
    int c = 0;
    for (int i = t; i < CARD; i += 256) c += keys[i] >= cand;
    if (c) atomicAdd(&cnt, c);
    __syncthreads();
    if (cnt >= topk) ans = cand;
    __syncthreads();
  }
  const unsigned long long fr = ctr[0];
  float bv = -INFINITY; int bi = 0;
  for (int i = t; i < CARD; i += 256) {
    if (keys[i] < ans) continue;
    uint32_t c4[4] = {(uint32_t)i, (uint32_t)(k | (b << 8)), (uint32_t)fr, (uint32_t)(fr >> 32)};
    philox(c4, (uint32_t)seed, (uint32_t)(seed >> 32));
    const float u = ((c4[0] >> 8) + 0.5f) * (1.f / 16777216.f);
    const float s = l[i] * inv_temp - __logf(-__logf(u));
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
  if (t == 0) { out[(size_t)b * NQ + k] = besti[0]; prev[b] = besti[0]; }
}


// Same sampler keyed per row: Philox key = the row's request seed, counter = (vocab index, codebook | 0x100,
// row step, 'KYUT'). A row's draws depend only on its own seed and step, never on its slot or the batch
// (seeded determinism at any bucket; KYUTAI-14 follow-up).
__global__ __launch_bounds__(256) void k_sample_rows(const float* L, long long* out, int* prev, int k,
                                                     const unsigned long long* row_seed, const int* row_step,
                                                     float inv_temp, int topk) {
  const int b = blockIdx.x, t = threadIdx.x;
  __shared__ uint32_t keys[CARD];
  __shared__ int cnt;
  __shared__ float best[256];
  __shared__ int besti[256];
  const float* l = L + (size_t)b * CARD;
  for (int i = t; i < CARD; i += 256) keys[i] = okey(l[i]);
  uint32_t ans = 0;
  for (int bit = 31; bit >= 0; bit--) {
    const uint32_t cand = ans | (1u << bit);
    if (t == 0) cnt = 0;
    __syncthreads();
    int c = 0;
    for (int i = t; i < CARD; i += 256) c += keys[i] >= cand;
    if (c) atomicAdd(&cnt, c);
    __syncthreads();
    if (cnt >= topk) ans = cand;
    __syncthreads();
  }
  const unsigned long long seed = row_seed[b];
  const uint32_t step = (uint32_t)row_step[b];
  float bv = -INFINITY; int bi = 0;
  for (int i = t; i < CARD; i += 256) {
    if (keys[i] < ans) continue;
    uint32_t c4[4] = {(uint32_t)i, (uint32_t)(k | 0x100), step, 0x4B595554u};
    philox(c4, (uint32_t)seed, (uint32_t)(seed >> 32));
    const float u = ((c4[0] >> 8) + 0.5f) * (1.f / 16777216.f);
    const float s = l[i] * inv_temp - __logf(-__logf(u));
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
  if (t == 0) { out[(size_t)b * NQ + k] = besti[0]; prev[b] = besti[0]; }
}

}  // namespace

extern "C" {

// struct KDepWeights: kdep.h (layout shared with the ctypes binding kdep.py)

// Workspace (bytes) needed for B rows (activation buffers padded to a multiple of 16 rows for the WMMA path).
size_t kdep_workspace_bytes(int B) {
  const size_t Bp = (size_t)((B + 15) & ~15);
  size_t s = 0;
  s += Bp * D * 2 * 4;                        // x, xn, q, o
  s += (size_t)NL * 2 * B * H * NQ * HD * 2;  // per-layer K/V of this frame
  s += Bp * HID * 2;                          // h
  s += (size_t)B * CARD * 4;                  // logits
  s += (size_t)B * 4;                         // prev
  return s + 8192;
}

// P: [B, NSETS, D] bf16 in-proj outputs; E0: [B, D] bf16 text embedding of step 0.
// out: [B, NQ] int64 tokens. ctr: device uint64 frame counter (persistent). dbg_logits: optional [NQ, B, CARD] fp32.
// path: 0 = FFMA GEMV kernels (fused RMSNorm prologue), 1 = WMMA kernels (separate RMSNorm pass), batch invariant.
static int frame_impl(const KDepWeights* w, int B, const void* P, const void* E0, long long* out, void* ws,
               unsigned long long* ctr, unsigned long long seed, float temp, int topk, void* dbg_logits,
               hipStream_t st, int path, const unsigned long long* row_seed, const int* row_step) {
  if (B < 1 || B > 64) return -1;
  const size_t Bp = (size_t)((B + 15) & ~15);
  char* p = (char*)ws;
  auto take = [&](size_t n) { char* r = p; p += (n + 255) & ~(size_t)255; return r; };
  bf16_t* X = (bf16_t*)take(Bp * D * 2);
  bf16_t* Xn = (bf16_t*)take(Bp * D * 2);
  bf16_t* Qb = (bf16_t*)take(Bp * D * 2);
  bf16_t* Ob = (bf16_t*)take(Bp * D * 2);
  bf16_t* KV = (bf16_t*)take((size_t)NL * 2 * B * H * NQ * HD * 2);
  bf16_t* Hb = (bf16_t*)take(Bp * HID * 2);
  float* Lg = (float*)take((size_t)B * CARD * 4);
  int* prev = (int*)take((size_t)B * 4);
  const size_t kvl = (size_t)B * H * NQ * HD;
  const float scale = 0.125f;  // 1/sqrt(64)
  constexpr int SP = 4;
  for (int k = 0; k < NQ; k++) {
    const int s = w->sched[k];
    hipLaunchKernelGGL(k_embed, dim3(B), dim3(256), 0, st, (const bf16_t*)P, s, (const bf16_t*)E0,
                       (const bf16_t*)w->emb[k], prev, X, ctr, k);
    for (int l = 0; l < NL; l++) {
      bf16_t* Kc = KV + (size_t)(2 * l) * kvl;
      bf16_t* Vc = KV + (size_t)(2 * l + 1) * kvl;
      GemvArgs a{};
      a.B = B; a.X = X; a.alpha = (const float*)w->n1[l]; a.eps = w->eps1[l];
      a.W = (const bf16_t*)w->qkv[s][l]; a.nrows = 3 * D; a.Q = Qb; a.Kc = Kc; a.Vc = Vc; a.pos = k;
      if (path == 0) {
        hipLaunchKernelGGL((k_gemv<D, PRO_RMS, EPI_QKV>), dim3(3 * D / ROWS_PER_WG), dim3(WG), 0, st, a);
      } else {
        hipLaunchKernelGGL(k_rms, dim3(B), dim3(256), 0, st, (const bf16_t*)X, a.alpha, a.eps, Xn, D);
        a.X = Xn;
        if (g_kdep_mode) hipLaunchKernelGGL((k_wgemm2<D, EPI_QKV, 8>), dim3(3 * D / 16), dim3(256), 0, st, a);
        else hipLaunchKernelGGL((k_wgemm<D, EPI_QKV, SP>), dim3(3 * D / 16), dim3(32 * SP), 0, st, a);
      }
      hipLaunchKernelGGL(k_attn, dim3(B * H), dim3(64), 0, st, (const bf16_t*)Qb, (const bf16_t*)Kc,
                         (const bf16_t*)Vc, Ob, k, scale, g_kdep_pbf16);
      GemvArgs o{};
      o.B = B; o.X = Ob; o.W = (const bf16_t*)w->o[s][l]; o.nrows = D; o.R = X;
      if (path == 0) hipLaunchKernelGGL((k_gemv<D, PRO_NONE, EPI_RESID>), dim3(D / ROWS_PER_WG), dim3(WG), 0, st, o);
      else if (g_kdep_mode) hipLaunchKernelGGL((k_wgemm2<D, EPI_RESID, 16>), dim3(D / 16), dim3(512), 0, st, o);
      else hipLaunchKernelGGL((k_wgemm<D, EPI_RESID, SP>), dim3(D / 16), dim3(32 * SP), 0, st, o);
      GemvArgs g{};
      g.B = B; g.X = X; g.alpha = (const float*)w->n2[l]; g.eps = w->eps2[l];
      g.W = (const bf16_t*)w->gu[s][l]; g.nrows = HID; g.Y = Hb; g.ldy = HID;
      if (path == 0) {
        hipLaunchKernelGGL((k_gemv<D, PRO_RMS, EPI_GATED>), dim3(HID / ROWS_PER_WG), dim3(WG), 0, st, g);
      } else {
        hipLaunchKernelGGL(k_rms, dim3(B), dim3(256), 0, st, (const bf16_t*)X, g.alpha, g.eps, Xn, D);
        g.X = Xn;
        if (g_kdep_mode) hipLaunchKernelGGL((k_wgemm2<D, EPI_GATED, 8>), dim3(HID / 16), dim3(256), 0, st, g);
        else hipLaunchKernelGGL((k_wgemm<D, EPI_GATED, SP>), dim3(HID / 16), dim3(32 * SP), 0, st, g);
      }
      GemvArgs dn{};
      dn.B = B; dn.X = Hb; dn.W = (const bf16_t*)w->down[s][l]; dn.nrows = D; dn.R = X;
      if (path == 0) hipLaunchKernelGGL((k_gemv<HID, PRO_NONE, EPI_RESID>), dim3(D / ROWS_PER_WG), dim3(WG), 0, st, dn);
      else if (g_kdep_mode) hipLaunchKernelGGL((k_wgemm2<HID, EPI_RESID, 16>), dim3(D / 16), dim3(512), 0, st, dn);
      else hipLaunchKernelGGL((k_wgemm<HID, EPI_RESID, SP>), dim3(D / 16), dim3(32 * SP), 0, st, dn);
    }
    GemvArgs hd{};
    hd.B = B; hd.X = X; hd.W = (const bf16_t*)w->head[k]; hd.nrows = CARD;
    hd.L = dbg_logits ? (float*)dbg_logits + (size_t)k * B * CARD : Lg;
    if (path == 0) {
      if (w->hn[k]) {
        hd.alpha = (const float*)w->hn[k]; hd.eps = w->epsh[k];
        hipLaunchKernelGGL((k_gemv<D, PRO_RMS, EPI_LOGITS>), dim3(CARD / ROWS_PER_WG), dim3(WG), 0, st, hd);
      } else {
        hipLaunchKernelGGL((k_gemv<D, PRO_NONE, EPI_LOGITS>), dim3(CARD / ROWS_PER_WG), dim3(WG), 0, st, hd);
      }
    } else {
      if (w->hn[k]) {
        hipLaunchKernelGGL(k_rms, dim3(B), dim3(256), 0, st, (const bf16_t*)X, (const float*)w->hn[k], w->epsh[k], Xn, D);
        hd.X = Xn;
      }
      if (g_kdep_mode) hipLaunchKernelGGL((k_wgemm2<D, EPI_LOGITS, 8>), dim3(CARD / 16), dim3(256), 0, st, hd);
      else hipLaunchKernelGGL((k_wgemm<D, EPI_LOGITS, SP>), dim3(CARD / 16), dim3(32 * SP), 0, st, hd);
    }
    if (row_seed)
      hipLaunchKernelGGL(k_sample_rows, dim3(B), dim3(256), 0, st, (const float*)hd.L, out, prev, k, row_seed,
                         row_step, 1.f / temp, topk);
    else
      hipLaunchKernelGGL(k_sample, dim3(B), dim3(256), 0, st, (const float*)hd.L, out, prev, k,
                         (const unsigned long long*)ctr, seed, 1.f / temp, topk);
  }
  return (int)hipGetLastError();
}

int kdep_frame(const KDepWeights* w, int B, const void* P, const void* E0, long long* out, void* ws,
               unsigned long long* ctr, unsigned long long seed, float temp, int topk, void* dbg_logits,
               hipStream_t st, int path) {
  return frame_impl(w, B, P, E0, out, ws, ctr, seed, temp, topk, dbg_logits, st, path, nullptr, nullptr);
}

// Per-row seeded variant used by the native plugin: row_seed [B] (u64) and row_step [B] (int) in device memory.
// ctr may be any device u64 (k_embed still advances it; the sampler ignores it).
int kdep_frame_rows(const KDepWeights* w, int B, const void* P, const void* E0, long long* out, void* ws,
                    unsigned long long* ctr, const unsigned long long* row_seed, const int* row_step, float temp,
                    int topk, void* dbg_logits, hipStream_t st) {
  return frame_impl(w, B, P, E0, out, ws, ctr, 0ull, temp, topk, dbg_logits, st, 1, row_seed, row_step);
}

// Selects the WMMA GEMM variant for later kdep_frame* calls (and graph captures): 0 = initial k_wgemm, 1 = k_wgemm2.
void kdep_set_mode(int mode) { g_kdep_mode = mode; }
void kdep_set_attn_pbf16(int on) { g_kdep_pbf16 = on; }

}  // extern "C"

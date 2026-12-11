// MOSS-Audio-Tokenizer-Nano streaming decoder kernels (fp32), see vn_codec.h.
#include "vn_codec.h"

#include <math.h>
#include <stdlib.h>

// fp32 throughout; no contraction of separate torch ops into FMAs (the GEMMs use explicit fmaf).
#pragma clang fp contract(off)

namespace vnc {
namespace {

__device__ __forceinline__ float wave_sum(float v) {
#pragma unroll
  for (int o = 16; o > 0; o >>= 1) v += __shfl_xor(v, o, 32);
  return v;
}

// ---------------------------------------------------------------------------------------------------------------
// SGEMM: 64 x 64 tile, BK = 16, 256 threads, 4 x 4 outputs per thread. A [m][k] (lda), W [n][k], both k-contiguous.
constexpr int BM = 64, BN = 64, BK = 16;
template <int EPI>
__global__ void __launch_bounds__(256) k_sgemm(const float* __restrict__ A, int lda, int m,
                                               const float* __restrict__ W, int n, int k, float* C, int ldc,
                                               const float* __restrict__ vec, const float* R, int ldr) {
  __shared__ float As[BK][BM + 4];
  __shared__ float Ws[BK][BN + 4];
  const int tid = threadIdx.x;
  const int m0 = blockIdx.y * BM, n0 = blockIdx.x * BN;
  const int tx = tid & 15, ty = tid >> 4;  // outputs rows ty + 16 i, cols tx + 16 j
  float acc[4][4];
#pragma unroll
  for (int i = 0; i < 4; ++i)
#pragma unroll
    for (int j = 0; j < 4; ++j) acc[i][j] = 0.f;
  // loader: 64 rows x 16 k = 1024 floats per operand = 256 float4
  const int lr = tid >> 2, lk = (tid & 3) * 4;
  for (int k0 = 0; k0 < k; k0 += BK) {
    {
      const int gm = m0 + lr;
      float4 v = make_float4(0.f, 0.f, 0.f, 0.f);
      if (gm < m) v = *reinterpret_cast<const float4*>(A + static_cast<size_t>(gm) * lda + k0 + lk);
      As[lk + 0][lr] = v.x; As[lk + 1][lr] = v.y; As[lk + 2][lr] = v.z; As[lk + 3][lr] = v.w;
      const int gn = n0 + lr;
      float4 w = make_float4(0.f, 0.f, 0.f, 0.f);
      if (gn < n) w = *reinterpret_cast<const float4*>(W + static_cast<size_t>(gn) * k + k0 + lk);
      Ws[lk + 0][lr] = w.x; Ws[lk + 1][lr] = w.y; Ws[lk + 2][lr] = w.z; Ws[lk + 3][lr] = w.w;
    }
    __syncthreads();
#pragma unroll
    for (int kk = 0; kk < BK; ++kk) {
      float a[4], b[4];
#pragma unroll
      for (int i = 0; i < 4; ++i) a[i] = As[kk][ty + 16 * i];
#pragma unroll
      for (int j = 0; j < 4; ++j) b[j] = Ws[kk][tx + 16 * j];
#pragma unroll
      for (int i = 0; i < 4; ++i)
#pragma unroll
        for (int j = 0; j < 4; ++j) acc[i][j] = fmaf(a[i], b[j], acc[i][j]);
    }
    __syncthreads();
  }
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    const int gm = m0 + ty + 16 * i;
    if (gm >= m) continue;
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      const int gn = n0 + tx + 16 * j;
      if (gn >= n) continue;
      float v = acc[i][j];
      if constexpr (EPI == E_BIAS) v = v + vec[gn];
      if constexpr (EPI == E_GELU) v = 0.5f * v * (1.f + erff(v * 0.70710678118654752440f));
      if constexpr (EPI == E_RESID_SCALE) v = R[static_cast<size_t>(gm) * ldr + gn] + vec[gn] * v;
      C[static_cast<size_t>(gm) * ldc + gn] = v;
    }
  }
}

// SGEMM, large tile: 128 x 128 outputs per block, BK = 8, 256 threads, 8 x 8 outputs per thread (rows ty*4+i and
// 64+ty*4+i, columns tx*4+j and 64+tx*4+j), float4 LDS reads, register double buffering of the next k-tile.
// Every output accumulates fmaf(a[k], w[k], acc) for k = 0 .. K-1 in order, exactly like k_sgemm: the results are
// bit-identical to it (a pure refactor), only faster for large M.
constexpr int GM = 128, GN = 128, GK = 8;
template <int EPI>
__global__ void __launch_bounds__(256) k_sgemm_big(const float* __restrict__ A, int lda, int m,
                                                   const float* __restrict__ W, int n, int k, float* C, int ldc,
                                                   const float* __restrict__ vec, const float* R, int ldr) {
  __shared__ float4 As[2][GK][GM / 4];
  __shared__ float4 Ws[2][GK][GN / 4];
  const int tid = threadIdx.x, tx = tid & 15, ty = tid >> 4;
  const int m0 = blockIdx.y * GM, n0 = blockIdx.x * GN;
  // loader: thread -> (row lr = tid / 2, k quad lk = (tid & 1) * 4) of the 128 x 8 A and W tiles
  const int lr = tid >> 1, lk = (tid & 1) * 4;
  const int gm = m0 + lr, gn = n0 + lr;
  const float* ap = A + static_cast<size_t>(gm < m ? gm : 0) * lda + lk;
  const float* wp = W + static_cast<size_t>(gn < n ? gn : 0) * k + lk;
  float4 ra = gm < m ? *reinterpret_cast<const float4*>(ap) : make_float4(0.f, 0.f, 0.f, 0.f);
  float4 rw = gn < n ? *reinterpret_cast<const float4*>(wp) : make_float4(0.f, 0.f, 0.f, 0.f);
  float acc[8][8];
#pragma unroll
  for (int i = 0; i < 8; ++i)
#pragma unroll
    for (int j = 0; j < 8; ++j) acc[i][j] = 0.f;
  float* as = reinterpret_cast<float*>(As);
  float* ws = reinterpret_cast<float*>(Ws);
  const int nt = k / GK;
  for (int t = 0; t < nt; ++t) {
    const int b = t & 1;
    // store the prefetched tile (transposed: [k][row])
    as[(b * GK + lk + 0) * GM + lr] = ra.x;
    as[(b * GK + lk + 1) * GM + lr] = ra.y;
    as[(b * GK + lk + 2) * GM + lr] = ra.z;
    as[(b * GK + lk + 3) * GM + lr] = ra.w;
    ws[(b * GK + lk + 0) * GN + lr] = rw.x;
    ws[(b * GK + lk + 1) * GN + lr] = rw.y;
    ws[(b * GK + lk + 2) * GN + lr] = rw.z;
    ws[(b * GK + lk + 3) * GN + lr] = rw.w;
    __syncthreads();
    if (t + 1 < nt) {  // prefetch the next k-tile into registers while this one is consumed
      ra = gm < m ? *reinterpret_cast<const float4*>(ap + (t + 1) * GK) : make_float4(0.f, 0.f, 0.f, 0.f);
      rw = gn < n ? *reinterpret_cast<const float4*>(wp + (t + 1) * GK) : make_float4(0.f, 0.f, 0.f, 0.f);
    }
#pragma unroll
    for (int kk = 0; kk < GK; ++kk) {
      const float4 a0 = As[b][kk][ty], a1 = As[b][kk][16 + ty];
      const float4 w0 = Ws[b][kk][tx], w1 = Ws[b][kk][16 + tx];
      const float a[8] = {a0.x, a0.y, a0.z, a0.w, a1.x, a1.y, a1.z, a1.w};
      const float w[8] = {w0.x, w0.y, w0.z, w0.w, w1.x, w1.y, w1.z, w1.w};
#pragma unroll
      for (int i = 0; i < 8; ++i)
#pragma unroll
        for (int j = 0; j < 8; ++j) acc[i][j] = fmaf(a[i], w[j], acc[i][j]);
    }
    // no second barrier: iteration t + 1 writes the other buffer, and buffer b is rewritten at t + 2 only after
    // every thread has passed the barrier of t + 1 (which it reaches after finishing this compute).
  }
#pragma unroll
  for (int i = 0; i < 8; ++i) {
    const int r = m0 + (i < 4 ? ty * 4 + i : 64 + ty * 4 + (i - 4));
    if (r >= m) continue;
#pragma unroll
    for (int j = 0; j < 8; ++j) {
      const int c = n0 + (j < 4 ? tx * 4 + j : 64 + tx * 4 + (j - 4));
      if (c >= n) continue;
      float v = acc[i][j];
      if constexpr (EPI == E_BIAS) v = v + vec[c];
      if constexpr (EPI == E_GELU) v = 0.5f * v * (1.f + erff(v * 0.70710678118654752440f));
      if constexpr (EPI == E_RESID_SCALE) v = R[static_cast<size_t>(r) * ldr + c] + vec[c] * v;
      C[static_cast<size_t>(r) * ldc + c] = v;
    }
  }
}

// ---------------------------------------------------------------------------------------------------------------
__global__ void __launch_bounds__(128) k_layernorm(const float* x, int m, const float* w, const float* b, float* y,
                                                   float eps) {
  const int lane = threadIdx.x & 31;
  const int row = blockIdx.x * 4 + (threadIdx.x >> 5);
  if (row >= m) return;
  const float* xr = x + static_cast<size_t>(row) * kD;
  float v[8], s = 0.f;
#pragma unroll
  for (int u = 0; u < 8; ++u) { v[u] = xr[lane + 32 * u]; s += v[u]; }
  const float mean = wave_sum(s) / kD;
  float q = 0.f;
#pragma unroll
  for (int u = 0; u < 8; ++u) { const float d = v[u] - mean; q += d * d; }
  const float rstd = 1.0f / sqrtf(wave_sum(q) / kD + eps);
  float* yr = y + static_cast<size_t>(row) * kD;
#pragma unroll
  for (int u = 0; u < 8; ++u) {
    const int c = lane + 32 * u;
    yr[c] = (v[u] - mean) * rstd * w[c] + b[c];
  }
}

__global__ void __launch_bounds__(256) k_rlfq(const int* codes, int K, const float* table, float* emb) {
  const int tok = blockIdx.x;  // r * K + f
  const int* cd = codes + static_cast<size_t>(tok) * kNQ;
  for (int c = threadIdx.x; c < kRvq; c += 256) {
    float e = 0.f;
#pragma unroll
    for (int i = 0; i < kNQ; ++i) e += table[(static_cast<size_t>(i) * kCB + cd[i]) * kRvq + c];
    emb[static_cast<size_t>(tok) * kRvq + c] = e;
  }
}

__global__ void __launch_bounds__(256) k_patch(const float* X, int D, int h, float* Y) {
  const int t = blockIdx.x;  // input token
  const float* xr = X + static_cast<size_t>(t) * D * h;
  for (int e = threadIdx.x; e < D * h; e += 256) {
    const int c = e / h, j = e % h;
    Y[(static_cast<size_t>(t) * h + j) * D + c] = xr[e];
  }
}

// ---------------------------------------------------------------------------------------------------------------
// q/k RoPE + ring write. One block of 128 threads per token: 4 heads x 32 pairs.
__global__ void __launch_bounds__(128) k_qkv_rope_ring(const float* qkv, StageCall sc, float* kring, float* vring,
                                                       float* Q) {
  const int tok = blockIdx.x, r = tok / sc.T, t = tok % sc.T;
  const int ntok = sc.nvalid[r] * sc.tpf;
  if (t >= ntok) return;
  const int slot = sc.slot_of[r];
  const int p = sc.off[slot] + t;
  const int h = threadIdx.x >> 5, i = threadIdx.x & 31;  // pair i of head h: dims 2i, 2i + 1
  const float* row = qkv + static_cast<size_t>(tok) * 3 * kD;
  const float freq = expf(static_cast<float>(i) * sc.fc);
  const float ang = freq * static_cast<float>(p);
  const float rc = cosf(ang), rs = sinf(ang);
  const int d0 = h * kHd + 2 * i;
  const float qr = row[d0], qi = row[d0 + 1], kr = row[kD + d0], ki = row[kD + d0 + 1];
  float* q = Q + static_cast<size_t>(tok) * kD;
  q[d0] = qr * rc - qi * rs;
  q[d0 + 1] = qr * rs + qi * rc;
  const int ps = p % sc.C;
  const size_t base = static_cast<size_t>(slot) * sc.layer_stride + (static_cast<size_t>(h) * sc.C + ps) * kHd + 2 * i;
  kring[base] = kr * rc - ki * rs;
  kring[base + 1] = kr * rs + ki * rc;
  vring[base] = row[2 * kD + d0];
  vring[base + 1] = row[2 * kD + d0 + 1];
}

// Sliding-window attention. Block = (row r, head h, 16-query tile), 256 threads.
constexpr int QT = 16, KT = 64;
__global__ void __launch_bounds__(256) k_ring_attn(const float* Q, StageCall sc, const float* kring,
                                                   const float* vring, float* O) {
  const int r = blockIdx.x, h = blockIdx.y, q0 = blockIdx.z * QT;
  const int ntok = sc.nvalid[r] * sc.tpf;
  if (q0 >= ntok) return;
  const int slot = sc.slot_of[r];
  const int off = sc.off[slot];
  const int nq = min(QT, ntok - q0);
  const int tid = threadIdx.x;
  // rows padded to 68 floats: 16-byte aligned float4 LDS reads (4x fewer LDS instructions than scalar reads; the
  // fmaf order per output is unchanged, so the results are bit-identical to the scalar version)
  constexpr int LD = kHd + 4;
  __shared__ __attribute__((aligned(16))) float Qs[QT][LD];
  __shared__ __attribute__((aligned(16))) float Ks[KT][LD];
  __shared__ __attribute__((aligned(16))) float Vs[KT][LD];
  __shared__ float Ps[QT][KT + 1];
  for (int e = tid; e < QT * kHd; e += 256) {
    const int i = e / kHd, d = e % kHd;
    Qs[i][d] = (i < nq) ? Q[static_cast<size_t>(r * sc.T + q0 + i) * kD + h * kHd + d] * 0.125f : 0.f;
  }
  const float* kb = kring + static_cast<size_t>(slot) * sc.layer_stride + static_cast<size_t>(h) * sc.C * kHd;
  const float* vb = vring + static_cast<size_t>(slot) * sc.layer_stride + static_cast<size_t>(h) * sc.C * kHd;
  const int qi = tid >> 4, kj = tid & 15;  // scores: query qi, keys kj + 16 u; outputs: query qi, dims 4 kj .. +3
  const int pq = off + q0 + qi;           // this thread's query position
  const int p_first = off + q0, p_last = off + q0 + nq - 1;
  // Key chunks start at multiples of KT in ABSOLUTE position (not at this tile's first key): every query then folds
  // the same chunks in the same order whatever tile / codec call it lands in, so a row's audio bytes do not depend
  // on how its frames were grouped into calls or batched with other rows (chunks with no valid key are exact no-ops).
  const int lo = (max(0, p_first - sc.context + 1) / KT) * KT;
  float mrun = -INFINITY, lrun = 0.f, o[4] = {0.f, 0.f, 0.f, 0.f};
  for (int k0 = lo; k0 <= p_last; k0 += KT) {
    __syncthreads();
    for (int e = tid; e < KT * kHd / 4; e += 256) {
      const int j = e / (kHd / 4), d = (e % (kHd / 4)) * 4;
      const int pk = k0 + j;
      float4 kv = make_float4(0.f, 0.f, 0.f, 0.f), vv = kv;
      if (pk <= p_last) {
        const size_t a = static_cast<size_t>(pk % sc.C) * kHd + d;
        kv = *reinterpret_cast<const float4*>(kb + a);
        vv = *reinterpret_cast<const float4*>(vb + a);
      }
      *reinterpret_cast<float4*>(&Ks[j][d]) = kv;
      *reinterpret_cast<float4*>(&Vs[j][d]) = vv;
    }
    __syncthreads();
    float sc4[4];
    float cmax = -INFINITY;
#pragma unroll
    for (int u = 0; u < 4; ++u) {
      const int j = kj + 16 * u, pk = k0 + j;
      float s = -INFINITY;
      if (qi < nq && pk <= pq && pq - pk < sc.context) {
        float d = 0.f;
#pragma unroll
        for (int dd = 0; dd < kHd; dd += 4) {
          const float4 q4 = *reinterpret_cast<const float4*>(&Qs[qi][dd]);
          const float4 k4 = *reinterpret_cast<const float4*>(&Ks[j][dd]);
          d = fmaf(q4.x, k4.x, d);
          d = fmaf(q4.y, k4.y, d);
          d = fmaf(q4.z, k4.z, d);
          d = fmaf(q4.w, k4.w, d);
        }
        s = d;
      }
      sc4[u] = s;
      cmax = fmaxf(cmax, s);
    }
    // reduce over the 16 threads of this query (consecutive lanes kj = 0..15)
#pragma unroll
    for (int o2 = 8; o2 > 0; o2 >>= 1) cmax = fmaxf(cmax, __shfl_xor(cmax, o2, 16));
    const float nm = fmaxf(mrun, cmax);
    const float corr = (mrun == -INFINITY) ? 0.f : expf(mrun - nm);
    float ps = 0.f;
#pragma unroll
    for (int u = 0; u < 4; ++u) {
      const float pv = (sc4[u] == -INFINITY) ? 0.f : expf(sc4[u] - nm);
      Ps[qi][kj + 16 * u] = pv;
      ps += pv;
    }
#pragma unroll
    for (int o2 = 8; o2 > 0; o2 >>= 1) ps += __shfl_xor(ps, o2, 16);
    lrun = lrun * corr + ps;
    mrun = nm;
#pragma unroll
    for (int u = 0; u < 4; ++u) o[u] *= corr;
    __syncthreads();
#pragma unroll 8
    for (int j = 0; j < KT; ++j) {
      const float pv = Ps[qi][j];
      const float4 v4 = *reinterpret_cast<const float4*>(&Vs[j][4 * kj]);
      o[0] = fmaf(pv, v4.x, o[0]);
      o[1] = fmaf(pv, v4.y, o[1]);
      o[2] = fmaf(pv, v4.z, o[2]);
      o[3] = fmaf(pv, v4.w, o[3]);
    }
  }
  if (qi < nq) {
    float* orow = O + static_cast<size_t>(r * sc.T + q0 + qi) * kD + h * kHd + 4 * kj;
#pragma unroll
    for (int u = 0; u < 4; ++u) orow[u] = o[u] / lrun;
  }
}

// Same attention, 32 queries per block (2 per thread: tile rows qi and qi + 16): each K/V chunk staged in LDS once
// serves twice the queries and every K/V float4 LDS read feeds two dot products. The lane -> key mapping (keys
// kj + 16 u), the 16-lane max / sum trees and the per-output fmaf order are those of k_ring_attn, so every query's
// result is bit-identical to it.
constexpr int QT2 = 32;
__global__ void __launch_bounds__(256) k_ring_attn2(const float* Q, StageCall sc, const float* kring,
                                                    const float* vring, float* O) {
  const int r = blockIdx.x, h = blockIdx.y, q0 = blockIdx.z * QT2;
  const int ntok = sc.nvalid[r] * sc.tpf;
  if (q0 >= ntok) return;
  const int slot = sc.slot_of[r];
  const int off = sc.off[slot];
  const int nq = min(QT2, ntok - q0);
  const int tid = threadIdx.x;
  constexpr int LD = kHd + 4;
  __shared__ __attribute__((aligned(16))) float Qs[QT2][LD];
  __shared__ __attribute__((aligned(16))) float Ks[KT][LD];
  __shared__ __attribute__((aligned(16))) float Vs[KT][LD];
  __shared__ float Ps[QT2][KT + 1];
  for (int e = tid; e < QT2 * kHd; e += 256) {
    const int i = e / kHd, d = e % kHd;
    Qs[i][d] = (i < nq) ? Q[static_cast<size_t>(r * sc.T + q0 + i) * kD + h * kHd + d] * 0.125f : 0.f;
  }
  const float* kb = kring + static_cast<size_t>(slot) * sc.layer_stride + static_cast<size_t>(h) * sc.C * kHd;
  const float* vb = vring + static_cast<size_t>(slot) * sc.layer_stride + static_cast<size_t>(h) * sc.C * kHd;
  const int qi = tid >> 4, kj = tid & 15;
  const int p_first = off + q0, p_last = off + q0 + nq - 1;
  const int lo = (max(0, p_first - sc.context + 1) / KT) * KT;
  float mrun[2] = {-INFINITY, -INFINITY}, lrun[2] = {0.f, 0.f}, o[2][4] = {{0.f, 0.f, 0.f, 0.f}, {0.f, 0.f, 0.f, 0.f}};
  for (int k0 = lo; k0 <= p_last; k0 += KT) {
    __syncthreads();
    for (int e = tid; e < KT * kHd / 4; e += 256) {
      const int j = e / (kHd / 4), d = (e % (kHd / 4)) * 4;
      const int pk = k0 + j;
      float4 kv = make_float4(0.f, 0.f, 0.f, 0.f), vv = kv;
      if (pk <= p_last) {
        const size_t a = static_cast<size_t>(pk % sc.C) * kHd + d;
        kv = *reinterpret_cast<const float4*>(kb + a);
        vv = *reinterpret_cast<const float4*>(vb + a);
      }
      *reinterpret_cast<float4*>(&Ks[j][d]) = kv;
      *reinterpret_cast<float4*>(&Vs[j][d]) = vv;
    }
    __syncthreads();
    float sc4[2][4];
    float cmax[2] = {-INFINITY, -INFINITY};
#pragma unroll
    for (int u = 0; u < 4; ++u) {
      const int j = kj + 16 * u, pk = k0 + j;
      float d0 = 0.f, d1 = 0.f;
#pragma unroll
      for (int dd = 0; dd < kHd; dd += 4) {
        const float4 k4 = *reinterpret_cast<const float4*>(&Ks[j][dd]);
        const float4 qa = *reinterpret_cast<const float4*>(&Qs[qi][dd]);
        const float4 qb = *reinterpret_cast<const float4*>(&Qs[qi + 16][dd]);
        d0 = fmaf(qa.x, k4.x, d0); d0 = fmaf(qa.y, k4.y, d0); d0 = fmaf(qa.z, k4.z, d0); d0 = fmaf(qa.w, k4.w, d0);
        d1 = fmaf(qb.x, k4.x, d1); d1 = fmaf(qb.y, k4.y, d1); d1 = fmaf(qb.z, k4.z, d1); d1 = fmaf(qb.w, k4.w, d1);
      }
#pragma unroll
      for (int w = 0; w < 2; ++w) {
        const int qq = qi + 16 * w, pq = off + q0 + qq;
        const bool ok = qq < nq && pk <= pq && pq - pk < sc.context;
        const float sv = ok ? (w == 0 ? d0 : d1) : -INFINITY;
        sc4[w][u] = sv;
        cmax[w] = fmaxf(cmax[w], sv);
      }
    }
#pragma unroll
    for (int w = 0; w < 2; ++w) {
#pragma unroll
      for (int o2 = 8; o2 > 0; o2 >>= 1) cmax[w] = fmaxf(cmax[w], __shfl_xor(cmax[w], o2, 16));
      const float nm = fmaxf(mrun[w], cmax[w]);
      const float corr = (mrun[w] == -INFINITY) ? 0.f : expf(mrun[w] - nm);
      float ps = 0.f;
#pragma unroll
      for (int u = 0; u < 4; ++u) {
        const float pv = (sc4[w][u] == -INFINITY) ? 0.f : expf(sc4[w][u] - nm);
        Ps[qi + 16 * w][kj + 16 * u] = pv;
        ps += pv;
      }
#pragma unroll
      for (int o2 = 8; o2 > 0; o2 >>= 1) ps += __shfl_xor(ps, o2, 16);
      lrun[w] = lrun[w] * corr + ps;
      mrun[w] = nm;
#pragma unroll
      for (int u = 0; u < 4; ++u) o[w][u] *= corr;
    }
    __syncthreads();
#pragma unroll 8
    for (int j = 0; j < KT; ++j) {
      const float4 v4 = *reinterpret_cast<const float4*>(&Vs[j][4 * kj]);
      const float pa = Ps[qi][j], pb = Ps[qi + 16][j];
      o[0][0] = fmaf(pa, v4.x, o[0][0]); o[0][1] = fmaf(pa, v4.y, o[0][1]);
      o[0][2] = fmaf(pa, v4.z, o[0][2]); o[0][3] = fmaf(pa, v4.w, o[0][3]);
      o[1][0] = fmaf(pb, v4.x, o[1][0]); o[1][1] = fmaf(pb, v4.y, o[1][1]);
      o[1][2] = fmaf(pb, v4.z, o[1][2]); o[1][3] = fmaf(pb, v4.w, o[1][3]);
    }
  }
#pragma unroll
  for (int w = 0; w < 2; ++w) {
    const int qq = qi + 16 * w;
    if (qq < nq) {
      float* orow = O + static_cast<size_t>(r * sc.T + q0 + qq) * kD + h * kHd + 4 * kj;
#pragma unroll
      for (int u = 0; u < 4; ++u) orow[u] = o[w][u] / lrun[w];
    }
  }
}

__global__ void k_advance(StageCall sc, int* off) {
  const int r = blockIdx.x * blockDim.x + threadIdx.x;
  if (r < sc.nr) off[sc.slot_of[r]] += sc.nvalid[r] * sc.tpf;
}
__global__ void k_reset(int nr, const int* slot_of, const int* reset, int* off_all, int nstages, int slots) {
  const int r = blockIdx.x * blockDim.x + threadIdx.x;
  if (r < nr && reset[r])
    for (int s = 0; s < nstages; ++s) off_all[s * slots + slot_of[r]] = 0;
}
__global__ void k_mono(const float* X, int K, float* out) {
  const int r = blockIdx.y;
  const int n = K * kSamplesPerFrame;
  const float* xr = X + static_cast<size_t>(r) * 2 * n;
  for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += gridDim.x * blockDim.x)
    out[static_cast<size_t>(r) * n + i] = (xr[2 * i] + xr[2 * i + 1]) / 2.f;
}

}  // namespace

// M threshold above which the 128 x 128 tile is used (env VNC_BIG_MIN_M overrides; huge = never). Read once.
static int big_min_m() {
  const char* e = std::getenv("VNC_BIG_MIN_M");
  return e ? std::atoi(e) : 512;
}
static const int g_big_min_m = big_min_m();

hipError_t sgemm(hipStream_t s, const float* A, int lda, int m, const float* W, int n, int k, float* C, int ldc,
                 int epi, const float* vec, const float* R, int ldr) {
  static const int skip = std::getenv("VNC_PROFILE_SKIP_GEMM") ? 1 : 0;  // S0 attribution only (output invalid)
  if (skip) return hipSuccess;
  if (k % BK || lda % 4 || k % 4) return hipErrorInvalidValue;
  if (m >= g_big_min_m) {  // same arithmetic per output (bit-identical), larger tiles for large M
    dim3 g((n + GN - 1) / GN, (m + GM - 1) / GM), bl(256);
    switch (epi) {
      case E_NONE: hipLaunchKernelGGL(k_sgemm_big<E_NONE>, g, bl, 0, s, A, lda, m, W, n, k, C, ldc, vec, R, ldr); break;
      case E_BIAS: hipLaunchKernelGGL(k_sgemm_big<E_BIAS>, g, bl, 0, s, A, lda, m, W, n, k, C, ldc, vec, R, ldr); break;
      case E_GELU: hipLaunchKernelGGL(k_sgemm_big<E_GELU>, g, bl, 0, s, A, lda, m, W, n, k, C, ldc, vec, R, ldr); break;
      default:
        hipLaunchKernelGGL(k_sgemm_big<E_RESID_SCALE>, g, bl, 0, s, A, lda, m, W, n, k, C, ldc, vec, R, ldr);
        break;
    }
    return hipGetLastError();
  }
  dim3 grid((n + BN - 1) / BN, (m + BM - 1) / BM), block(256);
  switch (epi) {
    case E_NONE: hipLaunchKernelGGL(k_sgemm<E_NONE>, grid, block, 0, s, A, lda, m, W, n, k, C, ldc, vec, R, ldr); break;
    case E_BIAS: hipLaunchKernelGGL(k_sgemm<E_BIAS>, grid, block, 0, s, A, lda, m, W, n, k, C, ldc, vec, R, ldr); break;
    case E_GELU: hipLaunchKernelGGL(k_sgemm<E_GELU>, grid, block, 0, s, A, lda, m, W, n, k, C, ldc, vec, R, ldr); break;
    default:
      hipLaunchKernelGGL(k_sgemm<E_RESID_SCALE>, grid, block, 0, s, A, lda, m, W, n, k, C, ldc, vec, R, ldr);
      break;
  }
  return hipGetLastError();
}
hipError_t layernorm(hipStream_t s, const float* x, int m, const float* w, const float* b, float* y, float eps) {
  hipLaunchKernelGGL(k_layernorm, dim3((m + 3) / 4), dim3(128), 0, s, x, m, w, b, y, eps);
  return hipGetLastError();
}
hipError_t rlfq_sum(hipStream_t s, const int* codes, int nr, int K, const float* table, float* emb) {
  hipLaunchKernelGGL(k_rlfq, dim3(nr * K), dim3(256), 0, s, codes, K, table, emb);
  return hipGetLastError();
}
hipError_t patch_decode(hipStream_t s, const float* X, int m, int D, int h, float* Y) {
  hipLaunchKernelGGL(k_patch, dim3(m), dim3(256), 0, s, X, D, h, Y);
  return hipGetLastError();
}
hipError_t qkv_rope_ring(hipStream_t s, const float* qkv, const StageCall& sc, float* kring, float* vring, float* Q) {
  hipLaunchKernelGGL(k_qkv_rope_ring, dim3(sc.nr * sc.T), dim3(128), 0, s, qkv, sc, kring, vring, Q);
  return hipGetLastError();
}
hipError_t ring_attn(hipStream_t s, const float* Q, const StageCall& sc, const float* kring, const float* vring,
                     float* O) {
  static const int skip = std::getenv("VNC_PROFILE_SKIP_ATTN") ? 1 : 0;  // S0 attribution only (output invalid)
  if (skip) return hipSuccess;
  static const int v1 = std::getenv("VNC_ATTN_V1") ? 1 : 0;  // the 16-query kernel (bit-identical reference)
  if (v1)
    hipLaunchKernelGGL(k_ring_attn, dim3(sc.nr, kHeads, (sc.T + QT - 1) / QT), dim3(256), 0, s, Q, sc, kring, vring, O);
  else
    hipLaunchKernelGGL(k_ring_attn2, dim3(sc.nr, kHeads, (sc.T + QT2 - 1) / QT2), dim3(256), 0, s, Q, sc, kring, vring,
                       O);
  return hipGetLastError();
}
hipError_t advance(hipStream_t s, const StageCall& sc, int* off) {
  hipLaunchKernelGGL(k_advance, dim3((sc.nr + 63) / 64), dim3(64), 0, s, sc, off);
  return hipGetLastError();
}
hipError_t reset_rows(hipStream_t s, int nr, const int* slot_of, const int* reset, int* off_all, int nstages,
                      int slots) {
  hipLaunchKernelGGL(k_reset, dim3((nr + 63) / 64), dim3(64), 0, s, nr, slot_of, reset, off_all, nstages, slots);
  return hipGetLastError();
}
hipError_t to_mono(hipStream_t s, const float* X, int nr, int K, float* out) {
  hipLaunchKernelGGL(k_mono, dim3(32, nr), dim3(256), 0, s, X, K, out);
  return hipGetLastError();
}

}  // namespace vnc

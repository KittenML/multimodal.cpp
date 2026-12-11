// vck conv family: kernels and launch templates shared by the per-tap-count translation units
// (vck_conv1d_k{1,2,3,5,7,11}.cu instantiate launch_tile<K> for one K each, so the build runs in parallel) and the
// dispatcher (vck_conv1d.cu). Internal header: not part of the vck C ABI.
#pragma once
#include "../common/vck_runtime.h"
#include "../include/vck/vck.h"
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <array>
#include <map>
#include <mutex>

namespace vck_detail {

constexpr int kCoutPadTo = 128;  // packed weights are padded to the largest BM, so no tile reads past them

inline int round_up(int a, int b) { return (a + b - 1) / b * b; }

struct ConvKP {
  const float* x; long long xbs;
  float* y; long long ybs;
  const float* wp; const float* bias; const float* res; long long rbs; float scale;
  int B, cin, cout, lin, lout, cout_pad;
  int nphase, tpp;          // phases in this launch, m-tiles per phase
  int phase0;               // ConvT: first phase of this launch (phases split by tap count)
  long long woff;           // ConvT: packed-weight offset of phase0
  int transposed, sd, pad;  // sd: dilation (conv) or stride (ConvT)
  int pre; float slope;
  const float* alpha; const float* inv; const float* asc; const float* ash;
  int xp;                   // CONTIG mode: window row pitch (floats)
  int phase_fast;           // v2 block order: 1 = phase-fastest (default), 0 = phase-major (A/B)
  long long ycs, yts;       // output (and residual) element strides
  // Split-K (updated, opt-in per layer via vck_conv1d_args.ksplit): blockIdx.z = b * ks + slice; slice s sums
  // ci in [s * kslice, min(cin, (s + 1) * kslice)) in the usual (ci asc, k asc) order from 0 and writes the raw
  // partial to ws[s][b][co][t]; conv_ksplit_reduce_k then forms ((P0 + P1) + ...) + bias, + res, * scale.
  // The slices depend only on cin and ks, never on B, the tile or the tap mode: still batch-invariant.
  int ks, kslice;
  float* ws;
};

__device__ __forceinline__ float pre_act(const ConvKP& p, float v, int b, int ci) {
  if (p.pre == VCK_PRE_AFFINE_SNAKE || p.pre == VCK_PRE_AFFINE_LEAKY) {
    const size_t o = (size_t)b * p.cin + ci;
    v = fmaf(v, p.asc[o], p.ash[o]);
  }
  if (p.pre == VCK_PRE_LEAKY || p.pre == VCK_PRE_AFFINE_LEAKY) return v > 0.f ? v : v * p.slope;
  if (p.pre == VCK_PRE_SNAKE || p.pre == VCK_PRE_AFFINE_SNAKE) {
    const float s = sinf(v * p.alpha[ci]);
    return v + p.inv[ci] * (s * s);
  }
  return v;
}

// ---- v1: single-buffered (kept runnable for A/B) -----------------------------------------------
template <int K, int BM, int BN, int CB>
struct Cfg {
  static constexpr int TX = BN / 8, TY = BM / 8, NT = TX * TY;
  static constexpr int XR = (8 + K - 1 + 3) / 4 * 4;
  static constexpr int XW = BN + K - 1;
  static constexpr int XP = BN - 8 + XR;
  static constexpr int MINB = NT >= 256 ? 2 : NT >= 192 ? 2 : 4;
};

template <int K, int BM, int BN, int CB>
__global__ void __launch_bounds__((Cfg<K, BM, BN, CB>::NT), (Cfg<K, BM, BN, CB>::MINB)) conv_phase_k(const ConvKP p) {
  using C = Cfg<K, BM, BN, CB>;
  __shared__ __align__(16) float Ws[CB * K * BM];
  __shared__ __align__(16) float Xs[CB * C::XP];
  const int phase = blockIdx.x / p.tpp;
  const int m0 = (blockIdx.x - phase * p.tpp) * BN;
  const int co0 = blockIdx.y * BM;
  const int b = blockIdx.z;
  int o0, os, i0, im, M;
  const float* w = p.wp;
  if (!p.transposed) {
    const int d = p.sd;
    o0 = phase; os = d; i0 = phase - p.pad; im = d;
    M = phase < p.lout ? (p.lout - phase + d - 1) / d : 0;
  } else {
    const int s = p.sd;
    const int n0 = p.pad - phase > 0 ? (p.pad - phase + s - 1) / s : 0;
    o0 = n0 * s + phase - p.pad; os = s; i0 = n0 - (K - 1); im = 1;
    M = o0 < p.lout ? (p.lout - o0 + s - 1) / s : 0;
    w += (size_t)phase * p.cin * K * p.cout_pad;
  }
  if (m0 >= M) return;
  const int tid = threadIdx.x;
  const int tx = tid % C::TX, ty = tid / C::TX;
  const float* xb = p.x + (size_t)b * p.xbs;
  const int ibase = i0 + im * m0;
  float acc[8][8];
#pragma unroll
  for (int i = 0; i < 8; ++i)
#pragma unroll
    for (int j = 0; j < 8; ++j) acc[i][j] = 0.f;
  for (int c0 = 0; c0 < p.cin; c0 += CB) {
    for (int e = tid; e < CB * C::XW; e += C::NT) {
      const int cc = e / C::XW, j = e - cc * C::XW;
      const int ci = c0 + cc;
      const int src = ibase + im * j;
      float v = 0.f;
      if (ci < p.cin && src >= 0 && src < p.lin) v = pre_act(p, __ldg(xb + (size_t)ci * p.lin + src), b, ci);
      Xs[cc * C::XP + j] = v;
    }
    for (int e = tid; e < CB * K * BM / 4; e += C::NT) {
      const int f = e * 4;
      const int ck = f / BM, col = f - ck * BM;
      const int ci = c0 + ck / K;
      float4 v = make_float4(0.f, 0.f, 0.f, 0.f);
      if (ci < p.cin) v = __ldg(reinterpret_cast<const float4*>(w + ((size_t)c0 * K + ck) * p.cout_pad + co0 + col));
      *reinterpret_cast<float4*>(&Ws[f]) = v;
    }
    __syncthreads();
    const int ccn = min(CB, p.cin - c0);
#pragma unroll 1
    for (int cc = 0; cc < ccn; ++cc) {
      float xr[C::XR];
      const float4* xp = reinterpret_cast<const float4*>(&Xs[cc * C::XP + tx * 8]);
#pragma unroll
      for (int q = 0; q < C::XR / 4; ++q) {
        const float4 v = xp[q];
        xr[4 * q] = v.x; xr[4 * q + 1] = v.y; xr[4 * q + 2] = v.z; xr[4 * q + 3] = v.w;
      }
      const float* wr = &Ws[cc * K * BM];
#pragma unroll
      for (int k = 0; k < K; ++k) {
        const float4 wa = *reinterpret_cast<const float4*>(&wr[k * BM + ty * 4]);
        const float4 wb = *reinterpret_cast<const float4*>(&wr[k * BM + BM / 2 + ty * 4]);
        const float wv[8] = {wa.x, wa.y, wa.z, wa.w, wb.x, wb.y, wb.z, wb.w};
#pragma unroll
        for (int i = 0; i < 8; ++i)
#pragma unroll
          for (int j = 0; j < 8; ++j) acc[i][j] = fmaf(wv[i], xr[j + k], acc[i][j]);
      }
    }
    __syncthreads();
  }
  float* yb = p.y + (size_t)b * p.ybs;
  const float* rb = p.res ? p.res + (size_t)b * p.rbs : nullptr;
#pragma unroll
  for (int i = 0; i < 8; ++i) {
    const int co = co0 + (i < 4 ? ty * 4 + i : BM / 2 + ty * 4 + (i - 4));
    if (co >= p.cout) continue;
    const float bv = p.bias ? __ldg(p.bias + co) : 0.f;
#pragma unroll
    for (int j = 0; j < 8; ++j) {
      const int m = m0 + tx * 8 + j;
      if (m >= M) continue;
      const int t = o0 + os * m;
      float v = acc[i][j] + bv;
      if (rb) v = v + rb[(size_t)co * p.ycs + (size_t)t * p.yts];
      if (p.scale != 1.f) v = v * p.scale;
      yb[(size_t)co * p.ycs + (size_t)t * p.yts] = v;
    }
  }
}

// ---- v2: pipelined, PHASE or CONTIG taps ----------------------------------------------------------
__device__ __forceinline__ void cp_async16(float* smem, const float* gmem, bool pred) {
#if !defined(VCK_HIP) && defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
  const unsigned s = (unsigned)__cvta_generic_to_shared(smem);
  const int sz = pred ? 16 : 0;
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n" ::"r"(s), "l"(gmem), "r"(sz));
#else
  *reinterpret_cast<float4*>(smem) = pred ? *reinterpret_cast<const float4*>(gmem) : make_float4(0.f, 0.f, 0.f, 0.f);
#endif
}
__device__ __forceinline__ void cp_async4(float* smem, const float* gmem, bool pred) {
#if !defined(VCK_HIP) && defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
  const unsigned s = (unsigned)__cvta_generic_to_shared(smem);
  const int sz = pred ? 4 : 0;
  asm volatile("cp.async.ca.shared.global [%0], [%1], 4, %2;\n" ::"r"(s), "l"(gmem), "r"(sz));
#else
  *smem = pred ? *gmem : 0.f;
#endif
}
__device__ __forceinline__ void cp_async_commit() {
#if !defined(VCK_HIP) && defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
  asm volatile("cp.async.commit_group;\n" ::);
#endif
}
__device__ __forceinline__ void cp_async_wait_all() {
#if !defined(VCK_HIP) && defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
  asm volatile("cp.async.wait_all;\n" ::: "memory");
#endif
}

template <int K> struct CB2 { static constexpr int v = K == 1 ? 16 : K == 2 ? 12 : K == 3 ? 8 : K <= 5 ? 5 : K <= 7 ? 4 : 2; };

// MODE 0 shared-memory swizzle (updated). Thread tx reads its window as float4 index g = 2*tx + q of the row, so
// the 8 lanes of a quarter-warp hit float4 indices 0,2,..,14 = only 4 of the 8 bank groups: a 2-way bank conflict
// on every x load (8 shared-memory wavefronts per LDS.128 instead of 4). Small-K convs (K = 1, 2, 3, i.e. the
// LSTM projection, every ConvT phase and the K=3 resblock convs) do only 64*K FFMA per (2 + K) loads, so there the
// conflict made the inner loop shared-memory-bound. Storing float4 g at g ^ ((g >> 3) & 1) puts the odd half of
// each 16-float4 group on the other bank groups: conflict-free. Pure layout change: output bytes are unchanged.
// The swizzle only moves float4 g to g ^ 1 inside its aligned 8-float4 group, so a row of XW floats stays inside
// XP = BN - 8 + XR floats (BN is a multiple of 64, so the K-1 tail floats past BN are never moved).
// REFUTED (4 Williams rounds per device, 150 cases each): RTX 3060 geomean 0.987 (K=3 1.000, K=7 0.979,
// K=11 0.968: the extra index arithmetic costs more than the conflict), RX 7900 XTX geomean 0.987. So the default
// is the plain layout; VCK_SWIZZLE=1 at compile time keeps the variant for A/B builds.
#ifndef VCK_SWIZZLE
#define VCK_SWIZZLE 0
#endif
__device__ __forceinline__ int swz4(int g) { return VCK_SWIZZLE ? g ^ ((g >> 3) & 1) : g; }
__device__ __forceinline__ int swz(int j) { return (swz4(j >> 2) << 2) | (j & 3); }

// MODE 0: phase geometry, consecutive m per thread (sliding window)
// MODE 1: contiguous geometry (taps at k*d), interleaved m per thread (coalesced stores)
// MODE 2: phase geometry, interleaved m per thread (ConvT / dilated: fewer store lines per warp)
// TN = output columns per thread (8, or 16 for the wide MODE 0 tiles 10-12, updated): with 16 columns a thread's
// 8 weights per tap feed 128 FFMA instead of 64, halving shared-memory loads per FFMA (the K=7/11 inner loop was
// ~70% LDS-bandwidth-bound at 16 warps/SM by wavefront count); costs registers (1-2 blocks per SM).
template <int K, int BM, int BN, int MODE, int TN = 8>
struct Cfg2 {
  static_assert(TN == 8 || (TN == 16 && MODE == 0), "16-column threads exist for the PHASE mode only");
  static constexpr int CB = CB2<K>::v;
  static constexpr int TX = BN / TN, TY = BM / 8, NT = TX * TY;
  static constexpr int XR = (TN + K - 1 + 3) / 4 * 4;
  static constexpr int XW = BN + K - 1;      // PHASE window
  static constexpr int XP = BN - TN + XR;    // PHASE row pitch
  static constexpr int WS = CB * K * BM;
  static constexpr int MINB = TN == 16 ? (NT >= 256 ? 1 : 2)                        // <= 255 registers
                                        : NT >= 192 ? 2 : NT >= 128 ? 4 : NT >= 64 ? 8 : 16;  // <= 128 registers
  static size_t smem(int xp_ct) { return sizeof(float) * 2 * (WS + CB * (MODE == 1 ? xp_ct : XP)); }
};

// SPLIT: split-K slices (blockIdx.z = b * ks + slice). A template parameter, so the unsplit kernels carry none of
// its index arithmetic (compiled in, it cost ~3% on the K=3 shapes of the RTX 3060, A/B); split variants
// exist for tiles 1-3 only (launch_k).
template <int K, int BM, int BN, int MODE, int TN = 8, bool SPLIT = false>
__global__ void __launch_bounds__((Cfg2<K, BM, BN, MODE, TN>::NT), (Cfg2<K, BM, BN, MODE, TN>::MINB)) conv_v2_k(const ConvKP p) {
  using C = Cfg2<K, BM, BN, MODE, TN>;
  constexpr bool CT = MODE == 1;          // contiguous geometry
  constexpr bool IL = MODE == 1 || MODE == 2;  // interleaved m mapping
  constexpr bool SW = MODE == 0;               // swizzled x rows (see swz4)
  constexpr int CB = C::CB;
  extern __shared__ __align__(16) float smem[];
  const int XP = CT ? p.xp : C::XP;
  const int XS = CB * XP;
  float* const W0 = smem;
  float* const X0 = smem + 2 * C::WS;

  // Phase is the fastest-varying block index, so the s (or d) phases of one output range are resident
  // together: their interleaved writes merge in L2 and their input windows are L2 hits.
  const int lph = p.phase_fast ? blockIdx.x % p.nphase : blockIdx.x / p.tpp;
  const int m0 = (p.phase_fast ? blockIdx.x / p.nphase : blockIdx.x - lph * p.tpp) * BN;
  const int phase = p.phase0 + lph;
  const int co0 = blockIdx.y * BM;
  const int b = SPLIT ? (int)blockIdx.z / p.ks : (int)blockIdx.z;
  const int ksl = SPLIT ? (int)blockIdx.z - b * p.ks : 0;
  const int cbeg = SPLIT ? ksl * p.kslice : 0;
  const int cend = SPLIT ? min(p.cin, cbeg + p.kslice) : p.cin;
  // Geometry. CONTIG: one phase, output t = m, input window starts at m0 - pad, taps at k*d.
  int o0, os, i0, im, M, XW, tapstep;
  const float* w = p.wp;
  if (CT) {
    o0 = 0; os = 1; i0 = -p.pad; im = 1; M = p.lout; tapstep = p.sd;
    XW = BN + (K - 1) * p.sd;
  } else if (!p.transposed) {
    const int d = p.sd;
    o0 = phase; os = d; i0 = phase - p.pad; im = d; tapstep = 1;
    M = phase < p.lout ? (p.lout - phase + d - 1) / d : 0;
    XW = C::XW;
  } else {
    const int s = p.sd;
    const int n0 = p.pad - phase > 0 ? (p.pad - phase + s - 1) / s : 0;
    o0 = n0 * s + phase - p.pad; os = s; i0 = n0 - (K - 1); im = 1; tapstep = 1;
    M = o0 < p.lout ? (p.lout - o0 + s - 1) / s : 0;
    w += p.woff + (size_t)lph * p.cin * K * p.cout_pad;
    XW = C::XW;
  }
  if (m0 >= M) return;

  const int tid = threadIdx.x;
  const int tx = tid % C::TX, ty = tid / C::TX;
  const float* xb = p.x + (size_t)b * p.xbs;
  const int ibase = i0 + im * m0;
  const int nchunks = (cend - cbeg + CB - 1) / CB;
  float acc[8][TN];
#pragma unroll
  for (int i = 0; i < 8; ++i)
#pragma unroll
    for (int j = 0; j < TN; ++j) acc[i][j] = 0.f;

  auto stage = [&](int c0, int sl) {
    float* Ws = W0 + sl * C::WS;
    float* Xs = X0 + sl * XS;
    for (int e = tid; e < C::WS / 4; e += C::NT) {
      const int f = e * 4;
      const int ck = f / BM, col = f - ck * BM;
      // Tiles whose BM does not divide the 128-padded row (96, 48, 24) can run past it: zero-fill there.
      const bool ok = c0 + ck / K < cend && co0 + col < p.cout_pad;
      cp_async16(&Ws[f], ok ? w + ((size_t)c0 * K + ck) * p.cout_pad + co0 + col : w, ok);
    }
#pragma unroll 1
    for (int cc = 0; cc < CB; ++cc) {
      const int ci = c0 + cc;
      const float* xr = xb + (size_t)ci * p.lin;
      for (int j = tid; j < XW; j += C::NT) {
        const int src = ibase + im * j;
        const bool ok = ci < cend && src >= 0 && src < p.lin;
        const float* g = ok ? xr + src : xb;
        cp_async4(&Xs[cc * XP + (SW ? swz(j) : j)], g, ok);
      }
    }
    cp_async_commit();
  };
  auto prologue = [&](int c0, int sl) {
    float* Xs = X0 + sl * XS;
#pragma unroll 1
    for (int cc = 0; cc < CB; ++cc) {
      const int ci = c0 + cc;
      if (ci >= cend) break;
      for (int j = tid; j < XW; j += C::NT) {
        const int src = ibase + im * j;
        const int jj = SW ? swz(j) : j;
        if (src >= 0 && src < p.lin) Xs[cc * XP + jj] = pre_act(p, Xs[cc * XP + jj], b, ci);
      }
    }
  };
  const bool has_pre = p.pre != VCK_PRE_NONE;

  stage(cbeg, 0);
  cp_async_wait_all();
  __syncthreads();
  if (has_pre) {
    prologue(cbeg, 0);
    __syncthreads();
  }
  for (int it = 0; it < nchunks; ++it) {
    const int c0 = cbeg + it * CB;
    const bool nxt = it + 1 < nchunks;
    const float* Wc = W0 + (it & 1) * C::WS;
    const float* Xc = X0 + (it & 1) * XS;
    if (nxt) stage(c0 + CB, (it + 1) & 1);
    const int ccn = min(CB, cend - c0);
#pragma unroll 1
    for (int cc = 0; cc < ccn; ++cc) {
      const float* wr = &Wc[cc * K * BM];
      if (!IL) {
        float xr[C::XR];
        const float4* xp = reinterpret_cast<const float4*>(&Xc[cc * XP]);
#pragma unroll
        for (int q = 0; q < C::XR / 4; ++q) {
          const float4 v = xp[swz4(tx * (TN / 4) + q)];
          xr[4 * q] = v.x; xr[4 * q + 1] = v.y; xr[4 * q + 2] = v.z; xr[4 * q + 3] = v.w;
        }
#pragma unroll
        for (int k = 0; k < K; ++k) {
          const float4 wa = *reinterpret_cast<const float4*>(&wr[k * BM + ty * 4]);
          const float4 wb = *reinterpret_cast<const float4*>(&wr[k * BM + BM / 2 + ty * 4]);
          const float wv[8] = {wa.x, wa.y, wa.z, wa.w, wb.x, wb.y, wb.z, wb.w};
#pragma unroll
          for (int i = 0; i < 8; ++i)
#pragma unroll
            for (int j = 0; j < TN; ++j) acc[i][j] = fmaf(wv[i], xr[j + k], acc[i][j]);
        }
      } else {
        const float* xrow = &Xc[cc * XP + tx];
#pragma unroll
        for (int k = 0; k < K; ++k) {
          float xr[8];
#pragma unroll
          for (int j = 0; j < 8; ++j) xr[j] = xrow[k * tapstep + C::TX * j];
          const float4 wa = *reinterpret_cast<const float4*>(&wr[k * BM + ty * 4]);
          const float4 wb = *reinterpret_cast<const float4*>(&wr[k * BM + BM / 2 + ty * 4]);
          const float wv[8] = {wa.x, wa.y, wa.z, wa.w, wb.x, wb.y, wb.z, wb.w};
#pragma unroll
          for (int i = 0; i < 8; ++i)
#pragma unroll
            for (int j = 0; j < 8; ++j) acc[i][j] = fmaf(wv[i], xr[j], acc[i][j]);
        }
      }
    }
    if (nxt) {
      cp_async_wait_all();
      __syncthreads();
      if (has_pre) {
        prologue(c0 + CB, (it + 1) & 1);
        __syncthreads();
      }
    }
  }

  if constexpr (SPLIT) {  // raw partial of this ci slice; the reduce kernel applies bias / residual / scale
    float* wb = p.ws + ((size_t)ksl * p.B + b) * p.cout * p.lout;
#pragma unroll
    for (int i = 0; i < 8; ++i) {
      const int co = co0 + (i < 4 ? ty * 4 + i : BM / 2 + ty * 4 + (i - 4));
      if (co >= p.cout) continue;
#pragma unroll
      for (int j = 0; j < TN; ++j) {
        const int m = IL ? m0 + tx + C::TX * j : m0 + tx * TN + j;
        if (m < M) wb[(size_t)co * p.lout + o0 + os * m] = acc[i][j];
      }
    }
    return;
  }
  float* yb = p.y + (size_t)b * p.ybs;
  const float* rb = p.res ? p.res + (size_t)b * p.rbs : nullptr;
#pragma unroll
  for (int i = 0; i < 8; ++i) {
    const int co = co0 + (i < 4 ? ty * 4 + i : BM / 2 + ty * 4 + (i - 4));
    if (co >= p.cout) continue;
    const float bv = p.bias ? __ldg(p.bias + co) : 0.f;
#pragma unroll
    for (int j = 0; j < TN; ++j) {
      const int m = IL ? m0 + tx + C::TX * j : m0 + tx * TN + j;
      if (m >= M) continue;
      const int t = o0 + os * m;
      float v = acc[i][j] + bv;
      if (rb) v = v + rb[(size_t)co * p.ycs + (size_t)t * p.yts];
      if (p.scale != 1.f) v = v * p.scale;
      yb[(size_t)co * p.ycs + (size_t)t * p.yts] = v;
    }
  }
}

struct TileDesc { int id, BM, BN, NT; float base_eff; int TN = 8; };
// Tiles 8 and 9 (updated) are for grids too small to fill the GPU (Sano pre/up0/res0 at B=1: 8-27 blocks of
// tile 1 on 28 SMs). Each thread still owns 8x8 outputs and the whole reduction (no split-K: the sum order and
// so the bytes stay those of every other tile), but 1-2 warps per block give 3-6x more blocks.
const TileDesc kTiles[] = {
    {1, 128, 128, 256, 1.00f}, {2, 64, 128, 128, 0.93f}, {3, 128, 64, 128, 0.93f}, {4, 32, 256, 128, 0.85f},
    {5, 96, 128, 192, 0.97f},  {6, 48, 256, 192, 0.95f}, {7, 24, 512, 192, 0.90f}, {8, 64, 64, 64, 0.80f},
    {9, 32, 64, 32, 0.65f},    {10, 128, 256, 256, 1.05f, 16}, {11, 64, 256, 128, 0.98f, 16},
    {12, 128, 128, 128, 0.98f, 16}};
constexpr int kNumTiles = 12;

// Largest dynamic shared memory one block may use on the current device: the opt-in limit on CUDA (99 KB on sm_86,
// 48 KB on sm_6x, 227 KB on sm_90), 64 KB on gfx11. A candidate above it returns -6 (untuned calls then fall back
// to the 128x128 tile, the tuner skips it).
inline size_t smem_cap() {
  static size_t cap = 0;
  if (!cap) {
    int dev = 0, v = 0;
    cudaGetDevice(&dev);
#if defined(VCK_HIP)
    v = 64 * 1024;
#else
    if (cudaDeviceGetAttribute(&v, cudaDevAttrMaxSharedMemoryPerBlockOptin, dev) != cudaSuccess || v <= 0) v = 48 * 1024;
#endif
    cap = (size_t)v;
  }
  return cap;
}

template <int K, int BM, int BN, int MODE, int TN = 8, bool SPLIT = false>
int launch_v2(const ConvKP& p, cudaStream_t s) {
  using C2 = Cfg2<K, BM, BN, MODE, TN>;
  const dim3 grid(p.nphase * p.tpp, (p.cout + BM - 1) / BM, p.B * (p.ks > 1 ? p.ks : 1));
  const size_t sm = C2::smem(p.xp);
  if (sm > smem_cap()) return -6;
  static size_t attr = 0;  // per instantiation; > 48 KB needs the opt-in
  if (sm > 48 * 1024 && sm > attr) {
    cudaFuncSetAttribute((const void*)conv_v2_k<K, BM, BN, MODE, TN, SPLIT>, cudaFuncAttributeMaxDynamicSharedMemorySize,
                         (int)sm);
    attr = sm;
  }
  conv_v2_k<K, BM, BN, MODE, TN, SPLIT><<<grid, C2::NT, sm, s>>>(p);
  return 0;
}

template <int K, int BM, int BN, bool V1 = false, int TN = 8>
int launch_k(ConvKP p, int mode, int kver, cudaStream_t s) {
  if (p.ks > 1) {  // split-K variants: tiles 1-3 (the V1 tiles minus the 32x256 one), v2 only
    if constexpr (V1 && TN == 8 && BM >= 64) {
      if (kver == 1) return -3;
      if (mode == 1) return launch_v2<K, BM, BN, 1, 8, true>(p, s);
      if (mode == 2) return launch_v2<K, BM, BN, 2, 8, true>(p, s);
      return launch_v2<K, BM, BN, 0, 8, true>(p, s);
    } else {
      return -3;
    }
  }
  if constexpr (TN != 8) {
    if (kver == 1 || mode != 0) return -3;  // wide threads: v2 PHASE mode only
    return launch_v2<K, BM, BN, 0, TN>(p, s);
  } else {
    if (kver == 1) {
      if constexpr (V1) {  // v1 exists for the original 4 tiles only
        if (mode || p.ks > 1) return -3;
        constexpr int CB = K == 1 ? 32 : K <= 3 ? 16 : K <= 7 ? 8 : 4;
        using C = Cfg<K, BM, BN, CB>;
        const dim3 grid(p.nphase * p.tpp, (p.cout + BM - 1) / BM, p.B * (p.ks > 1 ? p.ks : 1));
        conv_phase_k<K, BM, BN, CB><<<grid, C::NT, 0, s>>>(p);
        return 0;
      }
      return -3;
    }
    if (mode == 1) return launch_v2<K, BM, BN, 1>(p, s);
    if (mode == 2) return launch_v2<K, BM, BN, 2>(p, s);
    return launch_v2<K, BM, BN, 0>(p, s);
  }
}

template <int K>
int launch_tile(ConvKP& p, const TileDesc& t, int ct, int kver, cudaStream_t s) {
  switch (t.id) {
    case 1: return launch_k<K, 128, 128, true>(p, ct, kver, s);
    case 2: return launch_k<K, 64, 128, true>(p, ct, kver, s);
    case 3: return launch_k<K, 128, 64, true>(p, ct, kver, s);
    case 4: return launch_k<K, 32, 256, true>(p, ct, kver, s);
    case 5: return launch_k<K, 96, 128>(p, ct, kver, s);
    case 6: return launch_k<K, 48, 256>(p, ct, kver, s);
    case 7: return launch_k<K, 24, 512>(p, ct, kver, s);
    case 8: return launch_k<K, 64, 64>(p, ct, kver, s);
    case 9: return launch_k<K, 32, 64>(p, ct, kver, s);
    case 10: return launch_k<K, 128, 256, false, 16>(p, ct, kver, s);
    case 11: return launch_k<K, 64, 256, false, 16>(p, ct, kver, s);
    case 12: return launch_k<K, 128, 128, false, 16>(p, ct, kver, s);
    default: return -3;
  }
}

// One definition per tap count, in vck_conv1d_k<K>.cu.
int launch_tile_k1(ConvKP& p, const TileDesc& t, int ct, int kver, cudaStream_t s);
int launch_tile_k2(ConvKP& p, const TileDesc& t, int ct, int kver, cudaStream_t s);
int launch_tile_k3(ConvKP& p, const TileDesc& t, int ct, int kver, cudaStream_t s);
int launch_tile_k5(ConvKP& p, const TileDesc& t, int ct, int kver, cudaStream_t s);
int launch_tile_k7(ConvKP& p, const TileDesc& t, int ct, int kver, cudaStream_t s);
int launch_tile_k11(ConvKP& p, const TileDesc& t, int ct, int kver, cudaStream_t s);

}  // namespace vck_detail

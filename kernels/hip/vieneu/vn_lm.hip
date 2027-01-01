// VieNeu-TTS v3 Turbo LM kernels for RDNA3 and RDNA4. See vn_lm.h for the numerics contract.
#include "vn_lm.h"

#include <float.h>
#include <math.h>

namespace vn {
namespace {

// ---------------------------------------------------------------------------------------------------------------
// bf16 helpers (round to nearest even, NaN kept quiet): the same rounding torch applies when it stores bf16.
__device__ __forceinline__ float bf2f(bf16_t v) { return __uint_as_float(static_cast<uint32_t>(v) << 16); }
__device__ __forceinline__ bf16_t f2bf(float f) {
  uint32_t u = __float_as_uint(f);
  if ((u & 0x7fffffffu) > 0x7f800000u) return static_cast<bf16_t>((u >> 16) | 0x40u);
  u += 0x7fffu + ((u >> 16) & 1u);
  return static_cast<bf16_t>(u >> 16);
}
__device__ __forceinline__ float rbf(float f) { return bf2f(f2bf(f)); }  // round-trip through bf16

__device__ __forceinline__ float wave_sum(float v) {
#pragma unroll
  for (int o = 16; o > 0; o >>= 1) v += __shfl_xor(v, o, 32);
  return v;
}
__device__ __forceinline__ float wave_max(float v) {
#pragma unroll
  for (int o = 16; o > 0; o >>= 1) v = fmaxf(v, __shfl_xor(v, o, 32));
  return v;
}

// ---------------------------------------------------------------------------------------------------------------
// BF16 WMMA wave32. RDNA3 duplicates all 16 K values in both lane groups and interleaves the output rows.
// RDNA4 splits the K values and output rows into contiguous groups of eight.
#if defined(__HIP_DEVICE_COMPILE__) && (defined(__gfx1200__) || defined(__gfx1201__))
#define VN_WMMA_GFX12 1
#else
#define VN_WMMA_GFX12 0
#endif
constexpr int kPackedWords = VN_WMMA_GFX12 ? 4 : 8;
typedef short WmmaOperand __attribute__((ext_vector_type(2 * kPackedWords)));
typedef uint32_t PackedFragment __attribute__((ext_vector_type(kPackedWords)));
typedef float acc8_t __attribute__((ext_vector_type(8)));

#if defined(__HIP_DEVICE_COMPILE__) && (defined(__gfx1100__) || defined(__gfx1101__) || defined(__gfx1102__) || \
                                        defined(__gfx1103__) || defined(__gfx1150__) || defined(__gfx1151__))
#define VN_WMMA_GFX11 1
#else
#define VN_WMMA_GFX11 0
#endif

__device__ __forceinline__ acc8_t mma(const PackedFragment& a, const PackedFragment& b, const acc8_t& c) {
#if VN_WMMA_GFX12
  return __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32_gfx12(
      __builtin_bit_cast(WmmaOperand, a), __builtin_bit_cast(WmmaOperand, b), c);
#elif VN_WMMA_GFX11
  return __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(
      __builtin_bit_cast(WmmaOperand, a), __builtin_bit_cast(WmmaOperand, b), c);
#else
  (void)a;
  (void)b;
#if defined(__HIP_DEVICE_COMPILE__)
  __builtin_trap();
#endif
  return c;
#endif
}
__device__ __forceinline__ PackedFragment load_fragment(const bf16_t* p) {
  const uint4* q = reinterpret_cast<const uint4*>(p);
  const uint4 v0 = q[0];
#if VN_WMMA_GFX12
  return PackedFragment{v0.x, v0.y, v0.z, v0.w};
#else
  const uint4 v1 = q[1];
  return PackedFragment{v0.x, v0.y, v0.z, v0.w, v1.x, v1.y, v1.z, v1.w};
#endif
}

// Consecutive bf16 activations (packed 2 per word) -> their RMSNorm values, same roundings as k_rmsnorm:
// mode 0: bf16(w * bf16(x * inv)); mode 1: bf16(x * inv * w).
__device__ __forceinline__ PackedFragment norm_fragment(const PackedFragment& xin, const bf16_t* nw,
                                                        float inv, int mode) {
  const PackedFragment wv = load_fragment(nw);
  PackedFragment o;
#pragma unroll
  for (int j = 0; j < kPackedWords; ++j) {
    const float x0 = __uint_as_float(xin[j] << 16), x1 = __uint_as_float(xin[j] & 0xffff0000u);
    const float w0 = __uint_as_float(wv[j] << 16), w1 = __uint_as_float(wv[j] & 0xffff0000u);
    const bf16_t y0 = mode == 0 ? f2bf(w0 * rbf(x0 * inv)) : f2bf(x0 * inv * w0);
    const bf16_t y1 = mode == 0 ? f2bf(w1 * rbf(x1 * inv)) : f2bf(x1 * inv * w1);
    o[j] = static_cast<uint32_t>(y0) | (static_cast<uint32_t>(y1) << 16);
  }
  return o;
}

// One block = one 16 x 16 output tile (x2 for SWIGLU: the gate tile and the matching up tile); NWK waves split the
// k-blocks into NWK contiguous ranges; partials are added in LDS in wave order 0..NWK-1 (fixed arithmetic: a row's
// bits depend only on its own activations, never on m or on the tile it lands in -> batch invariant).
template <int NWK, int EPI>
__global__ void __launch_bounds__(NWK * 32) k_gemm(GemmArgs a) {
  constexpr int NT = (EPI == EPI_SWIGLU) ? 2 : 1;
  __shared__ float red[NWK][NT][256];
  const int lane = threadIdx.x & 31, wv = threadIdx.x >> 5;
  const int n0 = blockIdx.x * 16, m0 = blockIdx.y * 16;
  const int i = lane & 15;
  const int lane_group = lane >> 4;
  const int k_offset = VN_WMMA_GFX12 ? 8 * lane_group : 0;
  const int row = m0 + i;
  const bool rv = row < a.m;
  const bf16_t* xa = a.x + static_cast<size_t>(rv ? row : 0) * a.ldx;
  const bf16_t* wb = a.w + static_cast<size_t>(n0 + i) * a.k;
  const bf16_t* wb2 = a.w + static_cast<size_t>(a.n + n0 + i) * a.k;
  acc8_t c0, c1;
#pragma unroll
  for (int v = 0; v < 8; ++v) { c0[v] = 0.f; c1[v] = 0.f; }
  const int kb = a.k >> 4;
  const int b0 = wv * kb / NWK, b1 = (wv + 1) * kb / NWK;
  const PackedFragment zero{};
  // fused RMSNorm prologue: the 16 rows' inverse RMS, one wave per row exactly as k_rmsnorm computes it
  __shared__ float inv_s[16];
  float inv = 0.f;
  if (a.nw) {
    for (int rr = wv; rr < 16; rr += NWK) {
      const int row2 = m0 + rr;
      float ss = 0.f;
      if (row2 < a.m) {
        const bf16_t* xr = a.x + static_cast<size_t>(row2) * a.ldx;
        for (int c = lane; c < a.k; c += 32) {
          const float v = bf2f(xr[c]);
          ss += v * v;
        }
      }
      ss = wave_sum(ss);
      if (lane == 0) inv_s[rr] = rsqrtf(ss / static_cast<float>(a.k) + a.eps);
    }
    __syncthreads();
    inv = inv_s[i];
  }
  // 4 k-blocks per step: all loads issued before the MMAs (latency hiding); the MMA chain keeps the k order.
  int b = b0;
  for (; b + 4 <= b1; b += 4) {
    PackedFragment A[4], B[4], B2[4];
#pragma unroll
    for (int u = 0; u < 4; ++u) {
      const int k = (b + u) * 16 + k_offset;
      A[u] = rv ? load_fragment(xa + k) : zero;
      if (a.nw && rv) A[u] = norm_fragment(A[u], a.nw + k, inv, a.nmode);
      B[u] = load_fragment(wb + k);
      if constexpr (EPI == EPI_SWIGLU) B2[u] = load_fragment(wb2 + k);
    }
#pragma unroll
    for (int u = 0; u < 4; ++u) {
      c0 = mma(A[u], B[u], c0);
      if constexpr (EPI == EPI_SWIGLU) c1 = mma(A[u], B2[u], c1);
    }
  }
  for (; b < b1; ++b) {
    const int k = b * 16 + k_offset;
    PackedFragment A = rv ? load_fragment(xa + k) : zero;
    if (a.nw && rv) A = norm_fragment(A, a.nw + k, inv, a.nmode);
    const PackedFragment B = load_fragment(wb + k);
    c0 = mma(A, B, c0);
    if constexpr (EPI == EPI_SWIGLU) {
      const PackedFragment B2 = load_fragment(wb2 + k);
      c1 = mma(A, B2, c1);
    }
  }
#pragma unroll
  for (int v = 0; v < 8; ++v) {
    const int tile_row = VN_WMMA_GFX12 ? lane_group * 8 + v : 2 * v + lane_group;
    const int e = tile_row * 16 + i;
    red[wv][0][e] = c0[v];
    if constexpr (EPI == EPI_SWIGLU) red[wv][1][e] = c1[v];
  }
  __syncthreads();
  for (int e = threadIdx.x; e < 256; e += NWK * 32) {
    const int mm = m0 + (e >> 4), nn = n0 + (e & 15);
    if (mm >= a.m) continue;
    float s0 = red[0][0][e];
#pragma unroll
    for (int j = 1; j < NWK; ++j) s0 += red[j][0][e];
    if constexpr (EPI == EPI_BF16) {
      static_cast<bf16_t*>(a.y)[static_cast<size_t>(mm) * a.ldy + nn] = f2bf(s0);
    } else if constexpr (EPI == EPI_RESID) {
      const float r = bf2f(a.r[static_cast<size_t>(mm) * a.ldr + nn]);
      static_cast<bf16_t*>(a.y)[static_cast<size_t>(mm) * a.ldy + nn] = f2bf(r + rbf(s0));
    } else if constexpr (EPI == EPI_SWIGLU) {
      float s1 = red[0][1][e];
#pragma unroll
      for (int j = 1; j < NWK; ++j) s1 += red[j][1][e];
      const float g = rbf(s0), u = rbf(s1);
      const float sg = rbf(g / (1.f + expf(-g)));
      static_cast<bf16_t*>(a.y)[static_cast<size_t>(mm) * a.ldy + nn] = f2bf(sg * u);
    } else {  // EPI_F32R
      static_cast<float*>(a.y)[static_cast<size_t>(mm) * a.ldy + nn] = rbf(s0);
    }
  }
}

template <int NWK>
hipError_t launch_gemm(hipStream_t s, const GemmArgs& a, int epi) {
  dim3 grid(a.n / 16, (a.m + 15) / 16), block(NWK * 32);
  switch (epi) {
    case EPI_BF16: hipLaunchKernelGGL((k_gemm<NWK, EPI_BF16>), grid, block, 0, s, a); break;
    case EPI_RESID: hipLaunchKernelGGL((k_gemm<NWK, EPI_RESID>), grid, block, 0, s, a); break;
    case EPI_SWIGLU: hipLaunchKernelGGL((k_gemm<NWK, EPI_SWIGLU>), grid, block, 0, s, a); break;
    default: hipLaunchKernelGGL((k_gemm<NWK, EPI_F32R>), grid, block, 0, s, a); break;
  }
  return hipGetLastError();
}

// ---------------------------------------------------------------------------------------------------------------
// RMSNorm: one wave per row. mode 0: bf16(w * bf16(x * r)); mode 1: bf16(x * r * w).
__global__ void __launch_bounds__(128) k_rmsnorm(const bf16_t* x, int ldx, const bf16_t* w, bf16_t* y, int ldy, int m,
                                                 int n, float eps, int mode, const int* in_map, const int* out_map) {
  const int lane = threadIdx.x & 31;
  const int row = blockIdx.x * 4 + (threadIdx.x >> 5);
  if (row >= m) return;
  const bf16_t* xr = x + static_cast<size_t>(in_map ? in_map[row] : row) * ldx;
  float ss = 0.f;
  for (int c = lane; c < n; c += 32) {
    const float v = bf2f(xr[c]);
    ss += v * v;
  }
  ss = wave_sum(ss);
  const float inv = rsqrtf(ss / static_cast<float>(n) + eps);  // torch: rsqrt(mean(x^2) + eps)
  bf16_t* yr = y + static_cast<size_t>(out_map ? out_map[row] : row) * ldy;
  if (mode == 0) {
    for (int c = lane; c < n; c += 32) yr[c] = f2bf(bf2f(w[c]) * rbf(bf2f(xr[c]) * inv));
  } else {
    for (int c = lane; c < n; c += 32) yr[c] = f2bf(bf2f(xr[c]) * inv * bf2f(w[c]));
  }
}

// ---------------------------------------------------------------------------------------------------------------
// Backbone attention. Block = 4 waves for (token m, kv head g); GQA: query heads 3g .. 3g+2 share K/V head g.
// RoPE (HF rotate_half, cos/sin rounded to bf16, each product and the sum rounded to bf16 as torch does in bf16).
// 4 waves: q/k RMSNorm + RoPE of vectors {q0, q1, q2, k}; then keys 0..pos split over the waves in 32-key chunks
// with an online softmax (fp32), merged in LDS.
__device__ __forceinline__ void norm_rope64(const bf16_t* src, const bf16_t* nw, int pos, const float* cst,
                                            int lane, float eps, float& o_lo, float& o_hi) {
  const float a = bf2f(src[lane]), b = bf2f(src[lane + 32]);
  const float ss = wave_sum(a * a + b * b);
  const float inv = rsqrtf(ss / 64.f + eps);
  const float na = rbf(bf2f(nw[lane]) * rbf(a * inv));
  const float nb = rbf(bf2f(nw[lane + 32]) * rbf(b * inv));
  const float cs = cst[pos * 64 + lane], sn = cst[pos * 64 + 32 + lane];
  // out[l] = q[l] cos - q[l+32] sin ; out[l+32] = q[l+32] cos + q[l] sin  (rotate_half = [-x2, x1])
  o_lo = rbf(rbf(na * cs) + rbf(-nb * sn));
  o_hi = rbf(rbf(nb * cs) + rbf(na * sn));
}

template <int MODE>
__global__ void __launch_bounds__(128) k_attn_bb(bf16_t* qkv, const int* slot_of, const int* pos_of, int layer,
                                                 const bf16_t* qn, const bf16_t* kn, uint8_t* const* history,
                                                 int max_pos, bf16_t* out, const float* cst, float eps) {
  const int m = blockIdx.x, g = blockIdx.y;
  const int lane = threadIdx.x & 31, wv = threadIdx.x >> 5;
  const int slot = slot_of[m], pos = pos_of[m];
  bf16_t* row = qkv + static_cast<size_t>(m) * kQKV;
  const size_t head_base = (static_cast<size_t>(layer) * kNKV + g) * max_pos * kHD;
  bf16_t* kh = reinterpret_cast<bf16_t*>(history[slot]) + head_base;
  bf16_t* vh = kh + static_cast<size_t>(kL) * kNKV * max_pos * kHD;
  __shared__ float qs[3][kHD];
  __shared__ float wm[4][3], wl[4][3], wo[4][3][kHD];
  if constexpr (MODE != 2) {
    float lo, hi;
    if (wv < 3) {
      norm_rope64(row + (3 * g + wv) * kHD, qn, pos, cst, lane, eps, lo, hi);
      qs[wv][lane] = lo;
      qs[wv][lane + 32] = hi;
      if constexpr (MODE == 1) {
        row[(3 * g + wv) * kHD + lane] = f2bf(lo);
        row[(3 * g + wv) * kHD + lane + 32] = f2bf(hi);
      }
    } else {
      norm_rope64(row + kNQ * kHD + g * kHD, kn, pos, cst, lane, eps, lo, hi);
      bf16_t* kd = kh + static_cast<size_t>(pos) * kHD;
      bf16_t* vd = vh + static_cast<size_t>(pos) * kHD;
      kd[lane] = f2bf(lo);
      kd[lane + 32] = f2bf(hi);
      const bf16_t* vs = row + kNQ * kHD + kNKV * kHD + g * kHD;
      vd[lane] = vs[lane];
      vd[lane + 32] = vs[lane + 32];
    }
    if constexpr (MODE == 1) return;
    __syncthreads();
  } else {
    if (wv < 3) {
      qs[wv][lane] = bf2f(row[(3 * g + wv) * kHD + lane]);
      qs[wv][lane + 32] = bf2f(row[(3 * g + wv) * kHD + lane + 32]);
    }
    __syncthreads();
  }
  const float scale = 0.125f;  // 1 / sqrt(64)
  float mx[3] = {-INFINITY, -INFINITY, -INFINITY}, l[3] = {0.f, 0.f, 0.f};
  float o_lo[3] = {0.f, 0.f, 0.f}, o_hi[3] = {0.f, 0.f, 0.f};
  const int nkeys = pos + 1;
  for (int c0 = wv * 32; c0 < nkeys; c0 += 128) {
    const int t = c0 + lane;
    float sc[3] = {-INFINITY, -INFINITY, -INFINITY};
    if (t < nkeys) {
      const uint4* kr = reinterpret_cast<const uint4*>(kh + static_cast<size_t>(t) * kHD);
      float d[3] = {0.f, 0.f, 0.f};
#pragma unroll
      for (int q = 0; q < 8; ++q) {
        const uint4 u = kr[q];
        const uint32_t ws[4] = {u.x, u.y, u.z, u.w};
#pragma unroll
        for (int j = 0; j < 4; ++j) {
          const float k0 = __uint_as_float(ws[j] << 16), k1 = __uint_as_float(ws[j] & 0xffff0000u);
          const int dd = q * 8 + 2 * j;
#pragma unroll
          for (int h = 0; h < 3; ++h) d[h] += qs[h][dd] * k0 + qs[h][dd + 1] * k1;
        }
      }
#pragma unroll
      for (int h = 0; h < 3; ++h) sc[h] = d[h] * scale;
    }
#pragma unroll
    for (int h = 0; h < 3; ++h) {
      const float cm = wave_max(sc[h]);
      const float nm = fmaxf(mx[h], cm);
      const float corr = (mx[h] == -INFINITY) ? 0.f : expf(mx[h] - nm);
      const float p = (t < nkeys) ? expf(sc[h] - nm) : 0.f;
      l[h] = l[h] * corr + wave_sum(p);
      o_lo[h] *= corr;
      o_hi[h] *= corr;
      mx[h] = nm;
      sc[h] = p;
    }
    const int nk = min(32, nkeys - c0);
    for (int j = 0; j < nk; ++j) {
      const bf16_t* vr = vh + static_cast<size_t>(c0 + j) * kHD;
      const float v0 = bf2f(vr[lane]), v1 = bf2f(vr[lane + 32]);
#pragma unroll
      for (int h = 0; h < 3; ++h) {
        const float p = __shfl(sc[h], j, 32);
        o_lo[h] += p * v0;
        o_hi[h] += p * v1;
      }
    }
  }
  if (lane == 0) {
#pragma unroll
    for (int h = 0; h < 3; ++h) { wm[wv][h] = mx[h]; wl[wv][h] = l[h]; }
  }
#pragma unroll
  for (int h = 0; h < 3; ++h) { wo[wv][h][lane] = o_lo[h]; wo[wv][h][lane + 32] = o_hi[h]; }
  __syncthreads();
  if (wv < 3) {
    const int h = wv;
    float M = -INFINITY;
#pragma unroll
    for (int w = 0; w < 4; ++w) M = fmaxf(M, wm[w][h]);
    float L = 0.f, A = 0.f, B = 0.f;
#pragma unroll
    for (int w = 0; w < 4; ++w) {
      if (wm[w][h] == -INFINITY) continue;
      const float f = expf(wm[w][h] - M);
      L += wl[w][h] * f;
      A += wo[w][h][lane] * f;
      B += wo[w][h][lane + 32] * f;
    }
    bf16_t* o = out + static_cast<size_t>(m) * kH + (3 * g + h) * kHD;
    o[lane] = f2bf(A / L);
    o[lane + 32] = f2bf(B / L);
  }
}

// ---------------------------------------------------------------------------------------------------------------
// Local acoustic decoder attention: block = 1 wave per (row r, head h); hd 96 = 3 values per lane; <= 17 keys.
__global__ void __launch_bounds__(32) k_attn_local(const bf16_t* qkv, int step, const int* slot_of, const bf16_t* qn,
                                                   const bf16_t* kn, bf16_t* kc, bf16_t* vc, bf16_t* out, float eps,
                                                   int rmode) {
  const int r = blockIdx.x, h = blockIdx.y, lane = threadIdx.x;
  const int S = step == 0 ? 2 : 1;
  const int slot = slot_of[r];
  bf16_t* kh = kc + (static_cast<size_t>(slot) * kAH + h) * kLocalPos * kAHD;
  bf16_t* vh = vc + (static_cast<size_t>(slot) * kAH + h) * kLocalPos * kAHD;
  float q[2][3];
  for (int j = 0; j < S; ++j) {
    const int pos = step == 0 ? j : step + 1;
    const bf16_t* base = qkv + static_cast<size_t>(r * S + j) * kAQKV;
    float a[3], b[3], ssa = 0.f, ssb = 0.f;
#pragma unroll
    for (int u = 0; u < 3; ++u) {
      a[u] = bf2f(base[h * kAHD + lane + 32 * u]);
      b[u] = bf2f(base[kH + h * kAHD + lane + 32 * u]);
      ssa += a[u] * a[u];
      ssb += b[u] * b[u];
    }
    const float ia = rsqrtf(wave_sum(ssa) / 96.f + eps);
    const float ib = rsqrtf(wave_sum(ssb) / 96.f + eps);
#pragma unroll
    for (int u = 0; u < 3; ++u) {
      const int d = lane + 32 * u;
      q[j][u] = rmode == 0 ? rbf(bf2f(qn[d]) * rbf(a[u] * ia)) : rbf(a[u] * ia * bf2f(qn[d]));
      kh[pos * kAHD + d] = rmode == 0 ? f2bf(bf2f(kn[d]) * rbf(b[u] * ib)) : f2bf(b[u] * ib * bf2f(kn[d]));
      vh[pos * kAHD + d] = base[2 * kH + h * kAHD + d];
    }
  }
  __syncthreads();
  const float scale = 1.0f / sqrtf(96.f);
  for (int j = 0; j < S; ++j) {
    const int pos = step == 0 ? j : step + 1;
    // lane t < = pos computes score of key t (keys are few: <= 17)
    float sc = -INFINITY;
    for (int t = 0; t <= pos; ++t) {
      float d = 0.f;
#pragma unroll
      for (int u = 0; u < 3; ++u) d += q[j][u] * bf2f(kh[t * kAHD + lane + 32 * u]);
      d = wave_sum(d) * scale;
      if (lane == t) sc = d;
    }
    const float M = wave_max(sc);
    const float p = (lane <= pos) ? expf(sc - M) : 0.f;
    const float L = wave_sum(p);
    float o[3] = {0.f, 0.f, 0.f};
    for (int t = 0; t <= pos; ++t) {
      const float pt = __shfl(p, t, 32);
#pragma unroll
      for (int u = 0; u < 3; ++u) o[u] += pt * bf2f(vh[t * kAHD + lane + 32 * u]);
    }
    bf16_t* orow = out + static_cast<size_t>(r * S + j) * kH + h * kAHD;
#pragma unroll
    for (int u = 0; u < 3; ++u) orow[lane + 32 * u] = f2bf(o[u] / L);
  }
}


// ---------------------------------------------------------------------------------------------------------------
// Embeddings. One block (256 threads, 3 columns each) per output row.
__global__ void __launch_bounds__(256) k_embed_rows(const int* ids, const bf16_t* etext, const bf16_t* eaudio,
                                                    const bf16_t* anchors, const int* anchor_of, bf16_t* x) {
  const int m = blockIdx.x;
  const int* id = ids + static_cast<size_t>(m) * (kNVQ + 1);
  const int ai = anchor_of ? anchor_of[m] : -1;
  const bf16_t* an = (anchors && ai >= 0) ? anchors + static_cast<size_t>(ai) * kH : nullptr;
  for (int c = threadIdx.x; c < kH; c += 256) {
    float e = bf2f(etext[static_cast<size_t>(id[0]) * kH + c]);
    for (int ch = 0; ch < kNVQ; ++ch) {
      const int a = id[ch + 1];
      if (a == kPadId) continue;
      e = rbf(e + bf2f(eaudio[(static_cast<size_t>(ch) * kAV + a) * kH + c]));
    }
    if (an) e = rbf(e + bf2f(an[c]));
    x[static_cast<size_t>(m) * kH + c] = f2bf(e);
  }
}
__global__ void __launch_bounds__(256) k_embed_frame(const int* codes, const int* slot_of, const bf16_t* etext,
                                                     const bf16_t* eaudio, const bf16_t* anchors,
                                                     const int* slot_anchor, bf16_t* x) {
  const int r = blockIdx.x;
  const int* cd = codes + r * kNVQ;
  const int ai = slot_anchor[slot_of[r]];
  const bf16_t* an = (anchors && ai >= 0) ? anchors + static_cast<size_t>(ai) * kH : nullptr;
  for (int c = threadIdx.x; c < kH; c += 256) {
    float e = bf2f(etext[static_cast<size_t>(kSGS) * kH + c]);
    for (int ch = 0; ch < kNVQ; ++ch) e = rbf(e + bf2f(eaudio[(static_cast<size_t>(ch) * kAV + cd[ch]) * kH + c]));
    if (an) e = rbf(e + bf2f(an[c]));
    x[static_cast<size_t>(r) * kH + c] = f2bf(e);
  }
}
__global__ void __launch_bounds__(256) k_embed_local(int step, const int* slot_of, const bf16_t* h, const int* codes,
                                                     const bf16_t* etext, const bf16_t* eaudio, const bf16_t* pe,
                                                     bf16_t* x) {
  const int r = blockIdx.x;
  const bf16_t* hr = h + static_cast<size_t>(slot_of[r]) * kH;
  for (int c = threadIdx.x; c < kH; c += 256) {
    if (step == 0) {
      x[static_cast<size_t>(2 * r) * kH + c] = f2bf(bf2f(hr[c]) + bf2f(pe[c]));
      x[static_cast<size_t>(2 * r + 1) * kH + c] =
          f2bf(bf2f(etext[static_cast<size_t>(kSGS) * kH + c]) + bf2f(pe[kH + c]));
    } else {
      const int code = codes[r * kNVQ + step - 1];
      x[static_cast<size_t>(r) * kH + c] =
          f2bf(bf2f(eaudio[(static_cast<size_t>(step - 1) * kAV + code) * kH + c]) +
               bf2f(pe[static_cast<size_t>(step + 1) * kH + c]));
    }
  }
}

// ---------------------------------------------------------------------------------------------------------------
// vendor_stream sampler, one block of 256 threads per row (lane kernel from initial, now seeded per request).
__device__ __forceinline__ unsigned long long sm64(unsigned long long x) {
  x += 0x9E3779B97F4A7C15ULL;
  x = (x ^ (x >> 30)) * 0xBF58476D1CE4E5B9ULL;
  x = (x ^ (x >> 27)) * 0x94D049BB133111EBULL;
  return x ^ (x >> 31);
}
__global__ void __launch_bounds__(256) k_sample(const float* logits, const int* slot_of, SampState st, int ch,
                                                int* codes) {
  constexpr int V = kAV, NT = 256;
  const int r = blockIdx.x, tid = threadIdx.x;
  const int slot = slot_of[r];
  __shared__ float sv[V];
  __shared__ int si[V];
  __shared__ float rf[NT];
  __shared__ int ri[NT];
  const float* lg = logits + static_cast<size_t>(r) * V;
  if (st.dump)
    for (int j = tid; j < V; j += NT) st.dump[(static_cast<size_t>(r) * kNVQ + ch) * V + j] = lg[j];
  int* cn = st.counts + (static_cast<size_t>(slot) * kNVQ + ch) * V;
  const float p = st.penalty[slot], T = st.temperature[slot];
  const float tc = fmaxf(T, 1e-6f);
  float bm = -FLT_MAX;
  int bi = 0x7fffffff;
  for (int j = tid; j < V; j += NT) {
    float l = lg[j];
    if (cn[j] > 0) l = (l < 0.f) ? l * p : l / p;
    if (isnan(l)) l = 0.f;
    else if (isinf(l)) l = l > 0.f ? FLT_MAX : -FLT_MAX;
    if (l > bm || (l == bm && j < bi)) { bm = l; bi = j; }
    sv[j] = l / tc;
    si[j] = j;
  }
  rf[tid] = bm;
  ri[tid] = bi;
  __syncthreads();
  for (int s = NT / 2; s > 0; s >>= 1) {
    if (tid < s) {
      const float a = rf[tid], b = rf[tid + s];
      const int ia = ri[tid], ib = ri[tid + s];
      if (b > a || (b == a && ib < ia)) { rf[tid] = b; ri[tid] = ib; }
    }
    __syncthreads();
  }
  const int greedy = ri[0];
  __syncthreads();
  for (int k = 2; k <= V; k <<= 1) {
    for (int j = k >> 1; j > 0; j >>= 1) {
      for (int i = tid; i < V; i += NT) {
        const int x = i ^ j;
        if (x > i) {
          const float a = sv[i], b = sv[x];
          const int ia = si[i], ib = si[x];
          const bool a_first = (a > b) || (a == b && ia < ib);
          const bool swap = ((i & k) == 0) ? !a_first : a_first;
          if (swap) { sv[i] = b; sv[x] = a; si[i] = ib; si[x] = ia; }
        }
      }
      __syncthreads();
    }
  }
  const float m = sv[0];
  float z = 0.f;
  for (int j = tid; j < V; j += NT) z += expf(sv[j] - m);
  rf[tid] = z;
  __syncthreads();
  for (int s = NT / 2; s > 0; s >>= 1) {
    if (tid < s) rf[tid] += rf[tid + s];
    __syncthreads();
  }
  if (tid == 0) {
    const float Z = rf[0];
    const int K = st.top_k[slot];
    const float kth = K > 0 ? sv[min(K - 1, V - 1)] : -FLT_MAX;
    const float P = st.top_p[slot];
    float cum = 0.f, S = 0.f;
    int n = 0;
    for (int i = 0; i < V; ++i) {
      if (i > 0 && cum > P) break;
      if (K > 0 && sv[i] < kth) break;
      const float e = expf(sv[i] - m);
      cum += e / Z;
      S += e;
      ++n;
    }
    const int nf = st.nframe[slot];
    const unsigned long long h =
        sm64(st.seed[slot] ^ sm64((static_cast<unsigned long long>(nf) << 8) ^ static_cast<unsigned long long>(ch)));
    const float u = static_cast<float>((h >> 40) * (1.0 / 16777216.0));
    const float target = u * S;
    float acc = 0.f;
    int pick = n - 1;
    for (int i = 0; i < n; ++i) {
      acc += expf(sv[i] - m);
      if (acc > target) { pick = i; break; }
    }
    const int code = st.force ? st.force[slot * kNVQ + ch] : ((T <= 0.f) ? greedy : si[pick]);
    codes[r * kNVQ + ch] = code;
    // repetition window: this frame's code for codebook ch enters; the code from kRepWin frames ago leaves
    int* rg = st.ring + (static_cast<size_t>(slot) * kNVQ + ch) * kRepWin;
    const int idx = nf % kRepWin;
    if (nf >= kRepWin) cn[rg[idx]] -= 1;
    rg[idx] = code;
    cn[code] += 1;
  }
}

__global__ void __launch_bounds__(32) k_frame_end(const float* tlogits, const int* slot_of, int* nframe,
                                                  const int* cap, int* pos_slot, int* pos_of, int max_pos, int* status,
                                                  int scratch) {
  const int r = blockIdx.x, lane = threadIdx.x;
  const float* tl = tlogits + static_cast<size_t>(r) * kTVP;
  float bm = -INFINITY;
  int bi = 0x7fffffff;
  for (int j = lane; j < kTV; j += 32) {
    const float v = tl[j];
    if (v > bm || (v == bm && j < bi)) { bm = v; bi = j; }
  }
#pragma unroll
  for (int o = 16; o > 0; o >>= 1) {
    const float ob = __shfl_xor(bm, o, 32);
    const int oi = __shfl_xor(bi, o, 32);
    if (ob > bm || (ob == bm && oi < bi)) { bm = ob; bi = oi; }
  }
  if (lane == 0) {
    const int slot = slot_of[r];
    if (slot == scratch) {  // bucket padding: keep the scratch row short and cheap
      nframe[slot] = 0;
      pos_slot[slot] = 0;
      pos_of[r] = 0;
      status[r] = 1;
      return;
    }
    const int n = nframe[slot] + 1;
    nframe[slot] = n;
    status[r] = (bi == kSGE || n >= cap[slot]) ? 1 : 0;
    const int p = min(pos_slot[slot] + 1, max_pos - 1);
    pos_slot[slot] = p;
    pos_of[r] = p;
  }
}

__global__ void k_set_slots(int n, const SlotSet* sets, SlotArrays a) {
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= n) return;
  const SlotSet q = sets[i];
  a.nframe[q.slot] = q.nframe;
  a.cap[q.slot] = q.cap;
  a.pos[q.slot] = q.pos;
  a.anchor[q.slot] = q.anchor;
  a.top_k[q.slot] = q.top_k;
  a.temp[q.slot] = q.temp;
  a.top_p[q.slot] = q.top_p;
  a.pen[q.slot] = q.pen;
  a.seed[q.slot] = q.seed;
}

}  // namespace

hipError_t set_slots(hipStream_t s, int n, const SlotSet* sets, SlotArrays a) {
  if (n <= 0) return hipSuccess;
  hipLaunchKernelGGL(k_set_slots, dim3((n + 63) / 64), dim3(64), 0, s, n, sets, a);
  return hipGetLastError();
}

hipError_t gemm_bf16(hipStream_t s, const GemmArgs& a, int epi, int nwk) {
  if (a.n % 16 || a.k % 16 || a.m <= 0) return hipErrorInvalidValue;
  switch (nwk) {
    case 1: return launch_gemm<1>(s, a, epi);
    case 2: return launch_gemm<2>(s, a, epi);
    case 4: return launch_gemm<4>(s, a, epi);
    case 8: return launch_gemm<8>(s, a, epi);
    default: return hipErrorInvalidValue;
  }
}

hipError_t rmsnorm(hipStream_t s, const bf16_t* x, int ldx, const bf16_t* w, bf16_t* y, int ldy, int m, int n,
                   float eps, int mode, const int* in_map, const int* out_map) {
  hipLaunchKernelGGL(k_rmsnorm, dim3((m + 3) / 4), dim3(128), 0, s, x, ldx, w, y, ldy, m, n, eps, mode, in_map,
                     out_map);
  return hipGetLastError();
}

hipError_t attn_backbone(hipStream_t s, bf16_t* qkv, int m, const int* slot_of, const int* pos_of, int layer,
                         const bf16_t* qn, const bf16_t* kn, uint8_t* const* history, int max_pos, bf16_t* out,
                         const float* cs, int mode, float eps) {
  dim3 grid(m, kNKV), block(128);
  if (mode == 0)
    hipLaunchKernelGGL(k_attn_bb<0>, grid, block, 0, s, qkv, slot_of, pos_of, layer, qn, kn, history, max_pos, out,
                       cs, eps);
  else if (mode == 1)
    hipLaunchKernelGGL(k_attn_bb<1>, grid, block, 0, s, qkv, slot_of, pos_of, layer, qn, kn, history, max_pos, out,
                       cs, eps);
  else
    hipLaunchKernelGGL(k_attn_bb<2>, grid, block, 0, s, qkv, slot_of, pos_of, layer, qn, kn, history, max_pos, out,
                       cs, eps);
  return hipGetLastError();
}

hipError_t attn_local(hipStream_t s, const bf16_t* qkv, int nr, int step, const int* slot_of, const bf16_t* qn,
                      const bf16_t* kn, bf16_t* kc, bf16_t* vc, bf16_t* out, float eps, int rmode) {
  hipLaunchKernelGGL(k_attn_local, dim3(nr, kAH), dim3(32), 0, s, qkv, step, slot_of, qn, kn, kc, vc, out, eps, rmode);
  return hipGetLastError();
}
hipError_t embed_rows(hipStream_t s, const int* ids, int m, const bf16_t* etext, const bf16_t* eaudio,
                      const bf16_t* anchors, const int* anchor_of, bf16_t* x) {
  hipLaunchKernelGGL(k_embed_rows, dim3(m), dim3(256), 0, s, ids, etext, eaudio, anchors, anchor_of, x);
  return hipGetLastError();
}
hipError_t embed_frame(hipStream_t s, const int* codes, int nr, const int* slot_of, const bf16_t* etext,
                       const bf16_t* eaudio, const bf16_t* anchors, const int* slot_anchor, bf16_t* x) {
  hipLaunchKernelGGL(k_embed_frame, dim3(nr), dim3(256), 0, s, codes, slot_of, etext, eaudio, anchors, slot_anchor, x);
  return hipGetLastError();
}
hipError_t embed_local(hipStream_t s, int step, int nr, const int* slot_of, const bf16_t* h_slot, const int* codes,
                       const bf16_t* etext, const bf16_t* eaudio, const bf16_t* pe, bf16_t* x) {
  hipLaunchKernelGGL(k_embed_local, dim3(nr), dim3(256), 0, s, step, slot_of, h_slot, codes, etext, eaudio, pe, x);
  return hipGetLastError();
}
hipError_t sample(hipStream_t s, const float* logits, int nr, const int* slot_of, SampState st, int ch, int* codes) {
  hipLaunchKernelGGL(k_sample, dim3(nr), dim3(256), 0, s, logits, slot_of, st, ch, codes);
  return hipGetLastError();
}
hipError_t frame_end(hipStream_t s, const float* tlogits, int nr, const int* slot_of, int* nframe, const int* cap,
                     int* pos_slot, int* pos_of, int max_pos, int* status, int scratch) {
  hipLaunchKernelGGL(k_frame_end, dim3(nr), dim3(32), 0, s, tlogits, slot_of, nframe, cap, pos_slot, pos_of, max_pos,
                     status, scratch);
  return hipGetLastError();
}

}  // namespace vn

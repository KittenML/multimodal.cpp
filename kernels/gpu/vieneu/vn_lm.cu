// kernels/gpu/vieneu/vn_lm.cu: bf16 LM kernels for VieNeu-TTS v3 Turbo (backbone + local decoder + sampler).
// Bottleneck these address: the vendor frame graph is
// launch/latency-bound (~1000 kernels of 2-5 us per 80 ms frame, 6.7 ms at one row against a 1.3 ms weight floor).
// Here a frame is ~200 kernels with fused epilogues, one sampler kernel per codebook and no host round trip.
#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <cfloat>
#include <algorithm>
#include <cstdint>

#include "vn_kernels.h"

namespace vn {
namespace {

__device__ __forceinline__ float b2f(bf16 x) { return __bfloat162float(x); }
__device__ __forceinline__ bf16 f2b(float x) { return __float2bfloat16_rn(x); }
__device__ __forceinline__ float rb(float x) { return __bfloat162float(__float2bfloat16_rn(x)); }  // round to bf16

__device__ __forceinline__ uint4 ldg_stream(const void* p) {  // weights: read once, do not pollute L1
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700
  uint4 r;
  asm volatile("ld.global.nc.L1::no_allocate.v4.u32 {%0,%1,%2,%3}, [%4];"
               : "=r"(r.x), "=r"(r.y), "=r"(r.z), "=r"(r.w)
               : "l"(p));
  return r;
#else
  return __ldg(reinterpret_cast<const uint4*>(p));
#endif
}
__device__ __forceinline__ uint4 ldg_act(const void* p) { return __ldg(reinterpret_cast<const uint4*>(p)); }

__device__ __forceinline__ void mma16816(float* c, uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint32_t b0,
                                         uint32_t b1) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ < 800
  __trap();  // the bf16 X tier needs Ampere or newer (mma.sync bf16); the engine refuses older devices at load
#else
  asm volatile(
      "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, "
      "{%0,%1,%2,%3};"
      : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
      : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
#endif
}

__device__ __forceinline__ float warp_sum(float v) {
#pragma unroll
  for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
  return v;
}
__device__ __forceinline__ float warp_max(float v) {
#pragma unroll
  for (int o = 16; o > 0; o >>= 1) v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, o));
  return v;
}

// ------------------------------------------------------------------------------------------------ GEMM
// Block = 4 warps, NT n8-tiles (NB = 8*NT output columns) x MT m16-tiles (16*MT rows). The 4 warps split K in
// interleaved 32-wide chunks (warp w takes chunks w, w+4, ...) and are summed in a fixed order at the end.
// k-permutation trick: in a 32-wide chunk, lane (g = lane/4, t = lane%4) loads 8 contiguous bf16 of row g of A and
// of W (one 16-byte load each), and feeds them to two m16n8k16 MMAs as the k-indices {2t,2t+1,2t+8,2t+9}. A and B
// use the same permutation, so the dot product is exact and no shared-memory staging or ldmatrix is needed.
// Fused RMSNorm prologue (NRM = 1: HF Qwen3RMSNorm rounding, 2: torch nn.RMSNorm single rounding): the block
// computes rs = rsqrt(mean(x^2) + eps) for its rows with exactly k_rmsnorm's reduction (one warp per row,
// lane-strided fmaf, xor butterfly), then normalises A on the fly after each 16-byte load, so the result is
// bit-identical to rmsnorm() followed by gemm() and one kernel launch is saved per norm.
__device__ __forceinline__ uint4 nrm8(uint4 x, uint4 w, float rs, int mode) {
  const bf16* xe = reinterpret_cast<const bf16*>(&x);
  const bf16* we = reinterpret_cast<const bf16*>(&w);
  uint4 o;
  bf16* oe = reinterpret_cast<bf16*>(&o);
#pragma unroll
  for (int j = 0; j < 8; ++j) {
    const float v = b2f(xe[j]);
    oe[j] = mode == 1 ? f2b(b2f(we[j]) * rb(v * rs)) : f2b(v * rs * b2f(we[j]));
  }
  return o;
}

template <int MT, int NT, int EPI, int NRM>
__global__ void __launch_bounds__(128) k_gemm(const bf16* __restrict__ X, int ldx, const bf16* __restrict__ W, int M,
                                              int N, int K, void* __restrict__ Yv, int ldy,
                                              const bf16* __restrict__ R, int ldr, const bf16* __restrict__ nw,
                                              float eps) {
  constexpr int NB = NT * 8;
  constexpr int MR = MT * 16;
  __shared__ float red[4][MR][NB + 1];
  __shared__ float rs_s[MR];
  const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
  const int g = lane >> 2, t = lane & 3;
  const int n0 = blockIdx.x * NB;
  const int m0 = blockIdx.y * MR;
  float acc[MT][NT][4];
#pragma unroll
  for (int i = 0; i < MT; ++i)
#pragma unroll
    for (int j = 0; j < NT; ++j)
#pragma unroll
      for (int e = 0; e < 4; ++e) acc[i][j][e] = 0.f;

  const bf16* wp[NT];
#pragma unroll
  for (int j = 0; j < NT; ++j) wp[j] = W + (size_t)(n0 + 8 * j + g) * K + 8 * t;
  const bf16* xp[MT][2];
  bool xv[MT][2];
#pragma unroll
  for (int i = 0; i < MT; ++i) {
    const int r0 = m0 + 16 * i + g, r1 = r0 + 8;
    xv[i][0] = r0 < M;
    xv[i][1] = r1 < M;
    xp[i][0] = X + (size_t)(xv[i][0] ? r0 : 0) * ldx + 8 * t;
    xp[i][1] = X + (size_t)(xv[i][1] ? r1 : 0) * ldx + 8 * t;
  }
  const int nch = K >> 5;
  const uint4 z4 = make_uint4(0, 0, 0, 0);
  float rsa[MT][2];
  if (NRM) {
    for (int r = warp; r < MR; r += 4) {
      const int m = m0 + r;
      float ss = 0.f;
      if (m < M) {
        const bf16* xr = X + (size_t)m * ldx;
        for (int d = lane; d < K; d += 32) {
          const float v = b2f(xr[d]);
          ss = fmaf(v, v, ss);
        }
      }
      ss = warp_sum(ss);
      if (lane == 0) rs_s[r] = rsqrtf(ss / (float)K + eps);
    }
    __syncthreads();
#pragma unroll
    for (int i = 0; i < MT; ++i) {
      rsa[i][0] = rs_s[16 * i + g];
      rsa[i][1] = rs_s[16 * i + g + 8];
    }
  }
  const bf16* nwp = nw + 8 * t;
  int c = warp;
  uint4 wv[NT], a0[MT], a1[MT];
  if (c < nch) {
#pragma unroll
    for (int j = 0; j < NT; ++j) wv[j] = ldg_stream(wp[j] + c * 32);
#pragma unroll
    for (int i = 0; i < MT; ++i) {
      a0[i] = xv[i][0] ? ldg_act(xp[i][0] + c * 32) : z4;
      a1[i] = xv[i][1] ? ldg_act(xp[i][1] + c * 32) : z4;
    }
    if (NRM) {
      const uint4 nv = ldg_act(nwp + c * 32);
#pragma unroll
      for (int i = 0; i < MT; ++i) {
        a0[i] = nrm8(a0[i], nv, rsa[i][0], NRM);
        a1[i] = nrm8(a1[i], nv, rsa[i][1], NRM);
      }
    }
  }
  for (; c < nch; c += 4) {
    uint4 nwv[NT], na0[MT], na1[MT];
    const int cn = c + 4;
    if (cn < nch) {  // prefetch the next chunk while this one is multiplied
#pragma unroll
      for (int j = 0; j < NT; ++j) nwv[j] = ldg_stream(wp[j] + cn * 32);
#pragma unroll
      for (int i = 0; i < MT; ++i) {
        na0[i] = xv[i][0] ? ldg_act(xp[i][0] + cn * 32) : z4;
        na1[i] = xv[i][1] ? ldg_act(xp[i][1] + cn * 32) : z4;
      }
      if (NRM) {
        const uint4 nv = ldg_act(nwp + cn * 32);
#pragma unroll
        for (int i = 0; i < MT; ++i) {
          na0[i] = nrm8(na0[i], nv, rsa[i][0], NRM);
          na1[i] = nrm8(na1[i], nv, rsa[i][1], NRM);
        }
      }
    }
#pragma unroll
    for (int i = 0; i < MT; ++i)
#pragma unroll
      for (int j = 0; j < NT; ++j) {
        mma16816(acc[i][j], a0[i].x, a1[i].x, a0[i].y, a1[i].y, wv[j].x, wv[j].y);
        mma16816(acc[i][j], a0[i].z, a1[i].z, a0[i].w, a1[i].w, wv[j].z, wv[j].w);
      }
    if (cn < nch) {
#pragma unroll
      for (int j = 0; j < NT; ++j) wv[j] = nwv[j];
#pragma unroll
      for (int i = 0; i < MT; ++i) {
        a0[i] = na0[i];
        a1[i] = na1[i];
      }
    }
  }
#pragma unroll
  for (int i = 0; i < MT; ++i)
#pragma unroll
    for (int j = 0; j < NT; ++j) {
      red[warp][16 * i + g][8 * j + 2 * t] = acc[i][j][0];
      red[warp][16 * i + g][8 * j + 2 * t + 1] = acc[i][j][1];
      red[warp][16 * i + g + 8][8 * j + 2 * t] = acc[i][j][2];
      red[warp][16 * i + g + 8][8 * j + 2 * t + 1] = acc[i][j][3];
    }
  __syncthreads();
  if (EPI == EPI_SWIGLU) {
    constexpr int HB = NB / 2;
    for (int e = threadIdx.x; e < MR * HB; e += 128) {
      const int r = e / HB, cc = e % HB, m = m0 + r;
      if (m >= M) continue;
      const float vg = ((red[0][r][cc] + red[1][r][cc]) + red[2][r][cc]) + red[3][r][cc];
      const float vu = ((red[0][r][cc + HB] + red[1][r][cc + HB]) + red[2][r][cc + HB]) + red[3][r][cc + HB];
      const float gq = rb(vg), uq = rb(vu);
      const float sg = rb(gq / (1.f + expf(-gq)));
      reinterpret_cast<bf16*>(Yv)[(size_t)m * ldy + n0 / 2 + cc] = f2b(sg * uq);
    }
  } else {
    for (int e = threadIdx.x; e < MR * NB; e += 128) {
      const int r = e / NB, cc = e % NB, m = m0 + r;
      if (m >= M) continue;
      const float v = ((red[0][r][cc] + red[1][r][cc]) + red[2][r][cc]) + red[3][r][cc];
      const size_t o = (size_t)m * ldy + n0 + cc;
      if (EPI == EPI_STORE) {
        reinterpret_cast<bf16*>(Yv)[o] = f2b(v);
      } else if (EPI == EPI_RESID) {
        reinterpret_cast<bf16*>(Yv)[o] = f2b(b2f(R[(size_t)m * ldr + n0 + cc]) + rb(v));
      } else {
        reinterpret_cast<float*>(Yv)[o] = rb(v);
      }
    }
  }
}

template <int MT, int NT, int NRM>
void launch_gemm_mtn(const bf16* X, int ldx, const bf16* W, int M, int N, int K, int epi, void* Y, int ldy,
                     const bf16* R, int ldr, const bf16* nw, float eps, cudaStream_t s) {
  dim3 grid(N / (NT * 8), (M + MT * 16 - 1) / (MT * 16));
  switch (epi) {
    case EPI_STORE:
      k_gemm<MT, NT, EPI_STORE, NRM><<<grid, 128, 0, s>>>(X, ldx, W, M, N, K, Y, ldy, R, ldr, nw, eps);
      break;
    case EPI_RESID:
      k_gemm<MT, NT, EPI_RESID, NRM><<<grid, 128, 0, s>>>(X, ldx, W, M, N, K, Y, ldy, R, ldr, nw, eps);
      break;
    case EPI_SWIGLU:
      k_gemm<MT, NT, EPI_SWIGLU, NRM><<<grid, 128, 0, s>>>(X, ldx, W, M, N, K, Y, ldy, R, ldr, nw, eps);
      break;
    default:
      k_gemm<MT, NT, EPI_F32, NRM><<<grid, 128, 0, s>>>(X, ldx, W, M, N, K, Y, ldy, R, ldr, nw, eps);
      break;
  }
}
template <int MT, int NT>
void launch_gemm_mt(const bf16* X, int ldx, const bf16* W, int M, int N, int K, int epi, void* Y, int ldy,
                    const bf16* R, int ldr, const bf16* nw, float eps, int nrm, cudaStream_t s) {
  if (nrm == 1)
    launch_gemm_mtn<MT, NT, 1>(X, ldx, W, M, N, K, epi, Y, ldy, R, ldr, nw, eps, s);
  else if (nrm == 2)
    launch_gemm_mtn<MT, NT, 2>(X, ldx, W, M, N, K, epi, Y, ldy, R, ldr, nw, eps, s);
  else
    launch_gemm_mtn<MT, NT, 0>(X, ldx, W, M, N, K, epi, Y, ldy, R, ldr, nw, eps, s);
}

// ------------------------------------------------------------------------------------------------ RMSNorm
template <bool HF>
__global__ void k_rmsnorm(const bf16* __restrict__ x, int ldx, const bf16* __restrict__ w, bf16* __restrict__ y,
                          int ldy, int M, int D, float eps) {
  const int row = blockIdx.x * 4 + (threadIdx.x >> 5), lane = threadIdx.x & 31;
  if (row >= M) return;
  const bf16* xr = x + (size_t)row * ldx;
  float ss = 0.f;
  for (int d = lane; d < D; d += 32) {
    const float v = b2f(xr[d]);
    ss = fmaf(v, v, ss);
  }
  ss = warp_sum(ss);
  const float rs = rsqrtf(ss / (float)D + eps);
  bf16* yr = y + (size_t)row * ldy;
  for (int d = lane; d < D; d += 32) {
    const float v = b2f(xr[d]);
    yr[d] = HF ? f2b(b2f(w[d]) * rb(v * rs)) : f2b(v * rs * b2f(w[d]));
  }
}

// ------------------------------------------------------------------------------------------------ attention
// Backbone GQA attention: 12 query heads, 4 KV heads, head_dim 64. One block (128 threads) per (row, kv head).
constexpr int kHD = 64, kNKV = 4, kG = 3, kQKV = 1280;

__device__ __forceinline__ void head_norm64(const bf16* src, const bf16* w, float eps, float* dst, int lane) {
  // HF Qwen3RMSNorm on one 64-wide head: dst = bf16(w * bf16(x * rsqrt(mean(x^2) + eps)))
  const float v0 = b2f(src[lane]), v1 = b2f(src[lane + 32]);
  const float ss = warp_sum(v0 * v0 + v1 * v1);
  const float rs = rsqrtf(ss / 64.f + eps);
  dst[lane] = rb(b2f(w[lane]) * rb(v0 * rs));
  dst[lane + 32] = rb(b2f(w[lane + 32]) * rb(v1 * rs));
}
__device__ __forceinline__ void rope_half64(float* v, int pos, float theta, int lane) {
  // HF apply_rotary_pos_emb in bf16: out = bf16(bf16(q*cos) + bf16(rotate_half(q)*sin)), cos/sin rounded to bf16
  const float inv = 1.f / powf(theta, (float)(2 * lane) / 64.f);
  const float f = (float)pos * inv;
  const float c = rb(cosf(f)), s = rb(sinf(f));
  const float a = v[lane], b = v[lane + 32];
  __syncwarp();
  v[lane] = rb(rb(a * c) + rb(-b * s));
  v[lane + 32] = rb(rb(b * c) + rb(a * s));
  __syncwarp();
}

__global__ void __launch_bounds__(128) k_bb_attn(BbAttnArgs a, int mode) {
  const int r = blockIdx.x, kh = blockIdx.y;
  const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
  const int slot = a.slot ? a.slot[r] : r;
  bf16* outr = a.out + (size_t)r * 768;
  if (a.active && !a.active[slot]) {
    if (mode != 1)
      for (int d = threadIdx.x; d < kG * kHD; d += 128) outr[kh * kG * kHD + d] = f2b(0.f);
    return;
  }
  const int pos = a.pos[r];
  const bf16* qkv = a.qkv + (size_t)r * kQKV;
  __shared__ float q[kG][kHD];
  __shared__ float kn[kHD];
  __shared__ float sc[kG][1024];
  __shared__ float red[4][kG];
  __shared__ float part[4][kG][kHD];
  const size_t cbase = (size_t)kh * a.maxlen;
  bf16* const kcache = a.kcache + (size_t)slot * a.slot_stride;
  bf16* const vcache = a.vcache + (size_t)slot * a.slot_stride;
  if (mode != 2) {
    if (warp == 0) {
      head_norm64(qkv + 768 + kh * kHD, a.kn, a.eps, kn, lane);
      __syncwarp();
      rope_half64(kn, pos, a.theta, lane);
      bf16* kd = kcache + (cbase + pos) * kHD;
      kd[lane] = f2b(kn[lane]);
      kd[lane + 32] = f2b(kn[lane + 32]);
    } else if (warp == 1) {
      const bf16* vs = qkv + 1024 + kh * kHD;
      bf16* vd = vcache + (cbase + pos) * kHD;
      vd[lane] = vs[lane];
      vd[lane + 32] = vs[lane + 32];
    }
    if (mode == 1) return;
    __syncthreads();
  }
  if (warp < kG) {
    head_norm64(qkv + (kh * kG + warp) * kHD, a.qn, a.eps, q[warp], lane);
    __syncwarp();
    rope_half64(q[warp], pos, a.theta, lane);
  }
  __syncthreads();
  const int L = pos + 1;
  // scores: one position per thread
  float mx[kG] = {-FLT_MAX, -FLT_MAX, -FLT_MAX};
  for (int p = threadIdx.x; p < L; p += 128) {
    const uint4* kr = reinterpret_cast<const uint4*>(kcache + (cbase + p) * kHD);
    float s[kG] = {0.f, 0.f, 0.f};
#pragma unroll
    for (int c = 0; c < 8; ++c) {
      const uint4 u = kr[c];
      const bf16* e = reinterpret_cast<const bf16*>(&u);
#pragma unroll
      for (int i = 0; i < 8; ++i) {
        const float kv = b2f(e[i]);
#pragma unroll
        for (int h = 0; h < kG; ++h) s[h] = fmaf(q[h][c * 8 + i], kv, s[h]);
      }
    }
#pragma unroll
    for (int h = 0; h < kG; ++h) {
      s[h] *= 0.125f;
      sc[h][p] = s[h];
      mx[h] = fmaxf(mx[h], s[h]);
    }
  }
#pragma unroll
  for (int h = 0; h < kG; ++h) {
    const float m = warp_max(mx[h]);
    if (lane == 0) red[warp][h] = m;
  }
  __syncthreads();
  float gm[kG], sum[kG] = {0.f, 0.f, 0.f};
#pragma unroll
  for (int h = 0; h < kG; ++h) gm[h] = fmaxf(fmaxf(red[0][h], red[1][h]), fmaxf(red[2][h], red[3][h]));
  __syncthreads();
  for (int p = threadIdx.x; p < L; p += 128)
#pragma unroll
    for (int h = 0; h < kG; ++h) {
      const float e = expf(sc[h][p] - gm[h]);
      sc[h][p] = e;
      sum[h] += e;
    }
#pragma unroll
  for (int h = 0; h < kG; ++h) {
    const float t = warp_sum(sum[h]);
    if (lane == 0) red[warp][h] = t;
  }
  __syncthreads();
  float inv[kG];
#pragma unroll
  for (int h = 0; h < kG; ++h) inv[h] = 1.f / (((red[0][h] + red[1][h]) + red[2][h]) + red[3][h]);
  // PV: warp w takes positions w, w+4, ...; lane holds dims lane, lane+32
  float o[kG][2] = {{0.f, 0.f}, {0.f, 0.f}, {0.f, 0.f}};
  for (int p = warp; p < L; p += 4) {
    const bf16* vr = vcache + (cbase + p) * kHD;
    const float v0 = b2f(vr[lane]), v1 = b2f(vr[lane + 32]);
#pragma unroll
    for (int h = 0; h < kG; ++h) {
      const float pw = sc[h][p];
      o[h][0] = fmaf(pw, v0, o[h][0]);
      o[h][1] = fmaf(pw, v1, o[h][1]);
    }
  }
#pragma unroll
  for (int h = 0; h < kG; ++h) {
    part[warp][h][lane] = o[h][0];
    part[warp][h][lane + 32] = o[h][1];
  }
  __syncthreads();
  for (int e = threadIdx.x; e < kG * kHD; e += 128) {
    const int h = e / kHD, d = e % kHD;
    const float v = (((part[0][h][d] + part[1][h][d]) + part[2][h][d]) + part[3][h][d]) * inv[h];
    outr[(kh * kG + h) * kHD + d] = f2b(v);
  }
}

// Local decoder MHA: 8 heads x 96, positions <= 17, nn.RMSNorm q/k norms (one rounding). Block (row, head).
__global__ void __launch_bounds__(128) k_loc_attn(LocAttnArgs a) {
  const int r = blockIdx.x, h = blockIdx.y, tid = threadIdx.x;
  __shared__ float qs[2][96];
  __shared__ float ks[96];
  __shared__ float red[2][4];
  __shared__ float pr[2][17];
  bf16* kc = a.kc + (size_t)r * 17 * 768;
  bf16* vc = a.vc + (size_t)r * 17 * 768;
  for (int t = 0; t < a.ntok; ++t) {
    const bf16* row = a.qkv + ((size_t)r * a.ntok + t) * 2304;
    const int p = a.p0 + t;
    // q and k norms: threads 0..95 hold q[d], k[d]
    float qv = 0.f, kv = 0.f;
    if (tid < 96) {
      qv = b2f(row[h * 96 + tid]);
      kv = b2f(row[768 + h * 96 + tid]);
    }
    float sq = warp_sum(qv * qv), sk = warp_sum(kv * kv);
    if ((tid & 31) == 0) {
      red[0][tid >> 5] = sq;
      red[1][tid >> 5] = sk;
    }
    __syncthreads();
    const float rq = rsqrtf((red[0][0] + red[0][1] + red[0][2]) / 96.f + a.eps);
    const float rk = rsqrtf((red[1][0] + red[1][1] + red[1][2]) / 96.f + a.eps);
    if (tid < 96) {
      qs[t][tid] = rb(qv * rq * b2f(a.qn[tid]));
      const float kk = rb(kv * rk * b2f(a.kn[tid]));
      kc[(size_t)p * 768 + h * 96 + tid] = f2b(kk);
      vc[(size_t)p * 768 + h * 96 + tid] = row[1536 + h * 96 + tid];
    }
    __syncthreads();
  }
  // attention: token t attends to [0, p0+t]
  const float scale = rsqrtf(96.f);
  const int warp = tid >> 5, lane = tid & 31;
  for (int t = 0; t < a.ntok; ++t) {
    const int L = a.p0 + t + 1;
    if (warp == 0) {
      float s = -FLT_MAX;
      if (lane < L) {
        const bf16* kr = kc + (size_t)lane * 768 + h * 96;
        float acc = 0.f;
        for (int d = 0; d < 96; ++d) acc = fmaf(qs[t][d], b2f(kr[d]), acc);
        s = acc * scale;
      }
      const float m = warp_max(s);
      const float e = lane < L ? expf(s - m) : 0.f;
      const float z = warp_sum(e);
      if (lane < 17) pr[t][lane] = e / z;
    }
    __syncthreads();
    if (tid < 96) {
      float o = 0.f;
      for (int pp = 0; pp < L; ++pp) o = fmaf(pr[t][pp], b2f(vc[(size_t)pp * 768 + h * 96 + tid]), o);
      a.out[((size_t)r * a.ntok + t) * 768 + h * 96 + tid] = f2b(o);
    }
    __syncthreads();
  }
}

__global__ void k_loc_embed0(const bf16* __restrict__ h, const bf16* __restrict__ te, const bf16* __restrict__ pe,
                             int sgs, bf16* __restrict__ x) {
  const int r = blockIdx.x;
  for (int d = threadIdx.x; d < 768; d += blockDim.x) {
    x[(size_t)(2 * r) * 768 + d] = f2b(b2f(h[(size_t)r * 768 + d]) + b2f(pe[d]));
    x[(size_t)(2 * r + 1) * 768 + d] = f2b(b2f(te[(size_t)sgs * 768 + d]) + b2f(pe[768 + d]));
  }
}

// ------------------------------------------------------------------------------------------------ sampler
__device__ __forceinline__ uint32_t mulhilo(uint32_t a, uint32_t b, uint32_t* hi) {
  *hi = __umulhi(a, b);
  return a * b;
}
__device__ uint4 philox4x32_10(uint4 c, uint2 k) {
#pragma unroll
  for (int i = 0; i < 10; ++i) {
    uint32_t h0, h1;
    const uint32_t l0 = mulhilo(0xD2511F53u, c.x, &h0);
    const uint32_t l1 = mulhilo(0xCD9E8D57u, c.z, &h1);
    c = make_uint4(h1 ^ c.y ^ k.x, l1, h0 ^ c.w ^ k.y, l0);
    k.x += 0x9E3779B9u;
    k.y += 0xBB67AE85u;
  }
  return c;
}
// Orderable key of a float (larger float -> larger unsigned key).
__device__ __forceinline__ uint32_t fkey(float f) {
  const uint32_t u = __float_as_uint(f);
  return (u & 0x80000000u) ? ~u : (u | 0x80000000u);
}

// One block of 1024 threads per row; thread i owns logit i.
__global__ void __launch_bounds__(1024) k_sample(SampleArgs a) {
  const int r = blockIdx.x, i = threadIdx.x, lane = i & 31, warp = i >> 5;
  if (a.active && !a.active[r]) return;
  __shared__ float wmax[32];
  __shared__ int warg[32];
  __shared__ float wsum[32];
  __shared__ uint32_t hist[256];
  __shared__ uint32_t sel[2];  // prefix, remaining k
  __shared__ int nk;
  __shared__ float kv[1024];
  __shared__ int ki[1024];
  __shared__ int code_s;
  const int ch = a.ch;
  const size_t cbase = ((size_t)r * 16 + ch) * 1024;
  float l = a.logits[(size_t)r * a.ld + i];
  const float pen = a.pen[r];
  if (a.counts[cbase + i] > 0) l = l < 0.f ? l * pen : l / pen;
  if (l != l) l = 0.f;
  l = fminf(fmaxf(l, -FLT_MAX), FLT_MAX);
  const float temp = a.temp[r];
  const float s = l / fmaxf(temp, 1e-6f);
  // max + argmax (first index on ties) of l (greedy) and max of s
  float m = l;
  int am = i;
#pragma unroll
  for (int o = 16; o > 0; o >>= 1) {
    const float om = __shfl_xor_sync(0xffffffffu, m, o);
    const int oa = __shfl_xor_sync(0xffffffffu, am, o);
    if (om > m || (om == m && oa < am)) {
      m = om;
      am = oa;
    }
  }
  float ms = warp_max(s);
  if (lane == 0) {
    warg[warp] = am;
    wmax[warp] = m;
    wsum[warp] = ms;
  }
  __syncthreads();
  if (warp == 0) {
    float m2 = wmax[lane];
    int a2 = warg[lane];
    float s2 = wsum[lane];
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) {
      const float om = __shfl_xor_sync(0xffffffffu, m2, o);
      const int oa = __shfl_xor_sync(0xffffffffu, a2, o);
      if (om > m2 || (om == m2 && oa < a2)) {
        m2 = om;
        a2 = oa;
      }
      s2 = fmaxf(s2, __shfl_xor_sync(0xffffffffu, s2, o));
    }
    if (lane == 0) {
      warg[0] = a2;
      wmax[0] = s2;
    }
  }
  __syncthreads();
  const int greedy = warg[0];
  const float smax = wmax[0];
  // full-row softmax normaliser (vendor_stream: probabilities over all 1024 codes)
  const float e = expf(s - smax);
  float z = warp_sum(e);
  __syncthreads();
  if (lane == 0) wsum[warp] = z;
  __syncthreads();
  if (warp == 0) {
    float zz = wsum[lane];
    zz = warp_sum(zz);
    if (lane == 0) wsum[0] = zz;
  }
  __syncthreads();
  const float Z = wsum[0];
  // top-k threshold by radix select on the orderable key (kept set = {s >= kth}, ties included like the vendor)
  const int topk = a.topk[r];
  const uint32_t key = fkey(s);
  uint32_t kth_key = 0;
  if (topk > 0 && topk < 1024) {
    if (i == 0) {
      sel[0] = 0;
      sel[1] = (uint32_t)topk;
    }
    for (int shift = 24; shift >= 0; shift -= 8) {
      if (i < 256) hist[i] = 0;
      __syncthreads();
      const uint32_t pre = sel[0];
      const uint32_t mask_hi = shift == 24 ? 0u : (0xFFFFFFFFu << (shift + 8));
      if ((key & mask_hi) == (pre & mask_hi)) atomicAdd(&hist[(key >> shift) & 255u], 1u);
      __syncthreads();
      if (i == 0) {
        uint32_t need = sel[1], acc = 0;
        int b = 255;
        for (; b > 0; --b) {
          if (acc + hist[b] >= need) break;
          acc += hist[b];
        }
        sel[0] = pre | ((uint32_t)b << shift);
        sel[1] = need - acc;
      }
      __syncthreads();
    }
    kth_key = sel[0];
  }
  // gather the kept set, then order it deterministically (value desc, index asc)
  if (i == 0) nk = 0;
  __syncthreads();
  if (key >= kth_key) {
    const int p = atomicAdd(&nk, 1);
    kv[p] = s;
    ki[p] = i;
  }
  __syncthreads();
  const int n = nk;
  // bitonic sort over the next power of two >= n (n is ~top_k; 1024 when top-k is off)
  int np2 = 1;
  while (np2 < n) np2 <<= 1;
  if (i >= n && i < np2) {
    kv[i] = -INFINITY;
    ki[i] = 0x7fffffff;
  }
  __syncthreads();
  for (int size = 2; size <= np2; size <<= 1) {
    for (int stride = size >> 1; stride > 0; stride >>= 1) {
      if (i < np2) {
        const int j = i ^ stride;
        if (j > i) {
          const bool desc = (i & size) == 0;
          const float vi = kv[i], vj = kv[j];
          const int ii = ki[i], ij = ki[j];
          const bool i_first = (vi > vj) || (vi == vj && ii < ij);  // i should precede j in the final order
          if (desc ? !i_first : i_first) {
            kv[i] = vj;
            kv[j] = vi;
            ki[i] = ij;
            ki[j] = ii;
          }
        }
      }
      __syncthreads();
    }
  }
  // nucleus on the full distribution, then an inverse-CDF draw (warp 0, sequential over the sorted kept set)
  if (warp == 0) {
    const float topp = a.topp[r];
    const uint4 rnd = philox4x32_10(make_uint4((uint32_t)a.rowframe[r], (uint32_t)ch, 0x564e4555u, 0u),
                                    make_uint2((uint32_t)a.seed[r], (uint32_t)(a.seed[r] >> 32)));
    const float u01 = (float)(rnd.x >> 8) * (1.0f / 16777216.0f);
    // pass 1: kept weights and their sum, chunks of 32 with a warp scan carrying the running cumsum
    float carry = 0.f, wtot = 0.f;
    for (int b = 0; b < n; b += 32) {
      const int idx = b + lane;
      const float p = idx < n ? expf(kv[idx] - smax) / Z : 0.f;
      float cs = p;
#pragma unroll
      for (int o = 1; o < 32; o <<= 1) {
        const float t = __shfl_up_sync(0xffffffffu, cs, o);
        if (lane >= o) cs += t;
      }
      cs += carry;
      const bool drop = idx > 0 && (cs - p) > topp;
      const float w = (idx < n && !drop) ? p : 0.f;
      if (idx < n) kv[idx] = w;  // reuse: weight
      wtot += warp_sum(w);
      carry = __shfl_sync(0xffffffffu, cs, 31);
    }
    const float u = u01 * wtot;
    // pass 2: first index with cumulative weight > u; clamp to the last kept entry
    float cw = 0.f;
    int pick = -1, last = 0;
    for (int b = 0; b < n && pick < 0; b += 32) {
      const int idx = b + lane;
      const float w = idx < n ? kv[idx] : 0.f;
      float cs = w;
#pragma unroll
      for (int o = 1; o < 32; o <<= 1) {
        const float t = __shfl_up_sync(0xffffffffu, cs, o);
        if (lane >= o) cs += t;
      }
      cs += cw;
      const unsigned hit = __ballot_sync(0xffffffffu, idx < n && w > 0.f && cs > u);
      const unsigned pos = __ballot_sync(0xffffffffu, idx < n && w > 0.f);
      if (pos) last = b + 31 - __clz(pos);
      if (hit) pick = b + __ffs(hit) - 1;
      cw = __shfl_sync(0xffffffffu, cs, 31);
    }
    if (pick < 0) pick = last;
    if (lane == 0) code_s = temp <= 0.f ? greedy : ki[pick];
  }
  __syncthreads();
  int code = code_s;
  if (a.force && a.force[r * 16 + ch] >= 0) code = a.force[r * 16 + ch];
  if (i == 0) {
    a.codes[r * 16 + ch] = code;
    // repetition history (window): evict the code written `window` frames ago, then record this one
    const int f = a.rowframe[r];
    if (a.window > 0) {
      int16_t* rg = a.ring + ((size_t)r * 16 + ch) * a.window;
      const int slot = f % a.window;
      if (f >= a.window) a.counts[cbase + rg[slot]] -= 1;
      rg[slot] = (int16_t)code;
    }
    a.counts[cbase + code] += 1;
  }
  if (ch < 15 && i < 768) {
    const bf16* er = a.audio_emb + ((size_t)ch * 1024 + code) * 768;
    a.next_x[(size_t)r * 768 + i] = f2b(b2f(er[i]) + b2f(a.pos_emb[(size_t)(ch + 2) * 768 + i]));
  }
}

// ------------------------------------------------------------------------------------------------ bookkeeping
__global__ void __launch_bounds__(256) k_book(BookArgs a) {
  const int r = blockIdx.x, tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
  if (a.active && !a.active[r]) return;
  __shared__ float wm[8];
  __shared__ int wa[8];
  __shared__ int codes[16];
  // EOS: argmax (first on ties) of the text head over the 419 real tokens
  float m = -FLT_MAX;
  int am = 0x7fffffff;
  for (int j = tid; j < 419; j += 256) {
    const float v = a.text_logits[(size_t)r * 448 + j];
    if (v > m || (v == m && j < am)) {
      m = v;
      am = j;
    }
  }
#pragma unroll
  for (int o = 16; o > 0; o >>= 1) {
    const float om = __shfl_xor_sync(0xffffffffu, m, o);
    const int oa = __shfl_xor_sync(0xffffffffu, am, o);
    if (om > m || (om == m && oa < am)) {
      m = om;
      am = oa;
    }
  }
  if (lane == 0) {
    wm[warp] = m;
    wa[warp] = am;
  }
  if (tid < 16) codes[tid] = a.codes[r * 16 + tid];
  __syncthreads();
  const int f = a.rowframe[r];
  if (tid == 0) {
    float bm = wm[0];
    int ba = wa[0];
    for (int w = 1; w < 8; ++w)
      if (wm[w] > bm || (wm[w] == bm && wa[w] < ba)) {
        bm = wm[w];
        ba = wa[w];
      }
    const bool eos = ba == a.eos_id;
    int16_t* cr = a.codes_ring + ((size_t)r * a.ring + (f % a.ring)) * 16;
    for (int c = 0; c < 16; ++c) cr[c] = (int16_t)codes[c];
    const int n = f + 1;
    if (!a.finished[r] && (eos || n >= a.cap[r])) {
      a.finished[r] = 1;
      a.length[r] = n;
    }
    a.rowframe[r] = n;
    volatile int* st = a.status + r * 4;
    st[0] = n;
    st[1] = a.finished[r];
    st[2] = a.length[r];
    st[3] = eos ? 1 : 0;
  }
  // next backbone input: text_emb[sgs] + sum_ch audio_emb[ch][code] (+ xvec), bf16 rounding after every add
  for (int d = tid; d < 768; d += 256) {
    float v = b2f(a.text_emb[(size_t)a.sgs * 768 + d]);
#pragma unroll
    for (int c = 0; c < 16; ++c) v = rb(v + b2f(a.audio_emb[((size_t)c * 1024 + codes[c]) * 768 + d]));
    if (a.xvec) v = rb(v + b2f(a.xvec[(size_t)r * 768 + d]));
    a.x[(size_t)r * 768 + d] = f2b(v);
  }
}

__global__ void k_bb_final(const bf16* __restrict__ x, const bf16* __restrict__ w, bf16* __restrict__ h, int* len,
                           const uint8_t* active, int rows, float eps) {
  const int row = blockIdx.x * 4 + (threadIdx.x >> 5), lane = threadIdx.x & 31;
  if (row >= rows) return;
  if (active && !active[row]) return;
  const bf16* xr = x + (size_t)row * 768;
  float ss = 0.f;
  for (int d = lane; d < 768; d += 32) {
    const float v = b2f(xr[d]);
    ss += v * v;
  }
  ss = warp_sum(ss);
  const float rs = rsqrtf(ss / 768.f + eps);
  for (int d = lane; d < 768; d += 32) h[(size_t)row * 768 + d] = f2b(b2f(w[d]) * rb(b2f(xr[d]) * rs));
  if (lane == 0 && len) len[row] += 1;
}

__global__ void k_prompt_embed(const int* ids, int n_text, const bf16* te, const bf16* xvec, const bf16* ref,
                               int n_ref, bf16* x) {
  const int t = blockIdx.x;
  for (int d = threadIdx.x; d < 768; d += blockDim.x) {
    float v;
    if (t < n_text) {
      v = b2f(te[(size_t)ids[t] * 768 + d]);
      if (xvec) v = rb(v + b2f(xvec[d]));
    } else {
      v = b2f(ref[(size_t)(t - n_text) * 768 + d]);
    }
    x[(size_t)t * 768 + d] = f2b(v);
  }
}
__global__ void k_add_resid(const bf16* __restrict__ g, bf16* __restrict__ x, size_t n) {
  for (size_t i = blockIdx.x * (size_t)blockDim.x + threadIdx.x; i < n; i += (size_t)gridDim.x * blockDim.x)
    x[i] = f2b(b2f(x[i]) + b2f(g[i]));
}
__global__ void k_swiglu_il(const bf16* __restrict__ gu, bf16* __restrict__ out, int M, int ffn, int group) {
  const size_t n = (size_t)M * ffn;
  for (size_t e = blockIdx.x * (size_t)blockDim.x + threadIdx.x; e < n; e += (size_t)gridDim.x * blockDim.x) {
    const size_t m = e / ffn;
    const int j = (int)(e % ffn), blk = j / group, c = j % group;
    const bf16* row = gu + m * 2 * ffn + (size_t)blk * 2 * group;
    const float gq = b2f(row[c]), uq = b2f(row[group + c]);
    out[e] = f2b(rb(gq / (1.f + expf(-gq))) * uq);
  }
}
__global__ void k_iota(int* p, int n, int base) {
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < n) p[i] = base + i;
}
__global__ void k_fill(int* p, int n, int v) {
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < n) p[i] = v;
}
__global__ void k_copy_bf16(const bf16* s, bf16* d, int n) {
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < n) d[i] = s[i];
}

}  // namespace

void gemm_nrm(const bf16* X, int ldx, const bf16* W, int M, int N, int K, int epi, void* Y, int ldy, const bf16* R,
              int ldr, const bf16* nw, float eps, int nrm, cudaStream_t s) {
  // N tiles of 32 columns (NT=4); MT by row count (one result per row either way)
  if (M <= 16)
    launch_gemm_mt<1, 4>(X, ldx, W, M, N, K, epi, Y, ldy, R, ldr, nw, eps, nrm, s);
  else if (M <= 32)
    launch_gemm_mt<2, 4>(X, ldx, W, M, N, K, epi, Y, ldy, R, ldr, nw, eps, nrm, s);
  else
    launch_gemm_mt<4, 4>(X, ldx, W, M, N, K, epi, Y, ldy, R, ldr, nw, eps, nrm, s);
}
void gemm(const bf16* X, int ldx, const bf16* W, int M, int N, int K, int epi, void* Y, int ldy, const bf16* R,
          int ldr, cudaStream_t s) {
  gemm_nrm(X, ldx, W, M, N, K, epi, Y, ldy, R, ldr, nullptr, 0.f, 0, s);
}

void rmsnorm(const bf16* x, int ldx, const bf16* w, bf16* y, int ldy, int M, int D, float eps, bool hf,
             cudaStream_t s) {
  const int blocks = (M + 3) / 4;
  if (hf)
    k_rmsnorm<true><<<blocks, 128, 0, s>>>(x, ldx, w, y, ldy, M, D, eps);
  else
    k_rmsnorm<false><<<blocks, 128, 0, s>>>(x, ldx, w, y, ldy, M, D, eps);
}

void bb_attn(const BbAttnArgs& a, int mode, cudaStream_t s) { k_bb_attn<<<dim3(a.rows, kNKV), 128, 0, s>>>(a, mode); }
void loc_attn(const LocAttnArgs& a, cudaStream_t s) { k_loc_attn<<<dim3(a.rows, 8), 128, 0, s>>>(a); }
void loc_embed0(const bf16* h, const bf16* te, const bf16* pe, int sgs, bf16* x, int rows, cudaStream_t s) {
  k_loc_embed0<<<rows, 256, 0, s>>>(h, te, pe, sgs, x);
}
void sample(const SampleArgs& a, cudaStream_t s) { k_sample<<<a.rows, 1024, 0, s>>>(a); }
void book(const BookArgs& a, cudaStream_t s) { k_book<<<a.rows, 256, 0, s>>>(a); }
void bb_final(const bf16* x, const bf16* w, bf16* h, int* len, const uint8_t* active, int rows, float eps,
              cudaStream_t s) {
  k_bb_final<<<(rows + 3) / 4, 128, 0, s>>>(x, w, h, len, active, rows, eps);
}
void prompt_embed(const int* ids, int n_text, const bf16* te, const bf16* xvec, const bf16* ref, int n_ref, bf16* x,
                  cudaStream_t s) {
  k_prompt_embed<<<n_text + n_ref, 256, 0, s>>>(ids, n_text, te, xvec, ref, n_ref, x);
}
void add_resid(const bf16* g, bf16* x, size_t n, cudaStream_t s) {
  k_add_resid<<<(unsigned)std::min<size_t>((n + 255) / 256, 4096), 256, 0, s>>>(g, x, n);
}
void swiglu_il(const bf16* gu, bf16* out, int M, int ffn, int group, cudaStream_t s) {
  const size_t n = (size_t)M * ffn;
  k_swiglu_il<<<(unsigned)std::min<size_t>((n + 255) / 256, 4096), 256, 0, s>>>(gu, out, M, ffn, group);
}
void fill_iota(int* p, int n, int base, cudaStream_t s) { k_iota<<<(n + 255) / 256, 256, 0, s>>>(p, n, base); }
void fill_int(int* p, int n, int v, cudaStream_t s) { k_fill<<<(n + 255) / 256, 256, 0, s>>>(p, n, v); }
void copy_row_bf16(const bf16* src, bf16* dst, int n, cudaStream_t s) {
  k_copy_bf16<<<(n + 255) / 256, 256, 0, s>>>(src, dst, n);
}

}  // namespace vn

// kernel registry anchors (kernels.def)
extern "C" void vn_kreg_gemm(void) {}
extern "C" void vn_kreg_bb_attn(void) {}
extern "C" void vn_kreg_loc_attn(void) {}
extern "C" void vn_kreg_sample(void) {}

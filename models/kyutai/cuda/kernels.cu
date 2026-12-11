// Kyutai TTS CUDA kernels. See kernels.cuh for the contracts.
#include "kernels.cuh"

#include <cfloat>
#include <cmath>

namespace kyc {
namespace {

__device__ __forceinline__ float b2f(bf16 x) { return __bfloat162float(x); }
__device__ __forceinline__ bf16 f2b(float x) { return __float2bfloat16_rn(x); }
// torch bf16 + bf16: fp32 add, one round to nearest even
__device__ __forceinline__ bf16 badd(bf16 a, bf16 b) { return f2b(b2f(a) + b2f(b)); }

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
// Block-wide sum (blockDim multiple of 32, <= 1024). sh: >= 32 floats.
__device__ float block_sum(float v, float* sh) {
  const int lane = threadIdx.x & 31, w = threadIdx.x >> 5, nw = blockDim.x >> 5;
  v = warp_sum(v);
  __syncthreads();
  if (lane == 0) sh[w] = v;
  __syncthreads();
  float t = lane < nw ? sh[lane] : 0.f;
  t = warp_sum(t);
  return t;
}
__device__ float block_max(float v, float* sh) {
  const int lane = threadIdx.x & 31, w = threadIdx.x >> 5, nw = blockDim.x >> 5;
  v = warp_max(v);
  __syncthreads();
  if (lane == 0) sh[w] = v;
  __syncthreads();
  float t = lane < nw ? sh[lane] : -FLT_MAX;
  t = warp_max(t);
  return t;
}

// ------------------------------------------------------------------------------------------------- embed
__global__ void k_embed(EmbedArgs a, bf16* __restrict__ x) {
  const int r = blockIdx.x;
  const int sl = a.rowmap ? a.rowmap[r] : r;
  __shared__ int toks[64];
  const int off = a.offsets[sl];
  if (threadIdx.x < a.Kq) {
    const int k = threadIdx.x;
    int t;
    if (off <= a.delays[k]) t = a.initial[k];
    else t = a.tok_cache[((size_t)sl * a.Kq + k) * a.CT + (off % a.CT)];
    toks[k] = t;
  }
  __syncthreads();
  const bf16 zero = f2b(0.f);
  const int tt = toks[0];
  int left = 0, right = -1;
  if (tt >= 0) {
    left = tt % a.text_rows;
    right = tt / a.text_rows - 1;
  }
  for (int d = threadIdx.x; d < a.dim; d += blockDim.x) {
    bf16 acc = zero;
    for (int cb = 0; cb < a.n_q; ++cb) {
      const int t = toks[1 + cb];
      const bf16 e = t < 0 ? zero : a.emb[((size_t)cb * a.emb_rows + t) * a.dim + d];
      acc = cb == 0 ? e : badd(acc, e);
    }
    bf16 te = zero;
    if (tt >= 0) {
      const bf16 l = a.text_t1[(size_t)left * a.dim + d];
      const bf16 rr = right >= 0 ? a.text_t2[(size_t)right * a.dim + d] : zero;
      te = badd(l, rr);
    }
    acc = badd(acc, te);
    acc = badd(acc, a.cond_sum[d]);
    x[(size_t)r * a.dim + d] = acc;
  }
}

// ------------------------------------------------------------------------------------------------- norms
__global__ void k_rmsnorm(const bf16* __restrict__ x, const float* __restrict__ alpha, float eps,
                          bf16* __restrict__ y, int dim) {
  __shared__ float sh[32];
  const int r = blockIdx.x;
  const bf16* xr = x + (size_t)r * dim;
  float ss = 0.f;
  for (int d = threadIdx.x; d < dim; d += blockDim.x) {
    const float v = b2f(xr[d]);
    ss += v * v;
  }
  ss = block_sum(ss, sh);
  const float var = eps + ss / (float)dim;
  const float rs = rsqrtf(var);
  for (int d = threadIdx.x; d < dim; d += blockDim.x) y[(size_t)r * dim + d] = f2b(b2f(xr[d]) * (alpha[d] * rs));
}

__global__ void k_layernorm_bf16(const bf16* __restrict__ x, const float* __restrict__ w, const float* __restrict__ b,
                                 float eps, bf16* __restrict__ y, int dim) {
  __shared__ float sh[32];
  const int r = blockIdx.x;
  const bf16* xr = x + (size_t)r * dim;
  float s = 0.f;
  for (int d = threadIdx.x; d < dim; d += blockDim.x) s += b2f(xr[d]);
  const float mean = block_sum(s, sh) / (float)dim;
  float v = 0.f;
  for (int d = threadIdx.x; d < dim; d += blockDim.x) {
    const float t = b2f(xr[d]) - mean;
    v += t * t;
  }
  const float var = block_sum(v, sh) / (float)dim;
  const float rs = rsqrtf(var + eps);
  for (int d = threadIdx.x; d < dim; d += blockDim.x)
    y[(size_t)r * dim + d] = f2b((b2f(xr[d]) - mean) * rs * w[d] + b[d]);
}

__global__ void k_layernorm_f32(const float* __restrict__ x, const float* __restrict__ w, const float* __restrict__ b,
                                float eps, float* __restrict__ y, int dim) {
  __shared__ float sh[32];
  const int r = blockIdx.x;
  const float* xr = x + (size_t)r * dim;
  float s = 0.f;
  for (int d = threadIdx.x; d < dim; d += blockDim.x) s += xr[d];
  const float mean = block_sum(s, sh) / (float)dim;
  float v = 0.f;
  for (int d = threadIdx.x; d < dim; d += blockDim.x) {
    const float t = xr[d] - mean;
    v += t * t;
  }
  const float var = block_sum(v, sh) / (float)dim;
  const float rs = rsqrtf(var + eps);
  for (int d = threadIdx.x; d < dim; d += blockDim.x) y[(size_t)r * dim + d] = (xr[d] - mean) * rs * w[d] + b[d];
}

// ------------------------------------------------------------------------------------------------- rope / qkv
__device__ __forceinline__ void rope_pair(float pos, int i, int D, float max_period, float& c, float& s) {
  const float coef = (float)(-log((double)max_period) * 2.0 / (double)D);
  const float f = expf((float)i * coef);
  const float ang = f * pos;
  c = cosf(ang);
  s = sinf(ang);
}

// Paged K/V: kKvPage positions per page, layer pool [pages][H][kKvPage][D]; ptab[row][ppr] = physical page of the
// row's logical page (ring slot / kKvPage). ptab == nullptr: dense [B][H][cap][D].
__device__ __forceinline__ size_t kv_addr(const int32_t* ptab, int ppr, int r, int h, int H, int cap, int D, int slot) {
  if (ptab == nullptr) return (((size_t)r * H + h) * cap + slot) * D;
  const int pp = ptab[r * ppr + (slot >> kKvPageShift)];
  return (((size_t)pp * H + h) * kKvPage + (slot & (kKvPage - 1))) * D;
}

__global__ void k_qkv_rope_store(const bf16* __restrict__ qkv, const int32_t* __restrict__ offsets, int H, int D,
                                 float max_period, int cap, bf16* __restrict__ q_out, bf16* __restrict__ k_cache,
                                 bf16* __restrict__ v_cache, const int32_t* __restrict__ ptab, int ppr,
                                 const int32_t* __restrict__ rowmap) {
  const int r = blockIdx.x, h = blockIdx.y, i = threadIdx.x;  // i < D/2
  const int sl = rowmap ? rowmap[r] : r;
  const int HD = H * D;
  const int off = offsets[sl];
  const bf16* base = qkv + (size_t)r * 3 * HD + h * D;
  float c, s;
  rope_pair((float)off, i, D, max_period, c, s);
  const float qr = b2f(base[2 * i]), qi = b2f(base[2 * i + 1]);
  const float kr = b2f(base[HD + 2 * i]), ki = b2f(base[HD + 2 * i + 1]);
  bf16* qo = q_out + ((size_t)r * H + h) * D;
  qo[2 * i] = f2b(qr * c - qi * s);
  qo[2 * i + 1] = f2b(qr * s + qi * c);
  const size_t slot = kv_addr(ptab, ppr, sl, h, H, cap, D, off % cap);
  k_cache[slot + 2 * i] = f2b(kr * c - ki * s);
  k_cache[slot + 2 * i + 1] = f2b(kr * s + ki * c);
  v_cache[slot + 2 * i] = base[2 * HD + 2 * i];
  v_cache[slot + 2 * i + 1] = base[2 * HD + 2 * i + 1];
}

// ------------------------------------------------------------------------------------------------- attention
// One block per (row, head); 8 warps split the keys; each lane holds D/32 dims (D = 128 -> 4).
template <int DPL>
__global__ void k_attn_ring(const bf16* __restrict__ q, const bf16* __restrict__ kc, const bf16* __restrict__ vc,
                            const int32_t* __restrict__ offsets, int H, int cap, bf16* __restrict__ out,
                            const int32_t* __restrict__ ptab, int ppr, const int32_t* __restrict__ rowmap) {
  constexpr int D = DPL * 32;
  constexpr int NW = 8;
  __shared__ float s_m[NW], s_l[NW];
  __shared__ float s_acc[NW][D];
  const int r = blockIdx.x, h = blockIdx.y;
  const int lane = threadIdx.x & 31, w = threadIdx.x >> 5;
  const int sl = rowmap ? rowmap[r] : r;
  const int off = offsets[sl];
  const int n = off + 1 < cap ? off + 1 : cap;
  const float scale = rsqrtf((float)D);
  float qv[DPL];
  const bf16* qp = q + ((size_t)r * H + h) * D + lane * DPL;
#pragma unroll
  for (int j = 0; j < DPL; ++j) qv[j] = b2f(qp[j]);
  float m = -FLT_MAX, l = 0.f, acc[DPL];
#pragma unroll
  for (int j = 0; j < DPL; ++j) acc[j] = 0.f;
  for (int key = w; key < n; key += NW) {
    const size_t a = kv_addr(ptab, ppr, sl, h, H, cap, D, key) + lane * DPL;
    const bf16* kp = kc + a;
    const bf16* vp = vc + a;
    float kv[DPL], vv[DPL];
#pragma unroll
    for (int j = 0; j < DPL; ++j) {
      kv[j] = b2f(kp[j]);
      vv[j] = b2f(vp[j]);
    }
    float sc = 0.f;
#pragma unroll
    for (int j = 0; j < DPL; ++j) sc += qv[j] * kv[j];
    sc = warp_sum(sc) * scale;
    const float mn = fmaxf(m, sc);
    const float corr = __expf(m - mn);
    const float p = __expf(sc - mn);
    l = l * corr + p;
#pragma unroll
    for (int j = 0; j < DPL; ++j) acc[j] = acc[j] * corr + p * vv[j];
    m = mn;
  }
  if (lane == 0) {
    s_m[w] = m;
    s_l[w] = l;
  }
#pragma unroll
  for (int j = 0; j < DPL; ++j) s_acc[w][lane * DPL + j] = acc[j];
  __syncthreads();
  for (int d = threadIdx.x; d < D; d += blockDim.x) {
    float M = -FLT_MAX;
    for (int i = 0; i < NW; ++i) M = fmaxf(M, s_m[i]);
    float L = 0.f, A = 0.f;
    for (int i = 0; i < NW; ++i) {
      if (s_l[i] == 0.f) continue;
      const float c = __expf(s_m[i] - M);
      L += s_l[i] * c;
      A += s_acc[i][d] * c;
    }
    out[(size_t)r * H * D + h * D + d] = f2b(A / L);
  }
}

// Cross attention: block per (head, tile of RT rows). Rows sharing a voice pointer are processed together.
// Split-K over the voice positions (blockIdx.z of ks): at small batches there are only H * tiles blocks, so the
// keys are split across ks blocks per (head, tile) and a second kernel merges the (max, sum, acc) partials.
template <int DPL, int RT>
__global__ void k_attn_cross(const bf16* __restrict__ q, const bf16* const* __restrict__ kv_ptr,
                             const int32_t* __restrict__ lc, int layer, int H, int rows, bf16* __restrict__ out,
                             int ks, float* __restrict__ ws, const int32_t* __restrict__ rowmap) {
  constexpr int D = DPL * 32;
  constexpr int NW = 8;
  __shared__ float s_m[NW][RT], s_l[NW][RT];
  __shared__ float s_acc[NW][RT][D];
  __shared__ const bf16* s_ptr[RT];
  __shared__ int s_lc[RT];
  const int h = blockIdx.x, r0 = blockIdx.y * RT;
  const int lane = threadIdx.x & 31, w = threadIdx.x >> 5;
  if (threadIdx.x < RT) {
    const int r = r0 + threadIdx.x;
    const int sl = r < rows ? (rowmap ? rowmap[r] : r) : 0;
    s_ptr[threadIdx.x] = r < rows ? kv_ptr[sl] : nullptr;
    s_lc[threadIdx.x] = r < rows ? lc[sl] : 0;
  }
  __syncthreads();
  const float scale = rsqrtf((float)D);
  float qv[RT][DPL];
#pragma unroll
  for (int rr = 0; rr < RT; ++rr) {
    const int r = r0 + rr;
#pragma unroll
    for (int j = 0; j < DPL; ++j) qv[rr][j] = r < rows ? b2f(q[((size_t)r * H + h) * D + lane * DPL + j]) : 0.f;
  }
  float m[RT], l[RT], acc[RT][DPL];
#pragma unroll
  for (int rr = 0; rr < RT; ++rr) {
    m[rr] = -FLT_MAX;
    l[rr] = 0.f;
#pragma unroll
    for (int j = 0; j < DPL; ++j) acc[rr][j] = 0.f;
  }
  unsigned done = 0;
#pragma unroll
  for (int rr = 0; rr < RT; ++rr)
    if (s_ptr[rr] == nullptr) done |= 1u << rr;
  while (done != (1u << RT) - 1u) {
    int first = 0;
    while (done & (1u << first)) ++first;
    const bf16* vbase0 = s_ptr[first];
    const int L = s_lc[first];
    const bf16* vbase = vbase0 + (size_t)layer * 2 * H * L * D;
    unsigned act = 0;
#pragma unroll
    for (int rr = 0; rr < RT; ++rr)
      if (!(done & (1u << rr)) && s_ptr[rr] == vbase0) act |= 1u << rr;
    const bf16* kb = vbase + (size_t)h * L * D + lane * DPL;
    const bf16* vb = vbase + (size_t)H * L * D + (size_t)h * L * D + lane * DPL;
    const int chunk = (L + ks - 1) / ks;
    const int kbeg = blockIdx.z * chunk, kend = min(L, kbeg + chunk);
    for (int key = kbeg + w; key < kend; key += NW) {
      float kv[DPL], vv[DPL];
#pragma unroll
      for (int j = 0; j < DPL; ++j) {
        kv[j] = b2f(kb[(size_t)key * D + j]);
        vv[j] = b2f(vb[(size_t)key * D + j]);
      }
#pragma unroll
      for (int rr = 0; rr < RT; ++rr) {
        if (!(act & (1u << rr))) continue;
        float sc = 0.f;
#pragma unroll
        for (int j = 0; j < DPL; ++j) sc += qv[rr][j] * kv[j];
        sc = warp_sum(sc) * scale;
        const float mn = fmaxf(m[rr], sc);
        const float corr = __expf(m[rr] - mn);
        const float p = __expf(sc - mn);
        l[rr] = l[rr] * corr + p;
#pragma unroll
        for (int j = 0; j < DPL; ++j) acc[rr][j] = acc[rr][j] * corr + p * vv[j];
        m[rr] = mn;
      }
    }
    done |= act;
  }
#pragma unroll
  for (int rr = 0; rr < RT; ++rr) {
    if (lane == 0) {
      s_m[w][rr] = m[rr];
      s_l[w][rr] = l[rr];
    }
#pragma unroll
    for (int j = 0; j < DPL; ++j) s_acc[w][rr][lane * DPL + j] = acc[rr][j];
  }
  __syncthreads();
  for (int idx = threadIdx.x; idx < RT * D; idx += blockDim.x) {
    const int rr = idx / D, d = idx % D;
    const int r = r0 + rr;
    if (r >= rows) continue;
    float M = -FLT_MAX;
    for (int i = 0; i < NW; ++i) M = fmaxf(M, s_m[i][rr]);
    float Lsum = 0.f, A = 0.f;
    for (int i = 0; i < NW; ++i) {
      if (s_l[i][rr] == 0.f) continue;
      const float c = __expf(s_m[i][rr] - M);
      Lsum += s_l[i][rr] * c;
      A += s_acc[i][rr][d] * c;
    }
    if (ks == 1) {
      out[(size_t)r * H * D + h * D + d] = f2b(A / Lsum);
    } else {  // partial: ws[(r, h, z)] = {M, Lsum, A[D]}
      float* p = ws + (((size_t)r * H + h) * ks + blockIdx.z) * (D + 2);
      if (d == 0) {
        p[0] = M;
        p[1] = Lsum;
      }
      p[2 + d] = A;
    }
  }
}

__global__ void k_attn_combine(const float* __restrict__ ws, int ks, int D, bf16* __restrict__ out) {
  const size_t rh = blockIdx.x;  // r * H + h
  const int d = threadIdx.x;
  const float* p = ws + rh * ks * (D + 2);
  float M = -FLT_MAX;
  for (int z = 0; z < ks; ++z) M = fmaxf(M, p[z * (D + 2)]);
  float L = 0.f, A = 0.f;
  for (int z = 0; z < ks; ++z) {
    const float* pz = p + z * (D + 2);
    if (pz[1] == 0.f) continue;
    const float c = __expf(pz[0] - M);
    L += pz[1] * c;
    A += pz[2 + d] * c;
  }
  out[rh * D + d] = f2b(A / L);
}

// Depformer: one warp per (row, head), D = 64 (2 dims per lane).
__global__ void k_dep_qkv_attn(const bf16* __restrict__ qkv, int H, int D, int kpos, int kcap,
                               bf16* __restrict__ kc, bf16* __restrict__ vc, bf16* __restrict__ out, int rows) {
  const int gw = blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5);
  const int lane = threadIdx.x & 31;
  if (gw >= rows * H) return;
  const int r = gw / H, h = gw % H;
  const int HD = H * D;
  const bf16* base = qkv + (size_t)r * 3 * HD + h * D;
  const size_t cbase = ((size_t)r * H + h) * kcap * D;
  const int dpl = D / 32;  // 2
  float qv[4];
  for (int j = 0; j < dpl; ++j) {
    const int d = lane * dpl + j;
    qv[j] = b2f(base[d]);
    kc[cbase + (size_t)kpos * D + d] = base[HD + d];
    vc[cbase + (size_t)kpos * D + d] = base[2 * HD + d];
  }
  __syncwarp();
  const float scale = rsqrtf((float)D);
  float m = -FLT_MAX, l = 0.f, acc[4] = {0.f, 0.f, 0.f, 0.f};
  for (int key = 0; key <= kpos; ++key) {
    float sc = 0.f;
    for (int j = 0; j < dpl; ++j) sc += qv[j] * b2f(kc[cbase + (size_t)key * D + lane * dpl + j]);
    sc = warp_sum(sc) * scale;
    const float mn = fmaxf(m, sc);
    const float corr = __expf(m - mn);
    const float p = __expf(sc - mn);
    l = l * corr + p;
    for (int j = 0; j < dpl; ++j) acc[j] = acc[j] * corr + p * b2f(vc[cbase + (size_t)key * D + lane * dpl + j]);
    m = mn;
  }
  for (int j = 0; j < dpl; ++j) out[(size_t)r * HD + h * D + lane * dpl + j] = f2b(acc[j] / l);
}

// Depformer attention v2: one block of D (= 64) threads per (row, head); keys (<= 32) are scored in parallel, one per
// thread, so the time is a few dependent memory accesses instead of a per-key latency chain (v1: 14.8 us/call at
// batch 1 under nsys, 128 calls per frame).
__global__ void k_dep_attn2(const bf16* __restrict__ qkv, int H, int kpos, int kcap, bf16* __restrict__ kc,
                            bf16* __restrict__ vc, bf16* __restrict__ out) {
  constexpr int D = 64;
  const int r = blockIdx.x / H, h = blockIdx.x % H, t = threadIdx.x;
  const int HD = H * D;
  const bf16* base = qkv + (size_t)r * 3 * HD + h * D;
  const size_t cb = ((size_t)r * H + h) * kcap * D;
  __shared__ float qs[D];
  __shared__ float p[32];
  qs[t] = b2f(base[t]);
  kc[cb + (size_t)kpos * D + t] = base[HD + t];
  vc[cb + (size_t)kpos * D + t] = base[2 * HD + t];
  __syncthreads();
  const int nk = kpos + 1;
  if (t < 32) {
    float sc = -FLT_MAX;
    if (t < nk) {
      const uint4* kp = (const uint4*)(kc + cb + (size_t)t * D);
      float a = 0.f;
#pragma unroll
      for (int i = 0; i < D / 8; ++i) {
        const uint4 kv = kp[i];
        const __nv_bfloat162* k2 = (const __nv_bfloat162*)&kv;
#pragma unroll
        for (int j = 0; j < 4; ++j) {
          const float2 f = __bfloat1622float2(k2[j]);
          a = fmaf(qs[i * 8 + 2 * j], f.x, a);
          a = fmaf(qs[i * 8 + 2 * j + 1], f.y, a);
        }
      }
      sc = a * rsqrtf((float)D);
    }
    const float m = warp_max(sc);
    const float e = t < nk ? __expf(sc - m) : 0.f;
    const float sum = warp_sum(e);
    p[t] = e / sum;
  }
  __syncthreads();
  float acc = 0.f;
  for (int j = 0; j < nk; ++j) acc = fmaf(p[j], b2f(vc[cb + (size_t)j * D + t]), acc);
  out[(size_t)r * HD + h * D + t] = f2b(acc);
}

// ------------------------------------------------------------------------------------------------- ffn / emb
__global__ void k_silu_mul(const bf16* __restrict__ in, int hidden, bf16* __restrict__ out, int rows) {
  const size_t n = (size_t)rows * hidden;
  for (size_t i = blockIdx.x * (size_t)blockDim.x + threadIdx.x; i < n; i += (size_t)gridDim.x * blockDim.x) {
    const size_t r = i / hidden, j = i % hidden;
    const float a = b2f(in[r * 2 * hidden + j]);
    const float b = b2f(in[r * 2 * hidden + hidden + j]);
    const float sa = a / (1.f + expf(-a));
    out[i] = f2b(sa * b);
  }
}

__global__ void k_dep_embed_add(bf16* __restrict__ h, const int32_t* __restrict__ tok, int tok_stride,
                                const bf16* __restrict__ t1, const bf16* __restrict__ t2, int text_rows,
                                const bf16* __restrict__ table, int dim) {
  const int r = blockIdx.x;
  const int t = tok[(size_t)r * tok_stride];
  const bf16 zero = f2b(0.f);
  for (int d = threadIdx.x; d < dim; d += blockDim.x) {
    bf16 e = zero;
    if (t >= 0) {
      if (table == nullptr) {
        const int left = t % text_rows, right = t / text_rows - 1;
        e = badd(t1[(size_t)left * dim + d], right >= 0 ? t2[(size_t)right * dim + d] : zero);
      } else {
        e = table[(size_t)t * dim + d];
      }
    }
    h[(size_t)r * dim + d] = badd(h[(size_t)r * dim + d], e);
  }
}

// ------------------------------------------------------------------------------------------------- sampler
__device__ __forceinline__ uint32_t mulhilo(uint32_t a, uint32_t b, uint32_t& hi) {
  const uint64_t p = (uint64_t)a * b;
  hi = (uint32_t)(p >> 32);
  return (uint32_t)p;
}
__device__ uint4 philox4x32_10(uint4 c, uint2 k) {
#pragma unroll
  for (int i = 0; i < 10; ++i) {
    uint32_t hi0, hi1;
    const uint32_t lo0 = mulhilo(0xD2511F53u, c.x, hi0);
    const uint32_t lo1 = mulhilo(0xCD9E8D57u, c.z, hi1);
    c = make_uint4(hi1 ^ c.y ^ k.x, lo1, hi0 ^ c.w ^ k.y, lo0);
    k.x += 0x9E3779B9u;
    k.y += 0xBB67AE85u;
  }
  return c;
}
__device__ __forceinline__ uint32_t f2key(float f) {
  const uint32_t b = __float_as_uint(f);
  return (b & 0x80000000u) ? ~b : (b | 0x80000000u);
}

constexpr int kSampThreads = 512;

__global__ void k_sample_topk(const bf16* __restrict__ logits, int V, int ld, int k, float temp,
                              const uint64_t* __restrict__ seeds, const int32_t* __restrict__ ctr, int sub,
                              const int32_t* __restrict__ forced, int forced_stride, int32_t* __restrict__ out,
                              int out_stride, const int32_t* __restrict__ rowmap) {
  extern __shared__ float sx[];  // V floats
  __shared__ float sh[32];
  __shared__ unsigned hist[256];
  __shared__ unsigned s_prefix, s_mask, s_need;
  __shared__ float s_best[32];
  __shared__ int s_bidx[32];
  const int r = blockIdx.x;
  const bf16* lr = logits + (size_t)r * ld;
  float mx = -FLT_MAX;
  for (int i = threadIdx.x; i < V; i += blockDim.x) {
    const float x = b2f(lr[i]) / temp;
    sx[i] = x;
    mx = fmaxf(mx, x);
  }
  mx = block_max(mx, sh);
  float sum = 0.f;
  for (int i = threadIdx.x; i < V; i += blockDim.x) sum += expf(sx[i] - mx);
  sum = block_sum(sum, sh);
  // radix select: key of the k-th largest logit
  if (threadIdx.x == 0) {
    s_prefix = 0;
    s_mask = 0;
    s_need = (unsigned)k;
  }
  for (int shift = 24; shift >= 0; shift -= 8) {
    for (int i = threadIdx.x; i < 256; i += blockDim.x) hist[i] = 0;
    __syncthreads();
    const unsigned pre = s_prefix, msk = s_mask;
    for (int i = threadIdx.x; i < V; i += blockDim.x) {
      const uint32_t key = f2key(sx[i]);
      if ((key & msk) == pre) atomicAdd(&hist[(key >> shift) & 255u], 1u);
    }
    __syncthreads();
    if (threadIdx.x == 0) {
      unsigned need = s_need, cum = 0;
      int b = 255;
      for (; b > 0; --b) {
        if (cum + hist[b] >= need) break;
        cum += hist[b];
      }
      s_need = need - cum;
      s_prefix = pre | ((unsigned)b << shift);
      s_mask = msk | (255u << shift);
    }
    __syncthreads();
  }
  const uint32_t thr = s_prefix;
  const int sl = rowmap ? rowmap[r] : r;
  const uint64_t seed = seeds[sl];
  const uint2 key2 = make_uint2((uint32_t)seed, (uint32_t)(seed >> 32));
  const uint32_t c1 = (uint32_t)ctr[sl];
  float best = -1.f;
  int bidx = 0x7fffffff;
  for (int i = threadIdx.x; i < V; i += blockDim.x) {
    if (f2key(sx[i]) < thr) continue;
    const float p = expf(sx[i] - mx) / sum;
    const uint4 rnd = philox4x32_10(make_uint4((uint32_t)i, c1, (uint32_t)sub, 0x4B595554u), key2);
    const float u = ((float)(rnd.x >> 8) + 0.5f) * (1.0f / 16777216.0f);
    const float qe = -logf(u);
    const float sc = p / qe;
    if (sc > best || (sc == best && i < bidx)) {
      best = sc;
      bidx = i;
    }
  }
  // block argmax
  const int lane = threadIdx.x & 31, w = threadIdx.x >> 5, nw = blockDim.x >> 5;
#pragma unroll
  for (int o = 16; o > 0; o >>= 1) {
    const float ob = __shfl_xor_sync(0xffffffffu, best, o);
    const int oi = __shfl_xor_sync(0xffffffffu, bidx, o);
    if (ob > best || (ob == best && oi < bidx)) {
      best = ob;
      bidx = oi;
    }
  }
  if (lane == 0) {
    s_best[w] = best;
    s_bidx[w] = bidx;
  }
  __syncthreads();
  if (threadIdx.x == 0) {
    float b = s_best[0];
    int bi = s_bidx[0];
    for (int i = 1; i < nw; ++i)
      if (s_best[i] > b || (s_best[i] == b && s_bidx[i] < bi)) {
        b = s_best[i];
        bi = s_bidx[i];
      }
    if (bi < 0 || bi >= V) bi = 0;  // all-NaN logits (an unused row): keep the token in range
    out[(size_t)r * out_stride] = forced != nullptr ? forced[(size_t)r * forced_stride] : bi;
  }
}

// ------------------------------------------------------------------------------------------------- post
__global__ void k_post(PostArgs a) {
  const int r = blockIdx.x, k = threadIdx.x;
  if (a.adv_mask != nullptr && a.adv_mask[r] == 0) return;
  const int sl = a.rowmap ? a.rowmap[r] : r;
  const int off = a.offsets[sl];
  const int new_off = off + 1;
  const int pos = new_off % a.CT;
  int32_t* cache = a.tok_cache + (size_t)sl * a.Kq * a.CT;
  if (k < a.Kq) {
    int v;
    if (k == 0) {
      v = a.text_tok[r];
    } else {
      const int q = k - 1;
      v = a.use_depth ? a.audio_tok[(size_t)r * a.dep_q + q] : a.zero_tok;
      if (off < a.delays[k] + a.delay_steps) v = a.zero_tok;
    }
    cache[k * a.CT + pos] = v;
  }
  __syncthreads();
  if (k < a.Kq) {
    int idx = (new_off - a.max_delay + a.delays[k]) % a.CT;
    if (idx < 0) idx += a.CT;
    a.frame[(size_t)sl * a.Kq + k] = new_off <= a.max_delay ? a.ungen_tok : cache[k * a.CT + idx];
  }
  __syncthreads();
  if (k == 0) a.offsets[sl] = new_off;
}

// ------------------------------------------------------------------------------------------------- Mimi
__global__ void k_mimi_latent(const int32_t* __restrict__ frame, int frame_stride, int frame_off,
                              const float* __restrict__ table, const float* __restrict__ bias, int n_cb, int bins,
                              int dim, float* __restrict__ out) {
  const int r = blockIdx.x;
  __shared__ int codes[64];
  if (threadIdx.x < n_cb) {
    int c = frame[(size_t)r * frame_stride + frame_off + threadIdx.x];
    codes[threadIdx.x] = c < 0 ? 0 : c;
  }
  __syncthreads();
  for (int d = threadIdx.x; d < dim; d += blockDim.x) {
    float acc = bias[d];
    for (int k = 0; k < n_cb; ++k) acc += table[((size_t)k * bins + codes[k]) * dim + d];
    out[(size_t)r * dim + d] = acc;
  }
}

// block per (row, head), blockDim = D (64).  smem: q [T][D], scores [T][cap]
__global__ void k_mimi_attn(const float* __restrict__ qkv, const int32_t* __restrict__ moff,
                            const uint8_t* __restrict__ mask, int T, int H, int D, float max_period, int cap,
                            float* __restrict__ kc, float* __restrict__ vc, float* __restrict__ out) {
  extern __shared__ float smem[];
  __shared__ float sh[32];
  float* sq = smem;               // [T][D]
  float* ssc = smem + T * D;      // [T][cap]
  const int r = blockIdx.x, h = blockIdx.y, tid = threadIdx.x;
  const int HD = H * D;
  const int p0 = moff[r] * T;
  const int plast = p0 + T - 1;
  const bool wr = mask[r] != 0;
  const size_t cbase = ((size_t)r * H + h) * cap * D;
  for (int t = 0; t < T; ++t) {
    const float* base = qkv + ((size_t)r * T + t) * 3 * HD + h * D;
    if (tid < D / 2) {
      float c, s;
      rope_pair((float)(p0 + t), tid, D, max_period, c, s);
      const float qr = base[2 * tid], qi = base[2 * tid + 1];
      const float kr = base[HD + 2 * tid], ki = base[HD + 2 * tid + 1];
      sq[t * D + 2 * tid] = qr * c - qi * s;
      sq[t * D + 2 * tid + 1] = qr * s + qi * c;
      if (wr) {
        const size_t slot = cbase + (size_t)((p0 + t) % cap) * D;
        kc[slot + 2 * tid] = kr * c - ki * s;
        kc[slot + 2 * tid + 1] = kr * s + ki * c;
      }
    }
    if (wr) vc[cbase + (size_t)((p0 + t) % cap) * D + tid] = base[2 * HD + tid];
  }
  __syncthreads();
  const float scale = rsqrtf((float)D);
  for (int t = 0; t < T; ++t) {
    const int pt = p0 + t;
    float mx = -FLT_MAX;
    for (int sidx = tid; sidx < cap; sidx += blockDim.x) {
      const int P = plast - ((plast - sidx) % cap + cap) % cap;
      float sc = -FLT_MAX;
      if (P >= 0 && P <= pt && pt - P < cap) {
        const float* kp = kc + cbase + (size_t)sidx * D;
        float a = 0.f;
        for (int d = 0; d < D; ++d) a += sq[t * D + d] * kp[d];
        sc = a * scale;
      }
      ssc[t * cap + sidx] = sc;
      mx = fmaxf(mx, sc);
    }
    mx = block_max(mx, sh);
    float sum = 0.f;
    for (int sidx = tid; sidx < cap; sidx += blockDim.x) {
      const float sc = ssc[t * cap + sidx];
      const float e = sc == -FLT_MAX ? 0.f : expf(sc - mx);
      ssc[t * cap + sidx] = e;
      sum += e;
    }
    sum = block_sum(sum, sh);
    __syncthreads();
    // out[d] = sum_s p_s v[s][d]
    for (int d = tid; d < D; d += blockDim.x) {
      float a = 0.f;
      for (int sidx = 0; sidx < cap; ++sidx) {
        const float e = ssc[t * cap + sidx];
        if (e != 0.f) a += e * vc[cbase + (size_t)sidx * D + d];
      }
      out[((size_t)r * T + t) * HD + h * D + d] = a / sum;
    }
    __syncthreads();
  }
}

__global__ void k_advance_masked(int32_t* moff, const uint8_t* mask, int rows) {
  const int r = blockIdx.x * blockDim.x + threadIdx.x;
  if (r < rows && mask[r]) moff[r] += 1;
}

__global__ void k_gelu(float* x, size_t n) {
  for (size_t i = blockIdx.x * (size_t)blockDim.x + threadIdx.x; i < n; i += (size_t)gridDim.x * blockDim.x) {
    const float v = x[i];
    x[i] = 0.5f * v * (1.f + erff(v * 0.70710678118654752440f));
  }
}

__global__ void k_scale_residual(float* x, const float* y, const float* ls, size_t n, int dim) {
  for (size_t i = blockIdx.x * (size_t)blockDim.x + threadIdx.x; i < n; i += (size_t)gridDim.x * blockDim.x)
    x[i] = x[i] + ls[i % dim] * y[i];
}

__device__ __forceinline__ float elu(float x, float alpha) { return x > 0.f ? x : alpha * expm1f(x); }

__global__ void k_conv_prep(const float* in, const float* state, int P, int T, int C, int use_elu, float alpha,
                            float* xc, int rows) {
  const size_t per = (size_t)(P + T) * C, n = per * rows;
  for (size_t i = blockIdx.x * (size_t)blockDim.x + threadIdx.x; i < n; i += (size_t)gridDim.x * blockDim.x) {
    const size_t r = i / per, rem = i % per;
    const int t = (int)(rem / C), c = (int)(rem % C);
    float v;
    if (t < P) {
      v = state[(r * P + t) * C + c];
    } else {
      v = in[(r * T + (t - P)) * C + c];
      if (use_elu) v = elu(v, alpha);
    }
    xc[i] = v;
  }
}

__global__ void k_im2col(const float* xc, int P, int T, int C, int K, int dil, float* A, int rows) {
  const size_t per = (size_t)T * K * C, n = per * rows;
  for (size_t i = blockIdx.x * (size_t)blockDim.x + threadIdx.x; i < n; i += (size_t)gridDim.x * blockDim.x) {
    const size_t r = i / per, rem = i % per;
    const int t = (int)(rem / ((size_t)K * C));
    const int kc = (int)(rem % ((size_t)K * C));
    const int k = kc / C, c = kc % C;
    A[i] = xc[(r * (P + T) + t + k * dil) * C + c];
  }
}

__global__ void k_conv_state(const float* xc, int P, int T, int C, const uint8_t* mask, float* state, int rows) {
  const size_t per = (size_t)P * C, n = per * rows;
  for (size_t i = blockIdx.x * (size_t)blockDim.x + threadIdx.x; i < n; i += (size_t)gridDim.x * blockDim.x) {
    const size_t r = i / per, rem = i % per;
    if (!mask[r]) continue;
    const int t = (int)(rem / C), c = (int)(rem % C);
    state[i] = xc[(r * (P + T) + T + t) * C + c];
  }
}

__global__ void k_bias_init(float* y, const float* bias, const float* res, size_t n, int C) {
  for (size_t i = blockIdx.x * (size_t)blockDim.x + threadIdx.x; i < n; i += (size_t)gridDim.x * blockDim.x)
    y[i] = bias[i % C] + (res ? res[i] : 0.f);
}

__global__ void k_elu_copy(const float* x, float* y, size_t n, float alpha) {
  for (size_t i = blockIdx.x * (size_t)blockDim.x + threadIdx.x; i < n; i += (size_t)gridDim.x * blockDim.x)
    y[i] = elu(x[i], alpha);
}

// Z [rows][T][K][Cout]; output n in [0, T*S): taps k = n % S + j*S (j = 0..K/S-1) from input t = (n - k)/S.
__global__ void k_convtr_ola(const float* Z, const float* bias, int T, int K, int S, int Cout, float* partial,
                             const uint8_t* mask, float* y, int rows) {
  const int TS = T * S, PT = K - S;
  const size_t per = (size_t)TS * Cout, n = per * rows;
  for (size_t i = blockIdx.x * (size_t)blockDim.x + threadIdx.x; i < n; i += (size_t)gridDim.x * blockDim.x) {
    const size_t r = i / per, rem = i % per;
    const int o = (int)(rem / Cout), co = (int)(rem % Cout);
    const float* Zr = Z + r * (size_t)T * K * Cout;
    float acc = bias ? bias[co] : 0.f;
    for (int k = o % S; k < K; k += S) {
      const int t = (o - k) / S;
      if (o - k >= 0 && t < T) acc += Zr[((size_t)t * K + k) * Cout + co];
    }
    float* pr = partial + r * (size_t)PT * Cout;
    if (o < PT) acc += pr[(size_t)o * Cout + co];
    y[i] = acc;
    if (o < PT && mask[r]) {
      // new partial[o] = taps of output TS + o (no bias); TS >= PT so it does not read the old partial
      const int on = TS + o;
      float pn = 0.f;
      for (int k = on % S; k < K; k += S) {
        const int t = (on - k) / S;
        if (on - k >= 0 && t < T) pn += Zr[((size_t)t * K + k) * Cout + co];
      }
      pr[(size_t)o * Cout + co] = pn;
    }
  }
}

__global__ void k_zero_slots(float* base, size_t per_slot, const int32_t* slots, int n) {
  const size_t total = per_slot * n;
  for (size_t i = blockIdx.x * (size_t)blockDim.x + threadIdx.x; i < total; i += (size_t)gridDim.x * blockDim.x) {
    const int s = slots[i / per_slot];
    base[(size_t)s * per_slot + i % per_slot] = 0.f;
  }
}
__global__ void k_zero_slots_i32(int32_t* base, size_t per_slot, const int32_t* slots, int n, int32_t value) {
  const size_t total = per_slot * n;
  for (size_t i = blockIdx.x * (size_t)blockDim.x + threadIdx.x; i < total; i += (size_t)gridDim.x * blockDim.x) {
    const int s = slots[i / per_slot];
    base[(size_t)s * per_slot + i % per_slot] = value;
  }
}

template <int M>
__global__ void __launch_bounds__(256) k_gemv(const bf16* __restrict__ X, int ldx, const bf16* __restrict__ W, int N,
                                              int K, bf16* __restrict__ Y, int ldy, int accumulate) {
  extern __shared__ __align__(16) unsigned char gemv_smem[];
  bf16* xs = (bf16*)gemv_smem;  // [M][K]
  for (int i = threadIdx.x * 8; i < M * K; i += blockDim.x * 8) {
    const int m = i / K, k = i - m * K;
    *(uint4*)(xs + i) = *(const uint4*)(X + (size_t)m * ldx + k);
  }
  __syncthreads();
  const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, nw = blockDim.x >> 5;
  for (int n = blockIdx.x * nw + warp; n < N; n += gridDim.x * nw) {
    const bf16* wr = W + (size_t)n * K;
    float acc[M];
#pragma unroll
    for (int m = 0; m < M; ++m) acc[m] = 0.f;
    for (int k0 = lane * 8; k0 < K; k0 += 512) {
      uint4 wv[2];
      wv[0] = __ldg((const uint4*)(wr + k0));
      const bool two = k0 + 256 < K;
      if (two) wv[1] = __ldg((const uint4*)(wr + k0 + 256));
#pragma unroll
      for (int u = 0; u < 2; ++u) {
        if (u == 1 && !two) break;
        const int k = k0 + u * 256;
        const __nv_bfloat162* w2 = (const __nv_bfloat162*)&wv[u];
        float wf[8];
#pragma unroll
        for (int j = 0; j < 4; ++j) {
          const float2 f = __bfloat1622float2(w2[j]);
          wf[2 * j] = f.x;
          wf[2 * j + 1] = f.y;
        }
#pragma unroll
        for (int m = 0; m < M; ++m) {
          const uint4 xv = *(const uint4*)(xs + m * K + k);
          const __nv_bfloat162* x2 = (const __nv_bfloat162*)&xv;
          float a = acc[m];
#pragma unroll
          for (int j = 0; j < 4; ++j) {
            const float2 f = __bfloat1622float2(x2[j]);
            a = fmaf(wf[2 * j], f.x, a);
            a = fmaf(wf[2 * j + 1], f.y, a);
          }
          acc[m] = a;
        }
      }
    }
#pragma unroll
    for (int m = 0; m < M; ++m) acc[m] = warp_sum(acc[m]);
    if (lane == 0) {
#pragma unroll
      for (int m = 0; m < M; ++m) {
        float v = acc[m];
        if (accumulate) v += b2f(Y[(size_t)m * ldy + n]);
        Y[(size_t)m * ldy + n] = f2b(v);
      }
    }
  }
}

__global__ void k_reset_rows(RowResetArgs a, int32_t* offsets, int32_t* tok_cache, int per_slot_tok, int32_t ungen,
                             uint64_t* seeds, const bf16** vptr, int32_t* vlc) {
  const int i = blockIdx.x;
  if (i >= a.n) return;
  const int s = a.slot[i];
  for (int j = threadIdx.x; j < per_slot_tok; j += blockDim.x) tok_cache[(size_t)s * per_slot_tok + j] = ungen;
  if (threadIdx.x == 0) {
    offsets[s] = 0;
    seeds[s] = a.seed[i];
    vptr[s] = a.vptr[i];
    vlc[s] = a.vlc[i];
  }
}

__global__ void k_zero_multi(ZeroArgs a) {
  const int b = blockIdx.y;
  if (b >= a.n_bufs) return;
  const int64_t per = a.per_slot[b];
  const int64_t total = per * a.n_slots;
  for (int64_t i = blockIdx.x * (int64_t)blockDim.x + threadIdx.x; i < total; i += (int64_t)gridDim.x * blockDim.x) {
    const int s = a.slot[i / per];
    a.base[b][(int64_t)s * per + i % per] = 0.f;
  }
}

__global__ void k_fill_tail(int32_t* audio_tok, int stride, int from, int32_t value, int rows) {
  const int r = blockIdx.x;
  for (int j = from + threadIdx.x; j < stride; j += blockDim.x) audio_tok[(size_t)r * stride + j] = value;
}

__global__ void k_pcm_to_s16(const float* x, int16_t* y, size_t n) {
  for (size_t i = blockIdx.x * (size_t)blockDim.x + threadIdx.x; i < n; i += (size_t)gridDim.x * blockDim.x) {
    double v = rint((double)x[i] * 32768.0);
    v = v < -32768.0 ? -32768.0 : (v > 32767.0 ? 32767.0 : v);
    y[i] = (int16_t)v;
  }
}

inline int grid_for(size_t n, int threads = 256) {
  size_t g = (n + threads - 1) / threads;
  if (g > 4096) g = 4096;
  if (g < 1) g = 1;
  return (int)g;
}

}  // namespace

// ------------------------------------------------------------------------------------------------- launchers
void embed(const EmbedArgs& a, int rows, bf16* x, cudaStream_t s) { k_embed<<<rows, 256, 0, s>>>(a, x); }
void rmsnorm(const bf16* x, const float* alpha, float eps, bf16* y, int rows, int dim, cudaStream_t s) {
  k_rmsnorm<<<rows, 256, 0, s>>>(x, alpha, eps, y, dim);
}
void layernorm_bf16(const bf16* x, const float* w, const float* b, float eps, bf16* y, int rows, int dim,
                    cudaStream_t s) {
  k_layernorm_bf16<<<rows, 256, 0, s>>>(x, w, b, eps, y, dim);
}
void qkv_rope_store(const bf16* qkv, const int32_t* offsets, int H, int D, float max_period, int cap, bf16* q_out,
                    bf16* k_cache, bf16* v_cache, int rows, cudaStream_t s, const int32_t* ptab, int ppr,
                    const int32_t* rowmap) {
  k_qkv_rope_store<<<dim3(rows, H), D / 2, 0, s>>>(qkv, offsets, H, D, max_period, cap, q_out, k_cache, v_cache, ptab,
                                                   ppr, rowmap);
}
void attn_ring(const bf16* q, const bf16* k_cache, const bf16* v_cache, const int32_t* offsets, int H, int D, int cap,
               bf16* out, int rows, cudaStream_t s, const int32_t* ptab, int ppr, const int32_t* rowmap) {
  if (D == 128)
    k_attn_ring<4><<<dim3(rows, H), 256, 0, s>>>(q, k_cache, v_cache, offsets, H, cap, out, ptab, ppr, rowmap);
  else if (D == 64)
    k_attn_ring<2><<<dim3(rows, H), 256, 0, s>>>(q, k_cache, v_cache, offsets, H, cap, out, ptab, ppr, rowmap);
}
void attn_cross(const bf16* q, const bf16* const* kv_ptr, const int32_t* lc, int layer, int H, int D, bf16* out,
                int rows, cudaStream_t s, float* ws, const int32_t* rowmap) {
  constexpr int RT = 8;
  const int tiles = (rows + RT - 1) / RT;
  int ks = 1;
  if (ws != nullptr) ks = tiles <= 1 ? 8 : tiles <= 2 ? 4 : tiles <= 4 ? 2 : 1;
  if (D == 128)
    k_attn_cross<4, RT><<<dim3(H, tiles, ks), 256, 0, s>>>(q, kv_ptr, lc, layer, H, rows, out, ks, ws, rowmap);
  if (ks > 1) k_attn_combine<<<rows * H, D, 0, s>>>(ws, ks, D, out);
}
void dep_qkv_attn(const bf16* qkv, int H, int D, int kpos, int kcap, bf16* k_cache, bf16* v_cache, bf16* out,
                  int rows, cudaStream_t s) {
  if (D == 64 && kcap <= 32) {
    k_dep_attn2<<<rows * H, 64, 0, s>>>(qkv, H, kpos, kcap, k_cache, v_cache, out);
    return;
  }
  const int warps = rows * H;
  k_dep_qkv_attn<<<(warps + 3) / 4, 128, 0, s>>>(qkv, H, D, kpos, kcap, k_cache, v_cache, out, rows);
}
void silu_mul(const bf16* in, int hidden, bf16* out, int rows, cudaStream_t s) {
  k_silu_mul<<<grid_for((size_t)rows * hidden), 256, 0, s>>>(in, hidden, out, rows);
}
void dep_embed_add(bf16* h, const int32_t* tok, int tok_stride, const bf16* t1, const bf16* t2, int text_rows,
                   const bf16* table, int dim, int rows, cudaStream_t s) {
  k_dep_embed_add<<<rows, 256, 0, s>>>(h, tok, tok_stride, t1, t2, text_rows, table, dim);
}
void sample_topk(const bf16* logits, int V, int ld, int k, float temp, const uint64_t* seeds, const int32_t* ctr,
                 int sub, const int32_t* forced, int forced_stride, int32_t* out, int out_stride, int rows,
                 cudaStream_t s, const int32_t* rowmap) {
  const size_t smem = (size_t)V * sizeof(float);
  if (smem > 48 * 1024) cudaFuncSetAttribute(k_sample_topk, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)smem);
  k_sample_topk<<<rows, kSampThreads, smem, s>>>(logits, V, ld, k, temp, seeds, ctr, sub, forced, forced_stride, out,
                                                  out_stride, rowmap);
}
void post(const PostArgs& a, int rows, cudaStream_t s) { k_post<<<rows, 64, 0, s>>>(a); }

void mimi_latent(const int32_t* frame, int frame_stride, int frame_off, const float* table, const float* bias,
                 int n_cb, int bins, int dim, float* out, int rows, cudaStream_t s) {
  k_mimi_latent<<<rows, 256, 0, s>>>(frame, frame_stride, frame_off, table, bias, n_cb, bins, dim, out);
}
void layernorm_f32(const float* x, const float* w, const float* b, float eps, float* y, int n, int dim,
                   cudaStream_t s) {
  k_layernorm_f32<<<n, 128, 0, s>>>(x, w, b, eps, y, dim);
}
void mimi_attn(const float* qkv, const int32_t* moff, const uint8_t* mask, int T, int H, int D, float max_period,
               int cap, float* k_cache, float* v_cache, float* out, int rows, cudaStream_t s) {
  const size_t smem = (size_t)(T * D + T * cap) * sizeof(float);
  k_mimi_attn<<<dim3(rows, H), D, smem, s>>>(qkv, moff, mask, T, H, D, max_period, cap, k_cache, v_cache, out);
}
void mimi_advance(int32_t* moff, const uint8_t* mask, int rows, cudaStream_t s) {
  k_advance_masked<<<(rows + 63) / 64, 64, 0, s>>>(moff, mask, rows);
}
void gelu_erf(float* x, size_t n, cudaStream_t s) { k_gelu<<<grid_for(n), 256, 0, s>>>(x, n); }
void scale_residual(float* x, const float* y, const float* ls, size_t n, int dim, cudaStream_t s) {
  k_scale_residual<<<grid_for(n), 256, 0, s>>>(x, y, ls, n, dim);
}
void conv_prep(const float* in, const float* state, int P, int T, int C, int use_elu, float alpha, float* xc,
               int rows, cudaStream_t s) {
  k_conv_prep<<<grid_for((size_t)(P + T) * C * rows), 256, 0, s>>>(in, state, P, T, C, use_elu, alpha, xc, rows);
}
void im2col(const float* xc, int P, int T, int C, int K, int dil, float* A, int rows, cudaStream_t s) {
  k_im2col<<<grid_for((size_t)T * K * C * rows), 256, 0, s>>>(xc, P, T, C, K, dil, A, rows);
}
void conv_state(const float* xc, int P, int T, int C, const uint8_t* mask, float* state, int rows, cudaStream_t s) {
  if (P > 0) k_conv_state<<<grid_for((size_t)P * C * rows), 256, 0, s>>>(xc, P, T, C, mask, state, rows);
}
void bias_init(float* y, const float* bias, const float* res, size_t n, int C, cudaStream_t s) {
  k_bias_init<<<grid_for(n), 256, 0, s>>>(y, bias, res, n, C);
}
void elu_copy(const float* x, float* y, size_t n, float alpha, cudaStream_t s) {
  k_elu_copy<<<grid_for(n), 256, 0, s>>>(x, y, n, alpha);
}
void convtr_ola(const float* Z, const float* bias, int T, int K, int S, int Cout, float* partial, const uint8_t* mask,
                float* y, int rows, cudaStream_t s) {
  k_convtr_ola<<<grid_for((size_t)T * S * Cout * rows), 256, 0, s>>>(Z, bias, T, K, S, Cout, partial, mask, y, rows);
}
void zero_slots(float* base, size_t per_slot, const int32_t* slots, int n, cudaStream_t s) {
  if (n > 0) k_zero_slots<<<grid_for(per_slot * n), 256, 0, s>>>(base, per_slot, slots, n);
}
void zero_slots_i32(int32_t* base, size_t per_slot, const int32_t* slots, int n, int32_t value, cudaStream_t s) {
  if (n > 0) k_zero_slots_i32<<<grid_for(per_slot * n), 256, 0, s>>>(base, per_slot, slots, n, value);
}

bool gemv_bf16(const bf16* X, int ldx, int M, int K, const bf16* W, int N, bf16* Y, int ldy, bool accumulate,
               cudaStream_t s) {
  if (M < 1 || M > 4 || K % 256 != 0 || ldx % 8 != 0) return false;
  const size_t smem = (size_t)M * K * sizeof(bf16);
  if (smem > 48 * 1024) return false;
  int grid = (N + 7) / 8;
  if (grid > 512) grid = 512;
  switch (M) {
    case 1: k_gemv<1><<<grid, 256, smem, s>>>(X, ldx, W, N, K, Y, ldy, accumulate); break;
    case 2: k_gemv<2><<<grid, 256, smem, s>>>(X, ldx, W, N, K, Y, ldy, accumulate); break;
    case 3: k_gemv<3><<<grid, 256, smem, s>>>(X, ldx, W, N, K, Y, ldy, accumulate); break;
    default: k_gemv<4><<<grid, 256, smem, s>>>(X, ldx, W, N, K, Y, ldy, accumulate); break;
  }
  return true;
}

void reset_rows(const RowResetArgs& a, int32_t* offsets, int32_t* tok_cache, int per_slot_tok, int32_t ungen,
                uint64_t* seeds, const bf16** vptr, int32_t* vlc, cudaStream_t s) {
  if (a.n > 0) k_reset_rows<<<a.n, 128, 0, s>>>(a, offsets, tok_cache, per_slot_tok, ungen, seeds, vptr, vlc);
}
void zero_multi(const ZeroArgs& a, cudaStream_t s) {
  if (a.n_slots > 0 && a.n_bufs > 0) k_zero_multi<<<dim3(64, a.n_bufs), 256, 0, s>>>(a);
}
void fill_tail(int32_t* audio_tok, int stride, int from, int32_t value, int rows, cudaStream_t s) {
  k_fill_tail<<<rows, 32, 0, s>>>(audio_tok, stride, from, value, rows);
}
__global__ void k_fault() { *(volatile int*)nullptr = 1; }
void inject_fault(cudaStream_t s) { k_fault<<<1, 1, 0, s>>>(); }

void pcm_to_s16(const float* x, int16_t* y, size_t n, cudaStream_t s) {
  k_pcm_to_s16<<<grid_for(n), 256, 0, s>>>(x, y, n);
}

}  // namespace kyc

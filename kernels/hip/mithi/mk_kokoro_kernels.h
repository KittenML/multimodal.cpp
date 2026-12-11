// COPIED from multimodal/lane/kokoro-hip @ 43a38ca kernels/hip/kokoro/kk_kernels.h (the Kokoro lane owns the shared
// iSTFTNet decoder stage, plan 3.3; Mithi consumes it). Wrapped in namespace mk_kk so it can link next to the Kokoro
// plugin's copy. Changes vs the original: none in the kernels (namespace + include only). Replace with the shared stage
// once the Kokoro lane's decoder is merged.
// Kokoro-82M HIP kernels (fp32, X tier).
// Layout convention: activations are row-major (rows x C) "time-major" tensors. Several
// requests (segments) are packed along the row axis with >= KK_GAP zero rows between them,
// so a 'same'-padded conv over the packed tensor equals per-request zero padding as long as
// gap rows are zero. rmap[r] = {segment, local index} or {-1, 0} for gap rows.
// Every kernel that writes an activation also writes zeros to gap rows.
#pragma once
#include "mk_gpu.h"
#include <stdint.h>

#define KK_GAP 32
#define KK_PI_F 3.14159265358979323846f

namespace mk_kk {
enum { ACT_NONE = 0, ACT_LEAKY = 1, ACT_SNAKE = 2, ACT_GELU_NEW = 3 };

__device__ __forceinline__ float kk_sigmoid(float x) { return 1.f / (1.f + expf(-x)); }

__device__ __forceinline__ float kk_act(float y, int act, float slope, float alpha) {
  if (act == ACT_LEAKY) return y >= 0.f ? y : y * slope;
  if (act == ACT_SNAKE) { float s = sinf(alpha * y); return y + (1.f / alpha) * (s * s); }
  if (act == ACT_GELU_NEW) {
    // HF NewGELUActivation: 0.5*x*(1+tanh(sqrt(2/pi)*(x+0.044715*x^3)))
    return 0.5f * y * (1.f + tanhf(0.7978845608028654f * (y + 0.044715f * (y * y * y))));
  }
  return y;
}

// Block-wide sum over blockDim.x threads (blockDim.x <= 1024, power of two).
__device__ __forceinline__ float kk_block_sum(float v, float* sh) {
  int t = threadIdx.x;
  sh[t] = v;
  __syncthreads();
  for (int s = blockDim.x >> 1; s > 0; s >>= 1) {
    if (t < s) sh[t] += sh[t + s];
    __syncthreads();
  }
  float r = sh[0];
  __syncthreads();
  return r;
}

// ---------------- PL-BERT ----------------
// out[r, 0:128] = LN(wemb[tok] + temb + pemb[pos]) ; block 128
__global__ void k_bert_embed(const int* __restrict__ tok, const int2* __restrict__ rmap,
                             const float* __restrict__ wemb, const float* __restrict__ pemb,
                             const float* __restrict__ temb, const float* __restrict__ g,
                             const float* __restrict__ b, float* __restrict__ out) {
  __shared__ float sh[128];
  int r = blockIdx.x, c = threadIdx.x;
  int2 m = rmap[r];
  if (m.x < 0) { out[(size_t)r * 128 + c] = 0.f; return; }
  float v = (wemb[tok[r] * 128 + c] + temb[c]) + pemb[m.y * 128 + c];
  float mean = kk_block_sum(v, sh) / 128.f;
  float d = v - mean;
  float var = kk_block_sum(d * d, sh) / 128.f;
  out[(size_t)r * 128 + c] = d * rsqrtf(var + 1e-12f) * g[c] + b[c];
}

// out[r,:] = act(LN((x[r,:] + bias) + res[r,:]) * g + b). block 256, C <= 2048. In-place safe.
__global__ void k_layernorm(const float* x, int ldx, const float* __restrict__ bias, const float* res, int ldr,
                            const float* __restrict__ g, const float* __restrict__ b, float eps, int act, float slope,
                            float* out, int ldo, int C, const int2* __restrict__ rmap) {
  __shared__ float sh[256];
  int r = blockIdx.x, t = threadIdx.x;
  float v[8];
  int n = 0;
  bool gap = rmap[r].x < 0;
  float s = 0.f;
  for (int c = t; c < C; c += 256, ++n) {
    float a = x[(size_t)r * ldx + c];
    if (bias) a += bias[c];
    if (res) a += res[(size_t)r * ldr + c];
    v[n] = a;
    s += a;
  }
  float mean = kk_block_sum(s, sh) / (float)C;
  float q = 0.f;
  n = 0;
  for (int c = t; c < C; c += 256, ++n) { float d = v[n] - mean; q += d * d; }
  float var = kk_block_sum(q, sh) / (float)C;
  float rs = rsqrtf(var + eps);
  n = 0;
  for (int c = t; c < C; c += 256, ++n) {
    float y = (v[n] - mean) * rs;
    if (g) y = y * g[c] + b[c];
    out[(size_t)r * ldo + c] = gap ? 0.f : kk_act(y, act, slope, 1.f);
  }
}

// x[r, c] = act(x[r,c] + bias[c]) (gap rows -> 0)
__global__ void k_bias_act(float* x, int ld, int C, int rows, const float* __restrict__ bias, int act, float slope,
                           const int2* __restrict__ rmap) {
  size_t n = (size_t)rows * C;
  for (size_t i = blockIdx.x * (size_t)blockDim.x + threadIdx.x; i < n; i += (size_t)gridDim.x * blockDim.x) {
    int r = (int)(i / C), c = (int)(i % C);
    float* p = x + (size_t)r * ld + c;
    if (rmap[r].x < 0) { *p = 0.f; continue; }
    float y = *p;
    if (bias) y += bias[c];
    *p = kk_act(y, act, slope, 1.f);
  }
}

// Self-attention per segment and head (head_dim 64, 12 heads, hidden 768). qkv rows x 2304 (no bias).
// grid (nseg, 12, ceil(maxlen/64)), block 64.
__global__ __launch_bounds__(64) void k_attention(const float* __restrict__ qkv, const float* __restrict__ bqkv,
                                                  const int* __restrict__ seg_start, const int* __restrict__ seg_len,
                                                  float* __restrict__ ctx) {
  __shared__ float Ks[64][65];
  __shared__ float Vs[64][65];
  int s = blockIdx.x, h = blockIdx.y, t = threadIdx.x;
  int st = seg_start[s], L = seg_len[s];
  int qi = blockIdx.z * 64 + t;
  if (blockIdx.z * 64 >= L) return;
  bool act = qi < L;
  float q[64], acc[64];
  float mx = -INFINITY, l = 0.f;
  for (int d = 0; d < 64; ++d) {
    q[d] = act ? (qkv[(size_t)(st + qi) * 2304 + h * 64 + d] + bqkv[h * 64 + d]) : 0.f;
    acc[d] = 0.f;
  }
  for (int j0 = 0; j0 < L; j0 += 64) {
    int j = j0 + t;
    if (j < L) {
      const float* kr = qkv + (size_t)(st + j) * 2304 + 768 + h * 64;
      const float* vr = qkv + (size_t)(st + j) * 2304 + 1536 + h * 64;
      for (int d = 0; d < 64; ++d) { Ks[t][d] = kr[d] + bqkv[768 + h * 64 + d]; Vs[t][d] = vr[d] + bqkv[1536 + h * 64 + d]; }
    }
    __syncthreads();
    int jn = min(64, L - j0);
    if (act) {
      for (int jj = 0; jj < jn; ++jj) {
        float sc = 0.f;
        for (int d = 0; d < 64; ++d) sc += q[d] * Ks[jj][d];
        sc *= 0.125f;
        float nm = fmaxf(mx, sc);
        float corr = expf(mx - nm), p = expf(sc - nm);
        l = l * corr + p;
        for (int d = 0; d < 64; ++d) acc[d] = acc[d] * corr + p * Vs[jj][d];
        mx = nm;
      }
    }
    __syncthreads();
  }
  if (act)
    for (int d = 0; d < 64; ++d) ctx[(size_t)(st + qi) * 768 + h * 64 + d] = acc[d] / l;
}

// ---------------- LSTM (bidirectional, H = 256) ----------------
// G: rows x 2048 input projection (fwd gates 0..1023 | bwd 1024..2047, order i f g o), no bias.
// out[row, off + dir*256 + j] = h_t. grid (nseg, 2), block 256.
__global__ __launch_bounds__(256) void k_lstm(const float* __restrict__ G, const float* __restrict__ bias,
                                              const float* __restrict__ whhT_f, const float* __restrict__ whhT_b,
                                              const int* __restrict__ seg_start, const int* __restrict__ seg_len,
                                              float* __restrict__ out, int ldo, int off) {
  __shared__ float hs[256];
  int s = blockIdx.x, dir = blockIdx.y, j = threadIdx.x;
  const float* __restrict__ W = dir ? whhT_b : whhT_f;
  int st = seg_start[s], L = seg_len[s];
  float bi = bias[dir * 1024 + j], bf = bias[dir * 1024 + 256 + j], bg = bias[dir * 1024 + 512 + j],
        bo = bias[dir * 1024 + 768 + j];
  hs[j] = 0.f;
  float c = 0.f;
  __syncthreads();
  for (int step = 0; step < L; ++step) {
    int tt = dir ? (L - 1 - step) : step;
    size_t row = (size_t)st + tt;
    const float* g = G + row * 2048 + dir * 1024;
    float ai = g[j] + bi, af = g[256 + j] + bf, ag = g[512 + j] + bg, ao = g[768 + j] + bo;
#pragma unroll 8
    for (int k = 0; k < 256; ++k) {
      float hk = hs[k];
      const float* w = W + k * 1024;
      ai += w[j] * hk;
      af += w[256 + j] * hk;
      ag += w[512 + j] * hk;
      ao += w[768 + j] * hk;
    }
    float ig = kk_sigmoid(ai), fg = kk_sigmoid(af), gg = tanhf(ag), og = kk_sigmoid(ao);
    c = fg * c + ig * gg;
    float hn = og * tanhf(c);
    __syncthreads();
    hs[j] = hn;
    __syncthreads();
    out[row * ldo + off + dir * 256 + j] = hn;
  }
}

// AdaLayerNorm over 512 channels + style concat: out[r, 0:512] = (1+gamma)*LN(x) + beta ; out[r, 512:640] = style
// gb: per segment row of ldgb floats, gamma at gb_off, beta at gb_off+512. block 256.
__global__ void k_adaln_cat(const float* __restrict__ x, int ldx, const float* __restrict__ gb, int ldgb, int gb_off,
                            const float* __restrict__ style, int ldst, float* __restrict__ out,
                            const int2* __restrict__ rmap) {
  __shared__ float sh[256];
  int r = blockIdx.x, t = threadIdx.x;
  int2 m = rmap[r];
  float v0 = x[(size_t)r * ldx + t], v1 = x[(size_t)r * ldx + t + 256];
  float mean = kk_block_sum(v0 + v1, sh) / 512.f;
  float d0 = v0 - mean, d1 = v1 - mean;
  float var = kk_block_sum(d0 * d0 + d1 * d1, sh) / 512.f;
  float rs = rsqrtf(var + 1e-5f);
  float* o = out + (size_t)r * 640;
  if (m.x < 0) {
    o[t] = 0.f; o[t + 256] = 0.f;
    if (t < 128) o[512 + t] = 0.f;
    return;
  }
  const float* G = gb + (size_t)m.x * ldgb + gb_off;
  o[t] = (1.f + G[t]) * (d0 * rs) + G[512 + t];
  o[t + 256] = (1.f + G[t + 256]) * (d1 * rs) + G[512 + t + 256];
  if (t < 128) o[512 + t] = style[(size_t)m.x * ldst + t];
}

// x[r, 0:512] += bias ; x[r, 512:640] = style[seg] (ld 640)
__global__ void k_bias_style(float* x, const float* __restrict__ bias, const float* __restrict__ style, int ldst,
                             const int2* __restrict__ rmap) {
  int r = blockIdx.x;
  int2 m = rmap[r];
  for (int c = threadIdx.x; c < 640; c += blockDim.x) {
    float* p = x + (size_t)r * 640 + c;
    if (m.x < 0) { *p = 0.f; continue; }
    if (c < 512) *p += bias[c];
    else *p = style[(size_t)m.x * ldst + (c - 512)];
  }
}

// durations: proj rows x 50 (no bias) -> dur[r] = max(1, rint(sum sigmoid(p+b) / speed))
__global__ void k_duration(const float* __restrict__ proj, const float* __restrict__ b, const float* __restrict__ speed,
                           int* __restrict__ dur, const int2* __restrict__ rmap, int rows) {
  int r = blockIdx.x * blockDim.x + threadIdx.x;
  if (r >= rows) return;
  int2 m = rmap[r];
  if (m.x < 0) { dur[r] = 0; return; }
  float s = 0.f;
  for (int j = 0; j < 50; ++j) s += kk_sigmoid(proj[(size_t)r * 50 + j] + b[j]);
  float d = rintf(s / speed[m.x]);
  dur[r] = (int)fmaxf(d, 1.f);
}

// gather rows: dst[r, 0:C] = src[idx[r], 0:C] (idx < 0 -> 0)
__global__ void k_gather_rows(const float* __restrict__ src, int lds, const int* __restrict__ idx, float* __restrict__ dst,
                              int ldd, int C, int rows) {
  size_t n = (size_t)rows * C;
  for (size_t i = blockIdx.x * (size_t)blockDim.x + threadIdx.x; i < n; i += (size_t)gridDim.x * blockDim.x) {
    int r = (int)(i / C), c = (int)(i % C);
    int s = idx[r];
    dst[(size_t)r * ldd + c] = s < 0 ? 0.f : src[(size_t)s * lds + c];
  }
}

// embedding: dst[r, :] = emb[tok[r], :]
__global__ void k_embed(const int* __restrict__ tok, const float* __restrict__ emb, int C, float* __restrict__ dst,
                        const int2* __restrict__ rmap, int rows) {
  size_t n = (size_t)rows * C;
  for (size_t i = blockIdx.x * (size_t)blockDim.x + threadIdx.x; i < n; i += (size_t)gridDim.x * blockDim.x) {
    int r = (int)(i / C), c = (int)(i % C);
    dst[i] = rmap[r].x < 0 ? 0.f : emb[(size_t)tok[r] * C + c];
  }
}

// copy columns: dst[r, dc + c] = src[r, sc + c]
__global__ void k_copy_cols(float* __restrict__ dst, int ldd, int dc, const float* __restrict__ src, int lds, int sc,
                            int ncols, int rows) {
  size_t n = (size_t)rows * ncols;
  for (size_t i = blockIdx.x * (size_t)blockDim.x + threadIdx.x; i < n; i += (size_t)gridDim.x * blockDim.x) {
    int r = (int)(i / ncols), c = (int)(i % ncols);
    dst[(size_t)r * ldd + dc + c] = src[(size_t)r * lds + sc + c];
  }
}

// ---------------- InstanceNorm statistics (Welford, segment-aware) ----------------
// chunk list: chunk k covers rows [cbeg[k], cend[k]). part[k*C + c] = (n, mean, M2). grid (nchunks, ceil(C/64)), block (64,4)
__global__ void k_in_partial(const float* __restrict__ x, int ldx, int C, const int* __restrict__ cbeg,
                             const int* __restrict__ cend, float4* __restrict__ part) {
  __shared__ float sn[4][64], sm[4][64], sq[4][64];
  int k = blockIdx.x, cx = threadIdx.x, ry = threadIdx.y;
  int c = blockIdx.y * 64 + cx;
  float n = 0.f, mean = 0.f, m2 = 0.f;
  if (c < C) {
    for (int r = cbeg[k] + ry; r < cend[k]; r += 4) {
      float v = x[(size_t)r * ldx + c];
      n += 1.f;
      float d = v - mean;
      mean += d / n;
      m2 += d * (v - mean);
    }
  }
  sn[ry][cx] = n; sm[ry][cx] = mean; sq[ry][cx] = m2;
  __syncthreads();
  if (ry == 0 && c < C) {
    for (int j = 1; j < 4; ++j) {
      float nb = sn[j][cx];
      if (nb == 0.f) continue;
      float na = n, nab = na + nb, dl = sm[j][cx] - mean;
      mean += dl * (nb / nab);
      m2 += sq[j][cx] + dl * dl * (na * nb / nab);
      n = nab;
    }
    part[(size_t)k * C + c] = make_float4(n, mean, m2, 0.f);
  }
}

// stats[s*C + c] = (mean, rstd). grid (nseg, ceil(C/64)), block 64. Chunks of seg s: [sc0[s], sc1[s]).
__global__ void k_in_final(const float4* __restrict__ part, int C, const int* __restrict__ sc0, const int* __restrict__ sc1,
                           float eps, float2* __restrict__ stats) {
  int s = blockIdx.x, c = blockIdx.y * 64 + threadIdx.x;
  if (c >= C) return;
  float n = 0.f, mean = 0.f, m2 = 0.f;
  for (int k = sc0[s]; k < sc1[s]; ++k) {
    float4 p = part[(size_t)k * C + c];
    if (p.x == 0.f) continue;
    float na = n, nb = p.x, nab = na + nb, dl = p.y - mean;
    mean += dl * (nb / nab);
    m2 += p.z + dl * dl * (na * nb / nab);
    n = nab;
  }
  float var = m2 / n;
  stats[(size_t)s * C + c] = make_float2(mean, 1.f / sqrtf(var + eps));
}

// AdaIN apply + activation: y = act((1+gamma) * ((inw*(x-mean))*rstd + inb) + beta)
__global__ void k_adain_act(const float* __restrict__ x, int ldx, float* __restrict__ y, int ldy, int C, int rows,
                            const float2* __restrict__ stats, const float* __restrict__ inw, const float* __restrict__ inb,
                            const float* __restrict__ gb, int ldgb, int gb_off, int act, float slope,
                            const float* __restrict__ alpha, const int2* __restrict__ rmap) {
  size_t n = (size_t)rows * C;
  for (size_t i = blockIdx.x * (size_t)blockDim.x + threadIdx.x; i < n; i += (size_t)gridDim.x * blockDim.x) {
    int r = (int)(i / C), c = (int)(i % C);
    int s = rmap[r].x;
    if (s < 0) { y[(size_t)r * ldy + c] = 0.f; continue; }
    float2 st = stats[(size_t)s * C + c];
    float nv = (inw[c] * (x[(size_t)r * ldx + c] - st.x)) * st.y + inb[c];
    const float* G = gb + (size_t)s * ldgb + gb_off;
    float v = (1.f + G[c]) * nv + G[C + c];
    y[(size_t)r * ldy + c] = kk_act(v, act, slope, alpha ? alpha[c] : 1.f);
  }
}

// y = ((y + bias) + res) * scale ; gap -> 0. res may be null.
__global__ void k_epilogue(float* y, int ldy, int C, int rows, const float* __restrict__ bias, const float* res, int ldr,
                           float scale, const int2* __restrict__ rmap) {
  size_t n = (size_t)rows * C;
  for (size_t i = blockIdx.x * (size_t)blockDim.x + threadIdx.x; i < n; i += (size_t)gridDim.x * blockDim.x) {
    int r = (int)(i / C), c = (int)(i % C);
    float* p = y + (size_t)r * ldy + c;
    if (rmap[r].x < 0) { *p = 0.f; continue; }
    float v = *p;
    if (bias) v += bias[c];
    if (res) v += res[(size_t)r * ldr + c];
    *p = v * scale;
  }
}

// nearest x2 upsample: dst (domain 2L) <- src (domain L)
__global__ void k_upsample2(const float* __restrict__ src, const int* __restrict__ src_start, float* __restrict__ dst, int C,
                            int rows, const int2* __restrict__ rmap) {
  size_t n = (size_t)rows * C;
  for (size_t i = blockIdx.x * (size_t)blockDim.x + threadIdx.x; i < n; i += (size_t)gridDim.x * blockDim.x) {
    int r = (int)(i / C), c = (int)(i % C);
    int2 m = rmap[r];
    dst[i] = m.x < 0 ? 0.f : src[(size_t)(src_start[m.x] + m.y / 2) * C + c];
  }
}

// depthwise ConvTranspose1d(C, C, k3, s2, p1, op1, groups=C): dst (2L) <- src (L). w (C,3), b (C)
__global__ void k_dwconvT(const float* __restrict__ src, const int* __restrict__ src_start, const int* __restrict__ src_len,
                          const float* __restrict__ w, const float* __restrict__ b, float* __restrict__ dst, int C, int rows,
                          const int2* __restrict__ rmap) {
  size_t n = (size_t)rows * C;
  for (size_t i = blockIdx.x * (size_t)blockDim.x + threadIdx.x; i < n; i += (size_t)gridDim.x * blockDim.x) {
    int r = (int)(i / C), c = (int)(i % C);
    int2 m = rmap[r];
    if (m.x < 0) { dst[i] = 0.f; continue; }
    const float* s = src + (size_t)src_start[m.x] * C + c;
    int L = src_len[m.x], j = m.y;
    float v;
    if ((j & 1) == 0) v = s[(size_t)(j / 2) * C] * w[c * 3 + 1];
    else {
      int i0 = (j + 1) / 2, i1 = (j - 1) / 2;
      v = (i0 < L ? s[(size_t)i0 * C] * w[c * 3 + 0] : 0.f) + s[(size_t)i1 * C] * w[c * 3 + 2];
    }
    dst[i] = v + b[c];
  }
}

// Conv1d(1,1,k3,s2,p1) from domain 2L (1 channel, ld lds) to domain L, written into dst column dc (ld ldd)
__global__ void k_conv_s2(const float* __restrict__ src, int lds, const int* __restrict__ src_start, const int* __restrict__ src_len,
                          const float* __restrict__ w, const float* __restrict__ b, float* __restrict__ dst, int ldd, int dc,
                          int rows, const int2* __restrict__ rmap) {
  int r = blockIdx.x * blockDim.x + threadIdx.x;
  if (r >= rows) return;
  int2 m = rmap[r];
  if (m.x < 0) { dst[(size_t)r * ldd + dc] = 0.f; return; }
  int L = src_len[m.x];
  const float* s = src + (size_t)src_start[m.x] * lds;
  float v = 0.f;
  for (int k = 0; k < 3; ++k) {
    int j = 2 * m.y - 1 + k;
    if (j >= 0 && j < L) v += w[k] * s[(size_t)j * lds];
  }
  dst[(size_t)r * ldd + dc] = v + b[0];
}

// ---------------- Generator source (SineGen + l_linear + tanh) ----------------
// phase table per segment: P[(p_start[s] + d)*9 + h] = ((cumsum_d rad)*2)*pi*300, d in [0, 2F)
__global__ void k_src_phase(const float* __restrict__ f0, int ldf, const int* __restrict__ f0_start,
                            const int* __restrict__ f0_len, float* __restrict__ P, const int* __restrict__ p_start) {
  int s = blockIdx.x, h = threadIdx.x;
  if (h >= 9) return;
  int L = f0_len[s];
  float cs = 0.f;
  for (int d = 0; d < L; ++d) {
    float fn = f0[(size_t)(f0_start[s] + d) * ldf] * (float)(h + 1);
    float rad = fn / 24000.f;
    rad = rad - floorf(rad);
    cs += rad;
    P[(size_t)(p_start[s] + d) * 9 + h] = ((cs * 2.f) * KK_PI_F) * 300.f;
  }
}

__device__ __forceinline__ void kk_philox(uint32_t c0, uint32_t c1, uint32_t c2, uint32_t c3, uint32_t k0, uint32_t k1,
                                          uint32_t out[4]) {
  for (int i = 0; i < 10; ++i) {
    uint32_t hi0 = __umulhi(0xD2511F53u, c0), lo0 = 0xD2511F53u * c0;
    uint32_t hi1 = __umulhi(0xCD9E8D57u, c2), lo1 = 0xCD9E8D57u * c2;
    uint32_t n0 = hi1 ^ c1 ^ k0, n1 = lo1, n2 = hi0 ^ c3 ^ k1, n3 = lo0;
    c0 = n0; c1 = n1; c2 = n2; c3 = n3;
    k0 += 0x9E3779B9u; k1 += 0xBB67AE85u;
  }
  out[0] = c0; out[1] = c1; out[2] = c2; out[3] = c3;
}

// har[smp_start[s] + t] for t in [0, 600F). One thread per sample.
__global__ void k_source(const float* __restrict__ f0, int ldf, const int* __restrict__ f0_start, const int* __restrict__ f0_len,
                         const float* __restrict__ P, const int* __restrict__ p_start, const int* __restrict__ smp_start,
                         const int* __restrict__ smp_len, int nseg, const unsigned long long* __restrict__ seeds,
                         const float* __restrict__ ext_noise, const long long* __restrict__ ext_off,
                         const float* __restrict__ lw, const float* __restrict__ lb, float* __restrict__ har) {
  int s = blockIdx.y;
  int t = blockIdx.x * blockDim.x + threadIdx.x;
  if (s >= nseg || t >= smp_len[s]) return;
  int L2 = f0_len[s];
  int ni = min((int)floorf((float)t * (1.f / 300.f)), L2 - 1);
  float f0v = f0[(size_t)(f0_start[s] + ni) * ldf];
  float src = (1.f / 300.f) * ((float)t + 0.5f) - 0.5f;
  if (src < 0.f) src = 0.f;
  int i0 = (int)src;
  int ip = (i0 < L2 - 1) ? 1 : 0;
  float l1 = src - (float)i0, l0 = 1.f - l1;
  float uv = f0v > 10.f ? 1.f : 0.f;
  float namp = uv * 0.003f + ((1.f - uv) * 0.1f) / 3.f;
  float nz[12];
  if (ext_noise) {
    const float* e = ext_noise + ext_off[s] + (size_t)t * 9;
    for (int h = 0; h < 9; ++h) nz[h] = e[h];
  } else {
    unsigned long long sd = seeds[s];
    for (int q = 0; q < 3; ++q) {
      uint32_t o[4];
      kk_philox((uint32_t)t, (uint32_t)q, 0x4B4Bu, 0u, (uint32_t)sd, (uint32_t)(sd >> 32), o);
      for (int e2 = 0; e2 < 2; ++e2) {
        float u1 = ((float)(o[2 * e2] >> 8) + 1.f) * (1.f / 16777216.f);
        float u2 = (float)(o[2 * e2 + 1] >> 8) * (1.f / 16777216.f);
        float rr = sqrtf(-2.f * logf(u1));
        nz[q * 4 + e2 * 2] = rr * cosf(2.f * KK_PI_F * u2);
        nz[q * 4 + e2 * 2 + 1] = rr * sinf(2.f * KK_PI_F * u2);
      }
    }
  }
  const float* Ps = P + (size_t)p_start[s] * 9;
  float acc = 0.f;
  for (int h = 0; h < 9; ++h) {
    float ph = l0 * Ps[(size_t)i0 * 9 + h] + l1 * Ps[(size_t)(i0 + ip) * 9 + h];
    float sw = sinf(ph) * 0.1f;
    sw = sw * uv + namp * nz[h];
    acc += sw * lw[h];
  }
  har[(size_t)smp_start[s] + t] = tanhf(acc + lb[0]);
}

__constant__ float kk_cos20[11][20];
__constant__ float kk_sin20[11][20];
__constant__ float kk_hann20[20];

// STFT (n_fft 20, hop 5, hann, center, reflect). out (domain frames = L/5 + 1) x 22 = [mag 11 | phase 11]
__global__ void k_stft(const float* __restrict__ har, const int* __restrict__ smp_start, const int* __restrict__ smp_len,
                       float* __restrict__ out, int rows, const int2* __restrict__ rmap) {
  int r = blockIdx.x * blockDim.x + threadIdx.x;
  if (r >= rows) return;
  int2 m = rmap[r];
  float* o = out + (size_t)r * 22;
  if (m.x < 0) { for (int k = 0; k < 22; ++k) o[k] = 0.f; return; }
  const float* x = har + smp_start[m.x];
  int L = smp_len[m.x];
  float xn[20];
  for (int n = 0; n < 20; ++n) {
    int p = 5 * m.y + n - 10;
    if (p < 0) p = -p;
    if (p >= L) p = 2 * (L - 1) - p;
    xn[n] = x[p] * kk_hann20[n];
  }
  for (int k = 0; k < 11; ++k) {
    float re = 0.f, im = 0.f;
    for (int n = 0; n < 20; ++n) { re += xn[n] * kk_cos20[k][n]; im -= xn[n] * kk_sin20[k][n]; }
    o[k] = sqrtf(re * re + im * im);
    o[11 + k] = atan2f(im, re);
  }
}

// im2col for noise_convs[0]: Conv1d(22->256, k12, s6, p3). dst (domain 20F) x 264, col = k*22+ci
__global__ void k_im2col_nc0(const float* __restrict__ har22, const int* __restrict__ fr_start, const int* __restrict__ fr_len,
                             float* __restrict__ dst, int rows, const int2* __restrict__ rmap) {
  size_t n = (size_t)rows * 264;
  for (size_t i = blockIdx.x * (size_t)blockDim.x + threadIdx.x; i < n; i += (size_t)gridDim.x * blockDim.x) {
    int r = (int)(i / 264), q = (int)(i % 264);
    int2 m = rmap[r];
    if (m.x < 0) { dst[i] = 0.f; continue; }
    int k = q / 22, ci = q % 22;
    int j = 6 * m.y - 3 + k;
    dst[i] = (j >= 0 && j < fr_len[m.x]) ? har22[(size_t)(fr_start[m.x] + j) * 22 + ci] : 0.f;
  }
}

// ConvTranspose gather: Y rows_in x (K*C) (from GEMM); dst row (seg, j): sum_k Y[i, k*C + c] over j = i*S - P + k
// pad1: reflection pad (1,0) on output (dst idx m -> j = m==0 ? 1 : m-1). Then + bias + add[r].
__global__ void k_convT_gather(const float* __restrict__ Y, const int* __restrict__ in_start, const int* __restrict__ in_len,
                               int K, int S, int P, int C, const float* __restrict__ bias, const float* __restrict__ add,
                               int pad1, float* __restrict__ dst, int rows, const int2* __restrict__ rmap) {
  size_t n = (size_t)rows * C;
  for (size_t i = blockIdx.x * (size_t)blockDim.x + threadIdx.x; i < n; i += (size_t)gridDim.x * blockDim.x) {
    int r = (int)(i / C), c = (int)(i % C);
    int2 m = rmap[r];
    if (m.x < 0) { dst[i] = 0.f; continue; }
    int j = pad1 ? (m.y == 0 ? 1 : m.y - 1) : m.y;
    int Lin = in_len[m.x];
    const float* Ys = Y + (size_t)in_start[m.x] * K * C;
    float acc = 0.f;
    for (int k = (j + P) % S; k < K; k += S) {
      int ii = (j + P - k) / S;
      if (ii >= 0 && ii < Lin) acc += Ys[(size_t)ii * K * C + k * C + c];
    }
    float v = acc + bias[c];
    if (add) v += add[i];
    dst[i] = v;
  }
}

// xs accumulate: dst = a (copy) / dst += a
__global__ void k_axpy(float* __restrict__ dst, const float* __restrict__ a, size_t n, int mode) {
  for (size_t i = blockIdx.x * (size_t)blockDim.x + threadIdx.x; i < n; i += (size_t)gridDim.x * blockDim.x)
    dst[i] = mode == 0 ? a[i] : dst[i] + a[i];
}

// x = act(x / div) with gap zero
__global__ void k_scale_act(float* x, int C, int rows, float div, int act, float slope, const int2* __restrict__ rmap) {
  size_t n = (size_t)rows * C;
  for (size_t i = blockIdx.x * (size_t)blockDim.x + threadIdx.x; i < n; i += (size_t)gridDim.x * blockDim.x) {
    int r = (int)(i / C);
    x[i] = rmap[r].x < 0 ? 0.f : kk_act(x[i] / div, act, slope, 1.f);
  }
}

// conv_post output (frames x 22, bias included) -> complex spectrum (re 11 | im 11)
__global__ void k_spec(float* __restrict__ x, int rows) {
  int r = blockIdx.x * blockDim.x + threadIdx.x;
  if (r >= rows) return;
  float* p = x + (size_t)r * 22;
  float re[11], im[11];
  for (int k = 0; k < 11; ++k) {
    float mag = expf(p[k]);
    float ph = sinf(p[11 + k]);
    re[k] = mag * cosf(ph);
    im[k] = mag * sinf(ph);
  }
  for (int k = 0; k < 11; ++k) { p[k] = re[k]; p[11 + k] = im[k]; }
}

// iSTFT (n_fft 20, hop 5, hann, center): out[smp_start[s] + n], n in [0, 5*(frames-1))
__global__ void k_istft(const float* __restrict__ X, const int* __restrict__ fr_start, const int* __restrict__ fr_len,
                        const int* __restrict__ smp_start, const int* __restrict__ smp_len, int nseg, float* __restrict__ out) {
  int s = blockIdx.y;
  int t = blockIdx.x * blockDim.x + threadIdx.x;
  if (s >= nseg || t >= smp_len[s]) return;
  int N = fr_len[s];
  const float* Xs = X + (size_t)fr_start[s] * 22;
  int p = t + 10;
  int f1 = min(N - 1, p / 5);
  int f0 = max(0, (p - 19 + 4) / 5);
  float acc = 0.f, env = 0.f;
  for (int f = f0; f <= f1; ++f) {
    int m = p - 5 * f;
    const float* q = Xs + (size_t)f * 22;
    float v = q[0] + ((m & 1) ? -q[10] : q[10]);
    float sum = 0.f;
    for (int k = 1; k < 10; ++k) sum += q[k] * kk_cos20[k][m] - q[11 + k] * kk_sin20[k][m];
    v = (v + 2.f * sum) * (1.f / 20.f);
    float w = kk_hann20[m];
    acc += v * w;
    env += w * w;
  }
  out[(size_t)smp_start[s] + t] = env > 1e-11f ? acc / env : acc;
}

// ---------------- Direct (implicit-GEMM) conv1d, stride 1, 'same' padding, fp32 FFMA ----------------
// y[r, co] = sum_k sum_ci W[k, co, ci] * x[r + k*dil - pad, ci]   for rows r in [row0, row0 + nrows)
// One workgroup = 64 output rows x 64 output channels; 256 threads, 4x4 register tile each.
// The input halo tile (64 + 2*pad rows x 16 ci) is staged in LDS once per ci chunk and reused by all K taps,
// and the accumulator stays in registers across taps: no per-tap read-modify-write of y (rocBLAS per-tap path).
// Epilogue: y = (acc + bias) + res, gap rows -> 0. Requires pad <= KK_GAP and x gap rows == 0.
#define KK_CT_BM 64
#define KK_CT_BN 64
#define KK_CT_BK 16
#define KK_CT_HALO 64
__global__ __launch_bounds__(256) void k_conv_tile(const float* __restrict__ x, int Cin, const float* __restrict__ W, int Cout, int K,
                                                   int dil, int pad, int row0, int nrows, const float* __restrict__ bias,
                                                   const float* __restrict__ res, int ldr, float scale, float* __restrict__ y, int ldy,
                                                   const int2* __restrict__ rmap, int xrows) {
  __shared__ float Xs[KK_CT_BK][KK_CT_BM + KK_CT_HALO + 1];
  __shared__ float Ws[KK_CT_BK][KK_CT_BN + 4];
  const int tid = threadIdx.x;
  const int tr = tid >> 4, tc = tid & 15;
  const int rbase = row0 + blockIdx.x * KK_CT_BM;
  const int co0 = blockIdx.y * KK_CT_BN;
  const int H = KK_CT_BM + 2 * pad;
  float acc[4][4];
#pragma unroll
  for (int i = 0; i < 4; ++i)
#pragma unroll
    for (int j = 0; j < 4; ++j) acc[i][j] = 0.f;
  for (int ci0 = 0; ci0 < Cin; ci0 += KK_CT_BK) {
    __syncthreads();
    for (int idx = tid; idx < H * KK_CT_BK; idx += 256) {
      int ci = idx % KK_CT_BK, r = idx / KK_CT_BK;
      int g = rbase - pad + r;
      Xs[ci][r] = (ci0 + ci < Cin && g >= 0 && g < xrows) ? x[(size_t)g * Cin + ci0 + ci] : 0.f;
    }
    for (int k = 0; k < K; ++k) {
      __syncthreads();
      for (int idx = tid; idx < KK_CT_BN * KK_CT_BK; idx += 256) {
        int ci = idx % KK_CT_BK, co = idx / KK_CT_BK;
        Ws[ci][co] = (co0 + co < Cout && ci0 + ci < Cin) ? W[((size_t)k * Cout + co0 + co) * Cin + ci0 + ci] : 0.f;
      }
      __syncthreads();
      const int off = tr * 4 + k * dil;
#pragma unroll
      for (int ci = 0; ci < KK_CT_BK; ++ci) {
        float a0 = Xs[ci][off], a1 = Xs[ci][off + 1], a2 = Xs[ci][off + 2], a3 = Xs[ci][off + 3];
        float4 b = *reinterpret_cast<const float4*>(&Ws[ci][tc * 4]);
        acc[0][0] += a0 * b.x; acc[0][1] += a0 * b.y; acc[0][2] += a0 * b.z; acc[0][3] += a0 * b.w;
        acc[1][0] += a1 * b.x; acc[1][1] += a1 * b.y; acc[1][2] += a1 * b.z; acc[1][3] += a1 * b.w;
        acc[2][0] += a2 * b.x; acc[2][1] += a2 * b.y; acc[2][2] += a2 * b.z; acc[2][3] += a2 * b.w;
        acc[3][0] += a3 * b.x; acc[3][1] += a3 * b.y; acc[3][2] += a3 * b.z; acc[3][3] += a3 * b.w;
      }
    }
  }
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    int r = rbase + tr * 4 + i;
    if (r >= row0 + nrows) continue;
    bool gap = rmap[r].x < 0;
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      int co = co0 + tc * 4 + j;
      if (co >= Cout) continue;
      float v = acc[i][j];
      if (bias) v += bias[co];
      if (res) v += res[(size_t)r * ldr + co];
      y[(size_t)r * ldy + co] = gap ? 0.f : v * scale;
    }
  }
}

// ---------------- Conv1d v2: dilation-phase implicit GEMM with tap reuse in registers ----------------
// Output rows r = blk*128*d + p + d*m (phase p in [0,d), m in [0,128)) for one workgroup (grid.x = blocks*d, grid.y = Cout/64).
// In phase space a dilated conv is a dense conv: y[m] = sum_k W_k x_p[m + k] with x_p[j] = x[blk*128*d + p - pad + d*j].
// Each thread owns 8 consecutive phase rows x 4 output channels. Per ci it loads the 8+K-1 input values it needs ONCE into
// registers and reuses them for all K taps (K float4 weight loads), so LDS traffic per FMA is ~(7+2K)/(32K) instead of 5/16.
// W is pre-transposed to (K, Cin, Cout). Epilogue: y = ((acc + bias) + res) * scale, gap rows -> 0.
template <int K>
__global__ __launch_bounds__(256) void k_conv_v2(const float* __restrict__ x, int Cin, const float* __restrict__ WT, int Cout, int dil,
                                                 int pad, int rows, const float* __restrict__ bias, const float* __restrict__ res, int ldr,
                                                 float scale, float* __restrict__ y, const int2* __restrict__ rmap) {
  constexpr int BM = 128, BN = 64, BK = 8, HX = BM + K - 1;
  __shared__ float Xs[BK][HX + 1];
  __shared__ __align__(16) float Ws[K][BK][BN];
  const int tid = threadIdx.x, tr = tid >> 4, tc = tid & 15;
  const int blk = blockIdx.x / dil, p = blockIdx.x % dil;
  const int base = blk * BM * dil + p;  // output row of phase index 0
  const int co0 = blockIdx.y * BN;
  float acc[8][4];
#pragma unroll
  for (int i = 0; i < 8; ++i)
#pragma unroll
    for (int j = 0; j < 4; ++j) acc[i][j] = 0.f;
  for (int ci0 = 0; ci0 < Cin; ci0 += BK) {
    __syncthreads();
    for (int idx = tid; idx < HX * BK; idx += 256) {
      int ci = idx % BK, j = idx / BK;
      int g = base - pad + dil * j;
      Xs[ci][j] = (ci0 + ci < Cin && g >= 0 && g < rows) ? x[(size_t)g * Cin + ci0 + ci] : 0.f;
    }
    for (int idx = tid; idx < K * BK * BN; idx += 256) {
      int co = idx % BN, r = idx / BN, ci = r % BK, k = r / BK;
      Ws[k][ci][co] = (ci0 + ci < Cin && co0 + co < Cout) ? WT[((size_t)k * Cin + ci0 + ci) * Cout + co0 + co] : 0.f;
    }
    __syncthreads();
#pragma unroll 2
    for (int ci = 0; ci < BK; ++ci) {
      float a[8 + K - 1];
#pragma unroll
      for (int j = 0; j < 8 + K - 1; ++j) a[j] = Xs[ci][tr * 8 + j];
#pragma unroll
      for (int k = 0; k < K; ++k) {
        float4 b = *reinterpret_cast<const float4*>(&Ws[k][ci][tc * 4]);
#pragma unroll
        for (int i = 0; i < 8; ++i) {
          acc[i][0] += a[i + k] * b.x;
          acc[i][1] += a[i + k] * b.y;
          acc[i][2] += a[i + k] * b.z;
          acc[i][3] += a[i + k] * b.w;
        }
      }
    }
  }
#pragma unroll
  for (int i = 0; i < 8; ++i) {
    int r = base + dil * (tr * 8 + i);
    if (r >= rows) continue;
    bool gap = rmap[r].x < 0;
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      int co = co0 + tc * 4 + j;
      if (co >= Cout) continue;
      float v = acc[i][j];
      if (bias) v += bias[co];
      if (res) v += res[(size_t)r * ldr + co];
      y[(size_t)r * Cout + co] = gap ? 0.f : v * scale;
    }
  }
}

// ---------------- Batch-invariant fp32 GEMM (updated) ----------------
// Y[r*ldy + n] = sum_k X[r*ldx + k] * WT[k*N + n]   (WT = the PyTorch Linear weight W (N x K) transposed once at load)
// Batch invariance by construction: every output element is ONE fmaf chain over k = 0..K-1 in ascending order, owned
// by one thread. Nothing in that chain depends on M, on the row's position in the packed batch, or on the tile shape,
// so a request's bytes are the same alone or packed with 63 others (rocBLAS picks a different kernel per M, which
// is what broke the B = 1/16/64 gate in initial).
// Tiling: BM x BN outputs per 256-thread workgroup (16 x 16 threads); thread (ty, tx) owns rows {ty*4+i, ty*4+64+i}
// (or TM = BM/16 rows) and columns {tx*4+j, tx*4+64+j}. BK = 8, LDS double buffer, next tile prefetched in registers.
template <int BM, int BN, bool VEC>
__global__ __launch_bounds__(256) void k_gemm(const float* __restrict__ X, int ldx, const float* __restrict__ WT, int K, int N,
                                              float* __restrict__ Y, int ldy, int M) {
  constexpr int BK = 8;
  constexpr int TM = BM / 16, TN = BN / 16;      // 8x8 (128x128) or 2x4 (32x64)
  constexpr int AH = TM / 2 > 0 ? TM / 2 : 1;    // rows per half
  constexpr int BH = TN / 2;                     // cols per half
  constexpr int A_PER = BM * BK / 256;           // A elements loaded per thread per tile
  constexpr int B_PER = BN * BK / 256;
  __shared__ __align__(16) float As[2][BK][BM];
  __shared__ __align__(16) float Bs[2][BK][BN];
  const int tid = threadIdx.x, tx = tid & 15, ty = tid >> 4;
  const int m0 = blockIdx.x * BM, n0 = blockIdx.y * BN;
  float acc[TM][TN];
#pragma unroll
  for (int i = 0; i < TM; ++i)
#pragma unroll
    for (int j = 0; j < TN; ++j) acc[i][j] = 0.f;
  float ra[A_PER], rb[B_PER];
  // A tile (BM rows x BK k): thread loads A_PER consecutive k of one row (VEC: A_PER == 4 -> one float4)
  const int a_row = tid / (BK / A_PER), a_k = (tid % (BK / A_PER)) * A_PER;
  // B tile (BK k x BN cols): thread loads B_PER consecutive columns of one k row
  const int b_k = tid / (BN / B_PER), b_col = (tid % (BN / B_PER)) * B_PER;
  auto load = [&](int k0) {
    const int gr = m0 + a_row;
#pragma unroll
    for (int e = 0; e < A_PER; ++e) ra[e] = 0.f;
    if (gr < M) {
      const float* src = X + (size_t)gr * ldx + k0 + a_k;
      if (VEC && k0 + a_k + A_PER <= K) {
        if constexpr (A_PER == 4) {
          float4 v = *reinterpret_cast<const float4*>(src);
          ra[0] = v.x; ra[1] = v.y; ra[2] = v.z; ra[3] = v.w;
        } else {
#pragma unroll
          for (int e = 0; e < A_PER; ++e) ra[e] = src[e];
        }
      } else {
#pragma unroll
        for (int e = 0; e < A_PER; ++e) ra[e] = (k0 + a_k + e < K) ? src[e] : 0.f;
      }
    }
    const int gk = k0 + b_k;
#pragma unroll
    for (int e = 0; e < B_PER; ++e) rb[e] = 0.f;
    if (gk < K) {
      const float* src = WT + (size_t)gk * N + n0 + b_col;
      if (VEC && n0 + b_col + B_PER <= N) {
        if constexpr (B_PER == 4) {
          float4 v = *reinterpret_cast<const float4*>(src);
          rb[0] = v.x; rb[1] = v.y; rb[2] = v.z; rb[3] = v.w;
        } else {
#pragma unroll
          for (int e = 0; e < B_PER; ++e) rb[e] = src[e];
        }
      } else {
#pragma unroll
        for (int e = 0; e < B_PER; ++e) rb[e] = (n0 + b_col + e < N) ? src[e] : 0.f;
      }
    }
  };
  auto store = [&](int buf) {
#pragma unroll
    for (int e = 0; e < A_PER; ++e) As[buf][a_k + e][a_row] = ra[e];
#pragma unroll
    for (int e = 0; e < B_PER; ++e) Bs[buf][b_k][b_col + e] = rb[e];
  };
  load(0);
  store(0);
  __syncthreads();
  int buf = 0;
  for (int k0 = 0; k0 < K; k0 += BK) {
    const bool more = k0 + BK < K;
    if (more) load(k0 + BK);
#pragma unroll
    for (int kk = 0; kk < BK; ++kk) {
      float a[TM], b[TN];
#pragma unroll
      for (int i = 0; i < AH; ++i) {
        a[i] = As[buf][kk][ty * AH + i];
        if (TM > 1) a[AH + i] = As[buf][kk][BM / 2 + ty * AH + i];
      }
#pragma unroll
      for (int j = 0; j < BH; ++j) {
        b[j] = Bs[buf][kk][tx * BH + j];
        b[BH + j] = Bs[buf][kk][BN / 2 + tx * BH + j];
      }
#pragma unroll
      for (int i = 0; i < TM; ++i)
#pragma unroll
        for (int j = 0; j < TN; ++j) acc[i][j] = fmaf(a[i], b[j], acc[i][j]);
    }
    if (more) {
      store(buf ^ 1);
      __syncthreads();
      buf ^= 1;
    }
  }
#pragma unroll
  for (int i = 0; i < TM; ++i) {
    const int r = m0 + (i < AH ? ty * AH + i : BM / 2 + ty * AH + (i - AH));
    if (r >= M) continue;
#pragma unroll
    for (int j = 0; j < TN; ++j) {
      const int n = n0 + (j < BH ? tx * BH + j : BN / 2 + tx * BH + (j - BH));
      if (n < N) Y[(size_t)r * ldy + n] = acc[i][j];
    }
  }
}

}  // namespace mk_kk

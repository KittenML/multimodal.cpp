// IndicConformer (FastConformer 600M) HIP kernels, F32 class (FP32 math, no TF32/WMMA).
// Included by models/indic/hip/indic_engine.cpp (single translation unit, hipcc).
// Layout conventions: activations are row-major [rows][cols]; packed varlen batches concatenate the rows of
// every request with no padding; per-stage metadata maps a row to its request (rowreq) and gives each
// request's first row (off[r]) and row count (off[r+1]-off[r]).
#pragma once
#include <hip/hip_runtime.h>
#include <math.h>

namespace vci {

constexpr int kD = 1024, kH = 8, kDK = 128, kC = 256, kMel = 80, kWin = 400, kHop = 160, kFft = 512;

__device__ __forceinline__ float sigmoidf_(float x) { return 1.0f / (1.0f + expf(-x)); }

__device__ __forceinline__ float block_sum_256(float v, float* red) {
  // 256 threads = 8 waves of 32 (gfx11 wave32). Returns the sum to every thread.
  for (int o = 16; o > 0; o >>= 1) v += __shfl_xor(v, o, 32);
  const int w = threadIdx.x >> 5, l = threadIdx.x & 31;
  __syncthreads();
  if (l == 0) red[w] = v;
  __syncthreads();
  float s = 0.f;
#pragma unroll
  for (int i = 0; i < 8; ++i) s += red[i];
  return s;
}

// ------------------------------------------------------------------ frontend (vendor preprocessor.ts)
// F[f][k] = y[j] * win[k]; padded index p = fl*160 + 56 + k, j = p - 256 reflected into [0, L);
// y[j] = x[j] - 0.97 * x[j-1] (y[0] = x[0]); evaluated without FMA contraction like torch.mul/torch.sub.
__global__ __launch_bounds__(256) void fe_frames(const float* __restrict__ pcm, const int* __restrict__ rowreq,
    const int* __restrict__ s_off, const int* __restrict__ f_off, const float* __restrict__ win,
    float* __restrict__ F, int NF, float preemph) {
  const int f = blockIdx.x;
  if (f >= NF) return;
  const int r = rowreq[f];
  const int fl = f - f_off[r];
  const int L = s_off[r + 1] - s_off[r];
  const float* x = pcm + s_off[r];
  for (int k = threadIdx.x; k < kWin; k += 256) {
    int j = fl * kHop + 56 + k - 256;
    if (j < 0) j = -j;
    if (j >= L) j = 2 * (L - 1) - j;
    j = j < 0 ? 0 : (j >= L ? L - 1 : j);
    const float y = (j > 0) ? __fsub_rn(x[j], __fmul_rn(x[j - 1], preemph)) : x[j];
    F[(size_t)f * kWin + k] = __fmul_rn(y, win[k]);
  }
}

// S[f][0..256] = re, S[f][257..513] = im  ->  P[f][m] = |X|^2 (torch.abs then pow 2)
__global__ __launch_bounds__(256) void fe_power(const float* __restrict__ S, float* __restrict__ P, int NF) {
  const size_t i = (size_t)blockIdx.x * 256 + threadIdx.x;
  if (i >= (size_t)NF * 257) return;
  const size_t f = i / 257, m = i % 257;
  const float re = S[f * 514 + m], im = S[f * 514 + 257 + m];
  const float a = hypotf(re, im);
  P[i] = a * a;
}

// one block per (request, mel bin): log(x + guard), per-feature mean/std (Bessel), normalise; X0 is [NF][80]
__global__ __launch_bounds__(256) void fe_lognorm(float* __restrict__ X0, const int* __restrict__ f_off,
    int B, float guard, float std_eps) {
  __shared__ float red[8];
  const int r = blockIdx.x, m = blockIdx.y;
  if (r >= B) return;
  const int f0 = f_off[r], n = f_off[r + 1] - f0;
  float s = 0.f;
  for (int t = threadIdx.x; t < n; t += 256) {
    float v = logf(__fadd_rn(X0[(size_t)(f0 + t) * kMel + m], guard));
    X0[(size_t)(f0 + t) * kMel + m] = v;
    s += v;
  }
  const float mean = block_sum_256(s, red) / (float)n;
  float q = 0.f;
  for (int t = threadIdx.x; t < n; t += 256) {
    const float d = X0[(size_t)(f0 + t) * kMel + m] - mean;
    q += d * d;
  }
  float var = block_sum_256(q, red) / (float)(n - 1);
  var = fmaxf(var, 5.9604644775390625e-08f);
  const float den = sqrtf(var) + std_eps;
  for (int t = threadIdx.x; t < n; t += 256) {
    const size_t i = (size_t)(f0 + t) * kMel + m;
    X0[i] = (X0[i] - mean) / den;
  }
}

// ------------------------------------------------------------------ subsampling (dw_striding x8)
// conv.0: Conv2d(1->256, 3x3, s2, p1) + ReLU. in X0 [NF][80]; out A1 [N1][40][256] (channel last)
__global__ __launch_bounds__(256) void sub_conv0(const float* __restrict__ X0, const int* __restrict__ rowreq1,
    const int* __restrict__ off0, const int* __restrict__ off1, const float* __restrict__ w, const float* __restrict__ b,
    float* __restrict__ A1, int N1) {
  __shared__ float xs[3][82];
  const int n = blockIdx.x;
  if (n >= N1) return;
  const int r = rowreq1[n], t = n - off1[r], T0 = off0[r + 1] - off0[r];
  for (int i = threadIdx.x; i < 3 * 82; i += 256) {
    const int kh = i / 82, ff = i % 82 - 1, tt = 2 * t - 1 + kh;
    xs[kh][i % 82] = (tt >= 0 && tt < T0 && ff >= 0 && ff < kMel) ? X0[(size_t)(off0[r] + tt) * kMel + ff] : 0.f;
  }
  __syncthreads();
  const int c = threadIdx.x;
  float wc[9];
#pragma unroll
  for (int k = 0; k < 9; ++k) wc[k] = w[c * 9 + k];
  const float bc = b[c];
  for (int f = 0; f < 40; ++f) {
    float acc = 0.f;
#pragma unroll
    for (int kh = 0; kh < 3; ++kh)
#pragma unroll
      for (int kw = 0; kw < 3; ++kw) acc += wc[kh * 3 + kw] * xs[kh][2 * f + kw];
    acc += bc;
    A1[((size_t)n * 40 + f) * kC + c] = acc > 0.f ? acc : 0.f;
  }
}

// Fused conv.0 (1->256, 3x3 s2 p1, +bias, ReLU) and conv.2 (depthwise 3x3 s2 p1, +bias): the 256x40 conv.0 plane is
// recomputed per conv.2 tap (9 x 9 MACs per output) instead of materialising A1 [N1][40][256] (671 MB at 4096
// encoder frames). Same operation order per value as the unfused pair. in X0 [NF][80]; out A2a [N2][20][256].
__global__ __launch_bounds__(256) void sub_conv0_dw2(const float* __restrict__ X0, const int* __restrict__ rowreq2,
    const int* __restrict__ off0, const int* __restrict__ off1, const int* __restrict__ off2,
    const float* __restrict__ w0, const float* __restrict__ b0, const float* __restrict__ w2, const float* __restrict__ b2,
    float* __restrict__ A2a, int N2) {
  __shared__ float xs[7][82];
  const int n = blockIdx.x;
  if (n >= N2) return;
  const int r = rowreq2[n], t2 = n - off2[r], T0 = off0[r + 1] - off0[r], T1 = off1[r + 1] - off1[r];
  // conv.0 rows t1 = 2*t2-1 .. 2*t2+1 read X0 rows 2*t1-1 .. 2*t1+1 = 4*t2-3 .. 4*t2+3
  for (int i = threadIdx.x; i < 7 * 82; i += 256) {
    const int kr = i / 82, ff = i % 82 - 1, tt = 4 * t2 - 3 + kr;
    xs[kr][i % 82] = (tt >= 0 && tt < T0 && ff >= 0 && ff < kMel) ? X0[(size_t)(off0[r] + tt) * kMel + ff] : 0.f;
  }
  __syncthreads();
  const int c = threadIdx.x;
  float wc0[9], wc2[9];
#pragma unroll
  for (int k = 0; k < 9; ++k) { wc0[k] = w0[c * 9 + k]; wc2[k] = w2[c * 9 + k]; }
  const float bc0 = b0[c], bc2 = b2[c];
  for (int f2 = 0; f2 < 20; ++f2) {
    float acc = 0.f;
#pragma unroll
    for (int kh2 = 0; kh2 < 3; ++kh2) {
      const int t1 = 2 * t2 - 1 + kh2;
      if (t1 < 0 || t1 >= T1) continue;
#pragma unroll
      for (int kw2 = 0; kw2 < 3; ++kw2) {
        const int f1 = 2 * f2 - 1 + kw2;
        if (f1 < 0 || f1 >= 40) continue;
        float v = 0.f;
#pragma unroll
        for (int kh = 0; kh < 3; ++kh)
#pragma unroll
          for (int kw = 0; kw < 3; ++kw) v += wc0[kh * 3 + kw] * xs[2 * kh2 + kh][2 * f1 + kw];
        v += bc0;
        v = v > 0.f ? v : 0.f;
        acc += wc2[kh2 * 3 + kw2] * v;
      }
    }
    A2a[((size_t)n * 20 + f2) * kC + c] = acc + bc2;
  }
}

// depthwise Conv2d(256, 3x3, s2, p1, groups=256) + bias (no activation): in [Nin][Fin][256] -> out [Nout][Fin/2][256]
__global__ __launch_bounds__(256) void sub_dwconv(const float* __restrict__ A, const int* __restrict__ rowreq_o,
    const int* __restrict__ off_i, const int* __restrict__ off_o, const float* __restrict__ w, const float* __restrict__ b,
    float* __restrict__ O, int Nout, int Fin) {
  const int n = blockIdx.x;
  if (n >= Nout) return;
  const int r = rowreq_o[n], t = n - off_o[r], Ti = off_i[r + 1] - off_i[r], c = threadIdx.x, Fo = Fin / 2;
  float wc[9];
#pragma unroll
  for (int k = 0; k < 9; ++k) wc[k] = w[c * 9 + k];
  const float bc = b[c];
  for (int f = 0; f < Fo; ++f) {
    float acc = 0.f;
#pragma unroll
    for (int kh = 0; kh < 3; ++kh) {
      const int tt = 2 * t - 1 + kh;
      if (tt < 0 || tt >= Ti) continue;
#pragma unroll
      for (int kw = 0; kw < 3; ++kw) {
        const int ff = 2 * f - 1 + kw;
        if (ff < 0 || ff >= Fin) continue;
        acc += wc[kh * 3 + kw] * A[((size_t)(off_i[r] + tt) * Fin + ff) * kC + c];
      }
    }
    O[((size_t)n * Fo + f) * kC + c] = acc + bc;
  }
}

// y = relu(y + b[col]) for a [rows][256] matrix (pointwise conv epilogue)
__global__ __launch_bounds__(256) void bias_relu256(float* __restrict__ Y, const float* __restrict__ b, size_t rows) {
  const size_t i = (size_t)blockIdx.x * 256 + threadIdx.x;
  if (i >= rows * kC) return;
  const float v = Y[i] + b[i & (kC - 1)];
  Y[i] = v > 0.f ? v : 0.f;
}

// ------------------------------------------------------------------ encoder row kernels (1024 wide)
__device__ __forceinline__ void ln_row(float (&v)[4], const float* __restrict__ w, const float* __restrict__ b, float* red,
                                       float eps) {
  float s = v[0] + v[1] + v[2] + v[3];
  const float mean = block_sum_256(s, red) * (1.0f / kD);
  float q = 0.f;
#pragma unroll
  for (int i = 0; i < 4; ++i) { v[i] -= mean; q += v[i] * v[i]; }
  const float var = block_sum_256(q, red) * (1.0f / kD);
  const float den = sqrtf(var + eps);
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    const int c = threadIdx.x + 256 * i;
    v[i] = (v[i] / den) * w[c] + b[c];
  }
}

// x = scale * (y + b); xn = LN(x)  (subsampling output linear + xscale, then layer-0 norm_feed_forward1)
__global__ __launch_bounds__(256) void bias_scale_ln(const float* __restrict__ Y, const float* __restrict__ b, float scale,
    float* __restrict__ X, float* __restrict__ XN, const float* __restrict__ lw, const float* __restrict__ lb, int N, float eps) {
  __shared__ float red[8];
  const int n = blockIdx.x;
  if (n >= N) return;
  float v[4];
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    const int c = threadIdx.x + 256 * i;
    v[i] = (Y[(size_t)n * kD + c] + b[c]) * scale;
    X[(size_t)n * kD + c] = v[i];
  }
  ln_row(v, lw, lb, red, eps);
#pragma unroll
  for (int i = 0; i < 4; ++i) XN[(size_t)n * kD + threadIdx.x + 256 * i] = v[i];
}

// x += alpha * (o + b); xn = LN1(x); if (w2) { x = xn; xn = LN2(x) }  (residual + norm, optionally norm_out + next norm)
// O may hold `nsplit` split-K partial planes of `plane` floats each; they are summed in order 0..nsplit-1.
__global__ __launch_bounds__(256) void res_ln(float* __restrict__ X, const float* __restrict__ O, const float* __restrict__ b,
    float alpha, float* __restrict__ XN, const float* __restrict__ w1, const float* __restrict__ b1,
    const float* __restrict__ w2, const float* __restrict__ b2, int N, float eps, int nsplit, size_t plane) {
  __shared__ float red[8];
  const int n = blockIdx.x;
  if (n >= N) return;
  float v[4];
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    const int c = threadIdx.x + 256 * i;
    const size_t k = (size_t)n * kD + c;
    float o = O[k];
    for (int s = 1; s < nsplit; ++s) o += O[k + s * plane];
    v[i] = X[k] + (o + b[c]) * alpha;
  }
  if (w2 == nullptr) {
#pragma unroll
    for (int i = 0; i < 4; ++i) X[(size_t)n * kD + threadIdx.x + 256 * i] = v[i];
    ln_row(v, w1, b1, red, eps);
  } else {
    ln_row(v, w1, b1, red, eps);
#pragma unroll
    for (int i = 0; i < 4; ++i) X[(size_t)n * kD + threadIdx.x + 256 * i] = v[i];
    ln_row(v, w2, b2, red, eps);
  }
#pragma unroll
  for (int i = 0; i < 4; ++i) XN[(size_t)n * kD + threadIdx.x + 256 * i] = v[i];
}

// h = swish(h + b) on [rows][cols]
__global__ __launch_bounds__(256) void bias_swish(float* __restrict__ Hm, const float* __restrict__ b, size_t total, int cols) {
  const size_t i = (size_t)blockIdx.x * 256 + threadIdx.x;
  if (i >= total) return;
  const float v = Hm[i] + b[i % cols];
  Hm[i] = v * sigmoidf_(v);
}

// G [N][2048] (pointwise_conv1 without bias, GLU halves interleaved: col 2c = a_c, 2c+1 = g_c; bias likewise)
// -> U [N][1024] = (a + ba) * sigmoid(g + bg)
__global__ __launch_bounds__(256) void glu_bias(const float* __restrict__ G, const float* __restrict__ b, float* __restrict__ U, int N) {
  const size_t i = (size_t)blockIdx.x * 256 + threadIdx.x;
  if (i >= (size_t)N * kD) return;
  const size_t n = i / kD, c = i % kD;
  const float a = G[n * 2 * kD + 2 * c] + b[2 * c];
  const float g = G[n * 2 * kD + 2 * c + 1] + b[2 * c + 1];
  U[i] = a * sigmoidf_(g);
}

// depthwise Conv1d k9 p4 (BN folded) + Swish, per-request zero padding at sequence edges
__global__ __launch_bounds__(256) void dwconv9_swish(const float* __restrict__ U, const int* __restrict__ rowreq,
    const int* __restrict__ off, const float* __restrict__ w, const float* __restrict__ b, float* __restrict__ O, int N) {
  const int n = blockIdx.x;
  if (n >= N) return;
  const int r = rowreq[n], s = off[r], T = off[r + 1] - s, t = n - s;
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    const int c = threadIdx.x + 256 * i;
    float acc = 0.f;
#pragma unroll
    for (int k = 0; k < 9; ++k) {
      const int tt = t - 4 + k;
      if (tt >= 0 && tt < T) acc += w[c * 9 + k] * U[(size_t)(s + tt) * kD + c];
    }
    acc += b[c];
    O[(size_t)n * kD + c] = acc * sigmoidf_(acc);
  }
}

// ------------------------------------------------------------------ relative-position attention (flash style, FP32)
// tiles[i] = {first row of request, T, q0, 0}; PP = linear_pos(pe) for relative offsets, row (Tmax-1) + (j - i).
// score(i,j) = ((q_i+bq+u).(k_j+bk) + (q_i+bq+v).PP[(Tmax-1)+j-i]) / sqrt(128); softmax over j < T; out = sum p v / l.
constexpr int AQ = 16, AK = 32;
__global__ __launch_bounds__(256) void attn_relpos(const float* __restrict__ QKV, const float* __restrict__ bqkv,
    const float* __restrict__ pu, const float* __restrict__ pv, const float* __restrict__ PP, int Tmax,
    const int4* __restrict__ tiles, const int* __restrict__ ntiles, float* __restrict__ OUT) {
  __shared__ float Qu[AQ][kDK], Qv[AQ][kDK];
  __shared__ float KV[AK][kDK + 1];
  __shared__ float Ps[AQ + AK - 1][kDK + 1];
  __shared__ float Sp[AQ][AK + 1];
  if ((int)blockIdx.x >= *ntiles) return;
  const int4 tl = tiles[blockIdx.x];
  const int rs = tl.x, T = tl.y, q0 = tl.z, h = blockIdx.y, tid = threadIdx.x;
  const float* bq = bqkv + h * kDK;
  const float* bk = bqkv + kD + h * kDK;
  const float* bv = bqkv + 2 * kD + h * kDK;
  for (int i = tid; i < AQ * kDK; i += 256) {
    const int r = i / kDK, d = i % kDK, qi = q0 + r;
    const float q = (qi < T) ? QKV[(size_t)(rs + qi) * 3 * kD + h * kDK + d] + bq[d] : 0.f;
    Qu[r][d] = q + pu[h * kDK + d];
    Qv[r][d] = q + pv[h * kDK + d];
  }
  const int r = tid >> 4, cg = tid & 15;   // softmax/accumulate role: query row r, columns cg + 16*c
  float acc[8];
#pragma unroll
  for (int c = 0; c < 8; ++c) acc[c] = 0.f;
  float m_i = -INFINITY, l_i = 0.f;
  const float inv_scale = 11.313708305358887f;
  const int prow_max = 2 * Tmax - 2;
  for (int k0 = 0; k0 < T; k0 += AK) {
    __syncthreads();
    for (int i = tid; i < AK * kDK; i += 256) {
      const int j = i / kDK, d = i % kDK, kj = k0 + j;
      KV[j][d] = (kj < T) ? QKV[(size_t)(rs + kj) * 3 * kD + kD + h * kDK + d] + bk[d] : 0.f;
    }
    const int pbase = (Tmax - 1) + k0 - (q0 + AQ - 1);
    for (int i = tid; i < (AQ + AK - 1) * kDK; i += 256) {
      const int pr = i / kDK, d = i % kDK, g = pbase + pr;
      Ps[pr][d] = (g >= 0 && g <= prow_max) ? PP[(size_t)g * kD + h * kDK + d] : 0.f;
    }
    __syncthreads();
    // scores: thread -> (row r, keys 2*cg, 2*cg+1)
    float s2[2];
#pragma unroll
    for (int e = 0; e < 2; ++e) {
      const int j = 2 * cg + e, pr = j - r + (AQ - 1);
      float ac = 0.f, bd = 0.f;
#pragma unroll 8
      for (int d = 0; d < kDK; ++d) {
        ac += Qu[r][d] * KV[j][d];
        bd += Qv[r][d] * Ps[pr][d];
      }
      s2[e] = (k0 + j < T) ? (ac + bd) / inv_scale : -INFINITY;
    }
    float mx = fmaxf(s2[0], s2[1]);
#pragma unroll
    for (int o = 8; o > 0; o >>= 1) mx = fmaxf(mx, __shfl_xor(mx, o, 16));
    const float m_new = fmaxf(m_i, mx);
    const float p0 = expf(s2[0] - m_new), p1 = expf(s2[1] - m_new);
    float ps = p0 + p1;
#pragma unroll
    for (int o = 8; o > 0; o >>= 1) ps += __shfl_xor(ps, o, 16);
    const float alpha = expf(m_i - m_new);
    l_i = l_i * alpha + ps;
    m_i = m_new;
    Sp[r][2 * cg] = p0;
    Sp[r][2 * cg + 1] = p1;
    __syncthreads();
    for (int i = tid; i < AK * kDK; i += 256) {
      const int j = i / kDK, d = i % kDK, kj = k0 + j;
      KV[j][d] = (kj < T) ? QKV[(size_t)(rs + kj) * 3 * kD + 2 * kD + h * kDK + d] + bv[d] : 0.f;
    }
    __syncthreads();
#pragma unroll
    for (int c = 0; c < 8; ++c) acc[c] *= alpha;
    for (int j = 0; j < AK; ++j) {
      const float p = Sp[r][j];
#pragma unroll
      for (int c = 0; c < 8; ++c) acc[c] += p * KV[j][cg + 16 * c];
    }
  }
  const int qi = q0 + r;
  if (qi < T) {
#pragma unroll
    for (int c = 0; c < 8; ++c) OUT[(size_t)(rs + qi) * kD + h * kDK + cg + 16 * c] = acc[c] / l_i;
  }
}

// v2: same algorithm, tiles and reduction order per score as attn_relpos, but float4 global loads and float4 LDS
// reads (rows padded to 132 floats) to cut load/LDS instruction counts (b16 attribution: attention 20% of time).
__global__ __launch_bounds__(256) void attn_relpos_v2(const float* __restrict__ QKV, const float* __restrict__ bqkv,
    const float* __restrict__ pu, const float* __restrict__ pv, const float* __restrict__ PP, int Tmax,
    const int4* __restrict__ tiles, const int* __restrict__ ntiles, float* __restrict__ OUT) {
  constexpr int LD = kDK + 4;
  __shared__ __align__(16) float Qu[AQ][kDK];
  __shared__ __align__(16) float Qv[AQ][kDK];
  __shared__ __align__(16) float KV[AK][LD];
  __shared__ __align__(16) float Ps[AQ + AK - 1][LD];
  __shared__ float Sp[AQ][AK + 1];
  if ((int)blockIdx.x >= *ntiles) return;
  const int4 tl = tiles[blockIdx.x];
  const int rs = tl.x, T = tl.y, q0 = tl.z, h = blockIdx.y, tid = threadIdx.x;
  const float4* bq4 = reinterpret_cast<const float4*>(bqkv + h * kDK);
  const float4* bk4 = reinterpret_cast<const float4*>(bqkv + kD + h * kDK);
  const float4* bv4 = reinterpret_cast<const float4*>(bqkv + 2 * kD + h * kDK);
  const float4* pu4 = reinterpret_cast<const float4*>(pu + h * kDK);
  const float4* pv4 = reinterpret_cast<const float4*>(pv + h * kDK);
  constexpr int D4 = kDK / 4;
  for (int i = tid; i < AQ * D4; i += 256) {
    const int r = i / D4, d4 = i % D4, qi = q0 + r;
    float4 q = make_float4(0.f, 0.f, 0.f, 0.f);
    if (qi < T) {
      const float4 a = *reinterpret_cast<const float4*>(QKV + (size_t)(rs + qi) * 3 * kD + h * kDK + d4 * 4);
      const float4 b = bq4[d4];
      q = make_float4(a.x + b.x, a.y + b.y, a.z + b.z, a.w + b.w);
    }
    const float4 u = pu4[d4], v = pv4[d4];
    *reinterpret_cast<float4*>(&Qu[r][d4 * 4]) = make_float4(q.x + u.x, q.y + u.y, q.z + u.z, q.w + u.w);
    *reinterpret_cast<float4*>(&Qv[r][d4 * 4]) = make_float4(q.x + v.x, q.y + v.y, q.z + v.z, q.w + v.w);
  }
  const int r = tid >> 4, cg = tid & 15;
  float acc[8];
#pragma unroll
  for (int c = 0; c < 8; ++c) acc[c] = 0.f;
  float m_i = -INFINITY, l_i = 0.f;
  const float inv_scale = 11.313708305358887f;
  const int prow_max = 2 * Tmax - 2;
  for (int k0 = 0; k0 < T; k0 += AK) {
    __syncthreads();
    for (int i = tid; i < AK * D4; i += 256) {
      const int j = i / D4, d4 = i % D4, kj = k0 + j;
      float4 k = make_float4(0.f, 0.f, 0.f, 0.f);
      if (kj < T) {
        const float4 a = *reinterpret_cast<const float4*>(QKV + (size_t)(rs + kj) * 3 * kD + kD + h * kDK + d4 * 4);
        const float4 b = bk4[d4];
        k = make_float4(a.x + b.x, a.y + b.y, a.z + b.z, a.w + b.w);
      }
      *reinterpret_cast<float4*>(&KV[j][d4 * 4]) = k;
    }
    const int pbase = (Tmax - 1) + k0 - (q0 + AQ - 1);
    for (int i = tid; i < (AQ + AK - 1) * D4; i += 256) {
      const int pr = i / D4, d4 = i % D4, g = pbase + pr;
      *reinterpret_cast<float4*>(&Ps[pr][d4 * 4]) = (g >= 0 && g <= prow_max)
          ? *reinterpret_cast<const float4*>(PP + (size_t)g * kD + h * kDK + d4 * 4) : make_float4(0.f, 0.f, 0.f, 0.f);
    }
    __syncthreads();
    float s2[2];
#pragma unroll
    for (int e = 0; e < 2; ++e) {
      const int j = 2 * cg + e, pr = j - r + (AQ - 1);
      float ac = 0.f, bd = 0.f;
#pragma unroll 4
      for (int d = 0; d < kDK; d += 4) {
        const float4 qu = *reinterpret_cast<const float4*>(&Qu[r][d]);
        const float4 kk = *reinterpret_cast<const float4*>(&KV[j][d]);
        const float4 qv = *reinterpret_cast<const float4*>(&Qv[r][d]);
        const float4 pp = *reinterpret_cast<const float4*>(&Ps[pr][d]);
        ac += qu.x * kk.x; ac += qu.y * kk.y; ac += qu.z * kk.z; ac += qu.w * kk.w;
        bd += qv.x * pp.x; bd += qv.y * pp.y; bd += qv.z * pp.z; bd += qv.w * pp.w;
      }
      s2[e] = (k0 + j < T) ? (ac + bd) / inv_scale : -INFINITY;
    }
    float mx = fmaxf(s2[0], s2[1]);
#pragma unroll
    for (int o = 8; o > 0; o >>= 1) mx = fmaxf(mx, __shfl_xor(mx, o, 16));
    const float m_new = fmaxf(m_i, mx);
    const float p0 = expf(s2[0] - m_new), p1 = expf(s2[1] - m_new);
    float ps = p0 + p1;
#pragma unroll
    for (int o = 8; o > 0; o >>= 1) ps += __shfl_xor(ps, o, 16);
    const float alpha = expf(m_i - m_new);
    l_i = l_i * alpha + ps;
    m_i = m_new;
    Sp[r][2 * cg] = p0;
    Sp[r][2 * cg + 1] = p1;
    __syncthreads();
    for (int i = tid; i < AK * D4; i += 256) {
      const int j = i / D4, d4 = i % D4, kj = k0 + j;
      float4 v = make_float4(0.f, 0.f, 0.f, 0.f);
      if (kj < T) {
        const float4 a = *reinterpret_cast<const float4*>(QKV + (size_t)(rs + kj) * 3 * kD + 2 * kD + h * kDK + d4 * 4);
        const float4 b = bv4[d4];
        v = make_float4(a.x + b.x, a.y + b.y, a.z + b.z, a.w + b.w);
      }
      *reinterpret_cast<float4*>(&KV[j][d4 * 4]) = v;
    }
    __syncthreads();
#pragma unroll
    for (int c = 0; c < 8; ++c) acc[c] *= alpha;
    for (int j = 0; j < AK; ++j) {
      const float p = Sp[r][j];
#pragma unroll
      for (int c = 0; c < 8; ++c) acc[c] += p * KV[j][cg + 16 * c];
    }
  }
  const int qi = q0 + r;
  if (qi < T) {
#pragma unroll
    for (int c = 0; c < 8; ++c) OUT[(size_t)(rs + qi) * kD + h * kDK + cg + 16 * c] = acc[c] / l_i;
  }
}

// ------------------------------------------------------------------ CTC head argmax (first maximum, like torch.argmax)
__global__ __launch_bounds__(64) void ctc_argmax(const float* __restrict__ Lg, const float* __restrict__ b, int ncol,
                                                  int* __restrict__ ids, int N) {
  const int n = blockIdx.x;
  if (n >= N) return;
  float best = -INFINITY;
  int bi = 0x7fffffff;
  for (int j = threadIdx.x; j < ncol; j += 64) {
    const float v = Lg[(size_t)n * ncol + j] + b[j];
    if (v > best || (v == best && j < bi)) { best = v; bi = j; }
  }
  for (int o = 16; o > 0; o >>= 1) {
    const float ov = __shfl_xor(best, o, 32);
    const int oi = __shfl_xor(bi, o, 32);
    if (ov > best || (ov == best && oi < bi)) { best = ov; bi = oi; }
  }
  __shared__ float sb[2];
  __shared__ int si[2];
  if ((threadIdx.x & 31) == 0) { sb[threadIdx.x >> 5] = best; si[threadIdx.x >> 5] = bi; }
  __syncthreads();
  if (threadIdx.x == 0) {
    const bool second = sb[1] > sb[0] || (sb[1] == sb[0] && si[1] < si[0]);
    ids[n] = second ? si[1] : si[0];
  }
}

}  // namespace vci

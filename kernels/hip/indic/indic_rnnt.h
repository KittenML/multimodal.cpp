// IndicConformer greedy RNNT on HIP: exact vendor semantics, g-cached, batched.
// Port of the indic-cuda kernels (models/indic/cuda/mm_indic.cu @ 6db7897 on multimodal/lane/indic-cuda; same
// maths, same per-output reduction order) to HIP / wave32 (gfx1100): __shfl_xor_sync -> __shfl_xor(x, o, 32).
//
// Vendor semantics (model_onnx.py greedy loop): SOS = BLANK = 256 (local ids index rnnt.embed rows 0..256);
// 2-layer LSTM predictor (640, ONNX gate order i,o,f,c); joint = relu(joint_enc(f_t) + joint_pred(h)) @ post_lang;
// log_softmax + argmax; the predictor state advances only on an emission; at most 10 symbols per frame.
// State per row: t, symbols at t, last token, need_dec (predictor must run), done; h/c committed; hn/cn + g the
// candidate produced from `last`. While g is fixed a blank only advances t, so one joint launch scans up to W frames
// and stops at the first emission (exact; W = 1 is frame-at-a-time).
#pragma once

#include <hip/hip_runtime.h>

namespace vci {

constexpr int kRVocab = 257, kRBlank = 256, kLstm = 640, kRnntMaxSymbols = 10;

struct RnntRow {
  int t, sym, last, need_dec, done, T, row, nout, lang, pad0, pad1, pad2;
};

__device__ __forceinline__ float r_sigm(float x) { return 1.f / (1.f + expf(-x)); }

// layer-0 input table: tab[tok][4*640] = W0 @ embed[tok] + Wb0, tok in [0, 257)
__global__ __launch_bounds__(256) void rnnt_lstm_table(const float* __restrict__ embed, const float* __restrict__ W,
                                                       const float* __restrict__ Wb, float* __restrict__ tab) {
  const int warp = (blockIdx.x * blockDim.x + threadIdx.x) / 32, lane = threadIdx.x & 31;
  const int tok = warp / (4 * kLstm), gj = warp % (4 * kLstm);
  if (tok >= kRVocab) return;
  const float* x = embed + (size_t)tok * kLstm;
  float acc = 0.f;
  for (int k = lane; k < kLstm; k += 32) acc = fmaf(W[(size_t)gj * kLstm + k], x[k], acc);
  for (int o = 16; o > 0; o >>= 1) acc += __shfl_xor(acc, o, 32);
  if (lane == 0) tab[(size_t)tok * 4 * kLstm + gj] = acc + Wb[gj];
}

// One LSTM layer step for rows needing a predictor update: gates = x W^T + Wb + h R^T + Rb (layer 0: x W^T + Wb
// from the table). One wave per (hidden unit j, row b), j-major so the rows of unit j share weight rows in cache.
__global__ __launch_bounds__(256) void rnnt_lstm_step(const RnntRow* __restrict__ rows, int B, int layer,
                                                      const float* __restrict__ xin, int xstride,
                                                      const float* __restrict__ tab, const float* __restrict__ W,
                                                      const float* __restrict__ Wb, const float* __restrict__ R,
                                                      const float* __restrict__ Rb, const float* __restrict__ h,
                                                      const float* __restrict__ c, float* __restrict__ hn,
                                                      float* __restrict__ cn) {
  const int warp = (blockIdx.x * blockDim.x + threadIdx.x) / 32, lane = threadIdx.x & 31;
  const int j = warp / B, b = warp % B;
  if (j >= kLstm) return;
  const RnntRow r = rows[b];
  if (r.done || !r.need_dec) return;
  const float* hp = h + ((size_t)b * 2 + layer) * kLstm;
  float acc[4] = {0.f, 0.f, 0.f, 0.f};
  float accx[4] = {0.f, 0.f, 0.f, 0.f};
  const float* x = tab ? nullptr : xin + (size_t)b * xstride;
  for (int k = lane; k < kLstm; k += 32) {
    const float hv = hp[k];
    const float xv = x ? x[k] : 0.f;
#pragma unroll
    for (int g = 0; g < 4; ++g) {
      const size_t wr = (size_t)(g * kLstm + j) * kLstm + k;
      acc[g] = fmaf(R[wr], hv, acc[g]);
      if (x) accx[g] = fmaf(W[wr], xv, accx[g]);
    }
  }
#pragma unroll
  for (int g = 0; g < 4; ++g)
    for (int o = 16; o > 0; o >>= 1) {
      acc[g] += __shfl_xor(acc[g], o, 32);
      accx[g] += __shfl_xor(accx[g], o, 32);
    }
  if (lane == 0) {
    float pre[4];
#pragma unroll
    for (int g = 0; g < 4; ++g) {
      const int gj = g * kLstm + j;
      const float xw = tab ? tab[(size_t)r.last * 4 * kLstm + gj] : accx[g] + Wb[gj];
      pre[g] = xw + acc[g] + Rb[gj];
    }
    const float ig = r_sigm(pre[0]), og = r_sigm(pre[1]), fg = r_sigm(pre[2]), cc = tanhf(pre[3]);
    const size_t sidx = ((size_t)b * 2 + layer) * kLstm + j;
    const float cnew = fg * c[sidx] + ig * cc;
    cn[sidx] = cnew;
    hn[sidx] = og * tanhf(cnew);
  }
}

// g = joint_pred(hn[layer 1]) for rows needing a predictor update (W stored [in][out]).
__global__ __launch_bounds__(640) void rnnt_joint_pred(const RnntRow* __restrict__ rows, int B,
                                                       const float* __restrict__ hn, const float* __restrict__ W,
                                                       const float* __restrict__ bias, float* __restrict__ g) {
  const int b = blockIdx.x;
  const RnntRow r = rows[b];
  if (r.done || !r.need_dec) return;
  __shared__ float x[kLstm];
  for (int k = threadIdx.x; k < kLstm; k += blockDim.x) x[k] = hn[((size_t)b * 2 + 1) * kLstm + k];
  __syncthreads();
  for (int j = threadIdx.x; j < kLstm; j += blockDim.x) {
    float acc = 0.f;
    for (int k = 0; k < kLstm; ++k) acc = fmaf(x[k], W[(size_t)k * kLstm + j], acc);
    g[(size_t)b * kLstm + j] = acc + bias[j];
  }
}

// joint: z = relu(f[t] + g); logits = z @ Wpost[lang] + bpost[lang]; log_softmax argmax; state update.
// One block (256 threads = 8 waves) per row; scans up to W frames while g is fixed.
__global__ __launch_bounds__(256) void rnnt_joint_step(RnntRow* __restrict__ rows, int B, const float* __restrict__ F,
                                                       const float* __restrict__ g, const float* const* __restrict__ post_w,
                                                       const float* const* __restrict__ post_b, float* __restrict__ h,
                                                       float* __restrict__ c, const float* __restrict__ hn,
                                                       const float* __restrict__ cn, int* __restrict__ out_tokens,
                                                       int out_stride, int W) {
  const int b = blockIdx.x;
  __shared__ RnntRow r;
  __shared__ float gs[kLstm];
  __shared__ float z[kLstm];
  __shared__ float lg[kRVocab];
  __shared__ int sel;
  if (threadIdx.x == 0) r = rows[b];
  __syncthreads();
  if (r.done) return;
  const float* Wp = post_w[r.lang];
  const float* bp = post_b[r.lang];
  for (int k = threadIdx.x; k < kLstm; k += blockDim.x) gs[k] = g[(size_t)b * kLstm + k];
  for (int it = 0; it < W; ++it) {
    const float* f = F + (size_t)(r.row + r.t) * kLstm;
    __syncthreads();
    for (int k = threadIdx.x; k < kLstm; k += blockDim.x) z[k] = fmaxf(f[k] + gs[k], 0.f);
    __syncthreads();
    for (int j = threadIdx.x; j < kRVocab; j += blockDim.x) {
      float acc = 0.f;
      for (int k = 0; k < kLstm; ++k) acc = fmaf(z[k], Wp[(size_t)k * kRVocab + j], acc);
      lg[j] = acc + bp[j];
    }
    __syncthreads();
    if (threadIdx.x < 32) {
      const int lane = threadIdx.x;
      float mx = -INFINITY;
      for (int j = lane; j < kRVocab; j += 32) mx = fmaxf(mx, lg[j]);
      for (int o = 16; o > 0; o >>= 1) mx = fmaxf(mx, __shfl_xor(mx, o, 32));
      float s = 0.f;
      for (int j = lane; j < kRVocab; j += 32) s += expf(lg[j] - mx);
      for (int o = 16; o > 0; o >>= 1) s += __shfl_xor(s, o, 32);
      const float ls = logf(s);
      float best = -INFINITY;
      int bi = 0x7fffffff;
      for (int j = lane; j < kRVocab; j += 32) {
        const float y = (lg[j] - mx) - ls;
        if (y > best) { best = y; bi = j; }
      }
      for (int o = 16; o > 0; o >>= 1) {
        const float ob = __shfl_xor(best, o, 32);
        const int oi = __shfl_xor(bi, o, 32);
        if (ob > best || (ob == best && oi < bi)) { best = ob; bi = oi; }
      }
      if (lane == 0) sel = bi;
    }
    __syncthreads();
    const int tok = sel;
    const bool emit = tok != kRBlank;
    if (emit) {  // commit the candidate state produced together with g
      for (int k = threadIdx.x; k < 2 * kLstm; k += blockDim.x) {
        h[(size_t)b * 2 * kLstm + k] = hn[(size_t)b * 2 * kLstm + k];
        c[(size_t)b * 2 * kLstm + k] = cn[(size_t)b * 2 * kLstm + k];
      }
    }
    if (threadIdx.x == 0) {
      if (emit) {
        if (r.nout < out_stride) out_tokens[(size_t)b * out_stride + r.nout] = tok;
        r.nout++;
        r.last = tok;
        r.need_dec = 1;
        r.sym++;
        if (r.sym >= kRnntMaxSymbols) { r.t++; r.sym = 0; }
      } else {
        r.need_dec = 0;
        r.t++;
        r.sym = 0;
      }
      if (r.t >= r.T) r.done = 1;
    }
    __syncthreads();
    if (emit || r.done) break;
  }
  if (threadIdx.x == 0) rows[b] = r;
}

// out[c][r] = in[r][c] (R x C row-major in, C x R out)
__global__ __launch_bounds__(256) void rnnt_transpose(const float* __restrict__ in, float* __restrict__ out, int R, int C) {
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < R * C) out[(size_t)(i % C) * R + i / C] = in[i];
}

__global__ void rnnt_count_active(const RnntRow* __restrict__ rows, int B, int* __restrict__ active) {
  const int b = blockIdx.x * blockDim.x + threadIdx.x;
  if (b < B && !rows[b].done) atomicAdd(active, 1);
}

__global__ __launch_bounds__(256) void rnnt_add_bias640(float* __restrict__ X, const float* __restrict__ b, size_t n) {
  const size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (i < n) X[i] += b[i % kLstm];
}

}  // namespace vci

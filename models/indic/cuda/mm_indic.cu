// Multimodal.cpp IndicConformer 600M plugin, CUDA path.
//
// FastConformer encoder (dw-striding x8 subsampling, 24 layers, d=1024, 8 heads x 128, rel-pos MHSA,
// conv module k=9) + CTC head + greedy RNNT (g-cached), FP32 maths.
//   * Sequences are packed with no padding ("varlen"): row r of the activation matrix is one encoder
//     frame of one request; per-sequence boundaries are honoured by the depthwise convs, the
//     subsampling convs and attention, so each request computes exactly what it would compute alone.
//   * GEMMs: cuBLASLt (pinned autotuned algorithms). math_mode 0 = F32 (no TF32), 1 = T32 (TF32 tensor ops).
//   * linear_pos(pos_emb) does not depend on the input, only on T: it is precomputed once per layer
//     for |rel pos| < kTPre and sliced per sequence (exact rewrite of the same product).
//   * updated: weights from one safetensors pack (export_weights.py), the vendor log-mel front end as native
//     CUDA kernels + cuFFT (no TorchScript), per-request languages inside one batch (CTC heads per language
//     group, RNNT post-nets per row), and the vci_core_* C API used by the host engine (indic_engine.cc).
// Legacy C ABI (vci_create / vci_ctc / vci_rnnt / vci_encode: features in, token ids out) is kept for the
// Python parity tools (models/indic/python/mm_backend.py).

#include <cublasLt.h>
#include <cublas_v2.h>
#include <cuda_runtime.h>
#include <cufft.h>

#include <algorithm>
#include <array>
#include <cstdlib>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <map>
#include <mutex>
#include <sstream>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <vector>

#include "json_min.h"

#define CK(x)                                                                                       \
  do {                                                                                              \
    cudaError_t e_ = (x);                                                                           \
    if (e_ != cudaSuccess)                                                                          \
      throw std::runtime_error(std::string("CUDA error ") + cudaGetErrorString(e_) + " at " #x);    \
  } while (0)
#define CB(x)                                                                                       \
  do {                                                                                              \
    cublasStatus_t s_ = (x);                                                                        \
    if (s_ != CUBLAS_STATUS_SUCCESS)                                                                \
      throw std::runtime_error("cuBLAS status " + std::to_string((int)s_) + " at " #x);           \
  } while (0)

namespace {

constexpr int kD = 1024, kH = 8, kHD = 128, kFF = 4096, kLayers = 24, kC = 256;
constexpr int kTPre = 2048;              // precomputed rel-pos rows cover T <= kTPre frames (~163 s)
constexpr int kPosCenter = 5000;          // vendor table: 9999 rows, row r <-> position 4999 - r
constexpr int kVocab = 257, kBlank = 256;
constexpr int kLstm = 640, kRnntMaxSymbols = 10;

struct SeqMeta {
  int T0, L1, L2, L3;    // feature frames; frames after each stride-2 stage
  int off1, off2, off3;  // position offsets in the channel-major stage buffers (L*F units)
  int row;               // first encoder row (packed)
  const float* feat;     // [80][T0] device pointer (preprocessor output, feature-major)
};

__device__ __forceinline__ float sigm(float x) { return 1.f / (1.f + expf(-x)); }

// ---------------------------------------------------------------- subsampling (per sequence: grid.z)
// conv0: 1->256, 3x3, stride 2, pad 1 over (time, freq=80) + ReLU. Out [256][off1 + t*40 + f].
// features [80][T0] (feature-major, preprocessor layout) -> time-major [T0][80] at row offset
__global__ void k_feat_t(const SeqMeta* meta, const int* foff, float* ft) {
  const SeqMeta m = meta[blockIdx.z];
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= m.T0 * 80) return;
  int f = i / m.T0, t = i % m.T0;  // read coalesced along t
  ft[(size_t)(foff[blockIdx.z] + t) * 80 + f] = m.feat[i];
}

__global__ void k_conv0(const SeqMeta* meta, const int* foff, const float* ft, const float* w, const float* b,
                        float* out, int P1) {
  const SeqMeta m = meta[blockIdx.z];
  const float* in = ft + (size_t)foff[blockIdx.z] * 80;
  int p = blockIdx.x * blockDim.x + threadIdx.x;
  int c = blockIdx.y;
  if (p >= m.L1 * 40) return;
  int t = p / 40, f = p % 40;
  float acc = 0.f;
#pragma unroll
  for (int kh = 0; kh < 3; ++kh) {
    int ti = 2 * t - 1 + kh;
    if (ti < 0 || ti >= m.T0) continue;
#pragma unroll
    for (int kw = 0; kw < 3; ++kw) {
      int fi = 2 * f - 1 + kw;
      if (fi < 0 || fi >= 80) continue;
      acc = fmaf(w[c * 9 + kh * 3 + kw], in[ti * 80 + fi], acc);
    }
  }
  acc += b[c];
  out[(size_t)c * P1 + m.off1 + p] = fmaxf(acc, 0.f);
}

// depthwise 3x3 stride 2 pad 1 over [C][L_in][F_in] -> [C][L_out][F_out]; optional input bias+ReLU
// (the preceding 1x1 conv's bias and activation are applied on load).
__global__ void k_dw2d(const SeqMeta* meta, int stage, const float* in, int Pin, const float* in_bias,
                       const float* w, const float* b, float* out, int Pout) {
  const SeqMeta m = meta[blockIdx.z];
  int Lin = stage == 2 ? m.L1 : m.L2, Lout = stage == 2 ? m.L2 : m.L3;
  int Fin = stage == 2 ? 40 : 20, Fout = Fin / 2;
  int offin = stage == 2 ? m.off1 : m.off2, offout = stage == 2 ? m.off2 : m.off3;
  int p = blockIdx.x * blockDim.x + threadIdx.x;
  int c = blockIdx.y;
  if (p >= Lout * Fout) return;
  int t = p / Fout, f = p % Fout;
  const float* src = in + (size_t)c * Pin + offin;
  float ib = in_bias ? in_bias[c] : 0.f;
  float acc = 0.f;
#pragma unroll
  for (int kh = 0; kh < 3; ++kh) {
    int ti = 2 * t - 1 + kh;
    if (ti < 0 || ti >= Lin) continue;
#pragma unroll
    for (int kw = 0; kw < 3; ++kw) {
      int fi = 2 * f - 1 + kw;
      if (fi < 0 || fi >= Fin) continue;
      float x = src[ti * Fin + fi];
      if (in_bias) x = fmaxf(x + ib, 0.f);
      acc = fmaf(w[c * 9 + kh * 3 + kw], x, acc);
    }
  }
  out[(size_t)c * Pout + offout + p] = acc + b[c];
}

// [256][off3 + t*10 + f] (pre-bias pw output) -> Z[row + t][c*10 + f] = relu(y + b)
__global__ void k_flatten(const SeqMeta* meta, const float* y6, int P3, const float* b6, float* Z) {
  const SeqMeta m = meta[blockIdx.z];
  int idx = blockIdx.x * blockDim.x + threadIdx.x;  // over L3 * 2560
  if (idx >= m.L3 * 2560) return;
  int t = idx / 2560, j = idx % 2560, c = j / 10, f = j % 10;
  float v = y6[(size_t)c * P3 + m.off3 + t * 10 + f] + b6[c];
  Z[(size_t)(m.row + t) * 2560 + j] = fmaxf(v, 0.f);
}

// ---------------------------------------------------------------- row-wise kernels
__global__ void k_bias_scale(float* X, const float* Y, const float* b, float s, int N) {
  size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= (size_t)N * kD) return;
  X[i] = (Y[i] + b[i % kD]) * s;
}

// LayerNorm over 1024, one warp per row (32 values per lane). Mirrors the ONNX decomposition:
// mean, d = x - mean, var = mean(d^2), y = d / sqrt(var + eps) * w + b.
__global__ void k_layernorm(const float* X, float* Y, const float* w, const float* b, int N) {
  int row = blockIdx.x * (blockDim.x / 32) + threadIdx.x / 32;
  int lane = threadIdx.x & 31;
  if (row >= N) return;
  const float4* x4 = reinterpret_cast<const float4*>(X + (size_t)row * kD);
  float v[32];
#pragma unroll
  for (int i = 0; i < 8; ++i) {
    float4 q = x4[lane + 32 * i];
    v[4 * i] = q.x; v[4 * i + 1] = q.y; v[4 * i + 2] = q.z; v[4 * i + 3] = q.w;
  }
  float s = 0.f;
#pragma unroll
  for (int i = 0; i < 32; ++i) s += v[i];
#pragma unroll
  for (int o = 16; o > 0; o >>= 1) s += __shfl_xor_sync(0xffffffffu, s, o);
  float mean = s / (float)kD;
  float q2 = 0.f;
#pragma unroll
  for (int i = 0; i < 32; ++i) { v[i] -= mean; q2 = fmaf(v[i], v[i], q2); }
#pragma unroll
  for (int o = 16; o > 0; o >>= 1) q2 += __shfl_xor_sync(0xffffffffu, q2, o);
  float den = sqrtf(q2 / (float)kD + 1e-5f);
  float4* y4 = reinterpret_cast<float4*>(Y + (size_t)row * kD);
  const float4* w4 = reinterpret_cast<const float4*>(w);
  const float4* b4 = reinterpret_cast<const float4*>(b);
#pragma unroll
  for (int i = 0; i < 8; ++i) {
    int c = lane + 32 * i;
    float4 ww = w4[c], bb = b4[c], o;
    o.x = v[4 * i] / den * ww.x + bb.x;
    o.y = v[4 * i + 1] / den * ww.y + bb.y;
    o.z = v[4 * i + 2] / den * ww.z + bb.z;
    o.w = v[4 * i + 3] / den * ww.w + bb.w;
    y4[c] = o;
  }
}

__global__ void k_bias_swish(float* U, const float* b, int N, int W) {
  size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= (size_t)N * W) return;
  float u = U[i] + b[i % W];
  U[i] = u * sigm(u);
}

// X += (V + b) * s
__global__ void k_residual(float* X, const float* V, const float* b, float s, int N) {
  size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= (size_t)N * kD) return;
  float t = V[i] + b[i % kD];
  X[i] = X[i] + (s == 1.f ? t : t * s);
}

__global__ void k_qkv_split(const float* QKV, const float* bqkv, const float* u, const float* v,
                            float* Qu, float* Qv, float* K, float* V, int N) {
  size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= (size_t)N * kD) return;
  size_t n = i / kD;
  int c = i % kD;
  const float* r = QKV + n * 3 * kD;
  float q = r[c] + bqkv[c];
  Qu[i] = q + u[c];
  Qv[i] = q + v[c];
  K[i] = r[kD + c] + bqkv[kD + c];
  V[i] = r[2 * kD + c] + bqkv[2 * kD + c];
}

__global__ void k_glu(const float* G, const float* b, float* A, int N) {
  size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= (size_t)N * kD) return;
  size_t n = i / kD;
  int c = i % kD;
  float a = G[n * 2 * kD + c] + b[c];
  float g = G[n * 2 * kD + kD + c] + b[kD + c];
  A[i] = a * sigm(g);
}

// depthwise conv1d k=9 pad 4 per sequence (zero outside the sequence), + bias, Swish.
__global__ void k_dwconv_swish(const float* A, const float* w, const float* b, const int* row_lo,
                               const int* row_hi, float* Dout, int N) {
  size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= (size_t)N * kD) return;
  int n = i / kD, c = i % kD;
  int lo = row_lo[n], hi = row_hi[n];
  float acc = 0.f;
#pragma unroll
  for (int k = 0; k < 9; ++k) {
    int r = n + k - 4;
    if (r >= lo && r < hi) acc = fmaf(w[c * 9 + k], A[(size_t)r * kD + c], acc);
  }
  acc += b[c];
  Dout[i] = acc * sigm(acc);
}

// rel_shift + add + divide + softmax, in place into AC. One block per (h, i).
// score[i][j] = (AC[h][i][j] + BD[h][i][T-1-i+j]) / div
__global__ void k_relpos_softmax(float* AC, const float* BD, int T, float div) {
  int h = blockIdx.y, i = blockIdx.x;
  float* ac = AC + ((size_t)h * T + i) * T;
  const float* bd = BD + ((size_t)h * T + i) * (2 * T - 1) + (T - 1 - i);
  __shared__ float red[32];
  float mx = -INFINITY;
  for (int j = threadIdx.x; j < T; j += blockDim.x) {
    float s = (ac[j] + bd[j]) / div;
    ac[j] = s;
    mx = fmaxf(mx, s);
  }
  for (int o = 16; o > 0; o >>= 1) mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, o));
  if ((threadIdx.x & 31) == 0) red[threadIdx.x / 32] = mx;
  __syncthreads();
  if (threadIdx.x < 32) {
    float m2 = threadIdx.x < blockDim.x / 32 ? red[threadIdx.x] : -INFINITY;
    for (int o = 16; o > 0; o >>= 1) m2 = fmaxf(m2, __shfl_xor_sync(0xffffffffu, m2, o));
    if (threadIdx.x == 0) red[0] = m2;
  }
  __syncthreads();
  mx = red[0];
  __syncthreads();
  float sum = 0.f;
  for (int j = threadIdx.x; j < T; j += blockDim.x) {
    float e = expf(ac[j] - mx);
    ac[j] = e;
    sum += e;
  }
  for (int o = 16; o > 0; o >>= 1) sum += __shfl_xor_sync(0xffffffffu, sum, o);
  if ((threadIdx.x & 31) == 0) red[threadIdx.x / 32] = sum;
  __syncthreads();
  if (threadIdx.x < 32) {
    float s2 = threadIdx.x < blockDim.x / 32 ? red[threadIdx.x] : 0.f;
    for (int o = 16; o > 0; o >>= 1) s2 += __shfl_xor_sync(0xffffffffu, s2, o);
    if (threadIdx.x == 0) red[0] = s2;
  }
  __syncthreads();
  sum = red[0];
  for (int j = threadIdx.x; j < T; j += blockDim.x) ac[j] = ac[j] / sum;
}

// log_softmax + argmax (first maximum) over 257 logits, one warp per row: y = (x - max) - log(sum exp).
__global__ void k_logsoftmax_argmax(const float* L, const float* b, int N, int* out) {
  int row = blockIdx.x * (blockDim.x / 32) + threadIdx.x / 32;
  int lane = threadIdx.x & 31;
  if (row >= N) return;
  const float* x = L + (size_t)row * kVocab;
  float v[9];
  float mx = -INFINITY;
#pragma unroll
  for (int k = 0; k < 9; ++k) {
    int j = lane + 32 * k;
    v[k] = j < kVocab ? x[j] + (b ? b[j] : 0.f) : -INFINITY;
    mx = fmaxf(mx, v[k]);
  }
  for (int o = 16; o > 0; o >>= 1) mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, o));
  float s = 0.f;
#pragma unroll
  for (int k = 0; k < 9; ++k)
    if (lane + 32 * k < kVocab) s += expf(v[k] - mx);
  for (int o = 16; o > 0; o >>= 1) s += __shfl_xor_sync(0xffffffffu, s, o);
  float ls = logf(s);
  float best = -INFINITY;
  int bi = 0x7fffffff;
#pragma unroll
  for (int k = 0; k < 9; ++k) {
    int j = lane + 32 * k;
    if (j < kVocab) {
      float y = (v[k] - mx) - ls;
      if (y > best) { best = y; bi = j; }
    }
  }
  for (int o = 16; o > 0; o >>= 1) {
    float ob = __shfl_xor_sync(0xffffffffu, best, o);
    int oi = __shfl_xor_sync(0xffffffffu, bi, o);
    if (ob > best || (ob == best && oi < bi)) { best = ob; bi = oi; }
  }
  if (lane == 0) out[row] = bi;
}

// ---------------------------------------------------------------- RNNT (batched greedy, g-cached)
// State per sequence b: t (frame), sym (symbols emitted at this frame), last (token fed to the
// predictor), done; h/c [2][640] committed; g [640] = joint_pred(predictor output) cached for the
// committed state; hn/cn the candidate state produced together with g.
struct RnntRow {
  int t, sym, last, need_dec, done, T, row, nout;
};

// One LSTM layer step for rows needing a decoder update. gates = x W^T + Wb + h R^T + Rb (ONNX order
// i,o,f,c). Layer 0 uses the precomputed table tab[last token] = W0 embed + Wb0. One warp per
// (hidden unit j, row b), ordered j-major so the B warps of unit j reuse the same weight rows (L1/L2).
__global__ void k_lstm_step(const RnntRow* rows, int B, int layer, const float* xin, int xstride,
                            const float* tab, const float* W, const float* Wb, const float* R, const float* Rb,
                            const float* h, const float* c, float* hn, float* cn) {
  int warp = (blockIdx.x * blockDim.x + threadIdx.x) / 32, lane = threadIdx.x & 31;
  int j = warp / B, b = warp % B;
  if (j >= kLstm) return;
  const RnntRow r = rows[b];
  if (r.done || !r.need_dec) return;
  const float* hp = h + ((size_t)b * 2 + layer) * kLstm;
  float acc[4] = {0.f, 0.f, 0.f, 0.f};
  float accx[4] = {0.f, 0.f, 0.f, 0.f};
  const float* x = tab ? nullptr : xin + (size_t)b * xstride;
  for (int k = lane; k < kLstm; k += 32) {
    float hv = hp[k];
    float xv = x ? x[k] : 0.f;
#pragma unroll
    for (int g = 0; g < 4; ++g) {
      size_t wr = (size_t)(g * kLstm + j) * kLstm + k;
      acc[g] = fmaf(R[wr], hv, acc[g]);
      if (x) accx[g] = fmaf(W[wr], xv, accx[g]);
    }
  }
#pragma unroll
  for (int g = 0; g < 4; ++g)
    for (int o = 16; o > 0; o >>= 1) {
      acc[g] += __shfl_xor_sync(0xffffffffu, acc[g], o);
      accx[g] += __shfl_xor_sync(0xffffffffu, accx[g], o);
    }
  if (lane == 0) {
    float pre[4];
#pragma unroll
    for (int g = 0; g < 4; ++g) {
      int gj = g * kLstm + j;
      float xw = tab ? tab[(size_t)r.last * 4 * kLstm + gj] : accx[g] + Wb[gj];
      pre[g] = xw + acc[g] + Rb[gj];
    }
    float ig = sigm(pre[0]), og = sigm(pre[1]), fg = sigm(pre[2]), cc = tanhf(pre[3]);
    size_t sidx = ((size_t)b * 2 + layer) * kLstm + j;
    float cnew = fg * c[sidx] + ig * cc;
    cn[sidx] = cnew;
    hn[sidx] = og * tanhf(cnew);
  }
}

// g = joint_pred(hn[layer 1]) for rows needing a decoder update. Block per row, thread per output j
// (W stored [in][out], so consecutive threads read consecutive addresses).
__global__ void k_joint_pred(const RnntRow* rows, int B, const float* hn, const float* W, const float* bias,
                             float* g) {
  int b = blockIdx.x;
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

// g = joint_pred(hn[layer 1]), output-parallel over many blocks (grid: 640/64 x B, 64 threads): at batch 1 the
// one-block-per-row version above streams the 1.6 MB weight through a single SM. Each output keeps the same
// k-ascending fmaf chain, so g is bit-identical to k_joint_pred.
__global__ void k_joint_pred_par(const RnntRow* rows, int B, const float* hn, const float* W, const float* bias,
                                 float* g) {
  const int b = blockIdx.y;
  const RnntRow r = rows[b];
  if (r.done || !r.need_dec) return;
  __shared__ float x[kLstm];
  for (int k = threadIdx.x; k < kLstm; k += blockDim.x) x[k] = hn[((size_t)b * 2 + 1) * kLstm + k];
  __syncthreads();
  const int j = blockIdx.x * blockDim.x + threadIdx.x;
  if (j >= kLstm) return;
  float acc = 0.f;
  for (int k = 0; k < kLstm; ++k) acc = fmaf(x[k], W[(size_t)k * kLstm + j], acc);
  g[(size_t)b * kLstm + j] = acc + bias[j];
}

// Frame-parallel joint logits for the scan window (grid: 257/64 x W x B, 64 threads). While g is fixed, the logits
// of frames t .. t+W-1 do not depend on each other, so they are computed at once on many SMs instead of one frame
// after another inside one block; k_joint_select then walks them in order. Each logit is the same
// relu(f + g) . Wpost[:, j] k-ascending fmaf chain + bias as in k_joint_step, so tokens are bit-identical.
__global__ void k_joint_logits(const RnntRow* rows, int B, const float* F, const float* g,
                               const float* const* Wps, const float* const* bps, float* lgbuf, int W) {
  const int b = blockIdx.z, w = blockIdx.y;
  const RnntRow r = rows[b];
  if (r.done) return;
  const int t = r.t + w;
  if (t >= r.T) return;
  __shared__ float z[kLstm];
  const float* f = F + (size_t)(r.row + t) * kLstm;
  const float* gg = g + (size_t)b * kLstm;
  for (int k = threadIdx.x; k < kLstm; k += blockDim.x) z[k] = fmaxf(f[k] + gg[k], 0.f);
  __syncthreads();
  const int j = blockIdx.x * blockDim.x + threadIdx.x;
  if (j >= kVocab) return;
  const float* Wp = Wps[b];
  float acc = 0.f;
  for (int k = 0; k < kLstm; ++k) acc = fmaf(z[k], Wp[(size_t)k * kVocab + j], acc);
  lgbuf[((size_t)b * W + w) * kVocab + j] = acc + bps[b][j];
}

// Walks the window's logits in frame order: log_softmax argmax (torch tie rule), stop at the first emission,
// state update; the same logic as k_joint_step after its logit loop. One block per row.
__global__ void k_joint_select(RnntRow* rows, int B, const float* lgbuf, int W, float* h, float* c, const float* hn,
                               const float* cn, int* out_tokens, int out_stride) {
  const int b = blockIdx.x;
  __shared__ RnntRow r;
  __shared__ int sel;
  if (threadIdx.x == 0) r = rows[b];
  __syncthreads();
  if (r.done) return;
  for (int it = 0; it < W; ++it) {
    const float* lg = lgbuf + ((size_t)b * W + it) * kVocab;
    if (threadIdx.x < 32) {
      int lane = threadIdx.x;
      float mx = -INFINITY;
      for (int j = lane; j < kVocab; j += 32) mx = fmaxf(mx, lg[j]);
      for (int o = 16; o > 0; o >>= 1) mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, o));
      float s = 0.f;
      for (int j = lane; j < kVocab; j += 32) s += expf(lg[j] - mx);
      for (int o = 16; o > 0; o >>= 1) s += __shfl_xor_sync(0xffffffffu, s, o);
      float ls = logf(s), best = -INFINITY;
      int bi = 0x7fffffff;
      for (int j = lane; j < kVocab; j += 32) {
        float y = (lg[j] - mx) - ls;
        if (y > best) { best = y; bi = j; }
      }
      for (int o = 16; o > 0; o >>= 1) {
        float ob = __shfl_xor_sync(0xffffffffu, best, o);
        int oi = __shfl_xor_sync(0xffffffffu, bi, o);
        if (ob > best || (ob == best && oi < bi)) { best = ob; bi = oi; }
      }
      if (lane == 0) sel = bi;
    }
    __syncthreads();
    const int tok = sel;
    const bool emit = tok != kBlank;
    if (emit) {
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

// joint: z = relu(f[t] + g); logits = z @ Wpost + bpost; log_softmax argmax; state update.
// One block (256 threads) per row. Frame scan ("label looping" within one launch): while g is fixed
// (no emission yet), a blank only advances t and changes nothing else, so up to W consecutive frames
// are evaluated inside the kernel and it stops at the first emission. Exact: the same per-frame argmax
// sequence as the vendor loop; W = 1 is the one-frame-per-launch behaviour.
__global__ void k_joint_step(RnntRow* rows, int B, const float* F /*[Ntot][640]*/, const float* g,
                             const float* const* Wps /*[B] -> [640][257]*/, const float* const* bps, float* h,
                             float* c, const float* hn, const float* cn, int* out_tokens, int out_stride, int W) {
  int b = blockIdx.x;
  const float* Wp = Wps[b];  // this row's language post-net (rows of one batch may differ in language)
  const float* bp = bps[b];
  __shared__ RnntRow r;
  __shared__ float gs[kLstm];
  __shared__ float z[kLstm];
  __shared__ float lg[kVocab];
  __shared__ int sel;
  if (threadIdx.x == 0) r = rows[b];
  __syncthreads();
  if (r.done) return;
  for (int k = threadIdx.x; k < kLstm; k += blockDim.x) gs[k] = g[(size_t)b * kLstm + k];
  for (int it = 0; it < W; ++it) {
    const float* f = F + (size_t)(r.row + r.t) * kLstm;
    __syncthreads();
    for (int k = threadIdx.x; k < kLstm; k += blockDim.x) z[k] = fmaxf(f[k] + gs[k], 0.f);
    __syncthreads();
    for (int j = threadIdx.x; j < kVocab; j += blockDim.x) {
      float acc = 0.f;
      for (int k = 0; k < kLstm; ++k) acc = fmaf(z[k], Wp[(size_t)k * kVocab + j], acc);
      lg[j] = acc + bp[j];
    }
    __syncthreads();
    if (threadIdx.x < 32) {
      int lane = threadIdx.x;
      float mx = -INFINITY;
      for (int j = lane; j < kVocab; j += 32) mx = fmaxf(mx, lg[j]);
      for (int o = 16; o > 0; o >>= 1) mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, o));
      float s = 0.f;
      for (int j = lane; j < kVocab; j += 32) s += expf(lg[j] - mx);
      for (int o = 16; o > 0; o >>= 1) s += __shfl_xor_sync(0xffffffffu, s, o);
      float ls = logf(s), best = -INFINITY;
      int bi = 0x7fffffff;
      for (int j = lane; j < kVocab; j += 32) {
        float y = (lg[j] - mx) - ls;
        if (y > best) { best = y; bi = j; }
      }
      for (int o = 16; o > 0; o >>= 1) {
        float ob = __shfl_xor_sync(0xffffffffu, best, o);
        int oi = __shfl_xor_sync(0xffffffffu, bi, o);
        if (ob > best || (ob == best && oi < bi)) { best = ob; bi = oi; }
      }
      if (lane == 0) sel = bi;
    }
    __syncthreads();
    const int tok = sel;
    const bool emit = tok != kBlank;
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

__global__ void k_count_active(const RnntRow* rows, int B, int* active) {
  int b = blockIdx.x * blockDim.x + threadIdx.x;
  if (b < B && !rows[b].done) atomicAdd(active, 1);
}

// layer-0 input table: tab[tok][4*640] = W0 @ embed[tok] + Wb0 for tok in [0, 257)
__global__ void k_lstm_table(const float* embed, const float* W, const float* Wb, float* tab) {
  int warp = (blockIdx.x * blockDim.x + threadIdx.x) / 32, lane = threadIdx.x & 31;
  int tok = warp / (4 * kLstm), gj = warp % (4 * kLstm);
  if (tok >= kVocab) return;
  const float* x = embed + (size_t)tok * kLstm;
  float acc = 0.f;
  for (int k = lane; k < kLstm; k += 32) acc = fmaf(W[(size_t)gj * kLstm + k], x[k], acc);
  for (int o = 16; o > 0; o >>= 1) acc += __shfl_xor_sync(0xffffffffu, acc, o);
  if (lane == 0) tab[(size_t)tok * 4 * kLstm + gj] = acc + Wb[gj];
}


// ---------------------------------------------------------------- native log-mel front end (updated)
// The vendor TorchScript preprocessor (assets/preprocessor.ts), op for op: x = int16 / 32768; pre-emphasis
// y = cat(x[0], x[1:] - 0.97 x[:-1]); reflect pad 256 each side; torch.stft(n_fft 512, hop 160, win 400 symmetric
// Hann zero-padded to 512, center=False, onesided); |X| = sqrt(re^2 + im^2); power = |X|^2; mel = fb . power;
// log(mel + 2^-24); per-feature normalisation over the valid frames (unbiased std, clamp 2^-24, + 1e-5).
// Constants (window, mel matrix, preemph, guard, eps) come from the pack, exported from the TorchScript buffers.
// Float rounding mirrors torch's separate kernels (no FMA contraction in the elementwise steps); the FFT is cuFFT
// (as the TorchScript on CUDA) and the mel/normalisation sums are accumulated in double.
struct FeSeq {
  const float* pcm;  // device: this request's samples (float32, int16 / 32768)
  int n;             // samples
  int F;             // frames = n / hop + 1
  int foff;          // first frame (packed over the batch)
};

__global__ void k_fe_frames(const FeSeq* seqs, const float* window, float preemph, int hop, int nfft,
                            float* frames) {
  const FeSeq r = seqs[blockIdx.y];
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= r.F * nfft) return;
  int f = i / nfft, k = i - f * nfft;
  int j = f * hop + k - nfft / 2;  // index into the pre-emphasised signal before reflect padding
  if (j < 0) j = -j;
  if (j >= r.n) j = 2 * (r.n - 1) - j;
  float y = j == 0 ? r.pcm[0] : __fsub_rn(r.pcm[j], __fmul_rn(preemph, r.pcm[j - 1]));
  frames[(size_t)(r.foff + f) * nfft + k] = __fmul_rn(y, window[k]);
}

// One block per frame: power spectrum in shared memory, then one thread per mel band over the band's non-zero
// filter taps. Output is time-major ft[frame][n_mel] (the encoder's conv0 input layout).
__global__ void k_fe_mel(const float2* X, int nb, const float* fb, const int2* band, int nmel, float guard,
                         float* ft) {
  extern __shared__ float pw[];
  const float2* x = X + (size_t)blockIdx.x * nb;
  for (int k = threadIdx.x; k < nb; k += blockDim.x) {
    float2 v = x[k];
    // |X| as torch's complex abs (hypotf, ~correctly rounded): sqrt in double, one rounding to float
    float mag = (float)sqrt((double)v.x * (double)v.x + (double)v.y * (double)v.y);
    pw[k] = __fmul_rn(mag, mag);
  }
  __syncthreads();
  for (int m = threadIdx.x; m < nmel; m += blockDim.x) {
    int2 r = band[m];
    double s = 0.0;
    for (int k = r.x; k < r.y; ++k) s += (double)fb[(size_t)m * nb + k] * (double)pw[k];
    ft[(size_t)blockIdx.x * nmel + m] = (float)log((double)__fadd_rn((float)s, guard));
  }
}

// Per-feature normalisation: block (mel, request). mean and variance over the request's frames in double.
__global__ void k_fe_norm(const FeSeq* seqs, float* ft, int nmel, float eps, float var_min) {
  const FeSeq r = seqs[blockIdx.y];
  const int m = blockIdx.x;
  __shared__ double red[256];
  double s = 0.0;
  for (int t = threadIdx.x; t < r.F; t += blockDim.x) s += ft[(size_t)(r.foff + t) * nmel + m];
  red[threadIdx.x] = s;
  __syncthreads();
  for (int o = blockDim.x / 2; o > 0; o >>= 1) {
    if (threadIdx.x < o) red[threadIdx.x] += red[threadIdx.x + o];
    __syncthreads();
  }
  const float mean = (float)(red[0] / r.F);
  __syncthreads();
  double v = 0.0;
  for (int t = threadIdx.x; t < r.F; t += blockDim.x) {
    double d = (double)__fsub_rn(ft[(size_t)(r.foff + t) * nmel + m], mean);
    v += d * d;
  }
  red[threadIdx.x] = v;
  __syncthreads();
  for (int o = blockDim.x / 2; o > 0; o >>= 1) {
    if (threadIdx.x < o) red[threadIdx.x] += red[threadIdx.x + o];
    __syncthreads();
  }
  float var = r.F > 1 ? (float)(red[0] / (r.F - 1)) : 0.f;
  var = fmaxf(var, var_min);
  const float sd = __fadd_rn(__fsqrt_rn(var), eps);
  for (int t = threadIdx.x; t < r.F; t += blockDim.x) {
    float* p = ft + (size_t)(r.foff + t) * nmel + m;
    *p = __fdiv_rn(__fsub_rn(*p, mean), sd);
  }
}


// cuBLASLt GEMM with lazily autotuned, pinned algorithms.
// Row-major Y[N][M] = alpha * X[N][K] @ W[K][M] + beta * Y (+ bias[M]) is the column-major
// D(MxN) = alpha * W^T(MxK) . X^T(KxN) + beta * C (+ bias), with C = D = Y in place when beta != 0.
// Algorithms are chosen per (power-of-two bucket of N, M, K, epilogue) by timing the heuristic's
// candidates once, then pinned for the life of the process and optionally persisted to a file
// (VCI_ALGO_CACHE), so fresh processes reuse the same algorithm (same reduction order).
struct AlgoBox {
  cublasLtMatmulAlgo_t a;
};

struct LtGemm {
  cublasLtHandle_t h = nullptr;
  void* ws = nullptr;
  size_t wsz = 32u << 20;
  float* scratch = nullptr;
  size_t scratch_n = 0;
  cudaStream_t st = nullptr;
  int math = 0;
  std::map<std::array<int, 5>, cublasLtMatmulAlgo_t> cache;
  std::string cache_path;
  int tuned = 0;

  ~LtGemm() {
    if (scratch) cudaFree(scratch);
    if (ws) cudaFree(ws);
    if (h) cublasLtDestroy(h);
  }

  int search = 0;         // 0: time cuBLASLt's top-16 heuristic algorithms; 1: also every algo id x tile x split-K
  int fixed_bucket = 0;   // > 0: one algorithm per (M, K, epilogue) for every N (batch-invariant mode)
  int fallbacks = 0;      // pinned algorithm refused for an exact N -> heuristic top-1 used (counted)
  int bucket(int n) const {
    if (fixed_bucket > 0) return fixed_bucket;
    int b = 16;
    while (b < n) b *= 2;
    return b;
  }
  // Tune (if not cached) the algorithm for this key now, outside any request (load-time pre-tuning).
  void ensure(const float* X, int N, int K, const float* W, int M, const float* bias, float alpha, float beta) {
    std::array<int, 5> key{bucket(N), M, K, bias ? 1 : 0, beta != 0.f ? 1 : 0};
    if (cache.find(key) == cache.end()) tune(key, X, N, K, W, M, bias, alpha, beta);
  }

  // path: algorithm cache file prefix (options "algo_cache"); empty = $VCI_ALGO_CACHE, or no cache file.
  void init(cudaStream_t s, int m, const std::string& path) {
    st = s; math = m;
    if (cublasLtCreate(&h) != CUBLAS_STATUS_SUCCESS) throw std::runtime_error("cublasLtCreate");
    CK(cudaMalloc(&ws, wsz));
    const char* cp = !path.empty() ? path.c_str() : std::getenv("VCI_ALGO_CACHE");
    if (cp && *cp) {
      cache_path = std::string(cp) + (m ? ".tf32" : ".f32") + (fixed_bucket > 0 ? ".fixed" + std::to_string(fixed_bucket) : "") +
                   (search ? ".x" : "");
      std::ifstream f(cache_path, std::ios::binary);
      std::array<int, 5> k;
      cublasLtMatmulAlgo_t a;
      while (f.read(reinterpret_cast<char*>(k.data()), sizeof(k)) && f.read(reinterpret_cast<char*>(&a), sizeof(a)))
        cache[k] = a;
    }
  }

  void save() {
    if (cache_path.empty()) return;
    std::ofstream f(cache_path, std::ios::binary | std::ios::trunc);
    for (auto& kv : cache) {
      f.write(reinterpret_cast<const char*>(kv.first.data()), sizeof(kv.first));
      f.write(reinterpret_cast<const char*>(&kv.second), sizeof(kv.second));
    }
  }

  struct Descs {
    cublasLtMatmulDesc_t op = nullptr;
    cublasLtMatrixLayout_t a = nullptr, b = nullptr, c = nullptr;
    ~Descs() {
      if (op) cublasLtMatmulDescDestroy(op);
      if (a) cublasLtMatrixLayoutDestroy(a);
      if (b) cublasLtMatrixLayoutDestroy(b);
      if (c) cublasLtMatrixLayoutDestroy(c);
    }
  };

  void make(Descs& d, int N, int K, int M, const float* bias) {
    CB(cublasLtMatmulDescCreate(&d.op, math ? CUBLAS_COMPUTE_32F_FAST_TF32 : CUBLAS_COMPUTE_32F, CUDA_R_32F));
    cublasOperation_t nn = CUBLAS_OP_N;
    CB(cublasLtMatmulDescSetAttribute(d.op, CUBLASLT_MATMUL_DESC_TRANSA, &nn, sizeof(nn)));
    CB(cublasLtMatmulDescSetAttribute(d.op, CUBLASLT_MATMUL_DESC_TRANSB, &nn, sizeof(nn)));
    if (bias) {
      cublasLtEpilogue_t e = CUBLASLT_EPILOGUE_BIAS;
      CB(cublasLtMatmulDescSetAttribute(d.op, CUBLASLT_MATMUL_DESC_EPILOGUE, &e, sizeof(e)));
      CB(cublasLtMatmulDescSetAttribute(d.op, CUBLASLT_MATMUL_DESC_BIAS_POINTER, &bias, sizeof(bias)));
    }
    CB(cublasLtMatrixLayoutCreate(&d.a, CUDA_R_32F, M, K, M));
    CB(cublasLtMatrixLayoutCreate(&d.b, CUDA_R_32F, K, N, K));
    CB(cublasLtMatrixLayoutCreate(&d.c, CUDA_R_32F, M, N, M));
  }

  void run(const float* X, int N, int K, const float* W, int M, float* Y, float alpha, float beta,
           const float* bias) {
    std::array<int, 5> key{bucket(N), M, K, bias ? 1 : 0, beta != 0.f ? 1 : 0};
    auto it = cache.find(key);
    if (it == cache.end()) { tune(key, X, N, K, W, M, bias, alpha, beta); it = cache.find(key); }
    Descs d;
    make(d, N, K, M, bias);
    cublasStatus_t s = cublasLtMatmul(h, d.op, &alpha, W, d.a, X, d.b, &beta, Y, d.c, Y, d.c, &it->second, ws, wsz, st);
    if (s != CUBLAS_STATUS_SUCCESS) {  // pinned algo not applicable to this exact N: heuristic top-1
      ++fallbacks;
      cublasLtMatmulPreference_t pref;
      CB(cublasLtMatmulPreferenceCreate(&pref));
      CB(cublasLtMatmulPreferenceSetAttribute(pref, CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES, &wsz, sizeof(wsz)));
      cublasLtMatmulHeuristicResult_t r;
      int got = 0;
      CB(cublasLtMatmulAlgoGetHeuristic(h, d.op, d.a, d.b, d.c, d.c, pref, 1, &r, &got));
      cublasLtMatmulPreferenceDestroy(pref);
      if (!got) throw std::runtime_error("no cuBLASLt algorithm");
      CB(cublasLtMatmul(h, d.op, &alpha, W, d.a, X, d.b, &beta, Y, d.c, Y, d.c, &r.algo, ws, wsz, st));
    }
  }

  void tune(const std::array<int, 5>& key, const float* X, int N, int K, const float* W, int M, const float* bias,
            float alpha, float beta) {
    // time candidates at the actual N on a scratch output (the real Y is never touched while tuning)
    size_t need = (size_t)N * M;
    if (need > scratch_n) {
      if (scratch) cudaFree(scratch);
      scratch_n = std::max(need, (size_t)1 << 22);
      CK(cudaMalloc(&scratch, scratch_n * sizeof(float)));
    }
    CK(cudaMemsetAsync(scratch, 0, need * sizeof(float), st));
    Descs d;
    make(d, N, K, M, bias);
    cublasLtMatmulPreference_t pref;
    CB(cublasLtMatmulPreferenceCreate(&pref));
    CB(cublasLtMatmulPreferenceSetAttribute(pref, CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES, &wsz, sizeof(wsz)));
    cublasLtMatmulHeuristicResult_t res[16];
    int got = 0;
    CB(cublasLtMatmulAlgoGetHeuristic(h, d.op, d.a, d.b, d.c, d.c, pref, 16, res, &got));
    cublasLtMatmulPreferenceDestroy(pref);
    if (!got) throw std::runtime_error("no cuBLASLt algorithm for tuning");
    std::vector<AlgoBox> cands;  // named wrapper: nvcc 12.8 (C++20) crashes destroying a vector of the anonymous struct
    for (int i = 0; i < got; ++i)
      if (res[i].state == CUBLAS_STATUS_SUCCESS) cands.push_back(AlgoBox{res[i].algo});
    if (search) enumerate(d, cands);
    cudaEvent_t e0, e1;
    CK(cudaEventCreate(&e0)); CK(cudaEventCreate(&e1));
    float best = 1e30f;
    int bi = 0;
    for (int i = 0; i < (int)cands.size(); ++i) {
      bool ok = true;
      for (int w = 0; w < 2 && ok; ++w)
        ok = cublasLtMatmul(h, d.op, &alpha, W, d.a, X, d.b, &beta, scratch, d.c, scratch, d.c, &cands[i].a, ws,
                            wsz, st) == CUBLAS_STATUS_SUCCESS;
      if (!ok) { cudaGetLastError(); continue; }
      CK(cudaEventRecord(e0, st));
      for (int r = 0; r < 5; ++r)
        cublasLtMatmul(h, d.op, &alpha, W, d.a, X, d.b, &beta, scratch, d.c, scratch, d.c, &cands[i].a, ws, wsz, st);
      CK(cudaEventRecord(e1, st));
      CK(cudaEventSynchronize(e1));
      float ms = 0.f;
      CK(cudaEventElapsedTime(&ms, e0, e1));
      if (ms < best) { best = ms; bi = i; }
    }
    cudaEventDestroy(e0); cudaEventDestroy(e1);
    cache[key] = cands[bi].a;
    ++tuned;
    searched += (int)cands.size();
    save();
  }
  int searched = 0;  // candidates timed (all tunes)

  // Exhaustive candidates: every FP32 algo id x tile x split-K {1,2,3,4,6,8} x reduction scheme (stages: the algo's
  // default), kept when cublasLtMatmulAlgoCheck accepts it for this exact problem and workspace.
  void enumerate(Descs& d, std::vector<AlgoBox>& cands) {
    const cublasComputeType_t comp = math ? CUBLAS_COMPUTE_32F_FAST_TF32 : CUBLAS_COMPUTE_32F;
    int ids[128], nid = 0;
    if (cublasLtMatmulAlgoGetIds(h, comp, CUDA_R_32F, CUDA_R_32F, CUDA_R_32F, CUDA_R_32F, CUDA_R_32F, 128, ids, &nid) !=
        CUBLAS_STATUS_SUCCESS)
      return;
    for (int k = 0; k < nid; ++k) {
      cublasLtMatmulAlgo_t base;
      if (cublasLtMatmulAlgoInit(h, comp, CUDA_R_32F, CUDA_R_32F, CUDA_R_32F, CUDA_R_32F, CUDA_R_32F, ids[k], &base) !=
          CUBLAS_STATUS_SUCCESS)
        continue;
      size_t sz = 0;
      std::vector<int> tiles;
      if (cublasLtMatmulAlgoCapGetAttribute(&base, CUBLASLT_ALGO_CAP_TILE_IDS, nullptr, 0, &sz) == CUBLAS_STATUS_SUCCESS &&
          sz >= sizeof(int)) {
        tiles.resize(sz / sizeof(int));
        cublasLtMatmulAlgoCapGetAttribute(&base, CUBLASLT_ALGO_CAP_TILE_IDS, tiles.data(), sz, &sz);
      }
      if (tiles.empty()) tiles.push_back(CUBLASLT_MATMUL_TILE_UNDEFINED);
      int splitk = 0;
      uint32_t redmask = 0;
      cublasLtMatmulAlgoCapGetAttribute(&base, CUBLASLT_ALGO_CAP_SPLITK_SUPPORT, &splitk, sizeof(splitk), &sz);
      cublasLtMatmulAlgoCapGetAttribute(&base, CUBLASLT_ALGO_CAP_REDUCTION_SCHEME_MASK, &redmask, sizeof(redmask), &sz);
      const int sks[] = {1, 2, 3, 4, 6, 8};
      for (int tile : tiles) {
        for (int skn : sks) {
          if (skn > 1 && !splitk) break;
          const uint32_t schemes[] = {CUBLASLT_REDUCTION_SCHEME_NONE, CUBLASLT_REDUCTION_SCHEME_INPLACE,
                                      CUBLASLT_REDUCTION_SCHEME_COMPUTE_TYPE, CUBLASLT_REDUCTION_SCHEME_OUTPUT_TYPE};
          for (uint32_t red : schemes) {
            if (skn == 1 && red != CUBLASLT_REDUCTION_SCHEME_NONE) continue;
            if (skn > 1 && (red == CUBLASLT_REDUCTION_SCHEME_NONE || !(redmask & red))) continue;
            cublasLtMatmulAlgo_t a = base;
            cublasLtMatmulAlgoConfigSetAttribute(&a, CUBLASLT_ALGO_CONFIG_TILE_ID, &tile, sizeof(tile));
            cublasLtMatmulAlgoConfigSetAttribute(&a, CUBLASLT_ALGO_CONFIG_SPLITK_NUM, &skn, sizeof(skn));
            cublasLtMatmulAlgoConfigSetAttribute(&a, CUBLASLT_ALGO_CONFIG_REDUCTION_SCHEME, &red, sizeof(red));
            cublasLtMatmulHeuristicResult_t hr;
            if (cublasLtMatmulAlgoCheck(h, d.op, d.a, d.b, d.c, d.c, &a, &hr) == CUBLAS_STATUS_SUCCESS &&
                hr.workspaceSize <= wsz)
              cands.push_back(AlgoBox{a});
          }
        }
      }
    }
  }
};

inline unsigned cdiv(size_t a, size_t b) { return (unsigned)((a + b - 1) / b); }

// Batch-invariant pointwise conv of the subsampling stack (fixed_rows mode): column-major Y(P x 256) =
// A(P x 256) . W(256 x 256), one output per thread, k ascending in one fmaf chain, so every position's result is the
// same whatever P (the batch) is. 32x32 shared-memory tiles.
__global__ void k_pw_fixed(const float* A, int P, const float* Wm, float* Y) {
  __shared__ float As[32][33], Ws[32][33];
  const int p = blockIdx.x * 32 + threadIdx.x, n = blockIdx.y * 32 + threadIdx.y;
  float acc = 0.f;
  for (int k0 = 0; k0 < 256; k0 += 32) {
    const int pa = blockIdx.x * 32 + threadIdx.x;
    As[threadIdx.y][threadIdx.x] = pa < P ? A[(size_t)(k0 + threadIdx.y) * P + pa] : 0.f;  // A[k][p] (lda = P)
    Ws[threadIdx.y][threadIdx.x] = Wm[(size_t)(blockIdx.y * 32 + threadIdx.y) * 256 + k0 + threadIdx.x];  // W[n][k]
    __syncthreads();
#pragma unroll
    for (int k = 0; k < 32; ++k) acc = fmaf(As[k][threadIdx.x], Ws[threadIdx.y][k], acc);
    __syncthreads();
  }
  if (p < P) Y[(size_t)n * P + p] = acc;
}

struct Buf {
  float* p = nullptr;
  size_t n = 0;
  float* get(size_t need) {
    if (need > n) {
      if (p) cudaFree(p);
      size_t cap = std::max(need, n + n / 2);
      CK(cudaMalloc(&p, cap * sizeof(float)));
      n = cap;
    }
    return p;
  }
  ~Buf() { if (p) cudaFree(p); }
};

#define CFFT(x)                                                                                     \
  do {                                                                                              \
    cufftResult r_ = (x);                                                                           \
    if (r_ != CUFFT_SUCCESS) throw std::runtime_error("cuFFT status " + std::to_string((int)r_) + " at " #x); \
  } while (0)

struct Engine {
  int device = -1;
  cudaStream_t st = nullptr;
  cublasHandle_t cb = nullptr;
  char* dw = nullptr;  // all weights on device (each tensor 256-byte aligned)
  size_t dw_bytes = 0;
  std::map<std::string, std::pair<size_t, size_t>> tab;  // name -> device offset, bytes
  std::map<std::string, std::string> host_u8;            // U8 tensors (vocabularies): host only
  std::map<std::string, std::string> meta;               // safetensors __metadata__
  std::vector<std::string> langs;                        // languages with a CTC head in the pack
  float* ppre = nullptr;                                 // [24][2*position_frames-1][1024]
  int position_frames = 0;
  bool stream_positions = false;
  Buf position_scratch;
  float* lstm_tab = nullptr;                             // [257][2560]
  int math = 0;
  int use_lt = 1;
  int rnnt_w = 16;
  int rnnt_par = 1;  // frame-parallel joint (k_joint_logits + k_joint_select); 0 = the initial one-block kernels
  Buf bLW;
  LtGemm lt;
  std::map<std::string, float*> half_bias;
  std::mutex mu;
  Buf bFT, b1, b2, by3, b3, by6, bZ, bX, bH, bU, bQKV, bQu, bQv, bK, bV, bO, bY, bA, bDd, bAC, bBD, bL, bF;
  int* d_ids = nullptr; size_t ids_n = 0;
  SeqMeta* d_meta = nullptr; size_t meta_n = 0;
  int* d_lo = nullptr; int* d_hi = nullptr; size_t lohi_n = 0;
  int* d_foff = nullptr; size_t foff_n = 0;
  // rnnt state
  RnntRow* d_rows = nullptr; float *d_h = nullptr, *d_c = nullptr, *d_hn = nullptr, *d_cn = nullptr, *d_g = nullptr;
  int* d_tok = nullptr; int* d_active = nullptr; size_t rn_n = 0; size_t tok_n = 0;
  const float** d_wps = nullptr; const float** d_bps = nullptr; size_t wps_n = 0;
  // native front end
  int fe_nfft = 512, fe_hop = 160, fe_nmel = 80, fe_nb = 257;
  float fe_preemph = 0.97f, fe_guard = 5.960464477539063e-08f, fe_eps = 1e-5f, fe_var_min = 5.9604644775390625e-08f;
  int2* d_band = nullptr;
  std::map<int, cufftHandle> fft_plans;
  Buf bFrames, bSpec, bPcm;
  FeSeq* d_fe = nullptr; size_t fe_n = 0;
  float* h_pcm = nullptr; size_t h_pcm_n = 0;  // pinned staging for the batch's PCM
  // counters
  uint64_t n_batches = 0, n_requests = 0, n_rows = 0;

  ~Engine() {
    if (st) cudaStreamSynchronize(st);
    for (auto& kv : fft_plans) cufftDestroy(kv.second);
    if (h_pcm) cudaFreeHost(h_pcm);
    for (auto& entry : half_bias) cudaFree(entry.second);
    for (void* allocation : std::array<void*, 20>{
             dw, ppre, lstm_tab, d_ids, d_meta, d_lo, d_hi, d_foff, d_rows, d_h,
             d_c, d_hn, d_cn, d_g, d_tok, d_active, d_wps, d_bps, d_band, d_fe}) {
      if (allocation) cudaFree(allocation);
    }
    if (cb) cublasDestroy(cb);
    if (st) cudaStreamDestroy(st);
  }

  const float* W(const std::string& name) const {
    auto it = tab.find(name);
    if (it == tab.end()) throw std::runtime_error("missing tensor " + name);
    return reinterpret_cast<const float*>(dw + it->second.first);
  }
  bool has(const std::string& name) const { return tab.count(name) != 0; }
  bool has_lang(const std::string& l) const { return tab.count("ctc." + l + ".w") != 0; }

  void gemm(const float* X, int N, int K, const float* Wt, int M, float* Y) {
    // row-major Y[N][M] = X[N][K] @ Wt[K][M]
    if (use_lt) { lt.run(X, N, K, Wt, M, Y, 1.f, 0.f, nullptr); return; }
    const float one = 1.f, zero = 0.f;
    CB(cublasSgemm(cb, CUBLAS_OP_N, CUBLAS_OP_N, M, N, K, &one, Wt, M, X, K, &zero, Y, M));
  }

  // X[N][1024] += s * (H[N][K] @ Wt[K][1024] + b): residual folded into the GEMM epilogue
  // (alpha = s, beta = 1, bias = s*b; s*b is exact for s in {0.5, 1}). Fallback: GEMM + k_residual.
  void gemm_residual(const float* H, int N, int K, const std::string& wname, const std::string& bname, float s,
                     float* X, float* Ytmp) {
    if (use_lt) {
      lt.run(H, N, K, W(wname), kD, X, s, 1.f, s == 1.f ? W(bname) : half(bname));
      return;
    }
    gemm(H, N, K, W(wname), kD, Ytmp);
    k_residual<<<cdiv((size_t)N * kD, 256), 256, 0, st>>>(X, Ytmp, W(bname), s, N);
  }

  const float* half(const std::string& bname) {
    auto it = half_bias.find(bname);
    if (it != half_bias.end()) return it->second;
    std::vector<float> hb(kD);
    CK(cudaMemcpy(hb.data(), W(bname), kD * sizeof(float), cudaMemcpyDeviceToHost));
    for (auto& v : hb) v *= 0.5f;
    float* d;
    CK(cudaMalloc(&d, kD * sizeof(float)));
    CK(cudaMemcpy(d, hb.data(), kD * sizeof(float), cudaMemcpyHostToDevice));
    half_bias[bname] = d;
    return d;
  }

  void ensure_position_cache(int required_frames) {
    if (required_frames <= position_frames) return;
    const int frames = std::min(kTPre, std::max(required_frames, 2 * position_frames));
    if (ppre) {
      CK(cudaFree(ppre));
      ppre = nullptr;
    }
    position_frames = 0;
    const int rows = 2 * frames - 1;
    CK(cudaMalloc(&ppre, (size_t)kLayers * rows * kD * sizeof(float)));
    const float* pos = W("pos.table") + (size_t)(kPosCenter - frames) * kD;
    for (int layer = 0; layer < kLayers; ++layer)
      gemm(pos, rows, kD, W("l" + std::to_string(layer) + ".att.wpos"), kD,
           ppre + (size_t)layer * rows * kD);
    position_frames = frames;
  }

  // Loads one safetensors pack (export_weights.py). F32/I32 tensors are streamed to the device through a 64 MiB
  // pinned bounce buffer (host memory stays small); U8 tensors (vocabularies) stay on the host.
  std::string algo_cache;  // options "algo_cache" (set before load)

  void load(const std::string& path, int math_mode) {
    CK(cudaGetDevice(&device));
    math = math_mode;
    std::ifstream f(path, std::ios::binary);
    if (!f) throw std::runtime_error("cannot open weights " + path);
    uint64_t hl = 0;
    f.read(reinterpret_cast<char*>(&hl), 8);
    if (!f || hl < 2 || hl > (64ull << 20)) throw std::runtime_error("not a safetensors file: " + path);
    std::string hs(hl, '\0');
    f.read(hs.data(), (std::streamsize)hl);
    if (!f) throw std::runtime_error("truncated safetensors header");
    const uint64_t base = 8 + hl;
    vci::JValue H = vci::json_parse(hs);
    if (H.kind != vci::JValue::Obj) throw std::runtime_error("safetensors header is not an object");
    struct Ent { std::string name, dtype; uint64_t b, e; };
    std::vector<Ent> ents;
    for (auto& kv : H.obj) {
      if (kv.first == "__metadata__") {
        for (auto& m : kv.second.obj)
          if (m.second.kind == vci::JValue::Str) meta[m.first] = m.second.str;
        continue;
      }
      const vci::JValue* off = kv.second.get("data_offsets");
      if (!off || off->kind != vci::JValue::Arr || off->arr.size() != 2) throw std::runtime_error("bad entry " + kv.first);
      Ent e{kv.first, kv.second.get_str("dtype"), (uint64_t)off->arr[0].num, (uint64_t)off->arr[1].num};
      if (e.e < e.b) throw std::runtime_error("bad offsets " + kv.first);
      if (e.dtype != "F32" && e.dtype != "I32" && e.dtype != "U8") throw std::runtime_error("dtype " + e.dtype);
      ents.push_back(e);
    }
    std::sort(ents.begin(), ents.end(), [](const Ent& a, const Ent& b) { return a.b < b.b; });
    size_t total = 0;
    for (auto& e : ents) {
      if (e.dtype == "U8") continue;
      total = (total + 255) / 256 * 256;
      tab[e.name] = {total, e.e - e.b};
      total += e.e - e.b;
    }
    CK(cudaStreamCreateWithFlags(&st, cudaStreamNonBlocking));
    CB(cublasCreate(&cb));
    CB(cublasSetStream(cb, st));
    CB(cublasSetMathMode(cb, math ? CUBLAS_TF32_TENSOR_OP_MATH : CUBLAS_DEFAULT_MATH));
    if (const char* e = std::getenv("VCI_LT")) use_lt = std::atoi(e);
    if (const char* e = std::getenv("VCI_RNNT_W")) rnnt_w = std::max(1, std::atoi(e));
    if (const char* e = std::getenv("VCI_RNNT_PAR")) rnnt_par = std::atoi(e);
    lt.init(st, math, algo_cache);
    CK(cudaMalloc(&dw, total));
    dw_bytes = total;
    const size_t chunk = 64u << 20;
    char* bounce = nullptr;
    CK(cudaMallocHost(&bounce, chunk));
    try {
      for (auto& e : ents) {
        const size_t nb = e.e - e.b;
        f.seekg((std::streamoff)(base + e.b));
        if (e.dtype == "U8") {
          std::string s(nb, '\0');
          f.read(s.data(), (std::streamsize)nb);
          if (!f) throw std::runtime_error("truncated tensor " + e.name);
          host_u8[e.name] = std::move(s);
          continue;
        }
        const size_t doff = tab[e.name].first;
        for (size_t done = 0; done < nb;) {
          const size_t k = std::min(chunk, nb - done);
          f.read(bounce, (std::streamsize)k);
          if (!f) throw std::runtime_error("truncated tensor " + e.name);
          CK(cudaMemcpy(dw + doff + done, bounce, k, cudaMemcpyHostToDevice));
          done += k;
        }
      }
    } catch (...) {
      cudaFreeHost(bounce);
      throw;
    }
    cudaFreeHost(bounce);
    for (auto& kv : tab)
      if (kv.first.rfind("ctc.", 0) == 0 && kv.first.size() > 6 && kv.first.compare(kv.first.size() - 2, 2, ".w") == 0)
        langs.push_back(kv.first.substr(4, kv.first.size() - 6));
    auto mf = [&](const char* k, float d) { auto it = meta.find(k); return it == meta.end() ? d : std::stof(it->second); };
    auto mi = [&](const char* k, int d) { auto it = meta.find(k); return it == meta.end() ? d : std::stoi(it->second); };
    fe_nfft = mi("fe.n_fft", 512); fe_hop = mi("fe.hop", 160); fe_nmel = mi("fe.n_mels", 80); fe_nb = fe_nfft / 2 + 1;
    fe_preemph = mf("fe.preemph", 0.97f); fe_guard = mf("fe.log_guard", fe_guard); fe_eps = mf("fe.std_eps", 1e-5f);
    fe_var_min = mf("fe.var_min", fe_var_min);
    att_div = mf("att_div", att_div);
    if (fe_nmel != 80 || fe_nfft != 512) throw std::runtime_error("front end shape differs from the encoder's 80 mels");
    if (has("fe.fb")) {  // non-zero tap range of each mel band (skipping exact zeros does not change the sum)
      std::vector<float> fb((size_t)fe_nmel * fe_nb);
      CK(cudaMemcpy(fb.data(), W("fe.fb"), fb.size() * sizeof(float), cudaMemcpyDeviceToHost));
      std::vector<int2> band(fe_nmel);
      for (int m = 0; m < fe_nmel; ++m) {
        int lo = fe_nb, hi = 0;
        for (int k = 0; k < fe_nb; ++k)
          if (fb[(size_t)m * fe_nb + k] != 0.f) { lo = std::min(lo, k); hi = k + 1; }
        if (lo >= hi) lo = hi = 0;
        band[m] = make_int2(lo, hi);
      }
      CK(cudaMalloc(&d_band, fe_nmel * sizeof(int2)));
      CK(cudaMemcpy(d_band, band.data(), fe_nmel * sizeof(int2), cudaMemcpyHostToDevice));
    }
    int initial_position_frames = kTPre;
    if (const char* configured = std::getenv("VCI_INITIAL_POSITION_FRAMES")) {
      char* end = nullptr;
      const long frames = std::strtol(configured, &end, 10);
      if (end == configured || *end || frames < 1 || frames > kTPre)
        throw std::runtime_error("VCI_INITIAL_POSITION_FRAMES must be between 1 and 2048");
      initial_position_frames = static_cast<int>(frames);
    }
    const char* projected_on_demand = std::getenv("VCI_STREAM_POSITION_TABLES");
    stream_positions = projected_on_demand && std::strcmp(projected_on_demand, "1") == 0;
    if (!stream_positions) ensure_position_cache(initial_position_frames);
    CK(cudaMalloc(&lstm_tab, (size_t)kVocab * 4 * kLstm * sizeof(float)));
    k_lstm_table<<<cdiv((size_t)kVocab * 4 * kLstm * 32, 256), 256, 0, st>>>(
        W("rnnt.embed"), W("rnnt.lstm0.W"), W("rnnt.lstm0.Wb"), lstm_tab);
    CK(cudaGetLastError());
    CK(cudaStreamSynchronize(st));
  }

  // Every (N bucket, M, K, epilogue) the encoder and heads use is tuned here, at load, so no request waits for
  // cuBLASLt tuning. With an algorithm cache file (VCI_ALGO_CACHE / options algo_cache) a fresh process reuses
  // the same algorithms (same reduction order, same bits) and skips the timing.
  void pretune(int max_rows) {
    if (!use_lt) return;
    std::lock_guard<std::mutex> g(mu);
    struct Shape { const char* w; const char* b; int K, M; float beta; };
    const std::string l0 = langs.empty() ? "hi" : langs[0];
    const std::string ctcw = "ctc." + l0 + ".w";
    const Shape shapes[] = {
        {"pre.out.w", nullptr, 2560, kD, 0.f},          {"l0.feed_forward1.w1", nullptr, kD, kFF, 0.f},
        {"l0.feed_forward1.w2", "l0.feed_forward1.b2", kFF, kD, 1.f},
        {"l0.att.wqkv", nullptr, kD, 3 * kD, 0.f},      {"l0.att.wo", "l0.att.bo", kD, kD, 1.f},
        {"l0.conv.pw1.w", nullptr, kD, 2 * kD, 0.f},    {ctcw.c_str(), nullptr, kD, kVocab, 0.f},
        {"rnnt.joint_enc.w", nullptr, kD, kLstm, 0.f}};
    float* X = bU.get((size_t)std::max(max_rows, 16) * kFF);
    CK(cudaMemsetAsync(X, 0, (size_t)std::max(max_rows, 16) * kFF * sizeof(float), st));
    for (int N = 16;; N *= 2) {
      // batch-invariant mode: one algorithm per shape, tuned at the representative row count fixed_bucket
      const int n = lt.fixed_bucket > 0 ? std::min(lt.fixed_bucket, std::max(max_rows, 16)) : std::min(N, max_rows);
      for (const Shape& s : shapes) lt.ensure(X, n, s.K, W(s.w), s.M, s.b ? W(s.b) : nullptr, 1.f, s.beta);
      if (N >= max_rows || lt.fixed_bucket > 0) break;
    }
    CK(cudaStreamSynchronize(st));
  }

  // ------------------------------------------------------------------ native front end
  cufftHandle fft_plan(int F) {
    auto it = fft_plans.find(F);
    if (it != fft_plans.end()) return it->second;
    cufftHandle p;
    int nn[1] = {fe_nfft};
    CFFT(cufftPlanMany(&p, 1, nn, nullptr, 1, fe_nfft, nullptr, 1, fe_nb, CUFFT_R2C, F));
    CFFT(cufftSetStream(p, st));
    fft_plans[F] = p;
    return p;
  }

  // n requests of host float PCM (int16 / 32768, 16 kHz) -> time-major packed log-mel features (device, bFT).
  const float* frontend(int n, const float* const* pcm, const int* ns, std::vector<int>& T0) {
    if (!d_band) throw std::runtime_error("this pack has no front-end constants (re-export with export_weights.py)");
    T0.resize(n);
    std::vector<FeSeq> fs(n);
    std::vector<size_t> soff(n);
    size_t S = 0;
    int Ftot = 0, maxF = 0;
    for (int i = 0; i < n; ++i) {
      if (ns[i] <= fe_nfft / 2) throw std::runtime_error("audio too short (needs more than 256 samples)");
      soff[i] = S;
      S += (size_t)ns[i];
      const int F = ns[i] / fe_hop + 1;
      T0[i] = F;
      fs[i] = FeSeq{nullptr, ns[i], F, Ftot};
      Ftot += F;
      maxF = std::max(maxF, F);
    }
    if (h_pcm_n < S) {
      if (h_pcm) cudaFreeHost(h_pcm);
      h_pcm_n = std::max(S, h_pcm_n + h_pcm_n / 2);
      CK(cudaMallocHost(&h_pcm, h_pcm_n * sizeof(float)));
    }
    for (int i = 0; i < n; ++i) std::memcpy(h_pcm + soff[i], pcm[i], (size_t)ns[i] * sizeof(float));
    float* dp = bPcm.get(S);
    CK(cudaMemcpyAsync(dp, h_pcm, S * sizeof(float), cudaMemcpyHostToDevice, st));
    for (int i = 0; i < n; ++i) fs[i].pcm = dp + soff[i];
    if (fe_n < (size_t)n) {
      if (d_fe) cudaFree(d_fe);
      fe_n = (size_t)n * 2;
      CK(cudaMalloc(&d_fe, fe_n * sizeof(FeSeq)));
    }
    CK(cudaMemcpyAsync(d_fe, fs.data(), n * sizeof(FeSeq), cudaMemcpyHostToDevice, st));
    int Fpad = 256;
    while (Fpad < Ftot) Fpad *= 2;
    float* frames = bFrames.get((size_t)Fpad * fe_nfft);
    if (Fpad > Ftot) CK(cudaMemsetAsync(frames + (size_t)Ftot * fe_nfft, 0, (size_t)(Fpad - Ftot) * fe_nfft * sizeof(float), st));
    k_fe_frames<<<dim3(cdiv((size_t)maxF * fe_nfft, 256), n), 256, 0, st>>>(d_fe, W("fe.window"), fe_preemph, fe_hop,
                                                                              fe_nfft, frames);
    float* spec = bSpec.get((size_t)Fpad * fe_nb * 2);
    CFFT(cufftExecR2C(fft_plan(Fpad), frames, reinterpret_cast<cufftComplex*>(spec)));
    float* ft = bFT.get((size_t)Ftot * fe_nmel);
    k_fe_mel<<<Ftot, 128, fe_nb * sizeof(float), st>>>(reinterpret_cast<const float2*>(spec), fe_nb, W("fe.fb"), d_band,
                                                       fe_nmel, fe_guard, ft);
    k_fe_norm<<<dim3(fe_nmel, n), 256, 0, st>>>(d_fe, ft, fe_nmel, fe_eps, fe_var_min);
    CK(cudaGetLastError());
    return ft;
  }

  // Debug / parity: features of one request as [n_mels][T] (the TorchScript preprocessor's layout), host copy.
  int features_dump(const float* pcm, int n, float* out, int cap) {
    std::lock_guard<std::mutex> g(mu);
    std::vector<int> T0;
    const float* ft = frontend(1, &pcm, &n, T0);
    const int T = T0[0];
    if ((size_t)T * fe_nmel > (size_t)cap) throw std::runtime_error("features capacity");
    std::vector<float> tm((size_t)T * fe_nmel);
    CK(cudaMemcpyAsync(tm.data(), ft, tm.size() * sizeof(float), cudaMemcpyDeviceToHost, st));
    CK(cudaStreamSynchronize(st));
    for (int t = 0; t < T; ++t)
      for (int m = 0; m < fe_nmel; ++m) out[(size_t)m * T + t] = tm[(size_t)t * fe_nmel + m];
    return T;
  }

  // Encoder over n sequences. Returns total rows; X holds [Ntot][1024]; host meta filled.
  // feats: per-request device pointers to [80][T0] features (legacy path), or nullptr with ft_in = time-major
  // packed features from the native front end.
  int encode(int n, const unsigned long long* feats, const int* T0, std::vector<SeqMeta>& hm, const float* ft_in) {
    hm.resize(n);
    int P1 = 0, P2 = 0, P3 = 0, Ntot = 0, Tmax = 0;
    auto sub = [](int L) { return (int)std::floor((L - 1) / 2.0 + 1.0); };
    for (int i = 0; i < n; ++i) {
      SeqMeta& m = hm[i];
      m.T0 = T0[i];
      m.L1 = sub(m.T0); m.L2 = sub(m.L1); m.L3 = sub(m.L2);
      if (m.L3 < 1) throw std::runtime_error("audio too short");
      if (m.L3 > kTPre) throw std::runtime_error("audio longer than the precomputed rel-pos window");
      m.off1 = P1; m.off2 = P2; m.off3 = P3; m.row = Ntot;
      m.feat = feats ? reinterpret_cast<const float*>(feats[i]) : nullptr;
      P1 += m.L1 * 40; P2 += m.L2 * 20; P3 += m.L3 * 10; Ntot += m.L3;
      Tmax = std::max(Tmax, m.L3);
    }
    if (!stream_positions) ensure_position_cache(Tmax);
    if (meta_n < (size_t)n) { if (d_meta) cudaFree(d_meta); CK(cudaMalloc(&d_meta, n * sizeof(SeqMeta) * 2)); meta_n = n * 2; }
    CK(cudaMemcpyAsync(d_meta, hm.data(), n * sizeof(SeqMeta), cudaMemcpyHostToDevice, st));
    std::vector<int> lo(Ntot), hi(Ntot);
    for (auto& m : hm) for (int t = 0; t < m.L3; ++t) { lo[m.row + t] = m.row; hi[m.row + t] = m.row + m.L3; }
    if (lohi_n < (size_t)Ntot) {
      if (d_lo) { cudaFree(d_lo); cudaFree(d_hi); }
      lohi_n = Ntot * 2;
      CK(cudaMalloc(&d_lo, lohi_n * sizeof(int))); CK(cudaMalloc(&d_hi, lohi_n * sizeof(int)));
    }
    CK(cudaMemcpyAsync(d_lo, lo.data(), Ntot * sizeof(int), cudaMemcpyHostToDevice, st));
    CK(cudaMemcpyAsync(d_hi, hi.data(), Ntot * sizeof(int), cudaMemcpyHostToDevice, st));
    int maxP1 = 0, maxP2 = 0, maxP3 = 0, maxL3 = 0;
    for (auto& m : hm) { maxP1 = std::max(maxP1, m.L1 * 40); maxP2 = std::max(maxP2, m.L2 * 20); maxP3 = std::max(maxP3, m.L3 * 10); maxL3 = std::max(maxL3, m.L3); }
    float* o1 = b1.get((size_t)kC * P1);
    float* o2 = b2.get((size_t)kC * P2);
    float* y3 = by3.get((size_t)kC * P2);
    float* o3 = b3.get((size_t)kC * P3);
    float* y6 = by6.get((size_t)kC * P3);
    float* Z = bZ.get((size_t)Ntot * 2560);
    std::vector<int> foff(n);
    int Ftot = 0, maxT0 = 0;
    for (int i = 0; i < n; ++i) { foff[i] = Ftot; Ftot += hm[i].T0; maxT0 = std::max(maxT0, hm[i].T0); }
    if (foff_n < (size_t)n) { if (d_foff) cudaFree(d_foff); foff_n = n * 2; CK(cudaMalloc(&d_foff, foff_n * sizeof(int))); }
    CK(cudaMemcpyAsync(d_foff, foff.data(), n * sizeof(int), cudaMemcpyHostToDevice, st));
    const float* ft = ft_in;
    if (!ft) {
      float* t = bFT.get((size_t)Ftot * 80);
      k_feat_t<<<dim3(cdiv((size_t)maxT0 * 80, 256), 1, n), 256, 0, st>>>(d_meta, d_foff, t);
      ft = t;
    }
    k_conv0<<<dim3(cdiv(maxP1, 128), kC, n), 128, 0, st>>>(d_meta, d_foff, ft, W("pre.conv0.w"), W("pre.conv0.b"), o1, P1);
    k_dw2d<<<dim3(cdiv(maxP2, 128), kC, n), 128, 0, st>>>(d_meta, 2, o1, P1, nullptr, W("pre.conv2.w"), W("pre.conv2.b"), o2, P2);
    {  // pw conv3: Y[256][P2] = W3[256][256] . o2
      const float one = 1.f, zero = 0.f;
      if (lt.fixed_bucket > 0) k_pw_fixed<<<dim3(cdiv(P2, 32), kC / 32), dim3(32, 32), 0, st>>>(o2, P2, W("pre.conv3.w"), y3);
      else CB(cublasSgemm(cb, CUBLAS_OP_N, CUBLAS_OP_N, P2, kC, kC, &one, o2, P2, W("pre.conv3.w"), kC, &zero, y3, P2));
    }
    k_dw2d<<<dim3(cdiv(maxP3, 128), kC, n), 128, 0, st>>>(d_meta, 3, y3, P2, W("pre.conv3.b"), W("pre.conv5.w"), W("pre.conv5.b"), o3, P3);
    {
      const float one = 1.f, zero = 0.f;
      if (lt.fixed_bucket > 0) k_pw_fixed<<<dim3(cdiv(P3, 32), kC / 32), dim3(32, 32), 0, st>>>(o3, P3, W("pre.conv6.w"), y6);
      else CB(cublasSgemm(cb, CUBLAS_OP_N, CUBLAS_OP_N, P3, kC, kC, &one, o3, P3, W("pre.conv6.w"), kC, &zero, y6, P3));
    }
    k_flatten<<<dim3(cdiv((size_t)maxL3 * 2560, 256), 1, n), 256, 0, st>>>(d_meta, y6, P3, W("pre.conv6.b"), Z);
    float* X = bX.get((size_t)Ntot * kD);
    float* H = bH.get((size_t)Ntot * kD);
    float* U = bU.get((size_t)Ntot * kFF);
    float* QKV = bQKV.get((size_t)Ntot * 3 * kD);
    float* Qu = bQu.get((size_t)Ntot * kD);
    float* Qv = bQv.get((size_t)Ntot * kD);
    float* K = bK.get((size_t)Ntot * kD);
    float* V = bV.get((size_t)Ntot * kD);
    float* O = bO.get((size_t)Ntot * kD);
    float* Y = bY.get((size_t)Ntot * kD);
    float* A = bA.get((size_t)Ntot * kD);
    float* Dd = bDd.get((size_t)Ntot * kD);
    float* AC = bAC.get((size_t)kH * Tmax * Tmax);
    float* BD = bBD.get((size_t)kH * Tmax * (2 * Tmax - 1));
    gemm(Z, Ntot, 2560, W("pre.out.w"), kD, Y);
    const size_t E = (size_t)Ntot * kD;
    k_bias_scale<<<cdiv(E, 256), 256, 0, st>>>(X, Y, W("pre.out.b"), 32.f, Ntot);
    const unsigned lnb = cdiv(Ntot, 8);
    const int position_window = stream_positions ? Tmax : position_frames;
    const int np = 2 * position_window - 1;
    float* projected = stream_positions ? position_scratch.get((size_t)np * kD) : nullptr;
    const float one = 1.f, zero = 0.f;
    for (int l = 0; l < kLayers; ++l) {
      const std::string p = "l" + std::to_string(l) + ".";
      // FFN1 (half-step)
      k_layernorm<<<lnb, 256, 0, st>>>(X, H, W(p + "norm_feed_forward1.w"), W(p + "norm_feed_forward1.b"), Ntot);
      gemm(H, Ntot, kD, W(p + "feed_forward1.w1"), kFF, U);
      k_bias_swish<<<cdiv((size_t)Ntot * kFF, 256), 256, 0, st>>>(U, W(p + "feed_forward1.b1"), Ntot, kFF);
      gemm_residual(U, Ntot, kFF, p + "feed_forward1.w2", p + "feed_forward1.b2", 0.5f, X, Y);
      // MHSA with relative positions
      k_layernorm<<<lnb, 256, 0, st>>>(X, H, W(p + "norm_self_att.w"), W(p + "norm_self_att.b"), Ntot);
      gemm(H, Ntot, kD, W(p + "att.wqkv"), 3 * kD, QKV);
      k_qkv_split<<<cdiv(E, 256), 256, 0, st>>>(QKV, W(p + "att.bqkv"), W(p + "att.u"), W(p + "att.v"), Qu, Qv, K, V, Ntot);
      const float* Pl;
      if (stream_positions) {
        const float* positions = W("pos.table") + (size_t)(kPosCenter - position_window) * kD;
        gemm(positions, np, kD, W(p + "att.wpos"), kD, projected);
        Pl = projected;
      } else {
        Pl = ppre + (size_t)l * np * kD;
      }
      for (auto& m : hm) {
        const int T = m.L3;
        const size_t ro = (size_t)m.row * kD;
        const float* Ps = Pl + (size_t)(position_window - T) * kD;
        CB(cublasSgemmStridedBatched(cb, CUBLAS_OP_T, CUBLAS_OP_N, T, T, kHD, &one, K + ro, kD, kHD, Qu + ro, kD,
                                     kHD, &zero, AC, T, (long long)T * T, kH));
        CB(cublasSgemmStridedBatched(cb, CUBLAS_OP_T, CUBLAS_OP_N, 2 * T - 1, T, kHD, &one, Ps, kD, kHD, Qv + ro,
                                     kD, kHD, &zero, BD, 2 * T - 1, (long long)T * (2 * T - 1), kH));
        k_relpos_softmax<<<dim3(T, kH), 128, 0, st>>>(AC, BD, T, att_div);
        CB(cublasSgemmStridedBatched(cb, CUBLAS_OP_N, CUBLAS_OP_N, kHD, T, T, &one, V + ro, kD, kHD, AC, T,
                                     (long long)T * T, &zero, O + ro, kD, kHD, kH));
      }
      gemm_residual(O, Ntot, kD, p + "att.wo", p + "att.bo", 1.f, X, Y);
      // convolution module
      k_layernorm<<<lnb, 256, 0, st>>>(X, H, W(p + "norm_conv.w"), W(p + "norm_conv.b"), Ntot);
      gemm(H, Ntot, kD, W(p + "conv.pw1.w"), 2 * kD, U);
      k_glu<<<cdiv(E, 256), 256, 0, st>>>(U, W(p + "conv.pw1.b"), A, Ntot);
      k_dwconv_swish<<<cdiv(E, 256), 256, 0, st>>>(A, W(p + "conv.dw.w"), W(p + "conv.dw.b"), d_lo, d_hi, Dd, Ntot);
      gemm_residual(Dd, Ntot, kD, p + "conv.pw2.w", p + "conv.pw2.b", 1.f, X, Y);
      // FFN2 (half-step)
      k_layernorm<<<lnb, 256, 0, st>>>(X, H, W(p + "norm_feed_forward2.w"), W(p + "norm_feed_forward2.b"), Ntot);
      gemm(H, Ntot, kD, W(p + "feed_forward2.w1"), kFF, U);
      k_bias_swish<<<cdiv((size_t)Ntot * kFF, 256), 256, 0, st>>>(U, W(p + "feed_forward2.b1"), Ntot, kFF);
      gemm_residual(U, Ntot, kFF, p + "feed_forward2.w2", p + "feed_forward2.b2", 0.5f, X, Y);
      k_layernorm<<<lnb, 256, 0, st>>>(X, X, W(p + "norm_out.w"), W(p + "norm_out.b"), Ntot);
    }
    CK(cudaGetLastError());
    return Ntot;
  }
  float att_div = 11.313708498984761f;

  // CTC: per-frame argmax ids -> collapsed tokens (blank removed), per sequence. Requests of one language are
  // contiguous in the packed rows, so each language group is one head GEMM (logits reuse one aligned buffer).
  void ctc_heads(int n, const std::vector<SeqMeta>& hm, int Ntot, const std::vector<std::string>& lang, int* out,
                 int cap, int* counts) {
    int maxR = 0;
    for (int i0 = 0, i1; i0 < n; i0 = i1) {
      for (i1 = i0 + 1; i1 < n && lang[i1] == lang[i0];) ++i1;
      maxR = std::max(maxR, hm[i1 - 1].row + hm[i1 - 1].L3 - hm[i0].row);
    }
    float* lg = bL.get((size_t)maxR * kVocab);
    if (ids_n < (size_t)Ntot) { if (d_ids) cudaFree(d_ids); ids_n = Ntot * 2; CK(cudaMalloc(&d_ids, ids_n * sizeof(int))); }
    for (int i0 = 0, i1; i0 < n; i0 = i1) {
      for (i1 = i0 + 1; i1 < n && lang[i1] == lang[i0];) ++i1;
      const int r0 = hm[i0].row, R = hm[i1 - 1].row + hm[i1 - 1].L3 - r0;
      gemm(bX.p + (size_t)r0 * kD, R, kD, W("ctc." + lang[i0] + ".w"), kVocab, lg);
      k_logsoftmax_argmax<<<cdiv(R, 8), 256, 0, st>>>(lg, W("ctc." + lang[i0] + ".b"), R, d_ids + r0);
    }
    std::vector<int> ids(Ntot);
    CK(cudaMemcpyAsync(ids.data(), d_ids, Ntot * sizeof(int), cudaMemcpyDeviceToHost, st));
    CK(cudaStreamSynchronize(st));
    for (int i = 0; i < n; ++i) {
      int c = 0, prev = -1;
      for (int t = 0; t < hm[i].L3; ++t) {
        int id = ids[hm[i].row + t];
        if (id != prev && id != kBlank) { if (c < cap) out[(size_t)i * cap + c] = id; ++c; }
        prev = id;
      }
      counts[i] = c;
    }
  }

  void rnnt_heads(int n, const std::vector<SeqMeta>& hm, int Ntot, const std::vector<std::string>& lang, int* out,
                  int cap, int* counts, int* steps_out) {
    float* Fj = bF.get((size_t)Ntot * kLstm);
    float* tmp = bY.get((size_t)Ntot * kD);
    gemm(bX.p, Ntot, kD, W("rnnt.joint_enc.w"), kLstm, tmp);
    add_bias640(tmp, W("rnnt.joint_enc.b"), Fj, Ntot);
    if (rn_n < (size_t)n) {
      if (d_rows) { cudaFree(d_rows); cudaFree(d_h); cudaFree(d_c); cudaFree(d_hn); cudaFree(d_cn); cudaFree(d_g); }
      rn_n = std::max<size_t>(n, 64);
      CK(cudaMalloc(&d_rows, rn_n * sizeof(RnntRow)));
      CK(cudaMalloc(&d_h, rn_n * 2 * kLstm * sizeof(float)));
      CK(cudaMalloc(&d_c, rn_n * 2 * kLstm * sizeof(float)));
      CK(cudaMalloc(&d_hn, rn_n * 2 * kLstm * sizeof(float)));
      CK(cudaMalloc(&d_cn, rn_n * 2 * kLstm * sizeof(float)));
      CK(cudaMalloc(&d_g, rn_n * kLstm * sizeof(float)));
    }
    if (wps_n < (size_t)n) {
      if (d_wps) { cudaFree(d_wps); cudaFree(d_bps); }
      wps_n = std::max<size_t>(n, 64);
      CK(cudaMalloc(&d_wps, wps_n * sizeof(float*)));
      CK(cudaMalloc(&d_bps, wps_n * sizeof(float*)));
    }
    if (!d_active) CK(cudaMalloc(&d_active, sizeof(int)));
    if (tok_n < (size_t)n * cap) { if (d_tok) cudaFree(d_tok); tok_n = (size_t)n * cap; CK(cudaMalloc(&d_tok, tok_n * sizeof(int))); }
    std::vector<RnntRow> rows(n);
    std::vector<const float*> wps(n), bps(n);
    for (int i = 0; i < n; ++i) {
      rows[i] = RnntRow{0, 0, 256 /*SOS local*/, 1, 0, hm[i].L3, hm[i].row, 0};
      wps[i] = W("rnnt.post." + lang[i] + ".w");
      bps[i] = W("rnnt.post." + lang[i] + ".b");
    }
    CK(cudaMemcpyAsync(d_rows, rows.data(), n * sizeof(RnntRow), cudaMemcpyHostToDevice, st));
    CK(cudaMemcpyAsync(d_wps, wps.data(), n * sizeof(float*), cudaMemcpyHostToDevice, st));
    CK(cudaMemcpyAsync(d_bps, bps.data(), n * sizeof(float*), cudaMemcpyHostToDevice, st));
    CK(cudaMemsetAsync(d_h, 0, n * 2 * kLstm * sizeof(float), st));
    CK(cudaMemsetAsync(d_c, 0, n * 2 * kLstm * sizeof(float), st));
    float* lgw = rnnt_par ? bLW.get((size_t)n * rnnt_w * kVocab) : nullptr;
    int steps = 0, active = n;
    const unsigned lstm_blocks = cdiv((size_t)n * kLstm * 32, 256);
    while (active > 0) {
      for (int k = 0; k < 8; ++k) {  // 8 steps between host checks
        k_lstm_step<<<lstm_blocks, 256, 0, st>>>(d_rows, n, 0, nullptr, 0, lstm_tab, nullptr, nullptr,
                                                 W("rnnt.lstm0.R"), W("rnnt.lstm0.Rb"), d_h, d_c, d_hn, d_cn);
        k_lstm_step<<<lstm_blocks, 256, 0, st>>>(d_rows, n, 1, d_hn, 2 * kLstm, nullptr, W("rnnt.lstm1.W"),
                                                 W("rnnt.lstm1.Wb"), W("rnnt.lstm1.R"), W("rnnt.lstm1.Rb"), d_h,
                                                 d_c, d_hn, d_cn);
        if (rnnt_par) {
          k_joint_pred_par<<<dim3(kLstm / 64, n), 64, 0, st>>>(d_rows, n, d_hn, W("rnnt.joint_pred.w"),
                                                                W("rnnt.joint_pred.b"), d_g);
          k_joint_logits<<<dim3(cdiv(kVocab, 64), rnnt_w, n), 64, 0, st>>>(d_rows, n, Fj, d_g, d_wps, d_bps, lgw, rnnt_w);
          k_joint_select<<<n, 256, 0, st>>>(d_rows, n, lgw, rnnt_w, d_h, d_c, d_hn, d_cn, d_tok, cap);
        } else {
          k_joint_pred<<<n, 640, 0, st>>>(d_rows, n, d_hn, W("rnnt.joint_pred.w"), W("rnnt.joint_pred.b"), d_g);
          k_joint_step<<<n, 256, 0, st>>>(d_rows, n, Fj, d_g, d_wps, d_bps, d_h, d_c, d_hn, d_cn, d_tok, cap, rnnt_w);
        }
        ++steps;
      }
      CK(cudaMemsetAsync(d_active, 0, sizeof(int), st));
      k_count_active<<<cdiv(n, 128), 128, 0, st>>>(d_rows, n, d_active);
      CK(cudaMemcpyAsync(&active, d_active, sizeof(int), cudaMemcpyDeviceToHost, st));
      CK(cudaStreamSynchronize(st));
    }
    CK(cudaMemcpyAsync(rows.data(), d_rows, n * sizeof(RnntRow), cudaMemcpyDeviceToHost, st));
    CK(cudaMemcpyAsync(out, d_tok, (size_t)n * cap * sizeof(int), cudaMemcpyDeviceToHost, st));
    CK(cudaStreamSynchronize(st));
    for (int i = 0; i < n; ++i) counts[i] = rows[i].nout;
    if (steps_out) *steps_out = steps;
  }

  // Legacy entry points (features in): one language for the whole call.
  void ctc(int n, const unsigned long long* feats, const int* T0, const char* lang, int* out, int cap, int* counts) {
    std::lock_guard<std::mutex> g(mu);
    std::vector<SeqMeta> hm;
    int Ntot = encode(n, feats, T0, hm, nullptr);
    ctc_heads(n, hm, Ntot, std::vector<std::string>(n, lang), out, cap, counts);
  }
  void rnnt(int n, const unsigned long long* feats, const int* T0, const char* lang, int* out, int cap, int* counts,
            int* steps_out) {
    std::lock_guard<std::mutex> g(mu);
    std::vector<SeqMeta> hm;
    int Ntot = encode(n, feats, T0, hm, nullptr);
    rnnt_heads(n, hm, Ntot, std::vector<std::string>(n, lang), out, cap, counts, steps_out);
  }

  // Production entry point: PCM in, token ids out; per-request languages (callers group them; any order works).
  void transcribe(int decoding, int n, const float* const* pcm, const int* ns, const char* const* lang, int* out,
                  int cap, int* counts, int* steps_out) {
    std::lock_guard<std::mutex> g(mu);
    std::vector<std::string> L(n);
    for (int i = 0; i < n; ++i) {
      L[i] = lang[i];
      if (!has_lang(L[i])) throw std::runtime_error("language not in the pack: " + L[i]);
    }
    std::vector<int> T0;
    const float* ft = frontend(n, pcm, ns, T0);
    std::vector<SeqMeta> hm;
    int Ntot = encode(n, nullptr, T0.data(), hm, ft);
    if (decoding == 1) rnnt_heads(n, hm, Ntot, L, out, cap, counts, steps_out);
    else ctc_heads(n, hm, Ntot, L, out, cap, counts);
    ++n_batches;
    n_requests += (uint64_t)n;
    n_rows += (uint64_t)Ntot;
  }

  void add_bias640(const float* in, const float* b, float* out, int N);

  // Debug: encoder output for one call (host copy), for parity tests.
  void encode_dump(int n, const unsigned long long* feats, const int* T0, float* host_out, int cap_rows) {
    std::lock_guard<std::mutex> g(mu);
    std::vector<SeqMeta> hm;
    int Ntot = encode(n, feats, T0, hm, nullptr);
    if (Ntot > cap_rows) throw std::runtime_error("dump capacity");
    CK(cudaMemcpyAsync(host_out, bX.p, (size_t)Ntot * kD * sizeof(float), cudaMemcpyDeviceToHost, st));
    CK(cudaStreamSynchronize(st));
  }
};

__global__ void k_add_bias640(const float* in, const float* b, float* out, int N) {
  size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= (size_t)N * kLstm) return;
  out[i] = in[i] + b[i % kLstm];
}
void Engine::add_bias640(const float* in, const float* b, float* out, int N) {
  k_add_bias640<<<cdiv((size_t)N * kLstm, 256), 256, 0, st>>>(in, b, out, N);
}

void seterr(char* err, int len, const char* msg) {
  if (err && len > 0) { std::snprintf(err, len, "%s", msg); }
}

}  // namespace

extern "C" {

// ------------------------------------------------------------------ C API (models/indic/cuda/indic_cuda.h)
// vci_open: one engine per call. pack = safetensors weight pack (tools/export_pack.py); math 0 = F32, 1 = T32;
// algo_cache = cuBLASLt algorithm cache prefix ("" = none / $VCI_ALGO_CACHE); fixed_rows > 0 = batch-invariant mode
// (one pinned GEMM algorithm per shape for every batch size, tuned at fixed_rows rows).
void* vci_open(const char* pack, int math_mode, const char* algo_cache, int fixed_rows, int rnnt_w, int gemm_search,
               char* err, int errlen) {
  try {
    auto* e = new Engine();
    try {
      e->lt.search = gemm_search;
      e->algo_cache = algo_cache ? algo_cache : "";
      e->lt.fixed_bucket = fixed_rows > 0 ? fixed_rows : 0;
      if (rnnt_w > 0) e->rnnt_w = rnnt_w;
      e->load(pack, math_mode);
      if (rnnt_w > 0) e->rnnt_w = rnnt_w;  // explicit option beats $VCI_RNNT_W
    } catch (...) {
      delete e;
      throw;
    }
    return e;
  } catch (const std::exception& ex) {
    seterr(err, errlen, ex.what());
    return nullptr;
  }
}

int vci_pretune(void* h, int max_rows, char* err, int errlen) {
  try {
    static_cast<Engine*>(h)->pretune(max_rows);
    return 0;
  } catch (const std::exception& ex) {
    seterr(err, errlen, ex.what());
    return 1;
  }
}

// decoding 0 = CTC, 1 = RNNT. pcm[i]: host float32 mono 16 kHz (int16 / 32768 scale), ns[i] samples; langs[i] =
// pack language key. Requests of one language should be adjacent (one CTC head GEMM per run of a language).
// out: n x cap token ids (language-local 0..255), counts[i] = tokens of request i (may exceed cap: truncated).
int vci_transcribe(void* h, int decoding, int n, const float* const* pcm, const int* ns, const char* const* langs,
                   int* out, int cap, int* counts, int* steps, char* err, int errlen) {
  try {
    static_cast<Engine*>(h)->transcribe(decoding, n, pcm, ns, langs, out, cap, counts, steps);
    return 0;
  } catch (const std::exception& ex) {
    seterr(err, errlen, ex.what());
    return 1;
  }
}

// Native front-end features of one request as [80][T] (host). Returns T, or -1 on error.
int vci_features(void* h, const float* pcm, int n, float* out, int cap, char* err, int errlen) {
  try {
    return static_cast<Engine*>(h)->features_dump(pcm, n, out, cap);
  } catch (const std::exception& ex) {
    seterr(err, errlen, ex.what());
    return -1;
  }
}

// The pack's vocabulary of one language: U8 tensor "vocab.<lang>" = the 257 pieces joined by '\n'.
int vci_vocab(void* h, const char* lang, const char** data, size_t* len) {
  auto* e = static_cast<Engine*>(h);
  auto it = e->host_u8.find(std::string("vocab.") + lang);
  if (it == e->host_u8.end()) return 1;
  *data = it->second.data();
  *len = it->second.size();
  return 0;
}

int vci_has_lang(void* h, const char* lang) { return static_cast<Engine*>(h)->has_lang(lang) ? 1 : 0; }

// Metadata value of the pack (safetensors __metadata__), or NULL.
const char* vci_meta(void* h, const char* key) {
  auto* e = static_cast<Engine*>(h);
  auto it = e->meta.find(key);
  return it == e->meta.end() ? nullptr : it->second.c_str();
}

// Engine counters as JSON (weights bytes, GEMM algorithms tuned, fallbacks, batches, requests, rows).
int vci_stats(void* h, char* buf, int len) {
  auto* e = static_cast<Engine*>(h);
  std::string langs;
  for (auto& l : e->langs) langs += (langs.empty() ? "\"" : ",\"") + l + "\"";
  char tmp[1024];
  std::snprintf(tmp, sizeof tmp,
                "{\"weights_bytes\":%zu,\"gemm_algos\":%zu,\"gemm_tuned\":%d,\"gemm_searched\":%d,\"gemm_fallbacks\":%d,\"fixed_rows\":%d,"
                "\"math\":%d,\"rnnt_w\":%d,\"batches\":%llu,\"requests\":%llu,\"rows\":%llu,\"langs\":[%s]}",
                e->dw_bytes, e->lt.cache.size(), e->lt.tuned, e->lt.searched, e->lt.fallbacks, e->lt.fixed_bucket, e->math, e->rnnt_w,
                (unsigned long long)e->n_batches, (unsigned long long)e->n_requests, (unsigned long long)e->n_rows,
                langs.c_str());
  std::snprintf(buf, len, "%s", tmp);
  return 0;
}

// Legacy entry points for the initial parity tools (features computed outside, device pointers [80][T0]).
int vci_ctc(void* h, int n, const unsigned long long* feats, const int* T0, const char* lang, int* out, int cap,
            int* counts, char* err, int errlen) {
  try {
    static_cast<Engine*>(h)->ctc(n, feats, T0, lang, out, cap, counts);
    return 0;
  } catch (const std::exception& ex) {
    seterr(err, errlen, ex.what());
    return 1;
  }
}

int vci_rnnt(void* h, int n, const unsigned long long* feats, const int* T0, const char* lang, int* out, int cap,
             int* counts, int* steps, char* err, int errlen) {
  try {
    static_cast<Engine*>(h)->rnnt(n, feats, T0, lang, out, cap, counts, steps);
    return 0;
  } catch (const std::exception& ex) {
    seterr(err, errlen, ex.what());
    return 1;
  }
}

int vci_encode(void* h, int n, const unsigned long long* feats, const int* T0, float* out, int cap_rows, char* err,
               int errlen) {
  try {
    static_cast<Engine*>(h)->encode_dump(n, feats, T0, out, cap_rows);
    return 0;
  } catch (const std::exception& ex) {
    seterr(err, errlen, ex.what());
    return 1;
  }
}

void vci_destroy(void* h) {
  auto* engine = static_cast<Engine*>(h);
  if (!engine) return;
  int previous = -1;
  cudaGetDevice(&previous);
  const bool switched = engine->device >= 0 && engine->device != previous &&
                        cudaSetDevice(engine->device) == cudaSuccess;
  delete engine;
  if (switched && previous >= 0) cudaSetDevice(previous);
}

}  // extern "C"

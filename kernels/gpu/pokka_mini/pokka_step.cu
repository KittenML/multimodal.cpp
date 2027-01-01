// Pokka Mini: one decode frame (the LM and the flow step) as one captured CUDA graph.
// The bottleneck it addresses: the ggml graph of a frame is 952 nodes, hundreds of small kernels of a few
// microseconds around one row of activations, so the frame is bound by kernel launches and gaps, not by the
// 318 MB (float32) of weights it reads. Here a frame is about 100 kernels with fused epilogues, replayed as a graph. The Vocos of a chunk is about 35
// more kernels, on its own stream beside the frames that follow.
#include "pokka_step.h"

#include <cuda_runtime.h>

#include <cmath>
#include <stdexcept>
#include <string>
#include <vector>

namespace mm_pokka::gpu {
namespace {

constexpr int kWidth = 640, kHead = 64, kHeads = 10, kKv = 128, kFfn = 1920, kFlow = 768, kLatent = 32;
constexpr int kLayers = 12, kFlowLayers = 6, kGemvThreads = 256, kRows = 1;  // one row of weights per warp: more blocks, less waiting per kernel

__device__ __forceinline__ float warp_sum(float v) {
#pragma unroll
  for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
  return v;
}

__device__ __forceinline__ float half_value(unsigned h) {  // IEEE float16 bits; weights hold no infinities
  const unsigned sign = (h & 0x8000u) << 16, rest = (h & 0x7fffu) << 13;
  const float magnitude = __uint_as_float(rest + (112u << 23));
  const float small = __uint_as_float(rest + (113u << 23)) - __uint_as_float(113u << 23);
  return __uint_as_float(__float_as_uint((h & 0x7c00u) ? magnitude : small) | sign);
}

// This lane's part of dot(row, x).
template <int Type>
__device__ __forceinline__ float lane_dot(const char* row, const float* x, int n, int lane) {
  float sum = 0.0f;
  if (Type != kQ8) {
    // A warp runs in order and stalls at the first use of a load: kLoads loads of the weights are issued before any
    // of them is used, or each would wait for memory on its own.
    constexpr int kLoads = 8;
    for (int base = lane * 4; base < n; base += 128 * kLoads) {
      float4 w[kLoads], v[kLoads];
#pragma unroll
      for (int k = 0; k < kLoads; ++k) {
        const int i = base + 128 * k;
        if (i >= n) continue;
        if (Type == kF32) {
          w[k] = __ldg(reinterpret_cast<const float4*>(row) + i / 4);
        } else {
          const uint2 h = __ldg(reinterpret_cast<const uint2*>(row) + i / 4);
          w[k] = make_float4(half_value(h.x & 0xffffu), half_value(h.x >> 16), half_value(h.y & 0xffffu), half_value(h.y >> 16));
        }
        v[k] = __ldg(reinterpret_cast<const float4*>(x) + i / 4);
      }
#pragma unroll
      for (int k = 0; k < kLoads; ++k)
        if (base + 128 * k < n) sum = fmaf(w[k].x, v[k].x, fmaf(w[k].y, v[k].y, fmaf(w[k].z, v[k].z, fmaf(w[k].w, v[k].w, sum))));
    }
  } else {
    // Q8_0: blocks of a float16 scale and 32 int8 values, 34 bytes, so a block starts on a word or two bytes
    // after one. Either way 9 words hold it.
    for (int block = lane; block < n / 32; block += 32) {
      const char* at = row + block * 34;
      const bool odd = reinterpret_cast<size_t>(at) & 2;
      const unsigned* p = reinterpret_cast<const unsigned*>(at - (odd ? 2 : 0));
      const unsigned first = __ldg(p);
      const float scale = half_value(odd ? first >> 16 : first & 0xffffu);
      const float* v = x + block * 32;
      float part = 0.0f;
#pragma unroll
      for (int j = 0; j < 8; ++j) {
        unsigned w;
        if (odd) w = __ldg(p + 1 + j);
        else w = __funnelshift_r(j ? __ldg(p + j) : first, __ldg(p + j + 1), 16);
        part = fmaf(static_cast<float>(static_cast<signed char>(w)), __ldg(v + 4 * j), part);
        part = fmaf(static_cast<float>(static_cast<signed char>(w >> 8)), __ldg(v + 4 * j + 1), part);
        part = fmaf(static_cast<float>(static_cast<signed char>(w >> 16)), __ldg(v + 4 * j + 2), part);
        part = fmaf(static_cast<float>(static_cast<signed char>(w >> 24)), __ldg(v + 4 * j + 3), part);
      }
      sum += part * scale;
    }
  }
  return sum;
}

__device__ __forceinline__ float silu_value(float v) { return v / (1.0f + __expf(-v)); }

// y = act(W x + bias). With kSwiglu, W has 2 * out rows and y[o] = silu(row o . x) * (row out + o . x).
// kGateAdd: y[o] += value * gate[o].
enum Epilogue : int { kPlain, kSilu, kSwiglu, kGateAdd };

template <int Type, int Act>
__global__ void __launch_bounds__(kGemvThreads) gemv(Matrix w, const float* x, const float* bias, float* y,
                                                    const float* gate) {
  const int lane = threadIdx.x & 31;
  const int first = (blockIdx.x * (kGemvThreads / 32) + (threadIdx.x >> 5)) * kRows;
  for (int r = 0; r < kRows; ++r) {
    const int o = first + r;
    if (o >= w.out) return;
    float value = warp_sum(lane_dot<Type>(w.data + o * w.stride, x, w.in, lane));
    if (Act == kSwiglu) {
      const float partner = warp_sum(lane_dot<Type>(w.data + (w.out + o) * w.stride, x, w.in, lane));
      value = silu_value(value) * partner;
    }
    if (lane == 0) {
      if (bias) value += bias[o];
      y[o] = Act == kSilu ? silu_value(value) : Act == kGateAdd ? y[o] + value * gate[o] : value;
    }
  }
}

// Several plain projections of one input as one kernel: block row y takes job y.
struct Job {
  Matrix w;
  const float* bias;
  float* y;
};

template <int Type>
__global__ void __launch_bounds__(kGemvThreads) gemv_many(const Job* jobs, const float* x) {
  const Job j = jobs[blockIdx.y];
  const int lane = threadIdx.x & 31;
  const int o = blockIdx.x * (kGemvThreads / 32) + (threadIdx.x >> 5);
  if (o >= j.w.out) return;
  const float value = warp_sum(lane_dot<Type>(j.w.data + o * j.w.stride, x, j.w.in, lane));
  if (lane == 0) j.y[o] = value + j.bias[o];
}

// ------------------------------------------------------------------------------------------- one-block kernels
constexpr int kBlock = 256;

__device__ __forceinline__ float block_sum(float v, float* shared) {  // every thread gets the block's sum
  v = warp_sum(v);
  if ((threadIdx.x & 31) == 0) shared[threadIdx.x >> 5] = v;
  __syncthreads();
  float total = 0.0f;
#pragma unroll
  for (int i = 0; i < kBlock / 32; ++i) total += shared[i];
  __syncthreads();
  return total;
}

// y = x / rms(x) * scale
__device__ __forceinline__ void rms_norm(const float* x, const float* scale, float* y, int n, float* shared) {
  float squares = 0.0f;
  for (int i = threadIdx.x; i < n; i += kBlock) squares = fmaf(x[i], x[i], squares);
  const float inverse = rsqrtf(block_sum(squares, shared) / n + 1.0e-6f);
  for (int i = threadIdx.x; i < n; i += kBlock) y[i] = x[i] * inverse * scale[i];
  __syncthreads();
}

__global__ void __launch_bounds__(kBlock) k_norm(const float* x, const float* scale, float* y, int n) {
  __shared__ float shared[kBlock / 32];
  rms_norm(x, scale, y, n, shared);
}

// x += rms(update) * post, then (with next) h = rms(x) * next: the residual and the following norm in one kernel.
__global__ void __launch_bounds__(kBlock) k_residual(float* x, float* update, const float* post, const float* next,
                                                     float* h) {
  __shared__ float shared[kBlock / 32];
  rms_norm(update, post, update, kWidth, shared);
  for (int i = threadIdx.x; i < kWidth; i += kBlock) x[i] += update[i];
  __syncthreads();
  if (next) rms_norm(x, next, h, kWidth, shared);
}

// A head's 64 values, RMS normalized and rotated (adjacent components, over the full head width): one pair a lane.
__device__ __forceinline__ void rotated(const float* in, const float* scale, int at, int lane, float* out) {
  const float a = in[2 * lane], b = in[2 * lane + 1];
  const float inverse = rsqrtf(warp_sum(a * a + b * b) / kHead + 1.0e-6f);
  const float u = a * inverse * scale[2 * lane], v = b * inverse * scale[2 * lane + 1];
  float sine, cosine;
  sincosf(at * __powf(10000.0f, -2.0f * lane / kHead), &sine, &cosine);
  out[2 * lane] = u * cosine - v * sine;
  out[2 * lane + 1] = u * sine + v * cosine;
}

// One block per query head: its query, this frame's key and mixed value, softmax attention over cache rows
// 0..position, and the output gate. Heads 0-4 read key-value head 0 and heads 5-9 head 1; the first head of each
// writes that head's new cache row, which the others do not read from memory.
__global__ void __launch_bounds__(kBlock) k_attend(const float* qgkv, const float* q_norm, const float* k_norm,
                                                   const float* mix, float* first, float* keys, float* values,
                                                   float* out, const int* position, int layer) {
  extern __shared__ float scores[];
  __shared__ float reduce[kBlock / 32];
  __shared__ float partial[kBlock];
  __shared__ __align__(16) float own[3 * kHead];  // the query, the new key, the new value
  const int head = blockIdx.x, at = *position, rows = at + 1, kv = head / (kHeads / 2);
  const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
  float* query = own;
  float* key = own + kHead;
  float* value = own + 2 * kHead;
  if (warp == 0) rotated(qgkv + head * kHead, q_norm, at, lane, query);
  if (warp == 1) rotated(qgkv + 2 * kWidth + kv * kHead, k_norm, at, lane, key);
  if (threadIdx.x < kHead) {
    const int i = kv * kHead + threadIdx.x;
    const float v = qgkv[2 * kWidth + kKv + i];
    value[threadIdx.x] = layer == 0 ? v : v * (1.0f - mix[kv]) + first[i] * mix[kv];
  }
  __syncthreads();
  if (head == kv * (kHeads / 2) && threadIdx.x < kHead) {
    keys[static_cast<size_t>(at) * kKv + kv * kHead + threadIdx.x] = key[threadIdx.x];
    values[static_cast<size_t>(at) * kKv + kv * kHead + threadIdx.x] = value[threadIdx.x];
    if (layer == 0) first[kv * kHead + threadIdx.x] = value[threadIdx.x];
  }
  const float4* q4 = reinterpret_cast<const float4*>(query);
  for (int r = threadIdx.x; r < rows; r += kBlock) {
    const float4* k = r == at ? reinterpret_cast<const float4*>(key)
                              : reinterpret_cast<const float4*>(keys + static_cast<size_t>(r) * kKv + kv * kHead);
    float dot = 0.0f;
#pragma unroll
    for (int i = 0; i < kHead / 4; ++i) {
      const float4 a = q4[i], b = k[i];
      dot = fmaf(a.x, b.x, fmaf(a.y, b.y, fmaf(a.z, b.z, fmaf(a.w, b.w, dot))));
    }
    scores[r] = dot * 0.125f;
  }
  __syncthreads();
  float peak = -INFINITY;
  for (int r = threadIdx.x; r < rows; r += kBlock) peak = fmaxf(peak, scores[r]);
#pragma unroll
  for (int o = 16; o > 0; o >>= 1) peak = fmaxf(peak, __shfl_xor_sync(0xffffffffu, peak, o));
  if (lane == 0) reduce[warp] = peak;
  __syncthreads();
  peak = -INFINITY;
#pragma unroll
  for (int i = 0; i < kBlock / 32; ++i) peak = fmaxf(peak, reduce[i]);
  __syncthreads();
  float total = 0.0f;
  for (int r = threadIdx.x; r < rows; r += kBlock) {
    scores[r] = __expf(scores[r] - peak);
    total += scores[r];
  }
  total = block_sum(total, reduce);
  // Thread (j, part): value component j over every fourth row of the cache before this frame.
  const int j = threadIdx.x % kHead, part = threadIdx.x / kHead;
  float sum = 0.0f;
  constexpr int kStride = kBlock / kHead, kLoads = 8;
  for (int base = part; base < at; base += kStride * kLoads) {  // loads first, as in lane_dot
    float v[kLoads];
#pragma unroll
    for (int k = 0; k < kLoads; ++k)
      if (base + kStride * k < at) v[k] = values[static_cast<size_t>(base + kStride * k) * kKv + kv * kHead + j];
#pragma unroll
    for (int k = 0; k < kLoads; ++k)
      if (base + kStride * k < at) sum = fmaf(scores[base + kStride * k], v[k], sum);
  }
  if (part == 0) sum = fmaf(scores[at], value[j], sum);
  partial[threadIdx.x] = sum;
  __syncthreads();
  if (part == 0) {
    float all = 0.0f;
#pragma unroll
    for (int p = 0; p < kBlock / kHead; ++p) all += partial[p * kHead + j];
    const int i = head * kHead + j;
    out[i] = all / total / (1.0f + __expf(-qgkv[kWidth + i]));
  }
}

__global__ void k_silu_add(float* c, const float* time) {  // c = silu(c + time)
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < kFlow) c[i] = silu_value(c[i] + time[i]);
}

// y = layernorm(x) (with an affine when scale is set), then y * (mods[1] + 1) + mods[0].
__global__ void __launch_bounds__(kBlock) k_modulate(const float* x, const float* scale, const float* bias,
                                                     const float* mods, float* y) {
  __shared__ float shared[kBlock / 32];
  float sum = 0.0f;
  for (int i = threadIdx.x; i < kFlow; i += kBlock) sum += x[i];
  const float mean = block_sum(sum, shared) / kFlow;
  float squares = 0.0f;
  for (int i = threadIdx.x; i < kFlow; i += kBlock) squares = fmaf(x[i] - mean, x[i] - mean, squares);
  const float inverse = rsqrtf(block_sum(squares, shared) / kFlow + 1.0e-6f);
  for (int i = threadIdx.x; i < kFlow; i += kBlock) {
    float v = (x[i] - mean) * inverse;
    if (scale) v = v * scale[i] + bias[i];
    y[i] = v * (mods[kFlow + i] + 1.0f) + mods[i];
  }
}

__global__ void k_add(float* y, const float* a, const float* b, int n) {
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < n) y[i] = a[i] + b[i];
}

// ------------------------------------------------------------------------------------------------ Vocos kernels
// y[t * out + o] = dot(row o of w, x[t * in ...]) + bias[o] for `frames` rows of x: one warp per output. The lanes
// split the columns and each accumulates 32 frames at once, so that its loads do not wait for one another (a lane
// per frame instead reads the weights one dependent load at a time, which made a push 1.3 ms). With gelu the
// result goes through it; with a residual it is residual + result * gamma.
enum Tail : int { kBias, kGelu, kResidual };

template <int Type, int Act>
__global__ void __launch_bounds__(256) gemm(Matrix w, const float* x, int frames, const float* bias, float* y,
                                            const float* residual, const float* gamma) {
  const int o = blockIdx.x * (blockDim.x / 32) + (threadIdx.x >> 5), lane = threadIdx.x & 31;
  if (o >= w.out) return;
  const char* row = w.data + o * w.stride;
  for (int start = 0; start < frames; start += 32) {
    const int count = frames - start < 32 ? frames - start : 32;
    float sum[32];
#pragma unroll
    for (int t = 0; t < 32; ++t) sum[t] = 0.0f;
    for (int i = lane; i < w.in / 4; i += 32) {
      float4 b;
      if (Type == kF32) {
        b = __ldg(reinterpret_cast<const float4*>(row) + i);
      } else {
        const uint2 h = __ldg(reinterpret_cast<const uint2*>(row) + i);
        b = make_float4(half_value(h.x & 0xffffu), half_value(h.x >> 16), half_value(h.y & 0xffffu), half_value(h.y >> 16));
      }
      const float4* v = reinterpret_cast<const float4*>(x + static_cast<size_t>(start) * w.in) + i;
#pragma unroll
      for (int t = 0; t < 32; ++t) {
        if (t >= count) continue;
        const float4 a = __ldg(v + static_cast<size_t>(t) * (w.in / 4));
        sum[t] = fmaf(a.x, b.x, fmaf(a.y, b.y, fmaf(a.z, b.z, fmaf(a.w, b.w, sum[t]))));
      }
    }
#pragma unroll
    for (int t = 0; t < 32; ++t) {
      if (t >= count) continue;
      float value = warp_sum(sum[t]);
      if (lane) continue;
      value += bias[o];
      if (Act == kGelu) value = 0.5f * value * (1.0f + erff(value * 0.70710678118654752f));
      const size_t at = static_cast<size_t>(start + t) * w.out + o;
      if (Act == kResidual) value = residual[at] + value * gamma[o];
      y[at] = value;
    }
  }
}

// A warp's 20 values per lane of one 640-wide row, layer normalized across the warp and written out.
__device__ __forceinline__ void norm_row(float (&v)[20], int lane, const float* scale, const float* bias, float* y) {
  float sum = 0.0f;
#pragma unroll
  for (int k = 0; k < 20; ++k) sum += v[k];
  const float mean = warp_sum(sum) / kWidth;
  float squares = 0.0f;
#pragma unroll
  for (int k = 0; k < 20; ++k) squares = fmaf(v[k] - mean, v[k] - mean, squares);
  const float inverse = rsqrtf(warp_sum(squares) / kWidth + 1.0e-6f);
#pragma unroll
  for (int k = 0; k < 20; ++k) {
    const int c = k * 32 + lane;
    y[c] = (v[k] - mean) * inverse * scale[c] + bias[c];
  }
}

__global__ void __launch_bounds__(256) k_norm_rows(const float* x, int frames, const float* scale, const float* bias,
                                                   float* y) {
  const int t = blockIdx.x * (blockDim.x / 32) + (threadIdx.x >> 5), lane = threadIdx.x & 31;
  if (t >= frames) return;
  float v[20];
#pragma unroll
  for (int k = 0; k < 20; ++k) v[k] = x[static_cast<size_t>(t) * kWidth + k * 32 + lane];
  norm_row(v, lane, scale, bias, y + static_cast<size_t>(t) * kWidth);
}

// The depthwise convolution (7 taps, weights [tap + 7 * channel]) and the layer norm after it.
__global__ void __launch_bounds__(256) k_depthwise(const float* window, int frames, const float* kernel,
                                                   const float* conv_bias, const float* scale, const float* bias,
                                                   float* y) {
  const int t = blockIdx.x * (blockDim.x / 32) + (threadIdx.x >> 5), lane = threadIdx.x & 31;
  if (t >= frames) return;
  float v[20];
#pragma unroll
  for (int k = 0; k < 20; ++k) {
    const int c = k * 32 + lane;
    float value = conv_bias[c];
#pragma unroll
    for (int tap = 0; tap < 7; ++tap)
      value = fmaf(window[static_cast<size_t>(t + tap) * kWidth + c], kernel[tap + 7 * c], value);
    v[k] = value;
  }
  norm_row(v, lane, scale, bias, y + static_cast<size_t>(t) * kWidth);
}

void check(cudaError_t status, const char* what) {
  if (status != cudaSuccess) throw std::runtime_error(std::string("Pokka CUDA ") + what + ": " + cudaGetErrorString(status));
}

template <int Act>
void launch_gemv(cudaStream_t stream, const Matrix& w, const float* x, const float* bias, float* y,
                 const float* gate = nullptr) {
  const dim3 grid((w.out + kRows * (kGemvThreads / 32) - 1) / (kRows * (kGemvThreads / 32)));
  if (w.type == kF32) gemv<kF32, Act><<<grid, kGemvThreads, 0, stream>>>(w, x, bias, y, gate);
  else if (w.type == kF16) gemv<kF16, Act><<<grid, kGemvThreads, 0, stream>>>(w, x, bias, y, gate);
  else gemv<kQ8, Act><<<grid, kGemvThreads, 0, stream>>>(w, x, bias, y, gate);
}

}  // namespace

struct Step::Data {
  StepWeights w;
  cudaStream_t stream = nullptr;
  cudaGraph_t graph = nullptr;
  cudaGraphExec_t exec = nullptr;
  float* device = nullptr;    // every activation of a frame
  float* constants = nullptr; // the gates of the value mixing
  float* host = nullptr;      // pinned: [position, previous, noise] in, [eos, latent] out
  float *position, *previous, *noise, *eos, *latent, *x, *h, *qgkv, *first, *attended, *update, *active,
      *c, *f, *n, *hidden, *mods, *velocity;
  Job* jobs = nullptr;  // the seven modulation projections
  int capacity = 0;

  static constexpr int kIn = 1 + kLatent + kLatent, kOut = 1 + kLatent;

  void launch(const Cache& cache) {
    const auto s = stream;
    const int* at = reinterpret_cast<const int*>(position);
    launch_gemv<kPlain>(s, w.input, previous, nullptr, x);
    k_norm<<<1, kBlock, 0, s>>>(x, w.blocks[0].norm1, h, kWidth);
    for (int layer = 0; layer < kLayers; ++layer) {
      const auto& b = w.blocks[layer];
      launch_gemv<kPlain>(s, b.qgkv, h, nullptr, qgkv);
      k_attend<<<kHeads, kBlock, capacity * sizeof(float), s>>>(qgkv, b.q_norm, b.k_norm, constants + 2 * layer, first,
                                                                cache.keys[layer], cache.values[layer], attended, at, layer);
      launch_gemv<kPlain>(s, b.out, attended, nullptr, update);
      k_residual<<<1, kBlock, 0, s>>>(x, update, b.norm1_post, b.norm2, h);
      launch_gemv<kSwiglu>(s, b.up, h, nullptr, active);
      launch_gemv<kPlain>(s, b.down, active, nullptr, update);
      k_residual<<<1, kBlock, 0, s>>>(x, update, b.norm2_post,
                                      layer + 1 < kLayers ? w.blocks[layer + 1].norm1 : w.out_norm, h);
    }
    // h is now the LM's conditioning.
    launch_gemv<kPlain>(s, w.eos, h, w.eos_bias, eos);
    launch_gemv<kPlain>(s, w.flow_input.w, noise, w.flow_input.bias, f);
    launch_gemv<kPlain>(s, w.flow_cond.w, h, w.flow_cond.bias, c);
    k_silu_add<<<(kFlow + 255) / 256, 256, 0, s>>>(c, w.time);
    // The modulations depend on the conditioning alone: all seven at once.
    const dim3 grid((3 * kFlow) / (kGemvThreads / 32), kFlowLayers + 1);
    if (w.final_mods.w.type == kF32) gemv_many<kF32><<<grid, kGemvThreads, 0, s>>>(jobs, c);
    else if (w.final_mods.w.type == kF16) gemv_many<kF16><<<grid, kGemvThreads, 0, s>>>(jobs, c);
    else gemv_many<kQ8><<<grid, kGemvThreads, 0, s>>>(jobs, c);
    for (int i = 0; i < kFlowLayers; ++i) {
      const auto& block = w.flow[i];
      const float* modulation = mods + 3 * kFlow * i;
      k_modulate<<<1, kBlock, 0, s>>>(f, block.norm, block.norm_bias, modulation, n);
      launch_gemv<kSilu>(s, block.in.w, n, block.in.bias, hidden);
      launch_gemv<kGateAdd>(s, block.out.w, hidden, block.out.bias, f, modulation + 2 * kFlow);
    }
    k_modulate<<<1, kBlock, 0, s>>>(f, nullptr, nullptr, mods + 3 * kFlow * kFlowLayers, n);
    launch_gemv<kPlain>(s, w.final_linear.w, n, w.final_linear.bias, velocity);
    k_add<<<1, kLatent, 0, s>>>(latent, noise, velocity, kLatent);
  }

  void release_graph() {
    if (exec) cudaGraphExecDestroy(exec);
    if (graph) cudaGraphDestroy(graph);
    exec = nullptr;
    graph = nullptr;
  }
};

Step::Step(int device, const StepWeights& weights) : data_(new Data) {
  auto& d = *data_;
  d.w = weights;
  check(cudaSetDevice(device), "device");
  check(cudaStreamCreateWithFlags(&d.stream, cudaStreamNonBlocking), "stream");
  const int sizes[] = {1, kLatent, kLatent, 1, kLatent, kWidth, kWidth, 2 * (kWidth + kKv), kKv, kWidth,
                       kWidth, kFfn, kFlow, kFlow, kFlow, kFlow, (3 * kFlowLayers + 2) * kFlow, kLatent};
  float** slots[] = {&d.position, &d.previous, &d.noise, &d.eos, &d.latent, &d.x, &d.h, &d.qgkv, &d.first,
                     &d.attended, &d.update, &d.active, &d.c, &d.f, &d.n, &d.hidden, &d.mods,
                     &d.velocity};
  std::size_t total = 0;
  for (const int size : sizes) total += (size + 63) / 64 * 64;
  check(cudaMalloc(&d.device, total * sizeof(float)), "memory");
  std::size_t at = 0;
  for (std::size_t i = 0; i < std::size(sizes); ++i) {
    *slots[i] = d.device + at;
    at += (sizes[i] + 63) / 64 * 64;
  }
  Job jobs[kFlowLayers + 1];
  for (int i = 0; i <= kFlowLayers; ++i) {
    const auto& mods = i < kFlowLayers ? weights.flow[i].mods : weights.final_mods;
    jobs[i] = {mods.w, mods.bias, d.mods + 3 * kFlow * i};
  }
  check(cudaMalloc(&d.jobs, sizeof(jobs)), "memory");
  check(cudaMemcpy(d.jobs, jobs, sizeof(jobs), cudaMemcpyHostToDevice), "copy");
  check(cudaMalloc(&d.constants, 2 * kLayers * sizeof(float)), "memory");
  check(cudaMemcpy(d.constants, weights.mix, 2 * kLayers * sizeof(float), cudaMemcpyHostToDevice), "copy");
  check(cudaMallocHost(&d.host, (Data::kIn + Data::kOut) * sizeof(float)), "pinned memory");
}

Step::~Step() {
  auto& d = *data_;
  d.release_graph();
  if (d.device) cudaFree(d.device);
  if (d.constants) cudaFree(d.constants);
  if (d.jobs) cudaFree(d.jobs);
  if (d.host) cudaFreeHost(d.host);
  if (d.stream) cudaStreamDestroy(d.stream);
  delete data_;
}

// A score per cache row in 48 KB of shared memory.
int Step::limit() const { return 8192; }

void Step::prepare(const Cache& cache, int capacity) {
  auto& d = *data_;
  d.release_graph();
  d.capacity = capacity;
  check(cudaStreamBeginCapture(d.stream, cudaStreamCaptureModeThreadLocal), "capture");
  d.launch(cache);
  check(cudaStreamEndCapture(d.stream, &d.graph), "capture end");
  check(cudaGraphInstantiate(&d.exec, d.graph, nullptr, nullptr, 0), "graph");
}

float Step::run(int position, const float* previous, const float* noise, float* latent) {
  auto& d = *data_;
  *reinterpret_cast<int*>(d.host) = position;
  for (int i = 0; i < kLatent; ++i) {
    d.host[1 + i] = previous[i];
    d.host[1 + kLatent + i] = noise[i];
  }
  check(cudaMemcpyAsync(d.position, d.host, sizeof(float), cudaMemcpyHostToDevice, d.stream), "copy");
  check(cudaMemcpyAsync(d.previous, d.host + 1, kLatent * sizeof(float), cudaMemcpyHostToDevice, d.stream), "copy");
  check(cudaMemcpyAsync(d.noise, d.host + 1 + kLatent, kLatent * sizeof(float), cudaMemcpyHostToDevice, d.stream), "copy");
  check(cudaGraphLaunch(d.exec, d.stream), "launch");
  float* out = d.host + Data::kIn;
  check(cudaMemcpyAsync(out, d.eos, sizeof(float), cudaMemcpyDeviceToHost, d.stream), "copy");
  check(cudaMemcpyAsync(out + 1, d.latent, kLatent * sizeof(float), cudaMemcpyDeviceToHost, d.stream), "copy");
  check(cudaStreamSynchronize(d.stream), "frame");
  for (int i = 0; i < kLatent; ++i) latent[i] = out[1 + i];
  return out[0];
}

struct Vocoder::Data {
  static constexpr int kStages = 10, kSlice = 64, kRowsMax = kSlice * 8, kSpectrum = 962, kHistory = 6;
  static constexpr int kRight[kStages] = {1, 1, 1, 1, 1, 1, 0, 0, 0, 0};
  VocosWeights w;
  cudaStream_t stream = nullptr;
  float* device = nullptr;
  float* host = nullptr;  // pinned: the spectrum out
  float* staged = nullptr;  // pinned: columns in, which a copy may still be reading after a push that made no rows
  float *columns, *convolved, *upsampled, *normed, *wide, *spectrum, *spare, *windows[kStages];
  std::vector<float> latents;  // the pre convolution's history and new rows, on the host
  int held[kStages] = {};
  std::size_t waiting = 0;  // spectrum values of the last push that are still on their way to `host`
  bool delivered = false;

  void collect(std::vector<float>& out) {
    if (!waiting) return;
    check(cudaStreamSynchronize(stream), "vocoder");
    out.insert(out.end(), host, host + waiting);
    waiting = 0;
    delivered = true;
  }

  template <int Act>
  void product(const Linear& l, const float* x, int frames, float* y, const float* residual = nullptr,
               const float* gamma = nullptr) {
    const dim3 grid((l.w.out + 7) / 8);
    if (l.w.type == kF32) gemm<kF32, Act><<<grid, 256, 0, stream>>>(l.w, x, frames, l.bias, y, residual, gamma);
    else gemm<kF16, Act><<<grid, 256, 0, stream>>>(l.w, x, frames, l.bias, y, residual, gamma);
  }

  // Runs one slice; `count` latent rows, appended spectral rows go to `out`.
  void slice(const float* input, int count, bool flush, std::vector<float>& out) {
    // Stage 0: history, new latents and, when flushing, one row of zeros; 3 taps.
    latents.insert(latents.end(), input, input + static_cast<std::size_t>(count) * kLatent);
    if (count == 0 && !flush) return;
    std::vector<float> window = latents;
    if (flush) window.resize(window.size() + kLatent, 0.0f);
    else if (latents.size() > 2 * kLatent) latents.erase(latents.begin(), latents.end() - 2 * kLatent);
    int frames = static_cast<int>(window.size() / kLatent) - 2;
    frames = frames > 0 ? frames : 0;
    float* const first_input = windows[0] + static_cast<std::size_t>(held[0]) * kWidth;
    if (frames) {
      check(cudaStreamSynchronize(stream), "vocoder");
      for (int t = 0; t < frames; ++t)
        for (int c = 0; c < kLatent; ++c)
          for (int tap = 0; tap < 3; ++tap) staged[t * 96 + 3 * c + tap] = window[(t + tap) * kLatent + c];
      check(cudaMemcpyAsync(columns, staged, frames * 96 * sizeof(float), cudaMemcpyHostToDevice, stream), "copy");
      product<kBias>(w.pre, columns, frames, convolved);
      k_norm_rows<<<(frames + 7) / 8, 256, 0, stream>>>(convolved, frames, w.pre_norm, w.pre_norm_bias, convolved);
      product<kBias>(w.up, convolved, frames, upsampled);
      k_norm_rows<<<(frames * 8 + 7) / 8, 256, 0, stream>>>(upsampled, frames * 8, w.up_norm, w.up_norm_bias,
                                                           first_input);
    }
    int rows = frames * 8;  // new rows waiting at the end of the next stage's window
    for (int i = 0; i < kStages; ++i) {
      if (rows == 0 && !flush) return;
      float* const buffer = windows[i];
      int total = held[i] + rows;
      const int right = kRight[i];
      if (flush && right) {
        check(cudaMemsetAsync(buffer + static_cast<std::size_t>(total) * kWidth, 0, right * kWidth * sizeof(float), stream),
              "pad");
        total += right;
      }
      const int made = total > kHistory ? total - kHistory : 0;
      float* const next = i + 1 < kStages ? windows[i + 1] + static_cast<std::size_t>(held[i + 1]) * kWidth : normed;
      if (made) {
        const auto& b = w.blocks[i];
        // The block's output cannot overwrite its own residual rows, so it goes to the next stage's buffer.
        k_depthwise<<<(made + 7) / 8, 256, 0, stream>>>(buffer, made, b.kernel, b.bias, b.norm, b.norm_bias, spare);
        product<kGelu>(b.up, spare, made, wide);
        product<kResidual>(b.down, wide, made, next, buffer + static_cast<std::size_t>(6 - right) * kWidth, b.gamma);
      }
      if (!flush) {
        const int keep = total < kHistory ? total : kHistory;
        if (total > keep) {
          const auto bytes = static_cast<std::size_t>(keep) * kWidth * sizeof(float);
          check(cudaMemcpyAsync(spare, buffer + static_cast<std::size_t>(total - keep) * kWidth, bytes,
                                cudaMemcpyDeviceToDevice, stream), "keep");
          check(cudaMemcpyAsync(buffer, spare, bytes, cudaMemcpyDeviceToDevice, stream), "keep");
        }
        held[i] = keep;
      }
      rows = made;
    }
    if (rows == 0) return;
    k_norm_rows<<<(rows + 7) / 8, 256, 0, stream>>>(normed, rows, w.final_norm, w.final_norm_bias, normed);
    product<kBias>(w.head, normed, rows, spectrum);
    const auto values = static_cast<std::size_t>(rows) * kSpectrum;
    check(cudaMemcpyAsync(host, spectrum, values * sizeof(float), cudaMemcpyDeviceToHost, stream), "copy");
    waiting = values;
  }
};

Vocoder::Vocoder(int device, const VocosWeights& weights) : data_(new Data) {
  auto& d = *data_;
  d.w = weights;
  check(cudaSetDevice(device), "device");
  check(cudaStreamCreateWithFlags(&d.stream, cudaStreamNonBlocking), "stream");
  constexpr std::size_t rows = Data::kRowsMax + 16, window = rows * kWidth;
  const std::size_t total = Data::kSlice * 96 + Data::kSlice * kWidth + Data::kSlice * kWidth * 8 + window +
                            rows * 3 * kWidth + rows * Data::kSpectrum + window + Data::kStages * window;
  check(cudaMalloc(&d.device, total * sizeof(float)), "memory");
  float* at = d.device;
  const auto take = [&](std::size_t n) {
    float* p = at;
    at += n;
    return p;
  };
  d.columns = take(Data::kSlice * 96);
  d.convolved = take(Data::kSlice * kWidth);
  d.upsampled = take(Data::kSlice * kWidth * 8);
  d.normed = take(window);
  d.wide = take(rows * 3 * kWidth);
  d.spectrum = take(rows * Data::kSpectrum);
  d.spare = take(window);
  for (auto& w : d.windows) w = take(window);
  check(cudaMallocHost(&d.host, rows * Data::kSpectrum * sizeof(float)), "pinned memory");
  check(cudaMallocHost(&d.staged, Data::kSlice * 96 * sizeof(float)), "pinned memory");
  reset();
}

Vocoder::~Vocoder() {
  auto& d = *data_;
  if (d.device) cudaFree(d.device);
  if (d.host) cudaFreeHost(d.host);
  if (d.staged) cudaFreeHost(d.staged);
  if (d.stream) cudaStreamDestroy(d.stream);
  delete data_;
}

void Vocoder::reset() {
  auto& d = *data_;
  check(cudaStreamSynchronize(d.stream), "vocoder");  // a cancelled stream may have a push in flight
  d.waiting = 0;
  d.delivered = false;
  d.latents.assign(kLatent, 0.0f);
  for (int i = 0; i < Data::kStages; ++i) {
    d.held[i] = Data::kHistory - Data::kRight[i];
    check(cudaMemsetAsync(d.windows[i], 0, static_cast<std::size_t>(Data::kHistory) * kWidth * sizeof(float), d.stream),
          "clear");
  }
}

// Until the first rows are out a push waits for its own. After that it returns the rows of the push before it and
// leaves the new ones running, so that the Vocos runs beside the frames that follow instead of between them.
std::vector<float> Vocoder::push(std::span<const float> latents, bool flush) {
  std::vector<float> out;
  const int count = static_cast<int>(latents.size() / kLatent);
  for (int start = 0; start < count; start += Data::kSlice) {
    data_->collect(out);
    data_->slice(latents.data() + static_cast<std::size_t>(start) * kLatent,
                 count - start < Data::kSlice ? count - start : Data::kSlice, false, out);
  }
  if (flush) {
    data_->collect(out);
    data_->slice(nullptr, 0, true, out);
  }
  if (flush || !data_->delivered) data_->collect(out);
  return out;
}

}  // namespace mm_pokka::gpu

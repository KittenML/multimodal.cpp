// Pokka Mini's decode frame and Vocos as its own Metal kernels, the counterpart of pokka_step.cu.
// The bottleneck it addresses: a frame of the ggml graph is 952 nodes and about 600 Metal dispatches around single
// rows of activations, most of them moving or scaling a few hundred values, so the frame pays for dispatches and
// barriers far more than for the weights it reads. Here a frame is about 100 dispatches with fused epilogues. The
// weights are the model's own ggml buffer, wrapped without a copy.
#include "pokka_step.h"

#import <Foundation/Foundation.h>
#import <Metal/Metal.h>

#include <unistd.h>

#include <cstring>
#include <mutex>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace mm_pokka::gpu {
namespace {

constexpr int kWidth = 640, kHead = 64, kHeads = 10, kKv = 128, kFfn = 1920, kFlow = 768, kLatent = 32;
constexpr int kLayers = 12, kFlowLayers = 6;

const char* const kSource = R"MSL(
#include <metal_stdlib>
using namespace metal;

constant int kType [[function_constant(0)]];  // 0 float32, 1 float16, 2 Q8_0 weights
constant int kAct [[function_constant(1)]];   // the epilogue of a projection

constant constexpr uint kWidth = 640, kHead = 64, kKv = 128, kFlow = 768;

struct Shape { uint in, out, stride, extra; };

static inline float silu_value(float v) { return v / (1.0f + exp(-v)); }

// A SIMD group's rows of one projection: rows share the lane's loads of x.
constant constexpr uint kRows = 4;

// This lane's part of dot(row r, x) for `rows` rows that are `stride` bytes apart.
static inline void lane_dots(device const uchar* w, uint stride, uint rows, device const float* x, uint n, uint lane,
                             thread float* sum) {
  device const packed_float4* v = reinterpret_cast<device const packed_float4*>(x);
  for (uint r = 0; r < kRows; ++r) sum[r] = 0.0f;
  if (kType != 2) {
    for (uint i = lane; i < n / 4; i += 32) {
      const float4 value = float4(v[i]);
      for (uint r = 0; r < rows; ++r) {
        const float4 weight = kType == 0 ? float4(reinterpret_cast<device const packed_float4*>(w + r * stride)[i])
                                         : float4(half4(reinterpret_cast<device const packed_half4*>(w + r * stride)[i]));
        sum[r] += dot(weight, value);
      }
    }
  } else {
    // Q8_0: blocks of a float16 scale and 32 int8 values.
    for (uint block = lane; block < n / 32; block += 32) {
      float4 value[8];
      for (uint j = 0; j < 8; ++j) value[j] = float4(v[block * 8 + j]);
      for (uint r = 0; r < rows; ++r) {
        device const uchar* at = w + r * stride + block * 34;
        const float scale = float(*reinterpret_cast<device const half*>(at));
        device const packed_char4* q = reinterpret_cast<device const packed_char4*>(at + 2);
        float part = 0.0f;
        for (uint j = 0; j < 8; ++j) part += dot(float4(char4(q[j])), value[j]);
        sum[r] += part * scale;
      }
    }
  }
}

// y = act(W x + bias), one SIMD group per kRows output rows. kAct 2: W has 2 * out rows and y = silu(row o . x) *
// (row out + o . x). kAct 3: y += value * gate.
kernel void gemv(device const uchar* w [[buffer(0)]], device const float* x [[buffer(1)]],
                 device const float* bias [[buffer(2)]], device float* y [[buffer(3)]],
                 device const float* gate [[buffer(4)]], constant Shape& p [[buffer(5)]],
                 uint group [[threadgroup_position_in_grid]], uint lane [[thread_index_in_simdgroup]],
                 uint sg [[simdgroup_index_in_threadgroup]], uint sgs [[simdgroups_per_threadgroup]]) {
  const uint first = (group * sgs + sg) * kRows;
  if (first >= p.out) return;
  const uint rows = min(p.out - first, kRows);
  float sum[kRows], partner[kRows];
  lane_dots(w + first * p.stride, p.stride, rows, x, p.in, lane, sum);
  if (kAct == 2) lane_dots(w + (p.out + first) * p.stride, p.stride, rows, x, p.in, lane, partner);
  for (uint r = 0; r < rows; ++r) {
    float value = simd_sum(sum[r]);
    if (kAct == 2) value = silu_value(value) * simd_sum(partner[r]);
    if (lane) continue;
    const uint o = first + r;
    if (p.extra) value += bias[o];
    y[o] = kAct == 1 ? silu_value(value) : kAct == 3 ? y[o] + value * gate[o] : value;
  }
}

// y = x / rms(x) * scale, by one SIMD group; each lane owns every 32nd value.
static inline void rms_norm(device const float* x, device const float* scale, device float* y, uint n, uint lane) {
  float squares = 0.0f;
  for (uint i = lane; i < n; i += 32) squares += x[i] * x[i];
  const float inverse = rsqrt(simd_sum(squares) / n + 1.0e-6f);
  for (uint i = lane; i < n; i += 32) y[i] = x[i] * inverse * scale[i];
}

kernel void norm(device const float* x [[buffer(0)]], device const float* scale [[buffer(1)]],
                 device float* y [[buffer(2)]], uint lane [[thread_index_in_simdgroup]]) {
  rms_norm(x, scale, y, kWidth, lane);
}

// x += rms(update) * post, then h = rms(x) * next.
kernel void residual(device float* x [[buffer(0)]], device float* update [[buffer(1)]],
                     device const float* post [[buffer(2)]], device const float* next [[buffer(3)]],
                     device float* h [[buffer(4)]], uint lane [[thread_index_in_simdgroup]]) {
  rms_norm(update, post, update, kWidth, lane);
  for (uint i = lane; i < kWidth; i += 32) x[i] += update[i];
  rms_norm(x, next, h, kWidth, lane);
}

// A head's 64 values, RMS normalized and rotated (adjacent components, over the full head width): one pair a lane.
static inline void rotated(device const float* in, device const float* scale, int at, uint lane, threadgroup float* out) {
  const float a = in[2 * lane], b = in[2 * lane + 1];
  const float inverse = rsqrt(simd_sum(a * a + b * b) / kHead + 1.0e-6f);
  const float u = a * inverse * scale[2 * lane], v = b * inverse * scale[2 * lane + 1];
  float cosine;
  const float sine = sincos(at * pow(10000.0f, -2.0f * lane / kHead), cosine);
  out[2 * lane] = u * cosine - v * sine;
  out[2 * lane + 1] = u * sine + v * cosine;
}

// One threadgroup of 256 per query head: its query, this frame's key and mixed value, softmax attention over cache
// rows 0..position, and the output gate. The first head reading a key-value head writes its new cache row.
kernel void attend(device const float* qgkv [[buffer(0)]], device const float* q_norm [[buffer(1)]],
                   device const float* k_norm [[buffer(2)]], constant float2& mix [[buffer(3)]],
                   device float* first [[buffer(4)]], device float* keys [[buffer(5)]],
                   device float* values [[buffer(6)]], device float* out [[buffer(7)]],
                   device const int* position [[buffer(8)]], constant int& layer [[buffer(9)]],
                   threadgroup float* scores [[threadgroup(0)]], uint head [[threadgroup_position_in_grid]],
                   uint tid [[thread_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]],
                   uint sg [[simdgroup_index_in_threadgroup]]) {
  threadgroup float reduce[8];
  threadgroup float partial_[256];
  threadgroup float own[3 * 64];  // the query, the new key, the new value
  const int at = *position, rows = at + 1;
  const uint kv = head / 5;
  threadgroup float* query = own;
  threadgroup float* key = own + kHead;
  threadgroup float* value = own + 2 * kHead;
  if (sg == 0) rotated(qgkv + head * kHead, q_norm, at, lane, query);
  if (sg == 1) rotated(qgkv + 2 * kWidth + kv * kHead, k_norm, at, lane, key);
  if (tid < kHead) {
    const uint i = kv * kHead + tid;
    const float v = qgkv[2 * kWidth + kKv + i];
    value[tid] = layer == 0 ? v : v * (1.0f - mix[kv]) + first[i] * mix[kv];
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (head == kv * 5 && tid < kHead) {
    keys[at * kKv + kv * kHead + tid] = key[tid];
    values[at * kKv + kv * kHead + tid] = value[tid];
    if (layer == 0) first[kv * kHead + tid] = value[tid];
  }
  threadgroup const float4* q4 = reinterpret_cast<threadgroup const float4*>(query);
  threadgroup const float4* own_key = reinterpret_cast<threadgroup const float4*>(key);
  for (int r = tid; r < rows; r += 256) {
    float sum = 0.0f;
    if (r == at) {
      for (uint i = 0; i < kHead / 4; ++i) sum += dot(q4[i], own_key[i]);
    } else {
      device const float4* k = reinterpret_cast<device const float4*>(keys + r * kKv + kv * kHead);
      for (uint i = 0; i < kHead / 4; ++i) sum += dot(q4[i], k[i]);
    }
    scores[r] = sum * 0.125f;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  float peak = -INFINITY;
  for (int r = tid; r < rows; r += 256) peak = fmax(peak, scores[r]);
  peak = simd_max(peak);
  if (lane == 0) reduce[sg] = peak;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  peak = -INFINITY;
  for (uint i = 0; i < 8; ++i) peak = fmax(peak, reduce[i]);
  threadgroup_barrier(mem_flags::mem_threadgroup);
  float total = 0.0f;
  for (int r = tid; r < rows; r += 256) {
    scores[r] = exp(scores[r] - peak);
    total += scores[r];
  }
  total = simd_sum(total);
  if (lane == 0) reduce[sg] = total;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  total = 0.0f;
  for (uint i = 0; i < 8; ++i) total += reduce[i];
  // Thread (j, part): value component j over every fourth row of the cache before this frame.
  const uint j = tid % kHead, part = tid / kHead;
  float sum = 0.0f;
  for (int r = part; r < at; r += 4) sum += scores[r] * values[r * kKv + kv * kHead + j];
  if (part == 0) sum += scores[at] * value[j];
  partial_[tid] = sum;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (part == 0) {
    float all = 0.0f;
    for (uint p = 0; p < 4; ++p) all += partial_[p * kHead + j];
    const uint i = head * kHead + j;
    out[i] = all / total / (1.0f + exp(-qgkv[kWidth + i]));
  }
}

kernel void silu_add(device float* c [[buffer(0)]], device const float* time [[buffer(1)]],
                     uint i [[thread_position_in_grid]]) {
  c[i] = silu_value(c[i] + time[i]);
}

// y = layernorm(x) (with an affine when extra is set), then y * (mods[1] + 1) + mods[0].
kernel void modulate_rows(device const float* x [[buffer(0)]], device const float* scale [[buffer(1)]],
                          device const float* bias [[buffer(2)]], device const float* mods [[buffer(3)]],
                          device float* y [[buffer(4)]], constant int& affine [[buffer(5)]],
                          uint lane [[thread_index_in_simdgroup]]) {
  float sum = 0.0f;
  for (uint i = lane; i < kFlow; i += 32) sum += x[i];
  const float mean = simd_sum(sum) / kFlow;
  float squares = 0.0f;
  for (uint i = lane; i < kFlow; i += 32) squares += (x[i] - mean) * (x[i] - mean);
  const float inverse = rsqrt(simd_sum(squares) / kFlow + 1.0e-6f);
  for (uint i = lane; i < kFlow; i += 32) {
    float v = (x[i] - mean) * inverse;
    if (affine) v = v * scale[i] + bias[i];
    y[i] = v * (mods[kFlow + i] + 1.0f) + mods[i];
  }
}

kernel void add(device float* y [[buffer(0)]], device const float* a [[buffer(1)]], device const float* b [[buffer(2)]],
                uint i [[thread_position_in_grid]]) {
  y[i] = a[i] + b[i];
}

static inline float erf_value(float x) {  // Abramowitz and Stegun 7.1.26: within 1.5e-7
  const float t = 1.0f / (1.0f + 0.3275911f * fabs(x));
  const float p = t * (0.254829592f + t * (-0.284496736f + t * (1.421413741f + t * (-1.453152027f + t * 1.061405429f))));
  return copysign(1.0f - p * exp(-x * x), x);
}

// y[t * out + o] = dot(row o of w, x[t * in ...]) + bias[o] for `extra` rows of x: one SIMD group per output, whose
// lanes split the columns and accumulate 32 rows at once. kAct 1: gelu. kAct 2: residual + value * gamma.
kernel void gemm(device const uchar* w [[buffer(0)]], device const float* x [[buffer(1)]],
                 device const float* bias [[buffer(2)]], device float* y [[buffer(3)]],
                 device const float* residual_rows [[buffer(4)]], constant Shape& p [[buffer(5)]],
                 device const float* gamma [[buffer(6)]], uint o [[threadgroup_position_in_grid]],
                 uint lane [[thread_index_in_simdgroup]]) {
  device const uchar* row = w + o * p.stride;
  const uint frames = p.extra, quarter = p.in / 4;
  for (uint start = 0; start < frames; start += 32) {
    const uint count = min(frames - start, 32u);
    float sum[32];
    for (uint t = 0; t < 32; ++t) sum[t] = 0.0f;
    for (uint i = lane; i < quarter; i += 32) {
      const float4 b = kType == 0 ? float4(reinterpret_cast<device const packed_float4*>(row)[i])
                                  : float4(half4(reinterpret_cast<device const packed_half4*>(row)[i]));
      device const packed_float4* v = reinterpret_cast<device const packed_float4*>(x + start * p.in) + i;
      for (uint t = 0; t < count; ++t) sum[t] += dot(float4(v[t * quarter]), b);
    }
    for (uint t = 0; t < count; ++t) {
      float value = simd_sum(sum[t]);
      if (lane) continue;
      value += bias[o];
      if (kAct == 1) value = 0.5f * value * (1.0f + erf_value(value * 0.70710678118654752f));
      const uint at = (start + t) * p.out + o;
      if (kAct == 2) value = residual_rows[at] + value * gamma[o];
      y[at] = value;
    }
  }
}

// gemm for 8 outputs and 8 rows a SIMD group, on the GPU's 8 x 8 matrix units: in a multiple of 8. Rows past
// `extra` up to the next multiple of 8 are computed from whatever follows and not stored.
kernel void gemm_tiles(device const uchar* w [[buffer(0)]], device const float* x [[buffer(1)]],
                       device const float* bias [[buffer(2)]], device float* y [[buffer(3)]],
                       device const float* residual_rows [[buffer(4)]], constant Shape& p [[buffer(5)]],
                       device const float* gamma [[buffer(6)]], uint2 tile [[threadgroup_position_in_grid]],
                       uint lane [[thread_index_in_simdgroup]]) {
  threadgroup float out_tile[64];
  const uint o = tile.x * 8, t = tile.y * 8;
  simdgroup_float8x8 sum = simdgroup_float8x8(0.0f);
  for (uint i = 0; i < p.in; i += 8) {
    simdgroup_float8x8 b;
    simdgroup_load(b, x + t * p.in + i, p.in, ulong2(0, 0), true);  // [in, row]
    if (kType == 0) {
      simdgroup_float8x8 a;
      simdgroup_load(a, reinterpret_cast<device const float*>(w + o * p.stride) + i, p.stride / 4);
      simdgroup_multiply_accumulate(sum, a, b, sum);
    } else {
      simdgroup_half8x8 a;
      simdgroup_load(a, reinterpret_cast<device const half*>(w + o * p.stride) + i, p.stride / 2);
      simdgroup_multiply_accumulate(sum, a, b, sum);
    }
  }
  simdgroup_store(sum, out_tile, 8);  // [output, row]
  threadgroup_barrier(mem_flags::mem_threadgroup);
  for (uint e = lane; e < 64; e += 32) {
    const uint r = e / 8, c = e % 8;
    if (o + r >= p.out || t + c >= p.extra) continue;
    float value = out_tile[e] + bias[o + r];
    if (kAct == 1) value = 0.5f * value * (1.0f + erf_value(value * 0.70710678118654752f));
    const uint at = (t + c) * p.out + o + r;
    if (kAct == 2) value = residual_rows[at] + value * gamma[o + r];
    y[at] = value;
  }
}

// A lane's 20 values of one 640-wide row, layer normalized across the SIMD group and written out.
static inline void norm_row(thread float* v, uint lane, device const float* scale, device const float* bias,
                            device float* y) {
  float sum = 0.0f;
  for (uint k = 0; k < 20; ++k) sum += v[k];
  const float mean = simd_sum(sum) / kWidth;
  float squares = 0.0f;
  for (uint k = 0; k < 20; ++k) squares += (v[k] - mean) * (v[k] - mean);
  const float inverse = rsqrt(simd_sum(squares) / kWidth + 1.0e-6f);
  for (uint k = 0; k < 20; ++k) {
    const uint c = k * 32 + lane;
    y[c] = (v[k] - mean) * inverse * scale[c] + bias[c];
  }
}

kernel void norm_rows(device const float* x [[buffer(0)]], device const float* scale [[buffer(1)]],
                      device const float* bias [[buffer(2)]], device float* y [[buffer(3)]],
                      uint t [[threadgroup_position_in_grid]], uint lane [[thread_index_in_simdgroup]]) {
  float v[20];
  for (uint k = 0; k < 20; ++k) v[k] = x[t * kWidth + k * 32 + lane];
  norm_row(v, lane, scale, bias, y + t * kWidth);
}

// The depthwise convolution (7 taps, weights [tap + 7 * channel]) and the layer norm after it.
kernel void depthwise(device const float* window [[buffer(0)]], device const float* taps [[buffer(1)]],
                      device const float* conv_bias [[buffer(2)]], device const float* scale [[buffer(3)]],
                      device const float* bias [[buffer(4)]], device float* y [[buffer(5)]],
                      uint t [[threadgroup_position_in_grid]], uint lane [[thread_index_in_simdgroup]]) {
  float v[20];
  for (uint k = 0; k < 20; ++k) {
    const uint c = k * 32 + lane;
    float value = conv_bias[c];
    for (uint tap = 0; tap < 7; ++tap) value += window[(t + tap) * kWidth + c] * taps[tap + 7 * c];
    v[k] = value;
  }
  norm_row(v, lane, scale, bias, y + t * kWidth);
}
)MSL";

[[noreturn]] void fail(const std::string& what, NSError* error = nil) {
  throw std::runtime_error("Pokka Metal " + what + (error ? std::string(": ") + error.localizedDescription.UTF8String : ""));
}

// The device, its kernels, and the buffers the kernels' pointers are in.
struct Context {
  id<MTLDevice> device;
  id<MTLCommandQueue> queue;
  id<MTLLibrary> library;
  struct Held {
    Region region;
    id<MTLBuffer> buffer;
    std::size_t skew;  // bytes of the first page before the region
  };
  std::vector<Held> buffers;
  id<MTLComputePipelineState> norm, residual, attend, silu_add, modulate, add, norm_rows, depthwise;

  Context() {
    device = MTLCreateSystemDefaultDevice();
    if (!device || ![device supportsFamily:MTLGPUFamilyApple7]) fail("needs an Apple7 GPU or newer");
    queue = [device newCommandQueue];
    library = compiled(device);
  }

  // The step and the Vocos share one compile of the kernels.
  static id<MTLLibrary> compiled(id<MTLDevice> device) {
    static std::mutex mutex;
    static id<MTLLibrary> library;
    std::lock_guard lock(mutex);
    if (!library || library.device != device) {
      NSError* error = nil;
      library = [device newLibraryWithSource:@(kSource) options:[MTLCompileOptions new] error:&error];
      if (!library) fail("kernels", error);
    }
    return library;
  }

  id<MTLComputePipelineState> pipeline(NSString* name, int type = -1, int act = 0) {
    NSError* error = nil;
    id<MTLFunction> function = nil;
    if (type < 0) {
      function = [library newFunctionWithName:name];
    } else {
      MTLFunctionConstantValues* constants = [MTLFunctionConstantValues new];
      [constants setConstantValue:&type type:MTLDataTypeInt atIndex:0];
      [constants setConstantValue:&act type:MTLDataTypeInt atIndex:1];
      function = [library newFunctionWithName:name constantValues:constants error:&error];
    }
    if (!function) fail(name.UTF8String, error);
    id<MTLComputePipelineState> state = [device newComputePipelineStateWithFunction:function error:&error];
    if (!state) fail(name.UTF8String, error);
    if (state.threadExecutionWidth != 32) fail("needs a SIMD width of 32");
    return state;
  }

  // Wraps the pages of a ggml buffer (which Apple's unified memory shares with the GPU) without a copy. The buffer
  // starts and ends inside a page, so the Metal buffer covers the whole pages around it.
  void wrap(const Region& region) {
    if (!region.data) return;
    for (const auto& held : buffers)
      if (held.region.data == region.data) return;
    const auto page = static_cast<std::uintptr_t>(getpagesize());
    const auto at = reinterpret_cast<std::uintptr_t>(region.data);
    const auto skew = at % page;
    id<MTLBuffer> buffer = [device newBufferWithBytesNoCopy:reinterpret_cast<void*>(at - skew)
                                                     length:(skew + region.size + page - 1) / page * page
                                                    options:MTLResourceStorageModeShared
                                                deallocator:nil];
    if (!buffer) fail("cannot wrap a model buffer");
    buffers.push_back({region, buffer, skew});
  }

  id<MTLBuffer> allocate(std::size_t bytes) {
    id<MTLBuffer> buffer = [device newBufferWithLength:bytes options:MTLResourceStorageModeShared];
    if (!buffer) fail("memory");
    std::memset(buffer.contents, 0, bytes);
    buffers.push_back({Region{buffer.contents, bytes}, buffer, 0});
    return buffer;
  }

  std::pair<id<MTLBuffer>, NSUInteger> find(const void* pointer) const {
    const auto at = reinterpret_cast<std::uintptr_t>(pointer);
    for (const auto& held : buffers) {
      const auto start = reinterpret_cast<std::uintptr_t>(held.region.data);
      if (at >= start && at < start + held.region.size) return {held.buffer, held.skew + (at - start)};
    }
    fail("pointer outside the model's buffers");
  }

  void bind(id<MTLComputeCommandEncoder> encoder, std::initializer_list<const void*> pointers) const {
    NSUInteger index = 0;
    for (const void* pointer : pointers) {
      if (pointer) {
        const auto [buffer, offset] = find(pointer);
        [encoder setBuffer:buffer offset:offset atIndex:index];
      }
      ++index;
    }
  }
};

struct Shape {
  std::uint32_t in, out, stride, extra;
};

void groups(id<MTLComputeCommandEncoder> encoder, NSUInteger count, NSUInteger threads) {
  [encoder dispatchThreadgroups:MTLSizeMake(count, 1, 1) threadsPerThreadgroup:MTLSizeMake(threads, 1, 1)];
}

}  // namespace

struct Step::Data {
  StepWeights w;
  Context context;
  id<MTLComputePipelineState> gemv[3][4];
  id<MTLBuffer> scratch;
  float *position, *previous, *noise, *eos, *latent, *x, *h, *qgkv, *first, *attended, *update, *active,
      *c, *f, *n, *hidden, *mods, *velocity, *no_bias;
  Cache cache{};
  int capacity = 0;

  void project(id<MTLComputeCommandEncoder> e, const Matrix& m, const float* input, const float* bias, float* y,
               int act = 0, const float* gate = nullptr) {
    [e setComputePipelineState:gemv[m.type][act]];
    context.bind(e, {m.data, input, bias ? bias : no_bias, y, gate ? gate : no_bias});
    const Shape shape{std::uint32_t(m.in), std::uint32_t(m.out), std::uint32_t(m.stride), bias ? 1u : 0u};
    [e setBytes:&shape length:sizeof(shape) atIndex:5];
    groups(e, (m.out + 31) / 32, 256);
  }

  void vector(id<MTLComputeCommandEncoder> e, id<MTLComputePipelineState> state,
              std::initializer_list<const void*> pointers) {
    [e setComputePipelineState:state];
    context.bind(e, pointers);
    groups(e, 1, 32);
  }

  void modulate(id<MTLComputeCommandEncoder> e, const float* input, const float* scale, const float* bias,
                const float* modulation, float* y) {
    [e setComputePipelineState:context.modulate];
    context.bind(e, {input, scale ? scale : no_bias, bias ? bias : no_bias, modulation, y});
    const int affine = scale ? 1 : 0;
    [e setBytes:&affine length:sizeof(affine) atIndex:5];
    groups(e, 1, 32);
  }

  void encode(id<MTLComputeCommandEncoder> e) {
    project(e, w.input, previous, nullptr, x);
    vector(e, context.norm, {x, w.blocks[0].norm1, h});
    for (int layer = 0; layer < kLayers; ++layer) {
      const auto& b = w.blocks[layer];
      project(e, b.qgkv, h, nullptr, qgkv);
      [e setComputePipelineState:context.attend];
      context.bind(e, {qgkv, b.q_norm, b.k_norm, nullptr, first, cache.keys[layer], cache.values[layer], attended,
                       position});
      [e setBytes:w.mix + 2 * layer length:2 * sizeof(float) atIndex:3];
      [e setBytes:&layer length:sizeof(layer) atIndex:9];
      [e setThreadgroupMemoryLength:capacity * sizeof(float) atIndex:0];
      groups(e, kHeads, 256);
      project(e, b.out, attended, nullptr, update);
      vector(e, context.residual, {x, update, b.norm1_post, b.norm2, h});
      project(e, b.up, h, nullptr, active, 2);
      project(e, b.down, active, nullptr, update);
      vector(e, context.residual,
             {x, update, b.norm2_post, layer + 1 < kLayers ? w.blocks[layer + 1].norm1 : w.out_norm, h});
    }
    // h is now the LM's conditioning.
    project(e, w.eos, h, w.eos_bias, eos);
    project(e, w.flow_input.w, noise, w.flow_input.bias, f);
    project(e, w.flow_cond.w, h, w.flow_cond.bias, c);
    [e setComputePipelineState:context.silu_add];
    context.bind(e, {c, w.time});
    [e dispatchThreads:MTLSizeMake(kFlow, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
    for (int i = 0; i <= kFlowLayers; ++i) {
      const auto& m = i < kFlowLayers ? w.flow[i].mods : w.final_mods;
      project(e, m.w, c, m.bias, mods + 3 * kFlow * i);
    }
    for (int i = 0; i < kFlowLayers; ++i) {
      const auto& block = w.flow[i];
      const float* modulation = mods + 3 * kFlow * i;
      modulate(e, f, block.norm, block.norm_bias, modulation, n);
      project(e, block.in.w, n, block.in.bias, hidden, 1);
      project(e, block.out.w, hidden, block.out.bias, f, 3, modulation + 2 * kFlow);
    }
    modulate(e, f, nullptr, nullptr, mods + 3 * kFlow * kFlowLayers, n);
    project(e, w.final_linear.w, n, w.final_linear.bias, velocity);
    [e setComputePipelineState:context.add];
    context.bind(e, {latent, noise, velocity});
    [e dispatchThreads:MTLSizeMake(kLatent, 1, 1) threadsPerThreadgroup:MTLSizeMake(kLatent, 1, 1)];
  }
};

Step::Step(int, const StepWeights& weights) : data_(new Data) {
  auto& d = *data_;
  d.w = weights;
  @autoreleasepool {
    for (const auto& region : weights.regions) d.context.wrap(region);
    for (int type = 0; type < 3; ++type)
      for (int act = 0; act < 4; ++act) d.gemv[type][act] = d.context.pipeline(@"gemv", type, act);
    d.context.norm = d.context.pipeline(@"norm");
    d.context.residual = d.context.pipeline(@"residual");
    d.context.attend = d.context.pipeline(@"attend");
    d.context.silu_add = d.context.pipeline(@"silu_add");
    d.context.modulate = d.context.pipeline(@"modulate_rows");
    d.context.add = d.context.pipeline(@"add");
    const int sizes[] = {1, kLatent, kLatent, 1, kLatent, kWidth, kWidth, 2 * (kWidth + kKv), kKv, kWidth, kWidth,
                         kFfn, kFlow, kFlow, kFlow, kFlow, (3 * kFlowLayers + 2) * kFlow, kLatent, kFlow};
    float** slots[] = {&d.position, &d.previous, &d.noise, &d.eos, &d.latent, &d.x, &d.h, &d.qgkv, &d.first,
                       &d.attended, &d.update, &d.active, &d.c, &d.f, &d.n, &d.hidden, &d.mods, &d.velocity,
                       &d.no_bias};
    std::size_t total = 0;
    for (const int size : sizes) total += (size + 63) / 64 * 64;
    d.scratch = d.context.allocate(total * sizeof(float));
    float* at = static_cast<float*>(d.scratch.contents);
    for (std::size_t i = 0; i < std::size(sizes); ++i) {
      *slots[i] = at;
      at += (sizes[i] + 63) / 64 * 64;
    }
  }
}

Step::~Step() { delete data_; }

// A score per cache row in at most 32 KB of threadgroup memory, beside the kernel's own 2 KB.
int Step::limit() const { return 7168; }

void Step::prepare(const Cache& cache, int capacity) {
  auto& d = *data_;
  // A longer cache replaces the previous one, which is the last region wrapped.
  if (d.cache.region.data) {
    for (auto it = d.context.buffers.begin(); it != d.context.buffers.end(); ++it)
      if (it->region.data == d.cache.region.data) {
        d.context.buffers.erase(it);
        break;
      }
  }
  d.cache = cache;
  d.capacity = capacity;
  d.context.wrap(cache.region);
}

float Step::run(int position, const float* previous, const float* noise, float* latent) {
  auto& d = *data_;
  std::memcpy(d.position, &position, sizeof(position));
  std::memcpy(d.previous, previous, kLatent * sizeof(float));
  std::memcpy(d.noise, noise, kLatent * sizeof(float));
  @autoreleasepool {
    id<MTLCommandBuffer> commands = [d.context.queue commandBufferWithUnretainedReferences];
    id<MTLComputeCommandEncoder> encoder = [commands computeCommandEncoder];
    d.encode(encoder);
    [encoder endEncoding];
    [commands commit];
    [commands waitUntilCompleted];
    if (commands.status == MTLCommandBufferStatusError) fail("frame", commands.error);
  }
  std::memcpy(latent, d.latent, kLatent * sizeof(float));
  return *d.eos;
}

struct Vocoder::Data {
  static constexpr int kStages = 10, kSlice = 64, kRowsMax = kSlice * 8, kSpectrum = 962, kHistory = 6;
  static constexpr int kRight[kStages] = {1, 1, 1, 1, 1, 1, 0, 0, 0, 0};
  VocosWeights w;
  Context context;
  id<MTLComputePipelineState> gemm[2][3], tiles[2][3];
  id<MTLBuffer> scratch;
  id<MTLCommandBuffer> pending;
  float *columns, *convolved, *upsampled, *normed, *wide, *spectrum, *spare, *keep, *windows[kStages], *unused;
  std::vector<float> latents;  // the pre convolution's history and new rows
  int held[kStages] = {};
  std::size_t waiting = 0;  // spectrum values of the command buffer in flight
  bool delivered = false;

  void finish() {
    if (!pending) return;
    [pending waitUntilCompleted];
    if (pending.status == MTLCommandBufferStatusError) fail("vocoder", pending.error);
    pending = nil;
  }

  void collect(std::vector<float>& out) {
    finish();
    if (!waiting) return;
    out.insert(out.end(), spectrum, spectrum + waiting);
    waiting = 0;
    delivered = true;
  }

  void product(id<MTLComputeCommandEncoder> e, const Linear& l, const float* x, int frames, float* y, int act = 0,
               const float* residual = nullptr, const float* gamma = nullptr) {
    // The spectrum's 962 columns take the kernel without tiles; the others are multiples of 8.
    const bool tiled = l.w.out % 8 == 0;
    [e setComputePipelineState:tiled ? tiles[l.w.type][act] : gemm[l.w.type][act]];
    context.bind(e, {l.w.data, x, l.bias, y, residual ? residual : unused, nullptr, gamma ? gamma : unused});
    const Shape shape{std::uint32_t(l.w.in), std::uint32_t(l.w.out), std::uint32_t(l.w.stride), std::uint32_t(frames)};
    [e setBytes:&shape length:sizeof(shape) atIndex:5];
    if (tiled)
      [e dispatchThreadgroups:MTLSizeMake(l.w.out / 8, (frames + 7) / 8, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
    else
      groups(e, l.w.out, 32);
  }

  void rows_of(id<MTLComputeCommandEncoder> e, id<MTLComputePipelineState> state,
               std::initializer_list<const void*> pointers, int frames) {
    [e setComputePipelineState:state];
    context.bind(e, pointers);
    groups(e, frames, 32);
  }

  // Runs one slice of `count` latent rows. The spectral rows it makes stay in flight until collect().
  void slice(const float* input, int count, bool flush) {
    // Stage 0: history, new latents and, when flushing, one row of zeros; 3 taps.
    latents.insert(latents.end(), input, input + static_cast<std::size_t>(count) * kLatent);
    if (count == 0 && !flush) return;
    std::vector<float> window = latents;
    if (flush) window.resize(window.size() + kLatent, 0.0f);
    else if (latents.size() > 2 * kLatent) latents.erase(latents.begin(), latents.end() - 2 * kLatent);
    int frames = static_cast<int>(window.size() / kLatent) - 2;
    frames = frames > 0 ? frames : 0;
    finish();  // the columns and the windows' pointers belong to the buffer before
    @autoreleasepool {
      id<MTLCommandBuffer> commands = [context.queue commandBuffer];
      id<MTLComputeCommandEncoder> e = [commands computeCommandEncoder];
      float* const first_input = windows[0] + static_cast<std::size_t>(held[0]) * kWidth;
      if (frames) {
        for (int t = 0; t < frames; ++t)
          for (int c = 0; c < kLatent; ++c)
            for (int tap = 0; tap < 3; ++tap) columns[t * 96 + 3 * c + tap] = window[(t + tap) * kLatent + c];
        product(e, w.pre, columns, frames, convolved);
        rows_of(e, context.norm_rows, {convolved, w.pre_norm, w.pre_norm_bias, convolved}, frames);
        product(e, w.up, convolved, frames, upsampled);
        rows_of(e, context.norm_rows, {upsampled, w.up_norm, w.up_norm_bias, first_input}, frames * 8);
      }
      // Copies and clears go through a blit pass between two compute passes.
      const auto blit = [&](const float* from, float* to, std::size_t values) {
        [e endEncoding];
        id<MTLBlitCommandEncoder> b = [commands blitCommandEncoder];
        const auto [to_buffer, to_offset] = context.find(to);
        if (from) {
          const auto [from_buffer, from_offset] = context.find(from);
          [b copyFromBuffer:from_buffer sourceOffset:from_offset toBuffer:to_buffer destinationOffset:to_offset
                       size:values * sizeof(float)];
        } else {
          [b fillBuffer:to_buffer range:NSMakeRange(to_offset, values * sizeof(float)) value:0];
        }
        [b endEncoding];
        e = [commands computeCommandEncoder];
      };
      int rows = frames * 8;  // new rows waiting at the end of the next stage's window
      int i = 0;
      for (; i < kStages; ++i) {
        if (rows == 0 && !flush) break;
        float* const buffer = windows[i];
        int total = held[i] + rows;
        const int right = kRight[i];
        if (flush && right) {
          blit(nullptr, buffer + static_cast<std::size_t>(total) * kWidth, right * kWidth);
          total += right;
        }
        const int made = total > kHistory ? total - kHistory : 0;
        float* const next = i + 1 < kStages ? windows[i + 1] + static_cast<std::size_t>(held[i + 1]) * kWidth : normed;
        if (made) {
          const auto& b = w.blocks[i];
          // The block's output cannot overwrite its own residual rows, so it goes to the next stage's buffer.
          rows_of(e, context.depthwise, {buffer, b.kernel, b.bias, b.norm, b.norm_bias, spare}, made);
          product(e, b.up, spare, made, wide, 1);
          product(e, b.down, wide, made, next, 2, buffer + static_cast<std::size_t>(6 - right) * kWidth, b.gamma);
        }
        if (!flush) {
          const int kept = total < kHistory ? total : kHistory;
          if (total > kept) {
            const auto values = static_cast<std::size_t>(kept) * kWidth;
            blit(buffer + static_cast<std::size_t>(total - kept) * kWidth, keep, values);
            blit(keep, buffer, values);
          }
          held[i] = kept;
        }
        rows = made;
      }
      if (i == kStages && rows) {
        rows_of(e, context.norm_rows, {normed, w.final_norm, w.final_norm_bias, normed}, rows);
        product(e, w.head, normed, rows, spectrum);
        waiting = static_cast<std::size_t>(rows) * kSpectrum;
      }
      [e endEncoding];
      [commands commit];
      pending = commands;
    }
  }
};

Vocoder::Vocoder(int, const VocosWeights& weights) : data_(new Data) {
  auto& d = *data_;
  d.w = weights;
  @autoreleasepool {
    for (const auto& region : weights.regions) d.context.wrap(region);
    for (int type = 0; type < 2; ++type)
      for (int act = 0; act < 3; ++act) {
        d.gemm[type][act] = d.context.pipeline(@"gemm", type, act);
        d.tiles[type][act] = d.context.pipeline(@"gemm_tiles", type, act);
      }
    d.context.norm_rows = d.context.pipeline(@"norm_rows");
    d.context.depthwise = d.context.pipeline(@"depthwise");
    constexpr std::size_t rows = Data::kRowsMax + 16, window = rows * kWidth;
    const std::size_t total = Data::kSlice * 96 + Data::kSlice * kWidth + Data::kSlice * kWidth * 8 + window +
                              rows * 3 * kWidth + rows * Data::kSpectrum + window + Data::kHistory * kWidth +
                              Data::kStages * window + kWidth;
    d.scratch = d.context.allocate(total * sizeof(float));
    float* at = static_cast<float*>(d.scratch.contents);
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
    d.keep = take(Data::kHistory * kWidth);
    for (auto& w : d.windows) w = take(window);
    d.unused = take(kWidth);
  }
  reset();
}

Vocoder::~Vocoder() {
  data_->finish();
  delete data_;
}

void Vocoder::reset() {
  auto& d = *data_;
  d.finish();  // a cancelled stream may have a push in flight
  d.waiting = 0;
  d.delivered = false;
  d.latents.assign(kLatent, 0.0f);
  for (int i = 0; i < Data::kStages; ++i) {
    d.held[i] = Data::kHistory - Data::kRight[i];
    std::memset(d.windows[i], 0, static_cast<std::size_t>(Data::kHistory) * kWidth * sizeof(float));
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
                 count - start < Data::kSlice ? count - start : Data::kSlice, false);
  }
  if (flush) {
    data_->collect(out);
    data_->slice(nullptr, 0, true);
  }
  if (flush || !data_->delivered) data_->collect(out);
  return out;
}

}  // namespace mm_pokka::gpu

// cpu_gemm.h on 64-bit Arm Linux and Android, for the operations of transformer models: products, convolutions as
// products, windowed and causal attention, and gated products. FP32 arithmetic is a fused multiply-add of F32 values,
// BF16 arithmetic (activations rounded to BF16, `rounded`) is BFMMLA; weights are read as their pack has them.
#include "cpu_gemm.h"

#include "cpu_gemm_arm.h"
#include "cpu_gemm_neon.h"

#include <ggml.h>

#include <algorithm>
#include <cmath>
#include <cstring>
#include <vector>

namespace vc::media {
namespace {

constexpr int kPanel = 16;                         // outputs that a kernel finishes together
constexpr int kF32Depth = 512, kBf16Depth = 1024;  // so that a panel of one depth block is 32 KB and stays in L1
// What a packed input tells about itself, after ggml's own parameters of a custom operation.
constexpr size_t kBfloatParam = GGML_MAX_OP_PARAMS / sizeof(int32_t) - 1, kTokensParam = kBfloatParam - 1;

int padded_depth(int64_t depth) { return int((depth + 7) / 8 * 8); }
int64_t even(int64_t count) { return count + (count & 1); }

template <typename T>
T* scratch(int slot, size_t count) {
  static thread_local std::vector<T> buffers[8];
  if (buffers[slot].size() < count) buffers[slot].resize(count);
  return buffers[slot].data();
}

// `count` values of one output from depth k0 on, as F32.
void row_as_f32(const arm::Weights& w, int64_t row, int64_t k0, int count, float* to) {
  const char* data = w.data + row * w.row_bytes;
  int k = 0;
  if (w.type == GGML_TYPE_F32) {
    std::memcpy(to, data + k0 * 4, size_t(count) * 4);
  } else if (w.type == GGML_TYPE_BF16) {
    const auto* x = reinterpret_cast<const uint16_t*>(data) + k0;
    for (; k + 8 <= count; k += 8) {
      const uint16x8_t v = vld1q_u16(x + k);
      vst1q_f32(to + k, vreinterpretq_f32_u32(vshll_n_u16(vget_low_u16(v), 16)));
      vst1q_f32(to + k + 4, vreinterpretq_f32_u32(vshll_high_n_u16(v, 16)));
    }
    for (; k < count; ++k) to[k] = ggml_bf16_to_fp32({x[k]});
  } else if (w.type == GGML_TYPE_F16) {
    const auto* x = reinterpret_cast<const uint16_t*>(data) + k0;
    for (; k + 8 <= count; k += 8) {
      const float16x8_t half = vreinterpretq_f16_u16(vld1q_u16(x + k));
      vst1q_f32(to + k, vcvt_f32_f16(vget_low_f16(half)));
      vst1q_f32(to + k + 4, vcvt_high_f32_f16(half));
    }
    for (; k < count; ++k) to[k] = ggml_fp16_to_fp32(x[k]);
  } else if (w.type == GGML_TYPE_Q8_0) {  // blocks of 32: an F16 scale, then 32 signed bytes; k0 is a multiple of 32
    const char* block = data + k0 / 32 * 34;
    for (; k < count; k += 32, block += 34) {
      uint16_t half;
      std::memcpy(&half, block, 2);
      const float scale = ggml_fp16_to_fp32(half);
      const auto* values = reinterpret_cast<const int8_t*>(block + 2);
      for (int i = 0; i < 32; i += 8) {
        const int16x8_t whole = vmovl_s8(vld1_s8(values + i));
        vst1q_f32(to + k + i, vmulq_n_f32(vcvtq_f32_s32(vmovl_s16(vget_low_s16(whole))), scale));
        vst1q_f32(to + k + i + 4, vmulq_n_f32(vcvtq_f32_s32(vmovl_high_s16(whole)), scale));
      }
    }
  } else {
    ggml_get_type_traits(w.type)->to_float(data + ggml_row_size(w.type, k0), to, count);
  }
}

// [depth][16]: the outputs from `first` on, zeros past the last one.
void pack_panel_f32(const arm::Weights& w, int64_t first, int64_t k0, int depth, float* panel) {
  float* rows = scratch<float>(0, size_t(kPanel) * depth);
  for (int j = 0; j < kPanel; ++j) {
    if (first + j < w.outputs) row_as_f32(w, first + j, k0, depth, rows + size_t(j) * depth);
    else std::fill_n(rows + size_t(j) * depth, depth, 0.0f);
  }
  for (int j = 0; j < kPanel; j += 4) {
    const float* row = rows + size_t(j) * depth;
    int k = 0;
    for (; k + 4 <= depth; k += 4) {
      const float32x4_t r0 = vld1q_f32(row + k), r1 = vld1q_f32(row + depth + k);
      const float32x4_t r2 = vld1q_f32(row + 2 * depth + k), r3 = vld1q_f32(row + 3 * depth + k);
      const float64x2_t t0 = vreinterpretq_f64_f32(vtrn1q_f32(r0, r1)), t1 = vreinterpretq_f64_f32(vtrn2q_f32(r0, r1));
      const float64x2_t t2 = vreinterpretq_f64_f32(vtrn1q_f32(r2, r3)), t3 = vreinterpretq_f64_f32(vtrn2q_f32(r2, r3));
      float* to = panel + size_t(k) * kPanel + j;
      vst1q_f32(to, vreinterpretq_f32_f64(vzip1q_f64(t0, t2)));
      vst1q_f32(to + kPanel, vreinterpretq_f32_f64(vzip1q_f64(t1, t3)));
      vst1q_f32(to + 2 * kPanel, vreinterpretq_f32_f64(vzip2q_f64(t0, t2)));
      vst1q_f32(to + 3 * kPanel, vreinterpretq_f32_f64(vzip2q_f64(t1, t3)));
    }
    for (; k < depth; ++k)
      for (int i = 0; i < 4; ++i) panel[size_t(k) * kPanel + j + i] = row[size_t(i) * depth + k];
  }
}

// The rows that six_rows leaves over.
template <int Rows>
void rows_tile(const float* w, const float* x, size_t x_stride, int depth, float* y, size_t y_stride, bool more) {
  float32x4_t sums[Rows][4];
  for (int r = 0; r < Rows; ++r)
    for (int i = 0; i < 4; ++i) sums[r][i] = more ? vld1q_f32(y + r * y_stride + 4 * i) : vdupq_n_f32(0.0f);
  for (int k = 0; k < depth; ++k, w += kPanel) {
    const float32x4_t w0 = vld1q_f32(w), w1 = vld1q_f32(w + 4), w2 = vld1q_f32(w + 8), w3 = vld1q_f32(w + 12);
    for (int r = 0; r < Rows; ++r) {
      const float value = x[r * x_stride + k];
      sums[r][0] = vfmaq_n_f32(sums[r][0], w0, value);
      sums[r][1] = vfmaq_n_f32(sums[r][1], w1, value);
      sums[r][2] = vfmaq_n_f32(sums[r][2], w2, value);
      sums[r][3] = vfmaq_n_f32(sums[r][3], w3, value);
    }
  }
  for (int r = 0; r < Rows; ++r)
    for (int i = 0; i < 4; ++i) vst1q_f32(y + r * y_stride + 4 * i, sums[r][i]);
}

void multiply_f32(const float* panel, const float* x, size_t x_stride, int rows, int depth, float* y, size_t y_stride, bool more) {
  int r = 0;
  for (; r + 6 <= rows; r += 6) arm::six_rows(panel, x + r * x_stride, x_stride, depth, y + r * y_stride, y_stride, more);
  x += r * x_stride, y += r * y_stride;
  switch (rows - r) {
    case 1: return rows_tile<1>(panel, x, x_stride, depth, y, y_stride, more);
    case 2: return rows_tile<2>(panel, x, x_stride, depth, y, y_stride, more);
    case 3: return rows_tile<3>(panel, x, x_stride, depth, y, y_stride, more);
    case 4: return rows_tile<4>(panel, x, x_stride, depth, y, y_stride, more);
    case 5: return rows_tile<5>(panel, x, x_stride, depth, y, y_stride, more);
  }
}

// The rows of a product: F32 rows `stride` floats apart, or (bfloat) BF16 rows as arm::lay_rows_bf16 leaves them.
struct Input {
  const float* rows = nullptr;
  size_t stride = 0;
  const uint16_t* laid = nullptr;
  size_t depth = 0;  // padded depth of the laid rows
};

// y[r][j] = sum_k x[r][k] * w[first + j][k] for the 16 outputs from `first` on.
void multiply_panel(const Input& x, const arm::Weights& w, int64_t first, int rows, int64_t depth, float* y, size_t y_stride) {
  const int block = x.laid ? kBf16Depth : kF32Depth;
  for (int64_t k0 = 0; k0 < depth; k0 += block) {
    const int d = int(std::min<int64_t>(block, depth - k0));
    if (x.laid) {
      uint16_t* panel = scratch<uint16_t>(0, size_t(kBf16Depth) * kPanel);
      arm::pack_panel_bf16(w, first, k0, d, panel);
      arm::kernel_bf16(panel, x.laid + 2 * k0, x.depth, rows, padded_depth(d), y, y_stride, k0 > 0);
    } else {
      float* panel = scratch<float>(1, size_t(kF32Depth) * kPanel);
      pack_panel_f32(w, first, k0, d, panel);
      multiply_f32(panel, x.rows + k0, x.stride, rows, d, y, y_stride, k0 > 0);
    }
  }
}

// The same into columns [panel * 16, ...) of y, of which the last panel may have fewer than 16.
void multiply_outputs(const Input& x, const arm::Weights& w, int64_t panel, int rows, int64_t depth, float* y, size_t y_stride) {
  const int64_t first = panel * kPanel;
  if (first + kPanel <= w.outputs) return multiply_panel(x, w, first, rows, depth, y + first, y_stride);
  float* edge = scratch<float>(2, size_t(rows) * kPanel);
  multiply_panel(x, w, first, rows, depth, edge, kPanel);
  for (int r = 0; r < rows; ++r) std::memcpy(y + r * y_stride + first, edge + size_t(r) * kPanel, size_t(w.outputs - first) * 4);
}

// Batch `b` of a plain or packed input of `tokens` rows of `depth` values.
Input input_of(const ggml_tensor* source, int64_t depth, int64_t tokens, int64_t b) {
  if (cpu_gemm_packed_input(source)) {
    const size_t padded = size_t(padded_depth(depth));
    return {nullptr, 0, reinterpret_cast<const uint16_t*>(static_cast<const char*>(source->data) + b * source->nb[1]), padded};
  }
  GGML_ASSERT(source->type == GGML_TYPE_F32 && source->nb[0] == sizeof(float) && source->ne[1] >= tokens);
  return {reinterpret_cast<const float*>(static_cast<const char*>(source->data) + b * source->nb[2]), source->nb[1] / sizeof(float)};
}

arm::Weights weights_of(const ggml_tensor* weight, int64_t b) {
  return {static_cast<const char*>(weight->data) + b * weight->nb[2], weight->nb[1], weight->type, weight->ne[1]};
}

// Rows rounded to BF16, two by two.
void lay_input_op(ggml_tensor* output, int thread, int threads, void*) {
  const auto* input = output->src[0];
  const int64_t depth = input->ne[0], tokens = input->ne[1], pairs = (tokens + 1) / 2;
  const size_t padded = size_t(padded_depth(depth)), stride = input->nb[1] / sizeof(float);
  const int64_t first = pairs * thread / threads * 2, last = std::min(tokens, pairs * (thread + 1) / threads * 2);
  if (first >= last) return;
  for (int64_t b = 0; b < input->ne[2]; ++b) {
    const auto* x = reinterpret_cast<const float*>(static_cast<const char*>(input->data) + b * input->nb[2]);
    auto* to = reinterpret_cast<uint16_t*>(static_cast<char*>(output->data) + b * output->nb[1]);
    arm::lay_rows_bf16(x + first * stride, stride, int(last - first), int(depth), to + first * padded, padded);
  }
}

void product_op(ggml_tensor* output, int thread, int threads, void*) {
  const auto* weight = output->src[0];
  const int64_t depth = weight->ne[0], outputs = weight->ne[1], tokens = output->ne[1], panels = (outputs + kPanel - 1) / kPanel;
  for (int64_t b = 0; b < output->ne[2]; ++b) {
    const Input x = input_of(output->src[1], depth, tokens, b);
    const arm::Weights w = weights_of(weight, b);
    auto* y = reinterpret_cast<float*>(static_cast<char*>(output->data) + b * output->nb[2]);
    for (int64_t panel = panels * thread / threads; panel < panels * (thread + 1) / threads; ++panel)
      multiply_outputs(x, w, panel, int(tokens), depth, y, output->nb[1] / sizeof(float));
  }
}

struct PatchParams {
  uint32_t side : 8, stride : 8, padding : 8;
};

// [channels, width, height] -> [channels * side * side, pixels]: the patch of every output pixel, channels innermost.
void patches_op(ggml_tensor* output, int thread, int threads, void* userdata) {
  PatchParams params;
  const auto bits = uint32_t(reinterpret_cast<uintptr_t>(userdata));
  std::memcpy(&params, &bits, sizeof(params));
  const auto* image = output->src[0];
  const int64_t channels = image->ne[0], width = image->ne[1], height = image->ne[2], pixels = output->ne[1];
  const int64_t side = params.side, padding = params.padding, out_width = (width + 2 * padding - side) / params.stride + 1;
  for (int64_t pixel = pixels * thread / threads; pixel < pixels * (thread + 1) / threads; ++pixel) {
    const int64_t left = pixel % out_width * params.stride - padding, top = pixel / out_width * params.stride - padding;
    auto* to = static_cast<float*>(output->data) + pixel * output->ne[0];
    for (int64_t y = top; y < top + side; ++y) {
      for (int64_t x = left; x < left + side; ++x, to += channels) {
        if (x >= 0 && x < width && y >= 0 && y < height)
          std::memcpy(to, static_cast<const char*>(image->data) + y * image->nb[2] + x * image->nb[1], size_t(channels) * 4);
        else
          std::fill_n(to, channels, 0.0f);
      }
    }
  }
}

// exp(x) for |x| <= 87, as the x86 kernels take it: 2^n * exp(r) with a polynomial of degree 7.
inline float32x4_t exponential(float32x4_t x) {
  const float32x4_t n = vrndnq_f32(vmulq_n_f32(x, 1.44269504f));
  float32x4_t r = vfmsq_f32(x, n, vdupq_n_f32(0.693145752f));
  r = vfmsq_f32(r, n, vdupq_n_f32(1.42860677e-6f));
  float32x4_t value = vdupq_n_f32(1.0f / 5040);
  for (const float term : {1.0f / 720, 1.0f / 120, 1.0f / 24, 1.0f / 6, 0.5f, 1.0f, 1.0f}) value = vfmaq_f32(vdupq_n_f32(term), value, r);
  const int32x4_t power = vshlq_n_s32(vaddq_s32(vcvtnq_s32_f32(n), vdupq_n_s32(127)), 23);
  return vmulq_f32(value, vreinterpretq_f32_s32(power));
}

// FP32 rounded to BF16 (to nearest, ties to even), still as FP32.
inline float32x4_t round_bf16(float32x4_t x) {
  const uint32x4_t bits = vreinterpretq_u32_f32(x), odd = vandq_u32(vshrq_n_u32(bits, 16), vdupq_n_u32(1));
  const uint32x4_t sum = vaddq_u32(vaddq_u32(bits, vdupq_n_u32(0x7fff)), odd);
  return vreinterpretq_f32_u32(vandq_u32(sum, vdupq_n_u32(0xffff0000u)));
}

// y = silu(gate) * up, `count` a multiple of 4.
void gated_row(const float* gate, const float* up, int count, bool bfloat, float* y) {
  const float32x4_t one = vdupq_n_f32(1.0f), limit = vdupq_n_f32(87.0f);
  for (int i = 0; i < count; i += 4) {
    float32x4_t g = vld1q_f32(gate + i), u = vld1q_f32(up + i);
    if (bfloat) g = round_bf16(g), u = round_bf16(u);
    const float32x4_t negative = vmaxq_f32(vminq_f32(vnegq_f32(g), limit), vnegq_f32(limit));
    float32x4_t active = vdivq_f32(g, vaddq_f32(one, exponential(negative)));
    if (bfloat) active = round_bf16(active);
    vst1q_f32(y + i, vmulq_f32(active, u));
  }
}

// silu(input x gate) * (input x up), 16 outputs at a time.
void gated_op(ggml_tensor* output, int thread, int threads, void* userdata) {
  const auto *gate = output->src[0], *up = output->src[1];
  const int64_t depth = gate->ne[0], outputs = gate->ne[1], tokens = output->ne[1], panels = outputs / kPanel;
  const Input x = input_of(output->src[2], depth, tokens, 0);
  const arm::Weights gates = weights_of(gate, 0), ups = weights_of(up, 0);
  float* g = scratch<float>(3, size_t(tokens) * kPanel);
  float* u = scratch<float>(4, size_t(tokens) * kPanel);
  for (int64_t panel = panels * thread / threads; panel < panels * (thread + 1) / threads; ++panel) {
    multiply_panel(x, gates, panel * kPanel, int(tokens), depth, g, kPanel);
    multiply_panel(x, ups, panel * kPanel, int(tokens), depth, u, kPanel);
    for (int64_t n = 0; n < tokens; ++n)
      gated_row(g + n * kPanel, u + n * kPanel, kPanel, userdata != nullptr,
                reinterpret_cast<float*>(static_cast<char*>(output->data) + n * output->nb[1]) + panel * kPanel);
  }
}

// The soft maximum of `count` scores (a multiple of 4), each times `scale` plus its mask.
void soft_max(float* scores, int count, float scale, const float* mask) {
  float32x4_t top = vdupq_n_f32(-INFINITY);
  for (int k = 0; k < count; k += 4) {
    float32x4_t x = vmulq_n_f32(vld1q_f32(scores + k), scale);
    if (mask) x = vaddq_f32(x, vld1q_f32(mask + k));
    vst1q_f32(scores + k, x);
    top = vmaxq_f32(top, x);
  }
  const float32x4_t highest = vdupq_n_f32(vmaxvq_f32(top)), lowest = vdupq_n_f32(-87.0f);
  float32x4_t sum = vdupq_n_f32(0.0f);
  for (int k = 0; k < count; k += 4) {
    const float32x4_t raw = vsubq_f32(vld1q_f32(scores + k), highest);
    // below e^-87, and masked scores, are 0
    const float32x4_t value = vreinterpretq_f32_u32(
        vandq_u32(vreinterpretq_u32_f32(exponential(vmaxq_f32(raw, lowest))), vcgeq_f32(raw, lowest)));
    vst1q_f32(scores + k, value);
    sum = vaddq_f32(sum, value);
  }
  const float inverse = 1.0f / vaddvq_f32(sum);
  for (int k = 0; k < count; k += 4) vst1q_f32(scores + k, vmulq_n_f32(vld1q_f32(scores + k), inverse));
}

// Bits of an attention operation's userdata; the window's length is above them.
constexpr uintptr_t kAttentionPrefix = 1, kAttentionMask = 2, kAttentionRounded = 4, kAttentionCausal = 8;
constexpr int kAttentionWindow = 8;
constexpr int kQueries = 48;  // that share one block of scores

// softmax(query x key^T) x value for one head and a block of queries at a time. A thread lays out the keys and values of a
// head and window once for all of its query blocks, and for the other heads that share them.
void attention_op(ggml_tensor* output, int thread, int threads, void* userdata) {
  const auto bits = reinterpret_cast<uintptr_t>(userdata);
  const auto *query = output->src[0], *key = output->src[1], *value = output->src[2];
  const bool prefixed = bits & kAttentionPrefix, causal = bits & kAttentionCausal, rounded = bits & kAttentionRounded;
  const auto *prefix_keys = prefixed ? output->src[3] : nullptr, *prefix_values = prefixed ? output->src[4] : nullptr;
  const auto* mask = bits & kAttentionMask ? output->src[prefixed ? 5 : 3] : nullptr;
  const int64_t width = query->ne[0], heads = query->ne[1], queries = query->ne[2], share = heads / key->ne[1];
  const int64_t wanted = int64_t(bits >> kAttentionWindow), window = wanted ? wanted : queries;
  const int64_t windows = wanted ? (queries + window - 1) / window : 1;
  const int64_t prefix = prefixed ? prefix_keys->ne[1] : 0, most_keys = windows > 1 ? window : prefix + key->ne[2];
  const int64_t stride = (most_keys + kPanel - 1) / kPanel * kPanel, blocks = (window + kQueries - 1) / kQueries;
  const int64_t items = windows * heads * blocks;
  const float scale = 1.0f / std::sqrt(float(width));
  const size_t q_stride = query->nb[2] / sizeof(float);
  const auto at = [](const ggml_tensor* tensor, int64_t i1, int64_t i2) {
    return reinterpret_cast<const float*>(static_cast<const char*>(tensor->data) + i1 * tensor->nb[1] + i2 * tensor->nb[2]);
  };
  float* keys_of = scratch<float>(5, size_t(width) * stride);
  float* values_of = scratch<float>(6, size_t(width) * stride);  // transposed: [width][keys]
  float* scores = scratch<float>(7, size_t(kQueries) * stride + stride);
  float* mask_row = scores + kQueries * stride;
  uint16_t* laid = rounded ? scratch<uint16_t>(1, size_t(kQueries) * padded_depth(std::max(width, stride))) : nullptr;
  for (int64_t item = items * thread / threads, packed = -1; item < items * (thread + 1) / threads; ++item) {
    const int64_t head = item / blocks % heads, start = item / blocks / heads * window;  // of the window
    const int64_t n0 = start + item % blocks * kQueries, end = std::min(start + window, queries);
    const int count = int(std::min<int64_t>(kQueries, end - n0));
    if (count <= 0) continue;  // a shorter last window
    const int64_t keys = windows > 1 ? end - start : most_keys;
    if (const int64_t group = start * heads + head / share; packed != group) {
      packed = group;
      std::memset(keys_of, 0, size_t(width) * stride * 4);
      std::memset(values_of, 0, size_t(width) * stride * 4);
      for (int64_t k = 0; k < keys; ++k)
        std::memcpy(keys_of + k * width, k < prefix ? at(prefix_keys, k, head) : at(key, head / share, start + k - prefix), size_t(width) * 4);
      for (int64_t d = 0; prefix && d < width; ++d) std::memcpy(values_of + d * stride, at(prefix_values, d, head), size_t(prefix) * 4);
      for (int64_t k = prefix; k < keys; ++k) {
        const float* v = at(value, head / share, start + k - prefix);
        for (int64_t d = 0; d < width; ++d) values_of[d * stride + k] = v[d];
      }
    }
    // What this block sees: with a causal mask nothing after its last query.
    const int64_t visible = causal ? prefix + n0 - start + count : keys, seen = (visible + kPanel - 1) / kPanel * kPanel;
    const arm::Weights key_rows{reinterpret_cast<const char*>(keys_of), size_t(width) * 4, GGML_TYPE_F32, seen};
    Input q{at(query, head, n0), q_stride};
    if (rounded) {
      const size_t padded = size_t(padded_depth(width));
      arm::lay_rows_bf16(q.rows, q.stride, count, int(width), laid, padded);
      q = {nullptr, 0, laid, padded};
    }
    for (int64_t panel = 0; panel < seen / kPanel; ++panel) multiply_panel(q, key_rows, panel * kPanel, count, width, scores + panel * kPanel, stride);
    for (int n = 0; n < count; ++n) {
      float* row = scores + n * stride;
      std::fill(row + (causal ? prefix + n0 - start + n + 1 : keys), row + seen, -INFINITY);
      if (mask) {
        const auto* from = static_cast<const char*>(mask->data) + (n0 + n) * mask->nb[1];
        if (mask->type == GGML_TYPE_F16) ggml_fp16_to_fp32_row(reinterpret_cast<const ggml_fp16_t*>(from), mask_row, keys);
        else std::memcpy(mask_row, from, size_t(keys) * 4);
        std::fill(mask_row + keys, mask_row + stride, 0.0f);
      }
      soft_max(row, int(seen), scale, mask ? mask_row : nullptr);
    }
    Input p{scores, size_t(stride)};
    if (rounded) {
      const size_t padded = size_t(padded_depth(seen));
      arm::lay_rows_bf16(scores, size_t(stride), count, int(seen), laid, padded);
      p = {nullptr, 0, laid, padded};
    }
    const arm::Weights value_columns{reinterpret_cast<const char*>(values_of), size_t(stride) * 4, GGML_TYPE_F32, width};
    float* y = static_cast<float*>(output->data) + n0 * width * heads + head * width;
    for (int64_t panel = 0; panel < width / kPanel; ++panel)
      multiply_panel(p, value_columns, panel * kPanel, count, seen, y + panel * kPanel, size_t(width * heads));
  }
}

}  // namespace

ggml_tensor* cpu_gemm_pack_input(ggml_context* context, CpuGemm, ggml_tensor* input, bool rounded) {
  if (!rounded) return input;  // FP32 products read the rows as they are
  const int64_t bytes = even(input->ne[1]) * padded_depth(input->ne[0]) * int64_t(sizeof(uint16_t));
  ggml_tensor* packed = ggml_custom_4d(context, GGML_TYPE_I8, bytes, input->ne[2], 1, 1, &input, 1, lay_input_op, GGML_N_TASKS_MAX, nullptr);
  packed->op_params[kBfloatParam] = 1;
  packed->op_params[kTokensParam] = int32_t(input->ne[1]);
  return packed;
}

ggml_tensor* cpu_gemm_pack_patches(ggml_context* context, CpuGemm kernel, ggml_tensor* image, int side, int stride, int padding,
                                   bool rounded) {
  const auto count = [&](int64_t size) { return (size + 2 * padding - side) / stride + 1; };
  const PatchParams params{uint32_t(side), uint32_t(stride), uint32_t(padding)};
  uint32_t bits = 0;
  std::memcpy(&bits, &params, sizeof(params));
  ggml_tensor* patches = ggml_custom_4d(context, GGML_TYPE_F32, image->ne[0] * side * side, count(image->ne[1]) * count(image->ne[2]), 1, 1,
                                        &image, 1, patches_op, GGML_N_TASKS_MAX, reinterpret_cast<void*>(uintptr_t(bits)));
  return cpu_gemm_pack_input(context, kernel, patches, rounded);
}

ggml_tensor* cpu_gemm(ggml_context* context, CpuGemm, ggml_tensor* weight, ggml_tensor* input) {
  ggml_tensor* args[] = {weight, input};
  const int64_t tokens = cpu_gemm_packed_input(input) ? input->op_params[kTokensParam] : input->ne[1];
  return ggml_custom_4d(context, GGML_TYPE_F32, weight->ne[1], tokens, weight->ne[2], 1, args, 2, product_op, GGML_N_TASKS_MAX, nullptr);
}

ggml_tensor* cpu_gemm_gated(ggml_context* context, CpuGemm, ggml_tensor* gate, ggml_tensor* up, ggml_tensor* input, bool rounded) {
  ggml_tensor* args[] = {gate, up, input};
  const int64_t tokens = cpu_gemm_packed_input(input) ? input->op_params[kTokensParam] : input->ne[1];
  return ggml_custom_4d(context, GGML_TYPE_F32, gate->ne[1], tokens, 1, 1, args, 3, gated_op, GGML_N_TASKS_MAX,
                        reinterpret_cast<void*>(uintptr_t(rounded)));
}

ggml_tensor* cpu_attention(ggml_context* context, CpuGemm, ggml_tensor* query, ggml_tensor* key, ggml_tensor* value,
                           ggml_tensor* prefix_keys, ggml_tensor* prefix_values, ggml_tensor* mask, bool rounded, CpuVisible visible) {
  std::vector<ggml_tensor*> args{query, key, value};
  if (prefix_keys) args.insert(args.end(), {prefix_keys, prefix_values});
  if (mask) args.push_back(mask);
  const auto bits = (prefix_keys ? kAttentionPrefix : 0) | (mask ? kAttentionMask : 0) | (rounded ? kAttentionRounded : 0) |
                    (visible.causal ? kAttentionCausal : 0) | uintptr_t(visible.window) << kAttentionWindow;
  return ggml_custom_4d(context, GGML_TYPE_F32, query->ne[0] * query->ne[1], query->ne[2], 1, 1, args.data(), int(args.size()),
                        attention_op, GGML_N_TASKS_MAX, reinterpret_cast<void*>(bits));
}

}  // namespace vc::media

#pragma once

#include "ggml_cpu_backend.h"

#include <arm_neon.h>
#include <arm_sme.h>
#include <sys/sysctl.h>

#include <algorithm>
#include <cstring>
#include <string_view>
#include <vector>

namespace vc::media::flux_sme {

constexpr int kLanes = 16;
constexpr int kPanel = 4 * kLanes;

__attribute__((target("sme"), noinline)) inline int lanes() { return int(svcntsw()); }

inline bool supported(ggml_backend* backend) {
  if (!backend || !is_cpu_backend(backend)) return false;
  static const bool available = [] {
    int sme = 0;
    size_t size = sizeof(sme);
    return sysctlbyname("hw.optional.arm.FEAT_SME", &sme, &size, nullptr, 0) == 0 && sme && lanes() == kLanes;
  }();
  if (!available) return false;
  // The NEON tinyBLAS kernel reduces four partial sums. Other CPU kernels can use a different order.
  const auto reg = cpu_registry(backend);
  const auto features = reinterpret_cast<ggml_backend_get_features_t>(
      ggml_backend_reg_get_proc_address(reg, "ggml_backend_get_features"));
  for (auto* item = features ? features(reg) : nullptr; item && item->name; ++item)
    if (std::string_view(item->name) == "LLAMAFILE") return true;
  return false;
}

// Transpose each group of 16 rows into a stream of vectors for the outer products.
__arm_new("za") __arm_locally_streaming __attribute__((target("sme"), noinline))
inline void pack(const float* src, float* dst, int rows, int width) {
  const auto full = svptrue_b32();
  for (int i = 0; i < rows; i += kLanes) {
    const auto live = svwhilelt_b32_s64(i, rows);
    const int count = rows - i < kLanes ? rows - i : kLanes;
    for (int k = 0; k < width; k += kLanes) {
      for (int r = 0; r < count; ++r) svld1_hor_za32(0, r, full, src + (i + r) * width + k);
      for (int j = 0; j < kLanes; ++j) svst1_ver_za32(0, j, live, dst + i * width + (k + j) * kLanes);
    }
  }
}

// Accelerate accumulates in K order, so each tile gets a distinct group of output features. For tinyBLAS
// the tiles get every fourth term of the same output. Reduce the two adjacent pairs before the final sum.
template<bool linear>
__arm_new("za") __arm_locally_streaming __attribute__((target("sme"), noinline))
void product(const float* a, const float* b, float* out, int tokens, int width, int stride) {
  const auto full = svptrue_b32();
  const auto zero = svdup_n_f32(0.f);
  const int offset = linear ? width * kLanes : kLanes;
  constexpr int step = linear ? 1 : 4;
  for (int j = 0; j < kPanel; j += linear ? kPanel : kLanes) {
    for (int i = 0; i < tokens; i += kLanes) {
      const auto live = svwhilelt_b32_s64(i, tokens);
      const float* x = a + i * width;
      const float* w = b + j * width;
      svzero_za();
      for (int k = 0; k < width; k += step) {
        const auto v = svld1_f32(live, x);
        svmopa_za32_f32_m(0, live, full, v, svld1_f32(full, w));
        svmopa_za32_f32_m(1, live, full, linear ? v : svld1_f32(live, x + kLanes), svld1_f32(full, w + offset));
        svmopa_za32_f32_m(2, live, full, linear ? v : svld1_f32(live, x + 2 * kLanes), svld1_f32(full, w + 2 * offset));
        svmopa_za32_f32_m(3, live, full, linear ? v : svld1_f32(live, x + 3 * kLanes), svld1_f32(full, w + 3 * offset));
        x += step * kLanes;
        w += step * kLanes;
      }
      const int count = tokens - i < kLanes ? tokens - i : kLanes;
      for (int row = 0; row < count; ++row) {
        auto* dst = out + (i + row) * stride + j;
        const auto z0 = svread_hor_za32_f32_m(zero, full, 0, row);
        const auto z1 = svread_hor_za32_f32_m(zero, full, 1, row);
        const auto z2 = svread_hor_za32_f32_m(zero, full, 2, row);
        const auto z3 = svread_hor_za32_f32_m(zero, full, 3, row);
        if constexpr (linear) {
          svst1_f32(full, dst, z0);
          svst1_f32(full, dst + kLanes, z1);
          svst1_f32(full, dst + 2 * kLanes, z2);
          svst1_f32(full, dst + 3 * kLanes, z3);
        } else {
          svst1_f32(full, dst, svadd_f32_x(full, svadd_f32_x(full, z0, z1), svadd_f32_x(full, z2, z3)));
        }
      }
    }
  }
}

// A Q4_K block has two half scalars, twelve bytes of packed six-bit scales and minima, then 128 bytes of nibbles.
// A half scalar times a six-bit scale times a nibble fits exactly in FP32, so fusing the subtraction is exact.
inline void expand_q4(const void* data, float* dst, int64_t count) {
  auto* block = static_cast<const uint8_t*>(data);
  for (int64_t i = 0; i < count; i += 256, block += 144, dst += 256) {
    __fp16 factors[2];
    std::memcpy(factors, block, sizeof(factors));
    const auto* packed = block + 4;
    uint8_t scales[8], minima[8];
    for (int j = 0; j < 4; ++j) {
      scales[j] = packed[j] & 63;
      minima[j] = packed[j + 4] & 63;
      scales[j + 4] = (packed[j + 8] & 15) | ((packed[j] >> 6) << 4);
      minima[j + 4] = (packed[j + 8] >> 4) | ((packed[j + 4] >> 6) << 4);
    }
    const auto expand = [&](uint8x16_t values, int group, int offset) {
      const float scale = float(factors[0]) * scales[group];
      const auto shift = vdupq_n_f32(-float(factors[1]) * minima[group]);
      const auto eight = [&](int16x8_t v, float* out) {
        vst1q_f32(out, vfmaq_n_f32(shift, vcvtq_f32_s32(vmovl_s16(vget_low_s16(v))), scale));
        vst1q_f32(out + 4, vfmaq_n_f32(shift, vcvtq_f32_s32(vmovl_high_s16(v)), scale));
      };
      const auto q = vreinterpretq_s8_u8(values);
      auto* out = dst + group * 32 + offset;
      eight(vmovl_s8(vget_low_s8(q)), out);
      eight(vmovl_high_s8(q), out + 8);
    };
    for (int j = 0; j < 8; j += 2) {
      for (int offset = 0; offset < 32; offset += 16) {
        const auto q = vld1q_u8(block + 16 + j * 16 + offset);
        expand(vandq_u8(q, vdupq_n_u8(15)), j, offset);
        expand(vshrq_n_u8(q, 4), j + 1, offset);
      }
    }
  }
}

struct Scratch {
  std::vector<float> input, packed, expanded;
};

inline Scratch& scratch() {
  thread_local Scratch buffers;
  return buffers;
}

// Each worker transposes at most 8 MiB of activations per panel at the model's projection widths.
inline int64_t panel_rows(int64_t width) {
  constexpr int64_t floats = (8 << 20) / sizeof(float);
  return std::max<int64_t>(1, floats / width / kLanes) * kLanes;
}

template<bool linear>
void multiply(ggml_tensor* dst, int thread, int threads, void*) {
  // The graph can have more workers than the matrix units can keep busy.
  threads = std::min(threads, 2);
  if (thread >= threads) return;
  const auto* weights = dst->src[0];
  const auto* input = dst->src[1];
  const int width = int(weights->ne[0]), features = int(weights->ne[1]), tokens = int(input->ne[1]);
  const int panels = features / kPanel;
  const int begin = panels * thread / threads * kPanel, end = panels * (thread + 1) / threads * kPanel;
  if (begin == end) return;
  const auto type = weights->type;
  const bool q4 = type == GGML_TYPE_Q4_K && ggml_blck_size(type) == 256 && ggml_type_size(type) == 144;
  const auto expand = q4 ? expand_q4 : ggml_get_type_traits(type)->to_float;
  const int chunk = int(panel_rows(width));
  auto& [x, w, rows] = scratch();
  x.resize(size_t((std::min(tokens, chunk) + kLanes - 1) / kLanes) * kLanes * width);
  w.resize(size_t(kPanel) * width);
  rows.resize(w.size());
  for (int first = 0; first < tokens; first += chunk) {
    const int count = std::min(chunk, tokens - first);
    pack(static_cast<const float*>(input->data) + size_t(first) * width, x.data(), count, width);
    for (int row = begin; row < end; row += kPanel) {
      const auto* source = static_cast<const char*>(weights->data) + row * weights->nb[1];
      expand(source, rows.data(), int64_t(kPanel) * width);
      pack(rows.data(), w.data(), kPanel, width);
      auto* result = static_cast<float*>(dst->data) + size_t(first) * features + row;
      product<linear>(x.data(), w.data(), result, count, width, features);
    }
  }
}

inline bool rewrite(ggml_context* context, ggml_tensor* node, ggml_backend* blas) {
  const auto* weight = node->src[0];
  const auto* input = node->src[1];
  if (weight->extra || ggml_n_dims(weight) != 2 || ggml_n_dims(input) > 2 ||
      input->type != GGML_TYPE_F32 || node->type != GGML_TYPE_F32 ||
      !ggml_is_contiguous(weight) || !ggml_is_contiguous(input) || !ggml_is_contiguous(node) ||
      weight->ne[0] < 512 || weight->ne[0] % kLanes || weight->ne[1] % kPanel || input->ne[1] < 32)
    return false;
  const auto type = weight->type;
  if (blas) {
    // Accelerate catches up before the activation panel is full, earlier for the wider reduction.
    const bool short_projection = (weight->ne[0] == 3072 && input->ne[1] <= 384) ||
                                  (weight->ne[0] == 9216 && input->ne[1] <= 176);
    if (type != GGML_TYPE_Q8_0 || !short_projection || !ggml_backend_supports_op(blas, node) ||
        std::string_view(ggml_backend_dev_description(ggml_backend_get_device(blas))) != "Accelerate") return false;
  } else if (type != GGML_TYPE_BF16 && type != GGML_TYPE_Q4_K && type != GGML_TYPE_Q6_K) {
    return false;
  }
  auto* op = ggml_custom_4d(context, GGML_TYPE_F32, node->ne[0], node->ne[1], 1, 1, node->src, 2,
                            blas ? multiply<true> : multiply<false>, 2, nullptr);
  node->op = GGML_OP_CUSTOM;
  std::memcpy(node->op_params, op->op_params, sizeof(node->op_params));
  return true;
}

}  // namespace vc::media::flux_sme

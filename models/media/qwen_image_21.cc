#include "qwen_image_21.h"

#include "cpu_gemm.h"

#include <ggml.h>
#include <ggml-backend.h>

#include <algorithm>
#include <cmath>
#include <initializer_list>
#include <stdexcept>
#include <string>

namespace vc::media {
namespace {

constexpr int kHeadWidth = 128;
constexpr int kHeads = 32;
constexpr float kNormEpsilon = 1e-6f;
constexpr std::array<int, 3> kRopeWidths{16, 56, 56};  // frame, height, width channels of each head
constexpr CpuRotaryAxes kRotaryAxes{{16, 56, 56}};

bool gemm_shapes(const ggml_tensor* weight, const ggml_tensor* input) {
  const bool floats = weight->type == GGML_TYPE_F32 || weight->type == GGML_TYPE_BF16 || weight->type == GGML_TYPE_F16;
  return floats && input->type == GGML_TYPE_F32 &&
         weight->nb[0] == ggml_type_size(weight->type) && input->nb[0] == sizeof(float) && input->ne[0] == weight->ne[0] &&
         input->ne[2] == weight->ne[2] && weight->ne[3] == 1 && input->ne[3] == 1;
}

bool host_gemm(const ggml_tensor* weight, const ggml_tensor* input) {
  return cpu_gemm_reads(weight) && gemm_shapes(weight, input);
}

// A 16-bit weight on a CPU that has no CPU GEMM (Arm). GGML would round the activations to the weight's type, so the
// graph widens the weight to F32 for the product, which keeps the arithmetic of F32 weights.
bool widens_on_cpu(const ggml_tensor* weight) {
  const auto* source = weight->view_src ? weight->view_src : weight;
  return cpu_gemm_kernel() == CpuGemm::none && (weight->type == GGML_TYPE_F16 || weight->type == GGML_TYPE_BF16) &&
         source->buffer && ggml_backend_buffer_is_host(source->buffer);
}

// Weight projection: the cache-blocked CPU GEMM for weights resident in host memory, GGML elsewhere.
ggml_tensor* linear(ggml_context* context, ggml_tensor* weight, ggml_tensor* input) {
  if (cpu_gemm_packed_input(input) || host_gemm(weight, input)) return cpu_gemm(context, cpu_gemm_kernel(), weight, input);
  if (cpu_gemm_packed_weight(weight)) throw std::logic_error("GGML cannot read a weight packed for the CPU GEMM");
  if (widens_on_cpu(weight)) weight = ggml_cast(context, weight, GGML_TYPE_F32);
  return ggml_mul_mat(context, weight, input);
}

// The input of one or more projections, packed once for all of them where the CPU GEMM packs its activations.
// round_inputs lets BF16 weights use the kernel's BF16 activation mode. On a GPU it rounds the input once for all of them.
ggml_tensor* projection_input(ggml_context* context, std::initializer_list<const ggml_tensor*> weights, ggml_tensor* input,
                              bool round_inputs) {
  bool host = true;
  for (const auto* weight : weights) {
    host &= host_gemm(weight, input);
    round_inputs &= weight->type == GGML_TYPE_BF16;
  }
  if (!host) return round_inputs && !cpu_gemm_reads(*weights.begin()) ? ggml_cast(context, input, GGML_TYPE_BF16) : input;
  return cpu_gemm_pack_input(context, cpu_gemm_kernel(), input, round_inputs);
}

// GGML runs `result` and the operations before it in one pass over `inputs` if nothing else is placed on them until then.
ggml_tensor* keep_inputs(ggml_tensor* result, std::initializer_list<ggml_tensor*> inputs) {
  size_t source = 2;
  for (auto* input : inputs) result->src[source++] = input;
  return result;
}

ggml_tensor* adaptive_norm(ggml_context* context, ggml_tensor* hidden, ggml_tensor* scale) {
  auto* normalized = ggml_norm(context, hidden, kNormEpsilon);
  return ggml_mul(context, normalized, ggml_scale_bias(context, scale, 1.0f, 1.0f));
}

// Block inputs come from qwen_image_21_condition already as (1 + scale) and tanh(gate).
ggml_tensor* modulated_norm(ggml_context* context, ggml_tensor* hidden, ggml_tensor* scale_plus_one) {
  return ggml_mul(context, ggml_norm(context, hidden, kNormEpsilon), scale_plus_one);
}

ggml_tensor* gated_residual(ggml_context* context, ggml_tensor* hidden, ggml_tensor* projected, ggml_tensor* tanh_gate) {
  return ggml_add(context, hidden, ggml_mul(context, projected, tanh_gate));
}

ggml_tensor* gelu_tanh(ggml_context* context, ggml_tensor* value) {
  auto* square = ggml_sqr(context, value);
  auto* term = ggml_mul(context, value, ggml_scale_bias(context, square, 0.044715f, 1.0f));
  auto* activation = ggml_tanh(context, ggml_scale(context, term, 0.7978845608f));
  return ggml_mul(context, value, ggml_scale_bias(context, activation, 0.5f, 0.5f));
}

ggml_tensor* rotate_heads(ggml_context* context,
                          ggml_tensor* heads,
                          const std::array<ggml_tensor*, 3>& positions) {
  size_t offset = 0;
  ggml_tensor* rotated = nullptr;
  for (size_t axis = 0; axis < kRopeWidths.size(); ++axis) {
    const int width = kRopeWidths[axis];
    auto* selection = ggml_view_3d(context, heads, width, heads->ne[1], heads->ne[2], heads->nb[1], heads->nb[2], offset);
    auto* axis_heads = ggml_rope_ext(context, ggml_cont(context, selection), positions[axis], nullptr, width,
                                    GGML_ROPE_TYPE_NORMAL, 0, 10000.0f, 1.0f, 0.0f, 1.0f, 0.0f, 0.0f);
    rotated = rotated ? ggml_concat(context, rotated, axis_heads, 0) : axis_heads;
    offset += ggml_element_size(heads) * width;
  }
  return rotated;
}

// The same rotation as three in-place ropes on one tensor: no slices, copies or concatenation. Accelerators only: the CPU
// rope computes sines for the whole head on every call.
ggml_tensor* rotate_heads_in_place(ggml_context* context, ggml_tensor* heads, const std::array<ggml_tensor*, 3>& positions) {
  int offset = 0;
  for (size_t axis = 0; axis < kRopeWidths.size(); ++axis) {
    heads = ggml_rope_set_offset(ggml_rope_ext(context, heads, positions[axis], nullptr, kRopeWidths[axis], GGML_ROPE_TYPE_NORMAL,
                                               0, 10000.0f, 1.0f, 0.0f, 1.0f, 0.0f, 0.0f), offset);
    offset += kRopeWidths[axis];
  }
  return heads;
}

// GGML CUDA on sm_80+ runs an F32 matmul with at most 16 activation columns as TF32 tensor-core MMF, which
// loses precision for short prompts (an empty negative prompt leaves about six text tokens). Swapping the
// operands keeps those few-token projections on the FP32 path on every backend; longer inputs are unchanged.
// Quantized weights never take the TF32 MMF path, and widening them in the graph is a quant -> F32 CPY that
// Metal does not implement for k-quants, so they keep the plain quantized matmul.
ggml_tensor* project_text(ggml_context* context, ggml_tensor* weight, ggml_tensor* input) {
  if (input->ne[1] > 16 || ggml_is_quantized(weight->type)) return linear(context, weight, input);
  if (host_gemm(weight, input)) return linear(context, weight, input);
  if (weight->type != GGML_TYPE_F32) weight = ggml_cast(context, weight, GGML_TYPE_F32);
  return ggml_cont(context, ggml_transpose(context, ggml_mul_mat(context, input, weight)));
}

}  // namespace

ggml_tensor* qwen_image_21_linear(ggml_context* context, ggml_tensor* weight, ggml_tensor* input) {
  return linear(context, weight, input);
}

bool qwen_image_21_cpu_gemm_available() { return cpu_gemm_kernel() != CpuGemm::none; }

QwenImage21Sequence qwen_image_21_sequence(std::span<const uint8_t> image_slots,
                                          std::span<const QwenImage21ImageShape> shapes) {
  if (shapes.empty()) throw std::invalid_argument("Qwen Image 2.1 requires a target image");
  const auto text_tokens = static_cast<int32_t>(std::count(image_slots.begin(), image_slots.end(), 0));
  if (text_tokens == 0) throw std::invalid_argument("Qwen Image 2.1 requires text embeddings");
  QwenImage21Sequence result;
  int32_t text = 0;
  int32_t offset = 0;
  size_t slot = 0;
  const auto append = [&](int32_t index, int32_t frame, int32_t height, int32_t width,
                          int32_t image, int32_t timestep_index) {
    if (frame >= 8192) throw std::invalid_argument("Qwen Image 2.1 position exceeds the trained RoPE range");
    result.joint_indices.push_back(index);
    result.positions[0].push_back(frame);
    result.positions[1].push_back(height);
    result.positions[2].push_back(width);
    result.image_ids.push_back(image);
    result.timestep_indices.push_back(timestep_index);
  };
  for (size_t image = 0; image < shapes.size(); ++image) {
    while (slot < image_slots.size() && image_slots[slot] == 0) {
      append(text++, offset, offset, offset, -1, 1);
      ++offset;
      ++slot;
    }
    const auto [height, width] = shapes[image];
    if (height <= 0 || width <= 0 || height > 2048 || width > 2048)
      throw std::invalid_argument("Qwen Image 2.1 latent shape exceeds the spatial RoPE range");
    const auto count = height * width;
    const auto end = slot + count / 4;
    const bool target = image + 1 == shapes.size();
    if (count % 4 != 0 || end > image_slots.size() || (target && end != image_slots.size()) ||
        std::find(image_slots.begin() + slot, image_slots.begin() + end, 0) != image_slots.begin() + end)
      throw std::invalid_argument("Qwen Image 2.1 image slots do not match the supplied latent shapes");
    for (int32_t h = 0; h < height; ++h) {
      for (int32_t w = 0; w < width; ++w) {
        append(text_tokens + result.image_tokens++, offset, h - (height - height / 2), w - (width - width / 2),
               static_cast<int32_t>(image), target ? 0 : 1);
      }
    }
    if (target) result.target_tokens = count;
    slot = end;
    offset += std::max(height, width);
  }
  return result;
}

std::vector<float> qwen_image_21_sigmas(int64_t target_tokens, int steps, std::span<const float> configured_sigmas,
                                     bool shift) {
  if (target_tokens <= 0 || (configured_sigmas.empty() && steps <= 0))
    throw std::invalid_argument("Qwen Image 2.1 requires positive token and step counts");
  std::vector<float> schedule(configured_sigmas.begin(), configured_sigmas.end());
  if (schedule.empty()) {
    schedule.reserve(steps + 1);
    for (int step = 0; step < steps; ++step) schedule.push_back(float(steps - step) / steps);
  }
  const float mu = 0.5f + 0.4f * (target_tokens - 256) / (8192 - 256);
  const float factor = std::exp(mu);
  float previous = 1.0f;
  for (auto& sigma : schedule) {
    if (!std::isfinite(sigma) || sigma <= 0 || sigma > previous)
      throw std::invalid_argument("Qwen Image 2.1 sigmas must be positive and nonincreasing");
    previous = sigma;
    if (shift) sigma = factor / (factor + (1.0f / sigma - 1.0f));
  }
  if (shift && schedule.back() < 1.0f) {
    const float scale = 0.98f / (1.0f - schedule.back());
    for (auto& sigma : schedule) sigma = 1.0f - (1.0f - sigma) * scale;
  }
  schedule.push_back(0.0f);
  return schedule;
}

ggml_tensor* qwen_image_21_euler_step(ggml_context* context,
                                    ggml_tensor* latents,
                                    ggml_tensor* prediction,
                                    ggml_tensor* negative_prediction,
                                    float guidance,
                                    float sigma,
                                    float next_sigma) {
  if (negative_prediction && guidance > 1.0f) {
    auto* delta = ggml_sub(context, prediction, negative_prediction);
    prediction = ggml_add(context, negative_prediction, ggml_scale(context, delta, guidance));
  }
  return ggml_add(context, latents, ggml_scale(context, prediction, next_sigma - sigma));
}

ggml_tensor* qwen_image_21_project_input(ggml_context* context,
                                       ggml_tensor* text,
                                       ggml_tensor* image,
                                       ggml_tensor* joint_indices,
                                       const QwenImage21ProjectionWeights& weights) {
  auto* text_normalized = ggml_mul(context, ggml_rms_norm(context, text, kNormEpsilon),
                                   ggml_scale_bias(context, weights.text_norm, 1.0f, 1.0f));
  auto* text_features = gelu_tanh(context, project_text(context, weights.text_in, text_normalized));
  auto* text_tokens = project_text(context, weights.text_out, text_features);
  if (!image) return text_tokens;
  auto* image_tokens = linear(context, weights.image_in, image);
  return ggml_get_rows(context, ggml_concat(context, text_tokens, image_tokens, 1), joint_indices);
}

std::array<float, 256> qwen_image_21_timestep(float timestep) {
  std::array<float, 256> result{};
  constexpr int half = result.size() / 2;
  for (int channel = 0; channel < half; ++channel) {
    const float frequency = std::exp(-std::log(10000.0f) * float(channel) / float(half));
    const float angle = timestep * 1000.0f * frequency;
    result[channel] = std::cos(angle);
    result[channel + half] = std::sin(angle);
  }
  return result;
}

QwenImage21Conditioning qwen_image_21_condition(ggml_context* context,
                                               ggml_tensor* timesteps,
                                               ggml_tensor* timestep_indices,
                                               const QwenImage21ProjectionWeights& weights) {
  auto* features = ggml_silu(context, linear(context, weights.time_in, timesteps));
  auto* embedding = ggml_silu(context, linear(context, weights.time_out, features));
  auto* rows = linear(context, weights.modulation, embedding);
  if (timestep_indices) rows = ggml_get_rows(context, rows, timestep_indices);
  const auto channels = embedding->ne[0];
  std::array<ggml_tensor*, 4> modulation{};
  for (size_t index = 0; index < modulation.size(); ++index) {
    auto* view = ggml_cont(context, ggml_view_2d(context, rows, channels, rows->ne[1], rows->nb[1], index * channels * rows->nb[0]));
    // Once per step instead of in every block: the 32 blocks share these rows (tanh was ~0.9 s of a 256-token CPU step).
    modulation[index] = index % 2 ? ggml_tanh(context, view) : ggml_scale_bias(context, view, 1.0f, 1.0f);
  }
  return {embedding, modulation};
}

ggml_tensor* qwen_image_21_project_output(ggml_context* context,
                                        ggml_tensor* hidden,
                                        ggml_tensor* embedding,
                                        ggml_tensor* timestep_indices,
                                        int64_t target_tokens,
                                        const QwenImage21ProjectionWeights& weights) {
  auto* scale = linear(context, weights.final_scale, embedding);
  if (!timestep_indices) return linear(context, weights.output, adaptive_norm(context, hidden, scale));
  scale = ggml_get_rows(context, scale, timestep_indices);
  const auto offset = hidden->ne[1] - target_tokens;
  auto* target = ggml_view_2d(context, hidden, hidden->ne[0], target_tokens, hidden->nb[1], offset * hidden->nb[1]);
  auto* target_scale = ggml_view_2d(context, scale, scale->ne[0], target_tokens, scale->nb[1], offset * scale->nb[1]);
  return linear(context, weights.output, adaptive_norm(context, target, target_scale));
}

ggml_tensor* qwen_image_21_attention(ggml_context* context,
                                   ggml_tensor* hidden,
                                   ggml_tensor* scale,
                                   ggml_tensor* gate,
                                   const std::array<ggml_tensor*, 3>& positions,
                                   ggml_tensor* mask,
                                   const QwenImage21AttentionWeights& weights,
                                   const QwenImage21PrefixKV* prefix,
                                   std::span<ggml_tensor*> capture,
                                   bool transpose_values,
                                   bool flash,
                                   bool round_inputs,
                                   ggml_tensor* rotary_table,
                                   size_t max_score_bytes) {
  const int64_t tokens = hidden->ne[1];
  auto* features = projection_input(context, {weights.query, weights.key, weights.value}, modulated_norm(context, hidden, scale),
                                    round_inputs);
  if (rotary_table) {
    auto* query = cpu_rotary_heads(context, linear(context, weights.query, features), weights.query_norm, rotary_table);
    auto* key = cpu_rotary_heads(context, linear(context, weights.key, features), weights.key_norm, rotary_table);
    auto* value = ggml_reshape_3d(context, linear(context, weights.value, features), kHeadWidth, kHeads, tokens);
    if (prefix && !capture.empty()) {
      const auto rows = [&](ggml_tensor* heads) {
        return ggml_view_3d(context, heads, kHeadWidth, kHeads, prefix->keys->ne[1], heads->nb[1], heads->nb[2], 0);
      };
      capture[0] = ggml_cpy(context, ggml_permute(context, rows(key), 0, 2, 1, 3), prefix->keys);
      capture[1] = ggml_cpy(context, ggml_permute(context, rows(value), 1, 2, 0, 3), prefix->values);
      prefix = nullptr;
    }
    auto* combined = cpu_attention(context, cpu_gemm_kernel(), query, key, value, prefix ? prefix->keys : nullptr,
                                   prefix ? prefix->values : nullptr, mask);
    auto* projected = linear(context, weights.output, projection_input(context, {weights.output}, combined, round_inputs));
    return gated_residual(context, hidden, projected, gate);
  }
  const auto project_heads = [&](ggml_tensor* transform, ggml_tensor* normalization) {
    auto* projected = ggml_reshape_3d(context, linear(context, transform, features), kHeadWidth, kHeads, tokens);
    return ggml_mul(context, ggml_rms_norm(context, projected, kNormEpsilon), normalization);
  };
  const float attention_scale = 1.0f / std::sqrt(float(kHeadWidth));
  const auto by_head = [&](ggml_tensor* heads) { return ggml_permute(context, heads, 0, 2, 1, 3); };
  if (flash) {
    // Everything stays [head width, heads, tokens]; the attention kernel reads permuted views, so nothing is copied.
    auto* query = rotate_heads_in_place(context, project_heads(weights.query, weights.query_norm), positions);
    auto* key = rotate_heads_in_place(context, project_heads(weights.key, weights.key_norm), positions);
    auto* value = ggml_reshape_3d(context, linear(context, weights.value, features), kHeadWidth, kHeads, tokens);
    if (!capture.empty()) {
      key = capture[0] = ggml_cpy(context, key, prefix->keys);
      value = capture[1] = ggml_cpy(context, value, prefix->values);
    } else {
      auto* values = value;
      key = ggml_cast(context, key, GGML_TYPE_F16);
      value = ggml_cast(context, value, GGML_TYPE_F16);
      if (prefix) {
        key = ggml_concat(context, prefix->keys, key, 2);
        value = ggml_concat(context, prefix->values, value, 2);
        if (round_inputs) keep_inputs(value, {values});
      }
    }
    auto* attended = ggml_flash_attn_ext(context, by_head(query), by_head(key), by_head(value), mask, attention_scale, 0.0f, 0.0f);
    ggml_prec_set_acc(attended, GGML_PREC_F32);
    attended = ggml_reshape_2d(context, attended, kHeadWidth * kHeads, tokens);
    auto* projected = linear(context, weights.output, projection_input(context, {weights.output}, attended, round_inputs));
    return gated_residual(context, hidden, projected, gate);
  }
  const auto rotated = [&](ggml_tensor* transform, ggml_tensor* normalization) {
    return ggml_cont(context, by_head(rotate_heads(context, project_heads(transform, normalization), positions)));
  };
  auto* query = rotated(weights.query, weights.query_norm);
  auto* key = rotated(weights.key, weights.key_norm);
  auto* value = ggml_reshape_3d(context, linear(context, weights.value, features), kHeadWidth, kHeads, tokens);
  auto* values_by_token = ggml_cont(context, ggml_permute(context, value, 1, 2, 0, 3));
  if (prefix && capture.empty()) {
    // Later steps run only the target rows and attend to the cached prefix keys and values.
    key = ggml_concat(context, prefix->keys, key, 1);
    values_by_token = ggml_concat(context, prefix->values, values_by_token, 0);
  } else if (prefix) {
    // The first step runs the full sequence and stores the prefix keys and values for later steps.
    capture[0] = ggml_cpy(context, ggml_view_3d(context, key, kHeadWidth, prefix->keys->ne[1], kHeads,
                                                key->nb[1], key->nb[2], 0), prefix->keys);
    capture[1] = ggml_cpy(context, ggml_view_3d(context, values_by_token, prefix->values->ne[0], kHeadWidth, kHeads,
                                                values_by_token->nb[1], values_by_token->nb[2], 0), prefix->values);
  }
  const int64_t queries = query->ne[1];
  int64_t turn = queries;
  if (max_score_bytes && !transpose_values) {
    const auto fitting = static_cast<int64_t>(max_score_bytes / (size_t(key->ne[1]) * kHeads * sizeof(float)));
    turn = std::min(std::max<int64_t>(fitting / 16 * 16, 16), queries);
  }
  if (turn < queries) {
    ggml_tensor* attended = nullptr;
    for (int64_t first = 0; first < queries; first += turn) {
      const int64_t count = std::min(turn, queries - first);
      auto* some = ggml_cont(context, ggml_view_3d(context, query, kHeadWidth, count, kHeads, query->nb[1], query->nb[2],
                                                   first * query->nb[1]));
      auto* part = mask ? ggml_view_2d(context, mask, mask->ne[0], count, mask->nb[1], first * mask->nb[1]) : nullptr;
      auto* shares = ggml_soft_max_ext(context, ggml_mul_mat(context, key, some), part, attention_scale, 0.0f);
      auto* rows = ggml_mul_mat(context, values_by_token, shares);
      attended = attended ? ggml_concat(context, attended, rows, 1) : rows;
    }
    auto* all = ggml_cont(context, ggml_permute(context, attended, 0, 2, 1, 3));
    auto* projected = linear(context, weights.output, ggml_reshape_2d(context, all, kHeadWidth * kHeads, tokens));
    return gated_residual(context, hidden, projected, gate);
  }
  auto* scores = ggml_mul_mat(context, key, query);
  auto* attention = ggml_soft_max_ext(context, scores, mask, attention_scale, 0.0f);
  ggml_tensor* combined = nullptr;
  if (transpose_values) {
    // Queries become the GEMM rows, padded to 16 with zero rows that are dropped below.
    const int64_t queries = attention->ne[1];
    const int64_t padded = (queries + 15) / 16 * 16;
    if (padded != queries) attention = ggml_pad(context, attention, 0, int(padded - queries), 0, 0);
    auto* attended = ggml_mul_mat(context, attention, values_by_token);  // [padded queries, head width, heads]
    attended = ggml_view_3d(context, attended, queries, kHeadWidth, kHeads, attended->nb[1], attended->nb[2], 0);
    combined = ggml_cont(context, ggml_permute(context, attended, 2, 0, 1, 3));
  } else {
    auto* attended = ggml_mul_mat(context, values_by_token, attention);
    combined = ggml_cont(context, ggml_permute(context, attended, 0, 2, 1, 3));
  }
  auto* projected = linear(context, weights.output, ggml_reshape_2d(context, combined, kHeadWidth * kHeads, tokens));
  return gated_residual(context, hidden, projected, gate);
}

ggml_tensor* qwen_image_21_feed_forward(ggml_context* context,
                                      ggml_tensor* hidden,
                                      ggml_tensor* scale,
                                      ggml_tensor* gate,
                                      const QwenImage21FeedForwardWeights& weights,
                                      bool round_inputs) {
  auto* features = projection_input(context, {weights.projection, weights.gate_projection}, modulated_norm(context, hidden, scale),
                                    round_inputs);
  auto* up = linear(context, weights.projection, features);
  auto* gated = linear(context, weights.gate_projection, features);
  auto* activated = projection_input(context, {weights.output}, ggml_swiglu_split(context, gated, up), round_inputs);
  if (activated->op == GGML_OP_CPY) keep_inputs(activated, {gated, up});
  auto* projected = linear(context, weights.output, activated);
  return gated_residual(context, hidden, projected, gate);
}

ggml_tensor* qwen_image_21_transformer(ggml_context* context,
                                     ggml_tensor* text,
                                     ggml_tensor* image,
                                     ggml_tensor* joint_indices,
                                     ggml_tensor* timesteps,
                                     ggml_tensor* timestep_indices,
                                     const std::array<ggml_tensor*, 3>& positions,
                                     ggml_tensor* mask,
                                     int64_t target_tokens,
                                     const QwenImage21ProjectionWeights& projection,
                                     std::span<const QwenImage21BlockWeights> blocks,
                                     std::span<const QwenImage21PrefixKV> prefixes,
                                     std::span<ggml_tensor*> capture,
                                     bool transpose_values,
                                     bool round_inputs) {
  // Without text, the image holds only target rows (cached-prefix steps).
  auto* hidden = text ? qwen_image_21_project_input(context, text, image, joint_indices, projection)
                      : linear(context, projection.image_in, image);
  const auto conditioning = qwen_image_21_condition(context, timesteps, timestep_indices, projection);
  const auto& mod = conditioning.modulation;
  auto* rotary_table = transpose_values && qwen_image_21_cpu_gemm_available() ? cpu_rotary_table(context, positions, kRotaryAxes) : nullptr;
  for (size_t i = 0; i < blocks.size(); ++i) {
    hidden = qwen_image_21_attention(context, hidden, mod[0], mod[1], positions, mask, blocks[i].attention,
                                     prefixes.empty() ? nullptr : &prefixes[i],
                                     capture.empty() ? capture : capture.subspan(i * 2, 2), transpose_values, false,
                                     round_inputs, rotary_table);
    hidden = qwen_image_21_feed_forward(context, hidden, mod[2], mod[3], blocks[i].feed_forward, round_inputs);
  }
  return qwen_image_21_project_output(context, hidden, conditioning.embedding, timestep_indices, target_tokens, projection);
}

void qwen_image_21_matmul_precision(ggml_tensor* matmul, bool float_inputs, bool half_inputs,
                                    const std::function<bool(const ggml_tensor*)>& runs) {
  ggml_prec_set_acc(matmul, GGML_PREC_F32);
  if (float_inputs) ggml_prec_set_src(matmul, GGML_PREC_F32, 1);
  const auto type = matmul->src[0]->type;
  // ROCm (half_inputs): an F16 weight takes F16 inputs with FP32 sums, as F16 denoising does elsewhere, on the package's
  // WMMA kernel. Asked for FP32 inputs it goes to rocBLAS in FP32, 3x slower on RDNA3.
  if (type == GGML_TYPE_F16 && half_inputs) ggml_prec_set_src(matmul, GGML_PREC_F16, 1);
  if (!ggml_is_quantized(type) || runs(matmul)) return;
  ggml_prec_set_src(matmul, half_inputs ? GGML_PREC_F16 : GGML_PREC_UNDEFINED, 1);
  if (!half_inputs) ggml_prec_set_acc(matmul, GGML_PREC_UNDEFINED);
  if (!runs(matmul)) throw std::runtime_error("this device cannot run Qwen Image with " + std::string(ggml_type_name(type)) + " weights");
}

ggml_tensor* qwen_image_21_bf16(ggml_context* context, ggml_tensor* value) {
  return ggml_cast(context, ggml_cast(context, value, GGML_TYPE_BF16), GGML_TYPE_F32);
}

ggml_tensor* qwen_image_21_bf16_transformer(ggml_context* context,
                                          ggml_tensor* text,
                                          ggml_tensor* image,
                                          ggml_tensor* joint_indices,
                                          ggml_tensor* timesteps,
                                          ggml_tensor* timestep_indices,
                                          const std::array<ggml_tensor*, 3>& positions,
                                          ggml_tensor* mask,
                                          int64_t target_tokens,
                                          const QwenImage21ProjectionWeights& projection,
                                          std::span<const QwenImage21BlockWeights> blocks,
                                          std::span<const QwenImage21PrefixKV> prefixes,
                                          std::span<ggml_tensor*> capture) {
  const auto kernel = cpu_gemm_kernel();
  const auto round = [&](ggml_tensor* value) { return qwen_image_21_bf16(context, value); };
  const auto product = [&](ggml_tensor* weight, ggml_tensor* packed) { return cpu_gemm(context, kernel, weight, packed); };
  const auto pack = [&](ggml_tensor* input) { return cpu_gemm_pack_input(context, kernel, input, true); };
  const auto project = [&](ggml_tensor* weight, ggml_tensor* input) { return round(product(weight, pack(input))); };

  auto* hidden = project(projection.image_in, image);
  if (text) {
    auto* normalized = round(ggml_mul(context, ggml_rms_norm(context, text, kNormEpsilon),
                                      ggml_scale_bias(context, projection.text_norm, 1.0f, 1.0f)));
    auto* features = round(gelu_tanh(context, project(projection.text_in, normalized)));
    hidden = ggml_get_rows(context, ggml_concat(context, project(projection.text_out, features), hidden, 1), joint_indices);
  }
  const int64_t width = hidden->ne[0], tokens = hidden->ne[1];

  auto* embedding = project(projection.time_out, round(ggml_silu(context, project(projection.time_in, timesteps))));
  embedding = round(ggml_silu(context, embedding));
  // Rows of shift (this model has none), scale and gate for the fused operations, one row per timestep.
  const auto part = [&](ggml_tensor* rows, int64_t index) {
    return ggml_view_2d(context, rows, width, rows->ne[1], rows->nb[1], index * width * rows->nb[0]);
  };
  const auto table = [&](ggml_tensor* scale, ggml_tensor* gate) {
    auto* rows = ggml_concat(context, ggml_scale(context, scale, 0.0f), scale, 0);
    return gate ? ggml_concat(context, rows, round(ggml_tanh(context, gate)), 0) : rows;
  };
  auto* modulation = project(projection.modulation, embedding);
  auto* attention_table = table(part(modulation, 0), part(modulation, 1));
  auto* feed_forward_table = table(part(modulation, 2), part(modulation, 3));
  auto* rotary = cpu_rotary_table(context, positions, kRotaryAxes);

  for (size_t i = 0; i < blocks.size(); ++i) {
    const auto& attention = blocks[i].attention;
    const auto& feed_forward = blocks[i].feed_forward;
    auto* features = cpu_gemm_pack_modulated(context, kernel, hidden, attention_table, timestep_indices, true);
    auto* query = cpu_rotary_heads(context, product(attention.query, features), attention.query_norm, rotary, CpuHeadRounding::steps);
    auto* key = cpu_rotary_heads(context, product(attention.key, features), attention.key_norm, rotary, CpuHeadRounding::steps);
    auto* value = ggml_reshape_3d(context, product(attention.value, features), kHeadWidth, kHeads, tokens);
    const auto* prefix = prefixes.empty() || !capture.empty() ? nullptr : &prefixes[i];
    if (!capture.empty()) {
      const auto rows = [&](ggml_tensor* heads) {
        return ggml_view_3d(context, heads, kHeadWidth, kHeads, prefixes[i].keys->ne[1], heads->nb[1], heads->nb[2], 0);
      };
      capture[2 * i] = ggml_cpy(context, ggml_permute(context, rows(key), 0, 2, 1, 3), prefixes[i].keys);
      capture[2 * i + 1] = ggml_cpy(context, ggml_permute(context, rows(value), 1, 2, 0, 3), prefixes[i].values);
    }
    auto* attended = cpu_attention(context, kernel, query, key, value, prefix ? prefix->keys : nullptr,
                                   prefix ? prefix->values : nullptr, mask, true);
    hidden = cpu_gated_sum(context, hidden, product(attention.output, pack(attended)), nullptr, attention_table, timestep_indices, true);
    features = cpu_gemm_pack_modulated(context, kernel, hidden, feed_forward_table, timestep_indices, true);
    auto* gated = cpu_gemm_gated(context, kernel, feed_forward.gate_projection, feed_forward.projection, features, true);
    hidden = cpu_gated_sum(context, hidden, product(feed_forward.output, gated), nullptr, feed_forward_table, timestep_indices, true);
  }
  // The target rows come last and have the active timestep, row 0.
  auto* target = ggml_view_2d(context, hidden, width, target_tokens, hidden->nb[1], (tokens - target_tokens) * hidden->nb[1]);
  auto* last = cpu_gemm_pack_modulated(context, kernel, target, table(project(projection.final_scale, embedding), nullptr), nullptr, true);
  return round(product(projection.output, last));
}

}  // namespace vc::media

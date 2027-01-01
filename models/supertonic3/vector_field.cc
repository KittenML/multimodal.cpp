#include "vector_field.h"

#include <ggml.h>

#include <array>
#include <cstdint>
#include <stdexcept>
#include <string>

namespace mm_supertonic3 {
namespace {

constexpr int64_t kLatent = 144;
constexpr int64_t kWidth = 512;
constexpr int64_t kText = 256;
constexpr int64_t kStyleFrames = 50;
constexpr int64_t kHead = 64;
constexpr int64_t kStyleHead = 128;
constexpr int64_t kTime = 64;
const std::string kVector = "vector_estimator.tts.ttl.vector_field.";
const std::string kUnconditional = "vector_estimator.tts.ttl.uncond_masker.";
const std::string kTimePrefix = kVector + "time_encoder.";
const std::string kPosition = kVector + "main_blocks.3.attn.theta";
constexpr std::array kDilation{1, 2, 4, 8};

struct Projections {
  int time;
  std::array<int, 4> text;
  std::array<int, 4> style;
};

// The exporter retains these linear matrices under anonymous initializer names.
constexpr std::array kProjections{
    Projections{3384, {3390, 3391, 3392, 3399}, {3405, 3406, 3407, 3408}},
    Projections{3429, {3435, 3436, 3437, 3444}, {3450, 3451, 3452, 3453}},
    Projections{3474, {3480, 3481, 3482, 3489}, {3495, 3496, 3497, 3498}},
    Projections{3519, {3525, 3526, 3527, 3534}, {3540, 3541, 3542, 3543}},
};

struct Rotary {
  ggml_tensor* cosine;
  ggml_tensor* sine;
};

class VectorField {
 public:
  VectorField(ggml_context* graph, const WeightMap& weights) : g_(graph), weights_(weights) {}

  ggml_tensor* step(ggml_tensor* latent, ggml_tensor* text, ggml_tensor* style, ggml_tensor* latent_positions,
                    ggml_tensor* text_positions, ggml_tensor* current, ggml_tensor* total) const {
    auto* projection = project(latent, kVector + "proj_in.net", kWidth, false);
    auto* relative_time = ggml_div(g_, current, total);
    auto* time = time_encoding(relative_time);
    const auto q = rotary(latent_positions);
    const auto k = rotary(text_positions);
    auto* style_key = weight("/vector_estimator/Expand_output_0", kText, kStyleFrames);
    auto* null_text = ggml_reshape_2d(g_, weight(kUnconditional + "text_special_token", 1, kText), kText, 1);
    null_text = ggml_repeat_4d(g_, null_text, kText, text->ne[1], 1, 1);
    auto* null_key = weight(kUnconditional + "style_key_special_token", kText, kStyleFrames);
    auto* null_value = weight(kUnconditional + "style_value_special_token", kText, kStyleFrames);
    auto* conditional = predict(projection, time, text, style_key, style, q, k);
    auto* unconditional = predict(projection, time, null_text, null_key, null_value, q, k);
    auto* direction = ggml_sub(g_, ggml_scale(g_, conditional, 4.0f), ggml_scale(g_, unconditional, 3.0f));
    auto* interval = ggml_repeat(g_, total, direction);
    return ggml_add(g_, latent, ggml_div(g_, direction, interval));
  }

 private:
  ggml_tensor* weight(const std::string& name, int64_t width, int64_t height = 1, int64_t depth = 1) const {
    const auto found = weights_.find(name);
    if (found == weights_.end() || !found->second || found->second->type != GGML_TYPE_F32 ||
        found->second->ne[0] != width || found->second->ne[1] != height ||
        found->second->ne[2] != depth || found->second->ne[3] != 1) {
      throw std::runtime_error("invalid Supertonic 3 vector-field weight " + name);
    }
    return found->second;
  }

  ggml_tensor* predict(ggml_tensor* x, ggml_tensor* time, ggml_tensor* text, ggml_tensor* style_key,
                       ggml_tensor* style, const Rotary& q, const Rotary& k) const {
    for (std::size_t stage = 0; stage < kProjections.size(); ++stage) {
      const auto block = [&](int offset) { return kVector + "main_blocks." + std::to_string(6 * stage + offset); };
      const auto& projection = kProjections[stage];
      for (std::size_t layer = 0; layer < kDilation.size(); ++layer) {
        x = convnext(x, block(0) + ".convnext." + std::to_string(layer), kDilation[layer]);
      }
      x = ggml_add(g_, x, linear(time, projection.time, kWidth, block(1) + ".linear.linear.bias"));
      x = convnext(x, block(2) + ".convnext.0", 1);
      auto* attended = attention(x, text, text, block(3) + ".attn", projection.text, kWidth, kHead, &q, &k);
      x = normalize(ggml_add(g_, x, attended), block(3) + ".norm.norm");
      x = convnext(x, block(4) + ".convnext.0", 1);
      attended = attention(x, style_key, style, block(5) + ".attention", projection.style, kText, kStyleHead);
      x = normalize(ggml_add(g_, x, attended), block(5) + ".norm.norm");
    }
    for (int layer = 0; layer < 4; ++layer) {
      x = convnext(x, kVector + "last_convnext.convnext." + std::to_string(layer), 1);
    }
    return project(x, kVector + "proj_out.net", kLatent, false);
  }

  ggml_tensor* dense(ggml_tensor* x, const std::string& name, int64_t output) const {
    return ggml_add(g_, ggml_mul_mat(g_, weight(name + ".weight", x->ne[0], output), x),
                    weight(name + ".bias", output));
  }

  ggml_tensor* linear(ggml_tensor* x, int index, int64_t output, const std::string& bias) const {
    auto* stored = weight("onnx::MatMul_" + std::to_string(index), output, x->ne[0]);
    auto* matrix = ggml_cont(g_, ggml_transpose(g_, stored));
    return ggml_add(g_, ggml_mul_mat(g_, matrix, x), weight(bias, output));
  }

  ggml_tensor* project(ggml_tensor* x, const std::string& name, int64_t output, bool bias = true) const {
    const auto width = x->ne[0];
    auto* matrix = ggml_reshape_2d(g_, weight(name + ".weight", 1, width, output), width, output);
    auto* y = ggml_mul_mat(g_, matrix, x);
    return bias ? ggml_add(g_, y, weight(name + ".bias", output)) : y;
  }

  ggml_tensor* normalize(ggml_tensor* x, const std::string& name) const {
    return ggml_add(g_, ggml_mul(g_, ggml_norm(g_, x, 1e-6f), weight(name + ".weight", kWidth)),
                    weight(name + ".bias", kWidth));
  }

  ggml_tensor* convnext(ggml_tensor* x, const std::string& name, int dilation) const {
    const auto frames = x->ne[1];
    auto* first = ggml_view_1d(g_, x, kWidth, 0);
    auto* last = ggml_view_1d(g_, x, kWidth, (frames - 1) * x->nb[1]);
    auto* padded = ggml_concat(g_, ggml_repeat_4d(g_, first, kWidth, 2 * dilation, 1, 1), x, 1);
    padded = ggml_concat(g_, padded, ggml_repeat_4d(g_, last, kWidth, 2 * dilation, 1, 1), 1);
    auto* weight_taps = weight(name + ".dwconv.weight", 5, 1, kWidth);
    weight_taps = ggml_cont(g_, ggml_transpose(g_, ggml_reshape_2d(g_, weight_taps, 5, kWidth)));
    auto* filtered = ggml_repeat(g_, weight(name + ".dwconv.bias", kWidth), x);
    for (int tap = 0; tap < 5; ++tap) {
      auto* coefficients = ggml_view_1d(g_, weight_taps, kWidth, tap * weight_taps->nb[1]);
      auto* window = ggml_view_2d(g_, padded, kWidth, frames, padded->nb[1], tap * dilation * padded->nb[1]);
      filtered = ggml_add(g_, filtered, ggml_mul(g_, window, coefficients));
    }
    auto* y = ggml_gelu_erf(g_, project(normalize(filtered, name + ".norm.norm"), name + ".pwconv1", 4 * kWidth));
    y = project(y, name + ".pwconv2", kWidth);
    auto* gamma = ggml_reshape_1d(g_, weight(name + ".gamma", 1, kWidth), kWidth);
    return ggml_add(g_, x, ggml_mul(g_, y, gamma));
  }

  ggml_tensor* time_encoding(ggml_tensor* time) const {
    constexpr int64_t frequencies = kTime / 2;
    const auto prefix = "/vector_estimator/vector_field/time_encoder/sinusoidal/";
    auto* frequency = weight(std::string(prefix) + "Constant_3_output_0", frequencies);
    auto* phase = ggml_mul(g_, frequency, ggml_repeat(g_, ggml_scale(g_, time, 1000), frequency));
    auto* features = ggml_concat(g_, ggml_sin(g_, phase), ggml_cos(g_, phase), 0);
    auto* y = dense(features, kTimePrefix + "mlp.0.linear", 4 * kTime);
    y = ggml_mul(g_, y, ggml_tanh(g_, ggml_softplus(g_, y)));
    return dense(y, kTimePrefix + "mlp.2.linear", kTime);
  }

  Rotary rotary(ggml_tensor* position) const {
    const auto frames = position->ne[0];
    auto* theta = weight(kPosition, kHead / 2);
    auto* positions = ggml_repeat_4d(g_, ggml_reshape_2d(g_, position, 1, frames), kHead / 2, frames, 1, 1);
    auto* phase = ggml_mul(g_, positions, theta);
    return {ggml_cos(g_, phase), ggml_sin(g_, phase)};
  }

  ggml_tensor* rotate(ggml_tensor* head, const Rotary& phase) const {
    auto* a = ggml_view_2d(g_, head, kHead / 2, head->ne[1], head->nb[1], 0);
    auto* b = ggml_view_2d(g_, head, kHead / 2, head->ne[1], head->nb[1], (kHead / 2) * head->nb[0]);
    auto* first = ggml_sub(g_, ggml_mul(g_, a, phase.cosine), ggml_mul(g_, b, phase.sine));
    auto* second = ggml_add(g_, ggml_mul(g_, a, phase.sine), ggml_mul(g_, b, phase.cosine));
    return ggml_concat(g_, first, second, 0);
  }

  ggml_tensor* attention(ggml_tensor* x, ggml_tensor* context_key, ggml_tensor* context_value, const std::string& name,
                         const std::array<int, 4>& matrix, int64_t width, int64_t head_width,
                         const Rotary* query_phase = nullptr, const Rotary* key_phase = nullptr) const {
    auto* queries = linear(x, matrix[0], width, name + ".W_query.linear.bias");
    auto* keys = linear(context_key, matrix[1], width, name + ".W_key.linear.bias");
    auto* values = linear(context_value, matrix[2], width, name + ".W_value.linear.bias");
    if (!key_phase) keys = ggml_tanh(g_, keys);
    const auto head = [&](ggml_tensor* input, int64_t index) {
      return ggml_view_2d(g_, input, head_width, input->ne[1], input->nb[1], index * head_width * input->nb[0]);
    };
    ggml_tensor* result = nullptr;
    for (int64_t i = 0; i < width / head_width; ++i) {
      auto* q = head(queries, i);
      auto* k = head(keys, i);
      if (query_phase) q = rotate(q, *query_phase);
      if (key_phase) k = rotate(k, *key_phase);
      auto* logits = ggml_scale(g_, ggml_mul_mat(g_, k, q), 1.0f / 16.0f);
      auto* v = ggml_cont(g_, ggml_transpose(g_, head(values, i)));
      auto* attended = ggml_mul_mat(g_, v, ggml_soft_max(g_, logits));
      result = result ? ggml_concat(g_, result, attended, 0) : attended;
    }
    return linear(result, matrix[3], kWidth, name + ".out_fc.linear.bias");
  }

  ggml_context* g_;
  const WeightMap& weights_;
};

bool f32_matrix(const ggml_tensor* x, int64_t width) {
  return x && x->type == GGML_TYPE_F32 && x->ne[0] == width && x->ne[1] >= 1 && x->ne[2] == 1 && x->ne[3] == 1;
}

bool f32_vector(const ggml_tensor* x, int64_t length) {
  return f32_matrix(x, length) && x->ne[1] == 1;
}

}  // namespace

ggml_tensor* build_vector_step(ggml_context* graph, const WeightMap& weights, ggml_tensor* latent,
                                ggml_tensor* text, ggml_tensor* style, ggml_tensor* latent_positions,
                                ggml_tensor* text_positions, ggml_tensor* current_step, ggml_tensor* total_steps) {
  if (!f32_matrix(latent, kLatent) || !f32_matrix(text, kText) || !f32_matrix(style, kText) ||
      style->ne[1] != kStyleFrames || !f32_vector(latent_positions, latent->ne[1]) ||
      !f32_vector(text_positions, text->ne[1]) || !f32_vector(current_step, 1) || !f32_vector(total_steps, 1)) {
    throw std::invalid_argument("invalid Supertonic vector field inputs");
  }
  return VectorField(graph, weights).step(latent, text, style, latent_positions, text_positions, current_step, total_steps);
}

}  // namespace mm_supertonic3

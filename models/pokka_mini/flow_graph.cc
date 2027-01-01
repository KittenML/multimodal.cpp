#include "flow_graph.h"

#include "graph_weights.h"

#include <ggml.h>

#include <cstdint>
#include <stdexcept>
#include <string>

namespace mm_pokka {
namespace {

using detail::linear;
using detail::norm;
using detail::projection_weights;
using detail::tensor;
using detail::weight;

constexpr int64_t kLatentWidth = 32;
constexpr int64_t kConditioningWidth = 640;
constexpr int64_t kFlowWidth = 768;
constexpr int kLayers = 6;

bool matrix(const ggml_tensor* x, int64_t input, int64_t batch) {
  return x && x->type == GGML_TYPE_F32 && x->ne[0] == input && x->ne[1] == batch && x->ne[2] == 1 && x->ne[3] == 1;
}

ggml_tensor* timestep(ggml_context* graph, ggml_context* weights, int index, float t) {
  const auto name = "flow.time_embed." + std::to_string(index);
  auto* frequencies = weight(weights, name + ".freqs");
  if (!matrix(frequencies, frequencies->ne[0], 1)) throw std::runtime_error("invalid Pokka timestep frequencies");
  auto* angles = ggml_scale(graph, frequencies, t);
  auto* harmonics = ggml_concat(graph, ggml_cos(graph, angles), ggml_sin(graph, angles), 0);
  const auto hidden_width = projection_weights(weights, name + ".mlp.2.weight", 0, kFlowWidth)->ne[0];
  auto* features = ggml_silu(graph, linear(graph, weights, harmonics, name + ".mlp.0", hidden_width));
  features = linear(graph, weights, features, name + ".mlp.2", kFlowWidth);

  // The publisher scales the original values by inverse sample deviation.
  // Centering is used only to compute the variance with N - 1 degrees of freedom.
  auto* mean = ggml_repeat(graph, ggml_mean(graph, features), features);
  auto* centered = ggml_sub(graph, features, mean);
  auto* variance = ggml_mean(graph, ggml_sqr(graph, centered));
  const float sample_scale = static_cast<float>(kFlowWidth) / (kFlowWidth - 1);
  auto* deviation = ggml_sqrt(graph, ggml_scale_bias(graph, variance, sample_scale, 1.0e-5f));
  auto* alpha = tensor(weights, name + ".mlp.3.alpha", kFlowWidth);
  return ggml_div(graph, ggml_mul(graph, features, alpha), ggml_repeat(graph, deviation, features));
}

ggml_tensor* mod_part(ggml_context* graph, ggml_tensor* mods, int index) {
  return ggml_view_2d(graph, mods, kFlowWidth, mods->ne[1], mods->nb[1], index * kFlowWidth * mods->nb[0]);
}

ggml_tensor* modulate(ggml_context* graph, ggml_tensor* x, ggml_tensor* mods) {
  auto* scale = ggml_scale_bias(graph, ggml_cont(graph, mod_part(graph, mods, 1)), 1.0f, 1.0f);
  return ggml_add(graph, ggml_mul(graph, x, scale), mod_part(graph, mods, 0));
}

}  // namespace

ggml_tensor* build_flow_time_embedding(ggml_context* graph, ggml_context* weights) {
  auto* from = timestep(graph, weights, 0, 0.0f);
  auto* to = timestep(graph, weights, 1, 1.0f);
  return ggml_scale(graph, ggml_add(graph, from, to), 0.5f);
}

ggml_tensor* build_flow_step(ggml_context* graph, ggml_context* weights, ggml_tensor* conditioning,
                             ggml_tensor* noise, ggml_tensor* time_embedding) {
  if (!conditioning || conditioning->ne[1] < 1 || !matrix(conditioning, kConditioningWidth, conditioning->ne[1])
      || !matrix(noise, kLatentWidth, conditioning->ne[1]) || !matrix(time_embedding, kFlowWidth, 1)) {
    throw std::invalid_argument("Pokka flow needs matched float32 conditioning and noise and a 768-value time embedding");
  }
  auto* h = linear(graph, weights, noise, "flow.input_proj", kFlowWidth);
  auto* cond = linear(graph, weights, conditioning, "flow.cond_embed", kFlowWidth);
  cond = ggml_silu(graph, ggml_add(graph, cond, time_embedding));

  for (int layer = 0; layer < kLayers; ++layer) {
    const auto name = "flow.res_blocks." + std::to_string(layer);
    auto* mods = linear(graph, weights, cond, name + ".adaLN_modulation.1", 3 * kFlowWidth);
    auto* activated = modulate(graph, norm(graph, weights, h, name + ".in_ln"), mods);
    const auto hidden_width = projection_weights(weights, name + ".mlp.2.weight", 0, kFlowWidth)->ne[0];
    auto* hidden = ggml_silu(graph, linear(graph, weights, activated, name + ".mlp.0", hidden_width));
    auto* result = linear(graph, weights, hidden, name + ".mlp.2", kFlowWidth);
    h = ggml_add(graph, h, ggml_mul(graph, result, mod_part(graph, mods, 2)));
  }

  auto* mods = linear(graph, weights, cond, "flow.final_layer.adaLN_modulation.1", 2 * kFlowWidth);
  auto* activation = modulate(graph, ggml_norm(graph, h, 1.0e-6f), mods);
  auto* velocity = linear(graph, weights, activation, "flow.final_layer.linear", kLatentWidth);
  return ggml_add(graph, noise, velocity);
}

}  // namespace mm_pokka

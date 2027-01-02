#include "g2p_graph.h"

#include "pack.h"

#include <ggml.h>

#include <cmath>
#include <limits>
#include <stdexcept>
#include <string>

namespace mm_tiny_voca {
namespace {

bool f32_shape(const ggml_tensor* tensor, int64_t first, int64_t second = 1, int64_t third = 1) {
  return tensor->type == GGML_TYPE_F32 && tensor->ne[0] == first && tensor->ne[1] == second &&
         tensor->ne[2] == third && tensor->ne[3] == 1 && ggml_is_contiguous(tensor);
}

ggml_tensor* weight(const Pack& pack, const std::string& name, int64_t n0, int64_t n1 = 1, int64_t n2 = 1) {
  auto* tensor = pack.g2p(name);
  if (!f32_shape(tensor, n0, n1, n2)) throw std::invalid_argument("invalid Dizione tensor " + name);
  return tensor;
}

ggml_tensor* multiply(ggml_context* graph, ggml_tensor* matrix, ggml_tensor* input) {
  auto* result = ggml_mul_mat(graph, matrix, input);
  ggml_prec_set_acc(result, GGML_PREC_F32);
  return result;
}

// A balanced concatenation keeps intermediate copies bounded.
ggml_tensor* concatenate_steps(ggml_context* graph, std::span<ggml_tensor* const> steps) {
  if (steps.size() == 1) return steps.front();
  const auto half = steps.size() / 2;
  auto* left = concatenate_steps(graph, steps.first(half));
  auto* right = concatenate_steps(graph, steps.subspan(half));
  return ggml_concat(graph, left, right, 1);
}

ggml_tensor* recurrent_direction(ggml_context* graph, const Pack& pack, ggml_tensor* x, int layer, bool reverse) {
  const std::string prefix = "gru__";
  const auto suffix = "_l" + std::to_string(layer) + (reverse ? "_reverse" : "");
  auto* recurrent = pack.g2p(prefix + "weight_hh" + suffix);
  const auto hidden = recurrent->ne[0];
  const auto gates = 3 * hidden;
  if (!f32_shape(recurrent, hidden, gates)) throw std::invalid_argument("invalid Dizione recurrent matrix");
  auto* input = multiply(graph, weight(pack, prefix + "weight_ih" + suffix, x->ne[0], gates), x);
  input = ggml_add(graph, input, weight(pack, prefix + "bias_ih" + suffix, gates));
  auto* bias = weight(pack, prefix + "bias_hh" + suffix, gates);

  const auto gate = [&](ggml_tensor* tensor, int index, int64_t step = 0) {
    return ggml_view_1d(graph, tensor, hidden, step * tensor->nb[1] + index * hidden * tensor->nb[0]);
  };
  auto* state = ggml_scale(graph, gate(input, 0), 0.f);
  std::vector<ggml_tensor*> states(x->ne[1]);
  for (int64_t n = 0; n < x->ne[1]; ++n) {
    const int64_t t = reverse ? x->ne[1] - 1 - n : n;
    auto* projection = ggml_add(graph, multiply(graph, recurrent, state), bias);
    auto* reset = ggml_sigmoid(graph, ggml_add(graph, gate(input, 0, t), gate(projection, 0)));
    auto* update = ggml_sigmoid(graph, ggml_add(graph, gate(input, 1, t), gate(projection, 1)));
    auto* gated = ggml_mul(graph, reset, gate(projection, 2));
    auto* candidate = ggml_tanh(graph, ggml_add(graph, gate(input, 2, t), gated));
    auto* complement = ggml_scale_bias(graph, update, -1.f, 1.f);
    state = ggml_add(graph, ggml_mul(graph, complement, candidate), ggml_mul(graph, update, state));
    states[t] = state;
  }
  return concatenate_steps(graph, states);
}

}  // namespace

ggml_tensor* build_g2p_features(ggml_context* graph, const Pack& pack,
                                ggml_tensor* letter_ids, int conv_layers) {
  if (!graph || !letter_ids || letter_ids->type != GGML_TYPE_I32 ||
      letter_ids->ne[0] < 1 || letter_ids->ne[1] != 1 || letter_ids->ne[2] != 1 || letter_ids->ne[3] != 1 ||
      !ggml_is_contiguous(letter_ids) || conv_layers < 0 || conv_layers > 16) {
    throw std::invalid_argument("invalid Dizione letter input");
  }
  auto* embedding = pack.g2p("embed__weight");
  auto* slot = pack.g2p("slot");
  const auto letters = letter_ids->ne[0];
  const auto channels = embedding->ne[0];
  const auto slots = slot->ne[1];
  if (!f32_shape(embedding, channels, embedding->ne[1]) || !f32_shape(slot, channels, slots)) {
    throw std::invalid_argument("invalid Dizione embedding dimensions");
  }
  const auto frames = slots * letters;
  auto* x = ggml_get_rows(graph, embedding, letter_ids);
  x = ggml_repeat_4d(graph, ggml_reshape_3d(graph, x, channels, 1, letters), channels, slots, letters, 1);
  x = ggml_reshape_2d(graph, ggml_add(graph, x, slot), channels, frames);

  for (int layer = 0; layer < conv_layers; ++layer) {
    const auto norm_prefix = "norms__" + std::to_string(layer) + "__";
    const auto conv_prefix = "convs__" + std::to_string(layer) + "__";
    auto* normalized = ggml_norm(graph, x, 1e-5f);
    normalized = ggml_mul(graph, normalized, weight(pack, norm_prefix + "weight", channels));
    normalized = ggml_add(graph, normalized, weight(pack, norm_prefix + "bias", channels));

    auto* kernel = pack.g2p(conv_prefix + "weight");
    const auto taps = kernel->ne[0];
    if (taps < 1 || taps % 2 == 0 || !f32_shape(kernel, taps, channels, channels)) {
      throw std::invalid_argument("invalid Dizione convolution dimensions");
    }
    auto* time_major = ggml_cont(graph, ggml_transpose(graph, normalized));
    auto* columns = ggml_im2col(graph, kernel, time_major, 1, 0, taps / 2, 0, 1, 0, false, GGML_TYPE_F32);
    auto* filtered = ggml_mul_mat(graph, ggml_reshape_2d(graph, kernel, channels * taps, channels), columns);
    ggml_prec_set_acc(filtered, GGML_PREC_F32);
    filtered = ggml_add(graph, filtered, weight(pack, conv_prefix + "bias", channels));
    x = ggml_add(graph, x, ggml_relu(graph, filtered));
  }
  return x;
}

ggml_tensor* build_g2p_logits(ggml_context* graph, const Pack& pack,
                              ggml_tensor* features, int recurrent_layers) {
  if (!graph || !features || !f32_shape(features, features->ne[0], features->ne[1]) ||
      features->ne[1] < 1 || recurrent_layers < 1 || recurrent_layers > 16) {
    throw std::invalid_argument("invalid Dizione recurrent input");
  }
  auto* x = features;
  for (int layer = 0; layer < recurrent_layers; ++layer) {
    auto* forward = recurrent_direction(graph, pack, x, layer, false);
    auto* reverse = recurrent_direction(graph, pack, x, layer, true);
    x = ggml_concat(graph, forward, reverse, 0);
  }
  auto* head = pack.g2p("out__weight");
  const auto labels = head->ne[1];
  if (labels < 2 || !f32_shape(head, x->ne[0], labels)) {
    throw std::invalid_argument("invalid Dizione output matrix");
  }
  return ggml_add(graph, multiply(graph, head, x), weight(pack, "out__bias", labels));
}

std::vector<int32_t> collapse_g2p_ctc(std::span<const float> logits, int64_t labels) {
  if (labels < 2 || labels > std::numeric_limits<int32_t>::max() || logits.empty() ||
      logits.size() % static_cast<size_t>(labels) != 0) {
    throw std::invalid_argument("invalid Dizione output shape");
  }
  std::vector<int32_t> symbols;
  int32_t previous = 0;
  for (size_t offset = 0; offset < logits.size(); offset += labels) {
    int32_t best = 0;
    for (int32_t label = 0; label < labels; ++label) {
      if (!std::isfinite(logits[offset + label])) throw std::invalid_argument("nonfinite Dizione output");
      if (logits[offset + label] > logits[offset + best]) best = label;
    }
    if (best != 0 && best != previous) symbols.push_back(best);
    previous = best;
  }
  return symbols;
}

}  // namespace mm_tiny_voca

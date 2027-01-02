#include "prosody_graph.h"

#include <ggml.h>

#include <algorithm>
#include <cmath>
#include <stdexcept>
#include <string>

namespace mm_tiny_voca {
namespace {

constexpr int channels = acoustic_channels;
constexpr int features = 3;
constexpr int frame_limit = 3000;
constexpr int token_limit = 512;
constexpr int vowel_start = 43;
constexpr int vocab_size = 76;

bool shape(const ggml_tensor* tensor, int64_t n0, int64_t n1 = 1) {
  return tensor && tensor->type == GGML_TYPE_F32 && tensor->ne[0] == n0 && tensor->ne[1] == n1 &&
         tensor->ne[2] == 1 && tensor->ne[3] == 1 && ggml_is_contiguous(tensor);
}

ggml_tensor* lookup(const AcousticWeights& weights, const std::string& name, int64_t width, int64_t height = 1) {
  const auto it = weights.find("model." + name);
  if (it == weights.end() || !shape(it->second, width, height)) {
    throw std::invalid_argument("invalid TinyVoca F32 weight " + name);
  }
  return it->second;
}

ggml_tensor* linear(ggml_context* graph, const AcousticWeights& weights, ggml_tensor* x,
                    const std::string& layer, int output) {
  auto* y = ggml_mul_mat(graph, lookup(weights, layer + ".weight", x->ne[0], output), x);
  ggml_prec_set_acc(y, GGML_PREC_F32);
  return ggml_add(graph, y, lookup(weights, layer + ".bias", output));
}

void check_hidden(ggml_context* graph, ggml_tensor* hidden, ggml_tensor* keep) {
  const auto frames = hidden ? hidden->ne[1] : 0;
  if (!graph || frames < 1 || frames > frame_limit || !shape(hidden, channels, frames) ||
      (keep && !shape(keep, 1, frames))) {
    throw std::invalid_argument("invalid TinyVoca prosody graph input");
  }
}

}  // namespace

ggml_tensor* build_prosody_head(ggml_context* graph, const AcousticWeights& weights,
                                ggml_tensor* hidden, ggml_tensor* keep) {
  check_hidden(graph, hidden, keep);
  auto* prediction = linear(graph, weights, hidden, "prosody_head", features);
  return keep ? ggml_mul(graph, prediction, keep) : prediction;
}

ProsodyControls prepare_prosody(std::span<const float> prediction, std::span<const int32_t> owners,
                                std::span<const int32_t> tokens, size_t valid_frames, float pitch_range,
                                bool voiced_vowels) {
  const auto frames = owners.size();
  if (frames > frame_limit || prediction.size() != features * frames || valid_frames == 0 ||
      valid_frames > frames || tokens.empty() || tokens.size() > token_limit ||
      !std::isfinite(pitch_range) || pitch_range < 0.f || pitch_range > 3.f) {
    throw std::invalid_argument("invalid TinyVoca prosody controls");
  }
  ProsodyControls result{std::vector<float>(prediction.size()), std::vector<float>(prediction.size())};
  float voiced_sum = 0.f;
  int voiced_count = 0;
  for (size_t i = 0; i < valid_frames; ++i) {
    const int32_t owner = owners[i];
    if (owner < 0 || static_cast<size_t>(owner) >= tokens.size() || tokens[owner] < 0 || tokens[owner] >= vocab_size) {
      throw std::invalid_argument("invalid TinyVoca frame owner or token");
    }
    const auto offset = features * i;
    const auto pitch = prediction[offset];
    auto voicing = prediction[offset + 1];
    const auto energy = prediction[offset + 2];
    if (!std::isfinite(pitch) || !std::isfinite(voicing) || !std::isfinite(energy)) {
      throw std::invalid_argument("invalid TinyVoca prosody prediction");
    }
    if (voiced_vowels && tokens[owner] >= vowel_start) voicing = std::max(voicing, 2.f);
    result.adjusted[offset] = pitch;
    result.adjusted[offset + 1] = voicing;
    result.adjusted[offset + 2] = energy;
    if (voicing > 0.f && pitch_range != 1.f) {
      voiced_sum += pitch;
      ++voiced_count;
    }
  }
  const float mean = voiced_sum / static_cast<float>(std::max(voiced_count, 1));
  for (size_t i = 0; i < valid_frames; ++i) {
    const auto offset = features * i;
    float& pitch = result.adjusted[offset];
    if (pitch_range != 1.f) pitch = mean + (pitch - mean) * pitch_range;
    result.condition[offset] = std::clamp(pitch, -2.f, 1.5f);
    result.condition[offset + 1] = result.adjusted[offset + 1] > 0.f ? 1.f : 0.f;
    result.condition[offset + 2] = std::clamp(result.adjusted[offset + 2], -4.5f, 3.f);
  }
  return result;
}

ggml_tensor* build_decoder_ingress(ggml_context* graph, const AcousticWeights& weights,
                                   ggml_tensor* hidden, ggml_tensor* condition, ggml_tensor* keep) {
  check_hidden(graph, hidden, keep);
  if (!shape(condition, features, hidden->ne[1])) {
    throw std::invalid_argument("invalid TinyVoca decoder condition");
  }
  auto* ingress = ggml_add(graph, hidden, linear(graph, weights, condition, "prosody_projection", channels));
  return keep ? ggml_mul(graph, ingress, keep) : ingress;
}

}  // namespace mm_tiny_voca

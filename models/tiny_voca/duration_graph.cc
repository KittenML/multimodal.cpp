#include "duration_graph.h"

#include <ggml.h>

#include <algorithm>
#include <cmath>
#include <stdexcept>
#include <string>

namespace mm_tiny_voca {
namespace {

constexpr int channels = acoustic_channels;
constexpr int predictor_channels = 128;
constexpr size_t max_tokens = 512;
constexpr size_t frame_limit = 3000;

bool shape(const ggml_tensor* tensor, ggml_type type, int64_t n0, int64_t n1 = 1, int64_t n2 = 1) {
  return tensor && tensor->type == type && tensor->ne[0] == n0 && tensor->ne[1] == n1 &&
         tensor->ne[2] == n2 && tensor->ne[3] == 1 && ggml_is_contiguous(tensor);
}

class Graph {
 public:
  Graph(ggml_context* graph, const AcousticWeights& weights) : g_(graph), weights_(weights) {}

  ggml_tensor* weight(const std::string& name, int64_t n0, int64_t n1 = 1, int64_t n2 = 1) const {
    const auto it = weights_.find("model." + name);
    if (it == weights_.end() || !shape(it->second, GGML_TYPE_F32, n0, n1, n2)) {
      throw std::invalid_argument("invalid TinyVoca F32 weight " + name);
    }
    return it->second;
  }

  ggml_tensor* dense(ggml_tensor* x, const std::string& name, int64_t output) const {
    auto* y = ggml_mul_mat(g_, weight(name + ".weight", x->ne[0], output), x);
    ggml_prec_set_acc(y, GGML_PREC_F32);
    return ggml_add(g_, y, weight(name + ".bias", output));
  }

  ggml_tensor* predictor_layer(ggml_tensor* x, const std::string& suffix) const {
    const auto input = x->ne[0];
    const auto tokens = x->ne[1];
    const auto conv = "duration.conv" + suffix;
    const auto norm = "duration.norm" + suffix;
    auto* w = weight(conv + ".weight", 3, input, predictor_channels);
    // im2col packs kernel taps within each channel, matching the publisher's Conv1d weights.
    auto* time_major = ggml_cont(g_, ggml_transpose(g_, x));
    auto* columns = ggml_im2col(g_, w, time_major, 1, 0, 1, 0, 1, 0, false, GGML_TYPE_F32);
    auto* y = ggml_mul_mat(g_, ggml_reshape_2d(g_, w, 3 * input, predictor_channels),
                          ggml_reshape_2d(g_, columns, 3 * input, tokens));
    ggml_prec_set_acc(y, GGML_PREC_F32);
    y = ggml_add(g_, y, weight(conv + ".bias", predictor_channels));
    y = ggml_norm(g_, ggml_gelu_erf(g_, y), 1e-5f);
    return ggml_add(g_, ggml_mul(g_, y, weight(norm + ".weight", predictor_channels)),
                    weight(norm + ".bias", predictor_channels));
  }

 private:
  ggml_context* g_;
  const AcousticWeights& weights_;
};

}  // namespace

ggml_tensor* build_duration_predictor(ggml_context* graph, const AcousticWeights& weights,
                                      ggml_tensor* hidden, ggml_tensor* keep) {
  const auto tokens = hidden ? hidden->ne[1] : 0;
  if (!graph || tokens < 1 || tokens > static_cast<int64_t>(max_tokens) ||
      !shape(hidden, GGML_TYPE_F32, channels, tokens) || (keep && !shape(keep, GGML_TYPE_F32, 1, tokens))) {
    throw std::invalid_argument("invalid TinyVoca duration predictor input");
  }
  const Graph builder(graph, weights);
  const auto mask = [&](ggml_tensor* x) { return keep ? ggml_mul(graph, x, keep) : x; };
  auto* x = builder.predictor_layer(mask(hidden), "1");
  x = builder.predictor_layer(mask(x), "2");
  return mask(builder.dense(x, "duration.out", 2));
}

std::vector<int32_t> decide_durations(std::span<const float> prediction, std::span<const int32_t> tokens,
                                      size_t valid_tokens, float speed) {
  if (tokens.empty() || tokens.size() > max_tokens || prediction.size() != 2 * tokens.size() ||
      valid_tokens == 0 || valid_tokens > tokens.size() || !std::isfinite(speed) || speed < 0.25f || speed > 4.f) {
    throw std::invalid_argument("invalid TinyVoca duration decision input");
  }
  std::vector<int32_t> durations(tokens.size());
  for (size_t i = 0; i < valid_tokens; ++i) {
    const int32_t token = tokens[i];
    const float log_frames = prediction[2 * i];
    const float presence = prediction[2 * i + 1];
    if (token < 0 || token >= 76 || !std::isfinite(log_frames) || !std::isfinite(presence)) {
      throw std::invalid_argument("invalid TinyVoca token or duration logit");
    }
    // The publisher marks <unk> (4) and all phones (17–75) as mandatory.
    if (token != 4 && token < 17 && presence <= 0.0f) continue;
    const float frames = std::expm1(std::clamp(log_frames, 0.f, std::log1p(400.f))) / speed;
    const auto whole = static_cast<int32_t>(frames);
    const float fraction = frames - static_cast<float>(whole);
    durations[i] = std::max<int32_t>(1, whole + (fraction > 0.5f || (fraction == 0.5f && (whole & 1))));
  }
  return durations;
}

FrameInputs prepare_frames(std::span<const int32_t> durations, size_t valid_tokens) {
  if (valid_tokens == 0 || valid_tokens > durations.size() || durations.size() > max_tokens) {
    throw std::invalid_argument("invalid TinyVoca duration vector");
  }
  size_t frames = 0;
  for (size_t i = 0; i < durations.size(); ++i) {
    if (durations[i] < 0 || (i >= valid_tokens && durations[i] != 0)) {
      throw std::invalid_argument("invalid TinyVoca token duration");
    }
    frames += static_cast<size_t>(durations[i]);
    if (frames > frame_limit) throw std::length_error("TinyVoca utterance exceeds max_frames; split the input");
  }
  if (frames == 0) throw std::invalid_argument("TinyVoca utterance has no frames");
  FrameInputs result;
  result.owners.reserve(frames);
  result.positions.reserve(3 * frames);
  for (size_t token = 0; token < valid_tokens; ++token) {
    const auto duration = durations[token];
    if (duration == 0) continue;
    const float log_duration = std::log1p(static_cast<float>(duration)) / 4.f;
    for (int32_t offset = 0; offset < duration; ++offset) {
      const float relative = (static_cast<float>(offset) + 0.5f) / static_cast<float>(duration);
      result.owners.push_back(static_cast<int32_t>(token));
      result.positions.insert(result.positions.end(), {relative, 1.f - relative, log_duration});
    }
  }
  return result;
}

ggml_tensor* build_frame_expansion(ggml_context* graph, const AcousticWeights& weights,
                                   ggml_tensor* hidden, ggml_tensor* owners, ggml_tensor* positions, ggml_tensor* voice) {
  const auto tokens = hidden ? hidden->ne[1] : 0;
  const auto frames = owners ? owners->ne[0] : 0;
  if (!graph || tokens < 1 || tokens > static_cast<int64_t>(max_tokens) ||
      frames < 1 || frames > static_cast<int64_t>(frame_limit) || !shape(hidden, GGML_TYPE_F32, channels, tokens) ||
      !shape(owners, GGML_TYPE_I32, frames) || !shape(positions, GGML_TYPE_F32, 3, frames) ||
      !shape(voice, GGML_TYPE_I32, 1)) {
    throw std::invalid_argument("invalid TinyVoca frame expansion input");
  }
  const Graph builder(graph, weights);
  auto* repeated = ggml_get_rows(graph, hidden, owners);
  auto* position = builder.dense(positions, "frame_position", channels);
  auto* speaker = ggml_get_rows(graph, builder.weight("frame_voices.weight", channels, 2), voice);
  return ggml_add(graph, ggml_add(graph, repeated, position), speaker);
}

}  // namespace mm_tiny_voca

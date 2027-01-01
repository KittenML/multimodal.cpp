#include "text_graph.h"

#include <ggml.h>

#include <array>
#include <cmath>
#include <cstdint>
#include <stdexcept>
#include <string>

namespace mm_supertonic3 {
namespace {

constexpr int64_t kWindow = 4;
constexpr int64_t kRelative = 2 * kWindow + 1;
constexpr std::array kDurationDilations{1, 1, 1, 1, 1, 1};
constexpr std::array kEncoderDilations{1, 1, 2, 2, 4, 4};

struct EncoderSpec {
  std::string prefix;
  int64_t width;
  int64_t head;
  int blocks;
  bool sentence_token;
  std::array<int, 6> dilations;
};

const EncoderSpec kDuration{"tts.dp.sentence_encoder.", 64, 32, 2, true, kDurationDilations};
const EncoderSpec kEncoder{"tts.ttl.text_encoder.", 256, 64, 4, false, kEncoderDilations};

class TextGraph {
 public:
  TextGraph(ggml_context* graph, const WeightMap& weights, ggml_tensor* key_indices, ggml_tensor* value_indices, const EncoderSpec& spec)
      : g_(graph), weights_(weights), key_indices_(key_indices), value_indices_(value_indices), spec_(spec) {}

  ggml_tensor* encode(ggml_tensor* ids) const {
    auto* embedding = weight(spec_.prefix + "text_embedder.char_embedder.weight", spec_.width, 8322);
    auto* x = ggml_get_rows(g_, embedding, ids);
    if (spec_.sentence_token) {
      auto* sentence = ggml_reshape_2d(g_, weight(spec_.prefix + "sentence_token", 1, spec_.width), spec_.width, 1);
      x = ggml_concat(g_, sentence, x, 1);
    }

    for (std::size_t layer = 0; layer < spec_.dilations.size(); ++layer) {
      const auto name = spec_.prefix + "convnext.convnext." + std::to_string(layer);
      auto* y = normalize(depthwise(x, name, spec_.dilations[layer]), name + ".norm.norm");
      y = ggml_gelu_erf(g_, project(y, name + ".pwconv1", (4 * spec_.width)));
      y = project(y, name + ".pwconv2", spec_.width);
      auto* gamma = ggml_reshape_1d(g_, weight(name + ".gamma", 1, spec_.width), spec_.width);
      x = ggml_add(g_, x, ggml_mul(g_, y, gamma));
    }

    auto* encoded = x;
    const auto attention_prefix = spec_.prefix + "attn_encoder.";
    for (int layer = 0; layer < spec_.blocks; ++layer) {
      const std::string suffix = std::to_string(layer);
      const auto attention = attention_prefix + "attn_layers." + suffix;
      const auto feed_forward = attention_prefix + "ffn_layers." + suffix;
      encoded = normalize(ggml_add(g_, encoded, attention_block(encoded, attention)),
                          attention_prefix + "norm_layers_1." + suffix + ".norm");
      auto* projected = ggml_relu(g_, project(encoded, feed_forward + ".conv_1", (4 * spec_.width)));
      projected = project(projected, feed_forward + ".conv_2", spec_.width);
      encoded = normalize(ggml_add(g_, encoded, projected), attention_prefix + "norm_layers_2." + suffix + ".norm");
    }

    return ggml_add(g_, x, encoded);
  }

  ggml_tensor* duration(ggml_tensor* ids, ggml_tensor* style) const {
    auto* x = encode(ids);
    auto* first = ggml_view_2d(g_, x, spec_.width, 1, x->nb[1], 0);
    auto* final_projection = ggml_reshape_2d(g_, weight(spec_.prefix + "proj_out.net.weight", 1, spec_.width, spec_.width),
                                             spec_.width, spec_.width);
    auto* features = ggml_mul_mat(g_, final_projection, first);
    auto* styled = ggml_concat(g_, features, ggml_reshape_2d(g_, style, 128, 1), 0);
    const std::string name = "tts.dp.predictor.";
    auto* hidden = dense(styled, name + "layers.0", 128);
    auto* positive = ggml_relu(g_, hidden);
    hidden = ggml_add(g_, positive, ggml_mul(g_, ggml_sub(g_, hidden, positive), weight(name + "activation.weight", 1)));
    return ggml_exp(g_, dense(hidden, name + "layers.1", 1));
  }

  ggml_tensor* text_encoder(ggml_tensor* ids, ggml_tensor* style) const {
    auto* original = encode(ids);
    auto* prompt_keys = weight("tts.ttl.style_encoder.style_token_layer.style_key", 256, 50);
    auto* first = style_attention(original, prompt_keys, style, 1);
    auto* second = style_attention(ggml_add(g_, original, first), prompt_keys, style, 2);
    return normalize(ggml_add(g_, original, second), "tts.ttl.speech_prompted_text_encoder.norm.norm");
  }

 private:
  ggml_tensor* style_attention(ggml_tensor* x, ggml_tensor* keys, ggml_tensor* style, int block) const {
    constexpr int64_t width = 256;
    constexpr int64_t head_width = 128;
    const auto prefix = "tts.ttl.speech_prompted_text_encoder.attention" + std::to_string(block);
    const int base = 3680 + 4 * (block - 1);
    const auto linear = [&](ggml_tensor* input, const std::string& name, int index) {
      auto* source = weight("onnx::MatMul_" + std::to_string(base + index), width, width);
      auto* matrix = ggml_cont(g_, ggml_transpose(g_, source));
      return ggml_add(g_, ggml_mul_mat(g_, matrix, input), weight(prefix + "." + name + ".linear.bias", width));
    };
    auto* q = linear(x, "W_query", 0);
    auto* k = ggml_tanh(g_, linear(keys, "W_key", 1));
    auto* v = linear(style, "W_value", 2);
    const auto head_view = [&](ggml_tensor* input, int head) {
      return ggml_view_2d(g_, input, head_width, input->ne[1], input->nb[1], head * head_width * input->nb[0]);
    };
    const auto attention = [&](int head) {
      auto* score = ggml_mul_mat(g_, head_view(k, head), head_view(q, head));
      auto* probability = ggml_soft_max(g_, ggml_scale(g_, score, 1.0f / 16.0f));
      auto* transposed = ggml_cont(g_, ggml_transpose(g_, head_view(v, head)));
      return ggml_mul_mat(g_, transposed, probability);
    };
    return linear(ggml_concat(g_, attention(0), attention(1), 0), "out_fc", 3);
  }

  ggml_tensor* weight(const std::string& name, int64_t width, int64_t height = 1, int64_t depth = 1) const {
    const auto found = weights_.find(name);
    if (found == weights_.end() || !found->second || found->second->type != GGML_TYPE_F32 ||
        found->second->ne[0] != width || found->second->ne[1] != height ||
        found->second->ne[2] != depth || found->second->ne[3] != 1) {
      throw std::runtime_error("invalid Supertonic 3 duration weight " + name);
    }
    return found->second;
  }

  ggml_tensor* dense(ggml_tensor* x, const std::string& name, int64_t output) const {
    auto* matrix = weight(name + ".weight", x->ne[0], output);
    return ggml_add(g_, ggml_mul_mat(g_, matrix, x), weight(name + ".bias", output));
  }

  ggml_tensor* project(ggml_tensor* x, const std::string& name, int64_t output) const {
    const auto width = x->ne[0];
    auto* matrix = ggml_reshape_2d(g_, weight(name + ".weight", 1, width, output), width, output);
    return ggml_add(g_, ggml_mul_mat(g_, matrix, x), weight(name + ".bias", output));
  }

  ggml_tensor* normalize(ggml_tensor* x, const std::string& name) const {
    return ggml_add(g_, ggml_mul(g_, ggml_norm(g_, x, 1e-6f), weight(name + ".weight", spec_.width)),
                    weight(name + ".bias", spec_.width));
  }

  ggml_tensor* depthwise(ggml_tensor* x, const std::string& name, int dilation) const {
    auto* first = ggml_view_1d(g_, x, spec_.width, 0);
    auto* last = ggml_view_1d(g_, x, spec_.width, (x->ne[1] - 1) * x->nb[1]);
    auto* extended = ggml_concat(g_, ggml_repeat_4d(g_, first, spec_.width, 2 * dilation, 1, 1), x, 1);
    extended = ggml_concat(g_, extended, ggml_repeat_4d(g_, last, spec_.width, 2 * dilation, 1, 1), 1);
    auto* kernel = weight(name + ".dwconv.weight", 5, 1, spec_.width);
    auto* by_channel = ggml_cont(g_, ggml_transpose(g_, ggml_reshape_2d(g_, kernel, 5, spec_.width)));
    auto* filtered = ggml_repeat(g_, weight(name + ".dwconv.bias", spec_.width), x);
    for (int i = 0; i < 5; ++i) {
      auto* tap = ggml_view_1d(g_, by_channel, spec_.width, i * by_channel->nb[1]);
      auto* samples = ggml_view_2d(g_, extended, spec_.width, x->ne[1], extended->nb[1], i * dilation * extended->nb[1]);
      filtered = ggml_add(g_, filtered, ggml_mul(g_, samples, tap));
    }
    return filtered;
  }

  ggml_tensor* attend_head(ggml_tensor* q, ggml_tensor* k, ggml_tensor* v, ggml_tensor* relative_k,
                           ggml_tensor* relative_v) const {
    const auto frames = q->ne[1];
    auto* scores = ggml_mul_mat(g_, k, q);
    auto* r = ggml_mul_mat(g_, relative_k, q);
    // One zero column covers all query/key offsets outside the 9 learned offsets.
    r = ggml_pad(g_, r, 1, 0, 0, 0);
    r = ggml_reshape_2d(g_, r, 1, (kRelative + 1) * frames);
    r = ggml_get_rows(g_, r, key_indices_);
    scores = ggml_add(g_, scores, ggml_reshape_2d(g_, r, frames, frames));
    auto* probabilities = ggml_soft_max(g_, scores);
    auto* values = ggml_mul_mat(g_, ggml_cont(g_, ggml_transpose(g_, v)), probabilities);

    auto* flat = ggml_reshape_1d(g_, probabilities, frames * frames);
    flat = ggml_pad(g_, flat, 1, 0, 0, 0);
    auto* aligned = ggml_get_rows(g_, ggml_reshape_2d(g_, flat, 1, frames * frames + 1), value_indices_);
    aligned = ggml_reshape_2d(g_, aligned, kRelative, frames);
    auto* offsets = ggml_cont(g_, ggml_transpose(g_, relative_v));
    return ggml_add(g_, values, ggml_mul_mat(g_, offsets, aligned));
  }

  ggml_tensor* attention_block(ggml_tensor* x, const std::string& name) const {
    auto* queries = ggml_scale(g_, project(x, name + ".conv_q", spec_.width), 1.0f / std::sqrt(static_cast<float>(spec_.head)));
    auto* keys = project(x, name + ".conv_k", spec_.width);
    auto* values = project(x, name + ".conv_v", spec_.width);
    auto* relative_k = ggml_reshape_2d(g_, weight(name + ".emb_rel_k", spec_.head, kRelative), spec_.head, kRelative);
    auto* relative_v = ggml_reshape_2d(g_, weight(name + ".emb_rel_v", spec_.head, kRelative), spec_.head, kRelative);
    const auto split_head = [&](ggml_tensor* matrix, int head) {
      return ggml_view_2d(g_, matrix, spec_.head, x->ne[1], matrix->nb[1], head * spec_.head * matrix->nb[0]);
    };
    auto* attended = attend_head(split_head(queries, 0), split_head(keys, 0), split_head(values, 0), relative_k, relative_v);
    for (int head = 1; head < spec_.width / spec_.head; ++head) {
      auto* current = attend_head(split_head(queries, head), split_head(keys, head), split_head(values, head),
                                  relative_k, relative_v);
      attended = ggml_concat(g_, attended, current, 0);
    }
    return project(attended, name + ".conv_o", spec_.width);
  }

  ggml_context* g_;
  const WeightMap& weights_;
  ggml_tensor* key_indices_;
  ggml_tensor* value_indices_;
  const EncoderSpec& spec_;
};

}  // namespace

TextPositions text_positions(int64_t tokens, bool sentence_token) {
  if (tokens < 1 || tokens >= 46340) throw std::invalid_argument("invalid Supertonic duration text length");
  const auto frames = tokens + sentence_token;
  TextPositions result;
  result.key_indices.reserve(frames * frames);
  result.value_indices.reserve(frames * kRelative);
  for (int64_t q = 0; q < frames; ++q) {
    for (int64_t k = 0; k < frames; ++k) {
      const auto offset = k - q + kWindow;
      const auto index = offset >= 0 && offset < kRelative ? offset : kRelative;
      result.key_indices.push_back(static_cast<int32_t>(q * (kRelative + 1) + index));
    }
    for (int64_t offset = 0; offset < kRelative; ++offset) {
      const auto k = q + offset - kWindow;
      result.value_indices.push_back(static_cast<int32_t>(k >= 0 && k < frames ? q * frames + k : frames * frames));
    }
  }
  return result;
}

ggml_tensor* build_duration(ggml_context* graph, const WeightMap& weights, ggml_tensor* ids,
                            ggml_tensor* style, ggml_tensor* key_indices, ggml_tensor* value_indices) {
  if (!ids || ids->type != GGML_TYPE_I32 || ids->ne[0] < 1 || ids->ne[0] >= 46340 || ggml_n_dims(ids) != 1 ||
      !style || style->type != GGML_TYPE_F32 || ggml_nelements(style) != 128 || !ggml_is_contiguous(style)) {
    throw std::invalid_argument("invalid Supertonic duration inputs");
  }
  const auto frames = ids->ne[0] + 1;
  if (!key_indices || key_indices->type != GGML_TYPE_I32 || key_indices->ne[0] != frames * frames ||
      ggml_n_dims(key_indices) != 1 || !value_indices || value_indices->type != GGML_TYPE_I32 ||
      value_indices->ne[0] != frames * kRelative || ggml_n_dims(value_indices) != 1) {
    throw std::invalid_argument("invalid Supertonic duration attention indices");
  }
  return TextGraph(graph, weights, key_indices, value_indices, kDuration).duration(ids, style);
}

ggml_tensor* build_text_encoder(ggml_context* graph, const WeightMap& weights, ggml_tensor* ids,
                                ggml_tensor* style, ggml_tensor* key_indices, ggml_tensor* value_indices) {
  if (!ids || ids->type != GGML_TYPE_I32 || ids->ne[0] < 1 || ids->ne[0] >= 46340 || ggml_n_dims(ids) != 1 ||
      !style || style->type != GGML_TYPE_F32 || style->ne[0] != 256 || style->ne[1] != 50 ||
      style->ne[2] != 1 || style->ne[3] != 1) {
    throw std::invalid_argument("invalid Supertonic text encoder inputs");
  }
  const auto frames = ids->ne[0];
  if (!key_indices || key_indices->type != GGML_TYPE_I32 || key_indices->ne[0] != frames * frames ||
      ggml_n_dims(key_indices) != 1 || !value_indices || value_indices->type != GGML_TYPE_I32 ||
      value_indices->ne[0] != frames * kRelative || ggml_n_dims(value_indices) != 1) {
    throw std::invalid_argument("invalid Supertonic text encoder attention indices");
  }
  return TextGraph(graph, weights, key_indices, value_indices, kEncoder).text_encoder(ids, style);
}

}  // namespace mm_supertonic3

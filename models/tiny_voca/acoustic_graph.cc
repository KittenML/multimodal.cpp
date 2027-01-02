#include "acoustic_graph.h"

#include <ggml.h>

#include <cmath>
#include <cstdint>
#include <stdexcept>

namespace mm_tiny_voca {
namespace {

constexpr int channels = acoustic_channels;
constexpr int heads = 4;
constexpr int head_width = channels / heads;
constexpr int feedforward = 640;
constexpr int kernel = 7;

bool shape(const ggml_tensor* tensor, ggml_type type, int64_t n0, int64_t n1 = 1, int64_t n2 = 1) {
  return tensor && tensor->type == type && tensor->ne[0] == n0 && tensor->ne[1] == n1 &&
         tensor->ne[2] == n2 && tensor->ne[3] == 1 && ggml_is_contiguous(tensor);
}

class Builder {
 public:
  Builder(ggml_context* graph, const AcousticWeights& weights, ggml_tensor* positions, ggml_tensor* keep,
          ggml_tensor* key_bias)
      : g_(graph), weights_(weights), positions_(positions), keep_(keep), key_bias_(key_bias) {}

  ggml_tensor* norm(ggml_tensor* x, const std::string& name) const {
    auto* y = ggml_norm(g_, x, 1e-5f);
    y = ggml_mul(g_, y, weight(name + ".weight", channels));
    return ggml_add(g_, y, weight(name + ".bias", channels));
  }

  ggml_tensor* mask(ggml_tensor* x) const {
    return keep_ ? ggml_mul(g_, x, keep_) : x;
  }

  ggml_tensor* block(ggml_tensor* x, const std::string& name) const {
    auto* y = attention(norm(x, name + ".norm1"), name + ".attention");
    x = mask(ggml_add(g_, x, y));
    y = depthwise(mask(norm(x, name + ".norm2")), name + ".depthwise");
    y = linear(ggml_gelu_erf(g_, linear(y, name + ".expand", feedforward)), name + ".project", channels);
    return mask(ggml_add(g_, x, y));
  }

 private:
  ggml_tensor* weight(const std::string& name, int64_t n0, int64_t n1 = 1, int64_t n2 = 1) const {
    const auto it = weights_.find("model." + name);
    if (it == weights_.end() || !shape(it->second, GGML_TYPE_F32, n0, n1, n2)) {
      throw std::invalid_argument("invalid TinyVoca F32 weight " + name);
    }
    return it->second;
  }

  ggml_tensor* matmul(ggml_tensor* a, ggml_tensor* b) const {
    auto* y = ggml_mul_mat(g_, a, b);
    ggml_prec_set_acc(y, GGML_PREC_F32);
    return y;
  }

  ggml_tensor* linear(ggml_tensor* x, const std::string& name, int64_t output) const {
    return ggml_add(g_, matmul(weight(name + ".weight", x->ne[0], output), x), weight(name + ".bias", output));
  }

  ggml_tensor* attention(ggml_tensor* x, const std::string& name) const {
    const auto time = x->ne[1];
    auto* qkv = linear(x, name + ".qkv", 3 * channels);
    const auto split = [&](int index) {
      return ggml_view_3d(g_, qkv, head_width, heads, time, head_width * qkv->nb[0], qkv->nb[1],
                          index * channels * qkv->nb[0]);
    };
    const auto rotate = [&](ggml_tensor* part) {
      // NORMAL rotates adjacent components independently inside each full 48-wide head.
      auto* rotated = ggml_rope_ext(g_, part, positions_, nullptr, head_width, GGML_ROPE_TYPE_NORMAL,
                                    0, 10000.0f, 1.0f, 0.0f, 1.0f, 0.0f, 0.0f);
      return ggml_cont(g_, ggml_permute(g_, rotated, 0, 2, 1, 3));
    };
    auto* q = rotate(split(0));
    auto* k = rotate(split(1));
    auto* v = ggml_cont(g_, ggml_permute(g_, split(2), 1, 2, 0, 3));  // [time, head width, head]
    auto* scores = ggml_scale(g_, matmul(k, q), 1.0f / std::sqrt(static_cast<float>(head_width)));
    if (key_bias_) scores = ggml_add(g_, scores, key_bias_);
    auto* attended = matmul(v, ggml_soft_max(g_, scores));
    auto* merged = ggml_cont(g_, ggml_permute(g_, attended, 0, 2, 1, 3));
    return linear(ggml_reshape_2d(g_, merged, channels, time), name + ".out", channels);
  }

  ggml_tensor* depthwise(ggml_tensor* x, const std::string& name) const {
    const auto time = x->ne[1];
    auto* w = weight(name + ".weight", kernel, 1, channels);
    // The direct depthwise op keeps F32 throughout. Its input and output interleave channels.
    auto* taps = ggml_cont(g_, ggml_transpose(g_, ggml_reshape_2d(g_, w, kernel, channels)));
    auto* bias = weight(name + ".bias", channels);
    if (time == 1) {
      // Only the center tap sees a sample. A singleton time axis has an ambiguous channel layout.
      auto* center = ggml_view_1d(g_, taps, channels, (kernel / 2) * taps->nb[1]);
      return ggml_add(g_, ggml_mul(g_, x, center), bias);
    }
    // The direct op expects [kernel, 1, 1, channels]. Its singleton input-channel
    // axis must have an element-sized stride even though only index zero exists.
    auto* interleaved = ggml_view_4d(g_, taps, channels, kernel, 1, 1,
                                     taps->nb[1], taps->nb[2], taps->nb[0], 0);
    auto* filters = ggml_permute(g_, interleaved, 3, 0, 1, 2);
    auto* input = ggml_permute(g_, ggml_reshape_4d(g_, x, channels, time, 1, 1), 2, 0, 1, 3);
    auto* result = ggml_conv_2d_dw_direct(g_, filters, input, 1, 1, kernel / 2, 0, 1, 1);
    result = ggml_reshape_2d(g_, ggml_permute(g_, result, 1, 2, 0, 3), channels, time);
    return ggml_add(g_, result, bias);
  }

  ggml_context* g_;
  const AcousticWeights& weights_;
  ggml_tensor* positions_;
  ggml_tensor* keep_;
  ggml_tensor* key_bias_;
};

}  // namespace

StackGraph build_acoustic_stack(ggml_context* graph, const AcousticWeights& weights, AcousticStack stack,
                                ggml_tensor* hidden, ggml_tensor* positions, ggml_tensor* keep, ggml_tensor* key_bias) {
  const auto time = hidden ? hidden->ne[1] : 0;
  if (!graph || time < 1 || time > (stack == AcousticStack::encoder ? 512 : 3000) ||
      !shape(hidden, GGML_TYPE_F32, channels, time) || !shape(positions, GGML_TYPE_I32, time) ||
      ((keep || key_bias) && (!shape(keep, GGML_TYPE_F32, 1, time) || !shape(key_bias, GGML_TYPE_F32, time)))) {
    throw std::invalid_argument("invalid TinyVoca stack inputs");
  }

  std::string prefix;
  int layers = 0;
  switch (stack) {
    case AcousticStack::encoder: prefix = "encoder"; layers = 4; break;
    case AcousticStack::prosody: prefix = "prosody_stack"; layers = 2; break;
    case AcousticStack::acoustic: prefix = "acoustic_stack"; layers = 5; break;
    default: throw std::invalid_argument("invalid TinyVoca stack");
  }

  const Builder builder(graph, weights, positions, keep, key_bias);
  StackGraph result;
  for (int layer = 0; layer < layers; ++layer) {
    hidden = builder.block(hidden, prefix + ".blocks." + std::to_string(layer));
    result.blocks[layer] = hidden;
  }
  result.output = builder.mask(builder.norm(hidden, prefix + ".norm"));
  return result;
}

}  // namespace mm_tiny_voca

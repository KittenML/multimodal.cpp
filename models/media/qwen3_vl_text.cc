#include "qwen3_vl_text.h"

#include "cpu_gemm.h"
#include "qwen_image_21.h"

#include <ggml.h>

#include <cmath>
#include <stdexcept>

namespace vc::media {
namespace {

constexpr float kEpsilon = 1e-6f;

class TextLayer {
 public:
  TextLayer(ggml_context* context, const Qwen3VLTextWeights& weights, bool float32_activations, bool widen_bf16_weights,
            bool publisher_cpu = false)
      : context_(context), weights_(weights), head_width_(weights.query_norm->ne[0]),
        query_heads_(weights.query->ne[1] / head_width_), kv_heads_(weights.key->ne[1] / head_width_),
        bf16_(!float32_activations && (!widen_bf16_weights || publisher_cpu) && weights.query->type == GGML_TYPE_BF16),
        widen_(widen_bf16_weights), publisher_cpu_(publisher_cpu) {}

  ggml_tensor* attention(ggml_tensor* hidden, ggml_tensor* cosine, ggml_tensor* sine, ggml_tensor* mask) const {
    auto* input = norm(hidden, weights_.input_norm);
    auto* query = query_or_key(input, weights_.query, weights_.query_norm, query_heads_, cosine, sine);
    auto* key = query_or_key(input, weights_.key, weights_.key_norm, kv_heads_, cosine, sine);
    auto* value_heads = heads(input, weights_.value, kv_heads_);
    auto* value = ggml_cont(context_, ggml_permute(context_, value_heads, 1, 2, 0, 3));
    auto* score = ggml_mul_mat(context_, key, query);
    auto* probability = ggml_soft_max_ext(context_, score, mask, 1.0f / std::sqrt(float(head_width_)), 0.0f);
    auto* attention = publisher_cpu_ ? rounded_attention(value, probability) : rounded(ggml_mul_mat(context_, value, probability));
    attention = ggml_cont(context_, ggml_permute(context_, attention, 0, 2, 1, 3));
    attention = ggml_reshape_2d(context_, attention, head_width_ * query_heads_, hidden->ne[1]);
    auto* attention_output = project(weights_.projection, attention);
    return rounded(ggml_add(context_, hidden, attention_output));
  }

  ggml_tensor* mlp(ggml_tensor* residual) const {
    auto* normalized = norm(residual, weights_.output_norm);
    auto* gate = rounded(ggml_silu(context_, project(weights_.gate, normalized)));
    auto* up = project(weights_.up, normalized);
    auto* gated = rounded(ggml_mul(context_, gate, up));
    return rounded(ggml_add(context_, residual, project(weights_.down, gated)));
  }

 private:
  ggml_tensor* as_float(ggml_tensor* input) const {
    return input->type == GGML_TYPE_F32 ? input : ggml_cast(context_, input, GGML_TYPE_F32);
  }

  ggml_tensor* rounded(ggml_tensor* input) const {
    return bf16_ ? as_float(ggml_cast(context_, input, GGML_TYPE_BF16)) : input;
  }

  // PyTorch's CPU attention multiplies the values by the exponentials exp(score - highest score), rounded to BF16, and
  // divides by their unrounded sum afterwards. The highest probability of a row is one over that sum.
  ggml_tensor* rounded_attention(ggml_tensor* value, ggml_tensor* probability) const {
    const int keys = int(probability->ne[0]);
    auto* highest = ggml_pool_1d(context_, probability, GGML_OP_POOL_MAX, keys, keys, 0);
    auto* exponentials = rounded(ggml_div(context_, probability, highest));
    return rounded(ggml_mul(context_, ggml_mul_mat(context_, value, exponentials), highest));
  }

  ggml_tensor* norm(ggml_tensor* input, ggml_tensor* scale) const {
    auto* normalized = rounded(ggml_rms_norm(context_, input, kEpsilon));
    return rounded(ggml_mul(context_, normalized, as_float(scale)));
  }

  ggml_tensor* project(ggml_tensor* weight, ggml_tensor* input) const {
    if (publisher_cpu_ && cpu_gemm_reads(weight)) {  // the input is rounded already, so BF16 products lose nothing
      const auto kernel = cpu_gemm_kernel();
      return rounded(cpu_gemm(context_, kernel, weight, cpu_gemm_pack_input(context_, kernel, input, true)));
    }
    return rounded(widen_ ? qwen_image_21_linear(context_, weight, input) : ggml_mul_mat(context_, weight, input));
  }

  ggml_tensor* heads(ggml_tensor* input, ggml_tensor* weight, int64_t count) const {
    auto* output = project(weight, input);
    return ggml_reshape_3d(context_, output, head_width_, count, input->ne[1]);
  }

  ggml_tensor* query_or_key(ggml_tensor* input, ggml_tensor* weight, ggml_tensor* scale, int64_t count,
                            ggml_tensor* cosine, ggml_tensor* sine) const {
    auto* normalized = norm(heads(input, weight, count), scale);
    const auto half = [&](size_t offset) {
      return ggml_view_3d(context_, normalized, head_width_ / 2, count, input->ne[1], normalized->nb[1],
                          normalized->nb[2], offset * normalized->nb[0]);
    };
    auto* low = half(0);
    auto* high = half(head_width_ / 2);
    auto* left = rounded(ggml_add(context_, rounded(ggml_mul(context_, low, cosine)),
                                  rounded(ggml_mul(context_, ggml_neg(context_, high), sine))));
    auto* right = rounded(ggml_add(context_, rounded(ggml_mul(context_, high, cosine)),
                                   rounded(ggml_mul(context_, low, sine))));
    auto* rotated = ggml_concat(context_, left, right, 0);
    return ggml_cont(context_, ggml_permute(context_, rotated, 0, 2, 1, 3));
  }

  ggml_context* context_;
  const Qwen3VLTextWeights& weights_;
  int64_t head_width_;
  int64_t query_heads_;
  int64_t kv_heads_;
  bool bf16_;
  bool widen_;
  bool publisher_cpu_;
};

}  // namespace

ggml_tensor* qwen3_vl_text_layer(ggml_context* context, ggml_tensor* hidden,
                                 ggml_tensor* cosine, ggml_tensor* sine,
                                 ggml_tensor* causal_mask, const Qwen3VLTextWeights& weights,
                                 bool float32_activations, bool widen_bf16_weights, bool publisher_cpu) {
  const TextLayer layer(context, weights, float32_activations, widen_bf16_weights, publisher_cpu);
  return layer.mlp(layer.attention(hidden, cosine, sine, causal_mask));
}

ggml_tensor* qwen3_vl_text_attention(ggml_context* context, ggml_tensor* hidden, ggml_tensor* cosine, ggml_tensor* sine,
                                     ggml_tensor* causal_mask, const Qwen3VLTextWeights& weights, bool float32_activations) {
  return TextLayer(context, weights, float32_activations, false).attention(hidden, cosine, sine, causal_mask);
}

ggml_tensor* qwen3_vl_text_mlp(ggml_context* context, ggml_tensor* residual, const Qwen3VLTextWeights& weights,
                               bool float32_activations) {
  return TextLayer(context, weights, float32_activations, false).mlp(residual);
}

ggml_tensor* qwen3_vl_text_prefill(ggml_context* context, ggml_tensor* embeddings,
                                   ggml_tensor* cosine, ggml_tensor* sine, ggml_tensor* causal_mask,
                                   std::span<const Qwen3VLTextWeights> layers,
                                   std::span<ggml_tensor* const> deepstack) {
  if (layers.empty() || deepstack.size() > layers.size())
    throw std::invalid_argument("invalid Qwen3-VL layer or DeepStack count");
  auto* hidden = embeddings;
  for (size_t index = 0; index < layers.size(); ++index) {
    const auto& layer = layers[index];
    hidden = qwen3_vl_text_layer(context, hidden, cosine, sine, causal_mask, layer);
    if (index < deepstack.size()) {
      if (!ggml_are_same_shape(hidden, deepstack[index]))
        throw std::invalid_argument("Qwen3-VL DeepStack tensor has the wrong shape");
      hidden = ggml_add(context, hidden, deepstack[index]);
      if (layer.query->type == GGML_TYPE_BF16)
        hidden = ggml_cast(context, ggml_cast(context, hidden, GGML_TYPE_BF16), GGML_TYPE_F32);
    }
  }
  return hidden;
}

}  // namespace vc::media

#include "minimax_h3_conditioner.h"

#include <ggml.h>

#include <cmath>

namespace vc::media {
namespace {

constexpr int64_t kQueryHeads = 64;
constexpr int64_t kKeyValueHeads = 8;
constexpr int64_t kHeadSize = 128;
constexpr float kEpsilon = 1e-6f;

class ConditionerLayer {
 public:
  ConditionerLayer(ggml_context* context, const MiniMaxH3ConditionerWeights& weights)
      : context_(context), weights_(weights), bf16_(weights.query->type == GGML_TYPE_BF16) {}

  ggml_tensor* run(ggml_tensor* hidden, ggml_tensor* cosine, ggml_tensor* sine, ggml_tensor* mask) const {
    auto* input = norm(hidden, weights_.input_norm);
    auto* query = query_or_key(input, weights_.query, weights_.query_norm, kQueryHeads, cosine, sine);
    auto* key = query_or_key(input, weights_.key, weights_.key_norm, kKeyValueHeads, cosine, sine);
    auto* value_heads = heads(input, weights_.value, kKeyValueHeads);
    auto* value = ggml_cont(context_, ggml_permute(context_, value_heads, 1, 2, 0, 3));
    auto* score = ggml_mul_mat(context_, key, query);
    auto* probability = ggml_soft_max_ext(context_, score, mask, 1.0f / std::sqrt(float(kHeadSize)), 0.0f);
    auto* attention = rounded(ggml_mul_mat(context_, value, probability));
    attention = ggml_cont(context_, ggml_permute(context_, attention, 0, 2, 1, 3));
    attention = ggml_reshape_2d(context_, attention, kHeadSize * kQueryHeads, hidden->ne[1]);
    auto* attention_output = project(weights_.projection, attention);
    auto* residual = rounded(ggml_add(context_, hidden, attention_output));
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

  ggml_tensor* norm(ggml_tensor* input, ggml_tensor* scale) const {
    auto* normalized = rounded(ggml_rms_norm(context_, input, kEpsilon));
    return rounded(ggml_mul(context_, normalized, as_float(scale)));
  }

  ggml_tensor* project(ggml_tensor* weight, ggml_tensor* input) const {
    return rounded(ggml_mul_mat(context_, weight, input));
  }

  ggml_tensor* heads(ggml_tensor* input, ggml_tensor* weight, int64_t count) const {
    auto* output = project(weight, input);
    return ggml_reshape_3d(context_, output, kHeadSize, count, input->ne[1]);
  }

  ggml_tensor* query_or_key(ggml_tensor* input, ggml_tensor* weight, ggml_tensor* scale, int64_t count,
                            ggml_tensor* cosine, ggml_tensor* sine) const {
    auto* normalized = norm(heads(input, weight, count), scale);
    const auto half = [&](size_t offset) {
      return ggml_view_3d(context_, normalized, kHeadSize / 2, count, input->ne[1], normalized->nb[1],
                          normalized->nb[2], offset * normalized->nb[0]);
    };
    auto* low = half(0);
    auto* high = half(kHeadSize / 2);
    auto* left = rounded(ggml_add(context_, rounded(ggml_mul(context_, low, cosine)),
                                  rounded(ggml_mul(context_, ggml_neg(context_, high), sine))));
    auto* right = rounded(ggml_add(context_, rounded(ggml_mul(context_, high, cosine)),
                                   rounded(ggml_mul(context_, low, sine))));
    auto* rotated = ggml_concat(context_, left, right, 0);
    return ggml_cont(context_, ggml_permute(context_, rotated, 0, 2, 1, 3));
  }

  ggml_context* context_;
  const MiniMaxH3ConditionerWeights& weights_;
  bool bf16_;
};

}  // namespace

ggml_tensor* minimax_h3_conditioner_layer(ggml_context* context, ggml_tensor* hidden,
                                         ggml_tensor* cosine, ggml_tensor* sine,
                                         ggml_tensor* causal_mask,
                                         const MiniMaxH3ConditionerWeights& weights) {
  return ConditionerLayer(context, weights).run(hidden, cosine, sine, causal_mask);
}

}  // namespace vc::media

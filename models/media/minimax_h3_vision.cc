#include "minimax_h3_vision.h"

#include <ggml.h>

#include <cmath>

namespace vc::media {
namespace {

constexpr int64_t kHeads = 16;
constexpr int64_t kHeadWidth = 72;
constexpr int64_t kHidden = kHeads * kHeadWidth;
constexpr int64_t kMerged = kHidden * 4;
constexpr int64_t kPatch = 3 * 2 * 16 * 16;
constexpr float kNormEpsilon = 1e-6f;

class Vision {
 public:
  Vision(ggml_context* ctx, const std::function<ggml_tensor*(const std::string&)>& weight, bool bf16, bool fp32_gelu)
      : ctx_(ctx), weight_(weight), bf16_(bf16), fp32_gelu_(fp32_gelu) {}

  MiniMaxH3VisionFeatures run(ggml_tensor* patches, ggml_tensor* position, ggml_tensor* cosine, ggml_tensor* sine) const {
    auto* kernel = ggml_reshape_2d(ctx_, weight_("model.visual.patch_embed.proj.weight"), kPatch, kHidden);
    auto* bias = weight_("model.visual.patch_embed.proj.bias");
    auto* hidden = round(ggml_add(ctx_, ggml_mul_mat(ctx_, kernel, round(patches)), as_float(bias)));
    hidden = round(ggml_add(ctx_, hidden, round(position)));
    MiniMaxH3VisionFeatures result{};
    for (size_t layer = 0; layer < 27; ++layer) {
      const std::string prefix = "model.visual.blocks." + std::to_string(layer) + ".";
      hidden = block(hidden, cosine, sine, prefix);
      if (layer == 8 || layer == 16 || layer == 24) {
        size_t slot = layer / 8 - 1;
        result.deepstack[slot] = merger(hidden, "model.visual.deepstack_merger_list." + std::to_string(slot) + ".", true);
      }
    }
    result.embedded = merger(hidden, "model.visual.merger.", false);
    return result;
  }

 private:
  ggml_tensor* as_float(ggml_tensor* tensor) const {
    return tensor->type == GGML_TYPE_F32 ? tensor : ggml_cast(ctx_, tensor, GGML_TYPE_F32);
  }

  ggml_tensor* round(ggml_tensor* tensor) const {
    return bf16_ ? as_float(ggml_cast(ctx_, tensor, GGML_TYPE_BF16)) : tensor;
  }

  ggml_tensor* linear(ggml_tensor* input, const std::string& prefix) const {
    auto* output = ggml_mul_mat(ctx_, weight_(prefix + ".weight"), input);
    return round(ggml_add(ctx_, output, as_float(weight_(prefix + ".bias"))));
  }

  ggml_tensor* gelu(ggml_tensor* input) const {
    if (!fp32_gelu_) return ggml_gelu(ctx_, input);
    // GGML's CPU GELU uses a half-precision lookup even for FP32 tensors.
    auto* squared = ggml_sqr(ctx_, input);
    auto* cubic = ggml_mul(ctx_, input, ggml_scale_bias(ctx_, squared, 0.044715f, 1.0f));
    auto* activated = ggml_tanh(ctx_, ggml_scale(ctx_, cubic, 0.7978845608f));
    return ggml_mul(ctx_, input, ggml_scale_bias(ctx_, activated, 0.5f, 0.5f));
  }

  ggml_tensor* norm(ggml_tensor* input, const std::string& prefix) const {
    auto* output = ggml_norm(ctx_, input, kNormEpsilon);
    output = ggml_mul(ctx_, output, as_float(weight_(prefix + ".weight")));
    return round(ggml_add(ctx_, output, as_float(weight_(prefix + ".bias"))));
  }

  ggml_tensor* rotate(ggml_tensor* heads, ggml_tensor* cosine, ggml_tensor* sine) const {
    const auto half = [&](size_t start) {
      return ggml_view_3d(ctx_, heads, kHeadWidth / 2, heads->ne[1], heads->ne[2], heads->nb[1], heads->nb[2],
                          start * heads->nb[0]);
    };
    auto* a = half(0);
    auto* b = half(kHeadWidth / 2);
    auto* left = ggml_sub(ctx_, ggml_mul(ctx_, a, cosine), ggml_mul(ctx_, b, sine));
    auto* right = ggml_add(ctx_, ggml_mul(ctx_, b, cosine), ggml_mul(ctx_, a, sine));
    return round(ggml_concat(ctx_, left, right, 0));
  }

  ggml_tensor* block(ggml_tensor* hidden, ggml_tensor* cosine, ggml_tensor* sine, const std::string& p) const {
    const auto rows = hidden->ne[1];
    auto* qkv = linear(norm(hidden, p + "norm1"), p + "attn.qkv");
    const auto heads = [&](size_t part) {
      return ggml_view_3d(ctx_, qkv, kHeadWidth, kHeads, rows, kHeadWidth * qkv->nb[0], qkv->nb[1],
                          part * kHidden * qkv->nb[0]);
    };
    const auto query_or_key = [&](size_t part) {
      return ggml_cont(ctx_, ggml_permute(ctx_, rotate(heads(part), cosine, sine), 0, 2, 1, 3));
    };
    auto* query = query_or_key(0);
    auto* key = query_or_key(1);
    auto* value = ggml_cont(ctx_, ggml_permute(ctx_, heads(2), 1, 2, 0, 3));
    auto* scores = ggml_mul_mat(ctx_, key, query);
    auto* probability = ggml_soft_max_ext(ctx_, scores, nullptr, 1.0f / std::sqrt(float(kHeadWidth)), 0.0f);
    auto* attended = round(ggml_mul_mat(ctx_, value, probability));
    attended = ggml_cont(ctx_, ggml_permute(ctx_, attended, 0, 2, 1, 3));
    attended = ggml_reshape_2d(ctx_, attended, kHidden, rows);
    auto* residual = round(ggml_add(ctx_, hidden, linear(attended, p + "attn.proj")));
    auto* expanded = linear(norm(residual, p + "norm2"), p + "mlp.linear_fc1");
    auto* activated = round(gelu(expanded));
    return round(ggml_add(ctx_, residual, linear(activated, p + "mlp.linear_fc2")));
  }

  ggml_tensor* merger(ggml_tensor* hidden, const std::string& p, bool postshuffle) const {
    const auto merge = [&](ggml_tensor* values) { return ggml_reshape_2d(ctx_, values, kMerged, hidden->ne[1] / 4); };
    auto* merged = postshuffle ? norm(merge(hidden), p + "norm") : merge(norm(hidden, p + "norm"));
    auto* expanded = linear(merged, p + "linear_fc1");
    return linear(round(ggml_gelu_erf(ctx_, expanded)), p + "linear_fc2");
  }

  ggml_context* ctx_;
  const std::function<ggml_tensor*(const std::string&)>& weight_;
  bool bf16_;
  bool fp32_gelu_;
};

}  // namespace

MiniMaxH3VisionFeatures minimax_h3_vision(ggml_context* context, ggml_tensor* patches,
                                        ggml_tensor* positional, ggml_tensor* cosine, ggml_tensor* sine,
                                        const std::function<ggml_tensor*(const std::string&)>& tensor,
                                        bool bf16, bool fp32_gelu) {
  return Vision(context, tensor, bf16, fp32_gelu).run(patches, positional, cosine, sine);
}

}  // namespace vc::media

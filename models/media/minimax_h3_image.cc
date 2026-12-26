#include "minimax_h3_image.h"

#include <ggml-backend.h>
#include <ggml.h>

#include <algorithm>
#include <cmath>
#include <memory>
#include <stdexcept>

namespace vc::media {
namespace {

constexpr int kHeads = 56;
constexpr int kHeadWidth = 128;
constexpr int kRotaryWidth = 96;
constexpr int kGatedInner = 14336;
constexpr int kModalities = 3;
constexpr float kNormEpsilon = 1e-5f;
constexpr size_t kPatchWidth = 2;
constexpr size_t kPatchSize = 24 * kPatchWidth * kPatchWidth;
constexpr std::array<double, 7> kSigmas{1.0, 0.9675236940383911, 0.8875485062599182, 0.75,
                                       0.5327739119529724, 0.23200887441635132, 0.0};

ggml_tensor* as_float(ggml_context* ctx, ggml_tensor* tensor) {
  return tensor->type == GGML_TYPE_F32 ? tensor : ggml_cast(ctx, tensor, GGML_TYPE_F32);
}

ggml_tensor* as_activation(ggml_context* ctx, ggml_tensor* tensor, bool bf16) {
  // GGML arithmetic produces float32 activations. Represent the publisher's BF16 step boundaries explicitly.
  return bf16 ? as_float(ctx, ggml_cast(ctx, tensor, GGML_TYPE_BF16)) : tensor;
}

ggml_tensor* normalized(ggml_context* ctx, ggml_tensor* input, ggml_tensor* weight, bool bf16) {
  auto* rms = as_activation(ctx, ggml_rms_norm(ctx, input, kNormEpsilon), bf16);
  return as_activation(ctx, ggml_mul(ctx, rms, as_float(ctx, weight)), bf16);
}

ggml_tensor* project(ggml_context* ctx, ggml_tensor* weight, ggml_tensor* input) {
#ifdef MM_MINIMAX_H3_Q4K_FP16_SUMS
  // For Q4_K weights the GPU kernel (CUDA, and the same source on ROCm) keeps the sum of every 32 inputs in FP16. The gated
  // activations of some text rows pass its range, so they are divided by a power of two on the way in and the result is
  // multiplied by it.
  if (weight->type == GGML_TYPE_Q4_K) {
    constexpr float kRoom = 64;
    return ggml_scale(ctx, ggml_mul_mat(ctx, weight, ggml_scale(ctx, input, 1 / kRoom)), kRoom);
  }
#endif
  auto* output = ggml_mul_mat(ctx, weight, input);
#ifdef MM_MINIMAX_H3_CUDA_FP16_ACCUMULATION
  // FP16 denoising projections can overflow in CUDA's default FP16 compute path.
  if (weight->type == GGML_TYPE_F16 && !ggml_prec_set_acc(output, GGML_PREC_F32))
    throw std::runtime_error("could not set FP32 accumulation for a MiniMax-H3 FP16 projection");
#endif
  return output;
}

ggml_tensor* affine(ggml_context* ctx, ggml_tensor* input, const MiniMaxH3ImageLinearWeights& weights) {
  const bool bf16 = weights.weight->type == GGML_TYPE_BF16;
  auto* projected = project(ctx, weights.weight, as_activation(ctx, input, bf16));
  return as_activation(ctx, ggml_add(ctx, projected, as_float(ctx, weights.bias)), bf16);
}

// Attention as one operation: the score of every pair of tokens stays in the kernel instead of going through memory twice
// as a [tokens, tokens, heads] tensor. Inputs are [head width, heads, tokens]. Keys and values are read as FP16, which holds
// BF16 values of its range exactly; scores are FP32.
ggml_tensor* fused_attention(ggml_context* ctx, ggml_tensor* query, ggml_tensor* key, ggml_tensor* value) {
  const auto by_head = [&](ggml_tensor* tensor, ggml_type type) {
    return ggml_permute(ctx, tensor->type == type ? tensor : ggml_cast(ctx, tensor, type), 0, 2, 1, 3);
  };
  auto* attended = ggml_flash_attn_ext(ctx, by_head(query, GGML_TYPE_F32), by_head(key, GGML_TYPE_F16),
                                       by_head(value, GGML_TYPE_F16), nullptr, 1.0f / std::sqrt(float(kHeadWidth)), 0.0f, 0.0f);
  ggml_prec_set_acc(attended, GGML_PREC_F32);
  return attended;
}

// The kernel adds up the values in FP16, each times a weight of at most 1/8. Values divided by this power of two (exact)
// cannot leave that range, however many tokens a head attends to evenly.
float value_divisor(int64_t tokens) { return std::exp2(std::ceil(std::log2(std::max(1.0f, float(tokens) / 8)))); }

class Block {
 public:
  Block(ggml_context* context, const MiniMaxH3ImageBlockWeights& weights, bool resident, bool fused)
      : ctx_(context), weights_(weights), bf16_(weights.query->type == GGML_TYPE_BF16), resident_(resident && bf16_),
        fused_(fused) {}

  ggml_tensor* run(ggml_tensor* hidden, ggml_tensor* modulation, ggml_tensor* modulation_rows,
                   ggml_tensor* cosine, ggml_tensor* sine) const {
    const auto channels = hidden->ne[0];
    const auto select = [&](int part) {
      auto* rows = ggml_view_2d(ctx_, modulation, channels, modulation->ne[1], modulation->nb[1],
                                part * channels * modulation->nb[0]);
      if (!resident_) return ggml_get_rows(ctx_, rows, modulation_rows);
      // GGML returns selected BF16 rows as FP32. Selected as pairs in 32-bit integers they stay as they are.
      return reinterpret(ggml_get_rows(ctx_, reinterpret(rows, GGML_TYPE_I32, channels / 2), modulation_rows), GGML_TYPE_BF16, channels);
    };
    const auto type = hidden->type;
    if (resident_) hidden = round(hidden);
    auto* attention_input = adaptive_norm(hidden, weights_.attention_norm, select(0), select(1));
    auto* attended = attention(attention_input, round(cosine), round(sine));
    auto* residual = add(hidden, multiply(select(2), attended));
    auto* ff_input = adaptive_norm(residual, weights_.feed_forward_norm, select(3), select(4));
    auto* result = add(residual, multiply(select(5), feed_forward(ff_input)));
    return result->type == type ? result : ggml_cast(ctx_, result, type);
  }

  ggml_tensor* refine(ggml_tensor* hidden) const {
    auto* attended = attention(norm(hidden, weights_.attention_norm), nullptr, nullptr);
    auto* residual = add(hidden, attended);
    return add(residual, feed_forward(norm(residual, weights_.feed_forward_norm)));
  }

 private:
  ggml_tensor* round(ggml_tensor* tensor) const {
    if (resident_) return tensor->type == GGML_TYPE_BF16 ? tensor : ggml_cast(ctx_, tensor, GGML_TYPE_BF16);
    return as_activation(ctx_, tensor, bf16_);
  }

  // The same bytes of a matrix without gaps between its rows, read as rows of `width` values of another type.
  ggml_tensor* reinterpret(ggml_tensor* matrix, ggml_type type, int64_t width) const {
    auto* view = ggml_view_2d(ctx_, matrix, matrix->ne[0], matrix->ne[1], matrix->nb[1], 0);
    view->type = type;
    view->ne[0] = width;
    view->nb[0] = ggml_type_size(type);
    return view;
  }

  ggml_tensor* add(ggml_tensor* a, ggml_tensor* b) const { return round(ggml_add(ctx_, a, b)); }
  ggml_tensor* multiply(ggml_tensor* a, ggml_tensor* b) const { return round(ggml_mul(ctx_, a, b)); }

  ggml_tensor* norm(ggml_tensor* input, ggml_tensor* weight) const {
    if (resident_) return ggml_mul(ctx_, ggml_rms_norm(ctx_, input, kNormEpsilon), weight);
    return normalized(ctx_, input, weight, bf16_);
  }

  ggml_tensor* adaptive_norm(ggml_tensor* hidden, ggml_tensor* weight, ggml_tensor* shift,
                             ggml_tensor* scale) const {
    return add(multiply(norm(hidden, weight), scale), shift);
  }

  ggml_tensor* rotate(ggml_tensor* input, ggml_tensor* cosine, ggml_tensor* sine) const {
    const auto view = [&](int width, int offset) {
      return ggml_view_3d(ctx_, input, width, input->ne[1], input->ne[2], input->nb[1], input->nb[2],
                          offset * input->nb[0]);
    };
    auto* first = view(kRotaryWidth / 2, 0);
    auto* second = view(kRotaryWidth / 2, kRotaryWidth / 2);
    auto* leading = view(kRotaryWidth, 0);
    auto* swung = ggml_concat(ctx_, second, first, 0);  // the sign of the second half is in `sine`
    auto* rotated = add(multiply(leading, cosine), multiply(swung, sine));
    return ggml_concat(ctx_, rotated, view(kHeadWidth - kRotaryWidth, kRotaryWidth), 0);
  }

  ggml_tensor* attention(ggml_tensor* input, ggml_tensor* cosine, ggml_tensor* sine) const {
    const auto tokens = input->ne[1];
    const auto heads = [&](ggml_tensor* projection, float divisor = 1) {
      auto* projected = project(ctx_, projection, input);
      if (divisor != 1) projected = ggml_scale(ctx_, projected, 1 / divisor);
      return ggml_reshape_3d(ctx_, round(projected), kHeadWidth, kHeads, tokens);
    };
    const auto query_or_key = [&](ggml_tensor* projection, ggml_tensor* normalization) {
      auto* rotated = norm(heads(projection), normalization);
      return cosine ? rotate(rotated, cosine, sine) : rotated;
    };
    auto* query = query_or_key(weights_.query, weights_.query_norm);
    auto* key = query_or_key(weights_.key, weights_.key_norm);
    const float divisor = fused_ ? value_divisor(tokens) : 1;
    auto* value = heads(weights_.value, divisor);
    ggml_tensor* merged = nullptr;
    if (fused_) {
      merged = round(ggml_scale(ctx_, fused_attention(ctx_, query, key, value), divisor));
    } else {
      const auto by_head = [&](ggml_tensor* tensor) { return ggml_cont(ctx_, ggml_permute(ctx_, tensor, 0, 2, 1, 3)); };
      auto* scores = ggml_mul_mat(ctx_, as_float(ctx_, by_head(key)), as_float(ctx_, by_head(query)));
      auto* probability = ggml_soft_max_ext(ctx_, scores, nullptr, 1.0f / std::sqrt(float(kHeadWidth)), 0.0f);
      auto* columns = ggml_cont(ctx_, ggml_permute(ctx_, value, 1, 2, 0, 3));
      merged = by_head(round(ggml_mul_mat(ctx_, as_float(ctx_, columns), probability)));
    }
    return round(project(ctx_, weights_.attention_output,
                         ggml_reshape_2d(ctx_, merged, kHeadWidth * kHeads, tokens)));
  }

  ggml_tensor* feed_forward(ggml_tensor* input) const {
    auto* expanded = project(ctx_, weights_.feed_forward_input, input);
    if (!fused_) expanded = round(expanded);
    auto* up = ggml_view_2d(ctx_, expanded, kGatedInner, expanded->ne[1], expanded->nb[1], 0);
    auto* gate = ggml_view_2d(ctx_, expanded, kGatedInner, expanded->ne[1], expanded->nb[1],
                             kGatedInner * expanded->nb[0]);
    // In one kernel these wide rows are read and written once, in FP32 until the result is rounded.
    auto* gated = fused_ ? round(ggml_swiglu_split(ctx_, gate, up)) : multiply(up, round(ggml_silu(ctx_, as_float(ctx_, gate))));
    return round(project(ctx_, weights_.feed_forward_output, gated));
  }

  ggml_context* ctx_;
  const MiniMaxH3ImageBlockWeights& weights_;
  bool bf16_;
  bool resident_;
  bool fused_;
};

}  // namespace

ggml_tensor* minimax_h3_image_time(ggml_context* context, ggml_tensor* timesteps, const MiniMaxH3ImageLinearWeights& input,
                                 const MiniMaxH3ImageLinearWeights& output) {
  auto* features = ggml_timestep_embedding(context, timesteps, 256, 10000);
  return affine(context, ggml_silu(context, affine(context, features, input)), output);
}

ggml_tensor* minimax_h3_image_modulation(ggml_context* context, ggml_tensor* time_embedding,
                                       const MiniMaxH3ImageLinearWeights& weights, bool bf16_activations) {
  const bool bf16 = weights.weight->type == GGML_TYPE_BF16;
  const auto round = [&](ggml_tensor* tensor) {
    return bf16 && bf16_activations ? ggml_cast(context, tensor, GGML_TYPE_BF16) : as_activation(context, tensor, bf16);
  };
  // The time embedding stays in FP32 through SiLU. Only the inputs of the projection are rounded.
  auto* projected = project(context, weights.weight, round(ggml_silu(context, time_embedding)));
  auto* modulation = round(ggml_add(context, projected, as_float(context, weights.bias)));
  modulation = ggml_reshape_2d(context, modulation, modulation->ne[0] / kModalities, kModalities * time_embedding->ne[1]);
  // Shift, scale and gate of the attention, then of the MLP. Blocks multiply by 1 + scale.
  ggml_tensor* result = nullptr;
  for (int part = 0; part < 6; ++part) {
    const auto width = modulation->ne[0] / 6;
    auto* values = ggml_cont(context, ggml_view_2d(context, modulation, width, modulation->ne[1], modulation->nb[1],
                                                   part * width * modulation->nb[0]));
    if (part % 3 == 1) values = round(ggml_scale_bias(context, as_float(context, values), 1.0f, 1.0f));
    result = result ? ggml_concat(context, result, values, 0) : values;
  }
  return result;
}

ggml_tensor* minimax_h3_image_block(ggml_context* context,
                                  ggml_tensor* hidden,
                                  ggml_tensor* modulation,
                                  ggml_tensor* modulation_rows,
                                  ggml_tensor* cosine,
                                  ggml_tensor* sine,
                                  const MiniMaxH3ImageBlockWeights& weights,
                                  bool bf16_activations, bool fused_attention) {
  return Block(context, weights, bf16_activations, fused_attention).run(hidden, modulation, modulation_rows, cosine, sine);
}

ggml_tensor* minimax_h3_image_text(ggml_context* context, ggml_tensor* text_embeddings, const MiniMaxH3ImageTextWeights& weights,
                                   bool fused_attention) {
  auto* text = affine(context, text_embeddings, weights.input);
  for (const auto& refiner : weights.refiners) text = Block(context, refiner, false, fused_attention).refine(text);
  return normalized(context, text, weights.norm, weights.input.weight->type == GGML_TYPE_BF16);
}

MiniMaxH3ImageInputState minimax_h3_image_embed(ggml_context* context,
                                             ggml_tensor* image_patches,
                                             ggml_tensor* text,
                                             ggml_tensor* timesteps,
                                             const MiniMaxH3ImageInputWeights& weights, bool bf16_activations) {
  auto* patches = as_activation(context, affine(context, image_patches, weights.patch), bf16_activations);
  return {ggml_concat(context, text, patches, 1), minimax_h3_image_time(context, timesteps, weights.time_in, weights.time_out)};
}

bool minimax_h3_image_fused_supported(ggml_backend* backend) {
  const std::unique_ptr<ggml_context, decltype(&ggml_free)> context(ggml_init({1 << 16, nullptr, true}), &ggml_free);
  if (!context) return false;
  auto* heads = ggml_new_tensor_3d(context.get(), GGML_TYPE_F32, kHeadWidth, kHeads, 256);
  return ggml_backend_supports_op(backend, fused_attention(context.get(), heads, heads, heads));
}

ggml_tensor* minimax_h3_image_velocity(ggml_context* context,
                                     ggml_tensor* packed_hidden,
                                     ggml_tensor* time_embedding,
                                     ggml_tensor* time_rows,
                                     size_t text_rows,
                                     const MiniMaxH3ImageOutputWeights& weights) {
  const bool bf16 = weights.norm->type == GGML_TYPE_BF16;
  const auto channels = packed_hidden->ne[0];
  const auto tokens = packed_hidden->ne[1] - text_rows;
  auto* hidden = ggml_view_2d(context, packed_hidden, channels, tokens, packed_hidden->nb[1],
                             text_rows * packed_hidden->nb[1]);
  auto* index = ggml_view_1d(context, time_rows, tokens, text_rows * time_rows->nb[0]);
  auto* params = affine(context, ggml_silu(context, time_embedding), weights.modulation);
  const auto select = [&](int part) {
    auto* rows = ggml_view_2d(context, params, channels, params->ne[1], params->nb[1],
                              part * channels * params->nb[0]);
    return ggml_get_rows(context, rows, index);
  };
  auto* scale = as_activation(context, ggml_scale_bias(context, select(1), 1.0f, 1.0f), bf16);
  auto* scaled = as_activation(context, ggml_mul(context, normalized(context, hidden, weights.norm, bf16), scale), bf16);
  auto* state = as_activation(context, ggml_add(context, scaled, select(0)), bf16);
  return affine(context, state, weights.head);
}

MiniMaxH3ImageLayout minimax_h3_image_layout(std::span<const int32_t> text_modalities,
                                          std::span<const MiniMaxH3ImageGrid> reference_grids,
                                          MiniMaxH3ImageGrid generated_grid) {
  MiniMaxH3ImageLayout layout;
  layout.text_rows = text_modalities.size();
  for (int32_t modality : text_modalities) {
    if (modality != 0 && modality != 1) throw std::invalid_argument("invalid MiniMax-H3 image modality");
    layout.positions.push_back({double(layout.positions.size()), 0, 0});
    layout.modalities.push_back(modality);
  }
  double frame = double(layout.text_rows);
  const auto append_grid = [&](MiniMaxH3ImageGrid grid) {
    if (grid.height == 0 || grid.width == 0 || grid.height % kPatchWidth || grid.width % kPatchWidth)
      throw std::invalid_argument("MiniMax-H3 image latent grid must have positive even sides");
    const double root_area = std::sqrt(double(grid.height) * double(grid.width));
    const auto axis = [root_area](size_t dimension) {
      const double ratio = double(dimension) / root_area;
      const double left = (1.0 - ratio) / 2.0;
      const double right = left + ratio;
      return std::array<double, 2>{left, (right - left) / double(dimension / kPatchWidth)};
    };
    const auto [y0, dy] = axis(grid.height);
    const auto [x0, dx] = axis(grid.width);
    for (size_t y = 0; y < grid.height / kPatchWidth; ++y) {
      for (size_t x = 0; x < grid.width / kPatchWidth; ++x) {
        layout.positions.push_back({frame, (y0 + double(y) * dy) * 32.0, (x0 + double(x) * dx) * 32.0});
        layout.modalities.push_back(0);
      }
    }
    frame += 1.0;
  };
  for (auto grid : reference_grids) append_grid(grid);
  layout.reference_rows = layout.positions.size() - layout.text_rows;
  append_grid(generated_grid);
  return layout;
}

MiniMaxH3ImageStep minimax_h3_image_step(const MiniMaxH3ImageLayout& layout, size_t step) {
  if (step >= kSigmas.size() - 1) throw std::invalid_argument("MiniMax-H3 image has six sampling steps");
  const auto sigma = [](size_t index) { return 1.0f - float(1.0 - kSigmas[index]); };
  MiniMaxH3ImageStep result;
  result.velocity_scale = sigma(step) - sigma(step + 1);
  result.timesteps.push_back(1.0f - sigma(step));
  if (layout.reference_rows) result.timesteps.push_back(0.999f);
  result.modulation_rows.reserve(layout.modalities.size());
  for (size_t row = 0; row < layout.modalities.size(); ++row) {
    const bool reference = row >= layout.text_rows && row - layout.text_rows < layout.reference_rows;
    result.modulation_rows.push_back((reference ? kModalities : 0) + layout.modalities[row]);
  }
  return result;
}

void minimax_h3_image_update(std::span<float> image_rows, std::span<const float> velocity,
                            size_t reference_rows, float velocity_scale) {
  if (image_rows.size() != velocity.size() || image_rows.size() % kPatchSize ||
      reference_rows > image_rows.size() / kPatchSize)
    throw std::invalid_argument("incompatible MiniMax-H3 image rows");
  for (size_t index = reference_rows * kPatchSize; index < image_rows.size(); ++index)
    image_rows[index] += velocity_scale * velocity[index];
}

}  // namespace vc::media

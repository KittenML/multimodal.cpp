#include "minimax_h3_vae.h"

#include <ggml.h>

#include <algorithm>
#include <cmath>
#include <limits>
#include <numbers>
#include <stdexcept>

namespace vc::media {
namespace {

constexpr size_t kRegisterAndClassTokens = 5;
constexpr size_t kPatchSide = 16;
constexpr size_t kPatchElements = 3 * kPatchSide * kPatchSide;
constexpr int kHeads = 16;
constexpr int kHeadWidth = 64;
constexpr int kRotaryWidth = 32;
constexpr float kNormEpsilon = 1e-5f;

size_t patch_count(size_t height, size_t width) {
  if (height == 0 || width == 0 || width > (std::numeric_limits<size_t>::max() - 5) / kPatchElements / height)
    throw std::invalid_argument("invalid MiniMax-H3 VAE latent dimensions");
  return height * width;
}

ggml_tensor* affine(ggml_context* context, ggml_tensor* input, const MiniMaxH3ImageLinearWeights& weights) {
  // All rows of all tiles in one product.
  auto* rows = input->ne[2] == 1 ? input : ggml_reshape_2d(context, input, input->ne[0], input->ne[1] * input->ne[2]);
  auto* product = ggml_mul_mat(context, weights.weight, rows);
  if (weights.weight->type == GGML_TYPE_F16) ggml_prec_set_acc(product, GGML_PREC_F16);  // see minimax_h3_vae_decode()
  auto* result = ggml_add(context, product, weights.bias);
  return input->ne[2] == 1 ? result : ggml_reshape_3d(context, result, result->ne[0], input->ne[1], input->ne[2]);
}

ggml_tensor* normalize(ggml_context* context, ggml_tensor* input, ggml_tensor* weight) {
  return ggml_mul(context, ggml_rms_norm(context, input, kNormEpsilon), weight);
}

ggml_tensor* rotate(ggml_context* context, ggml_tensor* heads, ggml_tensor* cosine, ggml_tensor* sine) {
  const auto view = [&](int width, int first) {
    return ggml_view_4d(context, heads, width, heads->ne[1], heads->ne[2], heads->ne[3], heads->nb[1], heads->nb[2],
                        heads->nb[3], first * heads->nb[0]);
  };
  auto* rotated = ggml_concat(context, ggml_neg(context, view(kRotaryWidth / 2, kRotaryWidth / 2)),
                              view(kRotaryWidth / 2, 0), 0);
  auto* prefix = ggml_add(context, ggml_mul(context, view(kRotaryWidth, 0), cosine), ggml_mul(context, rotated, sine));
  return ggml_concat(context, prefix, view(kHeadWidth - kRotaryWidth, kRotaryWidth), 0);
}

ggml_tensor* attention(ggml_context* context, ggml_tensor* input, ggml_tensor* cosine,
                       ggml_tensor* sine, const MiniMaxH3VaeBlockWeights& weights) {
  const auto tokens = input->ne[1], tiles = input->ne[2];
  const auto project = [&](const auto& params) {
    return ggml_reshape_4d(context, affine(context, input, params), kHeadWidth, kHeads, tokens, tiles);
  };
  const auto positioned = [&](const auto& params) {
    auto* norm = ggml_rms_norm(context, project(params), kNormEpsilon);
    return ggml_cont(context, ggml_permute(context, rotate(context, norm, cosine, sine), 0, 2, 1, 3));
  };
  if (weights.query.weight->type == GGML_TYPE_F16) {
    // The kernel adds up values in FP16, each times a weight of at most 1/8: divided by 256 the sum of a tile stays in range.
    constexpr float kDivisor = 256;
    const auto by_head = [&](ggml_tensor* heads, ggml_type type) {
      return ggml_permute(context, heads->type == type ? heads : ggml_cast(context, heads, type), 0, 2, 1, 3);
    };
    const auto rotated = [&](const auto& params) {
      return rotate(context, ggml_rms_norm(context, project(params), kNormEpsilon), cosine, sine);
    };
    auto* values = ggml_scale(context, project(weights.value), 1 / kDivisor);
    auto* attended = ggml_flash_attn_ext(context, by_head(rotated(weights.query), GGML_TYPE_F32), by_head(rotated(weights.key), GGML_TYPE_F16),
                                         by_head(values, GGML_TYPE_F16), nullptr, 1.0f / std::sqrt(float(kHeadWidth)), 0.0f, 0.0f);
    ggml_prec_set_acc(attended, GGML_PREC_F32);
    return affine(context, ggml_reshape_3d(context, ggml_scale(context, attended, kDivisor), kHeadWidth * kHeads, tokens, tiles),
                  weights.attention_output);
  }
  auto* query = positioned(weights.query);
  auto* key = positioned(weights.key);
  auto* value = ggml_cont(context, ggml_permute(context, project(weights.value), 1, 2, 0, 3));
  auto* scores = ggml_mul_mat(context, key, query);
  auto* probabilities = ggml_soft_max_ext(context, scores, nullptr, 1.0f / std::sqrt(float(kHeadWidth)), 0.0f);
  auto* heads = ggml_mul_mat(context, value, probabilities);
  auto* combined = ggml_cont(context, ggml_permute(context, heads, 0, 2, 1, 3));
  return affine(context, ggml_reshape_3d(context, combined, kHeadWidth * kHeads, tokens, tiles), weights.attention_output);
}

ggml_tensor* feed_forward(ggml_context* context, ggml_tensor* input, const MiniMaxH3VaeBlockWeights& weights) {
  auto* expanded = affine(context, input, weights.ff_input);
  const auto width = expanded->ne[0] / 2;
  const auto half = [&](size_t offset) {
    return ggml_view_3d(context, expanded, width, expanded->ne[1], expanded->ne[2], expanded->nb[1], expanded->nb[2], offset);
  };
  auto* up = half(0);
  auto* gate = half(width * expanded->nb[0]);
  return affine(context, ggml_swiglu_split(context, gate, up), weights.ff_output);
}

}  // namespace

MiniMaxH3VaeRotary minimax_h3_vae_rotary(size_t latent_height, size_t latent_width) {
  const auto image_rows = patch_count(latent_height, latent_width);
  const auto size = (image_rows + kRegisterAndClassTokens) * kRotaryWidth;
  MiniMaxH3VaeRotary out{std::vector<float>(size, 1.0f), std::vector<float>(size, 0.0f)};
  constexpr size_t kFrequencies = kRotaryWidth / 4;
  for (size_t row = 0; row < image_rows; ++row) {
    const float y = 2.0f * ((float(row / latent_width) + 0.5f) / float(latent_height)) - 1.0f;
    const float x = 2.0f * ((float(row % latent_width) + 0.5f) / float(latent_width)) - 1.0f;
    for (size_t axis = 0; axis < 2; ++axis) {
      const float position = axis == 0 ? y : x;
      for (size_t j = 0; j < kFrequencies; ++j) {
        const float frequency = 1.0f / std::pow(100.0f, float(j) / float(kFrequencies));
        const float angle = 2.0f * std::numbers::pi_v<float> * position * frequency;
        const size_t index = row * kRotaryWidth + axis * kFrequencies + j;
        out.cosine[index] = out.cosine[index + kRotaryWidth / 2] = std::cos(angle);
        out.sine[index] = out.sine[index + kRotaryWidth / 2] = std::sin(angle);
      }
    }
  }
  return out;
}

ggml_tensor* minimax_h3_vae_decode(ggml_context* context,
                                  ggml_tensor* latent,
                                  ggml_tensor* zero_token,
                                  ggml_tensor* cosine,
                                  ggml_tensor* sine,
                                  const MiniMaxH3VaeDecoderWeights& weights,
                                  bool short_sums) {
  auto* projected = affine(context, affine(context, latent, weights.post_quant), weights.input_projection);
  const auto tiles = latent->ne[2];
  auto* extra = ggml_concat(context, weights.register_tokens, zero_token, 1);
  if (tiles > 1) extra = ggml_repeat_4d(context, extra, extra->ne[0], extra->ne[1], tiles, 1);
  auto* hidden = ggml_concat(context, projected, extra, 1);
  for (auto block : weights.blocks) {
    if (short_sums)
      for (auto* linear : {&block.query, &block.key, &block.value, &block.attention_output, &block.ff_input, &block.ff_output})
        linear->weight = ggml_cast(context, linear->weight, GGML_TYPE_F16);
    auto* attended = attention(context, normalize(context, hidden, block.attention_norm), cosine, sine, block);
    hidden = ggml_add(context, hidden, ggml_mul(context, attended, block.attention_scale));
    auto* features = feed_forward(context, normalize(context, hidden, block.ff_norm), block);
    hidden = ggml_add(context, hidden, ggml_mul(context, features, block.ff_scale));
  }
  // The register and class tokens have no output pixels.
  hidden = ggml_view_3d(context, hidden, hidden->ne[0], latent->ne[1], tiles, hidden->nb[1], hidden->nb[2], 0);
  auto* norm = ggml_mul(context, ggml_norm(context, hidden, kNormEpsilon), weights.output_norm);
  return affine(context, ggml_add(context, norm, weights.output_norm_bias), weights.output_projection);
}

void minimax_h3_vae_unpack(std::span<const float> patches, size_t latent_height, size_t latent_width,
                          std::span<float> pixels) {
  const auto count = patch_count(latent_height, latent_width);
  if (patches.size() != count * kPatchElements || pixels.size() != patches.size())
    throw std::invalid_argument("MiniMax-H3 VAE patches and pixels have incompatible sizes");
  const size_t width = latent_width * kPatchSide;
  const size_t plane = width * latent_height * kPatchSide;
  for (size_t row = 0; row < latent_height; ++row) {
    for (size_t col = 0; col < latent_width; ++col) {
      const auto* patch = patches.data() + (row * latent_width + col) * kPatchElements;
      for (size_t channel = 0; channel < 3; ++channel) {
        for (size_t y = 0; y < kPatchSide; ++y) {
          auto* destination = pixels.data() + channel * plane + (row * kPatchSide + y) * width + col * kPatchSide;
          std::copy_n(patch + (channel * kPatchSide + y) * kPatchSide, kPatchSide, destination);
        }
      }
    }
  }
}

}  // namespace vc::media

namespace vc::media {
namespace {

// Temporal left padding is zero. A one-frame input therefore uses only the last
// temporal slice of each causal convolution, including temporal stride two.
ggml_tensor* spatial_kernel(ggml_context* ctx, const MiniMaxH3VaeEncoderConvolution& weights) {
  const size_t k = weights.kernel;
  const size_t element = sizeof(float);
  return ggml_cont(ctx, ggml_view_4d(ctx, weights.weight, k, k, weights.input_channels, weights.output_channels,
      k * element, k * k * k * element, k * k * k * weights.input_channels * element,
      (k - 1) * k * k * element));
}

ggml_tensor* reflect(ggml_context* ctx, ggml_tensor* image, int lower, int upper) {
  auto* padded = ggml_pad_reflect_1d(ctx, image, lower, upper);
  auto* transposed = ggml_cont(ctx, ggml_permute(ctx, padded, 1, 0, 2, 3));
  padded = ggml_pad_reflect_1d(ctx, transposed, lower, upper);
  return ggml_cont(ctx, ggml_permute(ctx, padded, 1, 0, 2, 3));
}

ggml_tensor* channel_affine(ggml_context* ctx, ggml_tensor* input, ggml_tensor* bias) {
  return ggml_add(ctx, input, ggml_reshape_3d(ctx, bias, 1, 1, input->ne[2]));
}

ggml_tensor* normalize_frames(ggml_context* ctx, ggml_tensor* input, const MiniMaxH3VaeEncoderNorm& weights) {
  auto* normalized = ggml_group_norm(ctx, input, 32, 1e-6f);
  auto* scale = ggml_reshape_3d(ctx, weights.weight, 1, 1, input->ne[2]);
  return channel_affine(ctx, ggml_mul(ctx, normalized, scale), weights.bias);
}

ggml_tensor* convolution(ggml_context* ctx, ggml_tensor* input, const MiniMaxH3VaeEncoderConvolution& weights,
                         int stride = 1) {
  auto* kernel = spatial_kernel(ctx, weights);
  if (weights.kernel == 3) input = reflect(ctx, input, stride == 1 ? 1 : 0, 1);
  auto* patches = ggml_im2col(ctx, kernel, input, stride, stride, 0, 0, 1, 1, true, GGML_TYPE_F32);
  const int64_t flat = patches->ne[0];
  const int64_t width = patches->ne[1];
  const int64_t height = patches->ne[2];
  auto* matrix = ggml_reshape_2d(ctx, kernel, flat, weights.output_channels);
  auto* unfolded = ggml_reshape_2d(ctx, patches, flat, width * height);
  auto* multiplied = ggml_mul_mat(ctx, matrix, unfolded);
  auto* output = ggml_reshape_3d(ctx, multiplied, weights.output_channels, width, height);
  output = ggml_cont(ctx, ggml_permute(ctx, output, 2, 0, 1, 3));
  return channel_affine(ctx, output, weights.bias);
}

}  // namespace

MiniMaxH3VaeEncoderWeights minimax_h3_vae_encoder_weights(
    const std::function<ggml_tensor*(const std::string&)>& tensor) {
  const auto conv = [&](const std::string& key, int input, int output, int kernel) {
    return MiniMaxH3VaeEncoderConvolution{tensor(key + ".weight"), tensor(key + ".bias"), input, output, kernel};
  };
  const auto norm = [&](const std::string& key) {
    return MiniMaxH3VaeEncoderNorm{tensor(key + ".weight"), tensor(key + ".bias")};
  };
  MiniMaxH3VaeEncoderWeights weights{};
  constexpr std::array channels{128, 256, 256, 512, 512, 1024};
  weights.input = conv("encoder.conv_in", 3, channels.front(), 3);
  int input = channels.front();
  for (size_t block = 0; block < channels.size(); ++block) {
    const auto prefix = "encoder.down_blocks." + std::to_string(block) + ".";
    const int output = channels[block];
    for (size_t index = 0; index < 2; ++index) {
      const auto key = prefix + "resnets." + std::to_string(index);
      weights.blocks[block].residuals[index] = {norm(key + ".norm1"), conv(key + ".conv1", input, output, 3),
          norm(key + ".norm2"), conv(key + ".conv2", output, output, 3), {}};
      if (input != output) weights.blocks[block].residuals[index].shortcut = conv(key + ".conv_shortcut", input, output, 1);
      input = output;
    }
    if (block < 4) weights.blocks[block].downsample = conv(prefix + "downsamplers.0.conv", output, output, 3);
  }
  weights.output_norm = norm("encoder.norm_out");
  weights.output = conv("encoder.conv_out", channels.back(), 48, 3);
  weights.quant = conv("quant_conv", 48, 48, 1);
  return weights;
}

ggml_tensor* minimax_h3_vae_encode(ggml_context* ctx, ggml_tensor* image, const MiniMaxH3VaeEncoderWeights& weights) {
  auto* hidden = convolution(ctx, image, weights.input);
  for (const auto& block : weights.blocks) {
    for (const auto& resnet : block.residuals) {
      auto* residual = hidden;
      if (resnet.shortcut.weight) residual = convolution(ctx, hidden, resnet.shortcut);
      hidden = ggml_silu(ctx, normalize_frames(ctx, hidden, resnet.first_norm));
      hidden = convolution(ctx, hidden, resnet.first);
      hidden = ggml_silu(ctx, normalize_frames(ctx, hidden, resnet.second_norm));
      hidden = ggml_add(ctx, residual, convolution(ctx, hidden, resnet.second));
    }
    if (block.downsample.weight) hidden = convolution(ctx, hidden, block.downsample, 2);
  }
  auto* normalized = ggml_silu(ctx, normalize_frames(ctx, hidden, weights.output_norm));
  return convolution(ctx, convolution(ctx, normalized, weights.output), weights.quant);
}

}  // namespace vc::media

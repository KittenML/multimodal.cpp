#pragma once

#include "minimax_h3_image.h"

#include <cstddef>
#include <functional>
#include <span>
#include <string>
#include <vector>

namespace vc::media {

struct MiniMaxH3VaeBlockWeights {
  ggml_tensor* attention_norm;
  MiniMaxH3ImageLinearWeights query;
  MiniMaxH3ImageLinearWeights key;
  MiniMaxH3ImageLinearWeights value;
  MiniMaxH3ImageLinearWeights attention_output;
  ggml_tensor* attention_scale;
  ggml_tensor* ff_norm;
  MiniMaxH3ImageLinearWeights ff_input;
  MiniMaxH3ImageLinearWeights ff_output;
  ggml_tensor* ff_scale;
};

struct MiniMaxH3VaeDecoderWeights {
  MiniMaxH3ImageLinearWeights post_quant;
  MiniMaxH3ImageLinearWeights input_projection;
  ggml_tensor* register_tokens;
  std::span<const MiniMaxH3VaeBlockWeights> blocks;
  ggml_tensor* output_norm;
  ggml_tensor* output_norm_bias;
  MiniMaxH3ImageLinearWeights output_projection;
};

struct MiniMaxH3VaeRotary {
  std::vector<float> cosine;
  std::vector<float> sine;
};

MiniMaxH3VaeRotary minimax_h3_vae_rotary(size_t latent_height, size_t latent_width);

// The FP32 decoder operates on latent tiles of one size, [channels, patches, tiles]. The returned tensor contains 16 × 16 RGB patches.
// short_sums: for GPUs with has_fast_f16_sums() the blocks multiply FP16 factors and compute attention in one kernel.
ggml_tensor* minimax_h3_vae_decode(ggml_context* context,
                                  ggml_tensor* latent,
                                  ggml_tensor* zero_token,
                                  ggml_tensor* cosine,
                                  ggml_tensor* sine,
                                  const MiniMaxH3VaeDecoderWeights& weights,
                                  bool short_sums = false);

// Decode RGB patches to three contiguous planes at sixteen times the latent width and height.
void minimax_h3_vae_unpack(std::span<const float> patches, size_t latent_height, size_t latent_width,
                          std::span<float> pixels);

}  // namespace vc::media

namespace vc::media {

struct MiniMaxH3VaeEncoderConvolution {
  ggml_tensor* weight;
  ggml_tensor* bias;
  int input_channels;
  int output_channels;
  int kernel;
};

struct MiniMaxH3VaeEncoderNorm {
  ggml_tensor* weight;
  ggml_tensor* bias;
};

struct MiniMaxH3VaeEncoderResidual {
  MiniMaxH3VaeEncoderNorm first_norm;
  MiniMaxH3VaeEncoderConvolution first;
  MiniMaxH3VaeEncoderNorm second_norm;
  MiniMaxH3VaeEncoderConvolution second;
  MiniMaxH3VaeEncoderConvolution shortcut;
};

struct MiniMaxH3VaeEncoderDown {
  std::array<MiniMaxH3VaeEncoderResidual, 2> residuals;
  MiniMaxH3VaeEncoderConvolution downsample;
};

struct MiniMaxH3VaeEncoderWeights {
  MiniMaxH3VaeEncoderConvolution input;
  std::array<MiniMaxH3VaeEncoderDown, 6> blocks;
  MiniMaxH3VaeEncoderNorm output_norm;
  MiniMaxH3VaeEncoderConvolution output;
  MiniMaxH3VaeEncoderConvolution quant;
};

MiniMaxH3VaeEncoderWeights minimax_h3_vae_encoder_weights(
    const std::function<ggml_tensor*(const std::string&)>& tensor);

// Encode one image tile as a single causal frame. Pixels are normalized RGB planes.
// Returns posterior parameters [width/16,height/16,48], means followed by log variances.
ggml_tensor* minimax_h3_vae_encode(ggml_context* context, ggml_tensor* image,
                                  const MiniMaxH3VaeEncoderWeights& weights);

}  // namespace vc::media

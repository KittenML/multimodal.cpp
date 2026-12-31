#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <span>
#include <vector>

struct ggml_backend;
struct ggml_context;
struct ggml_tensor;

namespace vc::media {

struct MiniMaxH3ImageLinearWeights {
  ggml_tensor* weight;
  ggml_tensor* bias;
};

// The embedding of each sampling timestep, [2688, timesteps] in FP32.
ggml_tensor* minimax_h3_image_time(ggml_context* context,
                                 ggml_tensor* timesteps,
                                 const MiniMaxH3ImageLinearWeights& input,
                                 const MiniMaxH3ImageLinearWeights& output);

// One block's shifts, scales (plus one) and gates, [6 * 5376, 3 modalities * timesteps]. They depend on the timestep
// alone, and the weights are two fifths of the block, so callers compute them once and keep the result.
ggml_tensor* minimax_h3_image_modulation(ggml_context* context,
                                       ggml_tensor* time_embedding,
                                       const MiniMaxH3ImageLinearWeights& weights,
                                       bool bf16_activations = false);

struct MiniMaxH3ImageBlockWeights {
  ggml_tensor* attention_norm;
  ggml_tensor* query;
  ggml_tensor* key;
  ggml_tensor* value;
  ggml_tensor* query_norm;
  ggml_tensor* key_norm;
  ggml_tensor* attention_output;
  ggml_tensor* feed_forward_norm;
  ggml_tensor* feed_forward_input;
  ggml_tensor* feed_forward_output;
};

// Hidden is [5376, tokens] and the result has its type. Modulation is the result of minimax_h3_image_modulation
// and modulation_rows indexes its rows (timestep * 3 + modality) for each packed token.
// Rotary cosine and sine have shape [96, 1, tokens] and act on each of the 56 heads. The first half of each sine row is negated.
ggml_tensor* minimax_h3_image_block(ggml_context* context,
                                  ggml_tensor* hidden,
                                  ggml_tensor* modulation,
                                  ggml_tensor* modulation_rows,
                                  ggml_tensor* cosine,
                                  ggml_tensor* sine,
                                  const MiniMaxH3ImageBlockWeights& weights,
                                  bool bf16_activations = false,
                                  bool fused_attention = false);

// Whether the backend has the kernel that fused_attention needs.
bool minimax_h3_image_fused_supported(ggml_backend* backend);

struct MiniMaxH3ImageTextWeights {
  MiniMaxH3ImageLinearWeights input;
  std::span<const MiniMaxH3ImageBlockWeights> refiners;
  ggml_tensor* norm;
};

// The prompt as the denoising blocks take it. It does not depend on the step.
ggml_tensor* minimax_h3_image_text(ggml_context* context, ggml_tensor* text_embeddings, const MiniMaxH3ImageTextWeights& weights,
                                   bool fused_attention = false);

struct MiniMaxH3ImageInputWeights {
  MiniMaxH3ImageLinearWeights patch;
  MiniMaxH3ImageLinearWeights time_in;
  MiniMaxH3ImageLinearWeights time_out;
};

struct MiniMaxH3ImageInputState {
  ggml_tensor* packed_hidden;
  ggml_tensor* time_embedding;
};

// text: from minimax_h3_image_text().
MiniMaxH3ImageInputState minimax_h3_image_embed(ggml_context* context,
                                             ggml_tensor* image_patches,
                                             ggml_tensor* text,
                                             ggml_tensor* timesteps,
                                             const MiniMaxH3ImageInputWeights& weights,
                                             bool bf16_activations);

struct MiniMaxH3ImageOutputWeights {
  ggml_tensor* norm;
  MiniMaxH3ImageLinearWeights modulation;
  MiniMaxH3ImageLinearWeights head;
};

// Select the checkpoint head for this sampling step before calling. The selected layout has a text prefix.
ggml_tensor* minimax_h3_image_velocity(ggml_context* context,
                                     ggml_tensor* packed_hidden,
                                     ggml_tensor* time_embedding,
                                     ggml_tensor* time_rows,
                                     size_t text_rows,
                                     const MiniMaxH3ImageOutputWeights& weights);

struct MiniMaxH3ImageGrid {
  size_t height;
  size_t width;
};

struct MiniMaxH3ImageLayout {
  std::vector<std::array<double, 3>> positions;
  std::vector<int32_t> modalities;
  size_t text_rows = 0;
  size_t reference_rows = 0;
};

MiniMaxH3ImageLayout minimax_h3_image_layout(std::span<const int32_t> text_modalities,
                                          std::span<const MiniMaxH3ImageGrid> reference_grids,
                                          MiniMaxH3ImageGrid generated_grid);

struct MiniMaxH3ImageStep {
  std::vector<float> timesteps;
  std::vector<int32_t> modulation_rows;
  float velocity_scale = 0.0f;
};

MiniMaxH3ImageStep minimax_h3_image_step(const MiniMaxH3ImageLayout& layout, size_t step);

// Each image row contains 24 channels times a 2 × 2 patch. Preserve the leading reference rows.
void minimax_h3_image_update(std::span<float> image_rows, std::span<const float> velocity,
                            size_t reference_rows, float velocity_scale);

}  // namespace vc::media

#pragma once

#include "vocoder.h"

namespace mm_supertonic3 {

// One refinement step. All supplied frames are active. Position arrays have
// one normalized position per latent or text frame.
ggml_tensor* build_vector_step(ggml_context* graph, const WeightMap& weights, ggml_tensor* latent,
                                ggml_tensor* text, ggml_tensor* style, ggml_tensor* latent_positions,
                                ggml_tensor* text_positions, ggml_tensor* current_step, ggml_tensor* total_steps);

}  // namespace mm_supertonic3

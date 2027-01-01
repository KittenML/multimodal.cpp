#pragma once

#include "vocoder.h"

#include <cstdint>
#include <vector>

namespace mm_supertonic3 {

struct TextPositions {
  std::vector<int32_t> key_indices;
  std::vector<int32_t> value_indices;
};

TextPositions text_positions(int64_t tokens, bool sentence_token);

// The token array is unpadded, and therefore the text mask is all ones.
ggml_tensor* build_duration(ggml_context* graph, const WeightMap& weights, ggml_tensor* ids,
                            ggml_tensor* style, ggml_tensor* key_indices, ggml_tensor* value_indices);

ggml_tensor* build_text_encoder(ggml_context* graph, const WeightMap& weights, ggml_tensor* ids,
                                ggml_tensor* style, ggml_tensor* key_indices, ggml_tensor* value_indices);

}  // namespace mm_supertonic3

#pragma once

#include <string>
#include <unordered_map>

struct ggml_context;
struct ggml_tensor;

namespace mm_supertonic3 {

using WeightMap = std::unordered_map<std::string, ggml_tensor*>;

// Latent channels are contiguous within a frame. The result has one dimension
// and contains 3072 mono waveform samples per input frame.
ggml_tensor* build_vocoder(ggml_context* graph, const WeightMap& weights, ggml_tensor* latent);

}  // namespace mm_supertonic3

#pragma once

#include <array>
#include <string>
#include <unordered_map>

struct ggml_context;
struct ggml_tensor;

namespace mm_tiny_voca {

inline constexpr int acoustic_channels = 192;
inline constexpr int max_acoustic_blocks = 5;
using AcousticWeights = std::unordered_map<std::string, ggml_tensor*>;

enum class AcousticStack { encoder, prosody, acoustic };

struct StackGraph {
  std::array<ggml_tensor*, max_acoustic_blocks> blocks{};
  ggml_tensor* output = nullptr;
};

// One utterance. Hidden is F32 [192, time] and positions is I32 [time] (0 through time - 1).
// For padded input, supply both F32 [1, time] keep (0/1) and F32 [time] key_bias
// (0/-infinity), leaving at least one valid key. Omit both for an unpadded utterance.
// Weights use model.<publisher state_dict name> with reversed PyTorch dimensions.
StackGraph build_acoustic_stack(ggml_context* graph, const AcousticWeights& weights, AcousticStack stack,
                                ggml_tensor* hidden, ggml_tensor* positions,
                                ggml_tensor* keep = nullptr, ggml_tensor* key_bias = nullptr);

}  // namespace mm_tiny_voca

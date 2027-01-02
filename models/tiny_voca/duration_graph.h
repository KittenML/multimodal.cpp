#pragma once

#include "acoustic_graph.h"

#include <cstdint>
#include <span>
#include <vector>

namespace mm_tiny_voca {

// Single utterance. F32 hidden [192, tokens] and optional binary F32 keep [1, tokens].
ggml_tensor* build_duration_predictor(ggml_context* graph, const AcousticWeights& weights,
                                      ggml_tensor* hidden, ggml_tensor* keep = nullptr);

// Predictor rows carry [log(1 + frames), pause presence logit].
std::vector<int32_t> decide_durations(std::span<const float> prediction, std::span<const int32_t> tokens,
                                      size_t valid_tokens, float speed);

struct FrameInputs {
  std::vector<int32_t> owners;
  std::vector<float> positions;  // Three position features per frame.
};

FrameInputs prepare_frames(std::span<const int32_t> durations, size_t valid_tokens);

// F32 hidden [192, tokens], I32 owners [frames], F32 positions [3, frames], I32 voice [1].
ggml_tensor* build_frame_expansion(ggml_context* graph, const AcousticWeights& weights,
                                   ggml_tensor* hidden, ggml_tensor* owners,
                                   ggml_tensor* positions, ggml_tensor* voice);

}  // namespace mm_tiny_voca

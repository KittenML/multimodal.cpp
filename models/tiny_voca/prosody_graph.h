#pragma once

#include "acoustic_graph.h"

#include <cstdint>
#include <span>
#include <vector>

namespace mm_tiny_voca {

struct ProsodyControls {
  std::vector<float> adjusted;   // [log pitch, voicing logit, normalized energy] per frame.
  std::vector<float> condition;  // [clamped log pitch, voiced 0/1, clamped energy] per frame.
};

// F32 hidden [192, frames]. Optional F32 keep is binary [1, frames].
ggml_tensor* build_prosody_head(ggml_context* graph, const AcousticWeights& weights,
                                ggml_tensor* hidden, ggml_tensor* keep = nullptr);

// The first valid_frames owners index the token inventory. Padded rows return zero.
ProsodyControls prepare_prosody(std::span<const float> prediction, std::span<const int32_t> owners,
                                std::span<const int32_t> tokens, size_t valid_frames, float pitch_range,
                                bool voiced_vowels);

ggml_tensor* build_decoder_ingress(ggml_context* graph, const AcousticWeights& weights,
                                   ggml_tensor* hidden, ggml_tensor* condition, ggml_tensor* keep = nullptr);

}  // namespace mm_tiny_voca

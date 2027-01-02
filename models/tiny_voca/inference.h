#pragma once

#include "acoustic_graph.h"

#include <ggml-backend.h>

#include <cstdint>
#include <span>
#include <vector>

namespace mm_tiny_voca {

class Pack;

struct SynthesisOptions {
  int32_t voice = 0;
  float speed = 1.0f;
  float pitch_shift = 0.0f;
  float pitch_range = 1.0f;
  uint32_t seed = 0;
};

struct SynthesisResult {
  std::vector<int32_t> durations;
  std::vector<float> pcm;
};

// One utterance on the backend where the pack has been placed. Text splitting,
// pronunciation and WAV delivery are caller responsibilities. The pack and
// backend outlive this object. Supplied noise is an exact F32 excitation
// override for cross-engine checks. An empty span uses the native seed.
class Inference {
 public:
  Inference(const Pack& pack, ggml_backend_t backend);
  SynthesisResult synthesize(std::span<const int32_t> tokens, std::span<const int32_t> stress,
                             const SynthesisOptions& options, std::span<const float> noise = {}) const;

 private:
  const Pack& pack_;
  ggml_backend_t backend_;
  AcousticWeights weights_;
};

}  // namespace mm_tiny_voca

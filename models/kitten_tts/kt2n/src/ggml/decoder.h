// The speech decoder on ggml: S3 tokens -> mel frames (conformer encoder, 2-step mean-flow estimator) -> 24 kHz samples
// (HiFT vocoder). The numbers it computes are those of src/render (encoder.h, estimator.h, hift.h); this file only
// restates them as ggml graphs. One row per call.
#pragma once

#include <array>
#include <cstdint>
#include <memory>
#include <string>
#include <vector>

#include "device.h"
#include "kt2n/render/commit_plan.h"

namespace kt2n::gg {

// What a row keeps between its renders: keys and values of its complete 25-token blocks, and the last inputs of
// every causal convolution before them.
struct FlowState {
  int capacity = 0;  // tokens
  int past = 0;      // tokens whose blocks are complete
  Context context;
  Buffer buffer;
  struct KeyValue { ggml_tensor *k = nullptr, *v = nullptr; };  // [width, positions], FP16
  std::vector<KeyValue> encoder;                                 // 6 at token rate, then 4 at frame rate
  std::vector<KeyValue> estimator;                               // [step][layer]
  std::vector<ggml_tensor*> tails;                               // encoder: 2, estimator: [step][convolution]
};

struct FlowInput {
  std::vector<int32_t> tokens;  // from state.past (or 0 without a state)
  int lookahead = 0;            // last tokens that are only context
  std::vector<float> noise;     // [frames][80] of the solved frames: 2 * (tokens - lookahead)
  std::vector<float> prompt;    // [frames][80], zeros past the voice prompt
  const float* speaker = nullptr;  // [80]
  int keep = 0;                 // tokens (absolute) that are final after this call; the state advances to them
};

struct VocoderState {
  std::vector<float> mel;     // [up to 8][80]
  std::vector<float> source;  // up to 3,840 samples
  std::vector<float> held;    // speech held back for the next cross-fade
};

class Decoder {
 public:
  // estimator: the type its matrices are held in (BF16 is the file's own; F32 and F16 for devices without BF16 maths).
  Decoder(const Device& device, const std::string& path, ggml_type estimator);
  ~Decoder();

  std::vector<float> speaker(const std::vector<float>& embedding) const;  // x-vector [192] -> [80]
  FlowState make_state(int tokens) const;
  void copy_prefix(const FlowState& from, FlowState& to) const;
  // Mel frames [2 * (tokens - lookahead)][80]. Without a state every token sees every other (whole renders).
  std::vector<float> flow(FlowState* state, const FlowInput& input);
  // One publication of a row: new_mel [frames][80] -> the samples it adds.
  std::vector<float> vocode(VocoderState& state, const render::RenderGeometry& geometry, const float* new_mel, uint64_t seed);

 private:
  struct Impl;
  std::unique_ptr<Impl> impl_;
};

}  // namespace kt2n::gg

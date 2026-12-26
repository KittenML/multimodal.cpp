// The sampler chain of src/cuda/kernels/samp_sampler.cu on the CPU: the same order of penalties and filters, and the
// same counter-based noise, so a seed draws the same token wherever the logits agree.
#pragma once

#include <cstdint>
#include <vector>

#include "kt2n/lm.h"

namespace kt2n::gg {

inline constexpr int kHeadRows = 6568;  // audio slice of the vocabulary: speech start .. the last audio token

class RowSampler {
 public:
  RowSampler(const lm::SamplerSettings& settings, uint64_t seed);
  // logits [kHeadRows], overwritten. Returns a full-vocabulary token id.
  int32_t draw(float* logits);
  // Tests: the last drawn token becomes `token`, so later penalties see the forced one.
  void replace_last(int32_t token) { history_.back() = token - lm::kSpeechStart; }

 private:
  lm::SamplerSettings settings_;
  uint64_t seed_, draws_ = 0;
  std::vector<int32_t> history_;  // columns drawn so far, the last 50
  std::vector<int32_t> kept_;
  std::vector<float> values_;
};

}  // namespace kt2n::gg

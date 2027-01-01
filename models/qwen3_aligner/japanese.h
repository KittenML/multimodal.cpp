// The words of a Japanese text, as nagisa finds them: every character's features go through a bidirectional LSTM, whose scores
// for the tags "begin", "middle", "end" and "single" a Viterbi search turns into the likeliest cuts.
#pragma once

#include "pack.h"

#include <span>
#include <string>
#include <string_view>
#include <vector>

namespace mm_qwen3_aligner {

class Unicode;

class Japanese {
 public:
  explicit Japanese(const Pack& pack);
  std::vector<std::u32string> split(std::u32string_view text, const Unicode& unicode) const;

 private:
  struct Direction {
    std::span<const float> input, state, bias;  // the gates' weights of an input value, then those of the next
  };
  // The states after every character, for the features [kInput, length].
  std::vector<float> run(const Direction& lstm, std::span<const float> features, bool backward) const;

  Table characters_, pairs_, words_;
  std::span<const float> character_, pair_, word_, kind_, tags_, out_, out_bias_;
  Direction forward_, backward_;
};

}  // namespace mm_qwen3_aligner

// The tokenizer alone, without ggml, so it can be tested on its own.
#pragma once

#include <cstdint>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

namespace mm_voxcpm2 {

// The publisher's text ids: HF's byte-fallback BPE over "▁"-prefixed pieces, no BOS, with multi-character Chinese
// tokens split into single characters.
class Tokenizer {
 public:
  Tokenizer(const std::vector<std::string>& tokens, const std::vector<std::string>& merges,
            const std::vector<int32_t>& added);
  std::vector<int32_t> encode(const std::string& text) const;

 private:
  void bpe(const std::string& text, std::vector<int32_t>& out) const;
  std::vector<std::string> tokens_;
  std::unordered_map<std::string, int32_t> vocab_;
  std::unordered_map<uint64_t, std::pair<int32_t, int32_t>> merges_;  // (left, right) -> (rank, merged id)
  std::vector<std::pair<std::string, int32_t>> added_;
};

}  // namespace mm_voxcpm2

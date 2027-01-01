// The publisher splits Chinese into words with spacy-pkuseg 1.0.2 (MIT, ExplosionAI and the pkuseg authors) before it
// writes the characters as Cangjie codes. This is its inference path with its default model: a linear-chain CRF over
// the characters around a position and the dictionary words that begin, end or surround it, a Viterbi pass, and a
// merge of listed words. tools/convert_chatterbox_segmenter.py writes the GGUF read here.
#pragma once

#include <array>
#include <filesystem>
#include <string>
#include <string_view>
#include <unordered_map>
#include <unordered_set>
#include <vector>

namespace mm_chatterbox {

class Segmenter {
 public:
  explicit Segmenter(const std::filesystem::path& path);  // throws on a missing or damaged file
  Segmenter(const Segmenter&) = delete;
  Segmenter& operator=(const Segmenter&) = delete;

  // The words of one piece of text without whitespace, as pkuseg's cut() returns them.
  std::vector<std::u32string> cut(const std::u32string& piece) const;

 private:
  static constexpr int kTags = 5;
  std::vector<std::u32string> decode(const std::u32string& piece) const;
  void merge(std::vector<std::u32string>& words) const;

  std::string feature_text_, unigram_text_, word_text_;  // the sets below point into these
  std::unordered_map<std::string_view, int> features_;
  std::unordered_set<std::string_view> unigrams_, words_;
  std::vector<double> weights_;  // [feature][tag], then [next tag][tag]
  std::array<bool, kTags> begins_{};
};

}  // namespace mm_chatterbox

// The transcript's side of the model: how the publisher cuts a transcript into the words that get times, and their tokens.
#pragma once

#include "japanese.h"
#include "pack.h"

#include <cstdint>
#include <string>
#include <string_view>
#include <vector>

namespace mm_qwen3_aligner {

inline int64_t pair_key(int64_t a, int64_t b) { return a << 32 | b; }
int64_t text_key(std::u32string_view text);  // of a word, as in the pack's dictionaries

std::u32string from_utf8(std::string_view text);
std::string to_utf8(std::u32string_view text);

// What Python's str and unicodedata say about characters.
class Unicode {
 public:
  explicit Unicode(const Pack& pack);
  enum Class { kOther, kLetter, kNumber, kSpace };
  Class classify(char32_t c) const { return static_cast<Class>(classes_.run(c)); }
  char32_t lower(char32_t c) const { return static_cast<char32_t>(lower_.from(c, static_cast<int32_t>(c))); }
  // The composed normal form, NFC, or with `compatible` NFKC.
  std::u32string normalize(std::u32string_view text, bool compatible) const;

 private:
  Table classes_, combining_, decompose_, compose_, lower_;
};

enum class Splitter { kSpaces, kJapanese, kKorean };

class Text {
 public:
  explicit Text(const Pack& pack);
  // The words of a transcript, without punctuation. Chinese characters are a word each.
  std::vector<std::u32string> words(std::u32string_view text, Splitter splitter) const;
  void tokenize(std::u32string_view word, std::vector<int32_t>* tokens) const;

 private:
  std::u32string clean(std::u32string_view word) const;
  void merge(std::vector<int32_t>& tokens) const;

  Unicode unicode_;
  Japanese japanese_;
  Table merges_, korean_;
  std::span<const int32_t> bytes_;
};

}  // namespace mm_qwen3_aligner

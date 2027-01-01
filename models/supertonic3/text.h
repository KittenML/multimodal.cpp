#pragma once

#include <cstddef>
#include <cstdint>
#include <span>
#include <string_view>
#include <vector>

namespace mm_supertonic3 {

struct UnicodeDecomposition {
  int32_t codepoint;
  int32_t offset;
  int32_t length;
};

struct CombiningClass {
  int32_t codepoint;
  int32_t value;
};

struct TextTables {
  std::span<const int32_t> vocabulary;
  std::span<const UnicodeDecomposition> decompositions;
  std::span<const int32_t> decomposed_chars;
  std::span<const CombiningClass> combining_classes;
};

// Encode one input chunk. With batch size one and no padding, the text mask is
// all ones. An empty language selects the multilingual SDK default.
std::vector<int32_t> encode_text(const TextTables& tables, std::string_view utf8, std::string_view language = "");

std::vector<std::vector<int32_t>> encode_chunks(const TextTables& tables, std::string_view utf8,
                                                std::string_view language, std::size_t max_characters);

}  // namespace mm_supertonic3

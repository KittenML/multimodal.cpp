#pragma once

#include <cstdint>
#include <memory>
#include <span>
#include <string_view>
#include <vector>

namespace mm_pokka {

struct EnglishPart {
  std::string_view text;
  std::string_view pos;
};

// Part views refer to `normalized`, which must outlive the result.
std::vector<EnglishPart> split_normalized_english(std::string_view normalized);

// Whether the part has something to say: a Latin letter or a digit.
bool speakable_english(const EnglishPart& part);

// Whether the part has a letter of any script or a digit. A piece of a longer text with one is spoken, not dropped.
bool has_letter_or_digit(const EnglishPart& part);

// Encodes normalized English parts, with any available Penn Treebank tags.
// The caller supplies the normalized sequence and the decompressed dictionaries.
class EnglishTokens {
 public:
  EnglishTokens(std::string_view tokenizer_json, std::string_view frontend_pin,
                std::string_view us_dictionary, std::string_view gb_dictionary);
  bool requires_pos(std::span<const EnglishPart> parts, std::string_view variety) const;
  std::vector<int32_t> encode(std::span<const EnglishPart> parts, std::string_view variety) const;

 private:
  struct Data;
  std::shared_ptr<const Data> data_;
};

}  // namespace mm_pokka

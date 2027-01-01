#pragma once

#include <cstdint>
#include <memory>
#include <cstddef>
#include <string_view>
#include <vector>

struct gguf_context;

namespace mm_pokka {

class EnglishFrontend {
 public:
  // Reads the tokenizer and English assets embedded by the Pokka GGUF converter.
  explicit EnglishFrontend(const gguf_context* metadata);
  // The token lists to speak in turn: one for the whole text, or, when that is more than `max_tokens`, one for each
  // piece of the normalized text. Empty when the text has no English word or number.
  std::vector<std::vector<int32_t>> encode(std::string_view text, std::string_view variety,
                                           std::size_t max_tokens) const;

 private:
  struct Data;
  std::shared_ptr<Data> data_;
};

}  // namespace mm_pokka

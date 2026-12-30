#pragma once

#include <cstdint>
#include <memory>
#include <string_view>
#include <vector>

struct gguf_context;

namespace mm_pokka {

class EnglishFrontend {
 public:
  // Reads the tokenizer and English assets embedded by the Pokka GGUF converter.
  explicit EnglishFrontend(const gguf_context* metadata);
  std::vector<int32_t> encode(std::string_view text, std::string_view variety) const;

 private:
  struct Data;
  std::shared_ptr<Data> data_;
};

}  // namespace mm_pokka

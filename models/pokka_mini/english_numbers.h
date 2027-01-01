#pragma once

#include <cstddef>
#include <string>
#include <string_view>
#include <vector>

namespace mm_pokka {

// Bytes [begin, end) of a text.
struct TextSpan {
  std::size_t begin, end;
};

// Verbalize English number expressions after text cleanup and before lexical lookup. `expansions`, if given, receives
// where in the result each expression was written, in order.
std::string normalize_english_numbers(std::string_view text, bool american,
                                      std::vector<TextSpan>* expansions = nullptr);
std::string clean_english_text(std::string_view text);

}  // namespace mm_pokka

#pragma once

#include <string>
#include <string_view>

namespace mm_pokka {

// Verbalize English number expressions after text cleanup and before lexical lookup.
std::string normalize_english_numbers(std::string_view text, bool american);
std::string clean_english_text(std::string_view text);

}  // namespace mm_pokka

#pragma once

#include "lexicon.h"

#include <string>
#include <string_view>

namespace mm_tiny_voca {

enum class AreaNotation { Superscript, Plain };

struct InlinePronunciation {
  std::string written;
  std::vector<Phone> phones;
};

struct InlineRewrite {
  std::string text;
  std::vector<InlinePronunciation> entries;
};

// Dizione performs the compatibility pass after superscript unit and vulgar
// fraction handling. Date-range rules run before the punctuation pass.
std::string expand_vulgar_fractions(std::string_view text);
std::string expand_area_measurements(std::string_view text, AreaNotation notation);
std::string normalize_text_compatibility(std::string_view text);
std::string expand_day_ranges(std::string_view text);
std::string normalize_text_punctuation(std::string_view text);
InlineRewrite rewrite_inline_pronunciations(std::string_view text);
// Apply the ordered early Dizione passes through inline pronunciation capture.
InlineRewrite rewrite_text_surface(std::string_view text);

}  // namespace mm_tiny_voca

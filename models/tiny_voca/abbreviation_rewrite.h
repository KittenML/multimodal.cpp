#pragma once

#include "word_interpretation.h"
#include "number_rewrite.h"

namespace mm_tiny_voca {

struct Abbreviation {
  std::string context;
  std::string expansion;
};
using Abbreviations = std::map<std::string, Abbreviation, std::less<>>;

// The earlier numeric chat substitution. Reply-only cleanup stays in tokens().
std::u32string rewrite_digit_chat_forms(std::u32string_view text, const ChatWords& chat);

// The contiguous _signs slice after reference-number spelling and before the
// final generic number matcher.
std::u32string rewrite_abbreviations(std::u32string_view text, const Abbreviations& abbreviations,
                                     const NumberDictionary& known);

}  // namespace mm_tiny_voca

#pragma once

#include "word_interpretation.h"

namespace mm_tiny_voca {

using AddressEndings = std::map<std::string, std::string, std::less<>>;

// Dizione's post-inline, pre-number URL, mail and file address substitution.
// Treats every address as offline text and retains phonemizer spelling markers.
std::u32string rewrite_addresses(std::u32string_view text, const AddressEndings& endings, const IsWrittenWord& known);

}  // namespace mm_tiny_voca

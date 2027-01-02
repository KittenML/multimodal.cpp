#pragma once

#include <string>
#include <string_view>

namespace mm_tiny_voca {

// Apply Dizione's ordered currency passes before clock and date rewriting.
std::string rewrite_currency_phrases(std::string_view text);

}  // namespace mm_tiny_voca

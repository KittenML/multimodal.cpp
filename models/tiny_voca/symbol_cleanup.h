#pragma once

#include <string>
#include <string_view>

namespace mm_tiny_voca {

// Ordered Dizione pass after addresses and before comparisons and figures.
std::u32string rewrite_symbol_cleanup(std::u32string_view text);

}  // namespace mm_tiny_voca

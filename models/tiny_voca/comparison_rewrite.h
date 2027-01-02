#pragma once

#include <string>
#include <string_view>

namespace mm_tiny_voca {

std::u32string mark_comparison_copulas(std::u32string_view text);
std::u32string rewrite_early_signs(std::u32string_view text);
std::u32string rewrite_final_signs(std::u32string_view text);

}  // namespace mm_tiny_voca

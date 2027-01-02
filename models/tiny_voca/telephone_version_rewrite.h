#pragma once

#include <string>
#include <string_view>

namespace mm_tiny_voca {

// Dizione's telephone and version substitutions after calendar dates and
// before generic code, slash and grouped identifiers.
std::u32string rewrite_telephone_versions(std::u32string_view text);

}  // namespace mm_tiny_voca

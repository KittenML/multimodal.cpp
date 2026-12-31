#pragma once

#include <algorithm>
#include <cctype>
#include <cstddef>
#include <cstdint>
#include <iterator>
#include <string_view>

namespace vc {

// How many characters UTF-8 text has: the unit of every limit on a text's length.
inline size_t utf8_chars(std::string_view text) {
  return size_t(std::count_if(text.begin(), text.end(), [](char c) { return (c & 0xC0) != 0x80; }));
}

// Models refuse a text without words. Every character counts as a word except ASCII signs and the spaces, punctuation,
// symbols and emoji of these ranges. text is UTF-8.
inline bool has_words(std::string_view text) {
  static constexpr uint32_t kSigns[][2] = {
      {0x80, 0xA9}, {0xAB, 0xB1}, {0xB4, 0xB4}, {0xB6, 0xB8}, {0xBB, 0xBB}, {0xBF, 0xBF}, {0xD7, 0xD7}, {0xF7, 0xF7},
      {0x60C, 0x60C}, {0x61B, 0x61F}, {0x6D4, 0x6D4}, {0x964, 0x965}, {0x2000, 0x20CF}, {0x2190, 0x245F}, {0x2500, 0x2BFF},
      {0x2E00, 0x2E7F}, {0x3000, 0x3004}, {0x3008, 0x3020}, {0x3030, 0x303F}, {0x30FB, 0x30FB}, {0xFE00, 0xFE6F},
      {0xFEFF, 0xFF0F}, {0xFF1A, 0xFF20}, {0xFF3B, 0xFF40}, {0xFF5B, 0xFF65}, {0xFFE0, 0xFFFF}, {0x1F000, 0x1FAFF},
      {0xE0000, 0x10FFFF}};
  for (size_t at = 0; at < text.size();) {  // UTF-8
    const auto lead = static_cast<unsigned char>(text[at++]);
    const int more = lead < 0xC0 ? 0 : lead < 0xE0 ? 1 : lead < 0xF0 ? 2 : 3;
    uint32_t c = more ? lead & (0x3F >> more) : lead;
    for (int i = 0; i < more && at < text.size(); ++i) c = c << 6 | (static_cast<unsigned char>(text[at++]) & 0x3F);
    if (c < 0x80 ? std::isalnum(int(c)) != 0
                 : std::none_of(std::begin(kSigns), std::end(kSigns), [&](const auto& range) { return range[0] <= c && c <= range[1]; }))
      return true;
  }
  return false;
}

}  // namespace vc

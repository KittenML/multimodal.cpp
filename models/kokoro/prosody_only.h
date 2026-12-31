#pragma once

#include <string>
#include <string_view>
#include <vector>

#include "marked_words.h"

namespace mm_kokoro {

// Only the measured prosody marks are classified. Unknown or malformed bytes
// stay on the existing synthesis path. Join first so UTF-8 may span chunks.
inline bool reject_prosody_only(const std::vector<std::string>& chunks, std::string_view text) {
  std::string all;
  for (const auto& c : chunks) all += c;
  bool sign = false;
  for (size_t i = 0; i < all.size();) {
    const unsigned char c = static_cast<unsigned char>(all[i]);
    if (c == '.' || c == '!' || c == '?') { sign = true; ++i; }
    else if (c == ' ' || (c >= '\t' && c <= '\r')) ++i;
    else if (all.compare(i, 3, "\xe2\x80\xa6") == 0 || all.compare(i, 3, "\xe2\x80\x94") == 0) {
      sign = true;
      i += 3;
    } else return false;
  }
  return sign && !next_marked_word(text, 0);
}

}  // namespace mm_kokoro

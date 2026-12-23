// How the segments of a transcript are joined: one rule for the server, the model plugins and the Android library, so that
// streamed text and the finished transcript agree.
#pragma once

#include <cctype>
#include <cstddef>
#include <string_view>

namespace vc {

// What goes between a transcript and its next part: a space, unless one side has it, or the text on either side is
// Chinese or Japanese (U+3000-U+9FFF and the full-width forms), which is written without spaces.
// shortcut: a word that is split between two segments gets a space inside it, until models report where a word starts.
inline const char* joint(std::string_view before, std::string_view next) {
  if (before.empty() || next.empty() || std::isspace(static_cast<unsigned char>(next.front())) ||
      std::isspace(static_cast<unsigned char>(before.back())))
    return "";
  const auto unspaced = [](std::string_view s, size_t i) {
    const auto lead = static_cast<unsigned char>(s[i]);
    return (lead >= 0xe3 && lead <= 0xe9) ||
           (lead == 0xef && i + 1 < s.size() && static_cast<unsigned char>(s[i + 1]) >= 0xbc);
  };
  size_t last = before.size() - 1;
  while (last > 0 && (static_cast<unsigned char>(before[last]) & 0xc0) == 0x80) --last;
  return unspaced(before, last) || unspaced(next, 0) ? "" : " ";
}

}  // namespace vc

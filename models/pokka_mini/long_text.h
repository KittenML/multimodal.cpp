// Text too long for one synthesis is spoken in pieces, and speech that a frame limit cut before its end is an error.
#pragma once

#include <cstddef>
#include <functional>
#include <initializer_list>
#include <span>
#include <string>
#include <string_view>
#include <vector>

namespace mm_pokka {

// The tokens one synthesis takes. The frame limit is 300 (24 s), and numbers, years and money take the most frames
// for each token.
inline constexpr std::size_t kPartTokens = 160;

// Where each piece ends, in `parts` of normalized text (words, spaces and marks). `count(begin, end)` is the number of
// tokens of the parts in that range. A piece has at most `max` of them: it ends after a sentence if that keeps at least
// half of `max`, else after a clause likewise, else at the last space that fits. A single word longer than `max` is one
// piece of its own.
inline std::vector<std::size_t> split_points(std::span<const std::string_view> parts, std::size_t max,
                                             const std::function<std::size_t(std::size_t, std::size_t)>& count) {
  const auto blank = [](std::string_view part) { return part.find_first_not_of(" \t\r\n") == std::string_view::npos; };
  const auto ends_with_any = [](std::string_view part, std::initializer_list<std::string_view> marks) {
    for (const auto mark : marks)
      if (part.ends_with(mark)) return true;
    return false;
  };
  std::vector<std::size_t> ends;
  for (std::size_t begin = 0; begin < parts.size();) {
    if (count(begin, parts.size()) <= max) {
      ends.push_back(parts.size());
      break;
    }
    std::size_t sentence = 0, clause = 0, space = 0, first = 0;
    for (std::size_t end = begin + 1; end < parts.size(); ++end) {
      if (!blank(parts[end])) continue;  // a piece ends only where a space follows: "3.14" and "a,b" stay whole
      if (!first) first = end;
      const auto tokens = count(begin, end);
      if (tokens > max) break;
      space = end;
      if (tokens * 2 < max) continue;
      const auto before = parts[end - 1];
      if (ends_with_any(before, {".", "!", "?", "…", ".\"", "!\"", "?\"", ".”", "!”", "?”"})) sentence = end;
      else if (ends_with_any(before, {",", ";", ":", "—", "–", ")"})) clause = end;
    }
    auto end = sentence ? sentence : clause ? clause : space ? space : first ? first : parts.size();
    ends.push_back(end);
    begin = end;
    while (begin < parts.size() && blank(parts[begin])) ++begin;
  }
  return ends;
}

// The error of speech that stopped at the frame limit before the model ended it, or empty when it is complete.
// `frames` is the number of audio frames made, `end` the frame the model ended its speech at (-1: it did not end it).
inline std::string cut_error(int frames, int end, int limit) {
  if (end >= 0 || frames < limit) return {};
  return "the speech reached the length limit of " + std::to_string(limit) +
         " frames before it ended, so it is not complete; use a shorter text";
}

}  // namespace mm_pokka

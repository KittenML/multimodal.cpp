#pragma once

#include <cstddef>
#include <string_view>
#include <vector>

namespace mm_tiny_voca {

enum class RewrittenTokenKind { SpelledLetters, InlinePronunciation, Word, Number, Hyphen, Other };

struct RewrittenToken {
  RewrittenTokenKind kind;
  std::size_t begin;
  std::size_t end;
  std::u32string_view value;
};

// The offsets and values refer to the caller's Unicode code points, before
// contextual word adjustment. Whitespace is omitted, matching Dizione.
std::vector<RewrittenToken> scan_rewritten_tokens(std::u32string_view text);

}  // namespace mm_tiny_voca

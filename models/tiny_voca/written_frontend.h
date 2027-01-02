#pragma once

#include "lexical_tables.h"

#include <functional>

namespace mm_tiny_voca {

struct WrittenWord {
  std::string_view spelling;
  std::string_view raw;
  bool attach = false;
  bool spell = false;
  std::optional<std::vector<Phone>> inline_phones;
};

using WrittenToken = std::variant<std::string_view, WrittenWord>;
using WordPronunciation = std::function<ClauseUnit(const WrittenWord&, std::size_t, const LexicalPronunciation*)>;
using NamePronunciation = std::function<std::vector<std::vector<Phone>>(std::size_t, std::size_t)>;
using OverridesWord = std::function<bool(std::string_view)>;

// Resolve lexical phrases, then finish normalized words with the supplied
// single-word resolver. It receives the lexical form and input index for
// context. The optional name lookup runs before lexical phrase lookup.
PronunciationTokens pronounce_written_tokens(std::span<const WrittenToken> tokens, const LexicalTables& lexical,
                                            const WordPronunciation& pronounce,
                                            const OverridesWord& overrides = {}, const NamePronunciation& name = {});

}  // namespace mm_tiny_voca

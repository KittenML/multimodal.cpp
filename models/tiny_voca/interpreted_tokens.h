#pragma once

#include "word_interpretation.h"

namespace mm_tiny_voca {

struct RewrittenInline {
  std::string_view spelling;
  std::span<const Phone> phones;
};

using InterpretedToken = std::variant<std::string, InterpretedWord>;

// Interpret a publisher-style rewritten surface with its ordered inline table.
// An inline marker contains code point U+E100 plus its zero-based table index.
std::vector<InterpretedToken> interpret_rewritten_tokens(std::u32string_view text,
                                                        std::span<const RewrittenInline> inlines,
                                                        const ChatWords& chat, const IsWrittenWord& known);

// The returned views borrow tokens; keep the owned tokens alive while using them.
std::vector<WrittenToken> as_written_tokens(std::span<const InterpretedToken> tokens);

}  // namespace mm_tiny_voca

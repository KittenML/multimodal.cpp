#pragma once

#include "written_frontend.h"

#include <map>

namespace mm_tiny_voca {

struct ChatWord {
  std::string expansion;
  bool reply_only = false;
};

using ChatWords = std::map<std::string, ChatWord, std::less<>>;
using IsWrittenWord = std::function<bool(std::string_view)>;

struct WordContext {
  std::string_view previous;
  bool all_caps = false;
  bool following_word = true;
  bool fresh_sentence = false;
};

struct InterpretedWord {
  std::string text;
  std::string raw;
  bool attach = false;
  bool spell = false;
  std::optional<std::vector<Phone>> inline_phones;

  WrittenWord written() const { return {text, raw, attach, spell, inline_phones}; }
};

std::vector<InterpretedWord> expand_chat_word(std::string_view expansion, std::string_view raw);

// Dizione _word_tokens on an ASCII scanned word, after handling a leading quote.
std::vector<InterpretedWord> interpret_word(std::string_view raw, const WordContext& context,
                                           const ChatWords& chat, const IsWrittenWord& known);

}  // namespace mm_tiny_voca

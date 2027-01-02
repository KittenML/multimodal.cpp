#include "rewritten_tokens.h"

#include "../mithi/phone/frontend/pystr.h"

namespace mm_tiny_voca {
namespace {

constexpr char32_t spell_marker = 0xe000, end_marker = 0xe001, inline_marker = 0xe003;

bool is_latin_letter(char32_t character) {
  return (character >= U'A' && character <= U'Z') || (character >= U'a' && character <= U'z');
}

std::size_t spelling_end(std::u32string_view text, std::size_t begin) {
  auto end = begin + 1;
  while (end < text.size() && (is_latin_letter(text[end]) || text[end] == U' ')) ++end;
  return end > begin + 1 && end < text.size() && text[end] == end_marker ? end + 1 : begin;
}

std::size_t word_end(std::u32string_view text, std::size_t begin) {
  auto end = begin + (text[begin] == U'\'' ? 1 : 0);
  if (end >= text.size() || !is_latin_letter(text[end])) return begin;
  while (end < text.size()) {
    while (end < text.size() && is_latin_letter(text[end])) ++end;
    if (end + 1 >= text.size() || text[end] != U'\'' || !is_latin_letter(text[end + 1])) break;
    ++end;
  }
  return end;
}

}  // namespace

std::vector<RewrittenToken> scan_rewritten_tokens(std::u32string_view text) {
  std::vector<RewrittenToken> output;
  for (std::size_t i = 0; i < text.size();) {
    const auto character = text[i];
    if (mfe::isspace(character)) {
      ++i;
      continue;
    }
    RewrittenTokenKind kind = RewrittenTokenKind::Other;
    std::size_t end = i + 1;
    std::size_t delimiters = 0;
    const auto spelled = character == spell_marker ? spelling_end(text, i) : i;
    if (spelled != i) {
      end = spelled;
      kind = RewrittenTokenKind::SpelledLetters;
      delimiters = 1;
    } else if (character == inline_marker && text.size() - i >= 3 && text[i + 1] != U'\n' && text[i + 2] == inline_marker) {
      end = i + 3;
      kind = RewrittenTokenKind::InlinePronunciation;
      delimiters = 1;
    } else if (const auto word = word_end(text, i); word != i) {
      end = word;
      kind = RewrittenTokenKind::Word;
    } else if (mfe::isdecimal(character)) {
      while (end < text.size() && mfe::isdecimal(text[end])) ++end;
      kind = RewrittenTokenKind::Number;
    } else if (character == U'-') {
      kind = RewrittenTokenKind::Hyphen;
    }
    output.push_back({kind, i, end, text.substr(i + delimiters, end - i - 2 * delimiters)});
    i = end;
  }
  return output;
}

}  // namespace mm_tiny_voca

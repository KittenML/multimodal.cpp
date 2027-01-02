#include "interpreted_tokens.h"

#include "numbers.h"
#include "rewritten_tokens.h"
#include "../mithi/phone/frontend/pystr.h"

#include <algorithm>
#include <array>
#include <iterator>
#include <sstream>
#include <stdexcept>

namespace mm_tiny_voca {
namespace {

using Surface = std::u32string_view;
using Text = std::string_view;

bool upper(char32_t c) { return c >= U'A' && c <= U'Z'; }
bool letter(char32_t c) { return upper(c) || (c >= U'a' && c <= U'z'); }
bool contains(Surface set, char32_t c) { return set.find(c) != Surface::npos; }

bool is(Text value, std::initializer_list<Text> values) {
  return std::find(values.begin(), values.end(), value) != values.end();
}

std::string lower(Text text) {
  auto codepoints = mfe::from_utf8(text);
  return mfe::to_utf8(mfe::lower(codepoints));
}

bool all_caps(Surface text) {
  size_t count = 0, caps = 0;
  for (size_t i = 0; i < text.size();) {
    if (!letter(text[i])) {
      ++i;
      continue;
    }
    size_t end = i;
    bool capital = true;
    while (end < text.size() && letter(text[end])) capital = upper(text[end++]) && capital;
    if (end - i >= 2) {
      ++count;
      caps += capital;
    }
    i = end;
  }
  return count >= 3 && static_cast<double>(caps) >= 0.6 * static_cast<double>(count);
}

bool following_word(Surface tail) {
  while (!tail.empty() && mfe::isspace(tail.front())) tail.remove_prefix(1);
  return !tail.empty() && letter(tail.front());
}

bool short_end(Surface tail) {
  while (!tail.empty() && contains(U".!?…,;:—\"')", tail.front())) tail.remove_prefix(1);
  return tail.empty() || mfe::isspace(tail.front());
}

bool reply_end(Surface tail) {
  const auto optional_quote = [](Surface& part) {
    if (!part.empty() && contains(U"\"'", part.front())) part.remove_prefix(1);
  };
  if (tail.starts_with(U'!')) {
    while (tail.starts_with(U'!')) tail.remove_prefix(1);
    optional_quote(tail);
    return std::all_of(tail.begin(), tail.end(), mfe::isspace);
  }
  while (!tail.empty() && contains(U".?…,;—", tail.front())) tail.remove_prefix(1);
  optional_quote(tail);
  return tail.empty() || mfe::isspace(tail.front());
}

bool transparent(const InterpretedToken& token) {
  if (const auto* mark = std::get_if<std::string>(&token)) return is(*mark, {"\"","'","(",")"});
  return false;
}

bool is_reply(const std::vector<InterpretedToken>& tokens, size_t place) {
  std::array<Text, 2> marks;
  for (size_t side = 0; side < marks.size(); ++side) {
    const auto step = side == 0 ? -1 : 1;
    auto index = static_cast<std::ptrdiff_t>(place) + step;
    const auto inside = [&](auto i) { return i >= 0 && static_cast<size_t>(i) < tokens.size(); };
    while (inside(index) && transparent(tokens[index])) index += step;
    if (!inside(index)) continue;
    const auto* mark = std::get_if<std::string>(&tokens[index]);
    if (!mark) return false;
    marks[side] = *mark;
    if (*mark == "," && inside(index + step)) {
      if (const auto* word = std::get_if<InterpretedWord>(&tokens[index + step]);
          word && word->text != "i" && mfe::from_utf8(word->text).size() == 1) return false;
    }
  }
  return marks[0] != "," || marks[1] != ",";
}

bool uniform(Text value) {
  const auto codepoints = mfe::from_utf8(value);
  return !codepoints.empty() && std::all_of(codepoints.begin(), codepoints.end(),
                                           [&](char32_t c) { return c == codepoints.front(); });
}

void short_sounds(std::vector<InterpretedToken>& tokens, std::span<const size_t> candidates) {
  const auto adjacent = [](const auto& token) { return std::holds_alternative<InterpretedWord>(token) || transparent(token); };
  for (const auto place : candidates) {
    size_t first = place, last = place + 1;
    while (first > 0 && adjacent(tokens[first - 1])) --first;
    while (last < tokens.size() && adjacent(tokens[last])) ++last;
    const auto only_sounds = std::all_of(tokens.begin() + first, tokens.begin() + last, [](const auto& token) {
      const auto* word = std::get_if<InterpretedWord>(&token);
      return !word || is(word->text, {"sh","shh","ss","zz","hm","hmm","mm","tsk","psst","pfft","hmph","psh","pssh"}) ||
          (word->inline_phones && uniform(word->text));
    });
    if (only_sounds) {
      auto& word = std::get<InterpretedWord>(tokens[place]);
      word.inline_phones = std::vector<Phone>{{phone_token(Text(word.text).substr(0, 1)), 0}};
    }
  }
}

}  // namespace

std::vector<InterpretedToken> interpret_rewritten_tokens(std::u32string_view text,
                                                        std::span<const RewrittenInline> inlines,
                                                        const ChatWords& chat, const IsWrittenWord& known) {
  const bool caps = all_caps(text);
  bool attach = false, fresh = true;
  std::string previous;
  std::vector<InterpretedToken> out;
  std::vector<size_t> sounds, replies;
  for (const auto& scan : scan_rewritten_tokens(text)) {
    const auto before = scan.begin ? text[scan.begin - 1] : U' ';
    const auto tail = text.substr(scan.end);
    const auto after = tail.empty() ? U'\0' : tail.front();
    std::vector<InterpretedWord> next;
    if (scan.kind == RewrittenTokenKind::Hyphen) {
      attach = !out.empty() && std::holds_alternative<InterpretedWord>(out.back()) &&
               !mfe::isspace(before) && mfe::isalnum(after);
      continue;
    }
    if (scan.kind == RewrittenTokenKind::SpelledLetters) {
      auto raw = mfe::to_utf8(std::u32string(scan.value));
      auto folded = lower(raw);
      std::erase(folded, ' ');
      next.push_back({std::move(folded), std::move(raw), false, true, std::nullopt});
    } else if (scan.kind == RewrittenTokenKind::InlinePronunciation) {
      constexpr char32_t inline_base = 0xe100;
      if (scan.value.front() < inline_base || scan.value.front() - inline_base >= inlines.size()) {
        throw std::invalid_argument("invalid Dizione inline marker");
      }
      const auto& entry = inlines[scan.value.front() - inline_base];
      next.push_back({lower(entry.spelling), std::string(entry.spelling), false, false,
                      std::vector<Phone>(entry.phones.begin(), entry.phones.end())});
    } else if (scan.kind == RewrittenTokenKind::Word) {
      auto raw = mfe::to_utf8(std::u32string(scan.value));
      auto folded = lower(raw);
      if (raw.starts_with('\'')) {
        const bool leading = is(folded, {"'em","'tis","'twas","'til","'cause","'bout","'round","'n"});
        if (!leading) out.emplace_back(std::string("'"));
        if (!leading || !known(folded)) {
          raw.erase(0, 1);
          folded.erase(0, 1);
        }
      }
      next = interpret_word(raw, {previous, caps, following_word(tail), fresh}, chat, known);
      previous = raw;
      if (next.size() == 1 && is(raw, {"Ss","ss","Zz","zz"}) &&
          (mfe::isspace(before) || contains(U"\"'(", before)) && short_end(tail)) sounds.push_back(out.size());
      const auto item = chat.find(folded);
      if (next.size() == 1 && item != chat.end() && item->second.reply_only &&
          (raw.size() > 1 || (raw.front() >= 'a' && raw.front() <= 'z')) &&
          (mfe::isspace(before) || contains(U"\"'", before)) && reply_end(tail)) replies.push_back(out.size());
    } else if (scan.kind == RewrittenTokenKind::Number) {
      std::string digits;
      for (const auto c : scan.value) digits += static_cast<char>('0' + mfe::decimal_value(c));
      const auto raw = mfe::to_utf8(std::u32string(scan.value));
      const auto reading_kind = scan.value.size() > 18 || (scan.value.size() > 1 && scan.value.front() == U'0')
          ? NumberReading::Digits : NumberReading::Cardinal;
      std::istringstream reading(speak_number(digits, reading_kind));
      for (std::string part; reading >> part;) next.push_back({std::move(part), raw, false, false, std::nullopt});
    } else if (contains(U",.?!;:\"'()—…", scan.value.front())) {
      const auto mark = scan.value.front();
      if (!(mark == U'\'' && mfe::isalnum(before) && mfe::isalnum(after))) out.emplace_back(mfe::to_utf8(mark));
      if (contains(U".!?;…", mark)) fresh = true;
      attach = false;
      continue;
    }
    if (!next.empty() && attach) next.front().attach = true;
    for (auto& word : next) out.emplace_back(std::move(word));
    attach = false;
    fresh = fresh && next.empty();
  }
  short_sounds(out, sounds);
  for (auto it = replies.rbegin(); it != replies.rend(); ++it) {
    if (!is_reply(out, *it)) continue;
    const auto& raw = std::get<InterpretedWord>(out[*it]).raw;
    auto expansion = expand_chat_word(chat.at(lower(raw)).expansion, raw);
    const auto position = out.erase(out.begin() + *it);
    out.insert(position, std::make_move_iterator(expansion.begin()), std::make_move_iterator(expansion.end()));
  }
  return out;
}

std::vector<WrittenToken> as_written_tokens(std::span<const InterpretedToken> tokens) {
  std::vector<WrittenToken> out;
  out.reserve(tokens.size());
  for (const auto& token : tokens) {
    if (const auto* mark = std::get_if<std::string>(&token)) out.emplace_back(std::string_view(*mark));
    else out.emplace_back(std::get<InterpretedWord>(token).written());
  }
  return out;
}

}  // namespace mm_tiny_voca

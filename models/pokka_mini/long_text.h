// Text too long for one synthesis is spoken in pieces, and speech that a frame limit cut before its end is an error.
#pragma once

#include "english_numbers.h"
#include "english_tokens.h"

#include <algorithm>
#include <cstddef>
#include <functional>
#include <initializer_list>
#include <limits>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

namespace mm_pokka {

// The tokens one synthesis takes. The frame limit is 300 (24 s), and numbers, years and money take the most frames
// for each token.
inline constexpr std::size_t kPartTokens = 160;

// A word or number that cannot be cut may make a piece half as long again. Past that the model drops speech, and the
// time and memory of a synthesis grow with the square of its length, so the text is refused.
inline constexpr std::size_t kLongestPiece = kPartTokens + kPartTokens / 2;

struct TextTooLong : std::invalid_argument {
  TextTooLong()
      : std::invalid_argument("the input has a word or number too long to speak; break it up with spaces or commas") {}
};

// The bytes of the punctuation mark at `at`, or 0. An apostrophe is part of its word.
inline std::size_t mark_length(std::string_view text, std::size_t at) {
  const auto byte = static_cast<unsigned char>(text[at]);
  if (byte < 0x80) {
    const bool word = byte <= ' ' || byte == '\'' || (byte >= '0' && byte <= '9') || (byte >= 'A' && byte <= 'Z') ||
                      (byte >= 'a' && byte <= 'z') || byte == 0x7f;
    return word ? 0 : 1;
  }
  for (const std::string_view mark : {"…", "—", "–", "。", "、", "，", "．", "；", "：", "！", "？"})
    if (text.substr(at).starts_with(mark)) return mark.size();
  return 0;
}

// The size of a piece against kPartTokens: its tokens, or its characters if those are more. A sound is one token, but
// what the model reads from its spelling (another script, a word it has no sounds for) has far fewer tokens than it
// takes time to say, so a piece also has at most that many characters. A Chinese, Japanese or Korean character is a
// syllable or more, and counts as two and a half.
inline std::size_t piece_size(std::size_t tokens, std::string_view text) {
  std::size_t halves = 0;
  for (const auto ch : text) {
    const auto byte = static_cast<unsigned char>(ch);
    if ((byte & 0xc0) != 0x80) halves += byte >= 0xe3 ? 5 : 2;  // 0xE3 starts U+3000 and up
  }
  return std::max(tokens, halves / 2);
}

// Whether a word of normalized text is a number or a part of one: "five", "eighty-four", "million", "4th".
inline bool number_word(std::string_view word) {
  static constexpr std::string_view kWords[] = {
      "zero",    "one",     "two",       "three",    "four",     "five",    "six",     "seven",   "eight",
      "nine",    "ten",     "eleven",    "twelve",   "thirteen", "fourteen", "fifteen", "sixteen", "seventeen",
      "eighteen", "nineteen", "twenty",  "thirty",   "forty",    "fifty",   "sixty",   "seventy", "eighty",
      "ninety",  "hundred", "thousand",  "million",  "billion",  "trillion", "point",  "oh"};
  const auto digit = [](char ch) { return ch >= '0' && ch <= '9'; };
  const auto letter = [](char ch) { return (ch >= 'a' && ch <= 'z') || (ch >= 'A' && ch <= 'Z'); };
  while (!word.empty() && !letter(word.front()) && !digit(word.front())) word.remove_prefix(1);
  while (!word.empty() && !letter(word.back()) && !digit(word.back())) word.remove_suffix(1);
  if (word.empty()) return false;
  if (std::any_of(word.begin(), word.end(), digit)) return true;
  std::string folded(word);
  for (auto& ch : folded)
    if (ch >= 'A' && ch <= 'Z') ch += 'a' - 'A';
  for (std::string_view rest = folded;;) {
    const auto dash = rest.find('-');
    if (std::find(std::begin(kWords), std::end(kWords), rest.substr(0, dash)) == std::end(kWords)) return false;
    if (dash == std::string_view::npos) return true;
    rest.remove_prefix(dash + 1);
  }
}

// What ends at a cut: a sentence (2), a clause (1) or neither (0). `head` is the text before the cut, `tail` the
// text after it.
inline int boundary_at(std::string_view head, std::string_view tail) {
  const auto ends_with_any = [&](std::initializer_list<std::string_view> marks) {
    for (const auto mark : marks)
      if (head.ends_with(mark)) return true;
    return false;
  };
  bool bracket = false;
  while (ends_with_any({"\"", "'", "]", "”", "’", ")"}) && !head.ends_with("/)")) {  // "/)" ends [word](/IPA/)
    bracket = bracket || head.back() == ')';
    head.remove_suffix(head.ends_with("”") || head.ends_with("’") ? std::string_view("”").size() : 1);
  }
  if (ends_with_any({"!", "?", "…", "。", "！", "？"})) return 2;
  if (head.ends_with('.')) {
    auto first = head.size() - 1;
    const auto letter = [](char ch) { return (ch >= 'a' && ch <= 'z') || (ch >= 'A' && ch <= 'Z'); };
    while (first && letter(head[first - 1])) --first;
    const auto word = head.substr(first, head.size() - 1 - first);
    // "Prof. Lee", "J. Smith" and "e.g. this" do not end a sentence.
    static constexpr std::string_view kTitles[] = {"Mr",  "Mrs", "Ms",   "Dr",  "Prof", "Gen", "Sen", "Jr",
                                                   "Sr",  "Rev", "Capt", "Lt",  "Col",  "Sgt", "Gov", "Mt"};
    const bool title = std::find(std::begin(kTitles), std::end(kTitles), word) != std::end(kTitles);
    const bool small_next = !tail.empty() && tail.front() >= 'a' && tail.front() <= 'z';
    return word.size() == 1 || title || small_next ? 0 : 2;
  }
  if (ends_with_any({",", ";", ":", "—", "–", " -", "、", "，", "；", "："}) || bracket) return 1;
  return 0;
}

// Cuts normalized text, given as its `parts`, into pieces of at most `max`; `count` is the size of some parts. A piece
// ends at a space or after a punctuation mark, and never inside an `expansions` span (what the number reader wrote for
// one number, date, sum or word with digits), a [word](/IPA/) or a <tag>. It ends after a sentence if that keeps at least
// half of `max`, else after a clause likewise, else after either that keeps a quarter, else at the last space that fits,
// one that does not touch a number word before one that does. A mark with no space after it that ends no sentence or
// clause, as in a-b or a/b, is used only when nothing else fits. A word or expansion longer than `max` is one piece of
// its own, and one longer than `longest` is a TextTooLong. A piece that takes a part only in part holds that much of
// its text.
inline std::vector<std::vector<EnglishPart>> split_pieces(
    std::string_view normalized, std::span<const EnglishPart> parts, std::span<const TextSpan> expansions,
    std::size_t max, const std::function<std::size_t(std::span<const EnglishPart>)>& count,
    std::size_t longest = std::numeric_limits<std::size_t>::max()) {
  const auto size = normalized.size();
  const auto blank = [&](std::size_t at) {
    return std::string_view(" \t\r\n").find(normalized[at]) != std::string_view::npos;
  };
  const auto skip_blank = [&](std::size_t at) {
    while (at < size && blank(at)) ++at;
    return at;
  };
  const auto offset = [&](const EnglishPart& part) {
    return static_cast<std::size_t>(part.text.data() - normalized.data());
  };
  // The first part that ends after `at`.
  const auto part_at = [&](std::size_t at) {
    return std::partition_point(parts.begin(), parts.end(),
                                [&](const EnglishPart& part) { return offset(part) + part.text.size() <= at; });
  };
  const auto slice = [&](std::size_t begin, std::size_t end) {
    std::vector<EnglishPart> out;
    for (auto part = part_at(begin); part != parts.end() && offset(*part) < end; ++part) {
      const auto from = std::max(begin, offset(*part)), to = std::min(end, offset(*part) + part->text.size());
      out.push_back({normalized.substr(from, to - from), part->pos});
    }
    return out;
  };
  const auto whole = [&](std::size_t at) {
    const auto expansion = std::partition_point(expansions.begin(), expansions.end(),
                                                [&](const TextSpan& span) { return span.end <= at; });
    if (expansion != expansions.end() && expansion->begin < at) return true;
    const auto part = part_at(at);
    return part != parts.end() && offset(*part) < at &&
           ((part->text.starts_with('[') && part->text.ends_with("/)")) ||
            (part->text.starts_with('<') && part->text.ends_with('>')));
  };
  // A run of punctuation ends at `at` with no space after it: "a,b". Not between two digits: "1,000".
  const auto after_mark = [&](std::size_t at) {
    const auto digit = [&](std::size_t i) { return normalized[i] >= '0' && normalized[i] <= '9'; };
    if (blank(at) || blank(at - 1) || mark_length(normalized, at)) return false;
    if (at >= 2 && digit(at) && digit(at - 2)) return false;
    return mark_length(normalized, at - 1) == 1 || (at >= 3 && mark_length(normalized, at - 3) == 3);
  };
  // The word that ends at `end`, and the one that starts at `begin`.
  const auto word_before = [&](std::size_t end) {
    auto begin = end;
    while (begin && !blank(begin - 1)) --begin;
    return normalized.substr(begin, end - begin);
  };
  const auto word_after = [&](std::size_t begin) {
    auto end = begin;
    while (end < size && !blank(end)) ++end;
    return normalized.substr(begin, end - begin);
  };

  auto last = size;
  while (last && blank(last - 1)) --last;
  std::vector<std::vector<EnglishPart>> pieces;
  for (auto begin = skip_blank(0); begin < last;) {
    // Text that fits needs no place to cut. The size test only spares counting the whole of a very long text each time.
    if (last - begin <= max * 8 && count(slice(begin, last)) <= max) {
      pieces.push_back(slice(begin, last));
      break;
    }
    int best_rank = 0;
    std::size_t best = 0;
    bool over = false;
    for (auto at = begin + 1; at < last && !over; ++at) {
      const bool space = blank(at) && !blank(at - 1);
      if (!(space || after_mark(at)) || whole(at)) continue;
      // Past eight bytes for each token nothing fits, and counting that much text is slow.
      const auto tokens = at - begin > max * 8 ? max + 1 : count(slice(begin, at));
      if (tokens > max) {
        if (!best) best = at;  // one word or expansion longer than `max`
        over = true;
        continue;
      }
      const auto next = space ? skip_blank(at) : at;
      const int boundary = boundary_at(normalized.substr(0, at), normalized.substr(next));
      int rank = 1;
      if (!space && !boundary) {
        rank = 0;
      } else if (boundary && tokens * 2 >= max) {
        rank = 6 + boundary;
      } else if (boundary && tokens * 4 >= max) {
        rank = 4 + boundary;
      } else if (tokens * 4 >= max) {
        rank = 4 - number_word(word_before(at)) - number_word(word_after(next));
      }
      if (rank >= best_rank) best_rank = rank, best = at;
    }
    const auto end = !best || (!over && last - begin <= max * 8 && count(slice(begin, last)) <= max) ? last : best;
    pieces.push_back(slice(begin, end));
    if ((end - begin) / 8 > longest || count(pieces.back()) > longest) throw TextTooLong();
    begin = skip_blank(end);
  }
  return pieces;
}

// The error of speech that stopped at the frame limit before the model ended it, or empty when it is complete.
// `frames` is the number of audio frames made, `end` the frame the model ended its speech at (-1: it did not end it).
inline std::string cut_error(int frames, int end, int limit) {
  if (end >= 0 || frames < limit) return {};
  return "the speech reached the length limit of " + std::to_string(limit) +
         " frames before it ended, so it is not complete; use a shorter text";
}

}  // namespace mm_pokka

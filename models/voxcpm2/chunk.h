// Long text in the parts that VoxCPM2 reads reliably: past a few thousand characters it skips or repeats sentences.
#pragma once
#include <string>
#include <string_view>
#include <vector>

namespace mm_voxcpm2 {
namespace split {

// The code point at `i` and its length in bytes; a broken byte stands for itself.
inline char32_t read(std::string_view text, size_t i, size_t& n) {
  const auto b = static_cast<unsigned char>(text[i]);
  n = b < 0x80 ? 1 : (b & 0xE0) == 0xC0 ? 2 : (b & 0xF0) == 0xE0 ? 3 : (b & 0xF8) == 0xF0 ? 4 : 1;
  if (n > text.size() - i) n = 1;
  char32_t c = n == 1 ? b : b & (0x7F >> n);
  for (size_t k = 1; k < n; ++k) c = (c << 6) | (static_cast<unsigned char>(text[i + k]) & 0x3F);
  return c;
}

// The code point that ends before `i`, 0 at the start.
inline char32_t before(std::string_view text, size_t i) {
  if (!i) return 0;
  size_t at = i - 1, n = 0;
  while (at && (static_cast<unsigned char>(text[at]) & 0xC0) == 0x80) --at;
  return read(text, at, n);
}

inline bool one_of(char32_t c, std::u32string_view set) { return set.find(c) != std::u32string_view::npos; }

inline bool digit(char32_t c) {
  return (c >= '0' && c <= '9') || (c >= 0x0660 && c <= 0x0669) || (c >= 0x06F0 && c <= 0x06F9) ||
         (c >= 0x0966 && c <= 0x096F) || (c >= 0x0E50 && c <= 0x0E59) || (c >= 0x1040 && c <= 0x1049) ||
         (c >= 0x17E0 && c <= 0x17E9) || (c >= 0xFF10 && c <= 0xFF19);
}

// A character that belongs to the one before it: accents, vowel signs and tone marks.
inline bool mark(char32_t c) {
  static constexpr struct { char32_t from, to; } ranges[] = {
      {0x0300, 0x036F}, {0x0591, 0x05C7}, {0x0610, 0x061A}, {0x064B, 0x065F}, {0x0670, 0x0670}, {0x06D6, 0x06ED},
      {0x0900, 0x0903}, {0x093A, 0x094F}, {0x0951, 0x0957}, {0x0962, 0x0963}, {0x0E30, 0x0E3A}, {0x0E45, 0x0E4E},
      {0x0EB0, 0x0EBC}, {0x0EC8, 0x0ECD}, {0x102B, 0x103E}, {0x1056, 0x1059}, {0x105E, 0x1064}, {0x1067, 0x106D},
      {0x1071, 0x1074}, {0x1082, 0x108D}, {0x108F, 0x108F}, {0x109A, 0x109D}, {0x17B4, 0x17D3}, {0x17DD, 0x17DD},
      {0x200C, 0x200D}, {0x3099, 0x309A}, {0xFE00, 0xFE0F}, {0x1F3FB, 0x1F3FF}};
  for (const auto& r : ranges)
    if (c >= r.from && c <= r.to) return true;
  return false;
}

// Whether a part may start at `i`: not between a letter and its marks or a joined consonant, nor inside a number.
inline bool may_cut(std::string_view text, size_t i) {
  size_t n = 0;
  const char32_t next = read(text, i, n), last = before(text, i);
  // viramas and the Khmer coeng join the next consonant; Thai and Lao write some vowels before theirs
  if (mark(next) || one_of(last, U"\u094D\u1039\u17D2\u200D") || (last >= 0x0E40 && last <= 0x0E44) ||
      (last >= 0x0EC0 && last <= 0x0EC4))
    return false;
  const char32_t after = i + n < text.size() ? read(text, i + n, n) : 0;
  if (digit(last) && (digit(next) || (one_of(next, U".,: ") && digit(after)))) return false;
  return !(digit(next) && one_of(last, U".,: ") && digit(before(text, i - 1)));
}

}  // namespace split

// Parts of at most `limit` characters (a Chinese, Japanese or Korean character counts as 3, as it takes about as long
// to say): whole sentences where they fit, else cut at the last clause, else at the last word, else at the limit, and
// never inside a number or between a letter and its marks. 0 = one part.
inline std::vector<std::string> split_text(const std::string& text, size_t limit) {
  using split::one_of;
  std::vector<std::string> parts;
  const auto add = [&parts, &text](size_t from, size_t to) {
    while (from < to && text[from] == ' ') ++from;
    while (to > from && text[to - 1] == ' ') --to;
    if (to > from) parts.push_back(text.substr(from, to - from));
  };
  size_t start = 0, sentence = 0, clause = 0, word = 0, size = 0;  // the last places to cut, of each kind
  for (size_t i = 0; limit && i < text.size();) {
    size_t n = 0;
    const char32_t c = split::read(text, i, n);
    const size_t weight = c >= 0x2E80 ? 3 : 1;
    if (size + weight > limit && i > start) {
      size_t cut = sentence > start ? sentence : clause > start ? clause : word > start ? word : i;
      if (cut == i) {  // no boundary: back to the nearest place that does not break a syllable or a number
        while (cut > start && !split::may_cut(text, cut)) {
          do --cut;
          while (cut > start && (static_cast<unsigned char>(text[cut]) & 0xC0) == 0x80);
        }
        if (cut == start) cut = i;
      }
      add(start, cut);
      start = i = cut;
      size = 0;
      continue;
    }
    size += weight;
    i += n;
    // "3.5" and "12,345" end nothing: the Latin marks need a space or the end of the text behind them
    const auto spaced = [&text](size_t at) { return at == text.size() || text[at] == ' '; };
    if (one_of(c, U".!?;\u2026")) {
      size_t end = i, m = 0;  // behind closing quotes and brackets
      while (end < text.size() && one_of(split::read(text, end, m), U"\"')]}\u201D\u2019\u00BB")) end += m;
      if (spaced(end)) sentence = end;
    } else if (one_of(c, U"\u3002\uFF01\uFF1F\uFF1B\u0964\u0965\u061F\u06D4\u037E\u104B\u17D4\u17D5\u0589\u1362")) {
      sentence = i;  // full stops and question marks that need no space
    } else if ((one_of(c, U",:") && spaced(i)) || one_of(c, U"\u3001\uFF0C\uFF1A\u060C\u061B\u104A\u17D6\u2014")) {
      clause = i;
    } else if (one_of(c, U" \u3000\u200B") &&  // Khmer separates words with a zero width space
               !(split::digit(split::before(text, i - n)) && i < text.size() && split::digit(split::read(text, i, n)))) {
      word = i;
    }
  }
  add(start, text.size());
  return parts;
}

}  // namespace mm_voxcpm2

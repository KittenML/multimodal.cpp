#include "symbol_cleanup.h"

#include "../mithi/phone/frontend/pystr.h"

namespace mm_tiny_voca {
namespace {

using Text = std::u32string_view;
using String = std::u32string;
bool contains(Text text, char32_t ch) { return text.find(ch) != Text::npos; }
bool latin(char32_t ch) { return (ch >= U'A' && ch <= U'Z') || (ch >= U'a' && ch <= U'z'); }
bool ascii_alnum(char32_t ch) { return latin(ch) || (ch >= U'0' && ch <= U'9'); }
bool emoji(char32_t ch) {
  return (ch >= 0x1f000 && ch <= 0x1faff) || (ch >= 0x2600 && ch <= 0x27bf) ||
         (ch >= 0x2190 && ch <= 0x21ff) || (ch >= 0x2b00 && ch <= 0x2bff) ||
         ch == 0xfe0f || ch == 0x200d || ch == 0x20e3;
}

template<class Match>
String substitute(Text text, Match match, Text replacement) {
  String result;
  result.reserve(text.size());
  for (size_t begin = 0; begin < text.size();) {
    const size_t end = match(text, begin);
    if (end > begin) {
      result += replacement;
      begin = end;
    } else {
      result += text[begin++];
    }
  }
  return result;
}

char32_t at(Text text, size_t pos) { return pos < text.size() ? text[pos] : U'\0'; }

template<class Predicate>
size_t run(Text text, size_t pos, Predicate predicate) {
  while (pos < text.size() && predicate(text[pos])) ++pos;
  return pos;
}

size_t characters(Text text, size_t pos, Text allowed) {
  return run(text, pos, [&](char32_t c) { return contains(allowed, c); });
}

template<class Guard>
size_t guarded_run(Text text, size_t first, Text allowed, Guard guard) {
  for (size_t end = characters(text, first, allowed); end > first; --end) {
    if (guard(at(text, end))) return end;
  }
  return 0;
}

size_t emoticon(Text text, size_t start) {
  const auto source = text.substr(start);
  const auto left = start > 0 ? text[start - 1] : U'\0';
  const char32_t first = source.front();
  const auto not_alnum = [](char32_t c) { return !ascii_alnum(c); };
  if (!ascii_alnum(left)) {
    if (contains(U":;=", first)) {
      const auto mouth = start + 1 + contains(U"'^-", at(text, start + 1));
      if (const auto end = guarded_run(text, mouth, U"DPpOo3|/\\*][}{><", not_alnum)) return end;
    }
    if (contains(U")(][", first)) {
      const auto sign = start + 1 + contains(U"-^'", at(text, start + 1));
      if (contains(U":;=", at(text, sign)) && not_alnum(at(text, sign + 1))) return sign + 1;
    }
    if (source.starts_with(U"<3")) {
      if (const auto end = guarded_run(text, start + 1, U"3", not_alnum)) return end;
    }
    for (Text face : {U"</3", U"^_^", U"^^", U"-_-", U"o_o", U"o_O", U"O_o", U"O_O",
                      U">_<", U"T_T", U"\\o/", U":'(", U":')"}) {
      if (source.starts_with(face) && not_alnum(at(text, start + face.size()))) return start + face.size();
    }
  }
  if (contains(U":;", first)) {
    const auto mouth = start + 1 + contains(U"'^-", at(text, start + 1));
    const auto end = characters(text, mouth, U")(");
    if (end > mouth) return end;
  }
  if (first == U'=') {
    const auto mouth = start + 1 + contains(U"'^-", at(text, start + 1));
    const auto end = characters(text, mouth, U")(");
    if (!ascii_alnum(left) && left != U')' && end > mouth) return end;
    if (const auto guarded = guarded_run(text, mouth, U")(", [](char32_t c) {
          return !ascii_alnum(c) && !contains(U"(.$-", c);
        })) return guarded;
  }
  if (source.starts_with(U"<3") && start >= 2 && latin(text[start - 1]) && latin(text[start - 2])) {
    const auto end = characters(text, start + 1, U"3");
    const auto next = at(text, end);
    if (!mfe::isdecimal(next) && !(contains(U".,", next) && mfe::isdecimal(at(text, end + 1)))) return end;
  }
  return 0;
}

size_t arithmetic_rhs(Text text, size_t pos, bool spaced) {
  if (!mfe::isdecimal(at(text, pos))) return 0;
  auto end = run(text, pos, [](char32_t c) { return mfe::isdecimal(c) || contains(U".,", c); });
  if (spaced && mfe::isspace(at(text, end))) ++end;
  return at(text, end) == U'=' ? end : 0;
}

String compact_minus(Text text) {
  String result;
  result.reserve(text.size());
  for (size_t begin = 0; begin < text.size();) {
    const auto left = begin ? text[begin - 1] : U'\0';
    if (mfe::isdecimal(text[begin]) && !mfe::isdecimal(left) && !contains(U".,/-", left)) {
      const auto dash = run(text, begin, [](char32_t c) { return mfe::isdecimal(c) || contains(U".,", c); });
      if (at(text, dash) == U'-' && arithmetic_rhs(text, dash + 1, false)) {
        result += text.substr(begin, dash - begin);
        result += U" minus ";
        begin = dash + 1;
        continue;
      }
    }
    result += text[begin++];
  }
  return result;
}

String slash(Text text, Text form, Text replacement, bool allow_space_only) {
  return substitute(text, [&](Text value, size_t begin) -> size_t {
    if (begin > 0 && mfe::isword(value[begin - 1])) return 0;
    for (size_t off = 0; off < form.size(); ++off) {
      auto c = at(value, begin + off);
      if (c >= U'A' && c <= U'Z') c += U'a' - U'A';
      if (c != form[off]) return 0;
    }
    const auto end = begin + form.size();
    const bool allowed = allow_space_only ? end == value.size() || mfe::isspace(at(value, end))
                                          : !mfe::isword(at(value, end));
    return allowed ? end : 0;
  }, replacement);
}

}  // namespace

std::u32string rewrite_symbol_cleanup(std::u32string_view text) {
  auto result = substitute(text, [](Text s, size_t i) { return s[i] == U'→' ? i + 1 : i; }, U" to ");
  result = substitute(result, [](Text s, size_t i) { return run(s, i, emoji); }, U" ");
  result = substitute(result, emoticon, U" ");
  result = substitute(result, [](Text s, size_t i) {
    const auto end = characters(s, i, U".");
    return end - i >= 3 ? end : i;
  }, U"…");
  result = substitute(result, [](Text s, size_t i) {
    return i > 0 && mfe::isdecimal(s[i - 1]) && mfe::isspace(s[i]) && at(s, i + 1) == U'-' &&
           mfe::isspace(at(s, i + 2)) && arithmetic_rhs(s, i + 3, true) ? i + 3 : i;
  }, U" minus ");
  result = compact_minus(result);
  result = substitute(result, [](Text s, size_t i) {
    if (s[i] == U'-' && at(s, i + 1) == U'-') return characters(s, i, U"-");
    return mfe::isspace(s[i]) && at(s, i + 1) == U'-' && mfe::isspace(at(s, i + 2)) ? i + 3 : i;
  }, U"—");
  result = slash(result, U"w/o", U" without ", false);
  result = slash(result, U"w/", U" with ", true);
  result = slash(result, U"n/a", U" not applicable ", false);
  return substitute(result, [](Text s, size_t i) { return s.substr(i).starts_with(U"'n'") ? i + 3 : i; }, U" 'n ");
}

}  // namespace mm_tiny_voca

#include "text.h"

#include <algorithm>
#include <array>
#include <stdexcept>
#include <string>
#include <utility>

namespace mm_supertonic3 {
namespace {

using namespace std::literals;

constexpr std::array kLanguages{
    "en"sv, "ko"sv, "ja"sv, "ar"sv, "bg"sv, "cs"sv, "da"sv, "de"sv, "el"sv, "es"sv, "et"sv,
    "fi"sv, "fr"sv, "hi"sv, "hr"sv, "hu"sv, "id"sv, "it"sv, "lt"sv, "lv"sv, "nl"sv, "pl"sv,
    "pt"sv, "ro"sv, "ru"sv, "sk"sv, "sl"sv, "sv"sv, "tr"sv, "uk"sv, "vi"sv, "na"sv,
};

bool whitespace(char32_t ch) {
  return (ch >= 0x09 && ch <= 0x0d) || (ch >= 0x1c && ch <= 0x20) || ch == 0x85 || ch == 0xa0 ||
         ch == 0x1680 || (ch >= 0x2000 && ch <= 0x200a) || ch == 0x2028 || ch == 0x2029 ||
         ch == 0x202f || ch == 0x205f || ch == 0x3000;
}

std::u32string decode_utf8(std::string_view input) {
  std::u32string result;
  result.reserve(input.size());
  std::size_t pos = 0;
  while (pos < input.size()) {
    const auto lead = static_cast<unsigned char>(input[pos++]);
    if (lead < 0x80) {
      result.push_back(lead);
      continue;
    }

    int continuation = 0;
    char32_t value = 0;
    char32_t minimum = 0;
    if (lead >= 0xc2 && lead <= 0xdf) {
      continuation = 1;
      value = lead & 0x1f;
      minimum = 0x80;
    } else if (lead >= 0xe0 && lead <= 0xef) {
      continuation = 2;
      value = lead & 0x0f;
      minimum = 0x800;
    } else if (lead >= 0xf0 && lead <= 0xf4) {
      continuation = 3;
      value = lead & 0x07;
      minimum = 0x10000;
    } else {
      throw std::invalid_argument("invalid UTF-8 in Supertonic text");
    }
    for (int i = 0; i < continuation; ++i) {
      if (pos == input.size()) throw std::invalid_argument("truncated UTF-8 in Supertonic text");
      const auto next = static_cast<unsigned char>(input[pos++]);
      if ((next & 0xc0) != 0x80) throw std::invalid_argument("invalid UTF-8 in Supertonic text");
      value = (value << 6) | (next & 0x3f);
    }
    if (value < minimum || value > 0x10ffff || (value >= 0xd800 && value <= 0xdfff)) {
      throw std::invalid_argument("invalid Unicode scalar in Supertonic text");
    }
    result.push_back(value);
  }
  return result;
}

std::u32string decompose(const TextTables& tables, std::u32string_view input) {
  std::u32string result;
  for (const auto ch : input) {
    const auto found = std::ranges::lower_bound(tables.decompositions, static_cast<int32_t>(ch), {},
                                               &UnicodeDecomposition::codepoint);
    if (found == tables.decompositions.end() || found->codepoint != static_cast<int32_t>(ch)) {
      result.push_back(ch);
      continue;
    }
    if (found->offset < 0 || found->length < 1 ||
        static_cast<std::size_t>(found->offset) > tables.decomposed_chars.size() ||
        static_cast<std::size_t>(found->length) > tables.decomposed_chars.size() - found->offset) {
      throw std::runtime_error("invalid Supertonic Unicode decomposition");
    }
    const auto replacement = tables.decomposed_chars.subspan(found->offset, found->length);
    result.append(replacement.begin(), replacement.end());
  }

  // NFKD independently decomposes each scalar, then orders combining marks by
  // class across scalar boundaries while keeping ties in their original order.
  auto combining_class = [&](char32_t ch) {
    const auto match = std::ranges::lower_bound(tables.combining_classes, static_cast<int32_t>(ch), {},
                                               &CombiningClass::codepoint);
    return match != tables.combining_classes.end() && match->codepoint == static_cast<int32_t>(ch) ? match->value : 0;
  };
  auto first_mark = result.begin();
  while (first_mark != result.end()) {
    if (combining_class(*first_mark) == 0) {
      ++first_mark;
      continue;
    }
    const auto end = std::find_if(first_mark, result.end(), [&](char32_t ch) { return combining_class(ch) == 0; });
    std::stable_sort(first_mark, end, [&](char32_t lhs, char32_t rhs) {
      return combining_class(lhs) < combining_class(rhs);
    });
    first_mark = end;
  }
  return result;
}

bool suppressed(char32_t ch) {
  constexpr std::array ranges{
      std::pair{0x1f1e6u, 0x1f1ffu}, std::pair{0x1f300u, 0x1f64fu}, std::pair{0x1f680u, 0x1f6ffu},
      std::pair{0x1f700u, 0x1f77fu}, std::pair{0x1f780u, 0x1f7ffu}, std::pair{0x1f800u, 0x1f8ffu},
      std::pair{0x1f900u, 0x1f9ffu}, std::pair{0x1fa00u, 0x1fa6fu}, std::pair{0x1fa70u, 0x1faffu},
      std::pair{0x2600u, 0x26ffu}, std::pair{0x2700u, 0x27bfu},
  };
  return U"♥☆♡©\\"sv.find(ch) != std::u32string_view::npos ||
         std::ranges::any_of(ranges, [&](auto range) { return ch >= range.first && ch <= range.second; });
}

char32_t replacement(char32_t ch) {
  if (U"–‑—"sv.find(ch) != std::u32string_view::npos) return U'-';
  if (U"“”"sv.find(ch) != std::u32string_view::npos) return U'"';
  if (U"‘’´`"sv.find(ch) != std::u32string_view::npos) return U'\'';
  if (U"¯_[]|/#→←"sv.find(ch) != std::u32string_view::npos) return U' ';
  return ch;
}

void replace_all(std::u32string& text, std::u32string_view pattern, std::u32string_view replacement) {
  for (std::size_t pos = 0; (pos = text.find(pattern, pos)) != std::u32string::npos; pos += replacement.size()) {
    text.replace(pos, pattern.size(), replacement);
  }
}

std::u32string normalize(const TextTables& tables, std::u32string_view input) {
  auto text = decompose(tables, input);
  std::erase_if(text, suppressed);
  std::ranges::transform(text, text.begin(), replacement);
  replace_all(text, U"@", U" at ");
  replace_all(text, U"e.g.,", U"for example, ");
  replace_all(text, U"i.e.,", U"that is, ");
  for (const auto mark : U",.!?;:'"sv) {
    const char32_t pattern[] = {U' ', mark};
    replace_all(text, {pattern, 2}, {&mark, 1});
  }

  std::u32string result;
  bool pending_space = false;
  for (const auto ch : text) {
    if (whitespace(ch)) {
      pending_space = !result.empty();
      continue;
    }
    if (pending_space) result.push_back(U' ');
    pending_space = false;
    if (!result.empty() && result.back() == ch && (ch == U'"' || ch == U'\'')) continue;
    result.push_back(ch);
  }
  constexpr auto punctuation = U".!?;:,'\")]}…。」』】〉》›»"sv;
  if (result.empty() || punctuation.find(result.back()) == std::u32string_view::npos) result.push_back(U'.');
  return result;
}

std::vector<int32_t> encode(const TextTables& tables, std::u32string_view text, std::string_view language) {
  if (language.empty()) language = "na";
  if (std::ranges::find(kLanguages, language) == kLanguages.end()) {
    throw std::invalid_argument("unsupported Supertonic language");
  }
  if (text.empty() || std::ranges::all_of(text, whitespace)) throw std::invalid_argument("empty Supertonic text");
  const auto normalized = normalize(tables, text);
  std::vector<int32_t> tokens;
  tokens.reserve(normalized.size() + 2 * language.size() + 5);
  const auto append = [&](char32_t ch) {
    if (ch >= tables.vocabulary.size() || tables.vocabulary[ch] < 0 || tables.vocabulary[ch] >= 8322) {
      throw std::invalid_argument("text contains a character outside the Supertonic vocabulary");
    }
    tokens.push_back(tables.vocabulary[ch]);
  };
  const auto tag = [&](bool closing) {
    append(U'<');
    if (closing) append(U'/');
    for (const char ch : language) append(static_cast<unsigned char>(ch));
    append(U'>');
  };
  tag(false);
  std::ranges::for_each(normalized, append);
  tag(true);
  return tokens;
}

bool digit(char32_t ch) {
  constexpr std::array zeroes{U'0', U'٠', U'۰', U'०', U'０'};
  return std::ranges::any_of(zeroes, [&](char32_t zero) { return ch >= zero && ch <= zero + 9; });
}

bool numeric_boundary(std::u32string_view text, std::size_t at) {
  std::size_t before = at;
  std::size_t after = at;
  while (before > 0 && whitespace(text[before - 1])) --before;
  while (after < text.size() && whitespace(text[after])) ++after;
  if (before && U".,:'٫٬"sv.find(text[before - 1]) != std::u32string_view::npos) --before;
  return before > 0 && after < text.size() && digit(text[before - 1]) && digit(text[after]);
}

bool ends_sentence(std::u32string_view text) {
  if (text.empty()) return false;
  if (U"!?。？！"sv.find(text.back()) != std::u32string_view::npos) return true;
  if (text.back() != U'.') return false;
  constexpr std::array abbreviations{
      U"Mr."sv, U"Mrs."sv, U"Ms."sv, U"Dr."sv, U"Prof."sv, U"Sr."sv, U"Jr."sv, U"Ph.D."sv,
      U"etc."sv, U"e.g."sv, U"i.e."sv, U"vs."sv, U"Inc."sv, U"Ltd."sv, U"Co."sv, U"Corp."sv,
      U"St."sv, U"Ave."sv, U"Blvd."sv,
  };
  const auto last_space = text.find_last_of(U" \t\r\n");
  const auto word = text.substr(last_space == text.npos ? 0 : last_space + 1);
  if (word.size() == 2 && word[0] >= U'A' && word[0] <= U'Z') return false;
  return std::ranges::find(abbreviations, word) == abbreviations.end();
}

}  // namespace

std::vector<int32_t> encode_text(const TextTables& tables, std::string_view utf8, std::string_view language) {
  return encode(tables, decode_utf8(utf8), language);
}

std::vector<std::vector<int32_t>> encode_chunks(const TextTables& tables, std::string_view utf8,
                                                std::string_view language, std::size_t max_characters) {
  const std::u32string text = decode_utf8(utf8);
  if (text.size() > 100000 || max_characters < 10 || max_characters > 1000) {
    throw std::invalid_argument("invalid Supertonic text or chunk length");
  }
  std::vector<std::vector<int32_t>> chunks;
  for (std::size_t begin = 0; begin < text.size();) {
    if (whitespace(text[begin])) {
      ++begin;
      continue;
    }
    std::size_t sentence = 0, clause = 0, word = 0;
    std::size_t end = std::min(text.size(), begin + max_characters);
    for (std::size_t i = begin + 1; i <= end && i < text.size(); ++i) {
      const bool after_cjk_sentence = U"。？！"sv.find(text[i - 1]) != std::u32string_view::npos;
      if ((!whitespace(text[i]) && !after_cjk_sentence) || whitespace(text[i - 1]) || numeric_boundary(text, i)) continue;
      const auto head = std::u32string_view(text).substr(begin, i - begin);
      word = i;
      if (ends_sentence(head)) sentence = i;
      else if (U",;:，；：、"sv.find(head.back()) != std::u32string_view::npos) clause = i;
    }
    if (end < text.size() && (!whitespace(text[end]) || numeric_boundary(text, end))) {
      const auto cut = sentence ? sentence : clause ? clause : word;
      if (cut > begin) end = cut;
      else {
        while (end < text.size() && (!whitespace(text[end]) || numeric_boundary(text, end))) ++end;
        if (end - begin > 1000) throw std::invalid_argument("Supertonic input contains an oversized word");
      }
    } else if (end < text.size() && sentence > begin) {
      end = sentence;
    }
    chunks.push_back(encode(tables, std::u32string_view(text).substr(begin, end - begin), language));
    begin = end;
  }
  if (chunks.empty()) throw std::invalid_argument("empty Supertonic text");
  return chunks;
}

}  // namespace mm_supertonic3

#include "text_surface.h"

#include "../mithi/phone/frontend/pystr.h"
#include "g2p_convert.h"
#include "numbers.h"

#include <algorithm>
#include <array>
#include <stdexcept>
#include <utility>

namespace mm_tiny_voca {
namespace {

using namespace std::string_view_literals;

struct Fraction {
  char32_t symbol;
  unsigned numerator;
  unsigned denominator;
};

constexpr std::array fractions{
    Fraction{U'½', 1, 2}, Fraction{U'⅓', 1, 3}, Fraction{U'⅔', 2, 3}, Fraction{U'¼', 1, 4}, Fraction{U'¾', 3, 4},
    Fraction{U'⅕', 1, 5}, Fraction{U'⅖', 2, 5}, Fraction{U'⅗', 3, 5}, Fraction{U'⅘', 4, 5}, Fraction{U'⅙', 1, 6},
    Fraction{U'⅚', 5, 6}, Fraction{U'⅐', 1, 7}, Fraction{U'⅛', 1, 8}, Fraction{U'⅜', 3, 8}, Fraction{U'⅝', 5, 8},
    Fraction{U'⅞', 7, 8}, Fraction{U'⅑', 1, 9}, Fraction{U'⅒', 1, 10},
};

bool ascii_text(std::string_view text) {
  return std::all_of(text.begin(), text.end(), [](unsigned char character) { return character < 128; });
}

bool ascii_letter(char32_t c) {
  return (c >= U'A' && c <= U'Z') || (c >= U'a' && c <= U'z');
}

bool numeric_prefix(char32_t character) {
  return mfe::isdecimal(character) || character == U'.' || character == U',' || character == U'/';
}

std::string decimal_ascii(std::u32string_view input) {
  std::string result;
  result.reserve(input.size());
  for (const auto character : input) {
    const auto digit = mfe::decimal_value(character);
    result += digit >= 0 ? static_cast<char>('0' + digit) : static_cast<char>(character);
  }
  return result;
}

std::string mixed_fraction(const Fraction& fraction, std::u32string_view whole) {
  const auto number = speak_number(decimal_ascii(whole), NumberReading::Cardinal);
  auto unit = fraction.denominator == 2 ? std::string("half") : fraction.denominator == 4 ? std::string("quarter") :
      speak_number(std::to_string(fraction.denominator), NumberReading::Ordinal);
  if (fraction.numerator != 1) {
    if (fraction.denominator == 2) unit = "halves";
    else unit += 's';
    return number + " and " + speak_number(std::to_string(fraction.numerator), NumberReading::Cardinal) + ' ' + unit;
  }
  const bool vowel = std::string_view("aeiou").find(unit.front()) != std::string_view::npos;
  return number + (vowel ? " and an " : " and a ") + unit;
}

struct Unit {
  std::u32string_view code;
  std::string_view single;
  std::string_view plural;
  bool plain;
};

constexpr std::array area_units{
    Unit{U"km", "kilometer", "kilometers", true}, Unit{U"cm", "centimeter", "centimeters", true},
    Unit{U"mm", "millimeter", "millimeters", true}, Unit{U"m", "meter", "meters", true},
    Unit{U"ft", "foot", "feet", true}, Unit{U"mi", "mile", "miles", false},
    Unit{U"yd", "yard", "yards", false}, Unit{U"in", "inch", "inches", false},
};

std::size_t quantity_end(std::u32string_view text, std::size_t begin) {
  auto end = begin + 1;
  while (end < text.size() && (mfe::isdecimal(text[end]) || text[end] == U',')) ++end;
  if (end + 1 < text.size() && text[end] == U'.' && mfe::isdecimal(text[end + 1])) {
    ++end;
    while (end < text.size() && mfe::isdecimal(text[end])) ++end;
  }
  return end;
}

std::string area_description(std::u32string_view quantity, const Unit& unit, bool square) {
  const auto comma = quantity.find(U',');
  const bool comma_decimal = comma != std::u32string_view::npos && quantity.size() - comma <= 3 &&
      comma + 1 < quantity.size() && quantity.find_first_of(U".,", comma + 1) == std::u32string_view::npos;
  auto value = decimal_ascii(quantity);
  if (comma_decimal) value[comma] = '.';
  const bool single = quantity == U"1" || quantity == U"1.0" || quantity == U"1,0";
  const auto selected = quantity.size() <= 18 && quantity.front() != U'0' && value.front() == '0' &&
                       value.find_first_of(".,") == std::string::npos ? NumberReading::Cardinal : NumberReading::NumberWords;
  return speak_number(value, selected) + (square ? " square " : " cubic ") + std::string(single ? unit.single : unit.plural);
}

mfe::U32 latin_letter(char32_t letter) {
  if (letter < 128 || !mfe::isalpha(letter)) return mfe::U32(1, letter);
  constexpr std::array alternate{
      std::pair{U'ß', U"ss"sv}, std::pair{U'æ', U"ae"sv}, std::pair{U'Æ', U"Ae"sv}, std::pair{U'œ', U"oe"sv},
      std::pair{U'Œ', U"Oe"sv}, std::pair{U'ø', U"o"sv}, std::pair{U'Ø', U"O"sv}, std::pair{U'đ', U"d"sv},
      std::pair{U'ł', U"l"sv}, std::pair{U'Ł', U"L"sv},
  };
  const auto mapped = std::find_if(alternate.begin(), alternate.end(), [&](const auto& row) { return row.first == letter; });
  if (mapped != alternate.end()) return mfe::U32(mapped->second);
  auto decomposed = mfe::nfkd(mfe::U32(1, letter));
  std::erase_if(decomposed, [](char32_t character) { return mfe::combining(character) != 0; });
  return !decomposed.empty() && std::all_of(decomposed.begin(), decomposed.end(), ascii_letter)
             ? decomposed : mfe::U32(1, letter);
}

bool replace_accented_word(mfe::U32& output, std::u32string_view word) {
  if (std::none_of(word.begin(), word.end(), [](char32_t letter) { return letter >= 128; })) return false;
  constexpr std::array pronunciations{
      std::pair{U"résumé"sv, U"R EH1 Z AH0 M EY2"sv}, std::pair{U"resumé"sv, U"R EH1 Z AH0 M EY2"sv},
      std::pair{U"exposé"sv, U"EH2 K S P OW0 Z EY1"sv}, std::pair{U"rosé"sv, U"R OW0 Z EY1"sv},
      std::pair{U"pâté"sv, U"P AA0 T EY1"sv}, std::pair{U"maté"sv, U"M AA1 T EY2"sv},
      std::pair{U"saké"sv, U"S AA1 K EY2"sv}, std::pair{U"lamé"sv, U"L AA0 M EY1"sv},
  };
  const auto lower = mfe::lower(mfe::U32(word));
  const bool plural = lower.ends_with(U's');
  const auto key = std::u32string_view(lower).substr(0, lower.size() - static_cast<std::size_t>(plural));
  const auto match = std::find_if(pronunciations.begin(), pronunciations.end(), [&](const auto& row) { return row.first == key; });
  if (match == pronunciations.end()) return false;
  output += U'{';
  output += match->second;
  if (plural) output += U" Z";
  output += U'}';
  return true;
}

void append_folded_words(mfe::U32& output, const mfe::U32& text) {
  const std::u32string_view all(text);
  for (std::size_t begin = 0; begin < text.size();) {
    auto end = begin + 1;
    if (mfe::isword(text[begin])) {
      while (end < text.size() && mfe::isword(text[end])) ++end;
      if (replace_accented_word(output, all.substr(begin, end - begin))) {
        begin = end;
        continue;
      }
    }
    for (std::size_t i = begin; i < end; ++i) {
      const auto letter = text[i];
      if (letter == U'–' && i != 0 && i + 1 < text.size() && mfe::isdecimal(text[i - 1]) && mfe::isdecimal(text[i + 1])) {
        output += U'-';
      } else {
        output += latin_letter(letter);
      }
    }
    begin = end;
  }
}

std::u32string_view day_or_month(std::u32string_view word) {
  constexpr std::array full{U"Monday"sv, U"Tuesday"sv, U"Wednesday"sv, U"Thursday"sv, U"Friday"sv, U"Saturday"sv,
      U"Sunday"sv, U"January"sv, U"February"sv, U"March"sv, U"April"sv, U"May"sv, U"June"sv, U"July"sv,
      U"August"sv, U"September"sv, U"October"sv, U"November"sv, U"December"sv};
  if (std::find(full.begin(), full.end(), word) != full.end()) return word;
  constexpr std::array shortened{
      std::pair{U"Mon"sv, U"Monday"sv}, std::pair{U"Tue"sv, U"Tuesday"sv}, std::pair{U"Tues"sv, U"Tuesday"sv},
      std::pair{U"Wed"sv, U"Wednesday"sv}, std::pair{U"Thu"sv, U"Thursday"sv}, std::pair{U"Thur"sv, U"Thursday"sv},
      std::pair{U"Thurs"sv, U"Thursday"sv}, std::pair{U"Fri"sv, U"Friday"sv}, std::pair{U"Sat"sv, U"Saturday"sv},
      std::pair{U"Sun"sv, U"Sunday"sv}, std::pair{U"Jan"sv, U"January"sv}, std::pair{U"Feb"sv, U"February"sv},
      std::pair{U"Mar"sv, U"March"sv}, std::pair{U"Apr"sv, U"April"sv}, std::pair{U"Jun"sv, U"June"sv},
      std::pair{U"Jul"sv, U"July"sv}, std::pair{U"Aug"sv, U"August"sv}, std::pair{U"Sept"sv, U"September"sv},
      std::pair{U"Sep"sv, U"September"sv}, std::pair{U"Oct"sv, U"October"sv}, std::pair{U"Nov"sv, U"November"sv},
      std::pair{U"Dec"sv, U"December"sv},
  };
  const auto found = std::find_if(shortened.begin(), shortened.end(), [&](const auto& row) { return word == row.first; });
  return found == shortened.end() ? std::u32string_view{} : found->second;
}

std::size_t date_name_end(std::u32string_view text, std::size_t start) {
  std::size_t end = start;
  while (end < text.size() && ascii_letter(text[end])) ++end;
  return end == text.size() || !mfe::isword(text[end]) ? end : start;
}

bool sentence_after_period(std::u32string_view trailing) {
  std::size_t start = 0;
  while (start < trailing.size() && mfe::isspace(trailing[start])) ++start;
  if (start == trailing.size()) return true;
  if (!mfe::isupper_c(trailing[start])) return false;
  auto end = start;
  while (end < trailing.size() && (ascii_letter(trailing[end]) || trailing[end] == U'\'')) ++end;
  const auto lower = mfe::lower(mfe::U32(trailing.substr(start, end - start)));
  constexpr std::array starters{U"the"sv, U"he"sv, U"she"sv, U"it"sv, U"i"sv, U"we"sv, U"they"sv, U"this"sv, U"that"sv,
      U"there"sv, U"but"sv, U"and"sv, U"in"sv, U"on"sv, U"at"sv, U"a"sv, U"an"sv, U"if"sv, U"when"sv, U"what"sv, U"why"sv,
      U"how"sv, U"who"sv, U"my"sv, U"our"sv, U"you"sv, U"then"sv, U"so"sv, U"now"sv, U"after"sv, U"before"sv, U"however"sv};
  return std::find(starters.begin(), starters.end(), lower) != starters.end();
}

}  // namespace

std::string expand_vulgar_fractions(std::string_view text) {
  if (ascii_text(text)) return std::string(text);
  const auto unicode = mfe::from_utf8(text);
  const std::u32string_view all(unicode);
  mfe::U32 output;
  output.reserve(unicode.size());
  std::size_t previous = 0;
  for (std::size_t i = 0; i < unicode.size(); ++i) {
    const auto fraction = std::find_if(fractions.begin(), fractions.end(), [&](const auto& row) { return row.symbol == unicode[i]; });
    if (fraction == fractions.end()) continue;
    auto end = i;
    if (end > previous && mfe::isspace(unicode[end - 1])) --end;
    auto begin = end;
    while (begin > previous && mfe::isdecimal(unicode[begin - 1])) --begin;
    if (begin < end && (begin == 0 || !numeric_prefix(unicode[begin - 1]))) {
      output += all.substr(previous, begin - previous);
      output += U' ';
      output += mfe::from_utf8(mixed_fraction(*fraction, all.substr(begin, end - begin)));
    } else {
      if (i > 0 && numeric_prefix(unicode[i - 1])) continue;
      output += all.substr(previous, i - previous);
      output += U' ';
      output += mfe::from_utf8(std::to_string(fraction->numerator) + '/' + std::to_string(fraction->denominator));
    }
    output += U' ';
    previous = i + 1;
  }
  output += all.substr(previous);
  return mfe::to_utf8(output);
}

std::string expand_area_measurements(std::string_view text, AreaNotation notation) {
  if (notation == AreaNotation::Superscript && ascii_text(text)) return std::string(text);
  const auto unicode = mfe::from_utf8(text);
  const std::u32string_view all(unicode);
  const bool plain = notation == AreaNotation::Plain;
  const auto square = plain ? U'2' : U'²';
  const auto cubic = plain ? U'3' : U'³';
  mfe::U32 output;
  output.reserve(unicode.size());
  for (std::size_t i = 0; i < all.size();) {
    if (!mfe::isdecimal(all[i]) || (i > 0 && (mfe::isword(all[i - 1]) || all[i - 1] == U'.'))) {
      output += all[i++];
      continue;
    }
    const auto end = quantity_end(all, i);
    const auto unit_start = end + (end < all.size() && mfe::isspace(all[end]) ? 1 : 0);
    const auto unit = std::find_if(area_units.begin(), area_units.end(), [&](const Unit& name) {
      const auto exponent = unit_start + name.code.size();
      return (!plain || name.plain) && exponent < all.size() && all.substr(unit_start).starts_with(name.code) &&
             (all[exponent] == square || all[exponent] == cubic) &&
             (!plain || exponent + 1 == all.size() || !mfe::isword(all[exponent + 1]));
    });
    if (unit == area_units.end()) {
      output += all[i++];
      continue;
    }
    const auto exponent = unit_start + unit->code.size();
    output += U' ';
    output += mfe::from_utf8(area_description(all.substr(i, end - i), *unit, all[exponent] == square));
    output += U' ';
    i = exponent + 1;
  }
  return mfe::to_utf8(output);
}

std::string normalize_text_compatibility(std::string_view text) {
  if (ascii_text(text)) return std::string(text);
  auto unicode = mfe::from_utf8(text);
  unicode = mfe::replace(unicode, U"²", U" squared ");
  unicode = mfe::replace(unicode, U"³", U" cubed ");
  unicode = mfe::nfkc(unicode);
  unicode = mfe::replace(unicode, U"⁄", U"/");
  unicode = mfe::replace(unicode, U"−", U" minus ");
  mfe::U32 output;
  output.reserve(unicode.size());
  append_folded_words(output, unicode);
  return mfe::to_utf8(output);
}

std::string expand_day_ranges(std::string_view text) {
  if (text.find('-') == std::string_view::npos && text.find("–") == std::string_view::npos) return std::string(text);
  const auto decoded = mfe::from_utf8(text);
  const std::u32string_view all(decoded);
  mfe::U32 output;
  output.reserve(all.size());
  for (std::size_t i = 0; i < all.size();) {
    if (i > 0 && mfe::isword(all[i - 1])) {
      output += all[i++];
      continue;
    }
    auto separator = date_name_end(all, i);
    const auto left = day_or_month(all.substr(i, separator - i));
    if (!left.empty()) {
      if (separator < all.size() && all[separator] == U'.') ++separator;
      if (separator < all.size() && mfe::isspace(all[separator])) ++separator;
      if (separator < all.size() && (all[separator] == U'-' || all[separator] == U'–')) {
        auto next = separator + 1;
        if (next < all.size() && mfe::isspace(all[next])) ++next;
        auto end = date_name_end(all, next);
        const auto right = day_or_month(all.substr(next, end - next));
        if (!right.empty()) {
          output += left;
          output += U" to ";
          output += right;
          if (end < all.size() && all[end] == U'.') {
            ++end;
            if (sentence_after_period(all.substr(end))) output += U" .";
          }
          i = end;
          continue;
        }
      }
    }
    output += all[i++];
  }
  return mfe::to_utf8(output);
}

std::string normalize_text_punctuation(std::string_view text) {
  constexpr std::array substitutions{
      std::pair{U'‘', U'\''}, std::pair{U'’', U'\''}, std::pair{U'‚', U'\''}, std::pair{U'‛', U'\''},
      std::pair{U'`', U'\''}, std::pair{U'´', U'\''}, std::pair{U'“', U'"'}, std::pair{U'”', U'"'},
      std::pair{U'„', U'"'}, std::pair{U'‟', U'"'}, std::pair{U'«', U'"'}, std::pair{U'»', U'"'},
      std::pair{U'–', U'—'}, std::pair{U'―', U'—'}, std::pair{U'[', U'('}, std::pair{U']', U')'},
  };
  auto unicode = mfe::from_utf8(text);
  for (auto& character : unicode) {
    const auto mapped = std::find_if(substitutions.begin(), substitutions.end(), [&](const auto& row) { return row.first == character; });
    if (mapped != substitutions.end()) character = mapped->second;
  }
  return mfe::to_utf8(unicode);
}

InlineRewrite rewrite_inline_pronunciations(std::string_view text) {
  InlineRewrite result;
  if (text.find_first_of("{}") == std::string_view::npos) {
    result.text = text;
    return result;
  }
  const auto unicode = mfe::from_utf8(text);
  const std::u32string_view all(unicode);
  mfe::U32 output;
  output.reserve(unicode.size());
  const auto written_letter = [](char32_t c) { return ascii_letter(c) || c == U'\''; };
  std::size_t first = 0;
  for (auto open = all.find(U'{'); open != std::u32string_view::npos; open = all.find(U'{', open + 1)) {
    const auto close = all.find_first_of(U"{}", open + 1);
    if (close == std::u32string_view::npos) break;
    if (all[close] != U'}') continue;
    const auto symbols = mfe::split_ws(mfe::U32(all.substr(open + 1, close - open - 1)));
    if (symbols.empty() || std::all_of(symbols.begin(), symbols.end(), [](const auto& symbol) {
          return symbol.size() == 1 && symbol.front() < 128;
        })) continue;
    std::vector<std::string> units;
    units.reserve(symbols.size());
    for (const auto& symbol : symbols) units.push_back(mfe::to_utf8(symbol));

    std::vector<Phone> phones;
    try {
      phones = is_dizione_arpabet(units) ? convert_g2p_pronunciation({}, units, std::nullopt) :
                                         parse_pronunciation(mfe::to_utf8(mfe::join(symbols, U" ")));
    } catch (const std::invalid_argument&) {
      continue;
    }
    auto begin = open;
    while (begin > first && written_letter(all[begin - 1])) --begin;
    constexpr char32_t inline_marker = 0xe003, inline_base = 0xe100;
    if (result.entries.size() > 0x10ffff - inline_base) throw std::length_error("too many inline pronunciations");
    const auto index = inline_base + static_cast<char32_t>(result.entries.size());
    result.entries.push_back({mfe::to_utf8(mfe::U32(all.substr(begin, open - begin))), std::move(phones)});
    output += all.substr(first, begin - first);
    output += {U' ', inline_marker, index, inline_marker, U' '};
    first = close + 1;
    open = close;
  }
  output += all.substr(first);
  for (auto& character : output) {
    if (character == U'{') character = U'(';
    else if (character == U'}') character = U')';
  }
  result.text = mfe::to_utf8(output);
  return result;
}

InlineRewrite rewrite_text_surface(std::string_view text) {
  auto rewritten = expand_vulgar_fractions(text);
  rewritten = expand_area_measurements(rewritten, AreaNotation::Superscript);
  rewritten = normalize_text_compatibility(rewritten);
  rewritten = expand_day_ranges(rewritten);
  rewritten = normalize_text_punctuation(rewritten);
  return rewrite_inline_pronunciations(rewritten);
}

}  // namespace mm_tiny_voca

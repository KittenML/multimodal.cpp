#include "fraction_rewrite.h"

#include "../mithi/phone/frontend/regex32.h"
#include "numbers.h"

#include <memory>
#include <stdexcept>

namespace mm_tiny_voca {
namespace {

using String = mfe::U32;
using Regex = mfe::Regex32;
using Match = Regex::Match;

std::unique_ptr<Regex> compile(std::string_view source) {
  std::string error;
  auto result = std::make_unique<Regex>(std::string(source), &error);
  if (!result->ok()) throw std::invalid_argument("invalid Dizione fraction or range pattern: " + error);
  return result;
}

std::string digits(std::u32string_view raw) {
  std::string ascii;
  ascii.reserve(raw.size());
  for (const auto c : raw) ascii += static_cast<char>('0' + mfe::decimal_value(c));
  return ascii;
}

std::string_view magnitude(std::string_view value) {
  const auto first = value.find_first_not_of('0');
  return first == std::string_view::npos ? "0" : value.substr(first);
}

int small_value(std::string_view magnitude_digits) {
  if (magnitude_digits.size() > 3) return 1000;
  int value = 0;
  for (const auto c : magnitude_digits) value = value * 10 + (c - '0');
  return value;
}

String read_digits(std::u32string_view raw, NumberReading mode) {
  const auto value = digits(raw);
  if (mode == NumberReading::NumberWords && raw.front() != U'0' && value.front() == '0' && value.size() <= 18) {
    mode = NumberReading::Cardinal;
  }
  return mfe::from_utf8(speak_number(value, mode));
}

String fraction_words(int top, int bottom, bool article) {
  auto denominator = bottom == 2 ? String(U"half") : bottom == 4 ? String(U"quarter") :
      mfe::from_utf8(speak_number(std::to_string(bottom), NumberReading::Ordinal));
  if (top != 1) {
    if (bottom == 2) denominator = U"halves";
    else denominator += U's';
    return mfe::from_utf8(speak_number(std::to_string(top), NumberReading::Cardinal)) + U' ' + denominator;
  }
  const bool vowel = std::u32string_view(U"aeiou").find(denominator.front()) != std::u32string_view::npos;
  return (article ? (vowel ? U"an " : U"a ") : U"one ") + denominator;
}

}  // namespace

std::u32string rewrite_fraction_and_range(std::u32string_view text, CalendarContext calendar) {
  static const auto mixed = compile(R"((?<![\d/.,-])(\d+) (\d)/(2|3|4|5|6|8|10|16)(?![\d/]|\.\d))");
  static const auto fraction = compile(R"((?<![\d/.])(\d+)/(\d+)(?![\d/]|\.\d))");
  static const auto year_range = compile(R"((?<![\w.,-])(\d{4})[-–](\d{4})(?![\w.,-]))");
  static const auto number_range = compile(R"((?<![\w.,-])(\d+)[-–](\d+)(?![\w-]|[.,]\d))");
  static const auto repetition = compile(R"((?<![\w.])(\d+)x\b)");
  static const auto power = compile(R"((?<=\d)\^(?=\d))");
  auto result = mixed->sub_fn(String(text), [](const String& source, const Match& match) {
    const auto top = small_value(magnitude(digits(match.group(source, 2))));
    const auto bottom = small_value(magnitude(digits(match.group(source, 3))));
    if (top <= 0 || top >= bottom) return match.group(source, 0);
    return U" " + read_digits(match.group(source, 1), NumberReading::NumberWords) + U" and " +
           fraction_words(top, bottom, true) + U" ";
  });
  result = fraction->sub_fn(result, [calendar](const String& source, const Match& match) {
    const auto left = match.group(source, 1), right = match.group(source, 2);
    if (const auto date = short_date(source, match.s, left, right, calendar)) return *date;
    const auto top_ascii = digits(left), bottom_ascii = digits(right);
    const auto top_digits = magnitude(top_ascii), bottom_digits = magnitude(bottom_ascii);
    const auto top = small_value(top_digits), bottom = small_value(bottom_digits);
    const bool twice = (top == 24 && bottom == 7) || top_digits == bottom_digits;
    if (twice || top == 0 || top >= 100 || bottom <= 1 || bottom > 100) {
      return U" " + read_digits(left, NumberReading::Cardinal) + (twice ? U" " : U" over ") +
             read_digits(right, NumberReading::Cardinal) + U" ";
    }
    return U" " + fraction_words(top, bottom, false) + U" ";
  });
  const auto range = [](NumberReading mode, const String& source, const Match& match) {
    return U" " + read_digits(match.group(source, 1), mode) + U" to " + read_digits(match.group(source, 2), mode) + U" ";
  };
  result = year_range->sub_fn(result, [&](const String& source, const Match& match) { return range(NumberReading::Year, source, match); });
  result = number_range->sub_fn(result, [&](const String& source, const Match& match) { return range(NumberReading::NumberWords, source, match); });
  result = repetition->sub_fn(result, [](const String& source, const Match& match) {
    return U" " + read_digits(match.group(source, 1), NumberReading::NumberWords) + U" times ";
  });
  return power->sub(result, U" to the power of ");
}

}  // namespace mm_tiny_voca

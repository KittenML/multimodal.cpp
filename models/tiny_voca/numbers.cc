#include "numbers.h"

#include <algorithm>
#include <array>
#include <stdexcept>

namespace mm_tiny_voca {
namespace {

using namespace std::string_view_literals;

constexpr std::array ones{"zero"sv, "one"sv, "two"sv, "three"sv, "four"sv, "five"sv, "six"sv, "seven"sv,
                          "eight"sv, "nine"sv, "ten"sv, "eleven"sv, "twelve"sv, "thirteen"sv, "fourteen"sv,
                          "fifteen"sv, "sixteen"sv, "seventeen"sv, "eighteen"sv, "nineteen"sv};
constexpr std::array tens{"twenty"sv, "thirty"sv, "forty"sv, "fifty"sv, "sixty"sv, "seventy"sv, "eighty"sv, "ninety"sv};
constexpr std::array scales{""sv, "thousand"sv, "million"sv, "billion"sv, "trillion"sv, "quadrillion"sv, "quintillion"sv};

bool digit(char c) { return c >= '0' && c <= '9'; }

void append(std::string& word, std::string_view next) {
  if (!word.empty()) word += ' ';
  word += next;
}

std::string say_digits(std::string_view input) {
  std::string output;
  for (const auto ch : input) {
    if (digit(ch)) append(output, ones[ch - '0']);
  }
  return output;
}

unsigned small_number(std::string_view input) {
  unsigned value = 0;
  for (const auto digit : input) value = value * 10 + (digit - '0');
  return value;
}

void append_small(std::string& output, unsigned value) {
  if (value >= 100) {
    append(output, ones[value / 100]);
    append(output, "hundred");
    value %= 100;
    if (value == 0) return;
  }
  if (value < 20) {
    append(output, ones[value]);
    return;
  }
  append(output, tens[(value / 10) - 2]);
  if (value % 10 != 0) append(output, ones[value % 10]);
}

std::string_view magnitude(std::string_view input) {
  if (input.empty() || !std::all_of(input.begin(), input.end(), digit)) {
    throw std::invalid_argument("invalid tiny-voca decimal integer");
  }
  const auto first = input.find_first_not_of('0');
  return first == std::string_view::npos ? "0"sv : input.substr(first);
}

std::string cardinal(std::string_view input) {
  const bool minus = input.starts_with('-');
  input = magnitude(minus ? input.substr(1) : input);
  std::string output = minus && input != "0" ? "minus" : "";
  if (input.size() > 3 * scales.size()) {
    append(output, say_digits(input));
    return output;
  }
  while (!input.empty()) {
    const auto scale = (input.size() - 1) / 3;
    const auto length = input.size() - 3 * scale;
    const auto value = small_number(input.substr(0, length));
    if (value != 0 || (scale == 0 && output.empty())) {
      append_small(output, value);
      if (scale > 0) append(output, scales[scale]);
    }
    input.remove_prefix(length);
  }
  return output;
}

std::string ordinal(std::string_view input) {
  auto words = cardinal(input);
  const auto boundary = words.find_last_of(' ');
  const auto offset = boundary == std::string::npos ? 0 : boundary + 1;
  const auto last = std::string_view(words).substr(offset);
  struct Irregular { std::string_view number; std::string_view ordinal; };
  constexpr std::array irregular{Irregular{"one", "first"}, Irregular{"two", "second"},
      Irregular{"three", "third"}, Irregular{"five", "fifth"}, Irregular{"eight", "eighth"},
      Irregular{"nine", "ninth"}, Irregular{"twelve", "twelfth"}};
  const auto match = std::find_if(irregular.begin(), irregular.end(), [&](const auto& item) { return item.number == last; });
  if (match != irregular.end()) words.replace(offset, last.size(), match->ordinal);
  else if (last.ends_with('y')) words.replace(words.size() - 1, 1, "ieth");
  else words += "th";
  return words;
}

std::string pair_reading(std::string_view input, bool year) {
  if (input.starts_with('-')) return cardinal(input);
  input = magnitude(input);
  if (input.size() > 4) return cardinal(input);
  const auto value = small_number(input);
  const auto high = value / 100, low = value % 100;
  if (year ? (value < 1000 || value > 2999) : value < 100) return cardinal(input);
  if (low == 0 && (high % 10 == 0 || (!year && high < 10))) return cardinal(input);
  if (year && high == 20 && low > 0 && low < 10) return "two thousand " + std::string(ones[low]);
  std::string output;
  append_small(output, high);
  if (low == 0) append(output, "hundred");
  else {
    if (low < 10) append(output, "oh");
    append_small(output, low);
  }
  return output;
}

std::string number_words(std::string_view input) {
  std::string normalized(input);
  std::erase(normalized, ',');
  const auto boundary = normalized.find('.');
  const auto whole = std::string_view(normalized).substr(0, boundary);
  const auto fraction = boundary == std::string::npos ? ""sv : std::string_view(normalized).substr(boundary + 1);
  if (!fraction.empty()) {
    magnitude(fraction);
    return (whole.empty() ? std::string() : cardinal(whole)) + " point " + say_digits(fraction);
  }
  magnitude(whole);
  if ((whole.size() > 1 && whole.starts_with('0')) || whole.size() > 18) return say_digits(whole);
  return cardinal(whole);
}

}  // namespace

std::string speak_number(std::string_view value, NumberReading reading) {
  switch (reading) {
    case NumberReading::Cardinal: return cardinal(value);
    case NumberReading::Ordinal: return ordinal(value);
    case NumberReading::Digits: return say_digits(value);
    case NumberReading::Year: return pair_reading(value, true);
    case NumberReading::Pairs: return pair_reading(value, false);
    case NumberReading::NumberWords: return number_words(value);
  }
  throw std::invalid_argument("unknown tiny-voca number reading");
}

}  // namespace mm_tiny_voca

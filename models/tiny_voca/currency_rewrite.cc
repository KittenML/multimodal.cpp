#include "currency_rewrite.h"

#include "../mithi/phone/frontend/regex32.h"
#include "number_rewrite.h"
#include "numbers.h"

#include <algorithm>
#include <memory>
#include <stdexcept>

namespace mm_tiny_voca {
namespace {

using String = mfe::U32;
using Regex = mfe::Regex32;
using Match = Regex::Match;

constexpr std::string_view currency_codes = "USD|EUR|GBP|JPY|INR|CHF|CAD|AUD|CNY";
const std::string prefix_symbols = "(?:[$£€¥₹]|(?<![A-Za-z])(?:" + std::string(currency_codes) + ")(?![A-Za-z]))";
const std::string suffix_symbols = "(?:[$£€¥₹](?![\\w$£€¥₹])|(?:" + std::string(currency_codes) + ")(?![A-Za-z]))";

std::unique_ptr<Regex> compile(std::string_view source) {
  std::string pattern;
  bool in_class = false;
  for (std::size_t i = 0; i < source.size(); ++i) {
    const auto c = source[i];
    if (c == '\\' && i + 1 < source.size()) {
      ++i;
      if (source[i] == 's') pattern += in_class ? R"(\s\x{1c}-\x{1f})" : R"([\s\x{1c}-\x{1f}])";
      else {
        pattern += c;
        pattern += source[i];
      }
      continue;
    }
    if (c == '[' && !in_class) in_class = true;
    if (c == ']' && in_class) in_class = false;
    pattern += c;
  }
  std::string error;
  auto result = std::make_unique<Regex>(pattern, &error);
  if (!result->ok()) throw std::invalid_argument("invalid Dizione currency pattern: " + error);
  return result;
}

bool ipv4_part(const String& part) {
  int value = 0;
  for (const auto c : part) value = value * 10 + mfe::decimal_value(c);
  return value <= 255;
}

String spell_cents(const String& source, const Match& match) {
  const auto number = match.group(source, 1);
  std::string ascii;
  for (const auto c : number) {
    const auto digit = mfe::decimal_value(c);
    ascii += digit >= 0 ? static_cast<char>('0' + digit) : static_cast<char>(c);
  }
  auto digits = ascii;
  std::erase(digits, ',');
  const auto reading = number.front() != U'0' && digits.front() == '0' && digits.size() <= 18 &&
                       digits.find('.') == std::string::npos ? NumberReading::Cardinal : NumberReading::NumberWords;
  return U" " + mfe::from_utf8(speak_number(reading == NumberReading::Cardinal ? digits : ascii, reading)) +
         (number == U"1" ? U" cent " : U" cents ");
}

}  // namespace

std::string rewrite_currency_phrases(std::string_view text) {
  static const auto formula = compile(R"DZ((?<![\w$])(?<!\d\s)\$(?:(?=[^\s\d$.,;:!?)])[^$\n]{0,80}|(?=\d)[^$\n]{0,80}[=^_\\{}+*/<>][^$\n]{0,80}|(?=\s)[^$\n]{0,80}[=^_\\{}+*<>][^$\n]{0,80})\d\s?\$(?![\w$]))DZ");
  static const auto continental = compile(R"((?<![\w.,])([1-9]\d{0,2}(?:\.\d{3})+),(\d{1,2})(?!\d|[.,]\d))");
  static const auto comma_after = compile("(" + prefix_symbols + R"(\s?-?\d+),(\d{1,2})(?!\d|[.,]\d))");
  static const auto comma_before = compile(R"((?<![\w.,])(\d+),(\d{1,2})(?=\s?(?:%|)" + suffix_symbols + "))");
  static const auto range = compile(R"((?<![\w.,-])(\d[\d,]*(?:\.\d+)?)-(?=\d[\d,]*(?:\.\d+)?\s?)" + suffix_symbols + ")");
  static const auto trailing = compile(R"(((?<![\w.])-\s?)?(?<![\w.,^])(\d{1,3}(?:,\d{3})+|[1-9]\d{0,2}(?: \d{3})+|\d+)(?:\.(\d+))?\s?()" +
                                       suffix_symbols + ")");
  static const auto cents = compile(R"((?<![\w.])(\d[\d,]*(?:\.\d+)?)\s?¢)");
  auto rewritten = mfe::from_utf8(text);
  rewritten = formula->sub_fn(rewritten, [](const String& source, const Match& match) {
    auto value = match.group(source, 0);
    value.back() = 0xe004;
    return value;
  });
  rewritten = continental->sub_fn(rewritten, [](const String& source, const Match& match) {
    const auto groups = mfe::split_sep(match.group(source, 1), U".");
    if (groups.size() == 4 && std::all_of(groups.begin(), groups.end(), ipv4_part)) return match.group(source, 0);
    return mfe::join(groups, U",") + U'.' + match.group(source, 2);
  });
  rewritten = comma_after->sub(rewritten, U"\\1.\\2");
  rewritten = comma_before->sub(rewritten, U"\\1.\\2");
  rewritten = mfe::from_utf8(rewrite_prefixed_currency(mfe::to_utf8(rewritten)));
  rewritten = range->sub(rewritten, U"\\1 to ");
  rewritten = trailing->sub_fn(rewritten, [](const String& source, const Match& match) {
    auto amount = match.group(source, 2);
    const auto fraction = match.group(source, 3);
    if (!fraction.empty()) amount += U'.' + fraction;
    const auto words = format_currency_amount(match.group(source, 4), amount);
    return (match.group(source, 1).empty() ? U" " : U" minus ") + mfe::from_utf8(words) + U' ';
  });
  return mfe::to_utf8(cents->sub_fn(rewritten, spell_cents));
}

}  // namespace mm_tiny_voca

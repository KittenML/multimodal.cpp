#include "calendar_rewrite.h"

#include "../mithi/phone/frontend/regex32.h"
#include "numbers.h"

#include <algorithm>
#include <array>
#include <stdexcept>

namespace mm_tiny_voca {
namespace {

using Text = std::u32string_view;
using String = std::u32string;
using Regex = mfe::Regex32;
using Match = Regex::Match;

constexpr std::array<Text, 12> months{U"January",U"February",U"March",U"April",U"May",U"June",
    U"July",U"August",U"September",U"October",U"November",U"December"};
constexpr std::string_view month_pattern =
    "January|February|March|April|May|June|July|August|September|October|November|December|"
    "Jan|Feb|Mar|Apr|Jun|Jul|Aug|Sept|Sep|Oct|Nov|Dec";
constexpr std::string_view date_before = "on dated due until till by since from before after for shipped delivered arriving arrives arrive "
    "arrived expires expired ends ending starts starting begins beginning monday tuesday wednesday thursday friday saturday sunday "
    "mon tue tues wed thu thur thurs fri sat sun";

std::unique_ptr<Regex> regex(const std::string& pattern) {
  std::string exact;
  for (size_t i = 0; i < pattern.size(); ++i) {
    if (pattern[i] == '\\' && i + 1 < pattern.size() && pattern[i + 1] == 's') {
      exact += R"([\s\x{1c}-\x{1f}])";
      ++i;
    } else {
      exact += pattern[i];
    }
  }
  std::string error;
  auto compiled = std::make_unique<Regex>(exact, &error);
  if (!compiled->ok()) throw std::invalid_argument("Dizione date pattern: " + error);
  return compiled;
}

int integer(Text text) {
  int number = 0;
  for (const auto c : text) number = number * 10 + mfe::decimal_value(c);
  return number;
}

String reading(int number, NumberReading how) { return mfe::from_utf8(speak_number(std::to_string(number), how)); }
String ordinal(int day) { return reading(day, NumberReading::Ordinal); }
String year(int number) { return reading(number, NumberReading::Year); }

int month_number(Text name) {
  const auto prefix = mfe::lower(String(name.substr(0, 3)));
  for (size_t i = 0; i < months.size(); ++i) {
    if (prefix == mfe::lower(String(months[i].substr(0, 3)))) return static_cast<int>(i + 1);
  }
  throw std::invalid_argument("unrecognized Dizione month");
}

bool valid_day(int day) { return day >= 1 && day <= 31; }

std::optional<String> date(int month, int day, Text year_text = {}, bool the = false) {
  if (month < 1 || month > 12 || !valid_day(day)) return std::nullopt;
  const auto name = String(months[month - 1]);
  auto out = the ? U"the " + ordinal(day) + U" of " + name : name + U" " + ordinal(day);
  if (!year_text.empty()) {
    const int number = integer(year_text);
    out += U' ';
    if (year_text.size() == 4) out += year(number);
    else {
      if (number < 10) out += U"oh ";
      out += reading(number, NumberReading::Cardinal);
    }
  }
  return U" " + out + U" ";
}

String day_range(const String& text, const Match& match, bool month_first) {
  const auto month = month_number(match.group(text, month_first ? 1 : 3));
  const auto first = integer(match.group(text, month_first ? 2 : 1));
  const auto last = integer(match.group(text, month_first ? 3 : 2));
  if (!valid_day(first) || !valid_day(last)) return match.group(text, 0);
  const auto name = String(months[month - 1]);
  auto result = month_first ? name + U" " + ordinal(first) + U" to " + ordinal(last)
                           : U"the " + ordinal(first) + U" to the " + ordinal(last) + U" of " + name;
  const auto year_text = match.group(text, 4);
  if (!year_text.empty()) result += U" " + year(integer(year_text));
  return U" " + result + U" ";
}

bool letter(char32_t c) { return (c >= U'A' && c <= U'Z') || (c >= U'a' && c <= U'z'); }

std::vector<std::string> preceding(Text text, size_t position) {
  const auto end = std::min(position, text.size());
  size_t clause = end > 80 ? end - 80 : 0;
  for (size_t i = clause; i < end; ++i) {
    if (Text(U"()\"").find(text[i]) != Text::npos) clause = i + 1;
    if (Text(U".!?;…").find(text[i]) != Text::npos && i + 1 < end && mfe::isspace(text[i + 1])) clause = ++i + 1;
  }
  std::vector<std::string> words;
  for (size_t i = clause; i < end;) {
    if (!letter(text[i])) {
      ++i;
      continue;
    }
    std::string word;
    while (i < end && letter(text[i])) {
      const auto c = text[i++];
      word += static_cast<char>(c >= U'A' && c <= U'Z' ? c + U'a' - U'A' : c);
    }
    words.push_back(std::move(word));
  }
  if (words.size() > 4) words.erase(words.begin(), words.end() - 4);
  return words;
}

bool date_cue(std::string_view word) {
  if (word.empty()) return false;
  for (auto i = date_before.find(word); i != date_before.npos; i = date_before.find(word, i + 1)) {
    const auto end = i + word.size();
    if ((!i || date_before[i - 1] == ' ') && (end == date_before.size() || date_before[end] == ' ')) return true;
  }
  return false;
}

}  // namespace

struct CalendarRewrite::Patterns {
  std::unique_ptr<Regex> seen = regex(R"((?<![\d/.])(\d{1,2})/(\d{1,2})(?:/(?:\d{4}|\d{2}))?(?![\d/]))");
  std::unique_ptr<Regex> dated = regex(R"((?<![\d/])\d{1,2}/\d{1,2}/(?:\d{4}|\d{2})(?![\d/]))");
  std::unique_ptr<Regex> iso_dash = regex(R"((?<![\d-])(\d{4})-(\d{1,2})-(\d{1,2})(?![\d-]))");
  std::unique_ptr<Regex> iso_slash = regex(R"((?<![\d/])(\d{4})/(\d{1,2})/(\d{1,2})(?![\d/]))");
  std::unique_ptr<Regex> dot = regex(R"((?<![\d.])(\d{1,2})\.(\d{1,2})\.(\d{4})(?!\d|\.\d))");
  std::unique_ptr<Regex> slash = regex(R"((?<![\d/])(\d{1,2})/(\d{1,2})/(\d{4}|\d{2})(?![\d/]))");
  std::unique_ptr<Regex> month_range = regex("\\b(" + std::string(month_pattern) +
      R"()\.?\s+(\d{1,2})(?:st|nd|rd|th)?\s?[-—]\s?(\d{1,2})(?:st|nd|rd|th)?(?:,?\s+(\d{4}))?(?![\d:]))");
  std::unique_ptr<Regex> range_month = regex(std::string(R"((?<![\d.,/:-])(\d{1,2})(?:st|nd|rd|th)?\s?[-—]\s?(\d{1,2})(?:st|nd|rd|th)?\s+()") +
      std::string(month_pattern) + R"()\b(?:,?\s+(\d{4}))?)");
  std::unique_ptr<Regex> month_day = regex("\\b(" + std::string(month_pattern) +
      R"()\.?\s+(\d{1,2})(?:st|nd|rd|th)?(?:,?\s+(\d{4}))?(?![\d:]))");
  std::unique_ptr<Regex> day_month = regex(std::string(R"((?<![\d.,/:-])(\d{1,2})(?:st|nd|rd|th)?\s+()") +
      std::string(month_pattern) + R"()\b(\.(?=\s+[a-z\d]))?(?:,?\s+(\d{4}))?)");
};

CalendarRewrite::CalendarRewrite() : patterns_(std::make_unique<Patterns>()) {}
CalendarRewrite::~CalendarRewrite() = default;

CalendarResult CalendarRewrite::rewrite(std::u32string_view text) const {
  const auto& p = *patterns_;
  String source(text);
  bool european = false, american = false;
  for (const auto& match : p.seen->finditer(source)) {
    const auto first = integer(match.group(source, 1)), second = integer(match.group(source, 2));
    if (first == 24 && second == 7) continue;
    european |= first > 12 && second <= 12;
    american |= second > 12 && first <= 12;
  }
  Match found;
  const CalendarContext context{european && !american, p.dated->search(source, 0, &found)};
  const auto iso = [](const String& s, const Match& m) {
    return date(integer(m.group(s, 2)), integer(m.group(s, 3)), m.group(s, 1)).value_or(m.group(s, 0));
  };
  source = p.iso_dash->sub_fn(source, iso);
  source = p.iso_slash->sub_fn(source, iso);
  source = p.dot->sub_fn(source, [](const String& s, const Match& m) {
    auto day = integer(m.group(s, 1)), month = integer(m.group(s, 2));
    if (month > 12 && day <= 12) std::swap(day, month);
    return date(month, day, m.group(s, 3)).value_or(m.group(s, 0));
  });
  source = p.slash->sub_fn(source, [&](const String& s, const Match& m) {
    auto month = integer(m.group(s, 1)), day = integer(m.group(s, 2));
    if ((month > 12 && day <= 12) || (context.day_first && day <= 12)) std::swap(month, day);
    return date(month, day, m.group(s, 3)).value_or(m.group(s, 0));
  });
  source = p.month_range->sub_fn(source, [](const String& s, const Match& m) { return day_range(s, m, true); });
  source = p.range_month->sub_fn(source, [](const String& s, const Match& m) { return day_range(s, m, false); });
  source = p.month_day->sub_fn(source, [](const String& s, const Match& m) {
    return date(month_number(m.group(s, 1)), integer(m.group(s, 2)), m.group(s, 3)).value_or(m.group(s, 0));
  });
  source = p.day_month->sub_fn(source, [](const String& s, const Match& m) {
    const auto month = m.group(s, 2);
    auto spoken = date(month_number(month), integer(m.group(s, 1)), m.group(s, 4), true);
    if (!spoken) return m.group(s, 0);
    if (!m.group(s, 3).empty() && std::find(months.begin(), months.end(), month) != months.end()) *spoken += U". ";
    return *spoken;
  });
  return {std::move(source), context};
}

std::optional<std::u32string> short_date(std::u32string_view text, size_t position, std::u32string_view first_text,
                                         std::u32string_view second_text, CalendarContext context) {
  if (first_text.empty() || second_text.empty() || first_text.size() > 2 || second_text.size() > 2) return std::nullopt;
  auto first = integer(first_text), second = integer(second_text);
  const auto words = preceding(text, position);
  if (first >= 1 && first <= 12 && second >= 20 && second <= 49 &&
      std::find(words.begin(), words.end(), "card") != words.end()) {
    return U" " + String(months[first - 1]) + U" " + year(2000 + second) + U" ";
  }
  const auto last = words.empty() ? std::string{} : words.back();
  constexpr std::array fractions{2, 3, 4, 5, 6, 8, 10, 16, 32, 64, 100};
  const bool classic = first < second && std::find(fractions.begin(), fractions.end(), second) != fractions.end();
  const bool zero = (first_text.size() == 2 && first_text.front() == U'0') ||
                    (second_text.size() == 2 && second_text.front() == U'0');
  if (!(zero || (first > 12 && first <= 31 && second <= 12 && !(first == 24 && second == 7)) ||
        (date_cue(last) && (!classic || last == "on")) || (context.dated && !classic && first != second))) return std::nullopt;
  if (first > 12 || (context.day_first && second <= 12)) std::swap(first, second);
  return date(first, second);
}

}  // namespace mm_tiny_voca

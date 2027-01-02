#include "clock_rewrite.h"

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

constexpr std::string_view ratio_words = "ratio ratios scale odds aspect mix split proportion";
constexpr std::string_view duration_words = "lasted took duration runtime recording video clip track lap pace length long";
constexpr std::string_view clock_words = "window slot open opens opening hours shift session served service available booked appointment delivery arrive arrives arriving";
constexpr std::string_view starters = "the he she it i we they this that there but and in on at a an if when what why how who my our you then so now after before however";
constexpr std::string_view zones = "ET|CT|MT|PT|EST|EDT|CST|CDT|MST|MDT|PST|PDT|GMT|UTC|BST|CET|CEST|IST|AEST|AEDT|JST";
constexpr std::string_view clock = R"(\d{1,2}:[0-5]\d(?:\s?[AaPp]\.?[Mm]\.?)?|\b\d{1,2}\s?[AaPp]\.?[Mm]\.?)";
constexpr std::string_view half = R"((?:\s?([AaPp])\.[Mm]\.?|\s?([AaPp])[Mm]\b))";

std::unique_ptr<Regex> regex(const std::string& pattern, uint32_t flags = 0) {
  // Python re.\s additionally recognizes U+001C–U+001F.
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
  auto result = std::make_unique<Regex>(exact, &error, flags);
  if (!result->ok()) throw std::invalid_argument("Dizione clock pattern: " + error);
  return result;
}

bool letter(char32_t c) { return (c >= U'A' && c <= U'Z') || (c >= U'a' && c <= U'z'); }
bool word_in(std::string_view table, std::string_view word) {
  if (word.empty()) return false;
  for (auto i = table.find(word); i != table.npos; i = table.find(word, i + 1)) {
    if ((i == 0 || table[i - 1] == ' ') && (i + word.size() == table.size() || table[i + word.size()] == ' ')) return true;
  }
  return false;
}

std::string next_word(Text text, bool apostrophe = false) {
  while (!text.empty() && mfe::isspace(text.front())) text.remove_prefix(1);
  std::string out;
  for (const auto c : text) {
    if (!letter(c) && !(apostrophe && c == U'\'')) break;
    out += static_cast<char>(c >= U'A' && c <= U'Z' ? c + (U'a' - U'A') : c);
  }
  return out;
}

std::vector<std::string> before(Text text, size_t end, size_t count = 4) {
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
    const auto start = i++;
    while (i < end && letter(text[i])) ++i;
    words.push_back(next_word(text.substr(start, i - start)));
  }
  if (words.size() > count) words.erase(words.begin(), words.end() - count);
  return words;
}

bool any(const std::vector<std::string>& words, std::string_view table) {
  return std::any_of(words.begin(), words.end(), [&](const auto& word) { return word_in(table, word); });
}

int number(Text value) {
  int result = 0;
  for (const auto c : value) result = 10 * result + mfe::decimal_value(c);
  return result;
}

String cardinal(int count) {
  return mfe::from_utf8(speak_number(std::to_string(count), NumberReading::Cardinal));
}

String number_words(Text text) {
  std::string ascii;
  for (const auto c : text) if (c != U',') ascii += static_cast<char>('0' + mfe::decimal_value(c));
  const bool spell = ascii.size() > 18 || (ascii.size() > 1 && text.front() == U'0');
  return mfe::from_utf8(speak_number(ascii, spell ? NumberReading::Digits : NumberReading::Cardinal));
}

String duration(int hours, int minutes, int seconds) {
  std::vector<String> parts;
  for (const auto& [quantity, unit] : {std::pair<int, Text>{hours, U"hour"}, {minutes,U"minute"}, {seconds,U"second"}}) {
    if (quantity) parts.push_back(cardinal(quantity) + U" " + String(unit) + (quantity == 1 ? U"" : U"s"));
  }
  if (parts.empty()) return U"zero seconds";
  String result = parts.front();
  for (size_t i = 1; i < parts.size(); ++i) result += (i + 1 == parts.size() ? U" and " : U", ") + parts[i];
  return result;
}

String spelled(Text value) { return U"\ue000" + String(value) + U"\ue001"; }

String half_day(const String& source, const Match& match, Text dotted, Text plain) {
  if (dotted.empty() && plain.empty()) return {};
  const char32_t letter = dotted.empty() ? plain.front() : dotted.front();
  auto after = Text(source).substr(match.e);
  while (!after.empty() && mfe::isspace(after.front())) after.remove_prefix(1);
  const bool closes = !dotted.empty() && source[match.e - 1] == U'.' &&
      (after.empty() || (mfe::isupper_c(after.front()) && word_in(starters, next_word(after, true))));
  return spelled(String{letter == U'A' || letter == U'a' ? U'A' : U'P', U'M'}) + (closes ? U" . " : U" ");
}

String spoken_time(const String& source, const Match& match) {
  const int hour = number(match.group(source, 1)), minute = number(match.group(source, 2));
  const auto second = match.group(source, 3), dotted = match.group(source, 4), plain = match.group(source, 5);
  const bool has_half = !dotted.empty() || !plain.empty();
  const auto words = before(source, match.s, 3);
  if (!second.empty() && !has_half && (words.empty() || words.back() != "at")) {
    return U" " + duration(hour, minute, number(second)) + U" ";
  }
  if (hour > 24 && second.empty() && !has_half) {
    if (any(words, duration_words) || word_in(duration_words, next_word(Text(source).substr(match.e)))) {
      return U" " + duration(0, hour, minute) + U" ";
    }
    return U" " + cardinal(hour) + (minute < 10 ? U" oh " : U" ") + cardinal(minute) + U" ";
  }
  if (hour > 24) return match.group(source, 0);
  auto result = cardinal(hour);
  if (minute != 0) result += (minute < 10 ? U" oh " : U" ") + cardinal(minute);
  else if (!has_half) {
    if (hour == 0) result = U"midnight";
    else result += hour > 12 ? U" hundred" : U" o'clock";
  }
  if (!second.empty()) result += U" and " + cardinal(number(second)) +
      (number(second) == 1 ? U" second" : U" seconds");
  return U" " + result + U" " + half_day(source, match, dotted, plain);
}

std::string guarded_units(std::span<const std::string> units) {
  std::string pattern = R"(\s?(?:%|percent|million|billion)";
  for (const auto& unit : units) {
    if (unit.empty()) continue;
    pattern += '|';
    for (char c : unit) {
      if (std::string_view(R"(\.^$|?*+()[]{})").find(c) != std::string_view::npos) pattern += '\\';
      pattern += c;
    }
  }
  return pattern + ")(?![A-Za-z])";
}

}  // namespace

struct ClockRewrite::Patterns {
  std::unique_ptr<Regex> unit;
  std::unique_ptr<Regex> zone = regex("(" + std::string(clock) + ")\\s(" + std::string(zones) + ")\\b");
  std::unique_ptr<Regex> dot_half = regex(R"((?<![\d.,:])(\d{1,2})\.([0-5]\d)(?=\s?[AaPp]\.?[Mm]\b))");
  std::unique_ptr<Regex> dots = regex(R"((?<![\d.,:])(\d{1,2})\.(00|15|30|45)(\s?(?:to|until|till|and|[-—])\s?)(\d{1,2})\.(00|15|30|45)(?!\d|\.\d))");
  std::unique_ptr<Regex> range = regex("(" + std::string(clock) + R"()\s?[-—]\s?(?=\d{1,2}(?::[0-5]\d|\s?[AaPp]\.?[Mm]\b)))");
  std::unique_ptr<Regex> ratio = regex(R"((?<![\d:.,])(\d{1,3}):(\d{1,3}(?:,\d{3})+|\d+)(?![\d:]|[.,]\d))");
  std::unique_ptr<Regex> time = regex(std::string(R"((?<![\d:])(\d{1,2}):([0-5]\d)(?::([0-5]\d))?)") + std::string(half) + R"(?(?![\d:]))");
  std::unique_ptr<Regex> plain_half = regex(std::string(R"((?<![\d.:,])(\d{1,2}))") + std::string(half) + "(?![A-Za-z])");
};

ClockRewrite::ClockRewrite(std::span<const std::string> units) : patterns_(std::make_unique<Patterns>()) {
  patterns_->unit = regex(guarded_units(units), PCRE2_CASELESS);
}

ClockRewrite::~ClockRewrite() = default;

std::u32string ClockRewrite::rewrite(std::u32string_view text) const {
  const auto& p = *patterns_;
  auto out = p.zone->sub_fn(String(text), [](const String& s, const Match& m) {
    return m.group(s, 1) + U" " + spelled(m.group(s, 2));
  });
  out = p.dot_half->sub(out, U"\\1:\\2");
  out = p.dots->sub_fn(out, [&](const String& s, const Match& m) {
    Match unit_match;
    if (number(m.group(s, 1)) > 23 || number(m.group(s, 4)) > 23 || !any(before(s, m.s), clock_words) ||
        p.unit->search(s, m.e, &unit_match, true)) return m.group(s, 0);
    return m.group(s, 1) + U":" + m.group(s, 2) + m.group(s, 3) + m.group(s, 4) + U":" + m.group(s, 5);
  });
  out = p.range->sub(out, U"\\1 to ");
  out = p.ratio->sub_fn(out, [](const String& s, const Match& m) {
    const auto first = m.group(s, 1), second = m.group(s, 2);
    if (first.size() <= 2 && second.size() == 2 && second.front() >= U'0' && second.front() <= U'5' &&
        !any(before(s, m.s, 3), ratio_words) && !word_in(ratio_words, next_word(Text(s).substr(m.e)))) return m.group(s, 0);
    return U" " + number_words(first) + U" to " + number_words(second) + U" ";
  });
  out = p.time->sub_fn(out, spoken_time);
  return p.plain_half->sub_fn(out, [](const String& s, const Match& m) {
    return U" " + cardinal(number(m.group(s, 1))) + U" " + half_day(s, m, m.group(s, 2), m.group(s, 3));
  });
}

}  // namespace mm_tiny_voca

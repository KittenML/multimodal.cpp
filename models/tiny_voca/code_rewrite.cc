#include "code_rewrite.h"

#include "../mithi/phone/frontend/regex32.h"
#include "numbers.h"

#include <algorithm>
#include <numeric>
#include <optional>
#include <stdexcept>

namespace mm_tiny_voca {
namespace {

using Text = std::u32string_view;
using String = std::u32string;
using Regex = mfe::Regex32;
using Match = Regex::Match;
using Identifier = NumberIdentifier;

std::unique_ptr<Regex> regex(const std::string& pattern, uint32_t flags = 0) {
  std::string error;
  auto compiled = std::make_unique<Regex>(pattern, &error, flags);
  if (!compiled->ok()) throw std::invalid_argument("Dizione code pattern: " + error);
  return compiled;
}

std::vector<Text> split(Text text, char32_t delimiter) {
  std::vector<Text> groups;
  for (size_t end = text.find(delimiter); end != Text::npos; end = text.find(delimiter)) {
    groups.push_back(text.substr(0, end));
    text.remove_prefix(end + 1);
  }
  groups.push_back(text);
  return groups;
}

bool digit(char32_t c) { return mfe::isdecimal(c); }
bool upper(char32_t c) { return c >= U'A' && c <= U'Z'; }
bool latin(char32_t c) { return upper(c) || (c >= U'a' && c <= U'z'); }
bool digits_only(Text value) { return !value.empty() && std::all_of(value.begin(), value.end(), digit); }

std::string ascii_digits(Text value) {
  std::string out;
  for (const auto c : value) out += static_cast<char>('0' + mfe::decimal_value(c));
  return out;
}

String cardinal(Text value) { return mfe::from_utf8(speak_number(ascii_digits(value), NumberReading::Cardinal)); }
String spelled(Text value) { return U"\ue000" + String(value) + U"\ue001"; }
std::string lowered(Text value) { return mfe::to_utf8(mfe::lower(String(value))); }

void append(String& out, Text value, Text joiner) {
  if (!out.empty()) out += joiner;
  out += value;
}

bool short_number(Text value) {
  return !value.starts_with(U'0') && (value.size() <= 2 ||
      std::all_of(value.begin() + 1, value.end(), [](char32_t c) { return c == U'0'; }));
}

String digit_names(Text value, bool oh = false) {
  if (!oh) return mfe::from_utf8(speak_number(ascii_digits(value), NumberReading::Digits));
  String result;
  for (size_t i = 0; i < value.size(); ++i) {
    append(result, value[i] == U'0' ? U"oh" : cardinal(value.substr(i, 1)), U" ");
  }
  return result;
}

String alnum(Text input, bool oh) {
  String result;
  for (size_t first = 0; first < input.size();) {
    const bool numeric = digit(input[first]);
    size_t end = first + 1;
    while (end < input.size() && (numeric ? digit(input[end]) : latin(input[end]))) ++end;
    const auto part = input.substr(first, end - first);
    append(result, numeric ? digit_names(part, oh) : spelled(part), U" ");
    first = end;
  }
  return result;
}

String digit_groups(std::span<const Text> groups, bool oh = false) {
  const bool small = std::all_of(groups.begin(), groups.end(), [](Text g) { return g.size() <= 2 && short_number(g); });
  String result;
  for (const auto group : groups) append(result, small ? cardinal(group) : digit_names(group, oh), U" , ");
  return result;
}

bool reads_as_word(Text letters, const NumberDictionary& known) {
  const auto folded = lowered(letters);
  if (folded.size() < 3 || !known(folded)) return false;
  if (folded.size() > 3) return true;
  for (const auto* ending : {"s","es","ed","ing"}) if (known(folded + ending)) return true;
  return false;
}

enum class Kind { Digits, Mixed, Upper, Lower };

Kind kind(Text group) {
  if (digits_only(group)) return Kind::Digits;
  if (std::any_of(group.begin(), group.end(), digit)) return Kind::Mixed;
  return mfe::isupper(String(group)) ? Kind::Upper : Kind::Lower;
}

bool digits_then_letters(Text value) {
  size_t digits = 0;
  while (digits < value.size() && digit(value[digits])) ++digits;
  return digits > 0 && digits < value.size() && std::all_of(value.begin() + digits, value.end(), latin);
}

bool inflected_number(Text value) {
  size_t count = 0;
  while (count < value.size() && digit(value[count])) ++count;
  const auto ending = value.substr(count);
  return count > 0 && (ending == U"s" || ending == U"st" || ending == U"nd" || ending == U"rd" || ending == U"th");
}

std::optional<String> code_words(std::span<const Text> groups, Text source, size_t start, bool hash,
                                 const NumberDictionary& known) {
  std::vector<Kind> kinds;
  for (const auto g : groups) kinds.push_back(kind(g));
  if (std::none_of(kinds.begin(), kinds.end(), [](Kind k) { return k == Kind::Digits || k == Kind::Mixed; })) return std::nullopt;
  if (std::all_of(kinds.begin(), kinds.end(), [](Kind k) { return k == Kind::Digits; })) {
    if (groups.size() == 2) {
      const bool years = std::all_of(groups.begin(), groups.end(), [](Text g) { return g.size() == 4 && g >= U"1000" && g <= U"2100"; });
      const bool leading_zero = std::any_of(groups.begin(), groups.end(), [](Text g) { return g.size() > 1 && g.starts_with(U'0'); });
      const auto cue = classify_number_identifier(source.substr(0, start));
      if (!hash && !leading_zero && !(std::min(groups[0].size(), groups[1].size()) >= 4 && !years) &&
          cue != Identifier::Strong && cue != Identifier::Pin) return std::nullopt;
    }
    return digit_groups(groups);
  }
  if (groups.size() == 2 && kinds[1] == Kind::Digits && (kinds[0] == Kind::Upper || kinds[0] == Kind::Lower)) {
    const auto letters = groups[0], number = groups[1];
    if ((kinds[0] == Kind::Lower && letters.size() > 1) || reads_as_word(letters, known)) return std::nullopt;
    return spelled(letters) + (short_number(number) ? U" " + cardinal(number) : U" , " + digit_names(number));
  }
  if (groups.size() == 2 && kinds[0] == Kind::Digits &&
      (kinds[1] == Kind::Lower || groups[1].size() == 1 || digits_then_letters(groups[1]))) return std::nullopt;
  bool uppercase = false, lower_or_mixed = false;
  for (size_t i = 0; i < groups.size(); ++i) {
    const auto g = groups[i];
    const auto k = kinds[i];
    if ((k == Kind::Lower && g.size() > 2) || (k == Kind::Mixed && inflected_number(g))) return std::nullopt;
    uppercase |= std::any_of(g.begin(), g.end(), upper);
    lower_or_mixed |= k == Kind::Lower || k == Kind::Mixed;
  }
  if (!uppercase && lower_or_mixed) return std::nullopt;
  String result;
  for (size_t i = 0; i < groups.size(); ++i) {
    const auto g = groups[i];
    const auto k = kinds[i];
    if (k == Kind::Digits) append(result, digit_names(g), U" , ");
    else if (k == Kind::Mixed) append(result, alnum(g, false), U" , ");
    else if ((g.size() > 3 && known(lowered(g))) || g.size() > 5) append(result, g, U" , ");
    else append(result, spelled(g), U" , ");
  }
  return result;
}

bool capital_word(Text word) {
  constexpr Text words[] = {U"IN",U"ON",U"AT",U"TO",U"OF",U"BY",U"OR",U"IS",U"AS",U"IF",U"NO",U"SO",U"WE",U"HE",
      U"MY",U"ME",U"DO",U"GO",U"UP",U"AN",U"AM",U"PM",U"BE",U"IT",U"US",U"THE",U"AND",U"FOR",U"BUT",U"NOT",U"ALL"};
  return std::find(std::begin(words), std::end(words), word) != std::end(words);
}

String grouped(const String& text, const Match& match, const NumberDictionary& known, const Regex* unit) {
  const auto grouped_text = match.group(text, 3);
  const auto core = split(grouped_text, U' ');
  const bool plus = !match.group(text, 1).empty();
  auto lead = match.group(text, 2), trail = match.group(text, 4);
  String head, tail;
  if (capital_word(lead)) {
    head = lead + U" ";
    if (!trail.empty()) tail = U" " + trail;
    lead.clear();
    trail.clear();
  }
  const auto cue = classify_number_identifier(Text(text).substr(0, match.s));
  const bool pure = std::all_of(core.begin(), core.end(), digits_only);
  if (pure && !plus && lead.empty()) {
    Match units;
    const bool amount = following_counted_noun(Text(text).substr(match.e), known) ||
                        (unit && unit->search(text, match.e, &units, true));
    if (cue == Identifier::None && !core.front().starts_with(U'0') && core.front().size() <= 3 &&
        std::all_of(core.begin() + 1, core.end(), [](Text g) { return g.size() == 3; }) &&
        (core.back() == U"000" || (amount && core.size() > 2))) {
      String joined = grouped_text;
      std::replace(joined.begin(), joined.end(), U' ', U',');
      return head + joined + tail;
    }
    if (cue == Identifier::None && !(core.front().size() > 1 && core.front().starts_with(U'0')) &&
        !(core.size() > 2 && std::any_of(core.begin(), core.end(), [](Text g) { return g.size() > 2; }))) {
      return match.group(text, 0);
    }
  } else if (!pure && lead.empty() && !plus && cue == Identifier::None) {
    return match.group(text, 0);
  }
  const bool oh = plus || cue == Identifier::Phone || (pure && core.front().starts_with(U'0') &&
      std::accumulate(core.begin(), core.end(), size_t{}, [](size_t count, Text g) { return count + g.size(); }) >= 10);
  String spoken;
  if (pure) spoken = digit_groups(core, oh);
  else for (const auto part : core) append(spoken, digits_only(part) ? digit_names(part, oh) : alnum(part, oh), U" , ");
  if (!lead.empty()) spoken = spelled(lead) + U" , " + spoken;
  if (!trail.empty()) spoken += U" , " + spelled(trail);
  return head + (plus ? U" plus " : U" ") + spoken + U" " + tail;
}

std::unique_ptr<Regex> unit_pattern(std::span<const std::string> units) {
  std::string pattern = R"([\s\x{1c}-\x{1f}]?(?:)";
  bool first = true;
  for (const auto& unit : units) {
    if (unit.empty()) continue;
    if (!first) pattern += '|';
    first = false;
    for (const char c : unit) {
      if (std::string_view(R"(\.^$|?*+()[]{})").find(c) != std::string_view::npos) pattern += '\\';
      pattern += c;
    }
  }
  return first ? nullptr : regex(pattern + ")(?![A-Za-z])", PCRE2_CASELESS);
}

}  // namespace

bool short_code_number(std::u32string_view digits) {
  return short_number(digits);
}

bool code_reads_as_word(std::u32string_view letters, const NumberDictionary& known) {
  return reads_as_word(letters, known);
}

struct CodeRewrite::Patterns {
  std::unique_ptr<Regex> unit;
  std::unique_ptr<Regex> code = regex(R"((?<![\w.,/-])(#)?([A-Za-z0-9]+(?:-[A-Za-z0-9]+)+)(?![\w-]|[.,]\d))");
  std::unique_ptr<Regex> slashed = regex(R"((?<![\w.,/-])(\d+(?:/\d+){2,})(?![\w/]|[.,]\d))");
  std::unique_ptr<Regex> groups = regex(R"((?<![\w.,:/#+-])(?<plus>\+)?(?:(?<lead>[A-Z]{2}) )?(?<core>[A-Z0-9]*\d[A-Z0-9]*(?: [A-Z0-9]*\d[A-Z0-9]*)+)(?(lead)(?: (?<trail>[A-Z]{2})(?![\w]))?)(?![\w]|[.,:/-]\d|[\s\x{1c}-\x{1f}]?[%°]))");
};

CodeRewrite::CodeRewrite(std::span<const std::string> unit_names) : patterns_(std::make_unique<Patterns>()) {
  patterns_->unit = unit_pattern(unit_names);
}

CodeRewrite::~CodeRewrite() = default;

std::u32string CodeRewrite::rewrite(std::u32string_view text, const NumberDictionary& known) const {
  auto out = patterns_->code->sub_fn(String(text), [&](const String& s, const Match& m) {
    const bool hash = !m.group(s, 1).empty();
    const auto token = m.group(s, 2);
    const auto words = code_words(split(token, U'-'), s, m.s, hash, known);
    return words ? (hash ? U" number " : U" ") + *words + U" " : m.group(s, 0);
  });
  out = patterns_->slashed->sub_fn(out, [](const String& s, const Match& m) {
    const auto token = m.group(s, 1);
    return U" " + digit_groups(split(token, U'/')) + U" ";
  });
  return patterns_->groups->sub_fn(out, [&](const String& s, const Match& m) {
    return grouped(s, m, known, patterns_->unit.get());
  });
}

}  // namespace mm_tiny_voca

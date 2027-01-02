#include "telephone_version_rewrite.h"

#include "../mithi/phone/frontend/regex32.h"
#include "numbers.h"

#include <memory>
#include <stdexcept>

namespace mm_tiny_voca {
namespace {

using Text = std::u32string_view;
using String = std::u32string;
using Regex = mfe::Regex32;
using Match = Regex::Match;

constexpr std::string_view versioned =
    "version|ver|release|firmware|patch|kernel|build|python|node|nodejs|ios|ipados|macos|watchos|tvos|android|"
    "chrome|firefox|safari|java|php|ruby|rust|swift|kotlin|golang|django|rails|react|angular|vue|docker|"
    "kubernetes|ubuntu|debian|fedora|windows|linux|postgres|postgresql|mysql|redis|numpy|pytorch|tensorflow|cuda|"
    "xcode|gcc|clang|unity|minecraft|typescript|bluetooth|usb|hdmi|opengl|vulkan|directx|"
    "upgrade[ds]?|update[ds]?|downgrade[ds]?";

std::unique_ptr<Regex> regex(const std::string& pattern, uint32_t flags = 0) {
  std::string error;
  auto compiled = std::make_unique<Regex>(pattern, &error, flags);
  if (!compiled->ok()) throw std::invalid_argument("Dizione telephone/version pattern: " + error);
  return compiled;
}

std::string ascii_digits(Text input) {
  std::string result;
  result.reserve(input.size());
  for (auto c : input) result += static_cast<char>('0' + mfe::decimal_value(c));
  return result;
}

String read(Text input, NumberReading kind) {
  return mfe::from_utf8(speak_number(ascii_digits(input), kind));
}

String number_words(Text input) {
  const auto kind = input.size() > 18 || (input.size() > 1 && input.front() == U'0')
      ? NumberReading::Digits : NumberReading::Cardinal;
  return read(input, kind);
}

// In Dizione's digits(text, "oh"), only the ASCII character '0' gets "oh".
String oh_digits(Text input) {
  String result;
  for (size_t i = 0; i < input.size(); ++i) {
    if (i) result += U' ';
    if (input[i] == U'0') result += U"oh";
    else result += read(input.substr(i, 1), NumberReading::Digits);
  }
  return result;
}

String minor(Text input) {
  return input.starts_with(U'0') ? oh_digits(input) : read(input, NumberReading::Cardinal);
}

String spelled(Text input) { return U"\ue000" + String(input) + U"\ue001"; }

String phone(const String& s, const Match& match) {
  String result;
  for (size_t i = 1; i < match.g.size(); ++i) {
    const auto group = match.group(s, i);
    if (group.empty()) continue;
    result += result.empty() ? U" " : U", ";
    result += group == U"800" ? U"eight hundred" : oh_digits(group);
  }
  return result + U" ";
}

String dotted_version(const String& s, const Match& match) {
  String result = U" ";
  const auto prefix = match.group(s, 1), core = match.group(s, 2), suffix = match.group(s, 3);
  if (!prefix.empty()) result += spelled(prefix) + U" ";
  Text part = core;
  while (!part.empty()) {
    const auto dot = part.find(U'.');
    const auto value = part.substr(0, dot);
    result += value.size() > 2 ? read(value, NumberReading::Digits) : number_words(value);
    if (dot == Text::npos) break;
    result += U" point ";
    part.remove_prefix(dot + 1);
  }
  if (!suffix.empty()) result += U" dash " + number_words(suffix);
  return result + U" ";
}

struct Patterns {
  // Python whitespace includes U+001C–U+001F in addition to PCRE2's Unicode set.
  std::unique_ptr<Regex> full_phone = regex(
      R"((?<![\d-])(?:\+?(1)[-.\s\x{1c}-\x{1f}])?\(?(\d{3})\)?[-.\s\x{1c}-\x{1f}](\d{3})[-.\s\x{1c}-\x{1f}](\d{4})(?![\d-]))");
  std::unique_ptr<Regex> local_phone = regex(R"((?<![\w.,-])(\d{3})-(\d{4})(?![\w-]))");
  std::unique_ptr<Regex> dotted = regex(R"((?<![\w.])([vV])?(\d+(?:\.\d+){2,})(?:-(\d+)(?![\w-]|\.\d))?(?![\w]))");
  std::unique_ptr<Regex> short_version = regex(R"((?<![\w.])([vV])(\d+)\.(\d{2,3})(?!\d|\.\d|\w))");
  std::unique_ptr<Regex> contextual = regex("\\b(" + std::string(versioned) +
      R"()(\.?[\s\x{1c}-\x{1f}](?:(?:from|to)[\s\x{1c}-\x{1f}])?)(\d+)\.(\d{2,3})(?:([\s\x{1c}-\x{1f}](?:to|or|and)[\s\x{1c}-\x{1f}])(\d+)\.(\d{2,3}))?(?!\d|\.\d|[\s\x{1c}-\x{1f}]?%|[\s\x{1c}-\x{1f}](?:percent|million|billion)\b))", PCRE2_CASELESS);
};

}  // namespace

std::u32string rewrite_telephone_versions(std::u32string_view text) {
  static const Patterns patterns;
  auto out = patterns.full_phone->sub_fn(String(text), phone);
  out = patterns.local_phone->sub_fn(out, phone);
  out = patterns.dotted->sub_fn(out, dotted_version);
  out = patterns.short_version->sub_fn(out, [](const String& s, const Match& m) {
    return U" " + spelled(m.group(s, 1)) + U" " + read(m.group(s, 2), NumberReading::Cardinal) +
           U" point " + minor(m.group(s, 3)) + U" ";
  });
  return patterns.contextual->sub_fn(out, [](const String& s, const Match& m) {
    auto result = m.group(s, 1) + m.group(s, 2) + read(m.group(s, 3), NumberReading::Cardinal) +
        U" point " + minor(m.group(s, 4));
    const auto conjunction = m.group(s, 5);
    if (!conjunction.empty()) {
      result += conjunction + read(m.group(s, 6), NumberReading::Cardinal) + U" point " + minor(m.group(s, 7));
    }
    return result + U" ";
  });
}

}  // namespace mm_tiny_voca

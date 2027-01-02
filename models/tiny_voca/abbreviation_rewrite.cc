#include "abbreviation_rewrite.h"

#include "code_rewrite.h"
#include "numbers.h"
#include "../mithi/phone/frontend/regex32.h"

#include <algorithm>
#include <memory>
#include <sstream>
#include <stdexcept>

namespace mm_tiny_voca {
namespace {

using Text = std::u32string_view;
using String = std::u32string;
using Regex = mfe::Regex32;
using Match = Regex::Match;

constexpr std::string_view starters = "the he she it i we they this that there but and in on at a an if when what why how who my our "
    "you then so now after before however";
constexpr std::string_view numbered = "ref reference serial account order invoice tracking part model phone tel fax id room flight case "
    "ticket policy licence license booking customer vat tax reg registration";

std::unique_ptr<Regex> regex(std::string pattern) {
  std::string error;
  auto compiled = std::make_unique<Regex>(pattern, &error);
  if (!compiled->ok()) throw std::invalid_argument("Dizione abbreviation pattern: " + error);
  return compiled;
}

bool word_in(std::string_view table, std::string_view word) {
  if (word.empty()) return false;
  for (auto i = table.find(word); i != table.npos; i = table.find(word, i + 1)) {
    if ((!i || table[i - 1] == ' ') && (i + word.size() == table.size() || table[i + word.size()] == ' ')) return true;
  }
  return false;
}

std::string lowered(Text word) { return mfe::to_utf8(mfe::lower(String(word))); }
String spelled(Text value) { return U"\ue000" + String(value) + U"\ue001"; }

struct Patterns {
  std::unique_ptr<Regex> digit_chat = regex(R"((?<![\w/'])[A-Za-z0-9/]*[0-9/][A-Za-z0-9/]*(?![\w/']))");
  std::unique_ptr<Regex> dotted = regex(R"(\b((?:[A-Za-z]\.){2,}))");
  std::unique_ptr<Regex> abbreviation = regex(R"(\b([A-Za-z]{1,6})\b(\.?)(?![A-Za-z'’]))");
  std::unique_ptr<Regex> glued = regex(R"((?<![\w'.])(?=[A-Za-z0-9]*[A-Za-z])(?=[A-Za-z0-9]*\d)[A-Za-z0-9]+(?![\w']|\.\d))");
  std::unique_ptr<Regex> title_before = regex(R"([A-Z][a-z]+[\s\x{1c}-\x{1f}]+$)");
  std::unique_ptr<Regex> numbered_before = regex(R"(([A-Za-z]+)\.?[\s\x{1c}-\x{1f}]+$)");
  std::unique_ptr<Regex> next_word = regex(R"([\s\x{1c}-\x{1f}]*([A-Za-z]+|\d))");
  std::unique_ptr<Regex> first_word = regex(R"([A-Za-z']+)");
  std::unique_ptr<Regex> letter_digits = regex(R"([A-Za-z]+|\d+)");
};

const Patterns& patterns() {
  static const Patterns patterns;
  return patterns;
}

String dotted(const String& text, const Match& match) {
  auto letters = match.group(text, 0);
  std::erase(letters, U'.');
  const auto key = lowered(letters);
  const auto words = key == "eg" ? String(U"for example") : key == "ie" ? String(U"that is") : spelled(mfe::upper(letters));
  auto following = Text(text).substr(match.e);
  while (!following.empty() && mfe::isspace(following.front())) following.remove_prefix(1);
  Match first;
  const String tail(following);
  const bool end = tail.empty() || (mfe::isupper_c(tail.front()) && patterns().first_word->search(tail, 0, &first, true) &&
                                    word_in(starters, lowered(first.group(tail, 0))));
  return U" " + words + (end && text[match.e - 1] == U'.' ? U" ." : U"") + U" ";
}

String abbreviation(const String& text, const Match& match, const Abbreviations& table) {
  const auto token = match.group(text, 1);
  const bool stop = !match.group(text, 2).empty();
  const auto key = lowered(token);
  const auto found = table.find(key);
  if (found == table.end() && key != "st" && key != "dr") return match.group(text, 0);
  // The publisher checks the original suffix, not text written by any earlier match.
  Match next_word, prior;
  String following = text.substr(match.e);
  const auto next = patterns().next_word->search(text, match.e, &next_word, true)
      ? next_word.group(text, 1) : String{};
  const bool capital_next = !next.empty() && mfe::isupper_c(next.front());
  const bool ends = std::all_of(following.begin(), following.end(), mfe::isspace);
  if ((key == "st" || key == "dr") && mfe::isupper_c(token.front())) {
    if (capital_next && (stop || key == "dr")) return key == "st" ? U" saint " : U" doctor ";
    if (stop && patterns().title_before->search(text.substr(0, match.s), 0, &prior)) {
      return String(key == "st" ? U" street" : U" drive") + (ends ? U" ." : U" ");
    }
    return match.group(text, 0);
  }
  if (found == table.end()) return match.group(text, 0);
  const auto& [context, expansion] = found->second;
  const bool number_next = !next.empty() && mfe::isdigit(next.front());
  if (context == "title") {
    if (!mfe::isupper_c(token.front()) || !(capital_next || stop)) return match.group(text, 0);
  } else if (context == "number") {
    const auto before = text.substr(0, match.s);
    if (!stop || !(number_next || (key == "no" && patterns().numbered_before->search(before, 0, &prior) &&
                                   word_in(numbered, lowered(prior.group(before, 1)))))) return match.group(text, 0);
  } else if (!stop || (context == "small" && mfe::isupper(token))) {
    return match.group(text, 0);
  } else if (word_in("mar sun sat jan dec max min est no", key) && !mfe::isupper_c(token.front()) && !number_next) {
    if (!(word_in("max min est", key) && !next.empty() && mfe::islower_c(next.front()))) return match.group(text, 0);
  }
  const auto words = key == "est" && !number_next ? U"estimated" : mfe::from_utf8(expansion);
  const bool end = context != "title" && (ends || (capital_next && word_in(starters, lowered(next))));
  return U" " + words + (end ? U" ." : U"") + U" ";
}

String glued(const String& text, const Match& match, const NumberDictionary& known) {
  const auto token = match.group(text, 0);
  String out;
  for (const auto& part : patterns().letter_digits->finditer(token)) {
    const auto value = part.group(token, 0);
    out += U' ';
    if (mfe::isdecimal(value.front())) {
      out += mfe::from_utf8(speak_number(mfe::to_utf8(value),
          short_code_number(value) ? NumberReading::Cardinal : NumberReading::Digits));
    } else if (value.size() == 1 || ((mfe::isupper(value) || value.size() <= 3) && !code_reads_as_word(value, known))) {
      out += spelled(value);
    } else {
      out += value;
    }
  }
  return out + U' ';
}

}  // namespace

std::u32string rewrite_digit_chat_forms(std::u32string_view text, const ChatWords& chat) {
  return patterns().digit_chat->sub_fn(String(text), [&](const String& input, const Match& match) {
    const auto token = match.group(input, 0);
    const auto entry = chat.find(lowered(token));
    if (entry == chat.end()) return token;
    if (entry->second.expansion == "-") return String(U" ");
    String answer = U" ";
    std::istringstream words(entry->second.expansion);
    for (std::string part; words >> part;) {
      if (part.starts_with('*')) answer += spelled(mfe::from_utf8(part.substr(1)));
      else answer += mfe::from_utf8(part);
      answer += U' ';
    }
    return answer;
  });
}

std::u32string rewrite_abbreviations(std::u32string_view text, const Abbreviations& abbreviations,
                                     const NumberDictionary& known) {
  const auto& p = patterns();
  String out(text);
  if (text.find(U'.') != Text::npos) out = p.dotted->sub_fn(out, dotted);
  out = p.abbreviation->sub_fn(out, [&](const String& s, const Match& m) { return abbreviation(s, m, abbreviations); });
  if (std::any_of(out.begin(), out.end(), mfe::isdecimal)) {
    out = p.glued->sub_fn(out, [&](const String& s, const Match& m) { return glued(s, m, known); });
  }
  return out;
}

}  // namespace mm_tiny_voca

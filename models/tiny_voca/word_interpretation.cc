#include "word_interpretation.h"

#include "numbers.h"

#include <algorithm>
#include <array>
#include <regex>
#include <sstream>

namespace mm_tiny_voca {
namespace {

using Text = std::string_view;
using Words = std::vector<InterpretedWord>;

bool upper(char c) { return c >= 'A' && c <= 'Z'; }
bool lower_letter(char c) { return c >= 'a' && c <= 'z'; }
bool letter(char c) { return upper(c) || lower_letter(c); }

std::string lower(Text raw) {
  std::string result(raw);
  for (char& c : result) if (upper(c)) c += 'a' - 'A';
  return result;
}

bool uppercase(Text word) {
  return std::none_of(word.begin(), word.end(), lower_letter) && std::any_of(word.begin(), word.end(), upper);
}

bool letters_only(Text word) { return !word.empty() && std::all_of(word.begin(), word.end(), letter); }

bool among(Text value, std::initializer_list<Text> list) {
  return std::find(list.begin(), list.end(), value) != list.end();
}

bool initialism(Text value) {
  return among(value, {"US","IT","AI","ID","UN","EU","UK","LA","AD","BC","AM","PM","OS","PE","PA","MA","LED","SAT","RIP","ER"});
}

InterpretedWord word(Text text, Text raw, bool spelled = false, bool attach = false) {
  return {std::string(text), std::string(raw), attach, spelled, std::nullopt};
}

std::vector<std::string> unstretched(Text raw) {
  std::vector<std::pair<char, size_t>> runs;
  for (char c : raw) {
    if (!runs.empty() && runs.back().first == c) ++runs.back().second;
    else runs.emplace_back(c, 1);
  }
  if (std::none_of(runs.begin(), runs.end(), [](const auto& run) { return run.second >= 3; })) return {};
  const auto [last, size] = runs.back();
  const bool liked = (size >= 3 && Text("lfsz").find(last) != Text::npos) ||
      (runs.size() == 1 && last == 'm') ||
      (size >= 3 && raw.size() - size == 1 && raw.front() == 't' && last == 'o');
  std::vector<std::string> result;
  for (bool double_inside : {true, false}) {
    for (bool double_final : {liked, !liked}) {
      std::string candidate;
      for (size_t i = 0; i < runs.size(); ++i) {
        const auto [c, count] = runs[i];
        candidate.append(count < 3 ? count : 1 + (i + 1 == runs.size() ? double_final : double_inside), c);
      }
      if (std::find(result.begin(), result.end(), candidate) == result.end()) result.push_back(std::move(candidate));
    }
  }
  return result;
}

Words expanded(Text expansion, Text raw, bool chat) {
  Words result;
  std::istringstream input{std::string(expansion)};
  for (std::string part; input >> part;) {
    const bool spell = chat && part.starts_with('*');
    if (spell) result.push_back(word(lower(Text(part).substr(1)), raw, true));
    else result.push_back(word(lower(part), chat ? Text(part) : raw));
  }
  return result;
}

}  // namespace

std::vector<InterpretedWord> expand_chat_word(std::string_view expansion, std::string_view raw) {
  return expansion == "-" ? Words{} : expanded(expansion, raw, true);
}

std::vector<InterpretedWord> interpret_word(std::string_view raw, const WordContext& context,
                                           const ChatWords& chat, const IsWrittenWord& known) {
  const auto folded = lower(raw);
  if (const auto row = chat.find(folded); row != chat.end() && !row->second.reply_only &&
      (raw.size() > 1 || (raw.size() == 1 && lower_letter(raw.front())))) {
    return expand_chat_word(row->second.expansion, raw);
  }
  constexpr std::pair<Text, Text> romans[] = {{"II","2"},{"III","3"},{"IV","4"},{"VI","6"},{"VII","7"},
      {"VIII","8"},{"IX","9"},{"XI","11"},{"XII","12"},{"XIII","13"},{"XIV","14"},{"XV","15"},
      {"XVI","16"},{"XVIII","18"},{"XX","20"}};
  if (!context.previous.empty() && upper(context.previous.front())) {
    const auto roman = std::find_if(std::begin(romans), std::end(romans), [&](const auto& pair) { return pair.first == raw; });
    if (roman != std::end(romans)) {
      const bool cardinal = among(lower(context.previous), {"war","chapter","part","book","volume","act","scene","section",
          "phase","type","class","level","stage","title","article","appendix","world"});
      auto reading = speak_number(roman->second, cardinal ? NumberReading::Cardinal : NumberReading::Ordinal);
      return expanded(cardinal ? reading : "the " + reading, raw, false);
    }
  }
  const bool possessive = folded.ends_with("'s");
  const auto stem = possessive ? raw.substr(0, raw.size() - 2) : raw;
  if (stem.size() == 1 && letter(stem.front())) {
    const bool label = stem == "A" && !context.previous.empty() && (!context.following_word || (!context.fresh_sentence &&
        among(lower(context.previous), {"plan","vitamin","grade","type","option","class","section","part","team","group",
            "exhibit","appendix","point","model","series","hepatitis","level"})));
    return {among(stem, {"a","A","I","i"}) && !possessive && !label ? word(lower(stem), raw) : word(folded, raw, true)};
  }
  if (stem.size() > 2 && among(stem.substr(0, 1), {"S","s","Z","z"}) &&
      std::all_of(folded.begin(), folded.end(), [&](char c) { return c == folded.front(); }) &&
      (context.all_caps || !uppercase(stem))) {
    auto sound = word(folded, raw);
    sound.inline_phones = std::vector<Phone>{{phone_token(folded.substr(0, 1)), 0}};
    return {std::move(sound)};
  }
  if (stem.size() >= 2 && stem.size() <= 5 && uppercase(stem) && letters_only(stem) &&
      (!context.all_caps || !known(lower(stem))) && (initialism(stem) || !known(lower(stem)))) {
    return {word(folded, raw, true)};
  }
  auto no_apostrophes = std::string(raw);
  std::erase(no_apostrophes, '\'');
  if (!letters_only(no_apostrophes)) return {};

  static const std::regex capital_end("[a-z]+(?:[A-Z][a-z]+)*[A-Z]{2,}(?:'s)?");
  const bool capitals = std::regex_match(raw.begin(), raw.end(), capital_end);
  if (capitals || !known(folded)) {
    if (!capitals) {
      for (const auto& candidate : unstretched(folded)) if (known(candidate)) return {word(candidate, raw)};
    }
    static const std::regex camel("[A-Z]?[a-z']+|[A-Z]+(?![a-z])");
    using Iterator = std::regex_iterator<Text::const_iterator>;
    std::vector<Text> parts;
    size_t consumed = 0;
    for (Iterator it(raw.begin(), raw.end(), camel), end; it != end; ++it) {
      if (static_cast<size_t>(it->position()) != consumed) break;
      const auto part = raw.substr(consumed, it->length());
      consumed += part.size();
      parts.push_back(part);
    }
    if (consumed != raw.size() || parts.size() < 2) return {word(folded, raw)};
    Words result;
    for (const auto part : parts) {
      const auto folded_part = lower(part);
      const bool spelled = part.size() == 1 || (capitals && uppercase(part) && initialism(part)) ||
          (uppercase(part) && !known(folded_part));
      if (capitals && !result.empty() && result.back().spell && (spelled || part == "'s")) {
        result.back().text += folded_part;
        result.back().raw += part;
      } else {
        result.push_back(word(folded_part, part, spelled, !result.empty()));
      }
    }
    return result;
  }
  return {word(folded, raw)};
}

}  // namespace mm_tiny_voca

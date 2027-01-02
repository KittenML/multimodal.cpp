#include "sentence.h"

#include <algorithm>
#include <array>
#include <utility>

namespace mm_tiny_voca {
namespace {

void apply_stress(ClauseUnit& unit, bool first, bool last, bool primary_follows) {
  const auto remove = [&] {
    for (auto& phone : unit.phones) phone.stress = 0;
  };
  const auto promote = [&] {
    if (unit.final) unit.phones = *unit.final;
    else promote_word_stress(unit.phones);
  };
  switch (unit.stress_class) {
    case StressClass::AsWritten: break;
    case StressClass::Unstressed: remove(); break;
    case StressClass::UnstressedUnlessFinal: last ? promote() : remove(); break;
    case StressClass::UnstressedBeforePrimary: primary_follows ? remove() : promote(); break;
    case StressClass::SecondaryUnlessNoPrimary: if (!primary_follows) promote(); break;
    case StressClass::SecondaryAtStart:
      if (!primary_follows) promote();
      else if (!first) remove();
      break;
    case StressClass::PrimaryIfFinal: if (last) promote(); break;
  }
}

void join_units(ClauseUnit& unit, const ClauseUnit& following) {
  if (unit.phones.empty() || following.phones.empty() || !is_vowel(following.phones.front().token)) return;

  static const auto schwa = phone_token("ə"), near = phone_token("ɪ"), foot = phone_token("ʊ");
  static const auto r = phone_token("ɹ"), t = phone_token("t"), flap = phone_token("ɾ");
  static const std::array rhotic{phone_token("ɚ"), phone_token("ɜː"), phone_token("aɪɚ")};
  static const std::array splits{
      std::pair{phone_token("ɑːɹ"), phone_token("ɑː")}, std::pair{phone_token("ɔːɹ"), phone_token("ɔː")},
      std::pair{phone_token("oːɹ"), phone_token("oː")}, std::pair{phone_token("ɪɹ"), phone_token("ɪ")},
      std::pair{phone_token("ɛɹ"), phone_token("ɛ")}, std::pair{phone_token("ʊɹ"), phone_token("ʊ")},
  };
  const auto last_space = unit.word.find_last_of(' ');
  const auto previous_word = last_space == std::string_view::npos ? unit.word : unit.word.substr(last_space + 1);
  const auto next_word = following.word.substr(0, following.word.find(' '));
  auto& last = unit.phones.back();
  if (last.token == schwa && previous_word == "the") {
    last.token = near;
    return;
  }
  if (last.token == schwa && previous_word == "to") {
    last.token = foot;
    return;
  }
  if (next_word == "and" || next_word == "or" || next_word == "if") return;
  const auto split = std::find_if(splits.begin(), splits.end(), [&](const auto& pair) { return pair.first == last.token; });
  if (split != splits.end()) {
    last.token = split->second;
    unit.phones.push_back({r, 0});
  } else if (std::find(rhotic.begin(), rhotic.end(), last.token) != rhotic.end()) {
    unit.phones.push_back({r, 0});
  } else if (last.token == t && (unit.word == "it" || unit.word == "at") && unit.phones.size() > 1 &&
             is_vowel(unit.phones[unit.phones.size() - 2].token)) {
    last = {flap, 0};
  }
}

}  // namespace

std::vector<std::vector<Phone>> resolve_clause(std::span<ClauseUnit> units) {
  bool primary_follows = false;
  bool has_stress = false;
  for (std::size_t next = units.size(); next > 0; --next) {
    auto& unit = units[next - 1];
    apply_stress(unit, next == 1, next == units.size(), primary_follows);
    for (const auto& phone : unit.phones) {
      primary_follows |= phone.stress == 1;
      has_stress |= phone.stress != 0;
    }
  }
  if (!has_stress) {
    for (auto unit = units.rbegin(); unit != units.rend(); ++unit) {
      if (std::any_of(unit->phones.begin(), unit->phones.end(), [](const Phone& phone) { return is_vowel(phone.token); })) {
        promote_word_stress(unit->phones);
        break;
      }
    }
  }

  std::vector<std::vector<Phone>> groups;
  for (std::size_t i = 0; i < units.size(); ++i) {
    auto& unit = units[i];
    if (i + 1 < units.size()) join_units(unit, units[i + 1]);
    if (unit.attach && !groups.empty()) groups.back().insert(groups.back().end(), unit.phones.begin(), unit.phones.end());
    else groups.push_back(unit.phones);
  }
  std::erase_if(groups, [](const auto& group) { return group.empty(); });
  return groups;
}

}  // namespace mm_tiny_voca

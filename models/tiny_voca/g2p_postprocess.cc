#include "g2p_postprocess.h"

#include <algorithm>
#include <array>
#include <stdexcept>

namespace mm_tiny_voca {
namespace {

bool vowel(std::string_view phone) {
  return !phone.empty() && phone.back() >= '0' && phone.back() <= '2';
}

std::optional<std::vector<std::string>> align(std::string_view word, std::span<const std::string> phones,
                                              const G2PAlignment& alignment) {
  constexpr size_t max_run = 4;
  constexpr double low = -1e18;
  const auto count = phones.size();
  const auto letters = word.size();
  if (count == 0 || (letters / max_run > count) || (letters / max_run == count && letters % max_run != 0)) {
    return std::nullopt;
  }
  const auto width = letters + 1;
  std::vector<double> previous(width, low), row(width, low);
  std::vector<std::vector<uint8_t>> trace(count, std::vector<uint8_t>(width));
  previous[0] = 0.0;
  for (size_t phone = 0; phone < count; ++phone) {
    const auto& symbol = phones[phone];
    const auto known = alignment.find(symbol.substr(0, symbol.size() - vowel(symbol)));
    std::fill(row.begin(), row.end(), low);
    for (size_t end = 0; end <= letters; ++end) {
      for (size_t len = 0; len <= std::min(end, max_run); ++len) {
        if (previous[end - len] <= low) continue;
        double score = -14.0 - 2.0 * (len == 0 ? 1 : len - 1);
        if (known != alignment.end()) {
          const auto item = known->second.find(std::string(word.substr(end - len, len)));
          if (item != known->second.end()) score = item->second;
        }
        const double value = previous[end - len] + score;
        // On ties, keep the earlier candidate, whose final run is shorter.
        if (value > row[end]) {
          row[end] = value;
          trace[phone][end] = static_cast<uint8_t>(len);
        }
      }
    }
    previous.swap(row);
  }
  if (previous.back() <= low) return std::nullopt;
  std::vector<std::string> runs(count);
  size_t end = letters;
  for (size_t phone = count; phone > 0; --phone) {
    const auto count_letters = trace[phone - 1][end];
    runs[phone - 1] = word.substr(end - count_letters, count_letters);
    end -= count_letters;
  }
  return runs;
}

std::vector<Phone> spell(std::string_view lower_word, const G2PLetterNames& names) {
  const bool possessive = lower_word.ends_with("'s");
  if (possessive) lower_word.remove_suffix(2);
  std::vector<Phone> out;
  size_t previous_count = 0;
  for (char letter : lower_word) {
    const auto name = names.find(letter);
    if (name == names.end()) continue;
    for (size_t i = previous_count; i < out.size(); ++i) {
      if (out[i].stress != 0) out[i].stress = 2;
    }
    previous_count = out.size();
    out.insert(out.end(), name->second.begin(), name->second.end());
  }
  if (possessive && !out.empty()) {
    // TinyVoca token IDs for Dizione's plural allomorph inventory.
    constexpr std::array sibilants{27, 28, 29, 30, 39, 40};
    constexpr std::array voiceless{17, 19, 21, 23, 25, 42};
    const auto last = out.back().token;
    if (std::find(sibilants.begin(), sibilants.end(), last) != sibilants.end()) {
      out.push_back({46, 0});  // ᵻ
      out.push_back({28, 0});  // z
    } else {
      out.push_back({std::find(voiceless.begin(), voiceless.end(), last) != voiceless.end() ? 27 : 28, 0});
    }
  }
  return out;
}

}  // namespace

G2PPronunciationInput prepare_g2p_pronunciation(std::span<const int32_t> labels,
                                                std::span<const std::string> inventory,
                                                std::string_view spellable, std::string_view lower_word,
                                                const G2PAlignment& alignment, const G2PLetterNames& letter_names) {
  G2PPronunciationInput result;
  result.arpabet.reserve(labels.size());
  for (auto label : labels) {
    if (label <= 0 || static_cast<size_t>(label) > inventory.size() || inventory[label - 1].empty()) {
      throw std::invalid_argument("invalid Dizione CTC symbol ID");
    }
    result.arpabet.push_back(inventory[label - 1]);
  }
  for (size_t i = 0; i < result.arpabet.size(); ++i) {
    if (result.arpabet[i] == "R" && (i == 0 || !vowel(result.arpabet[i - 1])) &&
        (i + 1 == result.arpabet.size() || !vowel(result.arpabet[i + 1]))) {
      result.arpabet[i] = "ER0";
    }
  }
  if (std::none_of(result.arpabet.begin(), result.arpabet.end(), vowel)) {
    result.fallback = spell(lower_word, letter_names);
  } else {
    result.runs = align(spellable, result.arpabet, alignment);
  }
  return result;
}

std::optional<std::vector<std::string>> align_g2p_arpabet(std::string_view spelling,
                                                          std::span<const std::string> arpabet,
                                                          const G2PAlignment& alignment) {
  return align(spelling, arpabet, alignment);
}

std::vector<Phone> spell_g2p_word(std::string_view lower_word, const G2PLetterNames& names) {
  return spell(lower_word, names);
}

void promote_g2p_stress(std::span<Phone> phones) {
  if (std::any_of(phones.begin(), phones.end(), [](const Phone& p) { return p.stress == 1; })) return;
  const auto marked = std::find_if(phones.rbegin(), phones.rend(), [](const Phone& p) { return p.stress == 2; });
  if (marked != phones.rend()) {
    marked->stress = 1;
    return;
  }
  const auto first = std::find_if(phones.begin(), phones.end(), [](const Phone& p) {
    return p.token >= 43 && p.token < 76;
  });
  if (first != phones.end()) first->stress = 1;
}

}  // namespace mm_tiny_voca

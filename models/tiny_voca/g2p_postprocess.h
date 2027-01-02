#pragma once

#include "lexicon.h"

#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <unordered_map>

namespace mm_tiny_voca {

using G2PAlignment = std::unordered_map<std::string, std::unordered_map<std::string, double>>;
using G2PLetterNames = std::unordered_map<char, std::vector<Phone>>;

struct G2PPronunciationInput {
  std::vector<std::string> arpabet;
  std::optional<std::vector<std::string>> runs;
  std::optional<std::vector<Phone>> fallback;
};

// spellable is the publisher-normalized letter sequence used by the decoder.
// lower_word is the lowercase original spelling used for the letter fallback.
G2PPronunciationInput prepare_g2p_pronunciation(std::span<const int32_t> labels,
                                                std::span<const std::string> inventory,
                                                std::string_view spellable, std::string_view lower_word,
                                                const G2PAlignment& alignment, const G2PLetterNames& letter_names);

// Align authored ARPABET without altering any symbols.
std::optional<std::vector<std::string>> align_g2p_arpabet(std::string_view spelling,
                                                          std::span<const std::string> arpabet,
                                                          const G2PAlignment& alignment);

std::vector<Phone> spell_g2p_word(std::string_view lower_word, const G2PLetterNames& names);

// Apply Dizione's citation stress promotion to phones after conversion.
void promote_g2p_stress(std::span<Phone> phones);

}  // namespace mm_tiny_voca

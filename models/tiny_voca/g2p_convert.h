#pragma once

#include "g2p_postprocess.h"

namespace mm_tiny_voca {

bool is_dizione_arpabet(std::span<const std::string> symbols);

// Convert aligned CMUdict symbols to Dizione's citation-form phone inventory.
// With no alignment, spelling-based rules use their publisher defaults.
std::vector<Phone> convert_g2p_pronunciation(std::string_view spelling,
                                             std::span<const std::string> arpabet,
                                             const std::optional<std::vector<std::string>>& runs);

}  // namespace mm_tiny_voca

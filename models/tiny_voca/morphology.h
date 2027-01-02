#pragma once

#include "lexicon.h"

#include <functional>
#include <span>

namespace mm_tiny_voca {

using MorphologyLookup = std::function<std::optional<std::vector<Phone>>(std::string_view)>;

std::vector<Phone> plural_phones(std::span<const Phone> stem);
std::vector<Phone> compound_phones(std::span<const Phone> first, std::span<const Phone> second);

// Mirrors Dizione derive on normalized bare words. The caller supplies
// ordinary dictionary pronunciation lookup and, optionally, compound eligibility.
std::optional<std::vector<Phone>> derive_phones(std::string_view word, const MorphologyLookup& lookup,
                                                const MorphologyLookup& compound_part = {});

}  // namespace mm_tiny_voca

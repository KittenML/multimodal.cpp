#pragma once

#include "lexicon.h"

namespace mm_tiny_voca {

enum class StressClass {
  AsWritten,
  Unstressed,
  UnstressedUnlessFinal,
  UnstressedBeforePrimary,
  SecondaryUnlessNoPrimary,
  SecondaryAtStart,
  PrimaryIfFinal,
};

struct ClauseUnit {
  std::string_view word;
  std::vector<Phone> phones;
  StressClass stress_class = StressClass::AsWritten;
  std::optional<std::vector<Phone>> final;
  bool attach = false;
};

// Resolve stress and boundary sounds in one already pronounced clause. Each
// resulting group is one spoken word for tokenize_pronunciation.
std::vector<std::vector<Phone>> resolve_clause(std::span<ClauseUnit> units);

}  // namespace mm_tiny_voca

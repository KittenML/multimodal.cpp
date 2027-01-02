#pragma once

#include "g2p_postprocess.h"

#include <ggml-backend.h>

namespace mm_tiny_voca {

class Pack;

struct G2PWordTables {
  std::string letters;               // Ordered letters from g2p.json, excluding padding.
  std::vector<std::string> symbols;  // Ordered ARPABET labels from g2p.json, excluding blank.
  int convolutions = 0;
  int recurrent_layers = 0;
  G2PAlignment alignment;
  G2PLetterNames letter_names;
};

// Native equivalent of Dizione Phonemizer.guess() for a normalized lowercase
// ASCII bare word. The caller owns tables prepared from the pinned assets and
// provides the same backend used to load the Pack. Returns citation phones.
std::vector<Phone> guess_g2p_word(const Pack& pack, ggml_backend_t backend, const G2PWordTables& tables,
                                  std::string_view word);

}  // namespace mm_tiny_voca

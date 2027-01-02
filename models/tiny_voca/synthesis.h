#pragma once

#include "citation_frontend.h"
#include "g2p_word.h"
#include "inference.h"
#include "pack.h"
#include "raw_rewrite.h"

#include <functional>

namespace mm_tiny_voca {

class Synthesizer {
 public:
  Synthesizer(const std::filesystem::path& path, ggml_backend_t backend);
  uint32_t sample_rate() const { return pack_.sampling_rate(); }
  PronunciationTokens pronounce(std::string_view text);
  void clear_pronunciation_cache() { citation_.clear_cache(); }
  std::vector<float> synthesize(std::string_view text, SynthesisOptions options, const std::function<bool()>& cancelled);

 private:
  Pack pack_;
  Lexicon lexicon_;
  LexicalTables lexical_;
  Exceptions exceptions_;
  G2PWordTables g2p_;
  Homographs homographs_;
  RawRewrite rewrite_;
  CitationFrontend citation_;
  Inference inference_;
};

}  // namespace mm_tiny_voca

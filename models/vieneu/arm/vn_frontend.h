// models/vieneu/arm/vn_frontend.h: the VieNeu-TTS v3 Turbo text frontend in C++ (host-portable, no
// Python). A port of the vendor package @ 22dd2ef (vieneu_utils/phonemize_text.py + core_utils.py chunking) on top of
// SEA-G2P's own C ABI (sea_g2p.h; Apache-2.0, built from the crate with --features capi, same normaliser/G2P code as
// the vendor's pinned sea-g2p 0.9.1 wheel):
//   chunk_text()      = normalize_to_chunks_v3_with_gaps(text, max_chars=256, min_chunk_chars=20)
//   phonemize_chunk() = phonemize_text_with_emotions(chunk)
//   gap_seconds()     = core_utils.gaps_to_silence (V3_GAP_SILENCE)
// Parity gate (tools/vn_frontend_test): 0 diffs in chunks, gaps and phonemes vs the vendor Python on the board corpus.
#pragma once

#include <memory>
#include <string>
#include <string_view>
#include <vector>

struct SeaG2p;

namespace vc::vieneu {

class TextFrontend {
 public:
  ~TextFrontend();
  // dict_path: sea_g2p.bin (the dictionary shipped with SEA-G2P). Returns null with *err on failure.
  static std::unique_ptr<TextFrontend> open(const std::string& dict_path, std::string* err);

  struct Chunks {
    std::vector<std::string> chunks;
    std::vector<std::string> gaps;  // "para" | "sentence" | "minor", size = chunks - 1
  };
  Chunks chunk_text(std::string_view text, int max_chars = 256, int min_chunk_chars = 20) const;
  std::string phonemize_chunk(std::string_view chunk) const;
  static double gap_seconds(const std::string& gap);

  // the C ABI calls (exposed for the parity tool)
  std::string normalize(std::string_view text, bool punc_norm) const;
  std::string phonemize(std::string_view text, bool punc_norm) const;
  static std::string punc_norm(std::string_view text);

 private:
  TextFrontend() = default;
  SeaG2p* h_ = nullptr;
};

}  // namespace vc::vieneu

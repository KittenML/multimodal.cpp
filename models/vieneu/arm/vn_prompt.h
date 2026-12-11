// models/vieneu/arm/vn_prompt.h: VieNeu-TTS v3 Turbo prompt assembly in C++ (host-portable, no
// ISA code, no Python). Mirrors the vendor package @ 22dd2ef:
//   - PhonemeTokenizer: tokenizer.json (added special tokens split first; NFC normaliser assumed satisfied by the
//     SEA-G2P output, checked by the parity tool; Qwen-style Split regex, Isolated; ByteLevel(use_regex=false);
//     BPE with 119 merges; 419 ids; unknown symbols -> <|unk|>), encode(add_special_tokens=False).
//   - build_rows: OnnxV3LiteEngine._build_rows (text slot [style, TPS, phones..., TPE] + reference-code rows).
//   - embed_rows: OnnxV3LiteEngine._embed_rows, same fp32 addition order (text_emb, then audio_emb[0..15] for valid
//     slots, then the speaker anchor), so the result is bit-identical to numpy on the same tables.
//   - max_expected_frames: vieneu_utils.core_utils.max_expected_frames (frame cap per chunk).
#pragma once

#include <cstdint>
#include <string>
#include <string_view>
#include <unordered_map>
#include <utility>
#include <vector>

namespace vc::vieneu {

class PhonemeTokenizer {
 public:
  // text = tokenizer.json contents. Returns false with *err on a layout this port does not implement.
  bool load_json(std::string_view text, std::string* err);
  std::vector<int32_t> encode(std::string_view s) const;
  int32_t id_of(const std::string& token) const;  // -1 if absent

 private:
  void encode_plain(std::string_view s, std::vector<int32_t>* out) const;  // no special tokens inside
  void bpe_piece(std::string_view bytes, std::vector<int32_t>* out) const;
  std::unordered_map<std::string, int32_t> vocab_;
  std::unordered_map<std::string, int32_t> merge_rank_;  // key: left + "\x20" + right (byte-level chars, no spaces)
  std::vector<std::pair<std::string, int32_t>> specials_;  // added tokens, longest first
  std::string byte_char_[256];
  int32_t unk_ = -1;
};

struct PromptConfig {
  int n_vq = 16;
  int hidden = 768;
  int audio_pad = 1024;
  int text_prompt_start = 3;
  int text_prompt_end = 4;
  int ref_slot = 7;
  int style = 16;  // default_style_token_id (natural style)
};

// rows: T x (n_vq + 1) int32, row-major. ref_codes: n_ref x n_vq (may be null / 0).
std::vector<int32_t> build_rows(const PromptConfig& c, const std::vector<int32_t>& phone_ids, const int32_t* ref_codes,
                                int n_ref);

// out: T x hidden fp32. text_emb: [vocab][hidden] bf16 bits, audio_emb: [n_vq][audio_vocab][hidden] bf16 bits.
void embed_rows(const PromptConfig& c, const std::vector<int32_t>& rows, const uint16_t* text_emb,
                const uint16_t* audio_emb, int audio_vocab, const float* anchor, float* out);

int max_expected_frames(std::string_view phonemes);
int syllable_count(std::string_view phonemes);

// UTF-8 helpers shared with the frontend.
bool utf8_next(std::string_view s, size_t* i, uint32_t* cp);
bool uni_is_letter(uint32_t cp);  // \p{L}
bool uni_is_number(uint32_t cp);  // \p{N}
bool uni_is_digit(uint32_t cp);   // Python str.isdigit
bool uni_is_space(uint32_t cp);   // regex \s (Unicode White_Space)

}  // namespace vc::vieneu

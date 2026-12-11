// Chatterbox Turbo text front end, native: the pinned reference's punc_norm() and its GPT-2 byte-level BPE tokenizer
// (HF tokenizers GPT2TokenizerFast from the model's tokenizer.json: added tokens split first, then the GPT-2
// pre-tokenizer regex, byte-to-unicode mapping and rank-ordered merges). Tables come from the weight pack
// (tok.vocab, tok.merges, tok.added; tools/make_pack.py). Parity gate: tools/text_parity.py (every board fixture,
// token ids identical to the reference tokenizer).
#pragma once
#include <cstdint>
#include <mutex>
#include <string>
#include <unordered_map>
#include <vector>

namespace tth {

// The reference's punc_norm (chatterbox tts_turbo.py) on UTF-8 text.
std::string punc_norm(const std::string& text);

class BpeTokenizer {
 public:
  // vocab: id-ordered token strings joined by '\n'; merges: "a b" per line in rank order; added: "id\tcontent" lines.
  bool load(const std::string& vocab, const std::string& merges, const std::string& added, std::string* err);
  // Token ids of `text` (already normalised), exactly as tokenizer(text).input_ids (no special tokens are added).
  std::vector<int> encode(const std::string& text) const;
  int vocab_size() const { return (int)id_to_tok_.size(); }

 private:
  void bpe_word(const std::string& word_bytes, std::vector<int>* out) const;
  std::vector<std::string> id_to_tok_;
  std::unordered_map<std::string, int> tok_to_id_;
  std::unordered_map<std::string, int> merge_rank_;  // "a\x01b" -> rank
  std::vector<std::pair<std::string, int>> added_;   // (content, id), longest first
  std::string byte_enc_[256];                         // byte -> UTF-8 of its byte-level unicode char
  mutable std::mutex cache_mu_;
  mutable std::unordered_map<std::string, std::vector<int>> cache_;
};

}  // namespace tth

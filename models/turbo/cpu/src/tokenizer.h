// Chatterbox Turbo text front end in C++: the reference's punc_norm() and its GPT-2 byte-level BPE tokenizer
// (HF tokenizer.json semantics: added tokens split first, the GPT-2 pre-tokenizer regex, byte->unicode map, BPE
// merges by rank). Tables come from the pack (tools/make_pack.py): vocab, merges, added tokens and a Unicode
// category table generated with the reference's Python unicodedata.
#pragma once

#include <cstdint>
#include <string>
#include <unordered_map>
#include <vector>

#include "pack.h"

namespace vc::turbo_cpu {

class Tokenizer {
 public:
  void load(const Pack& pk);
  // UTF-8 in. Returns false on invalid UTF-8.
  bool punc_norm(const std::string& in, std::string* out) const;
  bool encode(const std::string& normed, std::vector<int32_t>* ids) const;

 private:
  bool decode_utf8(const std::string& s, std::vector<uint32_t>* cps) const;
  static void append_utf8(uint32_t cp, std::string* out);
  uint8_t cat(uint32_t cp) const { return cp < ncat_ ? cat_[cp] : 0; }
  void bpe_piece(const std::string& bytes, std::vector<int32_t>* ids) const;
  void encode_plain(const std::vector<uint32_t>& cps, size_t b, size_t e, std::vector<int32_t>* ids) const;

  const uint8_t* cat_ = nullptr;  // bit0 letter (L*), bit1 number (N*), bit2 isspace, bit3 islower
  uint32_t ncat_ = 0;
  std::unordered_map<uint32_t, uint32_t> upper_;
  std::unordered_map<std::string, int32_t> vocab_;
  std::unordered_map<std::string, int32_t> merge_rank_;  // "a b" -> rank
  std::vector<std::pair<std::vector<uint32_t>, int32_t>> added_;  // codepoints, id (longest first)
  std::string byte2u_[256];
  int64_t max_len_ = 0;
};

}  // namespace vc::turbo_cpu

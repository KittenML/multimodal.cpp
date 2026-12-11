// Whisper (tiktoken "multilingual", v3 layout) tokenizer for the CUDA backend: detokenizer table, BPE encoder for
// text prompts, special tokens and language codes. Loaded from the pack written by tools/convert.py
// (vocab.bin: ids < timestamp_begin with their bytes; meta.json: special tokens and the language code list).
#pragma once

#include <string>
#include <unordered_map>
#include <vector>

namespace vcw {

class Tokenizer {
 public:
  // pack_dir/vocab.bin + pack_dir/meta.json. Returns false with *err on failure.
  bool load(const std::string& pack_dir, std::string* err);

  // whisper Tokenizer.decode: ids >= timestamp_begin dropped, bytes joined, UTF-8 decoded with errors="replace"
  // (each maximal invalid subpart becomes U+FFFD, as CPython).
  std::string decode(const std::vector<int>& ids) const;
  // Like decode, but only ids < eot (transcribe() segment text).
  std::string decode_text(const std::vector<int>& ids) const;
  // tiktoken encode with the GPT-2 split pattern ('s|'t|'re|'ve|'m|'ll|'d| ?\p{L}+| ?\p{N}+| ?[^\s\p{L}\p{N}]+|
  // \s+(?!\S)|\s+) and byte-pair merges by rank. Letter/number classes: exact for ASCII and Latin-1, glibc
  // C.UTF-8 classification elsewhere (UNPROVEN against regex's Unicode tables for other scripts).
  std::vector<int> encode(const std::string& text) const;

  // "en", "en-US", "EN" -> <|en|>; -1 if not a Whisper language.
  int language_token(const std::string& code) const;
  std::string language_code(int token) const;  // "" if not a language token

  int eot = 50257, sot = 50258, translate = 50359, transcribe = 50360, sot_lm = 50361, sot_prev = 50362;
  int no_speech = 50363, no_timestamps = 50364, timestamp_begin = 50365, lang0 = 50259, nlang = 100;

 private:
  std::vector<std::string> bytes_;                 // id -> token bytes (ids < timestamp_begin)
  std::unordered_map<std::string, int> rank_;      // mergeable bytes -> rank (= id, ids < eot)
  std::vector<std::string> langs_;                 // language codes in token order
  void bpe(const std::string& piece, std::vector<int>* out) const;
};

// zlib compression ratio of the UTF-8 text, as whisper.utils.compression_ratio (len / len(zlib.compress)).
double compression_ratio(const std::string& text);

}  // namespace vcw

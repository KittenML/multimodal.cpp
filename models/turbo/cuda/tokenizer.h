// Chatterbox Turbo text front end: punc_norm (tts_turbo.py) + the GPT-2 byte-level BPE of the bundled
// tokenizer.json (HF GPT2TokenizerFast semantics: added tokens split leftmost-longest on the raw text, GPT-2
// pre-tokenizer regex, byte-level BPE, no prefix space, no special tokens added).
#pragma once
#include <cstdint>
#include <memory>
#include <string>
#include <vector>

namespace turbo {

// The reference's punc_norm on a UTF-8 string.
std::string punc_norm(const std::string& text);

class Gpt2Tokenizer {
 public:
  explicit Gpt2Tokenizer(const std::string& tokenizer_json_path);  // throws turbo::Error
  struct FromText {};
  Gpt2Tokenizer(FromText, const std::string& tokenizer_json_text);  // same, from the JSON text (GGUF packs)
  ~Gpt2Tokenizer();
  std::vector<int32_t> encode(const std::string& utf8) const;
  size_t vocab_size() const;

 private:
  struct Impl;
  std::unique_ptr<Impl> p_;
};

}  // namespace turbo

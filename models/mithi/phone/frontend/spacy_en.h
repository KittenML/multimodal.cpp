// spacy_en.h: port of what misaki needs from spaCy 3.8 en_core_web_sm 3.8.0 (MIT): the English tokenizer
// (spacy/tokenizer.pyx: whitespace split, special cases, prefix/suffix/infix/url regexes, special-case phrase
// matcher) and the tok2vec + tagger forward pass (thinc HashEmbed x6 -> Maxout+LayerNorm mixer -> 4 residual
// window Maxout+LayerNorm layers with pad 4 -> Softmax, argmax). Data exported by tools/export_fe_data.py.
#pragma once

#include <cstdint>
#include <memory>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <vector>

#include "pystr.h"

namespace mfe {

struct SpToken {
  U32 text;
  bool spacy = false;  // followed by one ' '
  bool has_norm = false;
  U32 norm;            // NORM from a special case
  std::string tag;
};

class Regex32;

class SpacyEn {
 public:
  SpacyEn();
  ~SpacyEn();
  bool init(const std::string& dir, std::string* err);
  std::vector<SpToken> tokenize(const U32& s) const;
  void tag(std::vector<SpToken>* toks) const;
  // feature ids (NORM, PREFIX, SUFFIX, SHAPE, SPACY, IS_SPACE) for the parity test
  void features(const std::vector<SpToken>& toks, std::vector<uint64_t>* f) const;
  U32 lex_norm(const U32& s) const;

 private:
  struct Special { std::vector<std::pair<U32, std::pair<bool, U32>>> toks; };
  void tokenize_span(const U32& span, std::vector<SpToken>* out) const;
  bool push_special(const U32& s, std::vector<SpToken>* out) const;
  void apply_special_matcher(std::vector<SpToken>* toks) const;
  int find_prefix(const U32& s) const;
  int find_suffix(const U32& s) const;
  uint64_t sid(const U32& s) const;

  std::unique_ptr<Regex32> prefix_, suffix_, infix_, url_;
  std::unordered_map<U32, Special> rules_;
  std::vector<std::pair<U32, std::vector<U32>>> matcher_;  // special string -> affix tokens
  std::unordered_map<uint64_t, U32> lexeme_norm_;
  std::unordered_map<U32, U32> base_norms_;
  std::unordered_map<std::string, uint64_t> symbols_;
  std::vector<std::string> labels_;
  // weights
  std::vector<float> blob_;
  const float* E_[6];
  int rows_[6];
  uint32_t seeds_[6];
  const float *mixW_, *mixb_, *mixG_, *mixB_;
  const float *encW_[4], *encb_[4], *encG_[4], *encB_[4];
  const float *smW_, *smb_;
  int width_ = 96, nP_ = 3, nTags_ = 0;
};

uint64_t murmur64a(const void* key, int len, uint64_t seed);
void murmur3_x86_128(const void* key, int len, uint32_t seed, uint32_t out[4]);

}  // namespace mfe

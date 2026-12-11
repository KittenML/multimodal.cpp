// IndicConformer text side: language codes and CTC detokenisation, byte-identical to the
// vendor pipeline (model_onnx.py: unique_consecutive(argmax) -> drop blank 256 -> join pieces -> '▁' to ' ' -> strip).
#pragma once

#include <cctype>
#include <string>
#include <string_view>
#include <vector>

namespace vc::indic {

constexpr int kBlank = 256;

// "hi", "hi-IN", "HI_in" -> "hi" (the pack's language keys are lower-case ISO 639 codes).
inline std::string language_key(std::string_view s) {
  std::string k;
  for (char c : s) {
    if (c == '-' || c == '_') break;
    k.push_back(char(std::tolower(static_cast<unsigned char>(c))));
  }
  return k;
}

inline void replace_all(std::string* s, std::string_view from, std::string_view to) {
  for (size_t p = s->find(from); p != std::string::npos; p = s->find(from, p + to.size())) s->replace(p, from.size(), to);
}

// Python str.strip() for the whitespace a SentencePiece join can produce (ASCII whitespace).
inline std::string strip(const std::string& s) {
  const char* ws = " \t\n\r\f\v";
  const size_t a = s.find_first_not_of(ws);
  if (a == std::string::npos) return {};
  return s.substr(a, s.find_last_not_of(ws) - a + 1);
}

// Greedy CTC: frame ids (local 0..256) -> text.
inline std::string ctc_text(const int* ids, int n, const std::vector<std::string>& vocab) {
  std::string out;
  int prev = -1;
  for (int t = 0; t < n; ++t) {
    const int i = ids[t];
    if (i != prev && i != kBlank && i >= 0 && i < int(vocab.size())) out += vocab[size_t(i)];
    prev = i;
  }
  replace_all(&out, "\xe2\x96\x81", " ");  // U+2581 LOWER ONE EIGHTH BLOCK
  return strip(out);
}

// RNNT: emitted token ids (no blanks) -> text.
inline std::string token_text(const int* ids, int n, const std::vector<std::string>& vocab) {
  std::string out;
  for (int t = 0; t < n; ++t)
    if (ids[t] >= 0 && ids[t] < int(vocab.size()) && ids[t] != kBlank) out += vocab[size_t(ids[t])];
  replace_all(&out, "\xe2\x96\x81", " ");
  return strip(out);
}

}  // namespace vc::indic

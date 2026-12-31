// Long text in the parts that VoxCPM2 reads reliably: past a few thousand characters it skips or repeats sentences.
#pragma once
#include <string>
#include <vector>

namespace mm_voxcpm2 {

// Whole sentences, at most `limit` characters to a part; a Chinese, Japanese or Korean character counts as 3, as it
// takes about as long to say. A longer sentence is cut at a comma or space, or at the limit. 0 = one part.
inline std::vector<std::string> split_text(const std::string& text, size_t limit) {
  std::vector<std::string> parts;
  const auto add = [&parts, &text](size_t from, size_t to) {
    while (from < to && text[from] == ' ') ++from;
    while (to > from && text[to - 1] == ' ') --to;
    if (to > from) parts.push_back(text.substr(from, to - from));
  };
  size_t start = 0, sentence = 0, word = 0, size = 0;  // sentence, word: where the last one ended
  for (size_t i = 0; limit && i < text.size();) {
    const auto b = static_cast<unsigned char>(text[i]);
    size_t n = b < 0x80 ? 1 : (b & 0xE0) == 0xC0 ? 2 : (b & 0xF0) == 0xE0 ? 3 : (b & 0xF8) == 0xF0 ? 4 : 1;
    if (n > text.size() - i) n = 1;
    char32_t c = n == 1 ? b : b & (0x7F >> n);
    for (size_t k = 1; k < n; ++k) c = (c << 6) | (static_cast<unsigned char>(text[i + k]) & 0x3F);
    const size_t weight = c >= 0x2E80 ? 3 : 1;
    if (size + weight > limit && i > start) {
      const size_t cut = sentence > start ? sentence : word > start ? word : i;
      add(start, cut);
      start = i = cut;
      size = 0;
      continue;
    }
    size += weight;
    i += n;
    const bool spaced = i == text.size() || text[i] == ' ';  // "3.5" does not end a sentence
    if (((c == '.' || c == '!' || c == '?' || c == ';') && spaced) || c == 0x3002 || c == 0xFF01 || c == 0xFF1F ||
        c == 0xFF1B)
      sentence = i;
    if (c == ' ' || c == ',' || c == 0xFF0C || c == 0x3001) word = i;
  }
  add(start, text.size());
  return parts;
}

}  // namespace mm_voxcpm2

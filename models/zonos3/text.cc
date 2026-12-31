// SuperBPE-8192 as the publisher's tokenizer.json runs it: the added tokens <|endoftext|> and <|pad|>, a Split with
// the regex \p{N}{1,3}| ?[^\s\p{L}\p{N}]{2,}[\r\n/]*| +(?!\S) (matches isolated), the byte-level alphabet, then BPE
// merges by rank. A piece keeps its spaces, so SuperBPE merges can span words.
#include <array>
#include <set>
#include <stdexcept>

#include "model.h"

namespace mm_zonos3 {
namespace {

struct Range {
  char32_t lo, hi;
};
struct Fold {
  char32_t cp;
  char32_t out[3];
};
struct IgnoreCase {
  char letter;
  char32_t cp;
};
#include "../turbo/cuda/unicode/unicode_tables.inc"

template <std::size_t N>
bool in_ranges(const Range (&table)[N], char32_t c) {
  std::size_t lo = 0, hi = N;
  while (lo < hi) {
    const std::size_t mid = (lo + hi) / 2;
    if (table[mid].hi < c) lo = mid + 1;
    else if (table[mid].lo > c) hi = mid;
    else return true;
  }
  return false;
}
bool is_space(char32_t c) { return in_ranges(kPySpace, c); }
bool is_letter(char32_t c) { return in_ranges(kUniLetter, c); }
bool is_number(char32_t c) { return in_ranges(kUniNumber, c); }
bool is_other(char32_t c) { return !is_space(c) && !is_letter(c) && !is_number(c); }

std::u32string decode(const std::string& s) {
  std::u32string out;
  for (size_t i = 0; i < s.size();) {
    const unsigned char b = static_cast<unsigned char>(s[i]);
    const int length = b < 0x80 ? 1 : (b & 0xE0) == 0xC0 ? 2 : (b & 0xF0) == 0xE0 ? 3 : (b & 0xF8) == 0xF0 ? 4 : 0;
    if (!length || i + static_cast<size_t>(length) > s.size()) throw std::invalid_argument("the text is not UTF-8");
    char32_t c = length == 1 ? b : b & (0x7F >> length);
    for (int k = 1; k < length; ++k) {
      const unsigned char next = static_cast<unsigned char>(s[i + static_cast<size_t>(k)]);
      if ((next & 0xC0) != 0x80) throw std::invalid_argument("the text is not UTF-8");
      c = (c << 6) | (next & 0x3F);
    }
    out.push_back(c);
    i += static_cast<size_t>(length);
  }
  return out;
}

void append(std::string& out, char32_t c) {
  if (c < 0x80) {
    out.push_back(static_cast<char>(c));
    return;
  }
  const int extra = c < 0x800 ? 1 : c < 0x10000 ? 2 : 3;
  out.push_back(static_cast<char>((0xFF80 >> extra) | (c >> (6 * extra))));
  for (int k = extra - 1; k >= 0; --k) out.push_back(static_cast<char>(0x80 | ((c >> (6 * k)) & 0x3F)));
}

// GPT-2's bytes_to_unicode: printable bytes are themselves, the other 68 follow U+0100.
std::array<std::string, 256> byte_alphabet() {
  std::array<std::string, 256> out;
  int extra = 0;
  for (int b = 0; b < 256; ++b) {
    const bool printable = (b >= '!' && b <= '~') || (b >= 0xA1 && b <= 0xAC) || b >= 0xAE;
    append(out[static_cast<size_t>(b)], static_cast<char32_t>(printable ? b : 256 + extra++));
  }
  return out;
}

// Where the match of the split regex at i ends, or i when it does not match there.
size_t match_end(const std::u32string& s, size_t i) {
  const size_t n = s.size();
  if (is_number(s[i])) {
    size_t e = i + 1;
    while (e < n && e < i + 3 && is_number(s[e])) ++e;
    return e;
  }
  const size_t first = s[i] == U' ' ? i + 1 : i;
  size_t e = first;
  while (e < n && is_other(s[e])) ++e;
  if (e - first >= 2) {
    while (e < n && (s[e] == U'\r' || s[e] == U'\n' || s[e] == U'/')) ++e;
    return e;
  }
  e = i;  // " +(?!\S)": spaces not followed by a non-space, backtracking by one
  while (e < n && s[e] == U' ') ++e;
  if (e > i && e < n && !is_space(s[e])) --e;
  return e;
}

}  // namespace

Tokenizer::Tokenizer(const std::vector<std::string>& tokens, const std::vector<std::string>& merges) {
  if (tokens.empty() || merges.empty()) throw std::runtime_error("ZONOS3: the pack has no tokenizer");
  for (size_t i = 0; i < tokens.size(); ++i) vocab_.emplace(tokens[i], static_cast<int32_t>(i));
  for (size_t i = 0; i < merges.size(); ++i) ranks_.emplace(merges[i], static_cast<int32_t>(i));
}

std::vector<int32_t> Tokenizer::encode(const std::string& text) const {
  static const std::array<std::string, 256> alphabet = byte_alphabet();
  std::vector<int32_t> ids{2};
  const auto emit = [&](int32_t id) { ids.push_back(id + 4); };

  // BPE over one piece: symbols in a linked list, the lowest (rank, position) pair merged until none is left
  const auto bpe = [&](const std::u32string& piece) {
    std::string bytes;
    for (char32_t c : piece) append(bytes, c);
    const int n = static_cast<int>(bytes.size());
    std::vector<std::string> symbol(static_cast<size_t>(n));
    std::vector<int> previous(static_cast<size_t>(n)), next(static_cast<size_t>(n)), rank(static_cast<size_t>(n), -1);
    for (int i = 0; i < n; ++i) {
      symbol[static_cast<size_t>(i)] = alphabet[static_cast<unsigned char>(bytes[static_cast<size_t>(i)])];
      previous[static_cast<size_t>(i)] = i - 1;
      next[static_cast<size_t>(i)] = i + 1 < n ? i + 1 : -1;
    }
    std::set<std::pair<int, int>> queue;
    const auto consider = [&](int i) {
      const size_t at = static_cast<size_t>(i);
      if (rank[at] >= 0) queue.erase({rank[at], i});
      rank[at] = -1;
      if (next[at] < 0 || symbol[at].empty()) return;
      const auto found = ranks_.find(symbol[at] + " " + symbol[static_cast<size_t>(next[at])]);
      if (found == ranks_.end()) return;
      rank[at] = found->second;
      queue.insert({found->second, i});
    };
    for (int i = 0; i < n; ++i) consider(i);
    while (!queue.empty()) {
      const int i = queue.begin()->second;
      const size_t at = static_cast<size_t>(i);
      const int j = next[at];
      const size_t other = static_cast<size_t>(j);
      if (rank[other] >= 0) queue.erase({rank[other], j});
      rank[other] = -1;
      symbol[at] += symbol[other];
      symbol[other].clear();
      next[at] = next[other];
      if (next[at] >= 0) previous[static_cast<size_t>(next[at])] = i;
      consider(i);
      if (previous[at] >= 0) consider(previous[at]);
    }
    for (int i = n ? 0 : -1; i >= 0; i = next[static_cast<size_t>(i)]) {
      const auto found = vocab_.find(symbol[static_cast<size_t>(i)]);
      if (found == vocab_.end()) throw std::runtime_error("ZONOS3: a symbol is missing from the vocabulary");
      emit(found->second);
    }
  };

  const std::u32string s = decode(text);
  const std::u32string added[] = {U"<|endoftext|>", U"<|pad|>"};
  size_t start = 0;  // of the unsplit text since the last match
  for (size_t i = 0; i < s.size();) {
    int special = -1;
    for (int a = 0; a < 2; ++a)
      if (s.compare(i, added[a].size(), added[a]) == 0) special = a;
    const size_t end = special >= 0 ? i + added[special].size() : match_end(s, i);
    if (end == i) {
      ++i;
      continue;
    }
    if (i > start) bpe(s.substr(start, i - start));
    if (special >= 0) emit(special);
    else bpe(s.substr(i, end - i));
    start = i = end;
  }
  if (s.size() > start) bpe(s.substr(start));
  ids.push_back(3);
  return ids;
}

}  // namespace mm_zonos3

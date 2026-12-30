// VoxCPM2's tokenizer as the publisher's locked transformers runs it (Metaspace, prepend "always", no splitting): added
// tokens are cut out first; every other piece has its spaces turned into "▁", gets a leading "▁" unless it has one, and
// is one BPE word (unknown characters fall back to their bytes); then multi-character Chinese tokens are split. No BOS.
#include <algorithm>
#include <queue>
#include <stdexcept>
#include <tuple>

#include "text.h"

namespace mm_voxcpm2 {
namespace {

constexpr const char* kSpace = "\xe2\x96\x81";  // U+2581
constexpr int32_t kUnknown = 0;

// Bytes of the UTF-8 character at s[i]; throws on malformed input.
size_t character(const std::string& s, size_t i) {
  const auto b = static_cast<unsigned char>(s[i]);
  const size_t n = b < 0x80 ? 1 : (b & 0xE0) == 0xC0 ? 2 : (b & 0xF0) == 0xE0 ? 3 : (b & 0xF8) == 0xF0 ? 4 : 0;
  if (!n || i + n > s.size()) throw std::invalid_argument("the text is not UTF-8");
  for (size_t k = 1; k < n; ++k)
    if ((static_cast<unsigned char>(s[i + k]) & 0xC0) != 0x80) throw std::invalid_argument("the text is not UTF-8");
  return n;
}

// U+4E00 .. U+9FFF, the range the publisher's splitter calls Chinese.
bool chinese(const std::string& s, size_t i, size_t n) {
  if (n != 3) return false;
  const char32_t c = (static_cast<unsigned char>(s[i]) & 0x0F) << 12 |
                     (static_cast<unsigned char>(s[i + 1]) & 0x3F) << 6 | (static_cast<unsigned char>(s[i + 2]) & 0x3F);
  return c >= 0x4E00 && c <= 0x9FFF;
}

uint64_t pair_key(int32_t a, int32_t b) {
  return static_cast<uint64_t>(static_cast<uint32_t>(a)) << 32 | static_cast<uint32_t>(b);
}

}  // namespace

Tokenizer::Tokenizer(const std::vector<std::string>& tokens, const std::vector<std::string>& merges,
                     const std::vector<int32_t>& added)
    : tokens_(tokens) {
  for (size_t i = 0; i < tokens.size(); ++i) vocab_.emplace(tokens[i], static_cast<int32_t>(i));
  for (size_t rank = 0; rank < merges.size(); ++rank) {
    const size_t space = merges[rank].find(' ', 1);
    if (space == std::string::npos) continue;
    const std::string a = merges[rank].substr(0, space), b = merges[rank].substr(space + 1);
    const auto x = vocab_.find(a), y = vocab_.find(b), z = vocab_.find(a + b);
    if (x != vocab_.end() && y != vocab_.end() && z != vocab_.end())
      merges_.emplace(pair_key(x->second, y->second), std::pair{static_cast<int32_t>(rank), z->second});
  }
  for (int32_t id : added) added_.emplace_back(tokens.at(static_cast<size_t>(id)), id);
  std::sort(added_.begin(), added_.end(), [](const auto& a, const auto& b) { return a.first.size() > b.first.size(); });
  if (merges_.empty() || added_.empty()) throw std::runtime_error("VoxCPM2: the tokenizer is incomplete");
}

void Tokenizer::bpe(const std::string& text, std::vector<int32_t>& out) const {
  struct Symbol {
    int32_t id;
    int previous, next;
  };
  std::vector<Symbol> symbols;
  const auto add = [&](int32_t id) {
    const int at = static_cast<int>(symbols.size());
    symbols.push_back({id, at - 1, at + 1});
  };
  for (size_t i = 0; i < text.size();) {
    const size_t n = character(text, i);
    const auto known = vocab_.find(text.substr(i, n));
    if (known != vocab_.end()) {
      add(known->second);
    } else {
      for (size_t k = 0; k < n; ++k) {
        static const char* hex = "0123456789ABCDEF";
        const auto b = static_cast<unsigned char>(text[i + k]);
        const auto byte = vocab_.find(std::string("<0x") + hex[b >> 4] + hex[b & 15] + ">");
        add(byte != vocab_.end() ? byte->second : kUnknown);
      }
    }
    i += n;
  }
  if (symbols.empty()) return;
  symbols.back().next = -1;
  // merge the pair of lowest rank, leftmost first, until none is left
  using Entry = std::tuple<int32_t, int, int32_t, int32_t, int32_t>;  // rank, position, left, right, merged
  std::priority_queue<Entry, std::vector<Entry>, std::greater<Entry>> queue;
  const auto push = [&](int at) {
    if (at < 0 || symbols[static_cast<size_t>(at)].next < 0) return;
    const int32_t a = symbols[static_cast<size_t>(at)].id;
    const int32_t b = symbols[static_cast<size_t>(symbols[static_cast<size_t>(at)].next)].id;
    const auto merge = merges_.find(pair_key(a, b));
    if (merge != merges_.end()) queue.emplace(merge->second.first, at, a, b, merge->second.second);
  };
  for (int i = 0; i < static_cast<int>(symbols.size()); ++i) push(i);
  while (!queue.empty()) {
    const auto [rank, at, a, b, merged] = queue.top();
    queue.pop();
    Symbol& left = symbols[static_cast<size_t>(at)];
    if (left.id != a || left.next < 0 || symbols[static_cast<size_t>(left.next)].id != b) continue;  // stale
    Symbol& right = symbols[static_cast<size_t>(left.next)];
    right.id = -1;
    left.id = merged;
    left.next = right.next;
    if (left.next >= 0) symbols[static_cast<size_t>(left.next)].previous = at;
    push(left.previous);
    push(at);
  }
  for (int i = 0; i >= 0; i = symbols[static_cast<size_t>(i)].next) out.push_back(symbols[static_cast<size_t>(i)].id);
}

std::vector<int32_t> Tokenizer::encode(const std::string& text) const {
  std::vector<int32_t> raw;
  std::string piece;
  const auto flush = [&] {
    if (piece.empty()) return;
    std::string word;
    for (char c : piece) {
      if (c == ' ') word += kSpace;
      else word += c;
    }
    if (word.rfind(kSpace, 0) != 0) word.insert(0, kSpace);
    bpe(word, raw);
    piece.clear();
  };
  for (size_t i = 0; i < text.size();) {
    const auto hit = std::find_if(added_.begin(), added_.end(), [&](const auto& a) {
      return !a.first.empty() && text.compare(i, a.first.size(), a.first) == 0;
    });
    if (hit == added_.end()) {
      piece += text[i++];
    } else {
      flush();
      raw.push_back(hit->second);
      i += hit->first.size();
    }
  }
  flush();

  std::vector<int32_t> ids;
  for (int32_t id : raw) {
    const std::string& token = tokens_[static_cast<size_t>(id)];
    std::string clean;
    for (size_t i = 0; i < token.size();) {
      if (token.compare(i, 3, kSpace) == 0) {
        i += 3;
        continue;
      }
      clean += token[i++];
    }
    std::vector<std::string> characters;
    bool all = true;
    for (size_t i = 0; i < clean.size() && all;) {
      const auto b = static_cast<unsigned char>(clean[i]);
      const size_t n = b < 0x80 ? 1 : (b & 0xE0) == 0xC0 ? 2 : (b & 0xF0) == 0xE0 ? 3 : 4;
      all = i + n <= clean.size() && chinese(clean, i, n);
      if (all) characters.push_back(clean.substr(i, n));
      i += n;
    }
    if (all && characters.size() >= 2 && vocab_.count(clean)) {
      for (const std::string& one : characters) {
        const auto known = vocab_.find(one);
        ids.push_back(known != vocab_.end() ? known->second : kUnknown);
      }
    } else {
      ids.push_back(id);
    }
  }
  return ids;
}

}  // namespace mm_voxcpm2

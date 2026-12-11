// GPT-2 byte-level BPE and punctuation normalization for Chatterbox Turbo.
// The merge loop follows Hugging Face tokenizer semantics.
#include "tokenizer.h"

#include <array>
#include <fstream>
#include <nlohmann/json.hpp>
#include <queue>
#include <sstream>
#include <string_view>
#include <unordered_map>

#include "common.h"

namespace turbo {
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
#include "unicode/unicode_tables.inc"

template <std::size_t N>
bool in_ranges(const Range (&table)[N], char32_t c) {
  std::size_t lo = 0, hi = N;
  while (lo < hi) {
    std::size_t mid = (lo + hi) / 2;
    if (table[mid].hi < c) lo = mid + 1;
    else if (table[mid].lo > c) hi = mid;
    else return true;
  }
  return false;
}
bool is_space(char32_t c) { return in_ranges(kPySpace, c); }
bool is_letter(char32_t c) { return in_ranges(kUniLetter, c); }
bool is_number(char32_t c) { return in_ranges(kUniNumber, c); }

using U32 = std::u32string;

U32 from_utf8(std::string_view s) {
  U32 out;
  size_t i = 0;
  while (i < s.size()) {
    const unsigned char b = (unsigned char)s[i];
    char32_t cp;
    int len;
    if (b < 0x80) { cp = b; len = 1; }
    else if ((b & 0xE0) == 0xC0) { cp = b & 0x1F; len = 2; }
    else if ((b & 0xF0) == 0xE0) { cp = b & 0x0F; len = 3; }
    else if ((b & 0xF8) == 0xF0) { cp = b & 0x07; len = 4; }
    else { out.push_back(0xFFFD); ++i; continue; }
    if (i + len > s.size()) { out.push_back(0xFFFD); break; }
    bool ok = true;
    for (int k = 1; k < len; ++k) {
      const unsigned char c = (unsigned char)s[i + k];
      if ((c & 0xC0) != 0x80) { ok = false; break; }
      cp = (cp << 6) | (c & 0x3F);
    }
    if (!ok) { out.push_back(0xFFFD); ++i; continue; }
    out.push_back(cp);
    i += len;
  }
  return out;
}
void append_utf8(std::string& out, char32_t c) {
  if (c < 0x80) out.push_back((char)c);
  else if (c < 0x800) { out.push_back((char)(0xC0 | (c >> 6))); out.push_back((char)(0x80 | (c & 0x3F))); }
  else if (c < 0x10000) {
    out.push_back((char)(0xE0 | (c >> 12))); out.push_back((char)(0x80 | ((c >> 6) & 0x3F)));
    out.push_back((char)(0x80 | (c & 0x3F)));
  } else {
    out.push_back((char)(0xF0 | (c >> 18))); out.push_back((char)(0x80 | ((c >> 12) & 0x3F)));
    out.push_back((char)(0x80 | ((c >> 6) & 0x3F))); out.push_back((char)(0x80 | (c & 0x3F)));
  }
}
std::string to_utf8(const U32& s) {
  std::string o;
  for (char32_t c : s) append_utf8(o, c);
  return o;
}

// GPT-2 bytes_to_unicode()
std::array<char32_t, 256> byte_to_unicode() {
  std::array<char32_t, 256> t{};
  std::array<bool, 256> present{};
  for (int b = '!'; b <= '~'; ++b) present[b] = true;
  for (int b = 0xA1; b <= 0xAC; ++b) present[b] = true;
  for (int b = 0xAE; b <= 0xFF; ++b) present[b] = true;
  for (int b = 0; b < 256; ++b)
    if (present[b]) t[b] = (char32_t)b;
  int extra = 0;
  for (int b = 0; b < 256; ++b)
    if (!present[b]) t[b] = (char32_t)(256 + extra++);
  return t;
}

// Python str.islower() / upper() for one code point (ASCII, Latin-1, Latin Extended-A, Greek, Cyrillic basics).
bool py_islower1(char32_t c) {
  if (c >= 'a' && c <= 'z') return true;
  if (c >= 0xDF && c <= 0xFF && c != 0xF7) return true;
  if (c >= 0x100 && c <= 0x17F) return (c & 1) == 1 && c != 0x130 && c != 0x131 ? true : (c == 0x131);
  if (c >= 0x3B1 && c <= 0x3C9) return true;
  if (c >= 0x430 && c <= 0x45F) return true;
  return false;
}
U32 py_upper1(char32_t c) {
  if (c >= 'a' && c <= 'z') return U32(1, c - 32);
  if (c == 0xDF) return U"SS";
  if (c == 0xFF) return U32(1, 0x178);
  if (c >= 0xE0 && c <= 0xFE && c != 0xF7) return U32(1, c - 32);
  if (c == 0x131) return U32(1, 'I');
  if (c >= 0x100 && c <= 0x17F && (c & 1)) return U32(1, c - 1);
  if (c >= 0x3B1 && c <= 0x3C9 && c != 0x3C2) return U32(1, c - 32);
  if (c >= 0x430 && c <= 0x44F) return U32(1, c - 32);
  if (c >= 0x450 && c <= 0x45F) return U32(1, c - 80);
  return U32(1, c);
}

void replace_all(U32& s, const U32& from, const U32& to) {
  if (from.empty()) return;
  U32 out;
  size_t i = 0;
  while (i < s.size()) {
    if (s.compare(i, from.size(), from) == 0) {
      out += to;
      i += from.size();
    } else {
      out.push_back(s[i++]);
    }
  }
  s.swap(out);
}

}  // namespace

std::string punc_norm(const std::string& text_utf8) {
  U32 text = from_utf8(text_utf8);
  if (text.empty()) return "You need to add some text for me to talk.";
  if (py_islower1(text[0])) text = py_upper1(text[0]) + text.substr(1);
  // " ".join(text.split())
  {
    U32 out;
    size_t i = 0;
    bool first = true;
    while (i < text.size()) {
      while (i < text.size() && is_space(text[i])) ++i;
      if (i >= text.size()) break;
      size_t j = i;
      while (j < text.size() && !is_space(text[j])) ++j;
      if (!first) out.push_back(' ');
      out.append(text, i, j - i);
      first = false;
      i = j;
    }
    text.swap(out);
  }
  const std::pair<const char32_t*, const char32_t*> rep[] = {
      {U"…", U", "}, {U":", U","}, {U"—", U"-"}, {U"–", U"-"}, {U" ,", U","},
      {U"“", U"\""}, {U"”", U"\""}, {U"‘", U"'"}, {U"’", U"'"}};
  for (auto& r : rep) replace_all(text, r.first, r.second);
  while (!text.empty() && text.back() == U' ') text.pop_back();
  const char32_t enders[] = {U'.', U'!', U'?', U'-', U','};
  bool ends = false;
  for (char32_t e : enders)
    if (!text.empty() && text.back() == e) ends = true;
  if (!ends) text.push_back(U'.');
  return to_utf8(text);
}

struct Gpt2Tokenizer::Impl {
  std::unordered_map<std::string, int32_t> vocab;                    // raw bytes -> id
  std::unordered_map<uint64_t, std::pair<int32_t, int32_t>> merges;  // (l, r) -> (rank, new id)
  std::array<int32_t, 256> byte_id{};
  struct Added {
    U32 content;
    int32_t id;
    bool lstrip, rstrip;
  };
  std::vector<Added> added;  // sorted longest first
  bool add_prefix_space = false;
  size_t nvocab = 0;

  void bpe(const std::string& bytes, std::vector<int32_t>& out) const {
    struct Symbol {
      int32_t c;
      int prev, next, len;
    };
    struct Merge {
      int pos;
      int32_t rank, new_id;
    };
    auto whole = vocab.find(bytes);
    std::vector<Symbol> sy;
    sy.reserve(bytes.size());
    for (size_t i = 0; i < bytes.size(); ++i)
      sy.push_back({byte_id[(unsigned char)bytes[i]], (int)i - 1, i + 1 < bytes.size() ? (int)i + 1 : -1, 1});
    auto cmp = [](const Merge& a, const Merge& b) { return a.rank != b.rank ? a.rank > b.rank : a.pos > b.pos; };
    std::priority_queue<Merge, std::vector<Merge>, decltype(cmp)> q(cmp);
    auto lookup = [&](int32_t l, int32_t r) -> const std::pair<int32_t, int32_t>* {
      auto it = merges.find(((uint64_t)(uint32_t)l << 32) | (uint32_t)r);
      return it == merges.end() ? nullptr : &it->second;
    };
    (void)whole;
    for (size_t i = 0; i + 1 < sy.size(); ++i)
      if (auto m = lookup(sy[i].c, sy[i + 1].c)) q.push({(int)i, m->first, m->second});
    while (!q.empty()) {
      const Merge top = q.top();
      q.pop();
      Symbol& cur = sy[top.pos];
      if (cur.len == 0 || cur.next == -1) continue;
      const int np = cur.next;
      const Symbol right = sy[np];
      const auto* tg = lookup(cur.c, right.c);
      if (!tg || tg->second != top.new_id) continue;
      cur.c = top.new_id;
      cur.len += right.len;
      cur.next = right.next;
      sy[np].len = 0;
      if (right.next >= 0) sy[right.next].prev = top.pos;
      if (cur.prev >= 0)
        if (auto m = lookup(sy[cur.prev].c, cur.c)) q.push({cur.prev, m->first, m->second});
      if (cur.next >= 0)
        if (auto m = lookup(cur.c, sy[cur.next].c)) q.push({top.pos, m->first, m->second});
    }
    for (const Symbol& s : sy)
      if (s.len) out.push_back(s.c);
  }

  // GPT-2 regex: 's|'t|'re|'ve|'m|'ll|'d| ?\p{L}+| ?\p{N}+| ?[^\s\p{L}\p{N}]+|\s+(?!\S)|\s+
  static size_t pretoken_end(const U32& s, size_t i) {
    const size_t n = s.size();
    if (s[i] == U'\'' && i + 1 < n) {
      const char32_t a = s[i + 1];
      if (a == U's' || a == U't' || a == U'm' || a == U'd') return i + 2;
      if (i + 2 < n) {
        const char32_t b = s[i + 2];
        if ((a == U'r' && b == U'e') || (a == U'v' && b == U'e') || (a == U'l' && b == U'l')) return i + 3;
      }
    }
    size_t j = i;
    if (s[j] == U' ' && j + 1 < n && !is_space(s[j + 1])) ++j;
    if (j < n && !is_space(s[j])) {
      const char32_t c = s[j];
      if (is_letter(c)) {
        while (j < n && is_letter(s[j])) ++j;
        return j;
      }
      if (is_number(c)) {
        while (j < n && is_number(s[j])) ++j;
        return j;
      }
      while (j < n && !is_space(s[j]) && !is_letter(s[j]) && !is_number(s[j])) ++j;
      return j;
    }
    // whitespace run starting at i
    size_t e = i;
    while (e < n && is_space(s[e])) ++e;
    if (e == n) return e;              // \s+(?!\S) to the end
    if (e - i >= 2) return e - 1;      // leave the last one for the next token
    return e;                          // \s+ (single)
  }

  void encode_piece(const U32& piece, std::vector<int32_t>& out) const {
    U32 s = piece;
    if (add_prefix_space && !s.empty() && s[0] != U' ') s.insert(s.begin(), U' ');
    size_t i = 0;
    std::string bytes;
    while (i < s.size()) {
      const size_t e = pretoken_end(s, i);
      bytes.clear();
      for (size_t k = i; k < e; ++k) append_utf8(bytes, s[k]);
      bpe(bytes, out);
      i = e;
    }
  }

  std::vector<int32_t> encode(const std::string& utf8) const {
    const U32 text = from_utf8(utf8);
    std::vector<int32_t> out;
    size_t start = 0, i = 0;
    while (i < text.size()) {
      const Added* hit = nullptr;
      for (const Added& a : added)
        if (text.compare(i, a.content.size(), a.content) == 0) {
          hit = &a;
          break;
        }
      if (!hit) {
        ++i;
        continue;
      }
      size_t seg_end = i, next = i + hit->content.size();
      if (hit->lstrip)
        while (seg_end > start && is_space(text[seg_end - 1])) --seg_end;
      if (hit->rstrip)
        while (next < text.size() && is_space(text[next])) ++next;
      if (seg_end > start) encode_piece(text.substr(start, seg_end - start), out);
      out.push_back(hit->id);
      start = i = next;
    }
    if (start < text.size()) encode_piece(text.substr(start), out);
    return out;
  }
};

namespace {
std::string read_file(const std::string& path) {
  std::ifstream f(path, std::ios::binary);
  TB_CHECK(f.good(), "cannot open " + path);
  std::stringstream ss;
  ss << f.rdbuf();
  return ss.str();
}
}  // namespace

Gpt2Tokenizer::Gpt2Tokenizer(const std::string& path) : Gpt2Tokenizer(FromText{}, read_file(path)) {}

Gpt2Tokenizer::Gpt2Tokenizer(FromText, const std::string& text) : p_(new Impl) {
  auto j = nlohmann::json::parse(text);
  const auto& model = j.at("model");
  TB_CHECK(model.at("type").get<std::string>() == "BPE", "tokenizer.json: model is not BPE");
  if (j.contains("normalizer") && !j["normalizer"].is_null())
    throw Error("tokenizer.json: a normalizer is set (unsupported by this GPT-2 front end)");
  if (j.contains("pre_tokenizer") && j["pre_tokenizer"].is_object()) {
    const auto& pt = j["pre_tokenizer"];
    TB_CHECK(pt.value("type", "") == "ByteLevel", "tokenizer.json: pre_tokenizer is not ByteLevel");
    p_->add_prefix_space = pt.value("add_prefix_space", false);
  }
  const auto b2u = byte_to_unicode();
  std::unordered_map<char32_t, unsigned char> u2b;
  for (int b = 0; b < 256; ++b) u2b[b2u[b]] = (unsigned char)b;
  auto unbyte = [&](const std::string& key) {
    const U32 u = from_utf8(key);
    std::string raw;
    for (char32_t c : u) {
      auto it = u2b.find(c);
      TB_CHECK(it != u2b.end(), "tokenizer.json: vocab key outside the byte alphabet");
      raw.push_back((char)it->second);
    }
    return raw;
  };
  std::unordered_map<std::string, int32_t> by_key;
  for (auto it = model.at("vocab").begin(); it != model.at("vocab").end(); ++it) {
    const int32_t id = it.value().get<int32_t>();
    by_key[it.key()] = id;
    p_->vocab[unbyte(it.key())] = id;
  }
  p_->nvocab = by_key.size();
  for (int b = 0; b < 256; ++b) {
    std::string k;
    append_utf8(k, b2u[b]);
    auto it = by_key.find(k);
    TB_CHECK(it != by_key.end(), "tokenizer.json: byte symbol missing from vocab");
    p_->byte_id[b] = it->second;
  }
  int32_t rank = 0;
  for (const auto& m : model.at("merges")) {
    std::string l, r;
    if (m.is_string()) {
      const std::string s = m.get<std::string>();
      const size_t sp = s.find(' ');
      TB_CHECK(sp != std::string::npos, "tokenizer.json: bad merge");
      l = s.substr(0, sp);
      r = s.substr(sp + 1);
    } else {
      l = m.at(0).get<std::string>();
      r = m.at(1).get<std::string>();
    }
    auto il = by_key.find(l), ir = by_key.find(r), io = by_key.find(l + r);
    TB_CHECK(il != by_key.end() && ir != by_key.end() && io != by_key.end(), "tokenizer.json: merge outside vocab");
    p_->merges.emplace(((uint64_t)(uint32_t)il->second << 32) | (uint32_t)ir->second,
                       std::make_pair(rank++, io->second));
  }
  if (j.contains("added_tokens"))
    for (const auto& a : j["added_tokens"]) {
      Impl::Added ad;
      ad.content = from_utf8(a.at("content").get<std::string>());
      ad.id = a.at("id").get<int32_t>();
      ad.lstrip = a.value("lstrip", false);
      ad.rstrip = a.value("rstrip", false);
      if (!ad.content.empty()) p_->added.push_back(ad);
      p_->nvocab = std::max(p_->nvocab, (size_t)ad.id + 1);
    }
  std::stable_sort(p_->added.begin(), p_->added.end(),
                   [](const Impl::Added& a, const Impl::Added& b) { return a.content.size() > b.content.size(); });
}
Gpt2Tokenizer::~Gpt2Tokenizer() = default;
std::vector<int32_t> Gpt2Tokenizer::encode(const std::string& utf8) const { return p_->encode(utf8); }
size_t Gpt2Tokenizer::vocab_size() const { return p_->nvocab; }

}  // namespace turbo

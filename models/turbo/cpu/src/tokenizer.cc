#include "tokenizer.h"

#include <algorithm>
#include <climits>
#include <stdexcept>

namespace vc::turbo_cpu {

void Tokenizer::append_utf8(uint32_t cp, std::string* out) {
  if (cp < 0x80) out->push_back(static_cast<char>(cp));
  else if (cp < 0x800) {
    out->push_back(static_cast<char>(0xC0 | (cp >> 6)));
    out->push_back(static_cast<char>(0x80 | (cp & 63)));
  } else if (cp < 0x10000) {
    out->push_back(static_cast<char>(0xE0 | (cp >> 12)));
    out->push_back(static_cast<char>(0x80 | ((cp >> 6) & 63)));
    out->push_back(static_cast<char>(0x80 | (cp & 63)));
  } else {
    out->push_back(static_cast<char>(0xF0 | (cp >> 18)));
    out->push_back(static_cast<char>(0x80 | ((cp >> 12) & 63)));
    out->push_back(static_cast<char>(0x80 | ((cp >> 6) & 63)));
    out->push_back(static_cast<char>(0x80 | (cp & 63)));
  }
}

bool Tokenizer::decode_utf8(const std::string& s, std::vector<uint32_t>* cps) const {
  cps->clear();
  const auto* p = reinterpret_cast<const unsigned char*>(s.data());
  const auto* e = p + s.size();
  while (p < e) {
    uint32_t c = *p++;
    int n = 0;
    if (c < 0x80) n = 0;
    else if ((c & 0xE0) == 0xC0) { c &= 0x1F; n = 1; }
    else if ((c & 0xF0) == 0xE0) { c &= 0x0F; n = 2; }
    else if ((c & 0xF8) == 0xF0) { c &= 0x07; n = 3; }
    else return false;
    if (e - p < n) return false;
    for (int i = 0; i < n; ++i) {
      if ((p[i] & 0xC0) != 0x80) return false;
      c = (c << 6) | (p[i] & 0x3F);
    }
    p += n;
    if (c > 0x10FFFF || (c >= 0xD800 && c < 0xE000)) return false;
    cps->push_back(c);
  }
  return true;
}

void Tokenizer::load(const Pack& pk) {
  const Tensor& cat = pk.need("uni.cat", "U8");
  cat_ = cat.u8();
  ncat_ = static_cast<uint32_t>(cat.numel());
  const Tensor& up = pk.need("uni.upper", "I32");
  for (int64_t i = 0; i + 1 < up.numel(); i += 2) upper_[up.i32()[i]] = up.i32()[i + 1];
  const Tensor& vb = pk.need("tok.vocab_blob", "U8");
  const Tensor& vo = pk.need("tok.vocab_off", "I32");
  const char* blob = reinterpret_cast<const char*>(vb.u8());
  for (int64_t i = 0; i + 1 < vo.numel(); ++i)
    vocab_.emplace(std::string(blob + vo.i32()[i], vo.i32()[i + 1] - vo.i32()[i]), static_cast<int32_t>(i));
  const Tensor& mb = pk.need("tok.merges_blob", "U8");
  const char* m = reinterpret_cast<const char*>(mb.u8());
  int32_t rank = 0;
  size_t s = 0;
  const size_t n = static_cast<size_t>(mb.numel());
  while (s < n) {
    size_t e = s;
    while (e < n && m[e] != '\n') ++e;
    if (e > s) merge_rank_.emplace(std::string(m + s, e - s), rank++);
    s = e + 1;
  }
  const Tensor& ab = pk.need("tok.added_blob", "U8");
  const Tensor& ao = pk.need("tok.added_off", "I32");
  const Tensor& ai = pk.need("tok.added_ids", "I32");
  const char* a = reinterpret_cast<const char*>(ab.u8());
  for (int64_t i = 0; i < ai.numel(); ++i) {
    std::vector<uint32_t> cps;
    if (!decode_utf8(std::string(a + ao.i32()[i], ao.i32()[i + 1] - ao.i32()[i]), &cps) || cps.empty())
      throw std::runtime_error("tokenizer: bad added token");
    added_.emplace_back(std::move(cps), ai.i32()[i]);
  }
  std::stable_sort(added_.begin(), added_.end(), [](auto& x, auto& y) { return x.first.size() > y.first.size(); });
  // GPT-2 bytes_to_unicode
  std::vector<int> bs, cs;
  for (int b = '!'; b <= '~'; ++b) bs.push_back(b);
  for (int b = 0xA1; b <= 0xAC; ++b) bs.push_back(b);
  for (int b = 0xAE; b <= 0xFF; ++b) bs.push_back(b);
  cs = bs;
  int k = 0;
  for (int b = 0; b < 256; ++b)
    if (std::find(bs.begin(), bs.end(), b) == bs.end()) { bs.push_back(b); cs.push_back(256 + k++); }
  for (size_t i = 0; i < bs.size(); ++i) { byte2u_[bs[i]].clear(); append_utf8(static_cast<uint32_t>(cs[i]), &byte2u_[bs[i]]); }
  const Json& tm = pk.meta("tok");
  const double ml = tm.num("model_max_length", 0.0);
  max_len_ = (ml > 0 && ml < 1e9) ? static_cast<int64_t>(ml) : 0;
}

// reference punc_norm (tts_turbo.py), on code points with Python str semantics
bool Tokenizer::punc_norm(const std::string& in, std::string* out) const {
  std::vector<uint32_t> c;
  if (!decode_utf8(in, &c)) return false;
  if (c.empty()) { *out = "You need to add some text for me to talk."; return true; }
  if (cat(c[0]) & 8) {  // islower -> upper (1:1 mappings; multi-char uppers such as U+00DF stay unchanged)
    auto it = upper_.find(c[0]);
    if (it != upper_.end()) c[0] = it->second;
  }
  // " ".join(text.split())
  std::vector<uint32_t> j;
  size_t i = 0;
  bool first = true;
  while (i < c.size()) {
    while (i < c.size() && (cat(c[i]) & 4)) ++i;
    if (i >= c.size()) break;
    if (!first) j.push_back(' ');
    first = false;
    while (i < c.size() && !(cat(c[i]) & 4)) j.push_back(c[i++]);
  }
  const std::pair<std::vector<uint32_t>, std::vector<uint32_t>> rep[] = {
      {{0x2026}, {',', ' '}}, {{':'}, {','}}, {{0x2014}, {'-'}}, {{0x2013}, {'-'}}, {{' ', ','}, {','}},
      {{0x201C}, {'"'}},      {{0x201D}, {'"'}}, {{0x2018}, {'\''}}, {{0x2019}, {'\''}}};
  for (auto& [from, to] : rep) {  // str.replace: left to right, non-overlapping
    std::vector<uint32_t> r;
    size_t p = 0;
    while (p < j.size()) {
      if (p + from.size() <= j.size() && std::equal(from.begin(), from.end(), j.begin() + p)) {
        r.insert(r.end(), to.begin(), to.end());
        p += from.size();
      } else {
        r.push_back(j[p++]);
      }
    }
    j.swap(r);
  }
  while (!j.empty() && j.back() == ' ') j.pop_back();
  const uint32_t enders[] = {'.', '!', '?', '-', ','};
  if (j.empty() || std::find(std::begin(enders), std::end(enders), j.back()) == std::end(enders)) j.push_back('.');
  out->clear();
  for (uint32_t x : j) append_utf8(x, out);
  return true;
}

void Tokenizer::bpe_piece(const std::string& bytes, std::vector<int32_t>* ids) const {
  // symbols = byte-level unicode strings
  std::vector<std::string> sym;
  for (unsigned char b : bytes) sym.push_back(byte2u_[b]);
  if (sym.size() > 1) {
    for (;;) {
      int best = INT_MAX;
      size_t bi = 0;
      for (size_t i = 0; i + 1 < sym.size(); ++i) {
        auto it = merge_rank_.find(sym[i] + " " + sym[i + 1]);
        if (it != merge_rank_.end() && it->second < best) { best = it->second; bi = i; }
      }
      if (best == INT_MAX) break;
      // merge every occurrence of the best pair, left to right (HF BPE word merge semantics)
      const std::string a = sym[bi], b = sym[bi + 1];
      std::vector<std::string> ns;
      for (size_t i = 0; i < sym.size();) {
        if (i + 1 < sym.size() && sym[i] == a && sym[i + 1] == b) { ns.push_back(a + b); i += 2; }
        else ns.push_back(sym[i++]);
      }
      sym.swap(ns);
      if (sym.size() == 1) break;
    }
  }
  for (auto& s : sym) {
    auto it = vocab_.find(s);
    if (it != vocab_.end()) { ids->push_back(it->second); continue; }
    // byte fallback is not used by GPT-2 (every byte symbol is in the vocab)
    for (unsigned char ch : s) {
      (void)ch;
    }
    throw std::runtime_error("tokenizer: symbol missing from vocab");
  }
}

// GPT-2 pre-tokenizer: 's|'t|'re|'ve|'m|'ll|'d| ?\p{L}+| ?\p{N}+| ?[^\s\p{L}\p{N}]+|\s+(?!\S)|\s+
void Tokenizer::encode_plain(const std::vector<uint32_t>& c, size_t b, size_t e, std::vector<int32_t>* ids) const {
  auto L = [&](size_t i) { return (cat(c[i]) & 1) != 0; };
  auto N = [&](size_t i) { return (cat(c[i]) & 2) != 0; };
  auto S = [&](size_t i) { return (cat(c[i]) & 4) != 0; };
  auto O = [&](size_t i) { return !L(i) && !N(i) && !S(i); };
  size_t i = b;
  while (i < e) {
    size_t j = i;
    if (c[i] == '\'' && i + 1 < e) {
      const uint32_t x = c[i + 1];
      if (x == 's' || x == 't' || x == 'm' || x == 'd') j = i + 2;
      else if (i + 2 < e && ((x == 'r' && c[i + 2] == 'e') || (x == 'v' && c[i + 2] == 'e') || (x == 'l' && c[i + 2] == 'l')))
        j = i + 3;
    }
    if (j == i) {
      size_t k = i;
      if (c[k] == ' ' && k + 1 < e && !S(k + 1)) ++k;  // optional leading space before L/N/other runs
      if (!S(k)) {
        if (L(k)) { j = k; while (j < e && L(j)) ++j; }
        else if (N(k)) { j = k; while (j < e && N(j)) ++j; }
        else { j = k; while (j < e && O(j)) ++j; }
      } else {
        // whitespace run
        size_t r = i;
        while (r < e && S(r)) ++r;
        if (r == e) j = r;                    // \s+(?!\S) at the end
        else if (r - i >= 2) j = r - 1;       // leave the last space for the next token
        else j = i + 1;                       // \s+ (single)
      }
    }
    std::string bytes;
    for (size_t k = i; k < j; ++k) append_utf8(c[k], &bytes);
    bpe_piece(bytes, ids);
    i = j;
  }
}

bool Tokenizer::encode(const std::string& normed, std::vector<int32_t>* ids) const {
  std::vector<uint32_t> c;
  if (!decode_utf8(normed, &c)) return false;
  ids->clear();
  size_t seg = 0, i = 0;
  while (i < c.size()) {
    int hit = -1;
    for (size_t a = 0; a < added_.size(); ++a) {
      const auto& t = added_[a].first;
      if (i + t.size() <= c.size() && std::equal(t.begin(), t.end(), c.begin() + i)) { hit = static_cast<int>(a); break; }
    }
    if (hit < 0) { ++i; continue; }
    encode_plain(c, seg, i, ids);
    ids->push_back(added_[hit].second);
    i += added_[hit].first.size();
    seg = i;
  }
  encode_plain(c, seg, c.size(), ids);
  if (max_len_ > 0 && static_cast<int64_t>(ids->size()) > max_len_) ids->resize(max_len_);
  return true;
}

}  // namespace vc::turbo_cpu

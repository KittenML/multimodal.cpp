// Chatterbox Turbo text front end (see text.h). Plain C++17, no third-party code.
#include "text.h"

#include <algorithm>
#include <climits>
#include <sstream>

namespace tth {
namespace {

// ---- UTF-8 ----
std::vector<uint32_t> utf8_decode(const std::string& s) {
  std::vector<uint32_t> out;
  out.reserve(s.size());
  size_t i = 0;
  const size_t n = s.size();
  while (i < n) {
    const unsigned char c = (unsigned char)s[i];
    uint32_t cp = 0xFFFD;
    int len = 1;
    if (c < 0x80) {
      cp = c;
    } else if ((c >> 5) == 0x6 && i + 1 < n) {
      cp = ((c & 0x1Fu) << 6) | ((unsigned char)s[i + 1] & 0x3Fu);
      len = 2;
    } else if ((c >> 4) == 0xE && i + 2 < n) {
      cp = ((c & 0x0Fu) << 12) | (((unsigned char)s[i + 1] & 0x3Fu) << 6) | ((unsigned char)s[i + 2] & 0x3Fu);
      len = 3;
    } else if ((c >> 3) == 0x1E && i + 3 < n) {
      cp = ((c & 0x07u) << 18) | (((unsigned char)s[i + 1] & 0x3Fu) << 12) | (((unsigned char)s[i + 2] & 0x3Fu) << 6) |
           ((unsigned char)s[i + 3] & 0x3Fu);
      len = 4;
    }
    out.push_back(cp);
    i += len;
  }
  return out;
}

void utf8_append(std::string* s, uint32_t cp) {
  if (cp < 0x80) {
    s->push_back((char)cp);
  } else if (cp < 0x800) {
    s->push_back((char)(0xC0 | (cp >> 6)));
    s->push_back((char)(0x80 | (cp & 0x3F)));
  } else if (cp < 0x10000) {
    s->push_back((char)(0xE0 | (cp >> 12)));
    s->push_back((char)(0x80 | ((cp >> 6) & 0x3F)));
    s->push_back((char)(0x80 | (cp & 0x3F)));
  } else {
    s->push_back((char)(0xF0 | (cp >> 18)));
    s->push_back((char)(0x80 | ((cp >> 12) & 0x3F)));
    s->push_back((char)(0x80 | ((cp >> 6) & 0x3F)));
    s->push_back((char)(0x80 | (cp & 0x3F)));
  }
}

std::string utf8_encode(const std::vector<uint32_t>& cps, size_t b, size_t e) {
  std::string s;
  for (size_t i = b; i < e; ++i) utf8_append(&s, cps[i]);
  return s;
}

// Python str.isspace() / str.split() whitespace.
bool py_space(uint32_t c) {
  return (c >= 0x09 && c <= 0x0D) || (c >= 0x1C && c <= 0x20) || c == 0x85 || c == 0xA0 || c == 0x1680 ||
         (c >= 0x2000 && c <= 0x200A) || c == 0x2028 || c == 0x2029 || c == 0x202F || c == 0x205F || c == 0x3000;
}

// Lower -> upper for the first character (Python str.upper on one code point; the scripts the model reads).
bool py_lower_to_upper(uint32_t c, uint32_t* up) {
  if (c >= 'a' && c <= 'z') { *up = c - 32; return true; }
  if ((c >= 0xE0 && c <= 0xFE && c != 0xF7)) { *up = c - 32; return true; }
  if (c == 0xFF) { *up = 0x178; return true; }
  if (c >= 0x100 && c <= 0x17F && (c & 1) && c != 0x131 && c != 0x138 && c != 0x149 && c != 0x17F &&
      !(c >= 0x139 && c <= 0x148) && !(c >= 0x179 && c <= 0x17E)) { *up = c - 1; return true; }
  if (((c >= 0x13A && c <= 0x148) || (c >= 0x17A && c <= 0x17E)) && !(c & 1)) { *up = c - 1; return true; }
  if (c >= 0x3B1 && c <= 0x3C9 && c != 0x3C2) { *up = c - 32; return true; }
  if (c == 0x3C2) { *up = 0x3A3; return true; }
  if (c >= 0x430 && c <= 0x44F) { *up = c - 32; return true; }
  if (c >= 0x450 && c <= 0x45F) { *up = c - 80; return true; }
  return false;
}

// Regex classes of the GPT-2 pre-tokenizer: \s (Unicode White_Space), \p{L}, \p{N}.
bool re_space(uint32_t c) {
  return (c >= 0x09 && c <= 0x0D) || c == 0x20 || c == 0x85 || c == 0xA0 || c == 0x1680 ||
         (c >= 0x2000 && c <= 0x200A) || c == 0x2028 || c == 0x2029 || c == 0x202F || c == 0x205F || c == 0x3000;
}

bool re_number(uint32_t c) {
  if (c < 0x80) return c >= '0' && c <= '9';
  static const uint32_t r[][2] = {
      {0xB2, 0xB3},     {0xB9, 0xB9},     {0xBC, 0xBE},     {0x660, 0x669},   {0x6F0, 0x6F9},   {0x7C0, 0x7C9},
      {0x966, 0x96F},   {0x9E6, 0x9EF},   {0x9F4, 0x9F9},   {0xA66, 0xA6F},   {0xAE6, 0xAEF},   {0xB66, 0xB6F},
      {0xBE6, 0xBF2},   {0xC66, 0xC6F},   {0xCE6, 0xCEF},   {0xD66, 0xD78},   {0xE50, 0xE59},   {0xED0, 0xED9},
      {0xF20, 0xF33},   {0x1040, 0x1049}, {0x16EE, 0x16F0}, {0x17E0, 0x17E9}, {0x1810, 0x1819}, {0x2070, 0x2070},
      {0x2074, 0x2079}, {0x2080, 0x2089}, {0x2150, 0x2182}, {0x2185, 0x2189}, {0x2460, 0x249B}, {0x24EA, 0x24FF},
      {0x2776, 0x2793}, {0x3007, 0x3007}, {0x3021, 0x3029}, {0x3038, 0x303A}, {0x3192, 0x3195}, {0x3220, 0x3229},
      {0x3248, 0x324F}, {0x3251, 0x325F}, {0x3280, 0x3289}, {0x32B1, 0x32BF}, {0xFF10, 0xFF19}};
  for (auto& x : r)
    if (c >= x[0] && c <= x[1]) return true;
  return false;
}

bool re_letter(uint32_t c) {
  if (c < 0x80) return (c >= 'A' && c <= 'Z') || (c >= 'a' && c <= 'z');
  if (c == 0xAA || c == 0xB5 || c == 0xBA) return true;
  if (c >= 0xC0 && c <= 0x24F) return c != 0xD7 && c != 0xF7;
  if (c >= 0x250 && c <= 0x2C1) return true;                 // IPA + modifier letters
  if (c >= 0x2C6 && c <= 0x2D1) return true;
  if (c >= 0x2E0 && c <= 0x2E4) return true;
  if (c == 0x2EC || c == 0x2EE) return true;
  if (c >= 0x370 && c <= 0x3FF)                                // Greek
    return c != 0x375 && c != 0x37E && c != 0x384 && c != 0x385 && c != 0x387 && c != 0x3F6 && c != 0x378 &&
           c != 0x379 && !(c >= 0x380 && c <= 0x383) && c != 0x38B && c != 0x38D && c != 0x3A2;
  if (c >= 0x400 && c <= 0x52F) return c != 0x482 && !(c >= 0x483 && c <= 0x489);  // Cyrillic
  if (c >= 0x531 && c <= 0x556) return true;                  // Armenian
  if (c >= 0x561 && c <= 0x587) return true;
  if (c >= 0x5D0 && c <= 0x5EA) return true;                  // Hebrew
  if (c >= 0x620 && c <= 0x64A) return true;                  // Arabic
  if (c >= 0x671 && c <= 0x6D3) return true;
  if (c >= 0x904 && c <= 0x939) return true;                  // Devanagari (letters only)
  if (c >= 0xE01 && c <= 0xE30) return true;                  // Thai
  if (c >= 0x10A0 && c <= 0x10FF) return true;                // Georgian
  if (c >= 0x1100 && c <= 0x11FF) return true;                // Hangul Jamo
  if (c >= 0x1E00 && c <= 0x1FFF)                              // Latin ext additional + Greek extended
    return !(c == 0x1FBD || (c >= 0x1FBF && c <= 0x1FC1) || (c >= 0x1FCD && c <= 0x1FCF) ||
             (c >= 0x1FDD && c <= 0x1FDF) || (c >= 0x1FED && c <= 0x1FEF) || c == 0x1FFD || c == 0x1FFE);
  if (c == 0x2071 || c == 0x207F || (c >= 0x2090 && c <= 0x209C)) return true;
  if (c == 0x2102 || c == 0x2107 || (c >= 0x210A && c <= 0x2113) || c == 0x2115 || (c >= 0x2119 && c <= 0x211D) ||
      c == 0x2124 || c == 0x2126 || c == 0x2128 || (c >= 0x212A && c <= 0x212D) || (c >= 0x212F && c <= 0x2139))
    return true;
  if (c >= 0x2C00 && c <= 0x2CE4) return true;
  if (c >= 0x3041 && c <= 0x3096) return true;                // Hiragana
  if (c >= 0x30A1 && c <= 0x30FA) return true;                // Katakana
  if (c >= 0x30FC && c <= 0x30FF) return true;
  if (c >= 0x3105 && c <= 0x312F) return true;
  if (c >= 0x3131 && c <= 0x318E) return true;
  if (c >= 0x3400 && c <= 0x4DBF) return true;                // CJK ext A
  if (c >= 0x4E00 && c <= 0x9FFF) return true;                // CJK
  if (c >= 0xA000 && c <= 0xA48C) return true;
  if (c >= 0xAC00 && c <= 0xD7A3) return true;                // Hangul syllables
  if (c >= 0xF900 && c <= 0xFAFF) return true;
  if (c >= 0xFB00 && c <= 0xFB06) return true;
  if ((c >= 0xFF21 && c <= 0xFF3A) || (c >= 0xFF41 && c <= 0xFF5A) || (c >= 0xFF66 && c <= 0xFFDC)) return true;
  if (c >= 0x20000 && c <= 0x2FA1F) return true;
  return false;
}

}  // namespace

std::string punc_norm(const std::string& text_in) {
  if (text_in.empty()) return "You need to add some text for me to talk.";
  std::vector<uint32_t> cp = utf8_decode(text_in);
  uint32_t up;
  if (!cp.empty() && py_lower_to_upper(cp[0], &up)) cp[0] = up;
  // " ".join(text.split())
  std::string t;
  bool first = true;
  size_t i = 0;
  while (i < cp.size()) {
    while (i < cp.size() && py_space(cp[i])) ++i;
    if (i >= cp.size()) break;
    size_t j = i;
    while (j < cp.size() && !py_space(cp[j])) ++j;
    if (!first) t.push_back(' ');
    first = false;
    for (size_t k = i; k < j; ++k) utf8_append(&t, cp[k]);
    i = j;
  }
  static const char* const rep[][2] = {{"\xE2\x80\xA6", ", "}, {":", ","},  {"\xE2\x80\x94", "-"},
                                       {"\xE2\x80\x93", "-"},  {" ,", ","}, {"\xE2\x80\x9C", "\""},
                                       {"\xE2\x80\x9D", "\""}, {"\xE2\x80\x98", "'"}, {"\xE2\x80\x99", "'"}};
  for (auto& r : rep) {
    const std::string a = r[0], b = r[1];
    std::string out;
    size_t p = 0;
    while (true) {
      const size_t q = t.find(a, p);
      if (q == std::string::npos) { out.append(t, p, std::string::npos); break; }
      out.append(t, p, q - p);
      out += b;
      p = q + a.size();
    }
    t.swap(out);
  }
  while (!t.empty() && t.back() == ' ') t.pop_back();
  const char last = t.empty() ? 0 : t.back();
  if (!(last == '.' || last == '!' || last == '?' || last == '-' || last == ',')) t.push_back('.');
  return t;
}

bool BpeTokenizer::load(const std::string& vocab, const std::string& merges, const std::string& added,
                        std::string* err) {
  // GPT-2 bytes_to_unicode
  int n = 0;
  for (int b = 0; b < 256; ++b) {
    const bool keep = (b >= 33 && b <= 126) || (b >= 161 && b <= 172) || (b >= 174 && b <= 255);
    uint32_t cp = keep ? (uint32_t)b : (uint32_t)(256 + n++);
    byte_enc_[b].clear();
    utf8_append(&byte_enc_[b], cp);
  }
  id_to_tok_.clear();
  tok_to_id_.clear();
  {
    size_t p = 0;
    while (p <= vocab.size()) {
      size_t q = vocab.find('\n', p);
      if (q == std::string::npos) q = vocab.size();
      id_to_tok_.emplace_back(vocab, p, q - p);
      p = q + 1;
    }
  }
  for (size_t i = 0; i < id_to_tok_.size(); ++i)
    if (!id_to_tok_[i].empty()) tok_to_id_.emplace(id_to_tok_[i], (int)i);
  merge_rank_.clear();
  {
    size_t p = 0;
    int rank = 0;
    while (p < merges.size()) {
      size_t q = merges.find('\n', p);
      if (q == std::string::npos) q = merges.size();
      const std::string line(merges, p, q - p);
      const size_t sp = line.find(' ');
      if (sp == std::string::npos) { *err = "bad merge line"; return false; }
      merge_rank_.emplace(line.substr(0, sp) + '\x01' + line.substr(sp + 1), rank++);
      p = q + 1;
    }
  }
  added_.clear();
  {
    std::istringstream is(added);
    std::string line;
    while (std::getline(is, line)) {
      const size_t tab = line.find('\t');
      if (tab == std::string::npos) continue;
      added_.emplace_back(line.substr(tab + 1), std::stoi(line.substr(0, tab)));
    }
    std::stable_sort(added_.begin(), added_.end(),
                     [](const auto& a, const auto& b) { return a.first.size() > b.first.size(); });
  }
  if (id_to_tok_.size() < 50257 || merge_rank_.empty()) {
    *err = "tokenizer tables too small";
    return false;
  }
  return true;
}

void BpeTokenizer::bpe_word(const std::string& wb, std::vector<int>* out) const {
  {
    std::lock_guard<std::mutex> g(cache_mu_);
    auto it = cache_.find(wb);
    if (it != cache_.end()) {
      out->insert(out->end(), it->second.begin(), it->second.end());
      return;
    }
  }
  std::vector<std::string> sym;
  for (unsigned char b : wb) sym.push_back(byte_enc_[b]);
  while (sym.size() > 1) {
    int best = INT_MAX;
    size_t bi = 0;
    for (size_t i = 0; i + 1 < sym.size(); ++i) {
      auto it = merge_rank_.find(sym[i] + '\x01' + sym[i + 1]);
      if (it != merge_rank_.end() && it->second < best) { best = it->second; bi = i; }
    }
    if (best == INT_MAX) break;
    const std::string a = sym[bi], b = sym[bi + 1];
    std::vector<std::string> nw;
    nw.reserve(sym.size());
    for (size_t i = 0; i < sym.size();) {
      if (i + 1 < sym.size() && sym[i] == a && sym[i + 1] == b) {
        nw.push_back(a + b);
        i += 2;
      } else {
        nw.push_back(sym[i]);
        ++i;
      }
    }
    sym.swap(nw);
  }
  std::vector<int> ids;
  for (auto& s : sym) {
    auto it = tok_to_id_.find(s);
    if (it != tok_to_id_.end()) {
      ids.push_back(it->second);
    } else {  // cannot happen for byte-level GPT-2 (every byte symbol is in the vocab); keep bytes separately
      for (unsigned char c : s) {
        auto jt = tok_to_id_.find(byte_enc_[c]);
        if (jt != tok_to_id_.end()) ids.push_back(jt->second);
      }
    }
  }
  out->insert(out->end(), ids.begin(), ids.end());
  std::lock_guard<std::mutex> g(cache_mu_);
  if (cache_.size() < 200000) cache_.emplace(wb, std::move(ids));
}

std::vector<int> BpeTokenizer::encode(const std::string& text) const {
  std::vector<int> out;
  // 1. split on added tokens (leftmost, then longest)
  std::vector<std::pair<std::string, int>> segs;  // (text, -1) or (content, id)
  size_t p = 0, seg0 = 0;
  while (p < text.size()) {
    int hit = -1;
    size_t hlen = 0;
    for (const auto& a : added_) {
      if (!a.first.empty() && text.compare(p, a.first.size(), a.first) == 0) {
        hit = a.second;
        hlen = a.first.size();
        break;  // longest first
      }
    }
    if (hit >= 0) {
      if (p > seg0) segs.emplace_back(text.substr(seg0, p - seg0), -1);
      segs.emplace_back(std::string(), hit);
      p += hlen;
      seg0 = p;
    } else {
      ++p;
    }
  }
  if (seg0 < text.size()) segs.emplace_back(text.substr(seg0), -1);
  // 2. GPT-2 pre-tokenizer regex on each plain segment, then byte-level BPE
  for (const auto& sg : segs) {
    if (sg.second >= 0) {
      out.push_back(sg.second);
      continue;
    }
    const std::vector<uint32_t> c = utf8_decode(sg.first);
    const size_t n = c.size();
    size_t i = 0;
    auto other = [&](uint32_t x) { return !re_space(x) && !re_letter(x) && !re_number(x); };
    while (i < n) {
      size_t e = i;
      // 's|'t|'re|'ve|'m|'ll|'d
      if (c[i] == '\'' && i + 1 < n) {
        const uint32_t a = c[i + 1];
        if (a == 's' || a == 't' || a == 'm' || a == 'd') e = i + 2;
        else if (i + 2 < n && ((a == 'r' && c[i + 2] == 'e') || (a == 'v' && c[i + 2] == 'e') ||
                               (a == 'l' && c[i + 2] == 'l')))
          e = i + 3;
      }
      if (e == i) {
        const size_t s = (c[i] == ' ' && i + 1 < n) ? i + 1 : i;
        if (re_letter(c[s])) {
          e = s;
          while (e < n && re_letter(c[e])) ++e;
        } else if (re_number(c[s])) {
          e = s;
          while (e < n && re_number(c[e])) ++e;
        } else if (other(c[s])) {
          e = s;
          while (e < n && other(c[e])) ++e;
        }
      }
      if (e == i) {  // whitespace: \s+(?!\S) then \s+
        size_t r = i;
        while (r < n && re_space(c[r])) ++r;
        if (r == n) e = r;
        else if (r - i >= 2) e = r - 1;
        else e = r;
      }
      if (e == i) e = i + 1;  // unreachable; never loop forever
      bpe_word(utf8_encode(c, i, e), &out);
      i = e;
    }
  }
  if (out.size() > 1024) out.resize(1024);  // tokenizer(..., truncation=True): model_max_length 1024
  return out;
}

}  // namespace tth

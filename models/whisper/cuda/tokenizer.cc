// Whisper tokenizer for the CUDA backend (see tokenizer.h).
#include "tokenizer.h"
#include "../gguf_pack.h"

#include <zlib.h>

#include <algorithm>
#include <cctype>
#include <climits>
#include <cstdint>
#include <cstring>
#include <fstream>
#include <iterator>
#include <locale.h>
#include <wctype.h>

namespace vcw {
namespace {

bool slurp(const std::string& p, std::string* out) {
  std::ifstream f(p, std::ios::binary);
  if (!f) return false;
  out->assign(std::istreambuf_iterator<char>(f), {});
  return true;
}

// meta.json is flat and trusted (tools/convert.py): integer by key, list of strings by key.
bool meta_int(const std::string& s, const char* key, int* out) {
  size_t k = s.find(std::string("\"") + key + "\"");
  if (k == std::string::npos) return false;
  size_t c = s.find(':', k);
  if (c == std::string::npos) return false;
  *out = (int)std::strtol(s.c_str() + c + 1, nullptr, 10);
  return true;
}
bool meta_strings(const std::string& s, const char* key, std::vector<std::string>* out) {
  size_t k = s.find(std::string("\"") + key + "\"");
  if (k == std::string::npos) return false;
  size_t a = s.find('[', k), e = s.find(']', a);
  if (a == std::string::npos || e == std::string::npos) return false;
  for (size_t i = a + 1; i < e;) {
    size_t q = s.find('"', i);
    if (q == std::string::npos || q > e) break;
    size_t q2 = s.find('"', q + 1);
    out->push_back(s.substr(q + 1, q2 - q - 1));
    i = q2 + 1;
  }
  return true;
}

// UTF-8 decode with CPython's errors="replace" (maximal subpart -> one U+FFFD).
std::string utf8_replace(const std::string& in) {
  static const char kRep[] = "\xEF\xBF\xBD";
  std::string out;
  out.reserve(in.size());
  const auto* s = reinterpret_cast<const unsigned char*>(in.data());
  const size_t n = in.size();
  size_t i = 0;
  while (i < n) {
    const unsigned char b = s[i];
    if (b < 0x80) { out.push_back((char)b); ++i; continue; }
    int len = 0;
    unsigned char lo = 0x80, hi = 0xBF;
    if (b >= 0xC2 && b <= 0xDF) len = 2;
    else if (b == 0xE0) { len = 3; lo = 0xA0; }
    else if (b >= 0xE1 && b <= 0xEC) len = 3;
    else if (b == 0xED) { len = 3; hi = 0x9F; }
    else if (b >= 0xEE && b <= 0xEF) len = 3;
    else if (b == 0xF0) { len = 4; lo = 0x90; }
    else if (b >= 0xF1 && b <= 0xF3) len = 4;
    else if (b == 0xF4) { len = 4; hi = 0x8F; }
    if (!len) { out += kRep; ++i; continue; }
    size_t k = 1;
    for (; k < (size_t)len; ++k) {
      if (i + k >= n) break;
      const unsigned char c = s[i + k];
      const unsigned char l = k == 1 ? lo : 0x80, h = k == 1 ? hi : 0xBF;
      if (c < l || c > h) break;
    }
    if (k == (size_t)len) { out.append(in, i, len); i += len; }
    else { out += kRep; i += k; }
  }
  return out;
}

// Code points of a UTF-8 string with their byte offsets (invalid bytes become U+FFFD, one byte each).
void to_cps(const std::string& s, std::vector<uint32_t>* cp, std::vector<size_t>* off) {
  const auto* p = reinterpret_cast<const unsigned char*>(s.data());
  size_t i = 0, n = s.size();
  while (i < n) {
    off->push_back(i);
    unsigned char b = p[i];
    uint32_t c;
    int len;
    if (b < 0x80) { c = b; len = 1; }
    else if ((b >> 5) == 6 && i + 1 < n) { c = ((b & 0x1F) << 6) | (p[i + 1] & 0x3F); len = 2; }
    else if ((b >> 4) == 14 && i + 2 < n) { c = ((b & 0x0F) << 12) | ((p[i + 1] & 0x3F) << 6) | (p[i + 2] & 0x3F); len = 3; }
    else if ((b >> 3) == 30 && i + 3 < n) {
      c = ((b & 0x07) << 18) | ((p[i + 1] & 0x3F) << 12) | ((p[i + 2] & 0x3F) << 6) | (p[i + 3] & 0x3F);
      len = 4;
    } else { c = 0xFFFD; len = 1; }
    cp->push_back(c);
    i += len;
  }
  off->push_back(n);
}

locale_t utf8_locale() {
  static locale_t loc = newlocale(LC_CTYPE_MASK, "C.UTF-8", (locale_t)0);
  return loc;
}

bool is_space(uint32_t c) {  // Unicode White_Space
  return (c >= 0x09 && c <= 0x0D) || c == 0x20 || c == 0x85 || c == 0xA0 || c == 0x1680 || (c >= 0x2000 && c <= 0x200A) ||
         c == 0x2028 || c == 0x2029 || c == 0x202F || c == 0x205F || c == 0x3000;
}
bool is_number(uint32_t c) {  // \p{N}: ASCII and Latin-1 exact; common Nd/No/Nl blocks elsewhere
  if (c < 0x80) return c >= '0' && c <= '9';
  if (c < 0x100) return c == 0xB2 || c == 0xB3 || c == 0xB9 || (c >= 0xBC && c <= 0xBE);
  static const uint32_t r[][2] = {{0x0660, 0x0669}, {0x06F0, 0x06F9}, {0x07C0, 0x07C9}, {0x0966, 0x096F}, {0x09E6, 0x09EF},
                                  {0x0A66, 0x0A6F}, {0x0AE6, 0x0AEF}, {0x0B66, 0x0B6F}, {0x0BE6, 0x0BF2}, {0x0C66, 0x0C6F},
                                  {0x0CE6, 0x0CEF}, {0x0D66, 0x0D78}, {0x0E50, 0x0E59}, {0x0ED0, 0x0ED9}, {0x0F20, 0x0F33},
                                  {0x1040, 0x1049}, {0x17E0, 0x17E9}, {0x1810, 0x1819}, {0x2070, 0x2070}, {0x2074, 0x2079},
                                  {0x2080, 0x2089}, {0x2150, 0x2182}, {0x2185, 0x2189}, {0x2460, 0x249B}, {0x24EA, 0x24FF},
                                  {0x2776, 0x2793}, {0x3007, 0x3007}, {0x3021, 0x3029}, {0x3038, 0x303A}, {0x3192, 0x3195},
                                  {0x3220, 0x3229}, {0x3248, 0x324F}, {0x3251, 0x325F}, {0x3280, 0x3289}, {0x32B1, 0x32BF},
                                  {0xFF10, 0xFF19}};
  for (auto& x : r)
    if (c >= x[0] && c <= x[1]) return true;
  return false;
}
bool is_letter(uint32_t c) {
  if (c < 0x80) return (c | 0x20) >= 'a' && (c | 0x20) <= 'z';
  if (c < 0x100) return c == 0xAA || c == 0xB5 || c == 0xBA || (c >= 0xC0 && c != 0xD7 && c != 0xF7);
  if (is_number(c) || is_space(c)) return false;
  locale_t loc = utf8_locale();
  return loc && iswalpha_l((wint_t)c, loc);
}
bool is_other(uint32_t c) { return !is_space(c) && !is_letter(c) && !is_number(c); }

}  // namespace

bool Tokenizer::load(const std::string& dir, std::string* err) {
  std::string meta, vb;
  if (const std::string gguf = vc::whisper::gguf::find_pack(dir); !gguf.empty()) {
    try {
      vc::whisper::gguf::Pack pack(gguf);
      meta = pack.string("whisper.native.meta_json");
      const auto& table = pack.tensor("whisper.native.vocab_bin");
      vb.assign(reinterpret_cast<const char*>(table.data), table.nbytes);
    } catch (const std::exception& e) {
      *err = e.what();
      return false;
    }
  } else {
    if (!slurp(dir + "/meta.json", &meta)) { *err = "cannot read " + dir + "/meta.json"; return false; }
    if (!slurp(dir + "/vocab.bin", &vb)) { *err = "cannot read " + dir + "/vocab.bin"; return false; }
  }
  if (!meta_int(meta, "eot", &eot) || !meta_int(meta, "sot", &sot) || !meta_int(meta, "timestamp_begin", &timestamp_begin) ||
      !meta_int(meta, "no_speech", &no_speech)) {
    *err = "meta.json lacks special tokens";
    return false;
  }
  // v3 layout (whisper.tokenizer): sot, languages..., translate, transcribe, startoflm, startofprev, nospeech,
  // notimestamps, timestamps...
  no_timestamps = timestamp_begin - 1;
  sot_prev = timestamp_begin - 3;
  sot_lm = timestamp_begin - 4;
  transcribe = timestamp_begin - 5;
  translate = timestamp_begin - 6;
  lang0 = sot + 1;
  nlang = translate - lang0;
  if (no_speech != timestamp_begin - 2 || nlang <= 0) { *err = "unexpected special-token layout"; return false; }
  langs_.clear();
  if (!meta_strings(meta, "languages", &langs_) || (int)langs_.size() != nlang) {
    *err = "meta.json languages list missing or not " + std::to_string(nlang) + " entries (re-run tools/convert.py)";
    return false;
  }
  size_t off = 0;
  auto rd32 = [&](uint32_t* v) {
    if (off + 4 > vb.size()) return false;
    std::memcpy(v, vb.data() + off, 4);
    off += 4;
    return true;
  };
  uint32_t n = 0;
  if (!rd32(&n) || (int)n != timestamp_begin) { *err = "vocab.bin size mismatch"; return false; }
  bytes_.assign(n, std::string());
  rank_.clear();
  rank_.reserve(eot * 2);
  for (uint32_t i = 0; i < n; ++i) {
    uint32_t len = 0;
    if (!rd32(&len) || off + len > vb.size()) { *err = "vocab.bin truncated"; return false; }
    bytes_[i].assign(vb.data() + off, len);
    off += len;
    if ((int)i < eot) rank_.emplace(bytes_[i], (int)i);
  }
  return true;
}

std::string Tokenizer::decode(const std::vector<int>& ids) const {
  std::string b;
  for (int t : ids)
    if (t >= 0 && t < timestamp_begin) b += bytes_[t];
  return utf8_replace(b);
}

std::string Tokenizer::decode_text(const std::vector<int>& ids) const {
  std::string b;
  for (int t : ids)
    if (t >= 0 && t < eot) b += bytes_[t];
  return utf8_replace(b);
}

void Tokenizer::bpe(const std::string& piece, std::vector<int>* out) const {
  auto it = rank_.find(piece);
  if (it != rank_.end()) { out->push_back(it->second); return; }
  // tiktoken byte_pair_merge: repeatedly merge the adjacent pair with the lowest rank (leftmost on ties).
  std::vector<size_t> b;  // part boundaries
  for (size_t i = 0; i <= piece.size(); ++i) b.push_back(i);
  auto rank_of = [&](size_t k) -> int {  // rank of parts k, k+1 merged
    if (k + 2 >= b.size()) return INT_MAX;
    auto r = rank_.find(piece.substr(b[k], b[k + 2] - b[k]));
    return r == rank_.end() ? INT_MAX : r->second;
  };
  while (b.size() > 2) {
    int best = INT_MAX;
    size_t bk = 0;
    for (size_t k = 0; k + 2 < b.size(); ++k) {
      int r = rank_of(k);
      if (r < best) { best = r; bk = k; }
    }
    if (best == INT_MAX) break;
    b.erase(b.begin() + (long)bk + 1);
  }
  for (size_t k = 0; k + 1 < b.size(); ++k) {
    auto r = rank_.find(piece.substr(b[k], b[k + 1] - b[k]));
    if (r != rank_.end()) out->push_back(r->second);
    else  // a single byte always has a rank in the GPT-2 byte table
      for (size_t j = b[k]; j < b[k + 1]; ++j) out->push_back(rank_.at(piece.substr(j, 1)));
  }
}

std::vector<int> Tokenizer::encode(const std::string& text) const {
  std::vector<uint32_t> cp;
  std::vector<size_t> off;
  to_cps(text, &cp, &off);
  const size_t n = cp.size();
  std::vector<int> out;
  size_t i = 0;
  auto emit = [&](size_t a, size_t e) { bpe(text.substr(off[a], off[e] - off[a]), &out); };
  while (i < n) {
    const uint32_t c = cp[i];
    // 's|'t|'re|'ve|'m|'ll|'d
    if (c == '\'' && i + 1 < n) {
      const uint32_t d = cp[i + 1];
      if (d == 's' || d == 't' || d == 'm' || d == 'd') { emit(i, i + 2); i += 2; continue; }
      if (i + 2 < n && ((d == 'r' && cp[i + 2] == 'e') || (d == 'v' && cp[i + 2] == 'e') || (d == 'l' && cp[i + 2] == 'l'))) {
        emit(i, i + 3);
        i += 3;
        continue;
      }
    }
    // ' ?\p{L}+', ' ?\p{N}+', ' ?[^\s\p{L}\p{N}]+'
    bool done = false;
    for (int cls = 0; cls < 3 && !done; ++cls) {
      auto in = [&](uint32_t x) { return cls == 0 ? is_letter(x) : cls == 1 ? is_number(x) : is_other(x); };
      size_t j = i;
      if (cp[j] == ' ' && j + 1 < n && in(cp[j + 1])) ++j;
      if (!in(cp[j])) continue;
      while (j < n && in(cp[j])) ++j;
      emit(i, j);
      i = j;
      done = true;
    }
    if (done) continue;
    // '\s+(?!\S)' then '\s+'
    size_t j = i;
    while (j < n && is_space(cp[j])) ++j;
    if (j > i) {
      size_t e = j;
      if (j < n && j - i > 1) e = j - 1;  // leave the last space to prefix the next word
      emit(i, e);
      i = e;
      continue;
    }
    emit(i, i + 1);  // unreachable for valid classes; keeps progress
    ++i;
  }
  return out;
}

int Tokenizer::language_token(const std::string& code) const {
  std::string c;
  for (char ch : code) {
    if (ch == '-' || ch == '_') break;
    c.push_back((char)std::tolower((unsigned char)ch));
  }
  for (size_t k = 0; k < langs_.size(); ++k)
    if (langs_[k] == c) return lang0 + (int)k;
  return -1;
}

std::string Tokenizer::language_code(int token) const {
  int k = token - lang0;
  return (k >= 0 && k < (int)langs_.size()) ? langs_[k] : std::string();
}

double compression_ratio(const std::string& text) {
  if (text.empty()) return 0.0;
  uLongf cap = compressBound((uLong)text.size());
  std::string buf(cap, '\0');
  if (compress(reinterpret_cast<Bytef*>(&buf[0]), &cap, reinterpret_cast<const Bytef*>(text.data()), (uLong)text.size()) != Z_OK)
    return 0.0;
  return (double)text.size() / (double)cap;
}

}  // namespace vcw

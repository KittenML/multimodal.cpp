// spacy_en.cc: spaCy English tokenizer + en_core_web_sm tagger, ported for misaki (see spacy_en.h).
#include "spacy_en.h"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <fstream>
#include <map>
#include <set>
#include <sstream>

#include "nlohmann/json.hpp"
#include "regex32.h"

namespace mfe {

// ------------------------------------------------------------------ hashes (murmurhash package)
uint64_t murmur64a(const void* key, int len, uint64_t seed) {
  const uint64_t m = 0xc6a4a7935bd1e995ULL;
  const int r = 47;
  uint64_t h = seed ^ (static_cast<uint64_t>(len) * m);
  const unsigned char* data = static_cast<const unsigned char*>(key);
  const unsigned char* end = data + (len / 8) * 8;
  while (data != end) {
    uint64_t k;
    std::memcpy(&k, data, 8);
    data += 8;
    k *= m; k ^= k >> r; k *= m;
    h ^= k; h *= m;
  }
  switch (len & 7) {
    case 7: h ^= static_cast<uint64_t>(data[6]) << 48; [[fallthrough]];
    case 6: h ^= static_cast<uint64_t>(data[5]) << 40; [[fallthrough]];
    case 5: h ^= static_cast<uint64_t>(data[4]) << 32; [[fallthrough]];
    case 4: h ^= static_cast<uint64_t>(data[3]) << 24; [[fallthrough]];
    case 3: h ^= static_cast<uint64_t>(data[2]) << 16; [[fallthrough]];
    case 2: h ^= static_cast<uint64_t>(data[1]) << 8; [[fallthrough]];
    case 1: h ^= static_cast<uint64_t>(data[0]); h *= m;
  }
  h ^= h >> r; h *= m; h ^= h >> r;
  return h;
}

static inline uint32_t rotl32(uint32_t x, int r) { return (x << r) | (x >> (32 - r)); }
static inline uint32_t fmix32(uint32_t h) {
  h ^= h >> 16; h *= 0x85ebca6b; h ^= h >> 13; h *= 0xc2b2ae35; h ^= h >> 16;
  return h;
}
void murmur3_x86_128(const void* key, int len, uint32_t seed, uint32_t out[4]) {
  const uint8_t* data = static_cast<const uint8_t*>(key);
  const int nblocks = len / 16;
  uint32_t h1 = seed, h2 = seed, h3 = seed, h4 = seed;
  const uint32_t c1 = 0x239b961b, c2 = 0xab0e9789, c3 = 0x38b34ae5, c4 = 0xa1e38b93;
  for (int i = 0; i < nblocks; i++) {
    uint32_t k[4];
    std::memcpy(k, data + i * 16, 16);
    uint32_t k1 = k[0], k2 = k[1], k3 = k[2], k4 = k[3];
    k1 *= c1; k1 = rotl32(k1, 15); k1 *= c2; h1 ^= k1;
    h1 = rotl32(h1, 19); h1 += h2; h1 = h1 * 5 + 0x561ccd1b;
    k2 *= c2; k2 = rotl32(k2, 16); k2 *= c3; h2 ^= k2;
    h2 = rotl32(h2, 17); h2 += h3; h2 = h2 * 5 + 0x0bcaa747;
    k3 *= c3; k3 = rotl32(k3, 17); k3 *= c4; h3 ^= k3;
    h3 = rotl32(h3, 15); h3 += h4; h3 = h3 * 5 + 0x96cd1c35;
    k4 *= c4; k4 = rotl32(k4, 18); k4 *= c1; h4 ^= k4;
    h4 = rotl32(h4, 13); h4 += h1; h4 = h4 * 5 + 0x32ac3b17;
  }
  const uint8_t* tail = data + nblocks * 16;
  uint32_t k1 = 0, k2 = 0, k3 = 0, k4 = 0;
  switch (len & 15) {
    case 15: k4 ^= tail[14] << 16; [[fallthrough]];
    case 14: k4 ^= tail[13] << 8; [[fallthrough]];
    case 13: k4 ^= tail[12] << 0; k4 *= c4; k4 = rotl32(k4, 18); k4 *= c1; h4 ^= k4; [[fallthrough]];
    case 12: k3 ^= tail[11] << 24; [[fallthrough]];
    case 11: k3 ^= tail[10] << 16; [[fallthrough]];
    case 10: k3 ^= tail[9] << 8; [[fallthrough]];
    case 9: k3 ^= tail[8] << 0; k3 *= c3; k3 = rotl32(k3, 17); k3 *= c4; h3 ^= k3; [[fallthrough]];
    case 8: k2 ^= static_cast<uint32_t>(tail[7]) << 24; [[fallthrough]];
    case 7: k2 ^= tail[6] << 16; [[fallthrough]];
    case 6: k2 ^= tail[5] << 8; [[fallthrough]];
    case 5: k2 ^= tail[4] << 0; k2 *= c2; k2 = rotl32(k2, 16); k2 *= c3; h2 ^= k2; [[fallthrough]];
    case 4: k1 ^= static_cast<uint32_t>(tail[3]) << 24; [[fallthrough]];
    case 3: k1 ^= tail[2] << 16; [[fallthrough]];
    case 2: k1 ^= tail[1] << 8; [[fallthrough]];
    case 1: k1 ^= tail[0] << 0; k1 *= c1; k1 = rotl32(k1, 15); k1 *= c2; h1 ^= k1;
  }
  h1 ^= len; h2 ^= len; h3 ^= len; h4 ^= len;
  h1 += h2; h1 += h3; h1 += h4;
  h2 += h1; h3 += h1; h4 += h1;
  h1 = fmix32(h1); h2 = fmix32(h2); h3 = fmix32(h3); h4 = fmix32(h4);
  h1 += h2; h1 += h3; h1 += h4;
  h2 += h1; h3 += h1; h4 += h1;
  out[0] = h1; out[1] = h2; out[2] = h3; out[3] = h4;
}

// thinc NumpyOps.hash: MurmurHash3_x86_128_uint64 (thinc's own 8-byte specialisation of the x64 128-bit hash)
static void thinc_hash(uint64_t val, uint32_t seed, uint32_t out[4]) {
  uint64_t h1 = val, h2;
  h1 *= 0x87c37b91114253d5ULL;
  h1 = (h1 << 31) | (h1 >> 33);
  h1 *= 0x4cf5ad432745937fULL;
  h1 ^= seed;
  h1 ^= 8;
  h2 = seed;
  h2 ^= 8;
  h1 += h2;
  h2 += h1;
  h1 ^= h1 >> 33; h1 *= 0xff51afd7ed558ccdULL; h1 ^= h1 >> 33; h1 *= 0xc4ceb9fe1a85ec53ULL; h1 ^= h1 >> 33;
  h2 ^= h2 >> 33; h2 *= 0xff51afd7ed558ccdULL; h2 ^= h2 >> 33; h2 *= 0xc4ceb9fe1a85ec53ULL; h2 ^= h2 >> 33;
  h1 += h2;
  h2 += h1;
  out[0] = static_cast<uint32_t>(h1 & 0xffffffffULL);
  out[1] = static_cast<uint32_t>(h1 >> 32);
  out[2] = static_cast<uint32_t>(h2 & 0xffffffffULL);
  out[3] = static_cast<uint32_t>(h2 >> 32);
}

SpacyEn::SpacyEn() = default;
SpacyEn::~SpacyEn() = default;

static bool read_all(const std::string& p, std::string* out) {
  std::ifstream f(p, std::ios::binary);
  if (!f) return false;
  std::stringstream ss;
  ss << f.rdbuf();
  *out = ss.str();
  return true;
}

bool SpacyEn::init(const std::string& dir, std::string* err) {
  std::string s;
  if (!read_all(dir + "/spacy_en.json", &s)) { *err = "missing " + dir + "/spacy_en.json"; return false; }
  auto m = nlohmann::json::parse(s, nullptr, false);
  if (m.is_discarded()) { *err = "bad spacy_en.json"; return false; }
  auto mk = [&](const char* key, std::unique_ptr<Regex32>* out) -> bool {
    if (m[key].is_null()) return true;
    out->reset(new Regex32(m[key].get<std::string>(), err));
    return (*out)->ok();
  };
  if (!mk("prefix", &prefix_) || !mk("suffix", &suffix_) || !mk("infix", &infix_) || !mk("url_match", &url_)) return false;
  if (!m["token_match"].is_null()) { *err = "token_match is not supported (en has none)"; return false; }
  for (auto it = m["rules"].begin(); it != m["rules"].end(); ++it) {
    Special sp;
    for (auto& t : it.value()) {
      U32 orth = from_utf8(t[0].get<std::string>());
      bool hn = !t[1].is_null();
      sp.toks.push_back({orth, {hn, hn ? from_utf8(t[1].get<std::string>()) : U32()}});
    }
    rules_[from_utf8(it.key())] = sp;
  }
  for (auto& e : m["special_matcher"]) {
    std::vector<U32> toks;
    for (auto& t : e[1]) toks.push_back(from_utf8(t.get<std::string>()));
    matcher_.push_back({from_utf8(e[0].get<std::string>()), toks});
  }
  for (auto it = m["lexeme_norm"].begin(); it != m["lexeme_norm"].end(); ++it)
    lexeme_norm_[std::stoull(it.key())] = from_utf8(it.value().get<std::string>());
  for (auto it = m["base_norms"].begin(); it != m["base_norms"].end(); ++it)
    base_norms_[from_utf8(it.key())] = from_utf8(it.value().get<std::string>());
  for (auto it = m["symbols"].begin(); it != m["symbols"].end(); ++it) symbols_[it.key()] = it.value().get<uint64_t>();
  for (auto& l : m["labels"]) labels_.push_back(l.get<std::string>());
  nTags_ = static_cast<int>(labels_.size());
  // weights in export order: 6x E, mixer W b G b, 4x (W b G b), softmax W b
  std::string b;
  if (!read_all(dir + "/spacy_en.f32", &b)) { *err = "missing spacy_en.f32"; return false; }
  blob_.resize(b.size() / 4);
  std::memcpy(blob_.data(), b.data(), blob_.size() * 4);
  size_t off = 0;
  std::vector<const float*> ptrs;
  int he = 0;
  for (auto& p : m["params"]) {
    size_t n = 1;
    for (auto& d : p["shape"]) n *= d.get<size_t>();
    ptrs.push_back(blob_.data() + off);
    if (p["node"] == "hashembed") {
      rows_[he] = p["shape"][0].get<int>();
      seeds_[he] = static_cast<uint32_t>(std::stoul(p["attrs"]["seed"].is_string() ? p["attrs"]["seed"].get<std::string>()
                                                                                     : std::to_string(p["attrs"]["seed"].get<int>())));
      ++he;
    }
    off += n;
  }
  if (off != blob_.size() || ptrs.size() != 28 || he != 6) { *err = "spacy_en.f32 layout mismatch"; return false; }
  for (int k = 0; k < 6; ++k) E_[k] = ptrs[k];
  mixW_ = ptrs[6]; mixb_ = ptrs[7]; mixG_ = ptrs[8]; mixB_ = ptrs[9];
  for (int l = 0; l < 4; ++l) { encW_[l] = ptrs[10 + 4 * l]; encb_[l] = ptrs[11 + 4 * l]; encG_[l] = ptrs[12 + 4 * l]; encB_[l] = ptrs[13 + 4 * l]; }
  smW_ = ptrs[26]; smb_ = ptrs[27];
  return true;
}

// ------------------------------------------------------------------ tokenizer
int SpacyEn::find_prefix(const U32& s) const {
  size_t a, b;
  if (!prefix_ || s.empty() || !prefix_->find(s, 0, false, &a, &b)) return 0;
  return static_cast<int>(b - a);
}
int SpacyEn::find_suffix(const U32& s) const {
  size_t a, b;
  if (!suffix_ || s.empty() || !suffix_->find(s, 0, false, &a, &b)) return 0;
  return static_cast<int>(b - a);
}

bool SpacyEn::push_special(const U32& s, std::vector<SpToken>* out) const {
  auto it = rules_.find(s);
  if (it == rules_.end()) return false;
  for (auto& t : it->second.toks) {
    SpToken k;
    k.text = t.first;
    k.has_norm = t.second.first;
    k.norm = t.second.second;
    out->push_back(k);
  }
  return true;
}

void SpacyEn::tokenize_span(const U32& span, std::vector<SpToken>* out) const {
  U32 string = span;
  std::vector<U32> prefixes, suffixes;
  size_t last_size = static_cast<size_t>(-1);
  while (!string.empty() && string.size() != last_size) {
    if (rules_.count(string)) break;
    last_size = string.size();
    int pre_len = find_prefix(string);
    U32 prefix, minus_pre;
    if (pre_len) {
      prefix = string.substr(0, pre_len);
      minus_pre = string.substr(pre_len);
      if (!minus_pre.empty() && rules_.count(minus_pre)) {
        string = minus_pre;
        prefixes.push_back(prefix);
        break;
      }
    }
    int suf_len = find_suffix(string.substr(pre_len));
    U32 suffix, minus_suf;
    if (suf_len) {
      suffix = string.substr(string.size() - suf_len);
      minus_suf = string.substr(0, string.size() - suf_len);
      if (!minus_suf.empty() && rules_.count(minus_suf)) {
        string = minus_suf;
        suffixes.push_back(suffix);
        break;
      }
    }
    if (pre_len && suf_len && static_cast<size_t>(pre_len + suf_len) <= string.size()) {
      string = string.substr(pre_len, string.size() - pre_len - suf_len);
      prefixes.push_back(prefix);
      suffixes.push_back(suffix);
    } else if (pre_len) {
      string = minus_pre;
      prefixes.push_back(prefix);
    } else if (suf_len) {
      string = minus_suf;
      suffixes.push_back(suffix);
    }
  }
  auto push = [&](const U32& t) { SpToken k; k.text = t; out->push_back(k); };
  for (auto& p : prefixes) push(p);
  if (!string.empty()) {
    size_t a, b;
    if (push_special(string, out)) {
    } else if (url_ && url_->find(string, 0, true, &a, &b)) {
      push(string);
    } else {
      std::vector<std::pair<size_t, size_t>> ms;
      size_t st = 0;
      while (infix_ && st <= string.size() && infix_->find(string, st, false, &a, &b)) {
        ms.push_back({a, b});
        st = b > a ? b : b + 1;
      }
      if (ms.empty()) {
        push(string);
      } else {
        size_t start = 0;
        for (auto& m : ms) {
          if (m.first == 0) continue;  // infix_start == start_before_infixes
          if (m.first != start) push(string.substr(start, m.first - start));
          if (m.first != m.second) push(string.substr(m.first, m.second - m.first));
          start = m.second;
        }
        U32 rest = string.substr(start);
        if (!rest.empty()) push(rest);
      }
    }
  }
  for (auto it = suffixes.rbegin(); it != suffixes.rend(); ++it) push(*it);
}

void SpacyEn::apply_special_matcher(std::vector<SpToken>* toks) const {
  struct Span { int start, end; const U32* key; };
  std::vector<Span> found;
  for (auto& e : matcher_) {
    const auto& pat = e.second;
    if (pat.empty()) continue;
    for (size_t i = 0; i + pat.size() <= toks->size(); ++i) {
      bool ok = true;
      for (size_t k = 0; k < pat.size() && ok; ++k) ok = (*toks)[i + k].text == pat[k];
      if (ok) found.push_back({static_cast<int>(i), static_cast<int>(i + pat.size()), &e.first});
    }
  }
  if (found.empty()) return;
  // len_start_cmp: ascending length, equal length -> descending start; then walk from the back
  std::stable_sort(found.begin(), found.end(), [](const Span& a, const Span& b) {
    int la = a.end - a.start, lb = b.end - b.start;
    if (la == lb) return b.start < a.start;
    return la < lb;
  });
  std::set<int> seen;
  std::vector<Span> kept;
  for (int i = static_cast<int>(found.size()) - 1; i >= 0; --i) {
    const Span& s = found[i];
    if (!seen.count(s.start) && !seen.count(s.end - 1)) kept.push_back(s);
    for (int k = s.start; k < s.end; ++k) seen.insert(k);
  }
  std::sort(kept.begin(), kept.end(), [](const Span& a, const Span& b) { return a.start < b.start; });
  std::map<int, Span> by_start;
  for (auto& s : kept) by_start[s.start] = s;
  std::vector<SpToken> out;
  for (int i = 0; i < static_cast<int>(toks->size());) {
    auto it = by_start.find(i);
    if (it == by_start.end()) { out.push_back((*toks)[i++]); continue; }
    const Span& s = it->second;
    U32 text;  // span.text
    for (int k = s.start; k < s.end; ++k) { text += (*toks)[k].text; if (k + 1 < s.end && (*toks)[k].spacy) text += U" "; }
    std::vector<SpToken> rep;
    if (push_special(text, &rep)) {
      for (auto& r : rep) r.spacy = false;
      rep.back().spacy = (*toks)[s.end - 1].spacy;
      for (auto& r : rep) out.push_back(r);
    } else {
      for (int k = s.start; k < s.end; ++k) out.push_back((*toks)[k]);
    }
    i = s.end;
  }
  *toks = out;
}

std::vector<SpToken> SpacyEn::tokenize(const U32& s) const {
  std::vector<SpToken> doc;
  if (s.empty()) return doc;
  size_t start = 0, i = 0;
  bool in_ws = isspace(s[0]);
  auto proc = [&](const U32& span) { if (!push_special(span, &doc)) tokenize_span(span, &doc); };
  for (; i < s.size(); ++i) {
    char32_t uc = s[i];
    if (isspace(uc) != in_ws) {
      if (start < i) proc(s.substr(start, i - start));
      if (uc == U' ') {
        if (!doc.empty()) doc.back().spacy = true;
        start = i + 1;
      } else {
        start = i;
      }
      in_ws = !in_ws;
    }
  }
  if (start < i) {
    proc(s.substr(start));
    doc.back().spacy = s.back() == U' ' && !in_ws;
  }
  apply_special_matcher(&doc);
  return doc;
}

// ------------------------------------------------------------------ features + tagger
U32 SpacyEn::lex_norm(const U32& s) const {
  std::string u = to_utf8(s);
  auto it = lexeme_norm_.find(murmur64a(u.data(), static_cast<int>(u.size()), 1));
  if (it != lexeme_norm_.end()) return it->second;
  auto jt = base_norms_.find(s);
  if (jt != base_norms_.end()) return jt->second;
  return lower(s);
}

uint64_t SpacyEn::sid(const U32& s) const {
  std::string u = to_utf8(s);
  if (u.empty()) return 0;
  auto it = symbols_.find(u);
  if (it != symbols_.end()) return it->second;
  return murmur64a(u.data(), static_cast<int>(u.size()), 1);
}

static U32 word_shape(const U32& text) {
  if (text.size() >= 100) return U"LONG";
  U32 shape;
  char32_t last = 0;
  bool has_last = false;
  int seq = 0;
  for (char32_t c : text) {
    char32_t sc;
    if (isalpha(c)) sc = isupper_c(c) ? U'X' : U'x';
    else if (isdigit(c)) sc = U'd';
    else sc = c;
    if (has_last && sc == last) {
      ++seq;
    } else {
      seq = 0;
      last = sc;
      has_last = true;
    }
    if (seq < 4) shape.push_back(sc);
  }
  return shape;
}

void SpacyEn::features(const std::vector<SpToken>& toks, std::vector<uint64_t>* f) const {
  f->clear();
  for (auto& t : toks) {
    U32 norm = t.has_norm ? t.norm : lex_norm(t.text);
    f->push_back(sid(norm));
    f->push_back(sid(t.text.substr(0, 1)));
    f->push_back(sid(t.text.size() > 3 ? t.text.substr(t.text.size() - 3) : t.text));
    f->push_back(sid(word_shape(t.text)));
    f->push_back(t.spacy ? 1 : 0);
    f->push_back(isspace_s(t.text) ? 1 : 0);
  }
}

static void maxout_ln(const float* X, int nI, const float* W, const float* b, const float* G, const float* B, int nO,
                      int nP, float* Y) {
  for (int o = 0; o < nO; ++o) {
    float best = 0;
    for (int p = 0; p < nP; ++p) {
      const float* w = W + (static_cast<size_t>(o) * nP + p) * nI;
      float acc = 0.f;
      for (int i = 0; i < nI; ++i) acc += X[i] * w[i];
      acc += b[o * nP + p];
      if (p == 0 || acc > best) best = acc;
    }
    Y[o] = best;
  }
  double mu = 0;
  for (int o = 0; o < nO; ++o) mu += Y[o];
  float muf = static_cast<float>(mu / nO);
  double var = 0;
  for (int o = 0; o < nO; ++o) { float d = Y[o] - muf; var += static_cast<double>(d) * d; }
  float varf = static_cast<float>(var / nO) + 1e-08f;
  float inv = 1.0f / std::sqrt(varf);
  for (int o = 0; o < nO; ++o) Y[o] = (Y[o] - muf) * inv * G[o] + B[o];
}

void SpacyEn::tag(std::vector<SpToken>* toks) const {
  const int N = static_cast<int>(toks->size());
  if (!N) return;
  const int W = width_;
  std::vector<uint64_t> f;
  features(*toks, &f);
  std::vector<float> x0(static_cast<size_t>(6 * W)), h(static_cast<size_t>(N) * W);
  for (int t = 0; t < N; ++t) {
    for (int k = 0; k < 6; ++k) {
      float* dst = x0.data() + k * W;
      std::fill(dst, dst + W, 0.f);
      uint64_t id = f[static_cast<size_t>(t) * 6 + k];
      uint32_t keys[4];
      thinc_hash(id, seeds_[k], keys);
      for (int q = 0; q < 4; ++q) {
        const float* row = E_[k] + static_cast<size_t>(keys[q] % static_cast<uint32_t>(rows_[k])) * W;
        for (int i = 0; i < W; ++i) dst[i] += row[i];
      }
    }
    maxout_ln(x0.data(), 6 * W, mixW_, mixb_, mixG_, mixB_, W, nP_, h.data() + static_cast<size_t>(t) * W);
  }
  const int pad = 4, M = N + 2 * pad;
  std::vector<float> flat(static_cast<size_t>(M) * W, 0.f), win(static_cast<size_t>(3 * W)), y(static_cast<size_t>(M) * W);
  std::copy(h.begin(), h.end(), flat.begin() + static_cast<size_t>(pad) * W);
  for (int l = 0; l < 4; ++l) {
    for (int r = 0; r < M; ++r) {
      for (int d = -1; d <= 1; ++d) {
        float* dst = win.data() + (d + 1) * W;
        int rr = r + d;
        if (rr < 0 || rr >= M) std::fill(dst, dst + W, 0.f);
        else std::copy(flat.begin() + static_cast<size_t>(rr) * W, flat.begin() + static_cast<size_t>(rr + 1) * W, dst);
      }
      maxout_ln(win.data(), 3 * W, encW_[l], encb_[l], encG_[l], encB_[l], W, nP_, y.data() + static_cast<size_t>(r) * W);
    }
    for (size_t i = 0; i < flat.size(); ++i) flat[i] += y[i];
  }
  for (int t = 0; t < N; ++t) {
    const float* xv = flat.data() + static_cast<size_t>(t + pad) * W;
    int best = 0;
    float bs = 0;
    for (int c = 0; c < nTags_; ++c) {
      float acc = 0.f;
      for (int i = 0; i < W; ++i) acc += xv[i] * smW_[static_cast<size_t>(c) * W + i];
      acc += smb_[c];
      if (c == 0 || acc > bs) { bs = acc; best = c; }
    }
    (*toks)[t].tag = labels_[best];
  }
}

}  // namespace mfe

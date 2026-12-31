// mithi_fe.cc: port of mithi_tts/frontend.py (+ misaki.espeak post-processing, indic_encoder preprocessing).
#include "mithi_fe.h"

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <chrono>
#include <fstream>
#include <sstream>

#include "maya_norm.h"
#include "misaki_en.h"
#include "nlohmann/json.hpp"
#include "sentencepiece_processor.h"

namespace mfe {

namespace {

const U32 kPunct = U",.!?;:—…\"“”()";  // PUNCT = ',.!?;:—…"“”()'
const char32_t kNukta = 0x093C;
const char32_t kBreath = 0x2042;  // ⁂
const int kBreathId = 7;

bool is_split_punct(char32_t c) { return kPunct.find(c) != U32::npos; }
bool in_punct_str(const U32& piece) { return piece.size() <= kPunct.size() && kPunct.find(piece) != U32::npos; }
bool is_ascii_letter(char32_t c) { return (c >= U'A' && c <= U'Z') || (c >= U'a' && c <= U'z'); }
bool is_dev(char32_t c) { return c >= 0x0900 && c <= 0x097F; }

bool read_file(const std::string& path, std::string* out) {
  std::ifstream f(path, std::ios::binary);
  if (!f) return false;
  std::stringstream ss;
  ss << f.rdbuf();
  *out = ss.str();
  return true;
}

// numpy .npy (version 1/2, little-endian int32/int64, C order, 1-D)
bool load_npy_int(const std::string& path, std::vector<int>* out, std::string* err) {
  std::string b;
  if (!read_file(path, &b) || b.size() < 10 || b.compare(0, 6, "\x93NUMPY") != 0) {
    *err = "cannot read " + path;
    return false;
  }
  int major = static_cast<unsigned char>(b[6]);
  size_t hl, off;
  if (major == 1) { hl = static_cast<unsigned char>(b[8]) | (static_cast<unsigned char>(b[9]) << 8); off = 10; }
  else { hl = static_cast<unsigned char>(b[8]) | (static_cast<unsigned char>(b[9]) << 8) |
               (static_cast<unsigned char>(b[10]) << 16) | (static_cast<size_t>(static_cast<unsigned char>(b[11])) << 24); off = 12; }
  std::string h = b.substr(off, hl);
  const char* data = b.data() + off + hl;
  size_t nbytes = b.size() - off - hl;
  if (h.find("'<i8'") != std::string::npos) {
    out->resize(nbytes / 8);
    for (size_t i = 0; i < out->size(); ++i) { int64_t v; std::memcpy(&v, data + 8 * i, 8); (*out)[i] = static_cast<int>(v); }
  } else if (h.find("'<i4'") != std::string::npos) {
    out->resize(nbytes / 4);
    std::memcpy(out->data(), data, out->size() * 4);
  } else {
    *err = "unsupported npy dtype in " + path + ": " + h;
    return false;
  }
  return true;
}

}  // namespace

// ------------------------------------------------------------------ regex helpers of frontend.py
U32 collapse_ws_runs(const U32& t) {
  U32 o;
  for (size_t i = 0; i < t.size();) {
    if (isspace(t[i])) {
      while (i < t.size() && isspace(t[i])) ++i;
      o.push_back(U' ');
    } else {
      o.push_back(t[i++]);
    }
  }
  return o;
}

U32 hyphen_between_words(const U32& t) {
  U32 o = t;
  for (size_t i = 1; i + 1 < t.size(); ++i)
    if (t[i] == U'-' && isword(t[i - 1]) && isword(t[i + 1])) o[i] = U' ';
  return o;
}

U32 sub_quote_dash(const U32& t) {
  U32 o;
  for (size_t i = 0; i < t.size();) {
    char32_t c = t[i];
    if (c == U'\'' || c == U'-' || c == 0x2013) {
      while (i < t.size() && (t[i] == U'\'' || t[i] == U'-' || t[i] == 0x2013)) ++i;
      o.push_back(U' ');
    } else {
      o.push_back(c);
      ++i;
    }
  }
  return o;
}

std::vector<U32> split_capture(const U32& t, bool (*is_sep)(char32_t)) {
  std::vector<U32> out;
  size_t s = 0;
  for (size_t i = 0; i < t.size(); ++i) {
    if (is_sep(t[i])) {
      out.push_back(t.substr(s, i - s));
      out.push_back(U32(1, t[i]));
      s = i + 1;
    }
  }
  out.push_back(t.substr(s));
  return out;
}

U32 restore_nukta(const U32& text, const U32& text_norm) {
  std::map<U32, U32> table;
  for (size_t i = 0; i < text.size();) {
    if (!is_dev(text[i])) { ++i; continue; }
    size_t j = i;
    while (j < text.size() && is_dev(text[j])) ++j;
    U32 w = text.substr(i, j - i);
    U32 d = nfd(w);
    if (d.find(kNukta) != U32::npos) {
      U32 dn;
      for (char32_t c : d) if (c != kNukta) dn.push_back(c);
      table[nfc(dn)] = nfc(w);
    }
    i = j;
  }
  if (table.empty()) return text_norm;
  U32 o;
  for (size_t i = 0; i < text_norm.size();) {
    if (!is_dev(text_norm[i])) { o.push_back(text_norm[i++]); continue; }
    size_t j = i;
    while (j < text_norm.size() && is_dev(text_norm[j])) ++j;
    U32 g = text_norm.substr(i, j - i);
    auto it = table.find(g);
    o += it == table.end() ? g : it->second;
    i = j;
  }
  return o;
}

U32 fix_matras(const U32& t0) {
  static const std::pair<U32, U32> kFix[] = {
      {U"ाॅ", U"ॉ"}, {U"ॅा", U"ॉ"}, {U"ाे", U"ो"},
      {U"ेा", U"ो"}, {U"ाै", U"ौ"}, {U"ैा", U"ौ"}};
  U32 t = t0;
  for (auto& f : kFix) t = replace(t, f.first, f.second);
  U32 o;  // DOUBLE_SIGN = r"([ा-ौ])[ा-ौ]+" -> r"\1"
  auto sign = [](char32_t c) { return c >= 0x093E && c <= 0x094C; };
  for (size_t i = 0; i < t.size();) {
    if (sign(t[i]) && i + 1 < t.size() && sign(t[i + 1])) {
      o.push_back(t[i]);
      size_t j = i + 1;
      while (j < t.size() && sign(t[j])) ++j;
      i = j;
    } else {
      o.push_back(t[i++]);
    }
  }
  return o;
}

// LATIN_RUN = r"([A-Za-z][A-Za-z']*(?:\s+[A-Za-z][A-Za-z']*)*)" -- re.split with the capture group
static std::vector<U32> split_latin(const U32& t) {
  std::vector<U32> out;
  size_t s = 0, i = 0;
  while (i < t.size()) {
    if (!is_ascii_letter(t[i])) { ++i; continue; }
    size_t j = i + 1;
    while (j < t.size() && (is_ascii_letter(t[j]) || t[j] == U'\'')) ++j;
    for (;;) {  // (?:\s+[A-Za-z][A-Za-z']*)*
      size_t k = j;
      while (k < t.size() && isspace(t[k])) ++k;
      if (k == j || k >= t.size() || !is_ascii_letter(t[k])) break;
      ++k;
      while (k < t.size() && (is_ascii_letter(t[k]) || t[k] == U'\'')) ++k;
      j = k;
    }
    out.push_back(t.substr(s, i - s));
    out.push_back(t.substr(i, j - i));
    s = i = j;
  }
  out.push_back(t.substr(s));
  return out;
}
static bool latin_fullmatch(const U32& r) {
  auto parts = split_latin(r);
  return parts.size() == 3 && parts[0].empty() && parts[2].empty();
}

// ------------------------------------------------------------------ MithiFrontEnd
MithiFrontEnd::MithiFrontEnd() = default;
MithiFrontEnd::~MithiFrontEnd() = default;

const std::vector<std::string>& MithiFrontEnd::languages() {
  static const std::vector<std::string> k = {"hi", "en", "bn", "gu", "kn", "ml", "mr", "or", "pa", "ta", "te"};
  return k;
}

int MithiFrontEnd::kokoro_id(char32_t c) const {
  auto it = k_vocab_.find(c);
  return it == k_vocab_.end() ? -1 : it->second;
}

static double fe_now() { return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count(); }

bool MithiFrontEnd::init(const FrontEndConfig& cfg, std::string* err) {
  cfg_ = cfg;
  const bool tl = std::getenv("MITHI_FE_INIT_LOG") != nullptr;
  double t0 = fe_now();
  auto mark = [&](const char* what) { if (tl) std::fprintf(stderr, "[mithi_fe init] %s %.3f s\n", what, fe_now() - t0); t0 = fe_now(); };
  std::string s;
  if (!read_file(cfg.assets + "/mithi_tts/vocab.json", &s) && !read_file(cfg.assets + "/vocab.json", &s)) {
    *err = "vocab.json not found under " + cfg.assets;
    return false;
  }
  auto v = nlohmann::json::parse(s, nullptr, false);
  if (v.is_discarded()) { *err = "bad vocab.json"; return false; }
  for (auto it = v.begin(); it != v.end(); ++it) {
    U32 k = from_utf8(it.key());
    if (k.size() == 1) fe_vocab_[k[0]] = it.value().get<int>();
  }
  fe_vocab_[kBreath] = kBreathId;
  if (!read_file(cfg.assets + "/kokoro_config.json", &s)) { *err = "kokoro_config.json missing"; return false; }
  auto kc = nlohmann::json::parse(s, nullptr, false);
  if (kc.is_discarded() || !kc.contains("vocab")) { *err = "bad kokoro_config.json"; return false; }
  for (auto it = kc["vocab"].begin(); it != kc["vocab"].end(); ++it) {
    U32 k = from_utf8(it.key());
    if (k.size() == 1) k_vocab_[k[0]] = it.value().get<int>();
  }
  sp_ = std::make_unique<sentencepiece::SentencePieceProcessor>();
  auto st = sp_->Load(cfg.assets + "/indic_encoder/spiece.model");
  if (!st.ok()) { *err = "sentencepiece: " + st.ToString(); return false; }
  if (!load_npy_int(cfg.assets + "/indic_encoder/old2new.npy", &old2new_, err)) return false;
  mark("vocab+sentencepiece+old2new");
  helpers_ = std::make_unique<G2PHelpers>(cfg.helper_exe, cfg.espeak_data);
  norm_ = std::make_unique<MayaNormalizer>();
  if (!norm_->init(cfg.data, err)) return false;
  mark("maya tables");
  en_ = std::make_unique<MisakiEn>();
  auto fb = [this](const U32& w, bool* ok, U32* ps, std::string* e) { return espeak_fallback_en(w, ok, ps, e); };
  if (!en_->init(cfg.data, fb, err)) return false;
  mark("misaki lexicons + spacy");
  return true;
}

// misaki.espeak.EspeakG2P(language=lang).__call__(text)[0]
bool MithiFrontEnd::g2p_espeak(const std::string& lang, const U32& text0, U32* out, std::string* err) {
  U32 text = replace(replace(text0, U"«", U"“"), U"»", U"”");
  text = replace(replace(text, U"(", U"«"), U")", U"»");
  std::vector<std::string> lines;
  if (!helpers_->get(lang, false)->phonemize(to_utf8(text), &lines, err)) return false;
  if (lines.empty()) { out->clear(); return true; }
  U32 ps = strip(from_utf8(lines[0]));
  static std::vector<std::pair<U32, U32>> e2m = [] {
    std::vector<std::pair<U32, U32>> v = {
        {U"a^ɪ", U"I"}, {U"a^ʊ", U"W"}, {U"d^z", U"ʣ"}, {U"d^ʒ", U"ʤ"},
        {U"e^ɪ", U"A"}, {U"o^ʊ", U"O"}, {U"ə^ʊ", U"Q"}, {U"s^s", U"S"},
        {U"t^s", U"ʦ"}, {U"t^ʃ", U"ʧ"}, {U"ɔ^ɪ", U"Y"}};
    std::sort(v.begin(), v.end());  // sorted(self.e2m.items()): code-point order of the keys
    return v;
  }();
  for (auto& kv : e2m) ps = replace(ps, kv.first, kv.second);
  ps = replace(ps, U"^", U"");
  ps = replace(ps, U"-", U"");
  ps = replace(replace(ps, U"«", U"("), U"»", U")");
  *out = ps;
  return true;
}

// misaki.espeak.EspeakFallback(british=False).__call__(token) -> (ps, rating 2) or (None, None)
bool MithiFrontEnd::espeak_fallback_en(const U32& word, bool* ok, U32* out, std::string* err) {
  std::vector<std::string> lines;
  if (!helpers_->get("en-us", true)->phonemize(to_utf8(word), &lines, err)) return false;
  if (lines.empty()) { *ok = false; return true; }
  U32 ps = strip(from_utf8(lines[0]));
  static const std::vector<std::pair<U32, U32>> e2m = [] {
    std::vector<std::pair<U32, U32>> v = {
        {U"ʔˌn̩", U"ʔn"}, {U"ʔn̩", U"ʔn"}, {U"a^ɪ", U"I"},
        {U"a^ʊ", U"W"}, {U"d^ʒ", U"ʤ"}, {U"e^ɪ", U"A"}, {U"e", U"A"},
        {U"t^ʃ", U"ʧ"}, {U"ɔ^ɪ", U"Y"}, {U"ə^l", U"ᵊl"}, {U"ʲo", U"jo"},
        {U"ʲə", U"jə"}, {U"ʲ", U""}, {U"ɚ", U"əɹ"}, {U"r", U"ɹ"},
        {U"x", U"k"}, {U"ç", U"k"}, {U"ɐ", U"ə"}, {U"ɬ", U"l"}, {U"̃", U""}};
    std::stable_sort(v.begin(), v.end(), [](auto& a, auto& b) { return a.first.size() > b.first.size(); });
    return v;
  }();
  for (auto& kv : e2m) ps = replace(ps, kv.first, kv.second);
  {  // re.sub(r'(\S)̩', r'ᵊ\1', ps).replace(chr(809), '')
    U32 o;
    for (size_t i = 0; i < ps.size(); ++i) {
      if (i + 1 < ps.size() && ps[i + 1] == 0x329 && !isspace(ps[i])) {
        o.push_back(0x1D4A);
        o.push_back(ps[i]);
        ++i;
      } else {
        o.push_back(ps[i]);
      }
    }
    ps.clear();
    for (char32_t c : o) if (c != 0x329) ps.push_back(c);
  }
  ps = replace(ps, U"o^ʊ", U"O");
  ps = replace(ps, U"ɜːɹ", U"ɜɹ");
  ps = replace(ps, U"ɜː", U"ɜɹ");
  ps = replace(ps, U"ɪə", U"iə");
  ps = replace(ps, U"ː", U"");
  ps = replace(ps, U"o", U"ɔ");
  ps = replace(ps, U"ɾ", U"T");
  ps = replace(ps, U"ʔ", U"t");
  *out = replace(ps, U"^", U"");
  *ok = true;
  return true;
}

bool MithiFrontEnd::g2p_en(const U32& text, U32* ps, std::string* err) { return en_->g2p(text, ps, err); }

bool MithiFrontEnd::phonemize_hi_(const U32& chunk0, U32* out, std::string* err) {
  U32 chunk = strip(sub_quote_dash(chunk0));
  if (chunk.empty()) { out->clear(); return true; }
  U32 ps;
  if (!g2p_espeak("hi", chunk, &ps, err)) return false;
  *out = replace(replace(ps, U"r.", U"ɽ"), U".", U"");
  return true;
}

bool MithiFrontEnd::phonemize_(const U32& text, const U32& text_norm, const std::string& lang, U32* result,
                               std::string* err) {
  bool hm = lang == "hi" || lang == "mr";
  U32 t = hm ? restore_nukta(text, text_norm) : text_norm;
  if (hm) t = fix_matras(t);
  t = replace(replace(t, U"।", U"."), U"॥", U".");
  t = hyphen_between_words(t);
  U32 out;
  for (const U32& piece : split_capture(t, is_split_punct)) {
    if (piece.empty()) continue;
    if (in_punct_str(piece)) {
      out = rstrip(out) + piece + U" ";
      continue;
    }
    std::vector<U32> words;
    for (U32 run : split_latin(piece)) {
      run = strip(run);
      if (run.empty()) continue;
      U32 w;
      if (latin_fullmatch(run)) {
        if (!g2p_en(run, &w, err)) return false;
      } else if (lang == "hi") {
        if (!phonemize_hi_(run, &w, err)) return false;
      } else if (lang == "en") {
        if (!g2p_en(run, &w, err)) return false;
      } else {
        if (!g2p_espeak(lang, run, &w, err)) return false;
      }
      words.push_back(w);
    }
    if (!words.empty()) {
      std::vector<U32> nz;
      for (auto& w : words) if (!w.empty()) nz.push_back(w);
      out += join(nz, U" ") + U" ";
    }
  }
  out = strip(collapse_ws_runs(out));
  out = replace(out, U"ɭ", U"l");   // IPA_ALIASES {"ɭ": "l", "ʉ": "u", "̩": "", "+": ""}
  out = replace(out, U"ʉ", U"u");
  out = replace(out, U"̩", U"");
  out = replace(out, U"+", U"");
  U32 f;
  for (char32_t c : out) if (fe_vocab_.count(c)) f.push_back(c);
  *result = f;
  return true;
}

bool MithiFrontEnd::phonemes(const U32& text, const std::string& lang, U32* norm, U32* ps, std::string* err) {
  auto key = std::make_pair(lang, text);
  {
    std::lock_guard<std::mutex> lk(cache_mu_);
    auto it = cache_.find(key);
    if (it != cache_.end()) { *norm = it->second.first; *ps = it->second.second; return true; }
  }
  if (std::find(languages().begin(), languages().end(), lang) == languages().end()) {
    *err = "unsupported language: " + lang;
    return false;
  }
  U32 n = norm_->normalise_text(text, lang);
  U32 p;
  if (!phonemize_(text, n, lang, &p, err)) return false;
  std::lock_guard<std::mutex> lk(cache_mu_);
  if (cache_.size() > 4096) cache_.clear();
  cache_[key] = {n, p};
  *norm = n;
  *ps = p;
  return true;
}

std::vector<U32> MithiFrontEnd::words_of(const U32& text, const U32& text_norm) const {
  U32 t = fix_matras(restore_nukta(text, text_norm));
  t = replace(replace(t, U"।", U"."), U"॥", U".");
  t = hyphen_between_words(t);
  t = sub_quote_dash(t);
  U32 out;
  for (const U32& piece : split_capture(t, is_split_punct)) {
    if (piece.empty()) continue;
    if (in_punct_str(piece)) out = rstrip(out) + piece + U" ";
    else out = out + strip(piece) + U" ";
  }
  std::vector<U32> words;
  for (const U32& g : split_sep(collapse_ws_runs(out), U" ")) {
    if (g.empty()) continue;
    bool allp = true;
    for (char32_t c : g) if (!is_split_punct(c)) { allp = false; break; }
    if (allp) {
      if (!words.empty()) words.back() += g;
    } else {
      words.push_back(g);
    }
  }
  return words;
}

void MithiFrontEnd::token_words(const std::vector<int>& ids, std::vector<int>* out, int* n_groups) const {
  int space = fe_vocab_.at(U' ');
  std::vector<int> punct_ids;
  for (char32_t c : kPunct) { auto it = fe_vocab_.find(c); if (it != fe_vocab_.end()) punct_ids.push_back(it->second); }
  out->clear();
  int w = -1, last = -1;
  bool in_word = false;
  for (size_t k = 0; k < ids.size(); ++k) {
    int t = ids[k];
    if (k == 0 || k + 1 == ids.size() || t == space) {
      out->push_back(-1);
      in_word = false;
    } else if (t == kBreathId || std::find(punct_ids.begin(), punct_ids.end(), t) != punct_ids.end()) {
      out->push_back(last);
    } else {
      if (!in_word) { ++w; in_word = true; }
      out->push_back(w);
      last = w;
    }
  }
  *n_groups = w + 1;
}

// indic_encoder.preprocess + IndicTextEncoder.pieces
bool MithiFrontEnd::pieces(const std::vector<U32>& words, std::vector<int>* raw, std::vector<int>* ids,
                           std::vector<int>* owner) {
  raw->assign(1, 2);
  owner->assign(1, -1);
  for (size_t w = 0; w < words.size(); ++w) {
    U32 d = nfkd(collapse_ws(words[w]));
    U32 kept;
    for (char32_t c : d) if (combining(c) == 0) kept.push_back(c);
    std::vector<int> p;
    auto st = sp_->Encode(to_utf8(lower(kept)), &p);
    if (!st.ok()) return false;
    for (int x : p) { raw->push_back(x); owner->push_back(static_cast<int>(w)); }
  }
  raw->push_back(3);
  owner->push_back(-1);
  ids->clear();
  for (int x : *raw) ids->push_back(x >= 0 && x < static_cast<int>(old2new_.size()) ? old2new_[x] : -1);
  return true;
}

bool MithiFrontEnd::split_text(const U32& text0, const std::string& lang, int limit, std::vector<U32>* out,
                               std::string* err) {
  out->clear();
  U32 text = collapse_ws(text0);
  if (lang == "or") text = replace(text, U"ୱ", U"ବ");
  U32 n, p;
  if (!phonemes(text, lang, &n, &p, err)) return false;
  if (static_cast<int>(p.size()) <= limit) { out->push_back(text); return true; }
  auto split_after = [](const U32& s, const U32& set) {  // re.split(r"(?<=[set])\s+", s)
    std::vector<U32> parts;
    size_t st = 0;
    for (size_t i = 1; i < s.size(); ++i) {
      if (isspace(s[i]) && set.find(s[i - 1]) != U32::npos) {
        size_t j = i;
        while (j < s.size() && isspace(s[j])) ++j;
        parts.push_back(s.substr(st, i - st));
        st = j;
        i = j - 1;
      }
    }
    parts.push_back(s.substr(st));
    return parts;
  };
  std::vector<U32> parts;
  for (auto& s : split_after(text, U".!?।॥")) { U32 q = strip(s); if (!q.empty()) parts.push_back(q); }
  for (auto& s : parts) {
    if (!phonemes(s, lang, &n, &p, err)) return false;
    if (static_cast<int>(p.size()) <= limit) { out->push_back(s); continue; }
    U32 cur;
    for (auto& piece : split_after(s, U",;:")) {
      if (!cur.empty()) {
        if (!phonemes(cur + U" " + piece, lang, &n, &p, err)) return false;
        if (static_cast<int>(p.size()) > limit) { out->push_back(cur); cur = piece; continue; }
      }
      cur = strip(cur + U" " + piece);
    }
    if (!cur.empty()) out->push_back(cur);
  }
  return true;
}

bool MithiFrontEnd::run(const U32& text, const std::string& lang, Products* r, std::string* err) {
  if (!phonemes(text, lang, &r->norm, &r->ps, err)) return false;
  r->ids.assign(1, 0);
  for (char32_t c : r->ps) { int id = kokoro_id(c); if (id >= 0) r->ids.push_back(id); }
  r->ids.push_back(0);
  r->words = words_of(text, r->norm);
  token_words(r->ids, &r->tok_word, &r->n_groups);
  std::vector<U32> ws = split_ws(join(r->words, U" "));
  if (!pieces(ws, &r->sp_raw, &r->sp_ids, &r->sp_owner)) { *err = "sentencepiece encode failed"; return false; }
  return true;
}

}  // namespace mfe

// models/vieneu/arm/vn_prompt.cc: see vn_prompt.h.
#include "vn_prompt.h"

#include <algorithm>
#include <cctype>
#include <climits>
#include <cstdint>
#include <cstring>

#include "../../../core/src/registry/json_lite.h"

namespace vc::vieneu {
namespace {
#include "unicode_tables.inc"

template <size_t N>
bool in_ranges(const uint32_t (&r)[N][2], uint32_t cp) {
  size_t lo = 0, hi = N;
  while (lo < hi) {
    size_t mid = (lo + hi) / 2;
    if (cp < r[mid][0]) hi = mid;
    else if (cp > r[mid][1]) lo = mid + 1;
    else return true;
  }
  return false;
}

void utf8_put(uint32_t cp, std::string* out) {
  if (cp < 0x80) out->push_back((char)cp);
  else if (cp < 0x800) { out->push_back((char)(0xC0 | (cp >> 6))); out->push_back((char)(0x80 | (cp & 0x3F))); }
  else if (cp < 0x10000) {
    out->push_back((char)(0xE0 | (cp >> 12))); out->push_back((char)(0x80 | ((cp >> 6) & 0x3F)));
    out->push_back((char)(0x80 | (cp & 0x3F)));
  } else {
    out->push_back((char)(0xF0 | (cp >> 18))); out->push_back((char)(0x80 | ((cp >> 12) & 0x3F)));
    out->push_back((char)(0x80 | ((cp >> 6) & 0x3F))); out->push_back((char)(0x80 | (cp & 0x3F)));
  }
}

struct Cps {
  std::vector<uint32_t> cp;
  std::vector<size_t> off;  // byte offset of each code point; off[n] = size
};
Cps decode(std::string_view s) {
  Cps c;
  size_t i = 0;
  uint32_t cp;
  while (i < s.size()) {
    c.off.push_back(i);
    if (!utf8_next(s, &i, &cp)) cp = 0xFFFD;
    c.cp.push_back(cp);
  }
  c.off.push_back(s.size());
  return c;
}

bool is_nl(uint32_t c) { return c == '\r' || c == '\n'; }

// The tokenizer.json Split regex (Isolated, invert false):
//   (?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}| ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+
// as a hand-written leftmost-first matcher. Returns the match length in code points at position i (>= 1).
size_t match_at(const std::vector<uint32_t>& s, size_t i) {
  const size_t n = s.size();
  auto L = [&](size_t k) { return k < n && uni_is_letter(s[k]); };
  auto N = [&](size_t k) { return k < n && uni_is_number(s[k]); };
  auto S = [&](size_t k) { return k < n && uni_is_space(s[k]); };
  // 1. contractions (ASCII, case-insensitive)
  if (s[i] == '\'' && i + 1 < n) {
    auto lc = [&](size_t k) -> uint32_t { return k < n && s[k] < 128 ? (uint32_t)tolower((int)s[k]) : 0u; };
    static const char* const kC[] = {"s", "t", "re", "ve", "m", "ll", "d"};
    for (const char* c : kC) {
      size_t len = strlen(c), j = 0;
      while (j < len && lc(i + 1 + j) == (uint32_t)c[j]) ++j;
      if (j == len) return 1 + len;
    }
  }
  // 2. [^\r\n\p{L}\p{N}]?\p{L}+
  {
    size_t j = i;
    if (!is_nl(s[j]) && !L(j) && !N(j) && L(j + 1)) ++j;  // optional char only when letters follow
    if (L(j)) {
      while (L(j)) ++j;
      return j - i;
    }
  }
  // 3. \p{N}
  if (N(i)) return 1;
  // 4. ' ?[^\s\p{L}\p{N}]+[\r\n]*'
  {
    auto C = [&](size_t k) { return k < n && !S(k) && !L(k) && !N(k); };
    size_t j = i;
    if (s[j] == ' ' && C(j + 1)) ++j;
    if (C(j)) {
      while (C(j)) ++j;
      while (j < n && is_nl(s[j])) ++j;
      return j - i;
    }
  }
  // whitespace run [i, k)
  size_t k = i;
  while (S(k)) ++k;
  if (k > i) {
    // 5. \s*[\r\n]+ : up to the last newline of the run
    size_t last_nl = SIZE_MAX;
    for (size_t j = i; j < k; ++j)
      if (is_nl(s[j])) last_nl = j;
    if (last_nl != SIZE_MAX) return last_nl + 1 - i;
    // 6. \s+(?!\S)
    if (k == n) return k - i;
    if (k - i >= 2) return k - 1 - i;
    // 7. \s+
    return k - i;
  }
  return 1;  // unreachable with the classes above (every code point is L, N, \s or other); keep progress
}

}  // namespace

bool utf8_next(std::string_view s, size_t* i, uint32_t* cp) {
  const unsigned char* p = (const unsigned char*)s.data();
  size_t n = s.size(), k = *i;
  unsigned char c = p[k];
  int len = c < 0x80 ? 1 : (c >> 5) == 6 ? 2 : (c >> 4) == 14 ? 3 : (c >> 3) == 30 ? 4 : 0;
  if (len == 0 || k + len > n) { *i = k + 1; return false; }
  uint32_t v = len == 1 ? c : len == 2 ? (c & 0x1F) : len == 3 ? (c & 0x0F) : (c & 0x07);
  for (int j = 1; j < len; ++j) {
    if ((p[k + j] & 0xC0) != 0x80) { *i = k + 1; return false; }
    v = (v << 6) | (p[k + j] & 0x3F);
  }
  *i = k + len;
  *cp = v;
  return true;
}
bool uni_is_letter(uint32_t cp) { return in_ranges(kL, cp); }
bool uni_is_number(uint32_t cp) { return in_ranges(kN, cp); }
bool uni_is_digit(uint32_t cp) { return in_ranges(kD, cp); }
bool uni_is_space(uint32_t cp) {
  return (cp >= 9 && cp <= 13) || cp == 32 || cp == 0x85 || cp == 0xA0 || cp == 0x1680 || (cp >= 0x2000 && cp <= 0x200A) ||
         cp == 0x2028 || cp == 0x2029 || cp == 0x202F || cp == 0x205F || cp == 0x3000;
}

// ---------------------------------------------------------------- tokenizer
bool PhonemeTokenizer::load_json(std::string_view text, std::string* err) {
  json::Value root;
  if (!json::parse(text, &root, err)) return false;
  const json::Value* model = root.get("model");
  if (!model || model->string_or("type", "") != "BPE") { *err = "tokenizer: model.type must be BPE"; return false; }
  if (model->bool_or("byte_fallback", false) || !model->string_or("continuing_subword_prefix", "").empty() ||
      !model->string_or("end_of_word_suffix", "").empty()) {
    *err = "tokenizer: unsupported BPE options";
    return false;
  }
  const json::Value* pre = root.get("pre_tokenizer");
  if (!pre || pre->string_or("type", "") != "Sequence") { *err = "tokenizer: pre_tokenizer must be a Sequence"; return false; }
  const json::Value* norm = root.get("normalizer");
  if (norm && !norm->is_null() && norm->string_or("type", "") != "NFC") { *err = "tokenizer: only an NFC normaliser"; return false; }
  const json::Value* vocab = model->get("vocab");
  const json::Value* merges = model->get("merges");
  if (!vocab || !vocab->is_object() || !merges || !merges->is_array()) { *err = "tokenizer: vocab/merges"; return false; }
  for (const auto& m : vocab->obj) vocab_[m.first] = (int32_t)m.second.num;
  for (size_t r = 0; r < merges->arr.size(); ++r) {
    const json::Value& m = merges->arr[r];
    std::string key;
    if (m.is_array() && m.arr.size() == 2) key = m.arr[0].str + " " + m.arr[1].str;
    else if (m.is_string()) key = m.str;
    else { *err = "tokenizer: merge entry"; return false; }
    merge_rank_.emplace(key, (int32_t)r);
  }
  if (const json::Value* added = root.get("added_tokens"); added && added->is_array())
    for (const auto& a : added->arr) specials_.push_back({a.string_or("content", ""), (int32_t)a.number_or("id", -1)});
  std::sort(specials_.begin(), specials_.end(),
            [](const auto& a, const auto& b) { return a.first.size() > b.first.size(); });
  std::string unk = model->string_or("unk_token", "");
  unk_ = unk.empty() ? -1 : id_of(unk);
  // GPT-2 bytes_to_unicode
  std::vector<int> bs;
  for (int b = '!'; b <= '~'; ++b) bs.push_back(b);
  for (int b = 0xA1; b <= 0xAC; ++b) bs.push_back(b);
  for (int b = 0xAE; b <= 0xFF; ++b) bs.push_back(b);
  std::vector<uint32_t> cs(256, 0);
  std::vector<bool> has(256, false);
  for (int b : bs) { has[b] = true; cs[b] = (uint32_t)b; }
  uint32_t extra = 0;
  for (int b = 0; b < 256; ++b)
    if (!has[b]) cs[b] = 256 + extra++;
  for (int b = 0; b < 256; ++b) { byte_char_[b].clear(); utf8_put(cs[b], &byte_char_[b]); }
  return true;
}

int32_t PhonemeTokenizer::id_of(const std::string& token) const {
  auto it = vocab_.find(token);
  if (it != vocab_.end()) return it->second;
  for (const auto& s : specials_)
    if (s.first == token) return s.second;
  return -1;
}

void PhonemeTokenizer::bpe_piece(std::string_view bytes, std::vector<int32_t>* out) const {
  std::vector<std::string> sym;
  sym.reserve(bytes.size());
  for (unsigned char b : bytes) sym.push_back(byte_char_[b]);
  while (sym.size() > 1) {
    int32_t best = INT32_MAX;
    size_t at = 0;
    for (size_t i = 0; i + 1 < sym.size(); ++i) {
      auto it = merge_rank_.find(sym[i] + " " + sym[i + 1]);
      if (it != merge_rank_.end() && it->second < best) { best = it->second; at = i; }
    }
    if (best == INT32_MAX) break;
    const std::string a = sym[at], b = sym[at + 1];
    std::vector<std::string> next;
    next.reserve(sym.size());
    for (size_t i = 0; i < sym.size();) {
      if (i + 1 < sym.size() && sym[i] == a && sym[i + 1] == b) { next.push_back(a + b); i += 2; }
      else next.push_back(sym[i++]);
    }
    sym.swap(next);
  }
  for (const auto& s : sym) {
    auto it = vocab_.find(s);
    if (it != vocab_.end()) out->push_back(it->second);
    else if (unk_ >= 0) out->push_back(unk_);
  }
}

void PhonemeTokenizer::encode_plain(std::string_view s, std::vector<int32_t>* out) const {
  Cps c = decode(s);
  size_t i = 0;
  while (i < c.cp.size()) {
    size_t len = match_at(c.cp, i);
    bpe_piece(s.substr(c.off[i], c.off[i + len] - c.off[i]), out);
    i += len;
  }
}

std::vector<int32_t> PhonemeTokenizer::encode(std::string_view s) const {
  std::vector<int32_t> out;
  size_t seg = 0, i = 0;
  while (i < s.size()) {
    const std::pair<std::string, int32_t>* hit = nullptr;
    if (s[i] == '<')
      for (const auto& sp : specials_)
        if (!sp.first.empty() && s.compare(i, sp.first.size(), sp.first) == 0) { hit = &sp; break; }
    if (hit) {
      if (i > seg) encode_plain(s.substr(seg, i - seg), &out);
      out.push_back(hit->second);
      i += hit->first.size();
      seg = i;
    } else {
      ++i;
    }
  }
  if (seg < s.size()) encode_plain(s.substr(seg), &out);
  return out;
}

// ---------------------------------------------------------------- rows / embeddings
std::vector<int32_t> build_rows(const PromptConfig& c, const std::vector<int32_t>& phone_ids, const int32_t* ref_codes,
                                int n_ref) {
  const int W = c.n_vq + 1;
  const int T = (int)phone_ids.size() + 3;
  std::vector<int32_t> rows((size_t)(T + std::max(0, n_ref)) * W, c.audio_pad);
  auto put = [&](int t, int32_t id) { rows[(size_t)t * W] = id; };
  put(0, c.style);
  put(1, c.text_prompt_start);
  for (size_t i = 0; i < phone_ids.size(); ++i) put(2 + (int)i, phone_ids[i]);
  put(T - 1, c.text_prompt_end);
  for (int r = 0; r < n_ref; ++r) {
    int32_t* row = &rows[(size_t)(T + r) * W];
    row[0] = c.ref_slot;
    for (int q = 0; q < c.n_vq; ++q) row[1 + q] = ref_codes[(size_t)r * c.n_vq + q];
  }
  return rows;
}

static inline float bf16f(uint16_t v) {
  uint32_t u = (uint32_t)v << 16;
  float f;
  memcpy(&f, &u, 4);
  return f;
}

void embed_rows(const PromptConfig& c, const std::vector<int32_t>& rows, const uint16_t* text_emb,
                const uint16_t* audio_emb, int audio_vocab, const float* anchor, float* out) {
  const int W = c.n_vq + 1, H = c.hidden;
  const size_t T = rows.size() / (size_t)W;
  for (size_t t = 0; t < T; ++t) {
    const int32_t* row = &rows[t * W];
    float* o = out + t * (size_t)H;
    const uint16_t* te = text_emb + (size_t)row[0] * H;
    for (int h = 0; h < H; ++h) o[h] = bf16f(te[h]);
    for (int q = 0; q < c.n_vq; ++q) {  // emb = emb + audio_emb[ch][safe] * valid  (numpy, fp32, same order)
      const bool valid = row[1 + q] != c.audio_pad;
      const int32_t safe = valid ? row[1 + q] : 0;
      const float v = valid ? 1.0f : 0.0f;
      const uint16_t* ae = audio_emb + ((size_t)q * audio_vocab + (size_t)safe) * H;
      for (int h = 0; h < H; ++h) o[h] = o[h] + bf16f(ae[h]) * v;
    }
    if (anchor)
      for (int h = 0; h < H; ++h) o[h] = o[h] + anchor[h];
  }
}

// ---------------------------------------------------------------- frame cap (core_utils)
static std::string strip_markup(std::string_view s) {  // _FRAME_MARKUP_RE = <\|emotion_\d+\|>|</?en>
  std::string out;
  size_t i = 0;
  while (i < s.size()) {
    if (s.compare(i, 10, "<|emotion_") == 0) {
      size_t j = i + 10;
      while (j < s.size() && s[j] >= '0' && s[j] <= '9') ++j;
      if (j > i + 10 && s.compare(j, 2, "|>") == 0) { i = j + 2; continue; }
    }
    if (s.compare(i, 4, "<en>") == 0) { i += 4; continue; }
    if (s.compare(i, 5, "</en>") == 0) { i += 5; continue; }
    out.push_back(s[i++]);
  }
  return out;
}

static bool py_isspace(uint32_t cp) { return uni_is_space(cp) || (cp >= 0x1C && cp <= 0x1F); }

int syllable_count(std::string_view phonemes) {
  static const std::u32string kVowels = U"aeiouyæɐɑɒɔəɘɛɜɤɯɵøœʉʊʌɪɨɚɝᵻᵿ";
  const std::string stripped = strip_markup(phonemes);
  Cps c = decode(stripped);
  int total = 0;
  size_t i = 0;
  while (i < c.cp.size()) {
    while (i < c.cp.size() && py_isspace(c.cp[i])) ++i;
    if (i >= c.cp.size()) break;
    int groups = 0;
    bool in_v = false, consonant_seen = true, alpha = false;
    for (; i < c.cp.size() && !py_isspace(c.cp[i]); ++i) {
      const uint32_t ch = c.cp[i];
      if (uni_is_letter(ch)) alpha = true;
      if (kVowels.find((char32_t)ch) != std::u32string::npos) {
        if (!in_v && consonant_seen) groups++;
        in_v = true;
        consonant_seen = false;
      } else if (ch == 0x2D0 /* ː */ || ch == 0x2C8 /* ˈ */ || ch == 0x2CC /* ˌ */ || uni_is_digit(ch)) {
        if ((ch == 0x2C8 || ch == 0x2CC) && groups > 0) { in_v = false; consonant_seen = true; }
        else in_v = false;
      } else {
        in_v = false;
        consonant_seen = true;
      }
    }
    if (alpha) total += std::max(1, groups);
  }
  return total;
}

int max_expected_frames(std::string_view phonemes) {
  const std::string stripped = strip_markup(phonemes);
  const int eff_len = (int)decode(stripped).cp.size();
  int cap = 24 + 2 * eff_len;  // _FRAME_CAP_SLACK + ceil(MAX_FRAMES_PER_PHONE * eff_len)
  const bool has_emotion = phonemes.find("<|emotion_") != std::string_view::npos;
  if (has_emotion) {
    bool any_alpha = false;
    for (uint32_t cp : decode(stripped).cp) any_alpha = any_alpha || uni_is_letter(cp);
    if (!any_alpha) return std::min(cap, 13);  // is_cue_only: SINGLE_WORD_MAX_FRAMES
    return cap;
  }
  const int syl = std::max(1, syllable_count(phonemes));
  if (syl <= 4 && eff_len <= 24 * syl) cap = std::min(cap, 13 + 5 * (syl - 1));
  return cap;
}

}  // namespace vc::vieneu

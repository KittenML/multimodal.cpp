// models/vieneu/arm/vn_frontend.cc: see vn_frontend.h. Python semantics reproduced on code points:
// len() = code points, str.isspace / strip / lower (Latin + Vietnamese letters), str.isdigit (vn_prompt tables).
#include "vn_frontend.h"

#include <algorithm>
#include <cmath>
#include <set>
#include <utility>

#include "sea_g2p.h"
#include "vn_prompt.h"

namespace vc::vieneu {
namespace {

using U = std::u32string;

U u32(std::string_view s) {
  U out;
  size_t i = 0;
  uint32_t cp;
  while (i < s.size()) out.push_back(utf8_next(s, &i, &cp) ? (char32_t)cp : U'�');
  return out;
}
std::string u8(const U& s) {
  std::string out;
  for (char32_t c : s) {
    uint32_t cp = (uint32_t)c;
    if (cp < 0x80) out.push_back((char)cp);
    else if (cp < 0x800) { out.push_back((char)(0xC0 | (cp >> 6))); out.push_back((char)(0x80 | (cp & 0x3F))); }
    else if (cp < 0x10000) {
      out.push_back((char)(0xE0 | (cp >> 12))); out.push_back((char)(0x80 | ((cp >> 6) & 0x3F)));
      out.push_back((char)(0x80 | (cp & 0x3F)));
    } else {
      out.push_back((char)(0xF0 | (cp >> 18))); out.push_back((char)(0x80 | ((cp >> 12) & 0x3F)));
      out.push_back((char)(0x80 | ((cp >> 6) & 0x3F))); out.push_back((char)(0x80 | (cp & 0x3F)));
    }
  }
  return out;
}

bool isspace_py(char32_t c) { return uni_is_space((uint32_t)c) || (c >= 0x1C && c <= 0x1F); }
bool in(const U& set, char32_t c) { return set.find(c) != U::npos; }

U strip(const U& s, const U* chars = nullptr) {
  size_t a = 0, b = s.size();
  auto st = [&](char32_t c) { return chars ? in(*chars, c) : isspace_py(c); };
  while (a < b && st(s[a])) ++a;
  while (b > a && st(s[b - 1])) --b;
  return s.substr(a, b - a);
}
U rstrip(const U& s) {
  size_t b = s.size();
  while (b > 0 && isspace_py(s[b - 1])) --b;
  return s.substr(0, b);
}

char32_t lower1(char32_t c) {  // str.lower() for ASCII, Latin-1 and the Vietnamese letters
  if (c >= U'A' && c <= U'Z') return c + 32;
  if ((c >= 0xC0 && c <= 0xDE) && c != 0xD7) return c + 32;
  if (c >= 0x100 && c <= 0x137 && (c % 2 == 0) && c != 0x130) return c + 1;
  if (c >= 0x139 && c <= 0x148 && (c % 2 == 1)) return c + 1;
  if (c >= 0x14A && c <= 0x177 && (c % 2 == 0)) return c + 1;
  if (c >= 0x179 && c <= 0x17E && (c % 2 == 1)) return c + 1;
  if (c == 0x178) return 0xFF;
  if (c == 0x1A0 || c == 0x1AF) return c + 1;  // Ơ Ư
  if (c >= 0x1E00 && c <= 0x1EFF && (c % 2 == 0) && !(c >= 0x1E96 && c <= 0x1E9F)) return c + 1;
  return c;
}
U lower(const U& s) {
  U o = s;
  for (auto& c : o) c = lower1(c);
  return o;
}
size_t pylen(const U& s) { return s.size(); }

// ---------------------------------------------------------------- core_utils: sentences
const U kOpeners = U"([{“‘«‹「『";
const U kClosers = U")]}”’»›」』";
const U kSentEnd = U".!?…";
const U kTrailingClose = U")]}”’»›」』\"'";

std::pair<std::vector<U>, bool> scan_sentences(const U& text, bool quote_aware) {
  std::vector<U> sentences;
  const size_t n = text.size();
  size_t start = 0, i = 0;
  int depth = 0;
  bool in_quote = false;
  while (i < n) {
    const char32_t ch = text[i];
    if (quote_aware && ch == U'"') {
      in_quote = !in_quote;
    } else if (quote_aware && in(kOpeners, ch)) {
      depth++;
    } else if (quote_aware && in(kClosers, ch)) {
      if (depth) depth--;
    } else if (in(kSentEnd, ch) && depth == 0 && !in_quote) {
      size_t j = i + 1;
      while (j < n && in(kSentEnd, text[j])) ++j;
      while (j < n && in(kTrailingClose, text[j])) ++j;
      if (j >= n || isspace_py(text[j])) {
        sentences.push_back(text.substr(start, j - start));
        start = i = j;
        continue;
      }
      i = j;
      continue;
    }
    ++i;
  }
  if (start < n) sentences.push_back(text.substr(start));
  std::vector<U> out;
  for (auto& s : sentences) {
    U t = strip(s);
    if (!t.empty()) out.push_back(t);
  }
  return {out, depth == 0 && !in_quote};
}

std::vector<U> split_into_sentences(const U& text) {
  if (text.empty()) return {};
  auto r = scan_sentences(text, true);
  if (!r.second) r = scan_sentences(text, false);
  return r.first;
}

// RE_MINOR_PUNCT = (?<=[\,\;\:\-\–\—])\s+ ; re.split
std::vector<U> split_minor_punct(const U& s) {
  static const U kPunct = U",;:-–—";
  std::vector<U> out;
  size_t seg = 0, i = 0;
  while (i < s.size()) {
    if (i > 0 && isspace_py(s[i]) && in(kPunct, s[i - 1])) {
      size_t j = i;
      while (j < s.size() && isspace_py(s[j])) ++j;
      out.push_back(s.substr(seg, i - seg));
      seg = i = j;
      continue;
    }
    ++i;
  }
  out.push_back(s.substr(seg));
  return out;
}

// RE_TOKEN_KEEP_EN = <en>.*?</en>|\S+  (IGNORECASE | DOTALL), findall
std::vector<U> tokenize_keep_en(const U& s) {
  auto starts_ci = [&](size_t p, const char32_t* lit) {
    for (size_t k = 0; lit[k]; ++k)
      if (p + k >= s.size() || lower1(s[p + k]) != lit[k]) return false;
    return true;
  };
  std::vector<U> out;
  size_t i = 0;
  while (i < s.size()) {
    if (starts_ci(i, U"<en>")) {
      size_t j = i + 4;
      bool found = false;
      for (; j + 5 <= s.size(); ++j)
        if (starts_ci(j, U"</en>")) { found = true; break; }
      if (found) {
        out.push_back(s.substr(i, j + 5 - i));
        i = j + 5;
        continue;
      }
    }
    if (!isspace_py(s[i])) {
      size_t j = i;
      while (j < s.size() && !isspace_py(s[j])) ++j;
      out.push_back(s.substr(i, j - i));
      i = j;
      continue;
    }
    ++i;
  }
  return out;
}

const U kConnStrip = U"\"'“”‘’()[]«»…";
U conn_key(const U& token) { return lower(strip(token, &kConnStrip)); }

const std::set<U>& conn_words() {
  static const std::set<U> s = {U"và", U"nhưng", U"hoặc", U"song", U"rồi", U"nên", U"vì", U"nếu", U"khi", U"để",
                                U"do", U"bởi"};
  return s;
}
const std::set<std::pair<U, U>>& conn_pairs() {
  static const std::set<std::pair<U, U>> s = {
      {U"sau", U"khi"}, {U"trước", U"khi"}, {U"trong", U"khi"}, {U"mỗi", U"khi"}, {U"đến", U"khi"},
      {U"tới", U"khi"}, {U"cho", U"nên"}, {U"cho", U"đến"}, {U"bởi", U"vì"}, {U"nếu", U"như"},
      {U"tuy", U"nhiên"}, {U"thế", U"nhưng"}, {U"vì", U"vậy"}, {U"vì", U"thế"}, {U"do", U"đó"}, {U"sau", U"đó"}};
  return s;
}
const std::set<U>& number_words() {
  static const std::set<U> s = {U"không", U"một", U"mốt", U"hai", U"ba", U"bốn", U"tư", U"năm", U"lăm",
                                U"sáu", U"bảy", U"tám", U"chín", U"mười", U"mươi", U"trăm", U"nghìn", U"ngàn",
                                U"triệu", U"tỷ", U"tỉ", U"linh", U"lẻ", U"phẩy", U"chấm"};
  return s;
}
bool isdigit_py(const U& s) {
  if (s.empty()) return false;
  for (char32_t c : s)
    if (!uni_is_digit((uint32_t)c)) return false;
  return true;
}
bool is_number_word(const U& token) {
  U k = conn_key(token);
  return number_words().count(k) || isdigit_py(k);
}

size_t span_len(const std::vector<U>& w, size_t start, size_t end) {
  if (end <= start) return 0;
  size_t n = 0;
  for (size_t k = start; k < end; ++k) n += pylen(w[k]);
  return n + (end - start - 1);
}
int tail_slack(int max_chars) { return std::min(15, max_chars / 8); }
bool fits(size_t cur_len, size_t add_len, int max_chars) {
  const size_t total = cur_len ? cur_len + 1 + add_len : add_len;
  const size_t slack = (size_t)tail_slack(max_chars);
  return total <= (size_t)max_chars || (add_len <= slack && total <= (size_t)max_chars + slack);
}

size_t balanced_cut(const std::vector<U>& words, size_t start, double target, int max_chars, size_t min_left) {
  bool has_nat = false, has_plain = false;
  double nat_d = 0, plain_d = 0;
  size_t nat_j = 0, plain_j = 0, end_cap = start + 1;
  for (size_t j = start + 1; j < words.size(); ++j) {
    const size_t left = span_len(words, start, j);
    if (left > (size_t)max_chars) break;
    end_cap = j;
    const U key = conn_key(words[j]), prev = conn_key(words[j - 1]);
    const U nxt = j + 1 < words.size() ? conn_key(words[j + 1]) : U();
    const double d = std::fabs((double)left - target);
    const bool inside_pair = conn_pairs().count({prev, key}) > 0;
    const bool natural = (conn_words().count(key) || conn_pairs().count({key, nxt})) && !conn_words().count(prev);
    if (natural && !inside_pair && left >= min_left && (!has_nat || d < nat_d)) { has_nat = true; nat_d = d; nat_j = j; }
    const bool plain_ok = !inside_pair && !(is_number_word(words[j - 1]) && is_number_word(words[j]));
    if (plain_ok && (!has_plain || d < plain_d)) { has_plain = true; plain_d = d; plain_j = j; }
  }
  if (has_nat) return nat_j;
  if (has_plain) return plain_j;
  size_t end = end_cap;
  while (end > start + 1 && end < words.size() && conn_pairs().count({conn_key(words[end - 1]), conn_key(words[end])})) --end;
  return end;
}

U join(const std::vector<U>& w, size_t a, size_t b) {
  U o;
  for (size_t k = a; k < b; ++k) {
    if (k > a) o.push_back(U' ');
    o += w[k];
  }
  return o;
}

std::vector<U> split_long_part(const U& part, int max_chars) {
  const std::vector<U> words = tokenize_keep_en(part);
  const size_t min_left = (size_t)(max_chars / 3);
  std::vector<U> pieces;
  size_t start = 0;
  while (start < words.size()) {
    const size_t rest = span_len(words, start, words.size());
    if (rest <= (size_t)max_chars) { pieces.push_back(join(words, start, words.size())); break; }
    size_t full = start + 1;
    while (full < words.size() && span_len(words, start, full + 1) <= (size_t)max_chars) ++full;
    if (fits(span_len(words, start, full), span_len(words, full, words.size()), max_chars)) {
      pieces.push_back(join(words, start, words.size()));
      break;
    }
    const size_t n_pieces = (rest + (size_t)max_chars - 1) / (size_t)max_chars;
    const size_t end = balanced_cut(words, start, (double)rest / (double)n_pieces, max_chars, min_left);
    pieces.push_back(join(words, start, end));
    start = end;
  }
  return pieces;
}

std::vector<U> pack_sentences_into_chunks(const std::vector<U>& sentences, int max_chars) {
  std::vector<U> final_chunks;
  U buffer;
  for (const U& s0 : sentences) {
    const U sentence = strip(s0);
    if (sentence.empty()) continue;
    if (pylen(sentence) > (size_t)max_chars) {
      if (!buffer.empty()) { final_chunks.push_back(buffer); buffer.clear(); }
      for (const U& p0 : split_minor_punct(sentence)) {
        const U part = strip(p0);
        if (part.empty()) continue;
        if (fits(pylen(buffer), pylen(part), max_chars)) {
          buffer = buffer.empty() ? part : buffer + U' ' + part;
        } else {
          if (!buffer.empty()) final_chunks.push_back(buffer);
          buffer = part;
          if (pylen(buffer) > (size_t)max_chars) {
            std::vector<U> pieces = split_long_part(buffer, max_chars);
            for (size_t k = 0; k + 1 < pieces.size(); ++k) final_chunks.push_back(pieces[k]);
            buffer = pieces.empty() ? U() : pieces.back();
          }
        }
      }
    } else {
      if (!buffer.empty() && !fits(pylen(buffer), pylen(sentence), max_chars)) {
        final_chunks.push_back(buffer);
        buffer = sentence;
      } else {
        buffer = buffer.empty() ? sentence : buffer + U' ' + sentence;
      }
    }
  }
  if (!buffer.empty()) final_chunks.push_back(buffer);
  std::vector<U> out;
  for (auto& c : final_chunks) {
    U t = strip(c);
    if (!t.empty()) out.push_back(t);
  }
  return out;
}

std::string classify_gap(const U& chunk) {
  U c = rstrip(chunk);
  return !c.empty() && in(U".!?", c.back()) ? "sentence" : "minor";
}

// _EMOTION_SPLIT_RE = (\[[^\]]+\]|<\|emotion_\d+\|>) ; re.split keeps the separators at odd indices
std::vector<U> emotion_split(const U& s) {
  std::vector<U> parts;
  size_t seg = 0, i = 0;
  while (i < s.size()) {
    size_t m = 0;
    if (s[i] == U'[') {
      size_t j = i + 1;
      while (j < s.size() && s[j] != U']') ++j;
      if (j < s.size() && j > i + 1) m = j + 1 - i;
    } else if (s.compare(i, 10, U"<|emotion_") == 0) {
      size_t j = i + 10;
      while (j < s.size() && s[j] >= U'0' && s[j] <= U'9') ++j;
      if (j > i + 10 && j + 1 < s.size() && s[j] == U'|' && s[j + 1] == U'>') m = j + 2 - i;
    }
    if (m) {
      parts.push_back(s.substr(seg, i - seg));
      parts.push_back(s.substr(i, m));
      i += m;
      seg = i;
    } else {
      ++i;
    }
  }
  parts.push_back(s.substr(seg));
  return parts;
}

bool emotion_tag_token(const U& tag, U* out) {
  const U t = strip(tag);
  if (t.size() >= 2 && t[0] == U'<' && t[1] == U'|') { *out = t; return true; }
  if (t.size() < 2) return false;
  const U inner = lower(strip(t.substr(1, t.size() - 2)));
  static const std::pair<const char32_t*, int> kMap[] = {
      {U"chuckle", 1}, {U"cười", 1}, {U"cuoi", 1}, {U"sigh", 2}, {U"thở dài", 2}, {U"tho dai", 2},
      {U"clear throat", 3}, {U"hắng giọng", 3}, {U"hang giong", 3}};
  for (auto& kv : kMap)
    if (inner == kv.first) { *out = U"<|emotion_" + u32(std::to_string(kv.second)) + U"|>"; return true; }
  return false;
}

bool contains(const U& s, const U& sub) { return s.find(sub) != U::npos; }

size_t effective_len(const U& chunk) {  // len(_EMOTION_TOKEN_RE.sub("", chunk).strip())
  U o;
  size_t i = 0;
  while (i < chunk.size()) {
    if (chunk.compare(i, 10, U"<|emotion_") == 0) {
      size_t j = i + 10;
      while (j < chunk.size() && chunk[j] >= U'0' && chunk[j] <= U'9') ++j;
      if (j > i + 10 && j + 1 < chunk.size() && chunk[j] == U'|' && chunk[j + 1] == U'>') { i = j + 2; continue; }
    }
    o.push_back(chunk[i++]);
  }
  return pylen(strip(o));
}

void merge_short_chunks(std::vector<U>& chunks, std::vector<std::string>& gaps, size_t min_chars) {
  while (chunks.size() > 1) {
    bool any = false;
    size_t i = 0, best = SIZE_MAX;
    for (size_t k = 0; k < chunks.size(); ++k) {
      const size_t e = effective_len(chunks[k]);
      if (e < min_chars && e < best) { best = e; i = k; any = true; }
    }
    if (!any) break;
    // sides: (priority tuple, side); R listed first so ties go to R (max() keeps the first maximum)
    struct Side { bool not_para; long neg_len; char side; };
    std::vector<Side> sides;
    if (i + 1 < chunks.size()) sides.push_back({gaps[i] != "para", -(long)pylen(chunks[i + 1]), 'R'});
    if (i > 0) sides.push_back({gaps[i - 1] != "para", -(long)pylen(chunks[i - 1]), 'L'});
    Side bestside = sides[0];
    for (size_t k = 1; k < sides.size(); ++k) {
      const Side& s = sides[k];
      if (s.not_para > bestside.not_para || (s.not_para == bestside.not_para && s.neg_len > bestside.neg_len)) bestside = s;
    }
    if (bestside.side == 'R') {
      chunks[i] = chunks[i] + U' ' + chunks[i + 1];
      chunks.erase(chunks.begin() + (long)i + 1);
      gaps.erase(gaps.begin() + (long)i);
    } else {
      chunks[i - 1] = chunks[i - 1] + U' ' + chunks[i];
      chunks.erase(chunks.begin() + (long)i);
      gaps.erase(gaps.begin() + (long)i - 1);
    }
  }
}

std::string take(char* p) {
  std::string s = p ? p : "";
  sea_g2p_string_free(p);
  return s;
}

}  // namespace

TextFrontend::~TextFrontend() { sea_g2p_close(h_); }

std::unique_ptr<TextFrontend> TextFrontend::open(const std::string& dict_path, std::string* err) {
  if (sea_g2p_abi_version() != SEA_G2P_ABI_VERSION) { *err = "sea-g2p ABI mismatch"; return nullptr; }
  std::unique_ptr<TextFrontend> f(new TextFrontend());
  f->h_ = sea_g2p_open(dict_path.c_str());
  if (!f->h_) {
    const char* e = sea_g2p_last_error();
    *err = std::string("sea-g2p: ") + (e ? e : "open failed");
    return nullptr;
  }
  return f;
}

std::string TextFrontend::normalize(std::string_view text, bool pn) const {
  return take(sea_g2p_normalize(h_, std::string(text).c_str(), pn ? 1 : 0));
}
std::string TextFrontend::phonemize(std::string_view text, bool pn) const {
  return take(sea_g2p_phonemize(h_, std::string(text).c_str(), pn ? 1 : 0));
}
std::string TextFrontend::punc_norm(std::string_view text) { return take(sea_g2p_punc_norm(std::string(text).c_str())); }

double TextFrontend::gap_seconds(const std::string& gap) {
  if (gap == "para") return 0.70;
  if (gap == "minor") return 0.30;
  return 0.50;  // "sentence" and unknown (V3_GAP_SILENCE.get(g, sentence))
}

TextFrontend::Chunks TextFrontend::chunk_text(std::string_view text_u8, int max_chars, int min_chunk_chars) const {
  Chunks r;
  const U text = u32(text_u8);
  if (text.empty()) return r;
  const bool keep_cues = contains(text, U"[") || contains(text, U"<|emotion_");
  std::vector<U> chunks;
  // paragraphs: re.split(r"[\r\n]+") with p.strip() non-empty
  std::vector<U> paras;
  {
    size_t seg = 0, i = 0;
    while (i <= text.size()) {
      if (i == text.size() || text[i] == U'\r' || text[i] == U'\n') {
        U p = text.substr(seg, i - seg);
        if (!strip(p).empty()) paras.push_back(p);
        while (i < text.size() && (text[i] == U'\r' || text[i] == U'\n')) ++i;
        seg = i;
        if (i == text.size()) break;
        continue;
      }
      ++i;
    }
  }
  for (const U& para : paras) {
    std::vector<U> sentences = split_into_sentences(para);
    if (sentences.empty()) continue;
    std::vector<U> normed;
    for (const U& s : sentences) {
      if (!keep_cues || (!contains(s, U"[") && !contains(s, U"<|emotion_"))) {
        normed.push_back(u32(normalize(u8(s), false)));
        continue;
      }
      std::vector<U> parts;
      const std::vector<U> sp = emotion_split(s);
      for (size_t k = 0; k < sp.size(); ++k) {
        if (k % 2 == 1) {
          U tok;
          parts.push_back(emotion_tag_token(sp[k], &tok) ? tok : sp[k]);
        } else if (!strip(sp[k]).empty()) {
          parts.push_back(u32(normalize(u8(sp[k]), false)));
        }
      }
      U joined;
      bool first = true;
      for (auto& p : parts) {
        if (p.empty()) continue;
        if (!first) joined.push_back(U' ');
        joined += p;
        first = false;
      }
      normed.push_back(joined);
    }
    const std::vector<U> para_chunks = pack_sentences_into_chunks(normed, max_chars);
    if (para_chunks.empty()) continue;
    if (!chunks.empty()) r.gaps.push_back("para");
    for (size_t j = 0; j < para_chunks.size(); ++j) {
      if (j > 0) r.gaps.push_back("sentence");
      chunks.push_back(para_chunks[j]);
    }
  }
  for (auto& c : chunks) c = u32(punc_norm(u8(c)));
  for (size_t i = 0; i < r.gaps.size(); ++i)
    if (r.gaps[i] != "para") r.gaps[i] = classify_gap(chunks[i]);
  merge_short_chunks(chunks, r.gaps, (size_t)min_chunk_chars);
  for (auto& c : chunks) r.chunks.push_back(u8(c));
  return r;
}

std::string TextFrontend::phonemize_chunk(std::string_view chunk_u8) const {
  const U text = u32(chunk_u8);
  if (!contains(text, U"[") && !contains(text, U"<|emotion_")) return phonemize(chunk_u8, true);
  static const U kAttach = U".,!?;:…)]}\"'’”";
  U out;
  const std::vector<U> parts = emotion_split(text);
  for (size_t i = 0; i < parts.size(); ++i) {
    U tok;
    if (i % 2 == 1 && emotion_tag_token(parts[i], &tok)) {
      out = out.empty() ? tok : out + U' ' + tok;
      continue;
    }
    const U& part = parts[i];
    const U ph = (!part.empty() && !strip(part).empty()) ? u32(phonemize(u8(part), false)) : U();
    if (ph.empty()) continue;
    if (out.empty()) out = ph;
    else if (in(kAttach, ph[0])) out += ph;
    else out += U' ' + ph;
  }
  return punc_norm(u8(out));
}

}  // namespace vc::vieneu

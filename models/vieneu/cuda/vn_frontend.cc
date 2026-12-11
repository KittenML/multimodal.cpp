// models/vieneu/cuda/vn_frontend.cc: see vn_frontend.h. Comments name the vendor function each piece ports.
#include "vn_frontend.h"

#include <dlfcn.h>

#include <algorithm>
#include <cmath>
#include <cstring>
#include <mutex>
#include <stdexcept>

namespace vn {
namespace {

// ------------------------------------------------------------------ UTF-8 / code points (Python str semantics)
std::u32string U(const std::string& s) {
  std::u32string o;
  o.reserve(s.size());
  for (size_t i = 0; i < s.size();) {
    const unsigned char c = (unsigned char)s[i];
    char32_t cp;
    int n;
    if (c < 0x80) { cp = c; n = 1; }
    else if ((c >> 5) == 6) { cp = c & 0x1F; n = 2; }
    else if ((c >> 4) == 14) { cp = c & 0x0F; n = 3; }
    else if ((c >> 3) == 30) { cp = c & 0x07; n = 4; }
    else { cp = 0xFFFD; n = 1; }
    if (i + n > s.size()) { o.push_back(0xFFFD); break; }
    for (int k = 1; k < n; ++k) cp = (cp << 6) | ((unsigned char)s[i + k] & 0x3F);
    o.push_back(cp);
    i += n;
  }
  return o;
}
std::string S(const std::u32string& u) {
  std::string o;
  o.reserve(u.size() * 2);
  for (char32_t cp : u) {
    if (cp < 0x80) o += (char)cp;
    else if (cp < 0x800) { o += (char)(0xC0 | (cp >> 6)); o += (char)(0x80 | (cp & 0x3F)); }
    else if (cp < 0x10000) {
      o += (char)(0xE0 | (cp >> 12)); o += (char)(0x80 | ((cp >> 6) & 0x3F)); o += (char)(0x80 | (cp & 0x3F));
    } else {
      o += (char)(0xF0 | (cp >> 18)); o += (char)(0x80 | ((cp >> 12) & 0x3F));
      o += (char)(0x80 | ((cp >> 6) & 0x3F)); o += (char)(0x80 | (cp & 0x3F));
    }
  }
  return o;
}
bool is_space(char32_t c) {  // str.isspace
  return (c >= 0x09 && c <= 0x0D) || (c >= 0x1C && c <= 0x20) || c == 0x85 || c == 0xA0 || c == 0x1680 ||
         (c >= 0x2000 && c <= 0x200A) || c == 0x2028 || c == 0x2029 || c == 0x202F || c == 0x205F || c == 0x3000;
}
bool is_alpha(char32_t c) {  // str.isalpha (Unicode letters L*, incl. modifier letters such as U+02C8, U+02D0)
  if ((c >= 'A' && c <= 'Z') || (c >= 'a' && c <= 'z')) return true;
  if (c < 0xAA) return false;
  if (c == 0xAA || c == 0xB5 || c == 0xBA) return true;
  if ((c >= 0xC0 && c <= 0xD6) || (c >= 0xD8 && c <= 0xF6) || (c >= 0xF8 && c <= 0x2C1)) return true;
  if ((c >= 0x2C6 && c <= 0x2D1) || (c >= 0x2E0 && c <= 0x2E4) || c == 0x2EC || c == 0x2EE) return true;
  if ((c >= 0x370 && c <= 0x373) || c == 0x376 || c == 0x377 || (c >= 0x37A && c <= 0x37D) || c == 0x37F ||
      c == 0x386 || (c >= 0x388 && c <= 0x3F5) || (c >= 0x3F7 && c <= 0x481) || (c >= 0x48A && c <= 0x52F))
    return true;
  if ((c >= 0x0E01 && c <= 0x0E30) || c == 0x0E32 || c == 0x0E33 || (c >= 0x0E40 && c <= 0x0E46)) return true;
  if ((c >= 0x1D00 && c <= 0x1DBF) || (c >= 0x1E00 && c <= 0x1FBC)) return true;
  if (c == 0x2071 || c == 0x207F || (c >= 0x2090 && c <= 0x209C)) return true;
  if ((c >= 0x2C60 && c <= 0x2C7F) || (c >= 0xA722 && c <= 0xA7FF)) return true;
  if ((c >= 0x3041 && c <= 0x3096) || (c >= 0x30A1 && c <= 0x30FA) || (c >= 0x4E00 && c <= 0x9FFF) ||
      (c >= 0xAC00 && c <= 0xD7A3))
    return true;
  return false;
}
bool is_digit(char32_t c) {  // str.isdigit
  return (c >= '0' && c <= '9') || c == 0xB2 || c == 0xB3 || c == 0xB9 || c == 0x2070 || (c >= 0x2074 && c <= 0x2079) ||
         (c >= 0x2080 && c <= 0x2089) || (c >= 0x660 && c <= 0x669) || (c >= 0x6F0 && c <= 0x6F9) ||
         (c >= 0x966 && c <= 0x96F) || (c >= 0xE50 && c <= 0xE59) || (c >= 0xFF10 && c <= 0xFF19);
}
char32_t lower(char32_t c) {  // str.lower for Latin / Vietnamese / Greek / Cyrillic
  if (c >= 'A' && c <= 'Z') return c + 32;
  if (c < 0xC0) return c;
  if (c <= 0xDE && c != 0xD7) return c + 32;
  if (c >= 0x100 && c <= 0x137) return c | 1;
  if (c >= 0x139 && c <= 0x148) return (c & 1) ? c + 1 : c;
  if (c >= 0x14A && c <= 0x177) return c | 1;
  if (c == 0x178) return 0xFF;
  if (c >= 0x179 && c <= 0x17E) return (c & 1) ? c + 1 : c;
  if (c == 0x1A0 || c == 0x1AF) return c + 1;
  if ((c >= 0x1E00 && c <= 0x1E95) || (c >= 0x1EA0 && c <= 0x1EFF)) return c | 1;
  if (c >= 0x391 && c <= 0x3A9 && c != 0x3A2) return c + 32;
  if (c >= 0x410 && c <= 0x42F) return c + 32;
  if (c >= 0x400 && c <= 0x40F) return c + 80;
  return c;
}
std::u32string strip(const std::u32string& s) {
  size_t a = 0, b = s.size();
  while (a < b && is_space(s[a])) ++a;
  while (b > a && is_space(s[b - 1])) --b;
  return s.substr(a, b - a);
}
std::u32string rstrip(const std::u32string& s) {
  size_t b = s.size();
  while (b > 0 && is_space(s[b - 1])) --b;
  return s.substr(0, b);
}
std::u32string strip_chars(const std::u32string& s, const std::u32string& chars) {
  size_t a = 0, b = s.size();
  while (a < b && chars.find(s[a]) != std::u32string::npos) ++a;
  while (b > a && chars.find(s[b - 1]) != std::u32string::npos) --b;
  return s.substr(a, b - a);
}
std::u32string lower(const std::u32string& s) {
  std::u32string o = s;
  for (auto& c : o) c = lower(c);
  return o;
}
std::vector<std::u32string> split_ws(const std::u32string& s) {  // str.split()
  std::vector<std::u32string> o;
  size_t i = 0;
  while (i < s.size()) {
    while (i < s.size() && is_space(s[i])) ++i;
    size_t j = i;
    while (j < s.size() && !is_space(s[j])) ++j;
    if (j > i) o.push_back(s.substr(i, j - i));
    i = j;
  }
  return o;
}
bool contains(const std::u32string& s, const char* ascii) { return S(s).find(ascii) != std::string::npos; }
std::u32string join(const std::vector<std::u32string>& v, const std::u32string& sep) {
  std::u32string o;
  for (size_t i = 0; i < v.size(); ++i) {
    if (i) o += sep;
    o += v[i];
  }
  return o;
}

// _EMOTION_SPLIT_RE = (\[[^\]]+\]|<\|emotion_\d+\|>) with re.split semantics: [text, tag, text, tag, ..., text]
std::vector<std::u32string> emotion_split(const std::u32string& s) {
  std::vector<std::u32string> out;
  size_t start = 0, i = 0;
  static const std::u32string pre = U"<|emotion_";
  while (i < s.size()) {
    size_t end = std::u32string::npos;
    if (s[i] == U'[') {
      size_t j = i + 1;
      while (j < s.size() && s[j] != U']') ++j;
      if (j < s.size() && j > i + 1) end = j + 1;
    } else if (s.compare(i, pre.size(), pre) == 0) {
      size_t j = i + pre.size();
      size_t d = j;
      while (j < s.size() && s[j] >= U'0' && s[j] <= U'9') ++j;
      if (j > d && j + 1 < s.size() && s[j] == U'|' && s[j + 1] == U'>') end = j + 2;
    }
    if (end != std::u32string::npos) {
      out.push_back(s.substr(start, i - start));
      out.push_back(s.substr(i, end - i));
      start = i = end;
    } else {
      ++i;
    }
  }
  out.push_back(s.substr(start));
  return out;
}
// _EMOTION_TOKEN_RE.sub("", s) and _FRAME_MARKUP_RE.sub("", s) (the latter also removes <en> and </en>)
std::u32string strip_markup(const std::u32string& s, bool en_tags) {
  std::u32string o;
  static const std::u32string pre = U"<|emotion_", en0 = U"<en>", en1 = U"</en>";
  for (size_t i = 0; i < s.size();) {
    if (s.compare(i, pre.size(), pre) == 0) {
      size_t j = i + pre.size(), d = j;
      while (j < s.size() && s[j] >= U'0' && s[j] <= U'9') ++j;
      if (j > d && j + 1 < s.size() && s[j] == U'|' && s[j + 1] == U'>') {
        i = j + 2;
        continue;
      }
    }
    if (en_tags && s.compare(i, en0.size(), en0) == 0) { i += en0.size(); continue; }
    if (en_tags && s.compare(i, en1.size(), en1) == 0) { i += en1.size(); continue; }
    o.push_back(s[i++]);
  }
  return o;
}

std::string emotion_tag_token(const std::u32string& tag) {  // _emotion_tag_token
  const std::u32string t = strip(tag);
  if (t.size() >= 2 && t[0] == U'<' && t[1] == U'|') return S(t);
  const std::string inner = S(lower(strip(t.substr(1, t.size() >= 2 ? t.size() - 2 : 0))));
  static const std::map<std::string, int> k = {{"chuckle", 1}, {"cười", 1},      {"cuoi", 1},
                                               {"sigh", 2},    {"thở dài", 2},    {"tho dai", 2},
                                               {"clear throat", 3}, {"hắng giọng", 3}, {"hang giong", 3}};
  auto it = k.find(inner);
  return it == k.end() ? std::string() : "<|emotion_" + std::to_string(it->second) + "|>";
}

// ------------------------------------------------------------------ core_utils.py: sentences and chunk packing
const std::u32string kOpeners = U"([{“‘«‹「『";
const std::u32string kClosers = U")]}”’»›」』";
const std::u32string kSentEnd = U".!?…";
const std::u32string kTrailingClose = U")]}”’»›」』\"'’”";

std::vector<std::u32string> scan_sentences(const std::u32string& text, bool quote_aware, bool* balanced) {
  std::vector<std::u32string> sentences;
  const size_t n = text.size();
  size_t start = 0, i = 0;
  int depth = 0;
  bool in_quote = false;
  while (i < n) {
    const char32_t ch = text[i];
    if (quote_aware && ch == U'"') {
      in_quote = !in_quote;
    } else if (quote_aware && kOpeners.find(ch) != std::u32string::npos) {
      ++depth;
    } else if (quote_aware && kClosers.find(ch) != std::u32string::npos) {
      if (depth) --depth;
    } else if (kSentEnd.find(ch) != std::u32string::npos && depth == 0 && !in_quote) {
      size_t j = i + 1;
      while (j < n && kSentEnd.find(text[j]) != std::u32string::npos) ++j;
      while (j < n && kTrailingClose.find(text[j]) != std::u32string::npos) ++j;
      if (j >= n || is_space(text[j])) {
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
  std::vector<std::u32string> out;
  for (auto& s : sentences) {
    auto t = strip(s);
    if (!t.empty()) out.push_back(t);
  }
  *balanced = depth == 0 && !in_quote;
  return out;
}
std::vector<std::u32string> split_into_sentences(const std::u32string& text) {
  if (text.empty()) return {};
  bool bal = true;
  auto s = scan_sentences(text, true, &bal);
  if (!bal) s = scan_sentences(text, false, &bal);
  return s;
}

const std::u32string kConnStrip = U"\"'“”‘’()[]«»…";
std::u32string conn_key(const std::u32string& t) { return lower(strip_chars(t, kConnStrip)); }
bool conn_word(const std::u32string& k) {
  static const std::vector<std::u32string> w = {U"và", U"nhưng", U"hoặc", U"song", U"rồi", U"nên",
                                                U"vì", U"nếu", U"khi", U"để", U"do", U"bởi"};
  return std::find(w.begin(), w.end(), k) != w.end();
}
bool conn_pair(const std::u32string& a, const std::u32string& b) {
  static const std::vector<std::pair<std::u32string, std::u32string>> p = {
      {U"sau", U"khi"}, {U"trước", U"khi"}, {U"trong", U"khi"}, {U"mỗi", U"khi"}, {U"đến", U"khi"},
      {U"tới", U"khi"}, {U"cho", U"nên"},   {U"cho", U"đến"},   {U"bởi", U"vì"},  {U"nếu", U"như"},
      {U"tuy", U"nhiên"}, {U"thế", U"nhưng"}, {U"vì", U"vậy"},  {U"vì", U"thế"},  {U"do", U"đó"},
      {U"sau", U"đó"}};
  for (auto& x : p)
    if (x.first == a && x.second == b) return true;
  return false;
}
bool number_word(const std::u32string& t) {
  static const std::vector<std::u32string> w = {
      U"không", U"một", U"mốt", U"hai", U"ba",    U"bốn",  U"tư",    U"năm",  U"lăm",   U"sáu", U"bảy",
      U"tám",   U"chín", U"mười", U"mươi", U"trăm", U"nghìn", U"ngàn", U"triệu", U"tỷ", U"tỉ", U"linh",
      U"lẻ",    U"phẩy", U"chấm"};
  const auto k = conn_key(t);
  if (std::find(w.begin(), w.end(), k) != w.end()) return true;
  if (k.empty()) return false;
  for (char32_t c : k)
    if (!is_digit(c)) return false;
  return true;
}
int tail_slack(int max_chars) { return std::min(15, max_chars / 8); }
bool fits(int cur, int add, int max_chars) {
  const int total = cur ? cur + 1 + add : add;
  const int slack = tail_slack(max_chars);
  return total <= max_chars || (add <= slack && total <= max_chars + slack);
}
// RE_TOKEN_KEEP_EN = <en>.*?</en>|\S+ (IGNORECASE, DOTALL)
std::vector<std::u32string> tokenize_keep_en(const std::u32string& s) {
  std::vector<std::u32string> out;
  const std::u32string ls = lower(s);
  size_t i = 0;
  while (i < s.size()) {
    if (ls.compare(i, 4, U"<en>") == 0) {
      const size_t e = ls.find(U"</en>", i + 4);
      if (e != std::u32string::npos) {
        out.push_back(s.substr(i, e + 5 - i));
        i = e + 5;
        continue;
      }
    }
    if (is_space(s[i])) {
      ++i;
      continue;
    }
    size_t j = i;
    while (j < s.size() && !is_space(s[j])) ++j;
    out.push_back(s.substr(i, j - i));
    i = j;
  }
  return out;
}
int span_len(const std::vector<std::u32string>& w, size_t a, size_t b) {
  if (b <= a) return 0;
  int n = (int)(b - a - 1);
  for (size_t k = a; k < b; ++k) n += (int)w[k].size();
  return n;
}
size_t balanced_cut(const std::vector<std::u32string>& words, size_t start, double target, int max_chars,
                    int min_left) {
  bool has_nat = false, has_plain = false;
  double dn = 0, dp = 0;
  size_t jn = 0, jp = 0, end_cap = start + 1;
  for (size_t j = start + 1; j < words.size(); ++j) {
    const int left = span_len(words, start, j);
    if (left > max_chars) break;
    end_cap = j;
    const auto key = conn_key(words[j]), prev = conn_key(words[j - 1]);
    const auto nxt = j + 1 < words.size() ? conn_key(words[j + 1]) : std::u32string();
    const double d = std::fabs(left - target);
    const bool inside_pair = conn_pair(prev, key);
    const bool natural = (conn_word(key) || conn_pair(key, nxt)) && !conn_word(prev);
    if (natural && !inside_pair && left >= min_left && (!has_nat || d < dn)) {
      has_nat = true;
      dn = d;
      jn = j;
    }
    const bool plain_ok = !inside_pair && !(number_word(words[j - 1]) && number_word(words[j]));
    if (plain_ok && (!has_plain || d < dp)) {
      has_plain = true;
      dp = d;
      jp = j;
    }
  }
  if (has_nat) return jn;
  if (has_plain) return jp;
  size_t end = end_cap;
  while (end > start + 1 && end < words.size() && conn_pair(conn_key(words[end - 1]), conn_key(words[end]))) --end;
  return end;
}
std::vector<std::u32string> split_long_part(const std::u32string& part, int max_chars) {
  const auto words = tokenize_keep_en(part);
  const int min_left = max_chars / 3;
  std::vector<std::u32string> pieces;
  size_t start = 0;
  auto joinw = [&](size_t a, size_t b) {
    std::vector<std::u32string> v(words.begin() + a, words.begin() + b);
    return join(v, U" ");
  };
  while (start < words.size()) {
    const int rest = span_len(words, start, words.size());
    if (rest <= max_chars) {
      pieces.push_back(joinw(start, words.size()));
      break;
    }
    size_t full = start + 1;
    while (full < words.size() && span_len(words, start, full + 1) <= max_chars) ++full;
    if (fits(span_len(words, start, full), span_len(words, full, words.size()), max_chars)) {
      pieces.push_back(joinw(start, words.size()));
      break;
    }
    const int n_pieces = (rest + max_chars - 1) / max_chars;
    const size_t end = balanced_cut(words, start, (double)rest / n_pieces, max_chars, min_left);
    pieces.push_back(joinw(start, end));
    start = end;
  }
  return pieces;
}
// RE_MINOR_PUNCT.split: split at whitespace runs that follow one of , ; : - – —
std::vector<std::u32string> minor_split(const std::u32string& s) {
  static const std::u32string marks = U",;:-–—";
  std::vector<std::u32string> out;
  size_t start = 0, i = 0;
  while (i < s.size()) {
    if (is_space(s[i]) && i > 0 && marks.find(s[i - 1]) != std::u32string::npos) {
      size_t j = i;
      while (j < s.size() && is_space(s[j])) ++j;
      out.push_back(s.substr(start, i - start));
      start = i = j;
      continue;
    }
    ++i;
  }
  out.push_back(s.substr(start));
  return out;
}
std::vector<std::u32string> pack_sentences_into_chunks(const std::vector<std::u32string>& sentences, int max_chars) {
  std::vector<std::u32string> fin;
  std::u32string buffer;
  for (const auto& s0 : sentences) {
    const auto sentence = strip(s0);
    if (sentence.empty()) continue;
    if ((int)sentence.size() > max_chars) {
      if (!buffer.empty()) {
        fin.push_back(buffer);
        buffer.clear();
      }
      for (const auto& p0 : minor_split(sentence)) {
        const auto part = strip(p0);
        if (part.empty()) continue;
        if (fits((int)buffer.size(), (int)part.size(), max_chars)) {
          buffer = buffer.empty() ? part : buffer + U" " + part;
        } else {
          if (!buffer.empty()) fin.push_back(buffer);
          buffer = part;
          if ((int)buffer.size() > max_chars) {
            const auto pieces = split_long_part(buffer, max_chars);
            for (size_t k = 0; k + 1 < pieces.size(); ++k) fin.push_back(pieces[k]);
            buffer = pieces.empty() ? std::u32string() : pieces.back();
          }
        }
      }
    } else {
      if (!buffer.empty() && !fits((int)buffer.size(), (int)sentence.size(), max_chars)) {
        fin.push_back(buffer);
        buffer = sentence;
      } else {
        buffer = buffer.empty() ? sentence : buffer + U" " + sentence;
      }
    }
  }
  if (!buffer.empty()) fin.push_back(buffer);
  std::vector<std::u32string> out;
  for (auto& c : fin) {
    auto t = strip(c);
    if (!t.empty()) out.push_back(t);
  }
  return out;
}
std::string classify_gap(const std::u32string& chunk) {
  const auto c = rstrip(chunk);
  return (!c.empty() && (c.back() == U'.' || c.back() == U'!' || c.back() == U'?')) ? "sentence" : "minor";
}
int effective_len(const std::u32string& c) { return (int)strip(strip_markup(c, false)).size(); }

void merge_short_chunks(std::vector<std::u32string>& chunks, std::vector<std::string>& gaps, int min_chars) {
  while (chunks.size() > 1) {
    int best = -1;
    for (size_t k = 0; k < chunks.size(); ++k)
      if (effective_len(chunks[k]) < min_chars && (best < 0 || effective_len(chunks[k]) < effective_len(chunks[best])))
        best = (int)k;
    if (best < 0) break;
    const size_t i = (size_t)best;
    // sides: ((gap != "para", -len(neighbour)), side); max keeps the first maximal (R before L)
    bool have = false, pick_r = false;
    std::pair<int, int> bk{0, 0};
    if (i + 1 < chunks.size()) {
      bk = {gaps[i] != "para" ? 1 : 0, -(int)chunks[i + 1].size()};
      have = true;
      pick_r = true;
    }
    if (i > 0) {
      std::pair<int, int> kl{gaps[i - 1] != "para" ? 1 : 0, -(int)chunks[i - 1].size()};
      if (!have || kl > bk) pick_r = false;
    }
    if (pick_r) {
      chunks[i] = chunks[i] + U" " + chunks[i + 1];
      chunks.erase(chunks.begin() + (long)i + 1);
      gaps.erase(gaps.begin() + (long)i);
    } else {
      chunks[i - 1] = chunks[i - 1] + U" " + chunks[i];
      chunks.erase(chunks.begin() + (long)i);
      gaps.erase(gaps.begin() + (long)i - 1);
    }
  }
}

}  // namespace

// ------------------------------------------------------------------ sea-g2p C ABI
SeaG2p::~SeaG2p() {
  if (h_ && close_) close_(h_);
  if (lib_) dlclose(lib_);
}
std::string SeaG2p::open(const std::string& library, const std::string& dict) {
  lib_ = dlopen(library.c_str(), RTLD_NOW | RTLD_LOCAL);
  if (!lib_) return std::string("cannot load sea-g2p: ") + dlerror();
  auto bind = [&](auto& fn, const char* name) {
    fn = reinterpret_cast<std::remove_reference_t<decltype(fn)>>(dlsym(lib_, name));
    return fn != nullptr;
  };
  if (!bind(abi_, "sea_g2p_abi_version") || !bind(err_, "sea_g2p_last_error") || !bind(open_, "sea_g2p_open") ||
      !bind(close_, "sea_g2p_close") || !bind(free_, "sea_g2p_string_free") || !bind(phon_, "sea_g2p_phonemize") ||
      !bind(norm_, "sea_g2p_normalize") || !bind(punc_, "sea_g2p_punc_norm"))
    return "sea-g2p library lacks the C ABI (build with --no-default-features --features capi)";
  if (abi_() != 1) return "sea-g2p ABI " + std::to_string(abi_()) + " != 1";
  h_ = open_(dict.c_str());
  if (!h_) return std::string("sea-g2p cannot open ") + dict + ": " + (err_() ? err_() : "?");
  return "";
}
// sea-g2p documents per-handle thread safety only; its lazily-built statics (regex programs) are shared, so every call
// is serialised process-wide (a few ms per request; defensive after an unexplained crash inside fancy_regex under load
// on one host, see the original design notes).
static std::mutex g_g2p_mu;
std::string SeaG2p::call(char* r) const {
  if (!r) throw std::runtime_error(std::string("sea-g2p: ") + (err_() ? err_() : "failed"));
  std::string s(r);
  free_(r);
  return s;
}
std::string SeaG2p::phonemize(const std::string& t, bool p) const {
  std::lock_guard<std::mutex> lk(g_g2p_mu);
  return call(phon_(h_, t.c_str(), p ? 1 : 0));
}
std::string SeaG2p::normalize(const std::string& t, bool p) const {
  std::lock_guard<std::mutex> lk(g_g2p_mu);
  return call(norm_(h_, t.c_str(), p ? 1 : 0));
}
std::string SeaG2p::punc_norm(const std::string& t) const {
  std::lock_guard<std::mutex> lk(g_g2p_mu);
  return call(punc_(t.c_str()));
}

// ------------------------------------------------------------------ Frontend
std::string Frontend::load(const std::string& lib, const std::string& dict, const vc::json::Value& tok, int style,
                           int tps, int tpe) {
  style_ = style;
  tps_ = tps;
  tpe_ = tpe;
  std::string e = g2p_.open(lib, dict);
  if (!e.empty()) return e;
  for (const auto& m : tok.get("vocab")->obj) vocab_[m.first] = (int)m.second.num;
  int rank = 0;
  for (const auto& m : tok.get("merges")->arr) {
    if (m.is_array() && m.arr.size() == 2) merges_[{m.arr[0].str, m.arr[1].str}] = rank++;
    else if (m.is_string()) {
      const auto sp = m.str.find(' ');
      merges_[{m.str.substr(0, sp), m.str.substr(sp + 1)}] = rank++;
    }
  }
  for (const auto& a : tok.get("added")->arr) added_.push_back({a.arr[1].str, (int)a.arr[0].num});
  std::sort(added_.begin(), added_.end(),
            [](const auto& x, const auto& y) { return x.first.size() > y.first.size(); });
  // GPT-2 bytes_to_unicode
  std::vector<int> bs;
  for (int b = '!'; b <= '~'; ++b) bs.push_back(b);
  for (int b = 0xA1; b <= 0xAC; ++b) bs.push_back(b);
  for (int b = 0xAE; b <= 0xFF; ++b) bs.push_back(b);
  std::vector<int> cs = bs;
  int n = 0;
  for (int b = 0; b < 256; ++b)
    if (std::find(bs.begin(), bs.end(), b) == bs.end()) {
      bs.push_back(b);
      cs.push_back(256 + n++);
    }
  for (size_t k = 0; k < bs.size(); ++k) byte_char_[bs[k]] = S(std::u32string(1, (char32_t)cs[k]));
  return "";
}

std::vector<int> Frontend::encode(const std::string& text) const {
  std::vector<int> ids;
  auto bpe = [&](const std::string& seg) {
    // byte-level symbols, then merges by rank (HF BPE); the pack's merges only join the 2 bytes of one character
    std::vector<std::string> sym;
    for (unsigned char b : seg) sym.push_back(byte_char_[b]);
    for (;;) {
      int best = -1, br = 1 << 30;
      for (size_t k = 0; k + 1 < sym.size(); ++k) {
        auto it = merges_.find({sym[k], sym[k + 1]});
        if (it != merges_.end() && it->second < br) {
          br = it->second;
          best = (int)k;
        }
      }
      if (best < 0) break;
      sym[best] += sym[best + 1];
      sym.erase(sym.begin() + best + 1);
    }
    for (const auto& s : sym) {
      auto it = vocab_.find(s);
      ids.push_back(it == vocab_.end() ? vocab_.at("<|unk|>") : it->second);
    }
  };
  size_t start = 0, i = 0;
  while (i < text.size()) {
    bool hit = false;
    for (const auto& a : added_)
      if (text.compare(i, a.first.size(), a.first) == 0) {
        if (i > start) bpe(text.substr(start, i - start));
        ids.push_back(a.second);
        i += a.first.size();
        start = i;
        hit = true;
        break;
      }
    if (!hit) ++i;
  }
  if (start < text.size()) bpe(text.substr(start));
  return ids;
}

int Frontend::syllable_count(const std::string& phonemes) {
  static const std::u32string vowels = U"aeiouyæɐɑɒɔəɘɛɜɤɯɵøœʉʊʌɪɨɚɝᵻᵿ";
  const auto stripped = strip_markup(U(phonemes), true);
  int total = 0;
  for (const auto& tok : split_ws(stripped)) {
    int groups = 0;
    bool in_v = false, cons = true, any_alpha = false;
    for (char32_t ch : tok) {
      if (is_alpha(ch)) any_alpha = true;
      if (vowels.find(ch) != std::u32string::npos) {
        if (!in_v && cons) ++groups;
        in_v = true;
        cons = false;
      } else if (ch == U'ː' || ch == U'ˈ' || ch == U'ˌ' || is_digit(ch)) {
        if ((ch == U'ˈ' || ch == U'ˌ') && groups > 0) {
          in_v = false;
          cons = true;
        } else {
          in_v = false;
        }
      } else {
        in_v = false;
        cons = true;
      }
    }
    if (any_alpha) total += std::max(1, groups);
  }
  return total;
}

int Frontend::max_expected_frames(const std::string& phonemes) {
  const auto u = U(phonemes);
  const auto stripped = strip_markup(u, true);
  const int eff = (int)stripped.size();
  int cap = 24 + 2 * eff;  // _FRAME_CAP_SLACK + ceil(2.0 * eff_len)
  const bool has_cue = phonemes.find("<|emotion_") != std::string::npos;
  bool alpha = false;
  for (char32_t c : stripped) alpha = alpha || is_alpha(c);
  if (has_cue && !alpha) return std::min(cap, 13);  // is_cue_only
  if (!has_cue) {
    const int syl = std::max(1, syllable_count(phonemes));
    if (syl <= 4 && eff <= 24 * syl) cap = std::min(cap, 13 + 5 * (syl - 1));
  }
  return cap;
}

std::string Frontend::phonemize_with_emotions(const std::string& text) const {
  if (text.find('[') == std::string::npos && text.find("<|emotion_") == std::string::npos)
    return g2p_.phonemize(text, true);
  static const std::u32string attach = U".,!?;:…)]}\"'’”";
  const auto parts = emotion_split(U(text));
  std::string out;
  for (size_t i = 0; i < parts.size(); ++i) {
    if (i % 2 == 1) {
      const std::string tok = emotion_tag_token(parts[i]);
      if (!tok.empty()) {
        out = out.empty() ? tok : out + " " + tok;
        continue;
      }
    }
    const std::string part = S(parts[i]);
    const std::string ph = (!part.empty() && !strip(parts[i]).empty()) ? g2p_.phonemize(part, false) : std::string();
    if (ph.empty()) continue;
    if (out.empty()) out = ph;
    else if (attach.find(U(ph)[0]) != std::u32string::npos) out += ph;
    else out += " " + ph;
  }
  return g2p_.punc_norm(out);
}

std::vector<std::vector<std::string>> Frontend::sentences_by_para(const std::string& text, bool keep_cues) const {
  std::vector<std::vector<std::string>> out;
  const auto u = U(text);
  size_t i = 0;
  while (i <= u.size()) {
    size_t j = i;
    while (j < u.size() && u[j] != U'\r' && u[j] != U'\n') ++j;
    const auto para = u.substr(i, j - i);
    while (j < u.size() && (u[j] == U'\r' || u[j] == U'\n')) ++j;
    if (!strip(para).empty()) {
      std::vector<std::string> sents;
      for (const auto& s : split_into_sentences(para)) {
        if (!keep_cues) {
          sents.push_back(g2p_.normalize(S(s), false));
          continue;
        }
        const std::string ss = S(s);
        if (ss.find('[') == std::string::npos && ss.find("<|emotion_") == std::string::npos) {
          sents.push_back(g2p_.normalize(ss, false));
          continue;
        }
        std::vector<std::string> parts;
        const auto sp = emotion_split(s);
        for (size_t k = 0; k < sp.size(); ++k) {
          if (k % 2 == 1) {
            const std::string tok = emotion_tag_token(sp[k]);
            parts.push_back(tok.empty() ? S(sp[k]) : tok);
          } else if (!strip(sp[k]).empty()) {
            parts.push_back(g2p_.normalize(S(sp[k]), false));
          }
        }
        std::string joined;
        for (const auto& p : parts)
          if (!p.empty()) joined += (joined.empty() ? "" : " ") + p;
        sents.push_back(joined);
      }
      if (!sents.empty()) out.push_back(sents);
    }
    if (j >= u.size()) break;
    i = j;
  }
  return out;
}

std::string Frontend::prepare(const std::string& text, int max_chars, int max_new_frames, FrontendResult* out) const try {
  out->chunks.clear();
  out->phonemes.clear();
  out->texts.clear();
  if (text.empty()) return "";
  const bool keep = text.find('[') != std::string::npos || text.find("<|emotion_") != std::string::npos;
  std::vector<std::u32string> chunks;
  std::vector<std::string> gaps;
  for (const auto& sents : sentences_by_para(text, keep)) {
    std::vector<std::u32string> su;
    for (const auto& s : sents) su.push_back(U(s));
    const auto pc = pack_sentences_into_chunks(su, max_chars);
    if (pc.empty()) continue;
    if (!chunks.empty()) gaps.push_back("para");
    for (size_t j = 0; j < pc.size(); ++j) {
      if (j > 0) gaps.push_back("sentence");
      chunks.push_back(pc[j]);
    }
  }
  for (auto& c : chunks) c = U(g2p_.punc_norm(S(c)));
  for (size_t i = 0; i < gaps.size(); ++i)
    if (gaps[i] != "para") gaps[i] = classify_gap(chunks[i]);
  merge_short_chunks(chunks, gaps, 20);
  for (size_t i = 0; i < chunks.size(); ++i) {
    const std::string t = S(chunks[i]);
    const std::string ph = phonemize_with_emotions(t);
    Chunk c;
    c.ids.push_back(style_);
    c.ids.push_back(tps_);
    for (int id : encode(ph)) c.ids.push_back(id);
    c.ids.push_back(tpe_);
    c.cap = std::min(max_new_frames, max_expected_frames(ph));
    const std::string g = i < gaps.size() ? gaps[i] : "";
    c.pause_after_s = g == "para" ? 0.70f : g == "minor" ? 0.30f : 0.50f;
    out->chunks.push_back(std::move(c));
    out->phonemes.push_back(ph);
    out->texts.push_back(t);
  }
  return "";
} catch (const std::exception& e) {
  return e.what();
}

int pause_pad_samples(const std::vector<float>& prev, const std::vector<float>& next, int sr, float pause_s) {
  auto edge = [&](const std::vector<float>& w, int* lead, int* tail) {
    const int n = (int)w.size(), win = std::max(1, (int)(0.01 * sr)), nw = n / win;
    if (nw == 0) {
      *lead = n;
      *tail = 0;
      return;
    }
    const double th = std::pow(10.0, -45.0 / 20.0);
    int first = -1, last = -1;
    for (int k = 0; k < nw; ++k) {
      double s = 0;
      for (int t = 0; t < win; ++t) s += std::fabs((double)w[(size_t)k * win + t]);
      if (s / win > th) {
        if (first < 0) first = k;
        last = k;
      }
    }
    if (first < 0) {
      *lead = n;
      *tail = 0;
      return;
    }
    *lead = first * win;
    *tail = n - (last + 1) * win;
  };
  int lead_prev, tail, lead, t2;
  edge(prev, &lead_prev, &tail);
  if (lead_prev == (int)prev.size()) tail = (int)prev.size();
  edge(next, &lead, &t2);
  return std::max(0, (int)(pause_s * sr) - tail - lead);
}

}  // namespace vn

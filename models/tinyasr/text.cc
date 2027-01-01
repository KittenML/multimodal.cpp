// SPDX-License-Identifier: Apache-2.0
// Ported from tinyasr (src/text.rs, and open_end / close of src/session.rs). All word edits are on code points.
#include "text.h"

#include "unicode.h"

#include <algorithm>
#include <cmath>
#include <iterator>

namespace tinyasr {
namespace {

using std::u32string;

template <size_t N>
bool in(const unicode::Range (&table)[N], char32_t c) {
  const auto* it = std::upper_bound(std::begin(table), std::end(table), c, [](char32_t v, const unicode::Range& r) { return v < r.first; });
  return it != std::begin(table) && c <= (it - 1)->last;
}

bool alphabetic(char32_t c) { return in(unicode::kAlphabetic, c); }

template <size_t N>
u32string mapped(const unicode::CaseMap (&table)[N], char32_t c) {
  const auto* it = std::lower_bound(std::begin(table), std::end(table), c, [](const unicode::CaseMap& m, char32_t v) { return m.from < v; });
  if (it == std::end(table) || it->from != c) return u32string(1, c);
  u32string out(1, it->to[0]);
  for (int i = 1; i < 3 && it->to[i]; ++i) out += it->to[i];
  return out;
}

bool contains(const u32string& s, char32_t c) { return s.find(c) != u32string::npos; }

// How late the transducer writes a word after its sound (s).
constexpr double kLag = 0.32;

bool wide(char32_t c) { return c >= 0x2E80 && alphabetic(c); }
bool khmer(char32_t c) { return c >= 0x1780 && c <= 0x17FF; }
bool ascii_alnum(char32_t c) { return (c >= '0' && c <= '9') || (c >= 'A' && c <= 'Z') || (c >= 'a' && c <= 'z'); }

// Cuts w into the units that start at the code points `starts`, each timed by the token it begins and ends in.
void cut_units(const TextWord& w, const u32string& ch, const std::vector<std::pair<size_t, size_t>>& clusters,
               std::vector<TextWord>& out) {
  std::vector<size_t> at{0};  // byte offset of each code point
  for (const char32_t c : ch) at.push_back(at.back() + to_utf8(u32string(1, c)).size());
  const auto time = [&w](size_t byte) {
    for (auto it = w.ts.rbegin(); it != w.ts.rend(); ++it) {
      if (it->first <= byte) return it->second;
    }
    return w.t;
  };
  bool first = true;
  for (const auto& [x, y] : clusters) {
    TextWord u;
    u.w = w.w.substr(at[x], at[y] - at[x]);
    u.t = time(at[x]);
    u.te = u.tw = time(at[y - 1]);
    u.lp = w.lp;
    u.ts = {{0, u.t}};
    u.join = !first || w.join;
    first = false;
    out.push_back(std::move(u));
  }
}

// Chinese: each character is a unit; a run of other letters or digits is one; punctuation stays with the unit before,
// an opening quote or bracket goes with the unit after.
void char_units(const TextWord& w, std::vector<TextWord>& out) {
  const u32string ch = from_utf8(w.w);
  const auto run = [](char32_t c) { return is_alphanumeric(c) && !wide(c); };
  const auto opening = [](char32_t c) { return contains(U"«“「『《(（\"", c); };
  std::vector<std::pair<size_t, size_t>> clusters;
  size_t a = 0;
  for (size_t i = 1; i <= ch.size(); ++i) {
    bool fresh = i == ch.size();
    if (!fresh) {
      const char32_t c = ch[i], p = ch[i - 1];
      fresh = !opening(p) && (wide(c) || opening(c) || (run(c) && !(run(p) || contains(U".,:'-%", p))));
    }
    if (fresh) {
      clusters.emplace_back(a, i);
      a = i;
    }
  }
  cut_units(w, ch, clusters, out);
}

// Khmer syllables: clusters (a consonant or independent vowel with its subscripts and signs), then a bare consonant
// cluster becomes the final consonant of the syllable before it when that one has none yet.
void khmer_units(const TextWord& w, std::vector<TextWord>& out) {
  const u32string ch = from_utf8(w.w);
  if (std::none_of(ch.begin(), ch.end(), khmer)) {
    out.push_back(w);
    return;
  }
  const auto latin = [](char32_t c) { return ascii_alnum(c) || (alphabetic(c) && !khmer(c)); };
  std::vector<std::pair<size_t, size_t>> cl;
  size_t a = 0;
  for (size_t i = 1; i <= ch.size(); ++i) {
    bool fresh = i == ch.size();
    if (!fresh) {
      const char32_t c = ch[i], p = ch[i - 1];
      fresh = p != 0x17D2 && ((c >= 0x1780 && c <= 0x17B3) || (latin(c) && !(latin(p) || contains(U".,:'-", p))) ||
                              contains(U"«(\"“", c));
    }
    if (fresh) {
      cl.emplace_back(a, i);
      a = i;
    }
  }
  // One consonant and only non-vowel signs, no coeng, no vowel sign.
  const auto bare = [&ch](std::pair<size_t, size_t> r) {
    if (ch[r.first] < 0x1780 || ch[r.first] > 0x17A2) return false;
    for (size_t i = r.first + 1; i < r.second; ++i) {
      if (!((ch[i] >= 0x17C9 && ch[i] <= 0x17D1) || ch[i] == 0x17D3 || ch[i] == 0x17DD)) return false;
    }
    return true;
  };
  const auto has = [&ch](std::pair<size_t, size_t> r, char32_t c) {
    return ch.substr(r.first, r.second - r.first).find(c) != u32string::npos;
  };
  std::vector<bool> fin, keep(cl.size(), true);
  for (const auto& r : cl) fin.push_back(has(r, 0x17CB));  // a cluster with the bantoc is itself a final
  for (size_t i = cl.size(); i-- > 1;) {
    const bool before_sub = i + 1 < cl.size() && keep[i + 1] && has(cl[i + 1], 0x17D2);
    const bool own = before_sub && bare(cl[i - 1]) && !has(cl[i], 0x17CB);
    const char32_t last = ch[cl[i - 1].second - 1];
    if (keep[i] && bare(cl[i]) && !own && !fin[i - 1] && khmer(last) && !(last >= 0x17D4 && last <= 0x17DC)) {
      cl[i - 1].second = cl[i].second;
      fin[i - 1] = true;
      keep[i] = false;
    }
  }
  std::vector<std::pair<size_t, size_t>> kept;
  for (size_t i = 0; i < cl.size(); ++i) {
    if (keep[i]) kept.push_back(cl[i]);
  }
  cut_units(w, ch, kept, out);
}

}  // namespace

u32string from_utf8(const std::string& s) {
  u32string out;
  for (size_t i = 0; i < s.size();) {
    const unsigned char c = static_cast<unsigned char>(s[i]);
    const int n = c < 0x80 ? 1 : (c >> 5) == 6 ? 2 : (c >> 4) == 14 ? 3 : (c >> 3) == 30 ? 4 : 1;
    char32_t v = n == 1 ? c : c & (0x3F >> (n - 1));
    for (int j = 1; j < n && i + j < s.size(); ++j) v = (v << 6) | (static_cast<unsigned char>(s[i + j]) & 0x3F);
    out += v;
    i += static_cast<size_t>(n);
  }
  return out;
}

std::string to_utf8(const u32string& s) {
  std::string out;
  for (const char32_t c : s) {
    if (c < 0x80) {
      out += static_cast<char>(c);
    } else if (c < 0x800) {
      out += static_cast<char>(0xC0 | (c >> 6));
      out += static_cast<char>(0x80 | (c & 0x3F));
    } else if (c < 0x10000) {
      out += static_cast<char>(0xE0 | (c >> 12));
      out += static_cast<char>(0x80 | ((c >> 6) & 0x3F));
      out += static_cast<char>(0x80 | (c & 0x3F));
    } else {
      out += static_cast<char>(0xF0 | (c >> 18));
      out += static_cast<char>(0x80 | ((c >> 12) & 0x3F));
      out += static_cast<char>(0x80 | ((c >> 6) & 0x3F));
      out += static_cast<char>(0x80 | (c & 0x3F));
    }
  }
  return out;
}

bool is_alphanumeric(char32_t c) { return alphabetic(c) || in(unicode::kNumeric, c); }
bool is_alphabetic(char32_t c) { return alphabetic(c); }
bool is_numeric(char32_t c) { return in(unicode::kNumeric, c); }
bool is_space(char32_t c) {
  return (c >= 0x9 && c <= 0xD) || c == 0x20 || c == 0x85 || c == 0xA0 || c == 0x1680 || (c >= 0x2000 && c <= 0x200A) ||
         c == 0x2028 || c == 0x2029 || c == 0x202F || c == 0x205F || c == 0x3000;
}
bool is_uppercase(char32_t c) { return in(unicode::kUppercase, c); }
bool is_lowercase(char32_t c) { return in(unicode::kLowercase, c); }
std::u32string uppercase_of(char32_t c) { return mapped(unicode::kUpper, c); }
std::u32string lowercase_of(char32_t c) { return mapped(unicode::kLower, c); }

std::vector<TextWord> words(const std::vector<std::string>& pieces, const std::vector<Token>& tokens, double t0) {
  static const std::string mark = "\xe2\x96\x81";  // U+2581
  std::vector<TextWord> out;
  for (const Token& k : tokens) {
    if (k.id == kEouToken) continue;
    const std::string p = k.id < pieces.size() ? pieces[k.id] : std::string();
    const double t = t0 + k.frame * 0.04;
    const u32string cps = from_utf8(p);
    if (!out.empty() && p.rfind(mark, 0) != 0) {
      TextWord& last = out.back();
      last.ts.emplace_back(last.w.size(), t);
      last.w += p;
      last.te = t;
      if (std::any_of(cps.begin(), cps.end(), is_alphanumeric)) last.tw = t;
      last.lp = k.logp;
    } else {
      TextWord w;
      w.w = p;
      for (size_t at; (at = w.w.find(mark)) != std::string::npos;) w.w.erase(at, mark.size());
      w.t = w.te = w.tw = t;
      w.lp = k.logp;
      w.ts = {{0, t}};
      out.push_back(std::move(w));
    }
  }
  std::erase_if(out, [](const TextWord& w) { return w.w.empty(); });
  return out;
}

std::vector<TextWord> units(std::vector<TextWord> ws, const std::string& mode) {
  if (mode == "word") return ws;
  std::vector<TextWord> out;
  for (const TextWord& w : ws) {
    if (mode == "khmer") {
      khmer_units(w, out);
      continue;
    }
    const u32string cps = from_utf8(w.w);
    if (std::any_of(cps.begin(), cps.end(), wide)) char_units(w, out);
    else out.push_back(w);
  }
  return out;
}

std::vector<std::pair<float, float>> spans(const std::vector<TextWord>& ws, double from, const std::function<int(int64_t)>& voiced) {
  std::vector<std::pair<int64_t, int64_t>> out;
  for (const TextWord& w : ws) {
    const int64_t a0 = std::max<int64_t>(std::llround((w.t - kLag) / 0.04), std::llround(from / 0.04));
    int64_t b = std::llround((std::max(w.tw, w.t) + 0.04 - kLag) / 0.04), a = a0;
    b = std::max(b, a + 1);
    while (b - a > 1 && voiced(a) == 0) ++a;
    while (b - a > 1 && voiced(b - 1) == 0) --b;
    out.emplace_back(a, b);
    from = b * 0.04;
  }
  for (size_t i = 1; i < out.size(); ++i) {  // words a short gap apart touch
    if (out[i].first - out[i - 1].second <= 3) out[i - 1].second = out[i].first;
  }
  std::vector<std::pair<float, float>> times;
  for (const auto& [a, b] : out) times.emplace_back(static_cast<float>(a * 0.04), static_cast<float>(b * 0.04));
  return times;
}

void heard_until(TextWord& w, double t) { w.tw = std::max(w.tw, t + kLag - 0.04); }

bool is_end(const std::string& word, const Lang& lang) {
  u32string w = from_utf8(word);
  if (!w.empty() && (w.back() == U'"' || w.back() == U'»')) w.pop_back();
  return !w.empty() && (contains(U".?!…។؟", w.back()) || contains(lang.ends, w.back()));
}

std::string show_quotes(const std::string& word, const Lang& lang) {
  if (lang.quotes.size() < 2) return word;
  u32string w = from_utf8(word);
  for (char32_t& c : w) c = c == U'«' ? lang.quotes[0] : c == U'»' ? lang.quotes[1] : c;
  return to_utf8(w);
}

std::string trim_trail(const std::string& word, const Lang& lang) {
  u32string w = from_utf8(word);
  while (!w.empty() && (contains(U",;:—–-،؛", w.back()) || contains(lang.trim, w.back()))) w.pop_back();
  return to_utf8(w);
}

std::string cap(const std::string& word) {
  const u32string w = from_utf8(word);
  const auto it = std::find_if(w.begin(), w.end(), is_alphanumeric);
  if (it == w.end() || !alphabetic(*it)) return word;
  return to_utf8(u32string(w.begin(), it) + mapped(unicode::kUpper, *it) + u32string(it + 1, w.end()));
}

std::string norm(const std::string& word) {
  u32string out;
  for (const char32_t c : from_utf8(word)) {
    for (const char32_t l : mapped(unicode::kLower, c)) {
      if (is_alphanumeric(l)) out += l;
    }
  }
  return to_utf8(out);
}

std::vector<TextWord> balance_quotes(std::vector<TextWord> ws) {
  // A mark in front of a word opens, one after it closes; then unmatched marks are dropped.
  for (TextWord& word : ws) {
    u32string w = from_utf8(word.w);
    size_t front = 0, back = w.size();
    while (front < w.size() && !is_alphanumeric(w[front])) ++front;
    for (size_t i = 0; i < front; ++i) w[i] = w[i] == U'»' ? U'«' : w[i];
    while (back > 0 && !is_alphanumeric(w[back - 1])) --back;
    for (size_t i = back; i < w.size(); ++i) w[i] = w[i] == U'«' ? U'»' : w[i];
    word.w = to_utf8(w);
  }
  std::vector<size_t> open;
  for (size_t i = 0; i < ws.size(); ++i) {
    u32string t;
    for (const char32_t c : from_utf8(ws[i].w)) {
      if (c == U'«') {
        open.push_back(i);
        t += c;
      } else if (c == U'»') {
        if (!open.empty()) {
          open.pop_back();
          t += c;
        }
      } else {
        t += c;
      }
    }
    ws[i].w = to_utf8(t);
  }
  for (const size_t i : open) {
    u32string w = from_utf8(ws[i].w);
    const size_t k = w.rfind(U'«');
    if (k != u32string::npos) w.erase(k, 1);
    ws[i].w = to_utf8(w);
  }
  std::erase_if(ws, [](const TextWord& w) { return w.w.empty(); });
  return ws;
}

bool open_end(const std::string& word, const Lang& lang) {
  const u32string w = from_utf8(word);
  return lang.code != "km" &&
         (!is_end(word, lang) || (w.ends_with(lang.full_stop) && !w.ends_with(U"...")));
}

std::string close_word(const std::string& word, bool finished, const Lang& lang) {
  u32string w = from_utf8(word);
  while (!lang.full_stop.empty() && w.ends_with(lang.full_stop)) w.resize(w.size() - lang.full_stop.size());
  const std::string base = trim_trail(to_utf8(w), lang);
  return base + (finished ? to_utf8(lang.full_stop) : std::string("..."));
}

}  // namespace tinyasr

// maya_norm.cc: Maya text normaliser port (see maya_norm.h).
//
// Ported (line by line from mithi_tts/text_norm, rules=True): the normalise_text wrapper (inline [tags], ALL-CAPS name
// fold, whitespace), Normalizer.normalize: _ascii_digits, _preclean (quotes, ellipses, parentheses, // junk, "No.",
// written unit abbreviations, emoji, dashes), the matchers _m_int (with the street-number year rule), _m_year,
// _m_decimal, _m_num_range, English _m_ordinal, bounded English kg/km amounts, explicit English 12-hour colon clocks,
// standalone English dates and dollar-and-cent amounts, span priority resolution,
// the postposition merge loop (Tamil attach_postposition),
// _final_sweep, _digit_fallback, the Latin/Indic glue rule, tidy, the Hindi nukta fold.
// Language number words come from the reference code itself (tools/export_maya_tables.py: cardinal(n) for n < 10,000
// and year(y) for 1000..2199 per language, so every module's sandhi / combining forms are exact); above 10,000 the
// LangBase Indian-system composition is used (exact for the Indo-Aryan modules; Dravidian modules override it).
// NOT ported yet (measured by tools/mithi_fe_cli golden: `norm` identity per corpus): validate_text errors, URL/e-mail
// identifiers, other time forms, other date forms, other currency forms/percent/non-English ordinal/fraction/ratio/unit-initialism/code/id
// matchers, rules.pre/post,
// attach_postposition of bn/gu/kn/ml/mr/or/te.
#include "maya_norm.h"

#include <algorithm>
#include <fstream>
#include <iterator>
#include <map>
#include <mutex>
#include <memory>
#include <set>
#include <sstream>
#include <unordered_map>
#include <vector>

#include "nlohmann/json.hpp"
#include "regex32.h"

namespace mfe {

U32 collapse_ws_runs(const U32& t);  // mithi_fe.cc

namespace {

struct LangT {
  std::string code;
  std::vector<U32> card, ones;
  std::unordered_map<int, U32> year;
  U32 hundred, thousand, lakh, crore, number_word, range;
  std::map<std::string, U32> sym;
  std::map<U32, U32> letters;
  std::vector<std::pair<U32, U32>> abbrev;  // dict order
  std::vector<U32> year_words;
  std::set<U32> id_keywords;  // lower-case, merged with the English + OTP sets
  std::set<U32> roman_ctx;    // _label_words | {"war", "vol", ...} (Normalizer._m_roman)
  bool dravidian_cardinal = false;
  std::unique_ptr<Regex32> abbrev_re_holder;
  std::vector<std::unique_ptr<Regex32>> abbrev_re;
  std::unique_ptr<Regex32> number_word_re;

  U32 S(const char* k) const { auto it = sym.find(k); return it == sym.end() ? U32() : it->second; }
  U32 digit(int d) const { return ones[d]; }
  U32 cardinal(long long n) const {
    if (n < 0) return S("minus") + U" " + cardinal(-n);
    if (n < 10000) return card[static_cast<size_t>(n)];
    // LangBase.cardinal (Indian system)
    std::vector<U32> parts;
    long long crore_ = n / 10000000; n %= 10000000;
    long long lakh_ = n / 100000; n %= 100000;
    long long th = n / 1000; n %= 1000;
    if (crore_) parts.push_back(cardinal(crore_) + U" " + crore);
    if (lakh_) parts.push_back(ones[lakh_] + U" " + lakh);
    if (th) parts.push_back(ones[th] + U" " + thousand);
    if (n) parts.push_back(card[n]);
    return join(parts, U" ");
  }
  U32 yr(long long y) const {
    auto it = year.find(static_cast<int>(y));
    return it != year.end() ? it->second : cardinal(y);
  }
  U32 decimal(long long ip, const U32& frac) const {
    std::vector<U32> w;
    for (char32_t c : frac) w.push_back(digit(static_cast<int>(c - U'0')));
    return cardinal(ip) + U" " + S("point") + U" " + join(w, U" ");
  }
  U32 fmt_range(const U32& a, const U32& b) const { return replace(replace(range, U"{a}", a), U"{b}", b); }
};

const std::vector<std::string> kLangs = {"en", "hi", "bn", "gu", "kn", "ml", "mr", "or", "pa", "ta", "te"};

U32 ascii_digits(const U32& t) {
  U32 o;
  for (char32_t c : t) o.push_back(isdecimal(c) ? static_cast<char32_t>(U'0' + decimal_value(c)) : c);
  return o;
}

long long to_ll(const U32& d) {
  long long v = 0;
  for (char32_t c : d) if (c >= U'0' && c <= U'9') v = v * 10 + (c - U'0');
  return v;
}

bool is_tag_char(char32_t c) { return (c >= U'a' && c <= U'z') || c == U' '; }
std::vector<U32> split_tags(const U32& t) {
  std::vector<U32> out;
  size_t s = 0, i = 0;
  while (i < t.size()) {
    if (t[i] == U'[') {
      size_t j = i + 1;
      while (j < t.size() && is_tag_char(t[j])) ++j;
      if (j > i + 1 && j < t.size() && t[j] == U']') {
        out.push_back(t.substr(s, i - s));
        out.push_back(t.substr(i, j + 1 - i));
        s = i = j + 1;
        continue;
      }
    }
    ++i;
  }
  out.push_back(t.substr(s));
  return out;
}
bool is_tag(const U32& s) {
  if (s.size() < 3 || s.front() != U'[' || s.back() != U']') return false;
  for (size_t i = 1; i + 1 < s.size(); ++i) if (!is_tag_char(s[i])) return false;
  return true;
}
U32 caps_fold(const U32& t) {  // _CAPS = r"\b[A-Z]{4,}\b"
  U32 o;
  size_t i = 0;
  while (i < t.size()) {
    bool at_b = (i == 0 || !isword(t[i - 1]));
    if (at_b && t[i] >= U'A' && t[i] <= U'Z') {
      size_t j = i;
      while (j < t.size() && t[j] >= U'A' && t[j] <= U'Z') ++j;
      if (j - i >= 4 && (j == t.size() || !isword(t[j]))) {
        U32 w = t.substr(i, j - i);
        int v = 0;
        for (char32_t c : w) if (c == U'A' || c == U'E' || c == U'I' || c == U'O' || c == U'U') ++v;
        o += ((w.size() >= 5 && v >= 2) || (w.size() == 4 && v >= 2)) ? title(w) : w;
        i = j;
        continue;
      }
      o.append(t, i, j - i);
      i = j;
      continue;
    }
    o.push_back(t[i++]);
  }
  return o;
}

U32 hindi_nukta_fold(const U32& t) {
  static const std::map<char32_t, char32_t> m = {
      {0x0929, 0x0928}, {0x0931, 0x0930}, {0x0934, 0x0933}, {0x0958, 0x0915}, {0x0959, 0x0916}, {0x095A, 0x0917},
      {0x095B, 0x091C}, {0x095C, 0x0921}, {0x095D, 0x0922}, {0x095E, 0x092B}, {0x095F, 0x092F}};
  U32 o;
  for (char32_t c : t) {
    if (c == 0x093C) continue;
    auto it = m.find(c);
    o.push_back(it == m.end() ? c : it->second);
  }
  return o;
}

}  // namespace

struct MayaImpl {
  std::map<std::string, LangT> langs;
  std::string dir;
  std::set<U32> id_en, label_en;
  std::mutex mu;
  bool load_lang(const std::string& code, std::string* err);
  std::set<U32> street_words;
  std::unique_ptr<Regex32> emoji;
  std::map<std::string, std::unique_ptr<Regex32>> re;
  std::string err;
  const Regex32& R(const std::string& p, uint32_t flags = 0) {
    auto key = p + "#" + std::to_string(flags);
    auto& r = re[key];
    if (!r) r.reset(new Regex32(p, &err, flags));
    return *r;
  }

  const Regex32& english_written_date_regex() {
    return R(R"((?<![\w])(?:(January|February|March|April|May|June|July|August|September|October|November|December)\s+(0?[1-9]|[12][0-9]|3[01]),?\s+([0-9]{4})|(0?[1-9]|[12][0-9]|3[01])\s+(January|February|March|April|May|June|July|August|September|October|November|December)\s+([0-9]{4}))(?![\w]))", PCRE2_CASELESS);
  }

  // ---------------------------------------------------------------- Normalizer._preclean
  U32 preclean(const LangT& L, U32 t, std::vector<size_t>* unit_dashes = nullptr,
               std::vector<size_t>* date_dashes = nullptr, std::vector<size_t>* dollar_dashes = nullptr) {
    t = R("[\"\u201c\u201d\u201e]+").sub(t, U"");
    t = R("(?<=[\\s(\u0964,\u2014\u2013-])['\u2018\u2019](?![A-Za-z]['\u2018\u2019])(?=\\S)").sub(t, U"");
    t = R("^['\u2018\u2019](?![A-Za-z]['\u2018\u2019])(?=\\S)").sub(t, U"");
    t = R("(?<=\\S)(?<!['\u2018\u2019][A-Za-z])['\u2018\u2019](?=[\\s,\u0964.!?;:)]|$)").sub(t, U"");
    t = R("#{2,}").sub(t, U" ");
    t = R("\\s*(?:\u2026|\u2025|\\.{2,})\\s*").sub(t, U", ");
    t = R("\\s*[()]\\s*").sub(t, U", ");
    t = R("(?<!:)/{2,}").sub(t, U" ");
    if (!L.number_word.empty()) t = R("\\b[Nn][Oo]s?\\.\\s*(?=\\d)").sub(t, L.number_word + U" ");
    for (size_t k = 0; k < L.abbrev.size(); ++k) {
      const U32& word = L.abbrev[k].second;
      t = L.abbrev_re[k]->sub_fn(t, [&](const U32&, const Regex32::Match&) { return word; });
    }
    t = R("^[,\\s]+").sub(t, U"");
    t = emoji->sub(t, U" ");
    t = R("(?<=[\\d])\\s*[\u2013\u2014]\\s*(?=[\\d])").sub(t, U"\u2013");
    t = R("\\s+[\u2013\u2014]\\s+(?=\\d)").sub(t, U" \u2013 ");
    std::vector<size_t> date_dash_positions, unit_dash_positions, dollar_dash_positions;
    if (dollar_dashes && t.find(U'$') != U32::npos) {
      for (size_t i = 0; i < t.size(); ++i)
        if (t[i] == U'—' || t[i] == U'–') dollar_dash_positions.push_back(i);
    }
    if (date_dashes) {
      const auto dates = english_written_date_regex().finditer(t);
      for (size_t i = 1; i < dates.size(); ++i) {
        const auto between = t.substr(dates[i - 1].e, dates[i].s - dates[i - 1].e);
        Regex32::Match dash_match;
        if (R(R"(^[ \t]*—[ \t]*$)").search(between, 0, &dash_match))
          date_dash_positions.push_back(dates[i - 1].e + between.find(U'—'));
      }
    }
    if (unit_dashes) {
      for (const auto& m : R(R"([0-9][ \t]*(?:kg|km)[ \t]*[–—])", PCRE2_CASELESS).finditer(t))
        unit_dash_positions.push_back(m.e - 1);
    }
    t = R("[\u2014]").sub(t, U" ");
    t = R("(?<![\\d\\s])[\u2013](?![\\d\\s])").sub(t, U" ");
    const auto map_dashes = [&](const std::vector<size_t>& positions, std::vector<size_t>* result) {
      if (!result || positions.empty()) return;
      size_t removed = 0, dash_index = 0;
      for (size_t i = 0; i < t.size();) {
        if (t[i] != U' ' && t[i] != U'\t') { ++i; continue; }
        size_t end = i + 1;
        while (end < t.size() && (t[end] == U' ' || t[end] == U'\t')) ++end;
        while (dash_index < positions.size() && positions[dash_index] < i) ++dash_index;
        while (dash_index < positions.size() && positions[dash_index] < end) {
          if (t[positions[dash_index]] == U' ') result->push_back(i - removed);
          ++dash_index;
        }
        removed += end - i - 1;
        i = end;
      }
    };
    map_dashes(unit_dash_positions, unit_dashes);
    map_dashes(date_dash_positions, date_dashes);
    map_dashes(dollar_dash_positions, dollar_dashes);
    t = R("[ \\t]{2,}").sub(t, U" ");
    return t;
  }

  // ---------------------------------------------------------------- helpers
  U32 digits_spelled(const LangT& L, const U32& d) {
    std::vector<U32> w;
    for (char32_t c : d) w.push_back(L.digit(static_cast<int>(c - U'0')));
    return join(w, U", ");
  }
  U32 number_words(const LangT& L, U32 s) {
    if (!s.empty() && (s[0] == U'-' || s[0] == U'+')) return L.S(s[0] == U'-' ? "minus" : "plus") + U" " + number_words(L, s.substr(1));
    U32 n;
    for (char32_t c : s) if (c != U',') n.push_back(c);
    size_t dot = n.find(U'.');
    if (dot != U32::npos) return L.decimal(to_ll(n.substr(0, dot)), n.substr(dot + 1));
    return L.cardinal(to_ll(n));
  }
  bool keyword_before(const U32& text, size_t start, const std::set<U32>& kws, int window) {
    size_t a = start > 100 ? start - 100 : 0;
    U32 seg = text.substr(a, start - a);
    size_t cut = 0;  // re.split(r"[.!?;।॥\n]", ...)[-1]
    for (size_t i = 0; i < seg.size(); ++i)
      if (seg[i] == U'.' || seg[i] == U'!' || seg[i] == U'?' || seg[i] == U';' || seg[i] == 0x964 || seg[i] == 0x965 || seg[i] == U'\n') cut = i + 1;
    U32 before = replace(seg.substr(cut), U"\u200c", U"");
    before = lower(before);
    std::vector<U32> toks;  // re.findall(r"[\w#ऀ-෿']+", ...)
    for (size_t i = 0; i < before.size();) {
      auto ok = [](char32_t c) { return isword(c) || c == U'#' || c == U'\'' || (c >= 0x900 && c <= 0xDFF); };
      if (!ok(before[i])) { ++i; continue; }
      size_t j = i;
      while (j < before.size() && ok(before[j])) ++j;
      toks.push_back(before.substr(i, j - i));
      i = j;
    }
    int n = static_cast<int>(toks.size());
    for (int k = std::max(0, n - window); k < n; ++k)
      if (kws.count(strip_chars(toks[k], U"#'"))) return true;
    return false;
  }

  struct Span { int prio; size_t s, e; U32 rep; };

  void m_english_units(const LangT& L, const U32& text, const std::vector<size_t>& dashes, int prio, std::vector<Span>* out) {
    // Keep amounts within the exported cardinal table; don't take part of a larger number, identifier or range.
    const auto& units = R(R"((?<![\w.,+:/–—-])([1-9],[0-9]{3}|[1-9][0-9]{0,3}|0)(?:\.([0-9]{1,4}))?[ \t]*(kg|km)(?![\w/:\-–—]|\.\w))",
                          PCRE2_CASELESS);
    for (const auto& m : units.finditer(text)) {
      auto adjacent = [&](size_t lo, size_t hi) {
        for (size_t i = lo; i < hi; ++i) if (!isspace(text[i])) return false;
        return true;
      };
      auto before_dash = std::lower_bound(dashes.begin(), dashes.end(), m.s);
      if (before_dash != dashes.begin() && adjacent(*std::prev(before_dash), m.s)) continue;
      auto after_dash = std::lower_bound(dashes.begin(), dashes.end(), m.e);
      if (after_dash != dashes.end() && adjacent(m.e, *after_dash + 1)) continue;
      size_t after = m.e;
      while (after < text.size() && (text[after] == U' ' || text[after] == U'\t')) ++after;
      if (after < text.size() && (text[after] == U'-' || text[after] == U'–' || text[after] == U'—')) {
        ++after;
        while (after < text.size() && (text[after] == U' ' || text[after] == U'\t')) ++after;
        if (after < text.size() && text[after] >= U'0' && text[after] <= U'9') continue;
      }
      size_t before = m.s;
      while (before && isspace(text[before - 1])) --before;
      if (before && (text[before - 1] == U'-' || text[before - 1] == U'+' ||
                     text[before - 1] == U'\u2013' || text[before - 1] == U'\u2014')) continue;
      if (keyword_before(text, m.s, L.id_keywords, 3)) continue;
      U32 amount = m.group(text, 1), fraction = m.group(text, 2);
      if (!fraction.empty()) amount += U"." + fraction;
      U32 rep = number_words(L, amount);
      rep += lower(m.group(text, 3)) == U"kg" ? U" kilograms" : U" kilometers";
      out->push_back({prio, m.s, m.e, std::move(rep)});
    }
  }

  void m_english_dollars(const LangT& L, const U32& text, const std::vector<size_t>& erased_dashes,
                         int prio, std::vector<Span>* out) {
    if (text.find(U'$') == U32::npos) return;
    // This slice accepts ungrouped positive dollars and exactly two digits with 01–99 cents.
    const auto& amount = R(R"((?<!\S)\$([1-9][0-9]{0,3})\.(0[1-9]|[1-9][0-9])(?=$|[\s;!?)]|,(?![0-9])|\.(?![\w.])))");
    static const std::string endpoint = R"([+-]?[$£€₹¥]?[0-9]+(?:[.,][0-9]+)*)";
    static const std::string other_currency =
        R"((?:(?-i:[A-Z]{3})|CAD|AUD|NZD|HKD|SGD|TWD|BND|JMD|BSD|BBD|BMD|XCD|TTD|FJD|GYD|LRD|NAD|SBD|SRD|ZWL|MXN|ARS|CLP|COP|UYU|GBP|EUR|INR|JPY|CNY|CHF))";
    static const std::string money = R"(\$[0-9]+\.[0-9]{2})";
    const auto& range = R(R"((?=((?<![\w.]))" + endpoint +
                          R"((?:\s*[-–—]\s*|\s+(?:to|through|until)\s+))" + endpoint + "))",
                          PCRE2_CASELESS);
    const auto& qualified = R(R"((?=((?<!\w)(?:)" + other_currency + R"(\s+)" + money + "|" +
                              money + R"(\s+)" + other_currency + "|" +
                              money + R"(\s+[a-z]+\s+dollars?)(?!\w))))", PCRE2_CASELESS);
    const auto ranges = range.finditer(text);
    const auto qualifiers = qualified.finditer(text);
    size_t range_index = 0, qualifier_index = 0;
    const auto touches = [](const auto& spans, size_t& index, const Regex32::Match& match) {
      while (index < spans.size() && spans[index].g[1].second <= static_cast<long>(match.s)) ++index;
      return index < spans.size() && spans[index].s < match.e;
    };
    for (const auto& m : amount.finditer(text)) {
      if (touches(ranges, range_index, m) || touches(qualifiers, qualifier_index, m) ||
          keyword_before(text, m.s, L.id_keywords, 3)) continue;
      size_t left = m.s, right = m.e;
      while (left && (text[left - 1] == U' ' || text[left - 1] == U'\t')) --left;
      while (right < text.size() && (text[right] == U' ' || text[right] == U'\t')) ++right;
      const auto is_marker = [](char32_t c) {
        return c == U'+' || c == U'-' || c == U'–' || c == U'—' || c == U'$' ||
               c == U'£' || c == U'€' || c == U'₹' || c == U'¥';
      };
      if ((left && is_marker(text[left - 1])) || (right < text.size() && is_marker(text[right]))) continue;
      const auto dash = std::lower_bound(erased_dashes.begin(), erased_dashes.end(), left);
      if (dash != erased_dashes.end() && *dash < right) continue;
      const long long dollars = to_ll(m.group(text, 1));
      const long long cents = to_ll(m.group(text, 2));
      U32 spoken = L.cardinal(dollars) + (dollars == 1 ? U" dollar " : U" dollars ");
      spoken += L.cardinal(cents) + (cents == 1 ? U" cent" : U" cents");
      out->push_back({prio, m.s, m.e, std::move(spoken)});
    }
  }

  void m_english_clock(const LangT& L, const U32& text, int prio, std::vector<Span>* out) {
    const auto& clock = R(
        R"((?<![\w:/+–-])(?<![0-9][.,])(0?[1-9]|1[0-2]):([0-5][0-9])\s*([ap])(?:m|\.m\.)(?!\w|[./:]\w))",
        PCRE2_CASELESS);
    const auto clocks = clock.finditer(text);
    if (clocks.empty()) return;

    // The lookahead finds overlapping ranges. Preclean can turn an em dash into whitespace.
    static const std::string endpoint =
        R"([0-9]{1,2}(?:[:.][0-9]{2}(?:\s*(?:[ap]m|[ap]\.m\.))?|\s*(?:[ap]m|[ap]\.m\.)))";
    const auto& range = R("(?=((?<![\\w:])" + endpoint +
                          R"((?:\s*(?:[-–—]|\bto\b)\s*|\s+))" + endpoint + R"((?!\w))))",
                          PCRE2_CASELESS);
    const auto ranges = range.finditer(text);
    size_t next_range = 0;
    for (const auto& m : clocks) {
      while (next_range < ranges.size() && ranges[next_range].g[1].second <= static_cast<long>(m.s)) ++next_range;
      if (next_range < ranges.size() && ranges[next_range].s < m.e) continue;

      U32 rep = L.cardinal(to_ll(m.group(text, 1)));
      const auto minutes = to_ll(m.group(text, 2));
      if (minutes) rep += U" " + L.cardinal(minutes);
      rep += lower(m.group(text, 3)) == U"a" ? U" a m" : U" p m";
      out->push_back({prio, m.s, m.e, rep});
    }
  }

  U32 english_ordinal(const LangT& L, long long n) {
    static const std::map<long long, U32> irregular = {
        {1, U"first"}, {2, U"second"}, {3, U"third"}, {5, U"fifth"},
        {8, U"eighth"}, {9, U"ninth"}, {12, U"twelfth"}};
    if (n >= 100) {
      const long long scale = n >= 1000 ? 1000 : 100;
      const U32& scale_word = scale == 1000 ? L.thousand : L.hundred;
      U32 head = L.cardinal(n / scale) + U" " + scale_word;
      const long long rest = n % scale;
      return rest ? head + U" " + english_ordinal(L, rest) : head + U"th";
    }
    if (const auto it = irregular.find(n); it != irregular.end()) return it->second;
    if (const auto tail = irregular.find(n % 10); n >= 20 && tail != irregular.end())
      return L.cardinal(n - n % 10) + U" " + tail->second;
    U32 word = L.cardinal(n);
    if (!word.empty() && word.back() == U'y') return word.substr(0, word.size() - 1) + U"ieth";
    return word + U"th";
  }

  void m_english_ordinal(const LangT& L, const U32& text, int prio, std::vector<Span>* out) {
    // Read standalone ordinals within the existing cardinal table, leaving grouped and decimal numbers intact.
    const auto& pattern = R("(?<!\\d[.,])\\b(\\d{1,4})-?(?:st|nd|rd|th)(?![A-Za-z0-9])", PCRE2_CASELESS);
    for (const auto& m : pattern.finditer(text))
      out->push_back({prio, m.s, m.e, english_ordinal(L, to_ll(m.group(text, 1)))});
  }

  static const std::vector<U32>& english_months() {
    static const std::vector<U32> names = {
        U"january", U"february", U"march", U"april", U"may", U"june",
        U"july", U"august", U"september", U"october", U"november", U"december"};
    return names;
  }

  static bool valid_date(long long day, size_t month, long long year) {
    static const int month_days[] = {31, 28, 31, 30, 31, 30, 31, 31, 30, 31, 30, 31};
    const bool leap = year % 4 == 0 && (year % 100 != 0 || year % 400 == 0);
    return year != 0 && day >= 1 && day <= month_days[month] + (month == 1 && leap ? 1 : 0);
  }

  static U32 english_date_words(const LangT& L, long long day, size_t month, long long year) {
    U32 title_month = english_months()[month];
    title_month[0] -= U'a' - U'A';
    return L.cardinal(day) + U" " + title_month + U" " + L.cardinal(year);
  }

  static bool date_touches_dash(const U32& text, const Regex32::Match& date, const std::vector<size_t>& removed_dashes) {
    // PCRE2 UCP \s uses Unicode White_Space; Python's isspace additionally
    // recognizes U+001C..U+001F, which remain valid for recorded-marker checks.
    const auto regex_space = [](char32_t c) { return isspace(c) && !(c >= 0x1c && c <= 0x1f); };
    const auto is_dash = [](char32_t c) { return c == U'–' || c == U'—' || c == U'-'; };
    size_t left = date.s, right = date.e;
    while (left && regex_space(text[left - 1])) --left;
    while (right < text.size() && regex_space(text[right])) ++right;
    if ((left && is_dash(text[left - 1])) || (right < text.size() && is_dash(text[right]))) return true;
    left = date.s; right = date.e;
    while (left && isspace(text[left - 1])) --left;
    while (right < text.size() && isspace(text[right])) ++right;
    const auto marker = std::lower_bound(removed_dashes.begin(), removed_dashes.end(), left);
    return marker != removed_dashes.end() && *marker < right;
  }

  void m_english_written_date(const LangT& L, const U32& text, const std::vector<size_t>& date_dashes,
                             int prio, std::vector<Span>* out) {
    const auto& months = english_months();
    const auto& date = english_written_date_regex();
    for (const auto& m : date.finditer(text)) {
      const bool month_first = !m.group(text, 1).empty();
      const U32 month_name = lower(m.group(text, month_first ? 1 : 5));
      const long long day = to_ll(m.group(text, month_first ? 2 : 4));
      const long long year = to_ll(m.group(text, month_first ? 3 : 6));
      const auto month = std::find(months.begin(), months.end(), month_name);
      if (month == months.end()) continue;
      const size_t month_index = static_cast<size_t>(month - months.begin());
      if (!valid_date(day, month_index, year) || date_touches_dash(text, m, date_dashes)) continue;
      out->push_back({prio, m.s, m.e, english_date_words(L, day, month_index, year)});
    }
  }

  U32 expand_english_slash_dates(const LangT& L, const U32& text) {
    // Check boundaries before preclean can turn path separators and em dashes into spaces.
    const auto& date = R(R"((?<!\S)(1[3-9]|2[0-9]|3[01])/(0[1-9]|1[0-2])/([0-9]{4})(?=\s|$|[.,!?;)\]]+(?:\s|$)))");
    const auto dates = date.finditer(text);
    if (dates.empty()) return text;

    // Include wrapped, ambiguous and written endpoints when detecting a prose range.
    const auto& slash = R(R"((?<![\w/\\.:@+-])[0-9]{1,2}/[0-9]{1,2}/[0-9]{4}(?=\s|$|[.,!?;)\]}>"'”’»]+(?:\s|$)))");
    auto endpoints = slash.finditer(text);
    const auto written = english_written_date_regex().finditer(text);
    endpoints.insert(endpoints.end(), written.begin(), written.end());
    std::sort(endpoints.begin(), endpoints.end(), [](const auto& a, const auto& b) { return a.s < b.s; });
    static const U32 close_wrappers = U")]}>\"'”’»";
    static const U32 open_wrappers = U"([{<\"'“‘«";
    std::vector<std::pair<size_t, size_t>> ranges;
    for (size_t i = 1; i < endpoints.size(); ++i) {
      const auto& left = endpoints[i - 1];
      const auto& right = endpoints[i];
      if (left.e >= right.s) continue;
      auto joiner = strip(text.substr(left.e, right.s - left.e));
      while (!joiner.empty() && close_wrappers.find(joiner.front()) != U32::npos) joiner = strip(joiner.substr(1));
      while (!joiner.empty() && open_wrappers.find(joiner.back()) != U32::npos) joiner = strip(joiner.substr(0, joiner.size() - 1));
      joiner = lower(joiner);
      if (joiner == U"to" || joiner == U"through" || joiner == U"until" ||
          joiner == U"-" || joiner == U"–" || joiner == U"—") ranges.emplace_back(left.s, right.e);
    }
    const std::vector<size_t> removed_dashes;
    U32 out;
    size_t pos = 0, next_range = 0;
    for (const auto& m : dates) {
      const long long day = to_ll(m.group(text, 1));
      const size_t month = static_cast<size_t>(to_ll(m.group(text, 2)) - 1);
      const long long year = to_ll(m.group(text, 3));
      if (!valid_date(day, month, year) || date_touches_dash(text, m, removed_dashes)) continue;
      while (next_range < ranges.size() && ranges[next_range].second <= m.s) ++next_range;
      if (next_range < ranges.size() && ranges[next_range].first < m.e) continue;
      out.append(text, pos, m.s - pos);
      out += english_date_words(L, day, month, year);
      pos = m.e;
    }
    out.append(text, pos, U32::npos);
    return out;
  }

  void m_int(const LangT& L, const U32& text, int prio, std::vector<Span>* out) {
    for (auto& m : R("\\b\\d{1,3}(?:,\\d{2,3})+\\b|\\b\\d+\\b").finditer(text)) {
      U32 g = text.substr(m.s, m.e - m.s), digits;
      for (char32_t c : g) if (c != U',') digits.push_back(c);
      U32 after = lower(strip(text.substr(m.e, 30)));
      auto fw = split_ws(after);
      bool street = false;
      for (size_t k = 0; k < fw.size() && k < 2; ++k) street |= street_words.count(strip_chars(fw[k], U".,")) > 0;
      if (digits.size() == 4 && digits[0] != U'0' && street) { out->push_back({prio, m.s, m.e, L.yr(to_ll(digits))}); continue; }
      if (digits[0] == U'0' && digits.size() > 1) { out->push_back({prio, m.s, m.e, digits_spelled(L, digits)}); continue; }
      out->push_back({prio, m.s, m.e, L.cardinal(to_ll(digits))});
    }
  }
  void m_year(const LangT& L, const U32& text, int prio, std::vector<Span>* out) {
    std::set<U32> yw = {U"year", U"in", U"since", U"by", U"from", U"\u0938\u093e\u0932", U"\u0935\u0930\u094d\u0937"};
    for (auto& w : L.year_words) yw.insert(lower(w));
    static const std::set<U32> followers = {U"\u092e\u0947\u0902", U"\u0938\u0947", U"\u0924\u0915", U"\u0aae\u0abe\u0a82",
                                            U"\u092e\u0927\u094d\u092f\u0947", U"\u0a35\u0a3f\u0a71\u0a1a", U"\u0a24\u0a4b\u0a02"};
    for (auto& m : R("\\b(1[5-9]\\d{2}|20\\d{2})\\b").finditer(text)) {
      long long y = to_ll(text.substr(m.s, m.e - m.s));
      bool ctx = keyword_before(text, m.s, yw, 2);
      U32 after = text.substr(m.e, 20);
      Regex32::Match mm;
      bool suffixed = R("^-?(?![\u0964\u0965])[\u0900-\u0DFF]").search(after, 0, &mm, true);
      U32 sa = strip(after);
      U32 next_tok = sa.empty() ? U32() : split_ws(sa)[0];
      bool follower = followers.count(next_tok) > 0;
      for (auto& w : L.year_words) if (!w.empty() && starts_with(next_tok, w)) follower = true;
      if (ctx || suffixed || follower) out->push_back({prio, m.s, m.e, L.yr(y)});
    }
  }
  // Normalizer._m_roman: Roman numerals after a label-ish word (World War II, Part IV)
  void m_roman(const LangT& L, const U32& text, int prio, std::vector<Span>* out) {
    for (auto& m : R("\\b(?=[IVXLCDM]{2,7}\\b)M{0,3}(?:CM|CD|D?C{0,3})(?:XC|XL|L?X{0,3})(?:IX|IV|V?I{0,3})\\b").finditer(text)) {
      if (m.e == m.s) continue;
      if (!keyword_before(text, m.s, L.roman_ctx, 2)) continue;
      auto val = [](char32_t c) {
        switch (c) { case U'I': return 1; case U'V': return 5; case U'X': return 10; case U'L': return 50;
                     case U'C': return 100; case U'D': return 500; default: return 1000; }
      };
      long long total = 0;
      for (size_t i = m.s; i < m.e; ++i) {
        int v = val(text[i]);
        if (i + 1 < m.e && val(text[i + 1]) > v) total -= v; else total += v;
      }
      out->push_back({prio, m.s, m.e, L.cardinal(total)});
    }
  }
  void m_decimal(const LangT& L, const U32& text, int prio, std::vector<Span>* out) {
    for (auto& m : R("(?<![\\d.])(\\d{1,3}(?:,\\d{2,3})+|\\d+)\\.(\\d+)(?!\\.?\\d)").finditer(text)) {
      U32 ip = m.group(text, 1), n;
      for (char32_t c : ip) if (c != U',') n.push_back(c);
      out->push_back({prio, m.s, m.e, L.decimal(to_ll(n), m.group(text, 2))});
    }
  }
  void m_num_range(const LangT& L, const U32& text, int prio, std::vector<Span>* out) {
    for (auto& m : R("(\\d+(?:\\.\\d+)?)\\s*[\u2013]\\s*(\\d+(?:\\.\\d+)?)").finditer(text))
      out->push_back({prio, m.s, m.e, L.fmt_range(number_words(L, m.group(text, 1)), number_words(L, m.group(text, 2)))});
    for (auto& m : R("\\b(\\d{1,3})-(\\d{1,3})\\b").finditer(text)) {
      if (keyword_before(text, m.s, L.id_keywords, 3)) continue;
      long long a = to_ll(m.group(text, 1)), b = to_ll(m.group(text, 2));
      if (a == b) { out->push_back({prio, m.s, m.e, L.cardinal(a) + U" " + L.cardinal(b)}); continue; }
      if (a > b) {
        Regex32::Match mm;
        if (R("\\s+(?:days?|months?|years?|hours?|minutes?)\\b", nullptr_err(), PCRE2_CASELESS).search(text.substr(m.e), 0, &mm, true))
          out->push_back({prio, m.s, m.e, L.fmt_range(L.cardinal(a), L.cardinal(b))});
        else
          out->push_back({prio, m.s, m.e, L.cardinal(a) + U" " + L.cardinal(b)});
        continue;
      }
      out->push_back({prio, m.s, m.e, L.fmt_range(L.cardinal(a), L.cardinal(b))});
    }
  }
  std::string* nullptr_err() { return &err; }
  const Regex32& R(const std::string& p, std::string*, uint32_t flags) { return R(p, flags); }

  // Tamil.attach_postposition (indic_languages.py:1339)
  bool attach_ta(const U32& rep, const U32& tok, U32* out) {
    U32 t = tok;
    while (!t.empty() && t[0] == U'-') t.erase(0, 1);
    size_t sp = rep.rfind(U' ');
    U32 last = sp == U32::npos ? rep : rep.substr(sp + 1);
    U32 base = rep.substr(0, rep.size() - last.size());
    static const std::map<U32, U32> num_obl = {
        {U"\u0b92\u0ba9\u0bcd\u0bb1\u0bc1", U"\u0b92\u0ba9\u0bcd\u0bb1"}, {U"\u0b87\u0bb0\u0ba3\u0bcd\u0b9f\u0bc1", U"\u0b87\u0bb0\u0ba3\u0bcd\u0b9f"},
        {U"\u0bae\u0bc2\u0ba9\u0bcd\u0bb1\u0bc1", U"\u0bae\u0bc2\u0ba9\u0bcd\u0bb1"}, {U"\u0ba8\u0bbe\u0ba9\u0bcd\u0b95\u0bc1", U"\u0ba8\u0bbe\u0ba9\u0bcd\u0b95"},
        {U"\u0b90\u0ba8\u0bcd\u0ba4\u0bc1", U"\u0b90\u0ba8\u0bcd\u0ba4"}, {U"\u0b86\u0bb1\u0bc1", U"\u0b86\u0bb1"}, {U"\u0b8f\u0bb4\u0bc1", U"\u0b8f\u0bb4"},
        {U"\u0b8e\u0b9f\u0bcd\u0b9f\u0bc1", U"\u0b8e\u0b9f\u0bcd\u0b9f"}, {U"\u0b92\u0ba9\u0bcd\u0baa\u0ba4\u0bc1", U"\u0b92\u0ba9\u0bcd\u0baa\u0ba4"},
        {U"\u0baa\u0ba4\u0bcd\u0ba4\u0bc1", U"\u0baa\u0ba4\u0bcd\u0ba4"}, {U"\u0baa\u0bc2\u0b9c\u0bcd\u0b9c\u0bbf\u0baf\u0bae\u0bcd", U"\u0baa\u0bc2\u0b9c\u0bcd\u0b9c\u0bbf\u0baf\u0ba4\u0bcd\u0ba4"}};
    static const std::set<U32> nouns = {U"\u0bb0\u0bc2\u0baa\u0bbe\u0baf\u0bcd", U"\u0b9f\u0bbe\u0bb2\u0bb0\u0bcd", U"\u0b9a\u0ba4\u0bb5\u0bc0\u0ba4\u0bae\u0bcd",
                                        U"\u0bae\u0ba3\u0bbf", U"\u0ba8\u0bbf\u0bae\u0bbf\u0b9f\u0bae\u0bcd", U"\u0bb5\u0bbf\u0ba8\u0bbe\u0b9f\u0bbf",
                                        U"\u0b95\u0bbf\u0bb2\u0bcb\u0bae\u0bc0\u0b9f\u0bcd\u0b9f\u0bb0\u0bcd", U"\u0b95\u0bbf\u0bb2\u0bcb", U"\u0bae\u0bc0\u0b9f\u0bcd\u0b9f\u0bb0\u0bcd",
                                        U"\u0bb2\u0bbf\u0b9f\u0bcd\u0b9f\u0bb0\u0bcd", U"\u0b95\u0bbf\u0bb0\u0bbe\u0bae\u0bcd", U"\u0b9f\u0bbf\u0b95\u0bbf\u0bb0\u0bbf",
                                        U"\u0bae\u0bc8\u0bb2\u0bcd"};
    const U32 IL = U"\u0b87\u0bb2\u0bcd", L_ = U"\u0bb2\u0bcd", KKU = U"\u0b95\u0bcd\u0b95\u0bc1", KU = U"\u0b95\u0bc1",
              ILIRUNDHU = U"\u0b87\u0bb2\u0bbf\u0bb0\u0bc1\u0ba8\u0bcd\u0ba4\u0bc1", LIRUNDHU = U"\u0bb2\u0bcd\u0b87\u0bb0\u0bc1\u0ba8\u0bcd\u0ba4\u0bc1";
    auto it = num_obl.find(last);
    if (it != num_obl.end()) {
      if (t == IL || t == L_) { *out = base + it->second + U"\u0bbf\u0bb2\u0bcd"; return true; }
      if (t == KKU || t == KU) { *out = base + it->second + U"\u0bbf\u0bb1\u0bcd\u0b95\u0bc1"; return true; }
      if (t == ILIRUNDHU || t == LIRUNDHU) { *out = base + it->second + U"\u0bbf\u0bb2\u0bbf\u0bb0\u0bc1\u0ba8\u0bcd\u0ba4\u0bc1"; return true; }
      return false;
    }
    if (!nouns.count(last)) return false;
    if (t == KKU || t == KU) {
      if (last == U"\u0ba8\u0bbf\u0bae\u0bbf\u0b9f\u0bae\u0bcd") { *out = base + U"\u0ba8\u0bbf\u0bae\u0bbf\u0b9f\u0ba4\u0bcd\u0ba4\u0bbf\u0bb1\u0bcd\u0b95\u0bc1"; return true; }
      if (last == U"\u0b9a\u0ba4\u0bb5\u0bc0\u0ba4\u0bae\u0bcd") { *out = base + U"\u0b9a\u0ba4\u0bb5\u0bc0\u0ba4\u0ba4\u0bcd\u0ba4\u0bbf\u0bb1\u0bcd\u0b95\u0bc1"; return true; }
      *out = base + last + KKU;
      return true;
    }
    if (t == IL || t == L_ || t == ILIRUNDHU || t == LIRUNDHU) {
      if (ends_with(last, U"\u0bae\u0bcd")) { *out = base + last.substr(0, last.size() - 2) + U"\u0ba4\u0bcd\u0ba4\u0bbf\u0bb2\u0bcd"; return true; }
      *out = base + last + IL;
      return true;
    }
    return false;
  }

  // ---------------------------------------------------------------- Normalizer._final_sweep / _digit_fallback
  U32 final_sweep(const LangT& L, U32 t) {
    t = R("<=|\u2264").sub(t, U" less than or equal to ");
    t = R(">=|\u2265").sub(t, U" greater than or equal to ");
    t = R("\u00b0\\s*C\\b").sub(t, U" " + L.S("celsius") + U" ");
    t = R("\u00b0\\s*F\\b").sub(t, U" " + L.S("fahrenheit") + U" ");
    t = replace(t, U"\u00b0", U" " + L.S("degree") + U" ");
    const std::pair<const char32_t*, const char*> rep[] = {
        {U"%", "percent"}, {U"@", "at"}, {U"&", "amp"}, {U"=", "equals"}, {U"+", "plus"}, {U"\u00d7", "times"},
        {U"\u00f7", "divide"}, {U"\u00b1", "plus_minus"}, {U"\u221a", "sqrt"}, {U"_", "underscore"}, {U"#", "hash"}};
    for (auto& r : rep) t = replace(t, r.first, U" " + L.S(r.second) + U" ");
    t = replace(replace(t, U"<", U" " + L.S("lt") + U" "), U">", U" " + L.S("gt") + U" ");
    t = R("[\\^*]").sub(t, U" ");
    t = R("\\s*/\\s*").sub(t, U" ");
    t = R("\\s*:\\s*").sub(t, U", ");
    t = R("[\u20b9$\u20ac\u00a3](?!\\s?\\d)").sub(t, U" ");
    t = R("[\u2013\u2014]").sub(t, U" ");
    return t;
  }
  U32 digit_fallback(const LangT& L, const U32& t) {
    return R("\\d+").sub_fn(t, [&](const U32& s, const Regex32::Match& m) {
      U32 d = s.substr(m.s, m.e - m.s);
      if (d.size() >= 7 || d[0] == U'0') return digits_spelled(L, d);
      return L.cardinal(to_ll(d));
    });
  }

  // ---------------------------------------------------------------- Normalizer.normalize
  U32 normalize(const LangT& L, const U32& text0) {
    std::vector<size_t> unit_dashes, date_dashes, dollar_dashes;
    U32 text = replace(ascii_digits(text0), U"\u2212", U"-");
    text.erase(std::remove_if(text.begin(), text.end(), [](char32_t c) {
      return c == 0x200B || c == 0x200E || c == 0x200F || c == 0xFEFF;
    }), text.end());
    if (L.code == "en" && text.find(U'/') != U32::npos) text = expand_english_slash_dates(L, text);
    text = preclean(L, std::move(text), L.code == "en" ? &unit_dashes : nullptr,
                    L.code == "en" ? &date_dashes : nullptr, L.code == "en" ? &dollar_dashes : nullptr);
    std::vector<Span> ms;
    // _gather priorities (normalize.py:734): only the ported matchers fire; their priority numbers are kept
    if (L.code == "en") {
      m_english_clock(L, text, 7, &ms);
      m_english_units(L, text, unit_dashes, 15, &ms);
      m_english_dollars(L, text, dollar_dashes, 18, &ms);
      m_english_written_date(L, text, date_dashes, 19, &ms);
      m_english_ordinal(L, text, 20, &ms);
    }
    m_num_range(L, text, 25, &ms);
    m_roman(L, text, 27, &ms);
    m_year(L, text, 36, &ms);
    m_decimal(L, text, 39, &ms);
    m_int(L, text, 40, &ms);
    std::stable_sort(ms.begin(), ms.end(), [](const Span& a, const Span& b) {
      if (a.prio != b.prio) return a.prio < b.prio;
      if (a.s != b.s) return a.s < b.s;
      return (a.e - a.s) > (b.e - b.s);
    });
    std::vector<std::pair<size_t, size_t>> taken;
    std::vector<Span> acc;
    for (auto& m : ms) {
      bool clash = false;
      for (auto& t : taken) if (!(m.e <= t.first || m.s >= t.second)) { clash = true; break; }
      if (clash) continue;
      taken.push_back({m.s, m.e});
      acc.push_back(m);
    }
    std::sort(acc.begin(), acc.end(), [](const Span& a, const Span& b) { return a.s < b.s; });
    U32 out;
    size_t pos = 0;
    for (auto& a : acc) {
      out.append(text, pos, a.s - pos);
      pos = a.e;
      U32 rep = a.rep;
      for (;;) {
        Regex32::Match nm;
        if (!R("[ \\t]*-?([^\\s\\d,\u0964.!?;:()\\-\u2014\u2013]{1,14})").search(text.substr(pos), 0, &nm, true)) break;
        if (pos + nm.e < text.size() && text[pos + nm.e] == U'.') break;
        U32 merged;
        bool ok = L.code == "ta" && attach_ta(rep, nm.group(text.substr(pos), 1), &merged);
        if (!ok) break;
        rep = merged;
        pos += nm.e;
      }
      out += rep;
    }
    out.append(text, pos, U32::npos);
    U32 r = final_sweep(L, out);
    r = digit_fallback(L, r);
    r = R("(?<=[A-Za-z])(?=[\u0900-\u0DFF])").sub(r, U" ");
    r = R("\\s+([,\u0964.!?;])").sub(r, U"\\1");
    r = R(",\\s*([\u0964.!?;,])").sub(r, U"\\1");
    r = R(",(?=\\S)").sub(r, U", ");
    r = R("\\s{2,}").sub(r, U" ");
    r = R("\\s+\u2019").sub(r, U"\u2019");
    if (ends_with(rstrip(r), U",")) r = R("[,\\s]+$").sub(r, U".");
    if (L.code == "hi") r = hindi_nukta_fold(r);
    return strip(r);
  }
};

MayaNormalizer::MayaNormalizer() : impl_(new MayaImpl) {}
MayaNormalizer::~MayaNormalizer() { delete impl_; }

bool MayaNormalizer::init(const std::string& dir, std::string* err) {
  impl_->dir = dir;
  std::ifstream f(dir + "/maya_tables_common.json", std::ios::binary);
  if (!f) { *err = "missing " + dir + "/maya_tables_common.json"; return false; }
  std::stringstream ss;
  ss << f.rdbuf();
  auto j = nlohmann::ordered_json::parse(ss.str(), nullptr, false);
  if (j.is_discarded()) { *err = "bad maya_tables_common.json"; return false; }
  for (auto& w : j["street_words"]) impl_->street_words.insert(from_utf8(w.get<std::string>()));
  for (auto& w : j["id_keywords_en"]) impl_->id_en.insert(from_utf8(w.get<std::string>()));
  for (auto& w : j["otp_words"]) impl_->id_en.insert(from_utf8(w.get<std::string>()));
  for (auto& w : j["label_words_en"]) impl_->label_en.insert(from_utf8(w.get<std::string>()));
  impl_->emoji.reset(new Regex32(j["emoji_re"].get<std::string>(), err));
  return impl_->emoji->ok();
}

// one language's tables, on first use (maya_tables_<code>.json)
bool MayaImpl::load_lang(const std::string& code, std::string* err) {
  std::ifstream f(dir + "/maya_tables_" + code + ".json", std::ios::binary);
  if (!f) { *err = "missing maya_tables_" + code + ".json"; return false; }
  std::stringstream ss;
  ss << f.rdbuf();
  auto d = nlohmann::ordered_json::parse(ss.str(), nullptr, false);
  if (d.is_discarded()) { *err = "bad maya_tables_" + code + ".json"; return false; }
  LangT& L = langs[code];
  L.code = d["code"].get<std::string>();
  for (auto& s : d["card"]) L.card.push_back(from_utf8(s.get<std::string>()));
  for (auto& s : d["ones"]) L.ones.push_back(from_utf8(s.get<std::string>()));
  for (auto it = d["year"].begin(); it != d["year"].end(); ++it) L.year[std::stoi(it.key())] = from_utf8(it.value().get<std::string>());
  L.hundred = from_utf8(d["hundred"].get<std::string>());
  L.thousand = from_utf8(d["thousand"].get<std::string>());
  L.lakh = from_utf8(d["lakh"].get<std::string>());
  L.crore = from_utf8(d["crore"].get<std::string>());
  L.number_word = from_utf8(d["number_word"].get<std::string>());
  L.range = from_utf8(d["range"].get<std::string>());
  for (auto it = d["sym"].begin(); it != d["sym"].end(); ++it) L.sym[it.key()] = from_utf8(it.value().get<std::string>());
  for (auto it = d["letters"].begin(); it != d["letters"].end(); ++it) L.letters[from_utf8(it.key())] = from_utf8(it.value().get<std::string>());
  for (auto& w : d["year_words"]) L.year_words.push_back(from_utf8(w.get<std::string>()));
  L.id_keywords = id_en;
  for (auto& w : d["id_keywords"]) L.id_keywords.insert(lower(from_utf8(w.get<std::string>())));
  L.roman_ctx = label_en;
  for (auto& w : d["label_words"]) L.roman_ctx.insert(lower(from_utf8(w.get<std::string>())));
  for (const char32_t* w : {U"war", U"vol", U"part", U"act", U"book", U"youdh", U"\u092f\u0941\u0926\u094d\u0927",
                            U"\u0905\u0927\u094d\u092f\u093e\u092f", U"\u0915\u0915\u094d\u0937\u093e",
                            U"\u092d\u093e\u0917", U"\u0916\u0902\u0921"})
    L.roman_ctx.insert(w);
  for (auto it = d["abbrev_units"].begin(); it != d["abbrev_units"].end(); ++it) {
    L.abbrev.push_back({from_utf8(it.key()), from_utf8(it.value().get<std::string>())});
    L.abbrev_re.emplace_back(new Regex32("(?<![\\w-])" + it.key() + "(?:\\.(?=\\s+\\S))?(?![\\w-])", err, PCRE2_CASELESS));
    if (!L.abbrev_re.back()->ok()) return false;
  }
  return true;
}

U32 MayaNormalizer::tn(const U32& text, const std::string& lang) const {
  if (std::find(kLangs.begin(), kLangs.end(), lang) == kLangs.end())
    return text;  // unknown code: the reference raises -> the piece is kept as written
  std::lock_guard<std::mutex> lk(impl_->mu);
  auto it = impl_->langs.find(lang);
  if (it == impl_->langs.end()) {
    std::string err;
    if (!impl_->load_lang(lang, &err)) return text;
    it = impl_->langs.find(lang);
  }
  return impl_->normalize(it->second, text);
}

U32 MayaNormalizer::normalise_text(const U32& text, const std::string& lang) const {
  std::vector<U32> segs = split_tags(text);
  U32 out;
  for (size_t i = 0; i < segs.size(); ++i) {
    const U32& seg = segs[i];
    if (seg.empty() || is_tag(seg)) { out += seg; continue; }
    U32 s2 = tn(caps_fold(seg), lang);
    size_t lead = 0;
    while (lead < seg.size() && isspace(seg[lead])) ++lead;
    size_t tr = seg.size();
    while (tr > lead && isspace(seg[tr - 1])) --tr;
    out += seg.substr(0, lead) + strip(s2) + seg.substr(tr);
  }
  return strip(collapse_ws_runs(out));
}

}  // namespace mfe

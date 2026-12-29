// misaki_en.cc: misaki 0.9.4 en.G2P, line-by-line port (see misaki_en.h).
#include "misaki_en.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <chrono>
#include <fstream>
#include <map>
#include <set>
#include <sstream>

#include "nlohmann/json.hpp"
#include "regex32.h"
#include "spacy_en.h"

namespace mfe {

namespace {

const char32_t PRIMARY = 0x2C8, SECONDARY = 0x2CC;
const U32 STRESSES = U"\u02CC\u02C8";
const U32 VOWELS = U"AIOQWYaiu\u00E6\u0251\u0252\u0254\u0259\u025B\u025C\u026A\u028A\u028C\u1D7B";
const U32 CONSONANTS = U"bdfhjklmnpstvwz\u00F0\u014B\u0261\u0279\u027E\u0283\u0292\u02A4\u02A7\u03B8";
const U32 DIPHTHONGS = U"AIOQWY\u02A4\u02A7";
const U32 US_TAUS = U"AIOWYiu\u00E6\u0251\u0259\u025B\u026A\u0279\u028A\u028C";
const U32 PUNCTS = U";:,.!?\u2014\u2026\"\u201C\u201D";
const U32 NON_QUOTE_PUNCTS = U";:,.!?\u2014\u2026";
const U32 SUBTOKEN_JUNKS = U"',-._\u2018\u2019/";
const U32 UNK = U"\u2753";

bool has(const U32& set, char32_t c) { return set.find(c) != U32::npos; }
bool any_of_set(const U32& s, const U32& set) {
  for (char32_t c : s) if (has(set, c)) return true;
  return false;
}
bool lexicon_ord(char32_t c) { return c == 39 || c == 45 || (c >= 65 && c <= 90) || (c >= 97 && c <= 122); }
bool all_lexicon_ords(const U32& w) {
  for (char32_t c : w) if (!lexicon_ord(c)) return false;
  return true;
}
bool is_digit_str(const U32& t) {  // re.match(r'^[0-9]+$', text)
  if (t.empty()) return false;
  size_t n = t.size();
  if (t.back() == U'\n') --n;  // '$' also matches before a final newline
  if (n == 0) return false;
  for (size_t i = 0; i < n; ++i) if (t[i] < U'0' || t[i] > U'9') return false;
  return true;
}
bool tag_starts(const std::string& tag, const char* p) { return tag.rfind(p, 0) == 0; }

using Stress = std::optional<double>;
using OptU = std::optional<U32>;

struct Ctx {
  std::optional<bool> future_vowel;  // None / False / True
  bool future_to = false;
};

struct MTok {
  U32 text;
  std::string tag;
  U32 whitespace;
  OptU phonemes;
  // underscore
  bool is_head = true;
  OptU alias;
  Stress stress;
  OptU currency;
  U32 num_flags;
  bool prespace = false;
  std::optional<int> rating;
};

U32 restress(const U32& ps) {
  // move each stress mark to just before the first vowel at or after it
  std::vector<std::pair<double, char32_t>> ips;
  for (size_t i = 0; i < ps.size(); ++i) ips.push_back({static_cast<double>(i), ps[i]});
  for (size_t i = 0; i < ps.size(); ++i) {
    if (!has(STRESSES, ps[i])) continue;
    size_t j = i;
    while (j < ps.size() && !has(VOWELS, ps[j])) ++j;
    if (j < ps.size()) ips[i].first = static_cast<double>(j) - 0.5;
  }
  std::stable_sort(ips.begin(), ips.end());
  U32 o;
  for (auto& p : ips) o.push_back(p.second);
  return o;
}

OptU apply_stress(const OptU& ps0, Stress stress) {
  if (!stress) return ps0;
  if (!ps0) return ps0;  // the reference raises here (None.replace); never reached on the corpus
  const U32& ps = *ps0;
  double s = *stress;
  bool hasP = ps.find(PRIMARY) != U32::npos, hasS = ps.find(SECONDARY) != U32::npos;
  if (s < -1) {
    U32 o;
    for (char32_t c : ps) if (c != PRIMARY && c != SECONDARY) o.push_back(c);
    return o;
  } else if (s == -1 || ((s == 0 || s == -0.5) && hasP)) {
    U32 o;
    for (char32_t c : ps) { if (c == SECONDARY) continue; o.push_back(c == PRIMARY ? SECONDARY : c); }
    return o;
  } else if ((s == 0 || s == 0.5 || s == 1) && !hasP && !hasS) {
    if (!any_of_set(ps, VOWELS)) return ps;
    return restress(U32(1, SECONDARY) + ps);
  } else if (s >= 1 && !hasP && hasS) {
    U32 o = ps;
    for (auto& c : o) if (c == SECONDARY) c = PRIMARY;
    return o;
  } else if (s > 1 && !hasP && !hasS) {
    if (!any_of_set(ps, VOWELS)) return ps;
    return restress(U32(1, PRIMARY) + ps);
  }
  return ps;
}

int stress_weight(const OptU& ps) {
  if (!ps || ps->empty()) return 0;
  int w = 0;
  for (char32_t c : *ps) w += has(DIPHTHONGS, c) ? 2 : 1;
  return w;
}

bool char_is_lower_eq(char32_t c) { U32 s(1, c); return lower(s) == s; }

MTok merge_tokens(const std::vector<MTok*>& tokens, const OptU& unk) {
  std::set<double> stress;
  std::set<U32> currency;
  bool rating_none = false;
  int rating_min = 1 << 30;
  for (auto* t : tokens) {
    if (t->stress) stress.insert(*t->stress);
    if (t->currency) currency.insert(*t->currency);
    if (!t->rating) rating_none = true;
    else rating_min = std::min(rating_min, *t->rating);
  }
  MTok m;
  if (unk) {
    U32 ph;
    for (auto* t : tokens) {
      if (t->prespace && !ph.empty() && !isspace(ph.back()) && t->phonemes && !t->phonemes->empty()) ph += U" ";
      ph += t->phonemes ? *t->phonemes : *unk;
    }
    m.phonemes = ph;
  }
  for (size_t i = 0; i + 1 < tokens.size(); ++i) m.text += tokens[i]->text + tokens[i]->whitespace;
  m.text += tokens.back()->text;
  int best = -1;
  MTok* bt = nullptr;
  for (auto* t : tokens) {
    int sc = 0;
    for (char32_t c : t->text) sc += char_is_lower_eq(c) ? 1 : 2;
    if (sc > best) { best = sc; bt = t; }
  }
  m.tag = bt->tag;
  m.whitespace = tokens.back()->whitespace;
  m.is_head = tokens[0]->is_head;
  if (stress.size() == 1) m.stress = *stress.begin();
  if (!currency.empty()) m.currency = *currency.rbegin();
  std::set<char32_t> fl;
  for (auto* t : tokens) for (char32_t c : t->num_flags) fl.insert(c);
  for (char32_t c : fl) m.num_flags.push_back(c);
  m.prespace = tokens[0]->prespace;
  if (!rating_none) m.rating = rating_min;
  return m;
}

std::string parent_tag(const std::string& tag) {
  if (tag_starts(tag, "VB")) return "VERB";
  if (tag_starts(tag, "NN")) return "NOUN";
  if (tag_starts(tag, "ADV") || tag_starts(tag, "RB")) return "ADV";
  if (tag_starts(tag, "ADJ") || tag_starts(tag, "JJ")) return "ADJ";
  return tag;
}

}  // namespace

struct MisakiImpl {
  MisakiEn* m;
  using R = std::pair<OptU, std::optional<int>>;
  static constexpr double kCap[2] = {0.5, 2};

  const MisakiEn::Entry* gold(const U32& w) const { auto it = m->golds_.find(w); return it == m->golds_.end() ? nullptr : &it->second; }
  const MisakiEn::Entry* silver(const U32& w) const { auto it = m->silvers_.find(w); return it == m->silvers_.end() ? nullptr : &it->second; }
  OptU gold_str(const U32& w) const { auto* e = gold(w); return e && !e->is_dict ? e->s : std::nullopt; }

  static bool is_symbol(const U32& w) { return w == U"%" || w == U"&" || w == U"+" || w == U"@"; }

  R get_NNP(const U32& word) const {
    U32 ps;
    for (char32_t c : word) {
      if (!isalpha(c)) continue;
      auto* e = gold(upper(U32(1, c)));
      if (!e || e->is_dict || !e->s) return {std::nullopt, std::nullopt};
      ps += *e->s;
    }
    OptU a = apply_stress(ps, 0);
    U32 s = *a;
    size_t k = s.rfind(SECONDARY);
    if (k != U32::npos) s = s.substr(0, k) + U32(1, PRIMARY) + s.substr(k + 1);
    return {s, 3};
  }

  R get_special_case(const U32& word, const std::string& tag, Stress stress, const Ctx* ctx) const {
    if (tag == "ADD" && (word == U"." || word == U"/")) return lookup(word == U"." ? U"dot" : U"slash", "", -0.5, ctx, true);
    if (is_symbol(word)) {
      U32 w = word == U"%" ? U"percent" : word == U"&" ? U"and" : word == U"+" ? U"plus" : U"at";
      return lookup(w, "", std::nullopt, ctx, true);
    }
    {
      U32 st = strip_chars(word, U".");
      U32 nodot;
      for (char32_t c : word) if (c != U'.') nodot.push_back(c);
      if (st.find(U'.') != U32::npos && isalpha(nodot)) {
        size_t mx = 0;
        for (auto& p : split_sep(word, U".")) mx = std::max(mx, p.size());
        if (mx < 3) return get_NNP(word);
      }
    }
    if (word == U"a" || word == U"A") return {tag == "DT" ? U"\u0250" : U"\u02C8A", 4};
    if (word == U"am" || word == U"Am" || word == U"AM") {
      if (tag_starts(tag, "NN")) return get_NNP(word);
      if (!ctx || !ctx->future_vowel.has_value() || word != U"am" || (stress && *stress > 0)) return {gold_str(U"am"), 4};
      return {U"\u0250m", 4};
    }
    if (word == U"an" || word == U"An" || word == U"AN") {
      if (word == U"AN" && tag_starts(tag, "NN")) return get_NNP(word);
      return {U"\u0250n", 4};
    }
    if (word == U"I" && tag == "PRP") return {U"\u02CCI", 4};
    if ((word == U"by" || word == U"By" || word == U"BY") && parent_tag(tag) == "ADV") return {U"b\u02C8I", 4};
    if (word == U"to" || word == U"To" || (word == U"TO" && (tag == "TO" || tag == "IN"))) {
      if (!ctx || !ctx->future_vowel.has_value()) return {gold_str(U"to"), 4};
      return {*ctx->future_vowel ? U"t\u028A" : U"t\u0259", 4};
    }
    if (word == U"in" || word == U"In" || (word == U"IN" && tag != "NNP")) {
      U32 s = (!ctx || !ctx->future_vowel.has_value() || tag != "IN") ? U32(1, PRIMARY) : U32();
      return {s + U"\u026An", 4};
    }
    if (word == U"the" || word == U"The" || (word == U"THE" && tag == "DT"))
      return {(ctx && ctx->future_vowel.has_value() && *ctx->future_vowel) ? U"\u00F0i" : U"\u00F0\u0259", 4};
    if (tag == "IN") {
      U32 l = lower(word);
      if (l == U"vs" || l == U"vs.") return lookup(U"versus", "", std::nullopt, ctx, true);
    }
    if (word == U"used" || word == U"Used" || word == U"USED") {
      auto* e = gold(U"used");
      if ((tag == "VBD" || tag == "JJ") && ctx && ctx->future_to) return {e && e->get("VBD") ? *e->get("VBD") : std::nullopt, 4};
      return {e && e->get("DEFAULT") ? *e->get("DEFAULT") : std::nullopt, 4};
    }
    return {std::nullopt, std::nullopt};
  }

  bool is_known(const U32& word) const {
    if (gold(word) || is_symbol(word) || silver(word)) return true;
    if (!isalpha(word) || !all_lexicon_ords(word)) return false;
    if (word.size() == 1) return true;
    if (word == upper(word) && gold(lower(word))) return true;
    U32 t = word.substr(1);
    return t == upper(t);
  }

  // tag "" == None; ctx nullptr == None
  R lookup(U32 word, std::string tag, Stress stress, const Ctx* ctx, bool tag_none = false) const {
    std::optional<bool> is_NNP;
    if (word == upper(word) && !gold(word)) {
      word = lower(word);
      is_NNP = !tag_none && tag == "NNP";
    }
    const MisakiEn::Entry* e = gold(word);
    int rating = 4;
    if (!e && !(is_NNP && *is_NNP)) { e = silver(word); rating = 3; }
    OptU ps;
    if (e) {
      if (e->is_dict) {
        std::string t = tag;
        bool tnone = tag_none;
        if (ctx && !ctx->future_vowel.has_value() && e->get("None")) { t = "None"; tnone = false; }
        else if (tnone || !e->get(t)) {
          if (!tnone) t = parent_tag(t);
        }
        const std::optional<U32>* v = tnone ? nullptr : e->get(t);
        ps = v ? *v : (e->get("DEFAULT") ? *e->get("DEFAULT") : std::nullopt);
      } else {
        ps = e->s;
      }
    }
    if (!ps || ((is_NNP && *is_NNP) && ps->find(PRIMARY) == U32::npos)) {
      R r = get_NNP(word);
      if (r.first) return r;
    }
    return {apply_stress(ps, stress), rating};
  }

  static OptU _s(const OptU& stem) {
    if (!stem || stem->empty()) return std::nullopt;
    char32_t l = stem->back();
    if (has(U"ptkf\u03B8", l)) return *stem + U"s";
    if (has(U"sz\u0283\u0292\u02A7\u02A4", l)) return *stem + U"\u1D7Bz";
    return *stem + U"z";
  }
  R stem_s(const U32& word, const std::string& tag, Stress stress, const Ctx* ctx, bool tn = false) const {
    if (word.size() < 3 || word.back() != U's') return {std::nullopt, std::nullopt};
    U32 stem;
    if (!ends_with(word, U"ss") && is_known(word.substr(0, word.size() - 1))) stem = word.substr(0, word.size() - 1);
    else if ((ends_with(word, U"'s") || (word.size() > 4 && ends_with(word, U"es") && !ends_with(word, U"ies"))) &&
             is_known(word.substr(0, word.size() - 2))) stem = word.substr(0, word.size() - 2);
    else if (word.size() > 4 && ends_with(word, U"ies") && is_known(word.substr(0, word.size() - 3) + U"y"))
      stem = word.substr(0, word.size() - 3) + U"y";
    else return {std::nullopt, std::nullopt};
    R r = lookup(stem, tag, stress, ctx, tn);
    return {_s(r.first), r.second};
  }
  static OptU _ed(const OptU& stem) {
    if (!stem || stem->empty()) return std::nullopt;
    const U32& s = *stem;
    char32_t l = s.back();
    if (has(U"pkf\u03B8\u0283s\u02A7", l)) return s + U"t";
    if (l == U'd') return s + U"\u1D7Bd";
    if (l != U't') return s + U"d";
    if (s.size() < 2) return s + U"\u026Ad";
    if (has(US_TAUS, s[s.size() - 2])) return s.substr(0, s.size() - 1) + U"\u027E\u1D7Bd";
    return s + U"\u1D7Bd";
  }
  R stem_ed(const U32& word, const std::string& tag, Stress stress, const Ctx* ctx, bool tn = false) const {
    if (word.size() < 4 || word.back() != U'd') return {std::nullopt, std::nullopt};
    U32 stem;
    if (!ends_with(word, U"dd") && is_known(word.substr(0, word.size() - 1))) stem = word.substr(0, word.size() - 1);
    else if (word.size() > 4 && ends_with(word, U"ed") && !ends_with(word, U"eed") && is_known(word.substr(0, word.size() - 2)))
      stem = word.substr(0, word.size() - 2);
    else return {std::nullopt, std::nullopt};
    R r = lookup(stem, tag, stress, ctx, tn);
    return {_ed(r.first), r.second};
  }
  static OptU _ing(const OptU& stem) {
    if (!stem || stem->empty()) return std::nullopt;
    const U32& s = *stem;
    if (s.size() > 1 && s.back() == U't' && has(US_TAUS, s[s.size() - 2])) return s.substr(0, s.size() - 1) + U"\u027E\u026A\u014B";
    return s + U"\u026A\u014B";
  }
  static bool double_ing(const U32& w) {  // re.search(r'([bcdgklmnprstvxz])\1ing$|cking$', word)
    if (ends_with(w, U"cking")) return true;
    if (w.size() < 5 || !ends_with(w, U"ing")) return false;
    char32_t a = w[w.size() - 5], b = w[w.size() - 4];
    return a == b && has(U"bcdgklmnprstvxz", a);
  }
  R stem_ing(const U32& word, const std::string& tag, Stress stress, const Ctx* ctx, bool tn = false) const {
    if (word.size() < 5 || !ends_with(word, U"ing")) return {std::nullopt, std::nullopt};
    U32 stem;
    U32 b3 = word.substr(0, word.size() - 3);
    if (word.size() > 5 && is_known(b3)) stem = b3;
    else if (is_known(b3 + U"e")) stem = b3 + U"e";
    else if (word.size() > 5 && double_ing(word) && is_known(word.substr(0, word.size() - 4))) stem = word.substr(0, word.size() - 4);
    else return {std::nullopt, std::nullopt};
    R r = lookup(stem, tag, stress, ctx, tn);
    return {_ing(r.first), r.second};
  }

  R get_word(U32 word, const std::string& tag, Stress stress, const Ctx* ctx) const {
    R r = get_special_case(word, tag, stress, ctx);
    if (r.first) return r;
    U32 wl = lower(word);
    U32 noq;
    for (char32_t c : word) if (c != U'\'') noq.push_back(c);
    if (word.size() > 1 && isalpha(noq) && word != wl && (tag != "NNP" || word.size() > 7) && !gold(word) && !silver(word) &&
        (word == upper(word) || word.substr(1) == lower(word.substr(1))) &&
        (gold(wl) || silver(wl) || stem_s(wl, tag, stress, ctx).first || stem_ed(wl, tag, stress, ctx).first ||
         stem_ing(wl, tag, stress, ctx).first))
      word = wl;
    if (is_known(word)) return lookup(word, tag, stress, ctx);
    if (ends_with(word, U"s'") && is_known(word.substr(0, word.size() - 2) + U"'s"))
      return lookup(word.substr(0, word.size() - 2) + U"'s", tag, stress, ctx);
    if (ends_with(word, U"'") && is_known(word.substr(0, word.size() - 1)))
      return lookup(word.substr(0, word.size() - 1), tag, stress, ctx);
    R s = stem_s(word, tag, stress, ctx);
    if (s.first) return s;
    R e = stem_ed(word, tag, stress, ctx);
    if (e.first) return e;
    R g = stem_ing(word, tag, stress ? stress : Stress(0.5), ctx);
    if (g.first) return g;
    return {std::nullopt, std::nullopt};
  }

  OptU append_currency(const OptU& ps, const OptU& currency) const {
    if (!currency) return ps;
    U32 unit;
    if (*currency == U"$") unit = U"dollar";
    else if (*currency == U"\u00A3") unit = U"pound";
    else if (*currency == U"\u20AC") unit = U"euro";
    else return ps;
    OptU c = stem_s(unit + U"s", "", std::nullopt, nullptr, true).first;
    return c ? OptU(*ps + U" " + *c) : ps;
  }

  static U32 numeric_if_needed(const U32& w) {
    U32 o;
    for (char32_t c : w) {
      if (!isdigit(c)) { o.push_back(c); continue; }
      int d = decimal_value(c);
      if (d >= 0) { o.push_back(U'0' + d); continue; }
      // superscripts etc. (unicodedata.numeric of Numeric_Type=Digit)
      static const std::map<char32_t, int> sup = {{0xB2, 2}, {0xB3, 3}, {0xB9, 1}, {0x2070, 0}, {0x2074, 4}, {0x2075, 5},
                                                  {0x2076, 6}, {0x2077, 7}, {0x2078, 8}, {0x2079, 9}};
      auto it = sup.find(c);
      if (it != sup.end()) o.push_back(U'0' + it->second);
      else if (c >= 0x2080 && c <= 0x2089) o.push_back(U'0' + (c - 0x2080));
      else if (c >= 0x2460 && c <= 0x2468) o.push_back(U'1' + (c - 0x2460));
      else o.push_back(c);
    }
    return o;
  }

  static bool is_number(U32 word, bool is_head) {
    bool any = false;
    for (char32_t c : word) if (c >= U'0' && c <= U'9') any = true;
    if (!any) return false;
    static const U32 suf[] = {U"ing", U"'d", U"ed", U"'s", U"st", U"nd", U"rd", U"th", U"s"};
    for (auto& s : suf) if (ends_with(word, s)) { word = word.substr(0, word.size() - s.size()); break; }
    for (size_t i = 0; i < word.size(); ++i) {
      char32_t c = word[i];
      if (!((c >= U'0' && c <= U'9') || c == U',' || c == U'.' || (is_head && i == 0 && c == U'-'))) return false;
    }
    return true;
  }

  R call(MTok& tk, const Ctx& ctx) const {
    U32 word = tk.alias ? *tk.alias : tk.text;
    word = replace(replace(word, U"\u2018", U"'"), U"\u2019", U"'");
    word = nfkc(word);
    word = numeric_if_needed(word);
    Stress stress;
    if (word != lower(word)) stress = kCap[word == upper(word) ? 1 : 0];
    R r = get_word(word, tk.tag, stress, &ctx);
    if (r.first) return {apply_stress(append_currency(r.first, tk.currency), tk.stress), r.second};
    if (is_number(word, tk.is_head)) return {std::nullopt, std::nullopt};  // numbers: not ported (see header)
    return {std::nullopt, std::nullopt};
  }
};

constexpr double MisakiImpl::kCap[2];

MisakiEn::MisakiEn() = default;
MisakiEn::~MisakiEn() = default;

static bool load_lex(const std::string& path, std::unordered_map<U32, MisakiEn::Entry>* out, std::string* err) {
  std::ifstream f(path, std::ios::binary);
  if (!f) { *err = "missing " + path; return false; }
  std::stringstream ss;
  ss << f.rdbuf();
  // plain json (std::map): ordered_json inserts in O(n) per key (15 s for the 180k keys). Key order does not matter
  // for grow_dictionary: lower-case keys map to capitalised keys and capitalised keys to lower-case ones (both
  // injective, disjoint ranges), and the source dict always wins, so no two sources compete for one key.
  auto j = nlohmann::json::parse(ss.str(), nullptr, false);
  if (j.is_discarded()) { *err = "bad " + path; return false; }
  std::unordered_map<U32, MisakiEn::Entry> d;
  std::vector<U32> order;
  for (auto it = j.begin(); it != j.end(); ++it) {
    MisakiEn::Entry e;
    if (it.value().is_string()) {
      e.s = from_utf8(it.value().get<std::string>());
    } else {
      e.is_dict = true;
      for (auto jt = it.value().begin(); jt != it.value().end(); ++jt)
        e.d.push_back({jt.key(), jt.value().is_null() ? std::nullopt : std::optional<U32>(from_utf8(jt.value().get<std::string>()))});
    }
    U32 k = from_utf8(it.key());
    order.push_back(k);
    d[k] = e;
  }
  // grow_dictionary: e = {...} built in key order, then {**e, **d}
  std::unordered_map<U32, MisakiEn::Entry> grown;
  for (auto& k : order) {
    if (k.size() < 2) continue;
    U32 lo = lower(k);
    if (k == lo) {
      U32 cap = capitalize(k);
      if (k != cap) grown[cap] = d[k];
    } else if (k == capitalize(lo)) {
      grown[lo] = d[k];
    }
  }
  for (auto& kv : d) grown[kv.first] = kv.second;
  *out = std::move(grown);
  return true;
}

bool MisakiEn::init(const std::string& dir, EnFallback fallback, std::string* err) {
  fallback_ = std::move(fallback);
  const bool tl = std::getenv("MITHI_FE_INIT_LOG") != nullptr;
  const auto t0 = std::chrono::steady_clock::now();
  if (!load_lex(dir + "/us_gold.json", &golds_, err) || !load_lex(dir + "/us_silver.json", &silvers_, err)) return false;
  if (tl) std::fprintf(stderr, "[mithi_fe init]   lexicons %.3f s\n",
                       std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count());
  spacy_ = std::make_unique<SpacyEn>();
  if (!spacy_->init(dir, err)) return false;
  subtok_ = std::make_unique<Regex32>(
      "^['\u2018\u2019]+|\\p{Lu}(?=\\p{Lu}\\p{Ll})|(?:^-)?(?:\\d?[,.]?\\d)+|[-_]+|['\u2018\u2019]{2,}|"
      "\\p{L}*?(?:['\u2018\u2019]\\p{L})*?\\p{Ll}(?=\\p{Lu})|\\p{L}+(?:['\u2018\u2019]\\p{L})*|[^-_\\p{L}'\u2018\u2019\\d]|"
      "['\u2018\u2019]+$",
      err);
  return subtok_->ok();
}

bool MisakiEn::g2p(const U32& text0, U32* out, std::string* err) {
  MisakiImpl L{this};
  // preprocess: no markdown-link features in Mithi text (LINK_REGEX pieces keep their text; features ignored)
  U32 text = lstrip(text0);
  // tokenize (spaCy) -> MToken
  std::vector<SpToken> doc = spacy_->tokenize(text);
  spacy_->tag(&doc);
  std::vector<MTok> base;
  for (auto& t : doc) {
    MTok m;
    m.text = t.text;
    m.tag = t.tag;
    m.whitespace = t.spacy ? U" " : U"";
    base.push_back(m);
  }
  // retokenize
  std::vector<std::unique_ptr<MTok>> pool;
  struct W { bool list; std::vector<MTok*> t; };
  std::vector<W> words;
  OptU currency;
  for (size_t i = 0; i < base.size(); ++i) {
    MTok& token = base[i];
    std::vector<MTok*> tks;
    if (!token.alias && !token.phonemes) {
      size_t st = 0, a, b;
      while (st < token.text.size() && subtok_->find(token.text, st, false, &a, &b)) {
        auto t = std::make_unique<MTok>();
        t->text = token.text.substr(a, b - a);
        t->tag = token.tag;
        t->whitespace = U"";
        t->is_head = true;
        t->num_flags = token.num_flags;
        t->stress = token.stress;
        t->prespace = false;
        tks.push_back(t.get());
        pool.push_back(std::move(t));
        st = b > a ? b : b + 1;
      }
      if (tks.empty()) continue;  // the reference would raise IndexError on tks[-1]; empty tokens never reach here
    } else {
      auto t = std::make_unique<MTok>(token);
      tks.push_back(t.get());
      pool.push_back(std::move(t));
    }
    tks.back()->whitespace = token.whitespace;
    for (size_t j = 0; j < tks.size(); ++j) {
      MTok* tk = tks[j];
      if (tk->alias || tk->phonemes) {
      } else if (tk->tag == "$" && (tk->text == U"$" || tk->text == U"\u00A3" || tk->text == U"\u20AC")) {
        currency = tk->text;
        tk->phonemes = U"";
        tk->rating = 4;
      } else if (tk->tag == ":" && (tk->text == U"-" || tk->text == U"\u2013")) {
        tk->phonemes = U"\u2014";
        tk->rating = 3;
      } else if ((tk->tag == "." || tk->tag == "," || tk->tag == "-LRB-" || tk->tag == "-RRB-" || tk->tag == "``" ||
                  tk->tag == "\"\"" || tk->tag == "''" || tk->tag == ":" || tk->tag == "$" || tk->tag == "#" ||
                  tk->tag == "NFP") &&
                 [&] {
                   for (char32_t c : tk->text) { U32 l = lower(U32(1, c)); if (l.size() != 1 || l[0] < 97 || l[0] > 122) return true; }
                   return false;
                 }()) {
        if (tk->tag == "-LRB-") tk->phonemes = U"(";
        else if (tk->tag == "-RRB-") tk->phonemes = U")";
        else if (tk->tag == "``") tk->phonemes = U"\u201C";
        else if (tk->tag == "\"\"" || tk->tag == "''") tk->phonemes = U"\u201D";
        else {
          U32 p;
          for (char32_t c : tk->text) if (has(PUNCTS, c)) p.push_back(c);
          tk->phonemes = p;
        }
        tk->rating = 4;
      } else if (currency) {
        if (tk->tag != "CD") currency.reset();
        else if (j + 1 == tks.size() && (i + 1 == base.size() || base[i + 1].tag != "CD")) tk->currency = currency;
      } else if (j > 0 && j + 1 < tks.size() && tk->text == U"2" && !tks[j - 1]->text.empty() && !tks[j + 1]->text.empty() &&
                 isalpha(U32(1, tks[j - 1]->text.back()) + U32(1, tks[j + 1]->text[0]))) {
        tk->alias = U"to";
      }
      if (tk->alias || tk->phonemes) {
        words.push_back({false, {tk}});
      } else if (!words.empty() && words.back().list && words.back().t.back()->whitespace.empty()) {
        tk->is_head = false;
        words.back().t.push_back(tk);
      } else {
        words.push_back({tk->whitespace.empty(), {tk}});
      }
    }
  }
  for (auto& w : words) if (w.list && w.t.size() == 1) w.list = false;

  auto token_context = [&](const Ctx& ctx, const OptU& ps, const MTok& token) {
    Ctx n;
    n.future_vowel = ctx.future_vowel;
    if (ps && !ps->empty()) {
      for (char32_t c : *ps) {
        if (has(VOWELS, c) || has(CONSONANTS, c) || has(NON_QUOTE_PUNCTS, c)) {
          if (has(NON_QUOTE_PUNCTS, c)) n.future_vowel.reset();
          else n.future_vowel = has(VOWELS, c);
          break;
        }
      }
    }
    n.future_to = token.text == U"to" || token.text == U"To" || (token.text == U"TO" && (token.tag == "TO" || token.tag == "IN"));
    return n;
  };
  auto fallback = [&](const MTok& tk, OptU* ps, std::optional<int>* rating) -> bool {
    bool ok = false;
    U32 p;
    if (!fallback_(tk.text, &ok, &p, err)) return false;
    if (ok) { *ps = p; *rating = 2; } else { ps->reset(); rating->reset(); }
    return true;
  };
  auto resolve_tokens = [&](std::vector<MTok*>& tokens) {
    U32 text;
    for (size_t i = 0; i + 1 < tokens.size(); ++i) text += tokens[i]->text + tokens[i]->whitespace;
    text += tokens.back()->text;
    std::set<int> kinds;
    for (char32_t c : text) {
      if (has(SUBTOKEN_JUNKS, c)) continue;
      kinds.insert(isalpha(c) ? 0 : (c >= U'0' && c <= U'9') ? 1 : 2);
    }
    bool prespace = text.find(U' ') != U32::npos || text.find(U'/') != U32::npos || kinds.size() > 1;
    for (size_t i = 0; i < tokens.size(); ++i) {
      MTok* tk = tokens[i];
      if (!tk->phonemes) {
        bool nq = tk->text.size() == 1 && has(NON_QUOTE_PUNCTS, tk->text[0]);
        if (i + 1 == tokens.size() && nq) { tk->phonemes = tk->text; tk->rating = 3; }
        else {
          bool junk = true;
          for (char32_t c : tk->text) if (!has(SUBTOKEN_JUNKS, c)) junk = false;
          if (junk) { tk->phonemes = U""; tk->rating = 3; }
        }
      } else if (i > 0) {
        tk->prespace = prespace;
      }
    }
    if (prespace) return;
    std::vector<std::tuple<bool, int, int>> idx;
    for (size_t i = 0; i < tokens.size(); ++i)
      if (tokens[i]->phonemes && !tokens[i]->phonemes->empty())
        idx.push_back({tokens[i]->phonemes->find(PRIMARY) != U32::npos, stress_weight(tokens[i]->phonemes), static_cast<int>(i)});
    if (idx.size() == 2 && tokens[std::get<2>(idx[0])]->text.size() == 1) {
      int i = std::get<2>(idx[1]);
      tokens[i]->phonemes = apply_stress(tokens[i]->phonemes, -0.5);
      return;
    }
    int sumb = 0;
    for (auto& t : idx) sumb += std::get<0>(t) ? 1 : 0;
    if (idx.size() < 2 || sumb <= static_cast<int>((idx.size() + 1) / 2)) return;
    std::sort(idx.begin(), idx.end());
    idx.resize(idx.size() / 2);
    for (auto& t : idx) tokens[std::get<2>(t)]->phonemes = apply_stress(tokens[std::get<2>(t)]->phonemes, -0.5);
  };

  Ctx ctx;
  for (int wi = static_cast<int>(words.size()) - 1; wi >= 0; --wi) {
    W& w = words[wi];
    if (!w.list) {
      MTok* t = w.t[0];
      if (!t->phonemes) {
        auto r = L.call(*t, ctx);
        t->phonemes = r.first;
        t->rating = r.second;
      }
      if (!t->phonemes) {
        if (!fallback(*t, &t->phonemes, &t->rating)) return false;
      }
      ctx = token_context(ctx, t->phonemes, *t);
      continue;
    }
    int left = 0, right = static_cast<int>(w.t.size());
    bool should_fallback = false;
    while (left < right) {
      bool blocked = false;
      for (int k = left; k < right; ++k) if (w.t[k]->alias || w.t[k]->phonemes) blocked = true;
      MisakiImpl::R r{std::nullopt, std::nullopt};
      MTok merged;
      if (!blocked) {
        std::vector<MTok*> span(w.t.begin() + left, w.t.begin() + right);
        merged = merge_tokens(span, std::nullopt);
        r = L.call(merged, ctx);
      }
      if (r.first) {
        w.t[left]->phonemes = r.first;
        w.t[left]->rating = r.second;
        for (int k = left + 1; k < right; ++k) w.t[k]->phonemes = U"";
        ctx = token_context(ctx, r.first, merged);
        right = left;
        left = 0;
      } else if (left + 1 < right) {
        ++left;
      } else {
        --right;
        MTok* tk = w.t[right];
        if (!tk->phonemes) {
          bool junk = true;
          for (char32_t c : tk->text) if (!has(SUBTOKEN_JUNKS, c)) junk = false;
          if (junk) { tk->phonemes = U""; tk->rating = 3; }
          else { should_fallback = true; break; }
        }
        left = 0;
      }
    }
    if (should_fallback) {
      MTok merged = merge_tokens(w.t, std::nullopt);
      if (!fallback(merged, &w.t[0]->phonemes, &w.t[0]->rating)) return false;
      for (size_t k = 1; k < w.t.size(); ++k) { w.t[k]->phonemes = U""; w.t[k]->rating = w.t[0]->rating; }
    } else {
      resolve_tokens(w.t);
    }
  }
  U32 result;
  for (auto& w : words) {
    OptU ph;
    U32 ws;
    if (w.list) {
      MTok m = merge_tokens(w.t, UNK);
      ph = m.phonemes;
      ws = m.whitespace;
    } else {
      ph = w.t[0]->phonemes;
      ws = w.t[0]->whitespace;
    }
    if (ph) { *ph = replace(replace(*ph, U"\u027E", U"T"), U"\u0294", U"t"); }
    result += (ph ? *ph : UNK) + ws;
  }
  *out = result;
  return true;
}

}  // namespace mfe

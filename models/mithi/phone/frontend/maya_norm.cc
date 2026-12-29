// maya_norm.cc: Maya text normaliser port (see maya_norm.h).
//
// A function-for-function port of mithi_tts/text_norm with rules=True: the normalise_text wrapper (__init__.py),
// rules.pre / rules.post, the lexicon.py host and UPI patch, and tn/normalize.py with the method overrides of
// tn/indic_languages.py. Names follow the Python, so a change there maps to one place here. Words, keyword lists and
// number tables are not typed here: tools/export_maya_tables.py writes them from the reference code.
// Not ported: the switches the helper never sets (FR3_TN_STRICT / _LONG_DIGITS / _URL_SPELL) and Assamese.
// One difference on purpose: English dollar-and-cent amounts say "one dollar" / "one cent" (reference: "one dollars").
#include "maya_norm.h"

#include <algorithm>
#include <cstdio>
#include <fstream>
#include <map>
#include <memory>
#include <mutex>
#include <set>
#include <stdexcept>
#include <unordered_map>
#include <vector>

#include "nlohmann/json.hpp"
#include "regex32.h"

namespace mfe {

U32 collapse_ws_runs(const U32& t);  // mithi_fe.cc

namespace {

using json = nlohmann::ordered_json;
using M = Regex32::Match;
using Pairs = std::vector<std::pair<U32, U32>>;  // a dict, in insertion order

const uint32_t I = PCRE2_CASELESS;

// The reference's NormalizationError. span = false: the module loop re-raises it and the piece is kept as written.
struct NormError {
  bool span = false;
  size_t s = 0, e = 0;
  bool has_source = false;
  U32 source;
};
NormError at(size_t s, size_t e) { return NormError{true, s, e, false, U32()}; }

// ------------------------------------------------------------------ str helpers
U32 num(long long n) { return from_utf8(std::to_string(n)); }
U32 strip_zeros(const U32& d) {
  size_t i = 0;
  while (i + 1 < d.size() && d[i] == U'0') ++i;
  return d.substr(i);
}
long long to_ll(const U32& d) {  // int(): any script's digits; on absurdly long runs it stops growing, not overflows
  long long v = 0;
  for (char32_t c : d) if (isdecimal(c) && v < 1000000000000000LL) v = v * 10 + decimal_value(c);
  return v;
}
U32 ascii_digits(const U32& t) {
  U32 o;
  for (char32_t c : t) o.push_back(isdecimal(c) ? static_cast<char32_t>(U'0' + decimal_value(c)) : c);
  return o;
}
bool all_digits(const U32& s) {
  if (s.empty()) return false;
  for (char32_t c : s) if (!isdecimal(c)) return false;
  return true;
}
bool is_ascii(const U32& s) {
  for (char32_t c : s) if (c > 0x7f) return false;
  return true;
}
bool is_alpha_ascii(char32_t c) { return (c >= U'a' && c <= U'z') || (c >= U'A' && c <= U'Z'); }
bool contains(const U32& s, const U32& p) { return s.find(p) != U32::npos; }
bool contains(const U32& s, char32_t c) { return s.find(c) != U32::npos; }
U32 remove_char(const U32& s, char32_t c) {
  U32 o = s;
  o.erase(std::remove(o.begin(), o.end(), c), o.end());
  return o;
}
U32 last_word(const U32& rep) {  // rep.rsplit(" ", 1)[-1]
  const size_t p = rep.rfind(U' ');
  return p == U32::npos ? rep : rep.substr(p + 1);
}
U32 lstrip_chars(const U32& s, const U32& chars) {
  const size_t p = s.find_first_not_of(chars);
  return p == U32::npos ? U32() : s.substr(p);
}
U32 fmt(U32 tpl, std::initializer_list<std::pair<const char*, U32>> kw) {
  for (const auto& [k, v] : kw) tpl = replace(tpl, U("{") + U(k) + U("}"), v);
  return tpl;
}
U32 slice(const U32& s, size_t from, size_t count) {  // s[from:from+count]
  return from >= s.size() ? U32() : s.substr(from, count);
}
U32 tail(const U32& s, size_t end, size_t n) {  // s[max(0, end-n):end]
  const size_t a = end > n ? end - n : 0;
  return s.substr(a, end - a);
}
bool in_range(char32_t c, char32_t lo, char32_t hi) { return c >= lo && c <= hi; }

std::vector<U32> split_chars(const U32& s, bool (*sep)(char32_t)) {
  std::vector<U32> out(1);
  for (char32_t c : s) {
    if (sep(c)) out.emplace_back();
    else out.back().push_back(c);
  }
  return out;
}
bool sentence_end(char32_t c) {
  return c == U'.' || c == U'!' || c == U'?' || c == U';' || c == 0x964 || c == 0x965 || c == U'\n';
}
U32 sentence_before(const U32& t, size_t start) { return split_chars(tail(t, start, 100), sentence_end).back(); }
U32 sentence_after(const U32& t, size_t end) { return split_chars(slice(t, end, 100), sentence_end).front(); }

std::string escape_re(const U32& w) {  // re.escape
  std::string o;
  for (char c : to_utf8(w)) {
    const unsigned char u = static_cast<unsigned char>(c);
    if (u < 0x80 && !std::isalnum(u) && c != '_') o.push_back('\\');
    o.push_back(c);
  }
  return o;
}
std::string alternation(std::vector<U32> words) {  // longest first
  std::stable_sort(words.begin(), words.end(), [](const U32& a, const U32& b) { return a.size() > b.size(); });
  std::string o;
  for (const U32& w : words) o += (o.empty() ? "" : "|") + escape_re(w);
  return o.empty() ? "(?!x)x" : o;
}

std::set<U32> word_set(const json& j) {
  std::set<U32> o;
  for (const auto& w : j) o.insert(from_utf8(w.get<std::string>()));
  return o;
}
std::vector<U32> word_list(const json& j) {
  std::vector<U32> o;
  for (const auto& w : j) o.push_back(from_utf8(w.get<std::string>()));
  return o;
}

// ------------------------------------------------------------------ one language's table (normalize.py LangBase)
struct Lang {
  std::string code;
  std::vector<U32> card;                    // cardinal(n), n < 10,000
  std::unordered_map<int, U32> years;       // year(y) where it is not cardinal(y)
  std::vector<std::pair<U32, U32>> decades;  // [tens/10] = {short, full}
  std::map<std::string, U32> str;           // TIME_HM, HUNDRED, ...
  std::map<std::string, std::vector<U32>> list;
  std::map<std::string, Pairs> dict;
  std::set<U32> id_keywords, label_words, ratio_kws;
  std::map<U32, int> month_lookup;
  std::string period_re, marker_re, month_re, scale_re, ord_suffix_re, currency_re, minute_re;

  // A missing key throws, like the KeyError in the reference: the piece is then kept as written.
  const U32& s(const char* k) const { return str.at(k); }
  const U32* find(const char* d, const U32& k) const {
    const auto it = dict.find(d);
    if (it == dict.end()) return nullptr;
    for (const auto& kv : it->second) if (kv.first == k) return &kv.second;
    return nullptr;
  }
  U32 get(const char* d, const U32& k, const U32& otherwise) const {
    const U32* v = find(d, k);
    return v ? *v : otherwise;
  }
  const U32& need(const char* d, const U32& k) const {
    const U32* v = find(d, k);
    if (!v) throw std::out_of_range(d);
    return *v;
  }
  const U32& sym(const char* k) const { return need("SYM", U(k)); }
  bool in(const char* name, const U32& w) const {
    const auto it = list.find(name);
    if (it != list.end()) return std::find(it->second.begin(), it->second.end(), w) != it->second.end();
    return find(name, w) != nullptr;
  }
  const U32& one(long long i) const { return list.at("ONES").at(static_cast<size_t>(i)); }  // digit(), two_digit()

  U32 sandhi_join(const std::vector<U32>& parts) const {  // Tamil
    std::vector<U32> out;
    for (const U32& p : parts) if (!p.empty()) out.push_back(p);
    for (size_t i = 0; i + 1 < out.size(); ++i)
      if (ends_with(out[i], U"த்து") || ends_with(out[i], U"ற்று"))
        if (const U32* d = find("_DOUBLE", out[i + 1].substr(0, 1))) out[i] += *d;
    return join(out, U" ");
  }

  U32 ml_thousand(long long m, bool combining) const {
    U32 word;
    if (const U32* w = find("_TH_STAND", num(m))) {
      word = *w;
    } else {
      const U32 base = one(m), &virama = s("_VIRAMA");
      if (ends_with(base, U"ത" + virama)) word = base.substr(0, base.size() - 1) + U"ിനായിരം";
      else if (ends_with(base, virama)) word = base.substr(0, base.size() - 1) + U"ായിരം";
      else word = base + U" " + s("THOUSAND");
    }
    return combining ? word.substr(0, word.size() - 1) + U"ത്തി" : word;
  }

  // cardinal() of a non-negative decimal string. Strings, so a 30-digit amount cannot overflow.
  U32 cardinal(const U32& digits) const {
    // It recurses once per 7 digits. The reference's int() refuses more than 4300 and keeps the text as written.
    if (digits.size() > 4300) throw std::runtime_error("number of more than 4300 digits");
    const U32 d = strip_zeros(digits.empty() ? U32(U"0") : ascii_digits(digits));
    if (d.size() <= 4) return card.at(static_cast<size_t>(to_ll(d)));
    const U32 p = U32(d.size() < 8 ? 8 - d.size() : 0, U'0') + d;  // Indian places: crore | lakh 2 | thousand 2 | 3
    const size_t n = p.size();
    const U32 head = strip_zeros(p.substr(0, n - 7));
    const long long crore = head != U"0", lakh = to_ll(p.substr(n - 7, 2)), th = to_ll(p.substr(n - 5, 2)),
                    low = to_ll(p.substr(n - 3));
    std::vector<U32> parts;
    if (code == "ta") {
      if (crore) parts.push_back((head == U"1" ? U32(U"ஒரு") : cardinal(head)) +
                                 ((lakh || th || low) ? U" கோடியே" : U" கோடி"));
      if (lakh) parts.push_back((lakh == 1 ? U32(U"ஒரு") : one(lakh)) + ((th || low) ? U" லட்சத்து" : U" லட்சம்"));
      if (th) {
        const U32 base = low ? U"ஆயிரத்து" : U"ஆயிரம்";
        parts.push_back(th == 1 ? base : one(th).substr(0, one(th).size() - 1) + U"ா" + base.substr(1));
      }
      if (low) parts.push_back(card.at(low));
      return sandhi_join(parts);
    }
    if (code == "te") {
      const bool after_crore = lakh || th || low, after_lakh = th || low;
      if (crore) parts.push_back(head == U"1" ? U32(after_crore ? U"కోటీ" : U"కోటి")
                                              : cardinal(head) + (after_crore ? U" కోట్ల" : U" కోట్లు"));
      if (lakh) parts.push_back(lakh == 1 ? U32(after_lakh ? U"లక్షా" : U"లక్ష")
                                          : one(lakh) + (after_lakh ? U" లక్షల" : U" లక్షలు"));
      if (th) parts.push_back(th == 1 ? U32(U"వెయ్యి") : one(th) + (low ? U" వేల" : U" వేలు"));
    } else if (code == "kn") {
      if (crore) parts.push_back(cardinal(head) + U" " + s("CRORE"));
      if (lakh) parts.push_back(one(lakh) + U" " + s(th || low ? "LAKH_COMB" : "LAKH"));
      if (th) {
        const U32& word = s(low ? "THOUSAND_COMB" : "THOUSAND");
        parts.push_back(th == 1 && !crore && !lakh ? word : card.at(th) + U" " + word);
      }
    } else if (code == "ml") {
      if (crore) parts.push_back((head == U"1" ? s("_ONE_MULT") : cardinal(head)) + U" " + s("CRORE"));
      if (lakh) {
        const U32& w = s("LAKH");
        parts.push_back((lakh == 1 ? s("_ONE_MULT") : one(lakh)) + U" " +
                        (th || low ? w.substr(0, w.size() - 1) + U"ത്തി" : w));
      }
      if (th) parts.push_back(ml_thousand(th, low != 0));
    } else {
      if (crore) parts.push_back(cardinal(head) + U" " + s("CRORE"));
      if (lakh) parts.push_back(one(lakh) + U" " + s("LAKH"));
      if (th) parts.push_back(one(th) + U" " + s("THOUSAND"));
    }
    if (low) parts.push_back(card.at(low));
    return join(parts, U" ");
  }
  U32 cardinal(long long n) const { return cardinal(num(n)); }

  U32 year(long long y) const {
    const auto it = years.find(static_cast<int>(y));
    return it != years.end() ? it->second : cardinal(y);
  }
  U32 letter(const U32& c) const { return get("LETTERS", upper(c), c); }
  const U32& month(long long i) const { return list.at("MONTHS").at(static_cast<size_t>(i - 1)); }
  const U32& decade(long long tens, bool full) const {
    const auto& d = decades.at(static_cast<size_t>(tens / 10));
    return full ? d.second : d.first;
  }

  U32 oblique_last(const U32& words) const {  // Telugu
    return ends_with(last_word(words), U"లు") ? words.substr(0, words.size() - 1) : words;
  }
  U32 decimal(const U32& ip, const U32& frac) const {
    std::vector<U32> w;
    for (char32_t c : frac) w.push_back(one(decimal_value(c)));
    const U32 whole = cardinal(ip);
    return (code == "te" ? oblique_last(whole) : whole) + U" " + sym("point") + U" " + join(w, U" ");
  }
  U32 join_amount(const U32& words, const U32& noun) const {
    if (code == "te") {
      if (words == U"ఒకటి") return U"ఒక " + get("_NOUN_SINGULAR", noun, noun);
      return oblique_last(words) + U" " + noun;
    }
    if (words == one(1)) {
      const auto it = str.find("COUNT_ONE");
      return (it != str.end() && !it->second.empty() ? it->second : words) + U" " + get("SINGULAR_NOUNS", noun, noun);
    }
    return words + U" " + noun;
  }
  U32 scale_noun(const std::string& canon, const U32& numstr) const {
    if (code == "te") {
      const bool single = remove_char(numstr, U',') == U"1";
      if (canon == "crore") return single ? U"కోటి" : U"కోట్లు";
      if (canon == "lakh") return single ? U"లక్ష" : U"లక్షలు";
      return single ? U"వెయ్యి" : U"వేలు";
    }
    if (canon == "crore" || canon == "lakh" || canon == "thousand")
      return s(canon == "crore" ? "CRORE" : canon == "lakh" ? "LAKH" : "THOUSAND");
    return U(canon.c_str());  // the reference has no word for "arab" and says that
  }

  U32 time_phrase(long long h, long long m, const std::string& period) const {
    const auto with_period = [&](const U32& core, bool after) {
      if (period.empty()) return core;
      const U32& p = need("PERIODS", U(period.c_str()));
      return after ? core + U" " + p : p + U" " + core;
    };
    if (code == "en" && h == 0) return with_period(U"zero " + (m == 0 ? U32(U"hundred") : one(m)), true);
    if (code == "te") {
      const long long h12 = h % 12 ? h % 12 : 12;
      const U32 hw = h12 == 1 ? U32(U"ఒక") : one(h12);
      const U32 hnoun = h12 == 1 ? U"గంట" : (m == 0 ? U"గంటలు" : U"గంటల");
      U32 core = hw + U" " + hnoun;
      if (m == 1) core += U" ఒక నిమిషం";
      else if (m) core += U" " + one(m) + U" నిమిషాలు";
      return with_period(core, false);
    }
    const auto ap = dict.find("AMPM_WORDS");
    long long h12 = h;
    if (!(ap != dict.end() && !ap->second.empty() && h > 12)) h12 = h % 12 ? h % 12 : 12;
    const U32 core = m == 0 ? fmt(s("TIME_ON_HOUR"), {{"h", one(h12)}})
                            : fmt(s("TIME_HM"), {{"h", one(h12)}, {"m", one(m)}});
    return with_period(core, code == "en");  // "five in the evening", but शाम पाँच बजे
  }

  U32 ordinal(const U32& n_digits, const U32& src) const {
    const U32 n = strip_zeros(n_digits);
    if (const U32* e = find("ORDINAL_EXCEPTIONS", n); e && src.empty()) return *e;
    return ordinal_compose(n, src);
  }

  U32 ordinal_compose(const U32& n, const U32& src) const {
    const U32* exc = find("ORDINAL_EXCEPTIONS", n);
    const U32 input_or_default = in("ORDINAL_INPUT_SUFFIXES", src) ? src : s("ORDINAL_SUFFIX");
    if (code == "en") {
      if (n.size() <= 2) return n == U"0" ? U32(U"zeroth") : need("ORDINAL_EXCEPTIONS", n);
      const std::pair<size_t, const char*> scales[] = {{7, "CRORE"}, {5, "LAKH"}, {3, "THOUSAND"}, {2, "HUNDRED"}};
      for (const auto& [places, word] : scales) {
        if (n.size() <= places) continue;
        const U32 head = cardinal(n.substr(0, n.size() - places)) + U" " + s(word);
        const U32 rest = strip_zeros(n.substr(n.size() - places));
        return rest == U"0" ? head + U"th" : head + U" " + ordinal(rest, U32());
      }
    }
    if (code == "hi") {
      if (!src.empty()) {
        if (exc) {
          const U32 ending = src == U"वीं" ? U"ी" : (src == U"वें" || src == U"वे") ? U"े" : U"ा";
          return exc->substr(0, exc->size() - 1) + ending;
        }
        return cardinal(n) + src;
      }
      return exc ? *exc : cardinal(n) + s("ORDINAL_SUFFIX");
    }
    if (code == "bn") {
      if (src == U"লা" || src == U"রা" || src == U"ঠা")
        if (const U32* d = find("_DATE_ORDINALS", n)) return *d;
      if (src == U"ই") return cardinal(n) + U"ই";
      if (src == U"শে") return cardinal(n) + U"ে";
      if (src == U"তম") return cardinal(n) + U"তম";
      return exc ? *exc : cardinal(n) + s("ORDINAL_SUFFIX");
    }
    if (code == "gu") {
      if (const U32* stem = find("ORDINAL_STEMS", n)) {
        if (src.size() > 1) return *stem + src.substr(1);
        return need("ORDINAL_EXCEPTIONS", n);
      }
      if (starts_with(src, U"મ")) return cardinal(n) + src;
      return cardinal(n) + s("ORDINAL_SUFFIX");
    }
    if (code == "kn" || code == "ml") {
      U32 base = cardinal(n);
      if (!base.empty() && (code == "kn" ? base.back() == U'ು'
                                         : ends_with(base, s("_VIRAMA")) || ends_with(base, s("_ANUSVARA"))))
        base.pop_back();
      return base + input_or_default;
    }
    if (code == "mr" || code == "pa") {
      if (!src.empty()) return cardinal(n) + src;
      return exc ? *exc : cardinal(n) + s("ORDINAL_SUFFIX");
    }
    if (code == "ta") {
      const U32 suffix = (src == U"ஆம்" || src == U"ம்") ? U"ஆம்" : U"ஆவது";
      if (n == U"1") return suffix == U"ஆம்" ? U"முதலாம்" : U"முதலாவது";
      const U32 base = cardinal(n);
      const char32_t last = base.back();
      if (last == U'ு' || last == U'்') return base.substr(0, base.size() - 1) + U"ா" + suffix.substr(1);
      if (last == U'ி' || last == U'ீ' || last == U'ை') return base + U"யா" + suffix.substr(1);
      return base + suffix;
    }
    if (code == "te") {
      if (exc && src.empty()) return *exc;
      U32 word = cardinal(n);
      if (ends_with(word, U"ు") || ends_with(word, U"ి")) word.pop_back();
      else if (ends_with(word, U"ై")) word = word.substr(0, word.size() - 1) + U"య్య";
      return word + s("ORDINAL_SUFFIX");
    }
    if (exc && src.empty()) return *exc;  // LangBase (Odia)
    return cardinal(n) + input_or_default;
  }

  // attach_postposition: false = leave both as they are
  bool attach(const U32& rep, const U32& tok0, U32* out) const {
    U32 tok = tok0;
    if (code == "bn" || code == "gu" || code == "kn" || code == "ml" || code == "mr" || code == "or" || code == "ta") {
      tok = lstrip_chars(tok, U"-");
      if (code == "mr") tok = lstrip_chars(tok, U"ांं");
    }
    const U32 last = last_word(rep), base = rep.substr(0, rep.size() - last.size());
    const auto done = [&](const U32& v) { *out = v; return true; };
    const auto any = [&](std::initializer_list<const char32_t*> l) {
      for (const char32_t* w : l) if (tok == w) return true;
      return false;
    };
    const auto vowel_sign = [&] { return ends_with(last, U"া") || ends_with(last, U"ো") || ends_with(last, U"ে"); };
    const U32 cut = last.empty() ? U32() : last.substr(0, last.size() - 1);

    if (code == "bn") {
      if (!in("_ATTACH_NOUNS", last)) return false;
      if (tok == last) return done(rep);
      if (any({U"এ", U"তে", U"য়"})) return done(rep + (vowel_sign() ? U"য়" : U"ে"));
      if (any({U"এর", U"র"})) return done(rep + (vowel_sign() ? U"র" : U"ের"));
      if (any({U"মধ্যে", U"নাগাদ", U"থেকে", U"পর্যন্ত", U"দিয়ে"}))
        return done(rep + (vowel_sign() ? U"র" : U"ের") + U" " + tok);
      return false;
    }
    if (code == "gu" || code == "or") {
      if (tok == last && in("_ATTACH_NOUNS", last)) return done(rep);
      if (in("_PP", tok) && in("_ATTACH_NOUNS", last)) return done(rep + tok);
      return false;
    }
    if (code == "kn") {
      if (last.empty() || !in_range(last.back(), 0x0C80, 0x0CFF)) return false;
      if (tok == last) return done(rep);
      if (!in("_PP", tok)) return false;
      const bool dative = any({U"ಗೆ", U"ಕ್ಕೆ"}), ablative = any({U"ಇಂದ", U"ದಿಂದ", U"ರಿಂದ"}),
                 locative = any({U"ನಲ್ಲಿ", U"ಅಲ್ಲಿ", U"ರಲ್ಲಿ"});
      const auto pick = [&](const char32_t* d, const char32_t* a, const char32_t* l) {
        return dative ? U32(d) : ablative ? U32(a) : locative ? U32(l) : tok;
      };
      if (last.back() == 0x0CC1) return done(base + cut + pick(U"ಕ್ಕೆ", U"ರಿಂದ", U"ರಲ್ಲಿ"));
      if (last.back() == 0x0CC6 || last.back() == 0x0CBF || last.back() == 0x0CC0)
        return done(base + last + pick(U"ಗೆ", U"ಯಿಂದ", U"ಯಲ್ಲಿ"));
      return done(base + last + pick(U"ಕ್ಕೆ", U"ದಿಂದ", U"ದಲ್ಲಿ"));
    }
    if (code == "ml") {
      if (last.empty() || !in_range(last.back(), 0x0D00, 0x0D7F)) return false;
      const bool virama = ends_with(last, U"്"), anusvara = ends_with(last, U"ം"),
                 ivow = last.back() == U'ി' || last.back() == U'ീ';
      if (any({U"ന്റെ", U"ുടെ", U"യുടെ"})) {
        if (virama) return done(base + cut + U"ിന്റെ");
        if (anusvara) return done(base + cut + U"ത്തിന്റെ");
        return done(base + last + U"യുടെ");
      }
      if (any({U"ൽ", U"ിൽ", U"ലെ", U"ിലെ"})) {
        const U32 end = any({U"ലെ", U"ിലെ"}) ? U"ിലെ" : U"ിൽ";
        if (virama) return done(base + cut + end);
        if (anusvara) return done(base + cut + U"ത്ത" + end);
        return done(base + last + U"യ" + end);
      }
      if (any({U"ലേക്ക്", U"ിലേക്ക്"})) {
        if (virama) return done(base + cut + U"ിലേക്ക്");
        if (anusvara) return done(base + cut + U"ത്തിലേക്ക്");
        return done(base + last + U"യിലേക്ക്");
      }
      if (any({U"ന്", U"ിന്", U"ക്ക്", U"ിനാണ്"})) {
        const U32 t = tok == U"ിനാണ്" ? U"ിനാണ്" : U"ിന്";
        if (virama) return done(base + cut + t);
        if (anusvara) return done(base + cut + U"ത്ത" + t);
        if (ivow) return done(base + last + U"ക്ക്");
        return done(base + last + U"യ്ക്ക്");
      }
      return false;
    }
    if (code == "mr") {
      if (!in("_ATTACH_NOUNS", last) || !find("_CASE", tok)) return false;
      return done(base + (ends_with(last, U"े") ? cut + U"ां" : last) + *find("_CASE", tok));
    }
    if (code == "ta") {
      static const std::pair<const char32_t*, const char32_t*> oblique[] = {
          {U"ஒன்று", U"ஒன்ற"}, {U"இரண்டு", U"இரண்ட"}, {U"மூன்று", U"மூன்ற"}, {U"நான்கு", U"நான்க"},
          {U"ஐந்து", U"ஐந்த"}, {U"ஆறு", U"ஆற"}, {U"ஏழு", U"ஏழ"}, {U"எட்டு", U"எட்ட"}, {U"ஒன்பது", U"ஒன்பத"},
          {U"பத்து", U"பத்த"}, {U"பூஜ்ஜியம்", U"பூஜ்ஜியத்த"}};
      for (const auto& [word, obl] : oblique) {
        if (last != word) continue;
        if (any({U"இல்", U"ல்"})) return done(base + obl + U"ில்");
        if (any({U"க்கு", U"கு"})) return done(base + obl + U"ிற்கு");
        if (any({U"இலிருந்து", U"ல்இருந்து"})) return done(base + obl + U"ிலிருந்து");
        return false;
      }
      if (!in("_ATTACH_NOUNS", last)) return false;
      if (any({U"க்கு", U"கு"})) {
        if (last == U"நிமிடம்") return done(base + U"நிமிடத்திற்கு");
        if (last == U"சதவீதம்") return done(base + U"சதவீதத்திற்கு");
        return done(base + last + U"க்கு");
      }
      if (any({U"இல்", U"ல்", U"இலிருந்து", U"ல்இருந்து"})) {
        if (ends_with(last, U"ம்")) return done(base + last.substr(0, last.size() - 2) + U"த்தில்");
        return done(base + last + U"இல்");
      }
      return false;
    }
    if (code != "te") return false;
    tok = get("_PP_ROMAN", lower(tok), tok);
    if (rep == U"ఒకటి" && !tok.empty() && is_alpha_ascii(tok[0])) return done(U"ఒక " + tok);
    if (last.empty() || !in_range(last.back(), 0x0C00, 0x0C7F)) return false;
    for (const auto& kv : dict.at("LETTERS")) if (kv.second == last) return false;
    if (tok == last) return done(rep);
    const bool plural = ends_with(last, U"లు");
    const U32 rep_cut = rep.substr(0, rep.size() - 1);
    if (in("_PP_NOMINATIVE", tok)) return done(rep + tok);
    U32 base_tok = remove_char(tok, 0x200C);
    for (const char32_t* end : {U"ను", U"ని", U"కు", U"కి", U"లో", U"గా", U"తో", U"పై"}) {
      const U32 e = end;
      if (ends_with(base_tok, e) && in("_COUNT_NOUNS", base_tok.substr(0, base_tok.size() - e.size()))) {
        base_tok.resize(base_tok.size() - e.size());
        break;
      }
    }
    if (plural && in("_COUNT_NOUNS", base_tok)) return done(rep_cut + U" " + tok);
    if (rep == U"ఒకటి" && in("_COUNT_NOUNS", tok)) return done(U"ఒక " + get("_NOUN_SINGULAR", tok, tok));
    if (in("_PP_SPACED", tok)) return done((plural ? rep_cut : rep) + U" " + tok);
    if (!in("_PP_GLUE", tok)) return false;
    if (last == U"శాతం" && (tok == U"కి" || tok == U"కు")) return done(rep_cut + U"ానికి");
    if (plural) return done(rep_cut + (tok == U"ని" ? U32(U"ను") : tok));
    return done(rep + tok);
  }
};

// ------------------------------------------------------------------ data shared by all languages
struct Common {
  std::set<U32> street_words, acronyms, units, en_scales, elements, chemicals, uri_acronyms, spell_units;
  std::vector<U32> paisa_words, tamil_months, tamil_ordinals, rules_tamil_months, uri_prefixes, uri_suffixes;
  Pairs currency_codes, dash;
  std::map<std::string, std::unique_ptr<Regex32>> re;  // emoji_re and the patterns of rules.py
};

struct Span {
  int prio;
  size_t s, e;
  U32 rep;
};
using Spans = std::vector<Span>;

const U32 kZwnj = U"\u200c";

}  // namespace

// Also what a pack of an earlier version gets: Android's had these files with less in them.
const char* const kPrepareAgain =
    " (prepare the model pack again: run `multimodal rm mithi`, then `multimodal pull mithi`, and follow its "
    "instructions)";

struct MayaImpl {
  std::string dir;
  Common C;
  std::map<std::string, Lang> langs;
  std::mutex mu;
  std::map<std::string, std::unique_ptr<Regex32>> cache;

  // -------------------------------------------------------------- regex
  const Regex32& R(const std::string& p, uint32_t flags = 0) {
    auto& r = cache[p + "#" + std::to_string(flags)];
    if (!r) {
      std::string err;
      auto made = std::make_unique<Regex32>(p, &err, flags);
      if (!made->ok()) throw std::runtime_error(err + " in " + p);
      r = std::move(made);
    }
    return *r;
  }
  std::vector<M> find(const std::string& p, const U32& t, uint32_t flags = 0) { return R(p, flags).finditer(t); }
  bool search(const std::string& p, const U32& t, uint32_t flags = 0) {
    M m;
    return R(p, flags).search(t, 0, &m);
  }
  bool full(const std::string& p, const U32& t) {
    M m;
    return R("(?:" + p + ")\\z").search(t, 0, &m, true);
  }
  U32 sub(const std::string& p, const U32& t, const U32& with, uint32_t flags = 0) {  // literal replacement
    return R(p, flags).sub_fn(t, [&](const U32&, const M&) { return with; });
  }
  std::vector<U32> words(const std::string& p, const U32& t) {  // re.findall without groups
    std::vector<U32> o;
    for (const M& m : find(p, t)) o.push_back(t.substr(m.s, m.e - m.s));
    return o;
  }
  const Regex32& shared(const char* name) { return *C.re.at(name); }
  bool shared_search(const char* name, const U32& t) {
    M m;
    return shared(name).search(t, 0, &m);
  }

  // -------------------------------------------------------------- Normalizer helpers
  U32 digits_spelled(const Lang& L, const U32& d, bool comma = true) {
    std::vector<U32> w;
    for (char32_t c : d) {
      if (!isdecimal(c)) throw std::runtime_error("not a digit");
      w.push_back(L.one(decimal_value(c)));
    }
    return join(w, comma ? U", " : U" ");
  }
  U32 letters_spelled(const Lang& L, const U32& letters) {
    std::vector<U32> w;
    for (char32_t c : letters) w.push_back(L.letter(U32(1, c)));
    return join(w, U" ");
  }
  U32 spell_alnum(const Lang& L, const U32& token) {
    std::vector<U32> parts;
    for (char32_t c : token) {
      if (isdecimal(c)) parts.push_back(L.one(decimal_value(c)));
      else if (is_alpha_ascii(c)) parts.push_back(L.letter(U32(1, c)));
    }
    return join(parts, U", ");
  }
  U32 spell_model_segment(const Lang& L, const U32& seg) {
    std::vector<U32> out;
    for (const U32& run : words("[A-Za-z]+|\\d+", seg)) {
      if (!all_digits(run)) out.push_back(letters_spelled(L, run));
      else if (run.size() == 1 || (ends_with(run, U"00") && strip_zeros(run).size() >= 3)) out.push_back(L.cardinal(run));
      else out.push_back(digits_spelled(L, run, false));
    }
    return join(out, U" ");
  }
  U32 number_words(const Lang& L, const U32& s) {
    if (!s.empty() && (s[0] == U'-' || s[0] == U'+'))
      return L.sym(s[0] == U'-' ? "minus" : "plus") + U" " + number_words(L, s.substr(1));
    const U32 n = remove_char(s, U',');
    const size_t dot = n.find(U'.');
    if (dot != U32::npos) return L.decimal(n.substr(0, dot), n.substr(dot + 1));
    return L.cardinal(n);
  }
  std::vector<U32> context_words(const U32& t) { return words("[\\w#\u0900-\u0DFF']+", t); }
  bool keyword_before(const U32& text, size_t start, const std::set<U32>& kws, size_t window = 3) {
    const auto toks = context_words(lower(remove_char(sentence_before(text, start), 0x200C)));
    for (size_t k = toks.size() > window ? toks.size() - window : 0; k < toks.size(); ++k)
      if (kws.count(strip_chars(toks[k], U"#'"))) return true;
    return false;
  }
  bool month_index(const Lang& L, const U32& token, int* mo = nullptr) {
    const auto it = L.month_lookup.find(lower(strip(token)));
    if (it == L.month_lookup.end()) return false;
    if (mo) *mo = it->second;
    return true;
  }
  static const char* period_for_hour(long long h) {
    if (h >= 4 && h < 12) return "morning";
    if (h >= 12 && h < 16) return "afternoon";
    if (h >= 16 && h < 20) return "evening";
    return "night";
  }
  U32 time_words(const Lang& L, long long h, long long m, const std::string& period) {
    if (L.code != "en" && (h == 0 || h > 12))
      return fmt(L.s(m ? "TIME_HM" : "TIME_ON_HOUR"), {{"h", L.cardinal(h)}, {"m", L.cardinal(m)}});
    return L.time_phrase(h, m, period);
  }

  // -------------------------------------------------------------- _preclean
  U32 preclean(const Lang& L, U32 t) {
    t = ascii_digits(t);
    t = replace(t, U"\u2212", U"-");
    for (char32_t c : {0x200B, 0x200E, 0x200F, 0xFEFF}) t = remove_char(t, c);
    t = sub("[\"“”„]+", t, U"");
    t = sub("(?<=[\\s(।,—–-])['‘’](?![A-Za-z]['‘’])(?=\\S)", t, U"");
    t = sub("^['‘’](?![A-Za-z]['‘’])(?=\\S)", t, U"");
    t = sub("(?<=\\S)(?<!['‘’][A-Za-z])['‘’](?=[\\s,।.!?;:)]|$)", t, U"");
    t = sub("#{2,}", t, U" ");
    t = sub("\\s*(?:…|‥|\\.{2,})\\s*", t, U", ");
    t = sub("\\s*[()]\\s*", t, U", ");
    t = sub("(?<!:)/{2,}", t, U" ");
    if (!L.s("NUMBER_WORD").empty()) t = sub("\\b[Nn][Oo]s?\\.\\s*(?=\\d)", t, L.s("NUMBER_WORD") + U" ");
    const auto abbrev = L.dict.find("ABBREV_UNITS");
    if (abbrev != L.dict.end())
      for (const auto& [ab, word] : abbrev->second)
        t = sub("(?<![\\w-])" + to_utf8(ab) + "(?:\\.(?=\\s+\\S))?(?![\\w-])", t, word, I);
    t = sub("^[,\\s]+", t, U"");
    t = shared("emoji_re").sub(t, U" ");
    t = sub("(?<=[\\d])\\s*[–—]\\s*(?=[\\d])", t, U"–");
    t = sub("\\s+[–—]\\s+(?=\\d)", t, U" – ");
    t = sub("[—]", t, U" ");
    t = sub("(?<![\\d\\s])[–](?![\\d\\s])", t, U" ");
    return sub("[ \\t]{2,}", t, U" ");
  }
  // -------------------------------------------------------------- validate_text
  static void calendar_check(long long day, long long month, long long year, bool span, size_t s, size_t e) {
    static const int days[] = {31, 29, 31, 30, 31, 30, 31, 31, 30, 31, 30, 31};
    const bool leap = year % 4 == 0 && (year % 100 != 0 || year % 400 == 0);
    if (year >= 1 && year <= 9999 && month >= 1 && month <= 12 && day >= 1 &&
        day <= days[month - 1] - (month == 2 && !leap ? 1 : 0))
      return;
    if (span) throw at(s, e);
    throw NormError{};
  }

  void validate(const Lang& L, const U32& text) {
    if (text.size() > 20000) throw NormError{};
    U32 t = ascii_digits(text);
    const auto g = [&](const M& m, int i) { return m.group(t, i); };
    const auto has = [](const M& m, int i) { return i < static_cast<int>(m.g.size()) && m.g[i].first >= 0; };
    const auto reject = [&](const std::string& p, uint32_t flags = 0) {
      M m;
      if (R(p, flags).search(t, 0, &m)) throw at(m.s, m.e);
    };
    reject("<\\s*(?:/?[A-Za-z_]|[!?])|[{}]|\\$\\{");
    for (size_t i = 0; i < t.size(); ++i) {
      const std::string cat = category_name(t[i]);
      if ((cat == "Cc" && t[i] != U'\n' && t[i] != U'\r' && t[i] != U'\t') || cat == "Co") throw at(i, i + 1);
    }
    for (const M& m : find("https?://\\S+|www\\.\\S+|\\b[\\w.%+\\-]+@[\\w.\\-]+\\.[A-Za-z]{2,}", t))
      std::fill(t.begin() + m.s, t.begin() + m.e, U' ');
    reject("[0-9]{31,}");
    reject("\\d{4}-\\d{2}-\\d{2}T\\d", I);
    for (const M& m : find("(?<![\\w.])[+-]?[0-9][0-9,]*(?:\\.[0-9]+)?", t)) {
      const U32 v = g(m, 0);
      size_t n = 0;
      for (char32_t c : v) n += isdecimal(c);
      if (n > 30) throw at(m.s, m.e);
      U32 whole = v;
      while (!whole.empty() && whole.back() == U',') whole.pop_back();
      whole = lstrip_chars(whole, U"+-−");
      whole = whole.substr(0, whole.find(U'.'));
      if (contains(whole, U',') && !full("[0-9]{1,3}(?:,[0-9]{3})+|[0-9]{1,2}(?:,[0-9]{2})*,[0-9]{3}", whole))
        throw at(m.s, m.e);
    }
    for (const M& m : find("(?<![\\w\\d])([0-9]{4})-([0-9]{1,2})-([0-9]{1,2})(?!\\d)", t))
      calendar_check(to_ll(g(m, 3)), to_ll(g(m, 2)), to_ll(g(m, 1)), true, m.s, m.e);
    for (const M& m : find("(?<![\\w\\d-])([0-9]{1,2})([/.-])([0-9]{1,2})\\2([0-9]{2,4})(?!\\d)", t)) {
      if (g(m, 4).size() != 4) throw at(m.s, m.e);  // ambiguous_year: no century is configured
      calendar_check(to_ll(g(m, 1)), to_ll(g(m, 3)), to_ll(g(m, 4)), true, m.s, m.e);
    }
    std::map<U32, int> months;
    for (size_t i = 0; i < C.tamil_months.size(); ++i) months[C.tamil_months[i]] = static_cast<int>(i + 1);
    for (const auto& kv : L.month_lookup) months[kv.first] = kv.second;
    std::vector<U32> names, ords = L.list.at("ORDINAL_INPUT_SUFFIXES");
    for (const auto& kv : months) names.push_back(kv.first);
    for (const char32_t* o : {U"st", U"nd", U"rd", U"th", U"ஆம்", U"ம்"}) ords.push_back(o);
    const std::string month_re = alternation(names), ord_re = alternation(ords);
    const auto month_of = [&](const U32& name) { return months.at(lower(name)); };
    for (const M& m : find("(?<!\\w)([0-9]{1,2})(?:-?(?:" + ord_re + "))?[ -]+(" + month_re +
                           ")(?!\\w)(?:[ ,\\-]+([0-9]{4}))?", t, I))
      calendar_check(to_ll(g(m, 1)), month_of(g(m, 2)), has(m, 3) ? to_ll(g(m, 3)) : 2000, true, m.s, m.e);
    for (const M& m : find("(?<!\\w)(" + month_re + ")[ -]+([0-9]{1,2})(?:-?(?:" + ord_re +
                           "))?(?!\\d)(?:,?\\s+([0-9]{4}))?", t, I))
      calendar_check(to_ll(g(m, 2)), month_of(g(m, 1)), has(m, 3) ? to_ll(g(m, 3)) : 2000, true, m.s, m.e);
    const std::string tamil = to_utf8(join(C.tamil_months, U"|"));
    for (const M& m : find("(" + tamil + ")\\s+(\\d{1,2})(?:-?(?:ஆம்|ம்))?(?:\\s*தேதி)?(?:\\s+(\\d{4}))?", t))
      calendar_check(to_ll(g(m, 2)), months.at(g(m, 1)), has(m, 3) ? to_ll(g(m, 3)) : 2000, true, m.s, m.e);
    reject("\\b(?:on|by|before|after|date|due)\\s+[0-9]{1,2}/[0-9]{1,2}(?![/\\d])", I);
    reject("தேதி\\s+[0-9]{1,2}\\.\\s*[0-9]{4}");
    std::vector<U32> rupee;
    for (const auto& kv : L.dict.at("CURRENCY_WORDS")) if (kv.second == U"rupee") rupee.push_back(kv.first);
    rupee.push_back(U"INR");
    rupee.push_back(U"Rs");
    const std::string prefix = "(?:₹|(?<!\\w)(?:" + alternation(rupee) + ")\\.?)";
    reject(prefix + "\\s*[+-]?[0-9][0-9,.]*\\s*(?:" + alternation(C.paisa_words) + ")(?=$|[\\s.,!?;।॥-])", I);
    reject("(?:" + prefix + "|[$€£]|\\b(?:USD|EUR|GBP))\\s*[+-]?[0-9][0-9,.]*\\s*%", I);
    for (const M& m : find("(?<![\\w:])([0-9]{1,3}):([0-9]{2}):([0-9]{2})(?![\\d:])", t))
      if (to_ll(g(m, 2)) > 59 || to_ll(g(m, 3)) > 59) throw at(m.s, m.e);
    U32 nd = t;
    for (const M& m : find("[0-9]+:[0-9]{2}:[0-9]{2}", t)) std::fill(nd.begin() + m.s, nd.begin() + m.e, U' ');
    for (const M& m : find("(?<![\\w:])([0-9]{1,2})(?:[:.]([0-9]{2}))?\\s*(a\\.?m\\.?|p\\.?m\\.?)(?!\\w)|"
                           "(?<![\\w:])([0-9]{1,2}):([0-9]{2})(?![\\d:])", nd, I)) {
      bool valid;
      if (has(m, 1)) {
        const long long h = to_ll(m.group(nd, 1));
        valid = h >= 1 && h <= 12 && to_ll(m.group(nd, 2)) < 60;
      } else {
        if (search("\\b(?:ratio|odds|proportion)\\b", sentence_before(nd, m.s), I)) continue;
        valid = to_ll(m.group(nd, 4)) < 24 && to_ll(m.group(nd, 5)) < 60;
      }
      if (!valid) throw at(m.s, m.e);
    }
  }

  // -------------------------------------------------------------- matchers (names and order as _gather)
  U32 spell_uri(const Lang& L, const U32& part) {
    static const std::map<U32, U32> spoken = {{U"?", U"question mark"}, {U"=", U"equals"}, {U"&", U"ampersand"},
                                              {U"#", U"hash"}, {U"%", U"percent"}, {U":", U"colon"},
                                              {U"~", U"tilde"}, {U"-", U"dash"}};
    std::vector<U32> out;
    for (const U32& run : words("[^\\W\\d_]+|\\d+|[^\\w\\s]|_", part)) {
      U32 w;
      // str.isdigit, as the reference: a superscript is a "digit" it cannot spell, so the piece is kept as written
      if (std::all_of(run.begin(), run.end(), [](char32_t c) { return isdigit(c); })) w = digits_spelled(L, run, false);
      else if (run == U".") w = L.sym("dot");
      else if (run == U"_") w = L.sym("underscore");
      else if (run == U"@") w = L.sym("at");
      else if (run == U"/") w = L.sym("slash");
      else if (run == U"+") w = L.sym("plus");
      else if (const auto it = spoken.find(run); it != spoken.end()) w = it->second;
      else if (lower(run) == U"www") w = letters_spelled(L, U"WWW");
      else if (run.size() == 1 || L.find("ABBREV_UNITS", upper(run))) w = letters_spelled(L, upper(run));
      else w = run;
      if (!w.empty()) out.push_back(w);
    }
    return join(out, U" ");
  }

  void m_email(const Lang& L, const U32& t, int p, Spans* out) {
    for (const M& m : find("\\b[A-Za-z0-9._%+\\-]+@[A-Za-z0-9.\\-]+\\.[A-Za-z]{2,}\\b", t))
      out->push_back({p, m.s, m.e, spell_uri(L, m.group(t, 0))});
  }
  void m_url(const Lang& L, const U32& t, int p, Spans* out) {  // as patched by lexicon.py (L3)
    for (const M& m : find("https?://[^\\s<>]+|www\\.[^\\s<>]+"
                           "|\\b[A-Za-z][\\w\\-]*(?:\\.[A-Za-z0-9][\\w\\-]*)*\\.(?:com|org|net|ai|io|co|dev|app|edu|gov|in)"
                           "(?:\\.(?:in|uk|us))?(?:[/?#][^\\s<>]*)?(?![\\w]|\\.\\w)", t)) {
      U32 token = m.group(t, 0);
      while (!token.empty() && contains(U32(U".,!?;)"), token.back())) token.pop_back();
      out->push_back({p, m.s, m.s + token.size(), spell_uri(L, sub("^https?://", token, U""))});
    }
    for (const M& m : find("(?<![\\w.@])[A-Za-z][\\w\\-]*\\.[\\w.\\-]*@[A-Za-z][A-Za-z0-9]{1,15}(?![\\w@]|\\.\\w)", t))
      out->push_back({p, m.s, m.e, spell_uri(L, m.group(t, 0))});
  }
  void m_handle(const Lang& L, const U32& t, int p, Spans* out) {
    for (const M& m : find("(?<![\\w.])@([A-Za-z](?:[\\w.]*\\w)?)", t))
      out->push_back({p, m.s, m.e, L.sym("at") + U" " + spell_uri(L, m.group(t, 1))});
  }

  void m_comparison(const Lang& L, const U32& t, int p, Spans* out) {
    static const std::map<std::string, U32> ors = {{"hi", U"या"}, {"te", U"లేదా"}, {"ta", U"அல்லது"}, {"bn", U"বা"},
                                                   {"gu", U"અથવા"}, {"kn", U"ಅಥವಾ"}, {"ml", U"അല്ലെങ്കിൽ"},
                                                   {"mr", U"किंवा"}, {"or", U"କିମ୍ବା"}, {"pa", U"ਜਾਂ"}};
    const std::string number = "[+-]?\\d+(?:,\\d{2,3})*(?:\\.\\d+)?";
    const std::string operand = "(?:₹\\s*)?" + number + "(?:\\s*%)?";
    const auto spoken = [&](const U32& token) {
      const U32 s = strip(token);
      if (starts_with(s, U"₹")) return L.join_amount(number_words(L, strip(s.substr(1))), L.sym("rupee"));
      if (ends_with(s, U"%")) return number_words(L, strip(s.substr(0, s.size() - 1))) + U" " + L.sym("percent");
      return number_words(L, s);
    };
    for (const M& m : find("(?<![\\w.])(?:(?P<left>" + operand + ")\\s*)?(?P<op><=|>=|≤|≥|<|>)\\s*(?P<right>" +
                           operand + ")", t)) {
      const U32 op = m.group(t, 2);
      U32 comparison = L.sym(starts_with(op, U"<") || op == U"≤" ? "lt" : "gt");
      if (op.size() > 1 || op == U"≤" || op == U"≥")
        comparison += L.code == "en" ? U32(U" or equal to") : U" " + ors.at(L.code) + U" " + L.sym("equals");
      const U32 left = m.g[1].first >= 0 ? spoken(m.group(t, 1)) + U" " : U32();
      const U32 right = spoken(m.group(t, 3));
      out->push_back({p, m.s, m.e, left + (L.code == "en" ? comparison + U" " + right : right + U" " + comparison)});
    }
  }

  // time groups, from `base`: lead period, hour, minutes, am/pm, marker, trailing period
  std::string time_pattern(const Lang& L) {
    const std::string &P = L.period_re, &MK = L.marker_re;
    return "(?:(?<!\\w)(" + P + ")\\s+)?(\\d{1,2})(?=:\\d{2}|\\.\\d{2}\\s*(?:AM|PM|am|pm|a\\.m\\.|p\\.m\\.)(?![A-Za-z])"
           "|\\s*(?:AM|PM|am|pm|a\\.m\\.|p\\.m\\.)(?![A-Za-z])|\\s*(?:" + MK + ")(?!\\w))(?:[.:](\\d{2}))?"
           "(?:\\s*(AM|PM|am|pm|a\\.m\\.|p\\.m\\.))?(?:\\s*(" + MK + ")(?!\\w))?(?:\\s+(" + P + ")(?!\\w))?";
  }
  struct Clock {
    U32 lead, h, mm, ampm, marker, trail;
    bool has_h, has_mm;
  };
  static Clock clock_at(const U32& t, const M& m, int base) {
    return {m.group(t, base), m.group(t, base + 1), m.group(t, base + 2), m.group(t, base + 3), m.group(t, base + 4),
            m.group(t, base + 5), !m.group(t, base + 1).empty(), !m.group(t, base + 2).empty()};
  }
  void resolve_time(const Lang& L, const Clock& c, long long* h_out, long long* m_out, std::string* period) {
    const long long h = to_ll(c.h), m = c.has_mm ? to_ll(c.mm) : 0;
    const U32 src = !c.lead.empty() ? c.lead : c.trail;
    period->clear();
    if (!src.empty()) *period = to_utf8(L.get("PERIOD_DETECT", src, U32()));
    *h_out = h;
    *m_out = m;
    if (L.code != "en" && c.ampm.empty() && src.empty()) return;
    const auto ap = L.dict.find("AMPM_WORDS");
    const bool speaks_ampm = ap != L.dict.end() && !ap->second.empty();
    if (!c.ampm.empty()) {
      const U32 a = remove_char(lower(c.ampm), U'.');
      const long long h24 = h % 12 + (a == U"pm" ? 12 : 0);
      if (!speaks_ampm && period->empty()) *period = period_for_hour(h24);
    } else if ((h > 12 || h == 0) && !speaks_ampm && period->empty()) {
      *period = period_for_hour(h);
    }
    if (speaks_ampm && c.ampm.empty() && (h > 12 || h == 0)) return;
    *h_out = h % 12 ? h % 12 : 12;
  }

  void m_time_range(const Lang& L, const U32& t, int p, Spans* out) {
    const std::string pat = time_pattern(L);
    for (const M& m : find("(" + pat + ")\\s*[–\\-]\\s*(" + pat + ")", t, I)) {
      const Clock l = clock_at(t, m, 2), r = clock_at(t, m, 9);
      if (!l.has_h || !r.has_h) continue;
      if (!((!l.ampm.empty() || !l.marker.empty() || l.has_mm) && (!r.ampm.empty() || !r.marker.empty() || r.has_mm)))
        continue;
      long long h1, m1, h2, m2;
      std::string p1, p2;
      resolve_time(L, l, &h1, &m1, &p1);
      resolve_time(L, r, &h2, &m2, &p2);
      U32 a = time_words(L, h1, m1, p1), b = time_words(L, h2, m2, p2);
      const auto ap = L.dict.find("AMPM_WORDS");
      if (ap != L.dict.end() && !ap->second.empty()) {
        if (!l.ampm.empty()) a = (m1 == 0 ? L.one(h1) : a) + U" " + L.need("AMPM_WORDS", remove_char(lower(l.ampm), U'.'));
        if (!r.ampm.empty()) b = (m2 == 0 ? L.one(h2) : b) + U" " + L.need("AMPM_WORDS", remove_char(lower(r.ampm), U'.'));
      }
      U32 rep = fmt(L.s("RANGE_TO"), {{"a", a}, {"b", b}});
      const U32& to = L.s("RANGE_TO");
      const size_t at_b = to.rfind(U"{b}");
      const U32 word = strip(at_b == U32::npos ? to : to.substr(at_b + 3));
      M after;
      if (!word.empty() && R("\\s*" + escape_re(word) + "(?!\\w)").search(slice(t, m.e, U32::npos), 0, &after, true))
        rep = rstrip(rep.substr(0, rep.size() - word.size()));
      out->push_back({p, m.s, m.e, rep});
    }
  }

  void m_duration(const Lang& L, const U32& t, int p, Spans* out) {
    const U32 sec = L.get("SYM", U"second", U"seconds"), hours = L.get("ABBREV_UNITS", U"HRS", U"hours");
    for (const M& m : find("\\b(\\d{1,3}):(\\d{2}):(\\d{2})\\b", t)) {
      const long long v[] = {to_ll(m.group(t, 1)), to_ll(m.group(t, 2)), to_ll(m.group(t, 3))};
      if (v[1] > 59 || v[2] > 59) continue;
      const U32 units[] = {hours, L.sym("minute"), sec};
      std::vector<U32> parts;
      for (int i = 0; i < 3; ++i) {
        if (!v[i]) continue;
        U32 unit = units[i];
        if (v[i] == 1 && L.code == "en")
          while (!unit.empty() && unit.back() == U's') unit.pop_back();
        parts.push_back(L.join_amount(L.cardinal(v[i]), unit));
      }
      out->push_back({p, m.s, m.e, parts.empty() ? L.join_amount(L.cardinal(0LL), sec) : join(parts, U" ")});
    }
  }

  void m_time_verbalized(const Lang& L, const U32& t, int p, Spans* out) {
    for (const M& m : find("\\b(\\d{1,2})\\s*(?:" + L.marker_re + ")\\s+(\\d{1,2})\\s*(" + L.minute_re + ")(?!\\w)", t)) {
      const long long h = to_ll(m.group(t, 1)), mm = to_ll(m.group(t, 2));
      if (h > 23 || mm > 59) continue;
      U32 rep = time_words(L, h, mm, "");
      const U32 sfx = L.get("MARKER_SUFFIXES", m.group(t, 3), U32());
      U32 merged;
      if (!sfx.empty() && L.attach(rep, sfx, &merged) && !merged.empty()) rep = merged;
      out->push_back({p, m.s, m.e, rep});
    }
  }

  void m_time(const Lang& L, const U32& t, int p, Spans* out) {
    for (const M& m : find(time_pattern(L), t, I)) {
      const Clock c = clock_at(t, m, 1);
      if (!c.has_h) continue;
      const long long hh = to_ll(c.h), mm = c.has_mm ? to_ll(c.mm) : 0;
      const bool is_hhmm = c.has_mm && mm <= 59 && hh < 24, period_word = !c.lead.empty() || !c.trail.empty();
      if (!(!c.ampm.empty() || !c.marker.empty() || (period_word && (is_hhmm || !c.has_mm))) &&
          !(is_hhmm && hh > 12) && !(is_hhmm && !keyword_before(t, m.s, L.ratio_kws, 4)))
        continue;
      if (!c.has_mm && c.ampm.empty() && c.marker.empty()) continue;
      if ((c.has_mm && mm > 59) || hh > 23) continue;
      long long h12, mnt;
      std::string period;
      resolve_time(L, c, &h12, &mnt, &period);
      const U32 src = !c.lead.empty() ? c.lead : c.trail;
      U32 rep = !src.empty() ? src + U" " + L.time_phrase(h12, mnt, "") : time_words(L, h12, mnt, period);
      if (!c.ampm.empty()) {
        const U32 w = L.get("AMPM_WORDS", remove_char(lower(c.ampm), U'.'), U32());
        if (!w.empty()) rep = (mnt == 0 ? L.one(h12) : rep) + U" " + w;
      }
      const U32 sfx = L.get("MARKER_SUFFIXES", c.marker, U32());
      U32 merged;
      if (!sfx.empty() && L.attach(rep, sfx, &merged) && !merged.empty()) rep = merged;
      out->push_back({p, m.s, m.e, rep});
    }
  }

  void m_tamil_date(const Lang& L, const U32& t, int p, Spans* out) {
    if (L.code != "en" && L.code != "ta") return;
    const std::string months = to_utf8(join(C.tamil_months, U"|"));
    for (const M& m : find("(?<!\\w)(" + months + ")\\s+(\\d{1,2})(?:-?(?:ஆம்|ம்))?(?![\\dA-Za-z])(?:\\s*தேதி)?", t)) {
      const long long d = to_ll(m.group(t, 2));
      if (d >= 1 && d <= 31) out->push_back({p, m.s, m.e, m.group(t, 1) + U" " + C.tamil_ordinals.at(d) + U" தேதி"});
    }
    for (const M& m : find("(?<!\\w)(\\d+)-?(?:ஆம்|ம்)(?![\\w\u0B80-\u0BFF])", t)) {
      const U32 n = strip_zeros(m.group(t, 1));
      const long long d = n.size() > 2 ? 99 : to_ll(n);
      if (d >= 1 && d <= 31) {
        out->push_back({p, m.s, m.e, C.tamil_ordinals.at(d)});
      } else if (L.code == "en") {
        NormError err = at(m.s, m.e);
        err.has_source = true;
        err.source = t;
        throw err;
      } else {
        out->push_back({p, m.s, m.e, L.ordinal(n, U"ஆம்")});
      }
    }
  }

  U32 date_words(const Lang& L, long long day, long long month, bool has_year, long long year,
                 const U32* ordinal = nullptr, bool month_first = false) {
    U32 out;
    if (L.code == "ta") {
      out = L.month(month) + U" " + C.tamil_ordinals.at(day) + U" தேதி";
    } else {
      U32 day_words;
      if (ordinal && !ordinal->empty())
        day_words = L.ordinal(num(day), L.in("ORDINAL_INPUT_SUFFIXES", *ordinal) ? *ordinal : U32());
      else
        day_words = L.cardinal(day);
      out = month_first && L.code != "en" ? L.month(month) + U" " + day_words : day_words + U" " + L.month(month);
    }
    return has_year ? out + U" " + L.year(year) : out;
  }

  void m_date(const Lang& L, const U32& t, int p, Spans* out) {
    const auto g = [&](const M& m, int i) { return m.group(t, i); };
    for (const M& m : find("\\b(\\d{1,2})[-–](\\d{1,2})\\s+(" + L.month_re + ")(?!\\w)(?:\\s+(\\d{4}))?", t, I)) {
      int mo = 0;
      if (!month_index(L, g(m, 3), &mo)) throw NormError{};
      const bool has_year = !g(m, 4).empty();
      for (int k : {1, 2}) calendar_check(to_ll(g(m, k)), mo, has_year ? to_ll(g(m, 4)) : 2000, false, 0, 0);
      U32 rep = fmt(L.s("RANGE"), {{"a", L.cardinal(g(m, 1))}, {"b", L.cardinal(g(m, 2))}}) + U" " + L.month(mo);
      if (has_year) rep += U" " + L.year(to_ll(g(m, 4)));
      out->push_back({p, m.s, m.e, rep});
    }
    for (const M& m : find("(?<![\\w-])(\\d{4})-(\\d{1,2})-(\\d{1,2})(?![\\d-])", t))
      out->push_back({p, m.s, m.e, date_words(L, to_ll(g(m, 3)), to_ll(g(m, 2)), true, to_ll(g(m, 1)))});
    for (const M& m : find("\\b(\\d{1,2})([/.\\-])(\\d{1,2})\\2(\\d{2,4})\\b(?![/A-Za-z-])", t)) {
      const long long d = to_ll(g(m, 1)), mo = to_ll(g(m, 3)), y = to_ll(g(m, 4));
      if (d < 1 || d > 31 || mo < 1 || mo > 12) continue;
      if (g(m, 4).size() == 2) throw NormError{};  // no century configured
      out->push_back({p, m.s, m.e, date_words(L, d, mo, true, y)});
    }
    for (const M& m : find("\\b(\\d{1,2})(?:-?(" + L.ord_suffix_re + "))?[\\-\\s](" + L.month_re +
                           ")(?!\\w)(?:[\\-\\s,]+(\\d{4}))?", t, I)) {
      const long long d = to_ll(g(m, 1));
      int mo = 0;
      if (!month_index(L, g(m, 3), &mo) || d < 1 || d > 31) continue;
      const U32 suffix = g(m, 2);
      out->push_back({p, m.s, m.e, date_words(L, d, mo, !g(m, 4).empty(), to_ll(g(m, 4)), &suffix)});
    }
    for (const M& m : find("\\b(" + L.month_re + ")\\s+(\\d{1,2})(?:-?(" + L.ord_suffix_re +
                           "))?(?:,?\\s+(\\d{4}))?(?!\\d)", t, I)) {
      const long long d = to_ll(g(m, 2));
      int mo = 0;
      if (!month_index(L, g(m, 1), &mo) || d < 1 || d > 31) continue;
      const U32 suffix = g(m, 3);
      out->push_back({p, m.s, m.e, date_words(L, d, mo, !g(m, 4).empty(), to_ll(g(m, 4)), &suffix, true)});
    }
  }

  U32 currency_key(const Lang& L, const U32& token) {  // _cur_key
    U32 t = strip(token);
    while (!t.empty() && t.back() == U'.') t.pop_back();
    t = upper(strip(t));
    U32 key;
    for (const auto& kv : C.currency_codes) if (kv.first == t) key = kv.second;
    if (key.empty()) key = L.get("CURRENCY_WORDS", t, L.get("CURRENCY_WORDS", t + U".", U"rupee"));
    return key;
  }

  void m_currency_range(const Lang& L, const U32& t, int p, Spans* out) {
    for (const M& m : find("(?<!\\w)([+-]?)(" + L.currency_re + ")\\s*([+-]?\\d+(?:,\\d{2,3})*(?:\\.\\d+)?)\\s*[–\\-]\\s*"
                           "([+-]?\\d+(?:,\\d{2,3})*(?:\\.\\d+)?)(?!\\d|[.,]\\d)", t, I)) {
      const U32 sign = m.group(t, 1), first = m.group(t, 3);
      if (!sign.empty() && (first[0] == U'-' || first[0] == U'+')) {
        NormError err = at(m.s, m.e);
        err.has_source = true;
        err.source = t;
        throw err;
      }
      const U32 a = number_words(L, sign + first), b = number_words(L, m.group(t, 4));
      out->push_back({p, m.s, m.e, fmt(L.s("RANGE"), {{"a", a}, {"b", L.join_amount(b, L.need("SYM", currency_key(L, m.group(t, 2))))}})});
    }
  }

  void m_bare_rupee_suffix(const Lang& L, const U32& t, int p, Spans* out) {
    for (const M& m : find("(?<![\\w₹.])(\\d+(?:,\\d{2,3})*(?:\\.\\d+)?)\\s?/-", t))
      out->push_back({p, m.s, m.e, L.join_amount(number_words(L, remove_char(m.group(t, 1), U',')), L.sym("rupee"))});
  }

  void m_currency(const Lang& L, const U32& t, int p, Spans* out) {
    const std::string pattern = "(?<!\\d)([+-]?)\\s*(₹|\\$|€|£|(?<!\\w)(?:" + L.currency_re + "))"
        "\\s*([+-]?)(\\d+(?:,\\d{2,3})*(?:\\.\\d+)?)(?:\\s*(" + L.scale_re + ")" +
        R"re((?:((?:ां|ं)?(?:चा|ची|चे|च्या|त|ना|हून|पर्यंत|मध्ये))|(?![ऀ-ःऺ-ॏঀ-ঃা-্ਁ-ਃਾ-੍ઁ-ઃા-્ଁ-ଃା-୍ஂா-்ఀ-ఄా-ౌಁ-ಃಾ-ೌഀ-ഃാ-ൌ]))(?![A-Za-z0-9]))?(?:\s?/-)?)re";
    for (const M& m : find(pattern, t, I)) {
      const U32 sign1 = m.group(t, 1), sign2 = m.group(t, 3), scale = m.group(t, 5);
      if (!sign1.empty() && !sign2.empty()) {
        NormError err = at(m.s, m.e);
        err.has_source = true;
        err.source = t;
        throw err;
      }
      const U32 key = currency_key(L, m.group(t, 2));
      const U32& cur = L.need("SYM", key);
      const bool rupee = key == U"rupee";
      const U32 n = remove_char(m.group(t, 4), U',');
      const size_t dot = n.find(U'.');
      U32 rep;
      if (dot != U32::npos && scale.empty() && n.size() - dot - 1 == 2) {
        const U32 ip = n.substr(0, dot), fp = n.substr(dot + 1);
        const U32 main = L.cardinal(ip);
        const U32 subunit = rupee ? L.get("SYM", U"paisa", U32()) : L.sym("cent");
        // the one difference from the reference: "one dollar", "one cent"
        const bool dollar = L.code == "en" && key == U"dollar";
        const auto amount = [&](const U32& words, const U32& noun) {
          return L.join_amount(words, dollar && words == L.one(1) ? noun.substr(0, noun.size() - 1) : noun);
        };
        if (strip_chars(fp, U"0").empty()) rep = L.join_amount(main, cur);
        else if (!subunit.empty()) rep = amount(main, cur) + U" " + amount(L.cardinal(fp), subunit);
        else rep = L.join_amount(L.decimal(ip, fp), cur);
      } else {
        const U32 spoken = number_words(L, n);
        if (scale.empty()) {
          rep = L.join_amount(spoken, cur);
        } else {
          const U32 sl = lower(scale);
          U32 canon = L.get("SCALE_WORDS", scale, U32()), scale_word;
          if (canon.empty() && C.en_scales.count(sl)) {
            scale_word = scale;
          } else {
            if (canon.empty())
              canon = sl == U"cr" || contains(sl, U"crore") ? U"crore" : contains(sl, U"lakh") ? U"lakh" : U"thousand";
            scale_word = L.scale_noun(to_utf8(canon), n);
          }
          rep = L.join_amount(L.join_amount(spoken, scale_word), cur);
          U32 merged;
          if (m.g[6].first >= 0 && L.attach(rep, m.group(t, 6), &merged) && !merged.empty()) rep = merged;
        }
      }
      const U32 sign = !sign1.empty() ? sign1 : sign2;
      if (!sign.empty()) rep = L.sym(sign == U"-" ? "minus" : "plus") + U" " + rep;
      const bool space = isspace(t[m.s]) || (m.s > 0 && isalnum(t[m.s - 1]));
      out->push_back({p, m.s, m.e, (space ? U" " : U"") + rep});
    }
  }

  void m_amount_context(const Lang& L, const U32& t, int p, Spans* out) {
    std::string units = "rupees?|rs\\.?|inr|dollars?|usd|euros?|pounds?|paise|paisa|cents?|"
                        "ரூபாய்|பைசா|रुपये|रुपया|रुपए|రూ\\.?|రూపాయలు|രൂപ|";
    std::string native;
    for (const auto& kv : L.dict.at("CURRENCY_WORDS")) native += (native.empty() ? "" : "|") + escape_re(kv.first);
    units += native;
    for (const M& m : find("(?<![\\w.])([+-]?\\d[\\d,]*(?:\\.\\d+)?)(?=\\s*(?:" + units + ")(?![A-Za-z]))", t, I))
      out->push_back({p, m.s, m.e, number_words(L, m.group(t, 1))});
    static const std::set<U32> labels = {U"balance", U"amount", U"payable", U"outstanding", U"payment", U"price",
                                         U"fee", U"pay", U"emi", U"தவணை"};
    static const std::set<U32> ids = {U"number", U"id", U"code", U"otp", U"pin"};
    for (const M& m : find("(?<![\\w.,+/-])\\d+(?:,\\d{2,3})*(?!\\w|[.,/-]\\d)", t)) {
      const auto toks = words("\\w+", lower(sentence_before(t, m.s)));
      bool label = false, id = false;
      for (size_t k = toks.size() > 3 ? toks.size() - 3 : 0; k < toks.size(); ++k) {
        label = label || labels.count(toks[k]);
        id = id || ids.count(toks[k]);
      }
      if (label && !id) out->push_back({p, m.s, m.e, number_words(L, m.group(t, 0))});
    }
  }

  void m_percent_range(const Lang& L, const U32& t, int p, Spans* out) {
    for (const M& m : find("\\b(\\d+(?:\\.\\d+)?)\\s*[–\\-]\\s*(\\d+(?:\\.\\d+)?)\\s*%", t)) {
      const U32 a = number_words(L, m.group(t, 1)), b = number_words(L, m.group(t, 2));
      out->push_back({p, m.s, m.e, fmt(L.s("RANGE"), {{"a", a}, {"b", b}}) + U" " + L.sym("percent")});
    }
  }
  void m_percent(const Lang& L, const U32& t, int p, Spans* out) {
    for (const M& m : find("(-?)(\\d+(?:,\\d{2,3})*(?:\\.\\d+)?)\\s*%", t)) {
      U32 w = number_words(L, m.group(t, 2));
      if (!m.group(t, 1).empty()) w = L.sym("minus") + U" " + w;
      out->push_back({p, m.s, m.e, w + U" " + L.sym("percent")});
    }
  }
  void m_negative(const Lang& L, const U32& t, int p, Spans* out) {
    for (const M& m : find("(?<![\\w.,-])-(\\d+(?:\\.\\d+)?)", t))
      out->push_back({p, m.s, m.e, L.sym("minus") + U" " + number_words(L, m.group(t, 1))});
  }

  void m_designation(const Lang& L, const U32& t, int p, Spans* out) {
    for (const M& m : find("\\b([A-Z][a-z]{2,})-([A-Za-z0-9]+)\\b", t)) {
      const U32 brand = m.group(t, 1), seg = m.group(t, 2);
      if (!search("\\d", seg) || month_index(L, seg) || month_index(L, brand)) continue;
      out->push_back({p, m.s, m.e, brand + U" " + spell_model_segment(L, seg)});
    }
    for (const M& m : find("\\b([A-Z][a-z]{2,})\\s+([A-Z]{1,4}-[A-Za-z0-9]+)\\b", t)) {
      const U32 brand = lower(m.group(t, 1)), seg = m.group(t, 2);
      if (L.id_keywords.count(brand) || L.label_words.count(brand) || !search("\\d", seg)) continue;
      out->push_back({p, static_cast<size_t>(m.g[2].first), static_cast<size_t>(m.g[2].second), spell_model_segment(L, seg)});
    }
  }

  bool chem_ok(const U32& tok) {
    if (C.chemicals.count(tok)) return true;
    size_t letters = 0;
    bool digits = false, known = true;
    for (const U32& piece : words("[A-Z][a-z]?|\\d+", tok)) {
      if (all_digits(piece)) digits = true;
      else { ++letters; known = known && C.elements.count(piece); }
    }
    if (!letters || !known) return false;
    return digits && letters >= 2;
  }

  void m_code(const Lang& L, const U32& t, int p, Spans* out) {
    for (const M& m : find("#?\\b(?=[A-Za-z0-9/-]*\\d)(?=[A-Za-z0-9/-]*[A-Za-z])[A-Za-z0-9]+(?:[-/][A-Za-z0-9]+)+"
                           "(?![A-Za-z0-9])", t)) {
      const U32 tok = lstrip_chars(m.group(t, 0), U"#");
      const auto parts = split_chars(tok, [](char32_t c) { return c == U'-' || c == U'/'; });
      bool any_month = false, rest_digits = true, prose = false;
      size_t alnum = 0;
      for (const U32& part : parts) {
        if (month_index(L, part)) any_month = true;
        else if (!all_digits(part)) rest_digits = false;
        prose = prose || full("[a-z][a-z]+|[A-Z][a-z]{2,}", part);
      }
      for (char32_t c : tok) alnum += isalnum(c);
      if ((any_month && rest_digits) || prose) continue;
      if (parts.size() == 2 && all_digits(parts[0]) && isalpha(parts[1]) && parts[1].size() >= 3) continue;
      if (parts.size() == 2 && all_digits(parts[0]) && C.units.count(upper(parts[1]))) continue;
      if (full("\\d{1,3}-?[A-Za-z]", tok) && keyword_before(t, m.s, L.label_words, 2)) continue;
      if (alnum <= 2) continue;
      out->push_back({p, m.s, m.e, spell_alnum(L, tok)});
    }
    for (const M& m : find("\\b(?=(?:[A-Za-z]*\\d){2})(?=[A-Za-z0-9]*[A-Za-z])[A-Za-z0-9]{5,}\\b", t)) {
      const U32 tok = m.group(t, 0);
      if (full("\\d+s", tok) || full("\\d+[x×]\\d+", tok)) continue;
      M m2;
      if (R("(?:\\d+([A-Za-z]{1,4}))\\z").search(tok, 0, &m2, true) && C.units.count(upper(m2.group(tok, 1)))) continue;
      if (full("(?:[A-Z][a-z]?\\d*)+", tok) && chem_ok(tok)) continue;
      out->push_back({p, m.s, m.e, spell_alnum(L, tok)});
    }
  }

  void m_vehicle_plate(const Lang& L, const U32& t, int p, Spans* out) {
    for (const M& m : find("\\b([A-Z]{2})[ -](\\d{1,2})[ -]([A-Z]{1,3})[ -](\\d{3,4})\\b", t)) {
      std::vector<U32> w;
      for (int k = 1; k <= 4; ++k)
        for (char32_t c : m.group(t, k)) w.push_back(isdecimal(c) ? L.one(decimal_value(c)) : L.letter(U32(1, c)));
      out->push_back({p, m.s, m.e, join(w, U", ")});
    }
  }

  void m_id_digits(const Lang& L, const U32& t, int p, Spans* out) {
    const auto any_id = [&](const std::vector<U32>& toks, size_t n) {
      for (size_t i = 0; i < toks.size() && i < n; ++i)
        if (L.id_keywords.count(toks[i])) return true;
      return false;
    };
    const auto after = [&](size_t e) { return context_words(lower(sentence_after(t, e))); };
    for (const M& m : find("(\\+?)(?:#?\\b\\d+(?:[-\\s]\\d+)+\\b|#\\s?\\d{3,}\\b|(?<![\\d.])(?<!\\d,)\\d{7,}(?![.,]?\\d))", t)) {
      const bool plus = !m.group(t, 1).empty();
      const U32 whole = m.group(t, 0), tok = lstrip_chars(whole, U"+# ");
      const auto groups = split_chars(tok, [](char32_t c) { return c == U'-' || isspace(c); });
      const U32 digits = join(groups, U"");
      const bool dash = contains(tok, U'-');
      bool long_group = false;
      for (const U32& g : groups) long_group = long_group || g.size() >= 4;
      bool is_id = (plus && digits.size() >= 8) || starts_with(whole, U"#") || (digits.size() >= 7 && !contains(tok, U' ')) ||
                   (long_group && groups.size() >= 2 && dash) || (groups.size() >= 3 && dash);
      if (!is_id) is_id = keyword_before(t, m.s, L.id_keywords) || any_id(after(m.e), 4);
      if (!is_id) continue;
      if (dash && groups.size() == 2 && groups[0].size() <= 3 && groups[1].size() <= 3 &&
          to_ll(groups[0]) < to_ll(groups[1]) && !keyword_before(t, m.s, L.id_keywords) && !any_id(after(m.e), 4))
        continue;
      U32 rep = digits_spelled(L, digits);
      if (plus) rep = L.sym("plus") + U" " + rep;
      out->push_back({p, m.s, m.e, rep});
    }
    std::set<U32> id_after = {U"dial", U"डायल"};
    for (const U32& w : L.list.at("ID_AFTER_WORDS")) id_after.insert(w);
    std::set<U32> year_words = {U"year"};
    for (const U32& w : L.list.at("YEAR_WORDS")) year_words.insert(lower(w));
    for (const M& m : find("(?<![\\d.])(?<!\\d,)\\d{3,6}(?![.,]?\\d)(?!s\\b)", t)) {
      const auto toks = after(m.e);
      bool dial = false;
      for (size_t i = 0; i < toks.size() && i < 6; ++i) dial = dial || id_after.count(toks[i]);
      const bool marked = dial ||
          (any_id(toks, 4) && !keyword_before(t, m.s, L.label_words, 2) && !keyword_before(t, m.s, year_words, 2)) ||
          (keyword_before(t, m.s, L.id_keywords) && !keyword_before(t, m.s, L.label_words, 2) &&
           !keyword_before(t, m.s, year_words, 2));
      if (marked) out->push_back({p, m.s, m.e, digits_spelled(L, m.group(t, 0))});
    }
  }

  void m_chem(const Lang& L, const U32& t, int p, Spans* out) {
    for (const M& m : find("\\b(?:[A-Z][a-z]?\\d*){1,8}\\b", t)) {
      const U32 tok = m.group(t, 0);
      if (tok.size() < 2 || C.acronyms.count(upper(tok)) || !chem_ok(tok)) continue;
      std::vector<U32> w;
      for (const U32& piece : words("[A-Z][a-z]?|\\d+", tok))
        w.push_back(all_digits(piece) ? L.cardinal(piece) : letters_spelled(L, upper(piece)));
      out->push_back({p, m.s, m.e, join(w, U" ")});
    }
  }

  U32 math_expr(const Lang& L, const U32& span) {
    const auto toks = words("\\d+(?:\\.\\d+)?|[A-Za-z]+|[=+\\-−×*÷/^]", span);
    const std::map<U32, const char*> ops = {{U"=", "equals"}, {U"+", "plus"}, {U"-", "minus"}, {U"−", "minus"},
                                            {U"×", "times"}, {U"*", "times"}, {U"÷", "divide"}, {U"/", "divide"}};
    std::vector<U32> out;
    for (size_t i = 0; i < toks.size(); ++i) {
      const U32& tok = toks[i];
      if (tok == U"^") {
        const U32 exp = i + 1 < toks.size() ? toks[i + 1] : U32();
        const U32 ew = !exp.empty() && isdecimal(exp[0]) ? number_words(L, exp) : letters_spelled(L, upper(exp));
        U32 base;
        if (!out.empty()) { base = out.back(); out.pop_back(); }
        out.push_back(fmt(L.s("POWER"), {{"base", base}, {"exp", ew}}));
        ++i;
      } else if (const auto it = ops.find(tok); it != ops.end()) {
        out.push_back(L.sym(it->second));
      } else if (isdecimal(tok[0])) {
        out.push_back(number_words(L, tok));
      } else {
        out.push_back(letters_spelled(L, upper(tok)));
      }
    }
    return join(out, U" ");
  }

  void m_math(const Lang& L, const U32& t, int p, Spans* out) {
    const auto spoken = [&](const U32& v) { return isdecimal(v[0]) ? number_words(L, v) : L.letter(v); };
    for (const M& m : find("(\\d+(?:\\.\\d+)?|[A-Za-z])\\s*\\^\\s*(\\d+|[A-Za-z])", t))
      out->push_back({p, m.s, m.e, fmt(L.s("POWER"), {{"base", spoken(m.group(t, 1))}, {"exp", spoken(m.group(t, 2))}})});
    for (const M& m : find("(\\d+(?:\\.\\d+)?|[A-Za-z])²", t))
      out->push_back({p, m.s, m.e, spoken(m.group(t, 1)) + U" " + L.sym("squared")});
    for (const M& m : find("√\\s*(\\d+(?:\\.\\d+)?)", t))
      out->push_back({p, m.s, m.e, L.sym("sqrt") + U" " + number_words(L, m.group(t, 1))});
    for (const M& m : find("(?<![\\w.])((?:[A-Za-z]{1,2}|\\d+(?:\\.\\d+)?)(?:\\s*[=+\\-−×*÷/^]\\s*"
                           "(?:[A-Za-z]{1,2}|\\d+(?:\\.\\d+)?))+)", t)) {
      const U32 span = m.group(t, 1);
      if (!search("[=×÷^√]", span)) continue;
      out->push_back({p, static_cast<size_t>(m.g[1].first), static_cast<size_t>(m.g[1].second), math_expr(L, span)});
    }
    for (const M& m : find("\\b([A-Za-z])\\b(?=\\s+(?:squared|cubed|plus|minus|times|equals|to the power)\\b)", t))
      out->push_back({p, m.s, m.e, L.letter(m.group(t, 1))});
  }

  void m_num_range(const Lang& L, const U32& t, int p, Spans* out) {
    const auto range = [&](const U32& a, const U32& b) { return fmt(L.s("RANGE"), {{"a", a}, {"b", b}}); };
    for (const M& m : find("(\\d+(?:\\.\\d+)?)\\s*[–]\\s*(\\d+(?:\\.\\d+)?)", t))
      out->push_back({p, m.s, m.e, range(number_words(L, m.group(t, 1)), number_words(L, m.group(t, 2)))});
    for (const M& m : find("\\b(\\d{1,3})-(\\d{1,3})\\b", t)) {
      if (keyword_before(t, m.s, L.id_keywords)) continue;
      const long long a = to_ll(m.group(t, 1)), b = to_ll(m.group(t, 2));
      M after;
      const bool duration = a > b && R("\\s+(?:days?|months?|years?|hours?|minutes?)\\b", I)
                                         .search(slice(t, m.e, U32::npos), 0, &after, true);
      const U32 pair = L.cardinal(a) + U" " + L.cardinal(b);
      out->push_back({p, m.s, m.e, a == b || (a > b && !duration) ? pair : range(L.cardinal(a), L.cardinal(b))});
    }
  }

  void m_dimensions(const Lang& L, const U32& t, int p, Spans* out) {
    for (const M& m : find("\\b(\\d+(?:\\.\\d+)?)\\s*[x×]\\s*(\\d+(?:\\.\\d+)?)\\b", t)) {
      if (m.group(t, 1) == U"0") continue;
      out->push_back({p, m.s, m.e, number_words(L, m.group(t, 1)) + U" " + L.sym("times") + U" " + number_words(L, m.group(t, 2))});
    }
    for (const M& m : find("(?<=\\s)[x×](?=\\s\\d)", t)) out->push_back({p, m.s, m.e, L.sym("times")});
  }

  void m_roman(const Lang& L, const U32& t, int p, Spans* out) {
    std::set<U32> ctx = L.label_words;
    for (const char32_t* w : {U"war", U"vol", U"part", U"act", U"book", U"youdh", U"युद्ध", U"अध्याय", U"कक्षा", U"भाग", U"खंड"})
      ctx.insert(w);
    for (const M& m : find("\\b(?=[IVXLCDM]{2,7}\\b)M{0,3}(?:CM|CD|D?C{0,3})(?:XC|XL|L?X{0,3})(?:IX|IV|V?I{0,3})\\b", t)) {
      const U32 tok = m.group(t, 0);
      if (tok.empty() || !keyword_before(t, m.s, ctx, 2)) continue;
      const std::map<char32_t, int> vals = {{U'I', 1}, {U'V', 5}, {U'X', 10}, {U'L', 50}, {U'C', 100}, {U'D', 500}, {U'M', 1000}};
      long long total = 0;
      for (size_t i = 0; i < tok.size(); ++i) {
        const int v = vals.at(tok[i]);
        total += i + 1 < tok.size() && vals.at(tok[i + 1]) > v ? -v : v;
      }
      out->push_back({p, m.s, m.e, L.cardinal(total)});
    }
  }

  void m_kmb_suffix(const Lang& L, const U32& t, int p, Spans* out) {
    for (const M& m : find("(?<![\\d.A-Za-z])(\\d+(?:\\.\\d+)?)([KMB])\\b", t))
      out->push_back({p, m.s, m.e, number_words(L, m.group(t, 1)) + U" " + L.letter(m.group(t, 2))});
  }

  void m_ordinal(const Lang& L, const U32& t, int p, Spans* out) {
    for (const M& m : find("\\b(\\d+)-?(" + L.ord_suffix_re + ")(?![A-Za-z0-9])", t, I)) {
      const U32 n = m.group(t, 1), suf = lower(m.group(t, 2));
      const bool english = suf == U"st" || suf == U"nd" || suf == U"rd" || suf == U"th";
      out->push_back({p, m.s, m.e, L.ordinal(n, english ? U32() : suf)});
    }
  }

  void m_fraction(const Lang& L, const U32& t, int p, Spans* out) {
    for (const M& m : find("\\b(\\d{1,4}(?:\\.\\d+)?)/(\\d{1,4}(?:\\.\\d+)?)\\b", t)) {
      const U32 a = m.group(t, 1), b = m.group(t, 2);
      U32 rep;
      if (a == U"1" && b == U"2") rep = L.sym("half");
      else if (a == U"1" && b == U"4") rep = L.sym("quarter");
      else if (a == U"3" && b == U"4") rep = L.sym("three_quarters");
      else rep = fmt(L.s("FRACTION"), {{"num", number_words(L, a)}, {"den", number_words(L, b)}});
      out->push_back({p, m.s, m.e, rep});
    }
  }

  void m_ratio(const Lang& L, const U32& t, int p, Spans* out) {
    for (const M& m : find("\\b(\\d{1,3}):(\\d{1,2})\\b", t)) {
      const U32 mm = m.group(t, 2);
      if (mm.size() == 2 && to_ll(mm) <= 59 && !keyword_before(t, m.s, L.ratio_kws, 4)) continue;
      const U32 after = strip(slice(t, m.e, 20));
      const U32 a = L.cardinal(m.group(t, 1)), b = L.cardinal(mm);
      bool said = false;
      for (const U32& w : L.ratio_kws) said = said || (!is_ascii(w) && starts_with(after, w));
      out->push_back({p, m.s, m.e, said ? a + U" " + b : fmt(L.s("RATIO"), {{"a", a}, {"b", b}})});
    }
  }

  void m_label(const Lang& L, const U32& t, int p, Spans* out) {
    const std::string labels = alternation(std::vector<U32>(L.label_words.begin(), L.label_words.end()));
    for (const M& m : find("\\b(" + labels + ")\\s+(?:(\\d+)(?![\\d.]|,\\d)(?!-[A-Za-z]{2,})(?:[-\\s]?([A-Za-z])\\b)?|"
                           "([A-Za-z])\\b(?:[-\\s]?(\\d+))?)", t, I)) {
      std::vector<U32> w = {m.group(t, 1)};
      if (m.g[2].first >= 0) {
        w.push_back(L.cardinal(m.group(t, 2)));
        if (m.g.size() > 3 && m.g[3].first >= 0) w.push_back(L.letter(m.group(t, 3)));
      } else if (m.g.size() > 4 && m.g[4].first >= 0) {
        w.push_back(L.letter(m.group(t, 4)));
        if (m.g.size() > 5 && m.g[5].first >= 0) w.push_back(L.cardinal(m.group(t, 5)));
      }
      out->push_back({p, m.s, m.e, join(w, U" ")});
    }
  }

  void m_acronym_model(const Lang& L, const U32& t, int p, Spans* out) {
    for (const M& m : find("\\b([A-Z]{2,4})\\s+(\\d{1,3})(?![\\d.])", t)) {
      const U32 tok = m.group(t, 1);
      if (C.acronyms.count(tok) || C.units.count(upper(tok))) continue;
      if (L.id_keywords.count(lower(tok)) || L.label_words.count(lower(tok))) continue;
      out->push_back({p, m.s, m.e, letters_spelled(L, tok) + U" " + L.cardinal(m.group(t, 2))});
    }
  }

  void m_unit_initialism(const Lang& L, const U32& t, int p, Spans* out) {
    const std::string units = alternation(std::vector<U32>(C.units.begin(), C.units.end()));
    const auto word = [&](const U32& k) {
      const U32 w = L.get("UNIT_WORDS", k, U32());
      return w.empty() ? letters_spelled(L, k) : w;
    };
    for (const M& m : find("(?<![\\w.])(-?)\\b(\\d+(?:,\\d{2,3})*(?:\\.\\d+)?)[\\s\\-]?(" + units +
                           ")(?:\\s?/\\s?([A-Za-z]{1,4}))?\\b", t, I)) {
      const U32 unit = m.group(t, 3);
      if (!C.units.count(upper(unit))) continue;
      if (unit.size() == 1 && !isupper(unit)) continue;
      U32 n = number_words(L, m.group(t, 2));
      if (!m.group(t, 1).empty()) n = L.sym("minus") + U" " + n;
      U32 key;
      for (char32_t c : unit) if (is_alpha_ascii(c)) key.push_back(c);
      U32 rep = L.join_amount(n, word(upper(key)));
      if (m.g.size() > 4 && m.g[4].first >= 0)
        rep += U" " + L.get("SYM", U"per", U"per") + U" " + word(upper(m.group(t, 4)));
      out->push_back({p, m.s, m.e, rep});
    }
  }

  void m_num_hyphen_word(const Lang& L, const U32& t, int p, Spans* out) {
    for (const M& m : find("\\b(\\d+(?:,\\d{2,3})*(?:\\.\\d+)?)-([A-Za-zऀ-ൿ]{2,})\\b", t)) {
      const U32 w = m.group(t, 2);
      if (month_index(L, w) || C.units.count(upper(w))) continue;
      out->push_back({p, m.s, m.e, number_words(L, m.group(t, 1)) + U" " + w});
    }
  }

  void m_decade(const Lang& L, const U32& t, int p, Spans* out) {
    for (const M& m : find("\\b(19|20)(\\d)0s\\b", t)) {
      if (m.group(t, 1) == U"19") out->push_back({p, m.s, m.e, L.decade(to_ll(m.group(t, 2)) * 10, true)});
      else out->push_back({p, m.s, m.e, fmt(L.s("DECADE_FULL"), {{"tens", L.year(to_ll(t.substr(m.s, 4)))}})});
    }
    for (const M& m : find("(?<![\\w])'?(\\d)0s\\b", t))
      out->push_back({p, m.s, m.e, L.decade(to_ll(m.group(t, 1)) * 10, false)});
  }

  void m_year(const Lang& L, const U32& t, int p, Spans* out) {
    std::set<U32> year_words = {U"year", U"in", U"since", U"by", U"from", U"साल", U"वर्ष"};
    for (const U32& w : L.list.at("YEAR_WORDS")) year_words.insert(lower(w));
    for (const M& m : find("\\b(1[5-9]\\d{2}|20\\d{2})\\b", t)) {
      const long long y = to_ll(m.group(t, 0));
      const bool ctx = keyword_before(t, m.s, year_words, 2);
      const U32 after = slice(t, m.e, 20);
      M sm;
      const bool suffixed = R("^-?(?![।॥])[ऀ-෿]").search(after, 0, &sm, true);
      const auto rest = split_ws(after);
      const U32 next = rest.empty() ? U32() : rest.front();
      bool follower = next == U"में" || next == U"से" || next == U"तक" || next == U"માં" || next == U"मध्ये" ||
                      next == U"ਵਿੱਚ" || next == U"ਤੋਂ";
      for (const U32& w : L.list.at("YEAR_WORDS")) follower = follower || (!w.empty() && starts_with(next, w));
      if (ctx || suffixed || follower) out->push_back({p, m.s, m.e, L.year(y)});
    }
  }

  void m_quoted_letter(const Lang& L, const U32& t, int p, Spans* out) {
    for (const M& m : find("['\"‘“]([A-Za-z])['\"’”]", t)) out->push_back({p, m.s, m.e, L.letter(m.group(t, 1))});
  }

  void m_short_mixed_token(const Lang& L, const U32& t, int p, Spans* out) {
    for (const M& m : find("(?<![\\d.])\\b(?=[A-Za-z0-9]{2,5}\\b)(?=[A-Za-z0-9]*\\d)(?=[A-Za-z0-9]*[A-Za-z])[A-Za-z0-9]+\\b", t)) {
      const U32 tok = m.group(t, 0);
      if (full("\\d+(?:st|nd|rd|th|s)", tok)) continue;
      std::vector<U32> w;
      for (const U32& run : words("[A-Za-z]+|\\d+", tok))
        w.push_back(all_digits(run) ? L.cardinal(run) : letters_spelled(L, upper(run)));
      out->push_back({p, m.s, m.e, join(w, U" ")});
    }
  }

  void m_decimal(const Lang& L, const U32& t, int p, Spans* out) {
    for (const M& m : find("(?<![\\d.])(\\d{1,3}(?:,\\d{2,3})+|\\d+)\\.(\\d+)(?!\\.?\\d)", t))
      out->push_back({p, m.s, m.e, L.decimal(remove_char(m.group(t, 1), U','), m.group(t, 2))});
  }

  void m_int(const Lang& L, const U32& t, int p, Spans* out) {
    for (const M& m : find("\\b\\d{1,3}(?:,\\d{2,3})+\\b|\\b\\d+\\b", t)) {
      const U32 digits = remove_char(m.group(t, 0), U',');
      const auto next = split_ws(lower(strip(slice(t, m.e, 30))));
      bool street = false;
      for (size_t i = 0; i < next.size() && i < 2; ++i) street = street || C.street_words.count(strip_chars(next[i], U".,"));
      if (digits.size() == 4 && digits[0] != U'0' && street) out->push_back({p, m.s, m.e, L.year(to_ll(digits))});
      else if (digits[0] == U'0' && digits.size() > 1) out->push_back({p, m.s, m.e, digits_spelled(L, digits)});
      else out->push_back({p, m.s, m.e, L.cardinal(digits)});
    }
  }

  // -------------------------------------------------------------- _final_sweep, _digit_fallback
  U32 final_sweep(const Lang& L, U32 t) {
    t = sub("<=|≤", t, U" less than or equal to ");
    t = sub(">=|≥", t, U" greater than or equal to ");
    t = sub("°\\s*C\\b", t, U" " + L.sym("celsius") + U" ");
    t = sub("°\\s*F\\b", t, U" " + L.sym("fahrenheit") + U" ");
    t = replace(t, U"°", U" " + L.sym("degree") + U" ");
    const std::pair<const char32_t*, const char*> signs[] = {
        {U"%", "percent"}, {U"@", "at"}, {U"&", "amp"}, {U"=", "equals"}, {U"+", "plus"}, {U"×", "times"},
        {U"÷", "divide"}, {U"±", "plus_minus"}, {U"√", "sqrt"}, {U"_", "underscore"}, {U"#", "hash"}};
    for (const auto& [sign, name] : signs) t = replace(t, sign, U" " + L.sym(name) + U" ");
    t = replace(t, U"<", U" " + L.sym("lt") + U" ");
    t = replace(t, U">", U" " + L.sym("gt") + U" ");
    t = sub("[\\^*]", t, U" ");
    t = sub("\\s*/\\s*", t, U" ");
    t = sub("\\s*:\\s*", t, U", ");
    t = sub("[₹$€£](?!\\s?\\d)", t, U" ");
    return sub("[–—]", t, U" ");
  }
  U32 digit_fallback(const Lang& L, const U32& t) {
    return R("\\d+").sub_fn(t, [&](const U32& s, const M& m) {
      const U32 d = s.substr(m.s, m.e - m.s);
      return d.size() >= 7 || d[0] == U'0' ? digits_spelled(L, d) : L.cardinal(d);
    });
  }

  // -------------------------------------------------------------- Normalizer.normalize
  U32 engine(const Lang& L, const U32& text0) {
    U32 raw = ascii_digits(text0);
    Spans ids;
    m_email(L, raw, 0, &ids);
    m_url(L, raw, 1, &ids);
    Spans kept;
    std::vector<std::pair<char32_t, std::pair<U32, U32>>> prot;  // key -> {spoken, original}
    for (const Span& a : ids) {
      bool clash = false;
      for (const Span& b : kept) clash = clash || (a.s < b.e && a.e > b.s);
      if (clash) continue;
      const char32_t key = static_cast<char32_t>(0xF0000 + prot.size());
      prot.push_back({key, {a.rep, raw.substr(a.s, a.e - a.s)}});
      kept.push_back({static_cast<int>(prot.size() - 1), a.s, a.e, U32(1, key)});
    }
    std::sort(kept.begin(), kept.end(), [](const Span& a, const Span& b) { return a.s > b.s; });
    for (const Span& a : kept) raw = raw.substr(0, a.s) + a.rep + raw.substr(a.e);
    const U32 text = preclean(L, raw);

    Spans ms;
    try {
      using Matcher = void (MayaImpl::*)(const Lang&, const U32&, int, Spans*);
      static const Matcher matchers[] = {
          &MayaImpl::m_email, &MayaImpl::m_url, &MayaImpl::m_handle, &MayaImpl::m_comparison, &MayaImpl::m_time_range,
          &MayaImpl::m_duration, &MayaImpl::m_time_verbalized, &MayaImpl::m_time, &MayaImpl::m_tamil_date,
          &MayaImpl::m_date, &MayaImpl::m_currency_range, &MayaImpl::m_currency, &MayaImpl::m_bare_rupee_suffix,
          &MayaImpl::m_amount_context, &MayaImpl::m_percent_range, &MayaImpl::m_percent, &MayaImpl::m_negative,
          &MayaImpl::m_designation, &MayaImpl::m_vehicle_plate, &MayaImpl::m_ordinal, &MayaImpl::m_code,
          &MayaImpl::m_id_digits, &MayaImpl::m_chem, &MayaImpl::m_math, &MayaImpl::m_num_range,
          &MayaImpl::m_dimensions, &MayaImpl::m_roman, &MayaImpl::m_unit_initialism, &MayaImpl::m_kmb_suffix,
          &MayaImpl::m_fraction, &MayaImpl::m_ratio, &MayaImpl::m_label, &MayaImpl::m_acronym_model,
          &MayaImpl::m_num_hyphen_word, &MayaImpl::m_decade, &MayaImpl::m_year, &MayaImpl::m_quoted_letter,
          &MayaImpl::m_short_mixed_token, &MayaImpl::m_decimal, &MayaImpl::m_int};
      int prio = 0;
      for (const Matcher f : matchers) (this->*f)(L, text, prio++, &ms);
    } catch (NormError& err) {
      if (err.span) {  // report it in terms of the source text, identifiers restored
        U32 pieces[] = {text.substr(0, err.s), text.substr(err.s, err.e - err.s), text.substr(err.e)};
        for (const auto& [key, v] : prot)
          for (U32& piece : pieces) piece = replace(piece, U32(1, key), v.second);
        err.has_source = true;
        err.source = pieces[0] + pieces[1] + pieces[2];
        err.s = pieces[0].size();
        err.e = err.s + pieces[1].size();
      }
      throw;
    }
    std::stable_sort(ms.begin(), ms.end(), [](const Span& a, const Span& b) {
      if (a.prio != b.prio) return a.prio < b.prio;
      if (a.s != b.s) return a.s < b.s;
      return a.e > b.e;
    });
    Spans acc;
    for (const Span& a : ms) {
      bool clash = false;
      for (const Span& b : acc) clash = clash || !(a.e <= b.s || a.s >= b.e);
      if (!clash) acc.push_back(a);
    }
    std::stable_sort(acc.begin(), acc.end(), [](const Span& a, const Span& b) { return a.s < b.s; });
    U32 out;
    size_t pos = 0;
    const Regex32& next = R("[ \\t]*-?([^\\s\\d,।.!?;:()\\-—–]{1,14})");
    for (const Span& a : acc) {
      out += slice(text, pos, a.s > pos ? a.s - pos : 0);
      pos = a.e;
      U32 rep = a.rep;
      for (;;) {
        const U32 rest = slice(text, pos, U32::npos);
        M nm;
        if (!next.search(rest, 0, &nm, true)) break;
        if (pos + nm.e < text.size() && text[pos + nm.e] == U'.') break;
        U32 merged;
        if (!L.attach(rep, nm.group(rest, 1), &merged)) break;
        rep = merged;
        pos += nm.e;
      }
      out += rep;
    }
    out += slice(text, pos, U32::npos);
    U32 r = digit_fallback(L, final_sweep(L, out));
    for (const auto& [key, v] : prot) r = replace(r, U32(1, key), v.first);
    r = sub("(?<=[A-Za-z])(?=[\\x{0900}-\\x{0DFF}])", r, U" ");
    r = R("\\s+([,।.!?;])").sub(r, U"\\1");
    r = R(",\\s*([।.!?;,])").sub(r, U"\\1");
    r = sub(",(?=\\S)", r, U", ");
    r = sub("\\s{2,}", r, U" ");
    r = sub("\\s+’", r, U"’");
    if (ends_with(rstrip(r), U",")) r = sub("[,\\s]+$", r, U".");
    if (L.code == "hi") r = hindi_nukta_fold(r);
    return strip(r);
  }

  static U32 hindi_nukta_fold(const U32& t) {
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

  // -------------------------------------------------------------- module-level normalize(): speak what it rejects
  U32 normalize(const Lang& L, U32 text) {
    static const std::map<char32_t, const char*> symbols = {{U'/', "slash"}, {U'.', "dot"}, {U'-', "minus"},
                                                            {U'+', "plus"}, {U'@', "at"}, {U'_', "underscore"},
                                                            {U'₹', "rupee"}, {U'$', "dollar"}, {U'%', "percent"}};
    for (int attempt = 0; attempt < 1000; ++attempt) {
      try {
        validate(L, text);
        return engine(L, text);
      } catch (const NormError& err) {
        if (!err.span) throw;
        const U32 source = err.has_source ? err.source : text;
        const U32 token = slice(source, err.s, err.e - err.s);
        U32 rep;
        for (char32_t c : token) {
          const std::string cat = category_name(c);
          if (isdecimal(c)) rep += U" " + L.one(decimal_value(c)) + U" ";
          else if (const auto it = symbols.find(c); it != symbols.end()) rep += U" " + L.sym(it->second) + U" ";
          else if (contains(U32(U",:;<>{}"), c) || cat == "Cc" || cat == "Co") rep += U" ";
          else rep.push_back(c);
        }
        if (rep == token) throw;
        text = slice(source, 0, err.s) + U" " + rep + U" " + slice(source, err.e, U32::npos);
      }
    }
    throw NormError{};
  }

  // -------------------------------------------------------------- rules.py
  U32 rules_pre_piece(const Lang& L, U32 t) {
    const auto g = [](const U32& s, const M& m, int i) { return m.group(s, i); };
    const auto rsub = [&](const std::string& p, uint32_t flags, auto fn) {  // fn sees the string being substituted
      t = R(p, flags).sub_fn(t, fn);
    };
    const auto digits = [&](const U32& d) { return digits_spelled(L, d); };
    const auto id_context = [&](const U32& before) {
      const auto toks = context_words(lower(remove_char(before, 0x200C)));
      for (size_t k = toks.size() > 3 ? toks.size() - 3 : 0; k < toks.size(); ++k)
        if (L.id_keywords.count(toks[k])) return true;
      return false;
    };
    // R10
    rsub("(?<![\\d.])(\\d+(?:\\.\\d+)?)\\s?%\\s?[-–]\\s?(\\d+(?:\\.\\d+)?)\\s?%", 0,
         [&](const U32& s, const M& m) { return g(s, m, 1) + U"-" + g(s, m, 2) + U"%"; });
    // R11
    rsub("((?:[₹$€£]|\\b(?:Rs\\.?|INR)\\s?)\\s?\\d[\\d,]*(?:\\.\\d+)?)\\s?/\\s?(kg|km|gm|g|ml|ltr|l|day|month|night|year|person)\\b",
         I, [&](const U32& s, const M& m) {
           U32 unit = g(s, m, 2);
           U32 per = L.get("SYM", U"per", U"per");
           if (per.empty()) per = U"per";
           if (L.code != "en" && C.spell_units.count(lower(unit))) unit = letters_spelled(L, upper(unit));
           return g(s, m, 1) + U" " + per + U" " + unit;
         });
    // R12
    rsub("(?<![\\w.])[pP]\\.\\s?[aA]\\.?(?![\\w])", 0, [&](const U32&, const M&) {
      return L.code == "en" ? U32(U"per annum") : L.letter(U"P") + U" " + L.letter(U"A");
    });
    // R7
    rsub("(?<![\\w.])[vV](\\d+(?:\\.\\d+){1,3})(?![\\w]|\\.\\d)", 0, [&](const U32& s, const M& m) {
      const U32 w = L.decimal(U"1", U"2"), a = L.cardinal(1), b = L.one(2);
      const U32 point = starts_with(w, a) && ends_with(w, b) ? strip(w.substr(a.size(), w.size() - a.size() - b.size()))
                                                             : U32(U"point");
      std::vector<U32> parts;
      for (const U32& part : split_sep(g(s, m, 1), U".")) parts.push_back(L.cardinal(part));
      return L.letter(U"v") + U" " + join(parts, U" " + point + U" ");
    });
    // R4
    rsub("(?<![\\d,.])(?:\\d{4,5}(?: \\d{3,5}){1,3}|\\d{2,4} \\d{3,4} \\d{4})(?![\\d,]|\\.\\d)", 0,
         [&](const U32& s, const M& m) {
           const U32 whole = g(s, m, 0), joined = remove_char(whole, U' ');
           return joined.size() >= 10 ? joined : whole;
         });
    // R1
    rsub("(?<![\\d/.\\-])(\\d{1,2})([/.\\-])(\\d{1,2})\\2(\\d{2})(?![\\d/\\-]|\\.\\d)", 0, [&](const U32& s, const M& m) {
      const U32 d = g(s, m, 1), sep = g(s, m, 2), mo = g(s, m, 3);
      if (to_ll(d) < 1 || to_ll(d) > 31 || to_ll(mo) < 1 || to_ll(mo) > 12) return g(s, m, 0);
      if (sep == U"-" && d.size() == 1 && mo.size() == 1) return g(s, m, 0);
      if (shared_search("number_word_before_re", tail(s, m.s, 16))) return g(s, m, 0);
      const long long yy = to_ll(g(s, m, 4));
      return d + sep + mo + sep + num(yy <= 50 ? 2000 + yy : 1900 + yy);
    });
    // R2
    rsub("(?<![\\d/.\\-])(0?[1-9]|1[0-2])/(\\d{2}|20\\d{2})(?![\\d/]|\\.\\d)", 0, [&](const U32& s, const M& m) {
      const U32 y = g(s, m, 2), before = tail(s, m.s, 40), after = slice(s, m.e, 40);
      const bool strong = shared_search("expiry_re", before) || search("\\bcvv\\b", before + U" " + after, I);
      const bool weak = shared_search("date_re", before) && (y.size() == 4 || to_ll(y) > 12);
      if (!(strong || weak)) return g(s, m, 0);
      return L.month(to_ll(g(s, m, 1))) + U" " + L.year(y.size() == 4 ? to_ll(y) : 2000 + to_ll(y));
    });
    // R3
    rsub("(?<![\\d\\-])((?:19|20)\\d{2})[-–](\\d{2})(?![\\d\\-])", 0, [&](const U32& s, const M& m) {
      const long long y = to_ll(g(s, m, 1)), yy = to_ll(g(s, m, 2));
      return (y + 1) % 100 != yy ? g(s, m, 0) : L.year(y) + U" " + L.cardinal(yy);
    });
    // R5
    t = shared("pin_re").sub_fn(t, [&](const U32& s, const M& m) {
      const size_t at1 = static_cast<size_t>(m.g[1].first);
      if (id_context(tail(s, at1, 60))) return g(s, m, 0);
      return s.substr(m.s, at1 - m.s) + digits(g(s, m, 1));
    });
    // R6
    rsub("(?<![\\d,.₹$#\\w])[1-9]\\d{5}(?![\\d,]|\\.\\d|\\s*%)", 0, [&](const U32& s, const M& m) {
      const U32 before = tail(s, m.s, 8);
      M am;
      if (shared_search("currency_before_re", before) || shared("amount_after_re").search(s, m.e, &am, true) ||
          search("[A-Za-z0-9]\\s?-\\s?$|[#÷×*/+=<>]\\s*$", before) ||
          R("\\s*[÷×*/+=<>^]").search(slice(s, m.e, U32::npos), 0, &am, true) ||
          id_context(split_chars(tail(s, m.s, 60), sentence_end).back()))
        return g(s, m, 0);
      return digits(g(s, m, 0));
    });
    // R8
    if (L.code == "ta") {
      const std::string months = to_utf8(join(C.rules_tamil_months, U"|"));
      t = R("(?<!\\w)(" + months + ")\\s+(\\d{1,2}),?\\s+(\\d{4})(?!\\d)").sub(t, U"\\2 \\1 \\3");
    }
    return t;
  }

  U32 rules_pre(const Lang& L, const U32& text) {
    U32 out;
    size_t pos = 0;
    for (const M& m : shared("uri_re").finditer(text)) {
      out += rules_pre_piece(L, text.substr(pos, m.s - pos));
      out += text.substr(m.s, m.e - m.s);
      pos = m.e;
    }
    return out + rules_pre_piece(L, text.substr(pos));
  }

  U32 rules_post(const Lang& L, U32 out, const U32& seg) {
    std::vector<U32> uris;
    for (const M& m : shared("uri_re").finditer(seg)) uris.push_back(seg.substr(m.s, m.e - m.s));
    if (uris.empty()) return out;
    for (const auto& kv : C.dash)
      if (kv.first == from_utf8(L.code)) out = sub("(?<=\\s)dash(?=\\s)", out, kv.second);  // P2
    std::set<U32> found;  // P3: acronym labels inside e-mail / URL
    for (const U32& u : uris)
      for (const U32& w : words("[a-z]+", sub("^https?://", u, U""))) {
        bool hit = C.uri_acronyms.count(w);
        for (const U32& a : C.uri_prefixes) hit = hit || starts_with(w, a);
        for (const U32& a : C.uri_suffixes) hit = hit || ends_with(w, a);
        if (hit) found.insert(w);
      }
    if (found.empty()) return out;
    const auto spell = [&](const U32& w) { return letters_spelled(L, upper(w)); };
    const std::string any = alternation(std::vector<U32>(found.begin(), found.end()));
    return R("(?<![\\w.@/])(?:" + any + ")(?![\\w]|[.@/\\-]\\w)").sub_fn(out, [&](const U32& s, const M& m) {
      const U32 w = s.substr(m.s, m.e - m.s);
      if (C.uri_acronyms.count(w)) return spell(w);
      for (const U32& a : C.uri_prefixes)
        if (starts_with(w, a) && w.size() >= a.size() + 3) return spell(a) + U" " + w.substr(a.size());
      for (const U32& a : C.uri_suffixes)
        if (ends_with(w, a) && w.size() >= a.size() + 4) return w.substr(0, w.size() - a.size()) + U" " + spell(a);
      return w;
    });
  }

  // -------------------------------------------------------------- tables, one language on first use
  static bool read(const std::string& path, json* j, std::string* err) {
    std::ifstream f(path, std::ios::binary);
    if (!f) { *err = "missing " + path; return false; }
    *j = json::parse(f, nullptr, false);
    if (j->is_discarded()) { *err = "bad " + path; return false; }
    return true;
  }

  const Lang* lang(const std::string& code) {
    static const std::set<std::string> known = {"en", "hi", "bn", "gu", "kn", "ml", "mr", "or", "pa", "ta", "te"};
    if (!known.count(code)) return nullptr;
    const auto it = langs.find(code);
    if (it != langs.end()) return &it->second;
    json d;
    std::string err;
    if (!read(dir + "/maya_tables_" + code + ".json", &d, &err)) throw std::runtime_error(err);
    Lang L;
    L.code = d.at("code").get<std::string>();
    const auto u = [](const json& v) {
      return v.is_string() ? from_utf8(v.get<std::string>()) : num(v.get<long long>());
    };
    for (const auto& [name, v] : d.at("vocab").items()) {
      if (v.is_string()) L.str[name] = u(v);
      else if (v.is_array()) { for (const auto& x : v) L.list[name].push_back(u(x)); L.list[name]; }
      else if (v.is_object()) { for (const auto& [k, x] : v.items()) L.dict[name].push_back({from_utf8(k), u(x)}); L.dict[name]; }
    }
    const json& z = d.at("patterns");
    const auto pat = [&](const char* k) { return z.at(k).get<std::string>(); };
    L.period_re = pat("period_re");
    L.marker_re = pat("marker_re");
    L.month_re = pat("month_re");
    L.scale_re = pat("scale_re");
    L.ord_suffix_re = pat("ord_suffix_re");
    L.currency_re = pat("currency_re");
    L.minute_re = pat("minute_re");
    for (const auto& [k, v] : d.at("month_lookup").items()) L.month_lookup[from_utf8(k)] = v.get<int>();
    L.id_keywords = word_set(d.at("id_keywords"));
    L.label_words = word_set(d.at("label_words"));
    L.ratio_kws = word_set(d.at("ratio_keywords"));
    L.card = word_list(d.at("card"));
    for (const auto& [k, v] : d.at("year").items()) L.years[std::stoi(k)] = u(v);
    for (const auto& pair : d.at("decade")) L.decades.push_back({u(pair[0]), u(pair[1])});
    return &langs.emplace(code, std::move(L)).first->second;
  }

  bool load_common(std::string* err) {
    json j;
    if (!read(dir + "/maya_tables_common.json", &j, err)) {
      *err += kPrepareAgain;
      return false;
    }
    try {
      C.street_words = word_set(j.at("street_words"));
      C.acronyms = word_set(j.at("acronyms"));
      C.units = word_set(j.at("unit_initialisms"));
      C.en_scales = word_set(j.at("en_scales"));
      C.elements = word_set(j.at("elements"));
      C.chemicals = word_set(j.at("chemicals"));
      C.uri_acronyms = word_set(j.at("uri_acronyms"));
      C.spell_units = word_set(j.at("spell_units"));
      C.paisa_words = word_list(j.at("paisa_words"));
      C.tamil_months = word_list(j.at("tamil_months"));
      C.tamil_ordinals = word_list(j.at("tamil_ordinals"));
      C.rules_tamil_months = word_list(j.at("rules_tamil_months"));
      C.uri_prefixes = word_list(j.at("uri_prefixes"));
      C.uri_suffixes = word_list(j.at("uri_suffixes"));
      for (const auto& [k, v] : j.at("currency_codes").items())
        C.currency_codes.push_back({from_utf8(k), from_utf8(v.get<std::string>())});
      for (const auto& [k, v] : j.at("dash").items()) C.dash.push_back({from_utf8(k), from_utf8(v.get<std::string>())});
      const auto compile = [&](const char* name, const std::string& pattern, bool caseless) {
        auto r = std::make_unique<Regex32>(pattern, err, caseless ? I : 0);
        if (!r->ok()) throw std::runtime_error(*err);
        C.re[name] = std::move(r);
      };
      compile("emoji_re", j.at("emoji_re").get<std::string>(), false);
      for (const char* name : {"uri_re", "expiry_re", "date_re", "pin_re", "amount_after_re", "currency_before_re",
                               "number_word_before_re"})
        compile(name, j.at(name)[0].get<std::string>(), j.at(name)[1].get<bool>());
    } catch (const std::exception& e) {
      *err = "maya_tables_common.json: " + std::string(e.what()) + kPrepareAgain;
      return false;
    }
    return true;
  }
};

namespace {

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
        o += v >= 2 ? title(w) : w;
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

}  // namespace

MayaNormalizer::MayaNormalizer() : impl_(new MayaImpl) {}
MayaNormalizer::~MayaNormalizer() { delete impl_; }

bool MayaNormalizer::init(const std::string& dir, std::string* err) {
  impl_->dir = dir;
  return impl_->load_common(err);
}

U32 MayaNormalizer::normalise_text(const U32& text, const std::string& lang) const {
  std::lock_guard<std::mutex> lk(impl_->mu);
  const Lang* L = impl_->lang(lang);  // unknown code: the reference raises, so each piece is kept as written
  std::vector<U32> segs = split_tags(text);
  U32 out;
  for (size_t i = 0; i < segs.size(); ++i) {
    const U32& seg = segs[i];
    if (seg.empty() || is_tag(seg)) { out += seg; continue; }
    const U32 s = caps_fold(seg);
    U32 s2 = s;
    try {
      if (L) s2 = impl_->rules_post(*L, impl_->normalize(*L, impl_->rules_pre(*L, s)), seg);
    } catch (const NormError&) {  // never fail a request on normalisation: keep this piece as written
    } catch (const std::exception& e) {
      std::fprintf(stderr, "[mithi] normaliser fallback: %s\n", e.what());
    }
    size_t lead = 0;
    while (lead < seg.size() && isspace(seg[lead])) ++lead;
    size_t tr = seg.size();
    while (tr > lead && isspace(seg[tr - 1])) --tr;
    out += seg.substr(0, lead) + strip(s2) + seg.substr(tr);
  }
  return strip(collapse_ws_runs(out));
}

}  // namespace mfe

// regex32.h: PCRE2 (32-bit code units, UTF + UCP) on UTF-32 strings, so match offsets are Python str indices.
// Used for spaCy's tokenizer patterns and misaki's subtokenize pattern (written for Python re / regex).
#pragma once

#define PCRE2_CODE_UNIT_WIDTH 32
#include <cctype>
#include <string>
#include <vector>

#include "pcre2.h"
#include "pystr.h"

namespace mfe {

class Regex32 {
 public:
  // Python re escapes PCRE2 lacks: \uXXXX, \UXXXXXXXX -> \x{...}; \Z -> \z (only for an unescaped backslash)
  static std::string py_escapes(const std::string& p) {
    std::string o;
    for (size_t i = 0; i < p.size(); ++i) {
      if (p[i] != '\\' || i + 1 >= p.size()) { o.push_back(p[i]); continue; }
      char n = p[i + 1];
      size_t hex = n == 'u' ? 4 : n == 'U' ? 8 : 0;
      if (hex && i + 1 + hex < p.size() + 0 && i + 1 + hex <= p.size() - 1 + 1) {
        std::string h = p.substr(i + 2, hex);
        bool ok = h.size() == hex;
        for (char c : h) ok = ok && std::isxdigit(static_cast<unsigned char>(c));
        if (ok) { o += "\\x{" + h + "}"; i += 1 + hex; continue; }
      }
      if (n == 'Z') { o += "\\z"; ++i; continue; }
      o.push_back(p[i]);
      o.push_back(n);
      ++i;
    }
    return o;
  }
  explicit Regex32(const std::string& py_pattern, std::string* err, uint32_t extra_flags = 0) {
    std::string p = py_pattern;
    if (p.rfind("(?u)", 0) == 0) p = p.substr(4);
    p = py_escapes(p);
    U32 u = from_utf8(p);
    caseless_ = (extra_flags & PCRE2_CASELESS) != 0;
    int ec = 0;
    PCRE2_SIZE eo = 0;
    code_ = pcre2_compile(reinterpret_cast<PCRE2_SPTR>(u.data()), u.size(), PCRE2_UTF | PCRE2_UCP | extra_flags, &ec, &eo, nullptr);
    if (!code_) {
      PCRE2_UCHAR buf[256];
      pcre2_get_error_message(ec, buf, 256);
      std::string m;
      for (int i = 0; i < 256 && buf[i]; ++i) m.push_back(static_cast<char>(buf[i] < 128 ? buf[i] : '?'));
      *err = "pcre2 compile error at " + std::to_string(eo) + ": " + m;
    }
  }
  ~Regex32() { if (code_) pcre2_code_free(code_); }
  struct Match {
    size_t s = 0, e = 0;
    std::vector<std::pair<long, long>> g;  // groups 0..n (-1 = unset)
    U32 group(const U32& src, int i) const {
      if (i >= static_cast<int>(g.size()) || g[i].first < 0) return U32();
      return src.substr(static_cast<size_t>(g[i].first), static_cast<size_t>(g[i].second - g[i].first));
    }
  };
  bool search(const U32& s, size_t start, Match* m, bool anchored = false) const {
    pcre2_match_data* md = pcre2_match_data_create_from_pattern(code_, nullptr);
    U32 folded;
    int rc = pcre2_match(code_, subject(s, &folded), s.size(), start, anchored ? PCRE2_ANCHORED : 0, md, nullptr);
    bool hit = rc >= 0;
    if (hit) {
      PCRE2_SIZE* ov = pcre2_get_ovector_pointer(md);
      uint32_t n = pcre2_get_ovector_count(md);
      m->g.assign(n, {-1, -1});
      for (uint32_t i = 0; i < n; ++i)
        if (ov[2 * i] != PCRE2_UNSET) m->g[i] = {static_cast<long>(ov[2 * i]), static_cast<long>(ov[2 * i + 1])};
      m->s = ov[0];
      m->e = ov[1];
    }
    pcre2_match_data_free(md);
    return hit;
  }
  // re.finditer (non-overlapping; an empty match advances one position)
  std::vector<Match> finditer(const U32& s) const {
    std::vector<Match> out;
    size_t st = 0;
    Match m;
    while (st <= s.size() && search(s, st, &m)) {
      out.push_back(m);
      st = m.e > m.s ? m.e : m.e + 1;
    }
    return out;
  }
  // re.sub with a callable
  template <class F>
  U32 sub_fn(const U32& s, F fn) const {
    U32 o;
    size_t pos = 0;
    for (const Match& m : finditer(s)) {
      o.append(s, pos, m.s - pos);
      o += fn(s, m);
      pos = m.e;
    }
    o.append(s, pos, U32::npos);
    return o;
  }
  // re.sub with a template (\\1..\\9 group references)
  U32 sub(const U32& s, const U32& tpl) const {
    return sub_fn(s, [&](const U32& src, const Match& m) {
      U32 r;
      for (size_t i = 0; i < tpl.size(); ++i) {
        if (tpl[i] == U'\\' && i + 1 < tpl.size() && tpl[i + 1] >= U'0' && tpl[i + 1] <= U'9') {
          r += m.group(src, static_cast<int>(tpl[i + 1] - U'0'));
          ++i;
        } else {
          r.push_back(tpl[i]);
        }
      }
      return r;
    });
  }
  bool ok() const { return code_ != nullptr; }
  bool find(const U32& s, size_t start, bool anchored, size_t* ms, size_t* me) const {
    pcre2_match_data* md = pcre2_match_data_create_from_pattern(code_, nullptr);
    U32 folded;
    int rc = pcre2_match(code_, subject(s, &folded), s.size(), start, anchored ? PCRE2_ANCHORED : 0, md, nullptr);
    bool hit = rc >= 0;
    if (hit) {
      PCRE2_SIZE* ov = pcre2_get_ovector_pointer(md);
      *ms = ov[0];
      *me = ov[1];
    }
    pcre2_match_data_free(md);
    return hit;
  }

 private:
  // Python's re.I also reads İ and ı as i, PCRE2 does not. One code point for one, so match offsets stay put.
  PCRE2_SPTR subject(const U32& s, U32* folded) const {
    if (!caseless_ || s.find_first_of(U"\x130\x131") == U32::npos) return reinterpret_cast<PCRE2_SPTR>(s.data());
    *folded = s;
    for (char32_t& c : *folded) if (c == 0x130 || c == 0x131) c = U'i';
    return reinterpret_cast<PCRE2_SPTR>(folded->data());
  }
  pcre2_code* code_ = nullptr;
  bool caseless_ = false;
};


}  // namespace mfe

// pystr.cc: Python 3.12 str semantics on UTF-32 (see pystr.h). Unicode 15.0.0 tables from utf8proc 2.8.0.
#include "pystr.h"

#include <cstdlib>
#include <cstring>

#include "utf8proc.h"

namespace mfe {

U32 from_utf8(std::string_view s) {
  U32 out;
  out.reserve(s.size());
  size_t i = 0;
  while (i < s.size()) {
    utf8proc_int32_t cp = 0;
    utf8proc_ssize_t n = utf8proc_iterate(reinterpret_cast<const uint8_t*>(s.data()) + i,
                                          static_cast<utf8proc_ssize_t>(s.size() - i), &cp);
    if (n <= 0) {  // invalid byte: U+FFFD, like Python's errors="replace"
      out.push_back(0xFFFD);
      ++i;
      continue;
    }
    out.push_back(static_cast<char32_t>(cp));
    i += static_cast<size_t>(n);
  }
  return out;
}

std::string to_utf8(char32_t c) {
  uint8_t buf[4];
  utf8proc_ssize_t n = utf8proc_encode_char(static_cast<utf8proc_int32_t>(c), buf);
  return std::string(reinterpret_cast<char*>(buf), static_cast<size_t>(n));
}

std::string to_utf8(const U32& s) {
  std::string out;
  out.reserve(s.size() * 2);
  uint8_t buf[4];
  for (char32_t c : s) {
    utf8proc_ssize_t n = utf8proc_encode_char(static_cast<utf8proc_int32_t>(c), buf);
    out.append(reinterpret_cast<char*>(buf), static_cast<size_t>(n));
  }
  return out;
}

int category(char32_t c) { return utf8proc_category(static_cast<utf8proc_int32_t>(c)); }
const char* category_name(char32_t c) { return utf8proc_category_string(static_cast<utf8proc_int32_t>(c)); }
int combining(char32_t c) { return utf8proc_get_property(static_cast<utf8proc_int32_t>(c))->combining_class; }

bool isspace(char32_t c) {
  return (c >= 0x09 && c <= 0x0D) || (c >= 0x1C && c <= 0x20) || c == 0x85 || c == 0xA0 || c == 0x1680 ||
         (c >= 0x2000 && c <= 0x200A) || c == 0x2028 || c == 0x2029 || c == 0x202F || c == 0x205F || c == 0x3000;
}

bool isalpha(char32_t c) {
  int k = category(c);
  return k >= UTF8PROC_CATEGORY_LU && k <= UTF8PROC_CATEGORY_LO;
}
bool isdecimal(char32_t c) { return category(c) == UTF8PROC_CATEGORY_ND; }
bool isdigit(char32_t c) {
  if (isdecimal(c)) return true;
  // Numeric_Type=Digit (UnicodeData field 7 without field 6), the common ones
  return c == 0xB2 || c == 0xB3 || c == 0xB9 || c == 0x2070 || (c >= 0x2074 && c <= 0x2079) ||
         (c >= 0x2080 && c <= 0x2089) || (c >= 0x2460 && c <= 0x2468) || (c >= 0x2474 && c <= 0x247C) ||
         (c >= 0x2488 && c <= 0x2490) || c == 0x24EA || (c >= 0x24F5 && c <= 0x24FD) || c == 0x24FF ||
         (c >= 0x2776 && c <= 0x277E) || (c >= 0x2780 && c <= 0x2788) || (c >= 0x278A && c <= 0x2792) ||
         (c >= 0x1369 && c <= 0x1371) || c == 0x19DA;
}
bool isnumeric(char32_t c) {
  int k = category(c);
  return k == UTF8PROC_CATEGORY_ND || k == UTF8PROC_CATEGORY_NL || k == UTF8PROC_CATEGORY_NO;
}
bool isalnum(char32_t c) { return isalpha(c) || isdecimal(c) || isdigit(c) || isnumeric(c); }
bool isword(char32_t c) { return isalnum(c) || c == U'_'; }

static bool other_upper(char32_t c) { return (c >= 0x2160 && c <= 0x216F) || (c >= 0x24B6 && c <= 0x24CF) ||
                                             (c >= 0x1F130 && c <= 0x1F149) || (c >= 0x1F150 && c <= 0x1F169) ||
                                             (c >= 0x1F170 && c <= 0x1F189); }
static bool other_lower(char32_t c) { return c == 0xAA || c == 0xBA || (c >= 0x2B0 && c <= 0x2B8) ||
                                             (c >= 0x2C0 && c <= 0x2C1) || (c >= 0x2E0 && c <= 0x2E4) ||
                                             c == 0x345 || c == 0x37A || (c >= 0x1D2C && c <= 0x1D6A) ||
                                             c == 0x1D78 || (c >= 0x1D9B && c <= 0x1DBF) || c == 0x2071 ||
                                             c == 0x207F || (c >= 0x2090 && c <= 0x209C) ||
                                             (c >= 0x2170 && c <= 0x217F) || (c >= 0x24D0 && c <= 0x24E9); }
bool isupper_c(char32_t c) { return category(c) == UTF8PROC_CATEGORY_LU || other_upper(c); }
bool islower_c(char32_t c) { return category(c) == UTF8PROC_CATEGORY_LL || other_lower(c); }
bool iscased(char32_t c) { return isupper_c(c) || islower_c(c) || category(c) == UTF8PROC_CATEGORY_LT; }

int decimal_value(char32_t c) {
  if (!isdecimal(c)) return -1;
  int k = 0;
  while (k < 40 && c > static_cast<char32_t>(k) && isdecimal(c - k - 1)) ++k;
  return k % 10;
}

static bool case_ignorable(char32_t c) {
  int k = category(c);
  return k == UTF8PROC_CATEGORY_MN || k == UTF8PROC_CATEGORY_ME || k == UTF8PROC_CATEGORY_CF ||
         k == UTF8PROC_CATEGORY_LM || k == UTF8PROC_CATEGORY_SK || c == U'\'' || c == U'.' || c == U':' ||
         c == 0xB7 || c == 0x2019 || c == 0x2018;
}

U32 lower(const U32& s) {
  U32 out;
  out.reserve(s.size());
  for (size_t i = 0; i < s.size(); ++i) {
    char32_t c = s[i];
    if (c == 0x130) {  // SpecialCasing: LATIN CAPITAL LETTER I WITH DOT ABOVE -> i + COMBINING DOT ABOVE
      out.push_back(U'i');
      out.push_back(0x307);
      continue;
    }
    if (c == 0x3A3) {  // Final_Sigma (Python handle_capital_sigma)
      size_t j = i;
      bool before = false;
      while (j > 0) {
        --j;
        if (case_ignorable(s[j])) continue;
        before = iscased(s[j]);
        break;
      }
      bool after = false;
      for (size_t k = i + 1; k < s.size(); ++k) {
        if (case_ignorable(s[k])) continue;
        after = iscased(s[k]);
        break;
      }
      out.push_back(before && !after ? 0x3C2 : 0x3C3);
      continue;
    }
    out.push_back(static_cast<char32_t>(utf8proc_tolower(static_cast<utf8proc_int32_t>(c))));
  }
  return out;
}

static void push_upper(U32& out, char32_t c) {
  switch (c) {
    case 0xDF: out += U"SS"; return;
    case 0x149: out += U"ʼN"; return;
    case 0xFB00: out += U"FF"; return;
    case 0xFB01: out += U"FI"; return;
    case 0xFB02: out += U"FL"; return;
    case 0xFB03: out += U"FFI"; return;
    case 0xFB04: out += U"FFL"; return;
    case 0xFB05: case 0xFB06: out += U"ST"; return;
    default: out.push_back(static_cast<char32_t>(utf8proc_toupper(static_cast<utf8proc_int32_t>(c))));
  }
}
static void push_title(U32& out, char32_t c) {
  switch (c) {
    case 0xDF: out += U"Ss"; return;
    case 0xFB00: out += U"Ff"; return;
    case 0xFB01: out += U"Fi"; return;
    case 0xFB02: out += U"Fl"; return;
    case 0xFB03: out += U"Ffi"; return;
    case 0xFB04: out += U"Ffl"; return;
    case 0xFB05: case 0xFB06: out += U"St"; return;
    default: out.push_back(static_cast<char32_t>(utf8proc_totitle(static_cast<utf8proc_int32_t>(c))));
  }
}

U32 upper(const U32& s) {
  U32 out;
  out.reserve(s.size());
  for (char32_t c : s) push_upper(out, c);
  return out;
}

U32 title(const U32& s) {
  U32 out;
  bool prev_cased = false;
  for (size_t i = 0; i < s.size(); ++i) {
    char32_t c = s[i];
    if (prev_cased) out += lower(U32(1, c));
    else push_title(out, c);
    prev_cased = iscased(c);
  }
  return out;
}

U32 capitalize(const U32& s) {
  if (s.empty()) return s;
  U32 out;
  push_title(out, s[0]);
  out += lower(s.substr(1));
  return out;
}

bool isalpha(const U32& s) {
  if (s.empty()) return false;
  for (char32_t c : s)
    if (!isalpha(c)) return false;
  return true;
}
bool isupper(const U32& s) {
  bool cased = false;
  for (char32_t c : s) {
    if (islower_c(c) || category(c) == UTF8PROC_CATEGORY_LT) return false;
    if (isupper_c(c)) cased = true;
  }
  return cased;
}
bool islower(const U32& s) {
  bool cased = false;
  for (char32_t c : s) {
    if (isupper_c(c) || category(c) == UTF8PROC_CATEGORY_LT) return false;
    if (islower_c(c)) cased = true;
  }
  return cased;
}
bool isspace_s(const U32& s) {
  if (s.empty()) return false;
  for (char32_t c : s)
    if (!isspace(c)) return false;
  return true;
}

U32 lstrip(const U32& s) {
  size_t i = 0;
  while (i < s.size() && isspace(s[i])) ++i;
  return s.substr(i);
}
U32 rstrip(const U32& s) {
  size_t n = s.size();
  while (n > 0 && isspace(s[n - 1])) --n;
  return s.substr(0, n);
}
U32 strip(const U32& s) { return lstrip(rstrip(s)); }
U32 strip_chars(const U32& s, const U32& chars) {
  size_t i = 0, n = s.size();
  while (i < n && chars.find(s[i]) != U32::npos) ++i;
  while (n > i && chars.find(s[n - 1]) != U32::npos) --n;
  return s.substr(i, n - i);
}

std::vector<U32> split_ws(const U32& s) {
  std::vector<U32> out;
  size_t i = 0;
  while (i < s.size()) {
    while (i < s.size() && isspace(s[i])) ++i;
    if (i >= s.size()) break;
    size_t j = i;
    while (j < s.size() && !isspace(s[j])) ++j;
    out.push_back(s.substr(i, j - i));
    i = j;
  }
  return out;
}

std::vector<U32> split_sep(const U32& s, const U32& sep) {
  std::vector<U32> out;
  size_t i = 0;
  for (;;) {
    size_t j = s.find(sep, i);
    if (j == U32::npos) {
      out.push_back(s.substr(i));
      return out;
    }
    out.push_back(s.substr(i, j - i));
    i = j + sep.size();
  }
}

U32 join(const std::vector<U32>& v, const U32& sep) {
  U32 out;
  for (size_t i = 0; i < v.size(); ++i) {
    if (i) out += sep;
    out += v[i];
  }
  return out;
}

U32 replace(const U32& s, const U32& a, const U32& b) {
  if (a.empty()) return s;
  U32 out;
  size_t i = 0;
  for (;;) {
    size_t j = s.find(a, i);
    if (j == U32::npos) break;
    out.append(s, i, j - i);
    out += b;
    i = j + a.size();
  }
  out.append(s, i, U32::npos);
  return out;
}

bool starts_with(const U32& s, const U32& p) { return s.size() >= p.size() && s.compare(0, p.size(), p) == 0; }
bool ends_with(const U32& s, const U32& p) {
  return s.size() >= p.size() && s.compare(s.size() - p.size(), p.size(), p) == 0;
}
U32 collapse_ws(const U32& s) { return join(split_ws(s), U" "); }

static U32 map_norm(const U32& s, int opts) {
  std::string u = to_utf8(s);
  utf8proc_uint8_t* out = nullptr;
  utf8proc_ssize_t n = utf8proc_map(reinterpret_cast<const utf8proc_uint8_t*>(u.data()),
                                    static_cast<utf8proc_ssize_t>(u.size()), &out,
                                    static_cast<utf8proc_option_t>(opts | UTF8PROC_STABLE));
  if (n < 0) return s;
  U32 r = from_utf8(std::string_view(reinterpret_cast<char*>(out), static_cast<size_t>(n)));
  std::free(out);
  return r;
}
U32 nfc(const U32& s) { return map_norm(s, UTF8PROC_COMPOSE); }
U32 nfd(const U32& s) { return map_norm(s, UTF8PROC_DECOMPOSE); }
U32 nfkc(const U32& s) { return map_norm(s, UTF8PROC_COMPOSE | UTF8PROC_COMPAT); }
U32 nfkd(const U32& s) { return map_norm(s, UTF8PROC_DECOMPOSE | UTF8PROC_COMPAT); }

}  // namespace mfe

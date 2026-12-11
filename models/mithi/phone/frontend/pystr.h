// pystr.h: Python 3.12 str semantics the Mithi front end depends on, on UTF-32 strings (one element = one code point,
// as Python indexes str). Unicode data comes from utf8proc 2.8.0 = Unicode 15.0.0, the version of Python 3.12's
// unicodedata, so categories, combining classes and normal forms match the reference interpreter.
#pragma once

#include <cstdint>
#include <string>
#include <string_view>
#include <vector>

namespace mfe {

using U32 = std::u32string;

U32 from_utf8(std::string_view s);
std::string to_utf8(const U32& s);
std::string to_utf8(char32_t c);

// Character predicates (Python str methods on a 1-character string).
int category(char32_t c);          // utf8proc category enum
const char* category_name(char32_t c);  // "Lu", "Mn", ... (unicodedata.category)
int combining(char32_t c);         // unicodedata.combining
bool isspace(char32_t c);          // str.isspace / re \s
bool isalpha(char32_t c);          // L*
bool isdecimal(char32_t c);        // Nd
bool isdigit(char32_t c);          // Nd + Numeric_Type=Digit (superscripts, circled digits, ...)
bool isnumeric(char32_t c);        // N* (Nd, Nl, No)
bool isalnum(char32_t c);
bool isword(char32_t c);           // re \w (str pattern): isalnum or '_'
bool isupper_c(char32_t c);        // cased and uppercase
bool islower_c(char32_t c);
bool iscased(char32_t c);
int decimal_value(char32_t c);     // unicodedata.decimal (or -1)

// String methods.
U32 lower(const U32& s);           // str.lower (full mappings incl. U+0130 and final sigma)
U32 upper(const U32& s);           // str.upper (full mappings for the common special cases: ß, ligatures)
U32 title(const U32& s);           // str.title
U32 capitalize(const U32& s);      // str.capitalize
bool isalpha(const U32& s);        // str.isalpha (non-empty, all alpha)
bool isupper(const U32& s);        // str.isupper
bool islower(const U32& s);
bool isspace_s(const U32& s);
U32 strip(const U32& s);           // str.strip() (Unicode whitespace)
U32 lstrip(const U32& s);
U32 rstrip(const U32& s);
U32 strip_chars(const U32& s, const U32& chars);  // str.strip(chars)
std::vector<U32> split_ws(const U32& s);          // str.split()
std::vector<U32> split_sep(const U32& s, const U32& sep);  // str.split(sep)
U32 join(const std::vector<U32>& v, const U32& sep);
U32 replace(const U32& s, const U32& a, const U32& b);
bool starts_with(const U32& s, const U32& p);
bool ends_with(const U32& s, const U32& p);
U32 collapse_ws(const U32& s);     // " ".join(s.split())

// unicodedata.normalize
U32 nfc(const U32& s);
U32 nfd(const U32& s);
U32 nfkc(const U32& s);
U32 nfkd(const U32& s);

inline U32 U(const char* utf8) { return from_utf8(utf8); }

}  // namespace mfe

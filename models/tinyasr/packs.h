// SPDX-License-Identifier: Apache-2.0
// The publisher's model files (TelegramMessenger/TinyASR) and the languages each is used for. A request names a
// language; a file beside the loaded one holds it when the loaded one does not. The catalog lists the same languages
// for each file (tests/test_multimodal_catalog.py compares the two).
#pragma once

#include <string_view>

namespace tinyasr {

struct Pack {
  const char* name;       // of tinyasr-<name>-<precision>.gguf
  const char* languages;  // the codes that choose it, space separated
};

// A file is chosen by the first line that names the language. en-fa (Persian with English) is chosen by name only.
inline constexpr Pack kPacks[] = {
    {"en-ru-uk", "en ru uk"},
    {"am", "am"},
    {"ar", "ar ar-EG ar-Levantine ar-Gulf ar-IQ ar-MA ar-DZ ar-TN ar-LY ar-SD ar-YE ar-MR"},
    {"be", "be"},
    {"bg-sr-hr-bs-sl-mk", "bg sr sr-Latn hr bs sl mk"},
    {"bn", "bn"},
    {"el", "el"},
    {"en-es-it-pt", "es it pt"},
    {"fa", "fa"},
    {"en-km", "km"},
    {"fr-de", "fr de"},
    {"gu-bn-pa-si-or-as", "gu pa si or as"},
    {"he", "he"},
    {"hi-mr-ur", "hi hi-Deva mr mr-Deva ur"},
    {"hu-fi-et", "hu fi et"},
    {"id-ms", "id ms"},
    {"ja", "ja ja-Hira ja-Kana"},
    {"ka-hy", "ka hy"},
    {"kk-ky", "kk ky"},
    {"ko", "ko"},
    {"ku", "ku ku-Sorani ku-Kurmanji"},
    {"lt-lv", "lt lv"},
    {"mn", "mn"},
    {"my", "my"},
    {"nl-sv-no-da-is-af", "nl sv nb nn da is af no no-Bokmål no-Nynorsk"},
    {"pl-cs-sk", "pl cs sk"},
    {"ro-sq", "ro sq"},
    {"ta-te-kn-ml", "ta te kn ml"},
    {"tg", "tg"},
    {"th-lo", "th lo"},
    {"tk", "tk"},
    {"tr-az", "tr az"},
    {"tt-ba", "tt ba"},
    {"uz", "uz uz-Cyrl uz-Latin-Russian uz-Latn"},
    {"vi", "vi"},
    {"yue", "yue"},
    {"zh", "zh zh-Hant zh-Hans"},
    {"en-fa", ""},
};

// The same code whatever its case and whether it is written with - or _, as Model::language() compares them.
inline bool same_code(std::string_view a, std::string_view b) {
  const auto fold = [](char c) { return c == '_' ? '-' : static_cast<char>(c >= 'A' && c <= 'Z' ? c + 32 : c); };
  if (a.size() != b.size()) return false;
  for (size_t i = 0; i < a.size(); ++i) {
    if (fold(a[i]) != fold(b[i])) return false;
  }
  return true;
}

// The files that are not published in a precision: some language of theirs made more word errors than with the
// publisher's own pack, by over 0.5 points in int4 (against its INT4 pack) or 1 point in q4_k (against float32).
inline constexpr std::string_view kNoInt4 = "en-es-it-pt hi-mr-ur uz";
inline constexpr std::string_view kNoQ4K =
    "el gu-bn-pa-si-or-as he ja ka-hy kk-ky lt-lv nl-sv-no-da-is-af ro-sq ta-te-kn-ml vi yue";

inline bool has_file(std::string_view name, std::string_view precision) {
  const std::string_view without = precision == "int4" ? kNoInt4 : precision == "q4_k" ? kNoQ4K : std::string_view{};
  for (std::string_view rest = without; !rest.empty();) {
    const size_t end = rest.find(' ');
    if (rest.substr(0, end) == name) return false;
    rest.remove_prefix(end == std::string_view::npos ? rest.size() : end + 1);
  }
  return true;
}

// The file chosen by a language code, or "" for a code no file has.
inline std::string_view pack_for(std::string_view code) {
  for (const Pack& pack : kPacks) {
    for (std::string_view rest = pack.languages; !rest.empty();) {
      const size_t end = rest.find(' ');
      if (same_code(rest.substr(0, end), code)) return pack.name;
      rest.remove_prefix(end == std::string_view::npos ? rest.size() : end + 1);
    }
  }
  return {};
}

inline bool is_pack(std::string_view name) {
  for (const Pack& pack : kPacks) {
    if (name == pack.name) return true;
  }
  return false;
}

// The code the model files use for a code that is written otherwise here.
inline std::string_view file_code(std::string_view code) {
  if (same_code(code, "nb")) return "no-Bokmål";
  if (same_code(code, "nn")) return "no-Nynorsk";
  return code;
}

}  // namespace tinyasr

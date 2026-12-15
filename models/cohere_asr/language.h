#pragma once

#include <algorithm>
#include <array>
#include <string_view>

namespace mm_cohere_asr {

inline bool valid_language(std::string_view lang) {
  constexpr std::array<std::string_view, 16> languages = {
      "", "auto", "ar", "de", "el", "en", "es", "fr", "it", "ja", "ko", "nl", "pl", "pt", "vi", "zh"};
  return std::find(languages.begin(), languages.end(), lang) != languages.end();
}

}  // namespace mm_cohere_asr

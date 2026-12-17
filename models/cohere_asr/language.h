#pragma once

#include <algorithm>
#include <array>
#include <string>
#include <string_view>

#include "../../core/src/registry/json_lite.h"

namespace mm_cohere_asr {

inline bool valid_language(std::string_view lang) {
  constexpr std::array<std::string_view, 16> languages = {
      "", "auto", "ar", "de", "el", "en", "es", "fr", "it", "ja", "ko", "nl", "pl", "pt", "vi", "zh"};
  return std::find(languages.begin(), languages.end(), lang) != languages.end();
}

// Returns an error for an invalid request control, otherwise sets the transcript mode and the text to align
// (each empty when omitted).
inline std::string control_error(const char* json, std::string* mode, std::string* align_text) {
  if (!json) return {};
  vc::json::Value control;
  std::string error;
  if (!vc::json::parse(json, &control, &error) || !control.is_object()) return "Cohere control must be a JSON object";
  const auto* value = control.get("transcript_mode");
  const auto* text = control.get("align_text");
  if (control.obj.size() > (value ? 1u : 0u) + (text ? 1u : 0u)) {
    return "Cohere supports only the transcript_mode and align_text controls";
  }
  if (value && (!value->is_string() || (value->str != "clean" && value->str != "verbatim"))) {
    return "unsupported Cohere transcript mode, use clean or verbatim";
  }
  if (text && (!text->is_string() || text->str.find_first_not_of(" \t\r\n") == std::string::npos)) {
    return "Cohere align_text must be the transcript to align";
  }
  if (value) *mode = value->str;
  if (text) *align_text = text->str;
  return {};
}

}  // namespace mm_cohere_asr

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

// Returns an error for an invalid request control, otherwise sets the transcript mode (empty when omitted).
inline std::string control_error(const char* json, std::string* mode) {
  if (!json) return {};
  vc::json::Value control;
  std::string error;
  if (!vc::json::parse(json, &control, &error) || !control.is_object()) return "Cohere control must be a JSON object";
  const auto* value = control.get("transcript_mode");
  if (control.obj.size() > (value ? 1u : 0u)) return "Cohere supports only the transcript_mode control";
  if (value && (!value->is_string() || (value->str != "clean" && value->str != "verbatim"))) {
    return "unsupported Cohere transcript mode, use clean or verbatim";
  }
  if (value) *mode = value->str;
  return {};
}

}  // namespace mm_cohere_asr

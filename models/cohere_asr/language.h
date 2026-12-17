#pragma once

#include "chunking.h"
#include "transcribe.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <string>
#include <string_view>

#include "../../core/src/registry/json_lite.h"

namespace mm_cohere_asr {

inline bool valid_language(std::string_view lang) {
  constexpr std::array<std::string_view, 16> languages = {
      "", "auto", "ar", "de", "el", "en", "es", "fr", "it", "ja", "ko", "nl", "pl", "pt", "vi", "zh"};
  return std::find(languages.begin(), languages.end(), lang) != languages.end();
}

struct RequestControls {
  std::string mode;
  std::string align_text;
  ChunkMode chunk_mode = ChunkMode::quiet;
  size_t chunk_limit = kChunkSamples;
  double length_penalty = 1.0;
  int max_tokens = 0;
  bool refine = true;
};

inline std::string control_error(const char* json, RequestControls& options) {
  if (!json) return {};
  vc::json::Value control;
  std::string error;
  if (!vc::json::parse(json, &control, &error) || !control.is_object()) return "Cohere control must be a JSON object";
  for (const auto& [name, value] : control.obj) {
    if (name == "transcript_mode") {
      if (!value.is_string() || (value.str != "clean" && value.str != "verbatim")) {
        return "unsupported Cohere transcript mode, use clean or verbatim";
      }
      options.mode = value.str;
    } else if (name == "align_text") {
      if (!value.is_string() || value.str.find_first_not_of(" \t\r\n") == std::string::npos) {
        return "Cohere align_text must be the transcript to align";
      }
      options.align_text = value.str;
    } else if (name == "audio_chunk_mode") {
      if (!value.is_string()) return "Cohere audio_chunk_mode must be a string";
      if (value.str == "fixed") options.chunk_mode = ChunkMode::fixed;
      else if (value.str == "none") options.chunk_mode = ChunkMode::none;
      else if (value.str != "auto" && value.str != "quiet_energy") {
        return "Cohere audio_chunk_mode must be auto, quiet_energy, fixed or none";
      }
    } else if (name == "audio_chunk_duration_sec") {
      if (!value.is_number() || !std::isfinite(value.num) || value.num < 0.04 || value.num > 35) {
        return "Cohere audio_chunk_duration_sec must be between 0.04 and 35";
      }
      options.chunk_limit = static_cast<size_t>(std::lround(value.num * 100)) * 160;
    } else if (name == "length_penalty") {
      if (!value.is_number() || !std::isfinite(value.num)) {
        return "Cohere length_penalty must be a finite number";
      }
      options.length_penalty = value.num;
    } else if (name == "max_tokens") {
      if (!value.is_number() || !(value.num >= 1 && value.num <= Transcriber::kMaxGeneratedTokens) ||
          std::trunc(value.num) != value.num) {
        return "Cohere max_tokens must be an integer from 1 to " + std::to_string(Transcriber::kMaxGeneratedTokens);
      }
      options.max_tokens = static_cast<int>(value.num);
    } else if (name == "word_timestamp_resolution") {
      if (!value.is_number() || (value.num != 10 && value.num != 80)) {
        return "Cohere word_timestamp_resolution must be 10 or 80";
      }
      options.refine = value.num == 10;
    } else {
      return "unsupported Cohere control " + name;
    }
  }
  return {};
}

}  // namespace mm_cohere_asr

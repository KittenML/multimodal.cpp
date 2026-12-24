#pragma once
#include <string_view>

namespace vc {

// OpenAI clients send OpenAI's voice names by default. The Kokoro voice each one maps to, or nullptr.
inline const char* kokoro_openai_voice(std::string_view name) {
  if (name == "alloy") return "af_alloy";
  if (name == "echo") return "am_echo";
  if (name == "fable") return "bm_fable";
  if (name == "onyx") return "am_onyx";
  if (name == "nova") return "af_nova";
  if (name == "shimmer") return "af_bella";  // Kokoro has no shimmer voice
  return nullptr;
}

// Whether `name` is one of OpenAI's voices.
inline bool openai_voice(std::string_view name) {
  for (const std::string_view known : {"alloy", "ash", "ballad", "cedar", "coral", "echo", "fable", "marin", "nova", "onyx",
                                       "sage", "shimmer", "verse"})
    if (name == known) return true;
  return false;
}

}  // namespace vc

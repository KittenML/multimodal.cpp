#pragma once

#include <string>
#include <string_view>
#include <vector>

namespace vc::ggml_tts {

// The field of a request that the message of a failed run blames, or "" when the run itself failed. The engine checks
// some values only when it runs. `sent` holds the names of the options that the request set.
inline std::string refused_field(std::string_view message, const std::vector<std::string>& sent) {
  for (std::string_view start : {"unsupported OmniVoice instruct items", "conflicting OmniVoice instruct items",
                                 "OmniVoice instruct cannot mix"})
    if (message.starts_with(start)) return "instructions";
  if (message.starts_with("unsupported OmniVoice language")) return "language";
  for (std::string_view engine : {"BreezeTTS ", "Qwen3 TTS "})
    if (message.starts_with(engine)) message.remove_prefix(engine.size());
  for (const auto& name : sent)
    if (message.starts_with(name) && message.substr(name.size()).starts_with(" must ")) return name;
  return {};
}

}  // namespace vc::ggml_tts

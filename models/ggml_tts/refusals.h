#pragma once

#include <cmath>
#include <cstdlib>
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

// The BreezeTTS controls that are words. The engine reads every other one as a number, and fails on a word with no more
// than "stoll".
inline bool is_text_control(std::string_view name) {
  return name == "instruct" || name == "text_chunk_mode" || name == "stream_chunk_policy";
}

// A number written as a string, such as "50". The engine takes these for its numbers.
inline bool is_number_text(const std::string& text) {
  char* end = nullptr;
  const double value = std::strtod(text.c_str(), &end);
  return !text.empty() && end == text.c_str() + text.size() && std::isfinite(value);
}

// What a control takes, for a value that is not that.
inline std::string control_error(std::string_view name, bool numbers) {
  std::string takes;
  if (name == "duration_sec") takes = "a number of seconds, more than 0 and at most 600";
  else if (name == "max_pause_frames") takes = "a whole number from 0 to 100000";
  else if (name == "long_take_retries") takes = "a whole number from 0 to 10";
  else if (name == "text_chunk_mode") takes = "sentence or tag_aware";
  else if (name == "instruct") takes = "text";
  else if (numbers) takes = "a number";
  else return std::string(name) + " cannot be set for this model: leave it out";
  return std::string(name) + " must be " + takes;
}

}  // namespace vc::ggml_tts

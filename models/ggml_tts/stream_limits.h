// The BreezeTTS streaming controls a request may set. Its decoder graph holds 25 + frames_per_event + lookahead frames
// and the attention mask grows with the square of that, so one large value would take gigabytes.
#pragma once

#include <cmath>
#include <string_view>

namespace vc::ggml_tts {

// Why the value is refused, or nullptr when it is fine or `key` is another control.
inline const char* stream_control_error(std::string_view key, bool is_number, double value) {
  const bool whole = is_number && value == std::floor(value);
  if (key == "stream_frames_per_event" && !(whole && value >= 1 && value <= 50))
    return "stream_frames_per_event must be a whole number from 1 to 50";
  if (key == "stream_lookahead_margin" && !(whole && value >= 0 && value <= 25))
    return "stream_lookahead_margin must be a whole number from 0 to 25";
  return nullptr;
}

}  // namespace vc::ggml_tts

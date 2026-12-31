// ZONOS3 speech that a length limit cut before its end is an error, not a success.
#pragma once
#include <string>

namespace mm_zonos3 {

// The error of speech that stopped before all of it was made, or empty when it is complete. `frames` is the number of
// audio frames made, `end` the frame the model ended its speech at (-1: it did not end it). `limit` is max_new_tokens,
// `room` the rows the model context had left for speech.
inline std::string cut_error(int frames, int end, int limit, int room) {
  if (frames == end) return {};
  const std::string tail = " before it ended, so it is not complete; use a shorter text";
  if (room < limit) return "the speech reached the end of the model context" + tail;
  return "the speech reached max_new_tokens (" + std::to_string(limit) + ")" + tail + " or raise max_new_tokens";
}

}  // namespace mm_zonos3

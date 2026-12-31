// VoxCPM2 speech that a length limit cut before its end is an error, not a success.
#pragma once
#include <algorithm>
#include <string>

namespace mm_voxcpm2 {

// The error of speech that stopped before the model ended it, or empty when it may be returned. `ended`: the model
// ended its speech. `patches` were made, of `limit` left of max_new_tokens (`max_new_tokens`) and `room` positions
// left in the context. A stop below both is the publisher's guard against speech that runs on, which the publisher
// returns as it is.
inline std::string cut_error(bool ended, int patches, int limit, int room, int max_new_tokens) {
  if (ended || patches < std::min(limit, room)) return {};
  const std::string tail = " before it ended, so it is not complete; use a shorter text";
  if (room < limit) return "the speech reached the end of the model context" + tail;
  return "the speech reached max_new_tokens (" + std::to_string(max_new_tokens) + ")" + tail + " or raise max_new_tokens";
}

}  // namespace mm_voxcpm2

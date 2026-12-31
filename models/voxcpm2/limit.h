// VoxCPM2 speech that a limit cut before its end is an error, not a success.
#pragma once
#include <algorithm>
#include <cstdio>
#include <string>

namespace mm_voxcpm2 {

// The error of speech that stopped before the model ended it, or empty when it may be returned. `ended`: the model
// ended its speech. `patches` were made, of `limit` left of max_new_tokens (`max_new_tokens`) and `room` positions
// left in the context. A stop below both is the guard against speech that runs on, `ratio` patches per text token; the
// publisher returns that speech cut, which is not all of it either.
inline std::string cut_error(bool ended, int patches, int limit, int room, int max_new_tokens, double ratio) {
  if (ended) return {};
  const std::string tail = " before it ended, so it is not complete; ";
  if (patches >= std::min(limit, room)) {
    if (room < limit) return "the speech reached the end of the model context" + tail + "use a shorter text";
    return "the speech reached max_new_tokens (" + std::to_string(max_new_tokens) + ")" + tail +
           "use a shorter text or raise max_new_tokens";
  }
  char shown[32];
  std::snprintf(shown, sizeof shown, "%g", ratio);
  return "the speech reached retry_badcase_ratio_threshold (" + std::string(shown) + " patches per text token)" + tail +
         "change the seed or raise the threshold";
}

}  // namespace mm_voxcpm2

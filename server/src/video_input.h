// An uploaded video, decoded in memory for video editing. The bytes are untrusted: MP4, MOV, MKV and WebM only, a fixed
// list of codecs, no other file or protocol is ever opened, and size, length and sound are bounded. Time and memory are
// not: a crafted file may make FFmpeg spend more of both than the checks here know of.
#pragma once

#include <algorithm>
#include <cstdint>
#include <string>
#include <string_view>
#include <vector>

namespace vc {

constexpr int64_t max_video_pixels = 160'000'000;  // all frames of one clip

// Whether a clip is over the pixel limit. A video to edit brings its own size when the request gives none, so nothing
// can be said before it is decoded.
inline bool clip_too_large(int64_t width, int64_t height, int64_t frames, int64_t max_pixels, bool size_known = true) {
  return size_known && width * height * frames > max_pixels;
}

// The range to redo as the engine takes it, in float seconds. False when floats leave no time in it.
inline bool retake_range(double start, double end, double duration, float& from, float& to) {
  from = static_cast<float>(start);
  to = static_cast<float>(std::min(end, duration));
  return from < to;
}

struct VideoRequest {
  int width = 0, height = 0;  // 0: the video's own size, cropped to multiples of 32
  int frames = 0;             // 0: the whole video
  int64_t max_pixels = max_video_pixels;
  double max_decode_seconds = 60;
};

struct SourceVideo {
  int width = 0, height = 0, fps = 0;
  int frames = 0;            // frames of the video that are edited
  std::vector<uint8_t> rgb;  // whole frames: `frames`, then the last one again up to one plus a multiple of eight
  std::vector<float> pcm;    // interleaved, from the first frame to the end of rgb's frames; empty without sound
  int rate = 0, channels = 0;

  int padded_frames() const { return width ? int(rgb.size() / (size_t(width) * height * 3)) : 0; }
};

// Empty, or why the video cannot be used.
std::string decode_source_video(std::string_view bytes, const VideoRequest& request, SourceVideo& out);

}  // namespace vc

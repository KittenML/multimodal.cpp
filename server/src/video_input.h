// An uploaded video, decoded in memory for video editing. The bytes are untrusted: MP4, MOV, MKV and WebM only, a fixed
// list of codecs, no other file or protocol is ever opened, and size, length and sound are bounded.
#pragma once

#include <cstdint>
#include <string>
#include <string_view>
#include <vector>

namespace vc {

struct VideoRequest {
  int width = 0, height = 0;  // 0: the video's own size, cropped to multiples of 32
  int frames = 0;             // 0: the whole video
  int64_t max_pixels = 160'000'000;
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

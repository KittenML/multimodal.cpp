// An uploaded video, decoded in memory for video editing. The bytes are untrusted: MP4, MOV, MKV and WebM only, a fixed
// list of codecs, no other file or protocol is ever opened, and size, length and sound are bounded. A crafted file may
// still make FFmpeg spend more time or memory than these checks know of, so the server decodes in a child process with
// limits on both (decode_source_video_isolated).
#pragma once

#include <algorithm>
#include <cstdint>
#include <functional>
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
  uint64_t max_decode_memory = 0;  // of the decoding child, over what it starts with and twice the upload; 0: by max_pixels
};

struct SourceVideo {
  int width = 0, height = 0, fps = 0;
  int frames = 0;            // frames of the video that are edited
  std::vector<uint8_t> rgb;  // whole frames: `frames`, then the last one again up to one plus a multiple of eight
  std::vector<float> pcm;    // interleaved, from the first frame to the end of rgb's frames; empty without sound
  int rate = 0, channels = 0;

  int padded_frames() const { return width ? int(rgb.size() / (size_t(width) * height * 3)) : 0; }
};

constexpr const char* video_too_big = "not enough memory to decode the video: choose a smaller size or fewer frames";

// Empty, or why the video cannot be used.
std::string decode_source_video(std::string_view bytes, const VideoRequest& request, SourceVideo& out);

// decode_source_video in a child process that is killed at the time limit or when `cancelled` says so, and cannot take
// more than the memory limit. Linux; elsewhere it decodes here. Throws if the child cannot run: nothing is decoded here
// then. `program` is this executable, which must pass video_decoder_flag on to video_decoder_child().
std::string decode_source_video_isolated(std::string_view bytes, VideoRequest request, SourceVideo& out,
                                         const std::function<bool()>& cancelled = {}, const char* program = "/proc/self/exe");
constexpr const char* video_decoder_flag = "--decode-video-child";
int video_decoder_child();  // reads the upload from stdin, writes the result to stdout

}  // namespace vc

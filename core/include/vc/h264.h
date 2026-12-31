#pragma once
#include <cstdint>
#include <string>

namespace vc {

// The most blocks of 16x16 pixels that one picture has in an H.264 video of level 5.1, the last one that players support
// in general and that OpenH264 writes. The shape does not matter: a side may have 543 of them, more than any model makes.
constexpr std::int64_t h264_blocks = 36'864;

// Empty, or why a video of this size cannot be saved, with the largest size of the same width. Sides are multiples of `step`.
inline std::string h264_size_error(std::int64_t width, std::int64_t height, std::int64_t step) {
  const auto across = (width + 15) / 16, down = (height + 15) / 16;
  if (width <= 0 || height <= 0 || across * down <= h264_blocks) return {};
  const auto size = [&](std::int64_t tall) { return std::to_string(width) + "x" + std::to_string(tall); };
  return size(height) + " is too large for an H.264 video: at this width the largest size is " +
         size(h264_blocks / across * 16 / step * step);
}

}  // namespace vc

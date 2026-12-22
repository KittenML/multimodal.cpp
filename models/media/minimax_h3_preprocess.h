#pragma once

#include "minimax_h3_runtime.h"
#include "qwen_image_tokenizer.h"

#include <cstdint>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace vc::media {

struct MiniMaxH3Request {
  std::vector<int32_t> tokens;
  std::vector<MiniMaxH3ImageReference> references;
  size_t height;
  size_t width;
};

// The size a request is generated at, as {height, width}: at least min_generation_area pixels, sides in multiples of 32.
std::pair<int64_t, int64_t> minimax_h3_canvas(int64_t height, int64_t width, int64_t min_generation_area);

// C++ port of the publisher preprocessing (tokenizer, canvas, Pillow resizes and normalisation).
// `reference_images` are encoded PNGs in prompt order.
MiniMaxH3Request minimax_h3_prepare(const QwenImageTokenizer& tokenizer, std::string_view prompt,
                                    const std::vector<std::string>& reference_images, int64_t height, int64_t width,
                                    int64_t min_generation_area);

// Pillow-exact Lanczos resize of 8-bit RGB, used when the request size differs from the generation canvas.
std::vector<uint8_t> minimax_h3_resize_rgb(const std::vector<uint8_t>& rgb, size_t height, size_t width,
                                           size_t target_height, size_t target_width);

}  // namespace vc::media

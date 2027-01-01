#include "minimax_h3_preprocess.h"

#include "qwen_image_21_preprocess.h"

#include <png.h>

#include <algorithm>
#include <cmath>
#include <memory>
#include <stdexcept>

namespace vc::media {
namespace {

constexpr int32_t kVisionStart = 151652, kImagePad = 151655, kVisionEnd = 151653;
constexpr size_t kMaxTokens = 4096;

// Python's round() is round-half-even, as is nearbyint in the default rounding mode.
int64_t round32(double value) { return int64_t(std::nearbyint(value / 32)) * 32; }

void extend(std::vector<int32_t>& tokens, std::vector<int32_t> more) {
  if (more.size() > kMaxTokens) more.resize(kMaxTokens);
  tokens.insert(tokens.end(), more.begin(), more.end());
}

QwenImage21Reference decode_rgba(const std::string& bytes) {
  png_image image{};
  image.version = PNG_IMAGE_VERSION;
  if (!png_image_begin_read_from_memory(&image, bytes.data(), bytes.size()))
    throw std::invalid_argument(std::string("MiniMax-H3 references must be PNG images: ") + image.message);
  const std::unique_ptr<png_image, decltype(&png_image_free)> release(&image, &png_image_free);
  // Pillow's convert("RGB") drops alpha without compositing, so read straight RGBA and ignore A.
  image.format = PNG_FORMAT_RGBA;
  image.flags |= PNG_IMAGE_FLAG_16BIT_sRGB;  // 16-bit with no gamma chunk is sRGB, not linear light
  QwenImage21Reference result{{int(image.width), int(image.height)}, std::vector<uint8_t>(PNG_IMAGE_SIZE(image))};
  if (!png_image_finish_read(&image, nullptr, result.rgba.data(), 0, nullptr)) throw std::invalid_argument(image.message);
  for (size_t i = 3; i < result.rgba.size(); i += 4) result.rgba[i] = 255;
  return result;
}

QwenImage21Reference resize(const QwenImage21Reference& image, QwenImage21Extent target, bool bicubic = false) {
  if (image.extent.width == target.width && image.extent.height == target.height) return image;
  return {target, qwen_image_21_resize_rgba(image, target, bicubic)};
}

// Publisher reference_size(): scale the short edge into [minimum, maximum] in multiples of 32.
QwenImage21Reference reference_size(const QwenImage21Reference& image, int minimum, int maximum) {
  const int short_edge = std::min(image.extent.width, image.extent.height);
  if (short_edge < 32) throw std::invalid_argument("reference images need at least 32 pixels on each side");
  if (minimum <= short_edge && short_edge <= maximum) return image;
  const double scale = double(short_edge < minimum ? minimum : maximum) / short_edge;
  return resize(image, {int(std::max<int64_t>(32, round32(image.extent.width * scale))),
                        int(std::max<int64_t>(32, round32(image.extent.height * scale)))});
}

}  // namespace

std::pair<int64_t, int64_t> minimax_h3_canvas(int64_t height, int64_t width, int64_t min_generation_area) {
  const double scale = std::max(1.0, std::sqrt(double(min_generation_area) / double(height * width)));
  return {std::max<int64_t>(32, round32(height * scale)), std::max<int64_t>(32, round32(width * scale))};
}

MiniMaxH3Request minimax_h3_prepare(const QwenImageTokenizer& tokenizer, std::string_view prompt,
                                    const std::vector<std::string>& reference_images, int64_t height, int64_t width,
                                    int64_t min_generation_area) {
  if (height < 1 || height > 4096 || width < 1 || width > 4096 || min_generation_area < 1024 || min_generation_area > 4096 * 4096)
    throw std::invalid_argument("image sides must be between 1 and 4096 and min_generation_area between 1024 and 16777216");
  MiniMaxH3Request result;
  // NumPy rounds these Python doubles to float32; match that (not the float literals) bit for bit.
  const float mean[3]{float(0.485), float(0.456), float(0.406)}, stddev[3]{float(0.229), float(0.224), float(0.225)};
  const float inverse = float(1.0 / 255);
  for (size_t index = 0; index < reference_images.size(); ++index) {
    const auto rgb = decode_rgba(reference_images[index]);
    const auto vae = reference_size(rgb, 1024, 2048);
    auto vision = reference_size(rgb, 1024, 1024);
    if (std::max({vae.extent.width, vae.extent.height, vision.extent.width, vision.extent.height}) > 4096)
      throw std::invalid_argument("reference is too wide or tall after resizing");
    vision = resize(vision, {int(round32(vision.extent.width)), int(round32(vision.extent.height))}, true);
    const size_t h = vae.extent.height, w = vae.extent.width, vh = vision.extent.height, vw = vision.extent.width;
    if (!vh || !vw) throw std::invalid_argument("reference is too small after resizing");

    MiniMaxH3ImageReference reference{h, w, std::vector<float>(3 * h * w), vh / 16, vw / 16, 0, std::vector<float>(6 * vh * vw)};
    for (size_t c = 0; c < 3; ++c)
      for (size_t pixel = 0; pixel < h * w; ++pixel)
        reference.normalized_pixels[c * h * w + pixel] = (float(vae.rgba[pixel * 4 + c]) / 255.0f - mean[c]) / stddev[c];
    // views[c, Y*32+dy*16+py, X*32+dx*16+px] -> (Y, X, dy, dx, c, repeat 2, py, px)
    for (size_t y = 0; y < vh; ++y)
      for (size_t x = 0; x < vw; ++x)
        for (size_t c = 0; c < 3; ++c) {
          const float value = (float(vision.rgba[(y * vw + x) * 4 + c]) * inverse - 0.5f) / 0.5f;
          const size_t block = (((y / 32) * (vw / 32) + x / 32) * 2 + (y / 16) % 2) * 2 + (x / 16) % 2;
          for (size_t repeat = 0; repeat < 2; ++repeat)
            reference.vision_patches[((block * 3 + c) * 2 + repeat) * 256 + (y % 16) * 16 + x % 16] = value;
        }
    extend(result.tokens, tokenizer.tokenize("Picture " + std::to_string(index + 1) + ": "));
    result.tokens.push_back(kVisionStart);
    reference.prompt_offset = result.tokens.size();
    result.tokens.insert(result.tokens.end(), (vw / 32) * (vh / 32), kImagePad);
    result.tokens.push_back(kVisionEnd);
    result.references.push_back(std::move(reference));
  }
  extend(result.tokens, tokenizer.tokenize(prompt));
  const auto [canvas_height, canvas_width] = minimax_h3_canvas(height, width, min_generation_area);
  result.height = size_t(canvas_height);
  result.width = size_t(canvas_width);
  return result;
}

std::vector<uint8_t> minimax_h3_resize_rgb(const std::vector<uint8_t>& rgb, size_t height, size_t width,
                                           size_t target_height, size_t target_width) {
  QwenImage21Reference image{{int(width), int(height)}, std::vector<uint8_t>(width * height * 4, 255)};
  for (size_t pixel = 0; pixel < width * height; ++pixel) std::copy_n(&rgb[pixel * 3], 3, &image.rgba[pixel * 4]);
  const auto resized = resize(image, {int(target_width), int(target_height)});
  std::vector<uint8_t> result(target_width * target_height * 3);
  for (size_t pixel = 0; pixel < target_width * target_height; ++pixel) std::copy_n(&resized.rgba[pixel * 4], 3, &result[pixel * 3]);
  return result;
}

}  // namespace vc::media

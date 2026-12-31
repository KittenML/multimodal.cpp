#pragma once

// The picture and mask of an image-to-image or inpainting request, brought to the size of the picture to make.

#include "qwen_image_21_preprocess.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <vector>

namespace vc::media {

// How many of `steps` are skipped at this strength, as the publisher's get_timesteps counts.
inline int repaint_first_step(int steps, double strength) {
  // In double, as Python counts: in float 10 x 0.6 is above 6 and runs one step more.
  const double run = std::min(double(steps) * strength, double(steps));
  return int(std::max(double(steps) - run, 0.0));
}

// The centred part of an RGBA picture that has the shape of width x height, resized to it with Pillow's Lanczos, as
// packed RGB. Transparency is dropped, as PIL's convert("RGB") does.
inline std::vector<uint8_t> repaint_fitted(const QwenImage21Reference& picture, int width, int height) {
  const int w = picture.extent.width, h = picture.extent.height;
  const int cw = int(std::clamp<long long>(std::llround(double(h) * width / height), 1, w));
  const int ch = int(std::clamp<long long>(std::llround(double(w) * height / width), 1, h));
  QwenImage21Reference part{{cw, ch}, std::vector<uint8_t>(size_t(cw) * ch * 4)};
  for (int y = 0; y < ch; ++y)
    std::memcpy(&part.rgba[size_t(y) * cw * 4], &picture.rgba[(size_t(y + (h - ch) / 2) * w + (w - cw) / 2) * 4], size_t(cw) * 4);
  for (size_t i = 3; i < part.rgba.size(); i += 4) part.rgba[i] = 255;
  const auto resized = cw == width && ch == height ? std::move(part.rgba) : qwen_image_21_resize_rgba(part, {width, height});
  std::vector<uint8_t> rgb(size_t(width) * height * 3);
  for (size_t i = 0; i < size_t(width) * height; ++i) std::memcpy(&rgb[i * 3], &resized[i * 4], 3);
  return rgb;
}

// Which pixels of a mask are repainted, as a grey RGBA picture (255: repaint). A mask with transparency marks them as
// the OpenAI API does, with its transparent pixels; one without, as diffusers does, with its light pixels.
inline QwenImage21Reference repaint_marks(QwenImage21Reference mask) {
  bool transparency = false;
  for (size_t i = 3; i < mask.rgba.size() && !transparency; i += 4) transparency = mask.rgba[i] < 128;
  for (size_t i = 0; i < mask.rgba.size(); i += 4) {
    auto* p = &mask.rgba[i];
    // PIL's luma, the "L" mode diffusers converts a mask to.
    const bool repaint = transparency ? p[3] < 128 : (p[0] * 19595 + p[1] * 38470 + p[2] * 7471 + 0x8000) >> 16 >= 128;
    p[0] = p[1] = p[2] = repaint ? 255 : 0;
    p[3] = 255;
  }
  return mask;
}

// repaint_marks() at the size of the picture to make, one byte a pixel: resized, then cut at half, as diffusers does.
inline std::vector<uint8_t> repaint_fitted_mask(const QwenImage21Reference& marks, int width, int height) {
  const auto rgb = repaint_fitted(marks, width, height);
  std::vector<uint8_t> mask(size_t(width) * height);
  for (size_t i = 0; i < mask.size(); ++i) mask[i] = rgb[i * 3] >= 128 ? 255 : 0;
  return mask;
}

}  // namespace vc::media

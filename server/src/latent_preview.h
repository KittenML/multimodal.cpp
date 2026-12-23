#pragma once

// A rough picture of a latent while it is being made. Every latent pixel becomes scale x scale RGB pixels, each a linear
// function of the channels of the 3 x 3 latent pixels around it: a latent-to-RGB preview like ComfyUI's, with neighbours,
// because without them these decoders' latents give a checkerboard. The weights in latent_preview_factors.h were fitted by
// least squares against each model's own VAE decoder.

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <numeric>
#include <string>
#include <vector>

#include "latent_preview_factors.h"
#include "png_encode.h"
#include "util.h"

namespace vc {

// A float sum needs a fixed order, so the compiler keeps it scalar. Eight partial sums go into one vector register
// (2.3 times faster per preview here).
inline float preview_dot(const float* a, const float* b, size_t n) {
  float lanes[8] = {};
  size_t i = 0;
  for (; i + 8 <= n; i += 8)
    for (int l = 0; l < 8; ++l) lanes[l] += a[i + l] * b[i + l];
  for (; i < n; ++i) lanes[0] += a[i] * b[i];
  return std::accumulate(lanes, lanes + 8, 0.0f);
}

// Base64 PNG of a latent: channel c of the pixel (x, y) is latent[c * plane + y * columns + x].
inline std::string preview_png(const float* latent, size_t plane, int columns, int rows, const PreviewFactors& factors) {
  const int scale = factors.scale, width = columns * scale, height = rows * scale;
  const size_t inputs = size_t(factors.channels) * 9 + 1;
  std::vector<uint8_t> rgb(size_t(width) * height * 3);
  std::vector<float> around(inputs, 1.0f);  // the nine pixels' channels, then 1 for the bias
  for (int y = 0; y < rows; ++y)
    for (int x = 0; x < columns; ++x) {
      float* input = around.data();
      for (int dy = -1; dy <= 1; ++dy)
        for (int dx = -1; dx <= 1; ++dx) {
          const size_t at = size_t(std::clamp(y + dy, 0, rows - 1)) * columns + std::clamp(x + dx, 0, columns - 1);
          for (int c = 0; c < factors.channels; ++c) *input++ = latent[c * plane + at];
        }
      const float* weight = factors.weights;
      for (int dy = 0; dy < scale; ++dy)
        for (int dx = 0; dx < scale; ++dx)
          for (int color = 0; color < 3; ++color, weight += inputs) {
            float value = preview_dot(around.data(), weight, inputs);
            value = value > 0 ? std::min(value + 0.5f, 255.0f) : 0.0f;  // also for a NaN latent
            rgb[(size_t(y * scale + dy) * width + x * scale + dx) * 3 + color] = uint8_t(value);
          }
    }
  return base64(encode_png(rgb.data(), width, height, 3));
}

}  // namespace vc

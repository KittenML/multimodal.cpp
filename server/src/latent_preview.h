#pragma once

// Each latent pixel becomes scale x scale RGB pixels. A nonzero radius includes neighbouring cells to reduce
// checkerboard patterns. The coefficients in latent_preview_factors.h are fitted to each model's own VAE.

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

// Eight partial sums provide a fixed reduction order.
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
  const int radius = factors.radius, side = 2 * radius + 1;
  const size_t inputs = size_t(factors.channels) * side * side + 1;
  std::vector<uint8_t> rgb(size_t(width) * height * 3);
  std::vector<float> around(inputs, 1.0f);  // the selected cells' channels, then 1 for the bias
  for (int y = 0; y < rows; ++y)
    for (int x = 0; x < columns; ++x) {
      float* input = around.data();
      for (int dy = -radius; dy <= radius; ++dy)
        for (int dx = -radius; dx <= radius; ++dx) {
          // Moving right reuses every column except the last. The first pixel of each row starts fresh.
          if (x && dx < radius) {
            std::copy_n(input + factors.channels, factors.channels, input);
            input += factors.channels;
            continue;
          }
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
  // A single-cell fit leaves a faint grid. Blend one eighth of each neighbour along each axis.
  if (radius == 0) {
    std::vector<uint8_t> tmp(rgb.size());
    for (int y = 0; y < height; ++y)
      for (int x = 0; x < width; ++x)
        for (int c = 0; c < 3; ++c) {
          const size_t i = (size_t(y) * width + x) * 3 + c;
          tmp[i] = uint8_t((rgb[x ? i - 3 : i] + 6 * rgb[i] + rgb[x + 1 < width ? i + 3 : i] + 4) / 8);
        }
    const size_t stride = size_t(width) * 3;
    for (int y = 0; y < height; ++y)
      for (size_t i = y * stride; i < (y + 1) * stride; ++i)
        rgb[i] = uint8_t((tmp[y ? i - stride : i] + 6 * tmp[i] + tmp[y + 1 < height ? i + stride : i] + 4) / 8);
  }
  return base64(encode_png(rgb.data(), width, height, 3));
}

}  // namespace vc

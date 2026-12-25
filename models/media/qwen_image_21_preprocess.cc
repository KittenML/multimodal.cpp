#include "qwen_image_21_preprocess.h"

#include <algorithm>
#include <cmath>
#include <numbers>
#include <stdexcept>

namespace vc::media {
namespace {

constexpr int kChannels = 4;
constexpr int kFilterBits = 22;
constexpr int kFilterUnit = 1 << kFilterBits;

struct Filter {
  int start;
  std::vector<int> weights;
};

double lanczos(double position) {
  if (position == 0) return 1;
  if (std::abs(position) >= 3) return 0;
  const double angle = std::numbers::pi * position;
  return (std::sin(angle) / angle) * (std::sin(angle / 3) / (angle / 3));
}

// Pillow's bicubic kernel (a = -0.5, support 2).
double bicubic(double position) {
  const double x = std::abs(position);
  if (x < 1) return (1.5 * x - 2.5) * x * x + 1;
  if (x < 2) return (((x - 5) * x + 8) * x - 4) * -0.5;
  return 0;
}

std::vector<Filter> filters(int source, int target, bool cubic) {
  const double scale = double(source) / target;
  const double filter_scale = std::max(scale, 1.0);
  const double support = (cubic ? 2 : 3) * filter_scale;
  std::vector<Filter> result;
  result.reserve(target);
  for (int index = 0; index < target; ++index) {
    const double center = (index + 0.5) * scale;
    const int first = std::max(0, int(center - support + 0.5));
    const int last = std::min(source, int(center + support + 0.5));
    std::vector<double> weights(last - first);
    double sum = 0;
    for (int pixel = first; pixel < last; ++pixel) {
      const double offset = (pixel - center + 0.5) / filter_scale;
      const double value = cubic ? bicubic(offset) : lanczos(offset);
      weights[pixel - first] = value;
      sum += value;
    }
    Filter filter{first, {}};
    filter.weights.reserve(weights.size());
    for (const double value : weights) filter.weights.push_back(int(std::round(value / sum * kFilterUnit)));
    result.push_back(std::move(filter));
  }
  return result;
}

std::vector<uint8_t> resample(std::span<const uint8_t> pixels, int source, int target, int lines,
                              int source_cell_stride, int source_line_stride,
                              int target_cell_stride, int target_line_stride, bool cubic) {
  const auto kernels = filters(source, target, cubic);
  std::vector<uint8_t> output(size_t(target) * lines * kChannels);
  for (int line = 0; line < lines; ++line) {
    for (int i = 0; i < target; ++i) {
      const auto& kernel = kernels[i];
      const size_t start = (size_t(line) * source_line_stride + kernel.start * source_cell_stride) * kChannels;
      const size_t end = (size_t(line) * target_line_stride + i * target_cell_stride) * kChannels;
      for (int channel = 0; channel < kChannels; ++channel) {
        int value = kFilterUnit / 2;
        for (size_t tap = 0; tap < kernel.weights.size(); ++tap)
          value += pixels[start + tap * source_cell_stride * kChannels + channel] * kernel.weights[tap];
        output[end + channel] = static_cast<uint8_t>(std::clamp(value >> kFilterBits, 0, 255));
      }
    }
  }
  return output;
}

}  // namespace

QwenImage21Extent qwen_image_21_reference_extent(QwenImage21Extent source, int output_resolution) {
  if (source.width < 1 || source.height < 1 || source.width > 4096 || source.height > 4096 ||
      output_resolution < 256 || output_resolution > 2048)
    throw std::invalid_argument("Qwen Image references require input sides of 1 to 4096 and an output resolution of 256 to 2048");
  const double ratio = double(source.width) / source.height;
  const double width = std::sqrt(double(output_resolution) * output_resolution * ratio);
  const QwenImage21Extent target{int(std::nearbyint(width / 32) * 32), int(std::nearbyint(width / ratio / 32) * 32)};
  // The vision processor independently enforces a 256² minimum area. At smaller
  // resized areas its enlarged grid would no longer match the VAE's latent slots.
  if (target.width < 32 || target.height < 32 || int64_t(target.width) * target.height < 256 * 256 ||
      target.width > 4096 || target.height > 4096)
    throw std::invalid_argument("Qwen Image reference aspect ratio and output resolution produce an unsupported image grid");
  return target;
}

QwenImage21Extent qwen_image_21_output_extent(QwenImage21Extent reference) {
  const int longest = std::max({kQwenImage21MaxSide, reference.width, reference.height});
  const auto side = [&](int length) { return std::max(32, length * kQwenImage21MaxSide / longest / 32 * 32); };
  return {side(reference.width), side(reference.height)};
}

std::vector<uint8_t> qwen_image_21_resize_rgba(const QwenImage21Reference& reference, QwenImage21Extent target, bool bicubic) {
  const auto [width, height] = reference.extent;
  if (width < 1 || height < 1 || reference.rgba.size() != size_t(width) * height * kChannels)
    throw std::invalid_argument("Qwen Image reference RGBA does not match its dimensions");
  if (width == target.width && height == target.height) return reference.rgba;

  // As in Pillow's RGBA Lanczos resize, use 8-bit premultiplied RGB during
  // filtering, then restore straight alpha for the VAE and vision encoder.
  auto pixels = reference.rgba;
  for (size_t pixel = 0; pixel < pixels.size(); pixel += kChannels) {
    const int alpha = pixels[pixel + 3];
    for (size_t channel = 0; channel < 3; ++channel)
      pixels[pixel + channel] = static_cast<uint8_t>((pixels[pixel + channel] * alpha + 127) / 255);
  }
  // Pillow 13 runs the vertical pass first when it shrinks while the horizontal pass enlarges (8-bit rounding between passes makes the order visible).
  if (target.width > width && target.height < height) {
    pixels = resample(pixels, height, target.height, width, width, 1, width, 1, bicubic);
    pixels = resample(pixels, width, target.width, target.height, 1, width, 1, target.width, bicubic);
  } else {
    if (width != target.width)
      pixels = resample(pixels, width, target.width, height, 1, width, 1, target.width, bicubic);
    if (height != target.height)
      pixels = resample(pixels, height, target.height, target.width, target.width, 1, target.width, 1, bicubic);
  }
  for (size_t pixel = 0; pixel < pixels.size(); pixel += kChannels) {
    const int alpha = pixels[pixel + 3];
    if (alpha == 0 || alpha == 255) continue;
    for (size_t channel = 0; channel < 3; ++channel)
      pixels[pixel + channel] = static_cast<uint8_t>(std::min(255, pixels[pixel + channel] * 255 / alpha));
  }
  return pixels;
}

}  // namespace vc::media

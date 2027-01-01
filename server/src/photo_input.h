// Image and video engines decode PNG only. Photos, and Open WebUI's uploads of them, are JPEG.
#pragma once

#include <png.h>

#include <algorithm>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <string>

#include "image_scale.h"
#include "png_chunk.h"

#define STB_IMAGE_IMPLEMENTATION
#define STB_IMAGE_STATIC
#define STBI_ONLY_JPEG
// Zeroed: stb accepts a truncated JPEG and never writes the planes it did not reach, which would send heap contents out.
#define STBI_MALLOC(size) std::calloc(1, size)
#define STBI_REALLOC(pointer, size) std::realloc(pointer, size)
#define STBI_FREE(pointer) std::free(pointer)
#include <stb_image.h>

namespace vc {

// The EXIF orientation (1-8) of a JPEG, 1 when absent. stb_image ignores it, so phone photos would lie sideways.
inline int jpeg_orientation(const std::string& jpeg) {
  const auto* p = reinterpret_cast<const unsigned char*>(jpeg.data());
  for (size_t at = 2; at + 4 <= jpeg.size() && p[at] == 0xff;) {
    const unsigned marker = p[at + 1];
    const size_t length = size_t(p[at + 2]) << 8 | p[at + 3];
    if (marker == 0xda || length < 2 || at + 2 + length > jpeg.size()) break;
    if (marker == 0xe1 && length >= 16 && std::memcmp(p + at + 4, "Exif\0\0", 6) == 0) {
      const auto* tiff = p + at + 10;
      const size_t size = length - 8;
      const bool little = tiff[0] == 'I';
      const auto u16 = [&](size_t o) {
        return little ? uint32_t(tiff[o]) | uint32_t(tiff[o + 1]) << 8 : uint32_t(tiff[o]) << 8 | tiff[o + 1];
      };
      const auto u32 = [&](size_t o) { return little ? u16(o) | u16(o + 2) << 16 : u16(o) << 16 | u16(o + 2); };
      const size_t directory = u32(4);
      if (directory > size - 2) break;
      for (size_t i = 0; i < u16(directory) && directory + 14 + 12 * i <= size; ++i) {
        if (u16(directory + 2 + 12 * i) != 0x0112) continue;
        const auto value = u16(directory + 10 + 12 * i);
        return value >= 1 && value <= 8 ? int(value) : 1;
      }
      break;
    }
    at += 2 + length;
  }
  return 1;
}

// The scans stb would decode. Segments are skipped by their length and the walk ends with the image, so thumbnails,
// metadata and data appended after it (a motion photo's video) do not count.
inline int jpeg_scans(const std::string& jpeg) {
  const auto* p = reinterpret_cast<const unsigned char*>(jpeg.data());
  int scans = 0;
  for (size_t at = 2; at + 3 < jpeg.size();) {
    const unsigned marker = p[at + 1];
    if (p[at] != 0xff || marker == 0x00 || marker == 0xff) {
      ++at;  // compressed data, or padding that stb also skips
    } else if (marker == 0xd9) {
      break;
    } else if (marker == 0x01 || (marker >= 0xd0 && marker <= 0xd8)) {
      at += 2;  // markers without a length
    } else {
      scans += marker == 0xda;
      at += 2 + (size_t(p[at + 2]) << 8 | p[at + 3]);
    }
  }
  return scans;
}

// Turns a JPEG into an upright PNG, and scales a JPEG or a PNG with a side over 4096 pixels, the most the engines that
// draw take, down to that. Anything else is left for the engine's PNG decoder. `whole` is for an engine that answers
// with the picture itself: it keeps its size (to 65535 a side, the most a JPEG can say) and its colour profile.
// False: over 64 megapixels, more than 100 scans, or a picture that cannot be decoded.
inline bool photo_to_png(std::string& bytes, bool whole = false) {
  const int most_side = whole ? 65535 : 4096;
  constexpr int64_t most_pixels = 64'000'000;
  const bool jpeg = bytes.compare(0, 3, "\xff\xd8\xff") == 0;
  int w = 0, h = 0, channels = 3;
  std::string pixels;
  if (jpeg) {
    // Each progressive scan walks the whole image, so thousands of tiny scans would hold the thread for minutes.
    if (jpeg_scans(bytes) > 100) return false;
    const auto* data = reinterpret_cast<const stbi_uc*>(bytes.data());
    const int size = static_cast<int>(bytes.size());
    int stored = 0;
    if (!stbi_info_from_memory(data, size, &w, &h, &stored) || int64_t(w) * h > most_pixels) return false;
    const std::unique_ptr<stbi_uc, decltype(&stbi_image_free)> source(
        stbi_load_from_memory(data, size, &w, &h, &stored, channels), &stbi_image_free);
    if (!source) return false;
    pixels.assign(reinterpret_cast<const char*>(source.get()), size_t(w) * h * channels);
  } else {
    png_image image{};
    image.version = PNG_IMAGE_VERSION;
    const std::unique_ptr<png_image, decltype(&png_image_free)> release(&image, &png_image_free);
    if (!png_image_begin_read_from_memory(&image, bytes.data(), bytes.size())) return true;
    if (std::max(image.width, image.height) <= unsigned(most_side)) return true;
    if (uint64_t(image.width) * image.height > uint64_t(most_pixels)) return false;
    // A 16-bit PNG that names no gamma holds sRGB values. libpng alone takes them for linear light and brightens them.
    image.flags |= PNG_IMAGE_FLAG_16BIT_sRGB;
    image.format = PNG_FORMAT_RGBA;
    w = int(image.width), h = int(image.height), channels = 4;
    pixels.resize(PNG_IMAGE_SIZE(image));
    if (!png_image_finish_read(&image, nullptr, pixels.data(), 0, nullptr)) return false;
  }

  fit_side(pixels, w, h, channels, most_side);

  const int orientation = jpeg ? jpeg_orientation(bytes) : 1;
  const bool turned = orientation >= 5;
  const int width = turned ? h : w, height = turned ? w : h;
  if (orientation != 1) {
    std::string upright(pixels.size(), '\0');
    for (int y = 0; y < height; ++y) {
      for (int x = 0; x < width; ++x) {
        int sx = turned ? y : x, sy = turned ? x : y;
        if (orientation == 2 || orientation == 3 || orientation == 7 || orientation == 8) sx = w - 1 - sx;
        if (orientation == 3 || orientation == 4 || orientation == 6 || orientation == 7) sy = h - 1 - sy;
        std::memcpy(upright.data() + (size_t(y) * width + x) * 3, pixels.data() + (size_t(sy) * w + sx) * 3, 3);
      }
    }
    pixels = std::move(upright);
  }

  const std::string profile = whole && jpeg ? jpeg_profile(bytes) : std::string();
  png_image image{};
  image.version = PNG_IMAGE_VERSION;
  image.width = width;
  image.height = height;
  image.format = channels == 4 ? PNG_FORMAT_RGBA : PNG_FORMAT_RGB;
  image.flags = PNG_IMAGE_FLAG_FAST;  // in memory only, so size does not matter
  if (!profile.empty()) image.flags |= PNG_IMAGE_FLAG_COLORSPACE_NOT_sRGB;
  png_alloc_size_t length = PNG_IMAGE_PNG_SIZE_MAX(image);
  std::string png(length, '\0');
  if (!png_image_write_to_memory(&image, png.data(), &length, 0, pixels.data(), 0, nullptr)) return false;
  bytes = std::string(png.data(), length);  // not move: the buffer is sized for the worst case
  if (!profile.empty()) bytes.insert(33, png_chunk(profile));  // after the signature and IHDR
  return true;
}

}  // namespace vc

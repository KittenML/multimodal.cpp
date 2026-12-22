#pragma once

#include <png.h>
#include <zlib.h>

#include <cstdint>
#include <stdexcept>
#include <string>

namespace vc {

// 8-bit sRGB PNG from packed rows; channels is 3 (RGB) or 4 (RGBA). Adaptive filters leave generated images as noise plus
// runs of zeros: run-length matching takes about a fifth of zlib's default search, for files 1% (RGB) to 8% (RGBA) larger.
inline std::string encode_png(const uint8_t* pixels, unsigned width, unsigned height, int channels) {
  std::string result;
  const size_t stride = size_t(width) * channels;
  result.reserve(stride * height);
  auto* png = png_create_write_struct(PNG_LIBPNG_VER_STRING, nullptr, nullptr, nullptr);
  auto* info = png ? png_create_info_struct(png) : nullptr;
  if (!info || setjmp(png_jmpbuf(png))) {  // libpng reports errors with longjmp: nothing below owns resources
    png_destroy_write_struct(&png, &info);
    throw std::runtime_error("PNG encoding failed");
  }
  png_set_write_fn(png, &result, [](png_structp writer, png_bytep bytes, size_t count) {
    static_cast<std::string*>(png_get_io_ptr(writer))->append(reinterpret_cast<const char*>(bytes), count);
  }, [](png_structp) {});
  png_set_IHDR(png, info, width, height, 8, channels == 4 ? PNG_COLOR_TYPE_RGB_ALPHA : PNG_COLOR_TYPE_RGB,
               PNG_INTERLACE_NONE, PNG_COMPRESSION_TYPE_DEFAULT, PNG_FILTER_TYPE_DEFAULT);
  png_set_sRGB(png, info, PNG_sRGB_INTENT_PERCEPTUAL);
  png_set_filter(png, PNG_FILTER_TYPE_BASE, PNG_ALL_FILTERS);
  png_set_compression_strategy(png, Z_RLE);
  png_write_info(png, info);
  for (unsigned row = 0; row < height; ++row) png_write_row(png, pixels + row * stride);
  png_write_end(png, info);
  png_destroy_write_struct(&png, &info);
  return result;
}

}  // namespace vc

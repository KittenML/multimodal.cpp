// A 16-bit PNG with no gAMA or sRGB chunk, as many tools write one. The samples are given in 8 bits.
#pragma once

#include <png.h>

#include <string>
#include <vector>

inline std::string png16(unsigned width, unsigned height, int colour, const std::vector<int>& samples) {
  std::string out;
  png_structp png = png_create_write_struct(PNG_LIBPNG_VER_STRING, nullptr, nullptr, nullptr);
  png_infop info = png_create_info_struct(png);
  png_set_write_fn(
      png, &out,
      [](png_structp p, png_bytep data, png_size_t n) {
        static_cast<std::string*>(png_get_io_ptr(p))->append(reinterpret_cast<const char*>(data), n);
      },
      [](png_structp) {});
  png_set_IHDR(png, info, width, height, 16, colour, PNG_INTERLACE_NONE, PNG_COMPRESSION_TYPE_DEFAULT,
               PNG_FILTER_TYPE_DEFAULT);
  png_write_info(png, info);
  const size_t in_row = samples.size() / height;
  std::vector<png_byte> row(2 * in_row);
  for (unsigned y = 0; y < height; ++y) {
    for (size_t i = 0; i < in_row; ++i) row[2 * i] = row[2 * i + 1] = png_byte(samples[y * in_row + i]);
    png_write_row(png, row.data());
  }
  png_write_end(png, nullptr);
  png_destroy_write_struct(&png, &info);
  return out;
}

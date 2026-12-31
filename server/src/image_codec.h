// PNG and JPEG files to pixels, keeping what OpenCV's IMREAD_UNCHANGED keeps: grey or colour, alpha, and 16 bits.
#pragma once

#include <png.h>

#include <cstring>
#include <memory>
#include <string>
#include <vector>

#include "photo_input.h"  // stb_image, jpeg_orientation
#include "real_esrgan.h"

namespace vc {

namespace codec_detail {

struct PngSource {
  const std::string* data;
  size_t at = 0;
};

inline void png_from_memory(png_structp png, png_bytep out, png_size_t size) {
  auto* source = static_cast<PngSource*>(png_get_io_ptr(png));
  if (size > source->data->size() - source->at) png_error(png, "truncated");
  std::memcpy(out, source->data->data() + source->at, size);
  source->at += size;
}

inline void png_quiet(png_structp, png_const_charp) {}
inline void png_fail(png_structp png, png_const_charp) { png_longjmp(png, 1); }

inline bool decode_png(const std::string& bytes, media::SrImage& out, std::string* why) {
  png_structp png = png_create_read_struct(PNG_LIBPNG_VER_STRING, nullptr, png_fail, png_quiet);
  png_infop info = png ? png_create_info_struct(png) : nullptr;
  std::vector<png_bytep> rows;
  PngSource source{&bytes};
  if (!info || setjmp(png_jmpbuf(png))) {
    png_destroy_read_struct(&png, &info, nullptr);
    *why = "the PNG cannot be decoded";
    return false;
  }
  png_set_read_fn(png, &source, png_from_memory);
  png_read_info(png, info);
  const png_uint_32 width = png_get_image_width(png, info), height = png_get_image_height(png, info);
  if (uint64_t(width) * height > 64'000'000) png_error(png, "too large");
  const int depth = png_get_bit_depth(png, info), colour = png_get_color_type(png, info);
  const bool transparency = png_get_valid(png, info, PNG_INFO_tRNS);
  if (colour == PNG_COLOR_TYPE_PALETTE) png_set_palette_to_rgb(png);
  if (colour == PNG_COLOR_TYPE_GRAY && depth < 8) png_set_expand_gray_1_2_4_to_8(png);
  if (transparency) png_set_tRNS_to_alpha(png);
  // grey with alpha becomes RGBA, as in OpenCV
  if (colour == PNG_COLOR_TYPE_GRAY_ALPHA || (colour == PNG_COLOR_TYPE_GRAY && transparency)) png_set_gray_to_rgb(png);
  const uint16_t probe = 1;
  if (depth == 16 && *reinterpret_cast<const uint8_t*>(&probe)) png_set_swap(png);
  png_set_interlace_handling(png);
  png_read_update_info(png, info);
  out.width = int(width);
  out.height = int(height);
  out.channels = png_get_channels(png, info);
  out.deep = png_get_bit_depth(png, info) == 16;
  const size_t stride = png_get_rowbytes(png, info);
  out.bytes.resize(stride * height);
  rows.resize(height);
  for (png_uint_32 y = 0; y < height; ++y) rows[y] = out.bytes.data() + size_t(y) * stride;
  png_read_image(png, rows.data());
  png_destroy_read_struct(&png, &info, nullptr);
  return true;
}

}  // namespace codec_detail

// A PNG, or a JPEG turned upright. False with `why` for anything else and for more than 64 megapixels.
inline bool decode_image(const std::string& bytes, media::SrImage& out, std::string* why) {
  if (bytes.size() >= 8 && !png_sig_cmp(reinterpret_cast<png_const_bytep>(bytes.data()), 0, 8))
    return codec_detail::decode_png(bytes, out, why);
  if (bytes.compare(0, 3, "\xff\xd8\xff") != 0) {
    *why = "expected a PNG or JPEG file";
    return false;
  }
  if (jpeg_scans(bytes) > 100) {
    *why = "the JPEG has too many scans";
    return false;
  }
  const auto* data = reinterpret_cast<const stbi_uc*>(bytes.data());
  const int size = static_cast<int>(bytes.size());
  int w = 0, h = 0, stored = 0;
  if (!stbi_info_from_memory(data, size, &w, &h, &stored) || int64_t(w) * h > 64'000'000) {
    *why = "the JPEG cannot be decoded, or has more than 64 megapixels";
    return false;
  }
  const int channels = stored == 1 ? 1 : 3;
  const std::unique_ptr<stbi_uc, decltype(&stbi_image_free)> source(stbi_load_from_memory(data, size, &w, &h, &stored, channels),
                                                                  &stbi_image_free);
  if (!source) {
    *why = "the JPEG cannot be decoded";
    return false;
  }
  const int orientation = jpeg_orientation(bytes);
  const bool turned = orientation >= 5;
  out.width = turned ? h : w;
  out.height = turned ? w : h;
  out.channels = channels;
  out.deep = false;
  out.bytes.resize(size_t(w) * h * channels);
  for (int y = 0; y < out.height; ++y) {
    for (int x = 0; x < out.width; ++x) {
      int sx = turned ? y : x, sy = turned ? x : y;
      if (orientation == 2 || orientation == 3 || orientation == 7 || orientation == 8) sx = w - 1 - sx;
      if (orientation == 3 || orientation == 4 || orientation == 6 || orientation == 7) sy = h - 1 - sy;
      std::memcpy(out.bytes.data() + (size_t(y) * out.width + x) * channels, source.get() + (size_t(sy) * w + sx) * channels,
                  size_t(channels));
    }
  }
  return true;
}

}  // namespace vc

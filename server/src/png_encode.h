#pragma once

#include <png.h>
#include <zlib.h>

#include <algorithm>
#include <cstdint>
#include <cstdlib>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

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

// The same pixels as encode_png, several times faster for large images: the rows are cut into strips that are Paeth
// filtered and deflated on their own threads. Every strip but the last ends with a sync flush, so the pieces join into one
// zlib stream. Files come within a few percent of encode_png's.
inline std::string encode_png_strips(const uint8_t* pixels, unsigned width, unsigned height, int channels,
                                     unsigned threads = 8) {
  const size_t stride = size_t(width) * channels, pixel = size_t(channels);
  threads = std::clamp(std::min(threads, std::thread::hardware_concurrency()), 1u, std::max(height, 1u));
  struct Strip {
    std::vector<uint8_t> packed;
    uLong adler = 0;
    size_t raw = 0;
    bool done = false;
  };
  std::vector<Strip> strips(threads);
  const auto compress = [&](unsigned index) {
    const unsigned first = unsigned(uint64_t(height) * index / threads), last = unsigned(uint64_t(height) * (index + 1) / threads);
    Strip& strip = strips[index];
    std::vector<uint8_t> raw((stride + 1) * (last - first));
    for (unsigned y = first; y < last; ++y) {
      uint8_t* out = raw.data() + (stride + 1) * (y - first);
      *out++ = 4;  // Paeth: each byte minus whichever of left, above and above-left is closest to left + above - above-left
      const uint8_t* row = pixels + stride * y;
      const uint8_t* above = y ? row - stride : nullptr;
      for (size_t i = 0; i < stride; ++i) {
        const int a = i >= pixel ? row[i - pixel] : 0, b = above ? above[i] : 0, c = above && i >= pixel ? above[i - pixel] : 0;
        const int pa = std::abs(b - c), pb = std::abs(a - c), pc = std::abs(a + b - 2 * c);
        out[i] = uint8_t(row[i] - (pa <= pb && pa <= pc ? a : pb <= pc ? b : c));
      }
    }
    z_stream z{};
    if (deflateInit2(&z, Z_DEFAULT_COMPRESSION, Z_DEFLATED, -15, 8, Z_RLE) != Z_OK) return;  // raw deflate, no header
    strip.packed.resize(deflateBound(&z, uLong(raw.size())) + 16);
    z.next_in = raw.data();
    z.avail_in = uInt(raw.size());
    z.next_out = strip.packed.data();
    z.avail_out = uInt(strip.packed.size());
    const bool end = index + 1 == threads;
    const int status = deflate(&z, end ? Z_FINISH : Z_SYNC_FLUSH);
    strip.done = end ? status == Z_STREAM_END : status == Z_OK && z.avail_in == 0 && z.avail_out != 0;
    strip.packed.resize(z.total_out);
    deflateEnd(&z);
    strip.raw = raw.size();
    strip.adler = adler32(1, raw.data(), uInt(raw.size()));
  };
  {
    std::vector<std::jthread> workers;
    for (unsigned index = 1; index < threads; ++index) workers.emplace_back(compress, index);
    compress(0);
  }
  std::string data = "\x78\x01";  // the zlib header
  uLong adler = 1;
  for (const auto& strip : strips) {
    if (!strip.done) throw std::runtime_error("PNG encoding failed");
    data.append(reinterpret_cast<const char*>(strip.packed.data()), strip.packed.size());
    adler = adler32_combine(adler, strip.adler, z_off_t(strip.raw));
  }
  const auto big_endian = [](std::string& out, uint32_t value) {
    for (int shift = 24; shift >= 0; shift -= 8) out.push_back(char(value >> shift));
  };
  big_endian(data, uint32_t(adler));
  std::string result = "\x89PNG\r\n\x1a\n";
  result.reserve(data.size() + 128);
  const auto chunk = [&](const char* type, const std::string& body) {
    big_endian(result, uint32_t(body.size()));
    const size_t start = result.size();
    result.append(type, 4).append(body);
    big_endian(result, uint32_t(crc32(0, reinterpret_cast<const Bytef*>(result.data() + start), uInt(result.size() - start))));
  };
  std::string header;
  big_endian(header, width);
  big_endian(header, height);
  header.append({char(8), char(channels == 4 ? 6 : 2), char(0), char(0), char(0)});  // depth, RGB or RGBA
  chunk("IHDR", header);
  chunk("sRGB", std::string(1, char(0)));  // perceptual
  chunk("IDAT", data);
  chunk("IEND", {});
  return result;
}

}  // namespace vc

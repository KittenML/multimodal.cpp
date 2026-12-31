#pragma once

#include <png.h>
#include <zlib.h>

#include <algorithm>
#include <climits>
#include <cstdint>
#include <cstdlib>
#include <future>
#include <stdexcept>
#include <string>
#include <thread>
#include <utility>
#include <vector>

#include "util.h"

namespace vc {

// Rows of a PNG picture, each with the filter of the smallest sum of differences, as deflate blocks that end on a whole byte.
struct PngStrip {
  std::string blocks;
  uLong check = adler32(0, nullptr, 0);
  size_t bytes = 0;  // before deflate
};

inline PngStrip png_strip(const uint8_t* pixels, size_t stride, size_t pixel, unsigned first, unsigned last, unsigned height) {
  const std::vector<uint8_t> zeros(stride);
  std::vector<uint8_t> filtered((stride + 1) * (last - first)), candidate(stride);
  for (unsigned row = first; row < last; ++row) {
    const uint8_t *here = pixels + row * stride, *above = row ? here - stride : zeros.data();
    auto* best = &filtered[(stride + 1) * (row - first)];
    long smallest = LONG_MAX;
    const auto attempt = [&](uint8_t filter, const auto& predict) {
      long sum = 0;
      for (size_t i = 0; i < pixel; ++i) candidate[i] = uint8_t(here[i] - predict(0, above[i], 0));
      for (size_t i = pixel; i < stride; ++i) candidate[i] = uint8_t(here[i] - predict(here[i - pixel], above[i], above[i - pixel]));
      for (const uint8_t value : candidate) sum += std::abs(int8_t(value));
      if (sum >= smallest) return;
      smallest = sum;
      best[0] = filter;
      std::copy(candidate.begin(), candidate.end(), best + 1);
    };
    attempt(PNG_FILTER_VALUE_NONE, [](int, int, int) { return 0; });
    attempt(PNG_FILTER_VALUE_SUB, [](int left, int, int) { return left; });
    attempt(PNG_FILTER_VALUE_UP, [](int, int up, int) { return up; });
    attempt(PNG_FILTER_VALUE_AVG, [](int left, int up, int) { return (left + up) / 2; });
    attempt(PNG_FILTER_VALUE_PAETH, [](int left, int up, int corner) {
      const int a = std::abs(up - corner), b = std::abs(left - corner), c = std::abs(left + up - 2 * corner);
      return a <= b && a <= c ? left : b <= c ? up : corner;
    });
  }
  PngStrip strip;
  strip.bytes = filtered.size();
  strip.check = adler32(strip.check, filtered.data(), uInt(filtered.size()));
  z_stream stream{};
  if (deflateInit2(&stream, Z_DEFAULT_COMPRESSION, Z_DEFLATED, -MAX_WBITS, MAX_MEM_LEVEL, Z_RLE) != Z_OK)
    throw std::runtime_error("PNG encoding failed");
  strip.blocks.resize(deflateBound(&stream, uLong(filtered.size())) + 16);
  stream.next_in = filtered.data();
  stream.avail_in = uInt(filtered.size());
  stream.next_out = reinterpret_cast<Bytef*>(strip.blocks.data());
  stream.avail_out = uInt(strip.blocks.size());
  const bool finished = last == height;
  const int status = deflate(&stream, finished ? Z_FINISH : Z_FULL_FLUSH);
  strip.blocks.resize(stream.total_out);
  deflateEnd(&stream);
  if (status != (finished ? Z_STREAM_END : Z_OK) || stream.avail_in) throw std::runtime_error("PNG encoding failed");
  return strip;
}

inline std::string png_number(uLong value) {
  return {char(value >> 24), char(value >> 16), char(value >> 8), char(value)};
}

// A whole chunk from its type and content.
inline std::string png_chunk(const std::string& data) {
  return png_number(uLong(data.size() - 4)) + data + png_number(crc32(0, reinterpret_cast<const Bytef*>(data.data()), uInt(data.size())));
}

// Puts a UTF-8 text chunk after the header of a PNG given in base64; the picture's own bytes stay as they are. The
// signature and IHDR are 33 bytes, and a chunk padded to a multiple of 3 joins them between two groups of base64.
inline void add_png_text(std::string& png, std::string_view keyword, std::string_view text) {
  if (png.size() < 44 || !png.starts_with("iVBORw0KGgoAAAANSUhEUg")) return;  // the signature and the start of IHDR
  std::string data = "iTXt";
  (data += keyword).append(5, '\0');  // end of the keyword; not compressed; no language or translated keyword
  data += text;
  while ((data.size() + 8) % 3) data += ' ';  // 8: length and checksum. JSON takes the spaces.
  png.insert(44, base64(png_chunk(data)));
}

// sRGB PNG from packed rows; channels is 1 (grey), 3 (RGB) or 4 (RGBA), and depth 8, or 16 with values in the machine's
// byte order. Adaptive filters leave generated images as noise plus
// runs of zeros: run-length matching takes about a fifth of zlib's default search, for files 1% (RGB) to 8% (RGBA) larger.
// libpng writes on one thread only; here strips of rows are packed at the same time.
inline std::string encode_png(const uint8_t* pixels, unsigned width, unsigned height, int channels, int depth = 8) {
  std::vector<uint8_t> swapped;  // PNG stores 16-bit values high byte first
  const uint16_t probe = 1;
  if (depth == 16 && *reinterpret_cast<const uint8_t*>(&probe)) {
    swapped.assign(pixels, pixels + size_t(width) * height * channels * 2);
    for (size_t i = 0; i + 1 < swapped.size(); i += 2) std::swap(swapped[i], swapped[i + 1]);
    pixels = swapped.data();
  }
  const size_t pixel = size_t(channels) * depth / 8;
  const unsigned count = std::clamp(std::min(height / 64, std::thread::hardware_concurrency()), 1u, 16u);
  std::vector<std::future<PngStrip>> strips;
  for (unsigned i = 0; i < count; ++i)
    strips.push_back(std::async(i + 1 < count ? std::launch::async : std::launch::deferred, png_strip, pixels, size_t(width) * pixel,
                                pixel, unsigned(uint64_t(height) * i / count), unsigned(uint64_t(height) * (i + 1) / count), height));
  std::string result("\x89PNG\r\n\x1a\n", 8);
  const auto chunk = [&](const std::string& data) { result += png_chunk(data); };
  const int colour = channels == 4 ? PNG_COLOR_TYPE_RGB_ALPHA : channels == 3 ? PNG_COLOR_TYPE_RGB : PNG_COLOR_TYPE_GRAY;
  chunk("IHDR" + png_number(width) + png_number(height) + std::string{char(depth), char(colour), 0, 0, 0});
  chunk(std::string("sRGB") + char(PNG_sRGB_INTENT_PERCEPTUAL));
  chunk("IDAT\x78\x01");
  uLong check = adler32(0, nullptr, 0);
  for (auto& strip : strips) {
    const auto packed = strip.get();
    check = adler32_combine(check, packed.check, static_cast<z_off_t>(packed.bytes));
    chunk("IDAT" + packed.blocks);
  }
  chunk("IDAT" + png_number(check));
  chunk("IEND");
  return result;
}

}  // namespace vc

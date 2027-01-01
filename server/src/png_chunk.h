// PNG chunks, and the colour profile a picture carries, for answers that give the caller's own picture back.
#pragma once

#include <zlib.h>

#include <map>
#include <string>

namespace vc {

inline std::string png_number(uLong value) {
  return {char(value >> 24), char(value >> 16), char(value >> 8), char(value)};
}

// A whole chunk from its type and content.
inline std::string png_chunk(const std::string& data) {
  return png_number(uLong(data.size() - 4)) + data + png_number(crc32(0, reinterpret_cast<const Bytef*>(data.data()), uInt(data.size())));
}

// The iCCP chunk (type and content) of an RGB or palette PNG, empty when it has none. A grey picture's profile cannot
// describe the RGB pixels it is answered with.
inline std::string png_profile(const std::string& png) {
  if (png.size() < 33 || png.compare(1, 3, "PNG") || png[25] == 0 || png[25] == 4) return {};
  const auto* p = reinterpret_cast<const unsigned char*>(png.data());
  for (size_t at = 8; at + 12 <= png.size();) {
    const size_t length = size_t(p[at]) << 24 | size_t(p[at + 1]) << 16 | size_t(p[at + 2]) << 8 | p[at + 3];
    if (length > png.size() - at - 12 || !png.compare(at + 4, 4, "IDAT")) break;
    if (!png.compare(at + 4, 4, "iCCP")) return png.substr(at + 4, length + 4);
    at += 12 + length;
  }
  return {};
}

// The RGB colour profile of a JPEG, which may lie in several APP2 segments, as an iCCP chunk. Empty when it has none.
inline std::string jpeg_profile(const std::string& jpeg) {
  const auto* p = reinterpret_cast<const unsigned char*>(jpeg.data());
  std::map<unsigned, std::string> parts;
  for (size_t at = 2; at + 4 <= jpeg.size() && p[at] == 0xff;) {
    const unsigned marker = p[at + 1];
    const size_t length = size_t(p[at + 2]) << 8 | p[at + 3];
    if (marker == 0xda || length < 2 || at + 2 + length > jpeg.size()) break;
    if (marker == 0xe2 && length >= 16 && !jpeg.compare(at + 4, 12, std::string("ICC_PROFILE\0", 12)))
      parts[p[at + 16]] = jpeg.substr(at + 18, length - 16);
    at += 2 + length;
  }
  std::string profile;
  for (const auto& [index, part] : parts) profile += part;
  // Bytes 16 to 19 of a profile name its colour space; a CMYK one does not describe the decoded RGB.
  if (profile.size() < 128 || profile.compare(16, 4, "RGB ")) return {};
  uLongf size = compressBound(uLong(profile.size()));
  std::string packed(size, '\0');
  if (compress(reinterpret_cast<Bytef*>(packed.data()), &size, reinterpret_cast<const Bytef*>(profile.data()), uLong(profile.size())) != Z_OK)
    return {};
  return std::string("iCCPicc\0\0", 9) + packed.substr(0, size);  // the type, a name, its end, and deflate
}

}  // namespace vc

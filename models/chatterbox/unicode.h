// UTF-8 for the text front end.
#pragma once

#include <cstdint>
#include <stdexcept>
#include <string>

namespace mm_chatterbox {

inline std::u32string decode_utf8(const std::string& in) {
  std::u32string out;
  for (size_t i = 0; i < in.size();) {
    const auto lead = static_cast<uint8_t>(in[i]);
    const int extra = lead < 0x80 ? 0 : (lead >> 5) == 6 ? 1 : (lead >> 4) == 14 ? 2 : (lead >> 3) == 30 ? 3 : -1;
    if (extra < 0 || i + extra >= in.size()) throw std::invalid_argument("the input is not valid UTF-8");
    char32_t c = extra == 0 ? lead : lead & (0x3F >> extra);
    for (int k = 1; k <= extra; ++k) {
      const auto next = static_cast<uint8_t>(in[i + k]);
      if ((next & 0xC0) != 0x80) throw std::invalid_argument("the input is not valid UTF-8");
      c = (c << 6) | (next & 0x3F);
    }
    out.push_back(c);
    i += extra + 1;
  }
  return out;
}

inline std::string encode_utf8(const std::u32string& in) {
  std::string out;
  for (const char32_t c : in) {
    if (c < 0x80) {
      out += static_cast<char>(c);
    } else if (c < 0x800) {
      out += static_cast<char>(0xC0 | (c >> 6));
      out += static_cast<char>(0x80 | (c & 63));
    } else if (c < 0x10000) {
      out += static_cast<char>(0xE0 | (c >> 12));
      out += static_cast<char>(0x80 | ((c >> 6) & 63));
      out += static_cast<char>(0x80 | (c & 63));
    } else {
      out += static_cast<char>(0xF0 | (c >> 18));
      out += static_cast<char>(0x80 | ((c >> 12) & 63));
      out += static_cast<char>(0x80 | ((c >> 6) & 63));
      out += static_cast<char>(0x80 | (c & 63));
    }
  }
  return out;
}

}  // namespace mm_chatterbox

// Text rules of the whisper.cpp plugin that need no model.
#pragma once

#include <cstddef>
#include <string>
#include <string_view>

namespace vc::whisper {

// Whisper reads audio in windows of 30 s. Audio that fills a window has to be decoded as openai-whisper transcribes it:
// with timestamp tokens, which say where the last finished sentence of a window ended and so where the next window starts
// (without them whisper.cpp moves on by whole windows and unfinished text is lost), and with the temperature fallback
// (without it a window can repeat one phrase over and over). A clip cut to exactly 30 s loses its end in the same way, and
// one of 29.5 s does not.
inline bool fills_a_window(size_t samples, size_t sample_rate) { return 2 * samples > 59 * sample_rate; }

// A segment ends at a token, and a token can end inside a character (Hindi, Chinese, emoji). Returns the complete
// UTF-8 characters of `unfinished` followed by `piece`. The bytes of a last, unfinished character move to `unfinished`
// for the next piece; bytes that cannot be part of any character are dropped.
inline std::string complete_characters(std::string& unfinished, std::string_view piece) {
  const std::string bytes = unfinished + std::string(piece);
  unfinished.clear();
  std::string text;
  for (size_t i = 0; i < bytes.size();) {
    const auto lead = static_cast<unsigned char>(bytes[i]);
    const size_t length = lead < 0x80 ? 1 : lead >= 0xc2 && lead < 0xe0 ? 2 : lead >= 0xe0 && lead < 0xf0 ? 3
                          : lead >= 0xf0 && lead < 0xf5 ? 4 : 0;
    size_t have = length ? 1 : 0;
    for (; have && have < length && i + have < bytes.size(); ++have) {
      const auto next = static_cast<unsigned char>(bytes[i + have]);
      // The second byte also rules out overlong forms, surrogates and values above U+10FFFF.
      const unsigned low = have > 1 ? 0x80 : lead == 0xe0 ? 0xa0 : lead == 0xf0 ? 0x90 : 0x80;
      const unsigned high = have > 1 ? 0xbf : lead == 0xed ? 0x9f : lead == 0xf4 ? 0x8f : 0xbf;
      if (next < low || next > high) break;
    }
    if (length && have == length) {
      text.append(bytes, i, length);
      i += length;
    } else if (length && i + have == bytes.size()) {
      unfinished = bytes.substr(i);
      break;
    } else {
      ++i;
    }
  }
  return text;
}
}  // namespace vc::whisper

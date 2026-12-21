// Groups Whisper tokens and their DTW points into words. Times are in 10 ms units.
#pragma once

#include <algorithm>
#include <cstdint>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

namespace vc::whisper {

struct TimedToken {
  std::string_view piece;
  int64_t t_dtw;  // where DTW leaves the token, i.e. its end; -1 = none
};

struct TimedWord {
  std::string text;
  int64_t start, end;
};

// whisper.cpp's t_dtw is the END of its token (openai-whisper timing.py: the jump to the next alignment row), so a
// word starts at the point of the token before it and ends at the point of its own last token. `previous` carries
// that point across segments (start it at 0).
inline std::vector<TimedWord> words_from_tokens(const std::vector<TimedToken>& tokens, int64_t segment_start,
                                                int64_t audio_end, bool split_subwords, int64_t* previous) {
  constexpr std::string_view whitespace = " \t\r\n";
  std::vector<TimedWord> words;
  bool after_space = true, has_alignment = false;
  for (const auto& token : tokens) {
    const int64_t start = std::clamp(std::max(*previous, segment_start), int64_t{0}, audio_end);
    int64_t end = start;
    if (token.t_dtw >= 0) {
      if (token.t_dtw < *previous) throw std::runtime_error("Whisper returned out-of-order DTW alignment points");
      *previous = token.t_dtw;
      end = std::clamp(token.t_dtw, start, audio_end);
      has_alignment = true;
    }
    for (size_t offset = 0; offset < token.piece.size(); ++offset) {
      const char byte = token.piece[offset];
      if (whitespace.find(byte) != std::string_view::npos) {
        after_space = true;
        continue;
      }
      const bool codepoint_start = (static_cast<unsigned char>(byte) & 0xc0) != 0x80;
      if (after_space || (split_subwords && offset == 0 && codepoint_start)) words.push_back({{}, start, end});
      words.back().text += byte;
      words.back().end = end;
      after_space = false;
    }
  }
  if (!words.empty() && !has_alignment) throw std::runtime_error("Whisper returned no DTW alignment points");
  return words;
}

}  // namespace vc::whisper

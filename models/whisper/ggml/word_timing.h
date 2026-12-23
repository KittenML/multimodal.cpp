// Groups Whisper tokens and their DTW points into words. Times are in 10 ms units.
#pragma once

#include <algorithm>
#include <cstdint>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

#include "segment_text.h"

namespace vc::whisper {

struct TimedToken {
  std::string_view piece;
  int64_t t_dtw;  // where DTW leaves the token, i.e. its end; -1 = none
};

struct TimedWord {
  std::string text;
  int64_t start, end;
};

inline bool ends_sentence(std::string_view text) {
  for (const std::string_view mark : {".", "!", "?", "\xe3\x80\x82", "\xef\xbc\x81", "\xef\xbc\x9f"})  // 。！？
    if (text.ends_with(mark)) return true;
  return false;
}

// DTW leaves no gaps, so a word after silence starts where the last one ended and absorbs the pause. Such a word is cut
// to twice the median word length (median capped at 0.7 s): the first word of a segment after a long pause, and any
// word that follows a sentence end. A simpler form of openai-whisper's rule (timing.py add_word_timestamps): the median
// is per segment, the second word after a pause is not adjusted, and a long sentence-ending mark is not cut.
inline void trim_after_pauses(std::vector<TimedWord>& words, int64_t previous_end) {
  std::vector<int64_t> lengths;
  for (const auto& word : words)
    if (word.end > word.start) lengths.push_back(word.end - word.start);
  if (lengths.empty()) return;
  const auto middle = lengths.begin() + lengths.size() / 2;
  std::nth_element(lengths.begin(), middle, lengths.end());
  const int64_t longest = 2 * std::min<int64_t>(*middle, 70);
  for (size_t i = 0; i < words.size(); ++i) {
    auto& word = words[i];
    const bool after_pause = i == 0 ? word.end - previous_end > 2 * longest : ends_sentence(words[i - 1].text);
    if (after_pause && word.end - word.start > longest) word.start = word.end - longest;
  }
}

// whisper.cpp's t_dtw is the END of its token (openai-whisper timing.py: the jump to the next alignment row), so a
// word starts at the point of the token before it and ends at the point of its own last token. `previous` carries
// that point across segments (start it at 0).
inline std::vector<TimedWord> words_from_tokens(const std::vector<TimedToken>& tokens, int64_t segment_start,
                                                int64_t audio_end, bool split_subwords, int64_t* previous) {
  constexpr std::string_view whitespace = " \t\r\n";
  std::vector<TimedWord> words;
  bool after_space = true, has_alignment = false;
  const int64_t previous_end = *previous;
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
  trim_after_pauses(words, previous_end);
  return words;
}

// Keeps the words of a segment valid UTF-8, as complete_characters does for its text. A word of nothing but unfinished
// bytes is dropped: its character comes with the next segment's first word.
inline void complete_words(std::vector<TimedWord>& words, std::string& unfinished) {
  for (auto& word : words) word.text = complete_characters(unfinished, word.text);
  std::erase_if(words, [](const TimedWord& word) { return word.text.empty(); });
}

}  // namespace vc::whisper

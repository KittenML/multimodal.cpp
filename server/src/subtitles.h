#pragma once
// Makes subtitles out of the segments of a transcription.

#include <span>
#include <string>
#include <vector>

#include "host.h"
#include "vc/split_audio.h"

namespace vc {

struct SubtitleLine {
  double start = 0, end = 0;  // seconds
  std::string text;           // one or two rows
};

// `segments` have "start", "end" and "text". One that does not fit on a screen becomes several lines. Few models time
// their words, so the lines are timed by the `pauses` of the recording (samples at 16 kHz): each line takes about as long
// as its share of the text, and starts at the end of a pause where that is possible.
std::vector<SubtitleLine> subtitle_lines(const json& segments, std::span<const AudioPiece> pauses);

}  // namespace vc

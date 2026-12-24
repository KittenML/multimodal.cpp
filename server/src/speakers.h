#pragma once
// Says who said what: joins the speaker turns of a diarization model to the text of a speech model.

#include <nlohmann/json.hpp>

#include <string>
#include <vector>

namespace vc {

struct SpeakerTurn {
  double start = 0, end = 0;  // seconds
  std::string speaker;
};

// Gives every segment, and every word, a "speaker". `segments` have "start", "end" and "text"; `words` have "word",
// "start" and "end", and may be empty, as for a model that times only segments. A segment in which the speaker changes
// is split before the new speaker's first word, so the text of the pieces is the text of the segment. Where turns
// overlap, or a word lies between turns, the turn that covers most of it, or the nearest one, wins. With no turns
// nothing changes. `segment_words` is the number of words each segment has, in order; without it their times decide.
void label_speakers(nlohmann::json& segments, nlohmann::json& words, const std::vector<SpeakerTurn>& turns,
                    const nlohmann::json& segment_words = nullptr);

// The segments as "speaker: text" lines, one for each stretch of one speaker.
std::string speaker_lines(const nlohmann::json& segments);

}  // namespace vc

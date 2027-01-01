#pragma once
// Says who said what: joins the speaker turns of a diarization model to the text of a speech model.

#include <nlohmann/json.hpp>

#include <deque>
#include <map>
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
                    const nlohmann::json& segment_words = nullptr, bool include_words = false);

// The segments as "speaker: text" lines, one for each stretch of one speaker.
std::string speaker_lines(const nlohmann::json& segments);

// The same for a talk that still goes on. A speech model and a diarization model hear it in two live sessions, and a
// finished segment waits here until the turns up to its end are known.
class LiveSpeakers {
 public:
  explicit LiveSpeakers(bool include_words = false) : include_words_(include_words) {}

  // An event of the diarization model's session. With its last one, `transcript.text.done`, every turn is known.
  void turn(const nlohmann::json& event);
  // That session broke off. What was said after the last turn that it knew gets no speaker.
  void lost() { lost_ = true; }
  // A `transcript.text.segment` event of the speech model, with its "words", or its `transcript.text.done`.
  void add(nlohmann::json event);
  // Those events that need not wait any longer, in order. The last one has all the segments in place of its own.
  std::vector<nlohmann::json> take();

 private:
  std::vector<SpeakerTurn> ended_;
  std::map<std::string, SpeakerTurn> open_;  // of those who are still talking, by speaker
  std::deque<nlohmann::json> waiting_;
  nlohmann::json taken_ = nlohmann::json::array();
  std::vector<std::string> word_speakers_;  // same order as the ASR session's terminal words
  double heard_ = 0;  // every turn up to here is known, in seconds
  bool lost_ = false;
  bool include_words_;
  int next_ = 0;
};

}  // namespace vc

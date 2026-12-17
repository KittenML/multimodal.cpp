#pragma once

#include <cstdint>
#include <deque>
#include <memory>
#include <span>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace mm_cohere_asr {

// Raw outputs of the checkpoint's two timing heads for one chunk of audio.
struct TimingScores {
  bool refine = true;            // also run the boundary head for 10 ms timing
  int spectrogram_frames = 0;    // 10 ms log-mel frames of the chunk
  int frames = 0;                // CTC frames, 8 spectrogram frames each
  int classes = 0;               // CTC classes, the blank last
  std::vector<float> ctc;        // frames x classes logits
  std::vector<float> log_total;  // per CTC frame: log of its softmax denominator
  std::vector<float> boundary;   // spectrogram_frames x 2 logits: a word begins here, a word ends here
};

// One timed word; start and end count 10 ms frames from the beginning of the timed audio.
struct TimedWord {
  std::string text;
  int start = 0;
  int end = 0;
};

// The outcome of timing one text.
struct Alignment {
  std::string warning;               // set when some words are untimed or kept their coarse CTC times
  std::vector<TimedWord> timed;
  std::vector<std::string> untimed;  // words with CTC labels that found no place in the audio
};

// How the boundary head may move word edges (the pack's processor settings).
struct EdgeSettings {
  int reach = 48;           // the farthest an edge moves from its CTC estimate, in 10 ms frames
  double move_cost = 0.05;  // score given up per frame moved
  int shortest = 6;         // the fewest frames a word lasts
};

// Finds where each label of a known CTC label sequence lies in one recording that arrives as consecutive chunks.
// Each chunk is reduced on arrival to the log probabilities of the sequence's own classes. With several chunks, a
// Viterbi pass over the unsettled chunks plus up to two more fixes the labels before a chunk border once the path is
// silent (blank) on both sides of that border; the chunks before it are then released, so memory follows the
// unsettled stretch of the recording rather than its length.
class LabelAligner {
 public:
  // `labels` excludes the blank, which is the last class.
  LabelAligner(std::vector<int> labels, int blank, int chunks);

  void add(const TimingScores& chunk);

  // Call after the last chunk. [start, end) in 10 ms frames of the recording for the labels that were placed: a
  // prefix of the sequence, or none with `problem` set when one chunk is too short for its labels.
  std::vector<std::pair<int, int>> finish(std::string* problem);

  // Labels placed so far.
  size_t placed() const { return placed_.size(); }

 private:
  struct Piece {
    int offset = 0;  // first 10 ms frame of the chunk in the recording
    int length = 0;  // 10 ms frames
    int frames = 0;  // CTC frames
    std::vector<float> log_probs;  // frames x columns
  };

  void settle_ready_borders();
  std::vector<std::pair<int, int>> single_chunk(std::string* problem) const;

  std::vector<int> columns_;  // the CTC class behind each column of a piece; the blank is the last
  std::vector<int> targets_;  // the labels as column indices
  int expected_ = 0;          // chunks in the recording
  int received_ = 0;
  int recording_frames_ = 0;  // 10 ms frames received so far
  int next_border_ = 1;       // the chunk border tried next, counted in chunks from the start
  int first_open_ = 0;        // the first chunk whose labels are not settled yet
  std::deque<Piece> open_;    // received chunks from first_open_ on
  std::vector<std::pair<int, int>> placed_;
};

class WordTimer;

// Times the words of a text over one recording, fed chunk by chunk (see LabelAligner), then refines each word's
// start and end with the boundary head.
class TextAligner {
 public:
  TextAligner(const WordTimer& timer, std::string_view text, std::string_view language, int chunks);
  void add(const TimingScores& chunk);
  Alignment finish();

 private:
  struct Word {
    std::string text;
    size_t first_label = 0;  // [first_label, end_label) in the text's label sequence
    size_t end_label = 0;
  };
  std::vector<Word> words_;
  std::unique_ptr<LabelAligner> labels_;
  std::vector<double> starts_, ends_;  // log-sigmoid boundary scores per 10 ms frame of the recording
  int recording_frames_ = 0;
  EdgeSettings edges_;
};

// Word times for a text and the head outputs of its audio, matching the publisher's processor: a Viterbi path of the
// text's CTC labels gives coarse 80 ms times, and the boundary head then refines every start and end to 10 ms.
class WordTimer {
 public:
  WordTimer(std::string_view tokenizer_json, std::string_view alignment_tokenizer_json,
            std::string_view processor_json);
  ~WordTimer();
  WordTimer(const WordTimer&) = delete;
  WordTimer& operator=(const WordTimer&) = delete;

  // Times the transcript of one chunk.
  Alignment time(std::string_view text, std::string_view language, const TimingScores& chunk) const;

  // How `text` is split into words, and the CTC label IDs of each.
  std::vector<std::pair<std::string, std::vector<int>>> words(std::string_view text, std::string_view language) const;

  int blank() const;
  const EdgeSettings& edges() const { return edges_; }

 private:
  class Text;
  std::unique_ptr<Text> text_;
  EdgeSettings edges_;
};

// The label of every frame on the most likely CTC path through `targets`. `rows[t]` holds frame t's log probability
// for each class, the blank last; a null row is a free frame on which every class scores zero. Ties are broken as
// torchaudio's forced_align breaks them. Empty when the targets need more frames than there are.
std::vector<int> best_ctc_path(std::span<const float* const> rows, int classes, std::span<const int> targets);

// [start, end) of every run of a repeated non-blank label in a CTC path.
std::vector<std::pair<int, int>> label_runs(std::span<const int> path, int blank);

// Places the start and end of every word within `reach` frames of its anchors, maximising the boundary scores minus
// `move_cost` per frame moved. A word lasts at least `shortest` frames, and words keep their order without overlap
// (a word may begin on the frame where the one before it ends). Empty when no placement meets these rules.
std::vector<std::pair<int, int>> place_boundaries(std::span<const double> start_scores,
                                                  std::span<const double> end_scores,
                                                  std::span<const std::pair<int, int>> anchors,
                                                  const EdgeSettings& settings);

// Full Unicode case folding of UTF-8 text (what Python's str.casefold returns).
std::string fold_case(std::string_view text);

}  // namespace mm_cohere_asr

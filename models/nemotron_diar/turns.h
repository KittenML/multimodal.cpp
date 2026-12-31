// Speaker probabilities to speaker turns, incrementally: NeMo's post-processing (vad_utils.py binarization, then
// filtering), where a turn is given out as soon as no later frame can change it.
#pragma once

#include "speaker_cache.h"

#include <array>
#include <cstdint>
#include <optional>
#include <span>
#include <vector>

namespace mm_diar {

// Thresholds are probabilities, times are seconds. The defaults are the publisher's: speech is p > 0.5, nothing else.
struct PostProcessing {
  double onset = 0.5, offset = 0.5, pad_onset = 0, pad_offset = 0, min_duration_on = 0, min_duration_off = 0;
  int frame_ms = 10;  // output resolution: probabilities are averaged over this many ms first
  bool speech_first = true;  // NeMo's filter_speech_first: drop short speech, then join across short gaps
};

struct Turn {
  int64_t start_ms, end_ms;
  int speaker;
};

class Turns {
 public:
  explicit Turns(const PostProcessing& settings);

  // probs holds 10 ms frames of kSpeakers values. Appends the turns that are now final, ordered by start and speaker,
  // and, when asked, the frame_ms probabilities.
  void add(std::span<const float> probs, std::vector<Turn>* closed, std::vector<float>* pooled = nullptr);
  void finish(std::vector<Turn>* closed, std::vector<float>* pooled = nullptr);
  // The turns of the speakers talking now, ending at the last frame. They may still change.
  std::vector<Turn> open() const;

 private:
  struct Span { int64_t begin, end; };  // microseconds
  struct Speaker {
    int64_t start = -1;             // of the run above the thresholds, -1 while silent
    std::optional<Span> pending;    // padded runs that overlap, not yet checked against min_duration_on
    std::optional<Span> held;       // long enough, and a short gap may still join the next one to it
  };

  void frame(const float* probs, std::vector<Turn>* closed);
  void pooled_frame(std::vector<Turn>* closed, std::vector<float>* pooled);
  void close(Speaker& s, int speaker, int64_t end, std::vector<Turn>* closed);
  void commit(Speaker& s, int speaker, std::vector<Turn>* closed);
  void release(const Span& span, int speaker, std::vector<Turn>* closed) const;
  static void emit(const Span& span, int speaker, std::vector<Turn>* closed);

  float onset_, offset_;
  int64_t pad_onset_, pad_offset_, min_on_, min_off_, step_;
  int factor_;
  bool speech_first_;
  std::array<Speaker, kSpeakers> speakers_{};
  std::array<float, kSpeakers> sum_{};
  int summed_ = 0;
  int64_t frames_ = 0, inputs_ = 0;  // pooled and 10 ms frames seen
};

}  // namespace mm_diar

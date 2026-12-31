// WeSpeaker's diarization of one recording, as `wespeaker --task diarization` does it (wespeaker 9fecd6c,
// wespeaker/cli/speaker.py): windows over each stretch of speech, 1.5 s every 0.75 s by default, an embedding for each,
// and cluster.h to say who speaks in it.
#pragma once

#include "cluster.h"

#include <cstdint>
#include <functional>
#include <utility>
#include <vector>

namespace mm_wespeaker {

class Model;

constexpr int kWindowFrames = 150, kPeriodFrames = 75;  // of 10 ms, the defaults

// The publisher's settings (--diar_min_duration, --diar_window_secs, --diar_period_secs, --diar_subseg_cmn) with its
// defaults. Its batch size changes only the speed, and its frame shift has to be the features' 10 ms.
struct Settings {
  double min_duration = 0.255;  // seconds of speech that are worth a window
  double window_secs = 1.5, period_secs = 0.75;
  bool subseg_cmn = true;  // take each window's mean out of it
};

struct Window {
  int64_t first, last;  // frames from the start of the stretch
};

// The publisher's subsegment: the windows over a stretch of speech that lasts `length` frames.
std::vector<Window> subsegments(int64_t length, int window = kWindowFrames, int period = kPeriodFrames);

// pcm is 16 kHz mono and speech holds the [begin, end] seconds with speech, in order. Without a ggml backend `threads`
// windows are embedded at once. stop() is asked between batches of windows; once it is true nothing is returned.
std::vector<Turn> diarize(Model& model, const std::vector<float>& pcm,
                          const std::vector<std::pair<double, double>>& speech, const Settings& settings, int threads,
                          const std::function<bool()>& stop);

}  // namespace mm_wespeaker

// WeSpeaker's diarization of one recording, as `wespeaker --task diarization` does it (wespeaker 9fecd6c,
// wespeaker/cli/speaker.py): a 1.5 s window every 0.75 s over each stretch of speech, an embedding for each window,
// and cluster.h to say who speaks in it.
#pragma once

#include "cluster.h"

#include <cstdint>
#include <functional>
#include <utility>
#include <vector>

namespace mm_wespeaker {

class Model;

constexpr int kWindowFrames = 150, kPeriodFrames = 75;  // of 10 ms
constexpr double kShortestStretch = 0.255;              // seconds of speech that are worth a window

struct Window {
  int64_t first, last;  // frames from the start of the stretch
};

// The publisher's subsegment: the windows over a stretch of speech that lasts `length` frames.
std::vector<Window> subsegments(int64_t length);

// pcm is 16 kHz mono and speech holds the [begin, end] seconds with speech, in order. Without a ggml backend `threads`
// windows are embedded at once. stop() is asked between batches of windows; once it is true nothing is returned.
std::vector<Turn> diarize(Model& model, const std::vector<float>& pcm,
                          const std::vector<std::pair<double, double>>& speech, int threads,
                          const std::function<bool()>& stop);

}  // namespace mm_wespeaker

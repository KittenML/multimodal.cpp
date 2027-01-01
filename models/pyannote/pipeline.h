// pyannote.audio 4.0's speaker diarization pipeline (pipelines/speaker_diarization.py) with community-1's settings:
// the segmentation network on 10 s chunks one second apart, a WeSpeaker embedding for each local speaker of each
// chunk, VBx clustering, and the local speakers of all chunks put back on one time line.
#pragma once

#include "cluster.h"
#include "segmentation.h"

#include <cstdint>
#include <functional>
#include <span>
#include <vector>

namespace mm_wespeaker {
class Model;
}

namespace mm_pyannote {

// The publisher's arguments of the same names; 0 leaves one open.
struct Settings {
  int num_speakers = 0, min_speakers = 0, max_speakers = 0;
  bool exclusive = false;  // the publisher's exclusive_speaker_diarization: one speaker at a time
};

struct Turn {
  double begin = 0, end = 0;  // seconds
  int speaker = 0;            // numbered in the order they are first heard
};

struct Result {
  std::vector<Turn> turns;                // in the order they start
  std::vector<std::vector<float>> voice;  // the publisher's speaker_embeddings, by speaker number
};

// Seconds spent in each step of one recording.
struct Times {
  double segmentation = 0, front_end = 0, embedding = 0, clustering = 0, total = 0;
};

struct Models {
  const Segmentation& segmentation;
  mm_wespeaker::Model& embedding;
  const Plda& plda;
  int threads;  // chunks the segmentation and the front end work on at once
  int batch;    // chunks of one embedding graph on a ggml backend
};

// pcm is 16 kHz mono. stop() is asked between pieces of work; once it is true the result is empty.
Result diarize(const Models& models, std::span<const float> pcm, const Settings& settings,
               const std::function<bool()>& stop, Times* times = nullptr);

}  // namespace mm_pyannote

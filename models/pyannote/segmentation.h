// pyannote's segmentation network (pyannote.audio 4.0, models/segmentation/PyanNet.py): a SincNet front end, four
// bidirectional LSTM layers and two linear layers. For each of 589 frames of a 10 s chunk it names one of seven
// classes: nobody, one of three local speakers, or two of them at once.
#pragma once

#include <cstdint>
#include <filesystem>
#include <memory>

namespace mm_pyannote {

constexpr int kSpeakers = 3;       // local speakers of one chunk
constexpr int kFrames = 589;       // of one chunk, 270 samples apart
constexpr int kChunk = 160000;     // samples: 10 s at 16 kHz
constexpr int kStep = 16000;       // samples from one chunk to the next
constexpr double kFrameStep = 270.0 / 16000, kFrameDuration = 991.0 / 16000;  // the network's receptive field

class Segmentation {
 public:
  explicit Segmentation(const std::filesystem::path& pack);
  ~Segmentation();
  Segmentation(const Segmentation&) = delete;
  Segmentation& operator=(const Segmentation&) = delete;

  // chunk holds kChunk samples. out gets kFrames bytes, with bit s set where local speaker s talks. Runs on the
  // calling thread; thread safe.
  void run(const float* chunk, uint8_t* out) const;

 private:
  struct Net;
  std::unique_ptr<Net> net_;
};

}  // namespace mm_pyannote

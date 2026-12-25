// The streaming state of Nemotron-3-Diarization: the Arrival-Order Speaker Cache and the FIFO queue of recent 80 ms
// frames that every chunk attends to, as transformers' Nemotron3DiarizationSpeakerCache computes them.
#pragma once

#include <span>
#include <vector>

namespace mm_diar {

constexpr int kDim = 512;     // values of a pre-encoded frame
constexpr int kSpeakers = 8;

// In 80 ms frames. The defaults are the publisher's offline geometry.
struct Geometry {
  int chunk = 340, right = 40, fifo = 40, update = 300, cache = 264;
};

class SpeakerCache {
 public:
  explicit SpeakerCache(const Geometry& geometry) : g_(geometry) {}

  int frames() const { return static_cast<int>((cache_.size() + fifo_.size()) / kDim); }
  // The cache, then the FIFO queue: frames() * kDim values.
  std::vector<float> state() const;
  // Pushes a processed chunk. chunk holds its pre-encoded frames; probs the step's speaker probabilities, kSpeakers
  // per 80 ms frame, in encoder input order: state(), then the chunk (look-ahead rows may follow and are ignored).
  // silence is the model's silence embedding.
  void update(std::span<const float> chunk, std::span<const float> probs, std::span<const float> silence);

 private:
  void compress(std::span<const float> silence);

  Geometry g_;
  std::vector<float> cache_, fifo_;  // kDim values per frame
  std::vector<float> probs_;         // kSpeakers values per cache frame
  bool compressed_ = false;
};

}  // namespace mm_diar

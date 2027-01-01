// The WeSpeaker front end: torchaudio.compliance.kaldi.fbank with 80 mel bins, 25 ms Hamming frames every 10 ms and no
// dither, on samples in int16 scale, then each bin's mean over the recording subtracted (diarization subtracts it over
// each window instead).
#pragma once

#include <cstddef>
#include <cstdint>
#include <vector>

namespace vc::platform {
class ThreadPool;
}

namespace mm_wespeaker {

constexpr int kSampleRate = 16000;
constexpr int kMels = 80;
constexpr int kWindow = 400;  // 25 ms
constexpr int kShift = 160;   // 10 ms

inline int64_t frame_count(size_t samples) {
  return samples < kWindow ? 0 : 1 + (static_cast<int64_t>(samples) - kWindow) / kShift;
}

// pcm is 16 kHz mono in [-1, 1]. Returns frames x kMels values, row major. A pool computes batches of frames side by
// side; the values do not depend on it. `povey` uses Kaldi's own default window instead of Hamming (CAMPPlus).
std::vector<float> fbank(const std::vector<float>& pcm, vc::platform::ThreadPool* pool = nullptr,
                         bool subtract_mean = true, bool povey = false);

}  // namespace mm_wespeaker

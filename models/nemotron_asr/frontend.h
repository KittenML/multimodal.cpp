// The Nemotron front end: pre-emphasis, a 512-point STFT over a 25 ms Hann window every 10 ms and 128 Slaney mel
// bands, log(x + 2^-24), as NemotronAsrStreamingFeatureExtractor computes them. No per-clip normalisation, so a
// frame depends only on its own samples and can be computed while audio is still arriving.
#pragma once

#include <cstdint>

namespace mm_nemotron {

constexpr int kSampleRate = 16000;
constexpr int kMels = 128;
constexpr int kHop = 160;  // 10 ms
constexpr int kHalfWindow = 200;

// Mel frame t is centred on sample t * kHop. It is complete once the audio reaches t * kHop + kHalfWindow.
// pcm holds the recording's samples [offset, offset + length); frames [first, first + count) go to
// out[count * kMels], and samples outside pcm read as zero. offset must be 0 or below the first sample they read.
void log_mel(const float* pcm, int64_t offset, int64_t length, int64_t first, int64_t count, float* out);

}  // namespace mm_nemotron

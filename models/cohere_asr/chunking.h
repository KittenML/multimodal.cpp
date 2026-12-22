#pragma once

#include <cstddef>
#include <span>
#include <vector>

namespace mm_cohere_asr {

// Samples [begin, end) of 16 kHz audio that Cohere transcribes in one pass.
struct Chunk {
  size_t begin;
  size_t end;
};

// Splits audio longer than 35 seconds into chunks of at most 35 seconds, as the publisher's processor does
// (transformers CohereAsrFeatureExtractor with max_audio_clip_s 35 and overlap_chunk_second 5). Each cut falls at
// the start of the quietest 100 ms window in the last 5 seconds before the 35-second limit.
std::vector<Chunk> split_audio(std::span<const float> pcm);

// The 128 mel filters over the 257 bins of the processor's 512-point spectrum at 16 kHz, one row after another, in
// F32 as the publisher computes them (transformers mel_filter_bank with the "slaney" scale and norm). The pack's
// BF16 copy rounds them.
std::vector<float> mel_filters();

}  // namespace mm_cohere_asr

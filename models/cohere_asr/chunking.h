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

enum class ChunkMode { quiet, fixed, none };
inline constexpr size_t kChunkSamples = 35 * 16000;

// Splits audio longer than 35 seconds into chunks of at most 35 seconds, as the publisher's processor does
// (transformers CohereAsrFeatureExtractor with max_audio_clip_s 35 and overlap_chunk_second 5). Each cut falls at
// the start of the quietest 100 ms window in the last 5 seconds before the 35-second limit.
std::vector<Chunk> split_audio(std::span<const float> pcm, ChunkMode mode = ChunkMode::quiet,
                               size_t limit = kChunkSamples);

}  // namespace mm_cohere_asr

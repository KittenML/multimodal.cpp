#include "chunking.h"

#include <algorithm>
#include <cmath>
#include <limits>

namespace mm_cohere_asr {
namespace {

constexpr size_t kChunkSamples = 35 * 16000;   // max_audio_clip_s
constexpr size_t kSearchSamples = 5 * 16000;   // overlap_chunk_second, searched before each cut
constexpr size_t kWindowSamples = 1600;        // min_energy_window_samples

// The start of the quietest window, by RMS, in [begin, end). The last full window is not scored, as upstream.
size_t quietest(std::span<const float> pcm, size_t begin, size_t end) {
  if (end - begin <= kWindowSamples) return (begin + end) / 2;
  float lowest = std::numeric_limits<float>::infinity();
  size_t split = begin;
  for (size_t offset = 0; offset < end - begin - kWindowSamples; offset += kWindowSamples) {
    double sum = 0;
    for (const float sample : pcm.subspan(begin + offset, kWindowSamples)) sum += double(sample) * sample;
    const float energy = std::sqrt(static_cast<float>(sum / kWindowSamples));
    if (energy < lowest) {
      lowest = energy;
      split = begin + offset;
    }
  }
  return split;
}

}  // namespace

std::vector<Chunk> split_audio(std::span<const float> pcm) {
  const size_t total = pcm.size();
  std::vector<Chunk> chunks;
  for (size_t begin = 0; begin < total;) {
    if (begin + kChunkSamples >= total) {
      chunks.push_back({begin, total});
      break;
    }
    const size_t limit = begin + kChunkSamples;
    const size_t split = std::max(begin + 1, quietest(pcm, limit - kSearchSamples, limit));
    chunks.push_back({begin, split});
    begin = split;
  }
  return chunks;
}

}  // namespace mm_cohere_asr

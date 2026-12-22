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

std::vector<float> mel_filters() {
  constexpr int filters = 128, bins = 257;
  // Slaney's mel scale: 200 / 3 Hz per mel up to 1 kHz (15 mel), logarithmic above.
  const double top = 15 + std::log(8000.0 / 1000) * (27 / std::log(6.4));
  std::vector<double> edges(filters + 2);
  for (int i = 0; i < filters + 2; ++i) {
    const double mel = top / (filters + 1) * i;
    edges[i] = mel < 15 ? 200 * mel / 3 : 1000 * std::exp(std::log(6.4) / 27 * (mel - 15));
  }
  std::vector<float> weights(filters * bins);
  for (int i = 0; i < filters; ++i) {
    for (int k = 0; k < bins; ++k) {
      const double hz = 8000.0 / (bins - 1) * k;
      const double rising = (hz - edges[i]) / (edges[i + 1] - edges[i]);
      const double falling = (edges[i + 2] - hz) / (edges[i + 2] - edges[i + 1]);
      // The publisher rounds each triangle to F32 before it scales it by the filter's width.
      const auto triangle = static_cast<float>(std::max(0.0, std::min(rising, falling)));
      weights[i * bins + k] = static_cast<float>(triangle * (2 / (edges[i + 2] - edges[i])));
    }
  }
  return weights;
}

}  // namespace mm_cohere_asr

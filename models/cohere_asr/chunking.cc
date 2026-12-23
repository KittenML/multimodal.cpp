#include "chunking.h"

namespace mm_cohere_asr {

std::vector<Chunk> split_audio(std::span<const float> pcm) {
  // max_audio_clip_s 35 and overlap_chunk_second 5
  return vc::split_audio(pcm, 35 * 16000, 5 * 16000);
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

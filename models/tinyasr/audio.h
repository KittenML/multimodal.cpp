// SPDX-License-Identifier: Apache-2.0
// Ported from tinyasr (https://github.com/dkaraush/tinyasr, src/fbank.rs and src/vad.rs).
// The feature front end and the voice detector, both on the host.
#pragma once

#include <cstddef>
#include <vector>

namespace tinyasr {

// Kaldi log-mel filterbank as the model was trained on: 25 ms povey window every 10 ms, DC removed, pre-emphasis 0.97,
// 512-point power spectrum, 80 mel bins from 20 to 7600 Hz, frame i centred on sample 160 i + 80 with mirrored edges.
constexpr int kBins = 80;
inline size_t num_frames(size_t n) { return (n + 80) / 160; }  // once the input is complete
inline size_t num_ready(size_t n) { return n < 280 ? 0 : (n - 280) / 160 + 1; }  // while it is still arriving
// Frames lo..hi of the audio whose samples from `off` on are x[0..len).
std::vector<float> fbank(const float* x, size_t len, size_t off, size_t lo, size_t hi);

// Silero VAD v5 / v6, 16 kHz: speech probability per 512 samples. Weights as in silero_vad.onnx.
constexpr size_t kVadChunk = 512;
struct VadWeights {                // the matrices are panel_pack()ed (host.h)
  std::vector<float> basis;        // 258 x 256
  std::vector<float> conv_w[4];    // out x (in * 3)
  std::vector<float> conv_b[4];
  std::vector<float> w_ih, w_hh;   // 512 x 128
  std::vector<float> bias;         // bias_ih + bias_hh, 512
  std::vector<float> out_w;        // 128
  float out_b = 0;
};
struct VadState {
  float h[128] = {}, c[128] = {}, ctx[64] = {};
};
float vad_chunk(const VadWeights& w, VadState& state, const float* x);

}  // namespace tinyasr

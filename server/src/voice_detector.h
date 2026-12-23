#pragma once
// Finds where somebody speaks in 16 kHz mono audio, so that a model does not write words for silence, music or noise.
// The network is Silero VAD (https://github.com/snakers4/silero-vad, MIT), with the publisher's weights.

#include <array>
#include <memory>
#include <span>
#include <string>
#include <vector>

#include "vc/split_audio.h"

namespace vc {

class VoiceDetector {
 public:
  static constexpr size_t kWindow = 512;  // samples that get one probability: 32 ms

  // Reads the publisher's silero_vad_16k.safetensors. Returns nothing if the file cannot be used, and logs why.
  static std::shared_ptr<const VoiceDetector> load(const std::string& path);

  // One recording or live session.
  struct State {
    std::array<float, 64> before{};  // the end of the last window
    std::array<float, 128> hidden{}, cell{};
  };
  // How likely it is that somebody speaks in the next window.
  float probability(State& state, std::span<const float, kWindow> window) const;

  // The stretches with speech, each with a margin. A pause has to last two seconds to end one.
  std::vector<AudioPiece> speech(std::span<const float> pcm) const;

 private:
  struct Layer {
    std::vector<float> weight, bias;  // the weights of one input for all outputs are next to each other
  };
  Layer basis_, convs_[4], input_, hidden_, output_;
};

}  // namespace vc

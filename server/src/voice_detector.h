#pragma once
// Finds where somebody speaks in 16 kHz mono audio, so that a model does not write words for silence, music or noise.
// The network is Silero VAD (https://github.com/snakers4/silero-vad, MIT), with the publisher's weights.

#include <algorithm>
#include <array>
#include <cmath>
#include <memory>
#include <optional>
#include <span>
#include <string>
#include <utility>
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
  float probability(State& state, std::span<const float, kWindow> window, float limit = 8) const;

  // Whether there may be anybody speaking at all. It says yes far more readily than speech() below.
  bool hears(std::span<const float> pcm) const;

  // The stretches of a recording with speech, each with a margin. A pause has to last two seconds to end one.
  // `pauses` gets all the stretches without a voice, however short.
  std::vector<AudioPiece> speech(std::span<const float> pcm, std::vector<AudioPiece>* pauses = nullptr,
                                 std::optional<float> threshold = std::nullopt) const;

  // The stretches with speech as speech_timestamps gives them, with the samples multiplied by `gain` first.
  std::vector<std::pair<double, double>> timestamps(std::span<const float> pcm, float gain = 1) const;

 private:
  struct Layer {
    std::vector<float> weight, bias;  // the weights of one input for all outputs are next to each other
  };
  Layer basis_, convs_[4], input_, hidden_, output_;
};

// Silero's get_speech_timestamps with its default settings, on one probability for each window of `samples` samples
// of 16 kHz audio: the start and end of each stretch with speech, in seconds rounded to 0.1. This is what WeSpeaker's
// own code cuts for --vad and for diarization.
std::vector<std::pair<double, double>> speech_timestamps(std::span<const float> probabilities, size_t samples);

// Follows a recording or live session, window by window, and says where a stretch of speech begins and ends.
class SpeechFinder {
 public:
  static constexpr size_t kMargin = 6400;  // of the sound before and after a stretch, which belongs to it

  // End is 0.15 below start, bounded by half the start for low thresholds. Keep the exact default literals.
  struct Limits { float start, end; };
  static bool valid_threshold(double threshold) { return std::isfinite(threshold) && threshold >= 0 && threshold <= 1; }
  static Limits limits(std::optional<float> threshold = std::nullopt) {
    if (!threshold || *threshold == 0.5f) return {0.5f, 0.35f};
    return {*threshold, std::max(*threshold * 0.5f, *threshold - 0.15f)};
  }

  // `pause` is how many samples without speech end a stretch. Validate a supplied threshold before construction.
  SpeechFinder(const VoiceDetector& detector, size_t pause, std::optional<float> threshold = std::nullopt)
      : detector_(&detector), limits_(limits(threshold)), pause_(pause) {}

  enum class Change { kNone, kBegan, kEnded };
  Change next(std::span<const float, VoiceDetector::kWindow> window);
  Change next_probability(float likely);  // follows one 32 ms probability, also usable without the network
  bool speaking() const { return speaking_; }
  bool voice() const { return voice_; }  // in the last window
  size_t begin() const { return begin_ - std::min(begin_, kMargin); }
  // Up to where the sound belongs to the stretch, as far as is known now.
  size_t end() const { return quiet_ ? std::min(at_, *quiet_ + std::min(pause_, kMargin)) : at_; }

 private:
  const VoiceDetector* detector_;
  Limits limits_;
  VoiceDetector::State state_;
  size_t pause_, at_ = 0, begin_ = 0;
  std::optional<size_t> quiet_;  // where the speech may have ended
  bool heard_ = false, speaking_ = false, voice_ = false;
};

}  // namespace vc

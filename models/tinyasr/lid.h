// SPDX-License-Identifier: Apache-2.0
// Ported from tinyasr (src/lid/mod.rs): spoken language identification with the publisher's tinylid model, a
// Whisper-tiny style encoder, attention pooling and a linear head.
#pragma once

#include "audio.h"

#include <ggml-backend.h>
#include <ggml.h>

#include <memory>
#include <optional>
#include <string>
#include <utility>
#include <vector>

namespace tinyasr {

// Read-only after loading; any number of threads may call it, each with its own backend.
class Lid {
 public:
  Lid(const std::string& path, ggml_backend_t backend);
  Lid(const Lid&) = delete;
  Lid& operator=(const Lid&) = delete;

  // Which of `candidates` is spoken in 16 kHz audio and its probability among them. Only the speech `vad` finds is
  // heard, and its first 30 s. Empty: no speech, or no candidate the model knows.
  std::optional<std::pair<std::string, float>> detect(const float* audio, size_t n, const std::vector<std::string>& candidates,
                                                      const VadWeights& vad, ggml_backend_t backend) const;
  // Probabilities over languages() for the first 30 s of 16 kHz audio.
  std::vector<float> predict(const float* audio, size_t n, ggml_backend_t backend) const;
  const std::vector<std::string>& languages() const { return codes_; }

 private:
  ggml_tensor* tensor(const std::string& name) const;

  std::unique_ptr<ggml_context, decltype(&ggml_free)> ctx_{nullptr, ggml_free};
  std::unique_ptr<ggml_backend_buffer, decltype(&ggml_backend_buffer_free)> buffer_{nullptr, ggml_backend_buffer_free};
  std::vector<std::string> codes_, sisters_;  // sisters: a language's close languages, comma separated
  std::vector<float> mel_filters_, window_, cos_, sin_, pool_, positions_;
  float pool_bias_ = 0;
  int mels_ = 0, dim_ = 0, heads_ = 0, layers_ = 0;
};

// The stretches of speech in 16 kHz audio, joined: what the language is judged by.
std::vector<float> speech_only(const float* audio, size_t n, const VadWeights& vad, size_t limit);
// See Lid::detect: the likeliest of `candidates` given the model's probabilities.
std::optional<std::pair<std::string, float>> pick_language(const std::vector<std::string>& codes,
                                                           const std::vector<std::string>& sisters,
                                                           const std::vector<float>& probs,
                                                           const std::vector<std::string>& candidates);

}  // namespace tinyasr

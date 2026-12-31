// Moonshine Streaming (moonshine-ai) on ggml: the sliding-window Transformer encoder and the greedy decoder, with a
// fixed set of slots so that requests can join and leave a running decode batch.
#pragma once

#include <ggml-backend.h>
#include <ggml.h>

#include <cstdint>
#include <filesystem>
#include <memory>
#include <span>
#include <string>
#include <vector>

namespace mm_moonshine {

constexpr int kSampleRate = 16000;
constexpr int kFrame = 80;          // samples per input frame, 5 ms
constexpr int kSamplesPerState = 320;  // one encoder state covers 20 ms
constexpr int kTokensPerSecondX10 = 65;  // the publisher's limit of 6.5 tokens per second of audio

class Model {
 public:
  Model(const std::filesystem::path& pack, int threads, int slots, ggml_backend_t backend);  // takes the backend
  // Another compute lane over the same weights, with its own backend (which it takes), caches and graphs.
  Model(const Model& other, ggml_backend_t backend);
  ~Model();
  void set_threads(int threads);  // of the CPU backend; no effect on a GPU

  int max_positions() const;
  int eos() const;
  // Text of one token, as the tokenizer's decoder writes it; empty for special tokens.
  std::string piece(int token) const;

  // Encodes one recording into each of the given free slots and makes the slot ready to decode.
  struct Audio {
    int slot;
    const float* samples;
    int64_t count;  // at least kFrame
  };
  void encode(std::span<const Audio> audio);
  // One greedy decoding step of every slot in `slots`; returns the next token of each in the same order, or -1 for a
  // slot whose scores are not numbers.
  void step(std::span<const int> slots, int32_t* tokens);
  // Frees the slot's place for the next recording.
  void release(int slot);
  // Frees the caches and graph buffers, which the next encode() makes again. Every slot must be free.
  void trim();
  // Frees the encoder's graph buffer, which the next encode() makes again. Decoding does not use it.
  void drop_encoder();

 private:
  struct Impl;
  std::unique_ptr<Impl> p_;
};

}  // namespace mm_moonshine

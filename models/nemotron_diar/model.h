// Nemotron-3-Diarization (a streaming Sortformer) on ggml: 8-frame stacking, a 31-layer Transformer at 80 ms with
// full attention, and a convolution head that returns to 10 ms frames. Activations are F32.
#pragma once

#include "../nemotron_asr/frontend.h"
#include "speaker_cache.h"

#include <ggml-alloc.h>
#include <ggml-backend.h>
#include <ggml.h>

#include <filesystem>
#include <memory>
#include <span>
#include <vector>

namespace mm_cohere_asr {
class PackFile;
}

namespace mm_diar {

constexpr int kStack = 8;                               // 10 ms frames per 80 ms frame
constexpr int kStacked = kStack * mm_nemotron::kMels;  // values of one stacked frame

class Model {
 public:
  // Takes ownership of backend. On the CPU the weights are the mapped pack itself.
  Model(const std::filesystem::path& pack, int threads, ggml_backend_t backend);
  ~Model();
  Model(const Model&) = delete;
  Model& operator=(const Model&) = delete;

  std::span<const float> silence() const { return silence_; }  // kDim values, for the speaker cache

  // One step of one stream. cached holds the frames of the speaker cache and FIFO (kDim each), mel the new frames
  // (kStacked each, mel bands within 10 ms frames). The last pad new frames are padding: no frame attends to them.
  // embeds gets the new frames pre-encoded (kDim each) and logits kSpeakers values for each 10 ms frame of cached and
  // new together.
  struct Pass {
    std::span<const float> cached{}, mel{};
    int pad = 0;
    std::vector<float> embeds{}, logits{};
  };
  // Runs the steps of several streams in one forward pass, padded to the longest window. exact_attention computes
  // softmax attention in F32 (attention.h); otherwise ggml's flash attention runs, which keeps keys and values in F16
  // on CUDA.
  void run(std::span<Pass> passes, bool exact_attention);

 private:
  struct Weights;

  ggml_backend_t backend_ = nullptr;
  ggml_backend_buffer_t weights_buffer_ = nullptr;
  ggml_backend_buffer_t half_buffer_ = nullptr;  // Arm CPU but iOS: the BF16 weights, held as F16
  ggml_context* weights_context_ = nullptr;
  ggml_gallocr_t allocator_ = nullptr;
  std::unique_ptr<mm_cohere_asr::PackFile> pack_;  // outlives the weights buffer, which may be its mapping
  std::unique_ptr<Weights> w_;
  std::vector<float> silence_;
};

}  // namespace mm_diar

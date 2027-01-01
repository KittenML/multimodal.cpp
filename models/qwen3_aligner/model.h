// Qwen3-ForcedAligner: an audio encoder and a Qwen3 decoder that reads the audio, then the transcript with two markers after
// every word, and gives each marker one of 5000 times of 80 ms. All of it is one pass and one ggml graph.
#pragma once

#include "frontend.h"
#include "pack.h"
#include "text.h"
#include "weights.h"

#include <ggml-alloc.h>
#include <ggml-backend.h>

#include <cstdint>
#include <filesystem>
#include <memory>
#include <span>
#include <vector>

namespace mm_qwen3_aligner {

constexpr int32_t kAudioStart = 151669, kAudioEnd = 151670, kMarker = 151705;
constexpr int kStep = 80;             // milliseconds of one of the model's times
constexpr int kLongestPrompt = 8192;  // positions the decoder knows
// The publisher's limit. Past it more and more words are placed far from where they are said, with no sign of it.
constexpr int kLongestSeconds = 300;

int audio_tokens(int frames);

// A recording's features and its transcript's tokens, those after the audio.
struct Clip {
  std::span<const float> mel;
  int frames;
  std::span<const int32_t> tokens;
  int length() const { return audio_tokens(frames) + 2 + static_cast<int>(tokens.size()); }  // of the prompt
};

class Model {
 public:
  Model(const std::filesystem::path& pack, int threads, ggml_backend_t backend);  // takes ownership of backend
  ~Model();
  Model(const Model&) = delete;
  Model& operator=(const Model&) = delete;

  bool gpu() const { return gpu_; }
  const Frontend& frontend() const { return frontend_; }
  const Text& text() const { return text_; }
  // The number of the time at every marker of every recording. Throws std::bad_alloc if the device has no memory for the batch.
  std::vector<std::vector<int32_t>> align(std::span<const Clip> batch);

 private:
  struct Plan;
  struct Graph;
  struct AudioLayer {
    ggml_tensor *attn_norm[2], *ffn_norm[2];
    Linear qkv, out, up, down;
  };
  struct TextLayer {
    ggml_tensor *attn_norm, *qk_norm, *ffn_norm;
    Linear qkv, out, gate_up, down;
  };
  void build(const Plan& plan);

  ggml_backend_t backend_;
  Pack pack_;
  Frontend frontend_;
  Text text_;
  const ggml_tensor* embedding_;
  bool gpu_, rocm_, f32_, typed_, f16_sums_;
  bool packed_;  // on a CPU with the kernels of media/cpu_gemm.h, for one recording at a time
  std::unique_ptr<Weights> weights_;
  std::unique_ptr<ggml_context, ContextDeleter> kernels_;  // with packed_: the convolutions' weights in the order of its products
  Linear conv_[3], conv_out_, project_[2], classes_;
  ggml_tensor *audio_norm_[2], *text_norm_;
  std::vector<AudioLayer> audio_layers_;
  std::vector<TextLayer> text_layers_;
  ggml_gallocr_t alloc_ = nullptr;
  std::unique_ptr<Graph> graph_;
};

}  // namespace mm_qwen3_aligner

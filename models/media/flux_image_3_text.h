#pragma once

#include <cstdint>
#include <filesystem>
#include <functional>
#include <memory>
#include <string>
#include <string_view>
#include <vector>

struct ggml_backend;

namespace vc::media {

struct FluxImage3Prompt {
  std::vector<int32_t> token_ids;
  std::vector<float> hidden_states;
};

class QwenImageTokenizer;

// The publisher's conditioning settings. The defaults are FLUX.3's Qwen3-VL encoder; FLUX.2 Klein runs Qwen3-4B.
struct FluxImage3TextShape {
  std::vector<int> taps{4, 8, 12, 16, 20, 24, 28, 32};  // layers (1-based) whose outputs are concatenated; the last one ends the run
  float rope_theta = 5000000.0f;
  bool pad_position_one = true;  // padded rows reuse position 1 instead of their own index
  size_t pad_multiple = 80;      // the prompt is padded to a multiple of this, at most max_tokens
  size_t max_tokens = 4096;
  std::string prefix = "model.language_model.";
  std::string generation_prompt = "<|im_start|>assistant\n";
  bool ring_upload = false;  // copy resident weights to a CUDA device through a page-locked ring (weight_ring.h)
  bool fused = false;        // resident BF16 weights run the layers on the kernels of tools/ggml_cuda_dit_ops.patch
  bool several_readers = false;  // load resident weights with several threads on an AMD GPU or a CPU too, as on CUDA
  std::shared_ptr<const QwenImageTokenizer> tokenizer;  // read_tokenizer() of the same checkpoint, or null to read it here
};

class FluxImage3Text {
 public:
  FluxImage3Text(const std::filesystem::path& checkpoint, ggml_backend* backend, bool float32, ggml_backend* stream_device = nullptr,
                 bool float32_compute = false, bool pin_weights = false, bool q8 = false, bool upsampler = false,
                 FluxImage3TextShape shape = {});
  ~FluxImage3Text();
  static std::shared_ptr<const QwenImageTokenizer> read_tokenizer(const std::filesystem::path& checkpoint);
  FluxImage3Text(const FluxImage3Text&) = delete;
  FluxImage3Text& operator=(const FluxImage3Text&) = delete;

  // max_tokens 0 keeps the shape's padding and truncation; another value pads and truncates to that length.
  // generation_prompt false leaves out the shape's generation_prompt (Ideogram 4.6 with reference pictures).
  FluxImage3Prompt encode(std::string_view prompt, const std::function<void()>& check_cancel = {}, size_t max_tokens = 0,
                          bool generation_prompt = true) const;
  // Prompt upsampling with the instruct model behind the encoder (needs upsampler = true): greedy, chat template.
  std::string upsample(std::string_view system, std::string_view user, int max_new_tokens, float presence_penalty,
                       const std::function<void()>& check_cancel = {}) const;
  ggml_backend* copy_queue() const;  // the second backend that copies streamed layers in, or null

 private:
  struct Model;
  std::unique_ptr<Model> model_;
};

}  // namespace vc::media

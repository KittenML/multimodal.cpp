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

class FluxImage3Text {
 public:
  FluxImage3Text(const std::filesystem::path& checkpoint, ggml_backend* backend, bool float32, ggml_backend* stream_device = nullptr,
                 bool float32_compute = false, bool pin_weights = false, bool q8 = false, bool upsampler = false);
  ~FluxImage3Text();
  FluxImage3Text(const FluxImage3Text&) = delete;
  FluxImage3Text& operator=(const FluxImage3Text&) = delete;

  FluxImage3Prompt encode(std::string_view prompt, const std::function<void()>& check_cancel = {}) const;
  // Prompt upsampling with the instruct model behind the encoder (needs upsampler = true): greedy, chat template.
  std::string upsample(std::string_view system, std::string_view user, int max_new_tokens, float presence_penalty,
                       const std::function<void()>& check_cancel = {}) const;

 private:
  struct Model;
  std::unique_ptr<Model> model_;
};

}  // namespace vc::media

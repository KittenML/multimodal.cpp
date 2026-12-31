#pragma once

#include <ggml-backend.h>

#include <cstdint>
#include <filesystem>
#include <functional>
#include <memory>
#include <string>
#include <vector>

namespace vc::media {

struct WanRequest {
  std::string prompt, negative_prompt;
  int width = 832, height = 480, frames = 81, steps = 50;
  float guidance_scale = 5.0f, flow_shift = 3.0f;
  bool euler = false;  // else UniPC, the publisher's solver
  uint64_t seed = 0;
  std::vector<float> noise;  // optional starting latent [width / 8, height / 8, (frames - 1) / 4 + 1, 16]
};

struct WanOutput {
  int width, height, frames, steps;
  std::vector<uint8_t> rgb;  // frames * height * width * 3
  std::vector<float> latent;  // the denoised latent, before the VAE
  std::vector<float> pixels;  // decoded values in [-1, 1], [width, height, 3, frames]; only with keep_pixels
};

// Wan2.1 text to video: umT5-XXL, the Wan transformer and the Wan 2.1 VAE, each from one GGUF file.
class Wan {
 public:
  // tokenizer: a GGUF with the umT5 vocabulary; empty takes it from the text encoder's file.
  // staged: only the running part's weights are on the device (else all three stay there).
  Wan(const std::filesystem::path& transformer, const std::filesystem::path& text_encoder,
      const std::filesystem::path& tokenizer, const std::filesystem::path& vae, ggml_backend* backend, bool staged);
  ~Wan();

  // cancel() throws to stop. progress(step) is called after each denoising step.
  WanOutput generate(const WanRequest& request, const std::function<void()>& cancel = {},
                     const std::function<void(int)>& progress = {}, bool keep_pixels = false);

 private:
  struct Impl;
  std::unique_ptr<Impl> impl_;
};

}  // namespace vc::media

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
  // With a low-noise transformer (Wan2.2 A14B): the high-noise one runs, with guidance_scale, while the time step is at
  // least boundary * 1000, and the low-noise one, with guidance_scale_2, after that.
  float guidance_scale_2 = 3.0f, boundary = 0.875f;
  bool euler = false;  // else UniPC, the publisher's solver
  uint64_t seed = 0;
  std::vector<float> noise;  // optional starting latent [width / 8, height / 8, (frames - 1) / 4 + 1, 16]
};

struct WanOutput {
  int width, height, frames, steps, high_noise_steps;
  std::vector<uint8_t> rgb;  // frames * height * width * 3
  std::vector<float> latent;  // the denoised latent, before the VAE
  std::vector<float> pixels;  // decoded values in [-1, 1], [width, height, 3, frames]; only with keep_pixels
};

// Wan2.1 and Wan2.2 A14B text to video: umT5-XXL, one Wan transformer or a high-noise and a low-noise one, and the
// Wan 2.1 VAE, each from one GGUF file.
class Wan {
 public:
  // low_noise: the second transformer of Wan2.2 A14B, else empty.
  // tokenizer: a GGUF with the umT5 vocabulary; empty takes it from the text encoder's file.
  // staged: only the running part's weights are on the device (else all of them stay there).
  // stream: a transformer or text encoder that has no room on an NVIDIA or AMD card keeps blocks in system memory, so
  // that what it has on the card stays within stream_budget bytes.
  Wan(const std::filesystem::path& transformer, const std::filesystem::path& low_noise,
      const std::filesystem::path& text_encoder, const std::filesystem::path& tokenizer, const std::filesystem::path& vae,
      ggml_backend* backend, bool staged, bool stream = true, size_t stream_budget = SIZE_MAX);
  ~Wan();

  // cancel() throws to stop. progress(step) is called after each denoising step.
  WanOutput generate(const WanRequest& request, const std::function<void()>& cancel = {},
                     const std::function<void(int)>& progress = {}, bool keep_pixels = false);

 private:
  struct Impl;
  std::unique_ptr<Impl> impl_;
};

}  // namespace vc::media

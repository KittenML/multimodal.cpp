#pragma once

#include "repaint_picture.h"

#include <ggml-backend.h>

#include <algorithm>
#include <cstdint>
#include <filesystem>
#include <functional>
#include <memory>
#include <span>
#include <string>
#include <vector>

namespace vc::media {

// The publisher's ZImagePipeline arguments.
struct ZImageRequest {
  std::string prompt, negative_prompt;
  int width = 1024, height = 1024, steps = 9, max_sequence_length = 512;
  float guidance_scale = 0.0f, cfg_truncation = 1.0f, cfg_normalization = 0.0f;
  uint64_t seed = 0;
  std::vector<float> sigmas;  // before the scheduler's shift; empty: the publisher's linspace(1, 1/steps)
  std::vector<float> noise;   // [width/8, height/8, 16] initial latent; empty: drawn from the seed
  // Image to image and inpainting, as the publisher's ZImageImg2ImgPipeline and ZImageInpaintPipeline. image: RGB at
  // width x height, empty for text to image. mask: width x height, nonzero where the picture is repainted; empty: all of it.
  std::vector<uint8_t> image, mask;
  double strength = 0.6;  // how much of the schedule runs on the picture: 1 starts from noise
  // BF16 activations for quantized weights (not int8) and FP32 matmul sums (not F16 ones on GeForce), as the publisher's
  // code computes. Slower.
  bool publisher_precision = false;
  std::function<void(std::span<const float>)> preview;  // predicted clean latent before progress, text to image
};

struct ZImageOutput {
  std::vector<uint8_t> rgb;
  std::vector<float> latent;  // the final latent, for comparisons with the publisher
  int width, height, steps;
};

// The first step that runs when a picture is repainted with this strength, as the publisher's get_timesteps counts it;
// `steps` when none does.
inline int z_image_first_step(int steps, double strength) { return repaint_first_step(steps, strength); }

// What may wait in host memory when the device cannot hold every weight.
struct ZImageMemory {
  // -1 keeps the text encoder on the device; 0 (free memory) or a budget in MiB streams its layers from host memory when
  // the weights do not fit in it.
  int64_t offload_budget_mib = -1;
  // No "offload" option: on an NVIDIA or Radeon card, stream the text encoder when the weights alone cannot fit.
  bool automatic = false;
  // On an NVIDIA or Radeon card, transformer layers move to host memory when a request finds too little memory, or is over
  // the budget, and are copied in while it runs (lent_blocks.h). A run that fits is the same. False for "none".
  bool lend = true;
};

// Tongyi-MAI Z-Image (Turbo): Qwen3 text encoder, single-stream flow transformer, FLUX.1 VAE.
class ZImage {
 public:
  ZImage(const std::filesystem::path& transformer, const std::filesystem::path& text_encoder,
         const std::filesystem::path& tokenizer, const std::filesystem::path& vae, ggml_backend* backend,
         const ZImageMemory& memory = {});
  ~ZImage();
  ZImage(const ZImage&) = delete;
  ZImage& operator=(const ZImage&) = delete;

  // cancel() throws to stop between steps; progress(0) comes before the first denoising step, progress(step) after each.
  ZImageOutput generate(const ZImageRequest& request, const std::function<void()>& cancel = {},
                        const std::function<void(int)>& progress = {});

 private:
  struct Impl;
  std::unique_ptr<Impl> impl_;
};

}  // namespace vc::media

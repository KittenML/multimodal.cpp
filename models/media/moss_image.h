#pragma once

#include <ggml-backend.h>

#include <cstdint>
#include <filesystem>
#include <functional>
#include <memory>
#include <string>
#include <vector>

namespace vc::media {

// The publisher's MOSSImagePipeline arguments.
struct MossImageRequest {
  std::string prompt, negative_prompt;
  int width = 1024, height = 1024, steps = 50, max_sequence_length = 4096;
  float guidance_scale = 3.0f;
  std::vector<int> uncond_skip_layers{22};  // blocks the negative branch leaves out; empty: none
  std::vector<int> slg_layers;              // an extra positive forward without these blocks, weighted by slg_scale
  float slg_scale = 0.0f, slg_start = 0.0f, slg_stop = 1.0f;
  uint64_t seed = 0;
  std::vector<float> noise;  // [128, height/16, width/16] as the publisher's `latents`; empty: drawn from the seed
};

struct MossImageOutput {
  std::vector<uint8_t> rgb;
  std::vector<float> latent;  // the final latent in the layout of `noise`, for comparisons with the publisher
  int width, height, steps;
};

// The publisher's schedule: `steps` sigmas shifted by 5, snapped to the 1000-step training grid without repeats, then 0.
std::vector<float> moss_image_sigmas(int steps);

// OpenMOSS MOSS-Image: Qwen3.5-9B text encoder, a 42-block single-stream flow transformer, FLUX.2 VAE.
class MossImage {
 public:
  // stream_text: the text encoder's layers stay in the file and take turns on the device (for cards that cannot hold it
  // beside the transformer).
  // memory_budget: on an Apple GPU or a CPU, the most the weights and the work may take; the weights that do not fit in it
  // or in the free memory stay in the file and are read while the model runs (paged_blocks.h). 0 keeps them in memory.
  MossImage(const std::filesystem::path& transformer, const std::filesystem::path& text_encoder,
            const std::filesystem::path& tokenizer, const std::filesystem::path& vae, ggml_backend* backend,
            bool stream_text = false, size_t memory_budget = SIZE_MAX);
  ~MossImage();
  MossImage(const MossImage&) = delete;
  MossImage& operator=(const MossImage&) = delete;

  // cancel() throws to stop between steps; progress(0) comes before the first denoising step, progress(step) after each.
  MossImageOutput generate(const MossImageRequest& request, const std::function<void()>& cancel = {},
                           const std::function<void(int)>& progress = {});
  // The prompt's token ids after the chat template, and the encoder's last hidden state [4096, tokens].
  std::vector<int32_t> tokenize(const std::string& prompt, int max_sequence_length = 4096) const;
  std::vector<float> encode(const std::vector<int32_t>& ids, const std::function<void()>& cancel = {});
  // One transformer forward: latent [128, height/16, width/16], timestep in [0, 1000], text [4096, tokens].
  std::vector<float> velocity(const std::vector<float>& latent, int width, int height, float timestep,
                              const std::vector<float>& text, const std::vector<int>& skip_layers = {});

 private:
  struct Impl;
  std::unique_ptr<Impl> impl_;
};

}  // namespace vc::media

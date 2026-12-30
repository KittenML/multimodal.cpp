#pragma once

#include "qwen_image_21_pipeline.h"  // QwenImage21Reference: an RGBA picture

#include <ggml-backend.h>

#include <cstdint>
#include <filesystem>
#include <functional>
#include <memory>
#include <span>
#include <string>
#include <vector>

namespace vc::media {

// The publisher's Ideogram4_6Pipeline arguments.
struct Ideogram4Request {
  std::string prompt;
  int width = 1024, height = 1024;  // 0 with references: the first one's size, as the publisher does
  int steps = 12;
  float mu = 1.25f, std = 2.25f, alpha = 0.25f;  // the logit-normal schedule (preset V4_6_TURBO_12)
  uint64_t seed = 0;
  std::vector<QwenImage21Reference> references;  // pictures to edit, at their own size
  std::vector<float> noise;                      // [image tokens x 128] initial latent; empty: drawn from the seed
  bool snapback = true;  // restore what an edit did not change from the first reference (publisher default)
};

struct Ideogram4Output {
  std::vector<uint8_t> rgb;
  std::vector<float> latent;  // the final latent tokens, for comparisons with the publisher
  int width, height, steps;
};

// The size an edit without one keeps: the first picture's, at most 4096 on a side, the most a request may ask for.
QwenImage21Extent ideogram4_edit_size(QwenImage21Extent picture);

// The publisher's diff_snapback: `output` keeps its changed regions, everything else comes from `reference` (RGB, same size).
std::vector<uint8_t> ideogram4_snapback(std::span<const uint8_t> output, std::span<const uint8_t> reference, int width,
                                        int height);

// The publisher's time of one point of the schedule: 0 is pure noise, 1 the picture.
float ideogram4_time(double t, double mean, double std);

// ideogram-ai/Ideogram-4.6-dev: Qwen3-VL 8B text encoder, single-stream flow transformer, FLUX.2 VAE. No guidance.
class Ideogram4 {
 public:
  // offload_budget_mib: -1 keeps every weight on the device; 0 (free memory) or a budget in MiB streams the text
  // encoder's layers from host memory when the weights do not fit in it. The transformer always stays on the device.
  Ideogram4(const std::filesystem::path& transformer, const std::filesystem::path& text_encoder,
            const std::filesystem::path& vae, ggml_backend* backend, int64_t offload_budget_mib = 0);
  ~Ideogram4();
  Ideogram4(const Ideogram4&) = delete;
  Ideogram4& operator=(const Ideogram4&) = delete;

  // Throws std::invalid_argument for sizes or prompts the publisher rejects. cancel() throws to stop between steps.
  Ideogram4Output generate(const Ideogram4Request& request, const std::function<void()>& cancel = {},
                           const std::function<void(int)>& progress = {});

 private:
  struct Impl;
  std::unique_ptr<Impl> impl_;
};

}  // namespace vc::media

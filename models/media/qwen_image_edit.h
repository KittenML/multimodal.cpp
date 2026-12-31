#pragma once

// Qwen-Image-Edit 2511: Qwen2.5-VL reads the prompt and the pictures, the Qwen-Image VAE turns the pictures into latents,
// and a 60-block two-stream transformer draws the edited picture. Follows the publisher's diffusers
// QwenImageEditPlusPipeline.

#include "qwen_image_21_preprocess.h"

#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <functional>
#include <memory>
#include <optional>
#include <span>
#include <string>
#include <vector>

struct ggml_backend;

namespace vc::media {

struct QwenImageEditRequest {
  std::string prompt;
  std::optional<std::string> negative_prompt{" "};  // classifier-free guidance needs it and a scale above 1
  int width = 0, height = 0;                        // 0: 1024 x 1024 pixels in the shape of the last picture
  int steps = 40;
  float guidance_scale = 4.0f;  // the publisher's true_cfg_scale
  uint64_t seed = 0;
  std::span<const float> sigmas;  // before the scheduler's shift; empty: linspace(1, 1 / steps, steps)
  std::span<const QwenImage21Reference> references;  // RGBA of any size; the alpha channel is dropped
  std::span<const float> noise;                      // tests: replaces the seeded noise, [tokens][64]
  std::function<void(int, int)> step_done;           // completed steps (0: the first one starts) and total
};

struct QwenImageEditOutput {
  int width = 0, height = 0, steps = 0;
  std::vector<float> latents;  // [tokens][64], normalised
  std::vector<uint8_t> rgb;
};

// Tests and parity checks: the intermediate values of one request.
struct QwenImageEditTrace {
  std::vector<std::vector<float>> patches;        // [patches][1176] for each picture
  std::vector<std::vector<float>> vision;         // [tokens][3584] for each picture
  std::vector<std::vector<float>> prompt_embeds;  // [tokens][3584] for the prompt, then for the negative prompt
  std::vector<float> reference_latents;           // [tokens][64], all pictures
  std::vector<float> velocity;                    // the first step's guided prediction, [tokens][64]
};

struct QwenImageEditOptions {
  // NVIDIA: transformer blocks that do not fit wait in system memory and are copied in while they run (lent_blocks.h).
  bool lend_blocks = true;
  size_t budget_bytes = 0;  // what the model may take on the card; 0: what it finds free
};

// The publisher's sizes: 32-pixel steps around the area, in the picture's shape.
QwenImage21Extent qwen_image_edit_extent(QwenImage21Extent source, int64_t area);

// The publisher's schedule with its shift for the picture's size and its end at 0.02, then 0.
std::vector<float> qwen_image_edit_sigmas(std::span<const float> custom, int steps, int64_t tokens);

class QwenImageEdit {
 public:
  QwenImageEdit(const std::filesystem::path& transformer, const std::filesystem::path& text_encoder,
                const std::filesystem::path& vae, const std::filesystem::path& tokenizer, ggml_backend* backend,
                QwenImageEditOptions options = {});
  ~QwenImageEdit();
  QwenImageEdit(const QwenImageEdit&) = delete;
  QwenImageEdit& operator=(const QwenImageEdit&) = delete;

  // check_cancel throws to stop.
  QwenImageEditOutput generate(const QwenImageEditRequest& request, const std::function<void()>& check_cancel = {},
                               QwenImageEditTrace* trace = nullptr) const;

 private:
  struct Model;
  std::unique_ptr<Model> model_;
};

}  // namespace vc::media

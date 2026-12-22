#pragma once

#include <cstdint>
#include <filesystem>
#include <functional>
#include <memory>
#include <optional>
#include <span>
#include <stdexcept>
#include <string_view>
#include <vector>

namespace vc::media {

inline constexpr size_t kQwenImage21MaxLatentTokens = 16384;

struct QwenImage21Output {
  std::vector<uint8_t> rgba;
  std::vector<float> latents;
};

struct QwenImage21Extent {
  int width;
  int height;
};

struct QwenImage21Reference {
  QwenImage21Extent extent;
  std::vector<uint8_t> rgba;
};

// The edit model preserves the source aspect ratio at the requested reference area.
QwenImage21Extent qwen_image_21_reference_extent(QwenImage21Extent source, int output_resolution);

// The device cannot hold what a request needs. With streamed denoising blocks a request needs about 13 GB less.
class QwenImage21OutOfMemory : public std::runtime_error {
 public:
  using std::runtime_error::runtime_error;
};

class QwenImage21Pipeline {
 public:
  explicit QwenImage21Pipeline(const std::filesystem::path& checkpoint,
                               const std::filesystem::path& shared_checkpoint, int threads,
                               std::string_view device = "CPU", bool float_denoise_inputs = true,
                               bool cast_denoise_weights = false, bool discard_text_pages = false,
                               bool stream_edit_text = false, bool accelerator_vision = false,
                               bool stream_text_weights = false, bool cpu_blas = false,
                               bool stream_denoise_blocks = false, bool cache_edit_prefix = false,
                               bool transpose_attention_values = false, bool direct_vae_convolution = false,
                               bool bf16_denoise_gemm = false, bool flash_attention = false,
                               bool accelerator_text = false, bool float16_sums = false);
  ~QwenImage21Pipeline();

  // sigmas, before the resolution shift, replace the even schedule of `steps` steps.
  QwenImage21Output generate(std::string_view prompt, int width, int height, int steps, uint64_t seed,
                             const std::function<void()>& check_cancel, std::span<const float> noise = {},
                             std::span<const QwenImage21Reference> references = {}, int output_resolution = 1024,
                             std::optional<std::string_view> negative_prompt = {}, float guidance_scale = 1.0f,
                             std::span<const float> sigmas = {}) const;

 private:
  struct Model;
  std::unique_ptr<Model> model_;
};

}  // namespace vc::media

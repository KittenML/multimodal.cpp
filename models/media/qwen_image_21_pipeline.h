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

// What one request may ask for.
struct QwenImage21Limits {
  int side;               // of the picture
  int output_resolution;  // of the references of an edit, and of a picture without a size
  size_t latent_tokens;   // 16 x 16 pixels each, of the picture and its references together
  // true: 4096 prompt tokens besides the references' own. false: 512 for text to image, 4096 for an edit with its references.
  bool long_prompts;
};
// The publisher's code sets no limit. It recommends sizes up to 2752 x 1536 and 2048 x 2048, and takes ten references.
// 57344 latent tokens are ten references at 1024 x 1024 and a 2048 x 2048 picture; the largest requests need a 48 GB card.
inline constexpr QwenImage21Limits kQwenImage21FullLimits{2752, 2048, 57344, true};
inline constexpr QwenImage21Limits kQwenImage21BaseLimits{1024, 1024, 16384, false};

// The full limits apply where they have run: an NVIDIA GPU under Linux x86-64. Elsewhere a request that does not fit
// may get the process killed rather than return an error, so the base limits stay.
inline QwenImage21Limits qwen_image_21_limits(std::string_view device) {
#if defined(__linux__) && defined(__x86_64__) && !defined(__ANDROID__)
  if (device.starts_with("CUDA")) return kQwenImage21FullLimits;
#else
  (void)device;
#endif
  return kQwenImage21BaseLimits;
}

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
// The size of a picture that follows a reference: the same shape, no side above max_side, multiples of 32.
QwenImage21Extent qwen_image_21_output_extent(QwenImage21Extent reference, int max_side);

class QwenImage21PromptTooLong : public std::invalid_argument {
 public:
  QwenImage21PromptTooLong() : std::invalid_argument("Qwen Image prompt exceeds the token limit") {}
};

// The device cannot hold what a request needs. Each denoising block that is streamed instead of kept there saves about 0.4 GB.
class QwenImage21OutOfMemory : public std::runtime_error {
 public:
  using std::runtime_error::runtime_error;
};

// The text encoder's output for one request, computed while the model still works on an earlier one. Empty: not computed.
struct QwenImage21Prompt {
  std::vector<float> positive, negative;
};

// Host inputs shared by the pictures of one request. The prompt rows exclude the reference slots.
struct QwenImage21RepeatedInputs {
  std::vector<float> positive, negative, reference_latents;
  size_t phase_bytes = 0;  // of the accelerator's phase memory, held while the encoding picture denoised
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
                               bool accelerator_text = false, bool float16_sums = false, int spare_denoise_blocks = 0,
                               size_t resident_text_layers = 0, bool page_lock_text = false);
  ~QwenImage21Pipeline();

  static constexpr int kDenoiseBlocks = 32;
  bool shift_sigmas = true;  // false for a checkpoint whose scheduler has a fixed schedule (Turbo)
  // How many of the streamed denoising blocks the next requests stream; the others stay on the device until another call.
  // Streams all of them when the device has no room for that. Frees the memory kept from the last request. Returns the number.
  int stream_denoise_blocks(int count);
  // Another model is on the device, or has gone: the text encoder layers kept there go back, or may be kept again. From
  // another thread, also during generate().
  void share_device(bool shared);

  // sigmas, before the resolution shift (if shift_sigmas), replace the even schedule of `steps` steps; empty keeps it.
  // No setting has a default, so that a call that forgets a setting does not compile.
  QwenImage21Output generate(std::string_view prompt, int width, int height, int steps, uint64_t seed,
                             const std::function<void()>& check_cancel, std::span<const float> noise,
                             std::span<const QwenImage21Reference> references, int output_resolution,
                             std::optional<std::string_view> negative_prompt, float guidance_scale,
                             std::span<const float> sigmas, const QwenImage21Prompt& prepared,
                             const std::function<void(int)>& step_done = {},
                             // Optional clean VAE input before step_done, [64][height / 16][width / 16].
                             const std::function<void(std::span<const float>)>& preview = {},
                             QwenImage21RepeatedInputs* repeated = nullptr) const;

  // Encodes the prompts of a later request without references, from another thread while generate() runs. Returns an empty
  // result when the text encoder is not on the accelerator or there is too little free memory. shortcut: an edit waits for its
  // turn, because its vision graphs use the memory of the running request; give them their own when edits need more users.
  QwenImage21Prompt prepare(std::string_view prompt, std::optional<std::string_view> negative_prompt, float guidance_scale,
                            const std::function<void()>& check_cancel) const;

 private:
  struct Model;
  std::unique_ptr<Model> model_;
};

}  // namespace vc::media

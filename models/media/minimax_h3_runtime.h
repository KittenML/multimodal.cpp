#pragma once

#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <functional>
#include <memory>
#include <optional>
#include <span>
#include <string>
#include <vector>

namespace vc::media {

struct MiniMaxH3Image {
  size_t height;
  size_t width;
  std::vector<float> rgb;
};

struct MiniMaxH3ImageReference {
  size_t height;
  size_t width;
  std::vector<float> normalized_pixels;
  size_t vision_height;
  size_t vision_width;
  size_t prompt_offset;
  std::vector<float> vision_patches;
};

// Executes MiniMax-H3-Image's original safetensors through GGML. Token IDs are the
// publisher tokenizer's verbatim prompt encoding with no inserted special tokens.
class MiniMaxH3ImageRuntime {
 public:
  MiniMaxH3ImageRuntime(const std::filesystem::path& model, std::string backend, bool resident_activations = false,
                        // 50 = all of them, and layers of the text encoder in what is left of the device's memory
                        size_t resident_denoising_layers = 0, bool release_weight_pages = false,
                        bool pin_denoising_weights = false, int threads = 0, size_t prompt_cache_entries = 4,
                        // >= 0: keep as many denoising layers resident as fit (0 = free memory, else this many MiB)
                        // and stream the rest from pinned memory, double-buffered; overrides resident_denoising_layers.
                        int64_t offload_budget_mib = -1,
                        // One attention kernel per block where the backend has it, instead of a score tensor in memory.
                        bool fused_attention = false,
                        // What pack_weights() is expected to ask for first, so that the layers load once.
                        std::optional<bool> pack_weights = {});
  ~MiniMaxH3ImageRuntime();
  MiniMaxH3ImageRuntime(const MiniMaxH3ImageRuntime&) = delete;
  MiniMaxH3ImageRuntime& operator=(const MiniMaxH3ImageRuntime&) = delete;

  MiniMaxH3Image generate(std::span<const int32_t> tokens, size_t height, size_t width, uint64_t seed,
                          std::span<const float> initial_noise = {});
  MiniMaxH3Image edit(std::span<const int32_t> tokens, size_t height, size_t width, uint64_t seed,
                      std::span<const MiniMaxH3ImageReference> references);
  // BF16 denoising layers in 13 bits a value (packed_weights.h): true, false, or nothing for what suits the device. The images
  // are the same. Another choice than before loads the layers again. Without can_pack() only true is refused; weights of 8192
  // and more cannot be packed, which may first show while an image is made.
  bool can_pack() const noexcept;
  void pack_weights(std::optional<bool> choice);
  void on_step(std::function<void(int done, int steps)> report);  // called before the first denoising step and after each
  void request_cancel() noexcept;
  void clear_cancel() noexcept;
  // Whether another process has a model on the same device, or loads one: then no text layers stay there. From any thread.
  void share_device(bool shared);

 private:
  class Impl;
  std::unique_ptr<Impl> impl_;
};

}  // namespace vc::media

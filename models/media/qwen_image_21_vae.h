#pragma once

#include <filesystem>
#include <memory>

struct ggml_backend;
struct ggml_context;
struct ggml_tensor;

namespace vc::media {

class QwenImage21Vae {
 public:
  // stage_weights keeps the weights in page-locked host memory; acquire() then copies them to the device for one
  // encode or decode and frees them when the returned handle is released (low device memory).
  QwenImage21Vae(const std::filesystem::path& checkpoint, ggml_backend* backend, bool direct_convolution = false,
                 bool stage_weights = false);
  ~QwenImage21Vae();

  // Call before building a graph with encode/decode; hold the result until the graph has run. Empty when not staged.
  std::shared_ptr<void> acquire() const;

  // Decode an unnormalized [width, height, 64] latent to planar RGBA in [-1, 1].
  ggml_tensor* decode(ggml_context* context, ggml_tensor* latent) const;
  // Encode normalized RGBA as the unnormalized 64-channel posterior mode.
  ggml_tensor* encode(ggml_context* context, ggml_tensor* image) const;

 private:
  struct Storage;
  std::unique_ptr<Storage> storage_;
};

}  // namespace vc::media

#pragma once

#include <filesystem>
#include <functional>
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
  // `make_room` runs when the device has no room for the weights; they are then tried once more.
  std::shared_ptr<void> acquire(const std::function<void()>& make_room = {}) const;

  // Decode an unnormalized [width, height, 64] latent to planar RGBA in [-1, 1].
  ggml_tensor* decode(ggml_context* context, ggml_tensor* latent) const;
  // The same decoder in two parts. decode_base returns [4 width, 4 height, channels]; every later operation is local, so
  // decode_detail can run on any window of its rows: outputs at least kDetailHalo rows inside the window are exact.
  static constexpr int kBaseScale = 4, kDetailScale = 4;
  static constexpr int kDetailHalo = 12;  // from 3x3 convolutions: 6 at 4x, 1 + 6 at 8x, 1 + 6 + 1 at 16x
  ggml_tensor* decode_base(ggml_context* context, ggml_tensor* latent) const;
  ggml_tensor* decode_detail(ggml_context* context, ggml_tensor* hidden) const;
  // Encode normalized RGBA as the unnormalized 64-channel posterior mode.
  ggml_tensor* encode(ggml_context* context, ggml_tensor* image) const;

 private:
  struct Storage;
  std::unique_ptr<Storage> storage_;
};

}  // namespace vc::media

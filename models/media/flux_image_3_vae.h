#pragma once

#include <filesystem>
#include <memory>

struct ggml_backend;
struct ggml_context;
struct ggml_tensor;
struct ggml_cgraph;

namespace vc::media {

// Whether the decoder keeps its feature maps in 16 bits on this Radeon card, which halves its working memory.
bool vae_has_radeon_maps(ggml_backend* backend);

class FluxImage3Vae {
 public:
  // fused: the kernels of dit_ops.h in the direct convolution paths; the backend must have them.
  // decoder_only: leave the encoder's weights in the file; encode() then fails.
  FluxImage3Vae(const std::filesystem::path& checkpoint, ggml_backend* backend, bool direct_decode, bool direct_encode = false,
                bool fused = false, bool decoder_only = false);
  ~FluxImage3Vae();
  FluxImage3Vae(const FluxImage3Vae&) = delete;
  FluxImage3Vae& operator=(const FluxImage3Vae&) = delete;

  // The encoder returns 64 posterior channels in [width, height, channels] order.
  // The decoder takes 32 latent channels after unpacking and denormalization.
  // With graph, each 16-bit weight is widened to FP32 right before its op, so one FP32 copy is alive at a time.
  ggml_tensor* encode(ggml_context* context, ggml_tensor* pixels, ggml_cgraph* graph = nullptr) const;
  ggml_tensor* decode(ggml_context* context, ggml_tensor* latent, ggml_cgraph* graph = nullptr) const;
  // Whether convolutions may add up in F16 in graphs built from now on (the default where the GPU is faster so).
  void float16_sums(bool on);

 private:
  struct Storage;
  std::unique_ptr<Storage> storage_;
  bool direct_decode_;
  bool direct_encode_;
  bool fused_;
};

}  // namespace vc::media

#pragma once

#include "flux_image_3_pipeline.h"
#include "qwen_image_21_preprocess.h"

#include <cstdint>
#include <filesystem>
#include <functional>
#include <future>
#include <memory>
#include <span>
#include <string_view>
#include <vector>

struct ggml_backend;

// FLUX.2 [klein] 4B (distilled): text to image, editing with any number of reference images and inpainting, following
// the publisher's diffusers Flux2KleinPipeline and Flux2KleinInpaintPipeline.
namespace vc::media {

class QwenImageTokenizer;

struct Flux2KleinOptions {
  bool stream_text = false;  // text weights stay on text_backend (the host) and stream to backend layer by layer
  bool pin_text_weights = false;
  bool text_float32 = false;
  bool direct_vae_decode = true;  // convolutions without the im2col copy
  bool direct_vae_encode = true;
  bool float16_sums = true;  // denoiser attention with short F16 tensor-core sums where faster (fast_f16_sums.h)
  bool fused_kernels = true;  // CUDA: the kernels of tools/ggml_cuda_dit_ops.patch, if ggml has them; not FP32 weights
  std::vector<int> text_layers{9, 18, 27};  // the publisher's text_encoder_out_layers
  // Denoiser blocks may wait in system memory when the card is short, and are copied in while it runs (lent_blocks.h;
  // NVIDIA). A run that fits is the same. Off for --offload none.
  bool lend_blocks = true;
  size_t budget_bytes = 0;  // --offload SIZE: what the model may take on the card; 0: what it finds free
  bool told = false;        // the note that this run is slower has been printed
  // FluxImage3Text::read_tokenizer() of the text encoder, already begun on another thread. Without it, it is read here.
  std::shared_future<std::shared_ptr<const QwenImageTokenizer>> tokenizer;
};

struct Flux2KleinRequest {
  std::string_view prompt;
  int width = 0, height = 0;  // 0: the first reference's size after preprocessing, else 1024
  int steps = 4;
  uint64_t seed = 0;
  std::span<const float> sigmas;  // the publisher's `sigmas`: replaces the linear schedule before its shift
  int max_sequence_length = 512;
  std::span<const QwenImage21Reference> references;  // RGBA of any size
  std::span<const float> noise;                      // tests: replaces the seeded noise, [tokens][128]
  // Inpainting: the first reference is the picture to repaint, the others are shown to the model. The mask is grey
  // (255: repaint), the size of the first reference (repaint_marks).
  const QwenImage21Reference* mask = nullptr;
  double strength = 0.8;  // of the schedule, with a mask
  std::function<void(int, int)> step_done;  // completed steps (0: the first one starts) and total, excluding steps skipped for inpainting
  // Text to image only. The unpacked latent and its dimensions, before step_done.
  std::function<void(std::span<const float>, QwenImage21Extent)> preview;
};

struct Flux2KleinOutput {
  int width, height, steps;
  std::vector<float> latents;  // [tokens][128], normalised
  std::vector<uint8_t> rgb;
};

// The publisher's schedule: `custom` (or linspace(1, 1 / steps, steps)) shifted for the image size, then 0.
std::vector<float> flux2_klein_sigmas(std::span<const float> custom, int steps, int64_t image_tokens);
// The publisher's preprocessing of a picture: Lanczos down to 1 MP when larger, then sides that are multiples of 16, by
// a centre crop for a reference, and by stretching for the picture that an inpainting repaints.
QwenImage21Reference flux2_klein_reference(const QwenImage21Reference& image, bool stretch = false);
// What an inpainting works on at width x height; `mask` is grey (255: repaint) and has the picture's size. At the size of
// `reference` (the picture preprocessed by stretching) that is the publisher's: the whole picture and mask stretched, and
// `picture` stays empty because the reference is it. At another size both are cropped around their centre to its shape.
struct Flux2KleinRepaint {
  QwenImage21Reference picture;
  std::vector<uint8_t> mask;  // one byte a pixel, 0 or 255
};
Flux2KleinRepaint flux2_klein_repaint(const QwenImage21Reference& picture, QwenImage21Extent reference,
                                      const QwenImage21Reference& mask, int width, int height);
// Whether a reference of this size is taken: sides of at least 64, an aspect ratio of at most 8.
bool flux2_klein_reference_size_ok(int width, int height);
constexpr const char* kFlux2KleinReferenceRule = "a FLUX.2 reference needs sides of at least 64 and an aspect ratio of at most 8";
// The output size when none is given: the preprocessed first reference's, scaled down to at most 2048 a side.
QwenImage21Extent flux2_klein_default_size(QwenImage21Extent reference);

class Flux2Klein {
 public:
  Flux2Klein(const std::filesystem::path& diffusion, const std::filesystem::path& text, const std::filesystem::path& vae,
             ggml_backend* backend, ggml_backend* text_backend, Flux2KleinOptions options = {});
  ~Flux2Klein();

  Flux2KleinOutput generate(const Flux2KleinRequest& request, const std::function<void()>& check_cancel = {}) const;

 private:
  struct Model;
  std::unique_ptr<Model> model_;
};

}  // namespace vc::media

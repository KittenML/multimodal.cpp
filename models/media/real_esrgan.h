#pragma once

// Real-ESRGAN (https://github.com/xinntao/Real-ESRGAN, BSD-3-Clause): RRDBNet and SRVGGNetCompact on ggml, with the
// image processing of the publisher's inference_realesrgan.py.

#include <cstdint>
#include <functional>
#include <memory>
#include <string>
#include <vector>

namespace vc::media {

// Pixels as OpenCV reads them with IMREAD_UNCHANGED, but in RGB order: grey (1 channel), RGB (3) or RGBA (4), 8 or 16
// bits a value, rows packed.
struct SrImage {
  int width = 0, height = 0, channels = 3;
  bool deep = false;           // 16 bits a value, in the machine's byte order
  std::vector<uint8_t> bytes;  // width * height * channels values
};

// The options of the publisher's script.
struct SrOptions {
  int tile = 0, tile_pad = 10, pre_pad = 0;
  double outscale = 0;           // 0: the network's own scale
  bool alpha_network = true;     // --alpha_upsampler realesrgan; else its resize to bilinear
  float denoise_strength = 0.5f;  // realesr-general-x4v3 only
  int repeats = 1;               // the network again on its own result, as sd.cpp's --upscale-repeats
};

class RealEsrgan {
 public:
  // `denoise_model` is realesr-general-wdn-x4v3 for realesr-general-x4v3, else empty. Device "CPU", "CUDA0", ...
  RealEsrgan(const std::string& model, const std::string& denoise_model, const std::string& device, int threads);
  ~RealEsrgan();
  RealEsrgan(const RealEsrgan&) = delete;
  RealEsrgan& operator=(const RealEsrgan&) = delete;

  int scale() const;               // 2 or 4
  bool denoises() const;           // denoise_strength is used
  std::string description() const;  // architecture, precision and kernels
  // Throws std::invalid_argument for options the publisher's script would fail on, std::runtime_error otherwise.
  // `cancelled` is asked between the parts of a long run; a true answer throws.
  SrImage upscale(const SrImage& input, const SrOptions& options, const std::function<bool()>& cancelled = {});

 private:
  SrImage pass(const SrImage& input, const SrOptions& options, const std::function<bool()>& cancelled);
  struct Impl;
  std::unique_ptr<Impl> impl_;
};

// OpenCV's resize with INTER_LANCZOS4 (`lanczos`) or INTER_LINEAR, for 8- and 16-bit images and FP32 planes.
SrImage sr_resize(const SrImage& input, int width, int height);
std::vector<float> sr_resize_linear(const std::vector<float>& plane, int width, int height, int out_width, int out_height);

}  // namespace vc::media

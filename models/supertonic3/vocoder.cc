#include "vocoder.h"

#include <ggml.h>

#include <array>
#include <cstdint>
#include <stdexcept>
#include <string>

namespace mm_supertonic3 {
namespace {

constexpr int64_t kLatent = 24;
constexpr int64_t kCompression = 6;
constexpr int64_t kWidth = 512;
constexpr int64_t kHidden = 2048;
constexpr int64_t kHop = 512;
constexpr std::array kDilation{1, 2, 4, 1, 2, 4, 1, 1, 1, 1};

class Decoder {
 public:
  Decoder(ggml_context* graph, const WeightMap& weights) : graph_(graph), weights_(weights) {}

  ggml_tensor* build(ggml_tensor* latent) const {
    auto* unpacked = ggml_reshape_3d(graph_, latent, kCompression, kLatent, latent->ne[1]);
    auto* unpacked_frames = ggml_cont(graph_, ggml_transpose(graph_, unpacked));
    auto* frames = ggml_reshape_2d(graph_, unpacked_frames, kLatent, latent->ne[1] * kCompression);
    frames = ggml_div(graph_, frames, ggml_repeat(graph_, weight("tts.ttl.normalizer.scale", 1), frames));
    frames = ggml_add(graph_, ggml_mul(graph_, frames, channel("tts.ae.latent_std", kLatent)),
                      channel("tts.ae.latent_mean", kLatent));
    auto* x = convolve(frames, "onnx::Conv_1441", "onnx::Conv_1442", 7, kWidth);

    for (std::size_t layer = 0; layer < kDilation.size(); ++layer) {
      const auto prefix = "tts.ae.decoder.convnext." + std::to_string(layer);
      auto* branch = depthwise(x, prefix, kDilation[layer]);
      branch = ggml_norm(graph_, branch, 1e-6f);
      branch = ggml_add(graph_, ggml_mul(graph_, branch, channel(prefix + ".norm.norm.weight", kWidth)),
                        channel(prefix + ".norm.norm.bias", kWidth));
      branch = ggml_add(graph_, linear(branch, prefix + ".pwconv1.weight", kHidden),
                        channel(prefix + ".pwconv1.bias", kHidden));
      branch = ggml_gelu_erf(graph_, branch);
      x = finish_block(x, branch, prefix);
    }

    const std::string norm = "tts.ae.decoder.final_norm.norm";
    auto* stddev = ggml_sqrt(graph_, ggml_scale_bias(graph_, channel(norm + ".running_var", kWidth), 1, 1e-5f));
    auto* inverse = ggml_div(graph_, channel(norm + ".weight", kWidth), stddev);
    x = ggml_sub(graph_, x, ggml_repeat(graph_, channel(norm + ".running_mean", kWidth), x));
    x = ggml_add(graph_, ggml_mul(graph_, x, inverse), channel(norm + ".bias", kWidth));
    x = convolve(x, "tts.ae.decoder.head.layer1.net.weight", "tts.ae.decoder.head.layer1.net.bias", 3, kHidden);
    auto* positive = ggml_relu(graph_, x);
    auto* negative = ggml_sub(graph_, x, positive);
    x = ggml_add(graph_, positive, ggml_mul(graph_, negative, channel("onnx::PRelu_1506", 1)));
    x = linear(x, "tts.ae.decoder.head.layer2.weight", kHop);
    return ggml_reshape_1d(graph_, x, ggml_nelements(x));
  }

 private:
  ggml_tensor* weight(const std::string& name, int64_t width, int64_t height = 1, int64_t depth = 1) const {
    const auto entry = weights_.find(name);
    if (entry == weights_.end() || !entry->second || entry->second->type != GGML_TYPE_F32 ||
        entry->second->ne[0] != width || entry->second->ne[1] != height ||
        entry->second->ne[2] != depth || entry->second->ne[3] != 1) {
      throw std::runtime_error("invalid Supertonic 3 vocoder weight " + name);
    }
    return entry->second;
  }

  ggml_tensor* channel(const std::string& name, int64_t width) const {
    if (name == "tts.ae.latent_mean" || name == "tts.ae.latent_std" || name.ends_with(".gamma")) {
      return ggml_reshape_1d(graph_, weight(name, 1, width), width);
    }
    return weight(name, width);
  }

  ggml_tensor* left_edge(ggml_tensor* x, int padding) const {
    auto* first_frame = ggml_view_1d(graph_, x, x->ne[0], 0);
    auto* repeated = ggml_repeat_4d(graph_, first_frame, x->ne[0], padding, 1, 1);
    return ggml_concat(graph_, repeated, x, 1);
  }

  ggml_tensor* linear(ggml_tensor* x, const std::string& name, int64_t output) const {
    auto* matrix = ggml_reshape_2d(graph_, weight(name, 1, x->ne[0], output), x->ne[0], output);
    return ggml_mul_mat(graph_, matrix, x);
  }

  ggml_tensor* convolve(ggml_tensor* x, const std::string& kernel_name, const std::string& bias_name,
                       int taps, int64_t output) const {
    const auto width = x->ne[0];
    auto* pad = left_edge(x, taps - 1);
    auto* time_major = ggml_cont(graph_, ggml_transpose(graph_, pad));
    auto* kernel = weight(kernel_name, taps, width, output);
    auto* columns = ggml_im2col(graph_, kernel, time_major, 1, 0, 0, 0, 1, 0, false, GGML_TYPE_F32);
    auto* matrix = ggml_reshape_2d(graph_, kernel, width * taps, output);
    return ggml_add(graph_, ggml_mul_mat(graph_, matrix, columns), channel(bias_name, output));
  }

  ggml_tensor* depthwise(ggml_tensor* x, const std::string& prefix, int dilation) const {
    constexpr int taps = 7;
    auto* pad = left_edge(x, (taps - 1) * dilation);
    auto* kernel = weight(prefix + ".dwconv.net.weight", taps, 1, kWidth);
    auto* channels = ggml_cont(graph_, ggml_transpose(graph_, ggml_reshape_2d(graph_, kernel, taps, kWidth)));
    auto* y = ggml_repeat(graph_, channel(prefix + ".dwconv.net.bias", kWidth), x);
    for (int tap = 0; tap < taps; ++tap) {
      auto* tap_weights = ggml_view_1d(graph_, channels, kWidth, tap * channels->nb[1]);
      auto* samples = ggml_view_2d(graph_, pad, kWidth, x->ne[1], pad->nb[1], tap * dilation * pad->nb[1]);
      y = ggml_add(graph_, y, ggml_mul(graph_, samples, tap_weights));
    }
    return y;
  }

  ggml_tensor* finish_block(ggml_tensor* residual, ggml_tensor* x, const std::string& prefix) const {
    x = ggml_add(graph_, linear(x, prefix + ".pwconv2.weight", kWidth), channel(prefix + ".pwconv2.bias", kWidth));
    return ggml_add(graph_, residual, ggml_mul(graph_, x, channel(prefix + ".gamma", kWidth)));
  }

  ggml_context* graph_;
  const WeightMap& weights_;
};

}  // namespace

ggml_tensor* build_vocoder(ggml_context* graph, const WeightMap& weights, ggml_tensor* latent) {
  if (!latent || latent->type != GGML_TYPE_F32 || latent->ne[0] != kLatent * kCompression ||
      latent->ne[1] < 1 || latent->ne[2] != 1 || latent->ne[3] != 1 || !ggml_is_contiguous(latent)) {
    throw std::invalid_argument("Supertonic 3 vocoder expects contiguous float32 latent frames with 144 channels");
  }
  return Decoder(graph, weights).build(latent);
}

}  // namespace mm_supertonic3

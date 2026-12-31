// The publisher's AutoencoderKLQwenImage on a single picture. Its causal 3D convolutions see zeros before the first
// frame, so only their last slice over time acts on a picture and the converter keeps only that one; the convolutions
// over time of the resampling blocks do not run on a first frame at all.
#include "qwen_image_edit_parts.h"

#include <algorithm>
#include <cmath>

namespace vc::media::edit {
namespace {

constexpr int64_t kLatent = 16;
// Queries of the middle block's attention that are scored at once: keys x this many floats of memory.
constexpr int64_t kQueries = 4096;

std::vector<std::string> names() {
  std::vector<std::string> result;
  const auto pair = [&](const std::string& name) { result.insert(result.end(), {name + ".weight", name + ".bias"}); };
  const auto residual = [&](const std::string& name, bool shortcut) {
    result.insert(result.end(), {name + ".norm1.gamma", name + ".norm2.gamma"});
    pair(name + ".conv1"), pair(name + ".conv2");
    if (shortcut) pair(name + ".conv_shortcut");
  };
  const auto middle = [&](const std::string& name) {
    residual(name + ".resnets.0", false), residual(name + ".resnets.1", false);
    result.push_back(name + ".attentions.0.norm.gamma");
    pair(name + ".attentions.0.to_qkv"), pair(name + ".attentions.0.proj");
  };
  for (const auto* name : {"quant_conv", "post_quant_conv", "encoder.conv_in", "encoder.conv_out", "decoder.conv_in",
                           "decoder.conv_out"})
    pair(name);
  result.insert(result.end(), {"encoder.norm_out.gamma", "decoder.norm_out.gamma"});
  middle("encoder.mid_block"), middle("decoder.mid_block");
  // Encoder blocks: two residual blocks per level, a downsampler between levels; 96, 192 and 384 widen at 3 and 6.
  for (int i = 0; i <= 10; ++i) {
    const auto name = "encoder.down_blocks." + std::to_string(i);
    if (i == 2 || i == 5 || i == 8) pair(name + ".resample.1");
    else residual(name, i == 3 || i == 6);
  }
  for (int level = 0; level < 4; ++level) {
    const auto name = "decoder.up_blocks." + std::to_string(level);
    for (int i = 0; i < 3; ++i) residual(name + ".resnets." + std::to_string(i), level == 1 && i == 0);
    if (level < 3) pair(name + ".upsamplers.0.resample.1");
  }
  return result;
}

}  // namespace

// Feature maps are [width, height, channels].
struct Vae::Builder {
  const Vae& vae;
  Graph& g;
  ggml_context* c;

  ggml_tensor* convolution(ggml_tensor* x, const std::string& name, int stride = 1) const {
    auto* kernel = vae.at(name + ".weight");
    auto* bias = vae.at(name + ".bias");
    const int padding = stride == 1 ? int(kernel->ne[0] / 2) : 0;
    auto* out = ggml_conv_2d_direct(c, kernel, x, stride, stride, padding, padding, 1, 1);
    // Without this, CUDA multiplies FP32 kernels as FP16 (tools/ggml_cuda_conv2d_f32.patch).
    if (kernel->type == GGML_TYPE_F32) out->op_params[7] = GGML_PREC_F32;
    return ggml_add(c, out, ggml_reshape_3d(c, bias, 1, 1, bias->ne[0]));
  }

  // Each pixel's channels divided by their root mean square, then scaled per channel.
  ggml_tensor* normalize(ggml_tensor* x, const std::string& name) const {
    auto* first = ggml_cont(c, ggml_permute(c, x, 1, 2, 0, 3));  // [channels, width, height]
    auto* scaled = ggml_mul(c, ggml_rms_norm(c, first, 1e-24f), vae.at(name + ".gamma"));
    return ggml_cont(c, ggml_permute(c, scaled, 2, 0, 1, 3));
  }

  ggml_tensor* residual(ggml_tensor* x, const std::string& name) const {
    auto* h = convolution(ggml_silu(c, normalize(x, name + ".norm1")), name + ".conv1");
    h = convolution(ggml_silu(c, normalize(h, name + ".norm2")), name + ".conv2");
    auto* skip = x->ne[2] == h->ne[2] ? x : convolution(x, name + ".conv_shortcut");
    return ggml_add(c, h, skip);
  }

  // Single-head attention over the pixels.
  ggml_tensor* attention(ggml_tensor* x, const std::string& name) const {
    const int64_t width = x->ne[0], height = x->ne[1], channels = x->ne[2], pixels = width * height;
    auto* qkv = convolution(normalize(x, name + ".norm"), name + ".to_qkv");
    qkv = ggml_cont(c, ggml_permute(c, qkv, 1, 2, 0, 3));
    qkv = ggml_reshape_2d(c, qkv, 3 * channels, pixels);
    const auto part = [&](int i) {
      return ggml_cont(c, ggml_view_2d(c, qkv, channels, pixels, qkv->nb[1], size_t(i) * channels * qkv->nb[0]));
    };
    auto* query = part(0);
    auto* key = part(1);
    auto* values = ggml_cont(c, ggml_transpose(c, part(2)));  // [pixels, channels]
    ggml_tensor* out = nullptr;
    for (int64_t from = 0; from < pixels; from += kQueries) {
      const auto count = std::min(kQueries, pixels - from);
      auto* some = ggml_view_2d(c, query, channels, count, query->nb[1], size_t(from) * query->nb[1]);
      auto* probability = ggml_soft_max_ext(c, ggml_mul_mat(c, key, some), nullptr, 1.0f / std::sqrt(float(channels)), 0.0f);
      auto* attended = ggml_mul_mat(c, values, probability);  // [channels, count]
      out = out ? ggml_concat(c, out, attended, 1) : attended;
    }
    auto* spatial = ggml_cont(c, ggml_permute(c, ggml_reshape_3d(c, out, channels, width, height), 2, 0, 1, 3));
    return ggml_add(c, x, convolution(spatial, name + ".proj"));
  }

  ggml_tensor* middle(ggml_tensor* x, const std::string& name) const {
    x = residual(x, name + ".resnets.0");
    x = attention(x, name + ".attentions.0");
    return residual(x, name + ".resnets.1");
  }

  ggml_tensor* encode(ggml_tensor* x) const {
    x = convolution(x, "encoder.conv_in");
    for (int i = 0; i <= 10; ++i) {
      const auto name = "encoder.down_blocks." + std::to_string(i);
      if (i == 2 || i == 5 || i == 8) x = convolution(ggml_pad(c, x, 1, 1, 0, 0), name + ".resample.1", 2);
      else x = residual(x, name);
    }
    x = middle(x, "encoder.mid_block");
    x = convolution(ggml_silu(c, normalize(x, "encoder.norm_out")), "encoder.conv_out");
    x = convolution(x, "quant_conv");
    return ggml_view_3d(c, x, x->ne[0], x->ne[1], kLatent, x->nb[1], x->nb[2], 0);  // the posterior's mean
  }

  ggml_tensor* decode(ggml_tensor* x) const {
    x = convolution(convolution(x, "post_quant_conv"), "decoder.conv_in");
    x = middle(x, "decoder.mid_block");
    for (int level = 0; level < 4; ++level) {
      const auto name = "decoder.up_blocks." + std::to_string(level);
      for (int i = 0; i < 3; ++i) x = residual(x, name + ".resnets." + std::to_string(i));
      if (level < 3)
        x = convolution(ggml_upscale(c, x, 2, GGML_SCALE_MODE_NEAREST), name + ".upsamplers.0.resample.1");
    }
    x = convolution(ggml_silu(c, normalize(x, "decoder.norm_out")), "decoder.conv_out");
    return ggml_clamp(c, x, -1.0f, 1.0f);
  }
};

Vae::Vae(const std::filesystem::path& file, ggml_backend* backend) : weights_(file, backend) {
  for (const auto& name : names()) tensors_.emplace_back(name, weights_.at(name));
  std::sort(tensors_.begin(), tensors_.end());
  weights_.load();
}

ggml_tensor* Vae::at(const std::string& name) const {
  const auto found = std::lower_bound(tensors_.begin(), tensors_.end(), name,
                                      [](const auto& entry, const std::string& key) { return entry.first < key; });
  if (found == tensors_.end() || found->first != name) throw std::logic_error("unlisted Qwen Image VAE weight: " + name);
  return found->second;
}

std::vector<float> Vae::encode(Device& device, const std::vector<float>& picture, int width, int height) {
  Graph g;
  auto* input = g.input(GGML_TYPE_F32, width, height, 3);
  const Builder builder{*this, g, g.c()};
  auto* output = g.output(ggml_cont(g.c(), builder.encode(input)));
  if (!device.allocate(g.graph)) throw std::runtime_error("Qwen Image VAE encoder does not fit on the device");
  set(input, picture.data());
  device.compute(g.graph);
  return get(output);
}

std::vector<float> Vae::decode(Device& device, const std::vector<float>& latent, int width, int height) {
  Graph g;
  auto* input = g.input(GGML_TYPE_F32, width / 8, height / 8, kLatent);
  const Builder builder{*this, g, g.c()};
  auto* output = g.output(builder.decode(input));
  if (!device.allocate(g.graph)) throw std::runtime_error("Qwen Image VAE decoder does not fit on the device");
  set(input, latent.data());
  device.compute(g.graph);
  return get(output);
}

}  // namespace vc::media::edit

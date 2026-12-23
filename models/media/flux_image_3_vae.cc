#include "flux_image_3_vae.h"

#include "cpu_gemm.h"
#include "fast_f16_sums.h"
#include "minimax_h3_weights.h"

#include <ggml-backend.h>

#include <cmath>
#include <map>
#include <stdexcept>
#include <string>

namespace vc::media {
namespace {

using Tensors = std::map<std::string, ggml_tensor*>;

class VaeGraph {
 public:
  VaeGraph(ggml_context* context, const Tensors& weights, bool direct_convolution, bool float16_sums, ggml_cgraph* graph)
      : context_(context), weights_(weights), direct_convolution_(direct_convolution), float16_sums_(float16_sums), graph_(graph) {}

  ggml_tensor* encode(ggml_tensor* pixels) const {
    auto* hidden = convolution(pixels, "encoder.conv_in");
    for (int level = 0; level < 4; ++level) {
      const auto block = "encoder.down_blocks." + std::to_string(level);
      for (int layer = 0; layer < 2; ++layer)
        hidden = residual(hidden, block + ".resnets." + std::to_string(layer));
      if (level < 3)
        hidden = convolution(ggml_pad(context_, hidden, 1, 1, 0, 0), block + ".downsamplers.0.conv", 2);
    }
    hidden = middle(hidden, "encoder");
    return convolution(output(hidden, "encoder"), "quant_conv");
  }

  ggml_tensor* decode(ggml_tensor* latent) const {
    auto* hidden = convolution(convolution(latent, "post_quant_conv"), "decoder.conv_in");
    hidden = middle(hidden, "decoder");
    for (int level = 0; level < 4; ++level) {
      const auto block = "decoder.up_blocks." + std::to_string(level);
      for (int layer = 0; layer < 3; ++layer)
        hidden = residual(hidden, block + ".resnets." + std::to_string(layer));
      if (level < 3)
        hidden = convolution(ggml_upscale(context_, hidden, 2, GGML_SCALE_MODE_NEAREST), block + ".upsamplers.0.conv");
    }
    return output(hidden, "decoder");
  }

 private:
  ggml_tensor* channels_first(ggml_tensor* tensor) const {
    return ggml_cont(context_, ggml_permute(context_, tensor, 1, 2, 0, 3));
  }

  ggml_tensor* spatial_first(ggml_tensor* tensor) const {
    return ggml_cont(context_, ggml_permute(context_, tensor, 2, 0, 1, 3));
  }

  ggml_tensor* activated(ggml_tensor* input, const std::string& name) const {
    if (cpu_gemm_reads(weights_.at(name + ".weight"))) return fused_norm(input, name, true);
    return ggml_silu(context_, normalize(input, name));
  }

  ggml_tensor* fused_norm(ggml_tensor* input, const std::string& name, bool silu) const {
    return cpu_group_norm(context_, input, 32, weights_.at(name + ".weight"), weights_.at(name + ".bias"), silu);
  }

  ggml_tensor* normalize(ggml_tensor* input, const std::string& name) const {
    if (cpu_gemm_reads(weights_.at(name + ".weight"))) return fused_norm(input, name, false);
    if (direct_convolution_) {  // GPU ops broadcast per channel: same values without two transposed copies
      const auto channels = [&](const char* suffix) {
        return ggml_reshape_3d(context_, weights_.at(name + suffix), 1, 1, input->ne[2]);
      };
      auto* norm = ggml_mul(context_, ggml_group_norm(context_, input, 32, 1e-6f), channels(".weight"));
      return ggml_add(context_, norm, channels(".bias"));
    }
    auto* norm = channels_first(ggml_group_norm(context_, input, 32, 1e-6f));
    return spatial_first(ggml_add(context_, ggml_mul(context_, norm, weights_.at(name + ".weight")),
                                  weights_.at(name + ".bias")));
  }

  ggml_tensor* widen(ggml_tensor* weight, ggml_tensor* input) const {
    if (weight->type == GGML_TYPE_F32) return weight;
    if (graph_) ggml_build_forward_expand(graph_, input);  // schedule the cast after the op's input, not up front
    return ggml_cast(context_, weight, GGML_TYPE_F32);
  }

  ggml_tensor* convolution(ggml_tensor* input, const std::string& name, int stride = 1) const {
    auto* stored = weights_.at(name + ".weight");
    const int padding = stride == 1 ? stored->ne[0] / 2 : 0;
    if (cpu_gemm_reads(stored))
      return cpu_conv_2d(context_, cpu_gemm_kernel(), stored, weights_.at(name + ".bias"), input, stride, padding);
    auto* kernel = widen(stored, input);
    if (direct_convolution_) {
      auto* result = ggml_conv_2d_direct(context_, kernel, input, stride, stride, padding, padding, 1, 1);
      if (float16_sums_) allow_float16_sums(result);
      auto* bias = ggml_reshape_3d(context_, weights_.at(name + ".bias"), 1, 1, kernel->ne[3]);
      return ggml_add(context_, result, bias);
    }
    auto* columns = ggml_im2col(context_, kernel, input, stride, stride, padding, padding, 1, 1, true, GGML_TYPE_F32);
    auto* matrix = ggml_reshape_2d(context_, kernel, kernel->ne[0] * kernel->ne[1] * kernel->ne[2], kernel->ne[3]);
    auto* result = ggml_mul_mat(context_, matrix, ggml_reshape_2d(context_, columns, columns->ne[0], columns->ne[1] * columns->ne[2]));
    result = ggml_add(context_, result, weights_.at(name + ".bias"));
    return spatial_first(ggml_reshape_3d(context_, result, kernel->ne[3], columns->ne[1], columns->ne[2]));
  }

  ggml_tensor* residual(ggml_tensor* input, const std::string& name) const {
    auto* hidden = convolution(activated(input, name + ".norm1"), name + ".conv1");
    hidden = convolution(activated(hidden, name + ".norm2"), name + ".conv2");
    auto* shortcut = hidden->ne[2] == input->ne[2] ? input : convolution(input, name + ".conv_shortcut");
    return ggml_add(context_, hidden, shortcut);
  }

  ggml_tensor* projection(ggml_tensor* rows, const std::string& name) const {
    auto* result = ggml_mul_mat(context_, widen(weights_.at(name + ".weight"), rows), rows);
    return ggml_add(context_, result, weights_.at(name + ".bias"));
  }

  ggml_tensor* attention(ggml_tensor* input, const std::string& name) const {
    const auto width = input->ne[0];
    const auto height = input->ne[1];
    const auto channels = input->ne[2];
    auto* rows = channels_first(normalize(input, name + ".group_norm"));
    rows = ggml_reshape_2d(context_, rows, channels, width * height);
    auto* query = projection(rows, name + ".to_q");
    auto* key = projection(rows, name + ".to_k");
    auto* value = projection(rows, name + ".to_v");
    auto* scores = ggml_mul_mat(context_, key, query);
    auto* probabilities = ggml_soft_max_ext(context_, scores, nullptr, 1.0f / std::sqrt(float(channels)), 0.0f);
    auto* attended = ggml_mul_mat(context_, ggml_cont(context_, ggml_transpose(context_, value)), probabilities);
    auto* projected = projection(attended, name + ".to_out.0");
    return ggml_add(context_, input, spatial_first(ggml_reshape_3d(context_, projected, channels, width, height)));
  }

  ggml_tensor* middle(ggml_tensor* input, const std::string& module) const {
    const auto name = module + ".mid_block";
    auto* hidden = residual(input, name + ".resnets.0");
    hidden = attention(hidden, name + ".attentions.0");
    return residual(hidden, name + ".resnets.1");
  }

  ggml_tensor* output(ggml_tensor* hidden, const std::string& module) const {
    return convolution(activated(hidden, module + ".conv_norm_out"), module + ".conv_out");
  }

  ggml_context* context_;
  const Tensors& weights_;
  bool direct_convolution_;
  bool float16_sums_;
  ggml_cgraph* graph_;
};

}  // namespace

struct FluxImage3Vae::Storage {
  std::unique_ptr<ggml_context, decltype(&ggml_free)> context{
      ggml_init({256 * ggml_tensor_overhead(), nullptr, true}), &ggml_free};
  std::unique_ptr<ggml_backend_buffer, decltype(&ggml_backend_buffer_free)> buffer{nullptr, &ggml_backend_buffer_free};
  Tensors weights;
  bool float16_sums = false;
};

FluxImage3Vae::FluxImage3Vae(const std::filesystem::path& checkpoint, ggml_backend* backend, bool direct_decode, bool direct_encode)
    : storage_(std::make_unique<Storage>()), direct_decode_(direct_decode), direct_encode_(direct_encode) {
  storage_->float16_sums = has_fast_f16_sums(backend);
  MiniMaxH3Weights checkpoint_weights(checkpoint);
  if (!storage_->context) throw std::runtime_error("FLUX VAE tensor context allocation failed");
  const auto add = [&](const std::string& name) {
    for (const char* suffix : {".weight", ".bias"}) {
      auto key = name + suffix;
      // 16-bit kernels stay 16-bit on the device and widen to FP32 inside each op (exact, half the memory)
      const auto& source = checkpoint_weights.at(key);
      const bool narrow = source.dimensions >= 2 && (source.type == GGML_TYPE_F16 || source.type == GGML_TYPE_BF16);
      storage_->weights.emplace(key, checkpoint_weights.tensor(storage_->context.get(), key, narrow ? source.type : GGML_TYPE_F32));
    }
  };
  const auto residual = [&](const std::string& name) {
    for (const char* suffix : {".norm1", ".norm2", ".conv1", ".conv2"}) add(name + suffix);
    if (storage_->weights.at(name + ".norm1.weight")->ne[0] != storage_->weights.at(name + ".norm2.weight")->ne[0])
      add(name + ".conv_shortcut");
  };
  for (const std::string module : {"encoder", "decoder"}) {
    add(module + ".conv_in");
    add(module + ".conv_out");
    add(module + ".conv_norm_out");
    const auto mid = module + ".mid_block";
    residual(mid + ".resnets.0");
    residual(mid + ".resnets.1");
    for (const char* suffix : {"group_norm", "to_q", "to_k", "to_v", "to_out.0"})
      add(mid + ".attentions.0." + suffix);
    const bool encoder = module == "encoder";
    for (int level = 0; level < 4; ++level) {
      const auto block = module + (encoder ? ".down_blocks." : ".up_blocks.") + std::to_string(level);
      for (int layer = 0; layer < (encoder ? 2 : 3); ++layer)
        residual(block + ".resnets." + std::to_string(layer));
      if (level < 3) add(block + (encoder ? ".downsamplers.0.conv" : ".upsamplers.0.conv"));
    }
  }
  add("quant_conv");
  add("post_quant_conv");
  storage_->buffer.reset(ggml_backend_alloc_ctx_tensors(storage_->context.get(), backend));
  if (!storage_->buffer) throw std::runtime_error("FLUX VAE weight allocation failed");
  ggml_backend_buffer_set_usage(storage_->buffer.get(), GGML_BACKEND_BUFFER_USAGE_WEIGHTS);
  for (const auto& [name, tensor] : storage_->weights) checkpoint_weights.upload(tensor, checkpoint_weights.at(name));
}

FluxImage3Vae::~FluxImage3Vae() = default;

ggml_tensor* FluxImage3Vae::encode(ggml_context* context, ggml_tensor* pixels, ggml_cgraph* graph) const {
  if (pixels->type != GGML_TYPE_F32 || pixels->ne[2] != 3 || pixels->ne[3] != 1 ||
      pixels->ne[0] % 8 != 0 || pixels->ne[1] % 8 != 0)
    throw std::invalid_argument("FLUX VAE needs one RGB FP32 image with dimensions divisible by eight");
  return VaeGraph(context, storage_->weights, direct_encode_, storage_->float16_sums, graph).encode(pixels);
}

ggml_tensor* FluxImage3Vae::decode(ggml_context* context, ggml_tensor* latent, ggml_cgraph* graph) const {
  if (latent->type != GGML_TYPE_F32 || latent->ne[2] != 32 || latent->ne[3] != 1)
    throw std::invalid_argument("FLUX VAE needs one FP32 latent with 32 channels");
  return VaeGraph(context, storage_->weights, direct_decode_, storage_->float16_sums, graph).decode(latent);
}

}  // namespace vc::media

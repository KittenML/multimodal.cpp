#include "flux_image_3_vae.h"

#include "cpu_gemm.h"
#include "dit_ops.h"
#include "fast_f16_sums.h"
#include "minimax_h3_weights.h"
#include "registered_memory.h"

#include <ggml-backend.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <map>
#include <stdexcept>
#include <string>
#include <vector>

namespace vc::media {
namespace {

using Tensors = std::map<std::string, ggml_tensor*>;

class VaeGraph {
 public:
  VaeGraph(ggml_context* context, const Tensors& weights, bool direct_convolution, bool float16_sums, bool fused,
           bool maps, ggml_cgraph* graph)
      : context_(context), weights_(weights), direct_convolution_(direct_convolution), float16_sums_(float16_sums),
        fused_(fused && direct_convolution), maps_(maps && !fused_), graph_(graph) {}

  // With the fused kernels the feature maps between the ops are [channels, width, height] in BF16, the publisher's
  // activation type, instead of FP32 [width, height, channels]: the RGB input and the latent are read in planes and the
  // last convolutions write FP32 planes. The Radeon kernels (maps_) keep the same maps; they also pad inside the
  // convolution, so norms can run in place, and read the few-channel input and latent with the plain convolution.
  ggml_tensor* encode(ggml_tensor* pixels) const {
    auto* hidden = plain_convolution(pixels, "encoder.conv_in", 1);  // 3 channels: the fused kernels take 8 at a time
    if (fused_) hidden = channels_first(hidden);
    if (maps_) hidden = map_of(hidden);
    for (int level = 0; level < 4; ++level) {
      const auto block = "encoder.down_blocks." + std::to_string(level);
      for (int layer = 0; layer < 2; ++layer)
        hidden = residual(hidden, block + ".resnets." + std::to_string(layer));
      const auto down = block + ".downsamplers.0.conv";  // the publisher pads it on the right and bottom only
      if (level < 3)
        hidden = maps_ ? map_convolution(hidden, down, 2)
            : fused_ ? fused_convolution(stage(hidden, "", false, GGML_TYPE_F16, 0, 1), down, 2)
                        : plain_convolution(ggml_pad(context_, hidden, 1, 1, 0, 0), down, 2);
    }
    hidden = middle(hidden, "encoder");
    return convolution(output(hidden, "encoder", maps_), "quant_conv", true);
  }

  ggml_tensor* decode(ggml_tensor* latent) const {
    if (fused_) latent = channels_first(latent);
    if (weights_.count("post_quant_conv.weight")) latent = convolution(latent, "post_quant_conv");  // FLUX.1 VAEs have none
    auto* hidden = convolution(latent, "decoder.conv_in");
    if (maps_) hidden = map_of(hidden);
    hidden = middle(hidden, "decoder");
    for (int level = 0; level < 4; ++level) {
      const auto block = "decoder.up_blocks." + std::to_string(level);
      for (int layer = 0; layer < 3; ++layer)
        hidden = residual(hidden, block + ".resnets." + std::to_string(layer));
      const auto up = block + ".upsamplers.0.conv";
      if (level < 3)
        hidden = maps_ ? map_upsampling(hidden, up)
            : !fused_ ? convolution(ggml_upscale(context_, hidden, 2, GGML_SCALE_MODE_NEAREST), up)
            : weights_.count("post_quant_conv.weight") ? upsampling_convolution(hidden, up)
            : fused_convolution(stage(hidden, "", false, GGML_TYPE_F16, 1, 1, 2), up);  // FLUX.1-style VAEs
    }
    return output(hidden, "decoder", true);
  }

 private:
  // [width, height, channels] -> [channels, width, height], written as a 2D transpose: ggml's CUDA copy does that in
  // tiles, and any other permutation a value at a time (17 ms for the first feature map of a 1024 reference).
  ggml_tensor* channels_first(ggml_tensor* tensor) const {
    const int64_t width = tensor->ne[0], height = tensor->ne[1], channels = tensor->ne[2];
    auto* flat = ggml_reshape_2d(context_, tensor, width * height, channels);
    return ggml_reshape_3d(context_, ggml_cont(context_, ggml_transpose(context_, flat)), channels, width, height);
  }

  ggml_tensor* spatial_first(ggml_tensor* tensor) const {
    return ggml_cont(context_, ggml_permute(context_, tensor, 2, 0, 1, 3));
  }

  // One pass over a [channels, width, height] map (dit_ops.h): group norm unless the name is empty, SiLU, 2x nearest
  // upsampling and a zero border. F16 output is what the fused convolution reads; FP32 has no border or upsampling.
  ggml_tensor* stage(ggml_tensor* input, const std::string& norm, bool silu, ggml_type type, int before = 0, int after = 0,
                     int up = 1) const {
    std::vector<ggml_tensor*> inputs{input};
    if (!norm.empty()) {
      const int64_t parts = (input->ne[1] * input->ne[2] + 511) / 512;  // the kernel's chunks of 512 pixels
      auto* stats = dit_op(context_, "ggml_internal_dit_gn_stats", GGML_TYPE_F32, {2, parts + 1, 32}, {input}, {dit_bits(1e-6f)});
      inputs.insert(inputs.end(), {weights_.at(norm + ".weight"), weights_.at(norm + ".bias"), stats});
    }
    return dit_op(context_, "ggml_internal_dit_stage", type,
                  {input->ne[0], input->ne[1] * up + before + after, input->ne[2] * up + before + after}, inputs,
                  {before, after, up, silu});
  }

  // Implicit GEMM convolution of a staged input on tensor cores; the bias and a shortcut are added as it writes BF16
  // [outputs, width, height] or, when planar, FP32 [width, height, outputs].
  ggml_tensor* fused_convolution(ggml_tensor* staged, const std::string& name, int stride = 1, ggml_tensor* add = nullptr,
                                 bool planar = false) const {
    auto* weight = weights_.at(name + ".weight");
    const int64_t size = weight->ne[0], depth = size * size * weight->ne[2], outputs = weight->ne[3];
    std::vector<ggml_tensor*> inputs{
        dit_op(context_, "ggml_internal_dit_conv_weights", GGML_TYPE_F16, {depth, outputs, 1}, {weight}), staged,
        weights_.at(name + ".bias")};
    if (add) inputs.push_back(add);
    const int64_t width = (staged->ne[1] - size) / stride + 1, height = (staged->ne[2] - size) / stride + 1;
    const std::array<int64_t, 3> shape = planar ? std::array<int64_t, 3>{width, height, outputs}
                                                : std::array<int64_t, 3>{outputs, width, height};
    return dit_op(context_, "ggml_internal_dit_conv", planar ? GGML_TYPE_F32 : GGML_TYPE_BF16, shape, inputs,
                  {int(size), stride, planar});
  }

  // The publisher's upsampler, a 3x3 convolution of the 2x nearest upsampled map, as four 2x2 convolutions of the map
  // itself (dit_ops.h): 16 products for each pair of channels and output pixel instead of 36, the same sums.
  ggml_tensor* upsampling_convolution(ggml_tensor* input, const std::string& name) const {
    auto* weight = weights_.at(name + ".weight");
    const int64_t channels = weight->ne[2], outputs = weight->ne[3];
    auto* places = dit_op(context_, "ggml_internal_dit_conv_weights", GGML_TYPE_F16, {4 * channels, 4 * outputs, 1},
                          {weight}, {1});
    return dit_op(context_, "ggml_internal_dit_conv", GGML_TYPE_BF16, {outputs, 2 * input->ne[1], 2 * input->ne[2]},
                  {places, stage(input, "", false, GGML_TYPE_F16, 1, 1), weights_.at(name + ".bias")}, {2, 1, 0, 1});
  }

  // FP32 [width, height, channels] -> BF16 [channels, width, height]
  ggml_tensor* map_of(ggml_tensor* planes) const { return ggml_cast(context_, channels_first(planes), GGML_TYPE_BF16); }

  // Makes a node write over a tensor of its size that nothing reads later.
  static ggml_tensor* written_over(ggml_tensor* node, ggml_tensor* old) {
    node->view_src = old->view_src ? old->view_src : old;
    node->view_offs = old->view_offs;
    return node;
  }

  // Group norm of a map. FP16 for the convolution with SiLU, FP32 for the attention without. With last_use the FP16 map
  // takes the place of the input; `before` is a node that must have read the input by then.
  ggml_tensor* map_norm(ggml_tensor* map, const std::string& name, bool silu, bool last_use, ggml_tensor* before = nullptr) const {
    const int64_t parts = (map->ne[1] * map->ne[2] + 511) / 512;  // the kernel's chunks of 512 pixels
    auto* statistics = dit_op(context_, "ggml_internal_map_stats", GGML_TYPE_F32, {2, parts + 1, 32}, {map}, {dit_bits(1e-6f)});
    std::vector<ggml_tensor*> inputs{map, weights_.at(name + ".weight"), weights_.at(name + ".bias"), statistics};
    if (before) inputs.push_back(before);
    auto* norm = dit_op(context_, "ggml_internal_map_norm", silu ? GGML_TYPE_F16 : GGML_TYPE_F32,
                        {map->ne[0], map->ne[1], map->ne[2]}, inputs, {silu});
    return last_use ? written_over(norm, map) : norm;
  }

  // Convolution of a map with its bias, to a map or FP32 planes. The sum with a shortcut takes the shortcut's place.
  // Stride 1 has the publisher's padding, stride 2 reads zeros behind the right and bottom edges.
  ggml_tensor* map_convolution(ggml_tensor* map, const std::string& name, int stride = 1, ggml_tensor* shortcut = nullptr,
                               bool planar = false) const {
    auto* weight = weights_.at(name + ".weight");
    const int64_t size = weight->ne[0], outputs = weight->ne[3], width = map->ne[1] / stride, height = map->ne[2] / stride;
    std::vector<ggml_tensor*> inputs{
        dit_op(context_, "ggml_internal_map_weights", GGML_TYPE_F16, {size * size * weight->ne[2], outputs, 1}, {weight}), map,
        weights_.at(name + ".bias")};
    if (shortcut) inputs.push_back(shortcut);
    const std::array<int64_t, 3> shape = planar ? std::array<int64_t, 3>{width, height, outputs}
                                                : std::array<int64_t, 3>{outputs, width, height};
    auto* result = dit_op(context_, "ggml_internal_map_conv", planar ? GGML_TYPE_F32 : GGML_TYPE_BF16, shape, inputs,
                          {int(size), stride, stride == 1 ? int(size / 2) : 0, planar});
    return shortcut ? written_over(result, shortcut) : result;
  }

  // As upsampling_convolution()
  ggml_tensor* map_upsampling(ggml_tensor* map, const std::string& name) const {
    auto* weight = weights_.at(name + ".weight");
    const int64_t channels = weight->ne[2], outputs = weight->ne[3];
    auto* places = dit_op(context_, "ggml_internal_map_weights", GGML_TYPE_F16, {4 * channels, 4 * outputs, 1}, {weight}, {1});
    return dit_op(context_, "ggml_internal_map_conv", GGML_TYPE_BF16, {outputs, 2 * map->ne[1], 2 * map->ne[2]},
                  {places, map, weights_.at(name + ".bias")}, {2, 1, 1, 0, 1});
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

  // Stride 1 with the publisher's padding.
  ggml_tensor* convolution(ggml_tensor* input, const std::string& name, bool planar = false) const {
    if (!fused_) return plain_convolution(input, name, 1);
    const int border = int(weights_.at(name + ".weight")->ne[0] / 2);
    return fused_convolution(stage(input, "", false, GGML_TYPE_F16, border, border), name, 1, nullptr, planar);
  }

  ggml_tensor* plain_convolution(ggml_tensor* input, const std::string& name, int stride) const {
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
    if (fused_) {
      auto* first = fused_convolution(stage(input, name + ".norm1", true, GGML_TYPE_F16, 1, 1), name + ".conv1");
      auto* shortcut = first->ne[0] == input->ne[0] ? input : convolution(input, name + ".conv_shortcut");
      return fused_convolution(stage(first, name + ".norm2", true, GGML_TYPE_F16, 1, 1), name + ".conv2", 1, shortcut);
    }
    if (maps_) {
      const bool same = weights_.at(name + ".conv1.weight")->ne[3] == input->ne[0];
      auto* shortcut = same ? input : map_convolution(input, name + ".conv_shortcut");
      auto* first = map_convolution(map_norm(input, name + ".norm1", true, !same, shortcut), name + ".conv1");
      return map_convolution(map_norm(first, name + ".norm2", true, true), name + ".conv2", 1, shortcut);
    }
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
    const bool rows_first = fused_ || maps_;
    const auto width = input->ne[rows_first ? 1 : 0];
    const auto height = input->ne[rows_first ? 2 : 1];
    const auto channels = input->ne[rows_first ? 0 : 2];
    auto* rows = maps_ ? map_norm(input, name + ".group_norm", false, false)
        : fused_ ? stage(input, name + ".group_norm", false, GGML_TYPE_F32)
                        : channels_first(normalize(input, name + ".group_norm"));
    rows = ggml_reshape_2d(context_, rows, channels, width * height);
    auto* query = projection(rows, name + ".to_q");
    auto* key = projection(rows, name + ".to_k");
    auto* value = projection(rows, name + ".to_v");
    // Fused: the two N x N products run on 16-bit tensor cores with FP32 sums, as the publisher's attention does; N is
    // 16384 for a 1024 picture, so they are most of the block.
    const auto operand = [&](ggml_tensor* t) { return fused_ ? ggml_cast(context_, t, GGML_TYPE_BF16) : t; };
    const auto product = [&](ggml_tensor* a, ggml_tensor* b) {
      auto* result = ggml_mul_mat(context_, operand(a), operand(b));
      if (fused_) ggml_prec_set_acc(result, GGML_PREC_BF16);
      return result;
    };
    // Queries go in parts: of at most 2^28 scores (1 GiB; a 2048 picture has 65536 queries and keys, 16 GiB in one
    // matrix), and 4096 at a time for FLUX.1-style VAEs (no quantization convolutions): CUDA flash attention has no
    // kernel for a 512-wide head. With maps_ also 4096, or the scores would be the largest tensors of the decoder.
    const int64_t count = query->ne[1];
    const auto part = std::min<int64_t>(
        count, weights_.count("post_quant_conv.weight") && !maps_ ? (int64_t{1} << 28) / count : 4096);
    auto* values = ggml_cont(context_, ggml_transpose(context_, value));
    ggml_tensor* attended = nullptr;
    for (int64_t start = 0; start < count; start += part) {
      auto* queries = part == count ? query
          : ggml_view_2d(context_, query, query->ne[0], std::min(part, count - start), query->nb[1], start * query->nb[1]);
      auto* probabilities = ggml_soft_max_ext(context_, product(key, queries), nullptr, 1.0f / std::sqrt(float(channels)), 0.0f);
      auto* result = product(values, probabilities);
      attended = attended ? ggml_concat(context_, attended, result, 1) : result;
    }
    auto* projected = projection(attended, name + ".to_out.0");
    auto* maps = ggml_reshape_3d(context_, projected, channels, width, height);
    if (maps_) return ggml_cast(context_, ggml_add(context_, maps, ggml_cast(context_, input, GGML_TYPE_F32)), GGML_TYPE_BF16);
    if (!fused_) return ggml_add(context_, input, spatial_first(maps));
    return ggml_add(context_, maps, input->type == GGML_TYPE_F32 ? input : ggml_cast(context_, input, GGML_TYPE_F32));
  }

  ggml_tensor* middle(ggml_tensor* input, const std::string& module) const {
    const auto name = module + ".mid_block";
    auto* hidden = residual(input, name + ".resnets.0");
    hidden = attention(hidden, name + ".attentions.0");
    return residual(hidden, name + ".resnets.1");
  }

  ggml_tensor* output(ggml_tensor* hidden, const std::string& module, bool planar) const {
    if (maps_)
      return map_convolution(map_norm(hidden, module + ".conv_norm_out", true, true), module + ".conv_out", 1, nullptr, planar);
    if (fused_)
      return fused_convolution(stage(hidden, module + ".conv_norm_out", true, GGML_TYPE_F16, 1, 1), module + ".conv_out", 1,
                               nullptr, planar);
    return convolution(activated(hidden, module + ".conv_norm_out"), module + ".conv_out");
  }

  ggml_context* context_;
  const Tensors& weights_;
  bool direct_convolution_;
  bool float16_sums_;
  bool fused_;
  bool maps_;
  ggml_cgraph* graph_;
};

}  // namespace

// The ggml_internal_map_* kernels of tools/image_ggml_hip_wmma.patch, which only some Radeon GPUs run.
bool vae_has_radeon_maps(ggml_backend* backend) {
  if (!is_small_rocm(ggml_backend_get_device(backend))) return false;  // the CPU backend reports any custom op as supported
  std::unique_ptr<ggml_context, decltype(&ggml_free)> context{ggml_init({4 * ggml_tensor_overhead(), nullptr, true}), &ggml_free};
  auto* map = ggml_new_tensor_3d(context.get(), GGML_TYPE_BF16, 128, 64, 64);
  auto* statistics = dit_op(context.get(), "ggml_internal_map_stats", GGML_TYPE_F32, {2, 9, 32}, {map}, {dit_bits(1e-6f)});
  return ggml_backend_supports_op(backend, statistics);
}

struct FluxImage3Vae::Storage {
  std::unique_ptr<ggml_context, decltype(&ggml_free)> context{
      ggml_init({256 * ggml_tensor_overhead(), nullptr, true}), &ggml_free};
  std::unique_ptr<ggml_backend_buffer, decltype(&ggml_backend_buffer_free)> buffer{nullptr, &ggml_backend_buffer_free};
  Tensors weights;
  bool float16_sums = false;
  bool maps = false;
};

FluxImage3Vae::FluxImage3Vae(const std::filesystem::path& checkpoint, ggml_backend* backend, bool direct_decode, bool direct_encode,
                             bool fused, bool decoder_only)
    : storage_(std::make_unique<Storage>()), direct_decode_(direct_decode), direct_encode_(direct_encode), fused_(fused) {
  storage_->float16_sums = has_fast_f16_sums(backend);
  storage_->maps = vae_has_radeon_maps(backend);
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
  decoder_only = decoder_only || !checkpoint_weights.contains("encoder.conv_in.weight");
  for (const std::string module : {"encoder", "decoder"}) {
    if (decoder_only && module == "encoder") continue;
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
  // FLUX.2 VAEs have quantization convolutions, FLUX.1 VAEs (Z-Image, decode only) do not.
  if (checkpoint_weights.contains("post_quant_conv.weight")) add("quant_conv"), add("post_quant_conv");
  storage_->buffer.reset(ggml_backend_alloc_ctx_tensors(storage_->context.get(), backend));
  if (!storage_->buffer) throw std::runtime_error("FLUX VAE weight allocation failed");
  ggml_backend_buffer_set_usage(storage_->buffer.get(), GGML_BACKEND_BUFFER_USAGE_WEIGHTS);
  for (const auto& [name, tensor] : storage_->weights) checkpoint_weights.upload(tensor, checkpoint_weights.at(name));
}

FluxImage3Vae::~FluxImage3Vae() = default;

void FluxImage3Vae::float16_sums(bool on) { storage_->float16_sums = on; }

ggml_tensor* FluxImage3Vae::encode(ggml_context* context, ggml_tensor* pixels, ggml_cgraph* graph) const {
  if (pixels->type != GGML_TYPE_F32 || pixels->ne[2] != 3 || pixels->ne[3] != 1 ||
      pixels->ne[0] % 8 != 0 || pixels->ne[1] % 8 != 0)
    throw std::invalid_argument("FLUX VAE needs one RGB FP32 image with dimensions divisible by eight");
  return VaeGraph(context, storage_->weights, direct_encode_, storage_->float16_sums, fused_, storage_->maps, graph).encode(pixels);
}

ggml_tensor* FluxImage3Vae::decode(ggml_context* context, ggml_tensor* latent, ggml_cgraph* graph) const {
  const auto channels = storage_->weights.at("decoder.conv_in.weight")->ne[2];
  if (latent->type != GGML_TYPE_F32 || latent->ne[2] != channels || latent->ne[3] != 1)
    throw std::invalid_argument("FLUX VAE needs one FP32 latent with the decoder's channels");
  return VaeGraph(context, storage_->weights, direct_decode_, storage_->float16_sums, fused_, storage_->maps, graph).decode(latent);
}

}  // namespace vc::media

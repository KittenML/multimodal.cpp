#include "qwen_image_21_vae.h"

#include "cpu_gemm.h"
#include "fast_f16_sums.h"
#include "minimax_h3_weights.h"
#include "qwen_image_21.h"
#include "vc/file_range.h"

#include <ggml.h>
#include <ggml-backend.h>
#include <nlohmann/json.hpp>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <map>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

namespace vc::media {
namespace {

constexpr std::array<int, 6> kWidths{1152, 1152, 1152, 576, 288, 144};
constexpr std::array<int, 4> kTemporalUpscale{2, 2, 2, 1};
constexpr size_t kBaseLevels = 2;  // decode_base: the mid block and the levels up to 4x
constexpr std::array<int, 6> kEncoderWidths{96, 96, 192, 384, 768, 768};
constexpr std::array<int, 5> kTemporalDownscale{1, 2, 2, 2, 1};

ggml_tensor* channels_first(ggml_context* context, ggml_tensor* input) {
  return ggml_cont(context, ggml_permute(context, input, 1, 2, 0, 3));
}

ggml_tensor* spatial_first(ggml_context* context, ggml_tensor* input) {
  return ggml_cont(context, ggml_permute(context, input, 2, 0, 1, 3));
}

class VaeGraph {
 public:
  VaeGraph(ggml_context* context, const std::map<std::string, ggml_tensor*>& weights,
              const std::array<ggml_tensor*, 4>& shortcut_indices, bool direct_convolution, bool fp16_convolution,
           bool float16_sums)
      : context_(context), weights_(weights), shortcut_indices_(shortcut_indices),
        direct_convolution_(direct_convolution), fp16_convolution_(fp16_convolution), float16_sums_(float16_sums) {}

  ggml_tensor* decode_base(ggml_tensor* latent) const {
    auto* hidden = convolution(convolution(latent, "post_quant_conv"), "decoder.conv_in");
    hidden = residual(hidden, "decoder.mid_block.resnets.0");
    hidden = attention(hidden, "decoder.mid_block.attentions.0");
    hidden = residual(hidden, "decoder.mid_block.resnets.1");
    return decode_levels(hidden, 0, kBaseLevels);
  }

  ggml_tensor* decode_detail(ggml_tensor* hidden) const {
    hidden = decode_levels(hidden, kBaseLevels, kWidths.size() - 1);
    hidden = normalize(hidden, "decoder.norm_out", true);
    return ggml_clamp(context_, convolution(hidden, "decoder.conv_out"), -1.0f, 1.0f);
  }

  ggml_tensor* decode_levels(ggml_tensor* hidden, size_t first, size_t last) const {
    for (size_t level = first; level < last; ++level) {
      const auto name = "decoder.up_blocks." + std::to_string(level);
      auto* shortcut = hidden;
      for (int layer = 0; layer < 3; ++layer)
        hidden = residual(hidden, name + ".resnets." + std::to_string(layer));
      if (level < shortcut_indices_.size()) {
        // The image decoder uses a single temporal frame and the last shortcut slice.
        const auto width = hidden->ne[0];
        const auto height = hidden->ne[1];
        hidden = ggml_upscale(context_, hidden, 2, GGML_SCALE_MODE_NEAREST);
        hidden = wide_convolution(hidden, name + ".upsampler.resample.1");
        auto* rows = ggml_reshape_2d(context_, shortcut, width * height, shortcut->ne[2]);
        auto* subpixels = ggml_get_rows(context_, rows, shortcut_indices_[level]);
        subpixels = ggml_reshape_4d(context_, subpixels, width, height, 2, 2 * hidden->ne[2]);
        subpixels = ggml_cont(context_, ggml_permute(context_, subpixels, 1, 2, 0, 3));
        subpixels = ggml_reshape_4d(context_, subpixels, 2 * width, height, 2, hidden->ne[2]);
        subpixels = ggml_cont(context_, ggml_permute(context_, subpixels, 0, 2, 1, 3));
        shortcut = ggml_reshape_3d(context_, subpixels, 2 * width, 2 * height, hidden->ne[2]);
        hidden = ggml_add(context_, hidden, shortcut);
      }
    }
    return hidden;
  }

  ggml_tensor* encode(ggml_tensor* image) const {
    auto* hidden = convolution(image, "encoder.conv_in");
    for (size_t level = 0; level < kTemporalDownscale.size(); ++level) {
      const auto name = "encoder.down_blocks." + std::to_string(level);
      auto* shortcut = hidden;
      for (int layer = 0; layer < 2; ++layer)
        hidden = residual(hidden, name + ".resnets." + std::to_string(layer));
      if (level + 1 < kTemporalDownscale.size()) {
        hidden = wide_convolution(ggml_pad(context_, hidden, 1, 1, 0, 0), name + ".downsampler.resample.1", 2);
        shortcut = downsample_shortcut(shortcut, kEncoderWidths[level + 1], kTemporalDownscale[level]);
      }
      hidden = ggml_add(context_, hidden, shortcut);
    }
    hidden = residual(hidden, "encoder.mid_block.resnets.0");
    hidden = attention(hidden, "encoder.mid_block.attentions.0");
    hidden = residual(hidden, "encoder.mid_block.resnets.1");
    hidden = normalize(hidden, "encoder.norm_out", true);
    auto* stats = convolution(convolution(hidden, "encoder.conv_out"), "quant_conv");
    return ggml_view_3d(context_, stats, stats->ne[0], stats->ne[1], 64, stats->nb[1], stats->nb[2], 0);
  }

 private:
  ggml_tensor* downsample_shortcut(ggml_tensor* hidden, int channels, int temporal) const {
    const auto width = hidden->ne[0] / 2;
    const auto height = hidden->ne[1] / 2;
    const auto input_channels = hidden->ne[2];
    auto* cells = ggml_reshape_4d(context_, hidden, 2, width, 2, height * input_channels);
    cells = ggml_cont(context_, ggml_permute(context_, cells, 0, 2, 1, 3));
    cells = ggml_reshape_4d(context_, cells, 4, width, height, input_channels);
    cells = ggml_cont(context_, ggml_permute(context_, cells, 0, 2, 3, 1));
    // The single input frame occupies the last position of the causal window.
    if (temporal == 2) cells = ggml_concat(context_, ggml_scale(context_, cells, 0.0f), cells, 0);
    auto* groups = ggml_reshape_3d(context_, cells, 4 * temporal * input_channels / channels, channels, width * height);
    auto* average = ggml_mean(context_, groups);
    return spatial_first(context_, ggml_reshape_3d(context_, average, channels, width, height));
  }

  ggml_tensor* normalize(ggml_tensor* input, const std::string& name, bool silu = false) const {
    auto* scale = weights_.at(name + ".gamma");
    if (cpu_gemm_reads(scale)) return cpu_pixel_norm(context_, input, scale, silu);
    auto* normalized = ggml_rms_norm(context_, channels_first(context_, input), 1e-24f);
    auto* result = spatial_first(context_, ggml_mul(context_, normalized, scale));
    return silu ? ggml_silu(context_, result) : result;
  }

  // For inputs without a norm in front. They reach millions in the last levels, and FP16 ends at 65504: past it the pixels
  // turn into NaN. A convolution is linear, so scaling by a power of two around it changes nothing else.
  ggml_tensor* wide_convolution(ggml_tensor* input, const std::string& name, int stride = 1) const {
    return convolution(input, name, stride, fp16_convolution_ ? 1024.0f : 1.0f);
  }

  ggml_tensor* convolution(ggml_tensor* input, const std::string& name, int stride = 1, float range = 1.0f) const {
    auto* kernel = weights_.at(name + ".weight");
    const int padding = stride == 1 ? kernel->ne[0] / 2 : 0;
    if (cpu_gemm_reads(kernel))
      return cpu_conv_2d(context_, cpu_gemm_kernel(), kernel, weights_.at(name + ".bias"), input, stride, padding);
    if (direct_convolution_) {
      // Per-patch im2col plus tiled GEMM; the plain CPU im2col splits each patch row across threads.
      if (range != 1.0f) input = ggml_scale(context_, input, 1.0f / range);
      auto* result = ggml_conv_2d_direct(context_, kernel, input, stride, stride, padding, padding, 1, 1);
      if (float16_sums_) allow_float16_sums(result);
      if (range != 1.0f) result = ggml_scale(context_, result, range);
      return ggml_add(context_, result, ggml_reshape_3d(context_, weights_.at(name + ".bias"), 1, 1, kernel->ne[3]));
    }
    const auto columns = ggml_im2col(context_, kernel, input, stride, stride, padding, padding, 1, 1, true, GGML_TYPE_F32);
    const auto flattened = ggml_reshape_2d(context_, kernel, kernel->ne[0] * kernel->ne[1] * kernel->ne[2], kernel->ne[3]);
    auto* result = qwen_image_21_linear(context_, flattened, ggml_reshape_2d(context_, columns, columns->ne[0], columns->ne[1] * columns->ne[2]));
    result = ggml_add(context_, result, weights_.at(name + ".bias"));
    return spatial_first(context_, ggml_reshape_3d(context_, result, kernel->ne[3], columns->ne[1], columns->ne[2]));
  }

  ggml_tensor* residual(ggml_tensor* input, const std::string& name) const {
    auto* hidden = convolution(normalize(input, name + ".norm1", true), name + ".conv1");
    hidden = convolution(normalize(hidden, name + ".norm2", true), name + ".conv2");
    auto* skip = input->ne[2] == hidden->ne[2] ? input : wide_convolution(input, name + ".conv_shortcut");
    return ggml_add(context_, hidden, skip);
  }

  ggml_tensor* attention(ggml_tensor* input, const std::string& name) const {
    const auto channels = input->ne[2];
    const auto pixels = input->ne[0] * input->ne[1];
    auto* qkv = channels_first(context_, convolution(normalize(input, name + ".norm"), name + ".to_qkv"));
    qkv = ggml_reshape_2d(context_, qkv, 3 * channels, pixels);
    const auto slice = [&](int index) {
      return ggml_cont(context_, ggml_view_2d(context_, qkv, channels, pixels, qkv->nb[1], index * channels * qkv->nb[0]));
    };
    auto* scores = ggml_mul_mat(context_, slice(1), slice(0));
    auto* probability = ggml_soft_max_ext(context_, scores, nullptr, 1.0f / std::sqrt(float(channels)), 0.0f);
    auto* values = ggml_cont(context_, ggml_transpose(context_, slice(2)));
    auto* attended = ggml_mul_mat(context_, values, probability);
    auto* spatial = spatial_first(context_, ggml_reshape_3d(context_, attended, channels, input->ne[0], input->ne[1]));
    return ggml_add(context_, input, convolution(spatial, name + ".proj"));
  }

  ggml_context* context_;
  const std::map<std::string, ggml_tensor*>& weights_;
  const std::array<ggml_tensor*, 4>& shortcut_indices_;
  bool direct_convolution_;
  bool fp16_convolution_;
  bool float16_sums_;
};

}  // namespace

struct QwenImage21Vae::Storage {
  std::unique_ptr<ggml_context, decltype(&ggml_free)> context{
      ggml_init({256 * ggml_tensor_overhead(), nullptr, true}), &ggml_free};
  std::unique_ptr<ggml_backend_buffer, decltype(&ggml_backend_buffer_free)> buffer{nullptr, &ggml_backend_buffer_free};
  std::unique_ptr<MiniMaxH3Weights> in_place;  // CPU: the mapping that holds the weights
  std::unique_ptr<ggml_backend_buffer, decltype(&ggml_backend_buffer_free)> in_place_buffer{nullptr, &ggml_backend_buffer_free};
  std::map<std::string, ggml_tensor*> weights;
  std::array<ggml_tensor*, 4> shortcut_indices{};
  bool direct_convolution = false;
  bool fp16_convolution = false;  // the backend's direct convolution reads its input as FP16
  bool float16_sums = false;
  ggml_backend* backend = nullptr;
  std::vector<ggml_tensor*> host_tensors;  // staged: page-locked sources, weights then shortcut indices

  VaeGraph graph(ggml_context* context) const {
    return VaeGraph(context, weights, shortcut_indices, direct_convolution, fp16_convolution, float16_sums);
  }
};

namespace {
struct StagedVae {
  std::unique_ptr<ggml_context, decltype(&ggml_free)> context{nullptr, &ggml_free};
  std::unique_ptr<ggml_backend_buffer, decltype(&ggml_backend_buffer_free)> buffer{nullptr, &ggml_backend_buffer_free};
};
}  // namespace

QwenImage21Vae::QwenImage21Vae(const std::filesystem::path& checkpoint, ggml_backend* backend, bool direct_convolution,
                               bool stage_weights)
    : storage_(std::make_unique<Storage>()) {
  storage_->direct_convolution = direct_convolution;
  auto* device = ggml_backend_get_device(backend);
  const std::string_view registry = ggml_backend_reg_name(ggml_backend_dev_backend_reg(device));
  storage_->fp16_convolution = direct_convolution && ggml_backend_dev_type(device) != GGML_BACKEND_DEVICE_TYPE_CPU &&
                               registry != "MTL";
  // CUDA and ROCm turn an F32 kernel into FP16 at every use (ggml_cuda_op_conv2d), so kernels held as FP16 give the
  // same pixels in half the memory.
  const bool half_kernels = storage_->fp16_convolution && (registry == "CUDA" || registry == "ROCm");
  storage_->float16_sums = direct_convolution && has_fast_f16_sums(backend);
  storage_->backend = backend;
  // One record per checkpoint tensor (publisher Safetensors or converted GGUF): outermost-first shape and the
  // absolute offset of its float32 bytes.
  struct Record {
    std::vector<int64_t> shape;
    bool float32;
    uint64_t first;
    uint64_t last;
  };
  std::map<std::string, Record> records;
  const vc::FileRange file(checkpoint);
  const auto size = std::filesystem::file_size(checkpoint);
  if (!storage_->context || !file) throw std::runtime_error("could not open Qwen Image 2.1 VAE checkpoint");
  if (checkpoint.extension() == ".gguf") {
    for (const auto& [name, record] : read_gguf_records(checkpoint)) {
      std::vector<int64_t> shape(record.shape.begin(), record.shape.begin() + record.dimensions);
      std::reverse(shape.begin(), shape.end());
      records.emplace(name, Record{shape, record.type == GGML_TYPE_F32, record.offset, record.offset + record.bytes});
    }
  } else {
    std::array<uint8_t, 8> length_bytes{};
    if (file.read(0, length_bytes.data(), length_bytes.size()) != length_bytes.size())
      throw std::runtime_error("could not open Qwen Image 2.1 VAE Safetensors");
    uint64_t length = 0;
    for (size_t i = 0; i < length_bytes.size(); ++i) length |= uint64_t(length_bytes[i]) << (8 * i);
    const uint64_t start = length_bytes.size() + length;
    if (length == 0 || length > 100'000'000 || start > size)
      throw std::runtime_error("invalid Qwen Image 2.1 VAE Safetensors header length");
    std::string header(length, '\0');
    if (file.read(length_bytes.size(), header.data(), length) != length)
      throw std::runtime_error("could not read Qwen Image 2.1 VAE header");
    for (const auto& [name, record] : nlohmann::json::parse(header).items()) {
      if (name == "__metadata__") continue;
      const auto& offsets = record.at("data_offsets");
      const uint64_t first = offsets.at(0);
      const uint64_t last = offsets.at(1);
      if (first > last || last > size - start) throw std::runtime_error("Qwen Image 2.1 VAE tensor exceeds its checkpoint for " + name);
      records.emplace(name, Record{record.at("shape").get<std::vector<int64_t>>(), record.at("dtype") == "F32", start + first, start + last});
    }
  }
  for (const auto& [name, record] : records) {
    if (name.find(".time_conv.") != std::string::npos) continue;
    auto shape = record.shape;
    if (name.ends_with(".gamma")) shape.resize(1);
    if (shape.empty() || shape.size() > 4 || !record.float32 ||
        std::any_of(shape.begin(), shape.end(), [](int64_t dim) { return dim < 1 || dim > 8192; }))
      throw std::runtime_error("invalid Qwen Image 2.1 VAE tensor " + name);
    std::reverse(shape.begin(), shape.end());
    const auto type = half_kernels && name.ends_with(".weight") && shape.size() == 4 ? GGML_TYPE_F16 : GGML_TYPE_F32;
    auto* tensor = ggml_new_tensor(storage_->context.get(), type, shape.size(), shape.data());
    ggml_set_name(tensor, name.c_str());
    storage_->weights.emplace(name, tensor);
  }
  for (size_t level = 0; level < storage_->shortcut_indices.size(); ++level)
    storage_->shortcut_indices[level] = ggml_new_tensor_1d(storage_->context.get(), GGML_TYPE_I32, 4 * kWidths[level + 1]);

  auto* pinned = stage_weights ? ggml_backend_dev_host_buffer_type(ggml_backend_get_device(backend)) : nullptr;
  if (stage_weights && !pinned) throw std::invalid_argument("Qwen Image VAE staging requires an accelerator with pinned host memory");
  // On the CPU the F32 weights are the file's own values: left in its mapping instead of 1.3 GB of copies.
  if (ggml_backend_dev_type(device) == GGML_BACKEND_DEVICE_TYPE_CPU && checkpoint.extension() == ".gguf") {
    const std::vector<std::pair<std::string, ggml_tensor*>> stored(storage_->weights.begin(), storage_->weights.end());
    storage_->in_place = std::make_unique<MiniMaxH3Weights>(checkpoint);
    storage_->in_place_buffer.reset(storage_->in_place->place(stored));
  }
  if (pinned) {
    // The layout that the device buffer will have, so that acquire() can fill it with one copy.
    auto* device_type = ggml_backend_get_default_buffer_type(backend);
    const size_t alignment = ggml_backend_buft_get_alignment(device_type);
    const auto size = [&](ggml_tensor* tensor) { return GGML_PAD(ggml_backend_buft_get_alloc_size(device_type, tensor), alignment); };
    size_t bytes = 0;
    for (auto* tensor = ggml_get_first_tensor(storage_->context.get()); tensor; tensor = ggml_get_next_tensor(storage_->context.get(), tensor))
      bytes += size(tensor);
    storage_->buffer.reset(ggml_backend_buft_alloc_buffer(pinned, bytes));
    auto* at = storage_->buffer ? static_cast<uint8_t*>(ggml_backend_buffer_get_base(storage_->buffer.get())) : nullptr;
    for (auto* tensor = ggml_get_first_tensor(storage_->context.get()); at && tensor;
         at += size(tensor), tensor = ggml_get_next_tensor(storage_->context.get(), tensor))
      if (ggml_backend_tensor_alloc(storage_->buffer.get(), tensor, at) != GGML_STATUS_SUCCESS) storage_->buffer.reset(), at = nullptr;
  } else {
    storage_->buffer.reset(ggml_backend_alloc_ctx_tensors(storage_->context.get(), backend));
  }
  if (!storage_->buffer) throw std::runtime_error("Qwen Image 2.1 VAE does not fit on the requested backend");
  ggml_backend_buffer_set_usage(storage_->buffer.get(), GGML_BACKEND_BUFFER_USAGE_WEIGHTS);
  std::vector<float> data(2 * 1024 * 1024);
  std::vector<ggml_fp16_t> half(data.size());
  for (const auto& [name, tensor] : storage_->weights) {
    if (storage_->in_place) break;  // all of them are mapped
    const auto& record = records.at(name);
    const size_t count = ggml_nelements(tensor);
    if (record.last - record.first != count * sizeof(float))
      throw std::runtime_error("Qwen Image 2.1 VAE tensor exceeds its checkpoint for " + name);
    for (size_t offset = 0; offset < count;) {
      const auto values = std::min(data.size(), count - offset);
      const size_t bytes = values * sizeof(float);
      if (file.read(record.first + offset * sizeof(float), data.data(), bytes) != bytes)
        throw std::runtime_error("could not read Qwen Image 2.1 VAE tensor " + name);
      if (tensor->type == GGML_TYPE_F16) {
        ggml_fp32_to_fp16_row(data.data(), half.data(), values);
        ggml_backend_tensor_set(tensor, half.data(), offset * sizeof(half[0]), values * sizeof(half[0]));
      } else {
        ggml_backend_tensor_set(tensor, data.data(), offset * sizeof(float), values * sizeof(float));
      }
      offset += values;
    }
  }
  for (size_t level = 0; level < storage_->shortcut_indices.size(); ++level) {
    const auto time = kTemporalUpscale[level];
    const auto repeats = kWidths[level + 1] * time * 4 / kWidths[level];
    std::vector<int32_t> indices(4 * kWidths[level + 1]);
    for (size_t i = 0; i < indices.size(); ++i)
      indices[i] = (int(i / 4) * time * 4 + (time - 1) * 4 + int(i % 4)) / repeats;
    ggml_backend_tensor_set(storage_->shortcut_indices[level], indices.data(), 0, indices.size() * sizeof(int32_t));
  }
  if (stage_weights) {
    for (const auto& [name, tensor] : storage_->weights) storage_->host_tensors.push_back(tensor);
    for (auto* tensor : storage_->shortcut_indices) storage_->host_tensors.push_back(tensor);
  }
}

QwenImage21Vae::~QwenImage21Vae() = default;

std::shared_ptr<void> QwenImage21Vae::acquire(const std::function<void()>& make_room) const {
  if (storage_->host_tensors.empty()) return nullptr;
  auto staged = std::make_shared<StagedVae>();
  staged->context.reset(ggml_init({(storage_->host_tensors.size() + 1) * ggml_tensor_overhead(), nullptr, true}));
  if (!staged->context) throw std::runtime_error("could not allocate Qwen Image 2.1 staged VAE metadata");
  std::vector<ggml_tensor*> device;
  for (auto* host : storage_->host_tensors) device.push_back(ggml_dup_tensor(staged->context.get(), host));
  staged->buffer.reset(ggml_backend_alloc_ctx_tensors(staged->context.get(), storage_->backend));
  if (!staged->buffer && make_room) {
    make_room();
    staged->buffer.reset(ggml_backend_alloc_ctx_tensors(staged->context.get(), storage_->backend));
  }
  if (!staged->buffer) throw std::runtime_error("Qwen Image 2.1 staged VAE does not fit on the device");
  // Queued ahead of the graphs on the backend's own stream, in one copy where both buffers have the same layout: a
  // synchronous copy for each of the 250 tensors took 80 ms, a queued one for each 53 ms.
  auto* from = static_cast<uint8_t*>(ggml_backend_buffer_get_base(storage_->buffer.get()));
  auto* to = static_cast<uint8_t*>(ggml_backend_buffer_get_base(staged->buffer.get()));
  size_t span = 0;
  bool alike = true;
  for (size_t i = 0; i < device.size(); ++i) {
    const auto at = static_cast<uint8_t*>(device[i]->data) - to;
    alike = alike && static_cast<uint8_t*>(storage_->host_tensors[i]->data) - from == at;
    span = std::max(span, size_t(at) + ggml_nbytes(device[i]));
  }
  if (alike) {
    auto* whole = ggml_new_tensor_1d(staged->context.get(), GGML_TYPE_I8, int64_t(span));
    if (ggml_backend_tensor_alloc(staged->buffer.get(), whole, to) != GGML_STATUS_SUCCESS)
      throw std::runtime_error("could not address the Qwen Image 2.1 staged VAE");
    ggml_backend_tensor_set_async(storage_->backend, whole, from, 0, span);
  } else {
    for (size_t i = 0; i < device.size(); ++i)
      ggml_backend_tensor_set_async(storage_->backend, device[i], storage_->host_tensors[i]->data, 0, ggml_nbytes(device[i]));
  }
  // Graphs built after this point use the device copies; they are freed with the returned handle.
  size_t next = 0;
  for (auto& [name, tensor] : storage_->weights) tensor = device[next++];
  for (auto*& tensor : storage_->shortcut_indices) tensor = device[next++];
  return staged;
}

ggml_tensor* QwenImage21Vae::decode(ggml_context* context, ggml_tensor* latent) const {
  if (latent->type != GGML_TYPE_F32 || latent->ne[2] != 64 || latent->ne[3] != 1)
    throw std::invalid_argument("Qwen Image 2.1 VAE expects one float32 latent with 64 channels");
  const auto graph = storage_->graph(context);
  return graph.decode_detail(graph.decode_base(latent));
}

ggml_tensor* QwenImage21Vae::decode_base(ggml_context* context, ggml_tensor* latent) const {
  if (latent->type != GGML_TYPE_F32 || latent->ne[2] != 64 || latent->ne[3] != 1)
    throw std::invalid_argument("Qwen Image 2.1 VAE expects one float32 latent with 64 channels");
  return storage_->graph(context).decode_base(latent);
}

ggml_tensor* QwenImage21Vae::decode_detail(ggml_context* context, ggml_tensor* hidden) const {
  return storage_->graph(context).decode_detail(hidden);
}

ggml_tensor* QwenImage21Vae::encode(ggml_context* context, ggml_tensor* image) const {
  if (image->type != GGML_TYPE_F32 || image->ne[0] % 16 != 0 || image->ne[1] % 16 != 0 ||
      image->ne[2] != 4 || image->ne[3] != 1)
    throw std::invalid_argument("Qwen Image 2.1 VAE expects one RGBA image with side lengths divisible by 16");
  return storage_->graph(context).encode(image);
}

}  // namespace vc::media

#include "flux_image_3_checkpoint.h"

#include <ggml.h>
#include <ggml-alloc.h>
#include <ggml-backend.h>
#include <ggml-cpu.h>
#include <gguf.h>

#include <algorithm>
#include <cstring>
#include <fstream>
#include <stdexcept>
#include <string>
#include <vector>

namespace vc::media {
namespace {

constexpr int64_t kHidden = 3072;
constexpr int64_t kMlp = 3 * kHidden;
constexpr int kEarlyBlocks = 5;
constexpr int kSharedBlocks = 28;

struct TensorSource {
  ggml_tensor* tensor;
  const ggml_tensor* stored;
  size_t offset;
};

}  // namespace

struct FluxImage3Checkpoint::Storage {
  std::unique_ptr<ggml_context, decltype(&ggml_free)> tensors{
      ggml_init({512 * ggml_tensor_overhead(), nullptr, true}), &ggml_free};
  std::unique_ptr<ggml_backend_buffer, decltype(&ggml_backend_buffer_free)> buffer{nullptr, &ggml_backend_buffer_free};
  std::unique_ptr<ggml_backend_buffer, decltype(&ggml_backend_buffer_free)> repacked{nullptr, &ggml_backend_buffer_free};
  std::array<std::vector<FluxImage3BlockWeights>, 3> early;
  std::vector<FluxImage3BlockWeights> shared;
};

namespace {

// GGML's CPU_REPACK buffer type, or null when the CPU backend offers none.
ggml_backend_buffer_type_t cpu_repack_type(ggml_backend* backend) {
  auto* device = ggml_backend_get_device(backend);
  auto* registry = device ? ggml_backend_dev_backend_reg(device) : nullptr;
  auto get_extra = registry ? reinterpret_cast<ggml_backend_dev_get_extra_bufts_t>(
                                  ggml_backend_reg_get_proc_address(registry, "ggml_backend_dev_get_extra_bufts"))
                            : nullptr;
  for (auto* type = get_extra ? get_extra(device) : nullptr; type && *type; ++type)
    if (std::strcmp(ggml_backend_buft_name(*type), "CPU_REPACK") == 0) return *type;
  return nullptr;
}

}  // namespace

FluxImage3Checkpoint::FluxImage3Checkpoint(const std::filesystem::path& path, ggml_backend* backend, FluxImage3WeightStorage storage,
                                           bool cpu_repack)
    : storage_(std::make_unique<Storage>()) {
  if (!storage_->tensors) throw std::runtime_error("could not allocate FLUX.3 checkpoint metadata");
  ggml_context* gguf_tensors = nullptr;
  const auto filename = path.u8string();
  std::unique_ptr<gguf_context, decltype(&gguf_free)> index(
      gguf_init_from_file(reinterpret_cast<const char*>(filename.c_str()), {true, &gguf_tensors}), &gguf_free);
  const std::unique_ptr<ggml_context, decltype(&ggml_free)> source(gguf_tensors, &ggml_free);
  if (!index || !source) throw std::runtime_error("could not read FLUX.3 GGUF");
  const auto file_size = std::filesystem::file_size(path);
  const auto data_start = gguf_get_data_offset(index.get());
  std::vector<TensorSource> locations;
  const auto weight = [&](const std::string& name, int64_t input, int64_t output) {
    auto* stored = ggml_get_tensor(source.get(), name.c_str());
    if (!stored || stored->ne[0] != input || stored->ne[1] != output || stored->ne[2] != 1 || stored->ne[3] != 1)
      throw std::runtime_error("missing or invalid FLUX.3 weight " + name);
    const auto relative = gguf_get_tensor_offset(index.get(), gguf_find_tensor(index.get(), name.c_str()));
    if (data_start > file_size || relative > file_size - data_start ||
        ggml_nbytes(stored) > file_size - data_start - relative)
      throw std::runtime_error("FLUX.3 GGUF tensor points outside the file");
    auto type = stored->type;
    if (output == 1 || storage == FluxImage3WeightStorage::float32) type = GGML_TYPE_F32;
    else if (storage == FluxImage3WeightStorage::bfloat16) type = GGML_TYPE_BF16;
    auto* tensor = ggml_new_tensor_2d(storage_->tensors.get(), type, input, output);
    ggml_set_name(tensor, name.c_str());
    locations.push_back({tensor, stored, data_start + relative});
    return tensor;
  };
  const auto block = [&](const std::string& prefix) {
    return FluxImage3BlockWeights{weight(prefix + "q_proj.weight", kHidden, kHidden), weight(prefix + "k_proj.weight", kHidden, kHidden),
                                  weight(prefix + "v_proj.weight", kHidden, kHidden), weight(prefix + "norm.query_norm.scale", 128, 1),
                                  weight(prefix + "norm.key_norm.scale", 128, 1), weight(prefix + "attn_out.weight", kHidden, kHidden),
                                  weight(prefix + "mlp_in.weight", kHidden, 2 * kMlp), weight(prefix + "mlp_out.weight", kMlp, kHidden)};
  };
  constexpr std::array<const char*, 3> labels{"image", "image_cond", "txt"};
  for (size_t mode = 0; mode < labels.size(); ++mode) {
    const std::string label = labels[mode];
    auto& blocks = storage_->early[mode];
    const bool text = mode == 2;
    const auto prefix = text ? "txt_mode_blocks." : "content_mode_blocks." + label + '.';
    for (int i = 0; i < kEarlyBlocks; ++i) blocks.push_back(block(prefix + std::to_string(i) + '.'));
    auto* projection = text ? weight("txt_in.weight", 20480, kHidden) : weight("emb_in." + label + ".weight", 128, kHidden);
    streams_[mode] = {nullptr, nullptr, {}, projection,
                      weight("early_stream_modulations." + label + ".lin.weight", kHidden, 3 * kHidden),
                      weight("single_stream_modulations." + label + ".lin.weight", kHidden, 3 * kHidden), blocks};
  }
  for (int i = 0; i < kSharedBlocks; ++i) storage_->shared.push_back(block("single_blocks." + std::to_string(i) + '.'));
  denoiser_.time_in = weight("time_in.in_layer.weight", 256, kHidden);
  denoiser_.time_out = weight("time_in.out_layer.weight", kHidden, kHidden);
  if (ggml_get_tensor(source.get(), "ref_time_in.in_layer.weight")) {
    denoiser_.reference_time_in = weight("ref_time_in.in_layer.weight", 256, kHidden);
    denoiser_.reference_time_out = weight("ref_time_in.out_layer.weight", kHidden, kHidden);
  }
  denoiser_.final_modulation = weight("final_layer.image.adaLN_modulation.1.weight", kHidden, 2 * kHidden);
  denoiser_.final_projection = weight("final_layer.image.linear.weight", kHidden, 128);
  denoiser_.joint_blocks = storage_->shared;

  if (cpu_repack) {
    if (storage != FluxImage3WeightStorage::packed || !ggml_backend_is_cpu(backend))
      throw std::invalid_argument("FLUX cpu_repack needs weight_storage packed on a CPU device");
    auto* type = cpu_repack_type(backend);
    if (!type) throw std::runtime_error("FLUX cpu_repack: this GGML CPU backend has no CPU_REPACK buffer");
    std::vector<ggml_tensor*> picked;
    size_t bytes = 0;
    const size_t alignment = ggml_backend_buft_get_alignment(type);
    for (const auto& location : locations) {
      auto* tensor = location.tensor;
      if ((tensor->type == GGML_TYPE_Q4_K || tensor->type == GGML_TYPE_Q4_0) && tensor->ne[1] % 8 == 0) {
        picked.push_back(tensor);
        bytes += GGML_PAD(ggml_backend_buft_get_alloc_size(type, tensor), alignment);
      }
    }
    if (!picked.empty()) {
      storage_->repacked.reset(ggml_backend_buft_alloc_buffer(type, bytes));
      if (!storage_->repacked) throw std::runtime_error("FLUX cpu_repack buffer allocation failed");
      auto allocator = ggml_tallocr_new(storage_->repacked.get());
      for (auto* tensor : picked) {
        if (ggml_tallocr_alloc(&allocator, tensor) != GGML_STATUS_SUCCESS || !tensor->extra)
          throw std::runtime_error(std::string("FLUX cpu_repack has no kernel layout for ") + tensor->name);
      }
      ggml_backend_buffer_set_usage(storage_->repacked.get(), GGML_BACKEND_BUFFER_USAGE_WEIGHTS);
    }
  }
  // Everything not repacked (all of it without cpu_repack) goes to the backend's default buffer.
  storage_->buffer.reset(ggml_backend_alloc_ctx_tensors(storage_->tensors.get(), backend));
  if (!storage_->buffer) throw std::runtime_error("FLUX.3 weights do not fit on the selected backend");
  ggml_backend_buffer_set_usage(storage_->buffer.get(), GGML_BACKEND_BUFFER_USAGE_WEIGHTS);
  const bool plain_cpu_buffer =
      ggml_backend_buffer_get_type(storage_->buffer.get()) == ggml_backend_cpu_buffer_type();
  std::ifstream input(path, std::ios::binary);
  constexpr size_t kScratch = 4 * 1024 * 1024;
  std::vector<char> bytes(kScratch), whole;
  std::vector<float> decoded;
  std::vector<ggml_bf16_t> bfloat;
  for (const auto& location : locations) {
    const auto stored_type = location.stored->type;
    const auto* traits = ggml_get_type_traits(stored_type);
    const size_t bytes_per_block = ggml_type_size(stored_type);
    const auto chunk_size = kScratch / bytes_per_block * bytes_per_block;
    const size_t bytes_total = ggml_nbytes(location.stored);
    input.seekg(location.offset);
    if (storage_->repacked && location.tensor->buffer == storage_->repacked.get()) {
      // The repack buffer converts a tensor in one set call, so read it whole.
      whole.resize(bytes_total);
      if (!input.read(whole.data(), std::streamsize(bytes_total))) throw std::runtime_error("FLUX.3 GGUF tensor read failed");
      ggml_backend_tensor_set(location.tensor, whole.data(), 0, bytes_total);
      continue;
    }
    // The plain CPU buffer's tensor setter only copies bytes.
    if (plain_cpu_buffer && location.tensor->type == stored_type) {
      if (!input.read(static_cast<char*>(location.tensor->data), std::streamsize(bytes_total)))
        throw std::runtime_error("FLUX.3 GGUF tensor read failed");
      continue;
    }
    size_t write_offset = 0;
    for (size_t offset = 0; offset < bytes_total;) {
      const auto count = std::min(chunk_size, bytes_total - offset);
      if (!input.read(bytes.data(), count)) throw std::runtime_error("FLUX.3 GGUF tensor read failed");
      if (location.tensor->type == stored_type) {
        ggml_backend_tensor_set(location.tensor, bytes.data(), write_offset, count);
        write_offset += count;
      } else {
        const auto elements = count / bytes_per_block * ggml_blck_size(stored_type);
        decoded.resize(elements);
        if (stored_type == GGML_TYPE_F32) {
          std::memcpy(decoded.data(), bytes.data(), count);
        } else {
          if (!traits || !traits->to_float) throw std::runtime_error("cannot expand FLUX.3 GGUF tensor to FP32");
          traits->to_float(bytes.data(), decoded.data(), elements);
        }
        if (location.tensor->type == GGML_TYPE_BF16) {
          bfloat.resize(elements);
          ggml_fp32_to_bf16_row(decoded.data(), bfloat.data(), elements);
          ggml_backend_tensor_set(location.tensor, bfloat.data(), write_offset, elements * sizeof(ggml_bf16_t));
          write_offset += elements * sizeof(ggml_bf16_t);
        } else {
          ggml_backend_tensor_set(location.tensor, decoded.data(), write_offset, elements * sizeof(float));
          write_offset += elements * sizeof(float);
        }
      }
      offset += count;
    }
  }
}

FluxImage3Checkpoint::~FluxImage3Checkpoint() = default;

}  // namespace vc::media

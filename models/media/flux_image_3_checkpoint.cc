#include "flux_image_3_checkpoint.h"

#include "cpu_gemm.h"
#include "fast_f16_sums.h"
#include "parallel_load.h"
#include "registered_memory.h"
#include "vc/file_range.h"

#if defined(MM_FLUX_APPLE_SME)
#include "flux_image_3_sme.h"
#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>
#endif

#include <ggml.h>
#include <ggml-alloc.h>
#include <ggml-backend.h>
#include "ggml_cpu_backend.h"
#include <gguf.h>

#include <algorithm>
#include <cstring>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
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
  bool rotary;  // rows (query and key features, or their norm scale) go to half-split order
};

#if defined(MM_FLUX_APPLE_SME)
// Unchanged matrices can use their file pages directly. The mapping outlives the GGML buffer and its tensors.
struct WeightMapping {
  void* base = MAP_FAILED;
  size_t bytes = 0;

  ~WeightMapping() {
    if (base != MAP_FAILED) munmap(base, bytes);
  }

  bool map(const std::filesystem::path& path, size_t size) {
    const int fd = ::open(path.c_str(), O_RDONLY | O_CLOEXEC);
    if (fd < 0) return false;
    struct stat info{};
    if (fstat(fd, &info) == 0 && S_ISREG(info.st_mode) && info.st_size >= 0 && size_t(info.st_size) == size) {
      base = mmap(nullptr, size, PROT_READ, MAP_PRIVATE, fd, 0);
      bytes = size;
    }
    ::close(fd);
    return base != MAP_FAILED;
  }
};
#endif

// Moves each 128-wide head from adjacent rotary pairs (0 1)(2 3)... to half-split pairs (0 64)(1 65)..., the layout of
// ggml's multi-axis RoPE. Query and key move alike, so their dot products stay the same.
void half_split_pairs(const char* source, char* target, size_t features, size_t bytes_per_feature) {
  constexpr size_t kHead = 128;
  for (size_t i = 0; i < features; ++i) {
    const size_t slot = i / kHead * kHead + i % kHead / 2 + i % 2 * (kHead / 2);
    std::memcpy(target + slot * bytes_per_feature, source + i * bytes_per_feature, bytes_per_feature);
  }
}

// Fills the tensors from the file. repacked: the CPU_REPACK buffer, or null.
void load(const std::filesystem::path& path, ggml_backend* backend, std::span<const TensorSource> locations,
          const ggml_backend_buffer* repacked, bool cpu_gemm) {
  // One reader leaves an NVMe disk mostly idle. Copies to CUDA and to plain memory are safe from several threads.
  const size_t readers = is_cuda(ggml_backend_get_device(backend)) || is_cpu_backend(backend) ? 8 : 1;
  constexpr size_t kScratch = 4 * 1024 * 1024;
  parallel_load(locations.size(), readers, [&] {
    return [&, input = vc::FileRange(path), bytes = std::vector<char>(kScratch), whole = std::vector<char>(),
            decoded = std::vector<float>(), bfloat = std::vector<ggml_bf16_t>()](size_t index) mutable {
      const auto& location = locations[index];
      const auto source_type = location.stored->type;
      const auto target_type = location.tensor->type;
      const auto* traits = ggml_get_type_traits(source_type);
      const int64_t width = location.stored->ne[0];
      const size_t source_row = ggml_row_size(source_type, width);
      const size_t target_row = ggml_row_size(target_type, width);
      const size_t bytes_total = ggml_nbytes(location.stored);
      if (repacked && location.tensor->buffer == repacked) {
        // The repack buffer converts a tensor in one set call, so read it whole.
        whole.resize(bytes_total);
        if (input.read(location.offset, whole.data(), bytes_total) != bytes_total)
          throw std::runtime_error("FLUX.3 GGUF tensor read failed");
        ggml_backend_tensor_set(location.tensor, whole.data(), 0, bytes_total);
        return;
      }
      int64_t first_row = 0;
      const auto store = [&](const char* source, int64_t rows) {
        const auto elements = rows * width;
        const void* converted = source;
        // BF16 values that become F16 on the GPU (bfloat16_bytes) go there as they are
        const bool as_stored = target_type == GGML_TYPE_F16 && source_type == GGML_TYPE_BF16;
        if (target_type != source_type && !as_stored) {
          decoded.resize(elements);
          if (source_type == GGML_TYPE_F32) {
            std::memcpy(decoded.data(), source, elements * sizeof(float));
          } else {
            if (!traits || !traits->to_float) throw std::runtime_error("cannot expand FLUX.3 GGUF tensor to FP32");
            traits->to_float(source, decoded.data(), elements);
          }
          converted = decoded.data();
          if (target_type == GGML_TYPE_BF16) {
            bfloat.resize(elements);
            ggml_fp32_to_bf16_row(decoded.data(), bfloat.data(), elements);
            converted = bfloat.data();
          }
        }
        ggml_backend_tensor_set(location.tensor, converted, first_row * target_row, rows * target_row);
        first_row += rows;
      };
      if (location.rotary) {
        whole.resize(2 * bytes_total);
        if (input.read(location.offset, whole.data(), bytes_total) != bytes_total)
          throw std::runtime_error("FLUX.3 GGUF tensor read failed");
        // a projection holds one feature per row, a norm scale one per element
        const auto rows = location.stored->ne[1];
        const auto features = size_t(rows > 1 ? rows : width);
        half_split_pairs(whole.data(), whole.data() + bytes_total, features, bytes_total / features);
        store(whole.data() + bytes_total, rows);
        return;
      }
      for (int64_t row = 0; row < location.stored->ne[1];) {
        const auto rows = std::min<int64_t>(std::max<size_t>(1, kScratch / source_row), location.stored->ne[1] - row);
        const size_t count = rows * source_row;
        if (bytes.size() < count) bytes.resize(count);
        if (input.read(location.offset + row * source_row, bytes.data(), count) != count)
          throw std::runtime_error("FLUX.3 GGUF tensor read failed");
        store(bytes.data(), rows);
        row += rows;
      }
      if (cpu_gemm) cpu_gemm_pack_weight(cpu_gemm_kernel(), location.tensor);
    };
  });
}

// The weights of one block, when they are in a buffer apart from the other weights (lendable).
struct BlockSource {
  std::unique_ptr<ggml_context, decltype(&ggml_free)> context;
  std::vector<TensorSource> locations;
  std::vector<ggml_tensor*> bfloat16_bytes;
};

}  // namespace

struct FluxImage3Checkpoint::Storage {
#if defined(MM_FLUX_APPLE_SME)
  WeightMapping mapping;
  std::unique_ptr<ggml_backend_buffer, decltype(&ggml_backend_buffer_free)> mapped{nullptr, &ggml_backend_buffer_free};
#endif
  std::unique_ptr<ggml_context, decltype(&ggml_free)> tensors{
      ggml_init({1024 * ggml_tensor_overhead(), nullptr, true}), &ggml_free};
  std::unique_ptr<ggml_backend_buffer, decltype(&ggml_backend_buffer_free)> buffer{nullptr, &ggml_backend_buffer_free};
  std::unique_ptr<ggml_backend_buffer, decltype(&ggml_backend_buffer_free)> repacked{nullptr, &ggml_backend_buffer_free};
  // The blocks that take turns, in host memory.
  std::unique_ptr<ggml_context, decltype(&ggml_free)> waiting{nullptr, &ggml_free};
  std::unique_ptr<ggml_backend_buffer, decltype(&ggml_backend_buffer_free)> waiting_buffer{nullptr, &ggml_backend_buffer_free};
  std::unique_ptr<RegisteredMemory> waiting_registered;  // in place of waiting_buffer
  std::array<std::vector<FluxImage3BlockWeights>, 3> early;
  std::vector<FluxImage3BlockWeights> shared;
  // lendable: the blocks, the early ones of each stream first, then the joint ones; in one buffer until lend_source()
  // divides it
  std::vector<BlockSource> blocks;
  std::unique_ptr<ggml_backend_buffer, decltype(&ggml_backend_buffer_free)> blocks_buffer{nullptr, &ggml_backend_buffer_free};
  std::filesystem::path path;
  std::unique_ptr<ggml_context, decltype(&ggml_free)> file{nullptr, &ggml_free};  // the tensors as the file has them
  ggml_backend* backend = nullptr;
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
                                           bool cpu_repack, bool fused, bool float16_blocks, bool cpu_gemm,
                                           bool lendable, int streamed_layers, ggml_backend* copies)
    : storage_(std::make_unique<Storage>()) {
  auto* const resident = storage_->tensors.get();
  if (!resident) throw std::runtime_error("could not allocate FLUX.3 checkpoint metadata");
  ggml_context* gguf_tensors = nullptr;
  const auto filename = path.u8string();
  std::unique_ptr<gguf_context, decltype(&gguf_free)> index(
      gguf_init_from_file(reinterpret_cast<const char*>(filename.c_str()), {true, &gguf_tensors}), &gguf_free);
  std::unique_ptr<ggml_context, decltype(&ggml_free)> source(gguf_tensors, &ggml_free);
  if (!index || !source) throw std::runtime_error("could not read FLUX.3 GGUF");
  const auto file_size = std::filesystem::file_size(path);
  const auto data_start = gguf_get_data_offset(index.get());
  std::vector<TensorSource> locations;
  auto* sources = &locations;  // where the next weight is recorded
  const auto stored_type = [&](const ggml_tensor* stored) {
    if (stored->ne[1] == 1 || storage == FluxImage3WeightStorage::float32) return GGML_TYPE_F32;
    return storage == FluxImage3WeightStorage::bfloat16 ? GGML_TYPE_BF16 : stored->type;
  };
  std::vector<ggml_tensor*> bfloat16_bytes;  // F16 tensors that the file fills with BF16 values
  auto* halves = &bfloat16_bytes;             // where the next one of them is recorded
  const auto find = [&](const std::string& name, int64_t input, int64_t output) {
    auto* stored = ggml_get_tensor(source.get(), name.c_str());
    if (!stored || stored->ne[0] != input || stored->ne[1] != output || stored->ne[2] != 1 || stored->ne[3] != 1)
      throw std::runtime_error("missing or invalid FLUX.3 weight " + name);
    return stored;
  };
  const auto place = [&](const std::string& name, const ggml_tensor* stored, ggml_tensor* tensor, bool rotary) {
    const auto relative = gguf_get_tensor_offset(index.get(), gguf_find_tensor(index.get(), name.c_str()));
    if (data_start > file_size || relative > file_size - data_start ||
        ggml_nbytes(stored) > file_size - data_start - relative)
      throw std::runtime_error("FLUX.3 GGUF tensor points outside the file");
    ggml_set_name(tensor, name.c_str());
    sources->push_back({tensor, stored, data_start + relative, rotary});
  };
  const auto weight = [&](const std::string& name, int64_t input, int64_t output, bool rotary = false) {
    const auto* stored = find(name, input, output);
    auto* tensor = ggml_new_tensor_2d(resident, stored_type(stored), input, output);
    place(name, stored, tensor, rotary);
    return tensor;
  };
  // One matrix has one type, so a file that mixes types within a block keeps separate projections.
  for (auto* query = ggml_get_first_tensor(source.get()); fused && query; query = ggml_get_next_tensor(source.get(), query)) {
    const std::string_view name(query->name);
    constexpr std::string_view suffix = "q_proj.weight";
    if (!name.ends_with(suffix)) continue;
    const std::string prefix(name.substr(0, name.size() - suffix.size()));
    for (const char* part : {"k_proj.weight", "v_proj.weight", "mlp_in.weight"}) {
      const auto* other = ggml_get_tensor(source.get(), (prefix + part).c_str());
      fused = fused && other && stored_type(other) == stored_type(query);
    }
  }
  fused_ = fused;
  const auto block_weights = [&](const std::string& prefix, bool float16, ggml_context* home) {
    const auto norm = [&](const std::string& name) {
      const auto* stored = find(name, 128, 1);
      auto* tensor = ggml_new_tensor_2d(home, stored_type(stored), 128, 1);
      place(name, stored, tensor, fused);
      return tensor;
    };
    const auto block_type = [&](const ggml_tensor* stored) {
      const auto type = stored_type(stored);
      return float16 && storage == FluxImage3WeightStorage::packed && type == GGML_TYPE_BF16 ? GGML_TYPE_F16 : type;
    };
    FluxImage3BlockWeights result{};
    result.query_norm = norm(prefix + "norm.query_norm.scale");
    result.key_norm = norm(prefix + "norm.key_norm.scale");
    const auto matrix = [&](const std::string& name, int64_t input, int64_t output) {
      const auto* stored = find(name, input, output);
      auto* tensor = ggml_new_tensor_2d(home, block_type(stored), input, output);
      place(name, stored, tensor, false);
      if (tensor->type != stored_type(stored)) halves->push_back(tensor);
      return tensor;
    };
    result.attention_out = matrix(prefix + "attn_out.weight", kHidden, kHidden);
    result.mlp_out = matrix(prefix + "mlp_out.weight", kMlp, kHidden);
    if (!fused) {
      result.query = matrix(prefix + "q_proj.weight", kHidden, kHidden);
      result.key = matrix(prefix + "k_proj.weight", kHidden, kHidden);
      result.value = matrix(prefix + "v_proj.weight", kHidden, kHidden);
      result.mlp_in = matrix(prefix + "mlp_in.weight", kHidden, 2 * kMlp);
      return result;
    }
    const auto* query = find(prefix + "q_proj.weight", kHidden, kHidden);
    const auto* key = find(prefix + "k_proj.weight", kHidden, kHidden);
    const auto* value = find(prefix + "v_proj.weight", kHidden, kHidden);
    const auto* mlp_in = find(prefix + "mlp_in.weight", kHidden, 2 * kMlp);
    result.fused_in = ggml_new_tensor_2d(home, block_type(query), kHidden, 3 * kHidden + 2 * kMlp);
    if (result.fused_in->type != stored_type(query)) halves->push_back(result.fused_in);
    int64_t row = 0;
    const auto rows = [&](const char* name, const ggml_tensor* stored, bool rotary) {
      auto* part = ggml_view_2d(home, result.fused_in, kHidden, stored->ne[1], result.fused_in->nb[1],
                                row * result.fused_in->nb[1]);
      row += stored->ne[1];
      place(prefix + name, stored, part, rotary);
    };
    rows("q_proj.weight", query, true);
    rows("k_proj.weight", key, true);
    rows("v_proj.weight", value, false);
    rows("mlp_in.weight", mlp_in, false);
    return result;
  };
  const auto block = [&](const std::string& prefix, bool float16, ggml_context* home) {
    if (!lendable) return block_weights(prefix, float16, home);
    auto& own = storage_->blocks.emplace_back(
        BlockSource{{ggml_init({16 * ggml_tensor_overhead(), nullptr, true}), &ggml_free}, {}, {}});
    if (!own.context) throw std::runtime_error("could not allocate FLUX.3 checkpoint metadata");
    sources = &own.locations;
    halves = &own.bfloat16_bytes;
    const auto result = block_weights(prefix, float16, own.context.get());
    sources = &locations;
    halves = &bfloat16_bytes;
    return result;
  };
  constexpr std::array<const char*, 3> labels{"image", "image_cond", "txt"};
  for (size_t mode = 0; mode < labels.size(); ++mode) {
    const std::string label = labels[mode];
    auto& blocks = storage_->early[mode];
    const bool text = mode == 2;
    const auto prefix = text ? "txt_mode_blocks." : "content_mode_blocks." + label + '.';
    for (int i = 0; i < kEarlyBlocks; ++i)
      blocks.push_back(block(prefix + std::to_string(i) + '.', float16_blocks && !text, resident));
    auto* projection = text ? weight("txt_in.weight", 20480, kHidden) : weight("emb_in." + label + ".weight", 128, kHidden);
    streams_[mode] = {nullptr, nullptr, {}, projection,
                      weight("early_stream_modulations." + label + ".lin.weight", kHidden, 3 * kHidden),
                      weight("single_stream_modulations." + label + ".lin.weight", kHidden, 3 * kHidden), blocks};
  }
  auto* device = ggml_backend_get_device(backend);
  auto* host = !lendable && streamed_layers > 1 && !is_cpu_backend(backend) && !float16_blocks && SharedLayers::supported(backend)
      ? ggml_backend_dev_host_buffer_type(device) : nullptr;
  if (host) {
    storage_->waiting.reset(ggml_init({256 * ggml_tensor_overhead(), nullptr, true}));
    if (!storage_->waiting) throw std::runtime_error("could not allocate FLUX.3 checkpoint metadata");
    turns_ = SharedLayers::positions(std::min(streamed_layers, kSharedBlocks / 2), kSharedBlocks);
  }
  for (int i = 0; i < kSharedBlocks; ++i) {
    const bool turn = std::find(turns_.begin(), turns_.end(), i) != turns_.end();
    auto* home = turn ? storage_->waiting.get() : resident;
    storage_->shared.push_back(block("single_blocks." + std::to_string(i) + '.', float16_blocks, home));
  }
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
    if (storage != FluxImage3WeightStorage::packed || !is_cpu_backend(backend))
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
#if defined(MM_FLUX_APPLE_SME)
  if (storage == FluxImage3WeightStorage::packed && !lendable && !host && !cpu_repack && !fused && !cpu_gemm &&
      !float16_blocks && flux_sme::supported(backend) &&
      std::any_of(locations.begin(), locations.end(), [](const TensorSource& source) {
        return ggml_is_quantized(source.tensor->type);
      })) {
    // Some projections in a quantized checkpoint stay BF16. Keep the full-precision packs on their original path.
    packed_cpu_matmuls_ = true;
    ggml_backend_dev_props props{};
    ggml_backend_dev_get_props(device, &props);
    auto& file = storage_->mapping;
    if (props.caps.buffer_from_host_ptr && file.map(path, file_size)) {
      size_t largest = 0;
      for (const auto& source : locations) largest = std::max(largest, ggml_nbytes(source.tensor));
      storage_->mapped.reset(ggml_backend_dev_buffer_from_host_ptr(device, file.base, file.bytes, largest));
    }
    if (auto* mapped = storage_->mapped.get()) {
      ggml_backend_buffer_set_usage(mapped, GGML_BACKEND_BUFFER_USAGE_WEIGHTS);
      std::erase_if(locations, [&](const TensorSource& source) {
        auto* tensor = source.tensor;
        if (source.rotary || tensor->view_src || tensor->data || tensor->type != source.stored->type || tensor->ne[1] <= 1 ||
            ggml_nbytes(tensor) != ggml_nbytes(source.stored) || source.offset % 16 ||
            ggml_backend_buffer_get_alloc_size(mapped, tensor) > file.bytes - source.offset) return false;
        if (ggml_backend_tensor_alloc(mapped, tensor, static_cast<char*>(file.base) + source.offset) != GGML_STATUS_SUCCESS)
          throw std::runtime_error("could not bind a FLUX.3 weight to its GGUF pages");
        return true;
      });
    }
  }
#endif
  // The backend allocates only tensors without existing storage.
  storage_->buffer.reset(ggml_backend_alloc_ctx_tensors(storage_->tensors.get(), backend));
  if (!storage_->buffer) throw std::runtime_error("FLUX.3 weights do not fit on the selected backend");
  ggml_backend_buffer_set_usage(storage_->buffer.get(), GGML_BACKEND_BUFFER_USAGE_WEIGHTS);
  if (host) {
    storage_->waiting_registered = RegisteredMemory::create(storage_->waiting.get(), device, true);
    if (!storage_->waiting_registered) {
      storage_->waiting_buffer.reset(ggml_backend_alloc_ctx_tensors_from_buft(storage_->waiting.get(), host));
      if (!storage_->waiting_buffer) throw std::runtime_error("no page-locked host memory for the FLUX.3 layers that take turns");
    }
  }
  if (lendable) {
    storage_->path = path;
    storage_->backend = backend;
    storage_->file = std::move(source);
    auto* type = ggml_backend_get_default_buffer_type(backend);
    size_t bytes = 0;
    for (const auto& own : storage_->blocks) bytes += ggml_backend_alloc_ctx_tensors_from_buft_size(own.context.get(), type);
    storage_->blocks_buffer.reset(ggml_backend_buft_alloc_buffer(type, bytes));
    if (!storage_->blocks_buffer) throw std::runtime_error("FLUX.3 weights do not fit on the selected backend");
    ggml_backend_buffer_set_usage(storage_->blocks_buffer.get(), GGML_BACKEND_BUFFER_USAGE_WEIGHTS);
    auto places = ggml_tallocr_new(storage_->blocks_buffer.get());
    for (const auto& own : storage_->blocks)
      for (auto* tensor = ggml_get_first_tensor(own.context.get()); tensor; tensor = ggml_get_next_tensor(own.context.get(), tensor))
        if ((tensor->view_src ? ggml_backend_view_init(tensor) : ggml_tallocr_alloc(&places, tensor)) != GGML_STATUS_SUCCESS)
          throw std::runtime_error("FLUX.3 weights do not fit on the selected backend");
  }
  for (const auto& own : storage_->blocks) {
    locations.insert(locations.end(), own.locations.begin(), own.locations.end());
    bfloat16_bytes.insert(bfloat16_bytes.end(), own.bfloat16_bytes.begin(), own.bfloat16_bytes.end());
  }
  load(path, backend, locations, storage_->repacked.get(), cpu_gemm);
  bfloat16_to_float16_in_place(backend, bfloat16_bytes);
  if (!host) return;
  if (storage_->waiting_registered) storage_->waiting_registered->lock();  // without the lock the copies still work, only slower
  std::vector<std::vector<ggml_tensor**>> places;
  for (const int i : turns_) {
    auto& weights = storage_->shared[size_t(i)];
    auto& fields = places.emplace_back();
    for (auto** field : {&weights.query, &weights.key, &weights.value, &weights.query_norm, &weights.key_norm,
                         &weights.attention_out, &weights.mlp_in, &weights.mlp_out, &weights.fused_in})
      if (*field) fields.push_back(field);
  }
  shared_ = std::make_unique<SharedLayers>(backend, places, copies);
}

FluxImage3Checkpoint::~FluxImage3Checkpoint() = default;

LentBlocks::Source FluxImage3Checkpoint::lend_source() {
  LentBlocks::Source result;
  if (storage_->blocks.empty()) return result;
  std::vector<size_t> order;  // indices into storage_->blocks
  // The joint blocks first, spread over the graph (in bit-reversed order), so that each has time to be copied in.
  static_assert(kSharedBlocks <= 32);
  for (int reversed = 0; reversed < 32; ++reversed) {
    int i = 0;
    for (int bit = 0; bit < 5; ++bit) i |= (reversed >> bit & 1) << (4 - bit);
    if (i < kSharedBlocks) order.push_back(size_t(3 * kEarlyBlocks + i));
  }
  // then the early ones: of the references (the longest stream when they are many), the picture, the text
  for (const int mode : {1, 0, 2})
    for (int i = 0; i < kEarlyBlocks; ++i) order.push_back(size_t(mode * kEarlyBlocks + i));
  for (const size_t index : order) {
    const auto& weights = index < 3 * kEarlyBlocks ? storage_->early[index / kEarlyBlocks][index % kEarlyBlocks]
                                                   : storage_->shared[index - 3 * kEarlyBlocks];
    auto& tensors = result.tensors.emplace_back();
    for (auto* tensor : {weights.query, weights.key, weights.value, weights.query_norm, weights.key_norm,
                         weights.attention_out, weights.mlp_in, weights.mlp_out, weights.fused_in})
      if (tensor) tensors.push_back(tensor);
  }
  const auto forget = [](ggml_context* context) {  // the tensors leave their buffer, so that they can get another
    for (auto* tensor = ggml_get_first_tensor(context); tensor; tensor = ggml_get_next_tensor(context, tensor))
      tensor->buffer = nullptr, tensor->data = nullptr;
  };
  result.release = [this, forget] {
    for (const auto& own : storage_->blocks) forget(own.context.get());
    storage_->blocks_buffer.reset();
  };
  result.load = [this, forget, order](size_t i) {
    const auto& own = storage_->blocks[order[i]];
    forget(own.context.get());
    LentBlocks::Buffer card(ggml_backend_alloc_ctx_tensors(own.context.get(), storage_->backend), &ggml_backend_buffer_free);
    if (!card) return card;
    ggml_backend_buffer_set_usage(card.get(), GGML_BACKEND_BUFFER_USAGE_WEIGHTS);
    load(storage_->path, storage_->backend, own.locations, nullptr, false);
    try {
      bfloat16_to_float16_in_place(storage_->backend, own.bfloat16_bytes);
    } catch (const std::runtime_error&) {
      card.reset();  // the conversion's kernel found no room beside the block: the caller makes more
    }
    return card;
  };
  return result;
}

}  // namespace vc::media

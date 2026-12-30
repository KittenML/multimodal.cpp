#include "qwen_image_21_checkpoint.h"

#include "qwen_image_21_pipeline.h"  // QwenImage21OutOfMemory

#include "cpu_gemm.h"
#include "fast_f16_sums.h"
#include "ggml_cpu_backend.h"
#include "minimax_h3_weights.h"
#include "vc/file_range.h"
#include "weight_ring.h"

#include <ggml.h>
#include <ggml-alloc.h>
#include <ggml-backend.h>
#include <ggml-cpu.h>
#include <nlohmann/json.hpp>

#include <algorithm>
#include <array>
#include <atomic>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <map>
#include <mutex>
#include <set>
#include <stdexcept>
#include <string>
#include <string_view>
#include <thread>

namespace vc::media {
namespace {

using Json = nlohmann::json;
constexpr int64_t kChannels = 4096;
constexpr int64_t kIntermediate = 3 * kChannels;

struct Shard {
  explicit Shard(const std::filesystem::path& path) : file(path), file_size(std::filesystem::file_size(path)) {
    std::array<unsigned char, 8> length_bytes{};
    if (file.read(0, length_bytes.data(), length_bytes.size()) != length_bytes.size())
      throw std::runtime_error("Qwen Image 2.1 Safetensors size read failed for " + path.string());
    uint64_t length = 0;
    for (size_t i = 0; i < length_bytes.size(); ++i) length |= uint64_t(length_bytes[i]) << (8 * i);
    if (length == 0 || length > file_size - length_bytes.size() || length > 100'000'000)
      throw std::runtime_error("Qwen Image 2.1 Safetensors header length is invalid in " + path.string());
    std::string bytes(length, '\0');
    if (file.read(length_bytes.size(), bytes.data(), length) != length)
      throw std::runtime_error("Qwen Image 2.1 Safetensors header read failed");
    header = Json::parse(bytes);
    data_start = length_bytes.size() + length;
  }

  vc::FileRange file;
  uint64_t file_size;
  Json header;
  uint64_t data_start;
};

struct WeightLocation {
  ggml_tensor* tensor;
  const vc::FileRange* file;
  uint64_t offset;
  size_t bytes;
  ggml_type stored;  // the type of the bytes in the file
  std::filesystem::path path;
};

// True if every F32 value has a zero low half, so it is a BF16 value.
bool exact_bf16(const char* bytes, size_t count) {
  uint32_t low = 0;
  for (size_t i = 0; i < count; ++i) {
    uint32_t bits;
    std::memcpy(&bits, bytes + i * sizeof(bits), sizeof(bits));
    low |= bits & 0xffffu;
  }
  return low == 0;
}

// A CPU buffer is plain memory, so a few threads read whole tensors straight into place, or through a small buffer when
// the tensor keeps another type than the file, and put them in the CPU GEMM's order.
void load_to_host(const std::vector<WeightLocation>& locations) {
  constexpr size_t kChunk = 8 * 1024 * 1024;
  std::atomic<size_t> next{0};
  std::mutex mutex;
  std::string error;
  const auto fail = [&](const std::string& reason) {
    next = locations.size();
    const std::lock_guard lock(mutex);
    if (error.empty()) error = reason;
  };
  const auto load = [&] {
    vc::FileRange file;
    std::filesystem::path open;
    std::vector<char> encoded;
    for (size_t i; (i = next++) < locations.size();) {
      const auto& location = locations[i];
      const std::string name = location.tensor->name;
      if (open != location.path) {
        open = location.path;
        file = vc::FileRange(open);
      }
      auto* data = static_cast<char*>(location.tensor->data);
      const auto type = location.tensor->type;
      if (type == location.stored) {
        if (file.read(location.offset, data, location.bytes) != location.bytes)
          return fail("Qwen Image 2.1 checkpoint read failed for " + name);
      } else {
        const auto to_float = location.stored == GGML_TYPE_BF16 ? nullptr : ggml_get_type_traits(location.stored)->to_float;
        const size_t block = ggml_type_size(location.stored), chunk = kChunk / block * block;
        encoded.resize(std::min(chunk, location.bytes));
        for (size_t position = 0; position < location.bytes; position += chunk) {
          const size_t count = std::min(chunk, location.bytes - position);
          if (file.read(location.offset + position, encoded.data(), count) != count)
            return fail("Qwen Image 2.1 checkpoint read failed for " + name);
          const size_t first = position / block * ggml_blck_size(location.stored), elements = count / block * ggml_blck_size(location.stored);
          if (type == GGML_TYPE_BF16) {  // only chosen for F32 files that hold BF16 values
            if (!exact_bf16(encoded.data(), elements)) return fail("Qwen Image 2.1 F32 weight " + name + " mixes BF16 and other values");
            ggml_fp32_to_bf16_row(reinterpret_cast<const float*>(encoded.data()), reinterpret_cast<ggml_bf16_t*>(data) + first, elements);
          } else if (location.stored == GGML_TYPE_BF16) {
            ggml_bf16_to_fp32_row(reinterpret_cast<const ggml_bf16_t*>(encoded.data()), reinterpret_cast<float*>(data) + first, elements);
          } else if (to_float) {
            to_float(encoded.data(), reinterpret_cast<float*>(data) + first, elements);
          } else {
            return fail("cannot widen Qwen Image weight " + name);
          }
        }
      }
      cpu_gemm_pack_weight(cpu_gemm_kernel(), location.tensor);
    }
  };
  const auto run = [&] {
    try {
      load();
    } catch (const std::exception& e) {
      fail(e.what());
    }
  };
  std::vector<std::thread> threads;
  for (unsigned i = 1; i < std::clamp(std::thread::hardware_concurrency(), 1u, 8u); ++i) threads.emplace_back(run);
  run();
  for (auto& thread : threads) thread.join();
  if (!error.empty()) throw std::runtime_error(error);
}

}  // namespace

ggml_type qwen_image_21_cpu_weight_type(ggml_type stored) {
  // A 16-bit weight stays as stored, so that a CPU reads it from the file's mapping. A widened copy is twice the size of
  // the file's weights and cannot be given back to the system; linear() widens one weight at a time instead.
  if (stored == GGML_TYPE_F16 || stored == GGML_TYPE_BF16) return stored;
  if (ggml_is_quantized(stored)) {
#ifdef MM_MEDIA_GGML_BACKEND_DL
    const auto registry = ggml_backend_reg_by_name("CPU");
    const auto type_traits = registry ? reinterpret_cast<decltype(&ggml_get_type_traits_cpu)>(
        ggml_backend_reg_get_proc_address(registry, "ggml_get_type_traits_cpu")) : nullptr;
    if (!type_traits) throw std::runtime_error("ggml CPU backend does not expose its type traits");
#else
    const auto type_traits = ggml_get_type_traits_cpu;
#endif
    const auto* traits = type_traits(stored);
    if (traits->vec_dot && type_traits(traits->vec_dot_type)->from_float) return stored;
  }
  // Widen dense weights to keep the activations in F32 on ggml's CPU path.
  return GGML_TYPE_F32;
}

namespace {
QwenImage21BlockWeights block_weights(const std::array<ggml_tensor*, 9>& t) {
  return {{t[0], t[1], t[2], t[3], t[4], t[5]}, {t[6], t[7], t[8]}};
}
}  // namespace

struct QwenImage21Checkpoint::Storage {
  std::unique_ptr<ggml_context, decltype(&ggml_free)> context{
      ggml_init({512 * ggml_tensor_overhead(), nullptr, true}), &ggml_free};
  std::unique_ptr<ggml_backend_buffer, decltype(&ggml_backend_buffer_free)> buffer{nullptr, &ggml_backend_buffer_free};
  std::unique_ptr<ggml_context, decltype(&ggml_free)> host{nullptr, &ggml_free};
  std::unique_ptr<ggml_backend_buffer, decltype(&ggml_backend_buffer_free)> host_buffer{nullptr, &ggml_backend_buffer_free};
  // The streamed blocks' norm scales: apart, because they are widened while the matrices above may be the file's own bytes.
  std::unique_ptr<ggml_context, decltype(&ggml_free)> scales{nullptr, &ggml_free};
  std::unique_ptr<ggml_backend_buffer, decltype(&ggml_backend_buffer_free)> scales_buffer{nullptr, &ggml_backend_buffer_free};
  std::vector<ggml_tensor*> host_blocks;
  // Host blocks that also have a copy on the device, and which ones have not.
  std::unique_ptr<ggml_context, decltype(&ggml_free)> copies{nullptr, &ggml_free};
  std::unique_ptr<ggml_backend_buffer, decltype(&ggml_backend_buffer_free)> copies_buffer{nullptr, &ggml_backend_buffer_free};
  std::vector<QwenImage21BlockWeights> device_blocks;
  std::vector<bool> staged_blocks;
  std::unique_ptr<MiniMaxH3Weights> mapped, pinned;  // Metal streams from the mapping; other devices from page-locked copies
  std::unique_ptr<MiniMaxH3Weights> in_place;  // CPU: the weights read from the mapping itself
  std::unique_ptr<ggml_backend_buffer, decltype(&ggml_backend_buffer_free)> in_place_buffer{nullptr, &ggml_backend_buffer_free};
  std::array<ggml_tensor*, 9> slot{};
  std::array<bool, 9> slot_bfloat16{};  // which positions are F16 on the device and BF16 on the host
  // The spare blocks' matrices, and for each whether it is F16 on the device and BF16 in the page-locked copy.
  std::unique_ptr<ggml_context, decltype(&ggml_free)> spare{nullptr, &ggml_free};
  std::unique_ptr<ggml_backend_buffer, decltype(&ggml_backend_buffer_free)> spare_buffer{nullptr, &ggml_backend_buffer_free};
  std::vector<std::pair<ggml_tensor*, bool>> spares;
  std::unique_ptr<ggml_backend, decltype(&ggml_backend_free)> spare_queue{nullptr, &ggml_backend_free};
  int first_spare = QwenImage21Checkpoint::kBlocks;
  bool spare_copied = true, spare_bfloat16 = false;  // the spare tensors have their bytes; those hold BF16 ones
  QwenImage21BlockWeights staged{};
  ggml_backend* backend{};
};

QwenImage21Checkpoint::QwenImage21Checkpoint(const std::filesystem::path& transformer,
                                             ggml_backend* backend, bool widen_cpu_weights, bool stream_blocks,
                                             bool float16_blocks, WeightRing* ring, int spare_blocks)
    : storage_(std::make_unique<Storage>()) {
  if (!storage_->context) throw std::runtime_error("could not allocate Qwen Image 2.1 checkpoint metadata");
  // transformer is either a converted GGUF file or the publisher's Safetensors directory.
  const bool gguf = transformer.extension() == ".gguf";
  std::map<std::string, GgufRecord, std::less<>> records;
  vc::FileRange gguf_file;
  Json files;
  if (gguf) {
    records = read_gguf_records(transformer);
    gguf_file = vc::FileRange(transformer);
    if (!gguf_file) throw std::runtime_error("could not open Qwen Image 2.1 transformer GGUF");
  } else {
    std::ifstream index_file(transformer / "diffusion_pytorch_model.safetensors.index.json");
    if (!index_file) throw std::runtime_error("Qwen Image 2.1 transformer checkpoint index is missing");
    files = Json::parse(index_file).at("weight_map");
  }
  std::map<std::string, Shard> shards;
  std::vector<WeightLocation> locations;
  bool announced = false;
  // Streamed blocks live in page-locked host memory and cross PCIe once per block per step. An F32 GGUF that was
  // widened from the BF16 checkpoint carries no more information than BF16, so those blocks are stored as BF16
  // (checked exact while loading) and the graph widens them back to F32 on the device before each FP32 matmul
  // (cast_denoise_weights). This halves the pinned host memory and the upload bytes; the FP32 arithmetic is unchanged.
  bool narrow_streamed = false;
  bool float16 = false;  // for the matrices of the blocks
  // On the CPU, such an F32 file is held as BF16 too when the CPU GEMM reads it: half the memory and the same products.
  const bool cpu = is_cpu_backend(backend) && !stream_blocks;
  // Whether the start of every F32 matrix holds BF16 values only; loading checks the rest.
  const auto from_bfloat16 = [&] {
    std::vector<char> sample(1 << 16);
    for (const auto& [name, record] : records) {
      if (record.type != GGML_TYPE_F32 || record.dimensions != 2) continue;
      const size_t bytes = std::min<size_t>(sample.size(), record.bytes);
      if (gguf_file.read(record.offset, sample.data(), bytes) != bytes ||
          !exact_bf16(sample.data(), bytes / sizeof(float)))
        return false;
    }
    return true;
  };
  const bool narrow_cpu = cpu && !widen_cpu_weights && cpu_gemm_kernel() != CpuGemm::none && from_bfloat16();
  auto* tensors = storage_->context.get();
  // Vectors stay out of the buffers that hold a file's bytes as they are or that are freed.
  const auto place = [&](int64_t rows) {
    if (rows > 1) return tensors;
    return tensors == storage_->host.get() ? storage_->scales.get() : storage_->context.get();
  };
  const auto weight = [&](const std::string& name, int64_t width, int64_t rows) {
    // One-dimensional weights (norm scales) are always expanded to float32, as before.
    const auto type_for = [&](bool one_dimensional, ggml_type stored) {
      if ((narrow_streamed || narrow_cpu) && !one_dimensional && stored == GGML_TYPE_F32) return GGML_TYPE_BF16;
      if (one_dimensional) return GGML_TYPE_F32;
      if (float16 && stored == GGML_TYPE_BF16) return GGML_TYPE_F16;
      return widen_cpu_weights ? qwen_image_21_cpu_weight_type(stored) : stored;
    };
    const size_t bytes = width * rows * sizeof(ggml_bf16_t);
    if (gguf) {
      const auto found = records.find(name);
      if (found == records.end()) throw std::runtime_error("Qwen Image 2.1 GGUF is missing " + name);
      const auto& record = found->second;
      if (record.shape[0] != width || record.shape[1] != rows || record.shape[2] != 1 || record.shape[3] != 1 ||
          record.bytes != ggml_row_size(record.type, width) * rows || !ggml_get_type_traits(record.type))
        throw std::runtime_error("unexpected Qwen Image 2.1 GGUF shape or precision for " + name);
      const auto type = type_for(record.dimensions == 1, record.type);
      if (record.type != GGML_TYPE_BF16 && type == record.type && !announced) {
        announced = true;
        std::fprintf(stderr, "{\"event\":\"route_fallback\",\"model\":\"qwen-image-2.1\",\"detail\":\"transformer GGUF holds "
                             "%s weights; the GGML graph reads them as stored\"}\n", ggml_type_name(record.type));
      }
      auto* tensor = ggml_new_tensor_2d(place(rows), type, width, rows);
      ggml_set_name(tensor, name.c_str());
      locations.push_back({tensor, &gguf_file, record.offset, record.bytes, record.type, transformer});
      return tensor;
    }
    const auto filename = files.at(name).get<std::string>();
    if (filename.empty() || std::filesystem::path(filename).filename() != filename)
      throw std::runtime_error("Qwen Image 2.1 checkpoint shard must be addressed by filename");
    auto& shard = shards.try_emplace(filename, transformer / filename).first->second;
    const auto& record = shard.header.at(name);
    const auto& shape = record.at("shape");
    const bool shape_ok = (shape.size() == 2 && shape[0] == rows && shape[1] == width) ||
                          (rows == 1 && shape.size() == 1 && shape[0] == width);
    if (!shape_ok || record.at("dtype") != "BF16")
      throw std::runtime_error("unexpected Qwen Image 2.1 checkpoint shape or precision for " + name);
    const auto start = record.at("data_offsets").at(0).get<uint64_t>();
    const auto end = record.at("data_offsets").at(1).get<uint64_t>();
    if (start > end || end > shard.file_size - shard.data_start || end - start != bytes)
      throw std::runtime_error("Qwen Image 2.1 checkpoint tensor exceeds its shard for " + name);
    auto* tensor = ggml_new_tensor_2d(place(rows), type_for(shape.size() == 1, GGML_TYPE_BF16), width, rows);
    ggml_set_name(tensor, name.c_str());
    locations.push_back({tensor, &shard.file, shard.data_start + start, bytes, GGML_TYPE_BF16, transformer / filename});
    return tensor;
  };

  projection_ = {weight("txt_in.text_norm.weight", kChannels, 1),
                 weight("txt_in.in_layer.weight", kChannels, kChannels),
                 weight("txt_in.out_layer.weight", kChannels, kChannels),
                 weight("img_in.weight", 64, kChannels),
                 weight("time_text_embed.timestep_embedder.linear_1.weight", 256, kChannels),
                 weight("time_text_embed.timestep_embedder.linear_2.weight", kChannels, kChannels),
                 weight("modulation.1.weight", kChannels, 4 * kChannels),
                 weight("norm_out.linear.weight", kChannels, kChannels),
                 weight("proj_out.weight", kChannels, 64)};
  const auto resident = locations.size();
  const auto as_stored = [](const WeightLocation& location) {
    return location.tensor->type == location.stored ||
           (location.tensor->type == GGML_TYPE_F16 && location.stored == GGML_TYPE_BF16);
  };
  if (stream_blocks) {
    storage_->host.reset(ggml_init({512 * ggml_tensor_overhead(), nullptr, true}));
    storage_->scales.reset(ggml_init({128 * ggml_tensor_overhead(), nullptr, true}));
    if (!storage_->host || !storage_->scales) throw std::runtime_error("could not allocate Qwen Image 2.1 staged block metadata");
    tensors = storage_->host.get();
    // ROCm (RX 7900 XTX: peak RSS 28,278 -> 15,068 MiB, 13% faster) and CUDA; identical pictures on both.
    const std::string_view backend_name = backend ? ggml_backend_name(backend) : "";
    narrow_streamed = gguf && !widen_cpu_weights && (backend_name.starts_with("ROCm") || backend_name.starts_with("CUDA")) &&
                      from_bfloat16();
  }
  float16 = float16_blocks;
  auto* host_type = cpu || stream_blocks ? nullptr : ggml_backend_dev_host_buffer_type(ggml_backend_get_device(backend));
  const int first_spare = host_type ? kBlocks - std::clamp(spare_blocks, 0, kBlocks) : kBlocks;
  if (first_spare < kBlocks) {
    storage_->spare.reset(ggml_init({kBlocks * 9 * ggml_tensor_overhead(), nullptr, true}));
    if (!storage_->spare) throw std::runtime_error("could not allocate Qwen Image 2.1 spare block metadata");
  }
  storage_->backend = backend;
  blocks_.reserve(kBlocks);
  for (int index = 0; index < kBlocks; ++index) {
    if (!stream_blocks) tensors = index < first_spare ? storage_->context.get() : storage_->spare.get();
    const auto prefix = "transformer_blocks." + std::to_string(index) + '.';
    const QwenImage21AttentionWeights attn{weight(prefix + "attn.to_q.weight", kChannels, kChannels),
                                          weight(prefix + "attn.to_k.weight", kChannels, kChannels),
                                          weight(prefix + "attn.to_v.weight", kChannels, kChannels),
                                          weight(prefix + "attn.to_out.0.weight", kChannels, kChannels),
                                          weight(prefix + "attn.norm_q.weight", 128, 1),
                                          weight(prefix + "attn.norm_k.weight", 128, 1)};
    blocks_.push_back({attn, {weight(prefix + "img_mlp.proj.weight", kChannels, kIntermediate),
                              weight(prefix + "img_mlp.gate_layer.weight", kChannels, kIntermediate),
                              weight(prefix + "img_mlp.out.weight", kIntermediate, kChannels)}});
  }
  storage_->device_blocks = blocks_;
  storage_->staged_blocks.assign(kBlocks, stream_blocks);
  bf16_arithmetic_ = std::ranges::all_of(locations, [](const WeightLocation& location) {
    return location.tensor->ne[1] == 1 || location.stored == GGML_TYPE_BF16 || location.stored == GGML_TYPE_Q8_0;
  });

  if (stream_blocks) {
    auto& slot = storage_->slot;
    for (size_t i = 0; i < slot.size(); ++i) {
      const auto& first = locations[resident + i];
      slot[i] = ggml_dup_tensor(storage_->context.get(), first.tensor);
      storage_->slot_bfloat16[i] = first.tensor->type == GGML_TYPE_F16 && first.stored == GGML_TYPE_BF16;
    }
    for (size_t i = resident; i < locations.size(); ++i) storage_->host_blocks.push_back(locations[i].tensor);
    storage_->staged = block_weights(slot);
    // Page-locked host memory lets each block upload run at full PCIe bandwidth and asynchronously.
    auto* device = ggml_backend_get_device(backend);
    auto* pinned = ggml_backend_dev_host_buffer_type(device);
    const auto matrix = [](const WeightLocation& location) { return location.tensor->ne[1] > 1; };
    if (pinned) {
      storage_->scales_buffer.reset(ggml_backend_alloc_ctx_tensors_from_buft(storage_->scales.get(), pinned));
      const auto host = locations.begin() + resident;
      // An F32 matrix that pinned memory holds as BF16 is narrowed by the same threads that read it.
      const auto narrowed = [&](const WeightLocation& location) {
        return narrow_streamed && location.stored == GGML_TYPE_F32 && location.tensor->type == GGML_TYPE_BF16;
      };
      if (std::all_of(host, locations.end(), [&](const auto& location) {
            return !matrix(location) || as_stored(location) || narrowed(location);
          })) {
        // Threads read the file into ordinary memory and lock it once: the driver's allocator took 9 s for these 13 GiB.
        const auto path = gguf ? transformer : transformer / "diffusion_pytorch_model.safetensors.index.json";
        storage_->pinned = std::make_unique<MiniMaxH3Weights>(path);
        storage_->pinned->pin(pinned, [](std::string_view name) {
          return name.starts_with("transformer_blocks.") && name.find(".norm_") == std::string_view::npos;
        }, false, narrow_streamed);
        // BF16, F16 and quantised files have nothing to narrow: they load as before and say nothing.
        if (std::any_of(host, locations.end(), [&](const auto& location) { return matrix(location) && narrowed(location); }))
          std::fprintf(stderr, "{\"event\":\"route_detail\",\"model\":\"qwen-image-2.1\",\"detail\":\"streamed transformer "
                               "blocks are held as exact BF16 in pinned host memory and widened to F32 on the device\"}\n");
        for (auto at = host; at != locations.end(); ++at)
          if (matrix(*at)) at->tensor->data = const_cast<uint8_t*>(storage_->pinned->at(at->tensor->name).data);
        locations.erase(std::remove_if(host, locations.end(), matrix), locations.end());
      } else {
        storage_->host_buffer.reset(ggml_backend_alloc_ctx_tensors_from_buft(storage_->host.get(), pinned));
      }
      if (!storage_->scales_buffer || !(storage_->pinned || storage_->host_buffer))
        throw std::runtime_error("Qwen Image 2.1 staged host weights do not fit in memory");
    } else {
      auto* registry = ggml_backend_dev_backend_reg(device);
      if (!registry || std::string_view(ggml_backend_reg_name(registry)) != "MTL")
        throw std::invalid_argument("Qwen Image block staging requires an accelerator with pinned host memory");
      for (size_t i = 0; i < storage_->host_blocks.size(); ++i) {
        if (storage_->host_blocks[i]->type != slot[i % slot.size()]->type)
          throw std::invalid_argument("Qwen Image mapped block staging requires matching tensor types across blocks");
      }
      const auto path = gguf ? transformer : transformer / "diffusion_pytorch_model.safetensors.index.json";
      storage_->mapped = std::make_unique<MiniMaxH3Weights>(path, true);
      locations.resize(resident);
      std::fprintf(stderr, "{\"event\":\"route_detail\",\"model\":\"qwen-image-2.1\",\"detail\":\"Metal streams "
                           "transformer blocks from mapped weights\"}\n");
    }
  }
  // A weight that the CPU reads as stored stays in the file's mapping. The CPU GEMM then reads BF16 ones unpacked.
  if (cpu && gguf) {
    std::vector<std::pair<std::string, ggml_tensor*>> stored;
    std::erase_if(locations, [&](const WeightLocation& location) {
      if (location.tensor->type != location.stored) return false;
      stored.emplace_back(location.tensor->name, location.tensor);
      return true;
    });
    storage_->in_place = std::make_unique<MiniMaxH3Weights>(transformer);
    storage_->in_place_buffer.reset(storage_->in_place->place(stored));
  }
  // A CPU may read every weight from the file's mapping (F32, and 16-bit without our GEMM). ggml then allocates nothing.
  if (!cpu || !locations.empty()) {
    storage_->buffer.reset(ggml_backend_alloc_ctx_tensors(storage_->context.get(), backend));
    if (!storage_->buffer) throw std::runtime_error("Qwen Image 2.1 checkpoint does not fit on the requested backend");
    ggml_backend_buffer_set_usage(storage_->buffer.get(), GGML_BACKEND_BUFFER_USAGE_WEIGHTS);
  }
  if (storage_->spare) {
    storage_->spare_buffer.reset(ggml_backend_alloc_ctx_tensors(storage_->spare.get(), backend));
    if (!storage_->spare_buffer) throw std::runtime_error("Qwen Image 2.1 checkpoint does not fit on the requested backend");
    ggml_backend_buffer_set_usage(storage_->spare_buffer.get(), GGML_BACKEND_BUFFER_USAGE_WEIGHTS);
  }
  const auto on_device = [&](const WeightLocation& location) {
    const auto* buffer = location.tensor->buffer;
    return buffer && (buffer == storage_->buffer.get() || buffer == storage_->spare_buffer.get());
  };
  const auto spare = [&](const WeightLocation& location) {
    return storage_->spare_buffer && location.tensor->buffer == storage_->spare_buffer.get();
  };
  if (std::all_of(locations.begin(), locations.end(), [&](const auto& location) { return !spare(location) || as_stored(location); }))
    for (const auto& location : locations)
      if (spare(location)) storage_->spares.emplace_back(location.tensor, location.tensor->type != location.stored);
  if (cpu) {
    load_to_host(locations);
    return;
  }
  // BF16 values that become F16 on the device cross the bus as they are.
  std::vector<ggml_tensor*> bfloat16_bytes;
  for (const auto& location : locations)
    if (on_device(location) && as_stored(location) && location.tensor->type != location.stored)
      bfloat16_bytes.push_back(location.tensor);
  auto* accelerator = ggml_backend_get_device(backend);
  if (gguf && WeightRing::available(accelerator)) {
    // Device weights kept at their stored type cross the bus from several reader threads; the loop below does the rest.
    const MiniMaxH3Weights mapped(transformer);
    std::vector<std::vector<WeightRing::Copy>> groups;
    std::vector<const MiniMaxH3Weight*> sources;
    const auto direct = [&](const WeightLocation& location) {
      return on_device(location) && as_stored(location);
    };
    for (const auto& location : locations) {
      if (!direct(location)) continue;
      sources.push_back(&mapped.at(location.tensor->name));
      groups.push_back({{location.tensor, sources.back()->data}});
    }
    std::erase_if(locations, direct);
    const auto own = ring ? nullptr : std::make_unique<WeightRing>(accelerator);
    (ring ? ring : own.get())->run(groups, [](size_t) {}, [&](size_t group) { mapped.discard(*sources[group]); }, {},
                                   mapped.reader(sources));
  }
  constexpr size_t kChunk = 8 * 1024 * 1024;
  std::vector<char> encoded(kChunk);
  std::vector<float> expanded;
  std::vector<uint32_t> bits;
  std::vector<uint16_t> narrowed;
  bool announced_narrow = false;
  for (const auto& location : locations) {
    const size_t unit = ggml_type_size(location.stored), chunk = kChunk / unit * unit;
    // Streamed F32 blocks are stored as BF16: every value must have a zero low half, so the narrowing is exact.
    const bool narrow = location.stored == GGML_TYPE_F32 && location.tensor->type == GGML_TYPE_BF16;
    const bool widen = !narrow && !as_stored(location);  // F32 weights are filled from the stored type
    if (narrow && !announced_narrow) {
      announced_narrow = true;
      std::fprintf(stderr, "{\"event\":\"route_detail\",\"model\":\"qwen-image-2.1\",\"detail\":\"streamed transformer blocks "
                           "are held as exact BF16 in pinned host memory and widened to F32 on the device\"}\n");
    }
    size_t written = 0;
    for (size_t position = 0; position < location.bytes;) {
      const auto count = std::min(chunk, location.bytes - position);
      if (location.file->read(location.offset + position, encoded.data(), count) != count)
        throw std::runtime_error("Qwen Image 2.1 checkpoint read failed for " + std::string(location.tensor->name));
      if (narrow) {
        const size_t elements = count / sizeof(uint32_t);
        bits.resize(elements);
        narrowed.resize(elements);
        std::memcpy(bits.data(), encoded.data(), elements * sizeof(uint32_t));
        for (size_t i = 0; i < elements; ++i) {
          if (bits[i] & 0xffffu)
            throw std::runtime_error("Qwen Image 2.1 streamed F32 weight " + std::string(location.tensor->name) +
                                     " is not exactly representable in BF16; use a BF16 transformer GGUF or a device "
                                     "that holds the whole transformer");
          narrowed[i] = uint16_t(bits[i] >> 16);
        }
        ggml_backend_tensor_set(location.tensor, narrowed.data(), written, elements * sizeof(uint16_t));
        written += elements * sizeof(uint16_t);
      } else if (widen) {
        const size_t elements = count / unit * ggml_blck_size(location.stored);
        expanded.resize(elements);
        if (location.stored == GGML_TYPE_BF16)
          ggml_bf16_to_fp32_row(reinterpret_cast<const ggml_bf16_t*>(encoded.data()), expanded.data(), elements);
        else {
          const auto* traits = ggml_get_type_traits(location.stored);
          if (!traits->to_float)
            throw std::runtime_error("cannot widen Qwen Image weight " + std::string(location.tensor->name));
          traits->to_float(encoded.data(), expanded.data(), elements);
        }
        ggml_backend_tensor_set(location.tensor, expanded.data(), written, elements * sizeof(float));
        written += elements * sizeof(float);
      } else {
        ggml_backend_tensor_set(location.tensor, encoded.data(), position, count);
      }
      position += count;
    }
  }
  bfloat16_to_float16_in_place(backend, bfloat16_bytes);
  if (!storage_->spares.empty()) {
    std::set<std::string_view> names;
    for (const auto& [tensor, widen] : storage_->spares) names.insert(tensor->name);
    storage_->pinned = std::make_unique<MiniMaxH3Weights>(gguf ? transformer : transformer / "diffusion_pytorch_model.safetensors.index.json");
    storage_->pinned->pin(host_type, [&](std::string_view name) { return names.contains(name); }, false);
    storage_->first_spare = first_spare;
    storage_->spare_queue.reset(ggml_backend_dev_init(ggml_backend_get_device(backend), nullptr));
    if (!storage_->spare_queue || !create_queue(storage_->spare_queue.get()))
      throw std::runtime_error("the GPU has no memory left to copy transformer blocks");
  }
}

int QwenImage21Checkpoint::first_spare() const { return storage_->first_spare; }

void QwenImage21Checkpoint::release_spare() const {
  auto& state = *storage_;
  if (state.spares.empty() || !state.spare_buffer) return;
  ggml_backend_synchronize(state.spare_queue.get());  // a cancelled request may have left copies on it
  ggml_backend_synchronize(state.backend);
  state.spare_buffer.reset();
  state.spare_copied = state.spare_bfloat16 = false;
}

std::vector<ggml_tensor*> QwenImage21Checkpoint::allocate_spare() const {
  auto& state = *storage_;
  if (state.spares.empty()) return {};
  if (!state.spare_buffer) {
    for (const auto& [tensor, widen] : state.spares) tensor->buffer = nullptr, tensor->data = nullptr;
    state.spare_buffer.reset(ggml_backend_alloc_ctx_tensors(state.spare.get(), state.backend));
    if (!state.spare_buffer) throw QwenImage21OutOfMemory("Qwen Image transformer block allocation failed");
    ggml_backend_buffer_set_usage(state.spare_buffer.get(), GGML_BACKEND_BUFFER_USAGE_WEIGHTS);
  }
  std::vector<ggml_tensor*> bytes;
  for (const auto& [tensor, widen] : state.spares)
    if (widen && (!state.spare_copied || state.spare_bfloat16)) bytes.push_back(tensor);
  return bytes;
}

void QwenImage21Checkpoint::copy_spare(ggml_backend_event_t copied) const {
  auto& state = *storage_;
  if (state.spares.empty()) return;
  if (!state.spare_copied) {
    for (const auto& [tensor, widen] : state.spares)
      ggml_backend_tensor_set_async(state.spare_queue.get(), tensor, state.pinned->at(tensor->name).data, 0, ggml_nbytes(tensor));
    state.spare_copied = state.spare_bfloat16 = true;
  }
  if (copied) ggml_backend_event_record(copied, state.spare_queue.get());
  else ggml_backend_synchronize(state.spare_queue.get());
}

void QwenImage21Checkpoint::spare_converted() const { storage_->spare_bfloat16 = false; }

QwenImage21Checkpoint::~QwenImage21Checkpoint() = default;

const QwenImage21BlockWeights* QwenImage21Checkpoint::staged_block() const {
  return storage_->host ? &storage_->staged : nullptr;
}

std::vector<ggml_tensor*> QwenImage21Checkpoint::staged_slot() const {
  return {storage_->slot.begin(), storage_->slot.end()};
}

std::vector<ggml_tensor*> QwenImage21Checkpoint::staged_bfloat16() const {
  std::vector<ggml_tensor*> result;
  for (size_t i = 0; i < storage_->slot.size(); ++i)
    if (storage_->slot_bfloat16[i]) result.push_back(storage_->slot[i]);
  return result;
}

std::vector<const void*> QwenImage21Checkpoint::block_sources(size_t index) const {
  std::vector<const void*> result;
  for (size_t i = 0; i < storage_->slot.size(); ++i) result.push_back(storage_->host_blocks.at(index * storage_->slot.size() + i)->data);
  return result;
}

int QwenImage21Checkpoint::staged_blocks() const {
  return int(std::count(storage_->staged_blocks.begin(), storage_->staged_blocks.end(), true));
}

bool QwenImage21Checkpoint::staged(size_t index) const { return storage_->staged_blocks.at(index); }

const QwenImage21BlockWeights& QwenImage21Checkpoint::device_block(size_t index) const {
  return staged(index) ? storage_->staged : storage_->device_blocks.at(index);
}

bool QwenImage21Checkpoint::stage_blocks(int count) {
  auto& state = *storage_;
  if (!state.scales_buffer || count < 0 || count > kBlocks) throw std::invalid_argument("invalid number of staged Qwen Image blocks");
  if (staged_blocks() == count) return true;
  state.copies_buffer.reset();
  state.copies.reset(ggml_init({kBlocks * state.slot.size() * ggml_tensor_overhead(), nullptr, true}));
  std::vector<std::pair<ggml_tensor*, const ggml_tensor*>> uploads;
  for (int index = 0; index < kBlocks; ++index) {
    state.staged_blocks[index] = spread(index, count, kBlocks);
    if (state.staged_blocks[index]) continue;
    auto copy = state.slot;
    for (size_t i = 0; i < copy.size(); ++i) {
      const auto* source = state.host_blocks[index * copy.size() + i];
      uploads.emplace_back(copy[i] = ggml_dup_tensor(state.copies.get(), source), source);
    }
    state.device_blocks[index] = block_weights(copy);
  }
  if (uploads.empty()) return true;
  state.copies_buffer.reset(ggml_backend_alloc_ctx_tensors_from_buft(state.copies.get(), ggml_backend_buffer_get_type(state.buffer.get())));
  if (!state.copies_buffer) {
    state.staged_blocks.assign(kBlocks, true);
    return false;
  }
  ggml_backend_buffer_set_usage(state.copies_buffer.get(), GGML_BACKEND_BUFFER_USAGE_WEIGHTS);
  std::vector<ggml_tensor*> bfloat16_bytes;
  for (size_t i = 0; i < uploads.size(); ++i) {
    const auto& [copy, source] = uploads[i];
    ggml_backend_tensor_set(copy, source->data, 0, ggml_nbytes(copy));
    if (state.slot_bfloat16[i % state.slot.size()]) bfloat16_bytes.push_back(copy);
  }
  bfloat16_to_float16_in_place(state.backend, bfloat16_bytes);
  return true;
}

bool QwenImage21Checkpoint::uses_mapped_blocks() const { return bool(storage_->mapped); }

void QwenImage21Checkpoint::upload_mapped_block(size_t index) const {
  for (size_t i = 0; i < storage_->slot.size(); ++i) {
    const auto* source = storage_->host_blocks.at(index * storage_->slot.size() + i);
    storage_->mapped->upload(storage_->slot[i], storage_->mapped->at(source->name), true);
  }
}

}  // namespace vc::media

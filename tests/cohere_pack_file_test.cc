#include "../models/cohere_asr/pack_file.h"

#include "../models/cohere_asr/cpu_backend.h"

#include <gguf.h>

#include <algorithm>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <iostream>
#include <memory>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

using Context = std::unique_ptr<ggml_context, decltype(&ggml_free)>;
using Buffer = std::unique_ptr<ggml_backend_buffer, decltype(&ggml_backend_buffer_free)>;

// Byte counts that leave tensors across, inside and exactly on the 4 MiB upload pieces, with alignment gaps between.
const std::vector<int64_t> kSizes = {7, (3 << 20) + 5, 4 << 20, (9 << 20) + 17, 33, (1 << 20) - 1, 4096};
// Tensors placed as views of one group, as the runner groups projections of the same input.
const std::vector<size_t> kGrouped = {1, 4, 5};

std::string name(size_t index) { return "t" + std::to_string(index); }

// Writes a pack of I8 tensors with random bytes and returns those bytes.
std::vector<std::vector<uint8_t>> write_pack(const std::filesystem::path& path) {
  std::mt19937 rng(11);
  std::vector<std::vector<uint8_t>> bytes;
  size_t total = 0;
  for (const auto size : kSizes) total += static_cast<size_t>(size) + 64;
  const Context ctx(ggml_init({kSizes.size() * ggml_tensor_overhead() + total, nullptr, false}), ggml_free);
  const std::unique_ptr<gguf_context, decltype(&gguf_free)> pack(gguf_init_empty(), gguf_free);
  for (size_t i = 0; i < kSizes.size(); ++i) {
    auto* tensor = ggml_new_tensor_1d(ctx.get(), GGML_TYPE_I8, kSizes[i]);
    ggml_set_name(tensor, name(i).c_str());
    auto& data = bytes.emplace_back(kSizes[i]);
    for (auto& byte : data) byte = static_cast<uint8_t>(rng());
    std::memcpy(tensor->data, data.data(), data.size());
    gguf_add_tensor(pack.get(), tensor);
  }
  if (!gguf_write_to_file(pack.get(), path.string().c_str(), false)) throw std::runtime_error("cannot write test pack");
  return bytes;
}

struct Loaded {
  Context weights{nullptr, ggml_free};
  Context groups{nullptr, ggml_free};
  Buffer group_buffer{nullptr, ggml_backend_buffer_free};
  ggml_tensor* group = nullptr;
  std::vector<mm_cohere_asr::PackTensor> tensors;
};

// Reads the pack's metadata and makes the grouped tensors views of one group in its own buffer.
Loaded describe(const std::filesystem::path& path, ggml_backend_t backend) {
  Loaded loaded;
  ggml_context* weights = nullptr;
  const std::unique_ptr<gguf_context, decltype(&gguf_free)> pack(
      gguf_init_from_file(path.string().c_str(), {true, &weights}), gguf_free);
  if (!pack) throw std::runtime_error("cannot read test pack");
  loaded.weights.reset(weights);
  int64_t rows = 0;
  for (const auto index : kGrouped) rows += kSizes[index];
  loaded.groups.reset(ggml_init({ggml_tensor_overhead(), nullptr, true}));
  loaded.group = ggml_new_tensor_1d(loaded.groups.get(), GGML_TYPE_I8, rows);
  loaded.group_buffer.reset(ggml_backend_alloc_ctx_tensors(loaded.groups.get(), backend));
  if (!loaded.group_buffer) throw std::runtime_error("cannot allocate test group");
  size_t offset = 0;
  for (const auto index : kGrouped) {
    auto* member = ggml_get_tensor(weights, name(index).c_str());
    member->view_src = loaded.group;
    member->view_offs = offset;
    offset += ggml_nbytes(member);
  }
  for (int64_t i = 0; i < gguf_get_n_tensors(pack.get()); ++i) {
    loaded.tensors.push_back({ggml_get_tensor(weights, gguf_get_tensor_name(pack.get(), i)),
                              gguf_get_data_offset(pack.get()) + gguf_get_tensor_offset(pack.get(), i)});
  }
  std::sort(loaded.tensors.begin(), loaded.tensors.end(), [](const auto& a, const auto& b) { return a.offset < b.offset; });
  return loaded;
}

// Places the tensors that metadata describes from the pack at path and checks every tensor's bytes, and that the
// mapped ones use the mapping itself.
bool places(const std::filesystem::path& path, const std::filesystem::path& metadata, bool map, ggml_backend_t backend,
            const std::vector<std::vector<uint8_t>>& bytes) {
  mm_cohere_asr::PackFile pack(path, map);
  auto loaded = describe(metadata, backend);
  const Buffer buffer(mm_cohere_asr::place_weights(pack, loaded.tensors, loaded.weights.get(), backend),
                      ggml_backend_buffer_free);
  for (size_t i = 0; i < kSizes.size(); ++i) {
    const auto* tensor = ggml_get_tensor(loaded.weights.get(), name(i).c_str());
    std::vector<uint8_t> got(ggml_nbytes(tensor));
    ggml_backend_tensor_get(tensor, got.data(), 0, got.size());
    if (got != bytes[i]) {
      std::cerr << "Cohere pack tensor " << name(i) << " differs, mapped=" << map << '\n';
      return false;
    }
    const bool grouped = std::find(kGrouped.begin(), kGrouped.end(), i) != kGrouped.end();
    if (grouped && tensor->data != static_cast<uint8_t*>(loaded.group->data) + tensor->view_offs) {
      std::cerr << "Cohere pack view " << name(i) << " is not in its group\n";
      return false;
    }
    const auto entry = std::find_if(loaded.tensors.begin(), loaded.tensors.end(),
                                    [&](const auto& placed) { return placed.tensor == tensor; });
    if (!grouped && pack.mapped() && tensor->data != pack.mapped() + entry->offset) {
      std::cerr << "Cohere pack tensor " << name(i) << " was copied instead of mapped\n";
      return false;
    }
  }
  return true;
}

// BF16 tensors held as F16 (the Arm CPU path of the diarization model). From a mapped pack the converted tensors get a
// buffer of their own; a pack read through the descriptor is one buffer for everything, with no second one to ask for.
bool holds_bf16_as_f16(const std::filesystem::path& path, ggml_backend_t backend) {
  // Values that BF16 and F16 both hold exactly, and F32 bytes to compare beside them.
  const auto value = [](size_t i) { return (static_cast<int>(i % 251) - 125) * 0.25f; };
  const std::vector<std::pair<std::string, std::pair<ggml_type, int64_t>>> tensors = {
      {"first", {GGML_TYPE_BF16, 4096 + 3}}, {"bias", {GGML_TYPE_F32, 37}}, {"second", {GGML_TYPE_BF16, 5}}};
  {
    const Context ctx(ggml_init({1 << 20, nullptr, false}), ggml_free);
    const std::unique_ptr<gguf_context, decltype(&gguf_free)> pack(gguf_init_empty(), gguf_free);
    for (const auto& [name_, shape] : tensors) {
      const auto [type, n] = shape;
      auto* tensor = ggml_new_tensor_1d(ctx.get(), type, n);
      ggml_set_name(tensor, name_.c_str());
      std::vector<float> values(n);
      for (size_t i = 0; i < values.size(); ++i) values[i] = value(i);
      if (type == GGML_TYPE_BF16) {
        ggml_fp32_to_bf16_row(values.data(), static_cast<ggml_bf16_t*>(tensor->data), n);
      } else {
        std::memcpy(tensor->data, values.data(), ggml_nbytes(tensor));
      }
      gguf_add_tensor(pack.get(), tensor);
    }
    if (!gguf_write_to_file(pack.get(), path.string().c_str(), false)) throw std::runtime_error("cannot write test pack");
  }
  for (const bool map : {true, false}) {
    mm_cohere_asr::PackFile pack(path, map);
    ggml_context* raw = nullptr;
    const std::unique_ptr<gguf_context, decltype(&gguf_free)> metadata(
        gguf_init_from_file(path.string().c_str(), {true, &raw}), gguf_free);
    if (!metadata) throw std::runtime_error("cannot read test pack");
    const Context weights(raw, ggml_free);
    std::vector<mm_cohere_asr::PackTensor> placed;
    for (int64_t i = 0; i < gguf_get_n_tensors(metadata.get()); ++i) {
      placed.push_back({ggml_get_tensor(raw, gguf_get_tensor_name(metadata.get(), i)),
                        gguf_get_data_offset(metadata.get()) + gguf_get_tensor_offset(metadata.get(), i)});
    }
    ggml_backend_buffer_t half = nullptr;
    const Buffer buffer(mm_cohere_asr::place_weights_bf16_as_f16(pack, placed, raw, backend, half),
                        ggml_backend_buffer_free);
    const Buffer converted(half, ggml_backend_buffer_free);
    for (const auto& [name_, shape] : tensors) {
      const auto [type, n] = shape;
      const auto* tensor = ggml_get_tensor(raw, name_.c_str());
      std::vector<float> got(n);
      if (type == GGML_TYPE_BF16) {
        std::vector<ggml_fp16_t> half_values(n);
        if (tensor->type != GGML_TYPE_F16) {
          std::cerr << "BF16 tensor " << name_ << " is not held as F16, mapped=" << map << '\n';
          return false;
        }
        ggml_backend_tensor_get(tensor, half_values.data(), 0, ggml_nbytes(tensor));
        ggml_fp16_to_fp32_row(half_values.data(), got.data(), n);
      } else {
        ggml_backend_tensor_get(tensor, got.data(), 0, ggml_nbytes(tensor));
      }
      for (size_t i = 0; i < got.size(); ++i) {
        if (got[i] != value(i)) {
          std::cerr << "Tensor " << name_ << " differs at " << i << ", mapped=" << map << '\n';
          return false;
        }
      }
    }
  }
  return true;
}

}  // namespace

int main() {
  const std::unique_ptr<ggml_backend, decltype(&ggml_backend_free)> backend(
      mm_cohere_asr::init_cpu_backend(), ggml_backend_free);
  if (!backend) return 1;
  const auto directory = std::filesystem::temp_directory_path() /
                         ("mm_cohere_pack_file_test_" + std::to_string(std::random_device{}()));
  std::filesystem::create_directories(directory);
  struct Remove {
    std::filesystem::path path;
    ~Remove() {
      std::error_code error;
      std::filesystem::remove_all(path, error);
    }
  } remove{directory};
  const auto path = directory / "pack.gguf";
  const auto bytes = write_pack(path);
  for (const bool map : {true, false}) {
    if (!places(path, path, map, backend.get(), bytes)) return 1;
  }
  if (!holds_bf16_as_f16(directory / "bf16.gguf", backend.get())) return 1;
  // A pack cut short inside its last tensor is refused.
  const auto truncated = directory / "truncated.gguf";
  std::filesystem::copy_file(path, truncated);
  std::filesystem::resize_file(truncated, std::filesystem::file_size(path) - 4096);
  try {
    places(truncated, path, true, backend.get(), bytes);
    std::cerr << "Cohere pack reader accepted a truncated pack\n";
    return 1;
  } catch (const std::runtime_error&) {
  }
  return 0;
}

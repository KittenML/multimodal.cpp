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
            const std::vector<std::vector<uint8_t>>& bytes, bool defer_last = false) {
  mm_cohere_asr::PackFile pack(path, map);
  auto loaded = describe(metadata, backend);
  const std::span<const mm_cohere_asr::PackTensor> tensors = loaded.tensors;
  const auto resident = defer_last ? tensors.first(tensors.size() - 1) : tensors;
  const Buffer buffer(mm_cohere_asr::place_weights(pack, resident, defer_last ? nullptr : loaded.weights.get(), backend),
                      ggml_backend_buffer_free);
  Buffer timing(nullptr, ggml_backend_buffer_free);
  if (defer_last) {
    if (tensors.back().tensor->data || tensors.back().tensor->buffer) {
      std::cerr << "Cohere pack allocated a deferred tensor\n";
      return false;
    }
    timing.reset(mm_cohere_asr::place_weights(pack, tensors.last(1), nullptr, backend));
  }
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
  if (!places(path, path, false, backend.get(), bytes, true)) return 1;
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

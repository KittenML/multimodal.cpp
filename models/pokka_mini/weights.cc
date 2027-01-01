#include "weights.h"

#include <gguf.h>

#include <algorithm>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

namespace mm_pokka {

Weights::Weights(const std::filesystem::path& path, ggml_backend_t backend, std::string_view prefix,
                 std::string_view preset) : pack_(path) {
  ggml_context* metadata = nullptr;
  std::unique_ptr<gguf_context, decltype(&gguf_free)> gguf(
      gguf_init_from_file(reinterpret_cast<const char*>(path.u8string().c_str()), {true, &metadata}), gguf_free);
  ContextPtr metadata_context(metadata, ggml_free);
  if (!gguf || !metadata) throw std::runtime_error("cannot read Pokka Mini GGUF metadata");

  auto* file = gguf.get();
  const auto arch = gguf_find_key(file, "general.architecture");
  const auto layout = gguf_find_key(file, "pokka_mini.layout_version");
  if (arch < 0 || gguf_get_kv_type(file, arch) != GGUF_TYPE_STRING
      || std::string_view(gguf_get_val_str(file, arch)) != "pokka_mini"
      || layout < 0 || gguf_get_kv_type(file, layout) != GGUF_TYPE_UINT32 || gguf_get_val_u32(file, layout) != 1) {
    throw std::runtime_error("expected a Pokka Mini GGUF with layout version 1");
  }

  const auto count = gguf_get_n_tensors(file);
  context_.reset(ggml_init({static_cast<std::size_t>(count) * ggml_tensor_overhead(), nullptr, true}));
  if (!context_) throw std::runtime_error("cannot allocate Pokka Mini tensor descriptors");
  std::vector<mm_cohere_asr::PackTensor> selected;
  const auto base = gguf_get_data_offset(file);
  for (int64_t i = 0; i < count; ++i) {
    const auto* name = gguf_get_tensor_name(file, i);
    if (!std::string_view(name).starts_with(prefix) && std::string_view(name) != preset) continue;
    auto* source = ggml_get_tensor(metadata, name);
    auto* value = ggml_dup_tensor(context_.get(), source);
    ggml_set_name(value, name);
    const auto offset = gguf_get_tensor_offset(file, i);
    if (base > pack_.size() || offset > pack_.size() - base || ggml_nbytes(value) > pack_.size() - base - offset) {
      throw std::runtime_error("truncated Pokka Mini tensor " + std::string(name));
    }
    selected.push_back({value, base + offset});
  }
  if (selected.empty()) throw std::runtime_error("Pokka Mini GGUF contains no tensors for " + std::string(prefix));

  std::sort(selected.begin(), selected.end(), [](const auto& a, const auto& b) { return a.offset < b.offset; });
  buffer_.reset(mm_cohere_asr::place_weights(pack_, selected, context_.get(), backend));
  ggml_backend_buffer_set_usage(buffer_.get(), GGML_BACKEND_BUFFER_USAGE_WEIGHTS);
}

}  // namespace mm_pokka

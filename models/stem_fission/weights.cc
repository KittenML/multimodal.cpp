#include "weights.h"

#include <algorithm>
#include <array>
#include <fstream>
#include <iterator>
#include <span>
#include <stdexcept>
#include <vector>

#include "gguf.h"

namespace vc::stem_fission {
namespace {

struct Spec {
  const char* name;
  std::array<int64_t, 4> ne;
};

constexpr Spec kEncoder[] = {
#define MM_SF_ENCODER
#include "tensors.inc"
#undef MM_SF_ENCODER
};
constexpr Spec kSeparator[] = {
#define MM_SF_SEPARATOR
#include "tensors.inc"
#undef MM_SF_SEPARATOR
};
static_assert(std::size(kEncoder) == 294 && std::size(kSeparator) == 379);

Component load_component(ggml_backend_t backend, const std::string& path, const char* role,
                         std::span<const Spec> specs) {
  const auto fail = [&](const std::string& what) { throw std::runtime_error(path + " (" + role + "): " + what); };

  ggml_context* parsed_ptr = nullptr;
  const gguf_init_params params{/*no_alloc=*/true, &parsed_ptr};
  std::unique_ptr<gguf_context, decltype(&gguf_free)> gguf(gguf_init_from_file(path.c_str(), params), gguf_free);
  std::unique_ptr<ggml_context, decltype(&ggml_free)> parsed(parsed_ptr, ggml_free);
  if (!gguf || !parsed) fail("not a readable GGUF file");
  const auto text = [&](const char* key) -> std::string {
    const auto id = gguf_find_key(gguf.get(), key);
    if (id < 0 || gguf_get_kv_type(gguf.get(), id) != GGUF_TYPE_STRING) fail(std::string("no ") + key);
    return gguf_get_val_str(gguf.get(), id);
  };
  if (text("stem_fission.identity.component") != role) fail("holds another component");
  if (gguf_get_n_tensors(gguf.get()) != static_cast<int64_t>(specs.size()))
    fail("holds " + std::to_string(gguf_get_n_tensors(gguf.get())) + " tensors, not " + std::to_string(specs.size()));

  Component component;
  component.join = text("stem_fission.identity.state_join_sha256");
  component.tensors.reset(ggml_init({ggml_tensor_overhead() * specs.size(), nullptr, /*no_alloc=*/true}));
  if (!component.tensors) fail("out of memory");
  // The file holds as many tensors as `specs`, and every spec must be found in it: so the two sets are equal.
  for (const Spec& spec : specs) {
    const ggml_tensor* stored = ggml_get_tensor(parsed.get(), spec.name);
    if (!stored) fail(std::string("no tensor ") + spec.name);
    if (stored->type != GGML_TYPE_F32)
      fail(std::string(spec.name) + " is " + ggml_type_name(stored->type) + ", only f32 is supported yet");
    if (!std::equal(spec.ne.begin(), spec.ne.end(), stored->ne)) fail(std::string("wrong shape of ") + spec.name);
    ggml_set_name(ggml_new_tensor(component.tensors.get(), GGML_TYPE_F32, 4, spec.ne.data()), spec.name);
  }
  component.buffer.reset(ggml_backend_alloc_ctx_tensors(component.tensors.get(), backend));
  if (!component.buffer) fail("the device has no room for it");

  std::ifstream file(path, std::ios::binary);
  std::vector<char> block(size_t{1} << 20);
  for (const Spec& spec : specs) {
    ggml_tensor* to = component.get(spec.name);
    const int64_t id = gguf_find_tensor(gguf.get(), spec.name);
    file.seekg(static_cast<std::streamoff>(gguf_get_data_offset(gguf.get()) + gguf_get_tensor_offset(gguf.get(), id)));
    for (size_t at = 0, size = ggml_nbytes(to); at < size;) {
      const size_t n = std::min(block.size(), size - at);
      if (!file.read(block.data(), static_cast<std::streamsize>(n))) fail(std::string("short read of ") + spec.name);
      ggml_backend_tensor_set(to, block.data(), at, n);
      at += n;
    }
  }
  return component;
}

}  // namespace

size_t Weights::bytes() const {
  return ggml_backend_buffer_get_size(encoder.buffer.get()) + ggml_backend_buffer_get_size(separator.buffer.get());
}

Weights load_weights(ggml_backend_t backend, const std::string& encoder_path, const std::string& separator_path) {
  Weights w{load_component(backend, encoder_path, "encoder", kEncoder),
            load_component(backend, separator_path, "separator", kSeparator)};
  if (w.encoder.join != w.separator.join)
    throw std::runtime_error("the encoder and separator files come from different exports");
  return w;
}

}  // namespace vc::stem_fission

#include "st.h"

#if defined(_WIN32)
#include "vc/windows_process.h"
#else
#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>
#endif

#include <cstring>
#include <stdexcept>

#include <nlohmann/json.hpp>

#ifdef MM_KYUTAI_AUX_GGUF
#include <ggml.h>
#include <gguf.h>
#endif

namespace mm_kyutai {

namespace {
size_t dtype_size(const std::string& d) {
  if (d == "BF16" || d == "F16" || d == "I16") return 2;
  if (d == "F32" || d == "I32") return 4;
  if (d == "F64" || d == "I64") return 8;
  if (d == "U8" || d == "I8" || d == "BOOL") return 1;
  throw std::runtime_error("safetensors: unsupported dtype " + d);
}
}  // namespace

const uint16_t* TensorView::bf16() const {
  if (dtype != "BF16") throw std::runtime_error("tensor is " + dtype + ", expected BF16");
  return reinterpret_cast<const uint16_t*>(data);
}
const float* TensorView::f32() const {
  if (dtype != "F32") throw std::runtime_error("tensor is " + dtype + ", expected F32");
  return reinterpret_cast<const float*>(data);
}
const int64_t* TensorView::i64() const {
  if (dtype != "I64") throw std::runtime_error("tensor is " + dtype + ", expected I64");
  return reinterpret_cast<const int64_t*>(data);
}

SafeTensors::SafeTensors(const std::string& path, Format format) : path_(path) {
#if defined(_WIN32)
  const auto filename = std::filesystem::u8path(path);
  const vc::win::Handle file(CreateFileW(filename.c_str(), GENERIC_READ, FILE_SHARE_READ, nullptr,
                                         OPEN_EXISTING, FILE_ATTRIBUTE_NORMAL, nullptr));
  if (!file) throw std::runtime_error("cannot open " + path);
  LARGE_INTEGER size{};
  if (!GetFileSizeEx(file.get(), &size) || size.QuadPart < 8) {
    throw std::runtime_error("cannot stat or too small: " + path);
  }
  size_ = static_cast<size_t>(size.QuadPart);
  const vc::win::Handle mapping(CreateFileMappingW(file.get(), nullptr, PAGE_READONLY, 0, 0, nullptr));
  const void* view = mapping ? MapViewOfFile(mapping.get(), FILE_MAP_READ, 0, 0, 0) : nullptr;
  if (!view) throw std::runtime_error("file mapping failed: " + path);
  map_.reset(view, [](const void* p) { UnmapViewOfFile(p); });
#else
  int fd = ::open(path.c_str(), O_RDONLY | O_CLOEXEC);
  if (fd < 0) throw std::runtime_error("cannot open " + path);
  struct stat st {};
  if (::fstat(fd, &st) != 0 || st.st_size < 8) {
    ::close(fd);
    throw std::runtime_error("cannot stat or too small: " + path);
  }
  size_ = static_cast<size_t>(st.st_size);
  void* view = ::mmap(nullptr, size_, PROT_READ, MAP_SHARED, fd, 0);
  ::close(fd);
  if (view == MAP_FAILED) throw std::runtime_error("mmap failed: " + path);
  map_.reset(view, [size = size_](void* p) { ::munmap(p, size); });
#endif
  if (format == Format::KyutaiAuxGguf) {
    load_aux_gguf();
    return;
  }
  const uint8_t* base = static_cast<const uint8_t*>(map_.get());
  uint64_t hlen = 0;
  std::memcpy(&hlen, base, 8);
  if (hlen > size_ - 8 || hlen > (100u << 20)) throw std::runtime_error("bad safetensors header: " + path);
  auto h = nlohmann::json::parse(reinterpret_cast<const char*>(base + 8), reinterpret_cast<const char*>(base + 8 + hlen));
  const uint8_t* data0 = base + 8 + hlen;
  const size_t data_size = size_ - 8 - hlen;
  for (auto it = h.begin(); it != h.end(); ++it) {
    if (it.key() == "__metadata__") {
      for (auto m = it->begin(); m != it->end(); ++m)
        if (m->is_string()) meta_[m.key()] = m->get<std::string>();
      continue;
    }
    TensorView v;
    v.dtype = it->at("dtype").get<std::string>();
    for (auto& d : it->at("shape")) v.shape.push_back(d.get<int64_t>());
    auto off = it->at("data_offsets");
    const uint64_t b = off.at(0).get<uint64_t>(), e = off.at(1).get<uint64_t>();
    if (b > e || e > data_size) throw std::runtime_error("tensor out of range: " + it.key());
    v.data = data0 + b;
    v.nbytes = e - b;
    if (static_cast<size_t>(v.numel()) * dtype_size(v.dtype) != v.nbytes)
      throw std::runtime_error("tensor size mismatch: " + it.key());
    t_[it.key()] = std::move(v);
  }
}

void SafeTensors::load_aux_gguf() {
#ifdef MM_KYUTAI_AUX_GGUF
  constexpr size_t token_bytes = 33 * sizeof(int64_t);
  constexpr size_t codebook_bytes = 2048 * 256 * sizeof(float);
  constexpr size_t payload_bytes = 288 + 32 * codebook_bytes;
  constexpr size_t header_limit = 4096;
  auto invalid = [&](const std::string& reason) {
    return std::runtime_error("invalid Kyutai auxiliary GGUF (" + reason + "): " + path_);
  };
  if (size_ <= payload_bytes || size_ > payload_bytes + header_limit)
    throw invalid("file size");
  const auto* base = static_cast<const uint8_t*>(map_.get());
  if (std::memcmp(base, "GGUF\x03\0\0\0", 8) != 0) throw invalid("expected GGUF v3");

  // Restrict parsing to the header. Tensor data stays in the existing read-only mapping.
  ggml_context* tensors = nullptr;
  const std::unique_ptr<gguf_context, decltype(&gguf_free)> gguf(
      gguf_init_from_buffer(base, header_limit, {true, &tensors}), gguf_free);
  const std::unique_ptr<ggml_context, decltype(&ggml_free)> ctx(tensors, ggml_free);
  if (!gguf) throw invalid("header, tensor directory or offsets");
  if (gguf_get_n_kv(gguf.get()) != 1 || gguf_find_key(gguf.get(), "general.alignment") != 0 ||
      gguf_get_alignment(gguf.get()) != 32 || gguf_get_n_tensors(gguf.get()) != 33)
    throw invalid("expected 33 tensors and 32-byte alignment");
  const size_t data_offset = gguf_get_data_offset(gguf.get());
  if (size_ - data_offset != payload_bytes) throw invalid("payload size");

  // ggml pads dimensions with ones, so check the serialized rank in the validated directory.
  constexpr size_t alignment_key_length = sizeof("general.alignment") - 1;
  size_t cursor = 4 + sizeof(uint32_t) + 2 * sizeof(uint64_t)
                  + sizeof(uint64_t) + alignment_key_length + 2 * sizeof(uint32_t);
  for (int64_t i = 0; i < gguf_get_n_tensors(gguf.get()); ++i) {
    const char* name = gguf_get_tensor_name(gguf.get(), i);
    cursor += sizeof(uint64_t) + std::strlen(name);
    const uint8_t rank = std::strcmp(name, "lm.initial_tokens") == 0 ? 1 : 2;
    const uint8_t encoded_rank[4] = {rank, 0, 0, 0};
    if (cursor > data_offset || data_offset - cursor < sizeof(encoded_rank) ||
        std::memcmp(base + cursor, encoded_rank, sizeof(encoded_rank)) != 0)
      throw invalid(std::string("tensor rank for ") + name);
    cursor += sizeof(encoded_rank) + rank * sizeof(uint64_t) + sizeof(uint32_t) + sizeof(uint64_t);
  }

  auto add = [&](const std::string& name, ggml_type type, int64_t width, int64_t rows, size_t bytes,
                 const char* dtype, std::vector<int64_t> shape) {
    const auto index = gguf_find_tensor(gguf.get(), name.c_str());
    const auto* tensor = ggml_get_tensor(ctx.get(), name.c_str());
    if (index < 0 || !tensor || tensor->type != type || tensor->ne[0] != width ||
        tensor->ne[1] != rows || tensor->ne[2] != 1 || tensor->ne[3] != 1)
      throw invalid("tensor schema for " + name);
    const size_t offset = gguf_get_tensor_offset(gguf.get(), index);
    if (offset > payload_bytes - bytes) throw invalid("tensor extent for " + name);
    t_.emplace(name, TensorView{dtype, std::move(shape), base + data_offset + offset, bytes});
  };
  add("lm.initial_tokens", GGML_TYPE_I64, 33, 1, token_bytes, "I64", {33});
  for (int i = 0; i < 32; ++i)
    add("mimi.codebook." + std::to_string(i), GGML_TYPE_F32, 256, 2048, codebook_bytes, "F32", {2048, 256});
#else
  throw std::runtime_error("Kyutai auxiliary GGUF unavailable: rebuild with MM_KYUTAI_AUX_GGUF=ON "
                           "or point pack files.aux to the original safetensors");
#endif
}

const TensorView& SafeTensors::get(const std::string& name) const {
  auto it = t_.find(name);
  if (it == t_.end()) throw std::runtime_error("missing tensor " + name + " in " + path_);
  return it->second;
}

}  // namespace mm_kyutai

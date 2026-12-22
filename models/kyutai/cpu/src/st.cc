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

#include "../../../turbo/gguf_read.h"  // header-only GGUF cursor

namespace mm_kyutai {

namespace {
size_t dtype_size(const std::string& d) {
  if (d == "BF16" || d == "F16" || d == "I16") return 2;
  if (d == "F32" || d == "I32") return 4;
  if (d == "F64" || d == "I64") return 8;
  if (d == "U8" || d == "I8" || d == "BOOL") return 1;
  throw std::runtime_error("safetensors: unsupported dtype " + d);
}
// The same tensors from a GGUF (tools/safetensors_to_gguf.py): names, bytes and __metadata__ strings unchanged.
void read_gguf(const uint8_t* base, size_t size, std::map<std::string, TensorView>& tensors,
               std::map<std::string, std::string>& meta) {
  turbo_gguf::detail::Cursor c{base + 4, base + size};
  const uint32_t version = c.get<uint32_t>();
  if (version != 2 && version != 3) throw std::runtime_error("unsupported GGUF version");
  const uint64_t n_tensors = c.get<uint64_t>(), n_kv = c.get<uint64_t>();
  uint64_t alignment = 32;
  for (uint64_t i = 0; i < n_kv; ++i) {
    const std::string key(c.str());
    const uint32_t type = c.get<uint32_t>();
    if (type == 8) {
      const std::string value(c.str());
      if (key.rfind("general.", 0) != 0) meta[key] = value;
    } else if (type == 4 && key == "general.alignment") {
      alignment = c.get<uint32_t>();
    } else {  // the converter writes no other value types; arrays throw here
      const size_t n = turbo_gguf::detail::scalar_size(type);
      c.need(n);
      c.p += n;
    }
  }
  std::vector<std::pair<std::string, std::pair<TensorView, uint64_t>>> infos;
  for (uint64_t i = 0; i < n_tensors; ++i) {
    const std::string name(c.str());
    const uint32_t nd = c.get<uint32_t>();
    if (nd < 1 || nd > 4) throw std::runtime_error("bad GGUF tensor rank: " + name);
    TensorView v;
    v.shape.resize(nd);
    uint64_t values = 1;
    for (uint32_t d = 0; d < nd; ++d) {
      const uint64_t n = c.get<uint64_t>();
      if (n > size || (n && values > size / n)) throw std::runtime_error("bad GGUF shape: " + name);
      values *= n;
      v.shape[nd - 1 - d] = static_cast<int64_t>(n);
    }
    switch (c.get<uint32_t>()) {
      case 0: v.dtype = "F32"; break;
      case 1: v.dtype = "F16"; break;
      case 24: v.dtype = "I8"; break;
      case 26: v.dtype = "I32"; break;
      case 27: v.dtype = "I64"; break;
      case 30: v.dtype = "BF16"; break;
      default: throw std::runtime_error("unsupported GGUF tensor type: " + name);
    }
    v.nbytes = values * dtype_size(v.dtype);
    infos.push_back({name, {std::move(v), c.get<uint64_t>()}});
  }
  if (!alignment) throw std::runtime_error("bad GGUF alignment");
  const uint64_t data = (static_cast<uint64_t>(c.p - base) + alignment - 1) / alignment * alignment;
  for (auto& [name, info] : infos) {
    auto& [v, offset] = info;
    if (data > size || offset > size - data || v.nbytes > size - data - offset)
      throw std::runtime_error("tensor out of range: " + name);
    v.data = base + data + offset;
    tensors[name] = std::move(v);
  }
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

SafeTensors::SafeTensors(const std::string& path) : path_(path) {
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
  const uint8_t* base = static_cast<const uint8_t*>(map_.get());
  if (turbo_gguf::is_gguf(base, size_)) {
    read_gguf(base, size_, t_, meta_);
    return;
  }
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

const TensorView& SafeTensors::get(const std::string& name) const {
  auto it = t_.find(name);
  if (it == t_.end()) throw std::runtime_error("missing tensor " + name + " in " + path_);
  return it->second;
}

}  // namespace mm_kyutai

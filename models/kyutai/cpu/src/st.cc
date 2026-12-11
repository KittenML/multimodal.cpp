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

#include "pack.h"

#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

#include <cstring>

namespace tth {

Pack::~Pack() {
  if (map_) munmap(map_, size_);
}

bool Pack::open(const std::string& path, std::string* err) {
  const int fd = ::open(path.c_str(), O_RDONLY | O_CLOEXEC);
  if (fd < 0) {
    *err = "cannot open pack " + path;
    return false;
  }
  struct stat st {};
  if (fstat(fd, &st) != 0 || st.st_size < 12) {
    ::close(fd);
    *err = "bad pack size";
    return false;
  }
  size_ = (uint64_t)st.st_size;
  map_ = mmap(nullptr, size_, PROT_READ, MAP_PRIVATE, fd, 0);
  ::close(fd);
  if (map_ == MAP_FAILED) {
    map_ = nullptr;
    *err = "mmap failed";
    return false;
  }
  const uint8_t* p = (const uint8_t*)map_;
  const uint8_t* end = p + size_;
  if (size_ >= 4 && std::memcmp(p, "GGUF", 4) == 0) return load_gguf(err);
  if (std::memcmp(p, "VCTPACK1", 8) != 0) {
    *err = "not a VCTPACK1 file";
    return false;
  }
  p += 8;
  uint32_t count;
  std::memcpy(&count, p, 4);
  p += 4;
  for (uint32_t i = 0; i < count; ++i) {
    if (p + 2 > end) { *err = "truncated header"; return false; }
    uint16_t nl;
    std::memcpy(&nl, p, 2);
    p += 2;
    if (p + nl + 2 > end) { *err = "truncated header"; return false; }
    std::string name((const char*)p, nl);
    p += nl;
    PackTensor t;
    t.dtype = p[0];
    const int nd = p[1];
    p += 2;
    if (p + 8 * nd + 16 > end) { *err = "truncated header"; return false; }
    for (int d = 0; d < nd; ++d) {
      int64_t v;
      std::memcpy(&v, p, 8);
      p += 8;
      t.dims.push_back(v);
    }
    uint64_t off, nb;
    std::memcpy(&off, p, 8);
    std::memcpy(&nb, p + 8, 8);
    p += 16;
    if (off + nb > size_) { *err = "tensor out of range: " + name; return false; }
    const int esz = t.dtype == 2 ? 1 : 4;
    if ((uint64_t)t.numel() * esz != nb) { *err = "tensor size mismatch: " + name; return false; }
    t.data = (const uint8_t*)map_ + off;
    t.nbytes = nb;
    t_[name] = t;
  }
  return true;
}

const PackTensor* Pack::find(const std::string& name) const {
  auto it = t_.find(name);
  return it == t_.end() ? nullptr : &it->second;
}

const PackTensor* Pack::get(const std::string& name, std::vector<int64_t> shape) {
  const PackTensor* t = find(name);
  if (!t) {
    err_ = "pack has no tensor " + name;
    return nullptr;
  }
  if (!shape.empty()) {
    bool ok = shape.size() == t->dims.size();
    for (size_t i = 0; ok && i < shape.size(); ++i) ok = shape[i] < 0 || shape[i] == t->dims[i];
    if (!ok) {
      err_ = "tensor " + name + " has an unexpected shape";
      return nullptr;
    }
  }
  return t;
}

std::string Pack::str(const std::string& name) const {
  const PackTensor* t = find(name);
  if (!t || t->dtype != 2) return {};
  return std::string((const char*)t->data, t->nbytes);
}

}  // namespace tth

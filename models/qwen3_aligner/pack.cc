#include "pack.h"

#include <algorithm>

#ifdef _WIN32
#define NOMINMAX
#include <windows.h>
#else
#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>
#endif

namespace mm_qwen3_aligner {

const int32_t* Table::find(int64_t key) const {
  const auto at = std::lower_bound(keys.begin(), keys.end(), key);
  return at != keys.end() && *at == key ? &values[static_cast<size_t>(at - keys.begin())] : nullptr;
}

int32_t Table::run(int64_t key) const {
  return values[static_cast<size_t>(std::upper_bound(keys.begin(), keys.end(), key) - keys.begin()) - 1];
}

Pack::Pack(const std::filesystem::path& path) {
#ifdef _WIN32
  HANDLE file = CreateFileW(path.c_str(), GENERIC_READ, FILE_SHARE_READ, nullptr, OPEN_EXISTING, FILE_ATTRIBUTE_NORMAL, nullptr);
  if (file == INVALID_HANDLE_VALUE) fail("cannot open " + path.string());
  LARGE_INTEGER bytes{};
  GetFileSizeEx(file, &bytes);
  size_ = static_cast<size_t>(bytes.QuadPart);
  HANDLE map = CreateFileMappingW(file, nullptr, PAGE_READONLY, 0, 0, nullptr);
  if (map) data_ = static_cast<const uint8_t*>(MapViewOfFile(map, FILE_MAP_READ, 0, 0, 0));
  if (map) CloseHandle(map);
  CloseHandle(file);
  if (!data_) fail("cannot map " + path.string());
#else
  const int file = ::open(path.c_str(), O_RDONLY);
  if (file < 0) fail("cannot open " + path.string());
  struct stat st{};
  void* at = MAP_FAILED;
  if (::fstat(file, &st) == 0 && st.st_size > 0) {
    size_ = static_cast<size_t>(st.st_size);
    at = ::mmap(nullptr, size_, PROT_READ, MAP_PRIVATE, file, 0);
  }
  ::close(file);
  if (at == MAP_FAILED) fail("cannot map " + path.string());
  data_ = static_cast<const uint8_t*>(at);
#endif
  try {
    const auto utf8 = path.u8string();
    gguf_ = gguf_init_from_file(reinterpret_cast<const char*>(utf8.c_str()), {true, &tensors_});
    if (!gguf_) fail("not a GGUF file");
    if (gguf_get_alignment(gguf_) != 32) fail("bad alignment");
    offset_ = gguf_get_data_offset(gguf_);
    for (int64_t i = 0; i < gguf_get_n_tensors(gguf_); ++i) {
      const ggml_tensor* t = ggml_get_tensor(tensors_, gguf_get_tensor_name(gguf_, i));
      const size_t from = offset_ + gguf_get_tensor_offset(gguf_, i);
      if (from > size_ || ggml_nbytes(t) > size_ - from) fail("tensor data lies outside the file");
      largest_ = std::max(largest_, ggml_nbytes(t));
    }
    if (text("general.architecture") != "qwen3-forced-aligner") fail("not a Qwen3-ForcedAligner pack");
  } catch (...) {
    close();
    throw;
  }
}

Pack::~Pack() { close(); }

void Pack::close() {
  if (gguf_) gguf_free(gguf_);
  if (tensors_) ggml_free(tensors_);
#ifdef _WIN32
  if (data_) UnmapViewOfFile(data_);
#else
  if (data_) ::munmap(const_cast<uint8_t*>(data_), size_);
#endif
}

void Pack::release(const uint8_t* from, size_t bytes) const {
#ifdef __linux__
  const auto page = static_cast<uintptr_t>(::sysconf(_SC_PAGESIZE));
  const auto begin = (reinterpret_cast<uintptr_t>(from) + page - 1) / page * page;
  const auto end = (reinterpret_cast<uintptr_t>(from) + bytes) / page * page;
  if (end > begin) ::madvise(reinterpret_cast<void*>(begin), end - begin, MADV_DONTNEED);
#else
  (void)from;
  (void)bytes;
#endif
}

std::string Pack::text(const char* key) const {
  const auto id = gguf_find_key(gguf_, key);
  if (id < 0 || gguf_get_kv_type(gguf_, id) != GGUF_TYPE_STRING) fail(std::string("missing ") + key);
  return gguf_get_val_str(gguf_, id);
}

ggml_tensor* Pack::find(const std::string& name, bool matrix, int64_t n0, int64_t n1, int64_t n2, int64_t n3) const {
  ggml_tensor* t = ggml_get_tensor(tensors_, name.c_str());
  if (!t || t->ne[0] != n0 || t->ne[1] != n1 || t->ne[2] != n2 || t->ne[3] != n3 || (!matrix && t->type != GGML_TYPE_F32)) {
    fail("tensor " + name + " is missing or has the wrong type or shape");
  }
  return t;
}

const uint8_t* Pack::bytes(const ggml_tensor* tensor) const {
  return data() + gguf_get_tensor_offset(gguf_, gguf_find_tensor(gguf_, tensor->name));
}

std::span<const int32_t> Pack::integers(const std::string& name) const {
  const ggml_tensor* t = ggml_get_tensor(tensors_, name.c_str());
  if (!t || t->type != GGML_TYPE_I32 || !ggml_is_vector(t)) fail("tensor " + name + " is missing or is not a list of integers");
  return {reinterpret_cast<const int32_t*>(bytes(t)), static_cast<size_t>(t->ne[0])};
}

Table Pack::table(const std::string& name) const {
  const ggml_tensor* keys = ggml_get_tensor(tensors_, (name + ".keys").c_str());
  if (!keys || keys->type != GGML_TYPE_I64 || !ggml_is_vector(keys)) fail("table " + name + " is missing");
  const Table table{{reinterpret_cast<const int64_t*>(bytes(keys)), static_cast<size_t>(keys->ne[0])}, integers(name + ".values")};
  if (table.keys.size() != table.values.size()) fail("table " + name + " is not complete");
  return table;
}

}  // namespace mm_qwen3_aligner

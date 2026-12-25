#include "pack.h"

#include <cstring>

#ifdef _WIN32
#define NOMINMAX
#include <windows.h>
#else
#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>
#endif

namespace mm_gigaam {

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
  // The counterpart of MADV_WILLNEED below (best effort).
  WIN32_MEMORY_RANGE_ENTRY all{const_cast<uint8_t*>(data_), size_};
  PrefetchVirtualMemory(GetCurrentProcess(), 1, &all, 0);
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
  ::madvise(at, size_, MADV_WILLNEED);  // read ahead instead of faulting page by page on a cold start
  data_ = static_cast<const uint8_t*>(at);
#endif
  try {
    const auto utf8 = path.u8string();
    gguf_ = gguf_init_from_file(reinterpret_cast<const char*>(utf8.c_str()), {true, &tensors_});
    if (!gguf_) fail("not a GGUF file");
    if (gguf_get_alignment(gguf_) != 32) fail("bad alignment");
    offset_ = gguf_get_data_offset(gguf_);
    ggml_tensor* t = ggml_get_first_tensor(tensors_);  // in the file's order
    for (int64_t i = 0; i < gguf_get_n_tensors(gguf_); ++i, t = ggml_get_next_tensor(tensors_, t)) {
      if (!t || std::strcmp(t->name, gguf_get_tensor_name(gguf_, i))) fail("bad tensor list");
      const size_t at_byte = offset_ + gguf_get_tensor_offset(gguf_, i);
      if (at_byte > size_ || ggml_nbytes(t) > size_ - at_byte) fail("tensor data lies outside the file");
      t->data = const_cast<uint8_t*>(data_) + at_byte;
    }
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
#elif defined(_WIN32)
  SYSTEM_INFO info;
  GetSystemInfo(&info);
  const auto page = static_cast<uintptr_t>(info.dwPageSize);
  const auto begin = (reinterpret_cast<uintptr_t>(from) + page - 1) / page * page;
  const auto end = (reinterpret_cast<uintptr_t>(from) + bytes) / page * page;
  // On pages that are not locked this only takes them out of the working set, as MADV_DONTNEED does (the file cache
  // keeps them). It reports ERROR_NOT_LOCKED for that, by design.
  if (end > begin) (void)VirtualUnlock(reinterpret_cast<void*>(begin), end - begin);
#else
  (void)from;
  (void)bytes;
#endif
}

void Pack::check(const std::string& model) const {
  if (text("general.architecture") != "gigaam") fail("not a GigaAM pack");
  if (text("gigaam.converter_version") != "1") fail("made by a converter that this version does not know");
  std::string name = text("general.name");  // "GigaAM v3 e2e_rnnt"
  for (char& c : name) c = c == ' ' || c == '_' ? '-' : c >= 'A' && c <= 'Z' ? static_cast<char>(c - 'A' + 'a') : c;
  if (name != model) fail("this is the pack of " + name + ", not of " + model);
}

std::string Pack::text(const char* key) const {
  const auto id = gguf_find_key(gguf_, key);
  if (id < 0 || gguf_get_kv_type(gguf_, id) != GGUF_TYPE_STRING) fail(std::string("missing ") + key);
  return gguf_get_val_str(gguf_, id);
}

std::vector<std::string> Pack::strings(const char* key) const {
  const auto id = gguf_find_key(gguf_, key);
  if (id < 0 || gguf_get_kv_type(gguf_, id) != GGUF_TYPE_ARRAY || gguf_get_arr_type(gguf_, id) != GGUF_TYPE_STRING ||
      gguf_get_arr_n(gguf_, id) == 0) {
    fail(std::string("missing ") + key);
  }
  std::vector<std::string> values;
  for (size_t i = 0; i < gguf_get_arr_n(gguf_, id); ++i) values.emplace_back(gguf_get_arr_str(gguf_, id, i));
  return values;
}

int Pack::number(const char* key) const {
  const auto id = gguf_find_key(gguf_, key);
  if (id < 0 || gguf_get_kv_type(gguf_, id) != GGUF_TYPE_INT32) fail(std::string("missing ") + key);
  return gguf_get_val_i32(gguf_, id);
}

std::vector<int> Pack::numbers(const char* key) const {
  const auto id = gguf_find_key(gguf_, key);
  if (id < 0 || gguf_get_kv_type(gguf_, id) != GGUF_TYPE_ARRAY || gguf_get_arr_type(gguf_, id) != GGUF_TYPE_INT32) {
    fail(std::string("missing ") + key);
  }
  const auto* values = static_cast<const int32_t*>(gguf_get_arr_data(gguf_, id));
  return {values, values + gguf_get_arr_n(gguf_, id)};
}

ggml_tensor* Pack::find(const std::string& name, bool matrix, int64_t n0, int64_t n1, int64_t n2, int64_t n3) const {
  ggml_tensor* t = ggml_get_tensor(tensors_, name.c_str());
  const bool half = !t && matrix;
  if (half) t = ggml_get_tensor(tensors_, (name + ".f16").c_str());
  if (!t || t->ne[0] != n0 || t->ne[1] != n1 || t->ne[2] != n2 || t->ne[3] != n3 || (!matrix && t->type != GGML_TYPE_F32) ||
      (half && t->type != GGML_TYPE_F16)) {
    fail("tensor " + name + " is missing or has the wrong type or shape");
  }
  return t;
}

}  // namespace mm_gigaam

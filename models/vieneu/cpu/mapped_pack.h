#pragma once

#if defined(_WIN32)
#include "vc/windows_process.h"
#else
#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>
#endif

#include <cstddef>
#include <filesystem>
#include <string>

namespace vcvn {

class MappedPack {
 public:
  MappedPack() = default;
  MappedPack(const MappedPack&) = delete;
  MappedPack& operator=(const MappedPack&) = delete;

  ~MappedPack() {
    if (!data_) return;
#if defined(_WIN32)
    UnmapViewOfFile(data_);
#else
    munmap(const_cast<char*>(data_), size_);
#endif
  }

  bool open(const std::string& path, [[maybe_unused]] bool prefetch = false) {
    if (data_) return false;
#if defined(_WIN32)
    const auto filename = std::filesystem::u8path(path);
    const vc::win::Handle file(CreateFileW(filename.c_str(), GENERIC_READ, FILE_SHARE_READ, nullptr,
                                           OPEN_EXISTING, FILE_ATTRIBUTE_NORMAL, nullptr));
    LARGE_INTEGER size{};
    if (!file || !GetFileSizeEx(file.get(), &size) || size.QuadPart < 16) return false;
    const vc::win::Handle mapping(CreateFileMappingW(file.get(), nullptr, PAGE_READONLY, 0, 0, nullptr));
    if (!mapping) return false;
    size_ = static_cast<size_t>(size.QuadPart);
    data_ = static_cast<const char*>(MapViewOfFile(mapping.get(), FILE_MAP_READ, 0, 0, 0));
#else
    const int fd = ::open(path.c_str(), O_RDONLY);
    if (fd < 0) return false;
    struct stat st{};
    if (fstat(fd, &st) != 0 || st.st_size < 16) {
      ::close(fd);
      return false;
    }
    size_ = static_cast<size_t>(st.st_size);
    int flags = MAP_PRIVATE;
#if defined(MAP_POPULATE)
    if (prefetch) flags |= MAP_POPULATE;
#endif
    void* view = mmap(nullptr, size_, PROT_READ, flags, fd, 0);
    ::close(fd);
    if (view != MAP_FAILED) data_ = static_cast<const char*>(view);
#endif
    return data_ != nullptr;
  }

  const char* data() const { return data_; }
  size_t size() const { return size_; }

 private:
  const char* data_ = nullptr;
  size_t size_ = 0;
};

}  // namespace vcvn

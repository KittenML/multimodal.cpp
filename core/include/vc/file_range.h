// vc/file_range.h: reads parts of a file into memory, for weights and other large files.
//
// std::ifstream is slow for these on Windows: Microsoft's library asks the system for 4 KB at a time, however much the
// caller wants. A program with low I/O priority, such as a scheduled task, gets no read-ahead either, and then a disk is
// tens of times slower. Here the system is asked for several MB at a time.
#pragma once

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <filesystem>
#include <utility>

#include <fcntl.h>
#ifdef _WIN32
#include <io.h>  // no <windows.h>: engines include this header
#include <share.h>
#else
#include <sys/stat.h>
#include <unistd.h>

#include <cerrno>
#endif

namespace vc {

class FileRange {
 public:
  FileRange() = default;
  // Converts to false when the file cannot be opened.
  explicit FileRange(const std::filesystem::path& path) {
#ifdef _WIN32
    if (_wsopen_s(&file_, path.c_str(), _O_RDONLY | _O_BINARY | _O_NOINHERIT, _SH_DENYNO, 0) != 0)
      file_ = -1;
    if (file_ != -1) size_ = static_cast<uint64_t>(std::max<int64_t>(0, _filelengthi64(file_)));
#else
    file_ = ::open(path.c_str(), O_RDONLY | O_CLOEXEC);
    if (struct stat info; file_ != -1 && ::fstat(file_, &info) == 0) size_ = static_cast<uint64_t>(info.st_size);
#endif
  }
  FileRange(FileRange&& other) noexcept
      : file_(std::exchange(other.file_, -1)), size_(std::exchange(other.size_, 0)) {}
  FileRange& operator=(FileRange&& other) noexcept {
    std::swap(file_, other.file_);
    std::swap(size_, other.size_);
    return *this;
  }
  ~FileRange() {
    if (file_ == -1) return;
#ifdef _WIN32
    _close(file_);
#else
    ::close(file_);
#endif
  }

  explicit operator bool() const { return file_ != -1; }
  uint64_t size() const { return size_; }

  // Copies `bytes` bytes at `offset` to `out` and returns how many there were: fewer when the file ends or a read
  // fails, none without a file. Not const: a read moves the file's position on Windows, so each thread needs an object
  // of its own.
  size_t read(uint64_t offset, void* out, size_t bytes) {
    if (file_ == -1) return 0;  // Windows ends a process that reads from an invalid file
#ifdef _WIN32
    if (_lseeki64(file_, static_cast<int64_t>(offset), SEEK_SET) == -1) return 0;
#endif
    size_t done = 0;
    while (done < bytes) {
      const size_t piece = std::min(bytes - done, size_t{8} << 20);  // macOS refuses a read of more than 2 GB
#ifdef _WIN32
      const auto got = _read(file_, static_cast<char*>(out) + done, static_cast<unsigned>(piece));
#else
      const auto got = ::pread(file_, static_cast<char*>(out) + done, piece, static_cast<off_t>(offset + done));
      if (got < 0 && errno == EINTR) continue;
#endif
      if (got <= 0) break;
      done += static_cast<size_t>(got);
    }
    return done;
  }

  // Replaces `out`, a std::string or a std::vector of bytes, with the whole file. False when it cannot be read.
  template <class Bytes>
  bool read_all(Bytes& out) {
    if (!*this) return false;
    out.resize(static_cast<size_t>(size_));
    return read(0, out.data(), out.size()) == out.size();
  }

 private:
  int file_ = -1;
  uint64_t size_ = 0;
};

}  // namespace vc

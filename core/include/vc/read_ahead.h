// vc/read_ahead.h: brings files into the system's file cache while a loader works on them.
//
// A loader that maps its files waits for the disk again and again, a few pages at a time. Reading beside it, in large
// pieces, costs one buffer per thread and no second copy of the weights. Name only what will be used: on a slow disk
// everything else makes the loading wait.
#pragma once

#include <algorithm>
#include <array>
#include <atomic>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <memory>
#include <new>
#include <system_error>
#include <thread>
#include <utility>
#include <vector>

#include "file_range.h"  // KittenTTS 2 includes this file without the include folder

namespace vc {

// Keep it as long as the loading: it stops when it is destroyed.
class ReadAhead {
 public:
  struct Part {
    std::filesystem::path file;
    uint64_t from = 0, to = UINT64_MAX;
  };

  ReadAhead() = default;
  ReadAhead(const ReadAhead&) = delete;
  ReadAhead& operator=(const ReadAhead&) = delete;
  ~ReadAhead() {
    stop_ = true;
    for (auto& thread : threads_)
      if (thread.joinable()) thread.join();
  }

  // Reads the parts in this order, two at a time. Call it once. What cannot be read is left to the loader to report.
  void start(std::vector<Part> parts) {
    parts_ = std::move(parts);
    try {
      for (size_t i = 0; i < threads_.size() && i < parts_.size(); ++i) threads_[i] = std::thread([this] { run(); });
    } catch (const std::system_error&) {  // no thread to be had: only slower
    }
  }

 private:
  void run() {
    constexpr uint64_t kPiece = uint64_t{8} << 20;
    const std::unique_ptr<char[]> piece(new (std::nothrow) char[kPiece]);
    if (!piece) return;
    for (size_t i; !stop_ && (i = next_++) < parts_.size();) {
      const Part& part = parts_[i];
      FileRange file(part.file);
      for (uint64_t at = part.from; at < part.to && !stop_;) {
        const size_t got = file.read(at, piece.get(), size_t(std::min(kPiece, part.to - at)));
        if (got == 0) break;
        at += got;
      }
    }
  }

  std::vector<Part> parts_;
  std::array<std::thread, 2> threads_;
  std::atomic<size_t> next_{0};
  std::atomic<bool> stop_{false};
};

}  // namespace vc

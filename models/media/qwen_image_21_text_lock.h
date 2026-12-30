#pragma once

// Whether the computer has room to page-lock the text encoder of the Qwen Image pipeline.

#include <cstddef>

#if defined(__linux__)
#include <unistd.h>

#include "ltx25_cuda/memory_left.h"
#endif

namespace vc::media {

// Page-locked memory can be neither reclaimed nor swapped out: at most a third of the computer's memory (or of the
// container's), with 4 GiB of what is free now left over.
inline bool qwen_image_lock_fits(size_t bytes, size_t total, size_t free) {
  return bytes <= total / 3 && bytes + (size_t(4) << 30) <= free;
}

#if defined(__linux__)
// The same with this computer's numbers, or its container's (cgroup v1 or v2).
inline bool qwen_image_lock_fits(size_t bytes) {
  size_t total = size_t(sysconf(_SC_PHYS_PAGES)) * size_t(sysconf(_SC_PAGESIZE));
  const size_t free = ltx25::memory_left("/proc/meminfo", "/proc/self/cgroup", "/sys/fs/cgroup", &total);
  return qwen_image_lock_fits(bytes, total, free);
}
#endif

}  // namespace vc::media

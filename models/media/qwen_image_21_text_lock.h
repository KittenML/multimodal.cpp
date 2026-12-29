#pragma once

// Whether the computer has room to page-lock the text encoder of the Qwen Image pipeline.

#include <cstddef>

#if defined(__linux__)
#include <unistd.h>

#include <algorithm>
#include <fstream>
#include <string>
#endif

namespace vc::media {

// Page-locked memory can be neither reclaimed nor swapped out: at most a third of the computer's memory (or of the
// container's), with 4 GiB of what is free now left over.
inline bool qwen_image_lock_fits(size_t bytes, size_t total, size_t free) {
  return bytes <= total / 3 && bytes + (size_t(4) << 30) <= free;
}

#if defined(__linux__)
// The same with this computer's numbers.
inline bool qwen_image_lock_fits(size_t bytes) {
  size_t total = size_t(sysconf(_SC_PHYS_PAGES)) * size_t(sysconf(_SC_PAGESIZE)), free = 0;
  std::ifstream info("/proc/meminfo");
  for (std::string key; info >> key; info.ignore(64, '\n'))
    if (key == "MemAvailable:" && info >> free) {
      free *= 1024;
      break;
    }
  // shortcut: cgroup v1 limits are not read (the third of the computer's memory still holds); read them if one is run out
  size_t limit = 0, used = 0;
  std::ifstream group("/sys/fs/cgroup/memory.max"), counts("/sys/fs/cgroup/memory.stat");
  if (group >> limit) {  // "max" does not parse
    for (std::string key; counts >> key; counts.ignore(64, '\n'))
      if (key == "anon" && counts >> used) break;  // file pages make room on demand
    total = std::min(total, limit);
    free = std::min(free, limit - std::min(used, limit));
  }
  return qwen_image_lock_fits(bytes, total, free);
}
#endif

}  // namespace vc::media

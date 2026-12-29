#pragma once

// What the Qwen Image pipeline needs for its page-locked copy of the text layers: the Q8_0 form of BF16 weights, and
// whether the computer has room for the copy.

#include <ggml.h>

#include <algorithm>
#include <bit>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>

#if defined(_WIN32)
#include "vc/windows_process.h"
#else
#include <unistd.h>

#include <fstream>
#include <string>
#endif

namespace vc::media {

// The Q8_0 form of `blocks` blocks of the BF16 values at `values`: what ggml_quantize_chunk makes of them (32 values as
// an FP16 scale and 32 rounded bytes), straight from BF16 and in loops that the compiler vectorizes, so that the copy of
// a 13 GB text encoder takes seconds. Any thread.
inline void qwen_image_q8_0(uint8_t* to, const uint8_t* values, size_t blocks) {
  constexpr size_t kValues = 32;
  for (size_t block = 0; block < blocks; ++block, values += kValues * sizeof(uint16_t), to += sizeof(ggml_fp16_t) + kValues) {
    uint16_t stored[kValues];
    std::memcpy(stored, values, sizeof(stored));
    float value[kValues];
    int32_t most = 0;  // the bits of the largest magnitude
    for (size_t i = 0; i < kValues; ++i) {
      const uint32_t bits = uint32_t(stored[i]) << 16;
      value[i] = std::bit_cast<float>(bits);
      most = std::max(most, int32_t(bits & 0x7fffffff));
    }
    const float scale = std::bit_cast<float>(most) / 127.0f, inverse = scale != 0 ? 1.0f / scale : 0.0f;
    const ggml_fp16_t half = ggml_fp32_to_fp16(scale);
    int8_t quants[kValues];
    for (size_t i = 0; i < kValues; ++i) {
      const float scaled = value[i] * inverse, size = std::fabs(scaled);
      const int whole = int(size), rounded = whole + int(size - float(whole) >= 0.5f);  // as roundf
      quants[i] = int8_t(scaled < 0 ? -rounded : rounded);
    }
    std::memcpy(to, &half, sizeof(half));
    std::memcpy(to + sizeof(half), quants, sizeof(quants));
  }
}

// Page-locked memory cannot be swapped out: a copy takes at most a third of the computer's memory (or of the container's),
// and leaves 4 GiB of what is free now.
inline bool qwen_image_copy_fits(size_t bytes, size_t total, size_t free) {
  return bytes <= total / 3 && bytes + (size_t(4) << 30) <= free;
}

// The same with this computer's numbers.
inline bool qwen_image_copy_fits(size_t bytes) {
  size_t total = 0, free = 0;
#if defined(_WIN32)
  MEMORYSTATUSEX memory{sizeof(memory)};
  if (GlobalMemoryStatusEx(&memory)) total = size_t(memory.ullTotalPhys), free = size_t(memory.ullAvailPhys);
#else
  total = size_t(sysconf(_SC_PHYS_PAGES)) * size_t(sysconf(_SC_PAGESIZE));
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
#endif
  return qwen_image_copy_fits(bytes, total, free);
}

}  // namespace vc::media

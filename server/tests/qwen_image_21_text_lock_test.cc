// qwen_image_lock_fits() must keep a small or a full computer's memory free of the page-locked text encoder.
#include "qwen_image_21_text_lock.h"

#include <cstdio>

#if defined(__linux__)
#include <cstdlib>
#include <filesystem>
#include <fstream>
#endif

int main() {
  using vc::media::qwen_image_lock_fits;
  const auto gib = [](size_t n) { return n << 30; };
  // The 13 GiB encoder: 32 GiB computers are too small, a 64 GiB one needs 17 GiB free.
  if (qwen_image_lock_fits(gib(13), gib(32), gib(28)) || !qwen_image_lock_fits(gib(13), gib(64), gib(17)) ||
      qwen_image_lock_fits(gib(13), gib(64), gib(16)))
    return std::fputs("qwen_image_lock_fits is wrong\n", stderr), 1;
#if defined(__linux__)
  // `docker --memory=14g` on a cgroup v1 host with 64 GiB: the encoder must not be locked there.
  char folder[] = "/tmp/qwen-lock-XXXXXX";
  if (!mkdtemp(folder)) return 1;
  const std::filesystem::path top = folder;
  std::filesystem::create_directories(top / "memory");
  std::ofstream(top / "meminfo") << "MemAvailable: " << (gib(60) >> 10) << " kB\n";
  std::ofstream(top / "cgroup") << "5:memory:/docker/x\n";
  std::ofstream(top / "memory/memory.limit_in_bytes") << gib(14) << "\n";
  std::ofstream(top / "memory/memory.usage_in_bytes") << gib(2) << "\n";
  size_t total = gib(64);
  const size_t free = ltx25::memory_left(top / "meminfo", top / "cgroup", top, &total);
  std::filesystem::remove_all(top);
  if (total != gib(14) || free != gib(12) || qwen_image_lock_fits(gib(13), total, free))
    return std::fputs("the container's limit is not read\n", stderr), 1;
#endif
  return 0;
}

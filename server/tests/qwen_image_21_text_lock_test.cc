// qwen_image_lock_fits() must keep a small or a full computer's memory free of the page-locked text encoder.
#include "qwen_image_21_text_lock.h"

#include <cstdio>

int main() {
  using vc::media::qwen_image_lock_fits;
  const auto gib = [](size_t n) { return n << 30; };
  // The 13 GiB encoder: 32 GiB computers are too small, a 64 GiB one needs 17 GiB free.
  if (qwen_image_lock_fits(gib(13), gib(32), gib(28)) || !qwen_image_lock_fits(gib(13), gib(64), gib(17)) ||
      qwen_image_lock_fits(gib(13), gib(64), gib(16)))
    return std::fputs("qwen_image_lock_fits is wrong\n", stderr), 1;
  return 0;
}

// qwen_image_q8_0() must make ggml's Q8_0 bytes, and qwen_image_copy_fits() keep a small computer free of the copy.
#include "qwen_image_21_text_copy.h"

#include <algorithm>
#include <cstdio>
#include <iterator>
#include <vector>

int main() {
  constexpr size_t kWidth = 4096, kRows = 64, kValues = kWidth * kRows, kBytes = kValues / 32 * 34;
  std::vector<ggml_bf16_t> stored(kValues);
  for (size_t i = 0; i < kValues; ++i) stored[i] = ggml_fp32_to_bf16(float(i * 7919 % 251) / 64.0f - 2.0f);
  for (size_t i = 0; i < 32; ++i) stored[i] = ggml_fp32_to_bf16(0.0f);  // a block of zeros
  // A block whose scale is 1: values halfway between two steps round away from zero.
  const float halves[]{127, 0.5f, -0.5f, 1.5f, -1.5f, 2.5f, -2.5f, 126.5f, -126.5f, -127};
  for (size_t i = 0; i < std::size(halves); ++i) stored[32 + i] = ggml_fp32_to_bf16(halves[i]);
  std::vector<float> values(kValues);
  for (size_t i = 0; i < kValues; ++i) values[i] = ggml_bf16_to_fp32(stored[i]);
  std::vector<uint8_t> reference(kBytes), made(kBytes);
  ggml_quantize_chunk(GGML_TYPE_Q8_0, values.data(), reference.data(), 0, kRows, kWidth, nullptr);
  const auto* file = reinterpret_cast<const uint8_t*>(stored.data());
  // Piece by piece, as the copy's threads do: whole blocks from any block on.
  for (size_t block = 0, blocks = 1; block < kValues / 32; block += blocks, blocks = blocks * 3 % 97) {
    blocks = std::min(blocks, kValues / 32 - block);
    vc::media::qwen_image_q8_0(made.data() + block * 34, file + block * 64, blocks);
  }
  if (made != reference) return std::fputs("Q8_0 differs from ggml's\n", stderr), 1;
  // The 7 GB and 13 GB copies on computers of 16, 32 and 64 GiB.
  using vc::media::qwen_image_copy_fits;
  const auto gib = [](size_t n) { return n << 30; };
  if (qwen_image_copy_fits(gib(7), gib(16), gib(14)) || !qwen_image_copy_fits(gib(7), gib(32), gib(20)) ||
      qwen_image_copy_fits(gib(7), gib(32), gib(10)) || qwen_image_copy_fits(gib(13), gib(32), gib(28)) ||
      !qwen_image_copy_fits(gib(13), gib(64), gib(40)) || qwen_image_copy_fits(size_t(1) << 50))
    return std::fputs("qwen_image_copy_fits is wrong\n", stderr), 1;
  return 0;
}

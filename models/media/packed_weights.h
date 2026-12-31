// BF16 weights in 13 of their 16 bits, for block kernels (gpu_block.h) that multiply with their value as FP16.
#pragma once

#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <span>

namespace vc::media {

constexpr size_t kPackedValues = 256, kPackedBytes = 416;  // so many values take so many bytes

// Eight times the FP16 value of a BF16 number, as FP16. Its last three bits are zero: an FP16 number below 2^-14 has fewer
// bits than BF16, but not eight times that number. False when the FP16 value would be 8192 or more, or not a number.
inline bool eightfold_fp16(uint16_t value, uint16_t& result) {
  constexpr uint32_t kBias = 127 - 15 - 3;  // of the exponents of BF16 and FP16, and the factor of eight
  const uint32_t size = value & 0x7fff, sign = value & 0x8000;
  if (size >= (127 + 13) << 7) return false;
  if (size >= (127 - 17) << 7) return result = uint16_t(sign | (size - (kBias << 7)) << 3), true;
  float number;  // below 2^-17 FP16 rounds BF16 to a multiple of 2^-24
  const uint32_t bits = size << 16;
  std::memcpy(&number, &bits, sizeof(number));
  result = uint16_t(sign | uint32_t(std::nearbyint(number * 16777216.0f)) << 3);
  return true;
}

// Packs values in the order that the kernels read them (src/ggml-cuda/mmh.cu). False when one of them has no packed form.
inline bool pack_bf16(std::span<const uint16_t, kPackedValues> values, std::span<uint8_t, kPackedBytes> packed) {
  // Two values at a time, one in each half of a word. Nearly every group needs no more than a subtraction and a shift.
  std::array<uint32_t, kPackedValues / 2> pairs;
  std::memcpy(pairs.data(), values.data(), sizeof(pairs));
  uint32_t low = 0x80008000u, high = 0;
  for (auto& pair : pairs) {
    const uint32_t size = pair & 0x7fff7fffu;
    low &= (size | 0x80008000u) - 0x37003700u;  // the top bits stay where both are 2^-17 or more
    high |= size + 0x3a003a00u;                 // and are set where one is 8192 or more
    pair = ((size - 0x36803680u) & 0x0fff0fffu) << 3 | (pair & 0x80008000u);
  }
  if (high & 0x80008000u) return false;
  if ((low & 0x80008000u) != 0x80008000u) {
    for (size_t i = 0; i < kPackedValues; i += 2) {
      uint16_t two[2];
      if (!eightfold_fp16(values[i], two[0]) || !eightfold_fp16(values[i + 1], two[1])) return false;
      std::memcpy(&pairs[i / 2], two, sizeof(two));
    }
  }
  for (size_t part = 0; part < 8; ++part) {  // 32 values: 13 pairs, with the bits of the other three where they have zeros
    const auto* pair = &pairs[16 * part];
    std::array<uint32_t, 13> words;
    for (size_t i = 0; i < 12; ++i) words[i] = pair[i] | (pair[13 + i / 4] >> (3 + 3 * (i % 4)) & 0x00070007u);
    words[12] = pair[12];
    for (size_t i = 0; i < 3; ++i) words[12] |= (pair[13 + i] >> 15 & 0x00010001u) << i;
    std::memcpy(packed.data() + 48 * part + (part < 2 ? 0 : 32), words.data(), 48);
    std::memcpy(packed.data() + 96 + 16 * (part % 2) + 4 * (part / 2), &words[12], 4);
  }
  return true;
}

}  // namespace vc::media

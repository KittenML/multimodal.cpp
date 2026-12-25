#include "ternary.h"

#include <algorithm>
#include <cstring>
#include <vector>

#include "kt2n/bf16.h"

namespace kt2n::gg {
namespace {

constexpr int kGroup = 128;  // weights per scale
constexpr int kBlock2 = 64;  // weights per Q2_0 block: FP16 scale d, then 16 bytes of 2-bit codes, value (code - 1) * d
constexpr int kBlock32 = 32;  // weights per Q4_0 (value (code - 8) * d) and Q8_0 (value code * d) block

ggml_fp16_t exact_fp16(float scale, const std::string& name) {
  const ggml_fp16_t half = ggml_fp32_to_fp16(scale);
  if (ggml_fp16_to_fp32(half) != scale) throw FormatError(name + ": a scale is not an exact FP16 number");
  return half;
}

// Codes of the file: 0 is 0, 1 is +scale, 2 is -scale. Q2_0 stores 1, 2 and 0 for them.
uint32_t q2_codes(uint32_t word) {
  const uint32_t low = word & 0x55555555u, high = (word >> 1) & 0x55555555u;
  return (low << 1) | (~(low | high) & 0x55555555u);
}

}  // namespace

bool holds_ternary(ggml_type type) {
  return type == GGML_TYPE_Q2_0 || type == GGML_TYPE_Q4_0 || type == GGML_TYPE_Q8_0 || type == GGML_TYPE_BF16 ||
         type == GGML_TYPE_F32;
}

void convert_ternary(const TensorInfo& matrix, ggml_type type, int64_t first, int64_t last, void* out) {
  const int64_t columns = matrix.cols(), words = columns / 16, groups = columns / kGroup;
  const auto* codes = reinterpret_cast<const uint32_t*>(matrix.codes.ptr);
  const auto* scales = reinterpret_cast<const uint16_t*>(matrix.scales.ptr);
  const size_t row_bytes = ggml_row_size(type, columns);
  std::vector<float> values(type == GGML_TYPE_BF16 ? size_t(columns) : 0);
  for (int64_t row = first; row < last; ++row) {
    const uint32_t* word = codes + row * words;
    auto* to = static_cast<uint8_t*>(out) + size_t(row) * row_bytes;
    for (int64_t group = 0; group < groups; ++group) {
      const float scale = bf16_to_f32(scales[row * groups + group]);
      const uint32_t* from = word + group * (kGroup / 16);
      uint32_t invalid = 0;
      for (int i = 0; i < kGroup / 16; ++i) invalid |= from[i] & (from[i] >> 1) & 0x55555555u;
      if (invalid) throw FormatError(matrix.name + ": invalid ternary code");
      const auto sign = [&](int column) {
        const uint32_t code = (from[column / 16] >> (2 * (column % 16))) & 3u;
        return code == 1 ? 1 : code == 2 ? -1 : 0;
      };
      if (type == GGML_TYPE_Q2_0) {
        const ggml_fp16_t d = exact_fp16(scale, matrix.name);
        for (int block = 0; block < kGroup / kBlock2; ++block, to += 18) {
          uint32_t packed[4];
          for (int i = 0; i < 4; ++i) packed[i] = q2_codes(from[block * 4 + i]);
          std::memcpy(to, &d, 2);
          std::memcpy(to + 2, packed, 16);
        }
      } else if (type == GGML_TYPE_Q4_0) {
        const ggml_fp16_t d = exact_fp16(scale, matrix.name);
        for (int block = 0; block < kGroup / kBlock32; ++block, to += 18) {
          std::memcpy(to, &d, 2);
          for (int i = 0; i < 16; ++i)
            to[2 + i] = uint8_t((8 + sign(block * 32 + i)) | ((8 + sign(block * 32 + 16 + i)) << 4));
        }
      } else if (type == GGML_TYPE_Q8_0) {
        const ggml_fp16_t d = exact_fp16(scale, matrix.name);
        for (int block = 0; block < kGroup / kBlock32; ++block, to += 34) {
          std::memcpy(to, &d, 2);
          for (int i = 0; i < 32; ++i) to[2 + i] = uint8_t(int8_t(sign(block * 32 + i)));
        }
      } else {
        float* f = type == GGML_TYPE_F32 ? reinterpret_cast<float*>(to) + group * kGroup : values.data() + group * kGroup;
        for (int i = 0; i < kGroup; ++i) f[i] = float(sign(i)) * scale;
      }
    }
    if (type == GGML_TYPE_BF16) ggml_fp32_to_bf16_row(values.data(), reinterpret_cast<ggml_bf16_t*>(to), columns);
  }
}

}  // namespace kt2n::gg

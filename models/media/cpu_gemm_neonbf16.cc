// The BF16 half of the Arm kernels of cpu_gemm_neon.cc: compiled for FEAT_BF16 and called only on processors that have it.
#include "cpu_gemm_neon.h"

#include "cpu_gemm_arm.h"

#include <cstring>
#include <vector>

namespace vc::media::arm {
namespace {

inline uint16x8_t narrow(float32x4_t low, float32x4_t high) {
  return vreinterpretq_u16_bf16(vcvtq_high_bf16_f32(vcvtq_low_bf16_f32(low), high));
}

// `count` values of one output from depth k0 on, as BF16.
void row_as_bf16(const Weights& w, int64_t row, int64_t k0, int count, uint16_t* to) {
  const char* data = w.data + row * w.row_bytes;
  int k = 0;
  if (w.type == GGML_TYPE_BF16) {
    std::memcpy(to, data + k0 * 2, size_t(count) * 2);
  } else if (w.type == GGML_TYPE_F32) {
    const auto* x = reinterpret_cast<const float*>(data) + k0;
    for (; k + 8 <= count; k += 8) vst1q_u16(to + k, narrow(vld1q_f32(x + k), vld1q_f32(x + k + 4)));
    for (; k < count; ++k) to[k] = ggml_fp32_to_bf16(x[k]).bits;
  } else if (w.type == GGML_TYPE_F16) {
    const auto* x = reinterpret_cast<const uint16_t*>(data) + k0;
    for (; k + 8 <= count; k += 8) {
      const float16x8_t half = vreinterpretq_f16_u16(vld1q_u16(x + k));
      vst1q_u16(to + k, narrow(vcvt_f32_f16(vget_low_f16(half)), vcvt_high_f32_f16(half)));
    }
    for (; k < count; ++k) to[k] = ggml_fp32_to_bf16(ggml_fp16_to_fp32(x[k])).bits;
  } else if (w.type == GGML_TYPE_Q8_0) {  // blocks of 32: an F16 scale, then 32 signed bytes; k0 is a multiple of 32
    const char* block = data + k0 / 32 * 34;
    for (; k < count; k += 32, block += 34) {
      uint16_t half;
      std::memcpy(&half, block, 2);
      const float scale = ggml_fp16_to_fp32(half);
      const auto* values = reinterpret_cast<const int8_t*>(block + 2);
      for (int i = 0; i < 32; i += 8) {
        const int16x8_t whole = vmovl_s8(vld1_s8(values + i));
        vst1q_u16(to + k + i, narrow(vmulq_n_f32(vcvtq_f32_s32(vmovl_s16(vget_low_s16(whole))), scale),
                                     vmulq_n_f32(vcvtq_f32_s32(vmovl_high_s16(whole)), scale)));
      }
    }
  } else {
    static thread_local std::vector<float> wide;
    wide.resize(size_t(count));
    ggml_get_type_traits(w.type)->to_float(data + ggml_row_size(w.type, k0), wide.data(), count);
    for (; k < count; ++k) to[k] = ggml_fp32_to_bf16(wide[k]).bits;
  }
}

}  // namespace

void lay_rows_bf16(const float* x, size_t x_stride, int rows, int depth, uint16_t* to, size_t to_stride) {
  lay_fours(x, x_stride, rows, depth, to, to_stride);
  const size_t laid = size_t(depth + 3) / 4 * 4;  // lay_fours fills up to a multiple of 4
  if (to_stride > laid)
    for (int pair = 0; pair < (rows + 1) / 2; ++pair) std::memset(to + pair * 2 * to_stride + 2 * laid, 0, 4 * (to_stride - laid));
}

void pack_panel_bf16(const Weights& w, int64_t first, int64_t k0, int depth, uint16_t* panel) {
  const int padded = (depth + 7) / 8 * 8;
  const uint8_t* source;  // 16 rows of `padded` BF16 values, `apart` bytes from one another
  size_t apart;
  if (w.type == GGML_TYPE_BF16 && first + 16 <= w.outputs && depth == padded) {
    source = reinterpret_cast<const uint8_t*>(w.data) + first * w.row_bytes + k0 * 2;  // read where they are
    apart = w.row_bytes;
  } else {
    static thread_local std::vector<uint16_t> rows;
    rows.assign(size_t(16) * padded, 0);
    for (int j = 0; j < 16 && first + j < w.outputs; ++j) row_as_bf16(w, first + j, k0, depth, rows.data() + size_t(j) * padded);
    source = reinterpret_cast<const uint8_t*>(rows.data());
    apart = size_t(padded) * 2;
  }
  // [depth / 4][8 pairs of outputs]{four depths of the one, four of the other}
  for (int k = 0; k < padded; k += 8) {
    for (int pair = 0; pair < 8; ++pair) {
      const uint64x2_t a = vreinterpretq_u64_u8(vld1q_u8(source + 2 * pair * apart + k * 2));
      const uint64x2_t b = vreinterpretq_u64_u8(vld1q_u8(source + (2 * pair + 1) * apart + k * 2));
      vst1q_u16(panel + k / 4 * 64 + pair * 8, vreinterpretq_u16_u64(vzip1q_u64(a, b)));
      vst1q_u16(panel + (k / 4 + 1) * 64 + pair * 8, vreinterpretq_u16_u64(vzip2q_u64(a, b)));
    }
  }
}

void kernel_bf16(const uint16_t* panel, const uint16_t* x, size_t x_stride, int rows, int depth, float* y, size_t y_stride, bool more) {
  multiply_fours(reinterpret_cast<const uint8_t*>(panel), x, x_stride, rows, depth, y, y_stride, more);
}

}  // namespace vc::media::arm

// The NEON kernels with BF16 weights and Q8 ones in BF16 products of small matrices (BFMMLA), for processors that have
// the instruction. It adds the products of two rows of x with two outputs over four depths: 16 of them, four times what a
// multiply-add of F32 does.
#define MM_BF16_MATRICES 1
#include "cpu_kernels.h"
#include "cpu_neon.inl"

namespace mm_gigaam {
namespace {

// Rows of x two by two, as [depths / 4]{four values of the one, four of the other}. Zeros fill up the last four and take the
// place of a missing last row.
inline void lay_fours(const float* x, size_t x_stride, int rows, int depths, uint16_t* to, size_t to_stride) {
  for (int r = 0; r < rows; r += 2, x += 2 * x_stride, to += 2 * to_stride) {
    const float* other = x + x_stride;
    const bool both = r + 1 < rows;
    int k = 0;
    for (; k + 4 <= depths; k += 4) {
      const bfloat16x8_t one = vcvtq_low_bf16_f32(vld1q_f32(x + k));
      vst1q_u16(to + 2 * k, vreinterpretq_u16_bf16(vcvtq_high_bf16_f32(one, both ? vld1q_f32(other + k) : vdupq_n_f32(0.f))));
    }
    if (k == depths) continue;
    float last[8] = {};
    for (int i = 0; k + i < depths; ++i) {
      last[i] = x[k + i];
      if (both) last[4 + i] = other[k + i];
    }
    vst1q_u16(to + 2 * k, vreinterpretq_u16_bf16(vcvtq_high_bf16_f32(vcvtq_low_bf16_f32(vld1q_f32(last)), vld1q_f32(last + 4))));
  }
}

// Eight outputs at four depths, as {four depths of the one output, four of the next} in four registers.
inline void put(uint16_t* to, uint16x8_t a, uint16x8_t b, uint16x8_t c, uint16x8_t d) {
  const uint32x4_t ab0 = vreinterpretq_u32_u16(vzip1q_u16(a, b)), ab1 = vreinterpretq_u32_u16(vzip2q_u16(a, b));
  const uint32x4_t cd0 = vreinterpretq_u32_u16(vzip1q_u16(c, d)), cd1 = vreinterpretq_u32_u16(vzip2q_u16(c, d));
  vst1q_u16(to, vreinterpretq_u16_u32(vzip1q_u32(ab0, cd0)));
  vst1q_u16(to + 8, vreinterpretq_u16_u32(vzip2q_u32(ab0, cd0)));
  vst1q_u16(to + 16, vreinterpretq_u16_u32(vzip1q_u32(ab1, cd1)));
  vst1q_u16(to + 24, vreinterpretq_u16_u32(vzip2q_u32(ab1, cd1)));
}
inline uint16x8_t narrow(float32x4_t a, float32x4_t b) {
  return vreinterpretq_u16_bf16(vcvtq_high_bf16_f32(vcvtq_low_bf16_f32(a), b));
}
inline uint16x8_t from_i8(const uint8_t* x, float32x4_t low, float32x4_t high) {
  const int16x8_t whole = vmovl_s8(vreinterpret_s8_u8(vld1_u8(x)));
  return narrow(vmulq_f32(vcvtq_f32_s32(vmovl_s16(vget_low_s16(whole))), low), vmulq_f32(vcvtq_f32_s32(vmovl_high_s16(whole)), high));
}

// Depths [k, k + depth) of a panel, as [depth / 4][8]{four depths of one output, four of the next}.
inline void expand_fours(WeightType type, const uint8_t* panel, int k, int depth, uint8_t* bytes) {
  auto* to = reinterpret_cast<uint16_t*>(bytes);
  const int end = k + depth;
  if (type == WeightType::kBf16) {
    for (int i = k; i < end; i += 4, to += 64) {
      for (int j = 0; j < 4; ++j) {
        const uint32x4_t first = vreinterpretq_u32_u8(vld1q_u8(panel + i * 32 + j * 16));
        const uint32x4_t next = i + 2 < end ? vreinterpretq_u32_u8(vld1q_u8(panel + (i + 2) * 32 + j * 16)) : vdupq_n_u32(0);
        vst1q_u16(to + j * 16, vreinterpretq_u16_u32(vzip1q_u32(first, next)));
        vst1q_u16(to + j * 16 + 8, vreinterpretq_u16_u32(vzip2q_u32(first, next)));
      }
    }
  } else {
    for (int i = k; i < end; i += 32) {
      const uint8_t* values = panel + i / 32 * 544;
      const V scale = load_f16(values);
      values += 32;
      for (int j = 0; j < 32; j += 4, values += 64, to += 64) {
        put(to, from_i8(values, scale.a, scale.b), from_i8(values + 16, scale.a, scale.b), from_i8(values + 32, scale.a, scale.b),
            from_i8(values + 48, scale.a, scale.b));
        put(to + 32, from_i8(values + 8, scale.c, scale.d), from_i8(values + 24, scale.c, scale.d), from_i8(values + 40, scale.c, scale.d),
            from_i8(values + 56, scale.c, scale.d));
      }
    }
  }
}

// Six rows with the 16 outputs of a panel, in assembly: 24 registers of sums, three of x and two of weights are all but
// three of the registers, and a compiler that loads one weight too early keeps sums on the stack (77 G products/s
// on a Neoverse V2 core instead of 134). sums: [3 pairs of rows][8]{two outputs of the one row, two of the other}.
inline void six_rows_of_fours(const uint16_t* w, const uint16_t* x, size_t pair_apart, int depth, float* sums) {
  const uint16_t *x1 = x + pair_apart, *x2 = x1 + pair_apart;
  int fours = (depth + 3) / 4;
#define MM_LINE(text) text "\n"
#define MM_SUMS(op) MM_LINE(op " {v0.4s-v3.4s}, [%[at]], #64") MM_LINE(op " {v4.4s-v7.4s}, [%[at]], #64") \
  MM_LINE(op " {v8.4s-v11.4s}, [%[at]], #64") MM_LINE(op " {v12.4s-v15.4s}, [%[at]], #64") \
  MM_LINE(op " {v16.4s-v19.4s}, [%[at]], #64") MM_LINE(op " {v20.4s-v23.4s}, [%[at]], #64")
#define MM_TWO(a, b, c, w) MM_LINE("bfmmla v" #a ".4s, v24.8h, " w) MM_LINE("bfmmla v" #b ".4s, v25.8h, " w) MM_LINE("bfmmla v" #c ".4s, v26.8h, " w)
#define MM_FOUR(a, b, c, d, e, f) MM_LINE("ldp q27, q28, [%[w]], #32") MM_TWO(a, b, c, "v27.8h") MM_TWO(d, e, f, "v28.8h")
  float* at = sums;
  asm volatile(
      MM_SUMS("ld1")
      MM_LINE("1:") MM_LINE("ldr q24, [%[x0]], #16") MM_LINE("ldr q25, [%[x1]], #16") MM_LINE("ldr q26, [%[x2]], #16")
      MM_FOUR(0, 8, 16, 1, 9, 17) MM_FOUR(2, 10, 18, 3, 11, 19) MM_FOUR(4, 12, 20, 5, 13, 21) MM_FOUR(6, 14, 22, 7, 15, 23)
      MM_LINE("subs %w[fours], %w[fours], #1") MM_LINE("b.ne 1b")
      MM_LINE("sub %[at], %[at], #384") MM_SUMS("st1")
      : [w] "+&r"(w), [x0] "+&r"(x), [x1] "+&r"(x1), [x2] "+&r"(x2), [fours] "+&r"(fours), [at] "+&r"(at)
      :
      : "cc", "memory", "v0", "v1", "v2", "v3", "v4", "v5", "v6", "v7", "v8", "v9", "v10", "v11", "v12", "v13", "v14", "v15", "v16", "v17", "v18",
        "v19", "v20", "v21", "v22", "v23", "v24", "v25", "v26", "v27", "v28");
#undef MM_LINE
#undef MM_SUMS
#undef MM_TWO
#undef MM_FOUR
}

#define MM_EIGHT(X, r) X(r, 0) X(r, 1) X(r, 2) X(r, 3) X(r, 4) X(r, 5) X(r, 6) X(r, 7)
#define MM_PAIRS(X) MM_EIGHT(X, 0) MM_EIGHT(X, 1)

// y: the rows of R pairs, one or two. The sums of a pair with two outputs share a register.
template <int R>
inline void fours_tile(const uint16_t* w, const uint16_t* x, size_t pair_apart, int depth, float* const* y, bool more) {
#define MM_DECLARE(r, j) float32x4_t s##r##j = vdupq_n_f32(0.f);
#define MM_LOAD(r, j) if constexpr (R > r) s##r##j = vcombine_f32(vld1_f32(y[2 * r] + 2 * j), vld1_f32(y[2 * r + 1] + 2 * j));
#define MM_STEP(j) { \
    const bfloat16x8_t v = vreinterpretq_bf16_u16(vld1q_u16(w + 8 * j)); \
    s0##j = vbfmmlaq_f32(s0##j, x0, v); \
    if constexpr (R > 1) { s1##j = vbfmmlaq_f32(s1##j, x1, v); } }
#define MM_STORE(r, j) if constexpr (R > r) { vst1_f32(y[2 * r] + 2 * j, vget_low_f32(s##r##j)); vst1_f32(y[2 * r + 1] + 2 * j, vget_high_f32(s##r##j)); }
  MM_PAIRS(MM_DECLARE)
  if (more) { MM_PAIRS(MM_LOAD) }
  for (int k = 0; k < depth; k += 4, w += 64, x += 8) {
    const bfloat16x8_t x0 = vreinterpretq_bf16_u16(vld1q_u16(x));
    const bfloat16x8_t x1 = R > 1 ? vreinterpretq_bf16_u16(vld1q_u16(x + pair_apart)) : x0;
    MM_STEP(0) MM_STEP(1) MM_STEP(2) MM_STEP(3) MM_STEP(4) MM_STEP(5) MM_STEP(6) MM_STEP(7)
    (void)x1;
  }
  MM_PAIRS(MM_STORE)
#undef MM_DECLARE
#undef MM_LOAD
#undef MM_STEP
#undef MM_STORE
}
#undef MM_EIGHT
#undef MM_PAIRS

// y (+)= x w^T for one panel of what the two functions above have laid out.
inline void multiply_fours(const uint8_t* bytes, const uint16_t* x, size_t x_stride, int rows, int depth, float* y, size_t y_stride,
                           bool more) {
  const auto* w = reinterpret_cast<const uint16_t*>(bytes);
  float none[16] = {};
  for (int r = 0; r < rows; r += 6, x += 6 * x_stride) {
    float* to[6];
    for (int i = 0; i < 6; ++i) to[i] = r + i < rows ? y + (r + i) * y_stride : none;
    if (rows - r > 4) {
      float sums[96] = {};
      for (int i = 0; more && i < 24; ++i) {
        vst1q_f32(sums + 4 * i, vcombine_f32(vld1_f32(to[i / 8 * 2] + i % 8 * 2), vld1_f32(to[i / 8 * 2 + 1] + i % 8 * 2)));
      }
      six_rows_of_fours(w, x, 2 * x_stride, depth, sums);
      for (int i = 0; i < 24; ++i) {
        const float32x4_t four = vld1q_f32(sums + 4 * i);
        vst1_f32(to[i / 8 * 2] + i % 8 * 2, vget_low_f32(four));
        vst1_f32(to[i / 8 * 2 + 1] + i % 8 * 2, vget_high_f32(four));
      }
    } else if (rows - r > 2) fours_tile<2>(w, x, 2 * x_stride, depth, to, more);
    else fours_tile<1>(w, x, 2 * x_stride, depth, to, more);
  }
}

}  // namespace
}  // namespace mm_gigaam

#include "cpu_kernels.inl"

extern const Kernels kNeonBf16;
const Kernels kNeonBf16 = kKernels;

}  // namespace mm_gigaam

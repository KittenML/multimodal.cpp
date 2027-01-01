// The inner loops of matrix products on 64-bit Arm, moved here from models/gigaam_asr for every model that needs them.
// Both multiply rows of x with one panel of 16 outputs:
//   six_rows:       F32 rows with F32 weights [depth][16], by fused multiply-add.
//   multiply_fours: BF16 rows with BF16 weights, by BFMMLA (files compiled for it only): each instruction multiplies two
//                   rows with two outputs over four depths, 16 products, four times what a multiply-add of F32 does.
// Everything is private to the file that includes it: files here are compiled for different instruction sets, and the
// linker must not give one file another's copy of a function.
#pragma once

#include <arm_neon.h>

#include <cstddef>
#include <cstdint>

namespace vc::media::arm {
namespace {

#ifdef __GNUC__
// tile<6, 1> in assembly, for the order of its instructions. A register holds the next four multipliers of a row, and each
// addition names the one it takes, so the vector units do nothing but multiply and add: 95 GFLOP/s on a Neoverse V2 core, of 96
// possible. From intrinsics compilers load every multiplier by itself, some into all lanes of a register, which gives 75.
inline void six_rows(const float* w, const float* x, size_t x_stride, int depth, float* y, size_t y_stride, bool more) {
  const float *x1 = x + x_stride, *x2 = x1 + x_stride, *x3 = x2 + x_stride, *x4 = x3 + x_stride, *x5 = x4 + x_stride;
  long fours = depth / 4, rest = depth % 4;
  float* to = y;
#define MM_LINE(text) text "\n"
#define MM_SIX(a, b, c, d, e, f, from, lane) \
  MM_LINE("fmla v" #a ".4s, " from ".4s, v24.s[" #lane "]") MM_LINE("fmla v" #b ".4s, " from ".4s, v25.s[" #lane "]") \
  MM_LINE("fmla v" #c ".4s, " from ".4s, v26.s[" #lane "]") MM_LINE("fmla v" #d ".4s, " from ".4s, v27.s[" #lane "]") \
  MM_LINE("fmla v" #e ".4s, " from ".4s, v28.s[" #lane "]") MM_LINE("fmla v" #f ".4s, " from ".4s, v29.s[" #lane "]")
#define MM_DEPTH(lane) \
  MM_LINE("ldp q30, q31, [%[w]], #32") MM_SIX(0, 4, 8, 12, 16, 20, "v30", lane) MM_SIX(1, 5, 9, 13, 17, 21, "v31", lane) \
  MM_LINE("ldp q30, q31, [%[w]], #32") MM_SIX(2, 6, 10, 14, 18, 22, "v30", lane) MM_SIX(3, 7, 11, 15, 19, 23, "v31", lane)
#define MM_ROW(op, a, d) MM_LINE(op " {v" #a ".4s-v" #d ".4s}, [%[to]], %[apart]")
#define MM_ALL_ROWS(op) MM_ROW(op, 0, 3) MM_ROW(op, 4, 7) MM_ROW(op, 8, 11) MM_ROW(op, 12, 15) MM_ROW(op, 16, 19) MM_ROW(op, 20, 23)
#define MM_ZERO(a, b, c, d) MM_LINE("movi v" #a ".4s, #0") MM_LINE("movi v" #b ".4s, #0") MM_LINE("movi v" #c ".4s, #0") MM_LINE("movi v" #d ".4s, #0")
  __asm__ volatile(
      MM_LINE("cbz %w[more], 1f") MM_ALL_ROWS("ld1") MM_LINE("b 2f")
      MM_LINE("1:") MM_ZERO(0, 1, 2, 3) MM_ZERO(4, 5, 6, 7) MM_ZERO(8, 9, 10, 11) MM_ZERO(12, 13, 14, 15) MM_ZERO(16, 17, 18, 19) MM_ZERO(20, 21, 22, 23)
      MM_LINE("2: cbz %[fours], 4f")
      MM_LINE("3:") MM_LINE("ldr q24, [%[x0]], #16") MM_LINE("ldr q25, [%[x1]], #16") MM_LINE("ldr q26, [%[x2]], #16")
      MM_LINE("ldr q27, [%[x3]], #16") MM_LINE("ldr q28, [%[x4]], #16") MM_LINE("ldr q29, [%[x5]], #16")
      MM_DEPTH(0) MM_DEPTH(1) MM_DEPTH(2) MM_DEPTH(3)
      MM_LINE("subs %[fours], %[fours], #1") MM_LINE("b.ne 3b")
      MM_LINE("4: cbz %[rest], 6f")
      MM_LINE("5:") MM_LINE("ldr s24, [%[x0]], #4") MM_LINE("ldr s25, [%[x1]], #4") MM_LINE("ldr s26, [%[x2]], #4")
      MM_LINE("ldr s27, [%[x3]], #4") MM_LINE("ldr s28, [%[x4]], #4") MM_LINE("ldr s29, [%[x5]], #4")
      MM_DEPTH(0)
      MM_LINE("subs %[rest], %[rest], #1") MM_LINE("b.ne 5b")
      MM_LINE("6: mov %[to], %[y]") MM_ALL_ROWS("st1")
      : [w] "+&r"(w), [x0] "+&r"(x), [x1] "+&r"(x1), [x2] "+&r"(x2), [x3] "+&r"(x3), [x4] "+&r"(x4), [x5] "+&r"(x5), [fours] "+&r"(fours), [rest] "+&r"(rest),
        [to] "+&r"(to)
      : [y] "r"(y), [apart] "r"(y_stride * sizeof(float)), [more] "r"(static_cast<int>(more))
      : "cc", "memory", "v0", "v1", "v2", "v3", "v4", "v5", "v6", "v7", "v8", "v9", "v10", "v11", "v12", "v13", "v14", "v15", "v16", "v17", "v18",
        "v19", "v20", "v21", "v22", "v23", "v24", "v25", "v26", "v27", "v28", "v29", "v30", "v31");
#undef MM_LINE
#undef MM_SIX
#undef MM_DEPTH
#undef MM_ROW
#undef MM_ALL_ROWS
#undef MM_ZERO
}

#endif

#ifdef __ARM_FEATURE_BF16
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

#endif

}  // namespace
}  // namespace vc::media::arm

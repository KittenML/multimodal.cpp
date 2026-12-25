// 16 lanes in four NEON registers for cpu_kernels.inl. Every 64-bit Arm processor has these instructions.
#include <arm_neon.h>
#include <string.h>

namespace mm_gigaam {
namespace {

struct V {
  float32x4_t a, b, c, d;
};
constexpr int kTileRows = 6, kTilePanels = 1;

template <typename Step>
inline V each(const V& x, const Step& step) { return {step(x.a), step(x.b), step(x.c), step(x.d)}; }
template <typename Step>
inline V each(const V& x, const V& y, const Step& step) { return {step(x.a, y.a), step(x.b, y.b), step(x.c, y.c), step(x.d, y.d)}; }

inline V spread(float x) {
  const float32x4_t v = vdupq_n_f32(x);
  return {v, v, v, v};
}
inline V zero() { return spread(0.f); }
inline V load(const float* x) { return {vld1q_f32(x), vld1q_f32(x + 4), vld1q_f32(x + 8), vld1q_f32(x + 12)}; }
inline void store(float* x, const V& v) {
  vst1q_f32(x, v.a);
  vst1q_f32(x + 4, v.b);
  vst1q_f32(x + 8, v.c);
  vst1q_f32(x + 12, v.d);
}
inline V plus(const V& x, const V& y) { return each(x, y, [](auto a, auto b) { return vaddq_f32(a, b); }); }
inline V minus(const V& x, const V& y) { return each(x, y, [](auto a, auto b) { return vsubq_f32(a, b); }); }
inline V multiply(const V& x, const V& y) { return each(x, y, [](auto a, auto b) { return vmulq_f32(a, b); }); }
inline V divide(const V& x, const V& y) { return each(x, y, [](auto a, auto b) { return vdivq_f32(a, b); }); }
inline V minimum(const V& x, const V& y) { return each(x, y, [](auto a, auto b) { return vminq_f32(a, b); }); }
inline V maximum(const V& x, const V& y) { return each(x, y, [](auto a, auto b) { return vmaxq_f32(a, b); }); }
inline V multiply_add(const V& x, const V& y, const V& z) {
  return {vfmaq_f32(z.a, x.a, y.a), vfmaq_f32(z.b, x.b, y.b), vfmaq_f32(z.c, x.c, y.c), vfmaq_f32(z.d, x.d, y.d)};
}
inline V nearest(const V& x) { return each(x, [](auto a) { return vrndnq_f32(a); }); }
inline V times_two_to(const V& x, const V& n) {
  return each(x, n, [](auto a, auto b) {
    const int32x4_t power = vshlq_n_s32(vaddq_s32(vcvtnq_s32_f32(b), vdupq_n_s32(127)), 23);
    return vmulq_f32(a, vreinterpretq_f32_s32(power));
  });
}
inline float total(const V& x) { return vaddvq_f32(vaddq_f32(vaddq_f32(x.a, x.b), vaddq_f32(x.c, x.d))); }
inline float largest(const V& x) { return vmaxvq_f32(vmaxq_f32(vmaxq_f32(x.a, x.b), vmaxq_f32(x.c, x.d))); }
inline float square_root(float x) { return vget_lane_f32(vsqrt_f32(vdup_n_f32(x)), 0); }
inline float32x4_t half(const uint8_t* x) { return vcvt_f32_f16(vreinterpret_f16_u8(vld1_u8(x))); }
inline V load_f16(const uint8_t* x) { return {half(x), half(x + 8), half(x + 16), half(x + 24)}; }
inline V load_i8(const uint8_t* x) {
  const int8x16_t bytes = vreinterpretq_s8_u8(vld1q_u8(x));
  const int16x8_t low = vmovl_s8(vget_low_s8(bytes)), high = vmovl_s8(vget_high_s8(bytes));
  return {vcvtq_f32_s32(vmovl_s16(vget_low_s16(low))), vcvtq_f32_s32(vmovl_s16(vget_high_s16(low))),
          vcvtq_f32_s32(vmovl_s16(vget_low_s16(high))), vcvtq_f32_s32(vmovl_s16(vget_high_s16(high)))};
}
inline void load_bf16_pairs(const uint8_t* x, float* even, float* odd) {
  for (int i = 0; i < 4; ++i) {
    const uint32x4_t pairs = vreinterpretq_u32_u8(vld1q_u8(x + i * 16));
    vst1q_f32(even + i * 4, vreinterpretq_f32_u32(vshlq_n_u32(pairs, 16)));
    vst1q_f32(odd + i * 4, vreinterpretq_f32_u32(vandq_u32(pairs, vdupq_n_u32(0xffff0000u))));
  }
}

#ifdef __GNUC__
#define MM_SIX_ROWS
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

}  // namespace
}  // namespace mm_gigaam

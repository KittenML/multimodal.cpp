// Per-core arithmetic peak on aarch64 (register-only loops, 24 independent accumulators): FP32 FMLA, FP16 FMLA,
// BF16 BFMMLA, INT8 SDOT / SMMLA, FP16->FP32 FMLAL. Prints G(FL)OP/s for one thread; run it under taskset.
//   ./isa_peak [seconds-per-test]
#include <arm_neon.h>
#include <chrono>
#include <cstdio>
#include <cstdlib>

using clk = std::chrono::steady_clock;
template <class F> static double rate(const char* name, double ops_per_iter, F&& f) {
  f(1000);
  long n = 2000;
  for (;;) {
    const auto t0 = clk::now(); f(n); const double s = std::chrono::duration<double>(clk::now() - t0).count();
    if (s > 0.2) { std::printf("%-26s %8.1f G/s\n", name, ops_per_iter * n / s / 1e9); return s; }
    n *= 4;
  }
}
#define R24(X) X(0) X(1) X(2) X(3) X(4) X(5) X(6) X(7) X(8) X(9) X(10) X(11) X(12) X(13) X(14) X(15) X(16) X(17) X(18) X(19) X(20) X(21) X(22) X(23)
volatile float sink;
int main() {
  rate("fp32 fmla (FLOP)", 24 * 8, [](long n) {
    float32x4_t a = vdupq_n_f32(1.0001f), b = vdupq_n_f32(0.9999f);
#define D(i) float32x4_t c##i = vdupq_n_f32(i);
    R24(D)
#undef D
    for (long k = 0; k < n; ++k) {
#define F(i) c##i = vfmaq_f32(c##i, a, b); asm volatile("" : "+w"(c##i));
      R24(F)
#undef F
    }
    float s = 0;
#define S(i) s += vgetq_lane_f32(c##i, 0);
    R24(S)
#undef S
    sink = s;
  });
  rate("fp16 fmla (FLOP)", 24 * 16, [](long n) {
    float16x8_t a = vdupq_n_f16(1.0f), b = vdupq_n_f16(0.5f);
#define D(i) float16x8_t c##i = vdupq_n_f16(0);
    R24(D)
#undef D
    for (long k = 0; k < n; ++k) {
#define F(i) c##i = vfmaq_f16(c##i, a, b); asm volatile("" : "+w"(c##i));
      R24(F)
#undef F
    }
    float s = 0;
#define S(i) s += (float)vgetq_lane_f16(c##i, 0);
    R24(S)
#undef S
    sink = s;
  });
  rate("fp16->fp32 fmlal (FLOP)", 24 * 8, [](long n) {
    float16x8_t a = vdupq_n_f16(1.0f), b = vdupq_n_f16(0.5f);
#define D(i) float32x4_t c##i = vdupq_n_f32(0);
    R24(D)
#undef D
    for (long k = 0; k < n; ++k) {
#define F(i) c##i = vfmlalq_low_f16(c##i, a, b); asm volatile("" : "+w"(c##i));
      R24(F)
#undef F
    }
    float s = 0;
#define S(i) s += vgetq_lane_f32(c##i, 0);
    R24(S)
#undef S
    sink = s;
  });
  rate("bf16 bfmmla (FLOP)", 24 * 32, [](long n) {
    bfloat16x8_t a = vreinterpretq_bf16_u16(vdupq_n_u16(0x3f80)), b = a;
#define D(i) float32x4_t c##i = vdupq_n_f32(0);
    R24(D)
#undef D
    for (long k = 0; k < n; ++k) {
#define F(i) c##i = vbfmmlaq_f32(c##i, a, b); asm volatile("" : "+w"(c##i));
      R24(F)
#undef F
    }
    float s = 0;
#define S(i) s += vgetq_lane_f32(c##i, 0);
    R24(S)
#undef S
    sink = s;
  });
  rate("int8 sdot (OP)", 24 * 32, [](long n) {
    int8x16_t a = vdupq_n_s8(1), b = vdupq_n_s8(2);
#define D(i) int32x4_t c##i = vdupq_n_s32(0);
    R24(D)
#undef D
    for (long k = 0; k < n; ++k) {
#define F(i) c##i = vdotq_s32(c##i, a, b); asm volatile("" : "+w"(c##i));
      R24(F)
#undef F
    }
    int s = 0;
#define S(i) s += vgetq_lane_s32(c##i, 0);
    R24(S)
#undef S
    sink = s;
  });
  rate("int8 smmla (OP)", 24 * 64, [](long n) {
    int8x16_t a = vdupq_n_s8(1), b = vdupq_n_s8(2);
#define D(i) int32x4_t c##i = vdupq_n_s32(0);
    R24(D)
#undef D
    for (long k = 0; k < n; ++k) {
#define F(i) c##i = vmmlaq_s32(c##i, a, b); asm volatile("" : "+w"(c##i));
      R24(F)
#undef F
    }
    int s = 0;
#define S(i) s += vgetq_lane_s32(c##i, 0);
    R24(S)
#undef S
    sink = s;
  });
  return 0;
}

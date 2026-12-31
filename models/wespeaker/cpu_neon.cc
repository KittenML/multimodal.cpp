// The AArch64 NEON form of the CPU kernels: 16 channels are four 128-bit registers, and six positions per tile keep
// 24 accumulators beside 4 weight and 1 input register, of 32. NEON is part of the AArch64 baseline, so no check of
// the CPU is needed. F32 arithmetic for every pack type, as on x86-64 without AVX-512 BF16.
#include "cpu.h"

#include <arm_neon.h>

#include <algorithm>
#include <type_traits>
#include <utility>

namespace mm_wespeaker {
namespace {

struct V {
  float32x4_t a, b, c, d;
};
constexpr int kTile = 6;  // 24 accumulator registers of the 32

inline V set(float x) {
  const float32x4_t v = vdupq_n_f32(x);
  return {v, v, v, v};
}
inline V zero() { return set(0.f); }
inline V load(const float* p) { return {vld1q_f32(p), vld1q_f32(p + 4), vld1q_f32(p + 8), vld1q_f32(p + 12)}; }
inline V broadcast(const float* p) {
  const float32x4_t x = vld1q_dup_f32(p);
  return {x, x, x, x};
}
inline void store(float* p, V v) {
  vst1q_f32(p, v.a);
  vst1q_f32(p + 4, v.b);
  vst1q_f32(p + 8, v.c);
  vst1q_f32(p + 12, v.d);
}
inline V add(V x, V y) {
  return {vaddq_f32(x.a, y.a), vaddq_f32(x.b, y.b), vaddq_f32(x.c, y.c), vaddq_f32(x.d, y.d)};
}
inline V sub(V x, V y) {
  return {vsubq_f32(x.a, y.a), vsubq_f32(x.b, y.b), vsubq_f32(x.c, y.c), vsubq_f32(x.d, y.d)};
}
inline V mul(V x, V y) {
  return {vmulq_f32(x.a, y.a), vmulq_f32(x.b, y.b), vmulq_f32(x.c, y.c), vmulq_f32(x.d, y.d)};
}
// x * y + z, rounded once.
inline V fma(V x, V y, V z) {
  return {vfmaq_f32(z.a, x.a, y.a), vfmaq_f32(z.b, x.b, y.b), vfmaq_f32(z.c, x.c, y.c), vfmaq_f32(z.d, x.d, y.d)};
}
// max(x, 0), with 0 for a NaN as the x86 form gives.
inline V positive(V x) {
  const float32x4_t z = vdupq_n_f32(0.f);
  return {vmaxnmq_f32(x.a, z), vmaxnmq_f32(x.b, z), vmaxnmq_f32(x.c, z), vmaxnmq_f32(x.d, z)};
}
inline V root(V x) { return {vsqrtq_f32(x.a), vsqrtq_f32(x.b), vsqrtq_f32(x.c), vsqrtq_f32(x.d)}; }

#include "cpu_kernels.inl"

}  // namespace

const Kernels& neon_kernels() {
  static const Kernels kernels{conv, winograd, kTile, statistics, kStep};
  return kernels;
}

}  // namespace mm_wespeaker

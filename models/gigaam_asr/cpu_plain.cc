// 16 lanes as an array for cpu_kernels.inl: for processors that none of its other builds runs on.
#include "cpu_kernels.h"

#include <math.h>
#include <string.h>

namespace mm_gigaam {
namespace {

struct V {
  float v[16];
};
constexpr int kTileRows = 2, kTilePanels = 1;

template <typename Step>
inline V each(const Step& step) {
  V to;
  for (int i = 0; i < 16; ++i) to.v[i] = step(i);
  return to;
}
inline V spread(float x) { return each([&](int) { return x; }); }
inline V zero() { return spread(0.f); }
inline V load(const float* x) { return each([&](int i) { return x[i]; }); }
inline void store(float* x, const V& v) { memcpy(x, v.v, sizeof(v)); }
inline V plus(const V& a, const V& b) { return each([&](int i) { return a.v[i] + b.v[i]; }); }
inline V minus(const V& a, const V& b) { return each([&](int i) { return a.v[i] - b.v[i]; }); }
inline V multiply(const V& a, const V& b) { return each([&](int i) { return a.v[i] * b.v[i]; }); }
inline V divide(const V& a, const V& b) { return each([&](int i) { return a.v[i] / b.v[i]; }); }
inline V multiply_add(const V& a, const V& b, const V& c) { return each([&](int i) { return a.v[i] * b.v[i] + c.v[i]; }); }
inline V minimum(const V& a, const V& b) { return each([&](int i) { return a.v[i] < b.v[i] ? a.v[i] : b.v[i]; }); }
inline V maximum(const V& a, const V& b) { return each([&](int i) { return a.v[i] > b.v[i] ? a.v[i] : b.v[i]; }); }
inline V nearest(const V& a) { return each([&](int i) { return static_cast<float>(static_cast<int>(a.v[i] + (a.v[i] < 0 ? -0.5f : 0.5f))); }); }
inline V times_two_to(const V& a, const V& n) {
  return each([&](int i) {
    const uint32_t bits = static_cast<uint32_t>(static_cast<int>(n.v[i]) + 127) << 23;
    float power;
    memcpy(&power, &bits, 4);
    return a.v[i] * power;
  });
}
inline float total(const V& a) {
  float sum = 0;
  for (float x : a.v) sum += x;
  return sum;
}
inline float largest(const V& a) {
  float top = a.v[0];
  for (float x : a.v) top = x > top ? x : top;
  return top;
}
inline float square_root(float x) { return sqrtf(x); }
inline float from_bits(uint32_t bits) {
  float x;
  memcpy(&x, &bits, 4);
  return x;
}
inline uint32_t two_bytes(const uint8_t* x) { return x[0] | static_cast<uint32_t>(x[1]) << 8; }
inline V load_f16(const uint8_t* x) {
  return each([&](int i) {
    const uint32_t bits = two_bytes(x + 2 * i), sign = (bits & 0x8000) << 16, size = bits & 0x7fff;
    // The exponent moves from its place in 16 bits to that in 32 by a product, which also covers the smallest numbers.
    return from_bits(sign | size << 13) * from_bits(0x77800000u);
  });
}
inline V load_i8(const uint8_t* x) { return each([&](int i) { return static_cast<float>(static_cast<int8_t>(x[i])); }); }
inline void load_bf16_pairs(const uint8_t* x, float* even, float* odd) {
  for (int i = 0; i < 16; ++i) {
    even[i] = from_bits(two_bytes(x + 4 * i) << 16);
    odd[i] = from_bits(two_bytes(x + 4 * i + 2) << 16);
  }
}

}  // namespace
}  // namespace mm_gigaam

#include "cpu_kernels.inl"

extern const Kernels kPlain;
const Kernels kPlain = kKernels;

}  // namespace mm_gigaam

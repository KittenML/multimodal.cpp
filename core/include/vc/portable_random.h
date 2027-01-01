// Seeded noise for models that use the project's host floating-point settings.
//
// The C++ standard fixes the words of std::mt19937 but not what its distributions make of them: libc++ (macOS, iOS,
// Android) and MSVC (Windows) do not give what libstdc++ (Linux) gives, and logf differs between C libraries, so one
// seed gave another picture. The normal draws target the legacy Linux GCC 13/libstdc++ float stream with separate
// multiply and add operations and IEEE round-to-nearest. The canonical word conversion also serves OmniVoice, which
// keeps its SDK build's arithmetic for range scaling. The header uses C++17 so patched engines can include it.
//
// log_unit adapts Arm Optimized Routines math/scalar/ha/{logf.c,logf_data.c}, revision
// 38b7e2becbc24c8818186f66497bbe3578e8162c, to normal inputs in [2^-126, 1].
// Copyright (c) 2017-2026 Arm Limited. MIT license, see packaging/licenses/arm-optimized-routines.txt.
#pragma once

#include <cmath>
#include <cstdint>
#include <cstring>

// A fused multiply-add rounds once where two operations round twice. Keep two, also in a build that fuses by default.
// MSVC does not fuse under /fp:precise; clang's -ffp-contract=fast ignores the pragma below.
#if defined(__GNUC__) && !defined(__clang__)
#define MM_NO_FP_CONTRACT __attribute__((optimize("fp-contract=off")))
#else
#define MM_NO_FP_CONTRACT
#endif

namespace vc {

namespace random_detail {

template <class To, class From>
inline To bit_copy(From from) {
  static_assert(sizeof(To) == sizeof(From));
  To to;
  std::memcpy(&to, &from, sizeof to);
  return to;
}

}  // namespace random_detail

// The natural logarithm of x in [2^-126, 1].
MM_NO_FP_CONTRACT inline float log_unit(float x) {
#ifdef __clang__
#pragma clang fp contract(off)
#endif
  struct Entry {
    double inverse, log;
  };
  static constexpr Entry table[16] = {
      {0x1.661ec79f8f3bep+0, -0x1.57bf7808caadep-2}, {0x1.571ed4aaf883dp+0, -0x1.2bef0a7c06ddbp-2},
      {0x1.49539f0f010bp+0, -0x1.01eae7f513a67p-2},  {0x1.3c995b0b80385p+0, -0x1.b31d8a68224e9p-3},
      {0x1.30d190c8864a5p+0, -0x1.6574f0ac07758p-3}, {0x1.25e227b0b8eap+0, -0x1.1aa2bc79c81p-3},
      {0x1.1bb4a4a1a343fp+0, -0x1.a4e76ce8c0e5ep-4}, {0x1.12358f08ae5bap+0, -0x1.1973c5a611cccp-4},
      {0x1.0953f419900a7p+0, -0x1.252f438e10c1ep-5}, {0x1p+0, 0x0p+0},
      {0x1.e608cfd9a47acp-1, 0x1.aa5aa5df25984p-5},  {0x1.ca4b31f026aap-1, 0x1.c5e53aa362eb4p-4},
      {0x1.b2036576afce6p-1, 0x1.526e57720db08p-3},  {0x1.9c2d163a1aa2dp-1, 0x1.bc2860d22477p-3},
      {0x1.886e6037841edp-1, 0x1.1058bc8a07ee1p-2},  {0x1.767dcf5534862p-1, 0x1.4043057b6ee09p-2},
  };
  const uint32_t bits = random_detail::bit_copy<uint32_t>(x);
  if (bits == 0x3f800000u) return 0.0f;
  // x = 2^k z, and c near z comes from the table: log(x) = log1p(z / c - 1) + log(c) + k ln2.
  const uint32_t shifted = bits - 0x3f330000u;
  const Entry& c = table[(shifted >> 19) % 16];
  const int k = static_cast<int32_t>(shifted) >> 23;
  const double z = random_detail::bit_copy<float>(bits - (shifted & 0xff800000u));
  const double r = z * c.inverse - 1;
  const double y0 = c.log + static_cast<double>(k) * 0x1.62e42fefa39efp-1;
  const double r2 = r * r;
  double y = 0x1.5575b0be00b6ap-2 * r + -0x1.ffffef20a4123p-2;
  y = -0x1.00ea348b88334p-2 * r2 + y;
  y = y * r2 + (y0 + r);
  return static_cast<float>(y);
}

// std::generate_canonical<float, 24> of libstdc++ with std::mt19937 or std::mt19937_64: one word of the engine, rounded
// to the nearest float, below 1. MSVC rounds down.
template <class Engine>
inline float canonical_float(Engine& engine) {
  static_assert((Engine::min)() == 0 && ((Engine::max)() == UINT32_MAX || (Engine::max)() == UINT64_MAX));
  constexpr float step = (Engine::max)() == UINT32_MAX ? 0x1p-32f : 0x1p-64f;
  uint64_t word = engine();
  float scale = step;
  // A word too long for a double goes in as its upper 53 bits, the lower 11 in the last bit, and rounds the same way.
  // Without that, Clang turns a pair of these conversions into 64-bit Arm vector code that rounds twice, by way of double.
  if (word >> 53) {
    word = (word >> 11) | static_cast<uint64_t>((word & 0x7ff) != 0);
    scale *= 0x1p11f;
  }
  const float value = static_cast<float>(static_cast<int64_t>(word)) * scale;
  return value < 1.0f ? value : 0x1.fffffep-1f;
}

// Range scaling follows libstdc++ and keeps the compiler's contraction behavior. The fused expression can yield
// different values from separate multiplication and addition.
template <class Engine>
inline float uniform_float(Engine& engine, float low, float high) {
  return canonical_float(engine) * (high - low) + low;
}

// std::normal_distribution<float> of libstdc++, mean 0 and deviation 1: one object per stream, since every second value
// is kept from the pair before.
class NormalDistribution {
 public:
  template <class Engine>
  MM_NO_FP_CONTRACT float operator()(Engine& engine) {
#ifdef __clang__
#pragma clang fp contract(off)
#endif
    if (has_saved_) {
      has_saved_ = false;
      return saved_ + 0.0f;  // the mean, as libstdc++ adds it: -0 becomes +0
    }
    float x, y, r2;
    do {  // Marsaglia's polar method: a point in the unit circle
      x = static_cast<float>(static_cast<double>(2.0f * canonical_float(engine)) - 1.0);
      y = static_cast<float>(static_cast<double>(2.0f * canonical_float(engine)) - 1.0);
      r2 = x * x + y * y;
    } while (r2 > 1.0f || r2 == 0.0f);
    const float scale = std::sqrt(-2.0f * log_unit(r2) / r2);
    saved_ = x * scale;
    has_saved_ = true;
    return y * scale + 0.0f;
  }

 private:
  float saved_ = 0.0f;
  bool has_saved_ = false;
};

}  // namespace vc

#undef MM_NO_FP_CONTRACT

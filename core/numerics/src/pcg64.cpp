// numpy-exact PCG64 + SeedSequence + float32 ziggurat. Lifted from kt2n src/render/rng.cc @ 9624ffa.
// Arithmetic notes (must match numpy's C build, x86-64 SSE, no FMA; this TU uses -ffp-contract=off):
//   * the wedge test compares a float expression against the DOUBLE exp(-0.5 * x * x);
//   * the tail uses log1pf on floats (fdlibm port on Windows, where the CRT differs from glibc).
#include "vc/numerics/pcg64.h"

#include <cmath>

#if defined(_MSC_VER)
#include <intrin.h>
#endif
#if defined(_WIN32)
#include "log1pf_fdlibm.h"
#endif

namespace vc::numerics {
namespace {

#include "ziggurat_f32.inc"

constexpr uint32_t kInitA = 0x43b0d7e5u, kMultA = 0x931e8875u, kInitB = 0x8b51f9ddu, kMultB = 0x58f38dedu;
constexpr uint32_t kMixMultL = 0xca01f9ddu, kMixMultR = 0x4973f715u, kXShift = 16;
constexpr int kPoolSize = 4;

inline uint32_t hashmix(uint32_t value, uint32_t& hash_const) {
  value ^= hash_const;
  hash_const *= kMultA;
  value *= hash_const;
  value ^= value >> kXShift;
  return value;
}
inline uint32_t mix(uint32_t x, uint32_t y) {
  uint32_t result = kMixMultL * x - kMixMultR * y;
  result ^= result >> kXShift;
  return result;
}
constexpr uint64_t kPcgMultHi = 2549297995355413924ULL, kPcgMultLo = 4865540595714422341ULL;
#if !defined(_MSC_VER)
constexpr u128 kPcgMult = (static_cast<u128>(kPcgMultHi) << 64) | kPcgMultLo;
#endif
inline uint64_t rotr64(uint64_t value, unsigned rot) { return (value >> rot) | (value << ((64u - rot) & 63u)); }

}  // namespace

void seed_sequence_generate_state(uint64_t entropy, uint32_t* out, int32_t n_words) {
  uint32_t ent[2];
  int n_ent = 0;
  if (entropy == 0) {
    ent[n_ent++] = 0;
  } else {
    for (uint64_t n = entropy; n > 0; n >>= 32) ent[n_ent++] = static_cast<uint32_t>(n & 0xffffffffu);
  }
  uint32_t pool[kPoolSize];
  uint32_t hash_const = kInitA;
  for (int i = 0; i < kPoolSize; ++i) pool[i] = hashmix(i < n_ent ? ent[i] : 0u, hash_const);
  for (int i_src = 0; i_src < kPoolSize; ++i_src)
    for (int i_dst = 0; i_dst < kPoolSize; ++i_dst)
      if (i_src != i_dst) pool[i_dst] = mix(pool[i_dst], hashmix(pool[i_src], hash_const));
  for (int i_src = kPoolSize; i_src < n_ent; ++i_src)
    for (int i_dst = 0; i_dst < kPoolSize; ++i_dst) pool[i_dst] = mix(pool[i_dst], hashmix(ent[i_src], hash_const));
  uint32_t hb = kInitB;
  for (int32_t i = 0; i < n_words; ++i) {
    uint32_t v = pool[i % kPoolSize];
    v ^= hb;
    hb *= kMultB;
    v *= hb;
    v ^= v >> kXShift;
    out[i] = v;
  }
}

Pcg64::Pcg64(uint64_t seed) {
  uint32_t w[8];
  seed_sequence_generate_state(seed, w, 8);
  uint64_t v[4];
  for (int i = 0; i < 4; ++i) v[i] = uint64_t(w[2 * i]) | (uint64_t(w[2 * i + 1]) << 32);
#if defined(_MSC_VER)
  inc_hi_ = (v[2] << 1) | (v[3] >> 63);
  inc_lo_ = (v[3] << 1) | 1;
  advance();
  state_lo_ += v[1];
  state_hi_ += v[0] + (state_lo_ < v[1]);
  advance();
#else
  const u128 initstate = (static_cast<u128>(v[0]) << 64) | v[1];
  const u128 initseq = (static_cast<u128>(v[2]) << 64) | v[3];
  state_ = 0;
  inc_ = (initseq << 1u) | 1u;
  state_ = state_ * kPcgMult + inc_;
  state_ += initstate;
  state_ = state_ * kPcgMult + inc_;
#endif
}

#if defined(_MSC_VER)
void Pcg64::advance() {
  uint64_t hi;
  const uint64_t lo = _umul128(state_lo_, kPcgMultLo, &hi);
  hi += state_lo_ * kPcgMultHi + state_hi_ * kPcgMultLo;
  state_lo_ = lo + inc_lo_;
  state_hi_ = hi + inc_hi_ + (state_lo_ < lo);
}
#endif

uint64_t Pcg64::next64() {
#if defined(_MSC_VER)
  advance();
  return rotr64(state_hi_ ^ state_lo_, static_cast<unsigned>(state_hi_ >> 58));
#else
  state_ = state_ * kPcgMult + inc_;
  return rotr64(static_cast<uint64_t>(state_ >> 64) ^ static_cast<uint64_t>(state_), static_cast<unsigned>(state_ >> 122u));
#endif
}

uint32_t Pcg64::next32() {
  if (has_uint32_) {
    has_uint32_ = 0;
    return uinteger_;
  }
  const uint64_t next = next64();
  has_uint32_ = 1;
  uinteger_ = static_cast<uint32_t>(next >> 32);
  return static_cast<uint32_t>(next & 0xffffffffu);
}

double Pcg64::next_double() { return static_cast<double>(next64() >> 11) * (1.0 / 9007199254740992.0); }
float Pcg64::next_float() { return static_cast<float>(next32() >> 8) * (1.0f / 16777216.0f); }

float Pcg64::standard_normal_f() {
  for (;;) {
    const uint32_t r = next32();
    const int idx = static_cast<int>(r & 0xffu);
    const uint32_t sign = (r >> 8) & 0x1u;
    const uint32_t rabs = (r >> 9) & 0x0007fffffu;
    float x = static_cast<float>(rabs) * wi_float[idx];
    if (sign & 0x1u) x = -x;
    if (rabs < ki_float[idx]) return x;
    if (idx == 0) {
      for (;;) {
#if defined(_WIN32)
        const float xx = -ziggurat_nor_inv_r_f * log1pf_fdlibm(-next_float());
        const float yy = -log1pf_fdlibm(-next_float());
#else
        const float xx = -ziggurat_nor_inv_r_f * std::log1p(-next_float());
        const float yy = -std::log1p(-next_float());
#endif
        if (yy + yy > xx * xx) return ((rabs >> 8) & 0x1u) ? -(ziggurat_nor_r_f + xx) : ziggurat_nor_r_f + xx;
      }
    } else {
      const float lhs = (fi_float[idx - 1] - fi_float[idx]) * next_float() + fi_float[idx];
      if (static_cast<double>(lhs) < std::exp(-0.5 * static_cast<double>(x) * static_cast<double>(x))) return x;
    }
  }
}

void Pcg64::fill_standard_normal_f(float* out, size_t n) {
  for (size_t i = 0; i < n; ++i) out[i] = standard_normal_f();
}

}  // namespace vc::numerics

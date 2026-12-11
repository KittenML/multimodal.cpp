// Multimodal.cpp numerics kit: numpy-exact PCG64 + SeedSequence + float32 ziggurat normal.
// Lifted from kt2n include/kt2n/render/rng.h + src/render/rng.cc @ 9624ffa (KittenML code), with
// the kitten2-specific noise helpers left in kt2n. np.random.default_rng(seed) for an integer seed.
#pragma once

#include <cstddef>
#include <cstdint>

namespace vc::numerics {

#if !defined(_MSC_VER)
__extension__ typedef unsigned __int128 u128;
#endif

// numpy SeedSequence(entropy).generate_state(n_words, np.uint32), no spawn key, pool size 4.
void seed_sequence_generate_state(uint64_t entropy, uint32_t* out, int32_t n_words);

class Pcg64 {
 public:
  explicit Pcg64(uint64_t seed);
  uint64_t next64();          // rng.bit_generator.random_raw()
  uint32_t next32();          // numpy pcg64_next32: low half first, high half buffered
  double next_double();       // rng.random(): (next64 >> 11) * 2^-53
  float next_float();         // rng.random(dtype=np.float32): (next32 >> 8) * 2^-24
  float standard_normal_f();  // rng.standard_normal(dtype=np.float32), float ziggurat
  void fill_standard_normal_f(float* out, size_t n);

 private:
#if defined(_MSC_VER)
  void advance();
  uint64_t state_lo_ = 0, state_hi_ = 0, inc_lo_ = 0, inc_hi_ = 0;
#else
  u128 state_ = 0, inc_ = 0;
#endif
  uint32_t has_uint32_ = 0, uinteger_ = 0;
};

}  // namespace vc::numerics

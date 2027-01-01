// Reference draws come from the Linux x86-64 standard library with GCC 13 and contraction disabled. Normal draws
// must match under the project's host floating-point settings. The GCC contraction-enabled build checks normals only,
// since the uniform range calculation follows the build's contraction setting.
#undef NDEBUG
#include <bit>
#include <cassert>
#include <cstdint>
#include <cstdio>
#include <iterator>
#include <random>

#include "vc/portable_random.h"

namespace {

constexpr int kValues = 1 << 20;

// The first four values and a hash (FNV-1a over the bytes) of the first 2^20.
template <class Engine>
void check(const char* name, Engine engine, const uint32_t (&first)[4], uint64_t expected) {
  vc::NormalDistribution normal;
  uint64_t hash = 14695981039346656037ull;
  for (int i = 0; i < kValues; ++i) {
    const uint32_t bits = std::bit_cast<uint32_t>(normal(engine));
    if (i < 4 && bits != first[i]) std::printf("%s: value %d is %08x, not %08x\n", name, i, bits, first[i]);
    assert(i >= 4 || bits == first[i]);
    for (int byte = 0; byte < 4; ++byte) hash = (hash ^ (bits >> 8 * byte & 0xff)) * 1099511628211ull;
  }
  if (hash != expected) std::printf("%s: hash %016llx\n", name, static_cast<unsigned long long>(hash));
  assert(hash == expected);
}

// Words that reach the corners: a word that rounds up to 1, one that must round once from 64 bits, and the middle of
// the range, where a point lies on the circle or at its centre.
struct Corners {
  using result_type = uint64_t;
  static constexpr result_type min() { return 0; }
  static constexpr result_type max() { return UINT64_MAX; }
  size_t next = 0;
  result_type operator()() {
    static constexpr uint64_t words[] = {
        0x8000000000000000ull, 0x8000000000000000ull,  // the centre: drawn again
        0,                     0x8000000000000000ull,  // on the circle: -1, 0
        UINT64_MAX,            0x8000000000000000ull,  // below 1, not 1
        0x8000008000000001ull, 0x3000000000000000ull,
    };
    return words[next++ % std::size(words)];
  }
};

}  // namespace

int main() {
  check("mt19937_64(42)", std::mt19937_64(42), {0x3f347a20, 0x3fa59be9, 0xbf12f7e1, 0x3ecbc3b0}, 0xe3cc01351937e571ull);
  std::seed_seq sequence{uint32_t(42), uint32_t(0)};
  check("mt19937(seed_seq{42, 0})", std::mt19937(sequence), {0xbe07fd9b, 0x3fa560a7, 0x3fa603ae, 0xbf3423c5},
        0xb6014973ae2a809bull);
  check("mt19937(48000)", std::mt19937(48000), {0xbfbdb172, 0x3f7d2ded, 0x3f14f8f3, 0x3dbcc961}, 0x8159a1eaf656f45eull);

  const uint32_t corners[] = {0, 0, 0, 0x3a3504f4, 0xbfaf8164, 0x348c6783};
  Corners words;
  vc::NormalDistribution normal;
  for (const uint32_t expected : corners) {
    const uint32_t bits = std::bit_cast<uint32_t>(normal(words));
    if (bits != expected) std::printf("corner: %08x, not %08x\n", bits, expected);
    assert(bits == expected);
  }
#ifndef MM_TEST_FUSED  // The uniform golden uses separate multiply and add operations.
  std::mt19937 random(42);
  uint64_t hash = 14695981039346656037ull;
  for (int i = 0; i < kValues; ++i) {
    const uint32_t bits = std::bit_cast<uint32_t>(vc::uniform_float(random, 1.0e-6F, 1.0F - 1.0e-6F));
    for (int byte = 0; byte < 4; ++byte) hash = (hash ^ (bits >> 8 * byte & 0xff)) * 1099511628211ull;
  }
  if (hash != 0x99fee947316f8c7full) std::printf("uniform: hash %016llx\n", static_cast<unsigned long long>(hash));
  assert(hash == 0x99fee947316f8c7full);
#endif
  std::printf("portable_random: ok\n");
}

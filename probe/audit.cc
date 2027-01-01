#include <bit>
#include <cstdint>
#include <cstdio>
#include <random>

#include "vc/portable_random.h"

constexpr int kDraws = 1 << 20;
using Bits = uint32_t;

static void count(const char* name, auto expected, auto observed, uint64_t seed) {
  int mismatches = 0;
  for (int i = 0; i < kDraws; ++i) {
    mismatches += std::bit_cast<Bits>(expected()) != std::bit_cast<Bits>(observed());
  }
  std::printf("audit %s seed=%llu mismatches=%d/%d\n", name, static_cast<unsigned long long>(seed), mismatches, kDraws);
}

int main() {
  for (const uint64_t seed : {0ull, 42ull, 48000ull, 0x123456789abcdef0ull}) {
    std::mt19937_64 n64_reference(seed), n64_candidate(seed);
    std::mt19937 n32_reference(seed), n32_candidate(seed), uniform_reference(seed), uniform_candidate(seed), uniform_split(seed);
    std::normal_distribution<float> normal64_ref, normal32_ref;
    vc::NormalDistribution normal64_new, normal32_new;
    constexpr float low = 1.0e-6f, high = 1.0f - 1.0e-6f;
    std::uniform_real_distribution<float> uniform_ref(low, high);
    count("normal64-std-v-portable", [&]{ return normal64_ref(n64_reference); }, [&]{ return normal64_new(n64_candidate); }, seed);
    count("normal32-std-v-portable", [&]{ return normal32_ref(n32_reference); }, [&]{ return normal32_new(n32_candidate); }, seed);
    count("uniform-std-v-portable", [&]{ return uniform_ref(uniform_reference); }, [&]{ return vc::uniform_float(uniform_candidate, low, high); }, seed);
    uniform_candidate.seed(seed);
    count("uniform-split-v-portable", [&]{ volatile float product = vc::canonical_float(uniform_split) * (high - low); return product + low; },
          [&]{ return vc::uniform_float(uniform_candidate, low, high); }, seed);
  }
}

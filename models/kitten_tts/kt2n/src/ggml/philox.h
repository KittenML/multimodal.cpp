// Philox4x32-10, the counter-based generator behind PyTorch's CUDA draws.
#pragma once

#include <array>
#include <cstdint>

namespace kt2n::gg {

inline std::array<uint32_t, 4> philox(uint64_t seed, uint64_t draw, uint64_t element) {
  uint32_t c0 = uint32_t(draw), c1 = uint32_t(draw >> 32), c2 = uint32_t(element), c3 = uint32_t(element >> 32);
  uint32_t k0 = uint32_t(seed), k1 = uint32_t(seed >> 32);
  for (int round = 0; round < 10; ++round) {
    const uint64_t a = uint64_t{0xD2511F53u} * c0, b = uint64_t{0xCD9E8D57u} * c2;
    const uint32_t n0 = uint32_t(b >> 32) ^ c1 ^ k0, n2 = uint32_t(a >> 32) ^ c3 ^ k1;
    c0 = n0, c1 = uint32_t(b), c2 = n2, c3 = uint32_t(a);
    k0 += 0x9E3779B9u, k1 += 0xBB67AE85u;
  }
  return {c0, c1, c2, c3};
}

}  // namespace kt2n::gg

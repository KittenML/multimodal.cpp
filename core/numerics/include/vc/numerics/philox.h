// Multimodal.cpp numerics kit: Philox4x32-10 counter-based RNG, CPU twin of curand/torch.
//
// Bit-exact parts (checked against the Random123 known-answer vectors in tests):
//   * philox4x32_10(counter, key): curand_Philox4x32_10 / Random123 philox4x32 with 10 rounds.
//   * torch_cuda_uniform_bits(seed, offset, element): the x lane torch's CUDA generator gives
//     element `element` of a contiguous fp32 tensor at philox_offset `offset` (offset % 4 == 0):
//     counter = (lo(offset/4), hi(offset/4), lo(element), hi(element)), key = (lo(seed), hi(seed)).
//     (Derivation in kt2n src/cuda/kernels/samp_philox.cuh @ 9624ffa, torch 2.7.1+cu128.)
//   * uniform_from_bits(x) = x * 2^-32 + 2^-33 in fp32 (curand _curand_uniform); exact arithmetic.
// NOT bit-exact on CPU: torch's CUDA exponential_/normal_ call the fast device intrinsics
// __logf / __sincosf, whose exact rounding is not public. exponential_accurate() uses libm logf;
// it equals the device value except where __logf rounds differently (UNPROVEN rate, see RFC).
#pragma once

#include <cmath>
#include <cstdint>

namespace vc::numerics {

struct U32x4 { uint32_t x, y, z, w; };

constexpr U32x4 philox_round(U32x4 c, uint32_t k0, uint32_t k1) {
  const uint64_t p0 = uint64_t(0xD2511F53u) * c.x;
  const uint64_t p1 = uint64_t(0xCD9E8D57u) * c.z;
  return U32x4{uint32_t(p1 >> 32) ^ c.y ^ k0, uint32_t(p1), uint32_t(p0 >> 32) ^ c.w ^ k1, uint32_t(p0)};
}

constexpr U32x4 philox4x32_10(U32x4 c, uint32_t k0, uint32_t k1) {
  for (int round = 0; round < 10; ++round) {
    c = philox_round(c, k0, k1);
    k0 += 0x9E3779B9u;
    k1 += 0xBB67AE85u;
  }
  return c;
}

// torch CUDA generator: bits of curand_uniform4().x for (seed, subsequence = element, offset).
constexpr uint32_t torch_cuda_uniform_bits(uint64_t seed, uint64_t offset, uint64_t element) {
  const uint64_t blocks = offset >> 2;
  return philox4x32_10(U32x4{uint32_t(blocks), uint32_t(blocks >> 32), uint32_t(element), uint32_t(element >> 32)},
                       uint32_t(seed), uint32_t(seed >> 32))
      .x;
}

// curand _curand_uniform: (0, 1], exact in fp32 (power-of-two scale, then one rounding of the add).
inline float uniform_from_bits(uint32_t x) {
  const float two_m32 = 2.3283064365386963e-10f;
  const float two_m33 = 1.1641532182693481e-10f;
  volatile float prod = float(x) * two_m32;  // keep the product rounded on its own (no contraction)
  return prod + two_m33;
}

// at::transformation::exponential(u, lambda = 1) with accurate logf (the device uses __logf).
inline float exponential_accurate(float u) {
  const float half_eps = 5.9604644775390625e-08f;  // 2^-24
  const float lg = (u >= 1.0f - half_eps) ? -half_eps : std::log(u);
  return -1.0f * lg;
}

}  // namespace vc::numerics

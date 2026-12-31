// SHA-256 over whole 64-byte blocks with the CPU's own SHA instructions: x86-64 SHA-NI and Armv8 SHA2. The CPU is
// asked at run time, so a build for a baseline CPU still runs on one without them.
// Sources: the x86 sequence is the one in models/kitten_tts/kt2n/src/core/sha256.cc (this repository, Apache-2.0), laid
// out as in Intel's SHA extensions reference. The Arm sequence is the usual use of the Arm C Language Extensions' four
// SHA-256 intrinsics, as in Jeffrey Walton's public-domain sha256-arm.c (github.com/noloader/SHA-Intrinsics).
#pragma once
#include <cstddef>
#include <cstdint>

#if defined(__x86_64__) || (defined(_M_X64) && !defined(_M_ARM64EC))
#define VC_SHA256_X86 1
#include <immintrin.h>
#ifdef _MSC_VER
#include <intrin.h>  // __cpuid (MSVC and clang-cl)
#else
#include <cpuid.h>
#endif
#if defined(__GNUC__) || defined(__clang__)
#define VC_SHA256_TARGET __attribute__((target("sha,sse4.1")))
#else
#define VC_SHA256_TARGET  // MSVC takes the intrinsics in any function
#endif
#elif defined(__aarch64__) && (defined(__ARM_FEATURE_SHA2) || defined(__ARM_FEATURE_CRYPTO))
#define VC_SHA256_ARM 1  // the whole build already needs the instructions (Apple's arm64 targets do)
#include <arm_neon.h>
#define VC_SHA256_TARGET
#elif defined(__aarch64__) && defined(__linux__) && (!defined(__clang__) || __clang_major__ >= 16)
#define VC_SHA256_ARM 1  // Linux and Android say what the CPU has; older clang has no intrinsics for such a build
#define VC_SHA256_ARM_ASK 1
#include <arm_neon.h>
#include <sys/auxv.h>
#ifdef __clang__
#define VC_SHA256_TARGET __attribute__((target("sha2")))
#elif __GNUC__ >= 13
#define VC_SHA256_TARGET __attribute__((target("+sha2")))
#else
#define VC_SHA256_TARGET __attribute__((target("+crypto")))  // GCC 11 and 12 have these intrinsics only here
#endif
#endif

namespace vcvn::sha256_hw {

inline constexpr uint32_t K[64] = {
    0x428a2f98, 0x71374491, 0xb5c0fbcf, 0xe9b5dba5, 0x3956c25b, 0x59f111f1, 0x923f82a4, 0xab1c5ed5,
    0xd807aa98, 0x12835b01, 0x243185be, 0x550c7dc3, 0x72be5d74, 0x80deb1fe, 0x9bdc06a7, 0xc19bf174,
    0xe49b69c1, 0xefbe4786, 0x0fc19dc6, 0x240ca1cc, 0x2de92c6f, 0x4a7484aa, 0x5cb0a9dc, 0x76f988da,
    0x983e5152, 0xa831c66d, 0xb00327c8, 0xbf597fc7, 0xc6e00bf3, 0xd5a79147, 0x06ca6351, 0x14292967,
    0x27b70a85, 0x2e1b2138, 0x4d2c6dfc, 0x53380d13, 0x650a7354, 0x766a0abb, 0x81c2c92e, 0x92722c85,
    0xa2bfe8a1, 0xa81a664b, 0xc24b8b70, 0xc76c51a3, 0xd192e819, 0xd6990624, 0xf40e3585, 0x106aa070,
    0x19a4c116, 0x1e376c08, 0x2748774c, 0x34b0bcb5, 0x391c0cb3, 0x4ed8aa4a, 0x5b9cca4f, 0x682e6ff3,
    0x748f82ee, 0x78a5636f, 0x84c87814, 0x8cc70208, 0x90befffa, 0xa4506ceb, 0xbef9a3f7, 0xc67178f2};

// Adds `n` 64-byte blocks into the eight state words.
using Blocks = void (*)(uint32_t* state, const uint8_t* data, size_t n);

// Both block functions keep the message schedule in four registers and write four groups of four rounds per turn of
// the loop. With an array indexed by the group instead, clang and GCC -O2 left it in memory and ran 20% slower.
#if VC_SHA256_X86
// Rounds 4g .. 4g+3 with schedule words w0 (g is the group); w0 then becomes the words 16 places on.
#define VC_SHA256_ROUNDS(g, w0, w1, w2, w3)                                                                        \
  {                                                                                                                \
    const __m128i wk = _mm_add_epi32(w0, _mm_loadu_si128(reinterpret_cast<const __m128i*>(K + 4 * (g))));         \
    cdgh = _mm_sha256rnds2_epu32(cdgh, abef, wk);                                                                  \
    abef = _mm_sha256rnds2_epu32(abef, cdgh, _mm_shuffle_epi32(wk, 0x0E));                                        \
    if ((g) < 12)                                                                                                  \
      w0 = _mm_sha256msg2_epu32(_mm_add_epi32(_mm_sha256msg1_epu32(w0, w1), _mm_alignr_epi8(w3, w2, 4)), w3);      \
  }

VC_SHA256_TARGET inline void blocks_x86(uint32_t* state, const uint8_t* data, size_t n) {
  const __m128i big_endian = _mm_set_epi64x(0x0c0d0e0f08090a0bLL, 0x0405060700010203LL);
  // sha256rnds2 wants the state as the pairs ABEF and CDGH, not ABCD and EFGH.
  __m128i cdab = _mm_shuffle_epi32(_mm_loadu_si128(reinterpret_cast<const __m128i*>(state)), 0xB1);
  __m128i efgh = _mm_shuffle_epi32(_mm_loadu_si128(reinterpret_cast<const __m128i*>(state + 4)), 0x1B);
  __m128i abef = _mm_alignr_epi8(cdab, efgh, 8);
  __m128i cdgh = _mm_blend_epi16(efgh, cdab, 0xF0);
  for (; n; --n, data += 64) {
    const __m128i abef0 = abef, cdgh0 = cdgh;
    const __m128i* in = reinterpret_cast<const __m128i*>(data);
    __m128i w0 = _mm_shuffle_epi8(_mm_loadu_si128(in), big_endian);
    __m128i w1 = _mm_shuffle_epi8(_mm_loadu_si128(in + 1), big_endian);
    __m128i w2 = _mm_shuffle_epi8(_mm_loadu_si128(in + 2), big_endian);
    __m128i w3 = _mm_shuffle_epi8(_mm_loadu_si128(in + 3), big_endian);
    for (int g = 0; g < 16; g += 4) {  // 64 rounds
      VC_SHA256_ROUNDS(g, w0, w1, w2, w3)
      VC_SHA256_ROUNDS(g + 1, w1, w2, w3, w0)
      VC_SHA256_ROUNDS(g + 2, w2, w3, w0, w1)
      VC_SHA256_ROUNDS(g + 3, w3, w0, w1, w2)
    }
    abef = _mm_add_epi32(abef, abef0);
    cdgh = _mm_add_epi32(cdgh, cdgh0);
  }
  const __m128i feba = _mm_shuffle_epi32(abef, 0x1B);
  const __m128i dchg = _mm_shuffle_epi32(cdgh, 0xB1);
  _mm_storeu_si128(reinterpret_cast<__m128i*>(state), _mm_blend_epi16(feba, dchg, 0xF0));
  _mm_storeu_si128(reinterpret_cast<__m128i*>(state + 4), _mm_alignr_epi8(dchg, feba, 8));
}
#undef VC_SHA256_ROUNDS

// CPUID: SSSE3 and SSE4.1 (leaf 1, ECX bits 9 and 19) and SHA (leaf 7, EBX bit 29).
inline bool cpu_has_sha() {
#ifdef _MSC_VER
  int r[4];
  __cpuid(r, 0);
  if (r[0] < 7) return false;
  __cpuid(r, 1);
  const unsigned ecx1 = unsigned(r[2]);
  __cpuidex(r, 7, 0);
  const unsigned ebx7 = unsigned(r[1]);
#else
  unsigned a, b, c, d, ecx1, ebx7;
  if (!__get_cpuid(1, &a, &b, &ecx1, &d) || !__get_cpuid_count(7, 0, &a, &ebx7, &c, &d)) return false;
#endif
  return (ecx1 >> 9 & 1) && (ecx1 >> 19 & 1) && (ebx7 >> 29 & 1);
}
#elif VC_SHA256_ARM
#define VC_SHA256_ROUNDS(g, w0, w1, w2, w3)                           \
  {                                                                   \
    const uint32x4_t wk = vaddq_u32(w0, vld1q_u32(K + 4 * (g)));      \
    const uint32x4_t before = abcd;                                   \
    abcd = vsha256hq_u32(abcd, efgh, wk);                             \
    efgh = vsha256h2q_u32(efgh, before, wk);                          \
    if ((g) < 12) w0 = vsha256su1q_u32(vsha256su0q_u32(w0, w1), w2, w3); \
  }

VC_SHA256_TARGET inline void blocks_arm(uint32_t* state, const uint8_t* data, size_t n) {
  uint32x4_t abcd = vld1q_u32(state), efgh = vld1q_u32(state + 4);
  for (; n; --n, data += 64) {
    const uint32x4_t abcd0 = abcd, efgh0 = efgh;
    uint32x4_t w0 = vreinterpretq_u32_u8(vrev32q_u8(vld1q_u8(data)));  // big-endian words
    uint32x4_t w1 = vreinterpretq_u32_u8(vrev32q_u8(vld1q_u8(data + 16)));
    uint32x4_t w2 = vreinterpretq_u32_u8(vrev32q_u8(vld1q_u8(data + 32)));
    uint32x4_t w3 = vreinterpretq_u32_u8(vrev32q_u8(vld1q_u8(data + 48)));
    for (int g = 0; g < 16; g += 4) {
      VC_SHA256_ROUNDS(g, w0, w1, w2, w3)
      VC_SHA256_ROUNDS(g + 1, w1, w2, w3, w0)
      VC_SHA256_ROUNDS(g + 2, w2, w3, w0, w1)
      VC_SHA256_ROUNDS(g + 3, w3, w0, w1, w2)
    }
    abcd = vaddq_u32(abcd, abcd0);
    efgh = vaddq_u32(efgh, efgh0);
  }
  vst1q_u32(state, abcd);
  vst1q_u32(state + 4, efgh);
}
#undef VC_SHA256_ROUNDS
#endif

// The block function this CPU can run, or nullptr for the portable code.
inline Blocks blocks() {
#if VC_SHA256_X86
  static const bool has = cpu_has_sha();
  return has ? blocks_x86 : nullptr;
#elif VC_SHA256_ARM_ASK
  static const bool has = getauxval(AT_HWCAP) & (1UL << 6);  // HWCAP_SHA2
  return has ? blocks_arm : nullptr;
#elif VC_SHA256_ARM
  return blocks_arm;
#else
  return nullptr;
#endif
}

}  // namespace vcvn::sha256_hw

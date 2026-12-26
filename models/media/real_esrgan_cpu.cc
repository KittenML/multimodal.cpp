#include "real_esrgan_ops.h"

#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <new>
#include <utility>
#include <vector>

#if defined(__x86_64__) || defined(_M_X64)
#include <immintrin.h>
#if defined(_MSC_VER)
#include <intrin.h>
#endif
#define SR_X86 1
#elif defined(__aarch64__) || defined(_M_ARM64)
#include <arm_neon.h>
#define SR_NEON 1
#endif

namespace vc::media::sr {
namespace {

#ifdef SR_X86
// One copy of the kernels per instruction set. MSVC compiles the intrinsics without a flag.
#if defined(__clang__)
#pragma clang attribute push(__attribute__((target("avx512f"))), apply_to = function)
#elif defined(__GNUC__)
#pragma GCC push_options
#pragma GCC target("avx512f")
#endif
namespace avx512 {
#define SR_ISA 512
#include "real_esrgan_cpu_kernel.inc"
#undef SR_ISA
}  // namespace avx512
#if defined(__clang__)
#pragma clang attribute pop
#pragma clang attribute push(__attribute__((target("avx2,fma"))), apply_to = function)
#elif defined(__GNUC__)
#pragma GCC pop_options
#pragma GCC push_options
#pragma GCC target("avx2,fma")
#endif
namespace avx2 {
#define SR_ISA 256
#include "real_esrgan_cpu_kernel.inc"
#undef SR_ISA
}  // namespace avx2
#if defined(__clang__)
#pragma clang attribute pop
#elif defined(__GNUC__)
#pragma GCC pop_options
#endif

// 0: neither, 2: AVX2 and FMA, 5: AVX-512F. MM_REAL_ESRGAN_CPU=avx2 lowers it.
int x86_level() {
  static const int level = [] {
    int found = 0;
#if defined(_MSC_VER)
    int info[4];
    __cpuid(info, 1);
    const bool fma = info[2] & (1 << 12), os_avx = (info[2] & (1 << 27)) && (_xgetbv(0) & 0x6) == 0x6;
    __cpuidex(info, 7, 0);
    if (os_avx && fma && (info[1] & (1 << 5))) found = 2;
    if (found && (info[1] & (1 << 16)) && (_xgetbv(0) & 0xe6) == 0xe6) found = 5;
#else
    if (__builtin_cpu_supports("avx2") && __builtin_cpu_supports("fma")) found = 2;
    if (found && __builtin_cpu_supports("avx512f")) found = 5;
#endif
    const char* asked = std::getenv("MM_REAL_ESRGAN_CPU");
    if (asked && std::strcmp(asked, "avx2") == 0 && found > 2) found = 2;
    return found;
  }();
  return level;
}
#else
namespace base {
#ifdef SR_NEON
#define SR_ISA 128
#else
#define SR_ISA 0
#endif
#include "real_esrgan_cpu_kernel.inc"
#undef SR_ISA
}  // namespace base
#endif

// Rows [first, last) of thread `ith` of `nth`.
std::pair<int, int> share(int rows, int ith, int nth) {
  return {int(int64_t(rows) * ith / nth), int(int64_t(rows) * (ith + 1) / nth)};
}

}  // namespace

bool cpu_supported() {
#ifdef SR_X86
  return x86_level() > 0;
#else
  return true;
#endif
}

const char* cpu_isa() {
#ifdef SR_X86
  return x86_level() == 5 ? "avx512" : x86_level() == 2 ? "avx2" : "none";
#elif defined(SR_NEON)
  return "neon";
#else
  return "scalar";
#endif
}

void cpu_conv(ggml_tensor* dst, int /*ith*/, int /*nth*/, void* userdata) {
  auto& op = *static_cast<CpuConv*>(userdata);
#ifdef SR_X86
  if (x86_level() == 5) return avx512::conv(dst, op);
  avx2::conv(dst, op);
#else
  base::conv(dst, op);
#endif
}

void cpu_input(ggml_tensor* dst, int ith, int nth, void* /*userdata*/) {
  const ggml_tensor* src = dst->src[0];  // [channels, width, height]
  const int channels = int(src->ne[0]), width = int(src->ne[1]), height = int(src->ne[2]), blocks = int(dst->ne[3]);
  const auto [from, to] = share(height, ith, nth);
  for (int y = from; y < to; ++y) {
    const float* row = reinterpret_cast<const float*>(static_cast<const char*>(src->data) + size_t(y) * src->nb[2]);
    for (int cb = 0; cb < blocks; ++cb) {
      float* out = reinterpret_cast<float*>(static_cast<char*>(dst->data) + size_t(cb) * dst->nb[3] + size_t(y) * dst->nb[2]);
      const int count = std::clamp(channels - cb * 16, 0, 16);
      for (int x = 0; x < width; ++x, out += 16) {
        std::memcpy(out, row + size_t(x) * channels + cb * 16, size_t(count) * sizeof(float));
        std::memset(out + count, 0, size_t(16 - count) * sizeof(float));
      }
    }
  }
}

void cpu_emit(ggml_tensor* dst, int ith, int nth, void* userdata) {
  const Emit& e = static_cast<const CpuEmit*>(userdata)->emit;
  const ggml_tensor* last = dst->src[0];  // [16, width, height, blocks]
  const ggml_tensor* image = e.shuffle > 1 ? dst->src[1] : nullptr;
  const int width = int(dst->ne[1]), height = int(dst->ne[2]), r = e.shuffle;
  const auto [from, to] = share(height, ith, nth);
  const auto value = [&](int c, int y, int x) {
    const char* at = static_cast<const char*>(last->data);
    if (r == 1) {
      return *reinterpret_cast<const float*>(at + size_t(c / 16) * last->nb[3] + size_t(y) * last->nb[2] +
                                             size_t(x) * last->nb[1] + size_t(c % 16) * sizeof(float));
    }
    const int k = c * r * r + (y % r) * r + x % r;  // PyTorch's PixelShuffle
    const float shuffled = *reinterpret_cast<const float*>(at + size_t(k / 16) * last->nb[3] + size_t(y / r) * last->nb[2] +
                                                           size_t(x / r) * last->nb[1] + size_t(k % 16) * sizeof(float));
    const float base = *reinterpret_cast<const float*>(static_cast<const char*>(image->data) + size_t(y / r) * image->nb[2] +
                                                       size_t(x / r) * image->nb[1] + size_t(c) * sizeof(float));
    return shuffled + base;
  };
  for (int oy = from; oy < to; ++oy) {
    char* row = static_cast<char*>(dst->data) + size_t(oy) * dst->nb[2];
    for (int ox = 0; ox < width; ++ox) {
      for (int c = 0; c < 3; ++c) {
        const float v = value(c, e.y + oy, e.x + ox);
        const float unit = std::min(std::max(v, 0.0f), 1.0f);
        const size_t i = size_t(ox) * 3 + c;
        // half to even, as numpy's round
        if (dst->type == GGML_TYPE_I8) reinterpret_cast<uint8_t*>(row)[i] = uint8_t(std::nearbyintf(unit * 255.0f));
        else if (dst->type == GGML_TYPE_I16) reinterpret_cast<uint16_t*>(row)[i] = uint16_t(std::nearbyintf(unit * 65535.0f));
        else reinterpret_cast<float*>(row)[i] = v;
      }
    }
  }
}

}  // namespace vc::media::sr

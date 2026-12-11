// Platform facts: CPU features (CPUID / HWCAP), the compiled ISA, the monotonic clock.
#include "vc/platform.h"

#include <chrono>
#include <cstring>
#include <thread>

#if defined(__x86_64__) || defined(_M_X64)
#if defined(_MSC_VER)
#include <intrin.h>
#else
#include <cpuid.h>
#endif
#endif
#if defined(__linux__) && (defined(__aarch64__))
#include <asm/hwcap.h>
#include <sys/auxv.h>
#endif
#if defined(__linux__) || defined(__APPLE__)
#include <time.h>
#endif

#ifndef MM_CPU_ISA_NAME
#define MM_CPU_ISA_NAME "GENERIC"
#endif

namespace vc {

namespace {

#if defined(__x86_64__) || defined(_M_X64)
void cpuid(uint32_t leaf, uint32_t sub, uint32_t r[4]) {
#if defined(_MSC_VER)
  int regs[4];
  __cpuidex(regs, int(leaf), int(sub));
  for (int i = 0; i < 4; ++i) r[i] = uint32_t(regs[i]);
#else
  __cpuid_count(leaf, sub, r[0], r[1], r[2], r[3]);
#endif
}
uint64_t xgetbv0() {
#if defined(_MSC_VER)
  return _xgetbv(0);
#else
  uint32_t lo, hi;
  __asm__ volatile("xgetbv" : "=a"(lo), "=d"(hi) : "c"(0));
  return (uint64_t(hi) << 32) | lo;
#endif
}
#endif

CpuFeatures detect() {
  CpuFeatures f;
  f.logical_cpus = int32_t(std::thread::hardware_concurrency());
#if defined(__x86_64__) || defined(_M_X64)
  f.x86 = true;
  uint32_t r[4];
  cpuid(0, 0, r);
  const uint32_t max_leaf = r[0];
  char vendor[13] = {};
  std::memcpy(vendor + 0, &r[1], 4);
  std::memcpy(vendor + 4, &r[3], 4);
  std::memcpy(vendor + 8, &r[2], 4);
  f.vendor = vendor;
  cpuid(1, 0, r);
  const bool osxsave = (r[2] >> 27) & 1;
  const bool avx = (r[2] >> 28) & 1;
  f.fma = (r[2] >> 12) & 1;
  f.f16c = (r[2] >> 29) & 1;
  const uint64_t xcr0 = osxsave ? xgetbv0() : 0;
  const bool ymm_os = (xcr0 & 0x6) == 0x6;
  const bool zmm_os = (xcr0 & 0xE6) == 0xE6;
  if (max_leaf >= 7) {
    cpuid(7, 0, r);
    f.avx2 = avx && ymm_os && ((r[1] >> 5) & 1);
    f.avx512f = zmm_os && ((r[1] >> 16) & 1);
    f.avx512bw = zmm_os && ((r[1] >> 30) & 1);
    f.avx512vnni = zmm_os && ((r[2] >> 11) & 1);
    cpuid(7, 1, r);
    f.avx_vnni = ymm_os && ((r[0] >> 4) & 1);
    f.avx512bf16 = zmm_os && ((r[0] >> 5) & 1);
  }
  f.fma = f.fma && ymm_os;
  cpuid(0x80000000u, 0, r);
  if (r[0] >= 0x80000004u) {
    char name[49] = {};
    for (uint32_t k = 0; k < 3; ++k) {
      cpuid(0x80000002u + k, 0, r);
      std::memcpy(name + 16 * k, r, 16);
    }
    f.model_name = name;
    while (!f.model_name.empty() && f.model_name.back() == ' ') f.model_name.pop_back();
  }
#elif defined(__aarch64__) || defined(_M_ARM64)
  f.arm64 = true;
  f.neon = true;
#if defined(__linux__)
  const unsigned long hw = getauxval(AT_HWCAP);
  const unsigned long hw2 = getauxval(AT_HWCAP2);
#ifdef HWCAP_ASIMDDP
  f.dotprod = hw & HWCAP_ASIMDDP;
#endif
#ifdef HWCAP_SVE
  f.sve = hw & HWCAP_SVE;
#endif
#ifdef HWCAP2_I8MM
  f.i8mm = hw2 & HWCAP2_I8MM;
#endif
#ifdef HWCAP2_BF16
  f.bf16 = hw2 & HWCAP2_BF16;
#endif
  (void)hw2;
#elif defined(__APPLE__)
  f.dotprod = true;
#endif
#endif
  return f;
}

}  // namespace

const CpuFeatures& cpu_features() {
  static const CpuFeatures f = detect();
  return f;
}

const char* compiled_cpu_isa() { return MM_CPU_ISA_NAME; }

bool cpu_supports_compiled_isa() {
  const auto& f = cpu_features();
  const std::string isa = MM_CPU_ISA_NAME;
  if (isa == "AVX2") return f.avx2 && f.fma && f.f16c;
  if (isa == "NEON") return f.neon;
  return true;
}

int64_t monotonic_ns() {
#if defined(__linux__) || defined(__APPLE__)
  timespec ts;
  clock_gettime(CLOCK_MONOTONIC, &ts);
  return int64_t(ts.tv_sec) * 1000000000 + ts.tv_nsec;
#else
  return std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now().time_since_epoch())
      .count();
#endif
}

}  // namespace vc

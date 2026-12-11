// Platform feature detection, thread pool, barriers and arenas.
#pragma once

#include <cstdint>
#include <string>

namespace vc {

struct CpuFeatures {
  bool x86 = false, arm64 = false;
  bool avx2 = false, fma = false, f16c = false, avx512f = false, avx512bw = false, avx512vnni = false,
       avx512bf16 = false, avx_vnni = false;
  bool neon = false, dotprod = false, i8mm = false, bf16 = false, sve = false;
  int32_t logical_cpus = 0;
  std::string vendor;
  std::string model_name;
};

// CPUID (x86) / getauxval HWCAP (Linux arm64); cached after the first call.
const CpuFeatures& cpu_features();

// The ISA the CPU kernels were compiled for (MM_CPU_ISA) and whether this CPU supports it.
const char* compiled_cpu_isa();
bool cpu_supports_compiled_isa();

// CLOCK_MONOTONIC nanoseconds (QueryPerformanceCounter on Windows).
int64_t monotonic_ns();

}  // namespace vc

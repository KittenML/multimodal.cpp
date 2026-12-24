// Multimodal.cpp L0 platform: runtime CPU feature detection and topology.
//
// x86-64: CPUID + XGETBV (the OS must have enabled the AVX register state, not just the CPU).
// AArch64: getauxval(AT_HWCAP/AT_HWCAP2) on Linux/Android, sysctl on Apple.
// Topology: logical CPU -> physical core (SMT siblings) and -> last-level-cache group
// (an AMD CCX on Zen 2), read from Linux sysfs. Unknown facts stay unknown (empty).
#pragma once

#include <cstdint>
#include <string>
#include <vector>

namespace vc::platform {

enum class Isa : int {
  kScalar = 0,   // portable C++ (reference and fallback)
  kAvx2Fma = 1,  // x86-64 AVX2 + FMA3 (Haswell, Zen 1+)
  kAvx512 = 2,   // x86-64 AVX-512F/BW/DQ/VL (detected, kernels may fall back to AVX2)
  kNeon = 10,    // AArch64 Advanced SIMD (always present on AArch64)
};

struct CpuFeatures {
  // x86
  bool sse42 = false, avx = false, avx2 = false, fma = false, f16c = false;
  bool avx512f = false, avx512bw = false, avx512dq = false, avx512vl = false, avx512_vnni = false;
  bool avx_vnni = false, avx512_bf16 = false;
  // arm
  bool neon = false, asimddp = false, i8mm = false, fphp = false, asimdhp = false, sve = false, bf16 = false;
  std::string vendor;   // "AuthenticAMD", "GenuineIntel", "arm", ...
  std::string brand;    // CPUID brand string or /proc/cpuinfo model name
};

struct CpuTopology {
  int n_logical = 0;
  // core_of[l] = physical core id (index into cores), llc_of[l] = last-level-cache group id.
  std::vector<int> core_of, llc_of;
  // cores[c] = logical CPUs of physical core c (SMT siblings), first = primary thread.
  std::vector<std::vector<int>> cores;
  // llc_groups[g] = physical cores sharing one L3 (a CCX on Zen 2).
  std::vector<std::vector<int>> llc_groups;
  int64_t l1d_bytes = 0, l2_bytes = 0, l3_bytes = 0;  // per instance, 0 = unknown
};

const CpuFeatures& cpu_features();     // detected once, thread-safe
const CpuTopology& cpu_topology();     // read once, thread-safe

// Best ISA the kernels support on this CPU. MM_FORCE_ISA=scalar|avx2|neon in the
// environment caps it (for tests and A/B screens); a forced ISA the CPU lacks is ignored.
Isa best_isa();
const char* isa_name(Isa isa);

// One-line JSON with features, topology and the selected ISA (for benchmark reports).
std::string describe_json();

}  // namespace vc::platform

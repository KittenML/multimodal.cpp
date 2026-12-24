// Multimodal.cpp L0 platform: CPU feature detection and topology. See cpu_features.h.
#include "vc/platform/cpu_features.h"

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <map>
#include <mutex>
#include <set>
#include <sstream>
#include <thread>

#if defined(_MSC_VER) && defined(_M_X64)
#include <intrin.h>
#define MM_X86 1
#elif defined(__x86_64__)
#include <cpuid.h>
#define MM_X86 1
#endif
#if defined(__aarch64__) && defined(__linux__)
#include <sys/auxv.h>
#endif
#if defined(__APPLE__)
#include <sys/sysctl.h>
#endif
#if !defined(_WIN32)
#include <unistd.h>
#endif

namespace vc::platform {
namespace {

#if MM_X86
#if defined(_MSC_VER)
void cpuid(unsigned leaf, unsigned sub, unsigned r[4]) {
  int registers[4];
  __cpuidex(registers, static_cast<int>(leaf), static_cast<int>(sub));
  std::memcpy(r, registers, sizeof(registers));
}
uint64_t xgetbv0() { return _xgetbv(0); }
#else
void cpuid(unsigned leaf, unsigned sub, unsigned r[4]) { __cpuid_count(leaf, sub, r[0], r[1], r[2], r[3]); }
uint64_t xgetbv0() {
  unsigned lo, hi;
  __asm__ volatile("xgetbv" : "=a"(lo), "=d"(hi) : "c"(0));
  return (uint64_t(hi) << 32) | lo;
}
#endif
#endif

CpuFeatures detect_features() {
  CpuFeatures f;
#if MM_X86
  unsigned r[4];
  cpuid(0, 0, r);
  const unsigned max_leaf = r[0];
  char vendor[13] = {0};
  std::memcpy(vendor + 0, &r[1], 4);
  std::memcpy(vendor + 4, &r[3], 4);
  std::memcpy(vendor + 8, &r[2], 4);
  f.vendor = vendor;
  cpuid(1, 0, r);
  const bool osxsave = (r[2] >> 27) & 1;
  f.sse42 = (r[2] >> 20) & 1;
  const bool avx_hw = (r[2] >> 28) & 1;
  const bool fma_hw = (r[2] >> 12) & 1;
  const bool f16c_hw = (r[2] >> 29) & 1;
  uint64_t xcr0 = osxsave ? xgetbv0() : 0;
  const bool os_avx = (xcr0 & 0x6) == 0x6;             // XMM + YMM state
  const bool os_avx512 = os_avx && (xcr0 & 0xE0) == 0xE0;  // opmask + ZMM hi256 + hi16 ZMM
  f.avx = avx_hw && os_avx;
  f.fma = fma_hw && os_avx;
  f.f16c = f16c_hw && os_avx;
  if (max_leaf >= 7) {
    cpuid(7, 0, r);
    f.avx2 = ((r[1] >> 5) & 1) && os_avx;
    f.avx512f = ((r[1] >> 16) & 1) && os_avx512;
    f.avx512dq = ((r[1] >> 17) & 1) && os_avx512;
    f.avx512bw = ((r[1] >> 30) & 1) && os_avx512;
    f.avx512vl = ((r[1] >> 31) & 1) && os_avx512;
    f.avx512_vnni = ((r[2] >> 11) & 1) && os_avx512;
    unsigned r1[4];
    cpuid(7, 1, r1);
    f.avx_vnni = ((r1[0] >> 4) & 1) && os_avx;
    f.avx512_bf16 = ((r1[0] >> 5) & 1) && os_avx512;
  }
  cpuid(0x80000000u, 0, r);
  if (r[0] >= 0x80000004u) {
    char brand[49] = {0};
    for (unsigned i = 0; i < 3; ++i) {
      cpuid(0x80000002u + i, 0, r);
      std::memcpy(brand + 16 * i, r, 16);
    }
    f.brand = brand;
    while (!f.brand.empty() && f.brand.back() == ' ') f.brand.pop_back();
  }
#elif defined(__aarch64__)
  f.vendor = "arm";
  f.neon = true;  // Advanced SIMD is mandatory on AArch64
#if defined(__linux__)
  const unsigned long hw = getauxval(AT_HWCAP);
  const unsigned long hw2 = getauxval(AT_HWCAP2);
  // Bit numbers from the Linux arm64 uapi hwcap.h (stable ABI).
  f.fphp = (hw >> 9) & 1;      // HWCAP_FPHP
  f.asimdhp = (hw >> 10) & 1;  // HWCAP_ASIMDHP
  f.asimddp = (hw >> 20) & 1;  // HWCAP_ASIMDDP
  f.sve = (hw >> 22) & 1;      // HWCAP_SVE
  f.i8mm = (hw2 >> 13) & 1;    // HWCAP2_I8MM
  f.bf16 = (hw2 >> 14) & 1;    // HWCAP2_BF16
#elif defined(__APPLE__)
  auto sysctl_flag = [](const char* name) {
    int v = 0;
    size_t n = sizeof(v);
    return sysctlbyname(name, &v, &n, nullptr, 0) == 0 && v != 0;
  };
  f.asimddp = sysctl_flag("hw.optional.arm.FEAT_DotProd");
  f.i8mm = sysctl_flag("hw.optional.arm.FEAT_I8MM");
  f.fphp = f.asimdhp = sysctl_flag("hw.optional.arm.FEAT_FP16");
  f.bf16 = sysctl_flag("hw.optional.arm.FEAT_BF16");
#endif
#endif
  if (f.brand.empty()) {
    std::ifstream in("/proc/cpuinfo");
    std::string line;
    while (std::getline(in, line)) {
      if (line.rfind("model name", 0) == 0 || line.rfind("Hardware", 0) == 0) {
        auto p = line.find(':');
        if (p != std::string::npos) f.brand = line.substr(p + 2);
        break;
      }
    }
  }
  return f;
}

std::string read_first_line(const std::string& path) {
  std::ifstream in(path);
  std::string s;
  std::getline(in, s);
  return s;
}

// Parse a Linux cpulist ("0-2,6-8").
std::vector<int> parse_cpulist(const std::string& s) {
  std::vector<int> out;
  std::stringstream ss(s);
  std::string part;
  while (std::getline(ss, part, ',')) {
    if (part.empty()) continue;
    auto dash = part.find('-');
    if (dash == std::string::npos) {
      out.push_back(std::atoi(part.c_str()));
    } else {
      const int a = std::atoi(part.substr(0, dash).c_str()), b = std::atoi(part.substr(dash + 1).c_str());
      for (int i = a; i <= b; ++i) out.push_back(i);
    }
  }
  return out;
}

int64_t parse_size(const std::string& s) {
  if (s.empty()) return 0;
  int64_t v = std::atoll(s.c_str());
  if (s.back() == 'K') v *= 1024;
  if (s.back() == 'M') v *= 1024 * 1024;
  return v;
}

CpuTopology detect_topology() {
  CpuTopology t;
#if defined(_WIN32)
  const long n = std::thread::hardware_concurrency();
#else
  const long n = sysconf(_SC_NPROCESSORS_ONLN);
#endif
  t.n_logical = n > 0 ? int(n) : 1;
  t.core_of.assign(t.n_logical, -1);
  t.llc_of.assign(t.n_logical, -1);
  std::map<std::string, int> core_key, llc_key;
  for (int l = 0; l < t.n_logical; ++l) {
    const std::string base = "/sys/devices/system/cpu/cpu" + std::to_string(l);
    std::string sib = read_first_line(base + "/topology/thread_siblings_list");
    if (sib.empty()) sib = std::to_string(l);
    if (!core_key.count(sib)) {
      core_key[sib] = int(t.cores.size());
      t.cores.push_back(parse_cpulist(sib));
    }
    t.core_of[l] = core_key[sib];
    // The highest cache index that exists is the LLC (index3 on Zen 2 / most x86; index2 on many ARM).
    std::string llc;
    for (int idx = 3; idx >= 2 && llc.empty(); --idx)
      llc = read_first_line(base + "/cache/index" + std::to_string(idx) + "/shared_cpu_list");
    if (llc.empty()) llc = "all";
    if (!llc_key.count(llc)) {
      llc_key[llc] = int(llc_key.size());
    }
    t.llc_of[l] = llc_key[llc];
  }
  t.llc_groups.assign(llc_key.size(), {});
  for (size_t c = 0; c < t.cores.size(); ++c) {
    const int primary = t.cores[c].empty() ? 0 : t.cores[c][0];
    if (primary < t.n_logical && t.llc_of[primary] >= 0) t.llc_groups[t.llc_of[primary]].push_back(int(c));
  }
  const std::string c0 = "/sys/devices/system/cpu/cpu0/cache/";
  for (int idx = 0; idx < 5; ++idx) {
    const std::string lvl = read_first_line(c0 + "index" + std::to_string(idx) + "/level");
    const std::string type = read_first_line(c0 + "index" + std::to_string(idx) + "/type");
    const int64_t sz = parse_size(read_first_line(c0 + "index" + std::to_string(idx) + "/size"));
    if (lvl == "1" && type == "Data") t.l1d_bytes = sz;
    if (lvl == "2") t.l2_bytes = sz;
    if (lvl == "3") t.l3_bytes = sz;
  }
  return t;
}

}  // namespace

const CpuFeatures& cpu_features() {
  static const CpuFeatures f = detect_features();
  return f;
}

const CpuTopology& cpu_topology() {
  static const CpuTopology t = detect_topology();
  return t;
}

Isa best_isa() {
  const CpuFeatures& f = cpu_features();
  Isa isa = Isa::kScalar;
#if MM_X86
  if (f.avx2 && f.fma) isa = Isa::kAvx2Fma;
#elif defined(__aarch64__)
  if (f.neon) isa = Isa::kNeon;
#endif
  if (const char* force = std::getenv("MM_FORCE_ISA")) {
    if (!std::strcmp(force, "scalar")) isa = Isa::kScalar;
    // Forcing a higher ISA than detected is ignored (the CPU cannot run it).
  }
  (void)f;
  return isa;
}

const char* isa_name(Isa isa) {
  switch (isa) {
    case Isa::kScalar: return "scalar";
    case Isa::kAvx2Fma: return "avx2_fma";
    case Isa::kAvx512: return "avx512";
    case Isa::kNeon: return "neon";
  }
  return "unknown";
}

std::string describe_json() {
  const CpuFeatures& f = cpu_features();
  const CpuTopology& t = cpu_topology();
  std::ostringstream o;
  o << "{\"brand\":\"" << f.brand << "\",\"vendor\":\"" << f.vendor << "\",\"isa\":\"" << isa_name(best_isa())
    << "\",\"avx2\":" << f.avx2 << ",\"fma\":" << f.fma << ",\"f16c\":" << f.f16c << ",\"avx512f\":" << f.avx512f
    << ",\"neon\":" << f.neon << ",\"asimddp\":" << f.asimddp << ",\"i8mm\":" << f.i8mm
    << ",\"n_logical\":" << t.n_logical << ",\"n_cores\":" << t.cores.size() << ",\"llc_groups\":[";
  for (size_t g = 0; g < t.llc_groups.size(); ++g) {
    o << (g ? "," : "") << "[";
    for (size_t i = 0; i < t.llc_groups[g].size(); ++i) o << (i ? "," : "") << t.llc_groups[g][i];
    o << "]";
  }
  o << "],\"l1d\":" << t.l1d_bytes << ",\"l2\":" << t.l2_bytes << ",\"l3\":" << t.l3_bytes << "}";
  return o.str();
}

}  // namespace vc::platform

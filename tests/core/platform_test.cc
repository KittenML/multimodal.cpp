#include "vc/platform.h"
#include "mm_test.h"

TEST(cpu_features) {
  const auto& f = vc::cpu_features();
  std::printf("  cpu: %s / %s, %d logical; avx2=%d fma=%d f16c=%d avx512f=%d neon=%d dotprod=%d i8mm=%d; compiled %s\n",
              f.vendor.c_str(), f.model_name.c_str(), f.logical_cpus, f.avx2, f.fma, f.f16c, f.avx512f, f.neon,
              f.dotprod, f.i8mm, vc::compiled_cpu_isa());
  CHECK(f.logical_cpus > 0);
  CHECK(f.x86 || f.arm64);
  CHECK(vc::cpu_supports_compiled_isa());
}

TEST(monotonic) {
  const int64_t a = vc::monotonic_ns();
  const int64_t b = vc::monotonic_ns();
  CHECK(a > 0 && b >= a);
}

TEST_MAIN

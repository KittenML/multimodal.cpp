// Before (std::) and after (vc::): time to draw the noise of one 1024x1024 FLUX picture (524,288 values).
#include <algorithm>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <random>
#include <vector>
#include "vc/portable_random.h"
#include "vc_plain.h"
#include "vc_inplace.h"
#include "vc_libmlog.h"
static uint64_t hash(const std::vector<float>& v) {
  uint64_t h = 14695981039346656037ull;
  const auto* b = reinterpret_cast<const unsigned char*>(v.data());
  for (size_t i = 0; i < v.size() * 4; ++i) h = (h ^ b[i]) * 1099511628211ull;
  return h;
}
template <class Make>
static void run(const char* name, Make make) {
  std::vector<float> out(524288);
  std::vector<double> ms;
  for (int r = 0; r < 31; ++r) {
    const auto t0 = std::chrono::steady_clock::now();
    make(out);
    ms.push_back(std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count());
  }
  std::sort(ms.begin(), ms.end());
  std::printf("%-16s median %7.3f ms  min %7.3f ms  hash %016llx\n", name, ms[15], ms[0], (unsigned long long)hash(out));
}
template <class Engine, class Distribution>
static void fill(std::vector<float>& out) {
  Engine random(42);
  Distribution normal;
  for (auto& v : out) v = normal(random);
}
int main() {
  run("normal64 std", fill<std::mt19937_64, std::normal_distribution<float>>);
  run("normal64 vc", fill<std::mt19937_64, vc::NormalDistribution>);
  run("normal64 plain", fill<std::mt19937_64, vc_plain::NormalDistribution>);
  run("normal64 inplace", fill<std::mt19937_64, vc_inplace::NormalDistribution>);
  run("normal64 libmlog", fill<std::mt19937_64, vc_libmlog::NormalDistribution>);
  run("normal32 std", fill<std::mt19937, std::normal_distribution<float>>);
  run("normal32 vc", fill<std::mt19937, vc::NormalDistribution>);
  run("uniform std", [](std::vector<float>& out) {
    std::mt19937 random(42);
    std::uniform_real_distribution<float> d(1.0e-6F, 1.0F - 1.0e-6F);
    for (auto& v : out) v = d(random);
  });
  run("uniform vc", [](std::vector<float>& out) {
    std::mt19937 random(42);
    for (auto& v : out) v = vc::uniform_float(random, 1.0e-6F, 1.0F - 1.0e-6F);
  });
}

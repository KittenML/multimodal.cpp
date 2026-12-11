// Android (Termux and adb shell) defaults for the multimodal CLI. Every MULTIMODAL_* and TLS variable a user sets
// still wins; these only fill the gaps a phone shell leaves compared with a desktop.
#include "android.h"

#if defined(__ANDROID__)
#include <unistd.h>

#include <algorithm>
#include <cstdlib>
#include <fstream>
#include <map>
#include <string>
#include <system_error>
#include <vector>

#include "runner.h"

namespace fs = std::filesystem;

namespace mm {
namespace {

std::string env(const char* name) {
  const char* value = std::getenv(name);
  return value ? value : "";
}

bool writable_directory(const fs::path& path) {
  std::error_code error;
  return !path.empty() && path != "/" && fs::is_directory(path, error) && ::access(path.c_str(), W_OK | X_OK) == 0;
}

bool usable_directory(const fs::path& path) {
  std::error_code error;
  fs::create_directories(path, error);
  return writable_directory(path);
}

}  // namespace

void prepare_android_environment() {
  fs::path prefix;
  try {
    prefix = frontend_prefix();
  } catch (const std::exception&) {
    return;
  }
  // adb shell sets HOME=/ (not writable). Keep the cache beside the package, e.g. /data/local/tmp/multimodal/cache.
  if (env("MULTIMODAL_HOME").empty() && !writable_directory(env("HOME"))) {
    const auto cache = prefix / "cache";
    if (usable_directory(cache)) ::setenv("MULTIMODAL_HOME", cache.c_str(), 1);
  }
  // Android has no /tmp. Termux sets TMPDIR; adb shell may not. Runners inherit this.
  if (!writable_directory(env("TMPDIR"))) {
    fs::path base = env("MULTIMODAL_HOME");
    if (base.empty()) base = fs::path(env("HOME")) / ".cache" / "multimodal";
    if (const auto tmp = base / "tmp"; usable_directory(tmp)) ::setenv("TMPDIR", tmp.c_str(), 1);
  }
  // HTTPS for pull: Termux ships a PEM bundle; adb shell has only /system/etc/security/cacerts, whose file names use
  // the old OpenSSL hash. Fall back to the Mozilla bundle in the package.
  if (env("CURL_CA_BUNDLE").empty() && env("SSL_CERT_FILE").empty() && env("SSL_CERT_DIR").empty()) {
    std::vector<fs::path> bundles;
    if (const auto termux = env("PREFIX"); !termux.empty()) bundles.push_back(fs::path(termux) / "etc/tls/cert.pem");
    bundles.push_back("/data/data/com.termux/files/usr/etc/tls/cert.pem");
    bundles.push_back(prefix / "share/multimodal/cacert.pem");
    for (const auto& bundle : bundles) {
      std::error_code error;
      if (fs::is_regular_file(bundle, error) && ::access(bundle.c_str(), R_OK) == 0) {
        ::setenv("SSL_CERT_FILE", bundle.c_str(), 1);
        break;
      }
    }
  }
}

unsigned android_performance_cores(unsigned available) {
  // Fixed policy for every phone: use the cores the kernel rates at least half as fast as the fastest (arm64
  // cpu_capacity, 1024 = fastest), so the LITTLE cluster does not stall every parallel step. Kernels without
  // cpu_capacity fall back to dropping the cluster with the lowest maximum frequency.
  std::vector<long> capacity, frequency;
  for (unsigned cpu = 0; cpu < 64; ++cpu) {
    const fs::path dir = "/sys/devices/system/cpu/cpu" + std::to_string(cpu);
    std::error_code error;
    if (!fs::exists(dir, error)) break;
    long value = 0;
    if (std::ifstream(dir / "cpu_capacity") >> value) capacity.push_back(value);
    long khz = 0;
    if (std::ifstream(dir / "cpufreq/cpuinfo_max_freq") >> khz) frequency.push_back(khz);
  }
  unsigned fast = 0;
  if (!capacity.empty()) {
    const auto top = *std::max_element(capacity.begin(), capacity.end());
    for (const auto value : capacity) fast += value * 2 >= top;
  } else if (!frequency.empty()) {
    const auto low = *std::min_element(frequency.begin(), frequency.end());
    const auto high = *std::max_element(frequency.begin(), frequency.end());
    for (const auto value : frequency) fast += low == high || value > low;
  }
  return fast ? std::min(fast, available) : available;
}

}  // namespace mm
#endif

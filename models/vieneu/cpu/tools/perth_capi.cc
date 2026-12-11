// Test-only C ABI over the native Perth port (tools/perth_parity.py). Not part of the plugin.
#include <cstring>
#include <string>
#include <vector>

#include "../perth.h"

extern "C" {
void* vcvn_perth_load(const char* path) {
  std::string err;
  auto p = vcvn::Perth::load(path, &err);
  return p.release();
}
int vcvn_perth_apply(void* h, float* x, int n) {
  std::vector<float> b(x, x + n);
  std::string err;
  if (!static_cast<vcvn::Perth*>(h)->apply48k(b, &err)) return -1;
  std::memcpy(x, b.data(), sizeof(float) * size_t(n));
  return 0;
}
}

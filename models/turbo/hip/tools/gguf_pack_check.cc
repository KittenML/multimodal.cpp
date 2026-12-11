// Checks pack_gguf.cc: opens a make_pack.py turbo.vcpack and a Chatterbox Turbo GGUF with tth::Pack and compares every
// tensor (names, dtypes, shapes, max error relative to the tensor's max |value|; byte tensors must match exactly).
// Host-only build: g++ -std=c++17 -O2 -I. tools/gguf_pack_check.cc pack.cc pack_gguf.cc ../../../core/src/registry/json_lite.cc
#include <cmath>
#include <cstdio>
#include <cstring>

#include "pack.h"

int main(int argc, char** argv) {
  if (argc != 3) {
    std::fprintf(stderr, "usage: %s turbo.vcpack model.gguf\n", argv[0]);
    return 2;
  }
  tth::Pack ref, gg;
  std::string err;
  if (!ref.open(argv[1], &err) || !gg.open(argv[2], &err)) {
    std::fprintf(stderr, "open: %s\n", err.c_str());
    return 1;
  }
  int bad = 0, exact = 0, n = 0, q8views = 0;
  double worst = 0;
  std::string worst_name;
  for (const auto& kv : ref.all()) {
    const tth::PackTensor* t = gg.find(kv.first);
    const tth::PackTensor& r = kv.second;
    if (kv.first == "meta.json") continue;
    // Q8_0 tensors stay Q8_0 views (pack_gguf.cc); their mapping is checked by PCM identity with the fp32 route
    if (!t && gg.find(kv.first == "t3.head_t" ? std::string("t3.head_q8") : kv.first + "_q8")) { ++q8views; continue; }
    if (!t) { std::printf("MISSING %s\n", kv.first.c_str()); ++bad; continue; }
    if (t->dtype == 3) { ++q8views; continue; }
    if (t->dtype != r.dtype || t->dims != r.dims) {
      std::printf("SHAPE/DTYPE %s (%lld vs %lld bytes)\n", kv.first.c_str(), (long long)r.nbytes, (long long)t->nbytes);
      if (r.dtype == 2) {  // first differing line
        const std::string x((const char*)r.data, r.nbytes), y((const char*)t->data, t->nbytes);
        size_t i = 0;
        while (i < x.size() && i < y.size() && x[i] == y[i]) ++i;
        const size_t s0 = x.rfind('\n', i == 0 ? 0 : i - 1) + 1;
        std::printf("  ref: %s\n  ggf: %s\n", x.substr(s0, 60).c_str(), y.substr(s0, 60).c_str());
      }
      ++bad;
      continue;
    }
    ++n;
    if (r.dtype != 0) {
      if (t->nbytes != r.nbytes || std::memcmp(t->data, r.data, r.nbytes) != 0) { std::printf("BYTES %s\n", kv.first.c_str()); ++bad; }
      else ++exact;
      continue;
    }
    const float* a = (const float*)r.data;
    const float* b = (const float*)t->data;
    double mx = 1e-12, d = 0;
    for (int64_t i = 0; i < r.numel(); ++i) {
      mx = std::fmax(mx, std::fabs(a[i]));
      d = std::fmax(d, std::fabs((double)a[i] - b[i]));
    }
    const double rel = d / mx;
    if (rel == 0) ++exact;
    if (rel > worst) { worst = rel; worst_name = kv.first; }
    if (!(rel < 0.02)) { std::printf("VALUE %s rel %.4g\n", kv.first.c_str(), rel); ++bad; }
  }
  for (const auto& kv : gg.all())
    if (!ref.find(kv.first) && kv.second.dtype != 3) std::printf("EXTRA %s\n", kv.first.c_str());
  std::printf("compared %d (of %zu), exact %d, Q8_0 views %d, worst rel %.4g (%s), bad %d\n", n, ref.all().size(), exact,
              q8views, worst, worst_name.c_str(), bad);
  return bad ? 1 : 0;
}

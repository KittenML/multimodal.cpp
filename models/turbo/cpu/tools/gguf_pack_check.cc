// Checks pack_gguf.cc against a make_pack.py pack: every non-T3 tensor of the .vcpack must exist in the GGUF-built
// pack with the same dtype and shape; values bit-exact, or (for tensors the GGUF stores as Q8_0 / F16) within
// quantisation error. T3 is read from the GGUF by the engine itself (q8_panel.h), so t3.* is skipped.
//   g++ -O2 -std=c++17 -I. -Imodels/turbo/cpu/src models/turbo/cpu/tools/gguf_pack_check.cc \
//       models/turbo/cpu/src/pack.cc models/turbo/cpu/src/pack_gguf.cc -o gguf_pack_check
//   ./gguf_pack_check turbo-cpu.vcpack turbo-q8_0-perth.gguf
#include <cmath>
#include <cstdio>
#include <cstring>
#include <string>

#include <vector>

#include "models/turbo/gguf_read.h"
#include "pack.h"

using vc::turbo_cpu::Pack;
using vc::turbo_cpu::Tensor;

int main(int argc, char** argv) {
  if (argc < 3) { std::fprintf(stderr, "usage: gguf_pack_check PACK.vcpack TURBO.gguf\n"); return 2; }
  std::string e1, e2;
  auto a = Pack::open(argv[1], &e1), b = Pack::open(argv[2], &e2);
  if (!a || !b) { std::fprintf(stderr, "open: %s %s\n", e1.c_str(), e2.c_str()); return 2; }
  int n = 0, exact = 0, approx = 0, bad = 0;
  double worst_rel = 0;
  std::string worst;
  for (const char* key : {"t3", "flow", "est", "hift", "perth", "tok"}) {
    // metadata: compare the numbers both sides have (strings like provenance are skipped)
    for (const auto& [k, v] : a->meta(key).o)
      if (v.kind == vc::turbo_cpu::Json::Num && std::fabs(b->meta(key).num(k, -12345) - v.n) > 1e-9) {
        std::printf("META MISMATCH %s.%s %g vs %g\n", key, k.c_str(), v.n, b->meta(key).num(k, -12345));
        ++bad;
      }
  }
  // walk the pack's names through find(): Pack has no iterator, so use the header list the tool is given via names
  FILE* f = std::fopen(argv[1], "rb");
  uint64_t hl = 0;
  if (std::fread(&hl, 8, 1, f) != 1) return 2;
  std::string h(hl, '\0');
  if (std::fread(h.data(), 1, hl, f) != hl) return 2;
  std::fclose(f);
  vc::turbo_cpu::Json hj;
  vc::turbo_cpu::Json::parse(h.data(), h.size(), &hj, nullptr);
  for (const auto& [name, _] : hj.o) {
    if (name == "__metadata__" || name.rfind("t3.", 0) == 0) continue;
    ++n;
    const Tensor* x = a->find(name);
    const Tensor* y = b->find(name);
    if (!y) { std::printf("MISSING %s\n", name.c_str()); ++bad; continue; }
    std::vector<float> yq;  // a Q8_0 linear kept in blocks: compare its dequantised values (d * q, exact)
    Tensor yd;
    if (y->dtype == "Q8_0" && x->dtype == "F32" && x->shape == y->shape) {
      turbo_gguf::Tensor q;
      q.shape = y->shape;
      q.type = 8;
      q.data = y->u8();
      yq = turbo_gguf::dequant(q);
      yd = *y;
      yd.dtype = "F32";
      yd.data = yq.data();
      yd.bytes = yq.size() * 4;
      y = &yd;
    }
    if (x->dtype != y->dtype || x->shape != y->shape) {
      std::printf("SHAPE %s %s/%s %zu/%zu dims\n", name.c_str(), x->dtype.c_str(), y->dtype.c_str(), x->shape.size(), y->shape.size());
      ++bad;
      continue;
    }
    if (x->bytes == y->bytes && std::memcmp(x->data, y->data, x->bytes) == 0) { ++exact; continue; }
    if (x->dtype != "F32") { std::printf("DIFF %s (%s)\n", name.c_str(), x->dtype.c_str()); ++bad; continue; }
    double md = 0, mx = 0;
    for (int64_t i = 0; i < x->numel(); ++i) {
      md = std::max(md, (double)std::fabs(x->f32()[i] - y->f32()[i]));
      mx = std::max(mx, (double)std::fabs(x->f32()[i]));
    }
    const double rel = md / std::max(mx, 1e-30);
    if (rel > worst_rel) { worst_rel = rel; worst = name; }
    if (rel > 1.0 / 127) { std::printf("FAR %s max|d| %.3g rel %.3g\n", name.c_str(), md, rel); ++bad; }
    else ++approx;
  }
  std::printf("{\"tensors\":%d,\"bit_exact\":%d,\"within_q8\":%d,\"bad\":%d,\"worst_rel\":%.3g,\"worst\":\"%s\"}\n", n, exact,
              approx, bad, worst_rel, worst.c_str());
  return bad ? 1 : 0;
}

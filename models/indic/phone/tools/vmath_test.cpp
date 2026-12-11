// vmath_test: the vectorised exp/sigmoid/swish must equal the scalar portable functions bit for bit.
// Sweeps ~2^24 float bit patterns over [-100, 100] plus specials. Prints mismatches (0 expected).
#include <cstdio>
#include <cstring>
#include <vector>
#include "vmath.h"
int main() {
  std::vector<float> xs;
  for (uint32_t u = 0; u < 0xFFFFFFFFu - 255; u += 256) {
    float f; std::memcpy(&f, &u, 4);
    if (f == f && f > -100.f && f < 100.f) xs.push_back(f);
  }
  const float sp[] = {0.f, -0.f, 88.7228317f, 88.72284f, 88.5f, 88.4f, 88.38f, -87.3365402f, -87.34f, -87.3f, 1e-30f, -1e-30f, INFINITY, -INFINITY, NAN};
  for (float f : sp) xs.push_back(f);
  while (xs.size() % 4) xs.push_back(0.5f);
  std::vector<float> a(xs), b(xs.size()), c(xs.size());
  indic_phone::vm::swish(a.data(), (int64_t)a.size());
  long bad_sw = 0, bad_exp = 0;
  for (size_t i = 0; i < xs.size(); ++i) {
    const float r = xs[i] * vc::numerics::sigmoid_f32(xs[i]);
    if (std::memcmp(&r, &a[i], 4) && !(r != r && a[i] != a[i])) ++bad_sw;
  }
  std::vector<float> e(xs);
  indic_phone::vm::exp_sub(e.data(), (int64_t)e.size(), 0.0f);
  for (size_t i = 0; i < xs.size(); ++i) {
    const float r = vc::numerics::exp_f32(xs[i] - 0.0f);
    if (std::memcmp(&r, &e[i], 4) && !(r != r && e[i] != e[i])) { if (bad_exp < 5) std::printf("exp mismatch x=%.9g scalar=%.9g vec=%.9g\n", xs[i], r, e[i]); ++bad_exp; }
  }
  std::printf("{\"n\":%zu,\"swish_mismatch\":%ld,\"exp_mismatch\":%ld}\n", xs.size(), bad_sw, bad_exp);
  return (bad_sw || bad_exp) ? 1 : 0;
}

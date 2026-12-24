// gemm_bf16 against a plain sum over the same BF16 values, at sizes that leave partial tiles and split either way.
#include <cmath>
#include <cstdio>
#include <array>
#include <cstring>
#include <random>
#include <utility>

#include "../models/nemotron_diar/gemm_bf16.h"

static uint16_t to_bf16(float f) {
  uint32_t u;
  std::memcpy(&u, &f, 4);
  return static_cast<uint16_t>((u + 0x7fff + ((u >> 16) & 1)) >> 16);
}
static float from_bf16(uint16_t h) {
  const uint32_t u = static_cast<uint32_t>(h) << 16;
  float f;
  std::memcpy(&f, &u, 4);
  return f;
}

int main() {
#ifdef MM_BF16_TARGET
  if (!mm_diar::bf16_gemm_runs()) return 77;  // needs AVX-512 BF16: skipped
  std::mt19937 rng(1);
  std::uniform_real_distribution<float> u(-1, 1);
  int bad = 0;
  for (const auto [M, K, N, threads] : {std::array{1, 1, 1, 1}, std::array{13, 33, 47, 1}, std::array{50, 512, 96, 3},
                                        std::array{5, 128, 2048, 8}}) {
    // The model calls it with a bias and a residual, with a bias only, and with neither.
    for (const auto [with_bias, with_res] : {std::pair{true, true}, {true, false}, {false, false}}) {
      std::vector<uint16_t> w(N * K);
      std::vector<float> x(M * K), c(M * N), res(M * N), bias(N);
      for (auto& v : w) v = to_bf16(u(rng));
      for (auto* f : {&x, &res, &bias})
        for (auto& v : *f) v = u(rng);
      const auto b = mm_diar::pack_bf16(w.data(), K, N, with_bias ? bias.data() : nullptr);
      for (int t = 0; t < threads; ++t)
        mm_diar::gemm_bf16(x.data(), b, c.data(), M, with_res ? res.data() : nullptr, t, threads);
      for (int m = 0; m < M; ++m)
        for (int n = 0; n < N; ++n) {
          double want = (with_res ? res[m * N + n] : 0) + (with_bias ? bias[n] : 0);
          for (int k = 0; k < K; ++k) want += from_bf16(to_bf16(x[m * K + k])) * from_bf16(w[n * K + k]);
          bad += std::abs(c[m * N + n] - want) > 1e-4 * (1 + std::abs(want));
        }
      std::printf("M %d K %d N %d threads %d bias %d residual %d: %d wrong so far\n", M, K, N, threads, with_bias,
                  with_res, bad);
    }
  }
  return bad != 0;
#else
  return 77;
#endif
}

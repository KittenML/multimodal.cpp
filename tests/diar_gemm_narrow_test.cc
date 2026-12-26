// gemm_narrow against a plain sum over the same weights, at sizes that leave partial tiles and split either way.
#include <array>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <random>
#include <utility>
#include <vector>

#include "../models/nemotron_diar/gemm_narrow.h"

[[maybe_unused]] static float from_bf16(uint16_t h) {  // unused without x86
  const uint32_t u = static_cast<uint32_t>(h) << 16;
  float f;
  std::memcpy(&f, &u, 4);
  return f;
}
// Normal F16 values, which is all that the weights below hold.
[[maybe_unused]] static float from_f16(uint16_t h) {
  const float magnitude = std::ldexp(static_cast<float>(1024 + (h & 0x3ff)), ((h >> 10) & 0x1f) - 25);
  return h & 0x8000 ? -magnitude : magnitude;
}

int main() {
#ifdef MM_AVX2_TARGET
  if (!mm_diar::narrow_gemm_runs()) return 77;  // needs AVX2: skipped
  using mm_diar::Narrow;
  std::mt19937 rng(1);
  std::uniform_real_distribution<float> u(-1, 1);
  int bad = 0;
  for (const Narrow type : {Narrow::kF16, Narrow::kBf16, Narrow::kQ8}) {
    const bool q8 = type == Narrow::kQ8;
    // Q8_0 rows are whole blocks of 32.
    for (const auto [M, K, N, threads] : {std::array{1, 32, 1, 1}, std::array{13, 33, 47, 1}, std::array{50, 512, 96, 3},
                                          std::array{5, 128, 2048, 8}, std::array{301, 192, 8, 16}}) {
      if (q8 && K % 32) continue;
      // The model calls it with a bias and a residual, with a bias only, and with neither.
      for (const auto [with_bias, with_res] : {std::pair{true, true}, {true, false}, {false, false}}) {
        const size_t row = q8 ? K / 32 * 34 : K * 2;
        std::vector<uint8_t> w(row * N);
        std::vector<float> value(static_cast<size_t>(N) * K), x(M * K), c(M * N), res(M * N), bias(N);
        for (int n = 0; n < N; ++n) {
          uint8_t* out = w.data() + n * row;
          for (int k = 0; k < K; ++k) {
            if (q8) {
              uint8_t* block = out + k / 32 * 34;
              const uint16_t d = static_cast<uint16_t>(0x2000 + rng() % 0x400);  // a small positive scale
              if (k % 32 == 0) std::memcpy(block, &d, 2);
              const int8_t q = static_cast<int8_t>(static_cast<int>(rng() % 255) - 127);
              block[2 + k % 32] = static_cast<uint8_t>(q);
              uint16_t scale;
              std::memcpy(&scale, block, 2);
              value[static_cast<size_t>(n) * K + k] = from_f16(scale) * q;
            } else {
              // A sign, an exponent from 2^-8 to 2^-1 and a mantissa.
              const uint16_t h = type == Narrow::kF16
                                     ? static_cast<uint16_t>((rng() & 0x83ff) | ((7 + rng() % 8) << 10))
                                     : static_cast<uint16_t>((rng() & 0x807f) | ((119 + rng() % 8) << 7));
              std::memcpy(out + k * 2, &h, 2);
              value[static_cast<size_t>(n) * K + k] = type == Narrow::kF16 ? from_f16(h) : from_bf16(h);
            }
          }
        }
        for (auto* f : {&x, &res, &bias})
          for (auto& v : *f) v = u(rng);
        const auto b = mm_diar::pack_narrow(type, w.data(), K, N, with_bias ? bias.data() : nullptr);
        for (int t = 0; t < threads; ++t)
          mm_diar::gemm_narrow(x.data(), b, c.data(), M, with_res ? res.data() : nullptr, t, threads);
        for (int m = 0; m < M; ++m)
          for (int n = 0; n < N; ++n) {
            double want = (with_res ? res[m * N + n] : 0) + (with_bias ? bias[n] : 0), size = 0;
            for (int k = 0; k < K; ++k) {
              const double term = static_cast<double>(x[m * K + k]) * value[static_cast<size_t>(n) * K + k];
              want += term;
              size += std::abs(term);
            }
            bad += std::abs(c[m * N + n] - want) > 1e-5 * (1 + size);
          }
        std::printf("type %d M %d K %d N %d threads %d bias %d residual %d: %d wrong so far\n", static_cast<int>(type), M,
                    K, N, threads, with_bias, with_res, bad);
      }
    }
  }
  return bad != 0;
#else
  return 77;
#endif
}

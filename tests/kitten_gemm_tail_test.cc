// The int8 GEMM kernels of the Lite CPU engine with output channel counts that are not a multiple of the vector width.
// Every array has exactly its nominal size, so AddressSanitizer (the cpu-asan preset) reports a read past any of them.
// Scales are powers of two and the other values small integers, so every result is exact and compared with ==.
#include <cstdio>
#include <vector>

#include "backend/cpu/ops_neon.hpp"

namespace {

int failures = 0;

void check(bool ok, const char* what, int M, int K, int N) {
  if (!ok && ++failures <= 10) std::printf("FAIL %s: M=%d K=%d N=%d\n", what, M, K, N);
}

void run(int M, int K, int N) {
  std::vector<int8_t> a(static_cast<size_t>(M) * K), w(static_cast<size_t>(N) * K);
  for (size_t i = 0; i < a.size(); ++i) a[i] = static_cast<int8_t>(static_cast<int>(i * 37 % 255) - 127);
  for (size_t i = 0; i < w.size(); ++i) w[i] = static_cast<int8_t>(static_cast<int>(i * 91 % 255) - 127);
  std::vector<float> w_scales(N), bias(N), req_scales(N), row_scales(M);
  std::vector<int32_t> row_sums(N), expect(static_cast<size_t>(M) * N);
  std::vector<int64_t> eff_bias(N);
  for (int n = 0; n < N; ++n) {
    w_scales[n] = n % 2 ? 0.5f : 0.25f;
    bias[n] = static_cast<float>(n + 1);
    req_scales[n] = n % 3 ? 0.125f : 1.0f;
    eff_bias[n] = 3 * n - 20;
    for (int k = 0; k < K; ++k) row_sums[n] += w[static_cast<size_t>(n) * K + k];
  }
  for (int m = 0; m < M; ++m) {
    row_scales[m] = m % 2 ? 0.125f : 0.5f;
    for (int n = 0; n < N; ++n)
      for (int k = 0; k < K; ++k)
        expect[static_cast<size_t>(m) * N + n] +=
            a[static_cast<size_t>(m) * K + k] * w[static_cast<size_t>(n) * K + k];
  }
  int8_t* packed = pack_weights_sdot(w.data(), N, K);

  // Row sums select the VNNI path where the build has it.
  for (const int32_t* sums : {static_cast<const int32_t*>(nullptr), static_cast<const int32_t*>(row_sums.data())}) {
    std::vector<int32_t> c32(expect.size());
    gemm_int8_int32(a.data(), packed, c32.data(), M, K, N, sums);
    check(c32 == expect, "gemm_int8_int32", M, K, N);

    std::vector<float> out(expect.size());
    gemm_int8(a.data(), packed, eff_bias.data(), nullptr, nullptr, req_scales.data(), 0, out.data(), true, M, K, N,
              false, false, sums);
    bool ok = true;
    for (size_t i = 0; i < out.size(); ++i)
      ok = ok && out[i] == static_cast<float>(expect[i] + eff_bias[i % N]) * req_scales[i % N];
    check(ok, "gemm_int8 float", M, K, N);

    // A conv1d's taps: the first one writes (with or without bias), the later ones add.
    for (const float* b : {static_cast<const float*>(nullptr), static_cast<const float*>(bias.data())}) {
      std::vector<float> c(expect.size());
      for (int tap = 0; tap < 2; ++tap) {
        gemm_int8_dequant_accum(a.data(), packed, c.data(), M, K, N, w_scales.data(), row_scales.data(), b, tap != 0,
                                sums);
        ok = true;
        for (size_t i = 0; i < c.size(); ++i) {
          const float v = static_cast<float>(expect[i]) * w_scales[i % N] * row_scales[i / N];
          ok = ok && c[i] == (tap + 1) * v + (b ? b[i % N] : 0.0f);
        }
        check(ok, tap ? "gemm_int8_dequant_accum, add" : "gemm_int8_dequant_accum", M, K, N);
      }
    }
  }
  free_packed(packed);
}

}  // namespace

int main() {
  for (int N : {1, 3, 7, 8, 9, 13, 16, 17, 31})
    for (int M : {1, 7, 8, 9})
      for (int K : {4, 7, 16}) run(M, K, N);
  if (failures) return std::printf("%d failures\n", failures), 1;
  std::printf("ok\n");
  return 0;
}

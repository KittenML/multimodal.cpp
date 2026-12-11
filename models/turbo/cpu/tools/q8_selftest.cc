// Self-check + bandwidth probe for kernels/cpu/turbo/q8_panel.h.
//   g++ -O3 -mavx2 -mfma -mf16c -pthread -I. models/turbo/cpu/tools/q8_selftest.cc -o q8_selftest && ./q8_selftest [threads]
// 1) Bit-identity: Q8 GEMV / 6-row tiles == FP32 panel kernels on the dequantised matrix (memcmp).
// 2) Throughput: one T3 decode step's matrices (24 x {3d,d,4d,d} x d + head) at batch 1, FP32 vs Q8, N threads.
// 3) Same step with M = 2..6 rows (users decoding together, prefill chunks): previous fixed 6-row tile vs the
//    current dispatch (MR-row template for 1-3 rows), bit-equal.
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <thread>
#include <vector>

#include "kernels/cpu/turbo/q8_panel.h"
#include "models/turbo/gguf_read.h"

using namespace vck::cpu::turbo;

namespace vck::cpu::turbo {
// The previous tile (a0dead1): always 6 rows of FMAs, extra rows alias row 0. Kept here as the A/B reference.
inline void gemm_q8_tile6_fixed6(const int8_t* __restrict Q, const uint16_t* __restrict S, const float* __restrict X,
                          size_t ldx, int K, int mr, float* __restrict Y, size_t ldy) {
  using namespace q8detail;
  __m256 r00 = _mm256_setzero_ps(), r01 = _mm256_setzero_ps();
  __m256 r10 = _mm256_setzero_ps(), r11 = _mm256_setzero_ps();
  __m256 r20 = _mm256_setzero_ps(), r21 = _mm256_setzero_ps();
  __m256 r30 = _mm256_setzero_ps(), r31 = _mm256_setzero_ps();
  __m256 r40 = _mm256_setzero_ps(), r41 = _mm256_setzero_ps();
  __m256 r50 = _mm256_setzero_ps(), r51 = _mm256_setzero_ps();
  const float* x0 = X;
  const float* x1 = X + (mr > 1 ? 1 : 0) * ldx;
  const float* x2 = X + (mr > 2 ? 2 : 0) * ldx;
  const float* x3 = X + (mr > 3 ? 3 : 0) * ldx;
  const float* x4 = X + (mr > 4 ? 4 : 0) * ldx;
  const float* x5 = X + (mr > 5 ? 5 : 0) * ldx;
  for (int kb = 0; kb < K; kb += 32) {
    alignas(32) float d[kNR];
    {
      __m256 lo, hi;
      scales(S + (kb / 32) * kNR, lo, hi);
      _mm256_store_ps(d, lo);
      _mm256_store_ps(d + 8, hi);
    }
    for (int k = kb; k < kb + 32; ++k) {
      const size_t o = static_cast<size_t>(k) * kNR;
      const __m256 w0 = w8(Q + o, _mm256_load_ps(d));
      const __m256 w1 = w8(Q + o + 8, _mm256_load_ps(d + 8));
      __m256 xb = _mm256_broadcast_ss(x0 + k);
      r00 = _mm256_fmadd_ps(xb, w0, r00); r01 = _mm256_fmadd_ps(xb, w1, r01);
      xb = _mm256_broadcast_ss(x1 + k);
      r10 = _mm256_fmadd_ps(xb, w0, r10); r11 = _mm256_fmadd_ps(xb, w1, r11);
      xb = _mm256_broadcast_ss(x2 + k);
      r20 = _mm256_fmadd_ps(xb, w0, r20); r21 = _mm256_fmadd_ps(xb, w1, r21);
      xb = _mm256_broadcast_ss(x3 + k);
      r30 = _mm256_fmadd_ps(xb, w0, r30); r31 = _mm256_fmadd_ps(xb, w1, r31);
      xb = _mm256_broadcast_ss(x4 + k);
      r40 = _mm256_fmadd_ps(xb, w0, r40); r41 = _mm256_fmadd_ps(xb, w1, r41);
      xb = _mm256_broadcast_ss(x5 + k);
      r50 = _mm256_fmadd_ps(xb, w0, r50); r51 = _mm256_fmadd_ps(xb, w1, r51);
    }
  }
  _mm256_storeu_ps(Y, r00); _mm256_storeu_ps(Y + 8, r01);
  if (mr > 1) { _mm256_storeu_ps(Y + ldy, r10); _mm256_storeu_ps(Y + ldy + 8, r11); }
  if (mr > 2) { _mm256_storeu_ps(Y + 2 * ldy, r20); _mm256_storeu_ps(Y + 2 * ldy + 8, r21); }
  if (mr > 3) { _mm256_storeu_ps(Y + 3 * ldy, r30); _mm256_storeu_ps(Y + 3 * ldy + 8, r31); }
  if (mr > 4) { _mm256_storeu_ps(Y + 4 * ldy, r40); _mm256_storeu_ps(Y + 4 * ldy + 8, r41); }
  if (mr > 5) { _mm256_storeu_ps(Y + 5 * ldy, r50); _mm256_storeu_ps(Y + 5 * ldy + 8, r51); }
}

}  // namespace vck::cpu::turbo

struct Mat {
  int N, K, np;
  std::vector<uint8_t> blocks;  // GGUF Q8_0 [N][K]
  int8_t* Q; uint16_t* S; float* P;
};

static void* amalloc(size_t bytes) {
  void* p = nullptr;
  if (posix_memalign(&p, 64, bytes + 64)) std::abort();
  return p;
}

static Mat make(int N, int K, std::mt19937& rng) {
  Mat m{N, K, (N + kNR - 1) / kNR, std::vector<uint8_t>(static_cast<size_t>(N) * K / 32 * 34), nullptr, nullptr, nullptr};
  std::uniform_int_distribution<int> q(-127, 127);
  std::uniform_real_distribution<float> d(1e-4f, 3e-2f);
  for (size_t b = 0; b < m.blocks.size() / 34; ++b) {
    const float f = d(rng);
#if defined(__aarch64__)
    const __fp16 hf = static_cast<__fp16>(f);  // round-to-nearest like _cvtss_sh(f, 0)
    uint16_t h;
    std::memcpy(&h, &hf, 2);
#else
    uint16_t h = _cvtss_sh(f, 0);
#endif
    std::memcpy(&m.blocks[b * 34], &h, 2);
    for (int i = 0; i < 32; ++i) m.blocks[b * 34 + 2 + i] = static_cast<uint8_t>(static_cast<int8_t>(q(rng)));
  }
  m.Q = static_cast<int8_t*>(amalloc(static_cast<size_t>(m.np) * K * kNR));
  m.S = static_cast<uint16_t*>(amalloc(static_cast<size_t>(m.np) * (K / 32) * kNR * 2));
  m.P = static_cast<float*>(amalloc(static_cast<size_t>(m.np) * K * kNR * 4));
  pack_q8_nk(m.blocks.data(), N, K, m.Q, m.S);
  turbo_gguf::Tensor t;
  t.shape = {N, K};
  t.type = 8;
  t.data = m.blocks.data();
  const std::vector<float> w = turbo_gguf::dequant(t);
  pack_nk(w.data(), N, K, m.P);
  return m;
}

int main(int argc, char** argv) {
  const int T = argc > 1 ? std::atoi(argv[1]) : 4;
  std::mt19937 rng(7);
  std::uniform_real_distribution<float> xv(-2.f, 2.f);
  // 1) bit identity (N not a multiple of 16 exercises the padded panel)
  int bad = 0;
  for (auto [N, K] : {std::pair<int, int>{6563, 1024}, {3072, 1024}, {1024, 4096}}) {
    Mat m = make(N, K, rng);
    std::vector<float> X(6 * K);
    for (auto& v : X) v = xv(rng);
    std::vector<float> a(m.np * kNR), b(m.np * kNR);
    gemv_panels(m.P, X.data(), K, m.np, a.data());
    gemv_q8_panels(m.Q, m.S, X.data(), K, m.np, b.data());
    bad += std::memcmp(a.data(), b.data(), a.size() * 4) != 0;
    for (int mr = 1; mr <= 6; ++mr)
      for (int p : {0, m.np - 1}) {
        float ya[6 * kNR], yb[6 * kNR];
        gemm_tile6(m.P + static_cast<size_t>(p) * K * kNR, X.data(), K, K, mr, ya, kNR);
        gemm_q8_tile6(m.Q + static_cast<size_t>(p) * K * kNR, m.S + static_cast<size_t>(p) * (K / 32) * kNR, X.data(), K, K,
                      mr, yb, kNR);
        bad += std::memcmp(ya, yb, sizeof(float) * mr * kNR) != 0;
        // the 6-row tile equals the GEMV for row 0 (batch invariance across kernels)
        bad += std::memcmp(ya, a.data() + p * kNR, sizeof(float) * kNR) != 0;
      }
    std::printf("identity N=%d K=%d: %s\n", N, K, bad ? "MISMATCH" : "ok");
  }
  // 2) throughput: 24 layers + head, batch 1, panels split over T threads (like t3_cpu.cc linear())
  std::vector<Mat> mats;
  for (int l = 0; l < 24; ++l) {
    mats.push_back(make(3072, 1024, rng));
    mats.push_back(make(1024, 1024, rng));
    mats.push_back(make(4096, 1024, rng));
    mats.push_back(make(1024, 4096, rng));
  }
  mats.push_back(make(6563, 1024, rng));
  std::vector<float> x(4096);
  for (auto& v : x) v = xv(rng);
  double fbytes = 0, qbytes = 0;
  for (auto& m : mats) { fbytes += 4.0 * m.np * m.K * kNR; qbytes += (1.0 + 2.0 / 32) * m.np * m.K * kNR; }
  for (int q8 = 0; q8 < 2; ++q8) {
    double best = 1e9;
    for (int rep = 0; rep < 8; ++rep) {
      const auto t0 = std::chrono::steady_clock::now();
      std::vector<std::thread> th;
      for (int t = 0; t < T; ++t)
        th.emplace_back([&, t] {
          std::vector<float> y(8192);
          for (auto& m : mats) {
            const int q = m.np / T, r = m.np % T, pb = t * q + std::min(t, r), pe = pb + q + (t < r);
            if (q8)
              gemv_q8_panels(m.Q + static_cast<size_t>(pb) * m.K * kNR, m.S + static_cast<size_t>(pb) * (m.K / 32) * kNR, x.data(),
                             m.K, pe - pb, y.data());
            else
              gemv_panels(m.P + static_cast<size_t>(pb) * m.K * kNR, x.data(), m.K, pe - pb, y.data());
          }
        });
      for (auto& t : th) t.join();
      best = std::min(best, std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count());
    }
    const double bytes = q8 ? qbytes : fbytes;
    std::printf("%s step: %.2f ms, %.1f GB/s (%.0f MB), threads %d\n", q8 ? "Q8 " : "F32", best * 1e3, bytes / best / 1e9,
                bytes / 1e6, T);
  }
  // 3) M users: per panel one tile call over the M rows (t3_cpu.cc linear() for M <= 6)
  std::vector<float> X(6 * 4096);
  for (auto& v : X) v = xv(rng);
  for (int M = 2; M <= 6; ++M) {
    double best[2] = {1e9, 1e9};
    for (int rep = 0; rep < 8; ++rep)
      for (int v = 0; v < 2; ++v) {  // interleaved: fixed-6 then the current dispatch, 8 times
        const auto t0 = std::chrono::steady_clock::now();
        std::vector<std::thread> th;
        for (int t = 0; t < T; ++t)
          th.emplace_back([&, t, v] {
            float out[6 * kNR];
            for (auto& m : mats) {
              const int q = m.np / T, r = m.np % T, pb = t * q + std::min(t, r), pe = pb + q + (t < r);
              for (int p = pb; p < pe; ++p) {
                const int8_t* Qp = m.Q + static_cast<size_t>(p) * m.K * kNR;
                const uint16_t* Sp = m.S + static_cast<size_t>(p) * (m.K / 32) * kNR;
                if (v == 0) gemm_q8_tile6_fixed6(Qp, Sp, X.data(), m.K, m.K, M, out, kNR);
                else gemm_q8_tile6(Qp, Sp, X.data(), m.K, m.K, M, out, kNR);
              }
            }
          });
        for (auto& t : th) t.join();
        best[v] = std::min(best[v], std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count());
      }
    // bit-equality of the two tiles on one panel of every shape
    for (auto& m : mats) {
      float a[6 * kNR], b[6 * kNR];
      gemm_q8_tile6_fixed6(m.Q, m.S, X.data(), m.K, m.K, M, a, kNR);
      gemm_q8_tile6(m.Q, m.S, X.data(), m.K, m.K, M, b, kNR);
      bad += std::memcmp(a, b, sizeof(float) * M * kNR) != 0;
    }
    std::printf("M=%d step: fixed-6 tile %.2f ms, MR tile %.2f ms (%.1f GB/s), threads %d%s\n", M, best[0] * 1e3, best[1] * 1e3,
                qbytes / best[1] / 1e9, T, bad ? " MISMATCH" : "");
  }
  return bad ? 1 : 0;
}

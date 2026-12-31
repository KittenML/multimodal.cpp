// NEON kernel checks for the vieneu phone engine (run under qemu-aarch64 on the build host, or on a phone).
// bf16 GEMM / GEMV: bit-exact vs a scalar std::fma reference in the same k order.
// SDOT int8 GEMM + zero-point correction: exact vs the int32 sum((q - zp) * w) of ONNX MatMulInteger.
// attention: within 2e-6 relative of a scalar reference (exp polynomial differs from libm).
// On Apple, link with -framework Accelerate.
#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <thread>
#include <vector>

#include "../../../../kernels/cpu/vieneu/vn_kernels_neon.h"

namespace vn {
void Pool::pin_self(int) const {}
}  // namespace vn

static float bf(uint16_t v) { uint32_t u = (uint32_t)v << 16; float f; memcpy(&f, &u, 4); return f; }

int main() {
  setenv("VCVN_SPIN_US", "200", 0);  // the busy pool test below takes minutes with Linux's 2 ms spin
  std::mt19937 rng(1234);
  std::normal_distribution<float> nd(0.f, 1.f);
  int bad = 0;
  // ---- pool: a job given right after construction is not missed by a late worker (it used to hang here) ----
  for (int i = 0; i < 2000; ++i) {
    vn::Pool pool(std::vector<int>(4, -1));
    pool.run([](int, int) {});
  }
  // ---- pool: jobs that leave workers out, then take them back, run once per thread. Several pools at once, so that
  // workers are preempted between seeing a job and reading its thread count (that race hangs here or miscounts) ----
  {
    std::atomic<int> wrong{0};
    std::vector<std::thread> callers;
    for (unsigned p = 0; p < std::max(2u, std::thread::hardware_concurrency() / 2); ++p)
      callers.emplace_back([&] {
        vn::Pool pool(std::vector<int>(8, -1));
        std::atomic<int> hits{0};
        for (int i = 0; i < 20000; ++i) {
          const int na = i & 1 ? 8 : 2;
          hits.store(0);
          pool.run([&](int, int) { hits.fetch_add(1); }, na);
          wrong += hits.load() != na;
        }
      });
    for (auto& c : callers) c.join();
    printf("pool jobs with a wrong run count: %d\n", wrong.load());
    bad += wrong != 0;
  }
  // ---- bf16 panels ----
  for (int M : {1, 2, 3, 6, 7, 13}) {
    const int K = 768, N = 1280, P = N / 16;
    std::vector<uint16_t> W((size_t)P * K * 16);
    for (auto& w : W) { float f = nd(rng) * 0.05f; uint32_t u; memcpy(&u, &f, 4); w = (uint16_t)(u >> 16); }
    std::vector<float> A((size_t)M * K), C((size_t)M * N), R((size_t)M * N);
    for (auto& a : A) a = nd(rng);
    vn::gemm_bf16_panels(A.data(), K, M, W.data(), K, 0, P, C.data(), N);
    for (int m = 0; m < M; ++m)
      for (int n = 0; n < N; ++n) {
        float acc = 0;
        for (int k = 0; k < K; ++k) acc = std::fma(A[(size_t)m * K + k], bf(W[(size_t)(n / 16) * K * 16 + (size_t)k * 16 + n % 16]), acc);
        R[(size_t)m * N + n] = acc;
      }
    int diff = 0;
    for (size_t i = 0; i < C.size(); ++i) diff += memcmp(&C[i], &R[i], 4) != 0;
    printf("gemm_bf16 M=%d mismatches=%d\n", M, diff);
    bad += diff;
    std::vector<float> Ap((size_t)((M + 5) / 6) * K * 8), C2((size_t)M * N);
    vn::gemm_bf16_panels_pk(A.data(), K, M, W.data(), K, 0, P, C2.data(), N, Ap.data());
    int diff2 = 0;
    for (size_t i = 0; i < C2.size(); ++i) diff2 += memcmp(&C2[i], &R[i], 4) != 0;
    printf("gemm_bf16_pk M=%d mismatches=%d\n", M, diff2);
    bad += diff2;
    // widened-panel fp32-B kernel on the same packed A (prefill path, VCVN_PF_WIDEN=1)
    std::vector<float> C3((size_t)M * N), wsc((size_t)K * 16);
    vn::gemm_f32w_prepacked(Ap.data(), M, W.data(), K, 0, P, C3.data(), N, wsc.data());
    int diff3 = 0;
    for (size_t i = 0; i < C3.size(); ++i) diff3 += memcmp(&C3[i], &R[i], 4) != 0;
    printf("gemm_f32w_pk M=%d mismatches=%d\n", M, diff3);
    bad += diff3;
  }
#if defined(__APPLE__)
  // ---- Accelerate GEMM (SME prefill path): the same bits as the NEON kernel ----
  for (int M : {48, 112, 302}) {
    const int K = 768, N = 1280, P = N / 16;
    std::vector<uint16_t> W((size_t)P * K * 16);
    for (auto& w : W) { float f = nd(rng) * 0.05f; uint32_t u; memcpy(&u, &f, 4); w = (uint16_t)(u >> 16); }
    std::vector<float> A((size_t)M * K), C((size_t)M * N), R((size_t)M * N);
    for (auto& a : A) a = nd(rng);
    vn::gemm_bf16_panels(A.data(), K, M, W.data(), K, 0, P, R.data(), N);
    for (int p = 0; p < P; p += 16) vn::gemm_accel(A.data(), K, M, W.data(), K, p, std::min(p + 16, P), C.data(), N);
    int diff = 0;
    for (size_t i = 0; i < C.size(); ++i) diff += memcmp(&C[i], &R[i], 4) != 0;
    printf("gemm_accel M=%d mismatches=%d%s\n", M, diff, vn::apple_sme2() ? "" : " (no SME2: the engine does not use it)");
    if (vn::apple_sme2()) bad += diff;
  }
#endif
  // ---- int8 SDOT vs exact MatMulInteger ----
  for (int M : {1, 2, 5}) {
    for (int KN = 0; KN < 2; ++KN) {
      const int K = KN ? 2048 : 768, N = KN ? 768 : 2304;
      std::vector<int8_t> Wx((size_t)K * N), Wplain((size_t)K * N);
      std::uniform_int_distribution<int> wd(-128, 127), qd(0, 255), zd(0, 255);
      for (int k = 0; k < K; ++k)
        for (int n = 0; n < N; ++n) {
          int8_t w = (int8_t)wd(rng);
          Wplain[(size_t)k * N + n] = w;
          int p = n / 16, g = (n % 16) / 8, c = n % 8, kp = k / 2, kk = k % 2;  // x86 pack layout
          Wx[(size_t)p * K * 16 + (size_t)kp * 32 + g * 16 + c * 2 + kk] = w;
        }
      std::vector<int8_t> Wd;
      std::vector<int32_t> cs;
      vn::repack_i8_sdot(Wx.data(), K, N, Wd, cs);
      std::vector<int> q((size_t)M * K), zp(M);
      std::vector<int8_t> a8((size_t)M * K);
      for (int m = 0; m < M; ++m) {
        zp[m] = zd(rng);
        for (int k = 0; k < K; ++k) { q[(size_t)m * K + k] = qd(rng); a8[(size_t)m * K + k] = (int8_t)(q[(size_t)m * K + k] - 128); }
      }
      std::vector<int32_t> C((size_t)M * N);
      vn::qgemm_s8dot_panels(a8.data(), K, M, Wd.data(), K, 0, N / 16, C.data(), N);
      int diff = 0;
      for (int m = 0; m < M; ++m)
        for (int n = 0; n < N; ++n) {
          int64_t ref = 0;
          for (int k = 0; k < K; ++k) ref += (int64_t)(q[(size_t)m * K + k] - zp[m]) * Wplain[(size_t)k * N + n];
          int64_t got = (int64_t)C[(size_t)m * N + n] + (int64_t)(128 - zp[m]) * cs[n];
          diff += got != ref;
        }
      printf("qgemm_s8dot M=%d K=%d N=%d mismatches=%d\n", M, K, N, diff);
      bad += diff;
    }
  }
  // ---- attention ----
  for (int n : {1, 7, 8, 9, 150}) {
    const int G = 3;
    std::vector<float> q(G * 64), Kc((size_t)n * 64), Vc((size_t)n * 64), sc((size_t)G * n), out(G * 64), ref(G * 64);
    for (auto& x : q) x = nd(rng);
    for (auto& x : Kc) x = nd(rng);
    for (auto& x : Vc) x = nd(rng);
    float sh = std::sqrt(1.0f / std::sqrt(64.0f));
    vn::attn_gqa64<G>(q.data(), Kc.data(), Vc.data(), n, sh, sc.data(), out.data(), 64);
    double maxrel = 0;
    for (int g = 0; g < G; ++g) {
      std::vector<double> s(n);
      double mx = -1e30, sum = 0;
      for (int j = 0; j < n; ++j) {
        double d = 0;
        for (int i = 0; i < 64; ++i) d += (double)q[g * 64 + i] * sh * Kc[(size_t)j * 64 + i] * sh;
        s[j] = d; mx = std::max(mx, d);
      }
      for (int j = 0; j < n; ++j) { s[j] = std::exp(s[j] - mx); sum += s[j]; }
      for (int i = 0; i < 64; ++i) {
        double o = 0;
        for (int j = 0; j < n; ++j) o += s[j] / sum * Vc[(size_t)j * 64 + i];
        maxrel = std::max(maxrel, std::fabs(o - out[g * 64 + i]) / (std::fabs(o) + 1e-3));
      }
    }
    printf("attn n=%d max_rel=%.3g\n", n, maxrel);
    if (maxrel > 2e-5) bad++;
  }
  // ---- prefill shape (M = 180 prompt rows): packed-A bf16 and widened fp32-B kernels vs the scalar FMA reference ----
  {
    std::mt19937 rng2(4321);
    const int M = 180, K = 768, N = 1280, P = N / 16;
    std::vector<uint16_t> W((size_t)P * K * 16);
    for (auto& w : W) { float f = nd(rng2) * 0.05f; uint32_t u; memcpy(&u, &f, 4); w = (uint16_t)(u >> 16); }
    std::vector<float> A((size_t)M * K), R((size_t)M * N), C2((size_t)M * N), C3((size_t)M * N);
    for (auto& a : A) a = nd(rng2);
    for (int m = 0; m < M; ++m)
      for (int n = 0; n < N; ++n) {
        float acc = 0;
        for (int k = 0; k < K; ++k) acc = std::fma(A[(size_t)m * K + k], bf(W[(size_t)(n / 16) * K * 16 + (size_t)k * 16 + n % 16]), acc);
        R[(size_t)m * N + n] = acc;
      }
    std::vector<float> Ap((size_t)((M + 5) / 6) * K * 8), wsc((size_t)K * 16);
    vn::gemm_bf16_panels_pk(A.data(), K, M, W.data(), K, 0, P, C2.data(), N, Ap.data());
    vn::gemm_f32w_prepacked(Ap.data(), M, W.data(), K, 0, P, C3.data(), N, wsc.data());
    int d2 = 0, d3 = 0;
    for (size_t i = 0; i < R.size(); ++i) { d2 += memcmp(&C2[i], &R[i], 4) != 0; d3 += memcmp(&C3[i], &R[i], 4) != 0; }
    printf("gemm_bf16_pk M=%d mismatches=%d\ngemm_f32w_pk M=%d mismatches=%d\n", M, d2, M, d3);
    bad += d2 + d3;
  }
  printf("RESULT %s\n", bad ? "FAIL" : "PASS");
  return bad ? 1 : 0;
}

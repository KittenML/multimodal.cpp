// gemm_bench: correctness + GFLOP/s of the whisper CPU GEMM / attention kernels on encoder shapes.
//   gemm_bench <cpus e.g. 0,1,2,3,4> [reps]
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <random>
#include <sstream>
#include <string>
#include <vector>
#include <immintrin.h>

#include "mm_kernels.h"

using namespace vcw_cpu;

static double now_s() { return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count(); }

int main(int argc, char** argv) {
  std::vector<int> cpus;
  {
    std::stringstream ss(argc > 1 ? argv[1] : "0");
    std::string t;
    while (std::getline(ss, t, ',')) cpus.push_back(std::stoi(t));
  }
  int reps = argc > 2 ? atoi(argv[2]) : 5;
  if (const char* v = getenv("VCW_KC")) gemm_tune().kc = atoi(v);
  if (const char* v = getenv("VCW_MC")) gemm_tune().mc = atoi(v);
  if (const char* v = getenv("VCW_GEMM_NOPACK")) gemm_tune().nopack = atoi(v);
  if (const char* v = getenv("VCW_ATTN_QB")) attn_qb() = atoi(v);
  if (const char* v = getenv("VCW_ATTN_IMPL")) attn_impl() = atoi(v);
  ThreadPool tp(cpus);
  tp.pin_caller();
  GemmScratch gs;
  std::mt19937 rng(1);
  std::normal_distribution<float> nd(0.f, 1.f);
  // math accuracy
  {
    double max_gelu = 0, max_exp_rel = 0;
    std::vector<float> xs(200001), g(200001), ex(200001);
    for (int i = 0; i <= 200000; ++i) xs[i] = -10.f + 20.f * i / 200000.f;
    g = xs; gelu_inplace(g.data(), (int)g.size());
    for (int i = 0; i <= 200000; ++i) max_gelu = std::max(max_gelu, (double)std::fabs(g[i] - gelu_ref(xs[i])));
    for (int i = 0; i <= 200000; ++i) ex[i] = -80.f + 80.f * i / 200000.f;
    std::vector<float> e2 = ex; exp_inplace(e2.data(), (int)e2.size());
    for (int i = 0; i <= 200000; ++i) max_exp_rel = std::max(max_exp_rel, std::fabs(e2[i] / std::exp((double)ex[i]) - 1.0));
    printf("{\"check\":\"math\",\"gelu_max_abs_err_vs_erf\":%.3g,\"exp_max_rel_err\":%.3g}\n", max_gelu, max_exp_rel);
  }
  {  // FMA peak at the current clock: 12 independent register FMA chains per thread, no memory traffic
    const long iters = 20000000;
    double best = 1e9;
    for (int r = 0; r < 3; ++r) {
      double t0 = now_s();
      tp.run([&](int t, int n) {
        __m256 c[12];
        for (int i = 0; i < 12; ++i) c[i] = _mm256_set1_ps(1.0f + t + i);
        const __m256 x = _mm256_set1_ps(0.9999999f), y = _mm256_set1_ps(1e-7f);
        for (long k = 0; k < iters; ++k)
          for (int i = 0; i < 12; ++i) c[i] = _mm256_fmadd_ps(c[i], x, y);
        float s = 0;
        for (int i = 0; i < 12; ++i) s += _mm256_cvtss_f32(c[i]);
        if (s == 12345.f) printf("x");
      });
      best = std::min(best, now_s() - t0);
    }
    printf("{\"check\":\"fma_peak\",\"threads\":%d,\"gflops\":%.1f}\n", tp.size(), 12.0 * 16 * iters * tp.size() / best / 1e9);
  }
  struct Shape { const char* name; int M, N, K; Epi epi; };
  std::vector<Shape> shapes = {{"qkv", 1500, 3840, 1280, EPI_NONE}, {"out", 1500, 1280, 1280, EPI_RESID},
                               {"fc1", 1500, 5120, 1280, EPI_GELU}, {"fc2", 1500, 1280, 5120, EPI_RESID},
                               {"conv2", 1500, 1280, 3840, EPI_GELU}, {"dec_qkv_m5", 5, 3840, 1280, EPI_NONE},
                               {"dec_logits_m5", 5, 51866, 1280, EPI_NONE}};
  for (auto& s : shapes) {
    std::vector<uint16_t> W((size_t)s.N * s.K), b(s.N);
    for (auto& w : W) w = _cvtss_sh(nd(rng) * 0.03f, 0);
    for (auto& x : b) x = _cvtss_sh(nd(rng) * 0.1f, 0);
    PackedW pw;
    pack_weight(pw, W.data(), s.N, s.K, b.data());
    ABuf<float> A((size_t)s.M * s.K), C((size_t)s.M * s.N), C0((size_t)s.M * s.N);
    for (size_t i = 0; i < (size_t)s.M * s.K; ++i) A[i] = nd(rng);
    for (size_t i = 0; i < (size_t)s.M * s.N; ++i) C0[i] = nd(rng);
    // correctness on sampled entries
    for (size_t i = 0; i < (size_t)s.M * s.N; ++i) C[i] = C0[i];
    gemm(tp, gs, A.data(), s.K, s.M, pw, C.data(), s.N, s.epi);
    double maxrel = 0;
    std::uniform_int_distribution<int> rm(0, s.M - 1), rn(0, s.N - 1);
    for (int t = 0; t < 2000; ++t) {
      int m = rm(rng), n = rn(rng);
      double acc = 0, mag = 0;
      for (int k = 0; k < s.K; ++k) {
        double p = (double)A[(size_t)m * s.K + k] * (double)_cvtsh_ss(W[(size_t)n * s.K + k]);
        acc += p; mag += std::fabs(p);
      }
      acc += _cvtsh_ss(b[n]);
      if (s.epi == EPI_GELU) acc = 0.5 * acc * (1 + std::erf(acc / std::sqrt(2.0)));
      if (s.epi == EPI_RESID) acc += C0[(size_t)m * s.N + n];
      double err = std::fabs(acc - C[(size_t)m * s.N + n]) / (mag + 1e-6);
      maxrel = std::max(maxrel, err);
    }
    double best = 1e9;
    for (int r = 0; r < reps; ++r) {
      double t0 = now_s();
      gemm(tp, gs, A.data(), s.K, s.M, pw, C.data(), s.N, s.epi);
      best = std::min(best, now_s() - t0);
    }
    double gf = 2.0 * s.M * s.N * s.K / best / 1e9;
    printf("{\"shape\":\"%s\",\"M\":%d,\"N\":%d,\"K\":%d,\"threads\":%d,\"best_ms\":%.3f,\"gflops\":%.1f,\"max_err_rel_to_abs_sum\":%.3g}\n",
           s.name, s.M, s.N, s.K, tp.size(), best * 1e3, gf, maxrel);
    fflush(stdout);
  }
  // encoder attention
  {
    const int T = 1500, D = 1280, H = 20;
    ABuf<float> qkv((size_t)T * 3 * D), out((size_t)T * D);
    for (size_t i = 0; i < (size_t)T * 3 * D; ++i) qkv[i] = nd(rng);
    AttnScratch as;
    encoder_attention(tp, as, qkv.data(), T, D, H, out.data());
    // reference for a few (q, h)
    double maxerr = 0;
    for (int t = 0; t < 40; ++t) {
      int q = (t * 37) % T, h = t % H;
      std::vector<double> sc(T);
      double mx = -1e300;
      for (int j = 0; j < T; ++j) {
        double s = 0;
        for (int d = 0; d < 64; ++d) s += (double)qkv[(size_t)q * 3 * D + h * 64 + d] * qkv[(size_t)j * 3 * D + D + h * 64 + d];
        sc[j] = s * 0.125; mx = std::max(mx, sc[j]);
      }
      double sum = 0;
      for (int j = 0; j < T; ++j) { sc[j] = std::exp(sc[j] - mx); sum += sc[j]; }
      for (int d = 0; d < 64; ++d) {
        double o = 0;
        for (int j = 0; j < T; ++j) o += sc[j] / sum * qkv[(size_t)j * 3 * D + 2 * D + h * 64 + d];
        maxerr = std::max(maxerr, std::fabs(o - out[(size_t)q * D + h * 64 + d]));
      }
    }
    double best = 1e9;
    for (int r = 0; r < reps; ++r) {
      double t0 = now_s();
      encoder_attention(tp, as, qkv.data(), T, D, H, out.data());
      best = std::min(best, now_s() - t0);
    }
    attn_phase_enable(true);
    encoder_attention(tp, as, qkv.data(), T, D, H, out.data());
    unsigned long long ph[4];
    attn_phase_read(ph);
    attn_phase_enable(false);
    double tot = (double)(ph[0] + ph[1] + ph[2] + ph[3]);
    printf("{\"attn_phase_share\":{\"packq\":%.3f,\"qk\":%.3f,\"softmax\":%.3f,\"pv\":%.3f},\"attn_cycles_per_thread_ms_at_tsc\":%.2f}\n",
           ph[0] / tot, ph[1] / tot, ph[2] / tot, ph[3] / tot, tot / tp.size() / 3.6e6);
    double gf = 4.0 * T * T * 64 * H / best / 1e9;
    printf("{\"shape\":\"enc_attn\",\"T\":%d,\"threads\":%d,\"best_ms\":%.3f,\"gflops\":%.1f,\"max_abs_err\":%.3g}\n", T, tp.size(),
           best * 1e3, gf, maxerr);
  }
  return 0;
}

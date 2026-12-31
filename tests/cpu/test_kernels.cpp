// Correctness tests for the CPU kernel library and numerics kit.
//   * GEMM / conv1d vs the scalar executable spec: bit-identical (memcmp), incl. tails, epilogues,
//     prologues, padding and dilation; max relative error vs an fp64 reference is reported.
//   * Thread-count invariance: outputs for 1..6 threads (and both placements) are bit-identical.
//   * Philox4x32-10 vs the Random123 known-answer vectors.
//   * PCG64: `mm_cpu_tests pcg <seed> <n>` prints values for scripts/check_pcg64.py (numpy compare).
#include <algorithm>
#include <atomic>
#include <chrono>
#include <cinttypes>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <thread>
#include <vector>
#if defined(_WIN32)
#define NOMINMAX
#define WIN32_LEAN_AND_MEAN
#include <windows.h>
#else
#include <sys/resource.h>
#endif

#include "vc/cpu/kernels.h"
#include "vc/cpu/lstm.h"
#include "vc/numerics/portable_math.h"
#include "vc/numerics/pcg64.h"
#include "vc/numerics/philox.h"
#include "vc/numerics/reduce.h"

using namespace vc::cpu;
using vc::platform::Isa;
using vc::platform::PoolOptions;
using vc::platform::ThreadPool;

static int g_fail = 0;
#define CHECK(cond, ...)                         \
  do {                                           \
    if (!(cond)) {                               \
      std::printf("FAIL %s:%d ", __FILE__, __LINE__); \
      std::printf(__VA_ARGS__);                  \
      std::printf("\n");                         \
      ++g_fail;                                  \
    }                                            \
  } while (0)

static float hval(uint64_t i, uint32_t seed) {  // deterministic input in [-0.5, 0.5)
  const uint32_t v = uint32_t(i * 2654435761u + seed * 40503u + (i >> 32) * 97u);
  const uint32_t h = (v ^ (v >> 15)) * 2246822519u;
  return float((h ^ (h >> 13)) >> 8) * (1.0f / 16777216.0f) - 0.5f;
}
static std::vector<float> make(size_t n, uint32_t seed) {
  std::vector<float> v(n);
  for (size_t i = 0; i < n; ++i) v[i] = hval(i, seed);
  return v;
}

static void test_gemm(Isa isa) {
  struct S { int M, N, K; };
  const S shapes[] = {{1, 1, 1}, {5, 17, 7}, {6, 16, 256}, {7, 33, 257}, {13, 768, 768}, {115, 2048, 768},
                      {115, 768, 2048}, {64, 1024, 256}, {3, 2560, 640}};
  const bool quick = std::getenv("MM_TEST_QUICK") != nullptr;
  for (const S& s : shapes) {
    if (quick && double(s.M) * s.N * s.K > 2e7) continue;
    for (int act = 0; act < 3; ++act) {
      const auto A = make(size_t(s.M) * s.K, 1), B = make(size_t(s.K) * s.N, 2), bias = make(s.N, 3),
                 R = make(size_t(s.M) * s.N, 4);
      Epilogue ep;
      ep.bias = act > 0 ? bias.data() : nullptr;
      ep.residual = act == 2 ? R.data() : nullptr;
      ep.ld_residual = s.N;
      ep.act = Act(act);
      std::vector<float> ref(size_t(s.M) * s.N), out(size_t(s.M) * s.N, 7.0f);
      gemm_ref(A.data(), s.K, B.data(), s.N, ref.data(), s.N, s.M, s.N, s.K, ep);
      const PackedB pb = pack_b(B.data(), s.K, s.N, s.N, false);
      gemm(A.data(), s.K, pb, out.data(), s.N, s.M, ep, nullptr, isa);
      CHECK(!std::memcmp(ref.data(), out.data(), out.size() * 4), "gemm %s M=%d N=%d K=%d act=%d not bit-exact vs ref",
            vc::platform::isa_name(isa), s.M, s.N, s.K, act);
      // fp64 error (no epilogue case)
      if (act == 0) {
        double max_rel = 0;
        for (int m = 0; m < s.M; ++m)
          for (int n = 0; n < s.N; ++n) {
            double acc = 0, mag = 0;
            for (int k = 0; k < s.K; ++k) {
              acc += double(A[size_t(m) * s.K + k]) * B[size_t(k) * s.N + n];
              mag += std::fabs(double(A[size_t(m) * s.K + k]) * B[size_t(k) * s.N + n]);
            }
            max_rel = std::fmax(max_rel, std::fabs(out[size_t(m) * s.N + n] - acc) / (mag + 1e-30));
          }
        CHECK(max_rel < 1e-5, "gemm fp64 err %g", max_rel);
        if (s.M == 115 && s.N == 2048) std::printf("gemm M=115 N=2048 K=768 max |err|/sum|terms| vs fp64 = %.3g\n", max_rel);
      }
      // threads 1..6, and the B-as-[N][K] packing path
      std::vector<float> t_out(out.size());
      std::vector<float> Bt(size_t(s.N) * s.K);
      for (int k = 0; k < s.K; ++k)
        for (int n = 0; n < s.N; ++n) Bt[size_t(n) * s.K + k] = B[size_t(k) * s.N + n];
      const PackedB pbt = pack_b(Bt.data(), s.K, s.N, s.K, true);
      // 12-wide panels (the NEON 8x12 tile; a portable twin on x86) and 16-wide panels, both layouts.
      const PackedB p12 = pack_b_nr(B.data(), s.K, s.N, s.N, false, 12), p16 = pack_b_nr(Bt.data(), s.K, s.N, s.K, true, 16);
      for (int th = 1; th <= 6; ++th) {
        PoolOptions o;
        o.n_threads = th;
        o.pin_caller = false;
        ThreadPool pool(o);
        const PackedB* variants[4] = {&pb, &pbt, &p12, &p16};
        for (int v = 0; v < 4; ++v) {
          std::fill(t_out.begin(), t_out.end(), -3.0f);
          gemm(A.data(), s.K, *variants[v], t_out.data(), s.N, s.M, ep, &pool, isa);
          CHECK(!std::memcmp(ref.data(), t_out.data(), out.size() * 4), "gemm threads=%d nr=%d not invariant (M=%d N=%d K=%d)",
                th, variants[v]->nr, s.M, s.N, s.K);
        }
      }
    }
  }
}

static void test_conv(Isa isa, int only_variant) {  // one of the 4 prologue/epilogue variants, or -1 for all
  struct S { int ci, co, k, d, pl, pr; int64_t t_in; };
  const S shapes[] = {{1, 1, 1, 1, 0, 0, 1},       {3, 5, 3, 1, 1, 1, 30},      {24, 24, 7, 12, 36, 36, 500},
                      {24, 48, 11, 1, 5, 5, 257},  {128, 128, 11, 5, 25, 25, 1000}, {256, 256, 3, 3, 3, 3, 777},
                      {192, 192, 7, 1, 3, 3, 400}, {70, 9, 5, 2, 0, 0, 64},     {256, 256, 7, 1, 3, 3, 131}};
  const bool quick = std::getenv("MM_TEST_QUICK") != nullptr;
  for (const S& s : shapes) {
    if (quick && double(s.ci) * s.co * s.k * double(s.t_in) > 3e7) continue;
    Conv1dShape cs;
    cs.c_in = s.ci; cs.c_out = s.co; cs.k = s.k; cs.dilation = s.d; cs.pad_left = s.pl; cs.pad_right = s.pr;
    const int64_t T = cs.t_out(s.t_in);
    const int64_t ldx = s.t_in + 3, ldy = T + 5;
    const auto x = make(size_t(s.ci) * ldx, 11), w = make(size_t(s.co) * s.ci * s.k, 12), bias = make(s.co, 13),
               res = make(size_t(s.co) * ldy, 14), scale = make(s.ci, 15), shift = make(s.ci, 16);
    std::vector<float> alpha(s.ci);
    for (int c = 0; c < s.ci; ++c) alpha[c] = 0.5f + std::fabs(scale[c]);
    for (int variant = 0; variant < 4; ++variant) {
      if (only_variant >= 0 && variant != only_variant) continue;
      Prologue pro;
      Epilogue ep;
      if (variant >= 1) { ep.bias = bias.data(); ep.act = Act::kLeakyRelu; ep.slope = 0.1f; }
      if (variant >= 2) { ep.residual = res.data(); ep.ld_residual = ldy; pro.scale = scale.data(); pro.shift = shift.data(); pro.act = PreAct::kLeakyRelu; }
      if (variant == 3) { pro.act = PreAct::kSnake; pro.alpha = alpha.data(); }
      std::vector<float> ref(size_t(s.co) * ldy, 0.0f), out(size_t(s.co) * ldy, 0.0f);
      conv1d_ref(w.data(), cs, x.data(), ldx, s.t_in, ref.data(), ldy, pro, ep);
      const PackedConv1d pw = pack_conv1d(w.data(), cs, kConvLayoutAll);
      // the other algo-2 channel width (NEON 12 <-> 8; x86 16 -> 12 runs the portable tile)
      const int w_alt = 12;  // default widths: NEON 8 (10x8), AVX2 16 (6x16); 12 = NEON 8x12/7x12 (portable tile on x86)
      const PackedConv1d pw_alt = pack_conv1d(w.data(), cs, kConvLayoutCoLanes, vc::platform::best_isa(), w_alt);
      conv1d(pw, x.data(), ldx, s.t_in, out.data(), ldy, pro, ep, nullptr, isa);
      bool same = true;
      for (int co = 0; co < s.co && same; ++co) same = !std::memcmp(&ref[size_t(co) * ldy], &out[size_t(co) * ldy], T * 4);
      CHECK(same, "conv %s ci=%d co=%d k=%d d=%d T=%lld variant=%d not bit-exact vs ref", vc::platform::isa_name(isa), s.ci,
            s.co, s.k, s.d, (long long)T, variant);
      // padding columns of y beyond T must be untouched
      bool untouched = true;
      for (int co = 0; co < s.co; ++co)
        for (int64_t t = T; t < ldy; ++t) untouched &= out[size_t(co) * ldy + t] == 0.0f;
      CHECK(untouched, "conv wrote past t_out");
      if (variant == 0) {
        double max_rel = 0;
        for (int co = 0; co < s.co; ++co)
          for (int64_t t = 0; t < T; t += 7) {
            double acc = 0, mag = 0;
            for (int ci = 0; ci < s.ci; ++ci)
              for (int k = 0; k < s.k; ++k) {
                const int64_t src = t + int64_t(k) * s.d - s.pl;
                if (src < 0 || src >= s.t_in) continue;
                const double p = double(w[(size_t(co) * s.ci + ci) * s.k + k]) * x[size_t(ci) * ldx + src];
                acc += p;
                mag += std::fabs(p);
              }
            max_rel = std::fmax(max_rel, std::fabs(out[size_t(co) * ldy + t] - acc) / (mag + 1e-30));
          }
        CHECK(max_rel < 1e-5, "conv fp64 err %g", max_rel);
      }
      for (int th = 1; th <= 6; ++th) {
        for (int tiling = 0; tiling < 11; ++tiling) {
          PoolOptions o;
          o.n_threads = th;
          o.pin_caller = false;
          ThreadPool pool(o);
          Conv1dTiling tl;
          if (tiling) { tl.t_block = 48; tl.ci_block = 32; tl.co_group = 8; }
          if (tiling == 2) { tl.t_block = 96; tl.ci_block = 64; tl.co_group = 16; tl.order = 1; }
          if (tiling == 3) { tl = Conv1dTiling{}; tl.algo = 1; }
          if (tiling == 4) { tl = Conv1dTiling{}; tl.algo = 1; tl.t_block = 48; tl.co_group = 12; }
          // algo 2 (co-in-lanes): default tile, small ci blocks (exact partial sums), small t/co groups
          if (tiling == 5) { tl = Conv1dTiling{}; tl.algo = 2; }
          if (tiling == 6) { tl = Conv1dTiling{}; tl.algo = 2; tl.ci_block = 16; tl.t_block = 40; }
          if (tiling == 7) { tl = Conv1dTiling{}; tl.algo = 2; tl.ci_block = 7; tl.co_group = 16; tl.t_block = 13; }
          // the alternative width with every row count the ISA accepts
          if (tiling >= 8) { tl = Conv1dTiling{}; tl.algo = 2; tl.ci_block = tiling == 9 ? 32 : 0; }
          if (tiling >= 8 && w_alt == 8) tl.rows = tiling == 8 ? 8 : tiling == 9 ? 10 : 12;
          if (tiling >= 8 && w_alt == 12) tl.rows = tiling == 8 ? 8 : tiling == 9 ? 7 : 8;
          if (tiling == 5 && vc::platform::best_isa() == Isa::kNeon && th == 3) tl.rows = 8;   // NEON 8x8
          if (tiling == 5 && vc::platform::best_isa() == Isa::kNeon && th == 4) tl.rows = 12;  // NEON 12x8
          std::vector<float> t_out(out.size(), 0.0f);
          conv1d(tiling >= 8 ? pw_alt : pw, x.data(), ldx, s.t_in, t_out.data(), ldy, pro, ep, &pool, isa, tl);
          CHECK(!std::memcmp(t_out.data(), out.data(), out.size() * 4), "conv threads=%d tiling=%d not invariant (ci=%d k=%d)",
                th, tiling, s.ci, s.k);
        }
      }
    }
  }
}

static void test_portable_math() {
  // max error in ulp vs double libm over a dense sweep
  double worst_exp = 0, worst_tanh = 0;
  const int n_sweep = std::getenv("MM_TEST_QUICK") ? 200000 : 2000000;
  for (int i = -n_sweep; i <= n_sweep; ++i) {
    const float x = float(i) * 4.3e-5f;  // [-86, 86]
    const double e = std::exp(double(x));
    const float v = vc::numerics::exp_f32(x);
    const double ulp = std::ldexp(1.0, std::ilogb(e) - 23);
    worst_exp = std::fmax(worst_exp, std::fabs(v - e) / ulp);
    const float xt = float(i) * 5e-6f;   // [-10, 10]
    const double th = std::tanh(double(xt));
    const float vt = vc::numerics::tanh_f32(xt);
    if (th != 0) worst_tanh = std::fmax(worst_tanh, std::fabs(vt - th) / std::ldexp(1.0, std::ilogb(th) - 23));
  }
  std::printf("portable exp_f32 max err %.2f ulp, tanh_f32 max err %.2f ulp\n", worst_exp, worst_tanh);
  CHECK(worst_exp < 4 && worst_tanh < 4, "portable math accuracy");
}

static void test_lstm(Isa isa) {
  const int In = 640, H = 256, T = std::getenv("MM_TEST_QUICK") ? 9 : 37;
  const auto x = make(size_t(T) * In, 31), wih = make(size_t(4 * H) * In, 32), whh = make(size_t(4 * H) * H, 33),
             bih = make(4 * H, 34), bhh = make(4 * H, 35), h0 = make(H, 36), c0 = make(H, 37);
  LstmWeights lw{In, H, wih.data(), whh.data(), bih.data(), bhh.data()};
  const PackedLstm pl = pack_lstm(lw);
  for (int rev = 0; rev < 2; ++rev) {
    std::vector<float> ref(size_t(T) * H), out(size_t(T) * H);
    lstm_ref(lw, x.data(), In, T, ref.data(), H, rev, h0.data(), c0.data());
    for (int th = 1; th <= 6; ++th) {
      PoolOptions o;
      o.n_threads = th;
      o.pin_caller = false;
      ThreadPool pool(o);
      std::fill(out.begin(), out.end(), 0.0f);
      lstm(pl, x.data(), In, T, out.data(), H, rev, h0.data(), c0.data(), &pool, 0, isa);
      CHECK(!std::memcmp(ref.data(), out.data(), out.size() * 4), "lstm %s rev=%d threads=%d not bit-exact vs ref",
            vc::platform::isa_name(isa), rev, th);
    }
    // fp64 reference error on the hidden outputs (same formulas in double)
    std::vector<double> h(H), c(H), hn(H);
    for (int j = 0; j < H; ++j) { h[j] = h0[j]; c[j] = c0[j]; }
    double max_abs = 0;
    for (int s2 = 0; s2 < T; ++s2) {
      const int t = rev ? T - 1 - s2 : s2;
      for (int j = 0; j < H; ++j) {
        double pre[4];
        for (int q = 0; q < 4; ++q) {
          const int row = q * H + j;
          double a = bih[row] + bhh[row];
          for (int k = 0; k < In; ++k) a += double(x[size_t(t) * In + k]) * wih[size_t(row) * In + k];
          for (int k = 0; k < H; ++k) a += double(whh[size_t(row) * H + k]) * h[k];
          pre[q] = a;
        }
        auto sg = [](double v) { return 1.0 / (1.0 + std::exp(-v)); };
        c[j] = sg(pre[1]) * c[j] + sg(pre[0]) * std::tanh(pre[2]);
        hn[j] = sg(pre[3]) * std::tanh(c[j]);
        max_abs = std::fmax(max_abs, std::fabs(hn[j] - ref[size_t(t) * H + j]));
      }
      h = hn;
    }
    std::printf("lstm rev=%d max |h - h_fp64| = %.3g\n", rev, max_abs);
    CHECK(max_abs < 1e-4, "lstm fp64 err %g", max_abs);
  }
  // bi-LSTM == forward ref | backward ref
  LstmWeights lb{In, H, wih.data(), whh.data(), bhh.data(), bih.data()};  // a different direction
  const PackedLstm pb = pack_lstm(lb);
  std::vector<float> rf(size_t(T) * H), rb(size_t(T) * H), bi(size_t(T) * 2 * H);
  lstm_ref(lw, x.data(), In, T, rf.data(), H, false, nullptr, nullptr);
  lstm_ref(lb, x.data(), In, T, rb.data(), H, true, nullptr, nullptr);
  for (int th = 1; th <= 6; th += 1) {
    PoolOptions o;
    o.n_threads = th;
    o.pin_caller = false;
    ThreadPool pool(o);
    bilstm(pl, pb, x.data(), In, T, bi.data(), &pool, isa);
    bool same = true;
    for (int t = 0; t < T; ++t)
      same &= !std::memcmp(&bi[size_t(t) * 2 * H], &rf[size_t(t) * H], H * 4) &&
              !std::memcmp(&bi[size_t(t) * 2 * H + H], &rb[size_t(t) * H], H * 4);
    CHECK(same, "bilstm threads=%d not bit-exact vs ref", th);
  }
}

static void test_philox() {
  using vc::numerics::philox4x32_10;
  using vc::numerics::U32x4;
  // Random123 kat_vectors: philox4x32 10 rounds.
  const U32x4 a = philox4x32_10({0, 0, 0, 0}, 0, 0);
  CHECK(a.x == 0x6627e8d5u && a.y == 0xe169c58du && a.z == 0xbc57ac4cu && a.w == 0x9b00dbd8u, "philox KAT 0: %08x %08x %08x %08x",
        a.x, a.y, a.z, a.w);
  const U32x4 b = philox4x32_10({0xffffffffu, 0xffffffffu, 0xffffffffu, 0xffffffffu}, 0xffffffffu, 0xffffffffu);
  CHECK(b.x == 0x408f276du && b.y == 0x41c83b0eu && b.z == 0xa20bc7c6u && b.w == 0x6d5451fdu, "philox KAT 1: %08x %08x %08x %08x",
        b.x, b.y, b.z, b.w);
  const U32x4 c = philox4x32_10({0x243f6a88u, 0x85a308d3u, 0x13198a2eu, 0x03707344u}, 0xa4093822u, 0x299f31d0u);
  CHECK(c.x == 0xd16cfe09u && c.y == 0x94fdccebu && c.z == 0x5001e420u && c.w == 0x24126ea1u, "philox KAT pi: %08x %08x %08x %08x",
        c.x, c.y, c.z, c.w);
  static_assert(vc::numerics::philox4x32_10({0, 0, 0, 0}, 0, 0).x == 0x6627e8d5u, "constexpr philox");
}

static void test_reduce() {
  const auto v = make(1003, 21);
  float lanes_simd[8] = {0};
  // An 8-lane SIMD-style evaluation must equal blocked_sum8 exactly.
  size_t i = 0;
  for (; i + 8 <= v.size(); i += 8)
    for (int l = 0; l < 8; ++l) lanes_simd[l] += v[i + l];
  for (int l = 0; i + l < v.size(); ++l) lanes_simd[l] += v[i + l];
  const float simd = ((lanes_simd[0] + lanes_simd[1]) + (lanes_simd[2] + lanes_simd[3])) +
                     ((lanes_simd[4] + lanes_simd[5]) + (lanes_simd[6] + lanes_simd[7]));
  CHECK(simd == vc::numerics::blocked_sum8(v.data(), v.size()), "blocked_sum8");
  vc::numerics::Welford all, a, b;
  for (size_t j = 0; j < v.size(); ++j) { all.add(v[j]); (j < 400 ? a : b).add(v[j]); }
  a.merge(b);
  CHECK(std::fabs(a.mean - all.mean) < 1e-15 && std::fabs(a.var_population() - all.var_population()) < 1e-15, "welford merge");
}


// Thread pool v2: concurrent callers, lane budget (no oversubscription), nested calls, gang SPMD.
static void test_pool() {
  const int N = 4;
  PoolOptions o;
  o.n_threads = N;
  o.pin_caller = false;
  o.placement = vc::platform::Placement::kNone;
  // (1) c1: a lone caller gets up to N lanes and never more.
  {
    ThreadPool pool(o);
    std::atomic<int> live{0}, peak{0};
    std::vector<int> hit(4096, 0);
    for (int rep = 0; rep < 50; ++rep)
      pool.parallel_for(4096 / 50 + 1, [&](int64_t t, int) {
        const int v = live.fetch_add(1) + 1;
        int p = peak.load();
        while (v > p && !peak.compare_exchange_weak(p, v)) {}
        for (volatile int spin = 0; spin < 2000; spin = spin + 1) {}
        hit[size_t(t)] += 1;
        live.fetch_sub(1);
      });
    CHECK(peak.load() <= N, "pool c1: %d threads ran tasks at once on a %d-lane pool", peak.load(), N);
    CHECK(pool.peak_busy_lanes() <= N, "pool c1: %d busy lanes > %d", pool.peak_busy_lanes(), N);
    bool ok = true;
    for (int t = 0; t < 4096 / 50 + 1; ++t) ok &= hit[size_t(t)] == 50;
    CHECK(ok, "pool c1: a task ran the wrong number of times");
    std::printf("pool c1: peak concurrent task threads %d (lanes %d)\n", peak.load(), N);
  }
  // (2) k concurrent callers on one pool: results correct; with a RequestScope per caller (the server
  // contract) executing threads <= max(N, k); without scopes <= N - 1 + k.
  for (int scoped = 0; scoped < 2; ++scoped)
    for (int k : {2, 3, 8}) {
      ThreadPool pool(o);
      std::atomic<int> live{0}, peak{0}, bad{0}, ready{0};
      std::vector<std::thread> callers;
      for (int c = 0; c < k; ++c)
        callers.emplace_back([&, c] {
          std::unique_ptr<ThreadPool::RequestScope> scope;
          if (scoped) scope = std::make_unique<ThreadPool::RequestScope>(pool);
          ready.fetch_add(1);
          while (ready.load() < k) std::this_thread::yield();  // all requests in flight before the first op
          std::vector<int64_t> out(257);
          for (int job = 0; job < 400; ++job) {
            std::fill(out.begin(), out.end(), -1);
            pool.parallel_for(int64_t(out.size()), [&](int64_t t, int) {
              const int v = live.fetch_add(1) + 1;
              int p = peak.load();
              while (v > p && !peak.compare_exchange_weak(p, v)) {}
              out[size_t(t)] = t * 1000003 + c * 7 + job;
              live.fetch_sub(1);
            });
            for (size_t t = 0; t < out.size(); ++t)
              if (out[t] != int64_t(t) * 1000003 + c * 7 + job) bad.fetch_add(1);
          }
        });
      for (auto& th : callers) th.join();
      const int limit = scoped ? std::max(N, k) : N - 1 + k;
      CHECK(bad.load() == 0, "pool k=%d: %d wrong outputs", k, bad.load());
      CHECK(peak.load() <= limit, "pool k=%d scoped=%d: %d threads ran tasks at once (limit %d)", k, scoped, peak.load(), limit);
      CHECK(pool.busy_lanes() == 0, "pool k=%d: busy lanes not back to 0 (%d)", k, pool.busy_lanes());
      std::printf("pool k=%d callers scoped=%d: peak concurrent task threads %d (limit %d)\n", k, scoped, peak.load(), limit);
    }
  // (3) nested parallel_for inside a task runs inline (no deadlock), with correct results.
  {
    ThreadPool pool(o);
    std::vector<int> out(64 * 32, 0);
    pool.parallel_for(64, [&](int64_t i, int) {
      pool.parallel_for(32, [&](int64_t j, int) { out[size_t(i * 32 + j)] = int(i * 32 + j); });
    });
    bool ok = true;
    for (int i = 0; i < 64 * 32; ++i) ok &= out[size_t(i)] == i;
    CHECK(ok, "pool nested parallel_for");
  }
  // (4) gang SPMD under contention: every participant of a call runs concurrently (a barrier of size n
  // completes), ranks are 0..n-1, and calls from 3 threads at once never deadlock.
  {
    ThreadPool pool(o);
    std::atomic<int> bad{0};
    std::vector<std::thread> callers;
    for (int c = 0; c < 3; ++c)
      callers.emplace_back([&] {
        for (int rep = 0; rep < 300; ++rep) {
          std::atomic<int> arrived{0}, mask{0};
          std::atomic<int> n_seen{0};
          pool.run_spmd([&](int rank, int n) {
            n_seen.store(n);
            mask.fetch_or(1 << rank);
            arrived.fetch_add(1);
            while (arrived.load() < n) {}  // barrier of size n: hangs if participants are not co-scheduled
          });
          if (mask.load() != (1 << n_seen.load()) - 1) bad.fetch_add(1);
        }
      });
    for (auto& th : callers) th.join();
    CHECK(bad.load() == 0, "pool spmd: %d calls with missing ranks", bad.load());
  }
  // (5) two requests run bi-LSTMs on ONE pool at the same time: bit-identical to the 1-thread result.
  {
    const int In = 64, H = 32, T = 40;
    const auto x = make(size_t(T) * In, 41), wih = make(size_t(4 * H) * In, 42), whh = make(size_t(4 * H) * H, 43),
               bih = make(4 * H, 44), bhh = make(4 * H, 45);
    LstmWeights lw{In, H, wih.data(), whh.data(), bih.data(), bhh.data()};
    const PackedLstm p = pack_lstm(lw);
    std::vector<float> ref(size_t(T) * 2 * H);
    bilstm(p, p, x.data(), In, T, ref.data(), nullptr);
    ThreadPool pool(o);
    std::atomic<int> bad{0};
    std::vector<std::thread> callers;
    for (int c = 0; c < 3; ++c)
      callers.emplace_back([&] {
        std::vector<float> y(ref.size());
        for (int rep = 0; rep < 40; ++rep) {
          bilstm(p, p, x.data(), In, T, y.data(), &pool);
          if (std::memcmp(y.data(), ref.data(), y.size() * 4)) bad.fetch_add(1);
        }
      });
    for (auto& th : callers) th.join();
    CHECK(bad.load() == 0, "pool: %d concurrent bilstm results differ from the 1-thread result", bad.load());
  }
  std::printf("pool tests done, failures so far %d\n", g_fail);
}

static uint64_t fnv1a(const void* p, size_t n, uint64_t h = 1469598103934665603ull) {
  const unsigned char* b = static_cast<const unsigned char*>(p);
  for (size_t i = 0; i < n; ++i) { h ^= b[i]; h *= 1099511628211ull; }
  return h;
}

// Output-byte hashes with the best ISA and 3 threads, for cross-ISA comparison (x86 AVX2 vs AArch64 NEON).
// Only libm-free paths (GEMM, conv1d without Snake, LSTM with portable math) are expected to match.
static void print_hashes() {
  PoolOptions o;
  o.n_threads = 3;
  o.pin_caller = false;
  ThreadPool pool(o);
  const Isa isa = vc::platform::best_isa();
  {
    const int M = 37, N = 200, K = 300;
    const auto A = make(size_t(M) * K, 1), B = make(size_t(K) * N, 2), bias = make(N, 3);
    Epilogue ep; ep.bias = bias.data(); ep.act = Act::kLeakyRelu;
    std::vector<float> C(size_t(M) * N);
    gemm(A.data(), K, pack_b(B.data(), K, N, N, false), C.data(), N, M, ep, &pool, isa);
    std::printf("hash gemm %016llx\n", (unsigned long long)fnv1a(C.data(), C.size() * 4));
  }
  for (int algo = 0; algo < 3; ++algo) {
    Conv1dShape cs; cs.c_in = 40; cs.c_out = 30; cs.k = 7; cs.dilation = 3; cs.pad_left = cs.pad_right = 9;
    const int64_t t_in = 333, T = cs.t_out(t_in);
    const auto x = make(size_t(cs.c_in) * t_in, 4), w = make(size_t(cs.c_out) * cs.c_in * cs.k, 5), bias = make(cs.c_out, 6),
               sc = make(cs.c_in, 7), sh = make(cs.c_in, 8);
    Prologue pro; pro.scale = sc.data(); pro.shift = sh.data(); pro.act = PreAct::kLeakyRelu;
    Epilogue ep; ep.bias = bias.data();
    std::vector<float> y(size_t(cs.c_out) * T);
    Conv1dTiling tl; tl.algo = algo;
    conv1d(pack_conv1d(w.data(), cs, kConvLayoutAll), x.data(), t_in, t_in, y.data(), T, pro, ep, &pool, isa, tl);
    std::printf("hash conv1d_algo%d %016llx\n", algo, (unsigned long long)fnv1a(y.data(), y.size() * 4));
  }
  {
    const int In = 64, H = 32, T = 50;
    const auto x = make(size_t(T) * In, 9), wih = make(size_t(4 * H) * In, 10), whh = make(size_t(4 * H) * H, 11),
               bih = make(4 * H, 12), bhh = make(4 * H, 13);
    LstmWeights lw{In, H, wih.data(), whh.data(), bih.data(), bhh.data()};
    std::vector<float> y(size_t(T) * 2 * H);
    const PackedLstm p = pack_lstm(lw);
    bilstm(p, p, x.data(), In, T, y.data(), &pool, isa);
    std::printf("hash bilstm %016llx\n", (unsigned long long)fnv1a(y.data(), y.size() * 4));
  }
}

// The parts run beside tests of the server, whose deadlines are a few seconds: those get the CPU first.
static void lower_priority() {
#if defined(_WIN32)
  SetPriorityClass(GetCurrentProcess(), BELOW_NORMAL_PRIORITY_CLASS);
#else
  setpriority(PRIO_PROCESS, 0, 10);
#endif
}

int main(int argc, char** argv) {
  if (argc >= 2 && !std::strcmp(argv[1], "hashes")) {
    std::printf("isa %s\n", vc::platform::isa_name(vc::platform::best_isa()));
    print_hashes();
    return 0;
  }
  if (argc >= 4 && !std::strcmp(argv[1], "pcg")) {
    vc::numerics::Pcg64 r(std::strtoull(argv[2], nullptr, 10));
    const int n = std::atoi(argv[3]);
    std::printf("raw");
    for (int i = 0; i < n; ++i) std::printf(" %" PRIu64, r.next64());
    std::printf("\n");
    vc::numerics::Pcg64 r2(std::strtoull(argv[2], nullptr, 10));
    std::printf("normal_f32");
    for (int i = 0; i < n; ++i) std::printf(" %.9g", r2.standard_normal_f());
    std::printf("\n");
    vc::numerics::Pcg64 r3(std::strtoull(argv[2], nullptr, 10));
    std::printf("random_f64");
    for (int i = 0; i < n; ++i) std::printf(" %.17g", r3.next_double());
    std::printf("\n");
    return 0;
  }
  // ctest runs these parts side by side (kernels/cpu/CMakeLists.txt): "gemm", "conv0" to "conv3" (one conv1d variant
  // each) and "rest" (everything else, including any test added later). Without an argument, everything runs.
  const char* part = argc >= 2 ? argv[1] : "";
  const bool all = !*part, rest = all || !std::strcmp(part, "rest"), gemm_part = all || !std::strcmp(part, "gemm");
  const int variant = !std::strncmp(part, "conv", 4) && part[4] >= '0' && part[4] <= '3' && !part[5] ? part[4] - '0' : -1;
  if (!rest && !gemm_part && variant < 0) {
    std::printf("unknown part '%s'\n", part);
    return 2;
  }
  if (!all) lower_priority();
  std::setvbuf(stdout, nullptr, _IONBF, 0);
  std::printf("%s\n", vc::platform::describe_json().c_str());
  if (std::getenv("MM_TEST_ONLY_POOL")) {  // TSan run: the pool tests only
    test_pool();
    std::printf(g_fail ? "TESTS FAILED: %d\n" : "ALL TESTS PASSED\n", g_fail);
    return g_fail ? 1 : 0;
  }
  if (rest) {
    test_philox();
    test_reduce();
    test_pool();
    test_portable_math();
  }
  std::vector<Isa> isas = {Isa::kScalar};
  if (vc::platform::best_isa() != Isa::kScalar) isas.push_back(vc::platform::best_isa());
  for (Isa isa : isas) {
    if (gemm_part) test_gemm(isa);
    if (all || variant >= 0) test_conv(isa, variant);
    if (rest) test_lstm(isa);
    std::printf("isa %s done, failures so far %d\n", vc::platform::isa_name(isa), g_fail);
  }
  std::printf(g_fail ? "TESTS FAILED: %d\n" : "ALL TESTS PASSED\n", g_fail);
  return g_fail ? 1 : 0;
}

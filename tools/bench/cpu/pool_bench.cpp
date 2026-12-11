// Server-shape thread-pool benchmark (S0 tier): k request threads, each running a fixed Kokoro-like kernel chain
// (conv1d stack + GEMM) back to back for `secs` seconds, on the CPUs the process is restricted to.
//   pool_bench mode=shared|perreq|single k=4 lanes=5 secs=8 [cpus=0-4] [chain=kokoro|sano]
// mode=shared : ONE v2 pool of `lanes` lanes (caller counts as a lane), every request opens a RequestScope.
// mode=perreq : every request thread owns a private pool of `lanes` lanes (per-session:
//               k x lanes threads on the same cores when k > 1).
// mode=single : every request runs single-threaded.
// Output: one JSON line with request latency p50/p90 (ms), throughput (req/s), peak busy lanes (shared only),
// and an output hash per request type (all modes must agree: the kernels are thread-count invariant).
#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <map>
#include <memory>
#include <string>
#include <thread>
#include <vector>

#include "vc/cpu/kernels.h"

using namespace vc::cpu;
using Clock = std::chrono::steady_clock;

static float hval(uint64_t i, uint32_t seed) {
  const uint32_t v = uint32_t(i * 2654435761u + seed * 40503u);
  const uint32_t h = (v ^ (v >> 15)) * 2246822519u;
  return float((h ^ (h >> 13)) >> 8) * (1.0f / 16777216.0f) - 0.5f;
}
static std::vector<float> make(size_t n, uint32_t seed) {
  std::vector<float> v(n);
  for (size_t i = 0; i < n; ++i) v[i] = hval(i, seed);
  return v;
}
static uint64_t fnv1a(const void* p, size_t n) {
  const unsigned char* b = static_cast<const unsigned char*>(p);
  uint64_t h = 1469598103934665603ull;
  for (size_t i = 0; i < n; ++i) { h ^= b[i]; h *= 1099511628211ull; }
  return h;
}

struct Chain {  // conv(C,C,k7 d1) -> conv(C,C,k7 d3) -> conv(C,C,k3 d1) -> GEMM [T/8, C] x [C, 4C]
  int C, T;
  std::vector<float> w0, w1, w2, b, wg, bg, x;
  PackedConv1d p0, p1, p2;
  PackedB pg;
  Chain(int c, int t) : C(c), T(t) {
    w0 = make(size_t(C) * C * 7, 2); w1 = make(size_t(C) * C * 7, 3); w2 = make(size_t(C) * C * 3, 4);
    b = make(C, 5); wg = make(size_t(4 * C) * C, 6); bg = make(4 * C, 7); x = make(size_t(C) * T, 1);
    auto shape = [&](int k, int d) { Conv1dShape s; s.c_in = C; s.c_out = C; s.k = k; s.dilation = d; s.pad_left = s.pad_right = d * (k - 1) / 2; return s; };
    p0 = pack_conv1d(w0.data(), shape(7, 1));
    p1 = pack_conv1d(w1.data(), shape(7, 3));
    p2 = pack_conv1d(w2.data(), shape(3, 1));
    pg = pack_b(wg.data(), C, 4 * C, C, true);
  }
  uint64_t run(ThreadPool* pool, std::vector<float>& a, std::vector<float>& bb, std::vector<float>& g) const {
    a.resize(size_t(C) * T); bb.resize(size_t(C) * T); g.resize(size_t(T / 8) * 4 * C);
    Epilogue ep; ep.bias = b.data(); ep.act = Act::kLeakyRelu; ep.slope = 0.1f;
    const Prologue pro;
    conv1d(p0, x.data(), T, T, a.data(), T, pro, ep, pool);
    conv1d(p1, a.data(), T, T, bb.data(), T, pro, ep, pool);
    conv1d(p2, bb.data(), T, T, a.data(), T, pro, ep, pool);
    Epilogue eg; eg.bias = bg.data();
    // GEMM over the first T/8 time steps of the [C][T] map read as rows of length C (a layout-agnostic load)
    gemm(a.data(), C, pg, g.data(), 4 * C, T / 8, eg, pool);
    return fnv1a(g.data(), g.size() * 4);
  }
};

int main(int argc, char** argv) {
  std::map<std::string, std::string> a;
  for (int i = 1; i < argc; ++i) {
    const char* eq = std::strchr(argv[i], '=');
    if (eq) a[std::string(argv[i], size_t(eq - argv[i]))] = eq + 1;
  }
  auto geti = [&](const char* k, long d) { return a.count(k) ? std::atol(a[k].c_str()) : d; };
  const std::string mode = a.count("mode") ? a["mode"] : "shared";
  const int k = int(geti("k", 1)), lanes = int(geti("lanes", 5));
  const double secs = double(geti("secs", 8));
  const std::string chain_name = a.count("chain") ? a["chain"] : "kokoro";
  const Chain chain = chain_name == "sano" ? Chain(48, 16384) : Chain(128, 4096);
  std::vector<int> cpus;
  if (a.count("cpus")) cpus = vc::platform::parse_cpu_list(a["cpus"]);

  std::unique_ptr<ThreadPool> shared;
  if (mode == "shared") {
    vc::platform::PoolOptions o;
    o.n_threads = lanes;
    o.pin_caller = false;           // request threads come and go; workers are pinned to cpus[1..]
    o.cpus = cpus;
    shared = std::make_unique<ThreadPool>(o);
  }
  // reference hash (1 thread)
  std::vector<float> ra, rb, rg;
  const uint64_t ref = chain.run(nullptr, ra, rb, rg);

  std::atomic<int> ready{0}, bad{0};
  std::atomic<bool> stop{false};
  std::vector<std::vector<double>> lat(static_cast<size_t>(k));
  std::vector<std::thread> th;
  for (int r = 0; r < k; ++r)
    th.emplace_back([&, r] {
      std::unique_ptr<ThreadPool> own;
      if (mode == "perreq") {
        vc::platform::PoolOptions o;
        o.n_threads = lanes;
        o.pin_caller = false;
        o.placement = vc::platform::Placement::kNone;  // k private pools cannot share a pinning plan
        own = std::make_unique<ThreadPool>(o);
      }
      ThreadPool* pool = mode == "shared" ? shared.get() : own.get();
      std::vector<float> x1, x2, x3;
      ready.fetch_add(1);
      while (ready.load() < k) std::this_thread::yield();
      while (!stop.load(std::memory_order_relaxed)) {
        std::unique_ptr<ThreadPool::RequestScope> scope;
        if (shared) scope = std::make_unique<ThreadPool::RequestScope>(*shared);
        const auto t0 = Clock::now();
        const uint64_t h = chain.run(pool, x1, x2, x3);
        lat[size_t(r)].push_back(std::chrono::duration<double, std::milli>(Clock::now() - t0).count());
        if (h != ref) bad.fetch_add(1);
      }
    });
  while (ready.load() < k) std::this_thread::yield();
  const auto t0 = Clock::now();
  std::this_thread::sleep_for(std::chrono::duration<double>(secs));
  stop.store(true);
  for (auto& t : th) t.join();
  const double el = std::chrono::duration<double>(Clock::now() - t0).count();
  std::vector<double> all;
  size_t warm_drop = 0;
  for (auto& v : lat) {  // drop each thread's first request (page faults, pool spin-up)
    if (!v.empty()) { all.insert(all.end(), v.begin() + 1, v.end()); ++warm_drop; }
  }
  std::sort(all.begin(), all.end());
  const double p50 = all.empty() ? 0 : all[all.size() / 2], p90 = all.empty() ? 0 : all[all.size() * 9 / 10];
  std::printf(
      "{\"bench\":\"pool\",\"mode\":\"%s\",\"chain\":\"%s\",\"k\":%d,\"lanes\":%d,\"secs\":%.2f,\"requests\":%zu,\"rps\":%.4f,"
      "\"p50_ms\":%.4f,\"p90_ms\":%.4f,\"peak_busy_lanes\":%d,\"bad_hash\":%d,\"ref_hash\":\"%016llx\"}\n",
      mode.c_str(), chain_name.c_str(), k, lanes, el, all.size() + warm_drop, double(all.size() + warm_drop) / el, p50, p90,
      shared ? shared->peak_busy_lanes() : -1, bad.load(), (unsigned long long)ref);
  return bad.load() ? 1 : 0;
}

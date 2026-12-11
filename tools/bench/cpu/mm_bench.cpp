// Operator microbenchmark for the Multimodal.cpp CPU kernels (S0 tier: no end-to-end claim).
// One fresh process = one arm x one shape. Prints one JSON line.
//   mm_cpu_bench op=conv1d ci=256 co=256 k=11 d=5 t=5600 threads=5 cpus=0-4 [isa=scalar] [tb= cb= cog=]
//   mm_cpu_bench op=gemm m=115 n=2048 k=768 threads=5 cpus=0-4
// Inputs use the same integer hash as the Python and ggml arms, so outputs are
// comparable across arms (dump=<path> writes the fp32 output for the parity script).
#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <map>
#include <string>
#include <vector>

#include "vc/cpu/kernels.h"
#include "vc/cpu/lstm.h"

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

int main(int argc, char** argv) {
  std::map<std::string, std::string> a;
  for (int i = 1; i < argc; ++i) {
    const char* eq = std::strchr(argv[i], '=');
    if (eq) a[std::string(argv[i], size_t(eq - argv[i]))] = eq + 1;
  }
  auto geti = [&](const char* k, long d) { return a.count(k) ? std::atol(a[k].c_str()) : d; };
  auto getd = [&](const char* k, double d) { return a.count(k) ? std::atof(a[k].c_str()) : d; };
  const std::string op = a.count("op") ? a["op"] : "conv1d";
  const int threads = int(geti("threads", 1));
  const double warm_s = getd("warmup_s", 0.5), min_s = getd("min_s", 2.0);
  const int min_iter = int(geti("min_iter", 10));
  Isa isa = vc::platform::best_isa();
  if (a.count("isa") && a["isa"] == "scalar") isa = Isa::kScalar;

  vc::platform::PoolOptions po;
  po.n_threads = threads;
  if (a.count("cpus")) po.cpus = vc::platform::parse_cpu_list(a["cpus"]);
  if (int(po.cpus.size()) > threads) po.cpus.resize(threads);
  if (a.count("placement") && a["placement"] == "spread") po.placement = vc::platform::Placement::kSpread;
  vc::platform::ThreadPool pool(po);

  std::function<void()> run;
  std::vector<float> out;
  double flop = 0;
  std::string shape;
  // inputs kept alive for the closure
  std::vector<float> x, w, bias;
  PackedConv1d pc;
  PackedB pb;
  Conv1dShape cs;
  int64_t t_in = 0, T = 0;
  int M = 0, N = 0, K = 0;
  Conv1dTiling tiling;
  tiling.t_block = int(geti("tb", 0));
  tiling.ci_block = int(geti("cb", 0));
  tiling.co_group = int(geti("cog", 0));
  tiling.order = int(geti("order", 0));
  tiling.algo = int(geti("algo", -1));
  tiling.rows = int(geti("rows", 0));
  Epilogue ep;
  const Prologue pro;
  if (op == "conv1d") {
    cs.c_in = int(geti("ci", 256));
    cs.c_out = int(geti("co", 256));
    cs.k = int(geti("k", 3));
    cs.dilation = int(geti("d", 1));
    cs.pad_left = cs.pad_right = cs.dilation * (cs.k - 1) / 2;  // "same" padding
    t_in = geti("t", 5600);
    T = cs.t_out(t_in);
    x = make(size_t(cs.c_in) * t_in, 1);
    w = make(size_t(cs.c_out) * cs.c_in * cs.k, 2);
    bias = make(cs.c_out, 3);
    ep.bias = bias.data();
    // pack=auto (default) packs only the automatic algorithm's layout, as production does; pack=all for algo screens
    pc = pack_conv1d(w.data(), cs, (a.count("pack") && a["pack"] == "auto") || !a.count("algo") ? kConvLayoutAuto : kConvLayoutAll,
                     isa == Isa::kScalar ? vc::platform::best_isa() : isa, int(geti("clw", 0)));
    if (tiling.algo < 0) tiling.algo = conv1d_auto_algo(cs, isa);
    out.assign(size_t(cs.c_out) * T, 0.0f);
    flop = conv1d_flop(cs, T);
    run = [&] { conv1d(pc, x.data(), t_in, t_in, out.data(), T, pro, ep, &pool, isa, tiling); };
    char buf[160];
    std::snprintf(buf, sizeof buf, "ci%d_co%d_k%d_d%d_t%lld", cs.c_in, cs.c_out, cs.k, cs.dilation, (long long)t_in);
    shape = buf;
  } else if (op == "gemm") {
    M = int(geti("m", 115));
    N = int(geti("n", 768));
    K = int(geti("k", 768));
    x = make(size_t(M) * K, 1);
    w = make(size_t(N) * K, 2);  // [N][K] like a torch Linear weight
    bias = make(N, 3);
    ep.bias = bias.data();
    pb = geti("nr", 0) ? pack_b_nr(w.data(), K, N, K, true, int(geti("nr", 16))) : pack_b(w.data(), K, N, K, true);
    out.assign(size_t(M) * N, 0.0f);
    flop = gemm_flop(M, N, K);
    run = [&] { gemm(x.data(), K, pb, out.data(), N, M, ep, &pool, isa); };
    char buf[160];
    std::snprintf(buf, sizeof buf, "m%d_n%d_k%d", M, N, K);
    shape = buf;
  } else if (op == "bilstm") {
    // Bidirectional LSTM, batch 1: x [t][in] -> y [t][2h]. FLOP = 2 dirs x t x (4h x in + 4h x h) x 2.
    M = int(geti("t", 280));
    K = int(geti("in", 640));
    N = int(geti("h", 256));
    x = make(size_t(M) * K, 1);
    w = make(size_t(4 * N) * (K + N) * 2, 2);  // w_ih | w_hh for fwd then bwd
    bias = make(size_t(8 * N) * 2, 3);
    const float* wf = w.data();
    const float* wb = w.data() + size_t(4 * N) * (K + N);
    static PackedLstm pf, pbw;
    pf = pack_lstm(LstmWeights{K, N, wf, wf + size_t(4 * N) * K, bias.data(), bias.data() + 4 * N});
    pbw = pack_lstm(LstmWeights{K, N, wb, wb + size_t(4 * N) * K, bias.data() + 8 * N, bias.data() + 12 * N});
    out.assign(size_t(M) * 2 * N, 0.0f);
    flop = 2.0 * M * (4.0 * N * K + 4.0 * N * N) * 2;
    run = [&] { bilstm(pf, pbw, x.data(), K, M, out.data(), &pool, isa); };
    char buf[160];
    std::snprintf(buf, sizeof buf, "t%d_in%d_h%d", M, K, N);
    shape = buf;
  } else {
    std::fprintf(stderr, "unknown op\n");
    return 2;
  }

  // Warmup, then timed iterations (median reported).
  const auto w0 = Clock::now();
  int nw = 0;
  while (nw < 2 || std::chrono::duration<double>(Clock::now() - w0).count() < warm_s) { run(); ++nw; }
  std::vector<double> ms;
  const auto t0 = Clock::now();
  while (int(ms.size()) < min_iter || std::chrono::duration<double>(Clock::now() - t0).count() < min_s) {
    const auto s = Clock::now();
    run();
    ms.push_back(std::chrono::duration<double, std::milli>(Clock::now() - s).count());
    if (ms.size() > 100000) break;
  }
  std::vector<double> sorted = ms;
  std::sort(sorted.begin(), sorted.end());
  const double med = sorted[sorted.size() / 2];
  double sum = 0;
  for (float v : out) sum += v;
  if (a.count("dump")) {
    FILE* f = std::fopen(a["dump"].c_str(), "wb");
    if (f) { std::fwrite(out.data(), 4, out.size(), f); std::fclose(f); }
  }
  std::string cpus;
  for (size_t i = 0; i < pool.cpus().size(); ++i) cpus += (i ? "," : "") + std::to_string(pool.cpus()[i]);
  std::printf(
      "{\"arm\":\"multimodal\",\"op\":\"%s\",\"shape\":\"%s\",\"threads\":%d,\"cpus\":\"%s\",\"isa\":\"%s\",\"median_ms\":%.6f,"
      "\"min_ms\":%.6f,\"p90_ms\":%.6f,\"n_iter\":%zu,\"gflops\":%.3f,\"checksum\":%.6e,\"tiling\":[%d,%d,%d,%d],\"algo\":%d,\"rows\":%d,\"nr\":%d}\n",
      op.c_str(), shape.c_str(), threads, cpus.c_str(), vc::platform::isa_name(isa), med, sorted.front(),
      sorted[sorted.size() * 9 / 10], ms.size(), flop / (med * 1e6), sum, tiling.t_block, tiling.ci_block, tiling.co_group, tiling.order,
      tiling.algo, tiling.rows, op == "gemm" ? pb.nr : 0);
  return 0;
}

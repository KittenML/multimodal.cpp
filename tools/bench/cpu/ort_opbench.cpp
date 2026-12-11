// ONNX Runtime single-op comparator (C++; used on Android where the Python arm cannot run). S0 tier.
// Same argument syntax, input hash and JSON line as mm_bench.cpp / py_bench.py. One fresh process = one shape.
//   ort_opbench model=<dir>/<op graph>.onnx op=conv1d ci=.. co=.. k=.. d=.. t=..  threads=2 [spin=0|1] [min_s=1]
//   ort_opbench model=<...>.onnx op=gemm m=.. n=.. k=.. threads=2
// Graphs come from make_onnx_ops.py (weights = the same integer hash as every other arm, so checksums compare).
// Session: ORT_ENABLE_ALL, sequential, intra-op threads = threads (the caller is intra-op thread 0), inter-op 1;
// input and a preallocated output bound once with IoBinding, so a timed call does no allocation.
#include <onnxruntime_cxx_api.h>

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <map>
#include <string>
#include <vector>

static float hval(uint64_t i, uint32_t seed) {
  const uint32_t v = uint32_t(i * 2654435761u + seed * 40503u);
  const uint32_t h = (v ^ (v >> 15)) * 2246822519u;
  return float((h ^ (h >> 13)) >> 8) * (1.0f / 16777216.0f) - 0.5f;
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
  const int spin = int(geti("spin", 1));
  const double warm_s = getd("warmup_s", 0.5), min_s = getd("min_s", 2.0);
  const int min_iter = int(geti("min_iter", 10));
  if (!a.count("model")) { std::fprintf(stderr, "model= required\n"); return 2; }

  std::vector<int64_t> xs, ys;
  double flop = 0;
  std::string shape;
  if (op == "conv1d") {
    const long ci = geti("ci", 256), co = geti("co", 256), k = geti("k", 3), d = geti("d", 1), t = geti("t", 5600);
    const long pad = d * (k - 1) / 2, T = t + 2 * pad - d * (k - 1);
    xs = {1, ci, t};
    ys = {1, co, T};
    flop = 2.0 * ci * co * k * T;
    shape = "ci" + std::to_string(ci) + "_co" + std::to_string(co) + "_k" + std::to_string(k) + "_d" + std::to_string(d) +
            "_t" + std::to_string(t);
  } else {
    const long m = geti("m", 115), n = geti("n", 768), k = geti("k", 768);
    xs = {m, k};
    ys = {m, n};
    flop = 2.0 * m * n * k;
    shape = "m" + std::to_string(m) + "_n" + std::to_string(n) + "_k" + std::to_string(k);
  }
  size_t nx = 1, ny = 1;
  for (auto v : xs) nx *= size_t(v);
  for (auto v : ys) ny *= size_t(v);
  std::vector<float> x(nx), y(ny, 0.0f);
  for (size_t i = 0; i < nx; ++i) x[i] = hval(i, 1);

  Ort::Env env(ORT_LOGGING_LEVEL_WARNING, "opbench");
  Ort::SessionOptions so;
  so.SetIntraOpNumThreads(threads);
  so.SetInterOpNumThreads(1);
  so.SetExecutionMode(ExecutionMode::ORT_SEQUENTIAL);
  so.SetGraphOptimizationLevel(GraphOptimizationLevel::ORT_ENABLE_ALL);
  so.AddConfigEntry("session.intra_op.allow_spinning", spin ? "1" : "0");
  if (a.count("ort_affinity")) so.AddConfigEntry("session.intra_op_thread_affinities", a["ort_affinity"].c_str());
  Ort::Session sess(env, a["model"].c_str(), so);
  auto mem = Ort::MemoryInfo::CreateCpu(OrtDeviceAllocator, OrtMemTypeDefault);
  Ort::Value xv = Ort::Value::CreateTensor<float>(mem, x.data(), nx, xs.data(), xs.size());
  Ort::Value yv = Ort::Value::CreateTensor<float>(mem, y.data(), ny, ys.data(), ys.size());
  Ort::IoBinding io(sess);
  io.BindInput("X", xv);
  io.BindOutput("Y", yv);
  Ort::RunOptions ro;
  auto run = [&] { sess.Run(ro, io); };

  using Clock = std::chrono::steady_clock;
  auto now_s = [] { return std::chrono::duration<double>(Clock::now().time_since_epoch()).count(); };
  double t0 = now_s();
  int n = 0;
  while (n < 2 || now_s() - t0 < warm_s) { run(); ++n; }
  std::vector<double> ms;
  t0 = now_s();
  while (int(ms.size()) < min_iter || now_s() - t0 < min_s) {
    const double s = now_s();
    run();
    ms.push_back((now_s() - s) * 1e3);
  }
  std::sort(ms.begin(), ms.end());
  const double med = ms[ms.size() / 2];
  double sum = 0;
  for (float v : y) sum += v;
  std::printf(
      "{\"arm\":\"ort\",\"op\":\"%s\",\"shape\":\"%s\",\"threads\":%d,\"spin\":%d,\"median_ms\":%.6f,\"min_ms\":%.6f,"
      "\"p90_ms\":%.6f,\"n_iter\":%zu,\"gflops\":%.3f,\"checksum\":%.6e,\"ort_version\":\"%s\"}\n",
      op.c_str(), shape.c_str(), threads, spin, med, ms.front(), ms[ms.size() * 9 / 10], ms.size(), flop / (med * 1e6), sum,
      Ort::GetVersionString().c_str());
  return 0;
}

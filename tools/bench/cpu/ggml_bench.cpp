// ggml-cpu comparator arm (built on the host against the ggml vendored by audio.cpp @ 44ec808,
// the Phase-1 Sano/Kokoro bar library, with GGML_NATIVE=ON and GGML_LLAMAFILE=ON as audio.cpp builds it).
//   conv1d: ggml_conv_1d(W[k,ci,co] f32, x[t,ci] f32) = im2col (f32, a->type) + mul_mat, exactly
//           audio.cpp's Conv1dModule CPU path (conv_modules.cpp:602-611). Bias added with ggml_add.
//   gemm:   ggml_mul_mat(W[n rows of k], A[m rows of k]) + bias.
// Same argument syntax, input hash and JSON line as mm_bench.cpp.
#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <map>
#include <string>
#include <vector>

#include "ggml-cpu.h"
#include "ggml.h"

using Clock = std::chrono::steady_clock;

static float hval(uint64_t i, uint32_t seed) {
  const uint32_t v = uint32_t(i * 2654435761u + seed * 40503u);
  const uint32_t h = (v ^ (v >> 15)) * 2246822519u;
  return float((h ^ (h >> 13)) >> 8) * (1.0f / 16777216.0f) - 0.5f;
}
static void fill(ggml_tensor* t, uint32_t seed) {
  float* p = static_cast<float*>(t->data);
  for (int64_t i = 0; i < ggml_nelements(t); ++i) p[i] = hval(uint64_t(i), seed);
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

  ggml_init_params ip = {size_t(geti("mem_mb", 2048)) << 20, nullptr, false};
  ggml_context* ctx = ggml_init(ip);
  ggml_tensor* out = nullptr;
  double flop = 0;
  char shape[160];
  if (op == "conv1d") {
    const int ci = int(geti("ci", 256)), co = int(geti("co", 256)), k = int(geti("k", 3)), d = int(geti("d", 1));
    const int64_t t = geti("t", 5600);
    const int pad = d * (k - 1) / 2;
    // ggml order: ne0 fastest. PyTorch W[co][ci][k] == ggml [k, ci, co]; x[ci][t] == ggml [t, ci].
    ggml_tensor* w = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, k, ci, co);
    ggml_tensor* x = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, t, ci);
    ggml_tensor* b = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 1, co);
    fill(x, 1); fill(w, 2); fill(b, 3);
    ggml_tensor* y = ggml_conv_1d(ctx, w, x, 1, pad, d);  // [t_out, co, 1]
    y = ggml_reshape_2d(ctx, y, y->ne[0], y->ne[1]);
    out = ggml_add(ctx, y, b);  // broadcast bias over time
    const int64_t T = t + 2 * pad - int64_t(d) * (k - 1);
    flop = 2.0 * ci * co * k * double(T);
    std::snprintf(shape, sizeof shape, "ci%d_co%d_k%d_d%d_t%lld", ci, co, k, d, (long long)t);
  } else {
    const int m = int(geti("m", 115)), n = int(geti("n", 768)), k = int(geti("k", 768));
    ggml_tensor* w = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, k, n);  // n rows of k: torch Linear [n][k]
    ggml_tensor* x = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, k, m);
    ggml_tensor* b = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, n);
    fill(x, 1); fill(w, 2); fill(b, 3);
    out = ggml_add(ctx, ggml_mul_mat(ctx, w, x), b);  // [n, m] == row-major [m][n]
    flop = 2.0 * m * n * k;
    std::snprintf(shape, sizeof shape, "m%d_n%d_k%d", m, n, k);
  }
  ggml_cgraph* gf = ggml_new_graph(ctx);
  ggml_build_forward_expand(gf, out);
  auto run = [&] { ggml_graph_compute_with_ctx(ctx, gf, threads); };

  const auto w0 = Clock::now();
  int nw = 0;
  while (nw < 2 || std::chrono::duration<double>(Clock::now() - w0).count() < warm_s) { run(); ++nw; }
  std::vector<double> ms;
  const auto t0 = Clock::now();
  while (int(ms.size()) < min_iter || std::chrono::duration<double>(Clock::now() - t0).count() < min_s) {
    const auto s = Clock::now();
    run();
    ms.push_back(std::chrono::duration<double, std::milli>(Clock::now() - s).count());
  }
  std::vector<double> sorted = ms;
  std::sort(sorted.begin(), sorted.end());
  const double med = sorted[sorted.size() / 2];
  double sum = 0;
  const float* o = static_cast<const float*>(out->data);
  for (int64_t i = 0; i < ggml_nelements(out); ++i) sum += o[i];
  if (a.count("dump")) {
    FILE* f = std::fopen(a["dump"].c_str(), "wb");
    if (f) { std::fwrite(o, 4, size_t(ggml_nelements(out)), f); std::fclose(f); }
  }
  std::printf(
      "{\"arm\":\"ggml\",\"op\":\"%s\",\"shape\":\"%s\",\"threads\":%d,\"median_ms\":%.6f,\"min_ms\":%.6f,\"p90_ms\":%.6f,"
      "\"n_iter\":%zu,\"gflops\":%.3f,\"checksum\":%.6e}\n",
      op.c_str(), shape, threads, med, sorted.front(), sorted[sorted.size() * 9 / 10], ms.size(), flop / (med * 1e6), sum);
  ggml_free(ctx);
  return 0;
}

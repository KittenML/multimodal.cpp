// ORT MatMul microbenchmark (S0 tier, attribution only): one MatMul node with a constant weight
// (mm_K_N.onnx), input [1, M, K], ORT CPU EP (MLAS SGEMM, prepacked weight). Prints one JSON line.
//   ort_matmul_bench model.onnx M threads [spin] [min_s]
#include <onnxruntime_cxx_api.h>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <vector>
int main(int argc, char** argv) {
  if (argc < 4) { std::fprintf(stderr, "usage: %s model.onnx M threads [spin] [min_s]\n", argv[0]); return 2; }
  const int M = std::atoi(argv[2]), th = std::atoi(argv[3]);
  const int spin = argc > 4 ? std::atoi(argv[4]) : 1;
  const double min_s = argc > 5 ? std::atof(argv[5]) : 2.0;
  Ort::Env env(ORT_LOGGING_LEVEL_WARNING, "mm");
  Ort::SessionOptions o;
  o.SetIntraOpNumThreads(th);
  o.AddConfigEntry("session.intra_op.allow_spinning", spin ? "1" : "0");
  Ort::Session s(env, argv[1], o);
  auto ti = s.GetInputTypeInfo(0).GetTensorTypeAndShapeInfo().GetShape();
  const int64_t K = ti.back();
  auto to = s.GetOutputTypeInfo(0).GetTensorTypeAndShapeInfo().GetShape();
  const int64_t N = to.back();
  std::vector<float> x((size_t)M * K);
  for (size_t i = 0; i < x.size(); ++i) x[i] = float((i * 2654435761u) % 1000) * 1e-3f - 0.5f;
  int64_t shp[3] = {1, M, K};
  auto mem = Ort::MemoryInfo::CreateCpu(OrtArenaAllocator, OrtMemTypeDefault);
  const char* in[1] = {"x"}; const char* out[1] = {"y"};
  auto once = [&] {
    Ort::Value v = Ort::Value::CreateTensor<float>(mem, x.data(), x.size(), shp, 3);
    auto r = s.Run(Ort::RunOptions{nullptr}, in, &v, 1, out, 1);
  };
  using C = std::chrono::steady_clock;
  for (int i = 0; i < 3; ++i) once();
  auto t0 = C::now(); int it = 0; double el = 0;
  do { once(); ++it; el = std::chrono::duration<double>(C::now() - t0).count(); } while (el < min_s || it < 10);
  const double ms = el * 1e3 / it, gf = 2.0 * M * N * K / (ms * 1e6);
  std::printf("{\"arm\":\"ort\",\"op\":\"gemm\",\"m\":%d,\"n\":%lld,\"k\":%lld,\"threads\":%d,\"spin\":%d,\"ms\":%.4f,\"gflops\":%.2f,\"iters\":%d}\n",
              M, (long long)N, (long long)K, th, spin, ms, gf, it);
  return 0;
}

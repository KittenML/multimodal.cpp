// FLUX CPU Q8_0 kernel: flux_image_3_cpu_q8_matmuls must match GGML's own F32 mul_mat on the dequantized weights
// (FP32 rounding only) for full tiles, token and row tails, T=1 and a K that is not a multiple of the cache block.
#include "flux_image_3.h"
#include "ggml_cpu_backend.h"

#include <ggml.h>
#include <ggml-alloc.h>
#include <ggml-backend.h>

#include <cmath>
#include <cstdio>
#include <random>
#include <vector>

int main() {
  ggml_backend_load_all();
  ggml_backend_t cpu = ggml_backend_init_by_type(GGML_BACKEND_DEVICE_TYPE_CPU, nullptr);
  if (!cpu) return std::puts("FAIL: no CPU backend"), 1;
  vc::media::set_cpu_threads(cpu, 3);
  int failures = 0;
  struct Case { int64_t n, k, t; };
  for (const Case c : {Case{96, 256, 32}, Case{130, 320, 21}, Case{37, 64, 1}, Case{12, 1024, 17}}) {
    ggml_context* ctx = ggml_init({size_t(8) << 20, nullptr, true});
    auto* w = ggml_new_tensor_2d(ctx, GGML_TYPE_Q8_0, c.k, c.n);
    auto* wf = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, c.k, c.n);
    auto* x = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, c.k, c.t);
    auto* y = ggml_mul_mat(ctx, w, x);
    auto* reference = ggml_mul_mat(ctx, wf, x);
    ggml_set_output(y);
    ggml_set_output(reference);
    if (!vc::media::flux_image_3_cpu_q8_matmuls(ctx, y)) {
      std::puts("SKIP: no AVX2/FMA/F16C on this CPU");
      ggml_free(ctx);
      ggml_backend_free(cpu);
      return 0;
    }
    if (y->op != GGML_OP_CUSTOM) { std::puts("FAIL: Q8_0 MUL_MAT was not rewritten"); return 1; }
    auto* graph = ggml_new_graph(ctx);
    ggml_build_forward_expand(graph, y);
    ggml_build_forward_expand(graph, reference);
    auto* buffer = ggml_backend_alloc_ctx_tensors(ctx, cpu);
    std::mt19937 rng(5);
    std::normal_distribution<float> normal(0.f, 1.f);
    std::vector<float> values(size_t(c.n) * c.k), xs(size_t(c.k) * c.t);
    std::vector<uint8_t> packed(ggml_row_size(GGML_TYPE_Q8_0, c.k) * c.n);
    for (auto& v : values) v = 0.05f * normal(rng);
    for (auto& v : xs) v = normal(rng);
    ggml_quantize_chunk(GGML_TYPE_Q8_0, values.data(), packed.data(), 0, c.n, c.k, nullptr);
    ggml_get_type_traits(GGML_TYPE_Q8_0)->to_float(packed.data(), values.data(), int64_t(values.size()));
    ggml_backend_tensor_set(w, packed.data(), 0, packed.size());
    ggml_backend_tensor_set(wf, values.data(), 0, values.size() * sizeof(float));
    ggml_backend_tensor_set(x, xs.data(), 0, xs.size() * sizeof(float));
    auto* allocator = ggml_gallocr_new(ggml_backend_get_default_buffer_type(cpu));
    ggml_gallocr_alloc_graph(allocator, graph);
    ggml_backend_graph_compute(cpu, graph);
    std::vector<float> got(size_t(c.n) * c.t), want(got.size());
    ggml_backend_tensor_get(y, got.data(), 0, got.size() * sizeof(float));
    ggml_backend_tensor_get(reference, want.data(), 0, want.size() * sizeof(float));
    double error = 0, scale = 0;
    for (size_t i = 0; i < got.size(); ++i) {
      error = std::fmax(error, std::fabs(got[i] - want[i]));
      scale = std::fmax(scale, std::fabs(want[i]));
    }
    const bool ok = error <= 1e-5 * scale;
    failures += !ok;
    std::printf("%s n=%lld k=%lld t=%lld max rel diff %.2e\n", ok ? "PASS" : "FAIL", (long long)c.n, (long long)c.k,
                (long long)c.t, error / scale);
    ggml_gallocr_free(allocator);
    ggml_backend_buffer_free(buffer);
    ggml_free(ctx);
  }
  ggml_backend_free(cpu);
  return failures != 0;
}

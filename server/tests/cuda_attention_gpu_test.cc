// Flash attention of the image denoisers on the GPU against the CPU: short and long sequences, with and without a padding
// mask. On NVIDIA some of these shapes take the kernel of tools/ggml_cuda_f16_sums.patch and the others GGML's own.
#include <ggml.h>
#include <ggml-alloc.h>
#include <ggml-backend.h>

#include <cmath>
#include <cstdio>
#include <random>
#include <vector>

namespace {

std::vector<float> attention(ggml_backend_t backend, int queries, int keys, int heads, int padded,
                             const std::vector<float>& q, const std::vector<ggml_fp16_t>& k, const std::vector<ggml_fp16_t>& v) {
  ggml_context* ctx = ggml_init({size_t(1) << 20, nullptr, true});
  auto* query = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, 128, queries, heads);
  auto* key = ggml_new_tensor_3d(ctx, GGML_TYPE_F16, 128, keys, heads);
  auto* value = ggml_new_tensor_3d(ctx, GGML_TYPE_F16, 128, keys, heads);
  auto* mask = padded ? ggml_new_tensor_2d(ctx, GGML_TYPE_F16, keys, queries) : nullptr;
  auto* out = ggml_flash_attn_ext(ctx, query, key, value, mask, 1.f / std::sqrt(128.f), 0.f, 0.f);
  ggml_prec_set_acc(out, GGML_PREC_F32);
  auto* graph = ggml_new_graph(ctx);
  ggml_build_forward_expand(graph, out);
  auto* buffer = ggml_backend_alloc_ctx_tensors(ctx, backend);
  ggml_backend_tensor_set(query, q.data(), 0, ggml_nbytes(query));
  ggml_backend_tensor_set(key, k.data(), 0, ggml_nbytes(key));
  ggml_backend_tensor_set(value, v.data(), 0, ggml_nbytes(value));
  if (mask) {
    std::vector<ggml_fp16_t> m(size_t(keys) * queries, ggml_fp32_to_fp16(0.f));
    for (int i = 0; i < queries; ++i)
      for (int j = keys - padded; j < keys; ++j) m[size_t(i) * keys + j] = ggml_fp32_to_fp16(-INFINITY);
    ggml_backend_tensor_set(mask, m.data(), 0, ggml_nbytes(mask));
  }
  std::vector<float> result;
  if (ggml_backend_graph_compute(backend, graph) == GGML_STATUS_SUCCESS) {
    result.resize(ggml_nelements(out));
    ggml_backend_tensor_get(out, result.data(), 0, ggml_nbytes(out));
  }
  ggml_backend_buffer_free(buffer);
  ggml_free(ctx);
  return result;
}

}  // namespace

int main() {
  ggml_backend_load_all();
  bool ok = true;
  auto* gpu = ggml_backend_init_by_type(GGML_BACKEND_DEVICE_TYPE_GPU, nullptr);
  if (!gpu) {
    std::puts("SKIP no GPU");
    return 77;
  }
  // through the registry: the test then links whether GGML was built with its backends inside or as loadable ones
  ggml_backend_t cpu = ggml_backend_init_by_type(GGML_BACKEND_DEVICE_TYPE_CPU, nullptr);
  std::mt19937 rng(5);
  std::normal_distribution<float> normal(0.f, 1.f);
  // queries, keys, padded keys (masked out, as after a short prompt); below 128 queries GGML's own kernels run
  const struct { int queries, keys, padded; } shapes[] = {{1, 205, 0},   {64, 205, 0},  {127, 205, 0}, {128, 205, 0},
                                                          {129, 65, 0},  {333, 410, 0}, {300, 1, 0},   {64, 205, 77},
                                                          {128, 205, 77}, {256, 333, 77}};
  constexpr int heads = 3;
  for (const auto& s : shapes) {
    std::vector<float> q(size_t(128) * s.queries * heads);
    for (auto& x : q) x = 3.f * normal(rng);
    std::vector<ggml_fp16_t> k(size_t(128) * s.keys * heads), v(k.size());
    for (auto& x : k) x = ggml_fp32_to_fp16(normal(rng));
    for (auto& x : v) x = ggml_fp32_to_fp16(normal(rng));
    const auto want = attention(cpu, s.queries, s.keys, heads, s.padded, q, k, v);
    const auto got = attention(gpu, s.queries, s.keys, heads, s.padded, q, k, v);
    double error = 0, size = 0;
    for (size_t i = 0; i < std::min(want.size(), got.size()); ++i) {
      error += std::pow(double(got[i]) - want[i], 2);
      size += std::pow(double(want[i]), 2);
    }
    const double relative = std::sqrt(error / size);
    // GGML's kernels may add the weighted values in F16; 5e-3 is above what they lose here
    const bool pass = !got.empty() && want.size() == got.size() && relative <= 5e-3;
    std::printf("%s %4d queries, %4d keys, %2d padded: error %.2e\n", pass ? "PASS" : "FAIL", s.queries, s.keys, s.padded,
                relative);
    ok &= pass;
  }
  ggml_backend_free(cpu);
  ggml_backend_free(gpu);
  return ok ? 0 : 1;
}

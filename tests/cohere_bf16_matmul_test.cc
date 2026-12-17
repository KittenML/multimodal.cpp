#include "../models/cohere_asr/bf16_matmul.h"

#include "../models/cohere_asr/cpu_backend.h"

#include <cmath>
#include <cstdint>
#include <iostream>
#include <memory>
#include <random>
#include <vector>

namespace {

// Compares the runner's BF16 product with ggml_mul_mat for one shape. Both round x to BF16, so
// each product is exact and the results differ only by F32 summation order.
bool matches(ggml_backend_t backend, int64_t k, int64_t m, int64_t n, bool bf16_input, std::mt19937& rng) {
  const std::unique_ptr<ggml_context, decltype(&ggml_free)> ctx(
      ggml_init({64 * ggml_tensor_overhead() + ggml_graph_overhead(), nullptr, true}), ggml_free);
  auto* weight = ggml_new_tensor_2d(ctx.get(), GGML_TYPE_BF16, k, m);
  auto* x = ggml_new_tensor_2d(ctx.get(), bf16_input ? GGML_TYPE_BF16 : GGML_TYPE_F32, k, n);
  auto* ours = mm_cohere_asr::bf16_matmul(ctx.get(), weight, x);
  auto* reference = ggml_mul_mat(ctx.get(), weight, x);
  auto* graph = ggml_new_graph(ctx.get());
  ggml_build_forward_expand(graph, ours);
  ggml_build_forward_expand(graph, reference);
  const std::unique_ptr<ggml_backend_buffer, decltype(&ggml_backend_buffer_free)> buffer(
      ggml_backend_alloc_ctx_tensors(ctx.get(), backend), ggml_backend_buffer_free);
  if (!buffer) return false;

  std::normal_distribution<float> normal;
  std::vector<ggml_bf16_t> weights(k * m);
  for (auto& value : weights) value = ggml_fp32_to_bf16(normal(rng));
  ggml_backend_tensor_set(weight, weights.data(), 0, ggml_nbytes(weight));
  std::vector<float> inputs(k * n);
  for (auto& value : inputs) value = 4 * normal(rng);
  if (bf16_input) {
    std::vector<ggml_bf16_t> rounded(inputs.size());
    ggml_fp32_to_bf16_row(inputs.data(), rounded.data(), static_cast<int64_t>(rounded.size()));
    ggml_backend_tensor_set(x, rounded.data(), 0, ggml_nbytes(x));
  } else {
    ggml_backend_tensor_set(x, inputs.data(), 0, ggml_nbytes(x));
  }
  if (ggml_backend_graph_compute(backend, graph) != GGML_STATUS_SUCCESS) return false;

  std::vector<float> got(m * n), want(m * n);
  ggml_backend_tensor_get(ours, got.data(), 0, ggml_nbytes(ours));
  ggml_backend_tensor_get(reference, want.data(), 0, ggml_nbytes(reference));
  for (int64_t col = 0; col < n; ++col) {
    for (int64_t row = 0; row < m; ++row) {
      // Bound the summation error by the magnitude of the terms, not of the result.
      double magnitude = 0;
      for (int64_t i = 0; i < k; ++i) {
        magnitude += std::fabs(ggml_bf16_to_fp32(weights[row * k + i]) * inputs[col * k + i]);
      }
      const auto index = col * m + row;
      if (!std::isfinite(got[index]) || std::fabs(got[index] - want[index]) > 1e-5 * magnitude + 1e-6) {
        std::cerr << "Cohere BF16 product mismatch k=" << k << " m=" << m << " n=" << n << " at row " << row
                  << " column " << col << ": " << got[index] << " vs " << want[index] << '\n';
        return false;
      }
    }
  }
  return true;
}

}  // namespace

int main() {
  const std::unique_ptr<ggml_backend, decltype(&ggml_backend_free)> backend(
      mm_cohere_asr::init_cpu_backend(), ggml_backend_free);
  if (!backend) return 1;
  std::cout << "Arm BF16 kernel: " << (mm_cohere_asr::has_bf16_matmul_kernel() ? "yes" : "no") << '\n';
  std::mt19937 rng(7);
  // Row and column counts that leave every tail size, and depths that span one or many panels.
  for (const int64_t k : {8, 72, 1024, 5120}) {
    for (const int64_t m : {1, 7, 64, 133}) {
      for (const int64_t n : {1, 2, 3, 4, 6, 13}) {
        if (!matches(backend.get(), k, m, n, false, rng)) return 1;
      }
    }
  }
  if (!matches(backend.get(), 1024, 96, 5, true, rng)) return 1;
  return 0;
}

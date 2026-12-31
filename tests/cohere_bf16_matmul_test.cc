#include "../models/cohere_asr/bf16_matmul.h"

#include "../models/cohere_asr/cpu_backend.h"

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <iostream>
#include <memory>
#include <random>
#include <vector>

namespace {

// Compares the CPU product with ggml_mul_mat, allowing a different F32 summation order.
bool matches(ggml_backend_t backend, int64_t k, int64_t m, int64_t n, bool bf16_input, std::mt19937& rng,
             ggml_type weight_type = GGML_TYPE_BF16, bool strided = false) {
  const std::unique_ptr<ggml_context, decltype(&ggml_free)> ctx(
      ggml_init({64 * ggml_tensor_overhead() + ggml_graph_overhead(), nullptr, true}), ggml_free);
  auto* weight = ggml_new_tensor_2d(ctx.get(), weight_type, k, m);
  const int64_t stride = strided ? k + 8 : k;
  auto* input = ggml_new_tensor_2d(ctx.get(), bf16_input ? GGML_TYPE_BF16 : GGML_TYPE_F32, stride, n);
  auto* x = strided ? ggml_view_2d(ctx.get(), input, k, n, input->nb[1], 0) : input;
  auto* ours = mm_cohere_asr::cpu_matmul(ctx.get(), weight, x);
  // The kernel rounds x to BF16 for BF16 weights. Give ggml_mul_mat the same rounded x: on Arm without FEAT_BF16
  // the matmul added by tools/ggml_arm_bf16.patch can otherwise multiply the F32 values as they are.
  auto* rounded = weight_type == GGML_TYPE_BF16 && !bf16_input ? ggml_cast(ctx.get(), x, GGML_TYPE_BF16) : x;
  auto* reference = ggml_mul_mat(ctx.get(), weight, rounded);
  auto* graph = ggml_new_graph(ctx.get());
  ggml_build_forward_expand(graph, ours);
  ggml_build_forward_expand(graph, reference);
  const std::unique_ptr<ggml_backend_buffer, decltype(&ggml_backend_buffer_free)> buffer(
      ggml_backend_alloc_ctx_tensors(ctx.get(), backend), ggml_backend_buffer_free);
  if (!buffer) return false;

  std::normal_distribution<float> normal;
  std::vector<float> weights(k * m);
  for (auto& value : weights) value = normal(rng);
  std::vector<std::byte> packed(ggml_nbytes(weight));
  ggml_quantize_chunk(weight_type, weights.data(), packed.data(), 0, m, k, nullptr);
  ggml_backend_tensor_set(weight, packed.data(), 0, packed.size());
  const auto dequantize = ggml_get_type_traits(weight_type)->to_float;
  for (int64_t r = 0; r < m; ++r) dequantize(packed.data() + r * weight->nb[1], weights.data() + r * k, k);
  std::vector<float> inputs(stride * n);
  for (auto& value : inputs) value = 4 * normal(rng);
  if (bf16_input) {
    std::vector<ggml_bf16_t> rounded(inputs.size());
    ggml_fp32_to_bf16_row(inputs.data(), rounded.data(), static_cast<int64_t>(rounded.size()));
    ggml_backend_tensor_set(input, rounded.data(), 0, ggml_nbytes(input));
  } else {
    ggml_backend_tensor_set(input, inputs.data(), 0, ggml_nbytes(input));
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
        magnitude += std::fabs(weights[row * k + i] * inputs[col * stride + i]);
      }
      const auto index = col * m + row;
      if (!std::isfinite(got[index]) || std::fabs(got[index] - want[index]) > 1e-5 * magnitude + 1e-6) {
        std::cerr << "Cohere " << ggml_type_name(weight_type) << " product mismatch k=" << k << " m=" << m
                  << " n=" << n << " at row " << row << " column " << col << ": " << got[index] << " vs "
                  << want[index] << '\n';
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
  const auto reg = ggml_backend_dev_backend_reg(ggml_backend_get_device(backend.get()));
  const auto set_threads = reinterpret_cast<ggml_backend_set_n_threads_t>(
      ggml_backend_reg_get_proc_address(reg, "ggml_backend_set_n_threads"));
  if (set_threads) set_threads(backend.get(), 4);
  std::cout << "Cohere CPU matrix kernel: " << (mm_cohere_asr::has_cpu_matmul_kernel() ? "yes" : "no") << '\n';
  std::cout << "Arm BF16 instructions: " << (mm_cohere_asr::has_arm_bf16_instructions() ? "yes" : "no") << '\n';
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
  // Exercise full AMX tiles, a partial activation tile, and F32 and BF16 strided inputs.
  for (const auto weight_type : {GGML_TYPE_BF16, GGML_TYPE_Q8_0}) {
    if (!matches(backend.get(), 32, 16, 16, false, rng, weight_type)) return 1;
    if (!matches(backend.get(), 128, 48, 17, false, rng, weight_type, true)) return 1;
    if (!matches(backend.get(), 768, 64, 33, true, rng, weight_type, true)) return 1;
  }
  if (!matches(backend.get(), 72, 7, 3, false, rng, GGML_TYPE_BF16, true)) return 1;
  if (!matches(backend.get(), 72, 7, 3, true, rng, GGML_TYPE_BF16, true)) return 1;
  // Wider products, past one block of columns: encoder frames against the largest depth.
  if (!matches(backend.get(), 5120, 40, 41, false, rng)) return 1;
  if (!matches(backend.get(), 1280, 133, 140, true, rng)) return 1;
  return 0;
}

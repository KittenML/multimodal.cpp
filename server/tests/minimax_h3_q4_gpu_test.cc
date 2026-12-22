// A MiniMax-H3 block with Q4_K weights on the GPU against the CPU. The gated activations are so large that the sum of 32 of
// them passes the largest FP16 value, 65504, as it does in some text rows of real requests.
#include "minimax_h3_image.h"

#include <ggml.h>
#include <ggml-alloc.h>
#include <ggml-backend.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <random>
#include <vector>

namespace {

constexpr int64_t kHidden = 5376, kHeads = 56, kHeadWidth = 128, kGated = 14336, kTokens = 37, kRows = 1021;

std::vector<float> run(ggml_backend_t backend, bool fused) {
  ggml_context* ctx = ggml_init({size_t(8) << 20, nullptr, true});
  std::mt19937 rng(7);
  std::normal_distribution<float> normal(0.f, 1.f);
  std::vector<std::pair<ggml_tensor*, std::vector<char>>> data;
  // Many different rows: with few, the gated values repeat, and the rounding errors of equal sums add up.
  const auto matrix = [&](int64_t inputs, int64_t outputs, float mean) {
    std::vector<float> values(inputs * kRows);
    for (auto& value : values) value = mean + 0.02f * normal(rng);
    std::vector<char> rows(ggml_row_size(GGML_TYPE_Q4_K, inputs) * kRows);
    ggml_quantize_chunk(GGML_TYPE_Q4_K, values.data(), rows.data(), 0, kRows, inputs, nullptr);
    auto* tensor = ggml_new_tensor_2d(ctx, GGML_TYPE_Q4_K, inputs, outputs);
    std::vector<char> bytes(ggml_nbytes(tensor));
    for (size_t at = 0; at < bytes.size(); at += rows.size())
      std::copy_n(rows.data(), std::min(rows.size(), bytes.size() - at), bytes.data() + at);
    data.emplace_back(tensor, std::move(bytes));
    return tensor;
  };
  const auto floats = [&](ggml_tensor* tensor, float mean, float spread) {
    std::vector<char> bytes(ggml_nbytes(tensor));
    for (int64_t i = 0; i < ggml_nelements(tensor); ++i) reinterpret_cast<float*>(bytes.data())[i] = mean + spread * normal(rng);
    data.emplace_back(tensor, std::move(bytes));
    return tensor;
  };
  const auto vector = [&](int64_t count) { return floats(ggml_new_tensor_1d(ctx, GGML_TYPE_F32, count), 1, 0); };
  vc::media::MiniMaxH3ImageBlockWeights weights{};
  weights.attention_norm = vector(kHidden);
  weights.feed_forward_norm = vector(kHidden);
  weights.query_norm = vector(kHeadWidth);
  weights.key_norm = vector(kHeadWidth);
  weights.query = matrix(kHidden, kHeads * kHeadWidth, 0);
  weights.key = matrix(kHidden, kHeads * kHeadWidth, 0);
  weights.value = matrix(kHidden, kHeads * kHeadWidth, 0);
  weights.attention_output = matrix(kHeads * kHeadWidth, kHidden, 0);
  weights.feed_forward_input = matrix(kHidden, 2 * kGated, 0.02f);  // the mean makes all gated values large and positive
  weights.feed_forward_output = matrix(kGated, kHidden, 0);
  auto* hidden = floats(ggml_new_tensor_2d(ctx, GGML_TYPE_F32, kHidden, kTokens), 1, 0.5f);
  auto* modulation = floats(ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 6 * kHidden, 3), 1, 0);
  auto* cosine = floats(ggml_new_tensor_3d(ctx, GGML_TYPE_F32, 96, 1, kTokens), 1, 0);
  auto* sine = floats(ggml_new_tensor_3d(ctx, GGML_TYPE_F32, 96, 1, kTokens), 0, 0);
  auto* rows = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, kTokens);
  data.emplace_back(rows, std::vector<char>(ggml_nbytes(rows)));
  auto* output = vc::media::minimax_h3_image_block(ctx, hidden, modulation, rows, cosine, sine, weights, false, fused);
  auto* graph = ggml_new_graph(ctx);
  ggml_build_forward_expand(graph, output);
  std::vector<float> result;
  if (auto* buffer = ggml_backend_alloc_ctx_tensors(ctx, backend)) {
    for (const auto& [tensor, bytes] : data) ggml_backend_tensor_set(tensor, bytes.data(), 0, bytes.size());
    auto* allocator = ggml_gallocr_new(ggml_backend_get_default_buffer_type(backend));
    if (ggml_gallocr_alloc_graph(allocator, graph) && ggml_backend_graph_compute(backend, graph) == GGML_STATUS_SUCCESS) {
      result.resize(ggml_nelements(output));
      ggml_backend_tensor_get(output, result.data(), 0, ggml_nbytes(output));
    }
    ggml_gallocr_free(allocator);
    ggml_backend_buffer_free(buffer);
  }
  ggml_free(ctx);
  return result;
}

}  // namespace

int main() {
  ggml_backend_load_all();
  ggml_backend_t gpu = ggml_backend_init_by_type(GGML_BACKEND_DEVICE_TYPE_GPU, nullptr);
  if (!gpu) return std::puts("SKIP no GPU"), 77;
  ggml_backend_t cpu = ggml_backend_init_by_type(GGML_BACKEND_DEVICE_TYPE_CPU, nullptr);
  if (!cpu) return std::puts("FAIL no CPU backend"), 1;
  const auto want = run(cpu, false);
  bool ok = !want.empty();
  for (const bool fused : {false, true}) {
    if (fused && !vc::media::minimax_h3_image_fused_supported(gpu)) break;
    const auto got = run(gpu, fused);
    double error = 0, size = 0;
    size_t bad = want.size() - std::min(want.size(), got.size());
    for (size_t i = 0; i < std::min(want.size(), got.size()); ++i) {
      if (!std::isfinite(got[i])) { ++bad; continue; }
      error += std::pow(double(got[i]) - want[i], 2);
      size += std::pow(double(want[i]), 2);
    }
    const double relative = size > 0 ? std::sqrt(error / size) : 1;
    const bool pass = !bad && relative < 0.02;
    std::printf("%s fused attention %d: %zu of %zu values not finite, error %.2e\n", pass ? "PASS" : "FAIL", int(fused), bad, want.size(), relative);
    ok &= pass;
  }
  ggml_backend_free(cpu);
  ggml_backend_free(gpu);
  return ok ? 0 : 1;
}

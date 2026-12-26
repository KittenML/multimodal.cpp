// A MiniMax-H3 block on the GPU against the CPU: as a graph with Q4_K weights, and in the block kernels with Q8_0, BF16
// and F16 weights. The gated activations are so large that the sum of 32 of them passes the largest FP16 value, 65504, as it does in
// some text rows of real requests.
#include "gpu_block.h"
#include "minimax_h3_image.h"
#include "packed_weights.h"

#include <ggml.h>
#include <ggml-alloc.h>
#include <ggml-backend.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <string>
#include <vector>

namespace {

constexpr int64_t kHidden = 5376, kHeads = 56, kHeadWidth = 128, kGated = 14336, kTokens = 165, kRows = 1021;

std::vector<float> run(ggml_backend_t backend, ggml_type type, bool fused, const vc::media::GpuBlockFunctions* kernels = nullptr,
                       ggml_type norm = GGML_TYPE_F32, bool broken = false, bool packed = false) {
  ggml_context* ctx = ggml_init({size_t(8) << 20, nullptr, true});
  std::mt19937 rng(7);
  std::normal_distribution<float> normal(0.f, 1.f);
  std::vector<std::pair<ggml_tensor*, std::vector<char>>> data;
  // Many different rows: with few, the gated values repeat, and the rounding errors of equal sums add up.
  const auto matrix = [&](int64_t inputs, int64_t outputs, float mean) {
    std::vector<float> values(inputs * kRows);
    for (auto& value : values) value = mean + 0.02f * normal(rng);
    if (type == GGML_TYPE_BF16)  // sizes from below the smallest FP16 number to eight, of which few FP16 bits are left at the lower end
      for (size_t i = 0; i < values.size(); i += 61) values[i] = std::ldexp(values[i], int(i / 61 % 40) - 28);
    std::vector<char> rows(ggml_row_size(type, inputs) * kRows);
    ggml_quantize_chunk(type, values.data(), rows.data(), 0, kRows, inputs, nullptr);
    if (packed) {
      const auto* from = reinterpret_cast<const uint16_t*>(rows.data());
      std::vector<char> small(rows.size() / (2 * vc::media::kPackedValues) * vc::media::kPackedBytes);
      auto* to = reinterpret_cast<uint8_t*>(small.data());
      for (size_t group = 0; group < rows.size() / (2 * vc::media::kPackedValues); ++group)
        if (!vc::media::pack_bf16(std::span<const uint16_t, vc::media::kPackedValues>(from + group * vc::media::kPackedValues, vc::media::kPackedValues),
                                  std::span<uint8_t, vc::media::kPackedBytes>(to + group * vc::media::kPackedBytes, vc::media::kPackedBytes)))
          std::puts("FAIL a weight cannot be packed"), std::exit(1);
      rows = std::move(small);
    }
    auto* tensor = packed ? ggml_new_tensor_2d(ctx, GGML_TYPE_I8, inputs / vc::media::kPackedValues * vc::media::kPackedBytes, outputs)
                          : ggml_new_tensor_2d(ctx, type, inputs, outputs);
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
  const auto vector = [&](int64_t count) {
    std::vector<float> values(count);
    for (auto& value : values) value = 1 + 0.1f * normal(rng);
    auto* tensor = ggml_new_tensor_1d(ctx, norm, count);
    std::vector<char> bytes(ggml_nbytes(tensor));
    ggml_quantize_chunk(norm, values.data(), bytes.data(), 0, 1, count, nullptr);
    data.emplace_back(tensor, std::move(bytes));
    return tensor;
  };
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
  auto* modulation = floats(ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 6 * kHidden, 3), 1, 0.1f);
  auto* cosine = floats(ggml_new_tensor_3d(ctx, GGML_TYPE_F32, 96, 1, kTokens), 0, 1);
  auto* sine = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, 96, 1, kTokens);
  std::vector<float> angles(96 * kTokens), sines(96 * kTokens);
  std::vector<int32_t> index(kTokens);
  for (int64_t token = 0; token < kTokens; ++token) {
    index[token] = int32_t(token % 3);
    for (int64_t i = 0; i < 48; ++i) {
      const float angle = float(token) * 0.37f / float(i + 1);
      angles[token * 96 + i] = angles[token * 96 + i + 48] = std::cos(angle);
      sines[token * 96 + i + 48] = std::sin(angle);
      sines[token * 96 + i] = -std::sin(angle);
    }
  }
  const auto bytes_of = [](const auto& values) {
    const auto* data = reinterpret_cast<const char*>(values.data());
    return std::vector<char>(data, data + values.size() * sizeof(values[0]));
  };
  data.back().second = bytes_of(angles);
  data.emplace_back(sine, bytes_of(sines));
  auto* rows = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, kTokens);
  data.emplace_back(rows, bytes_of(index));
  vc::media::GpuBlock block{weights.attention_norm, weights.query, weights.key, weights.value, weights.query_norm, weights.key_norm,
                            weights.attention_output, weights.feed_forward_norm, weights.feed_forward_input, weights.feed_forward_output,
                            hidden, modulation, rows, cosine, sine, nullptr, 1e-5f};
  if (kernels) block.scratch = ggml_new_tensor_1d(ctx, GGML_TYPE_I8, std::max(kernels->scratch(&block, kTokens), size_t(1) << 20));
  auto* output = kernels ? nullptr : vc::media::minimax_h3_image_block(ctx, hidden, modulation, rows, cosine, sine, weights, false, fused);
  auto* graph = ggml_new_graph(ctx);
  if (output) ggml_build_forward_expand(graph, output);
  std::vector<float> result;
  if (auto* buffer = ggml_backend_alloc_ctx_tensors(ctx, backend)) {
    for (const auto& [tensor, bytes] : data) ggml_backend_tensor_set(tensor, bytes.data(), 0, bytes.size());
    if (broken) {
      const float value = NAN;
      ggml_backend_tensor_set(hidden, &value, (5 * kHidden + 700) * sizeof(value), sizeof(value));
    }
    if (kernels) {
      for (const auto* matrix : {weights.query, weights.key, weights.value, weights.attention_output, weights.feed_forward_input,
                                 weights.feed_forward_output})
        kernels->weights(backend, matrix, block.scratch);
      kernels->run(backend, &block);
      ggml_backend_synchronize(backend);
      result.resize(ggml_nelements(hidden));
      ggml_backend_tensor_get(hidden, result.data(), 0, ggml_nbytes(hidden));
      ggml_backend_buffer_free(buffer);
      ggml_free(ctx);
      return result;
    }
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
  bool ok = true;
  const auto check = [&](const char* what, const std::vector<float>& want, const std::vector<float>& got, double limit) {
    double error = 0, size = 0;
    size_t bad = want.empty() + want.size() - std::min(want.size(), got.size());
    for (size_t i = 0; i < std::min(want.size(), got.size()); ++i) {
      if (!std::isfinite(got[i])) { ++bad; continue; }
      error += std::pow(double(got[i]) - want[i], 2);
      size += std::pow(double(want[i]), 2);
    }
    const double relative = size > 0 ? std::sqrt(error / size) : 1;
    const bool pass = !bad && relative < limit;
    std::printf("%s %s: %zu of %zu values not finite, error %.2e\n", pass ? "PASS" : "FAIL", what, bad, want.size(), relative);
    ok &= pass;
  };
  const auto want = run(cpu, GGML_TYPE_Q4_K, false);
  check("Q4_K", want, run(gpu, GGML_TYPE_Q4_K, false), 0.02);
  if (vc::media::minimax_h3_image_fused_supported(gpu)) check("Q4_K, fused attention", want, run(gpu, GGML_TYPE_Q4_K, true), 0.02);
  if (const auto* kernels = vc::media::gpu_block_functions(gpu)) {
    check("Q8_0, block kernels", run(cpu, GGML_TYPE_Q8_0, false), run(gpu, GGML_TYPE_Q8_0, true, kernels), 0.02);
    for (const auto norm : {GGML_TYPE_F32, GGML_TYPE_BF16})
      check(norm == GGML_TYPE_F32 ? "BF16, block kernels" : "BF16 with BF16 norms, block kernels",
            run(cpu, GGML_TYPE_BF16, false, nullptr, norm), run(gpu, GGML_TYPE_BF16, true, kernels, norm), 0.01);
    for (const auto norm : {GGML_TYPE_F32, GGML_TYPE_BF16}) {
      const auto plain = run(gpu, GGML_TYPE_BF16, true, kernels, norm), packed = run(gpu, GGML_TYPE_BF16, true, kernels, norm, false, true);
      const bool pass = !plain.empty() && plain.size() == packed.size() && !std::memcmp(plain.data(), packed.data(), plain.size() * sizeof(float));
      std::printf("%s BF16 weights in 13 bits: the same %zu values\n", pass ? "PASS" : "FAIL", plain.size());
      ok &= pass;
    }
    check("F16, block kernels", run(cpu, GGML_TYPE_F16, false), run(gpu, GGML_TYPE_F16, true, kernels), 0.01);
    for (const auto type : {GGML_TYPE_Q8_0, GGML_TYPE_BF16, GGML_TYPE_F16}) {  // one NaN must not turn into a finite, wrong picture
      const auto got = run(gpu, type, true, kernels, GGML_TYPE_F32, true);
      const auto finite = std::count_if(got.begin(), got.end(), [](float value) { return std::isfinite(value); });
      const bool pass = !got.empty() && finite == 0;
      std::printf("%s %s, one NaN in: %zu of %zu values finite\n", pass ? "PASS" : "FAIL", ggml_type_name(type), size_t(finite), got.size());
      ok &= pass;
    }
  } else {
    const std::string card = ggml_backend_dev_description(ggml_backend_get_device(gpu));
    for (const char* series : {"GeForce RTX 30", "GeForce RTX 40", "GeForce RTX 50"})
      if (card.find(series) != card.npos) ok = false, std::printf("FAIL no block kernels on %s\n", card.c_str());
  }
  ggml_backend_free(cpu);
  ggml_backend_free(gpu);
  return ok ? 0 : 1;
}

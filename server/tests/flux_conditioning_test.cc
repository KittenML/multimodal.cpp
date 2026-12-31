// FLUX BF16 conditioning: with no transformer blocks the denoiser is time embedding, modulation and output projection.
// Both graph layouts must round every step of that to BF16 as the published pipeline does (compared with plain loops).
#include "flux_image_3.h"
#include "ggml_cpu_backend.h"

#include <ggml.h>
#include <ggml-alloc.h>
#include <ggml-backend.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdio>
#include <random>
#include <vector>

using Values = std::vector<float>;

int main() {
  constexpr int64_t kHidden = 3072, kTime = 256, kLatent = 128, kTokens = 3;
  ggml_backend_load_all();
  ggml_backend_t cpu = ggml_backend_init_by_type(GGML_BACKEND_DEVICE_TYPE_CPU, nullptr);
  if (!cpu) return std::puts("FAIL: no CPU backend"), 1;
  vc::media::set_cpu_threads(cpu, 4);
  ggml_context* ctx = ggml_init({size_t(1) << 20, nullptr, true});
  const auto matrix = [&](int64_t input, int64_t output) { return ggml_new_tensor_2d(ctx, GGML_TYPE_F32, input, output); };
  vc::media::FluxImage3DenoiserWeights weights{};
  weights.time_in = matrix(kTime, kHidden);
  weights.time_out = matrix(kHidden, kHidden);
  weights.reference_time_in = matrix(kTime, kHidden);
  weights.reference_time_out = matrix(kHidden, kHidden);
  weights.final_modulation = matrix(kHidden, 2 * kHidden);
  weights.final_projection = matrix(kHidden, kLatent);
  std::array<vc::media::FluxImage3Stream, 3> streams{};
  streams[0].tokens = matrix(kHidden, kTokens);  // already at the model width, so there is no input projection
  streams[0].timesteps = matrix(kTime, 1);
  streams[0].early_modulation = streams[0].joint_modulation = matrix(kHidden, 3 * kHidden);
  auto* target_time = matrix(kTime, 1);
  std::array<ggml_tensor*, 3> outputs;  // plain and fused layout with rounding, then without rounding
  auto* graph = ggml_new_graph(ctx);
  for (int i = 0; i < 3; ++i) {
    outputs[i] = vc::media::flux_image_3_denoiser(ctx, streams, {}, target_time, weights, false, 1.0f, i == 1, i < 2);
    ggml_set_output(outputs[i]);
    ggml_build_forward_expand(graph, outputs[i]);
  }
  auto* buffer = ggml_backend_alloc_ctx_tensors(ctx, cpu);
  std::mt19937 rng(7);
  const auto fill = [&](ggml_tensor* tensor, float scale) {
    std::normal_distribution<float> normal(0.f, scale);
    Values values(ggml_nelements(tensor));
    for (auto& value : values) value = ggml_bf16_to_fp32(ggml_fp32_to_bf16(normal(rng)));
    ggml_backend_tensor_set(tensor, values.data(), 0, ggml_nbytes(tensor));
    return values;
  };
  const auto time_in = fill(weights.time_in, 0.06f), time_out = fill(weights.time_out, 0.02f), next_in = fill(weights.reference_time_in, 0.06f),
             next_out = fill(weights.reference_time_out, 0.02f), modulation = fill(weights.final_modulation, 0.01f),
             projection = fill(weights.final_projection, 0.02f), tokens = fill(streams[0].tokens, 1.f), time = fill(streams[0].timesteps, 0.7f),
             next = fill(target_time, 0.7f);
  fill(streams[0].early_modulation, 0.01f);

  const auto rounded = [](Values values) {
    for (auto& value : values) value = ggml_bf16_to_fp32(ggml_fp32_to_bf16(value));
    return values;
  };
  const auto multiply = [](const Values& matrix, const Values& input) {
    Values result(matrix.size() / input.size());
    for (size_t row = 0; row < result.size(); ++row) {
      double sum = 0;
      for (size_t i = 0; i < input.size(); ++i) sum += double(matrix[row * input.size() + i]) * input[i];
      result[row] = float(sum);
    }
    return result;
  };
  const auto silu = [](Values values) {
    for (auto& value : values) value = value / (1.f + std::exp(-value));
    return values;
  };
  const auto embed = [&](const Values& first, const Values& second, const Values& input) {
    return rounded(multiply(second, rounded(silu(rounded(multiply(first, input))))));
  };
  auto condition = embed(time_in, time_out, time);
  const auto target = embed(next_in, next_out, next);
  for (size_t i = 0; i < condition.size(); ++i) condition[i] += target[i];
  const auto shift_scale = rounded(multiply(modulation, rounded(silu(rounded(condition)))));
  Values want;
  for (int64_t token = 0; token < kTokens; ++token) {
    Values row(tokens.begin() + token * kHidden, tokens.begin() + (token + 1) * kHidden);
    double mean = 0, variance = 0;
    for (float value : row) mean += value / double(kHidden);
    for (float value : row) variance += (value - mean) * (value - mean) / double(kHidden);
    for (int64_t i = 0; i < kHidden; ++i) {
      const float gain = ggml_bf16_to_fp32(ggml_fp32_to_bf16(1.f + shift_scale[kHidden + i]));
      row[i] = float((row[i] - mean) / std::sqrt(variance + 1e-6)) * gain + shift_scale[i];
    }
    const auto latent = multiply(projection, row);
    want.insert(want.end(), latent.begin(), latent.end());
  }

  auto* allocator = ggml_gallocr_new(ggml_backend_get_default_buffer_type(cpu));
  bool ok = vc::media::flux_image_3_bfloat_conditioning_supported(cpu) && ggml_gallocr_alloc_graph(allocator, graph) &&
            ggml_backend_graph_compute(cpu, graph) == GGML_STATUS_SUCCESS;
  if (ok) {
    std::array<double, 3> error{};
    for (int i = 0; i < 3; ++i) {
      Values got(want.size());
      ggml_backend_tensor_get(outputs[i], got.data(), 0, ggml_nbytes(outputs[i]));
      for (size_t k = 0; k < want.size(); ++k) error[i] = std::max(error[i], double(std::fabs(got[k] - want[k])));
    }
    // A different sum order may round single entries of a vector to the neighbour, so not exactly zero.
    ok = std::max(error[0], error[1]) < 0.1 * error[2];
    std::printf("%s BF16 conditioning: max error plain %.2e fused %.2e, without rounding %.2e\n", ok ? "PASS" : "FAIL", error[0], error[1], error[2]);
  }
  ggml_gallocr_free(allocator);
  ggml_backend_buffer_free(buffer);
  ggml_free(ctx);
  ggml_backend_free(cpu);
  return ok ? 0 : 1;
}

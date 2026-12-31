// FLUX fused block: flash attention, one four-axis RoPE op and the merged input projection must give the plain block's
// output. Weights are the same matrices in both layouts, with query and key moved to half-split rotary order.
#include "flux_image_3.h"
#include "ggml_cpu_backend.h"

#include <ggml.h>
#include <ggml-alloc.h>
#include <ggml-backend.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <random>
#include <vector>

int main() {
  constexpr int64_t kHidden = 3072, kMlp = 9216, kHead = 128, kTokens = 12, kFirst = 5;
  constexpr float kSpatialScale = 0.5f;
  ggml_backend_load_all();
  ggml_backend_t cpu = ggml_backend_init_by_type(GGML_BACKEND_DEVICE_TYPE_CPU, nullptr);
  if (!cpu) return std::puts("FAIL: no CPU backend"), 1;
  vc::media::set_cpu_threads(cpu, 4);
  ggml_context* ctx = ggml_init({size_t(8) << 20, nullptr, true});
  std::mt19937 rng(11);
  std::normal_distribution<float> normal(0.f, 1.f);

  auto* fused_in = ggml_new_tensor_2d(ctx, GGML_TYPE_Q8_0, kHidden, 3 * kHidden + 2 * kMlp);
  const auto part = [&](int64_t row, int64_t rows) {
    return ggml_view_2d(ctx, fused_in, kHidden, rows, fused_in->nb[1], row * fused_in->nb[1]);
  };
  const auto matrix = [&](int64_t input, int64_t output) { return ggml_new_tensor_2d(ctx, GGML_TYPE_Q8_0, input, output); };
  const auto vector = [&](int64_t count) { return ggml_new_tensor_2d(ctx, GGML_TYPE_F32, count, 1); };
  vc::media::FluxImage3BlockWeights plain{}, fused{};
  plain.query = matrix(kHidden, kHidden);
  plain.key = matrix(kHidden, kHidden);
  plain.value = part(2 * kHidden, kHidden);
  plain.mlp_in = part(3 * kHidden, 2 * kMlp);
  plain.query_norm = vector(kHead);
  plain.key_norm = vector(kHead);
  plain.attention_out = fused.attention_out = matrix(kHidden, kHidden);
  plain.mlp_out = fused.mlp_out = matrix(kMlp, kHidden);
  fused.fused_in = fused_in;
  fused.query_norm = vector(kHead);
  fused.key_norm = vector(kHead);

  auto* hidden = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, kHidden, kTokens);
  // Two runs of tokens with their own modulation: per token for the plain block, per segment for the fused one.
  std::array<ggml_tensor*, 3> modulation;  // shift, scale, gate
  for (auto*& row : modulation) row = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, kHidden, 2);
  const auto per_token = [&](ggml_tensor* rows) {
    const auto run = [&](int64_t index, int64_t tokens) {
      return ggml_repeat_4d(ctx, ggml_view_2d(ctx, rows, kHidden, 1, rows->nb[1], index * rows->nb[1]), kHidden, tokens, 1, 1);
    };
    return ggml_concat(ctx, run(0, kFirst), run(1, kTokens - kFirst), 1);
  };
  vc::media::FluxImage3Positions axes, table, adjacent;
  for (auto*& axis : axes.axes) axis = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, kTokens);
  table.axes[0] = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, 4 * kTokens);
  table.factors = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, kHead / 2);
  constexpr int64_t kPositions = 4 * (kHidden / kHead);
  adjacent.interleaved = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, kTokens * kPositions);

  std::array<vc::media::FluxImage3Segment, 2> segments;
  for (int64_t i = 0; i < 2; ++i) {
    const auto row = [&](ggml_tensor* rows) { return ggml_view_2d(ctx, rows, kHidden, 1, rows->nb[1], i * rows->nb[1]); };
    segments[i] = {i ? kTokens - kFirst : kFirst, row(modulation[0]), ggml_scale_bias(ctx, row(modulation[1]), 1.0f, 1.0f)};
  }
  auto* gate = per_token(modulation[2]);
  auto* want = vc::media::flux_image_3_block(ctx, hidden, per_token(modulation[0]), per_token(modulation[1]), gate, axes, nullptr,
                                             plain, false, kSpatialScale);
  auto* got = vc::media::flux_image_3_fused_block(ctx, hidden, segments, gate, table, fused);
  auto* direct = vc::media::flux_image_3_block(ctx, hidden, per_token(modulation[0]), per_token(modulation[1]), gate,
                                               adjacent, nullptr, plain, false, kSpatialScale);
  ggml_set_output(want);
  ggml_set_output(got);
  ggml_set_output(direct);
  auto* graph = ggml_new_graph(ctx);
  ggml_build_forward_expand(graph, want);
  ggml_build_forward_expand(graph, got);
  ggml_build_forward_expand(graph, direct);
  auto* buffer = ggml_backend_alloc_ctx_tensors(ctx, cpu);

  std::vector<float> values;
  const auto random = [&](size_t count, float scale, float offset) {
    values.resize(count);
    for (auto& value : values) value = offset + scale * normal(rng);
  };
  const auto quantized = [&](ggml_tensor* tensor) {
    random(ggml_nelements(tensor), 0.02f, 0.f);
    std::vector<char> packed(ggml_nbytes(tensor));
    ggml_quantize_chunk(GGML_TYPE_Q8_0, values.data(), packed.data(), 0, tensor->ne[1], tensor->ne[0], nullptr);
    ggml_backend_tensor_set(tensor, packed.data(), 0, packed.size());
    return packed;
  };
  // Feature pairs (0 1)(2 3)... of each head become (0 64)(1 65)...
  const auto half_split = [](const char* source, char* target, size_t features, size_t bytes) {
    for (size_t i = 0; i < features; ++i)
      std::memcpy(target + (i / kHead * kHead + i % kHead / 2 + i % 2 * (kHead / 2)) * bytes, source + i * bytes, bytes);
  };
  std::vector<char> moved;
  for (int64_t i = 0; i < 2; ++i) {
    const auto rows = quantized(i ? plain.key : plain.query);
    moved.resize(rows.size());
    half_split(rows.data(), moved.data(), kHidden, fused_in->nb[1]);
    ggml_backend_tensor_set(fused_in, moved.data(), i * moved.size(), moved.size());
    random(kHead, 0.2f, 1.f);
    ggml_backend_tensor_set(i ? plain.key_norm : plain.query_norm, values.data(), 0, kHead * sizeof(float));
    half_split(reinterpret_cast<const char*>(values.data()), moved.data(), kHead, sizeof(float));
    ggml_backend_tensor_set(i ? fused.key_norm : fused.query_norm, moved.data(), 0, kHead * sizeof(float));
  }
  for (auto* tensor : {plain.value, plain.mlp_in, plain.attention_out, plain.mlp_out}) quantized(tensor);
  random(ggml_nelements(hidden), 1.f, 0.f);
  ggml_backend_tensor_set(hidden, values.data(), 0, ggml_nbytes(hidden));
  for (auto* rows : modulation) {
    random(ggml_nelements(rows), 0.3f, 0.f);
    ggml_backend_tensor_set(rows, values.data(), 0, ggml_nbytes(rows));
  }
  std::vector<int32_t> positions(kTokens), interleaved(kTokens * kPositions);
  for (int axis = 0; axis < 4; ++axis) {
    for (auto& position : positions) position = int32_t(rng() % 60) - (axis == 3 ? 4 : 0);
    ggml_backend_tensor_set(axes.axes[axis], positions.data(), 0, kTokens * sizeof(int32_t));
    ggml_backend_tensor_set(table.axes[0], positions.data(), axis * kTokens * sizeof(int32_t), kTokens * sizeof(int32_t));
    for (int64_t i = axis; i < kTokens * kPositions; i += 4)
      interleaved[i] = positions[i / kPositions] * (axis == 0 || axis == 3 ? 2 : 1);
  }
  ggml_backend_tensor_set(adjacent.interleaved, interleaved.data(), 0, ggml_nbytes(adjacent.interleaved));
  const auto factors = vc::media::flux_image_3_rope_factors(kSpatialScale);
  ggml_backend_tensor_set(table.factors, factors.data(), 0, sizeof(factors));

  auto* allocator = ggml_gallocr_new(ggml_backend_get_default_buffer_type(cpu));
  bool ok = ggml_gallocr_alloc_graph(allocator, graph) && ggml_backend_graph_compute(cpu, graph) == GGML_STATUS_SUCCESS;
  if (ok) {
    std::vector<float> a(ggml_nelements(want)), b(a.size()), input(a.size());
    ggml_backend_tensor_get(want, a.data(), 0, ggml_nbytes(want));
    ggml_backend_tensor_get(got, b.data(), 0, ggml_nbytes(got));
    ggml_backend_tensor_get(hidden, input.data(), 0, ggml_nbytes(hidden));
    double error = 0, change = 0;
    for (size_t i = 0; i < a.size(); ++i) {
      error = std::max(error, double(std::fabs(a[i] - b[i])));
      change = std::max(change, double(std::fabs(a[i] - input[i])));
    }
    ok = change > 0 && error <= 2e-3 * change;  // keys and values are F16 in flash attention
    std::printf("%s fused block: max difference %.2e of the block's update\n", ok ? "PASS" : "FAIL", error / change);
    ggml_backend_tensor_get(direct, b.data(), 0, ggml_nbytes(direct));
    // The adjacent-pair graph uses FP32 attention. Allow for different CPU dot products on strided inputs.
    const bool same = std::equal(a.begin(), a.end(), b.begin(),
                                 [&](float x, float y) { return std::fabs(x - y) <= 2e-5 * change; });
    std::printf("%s interleaved RoPE, strided attention and packed SwiGLU\n", same ? "PASS" : "FAIL");
    ok = ok && same;
  }
  ggml_gallocr_free(allocator);
  ggml_backend_buffer_free(buffer);
  ggml_free(ctx);
  ggml_backend_free(cpu);
  return ok ? 0 : 1;
}

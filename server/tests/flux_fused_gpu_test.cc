// FLUX fused block on the GPU: its matmul and attention kernels must give the CPU's FP32 result for every weight type of the
// packs, and with F16 sums where the GPU has them. The token counts leave partly filled tiles in every kernel; the larger one
// has two segments and a gate per token, as the joint blocks do.
#include "fast_f16_sums.h"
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
#include <string_view>
#include <vector>

namespace {

constexpr int64_t kHidden = 3072, kMlp = 9216, kHead = 128;
constexpr std::array<int64_t, 3> kMatrixOutputs{3 * kHidden + 2 * kMlp, kHidden, kHidden};
constexpr std::array<int64_t, 3> kMatrixInputs{kHidden, kHidden, kMlp};

struct Inputs {
  int64_t tokens;
  std::array<std::vector<float>, 3> matrices;  // the packed weights read back as FP32
  std::array<std::vector<float>, 2> norms;
  std::vector<float> hidden, modulation;
  std::vector<int32_t> positions;
};

// The packs ask for F16 activations on AMD GPUs only.
bool reads_float16_activations(ggml_backend_t backend) { return std::string_view(ggml_backend_name(backend)).starts_with("ROCm"); }

std::vector<float> run(ggml_backend_t backend, const Inputs& in, ggml_type type, bool float16_sums = false, bool dense = false) {
  ggml_context* ctx = ggml_init({size_t(8) << 20, nullptr, true});
  vc::media::FluxImage3BlockWeights weights{};
  std::array<ggml_tensor*, 3> matrices;
  for (size_t i = 0; i < 3; ++i) matrices[i] = ggml_new_tensor_2d(ctx, type, kMatrixInputs[i], kMatrixOutputs[i]);
  weights.fused_in = matrices[0];
  weights.attention_out = matrices[1];
  weights.mlp_out = matrices[2];
  weights.query_norm = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, kHead, 1);
  weights.key_norm = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, kHead, 1);
  auto* hidden = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, kHidden, in.tokens);
  auto* modulation = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, kHidden, 5);
  vc::media::FluxImage3Positions positions;
  positions.axes[0] = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, 4 * in.tokens);
  positions.factors = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, kHead / 2);
  const auto row = [&](int i) { return ggml_view_2d(ctx, modulation, kHidden, 1, modulation->nb[1], i * modulation->nb[1]); };
  const bool joint = in.tokens > 256;
  const int64_t first = joint ? in.tokens / 3 : in.tokens;
  std::vector segments{vc::media::FluxImage3Segment{first, row(0), row(1)}};
  if (joint) segments.push_back({in.tokens - first, row(3), row(4)});
  const auto gates = [&](int i, int64_t tokens) { return ggml_repeat_4d(ctx, row(i), kHidden, tokens, 1, 1); };
  auto* gate = joint ? ggml_concat(ctx, gates(2, first), gates(4, in.tokens - first), 1) : row(2);
  auto* output = vc::media::flux_image_3_fused_block(ctx, hidden, segments, gate, positions, weights);
  vc::media::flux_image_3_bfloat16_matmuls(ctx, output);
  if (reads_float16_activations(backend)) vc::media::flux_image_3_float16_activations(ctx, output);
  if (float16_sums) vc::media::flux_image_3_float16_sums(ctx, output);
  if (dense) vc::media::flux_image_3_dense_matmuls(ctx, output, backend);
  auto* graph = ggml_new_graph(ctx);
  // As in every block but the first, the modulation is ready before the block: GGML only joins operations that follow each other.
  for (const auto& segment : segments) ggml_build_forward_expand(graph, segment.shift), ggml_build_forward_expand(graph, segment.gain);
  ggml_build_forward_expand(graph, gate);
  ggml_build_forward_expand(graph, output);
  auto* buffer = ggml_backend_alloc_ctx_tensors(ctx, backend);
  std::vector<float> result;
  if (buffer) {
    for (size_t i = 0; i < 3; ++i) {
      std::vector<char> packed(ggml_nbytes(matrices[i]));
      ggml_quantize_chunk(type, in.matrices[i].data(), packed.data(), 0, matrices[i]->ne[1], matrices[i]->ne[0], nullptr);
      ggml_backend_tensor_set(matrices[i], packed.data(), 0, packed.size());
    }
    ggml_backend_tensor_set(weights.query_norm, in.norms[0].data(), 0, kHead * sizeof(float));
    ggml_backend_tensor_set(weights.key_norm, in.norms[1].data(), 0, kHead * sizeof(float));
    ggml_backend_tensor_set(hidden, in.hidden.data(), 0, ggml_nbytes(hidden));
    ggml_backend_tensor_set(modulation, in.modulation.data(), 0, ggml_nbytes(modulation));
    ggml_backend_tensor_set(positions.axes[0], in.positions.data(), 0, in.positions.size() * sizeof(int32_t));
    const auto factors = vc::media::flux_image_3_rope_factors(0.5f);
    ggml_backend_tensor_set(positions.factors, factors.data(), 0, sizeof(factors));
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
  if (!gpu || !vc::media::flux_image_3_fused_supported(gpu)) {
    std::puts("SKIP no GPU that runs the fused block");
    return 77;
  }
  ggml_backend_t cpu = ggml_backend_init_by_type(GGML_BACKEND_DEVICE_TYPE_CPU, nullptr);
  if (!cpu) return std::puts("FAIL: no CPU backend"), 1;
  vc::media::set_cpu_threads(cpu, 8);
  std::mt19937 rng(11);
  std::normal_distribution<float> normal(0.f, 1.f);
  const auto random = [&](size_t count, float scale, float offset) {
    std::vector<float> values(count);
    for (auto& value : values) value = offset + scale * normal(rng);
    return values;
  };
  std::array<std::vector<float>, 3> matrices;
  for (size_t i = 0; i < 3; ++i) matrices[i] = random(kMatrixInputs[i] * kMatrixOutputs[i], 0.02f, 0.f);
  bool ok = true;
  for (const auto type : {GGML_TYPE_BF16, GGML_TYPE_F16, GGML_TYPE_Q8_0, GGML_TYPE_Q4_K}) {
    for (const int64_t tokens : {67, 333}) {
      Inputs in{tokens, {}, {random(kHead, 0.2f, 1.f), random(kHead, 0.2f, 1.f)}, random(kHidden * tokens, 1.f, 0.f),
                random(5 * kHidden, 0.3f, 0.5f), std::vector<int32_t>(4 * tokens)};
      for (auto& position : in.positions) position = int32_t(rng() % 60);
      for (size_t i = 0; i < 3; ++i) {
        const auto count = matrices[i].size();
        std::vector<char> packed(ggml_row_size(type, kMatrixInputs[i]) * kMatrixOutputs[i]);
        ggml_quantize_chunk(type, matrices[i].data(), packed.data(), 0, kMatrixOutputs[i], kMatrixInputs[i], nullptr);
        in.matrices[i].resize(count);
        ggml_get_type_traits(type)->to_float(packed.data(), in.matrices[i].data(), count);
      }
      const auto want = run(cpu, in, GGML_TYPE_F32);
      for (size_t i = 0; i < 3; ++i) in.matrices[i] = matrices[i];
      double plain = 0;
      for (const bool float16_sums : {false, true}) {
        if (float16_sums && !vc::media::has_fast_f16_sums(gpu)) continue;
        const auto got = run(gpu, in, type, float16_sums);
        double error = 0, change = 0;
        for (size_t i = 0; i < std::min(want.size(), got.size()); ++i) {
          error += std::pow(double(got[i]) - want[i], 2);
          change += std::pow(double(want[i]) - in.hidden[i], 2);
        }
        const double relative = std::sqrt(error / change);
        const bool float16 = reads_float16_activations(gpu) ? type != GGML_TYPE_BF16 : type == GGML_TYPE_F16 && float16_sums;
        // F16 activations keep 11 bits; BF16 ones 8, and so do those that a quantized matmul rounds to 8 bits per 32 values
        double limit = float16 ? 2e-3 : type == GGML_TYPE_BF16 ? 1e-2 : 1.5e-2;
        if (float16_sums) limit = std::min(limit, 1.05 * plain);  // F16 sums must not cost accuracy
        else plain = relative;
        const bool pass = !got.empty() && want.size() == got.size() && relative <= limit;
        std::printf("%s %s%s, %d tokens: error %.2e of the block's update\n", pass ? "PASS" : "FAIL", ggml_type_name(type),
                    float16_sums ? " with F16 sums" : "", int(tokens), relative);
        ok &= pass;
      }
      // Quantized weights rebuilt as BF16 (data center GPUs): at least as exact as the quantized matmul.
      if (ggml_is_quantized(type)) {
        const auto got = run(gpu, in, type, false, true);
        double error = 0, change = 0;
        for (size_t i = 0; i < std::min(want.size(), got.size()); ++i) {
          error += std::pow(double(got[i]) - want[i], 2);
          change += std::pow(double(want[i]) - in.hidden[i], 2);
        }
        const double relative = std::sqrt(error / change);
        const bool pass = !got.empty() && want.size() == got.size() && relative <= plain;
        std::printf("%s %s dense BF16, %d tokens: error %.2e of the block's update\n", pass ? "PASS" : "FAIL", ggml_type_name(type),
                    int(tokens), relative);
        ok &= pass;
      }
    }
  }
  ggml_backend_free(cpu);
  ggml_backend_free(gpu);
  return ok ? 0 : 1;
}

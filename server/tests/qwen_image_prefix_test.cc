// Qwen Image attention split into prefix rows (text, reference) and target rows: the two flash-attention passes, joined by the
// cached prefix keys and values, must give the rows of the plain masked attention over the whole sequence.
#include "ggml_cpu_backend.h"
#include "qwen_image_21.h"
#include "qwen_image_21_checkpoint.h"

#include <ggml.h>
#include <ggml-alloc.h>
#include <ggml-backend.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <limits>
#include <random>
#include <stdexcept>
#include <vector>

namespace {
// Streamed blocks: the asked number of them, with the blocks that stay on the device spread evenly between.
bool spread_is_even() {
  using Checkpoint = vc::media::QwenImage21Checkpoint;
  for (int total = 1; total <= Checkpoint::kBlocks; ++total)
    for (int count = 0; count <= total; ++count) {
      int found = 0, run = 0, longest = 0, shortest = total;
      for (int i = 0; i < 2 * total; ++i) {  // twice: the last block is followed by the first one of the next step
        if (!Checkpoint::spread(i % total, count, total)) { ++run; continue; }
        if (found++) longest = std::max(longest, run), shortest = std::min(shortest, run);
        run = 0;
      }
      if (found != 2 * count || (count && longest - shortest > 1)) return false;
    }
  return true;
}
// The projections of a graph over Q8_0 weights, on a device that runs them as asked (the CPU, Metal), on one whose kernels
// take 8-bit inputs only (CUDA), and on one without a kernel for them.
bool quantized_inputs_fit(ggml_backend_t cpu, ggml_cgraph* graph) {
  int checked = 0;
  for (int i = 0; i < ggml_graph_n_nodes(graph); ++i) {
    auto* node = ggml_graph_node(graph, i);
    if (node->op != GGML_OP_MUL_MAT || node->src[0]->type != GGML_TYPE_Q8_0) continue;
    const auto asks = [&](bool half_inputs, auto runs, ggml_prec sums, ggml_prec inputs) {
      vc::media::qwen_image_21_matmul_precision(node, true, half_inputs, runs);
      return ggml_prec_get_acc(node) == sums && ggml_prec_get_src(node, 1) == inputs;
    };
    const auto narrow = [](const ggml_tensor* matmul) { return ggml_prec_get_src(matmul, 1) != GGML_PREC_F32; };
    if (!asks(false, narrow, GGML_PREC_UNDEFINED, GGML_PREC_UNDEFINED) || !asks(true, narrow, GGML_PREC_F32, GGML_PREC_F16)) return false;
    try {
      asks(false, [](const ggml_tensor*) { return false; }, GGML_PREC_UNDEFINED, GGML_PREC_UNDEFINED);
      return false;
    } catch (const std::runtime_error&) {
    }
    if (!asks(false, [&](const ggml_tensor* matmul) { return ggml_backend_supports_op(cpu, matmul); }, GGML_PREC_F32, GGML_PREC_F32)) return false;
    ++checked;
  }
  return checked > 0;
}
}  // namespace

int main() {
  if (!spread_is_even()) return std::puts("FAIL: the streamed blocks are not spread evenly"), 1;
  constexpr int64_t kHidden = 4096, kHead = 128, kHeads = 32, kPrefix = 21, kTarget = 19, kTokens = kPrefix + kTarget;
  ggml_backend_load_all();
  ggml_backend_t cpu = ggml_backend_init_by_type(GGML_BACKEND_DEVICE_TYPE_CPU, nullptr);
  if (!cpu) return std::puts("FAIL: no CPU backend"), 1;
  vc::media::set_cpu_threads(cpu, 4);
  ggml_context* ctx = ggml_init({size_t(4) << 20, nullptr, true});
  std::mt19937 rng(7);
  std::normal_distribution<float> normal(0.f, 1.f);

  const auto matrix = [&] { return ggml_new_tensor_2d(ctx, GGML_TYPE_Q8_0, kHidden, kHidden); };
  const vc::media::QwenImage21AttentionWeights weights{matrix(), matrix(), matrix(), matrix(),
                                                       ggml_new_tensor_1d(ctx, GGML_TYPE_F32, kHead),
                                                       ggml_new_tensor_1d(ctx, GGML_TYPE_F32, kHead)};
  auto* hidden = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, kHidden, kTokens);
  auto* scale = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, kHidden, 2);  // prefix row, target row
  auto* gate = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, kHidden, 2);
  auto* joint_mask = ggml_new_tensor_2d(ctx, GGML_TYPE_F16, kTokens, kTokens);
  auto* prefix_mask = ggml_new_tensor_2d(ctx, GGML_TYPE_F16, kPrefix, kPrefix);
  std::array<ggml_tensor*, 3> positions;
  for (auto*& axis : positions) axis = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, kTokens);
  const vc::media::QwenImage21PrefixKV cache{ggml_new_tensor_3d(ctx, GGML_TYPE_F16, kHead, kHeads, kPrefix),
                                             ggml_new_tensor_3d(ctx, GGML_TYPE_F16, kHead, kHeads, kPrefix)};

  const auto rows = [&](ggml_tensor* tensor, int64_t first, int64_t count) {
    return ggml_view_2d(ctx, tensor, tensor->ne[0], count, tensor->nb[1], first * tensor->nb[1]);
  };
  const auto per_token = [&](ggml_tensor* pair) {
    return ggml_concat(ctx, ggml_repeat_4d(ctx, rows(pair, 0, 1), kHidden, kPrefix, 1, 1),
                       ggml_repeat_4d(ctx, rows(pair, 1, 1), kHidden, kTarget, 1, 1), 1);
  };
  const auto axes = [&](int64_t first, int64_t count) {
    std::array<ggml_tensor*, 3> views;
    for (size_t i = 0; i < views.size(); ++i) views[i] = ggml_view_1d(ctx, positions[i], count, first * sizeof(int32_t));
    return views;
  };
  auto* want = vc::media::qwen_image_21_attention(ctx, hidden, per_token(scale), per_token(gate), positions, joint_mask, weights);
  std::array<ggml_tensor*, 2> captured{};
  auto* prefix = vc::media::qwen_image_21_attention(ctx, rows(hidden, 0, kPrefix), rows(scale, 0, 1), rows(gate, 0, 1),
                                                    axes(0, kPrefix), prefix_mask, weights, &cache, captured, false, true);
  auto* target = vc::media::qwen_image_21_attention(ctx, rows(hidden, kPrefix, kTarget), rows(scale, 1, 1), rows(gate, 1, 1),
                                                    axes(kPrefix, kTarget), nullptr, weights, &cache, {}, false, true);
  auto* graph = ggml_new_graph(ctx);
  for (auto* output : {want, prefix, target}) {  // the prefix pass fills the cache before the target pass reads it
    ggml_set_output(output);
    ggml_build_forward_expand(graph, output);
  }
  if (!quantized_inputs_fit(cpu, graph)) return std::puts("FAIL: a product over quantized weights asks for inputs its kernel does not take"), 1;
  auto* buffer = ggml_backend_alloc_ctx_tensors(ctx, cpu);

  std::vector<float> values;
  const auto fill = [&](ggml_tensor* tensor, float deviation, float mean) {
    values.resize(ggml_nelements(tensor));
    for (auto& value : values) value = mean + deviation * normal(rng);
    if (tensor->type == GGML_TYPE_F32) return ggml_backend_tensor_set(tensor, values.data(), 0, ggml_nbytes(tensor));
    std::vector<char> packed(ggml_nbytes(tensor));
    ggml_quantize_chunk(tensor->type, values.data(), packed.data(), 0, tensor->ne[1], tensor->ne[0], nullptr);
    ggml_backend_tensor_set(tensor, packed.data(), 0, packed.size());
  };
  for (auto* tensor : {weights.query, weights.key, weights.value, weights.output}) fill(tensor, 0.02f, 0.f);
  for (auto* tensor : {weights.query_norm, weights.key_norm, scale}) fill(tensor, 0.2f, 1.f);
  fill(hidden, 1.f, 0.f);
  fill(gate, 0.3f, 0.f);
  std::vector<int32_t> coordinates(kTokens);
  for (auto* axis : positions) {
    for (auto& coordinate : coordinates) coordinate = int32_t(rng() % 80) - 10;
    ggml_backend_tensor_set(axis, coordinates.data(), 0, ggml_nbytes(axis));
  }
  for (auto* mask : {joint_mask, prefix_mask}) {
    const int64_t size = mask->ne[0];
    std::vector<ggml_fp16_t> blocked(size * size);
    for (int64_t row = 0; row < std::min(size, kPrefix); ++row)
      for (int64_t key = row + 1; key < size; ++key) blocked[row * size + key] = ggml_fp32_to_fp16(-std::numeric_limits<float>::infinity());
    ggml_backend_tensor_set(mask, blocked.data(), 0, ggml_nbytes(mask));
  }

  auto* allocator = ggml_gallocr_new(ggml_backend_get_default_buffer_type(cpu));
  bool ok = ggml_gallocr_alloc_graph(allocator, graph) && ggml_backend_graph_compute(cpu, graph) == GGML_STATUS_SUCCESS;
  if (ok) {
    std::vector<float> a(kHidden * kTokens), b(a.size()), input(a.size());
    ggml_backend_tensor_get(want, a.data(), 0, ggml_nbytes(want));
    ggml_backend_tensor_get(prefix, b.data(), 0, ggml_nbytes(prefix));
    ggml_backend_tensor_get(target, b.data() + kHidden * kPrefix, 0, ggml_nbytes(target));
    ggml_backend_tensor_get(hidden, input.data(), 0, ggml_nbytes(hidden));
    double error = 0, change = 0;
    for (size_t i = 0; i < a.size(); ++i) {
      error = std::max(error, double(std::fabs(a[i] - b[i])));
      change = std::max(change, double(std::fabs(a[i] - input[i])));
    }
    ok = change > 0 && error <= 2e-3 * change;  // keys and values are F16 in flash attention
    std::printf("%s prefix and target rows: max difference %.2e of the block's update\n", ok ? "PASS" : "FAIL", error / change);
  }
  ggml_gallocr_free(allocator);
  ggml_backend_buffer_free(buffer);
  ggml_free(ctx);
  ggml_backend_free(cpu);
  return ok ? 0 : 1;
}

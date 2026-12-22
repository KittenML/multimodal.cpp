#include "../models/cohere_asr/decoder_io.h"

#include "../models/cohere_asr/cpu_backend.h"

#include <array>
#include <cstdint>
#include <iostream>
#include <memory>
#include <stdexcept>

// The embedding is BF16 as the pack stores it, or the F16 copy the CPU uses with an 8-bit or 4-bit pack.
static int check(ggml_type type) {
  using namespace mm_cohere_asr;
  constexpr int width = 32;
  constexpr int vocab = 3;
  const std::unique_ptr<ggml_context, decltype(&ggml_free)> ctx(
      ggml_init({1 << 20, nullptr, true}), ggml_free);
  const std::unique_ptr<ggml_backend, decltype(&ggml_backend_free)> backend(
      init_cpu_backend(), ggml_backend_free);
  if (!ctx || !backend) return 1;

  auto* weights = ggml_new_tensor_2d(ctx.get(), type, width, vocab);
  auto* ids = ggml_new_tensor_1d(ctx.get(), GGML_TYPE_I32, 2);
  std::array<float, width * vocab> values{};
  values[0] = 16;
  values[1] = 1;
  values[width] = -1;
  values[width + 1] = 3;
  values[2 * width + 1] = -2;
  std::array<uint16_t, width * vocab> rows{};  // BF16 and F16 are both two bytes.
  for (size_t i = 0; i < rows.size(); ++i) {
    rows[i] = type == GGML_TYPE_BF16 ? ggml_fp32_to_bf16(values[i]).bits : ggml_fp32_to_fp16(values[i]);
  }
  const std::array<int32_t, 2> prompt = {2, 0};

  auto* hidden = embed_tokens(ctx.get(), weights, ids);
  // The decoder widens the embedded rows, and its hidden states stay F32 into the projection.
  auto* logits = project_logits(ctx.get(), weights, ggml_cast(ctx.get(), hidden, GGML_TYPE_F32));
  auto* graph = ggml_new_graph(ctx.get());
  ggml_build_forward_expand(graph, logits);
  const std::unique_ptr<ggml_backend_buffer, decltype(&ggml_backend_buffer_free)> buffer(
      ggml_backend_alloc_ctx_tensors(ctx.get(), backend.get()), ggml_backend_buffer_free);
  if (!buffer) return 1;
  ggml_backend_tensor_set(weights, rows.data(), 0, sizeof(rows));
  ggml_backend_tensor_set(ids, prompt.data(), 0, sizeof(prompt));
  if (ggml_backend_graph_compute(backend.get(), graph) != GGML_STATUS_SUCCESS) return 1;

  if (logits->type != GGML_TYPE_F32) {
    std::cerr << "Cohere logits are not F32\n";
    return 1;
  }
  std::array<float, 2 * vocab> output{};
  ggml_backend_tensor_get(logits, output.data(), 0, sizeof(output));
  // Dot products for the selected rows, in prompt order and then vocabulary order.
  // 257 does not survive BF16, so this fails if the scores are rounded.
  const std::array<float, 2 * vocab> expected = {-2, -6, 4, 257, -13, -2};
  for (size_t i = 0; i < expected.size(); ++i) {
    if (output[i] != expected[i]) {
      std::cerr << "Cohere logit mismatch at " << i << '\n';
      return 1;
    }
  }

  try {
    project_logits(ctx.get(), weights, ids);
  } catch (const std::invalid_argument&) {
    return 0;
  }
  std::cerr << "Cohere projection accepted invalid hidden states\n";
  return 1;
}

int main() { return check(GGML_TYPE_BF16) || check(GGML_TYPE_F16); }

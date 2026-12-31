// The sampler tails of Qwen3-TTS (qwentts.cpp src/sampling-graph.h with tools/qwen_tts_sampler_draw.patch) draw a kept
// token for every uniform, also one that the cumulative probability never passes, and the usual token otherwise.
#include "sampling-graph.h"

#include <ggml-alloc.h>
#include <ggml-backend.h>

#include <cstdio>
#include <memory>

// One draw among 8 tokens of which 4 are kept: by top_k alone (fixed tail) or by top_k and top_p 0.9 (full tail).
static int draw(ggml_backend_t backend, SamplerTail tail, const float (&logits)[8], int64_t seed, int64_t subseq) {
  const ggml_init_params params{ggml_tensor_overhead() * 64 + ggml_graph_overhead(), nullptr, true};
  const std::unique_ptr<ggml_context, decltype(&ggml_free)> tensors{ggml_init(params), &ggml_free};
  SamplerInputs sp;
  sampler_inputs_build(tensors.get(), &sp, /*N=*/1, /*n_steps=*/1, /*n_vocab=*/8, /*top_k=*/4);
  ggml_tensor* x = ggml_new_tensor_2d(tensors.get(), GGML_TYPE_F32, 8, 1);
  const std::unique_ptr<ggml_backend_buffer, decltype(&ggml_backend_buffer_free)> buffer{
      ggml_backend_alloc_ctx_tensors(tensors.get(), backend), &ggml_backend_buffer_free};
  const SamplerSlot slot{1.0f, 4, tail == SAMPLER_TAIL_FULL ? 0.9f : 1.0f, seed, subseq - 1};
  sampler_inputs_upload(&sp, &slot, 1);
  ggml_backend_tensor_set(x, logits, 0, sizeof(logits));

  const std::unique_ptr<ggml_context, decltype(&ggml_free)> ops{ggml_init(params), &ggml_free};
  ggml_cgraph* graph = ggml_new_graph(ops.get());
  ggml_build_forward_expand(graph, sampler_tail_build(ops.get(), x, &sp, 0, tail));
  const std::unique_ptr<ggml_gallocr, decltype(&ggml_gallocr_free)> galloc{
      ggml_gallocr_new(ggml_backend_get_default_buffer_type(backend)), &ggml_gallocr_free};
  if (!ggml_gallocr_alloc_graph(galloc.get(), graph) ||
      ggml_backend_graph_compute(backend, graph) != GGML_STATUS_SUCCESS)
    return -1;
  int32_t token = -1;
  ggml_backend_tensor_get(sp.codes, &token, sp.codes->nb[1], sizeof(token));
  return token;
}

int main() {
  ggml_backend_load_all();
  const std::unique_ptr<ggml_backend, decltype(&ggml_backend_free)> backend{
      ggml_backend_init_by_type(GGML_BACKEND_DEVICE_TYPE_CPU, nullptr), &ggml_backend_free};
  if (!backend) return std::fprintf(stderr, "no ggml CPU backend\n"), 1;
  // The first draw of seed 1 whose uniform is 1.0, so that no cumulative probability is greater. Four equal logits
  // make the cumulative probability end at exactly 1.0.
  float u = 0;
  int64_t top = 0;
  while (u != 1.0f && ++top < (int64_t{1} << 30)) philox_uniform_fill(1, top, 0u, &u, 1);
  const float equal[8] = {-10, 0, 0, -10, 0, -10, 0, -10};
  // Probabilities 0.63, 0.23, 0.09, 0.05 for tokens 1, 4, 2, 6; the uniform of this draw is 0.893.
  const float ranked[8] = {-9, 3, 1, -9, 2, -9, 0.5f, -9};
  int failed = u != 1.0f;
  for (const SamplerTail tail : {SAMPLER_TAIL_FIXED, SAMPLER_TAIL_FULL}) {
    const int last = draw(backend.get(), tail, equal, 1, top);
    const int usual = draw(backend.get(), tail, ranked, 1, 178);
    const int expected = tail == SAMPLER_TAIL_FIXED ? 2 : 4;  // top_p 0.9 keeps three of the four
    std::printf("%s tail: u=1 drew %d, u=0.893 drew %d (want %d)\n", tail == SAMPLER_TAIL_FIXED ? "fixed" : "full",
                last, usual, expected);
    failed += !(last == 1 || last == 2 || last == 4 || last == 6) + (usual != expected);
  }
  return failed != 0;
}

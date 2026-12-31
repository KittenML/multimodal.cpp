// A cancel ends a graph that is already running, and the next graph on the same backend runs to its end.
#include "ggml_cpu_backend.h"
#include "graph_cancellation.h"

#include <ggml.h>
#include <ggml-backend.h>

#include <cstdio>
#include <stdexcept>
#include <vector>

int main() {
  constexpr int kNodes = 400, kSize = 384;
  ggml_backend_load_all();
  ggml_backend_t cpu = ggml_backend_init_by_type(GGML_BACKEND_DEVICE_TYPE_CPU, nullptr);
  if (!cpu) return std::puts("FAIL: no CPU backend"), 1;
  vc::media::set_cpu_threads(cpu, 2);
  ggml_context* ctx = ggml_init({size_t(1) << 20, nullptr, true});
  auto* matrix = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, kSize, kSize);
  auto* value = matrix;
  for (int i = 0; i < kNodes; ++i) value = ggml_mul_mat(ctx, matrix, value);
  auto* graph = ggml_new_graph(ctx);
  ggml_build_forward_expand(graph, value);
  ggml_backend_buffer_t buffer = ggml_backend_alloc_ctx_tensors(ctx, cpu);
  std::vector<float> zeros(kSize * kSize);
  ggml_backend_tensor_set(matrix, zeros.data(), 0, ggml_nbytes(matrix));

  int asked = 0;
  bool passed = true;
  {
    const vc::media::GraphCancellation cancel({nullptr, cpu}, [&] {
      if (++asked > 3) throw std::runtime_error("cancelled");
    });
    if (ggml_backend_graph_compute(cpu, graph) != GGML_STATUS_ABORTED || asked > 5)
      std::printf("FAIL: the cancelled graph went on (asked %d times)\n", asked), passed = false;
  }
  asked = 0;
  {
    const vc::media::GraphCancellation cancel({cpu}, [&] { ++asked; });
    if (ggml_backend_graph_compute(cpu, graph) != GGML_STATUS_SUCCESS || asked < kNodes)
      std::printf("FAIL: the next graph did not finish, or could not have been cancelled (asked %d times)\n", asked), passed = false;
  }
  asked = 0;
  if (ggml_backend_graph_compute(cpu, graph) != GGML_STATUS_SUCCESS || asked)
    std::puts("FAIL: a graph still asks after its request"), passed = false;
  ggml_backend_buffer_free(buffer);
  ggml_free(ctx);
  ggml_backend_free(cpu);
  if (passed) std::puts("A cancel ended a running graph, and the next one ran to its end");
  return passed ? 0 : 1;
}

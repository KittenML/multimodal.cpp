// A Wan graph that is placed, released and placed again (streaming retries when the card is short) gets memory for every
// tensor each time (models/media/wan_parts.h).
#include "wan_parts.h"

#include <cstdio>

int main() {
  using namespace vc::media;
  ggml_backend_load_all();
  auto* device = ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_CPU);
  if (!device) return 77;
  std::unique_ptr<ggml_backend, decltype(&ggml_backend_free)> cpu(ggml_backend_dev_init(device, nullptr), &ggml_backend_free);
  GpuScratch scratch(cpu.get());
  wan::Graph g;
  auto* a = wan::input(g.context.get(), GGML_TYPE_F32, 4);
  auto* sum = ggml_add(g.context.get(), a, a);
  ggml_set_output(sum);
  ggml_build_forward_expand(g.graph, sum);
  g.allocate(cpu.get(), scratch);
  g.release();
  if (a->data || a->buffer || sum->data) return std::puts("released tensors keep their address"), 1;
  g.allocate(cpu.get(), scratch);
  const float in[4] = {1, 2, 3, 4};
  wan::set(a, in);
  g.compute(cpu.get(), scratch);
  return wan::get(sum) == std::vector<float>{2, 4, 6, 8} ? 0 : (std::puts("wrong sum"), 1);
}

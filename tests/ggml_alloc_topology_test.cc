// One ggml_gallocr must plan a graph again when it is wired differently from the one it planned, although both have as
// many nodes and leafs, of the same sizes (tools/ggml_alloc_topology.patch). The first plan puts every node of the first
// graph in the memory of the input a, which no node reads after the first one; the second graph reads a again at its end
// and is wrong if the first plan is used for it. The three operations differ, so that no backend fuses them into one
// kernel that reads every input before it writes. The graphs are those of test-gallocr-topology in sakasegawa's
// nyosegawa/ggml 32184667 (MIT).
#include <ggml-alloc.h>
#include <ggml-backend.h>
#include <ggml.h>

#include <algorithm>
#include <cstdio>
#include <memory>
#include <vector>

constexpr int64_t kValues = 64;

// (a + b) c - c, or (a + b) c - a for the second graph, with a = 1, b = 2 and c = 4.
static std::vector<float> compute(ggml_backend_t backend, ggml_gallocr_t allocator, bool second) {
  const std::unique_ptr<ggml_context, decltype(&ggml_free)> context{
      ggml_init({ggml_tensor_overhead() * 16 + ggml_graph_overhead(), nullptr, true}), &ggml_free};
  ggml_context* c = context.get();
  ggml_tensor* inputs[3];
  for (ggml_tensor*& input : inputs) {
    input = ggml_new_tensor_1d(c, GGML_TYPE_F32, kValues);
    ggml_set_input(input);
  }
  auto [a, b, d] = inputs;
  ggml_tensor* out = ggml_sub(c, ggml_mul(c, ggml_add(c, a, b), d), second ? a : d);
  ggml_set_output(out);
  ggml_cgraph* graph = ggml_new_graph(c);
  ggml_build_forward_expand(graph, out);
  if (!ggml_gallocr_alloc_graph(allocator, graph)) return {};
  const float values[3] = {1, 2, 4};
  for (int i = 0; i < 3; ++i) {
    const std::vector<float> data(kValues, values[i]);
    ggml_backend_tensor_set(inputs[i], data.data(), 0, ggml_nbytes(inputs[i]));
  }
  if (ggml_backend_graph_compute(backend, graph) != GGML_STATUS_SUCCESS) return {};
  std::vector<float> result(kValues);
  ggml_backend_tensor_get(out, result.data(), 0, ggml_nbytes(out));
  return result;
}

int main() {
  ggml_backend_load_all();
  int failed = 0;
  for (const auto type : {GGML_BACKEND_DEVICE_TYPE_CPU, GGML_BACKEND_DEVICE_TYPE_GPU}) {
    const std::unique_ptr<ggml_backend, decltype(&ggml_backend_free)> backend{
        ggml_backend_init_by_type(type, nullptr), &ggml_backend_free};
    if (!backend) {
      failed += type == GGML_BACKEND_DEVICE_TYPE_CPU;
      continue;
    }
    const std::unique_ptr<ggml_gallocr, decltype(&ggml_gallocr_free)> allocator{
        ggml_gallocr_new(ggml_backend_get_default_buffer_type(backend.get())), &ggml_gallocr_free};
    for (const bool second : {false, true}) {
      const auto result = compute(backend.get(), allocator.get(), second);
      const float want = second ? 11.f : 8.f;
      const bool ok = result.size() == kValues && std::all_of(result.begin(), result.end(), [&](float v) { return v == want; });
      std::printf("%s graph %d: %g, want %g%s\n", ggml_backend_name(backend.get()), second + 1,
                  result.empty() ? -1.f : result[0], want, ok ? "" : " FAIL");
      failed += !ok;
    }
  }
  return failed != 0;
}

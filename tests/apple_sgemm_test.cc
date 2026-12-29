// mm::mul_mat against ggml_mul_mat on the Mac's CPU: one matrix, stacked inputs, and one weight matrix per head.
#include "../models/apple_sgemm.h"

#include <ggml-alloc.h>
#include <ggml-backend.h>

#include <cmath>
#include <cstdio>
#include <vector>

// gap > 1: x is a view that takes every gap-th row of a larger tensor, one row in.
static bool check(ggml_backend_t backend, int k, int m, int heads, int n, int stack, int gap = 1) {
  ggml_context* c = ggml_init({ggml_tensor_overhead() * 16 + ggml_graph_overhead(), nullptr, true});
  ggml_tensor* w = ggml_new_tensor_3d(c, GGML_TYPE_F32, k, m, heads);
  ggml_tensor* whole = ggml_new_tensor_3d(c, GGML_TYPE_F32, k, gap > 1 ? gap * n + 1 : n, stack);
  ggml_tensor* x = gap > 1 ? ggml_view_3d(c, whole, k, n, stack, gap * whole->nb[1], whole->nb[2], whole->nb[1]) : whole;
  ggml_tensor* ours = mm::mul_mat(c, w, x, true, gap > 1);
  ggml_tensor* reference = ggml_mul_mat(c, w, x);
  ggml_cgraph* graph = ggml_new_graph(c);
  ggml_build_forward_expand(graph, ours);
  ggml_build_forward_expand(graph, reference);
  ggml_gallocr_t alloc = ggml_gallocr_new(ggml_backend_get_default_buffer_type(backend));
  ggml_set_output(ours);
  ggml_set_output(reference);
  if (!ggml_gallocr_alloc_graph(alloc, graph)) return false;
  for (ggml_tensor* t : {w, whole}) {
    std::vector<float> values(static_cast<size_t>(ggml_nelements(t)));
    for (size_t i = 0; i < values.size(); ++i) values[i] = std::sin(static_cast<float>(i) * (t == w ? 0.7f : 1.3f));
    ggml_backend_tensor_set(t, values.data(), 0, ggml_nbytes(t));
  }
  if (ggml_backend_graph_compute(backend, graph) != GGML_STATUS_SUCCESS) return false;
  std::vector<float> a(static_cast<size_t>(ggml_nelements(ours))), b(a.size());
  ggml_backend_tensor_get(ours, a.data(), 0, ggml_nbytes(ours));
  ggml_backend_tensor_get(reference, b.data(), 0, ggml_nbytes(reference));
  float worst = 0;
  for (size_t i = 0; i < a.size(); ++i) worst = std::max(worst, std::fabs(a[i] - b[i]));
  const bool routed = ours->op == GGML_OP_CUSTOM;
  std::printf("k=%d m=%d heads=%d n=%d stack=%d gap=%d routed=%d max difference %g\n", k, m, heads, n, stack, gap, routed,
              worst);
  const bool large = k >= 64 && m >= 64 && n >= 16;
  ggml_gallocr_free(alloc);
  ggml_free(c);
  return routed == large && worst < 1e-3f;
}

int main() {
  ggml_backend_load_all();
  ggml_backend_t backend = ggml_backend_init_by_type(GGML_BACKEND_DEVICE_TYPE_CPU, nullptr);
  if (!backend) return 1;
  const bool ok = check(backend, 128, 96, 1, 40, 1) && check(backend, 64, 200, 1, 64, 3) &&
                  check(backend, 64, 80, 4, 33, 4) && check(backend, 128, 96, 1, 4, 1) &&
                  check(backend, 128, 96, 1, 40, 3, 2);
  ggml_backend_free(backend);
  return ok ? 0 : 1;
}

// Comparator only: audio.cpp's CUDA Conv1d lowering, built against audio.cpp's vendored ggml
// (audio.cpp @ 44ec8089, external/ggml). On CUDA its Conv1d module calls
//   ggml_conv_1d(kernel, input, stride, padding, dilation)   // = F32 im2col + mul_mat (ggml.c:4939-4946)
// and then add_bias_if_needed = ggml_add(out, ggml_repeat(bias, out))   (src/framework/modules/conv_modules.cpp)
// This file builds exactly that graph for one shape and times ggml_backend_graph_compute (wall clock,
// synchronous), so it includes ggml's per-node launch overhead, as audio.cpp pays it.
// Batch: one ggml_conv_1d per row, as audio.cpp does (conv_modules.cpp loops over batch rows). Note: with N > 1,
// ggml_conv_1d's mul_mat result is [OC][N][OL] in memory but reshaped as [N][OC][OL] (ggml.c:4953), so a
// batched call returns mislabeled rows; audio.cpp avoids it by looping, and so does this comparator.
// Precision: ggml-cuda sets CUBLAS_TF32_TENSOR_OP_MATH on its cuBLAS handle (common.cuh:1505), so the F32
// GEMM runs on TF32 tensor cores unless NVIDIA_TF32_OVERRIDE=0 is set.
#include <chrono>
#include <cstdio>
#include <cstring>
#include <vector>

#include "ggml-alloc.h"
#include "ggml-backend.h"
#include "ggml-cuda.h"
#include "ggml.h"

namespace {
ggml_backend_t g_backend = nullptr;
}

struct GgmlConv {
  ggml_context* ctx = nullptr;
  ggml_context* gctx = nullptr;
  ggml_backend_buffer_t buf = nullptr;
  ggml_gallocr_t galloc = nullptr;
  ggml_cgraph* gf = nullptr;
  ggml_tensor *w = nullptr, *x = nullptr, *b = nullptr;
  std::vector<ggml_tensor*> ys;
};

extern "C" {

void* ggml_conv_setup(int B, int cin, int cout, int lin, int K, int dil, int pad, const float* x_host,
                      const float* w_host, const float* b_host) {
  if (!g_backend) g_backend = ggml_backend_cuda_init(0);
  if (!g_backend) return nullptr;
  auto* h = new GgmlConv();
  ggml_init_params ip = {ggml_tensor_overhead() * 16 + ggml_graph_overhead(), nullptr, true};
  h->ctx = ggml_init(ip);
  h->w = ggml_new_tensor_3d(h->ctx, GGML_TYPE_F32, K, cin, cout);
  h->x = ggml_new_tensor_3d(h->ctx, GGML_TYPE_F32, lin, cin, B);
  h->b = ggml_new_tensor_3d(h->ctx, GGML_TYPE_F32, 1, cout, 1);
  h->buf = ggml_backend_alloc_ctx_tensors(h->ctx, g_backend);
  ggml_backend_tensor_set(h->w, w_host, 0, ggml_nbytes(h->w));
  ggml_backend_tensor_set(h->x, x_host, 0, ggml_nbytes(h->x));
  ggml_backend_tensor_set(h->b, b_host, 0, ggml_nbytes(h->b));
  // graph context
  ggml_init_params gp = {ggml_tensor_overhead() * (64 + 16 * (size_t)B) + ggml_graph_overhead(), nullptr, true};
  ggml_context* gctx = ggml_init(gp);
  h->gctx = gctx;
  h->gf = ggml_new_graph(gctx);
  for (int bi = 0; bi < B; ++bi) {
    ggml_tensor* xb = ggml_view_3d(gctx, h->x, lin, cin, 1, h->x->nb[1], h->x->nb[2], (size_t)bi * h->x->nb[2]);
    ggml_tensor* out = ggml_conv_1d(gctx, h->w, xb, 1, pad, dil);  // [lout, cout, 1]
    out = ggml_add(gctx, out, ggml_repeat(gctx, h->b, out));
    h->ys.push_back(out);
    ggml_build_forward_expand(h->gf, out);
  }
  h->galloc = ggml_gallocr_new(ggml_backend_get_default_buffer_type(g_backend));
  if (!ggml_gallocr_alloc_graph(h->galloc, h->gf)) return nullptr;
  return h;
}

// Runs the graph n times; returns microseconds per run (wall clock around synchronous computes).
double ggml_conv_run(void* hp, int n) {
  auto* h = static_cast<GgmlConv*>(hp);
  const auto t0 = std::chrono::steady_clock::now();
  for (int i = 0; i < n; ++i) ggml_backend_graph_compute(g_backend, h->gf);
  ggml_backend_synchronize(g_backend);
  const auto t1 = std::chrono::steady_clock::now();
  return std::chrono::duration<double, std::micro>(t1 - t0).count() / n;
}

void ggml_conv_get(void* hp, float* y_host) {
  auto* h = static_cast<GgmlConv*>(hp);
  size_t off = 0;
  for (ggml_tensor* y : h->ys) {
    ggml_backend_tensor_get(y, reinterpret_cast<char*>(y_host) + off, 0, ggml_nbytes(y));
    off += ggml_nbytes(y);
  }
}

void ggml_conv_free(void* hp) {
  auto* h = static_cast<GgmlConv*>(hp);
  if (!h) return;
  ggml_gallocr_free(h->galloc);
  ggml_backend_buffer_free(h->buf);
  ggml_free(h->ctx);
  ggml_free(h->gctx);
  delete h;
}

}  // extern "C"

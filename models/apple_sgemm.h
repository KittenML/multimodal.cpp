#pragma once

#include <ggml.h>

#ifdef __APPLE__
#define ACCELERATE_NEW_LAPACK
#include <Accelerate/Accelerate.h>
#endif

namespace mm {

// ggml_mul_mat(c, w, x), but an FP32 product on the CPU of a Mac goes to Accelerate, which runs it on Apple's matrix
// coprocessor (SME). ggml's NEON kernels reach 40-80 % of its rate on these models' shapes (M6), and PyTorch calls Accelerate. Elsewhere,
// and for the small or stacked products where the call costs more than it saves, this is ggml_mul_mat.
// w: [k, m] or [k, m, heads], x: [k, n, ...] with that many heads -> [m, n, ...].
inline ggml_tensor* mul_mat(ggml_context* c, ggml_tensor* w, ggml_tensor* x, bool cpu) {
#ifdef __APPLE__
  if (cpu && w->type == GGML_TYPE_F32 && x->type == GGML_TYPE_F32 && ggml_is_contiguous(w) && ggml_is_contiguous(x) &&
      w->ne[0] == x->ne[0] && w->ne[0] >= 64 && w->ne[1] >= 64 && x->ne[1] >= 16 && w->ne[3] == 1 &&
      (w->ne[2] == 1 || w->ne[2] == x->ne[2])) {
    const auto multiply = [](ggml_tensor* out, int thread, int, void*) {
      if (thread != 0) return;  // Accelerate does its own threading
      const ggml_tensor *w = out->src[0], *x = out->src[1];
      const int k = static_cast<int>(w->ne[0]), m = static_cast<int>(w->ne[1]), n = static_cast<int>(x->ne[1]);
      for (int64_t i = 0; i < x->ne[2] * x->ne[3]; ++i) {
        const auto* weights = static_cast<const float*>(w->data) + (w->ne[2] == 1 ? 0 : i % x->ne[2]) * k * m;
        cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasTrans, n, m, k, 1.0f, static_cast<const float*>(x->data) + i * k * n,
                    k, weights, k, 0.0f, static_cast<float*>(out->data) + i * m * n, m);
      }
    };
    ggml_tensor* operands[] = {w, x};
    return ggml_custom_4d(c, GGML_TYPE_F32, w->ne[1], x->ne[1], x->ne[2], x->ne[3], operands, 2, multiply, 1, nullptr);
  }
#else
  (void)cpu;
#endif
  return ggml_mul_mat(c, w, x);
}

}  // namespace mm

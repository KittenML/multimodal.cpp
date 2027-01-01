#pragma once

#include <ggml.h>
#include <vector>

#ifdef __APPLE__
#define ACCELERATE_NEW_LAPACK
#include <Accelerate/Accelerate.h>
#include <TargetConditionals.h>
#ifdef __aarch64__
#include <arm_neon.h>
#endif

#include <algorithm>
#endif

namespace mm {

#ifdef __APPLE__
// n FP16 or BF16 values as f32.
inline void widen(const void* from, ggml_type type, float* out, int64_t n) {
  const auto* v = static_cast<const uint16_t*>(from);
  int64_t i = 0;
#ifdef __aarch64__
  if (type == GGML_TYPE_BF16) {  // the upper half of an f32
    for (; i + 8 <= n; i += 8) {
      const uint16x8_t h = vld1q_u16(v + i);
      vst1q_f32(out + i, vreinterpretq_f32_u32(vshll_n_u16(vget_low_u16(h), 16)));
      vst1q_f32(out + i + 4, vreinterpretq_f32_u32(vshll_high_n_u16(h, 16)));
    }
  } else {
    for (; i + 8 <= n; i += 8) {
      const float16x8_t h = vreinterpretq_f16_u16(vld1q_u16(v + i));
      vst1q_f32(out + i, vcvt_f32_f16(vget_low_f16(h)));
      vst1q_f32(out + i + 4, vcvt_high_f32_f16(h));
    }
  }
#endif
  if (i == n) return;
  if (type == GGML_TYPE_BF16) ggml_bf16_to_fp32_row(reinterpret_cast<const ggml_bf16_t*>(v + i), out + i, n - i);
  else ggml_fp16_to_fp32_row(reinterpret_cast<const ggml_fp16_t*>(v + i), out + i, n - i);
}
#endif

// ggml_mul_mat(c, w, x), but an FP32 product on the CPU of a Mac goes to Accelerate, which runs it on Apple's matrix
// coprocessor (SME). ggml's NEON kernels reach 40-80 % of its rate on these models' shapes (M6), and PyTorch calls Accelerate. Elsewhere,
// and for the small or stacked products where the call costs more than it saves, this is ggml_mul_mat.
// w: [k, m] or [k, m, heads], x: [k, n, ...] with that many heads -> [m, n, ...].
// strided_x: take x also when its rows lie apart (a view with a row stride, such as a convolution tap's input).
// half: on macOS, also FP16 and BF16 weights, widened to f32 a block of outputs at a time (x stays f32, where ggml
// would round it to the weights' type).
inline ggml_tensor* mul_mat(ggml_context* c, ggml_tensor* w, ggml_tensor* x, bool cpu, bool strided_x = false, bool half = false,
                            std::vector<float>* half_workspace = nullptr) {
#ifdef __APPLE__
  const bool type = w->type == GGML_TYPE_F32 ||
                    (TARGET_OS_OSX && half && (w->type == GGML_TYPE_F16 || w->type == GGML_TYPE_BF16));
  if (cpu && type && x->type == GGML_TYPE_F32 && ggml_is_contiguous(w) &&
      (ggml_is_contiguous(x) || (strided_x && x->nb[0] == sizeof(float))) && w->ne[0] == x->ne[0] && w->ne[0] >= 64 &&
      w->ne[1] >= 64 && x->ne[1] >= 16 && w->ne[3] == 1 && (w->ne[2] == 1 || w->ne[2] == x->ne[2])) {
    const auto multiply = [](ggml_tensor* out, int thread, int, void* workspace) {
      if (thread != 0) return;  // Accelerate does its own threading
      const ggml_tensor *w = out->src[0], *x = out->src[1];
      const int k = static_cast<int>(w->ne[0]), m = static_cast<int>(w->ne[1]), n = static_cast<int>(x->ne[1]);
      // Keep the 128-row block at small input widths and scale it down on wide weights.
      constexpr int row_alignment = 16;
      constexpr int max_half_rows = 128;
      constexpr int scratch_values = 64 * 1024;
      const int block = w->type == GGML_TYPE_F32 ? m
                       : std::clamp(scratch_values / k / row_alignment * row_alignment, row_alignment, max_half_rows);
      std::vector<float>* wide = nullptr;
      if (w->type != GGML_TYPE_F32) {
        thread_local std::vector<float> fallback;
        wide = workspace ? static_cast<std::vector<float>*>(workspace) : &fallback;
        const size_t needed = static_cast<size_t>(std::min(block, m)) * k;
        // Allocate the usual workspace on first use to avoid reallocating as shapes grow.
        if (wide->size() < needed) wide->resize(std::max(static_cast<size_t>(scratch_values), needed));
      }
      for (int64_t i = 0; i < x->ne[2] * x->ne[3]; ++i) {
        const char* weights = static_cast<const char*>(w->data) + (w->ne[2] == 1 ? 0 : i % x->ne[2]) * w->nb[2];
        const auto* rows = reinterpret_cast<const float*>(static_cast<const char*>(x->data) + (i % x->ne[2]) * x->nb[2] +
                                                          (i / x->ne[2]) * x->nb[3]);
        for (int j = 0; j < m; j += block) {
          const int mb = std::min(block, m - j);
          const char* from = weights + static_cast<size_t>(j) * w->nb[1];
          const float* b = reinterpret_cast<const float*>(from);
          if (wide) {
            widen(from, w->type, wide->data(), static_cast<int64_t>(mb) * k);
            b = wide->data();
          }
          cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasTrans, n, mb, k, 1.0f, rows, static_cast<int>(x->nb[1] / sizeof(float)), b, k,
                      0.0f, static_cast<float*>(out->data) + i * m * n + j, m);
        }
      }
    };
    ggml_tensor* operands[] = {w, x};
    return ggml_custom_4d(c, GGML_TYPE_F32, w->ne[1], x->ne[1], x->ne[2], x->ne[3], operands, 2, multiply, 1, half_workspace);
  }
#else
  (void)cpu;
  (void)strided_x;
  (void)half;
  (void)half_workspace;
#endif
  return ggml_mul_mat(c, w, x);
}

}  // namespace mm

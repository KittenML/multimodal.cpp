// The attention of one layer, shared by the model and its test.
#pragma once

#include <ggml.h>

namespace mm_diar {

// A ggml patched with tools/ggml_cuda_attention_fp32.patch has a fused F32 attention kernel for CUDA.
#ifdef GGML_FLASH_ATTN_EXT_FP32_KV
constexpr bool kFusedF32 = true;
#else
constexpr bool kFusedF32 = false;
#endif

enum class Attention {
  kMatmul,    // scores, softmax and values as separate F32 ops
  kFusedF32,  // one kernel, F32: only where kFusedF32 and on CUDA
  kFlash,     // ggml's flash attention, which keeps keys and values in F16 on CUDA
};

// q [head dim, window, heads, streams]; k and v [head dim, keys, heads, streams], contiguous for kMatmul. mask is
// added to the scores, [keys, window, 1, streams], or nullptr: F32 for kMatmul, F16 otherwise.
// Returns [head dim, heads, window, streams].
inline ggml_tensor* attend(ggml_context* c, ggml_tensor* q, ggml_tensor* k, ggml_tensor* v, ggml_tensor* mask,
                           float scale, Attention kind) {
  if (kind == Attention::kMatmul) {
    // The softmax applies the scale and the mask as it reads, so neither is a pass of its own.
    ggml_tensor* scores = ggml_mul_mat(c, k, q);  // [keys, window, heads, streams]
    ggml_tensor* weights = ggml_soft_max_ext_inplace(c, scores, mask, scale, 0.0f);
    ggml_tensor* vt = ggml_cont(c, ggml_permute(c, v, 1, 0, 2, 3));
    return ggml_cont(c, ggml_permute(c, ggml_mul_mat(c, vt, weights), 0, 2, 1, 3));
  }
  ggml_tensor* a = ggml_flash_attn_ext(c, q, k, v, mask, scale, 0.0f, 0.0f);
#ifdef GGML_FLASH_ATTN_EXT_FP32_KV
  if (kind == Attention::kFusedF32) ggml_flash_attn_ext_set_fp32_kv(a);
#endif
  return a;
}

}  // namespace mm_diar

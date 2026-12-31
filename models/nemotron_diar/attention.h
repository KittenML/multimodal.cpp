// The attention of one layer, shared by the model and its test.
#pragma once

#include <ggml.h>

#if defined(__APPLE__)
#include <TargetConditionals.h>
#if TARGET_OS_OSX  // iOS is left as it was: this has not been measured on an iPhone
#define MM_DIAR_ACCELERATE
#define ACCELERATE_NEW_LAPACK
#include <Accelerate/Accelerate.h>
#include <sys/sysctl.h>

#include <cstring>
#include <vector>
#endif
#endif

namespace mm_diar {

// Macs with SME2 (M4 and later), where Accelerate runs on the matrix units. shortcut: M1 to M3 and iOS keep the NEON
// and ggml kernels; Accelerate was not measured there.
inline bool apple_sme2() {
#ifdef MM_DIAR_ACCELERATE
  static const bool has = [] {
    int x = 0;
    size_t n = sizeof x;
    return sysctlbyname("hw.optional.arm.FEAT_SME2", &x, &n, nullptr, 0) == 0 && x != 0;
  }();
  return has;
#else
  return false;
#endif
}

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
  kAccelerate,  // Apple CPUs: products and softmax through Accelerate, F32, on every thread of the graph
};

#ifdef MM_DIAR_ACCELERATE
// One thread's share of kAccelerate, a head of a stream at a time: dst = softmax(scale q k^T + mask) v.
inline void accelerate_attention(ggml_tensor* dst, int ith, int nth, void* data) {
  const ggml_tensor *q = dst->src[0], *k = dst->src[1], *v = dst->src[2], *mask = dst->src[3];
  const int D = static_cast<int>(q->ne[0]), Q = static_cast<int>(q->ne[1]), H = static_cast<int>(q->ne[2]),
            K = static_cast<int>(k->ne[1]);
  float scale;
  std::memcpy(&scale, &data, sizeof scale);
  thread_local std::vector<float> scores, out;
  scores.resize(static_cast<size_t>(Q) * K);
  out.resize(static_cast<size_t>(Q) * D);
  for (int job = ith; job < H * q->ne[3]; job += nth) {
    const int h = job % H, s = job / H;
    const auto head = [&](const ggml_tensor* t) {
      return reinterpret_cast<const float*>(static_cast<const char*>(t->data) + h * t->nb[2] + s * t->nb[3]);
    };
    cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasTrans, Q, K, D, scale, head(q), D, head(k), D, 0.f, scores.data(), K);
    for (int i = 0; i < Q; ++i) {
      float* row = scores.data() + static_cast<size_t>(i) * K;
      if (mask) {
        const char* add = static_cast<const char*>(mask->data) + i * mask->nb[1] + s * mask->nb[3];
        vDSP_vadd(row, 1, reinterpret_cast<const float*>(add), 1, row, 1, K);
      }
      float top, sum;
      vDSP_maxv(row, 1, &top, K);
      top = -top;
      vDSP_vsadd(row, 1, &top, row, 1, K);
      vvexpf(row, row, &K);
      vDSP_sve(row, 1, &sum, K);
      vDSP_vsdiv(row, 1, &sum, row, 1, K);
    }
    cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasNoTrans, Q, D, K, 1.f, scores.data(), K, head(v), D, 0.f, out.data(),
                D);
    float* to = static_cast<float*>(dst->data) + static_cast<size_t>(s) * Q * H * D;
    for (int i = 0; i < Q; ++i) {
      std::memcpy(to + (static_cast<size_t>(i) * H + h) * D, out.data() + static_cast<size_t>(i) * D, D * sizeof(float));
    }
  }
}
#endif

// q [head dim, window, heads, streams]; k and v [head dim, keys, heads, streams], contiguous for kMatmul and
// kAccelerate (q too). mask is added to the scores, [keys, window, 1, streams], or nullptr: F32 for kMatmul and
// kAccelerate, F16 otherwise.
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
#ifdef MM_DIAR_ACCELERATE
  if (kind == Attention::kAccelerate) {
    ggml_tensor* args[] = {q, k, v, mask};
    void* data = nullptr;  // the scale's bits: ggml keeps only the pointer
    std::memcpy(&data, &scale, sizeof scale);
    return ggml_custom_4d(c, GGML_TYPE_F32, q->ne[0], q->ne[2], q->ne[1], q->ne[3], args, mask ? 4 : 3,
                          accelerate_attention, GGML_N_TASKS_MAX, data);
  }
#endif
  ggml_tensor* a = ggml_flash_attn_ext(c, q, k, v, mask, scale, 0.0f, 0.0f);
#ifdef GGML_FLASH_ATTN_EXT_FP32_KV
  if (kind == Attention::kFusedF32) ggml_flash_attn_ext_set_fp32_kv(a);
#endif
  return a;
}

}  // namespace mm_diar

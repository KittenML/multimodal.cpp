// Multimodal.cpp whisper CPU kernels (x86-64 AVX2 + FMA + F16C; Zen 2 target).
// T0 numerics: weights are stored fp16 exactly as in the checkpoint and widened to fp32
// (exact) before every multiply; all arithmetic and accumulation is fp32.
#pragma once
#include <cstddef>
#include <cstdint>
#include <vector>

#include "mm_threadpool.h"

namespace vcw_cpu {

void* aligned_alloc64(size_t bytes);
void aligned_free(void* p);

template <class T>
struct ABuf {  // 64-byte aligned buffer
  T* p = nullptr;
  size_t n = 0;
  ABuf() = default;
  explicit ABuf(size_t count) { resize(count); }
  ABuf(const ABuf&) = delete;
  ABuf& operator=(const ABuf&) = delete;
  ABuf(ABuf&& o) noexcept : p(o.p), n(o.n) { o.p = nullptr; o.n = 0; }
  ABuf& operator=(ABuf&& o) noexcept { std::swap(p, o.p); std::swap(n, o.n); return *this; }
  ~ABuf() { aligned_free(p); }
  void resize(size_t count) {  // contents not preserved
    if (count <= n) return;
    aligned_free(p);
    p = (T*)aligned_alloc64(count * sizeof(T) + 64);
    n = count;
  }
  T* data() { return p; }
  const T* data() const { return p; }
  T& operator[](size_t i) { return p[i]; }
  const T& operator[](size_t i) const { return p[i]; }
};

// Linear weight y = x W^T + b with W [N][K] fp16, packed into 16-column panels:
// panel p holds W[p*16 + i][k] at w[(p*K + k)*16 + i]; N is zero-padded to a multiple of 16.
struct PackedW {
  int N = 0, K = 0, NP = 0;  // NP = number of 16-wide panels
  ABuf<uint16_t> w;
  ABuf<float> bias;  // N padded, fp32 (widened exactly), zeros when the layer has no bias
  bool has_bias = false;
};

// Pack from a row-major fp16 matrix W[N][K] (ldw = row stride in elements).
void pack_weight(PackedW& out, const uint16_t* W, int N, int K, const uint16_t* bias_f16);
// Pack a Conv1d weight [N][C][3] reordered to K index = k*C + c (time-major im2col).
void pack_conv_weight(PackedW& out, const uint16_t* W, int N, int C, const uint16_t* bias_f16);

enum Epi { EPI_NONE = 0, EPI_GELU = 1, EPI_RESID = 2 };

struct GemmScratch {
  ABuf<float> apack;                 // packed A for the large-M path
  std::vector<ABuf<float>> bpanel;   // per-thread widened B blocks
  std::vector<ABuf<float>> tmp;      // per-thread scratch
};

// C[M][N] (row stride ldc) = epi(A[M][K] (row stride lda; rows may overlap) * W^T + bias)
// EPI_RESID: C += A W^T + bias (C holds the residual on entry).
void gemm(ThreadPool& tp, GemmScratch& s, const float* A, int lda, int M, const PackedW& W, float* C, int ldc, Epi epi);

// Tunables (set from env in the engine for screens).
struct GemmTune {
  int kc = 1280; int mc = 300; int small_m = 24;  // kc/mc from the initial sweep (whisper-cpu DECISIONS 12)
  int nopack = 1;  // 1: micro-kernel broadcasts A straight from its 6 row-major rows (no A packing pass); same sums
};
GemmTune& gemm_tune();

// Row-wise LayerNorm (eps 1e-5) on [M][D] fp32, gamma/beta fp32.
void layer_norm(ThreadPool& tp, const float* x, float* y, int M, int D, const float* g, const float* b, float eps = 1e-5f);
void layer_norm_rows(const float* x, float* y, int M, int D, const float* g, const float* b, float eps = 1e-5f);

// Vector math helpers (AVX2), exposed for attention and tests.
void exp_inplace(float* x, int n);         // x = exp(x)
float gelu_ref(float x);                   // 0.5 x (1 + erf(x / sqrt 2)), scalar std::erf
void gelu_inplace(float* x, int n);        // vectorised GELU (exact-erf form)

// Encoder self-attention (non-causal, head dim 64) on fused qkv [T][3D] -> out [T][D].
struct AttnScratch {
  ABuf<float> kt, v;                  // packed K^T / V per head
  std::vector<ABuf<float>> per_thread; // q pack, scores, P pack
};
void encoder_attention(ThreadPool& tp, AttnScratch& s, const float* qkv, int T, int D, int H, float* out);
int& attn_qb();  // query rows per attention work item (tunable, row-major kernel)
int& attn_impl();  // 1 = transposed S^T kernel (default), 0 = row-major kernel
void attn_phase_enable(bool on);                // rdtsc counters: pack-Q, S=QK^T, softmax, PV
void attn_phase_read(unsigned long long out[4]);

// Building blocks shared with the decoder cross-attention.
void pack_head_kv(const float* K, int ldk, const float* V, int ldv, int T, int hd, float* kt, float* vp);
size_t attn_qblock_scratch(int qn, int T, int hd);
void attn_qblock(const float* q, int ldq, int qn, float qscale, const float* kt, const float* vp, int T, int hd,
                 float* out, int ldo, float* scratch);

void widen_f16(const uint16_t* src, float* dst, size_t n);

}  // namespace vcw_cpu

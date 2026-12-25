// Multimodal.cpp Kyutai TTS CPU plugin: threading and small numeric helpers.
// No torch, no Python. Arithmetic is fp32; the exactness rules are in kyutai_engine.h.
#pragma once
#if defined(__aarch64__)
#include "../../../../kernels/cpu/kyutai/avx2_neon.h"
#else
#include <immintrin.h>
#endif

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <functional>
#include <string>
#include <thread>
#include <vector>

namespace mm_kyutai {

std::vector<int> parse_cpus(const std::string& s);  // "1,2,3" or "1-4,7" -> list
void pin_this_thread(int cpu);

// Pinned spin pool. run(f) calls f(tid, nthreads) on every thread (the caller is tid 0) and returns when all are
// done. Workers spin on a generation counter for ~2 ms, then poll with short sleeps, so the ~150 back-to-back
// GEMVs of one decode step never pay an OS wake-up. One pool per pipeline stage (LM, Mimi).
class Pool {
 public:
  Pool(int nthreads, std::vector<int> cpus);
  ~Pool();
  Pool(const Pool&) = delete;
  Pool& operator=(const Pool&) = delete;
  int size() const { return n_; }
  void run(const std::function<void(int, int)>& f);

 private:
  void loop(int i);
  int n_;
  std::vector<int> cpus_;
  std::vector<std::thread> th_;
  std::atomic<uint64_t> gen_{0};
  std::atomic<int> pending_{0};
  std::atomic<bool> stop_{false};
  const std::function<void(int, int)>* job_ = nullptr;
  bool caller_pinned_ = false;
};

// Static contiguous split of [0, n) into nt parts aligned to `align`.
inline void split(int64_t n, int tid, int nt, int64_t align, int64_t& b, int64_t& e) {
  int64_t chunk = (n + nt - 1) / nt;
  chunk = (chunk + align - 1) / align * align;
  b = std::min<int64_t>(n, tid * chunk);
  e = std::min<int64_t>(n, b + chunk);
}

template <class F>
void par_blocks(Pool& p, int64_t n, F&& f) {
  p.run([&](int tid, int nt) {
    int64_t b, e;
    split(n, tid, nt, 1, b, e);
    if (b < e) f(b, e);
  });
}

// Fixed-order horizontal sum of 8 lanes (same tree as the bf16 GEMV).
static inline float hsum8_f(__m256 v) {
  __m128 lo = _mm256_castps256_ps128(v), hi = _mm256_extractf128_ps(v, 1);
  __m128 s = _mm_add_ps(lo, hi);
  __m128 sh = _mm_movehl_ps(s, s);
  s = _mm_add_ps(s, sh);
  sh = _mm_shuffle_ps(s, s, 0x1);
  s = _mm_add_ss(s, sh);
  return _mm_cvtss_f32(s);
}

inline float dot(const float* a, const float* b, int64_t n) {
  __m256 s0 = _mm256_setzero_ps(), s1 = _mm256_setzero_ps();
  int64_t i = 0;
  for (; i + 16 <= n; i += 16) {
    s0 = _mm256_fmadd_ps(_mm256_loadu_ps(a + i), _mm256_loadu_ps(b + i), s0);
    s1 = _mm256_fmadd_ps(_mm256_loadu_ps(a + i + 8), _mm256_loadu_ps(b + i + 8), s1);
  }
  float r = hsum8_f(_mm256_add_ps(s0, s1));
  for (; i < n; ++i) r += a[i] * b[i];
  return r;
}

// moshi _rms_norm: var = eps + mean(x^2); y = x * (alpha * rsqrt(var)).
inline void rms_norm(const float* x, const float* alpha, float eps, int64_t D, float* y) {
  double acc = 0.0;
  for (int64_t i = 0; i < D; ++i) acc += static_cast<double>(x[i]) * x[i];
  const float var = eps + static_cast<float>(acc / D);
  const float r = 1.0f / std::sqrt(var);
  for (int64_t i = 0; i < D; ++i) y[i] = x[i] * (alpha[i] * r);
}

// LayerNorm with weight and bias (two-pass, double accumulation).
inline void layer_norm(const float* x, const float* w, const float* b, float eps, int64_t D, float* y,
                       int64_t xstride = 1, int64_t ystride = 1) {
  double s = 0.0;
  for (int64_t i = 0; i < D; ++i) s += x[i * xstride];
  const double mean = s / D;
  double v = 0.0;
  for (int64_t i = 0; i < D; ++i) { const double d = x[i * xstride] - mean; v += d * d; }
  const float rstd = 1.0f / std::sqrt(static_cast<float>(v / D) + eps);
  const float meanf = static_cast<float>(mean);
  for (int64_t i = 0; i < D; ++i) y[i * ystride] = (x[i * xstride] - meanf) * rstd * w[i] + b[i];
}

// Single-query attention over rows base + idx[j]*stride: out = sum_j softmax(scale * q.k_j) v_j.
inline void attend(const float* q, const float* kbase, const float* vbase, int64_t stride, const int32_t* idx,
                   int64_t T, int64_t hd, float scale, float* out, std::vector<float>& s) {
  s.resize(T);
  float mx = -INFINITY;
  for (int64_t j = 0; j < T; ++j) {
    s[j] = dot(q, kbase + static_cast<int64_t>(idx[j]) * stride, hd) * scale;
    mx = std::max(mx, s[j]);
  }
  float den = 0.f;
  for (int64_t j = 0; j < T; ++j) { s[j] = std::exp(s[j] - mx); den += s[j]; }
  const float inv = 1.0f / den;
  for (int64_t d = 0; d < hd; ++d) out[d] = 0.f;
  for (int64_t j = 0; j < T; ++j) {
    const float p = s[j] * inv;
    const float* v = vbase + static_cast<int64_t>(idx[j]) * stride;
    int64_t d = 0;
    const __m256 pv = _mm256_set1_ps(p);
    for (; d + 8 <= hd; d += 8)
      _mm256_storeu_ps(out + d, _mm256_fmadd_ps(pv, _mm256_loadu_ps(v + d), _mm256_loadu_ps(out + d)));
    for (; d < hd; ++d) out[d] += p * v[d];
  }
}

inline float silu(float x) { return x / (1.0f + std::exp(-x)); }
inline float gelu_erf(float x) { return 0.5f * x * (1.0f + std::erf(x * 0.70710678118654752440f)); }
inline float elu1(float x) { return x > 0.f ? x : std::expm1(x); }

// AVX2 expm1 for x <= 0 (Cephes-style range reduction for exp; a degree-8 Taylor polynomial for |x| < 0.25, where
// exp(x) - 1 would cancel). Max relative error ~2 ulp: the same rounding class as torch's vectorised expm1.
static inline __m256 expm1_neg_avx2(__m256 x) {
  const __m256 one = _mm256_set1_ps(1.f);
  // small |x|: x + x^2/2 + ... + x^8/8!  (Horner)
  __m256 p = _mm256_set1_ps(1.f / 40320.f);
  p = _mm256_fmadd_ps(p, x, _mm256_set1_ps(1.f / 5040.f));
  p = _mm256_fmadd_ps(p, x, _mm256_set1_ps(1.f / 720.f));
  p = _mm256_fmadd_ps(p, x, _mm256_set1_ps(1.f / 120.f));
  p = _mm256_fmadd_ps(p, x, _mm256_set1_ps(1.f / 24.f));
  p = _mm256_fmadd_ps(p, x, _mm256_set1_ps(1.f / 6.f));
  p = _mm256_fmadd_ps(p, x, _mm256_set1_ps(0.5f));
  p = _mm256_fmadd_ps(p, x, one);
  const __m256 small = _mm256_mul_ps(p, x);
  // exp(x) for x in [-88, 0]: x = n ln2 + r, |r| <= ln2/2
  const __m256 xc = _mm256_max_ps(x, _mm256_set1_ps(-87.f));
  const __m256 n = _mm256_round_ps(_mm256_mul_ps(xc, _mm256_set1_ps(1.44269504088896341f)), _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
  __m256 r = _mm256_fnmadd_ps(n, _mm256_set1_ps(0.693359375f), xc);
  r = _mm256_fnmadd_ps(n, _mm256_set1_ps(-2.12194440e-4f), r);
  __m256 e = _mm256_set1_ps(1.9875691500e-4f);
  e = _mm256_fmadd_ps(e, r, _mm256_set1_ps(1.3981999507e-3f));
  e = _mm256_fmadd_ps(e, r, _mm256_set1_ps(8.3334519073e-3f));
  e = _mm256_fmadd_ps(e, r, _mm256_set1_ps(4.1665795894e-2f));
  e = _mm256_fmadd_ps(e, r, _mm256_set1_ps(1.6666665459e-1f));
  e = _mm256_fmadd_ps(e, r, _mm256_set1_ps(5.0000001201e-1f));
  e = _mm256_fmadd_ps(e, _mm256_mul_ps(r, r), _mm256_add_ps(r, one));
  const __m256i pw = _mm256_slli_epi32(_mm256_add_epi32(_mm256_cvtps_epi32(n), _mm256_set1_epi32(127)), 23);
  const __m256 big = _mm256_sub_ps(_mm256_mul_ps(e, _mm256_castsi256_ps(pw)), one);
  const __m256 use_small = _mm256_cmp_ps(x, _mm256_set1_ps(-0.25f), _CMP_GT_OQ);
  return _mm256_blendv_ps(big, small, use_small);
}

// In-place ELU(alpha=1) over n floats: x > 0 ? x : expm1(x).
inline void elu_inplace(float* v, int64_t n) {
  int64_t i = 0;
  const __m256 zero = _mm256_setzero_ps();
  for (; i + 8 <= n; i += 8) {
    const __m256 x = _mm256_loadu_ps(v + i);
    const __m256 pos = _mm256_cmp_ps(x, zero, _CMP_GT_OQ);
    if (_mm256_movemask_ps(pos) == 0xff) continue;
    const __m256 neg = expm1_neg_avx2(_mm256_min_ps(x, zero));
    _mm256_storeu_ps(v + i, _mm256_blendv_ps(neg, x, pos));
  }
  for (; i < n; ++i) v[i] = elu1(v[i]);
}

inline int64_t now_ns() {
  return std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now().time_since_epoch())
      .count();
}

}  // namespace mm_kyutai

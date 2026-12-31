// VieNeu CPU kernels (Zen 2 / AVX2+FMA).
//
// 1. gemm_bf16: C[M,N] = A[M,K](fp32) x W[K,N] where W is stored as bf16 in 16-column panels
//    (panel p holds columns 16p..16p+15, laid out [K][16]). bf16 -> fp32 widening is exact
//    (shift left 16), so with bf16-exact checkpoints this is an exact byte cut of an fp32 GEMM.
//    Each row's accumulation order is k = 0..K-1 with one FMA per k, independent of M and of the
//    thread split, so a row's result does not depend on which other rows share the batch.
// 2. qgemm_s16: int32 C[M,N] = A16[M,K] x W8[K,N] for ONNX DynamicQuantizeLinear + MatMulInteger.
//    A16 already holds (a_u8 - zero_point) as int16; W8 is int8 packed [N/16][K/2][2 groups][8 cols x 2 k].
//    vpmaddwd on sign-extended int16 is exact (no vpmaddubsw int16 saturation).
#pragma once
#include <immintrin.h>
#include <atomic>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <functional>
#include <thread>
#include <vector>
#include <condition_variable>
#include <mutex>
#include <cstdlib>
#if defined(__MWAITX__)
#include <cpuid.h>
#include <x86intrin.h>
#endif

namespace vn {

static inline __m256 bf16x8_to_f32(__m128i h) {
  return _mm256_castsi256_ps(_mm256_slli_epi32(_mm256_cvtepu16_epi32(h), 16));
}

template <int MR>
static inline void mk_bf16(const float* A, size_t lda, const uint16_t* P, int K, float* C, size_t ldc) {
  __m256 c0[MR], c1[MR];
  for (int r = 0; r < MR; ++r) { c0[r] = _mm256_setzero_ps(); c1[r] = _mm256_setzero_ps(); }
  for (int k = 0; k < K; ++k) {
    __m256i w = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(P + (size_t)k * 16));
    __m256 w0 = bf16x8_to_f32(_mm256_castsi256_si128(w));
    __m256 w1 = bf16x8_to_f32(_mm256_extracti128_si256(w, 1));
    for (int r = 0; r < MR; ++r) {
      __m256 a = _mm256_broadcast_ss(A + (size_t)r * lda + k);
      c0[r] = _mm256_fmadd_ps(a, w0, c0[r]);
      c1[r] = _mm256_fmadd_ps(a, w1, c1[r]);
    }
  }
  for (int r = 0; r < MR; ++r) {
    _mm256_storeu_ps(C + (size_t)r * ldc, c0[r]);
    _mm256_storeu_ps(C + (size_t)r * ldc + 8, c1[r]);
  }
}

// rows [0,M) x panels [p0,p1). C has ldc >= 16*P (padded columns are written).
static inline void gemm_bf16_panels(const float* A, size_t lda, int M, const uint16_t* W, int K, int p0, int p1,
                                    float* C, size_t ldc) {
  for (int p = p0; p < p1; ++p) {
    const uint16_t* P = W + (size_t)p * K * 16;
    float* Cp = C + (size_t)p * 16;
    int m = 0;
    for (; m + 6 <= M; m += 6) mk_bf16<6>(A + (size_t)m * lda, lda, P, K, Cp + (size_t)m * ldc, ldc);
    switch (M - m) {
      case 5: mk_bf16<5>(A + (size_t)m * lda, lda, P, K, Cp + (size_t)m * ldc, ldc); break;
      case 4: mk_bf16<4>(A + (size_t)m * lda, lda, P, K, Cp + (size_t)m * ldc, ldc); break;
      case 3: mk_bf16<3>(A + (size_t)m * lda, lda, P, K, Cp + (size_t)m * ldc, ldc); break;
      case 2: mk_bf16<2>(A + (size_t)m * lda, lda, P, K, Cp + (size_t)m * ldc, ldc); break;
      case 1: mk_bf16<1>(A + (size_t)m * lda, lda, P, K, Cp + (size_t)m * ldc, ldc); break;
      default: break;
    }
  }
}

// Same arithmetic as mk_bf16 (one FMA per k, k ascending) on pre-widened fp32 panels: bit-identical output,
// no per-k bf16->fp32 conversion (used for compute-bound prefill).
template <int MR>
static inline void mk_f32(const float* A, size_t lda, const float* P, int K, float* C, size_t ldc) {
  __m256 c0[MR], c1[MR];
  for (int r = 0; r < MR; ++r) { c0[r] = _mm256_setzero_ps(); c1[r] = _mm256_setzero_ps(); }
  for (int k = 0; k < K; ++k) {
    __m256 w0 = _mm256_loadu_ps(P + (size_t)k * 16);
    __m256 w1 = _mm256_loadu_ps(P + (size_t)k * 16 + 8);
    for (int r = 0; r < MR; ++r) {
      __m256 a = _mm256_broadcast_ss(A + (size_t)r * lda + k);
      c0[r] = _mm256_fmadd_ps(a, w0, c0[r]);
      c1[r] = _mm256_fmadd_ps(a, w1, c1[r]);
    }
  }
  for (int r = 0; r < MR; ++r) {
    _mm256_storeu_ps(C + (size_t)r * ldc, c0[r]);
    _mm256_storeu_ps(C + (size_t)r * ldc + 8, c1[r]);
  }
}

static inline void gemm_f32_panels(const float* A, size_t lda, int M, const float* W, int K, int p0, int p1,
                                   float* C, size_t ldc) {
  for (int p = p0; p < p1; ++p) {
    const float* P = W + (size_t)p * K * 16;
    float* Cp = C + (size_t)p * 16;
    int m = 0;
    for (; m + 6 <= M; m += 6) mk_f32<6>(A + (size_t)m * lda, lda, P, K, Cp + (size_t)m * ldc, ldc);
    switch (M - m) {
      case 5: mk_f32<5>(A + (size_t)m * lda, lda, P, K, Cp + (size_t)m * ldc, ldc); break;
      case 4: mk_f32<4>(A + (size_t)m * lda, lda, P, K, Cp + (size_t)m * ldc, ldc); break;
      case 3: mk_f32<3>(A + (size_t)m * lda, lda, P, K, Cp + (size_t)m * ldc, ldc); break;
      case 2: mk_f32<2>(A + (size_t)m * lda, lda, P, K, Cp + (size_t)m * ldc, ldc); break;
      case 1: mk_f32<1>(A + (size_t)m * lda, lda, P, K, Cp + (size_t)m * ldc, ldc); break;
      default: break;
    }
  }
}

template <int MR>
static inline void mk_s16(const int16_t* A, size_t lda, const int8_t* P, int K, int32_t* C, size_t ldc) {
  __m256i c0[MR], c1[MR];
  for (int r = 0; r < MR; ++r) { c0[r] = _mm256_setzero_si256(); c1[r] = _mm256_setzero_si256(); }
  const int KP = K / 2;
  for (int kp = 0; kp < KP; ++kp) {
    __m256i w0 = _mm256_cvtepi8_epi16(_mm_loadu_si128(reinterpret_cast<const __m128i*>(P + (size_t)kp * 32)));
    __m256i w1 = _mm256_cvtepi8_epi16(_mm_loadu_si128(reinterpret_cast<const __m128i*>(P + (size_t)kp * 32 + 16)));
    for (int r = 0; r < MR; ++r) {
      int32_t pair;
      std::memcpy(&pair, A + (size_t)r * lda + 2 * kp, 4);
      __m256i a = _mm256_set1_epi32(pair);
      c0[r] = _mm256_add_epi32(c0[r], _mm256_madd_epi16(a, w0));
      c1[r] = _mm256_add_epi32(c1[r], _mm256_madd_epi16(a, w1));
    }
  }
  for (int r = 0; r < MR; ++r) {
    _mm256_storeu_si256(reinterpret_cast<__m256i*>(C + (size_t)r * ldc), c0[r]);
    _mm256_storeu_si256(reinterpret_cast<__m256i*>(C + (size_t)r * ldc + 8), c1[r]);
  }
}

static inline void qgemm_s16_panels(const int16_t* A, size_t lda, int M, const int8_t* W, int K, int p0, int p1,
                                    int32_t* C, size_t ldc) {
  for (int p = p0; p < p1; ++p) {
    const int8_t* P = W + (size_t)p * K * 16;
    int32_t* Cp = C + (size_t)p * 16;
    int m = 0;
    for (; m + 4 <= M; m += 4) mk_s16<4>(A + (size_t)m * lda, lda, P, K, Cp + (size_t)m * ldc, ldc);
    switch (M - m) {
      case 3: mk_s16<3>(A + (size_t)m * lda, lda, P, K, Cp + (size_t)m * ldc, ldc); break;
      case 2: mk_s16<2>(A + (size_t)m * lda, lda, P, K, Cp + (size_t)m * ldc, ldc); break;
      case 1: mk_s16<1>(A + (size_t)m * lda, lda, P, K, Cp + (size_t)m * ldc, ldc); break;
      default: break;
    }
  }
}

// 8-wide expf (Cephes polynomial, range reduction by ln2; |rel err| ~1e-7, a few ulp vs libm). Inputs <= 0 here.
static inline __m256 exp256(__m256 x) {
  const __m256 hi = _mm256_set1_ps(88.3762626647949f), lo = _mm256_set1_ps(-88.3762626647949f);
  x = _mm256_min_ps(_mm256_max_ps(x, lo), hi);
  __m256 fx = _mm256_fmadd_ps(x, _mm256_set1_ps(1.44269504088896341f), _mm256_set1_ps(0.5f));
  fx = _mm256_floor_ps(fx);
  x = _mm256_fnmadd_ps(fx, _mm256_set1_ps(0.693359375f), x);
  x = _mm256_fnmadd_ps(fx, _mm256_set1_ps(-2.12194440e-4f), x);
  __m256 z = _mm256_mul_ps(x, x);
  __m256 y = _mm256_set1_ps(1.9875691500E-4f);
  y = _mm256_fmadd_ps(y, x, _mm256_set1_ps(1.3981999507E-3f));
  y = _mm256_fmadd_ps(y, x, _mm256_set1_ps(8.3334519073E-3f));
  y = _mm256_fmadd_ps(y, x, _mm256_set1_ps(4.1665795894E-2f));
  y = _mm256_fmadd_ps(y, x, _mm256_set1_ps(1.6666665459E-1f));
  y = _mm256_fmadd_ps(y, x, _mm256_set1_ps(5.0000001201E-1f));
  y = _mm256_fmadd_ps(y, z, x);
  y = _mm256_add_ps(y, _mm256_set1_ps(1.0f));
  __m256i e = _mm256_slli_epi32(_mm256_add_epi32(_mm256_cvttps_epi32(fx), _mm256_set1_epi32(127)), 23);
  return _mm256_mul_ps(y, _mm256_castsi256_ps(e));
}

static inline float hsum256(__m256 v) {
  __m128 lo = _mm_add_ps(_mm256_castps256_ps128(v), _mm256_extractf128_ps(v, 1));
  lo = _mm_add_ps(lo, _mm_movehl_ps(lo, lo));
  lo = _mm_add_ss(lo, _mm_shuffle_ps(lo, lo, 1));
  return _mm_cvtss_f32(lo);
}

// GQA attention for one query token and one K/V head shared by G query heads (head dim 64).
// q: G x 64 (unscaled), keys/values: n x 64. Scores = (q*sh).(k*sh) like the exported graph.
// sc: scratch >= G*n. out: G x 64 written at out + g*out_stride.
template <int G>
static inline void attn_gqa64(const float* q, const float* Kc, const float* Vc, int n, float sh, float* sc,
                              float* out, int out_stride) {
  __m256 vsh = _mm256_set1_ps(sh);
  __m256 qs[G][8];
  for (int g = 0; g < G; ++g)
    for (int i = 0; i < 8; ++i) qs[g][i] = _mm256_mul_ps(_mm256_loadu_ps(q + g * 64 + 8 * i), vsh);
  float mx[G];
  for (int g = 0; g < G; ++g) mx[g] = -INFINITY;
  for (int j = 0; j < n; ++j) {
    const float* kr = Kc + (size_t)j * 64;
    __m256 acc[G];
    for (int g = 0; g < G; ++g) acc[g] = _mm256_setzero_ps();
    for (int i = 0; i < 8; ++i) {
      __m256 kk = _mm256_mul_ps(_mm256_loadu_ps(kr + 8 * i), vsh);
      for (int g = 0; g < G; ++g) acc[g] = _mm256_fmadd_ps(qs[g][i], kk, acc[g]);
    }
    for (int g = 0; g < G; ++g) {
      float v = hsum256(acc[g]);
      sc[g * n + j] = v;
      mx[g] = v > mx[g] ? v : mx[g];
    }
  }
  for (int g = 0; g < G; ++g) {
    float* s = sc + g * n;
    __m256 vm = _mm256_set1_ps(mx[g]), vs = _mm256_setzero_ps();
    int j = 0;
    for (; j + 8 <= n; j += 8) {
      __m256 e = exp256(_mm256_sub_ps(_mm256_loadu_ps(s + j), vm));
      _mm256_storeu_ps(s + j, e);
      vs = _mm256_add_ps(vs, e);
    }
    float sum = hsum256(vs);
    for (; j < n; ++j) { s[j] = std::exp(s[j] - mx[g]); sum += s[j]; }
    float inv = 1.0f / sum;
    for (j = 0; j < n; ++j) s[j] *= inv;
  }
  __m256 o[G][8];
  for (int g = 0; g < G; ++g)
    for (int i = 0; i < 8; ++i) o[g][i] = _mm256_setzero_ps();
  for (int j = 0; j < n; ++j) {
    const float* vr = Vc + (size_t)j * 64;
    for (int i = 0; i < 8; ++i) {
      __m256 vv = _mm256_loadu_ps(vr + 8 * i);
      for (int g = 0; g < G; ++g) o[g][i] = _mm256_fmadd_ps(_mm256_set1_ps(sc[g * n + j]), vv, o[g][i]);
    }
  }
  for (int g = 0; g < G; ++g)
    for (int i = 0; i < 8; ++i) _mm256_storeu_ps(out + (size_t)g * out_stride + 8 * i, o[g][i]);
}

// Static split of [0,n) into nt contiguous parts (same split every call -> stable cache residency).
static inline void split(int n, int nt, int t, int& a, int& b) {
  a = (int)((int64_t)n * t / nt);
  b = (int)((int64_t)n * (t + 1) / nt);
}

// Wait until *p != v. mode 1: MONITORX/MWAITX (AMD Zen; the waiting hyperthread yields its core's
// resources to the SMT sibling instead of spinning), mode 0: PAUSE spin.
#if defined(__MWAITX__)
static inline int wait_mode() {
  // MWAITX only where CPUID says MONITORX exists (AMD family 15h+: CPUID 0x80000001 ECX bit 29); else PAUSE spin.
  static int m = [] {
    const char* e = getenv("VCVN_WAIT");
    if (e && e[0] == 's') return 0;
    unsigned a = 0, b = 0, c = 0, d = 0;
    if (!__get_cpuid(0x80000001u, &a, &b, &c, &d)) return 0;
    return (c >> 29) & 1u ? 1 : 0;
  }();
  return m;
}
#endif
// Wait (bounded) until a != v; returns true if it changed. Each iteration is ~1 us (MWAITX timer) or one PAUSE.
template <class A, class T>
static inline bool wait_change(const A& a, T v, long iters) {
#if defined(__MWAITX__)
  if (wait_mode() == 1) {
    for (long i = 0; i < iters; ++i) {
      if (a.load(std::memory_order_acquire) != v) return true;
      _mm_monitorx((void*)&a, 0, 0);
      if (a.load(std::memory_order_acquire) != v) return true;
      _mm_mwaitx(2, 0, 4000);
    }
    return a.load(std::memory_order_acquire) != v;
  }
#endif
  for (long i = 0; i < iters * 20; ++i) {
    if (a.load(std::memory_order_acquire) != v) return true;
    _mm_pause();
  }
  return a.load(std::memory_order_acquire) != v;
}

// ---- thread pool: fork/join over a fixed set of pinned workers; main thread is tid 0 ----
class Pool {
 public:
  explicit Pool(const std::vector<int>& cpus) : n_((int)cpus.size()) {
    if (n_ < 1) n_ = 1;
    cpus_ = cpus;
    for (int t = 1; t < n_; ++t) th_.emplace_back([this, t] { worker(t); });
  }
  ~Pool() {
    {
      std::lock_guard<std::mutex> g(m_);
      stop_ = true;
      gen_.fetch_add(1, std::memory_order_release);
    }
    cv_.notify_all();
    for (auto& t : th_) t.join();
  }
  int size() const { return n_; }
  void pin_self(int t) const;
  // Run f(tid, n) on all threads; returns when all are done.
  void run(const std::function<void(int, int)>& f) {
    fn_ = &f;
    done_.store(0, std::memory_order_relaxed);
    {
      std::lock_guard<std::mutex> g(m_);
      gen_.fetch_add(1, std::memory_order_release);
    }
    if (sleeping_.load(std::memory_order_acquire) > 0) cv_.notify_all();
    f(0, n_);
    int d;
    while ((d = done_.load(std::memory_order_acquire)) != n_ - 1) wait_change(done_, d, 1L << 40);
  }

 private:
  void worker(int t) {
    pin_self(t);
    uint32_t seen = 0;  // not gen_: a worker that starts after the first run() must still take that job
    for (;;) {
      uint32_t g;
      while ((g = gen_.load(std::memory_order_acquire)) == seen) {
        if (wait_change(gen_, seen, 3000)) continue;  // ~3 ms of cheap waiting before sleeping
        std::unique_lock<std::mutex> lk(m_);
        sleeping_.fetch_add(1, std::memory_order_acq_rel);
        cv_.wait(lk, [&] { return gen_.load(std::memory_order_acquire) != seen; });
        sleeping_.fetch_sub(1, std::memory_order_acq_rel);
      }
      seen = g;
      if (stop_) return;
      (*fn_)(t, n_);
      done_.fetch_add(1, std::memory_order_acq_rel);
    }
  }
  int n_;
  std::vector<int> cpus_;
  std::vector<std::thread> th_;
  std::atomic<uint32_t> gen_{0};
  std::atomic<int> done_{0};
  std::atomic<int> sleeping_{0};
  const std::function<void(int, int)>* fn_ = nullptr;
  std::mutex m_;
  std::condition_variable cv_;
  bool stop_ = false;
};

}  // namespace vn

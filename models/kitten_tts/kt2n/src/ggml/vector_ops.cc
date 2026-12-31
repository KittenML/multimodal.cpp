#include "vector_ops.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>

#if defined(_MSC_VER) && defined(__AVX2__)
#include <immintrin.h>
#endif

// One build serves every x86-64 CPU: the loader picks the widest version the machine has.
#if defined(__x86_64__) && defined(__ELF__) && !defined(__ANDROID__)
#define KT2N_WIDEST __attribute__((target_clones("arch=x86-64-v4", "arch=x86-64-v3", "default")))
#else
#define KT2N_WIDEST
#if defined(_M_X64) && !defined(__AVX2__)
#error "Build this file with /arch:AVX2: MSVC cannot pick the version at run time"
#endif
#endif

namespace kt2n::gg {
namespace {

constexpr float kRound = 12582912.0f;  // 1.5 * 2^23: adding it rounds a small float to an integer

inline float lower(float a, float b) { return std::min(a, b); }
inline float upper(float a, float b) { return std::max(a, b); }
inline float magnitude(float a) { return std::fabs(a); }
// 2^k, for shifted = k + kRound.
inline float power_of_two(float shifted) {
  int32_t bits;
  std::memcpy(&bits, &shifted, 4);
  bits = (bits - 0x4B400000 + 127) << 23;
  float power;
  std::memcpy(&power, &bits, 4);
  return power;
}

#if defined(_MSC_VER) && !defined(__clang__) && defined(__AVX2__)
// MSVC leaves the loops around exponential() scalar, so it gets eight values at a time by hand.
#define KT2N_EIGHT 1
struct Eight {
  __m256 v;
  Eight(__m256 x) : v(x) {}
  Eight(float x) : v(_mm256_set1_ps(x)) {}
};
inline Eight operator+(Eight a, Eight b) { return _mm256_add_ps(a.v, b.v); }
inline Eight operator-(Eight a, Eight b) { return _mm256_sub_ps(a.v, b.v); }
inline Eight operator*(Eight a, Eight b) { return _mm256_mul_ps(a.v, b.v); }
inline Eight operator/(Eight a, Eight b) { return _mm256_div_ps(a.v, b.v); }
inline Eight lower(Eight a, Eight b) { return _mm256_min_ps(a.v, b.v); }
inline Eight upper(Eight a, Eight b) { return _mm256_max_ps(a.v, b.v); }
inline Eight magnitude(Eight a) { return _mm256_andnot_ps(_mm256_set1_ps(-0.0f), a.v); }
inline Eight power_of_two(Eight shifted) {
  return _mm256_castsi256_ps(_mm256_slli_epi32(_mm256_add_epi32(_mm256_castps_si256(shifted.v), _mm256_set1_epi32(127 - 0x4B400000)), 23));
}
#endif

// exp(v) for v in [-87, 87].
template <class V>
inline V exponential(V v) {
  const V shifted = v * V(1.44269504088896341f) + V(kRound), k = shifted - V(kRound);
  const V r = (v - k * V(0.693359375f)) + k * V(2.12194440e-4f);
  const V p = V(1.0f) + r * (V(1.0f) + r * (V(0.5f) + r * (V(0.166666671634f) + r * (V(0.0416664853692f) + r * (V(0.00833336077630f) + r * V(0.00139304355252f))))));
  return p * power_of_two(shifted);
}

template <class V>
inline V mish(V x) {
  // e = exp(x), then tanh(log(1 + e)) = e (e + 2) / (e (e + 2) + 2).
  const V v = lower(upper(x, V(-40.0f)), V(20.0f));
  const V e = exponential(v), t = e * (e + V(2.0f));
  return x * (t / (t + V(2.0f)));
}

template <class V>
inline V gelu(V x) {
  // The upper tail Q(a) = 1 - Phi(a) of a = |x| is exp(-a^2 / 2) times a polynomial of 1 / (1 + p a), relative error
  // 1.2e-7 (Numerical Recipes, erfcc); then x Phi(x) is x - a Q(a) for x > 0 and -a Q(a) below.
  const V a = lower(magnitude(x), V(12.0f)), z = a * V(0.707106781186547524f), t = V(1.0f) / (V(1.0f) + V(0.5f) * z);
  const V g = V(-1.26551223f) + t * (V(1.00002368f) + t * (V(0.37409196f) + t * (V(0.09678418f) + t * (V(-0.18628806f) + t * (V(0.27886807f) +
              t * (V(-1.13520398f) + t * (V(1.48851587f) + t * (V(-0.82215223f) + t * V(0.17087277f)))))))));
  const V tail = V(0.5f) * t * exponential(g - z * z);
  return upper(x, V(0.0f)) - a * tail;
}

template <class V>
inline V snake(V x, V alpha) {
  // sin(t)^2 repeats every pi, so t is reduced to [-pi/2, pi/2] and the sign does not matter.
  const V t = x * alpha, k = (t * V(0.318309886183790672f) + V(kRound)) - V(kRound);
  const V r = ((t - k * V(3.140625f)) - k * V(9.67502593994140625e-4f)) - k * V(1.509957990978376432e-7f), q = r * r;
  const V s = r * (V(1.0f) + q * (V(-0.166666597127914428711f) + q * (V(8.33307858556509017944e-3f) + q * (V(-1.98106907191686332226e-4f) + q * V(2.60831598097865935415e-6f)))));
  return x + s * s / alpha;
}

KT2N_WIDEST void mish_row(const float* x, float* y, int64_t n) {
  int64_t i = 0;
#if KT2N_EIGHT
  for (; i + 8 <= n; i += 8) _mm256_storeu_ps(y + i, mish(Eight(_mm256_loadu_ps(x + i))).v);
#endif
  for (; i < n; ++i) y[i] = mish(x[i]);
}

KT2N_WIDEST void gelu_row(const float* x, float* y, int64_t n) {
  int64_t i = 0;
#if KT2N_EIGHT
  for (; i + 8 <= n; i += 8) _mm256_storeu_ps(y + i, gelu(Eight(_mm256_loadu_ps(x + i))).v);
#endif
  for (; i < n; ++i) y[i] = gelu(x[i]);
}

KT2N_WIDEST void snake_row(const float* x, const float* alpha, float* y, int64_t n) {
  int64_t i = 0;
#if KT2N_EIGHT
  for (; i + 8 <= n; i += 8) _mm256_storeu_ps(y + i, snake(Eight(_mm256_loadu_ps(x + i)), Eight(_mm256_loadu_ps(alpha + i))).v);
#endif
  for (; i < n; ++i) y[i] = snake(x[i], alpha[i]);
}

void rows_of(const ggml_tensor* t, int ith, int nth, int64_t* first, int64_t* last) {
  const int64_t rows = ggml_nrows(t);
  *first = rows * ith / nth;
  *last = rows * (ith + 1) / nth;
}

template <void (*Row)(const float*, float*, int64_t)>
void row_op(ggml_tensor* out, int ith, int nth, void*) {
  const ggml_tensor* x = out->src[0];
  int64_t first, last;
  rows_of(out, ith, nth, &first, &last);
  Row(static_cast<const float*>(x->data) + first * x->ne[0], static_cast<float*>(out->data) + first * x->ne[0],
      (last - first) * x->ne[0]);
}

void snake_op(ggml_tensor* out, int ith, int nth, void*) {
  const ggml_tensor *x = out->src[0], *alpha = out->src[1];
  int64_t first, last;
  rows_of(out, ith, nth, &first, &last);
  for (int64_t r = first; r < last; ++r)
    snake_row(static_cast<const float*>(x->data) + r * x->ne[0], static_cast<const float*>(alpha->data),
              static_cast<float*>(out->data) + r * x->ne[0], x->ne[0]);
}

}  // namespace

ggml_tensor* mish(ggml_context* c, ggml_tensor* x, bool cpu) {
  if (!cpu) return ggml_mul(c, x, ggml_tanh(c, ggml_softplus(c, x)));
  return ggml_custom_4d(c, GGML_TYPE_F32, x->ne[0], x->ne[1], 1, 1, &x, 1, row_op<mish_row>, GGML_N_TASKS_MAX, nullptr);
}

ggml_tensor* gelu(ggml_context* c, ggml_tensor* x, bool cpu) {
  if (!cpu) return ggml_gelu_erf(c, x);
  return ggml_custom_4d(c, GGML_TYPE_F32, x->ne[0], x->ne[1], 1, 1, &x, 1, row_op<gelu_row>, GGML_N_TASKS_MAX, nullptr);
}

ggml_tensor* snake(ggml_context* c, ggml_tensor* x, ggml_tensor* alpha, bool cpu) {
  if (!cpu) return ggml_add(c, x, ggml_div(c, ggml_sqr(c, ggml_sin(c, ggml_mul(c, x, alpha))), alpha));
  ggml_tensor* args[] = {x, alpha};
  return ggml_custom_4d(c, GGML_TYPE_F32, x->ne[0], x->ne[1], 1, 1, args, 2, snake_op, GGML_N_TASKS_MAX, nullptr);
}

}  // namespace kt2n::gg

#include "vector_ops.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>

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

// exp(v) for v in [-87, 87].
inline float exponential(float v) {
  const float shifted = v * 1.44269504088896341f + kRound, k = shifted - kRound;
  const float r = (v - k * 0.693359375f) + k * 2.12194440e-4f;
  const float p = 1.0f + r * (1.0f + r * (0.5f + r * (0.166666671634f + r * (0.0416664853692f + r * (0.00833336077630f + r * 0.00139304355252f)))));
  int32_t bits;
  std::memcpy(&bits, &shifted, 4);
  bits = (bits - 0x4B400000 + 127) << 23;
  float power;
  std::memcpy(&power, &bits, 4);
  return p * power;
}

KT2N_WIDEST void mish_row(const float* x, float* y, int64_t n) {
  for (int64_t i = 0; i < n; ++i) {
    // e = exp(x), then tanh(log(1 + e)) = e (e + 2) / (e (e + 2) + 2).
    const float v = std::min(std::max(x[i], -40.0f), 20.0f);
    const float e = exponential(v), t = e * (e + 2.0f);
    y[i] = x[i] * (t / (t + 2.0f));
  }
}

KT2N_WIDEST void gelu_row(const float* x, float* y, int64_t n) {
  for (int64_t i = 0; i < n; ++i) {
    // The upper tail Q(a) = 1 - Phi(a) of a = |x| is exp(-a^2 / 2) times a polynomial of 1 / (1 + p a), relative error
    // 1.2e-7 (Numerical Recipes, erfcc); then x Phi(x) is x - a Q(a) for x > 0 and -a Q(a) below.
    const float a = std::min(std::fabs(x[i]), 12.0f), z = a * 0.707106781186547524f, t = 1.0f / (1.0f + 0.5f * z);
    const float g = -1.26551223f + t * (1.00002368f + t * (0.37409196f + t * (0.09678418f + t * (-0.18628806f + t * (0.27886807f +
                    t * (-1.13520398f + t * (1.48851587f + t * (-0.82215223f + t * 0.17087277f))))))));
    const float tail = 0.5f * t * exponential(g - z * z);
    y[i] = std::max(x[i], 0.0f) - a * tail;
  }
}

KT2N_WIDEST void snake_row(const float* x, const float* alpha, float* y, int64_t n) {
  for (int64_t i = 0; i < n; ++i) {
    // sin(t)^2 repeats every pi, so t is reduced to [-pi/2, pi/2] and the sign does not matter.
    const float t = x[i] * alpha[i], k = (t * 0.318309886183790672f + kRound) - kRound;
    const float r = ((t - k * 3.140625f) - k * 9.67502593994140625e-4f) - k * 1.509957990978376432e-7f, q = r * r;
    const float s = r * (1.0f + q * (-0.166666597127914428711f + q * (8.33307858556509017944e-3f + q * (-1.98106907191686332226e-4f + q * 2.60831598097865935415e-6f))));
    y[i] = x[i] + s * s / alpha[i];
  }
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

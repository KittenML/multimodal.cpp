#include "gelu.h"

#include "clones.h"

#include <algorithm>
#include <bit>
#include <cstdint>

namespace mm_qwen3_aligner {

// For z >= 0, erfc(z) = t * exp(-z * z + P(t)) with t = 1 / (1 + z / 2) and a polynomial P that keeps the relative error below
// 1.2e-7 (Numerical Recipes, "erfcc"). The smaller half of the bell keeps the precision that 1 + erf would lose.
MM_CLONES void gelu(float* x, size_t count) {
  for (size_t i = 0; i < count; ++i) {
    const float value = x[i], size = value < 0.f ? -value : value;
    const float z = (size < 13.f ? size : 13.f) * 0.70710678f, t = 1.f / (1.f + 0.5f * z);  // from 13 on erfc is no FP32 value
    float p = 0.17087277f;
    p = p * t - 0.82215223f;
    p = p * t + 1.48851587f;
    p = p * t - 1.13520398f;
    p = p * t + 0.27886807f;
    p = p * t - 0.18628806f;
    p = p * t + 0.09678418f;
    p = p * t + 0.37409196f;
    p = p * t + 1.00002368f;
    p = p * t - 1.26551223f - z * z;
    // exp(p) = 2^n * exp(r) with |r| <= ln(2) / 2
    const float n = static_cast<float>(static_cast<int32_t>(p * 1.44269504f - 0.5f));  // p < 0.5
    const float r = (p - n * 0.693145752f) - n * 1.42860677e-6f;
    float e = 1.f / 720;
    e = e * r + 1.f / 120;
    e = e * r + 1.f / 24;
    e = e * r + 1.f / 6;
    e = e * r + 0.5f;
    e = e * r + 1.f;
    e = e * r + 1.f;
    const float tail = 0.5f * t * e * std::bit_cast<float>((static_cast<int32_t>(n) + 127) << 23) * size;  // size * erfc(z) / 2
    x[i] = value < 0.f ? -tail : value - tail;
  }
}

ggml_tensor* gelu_inplace(ggml_context* c, ggml_tensor* x) {
  return ggml_map_custom1_inplace(c, x, [](ggml_tensor* y, const ggml_tensor*, int thread, int threads, void*) {
    constexpr int64_t kBlock = 1024;  // values, so that no cache line is shared
    const int64_t count = ggml_nelements(y), blocks = (count + kBlock - 1) / kBlock;
    const int64_t from = blocks * thread / threads * kBlock, to = std::min(count, blocks * (thread + 1) / threads * kBlock);
    if (from < to) gelu(static_cast<float*>(y->data) + from, static_cast<size_t>(to - from));
  }, GGML_N_TASKS_MAX, nullptr);
}

}  // namespace mm_qwen3_aligner

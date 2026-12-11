// Multimodal.cpp numerics kit: fixed-reduction-order helpers.
//
// Rule: a reduction's ORDER is part of the numerics contract and never depends on the thread
// count, batch size or ISA. Two shapes are provided:
//   * chain_sum: one sequential fp32 accumulation, element 0 first (what the GEMM/conv kernels do
//     per output, with FMA).
//   * blocked_sum: fixed-width blocks (default 8 lanes x sequential), lanes combined by a fixed
//     pairwise tree. Its result depends only on the data and the block width, so a SIMD and a
//     scalar implementation agree bit for bit.
//   * Welford mean/variance per segment, merged in segment order (Chan et al.), for masked
//     InstanceNorm/AdaIN over ragged batches: partials computed by any thread, merged in task order.
#pragma once

#include <cmath>
#include <cstddef>
#include <cstdint>

namespace vc::numerics {

inline float chain_sum(const float* x, size_t n) {
  float s = 0.0f;
  for (size_t i = 0; i < n; ++i) s = s + x[i];
  return s;
}

// lanes[l] accumulates x[l], x[l+8], x[l+16], ... sequentially; then ((0+1)+(2+3))+((4+5)+(6+7)).
inline float blocked_sum8(const float* x, size_t n) {
  float lane[8] = {0, 0, 0, 0, 0, 0, 0, 0};
  size_t i = 0;
  for (; i + 8 <= n; i += 8)
    for (int l = 0; l < 8; ++l) lane[l] = lane[l] + x[i + l];
  for (int l = 0; i + l < n; ++l) lane[l] = lane[l] + x[i + l];
  return ((lane[0] + lane[1]) + (lane[2] + lane[3])) + ((lane[4] + lane[5]) + (lane[6] + lane[7]));
}

struct Welford {
  double n = 0, mean = 0, m2 = 0;
  void add(double v) {
    n += 1;
    const double d = v - mean;
    mean += d / n;
    m2 += d * (v - mean);
  }
  // Merge `b` into *this (call in a fixed segment order for a fixed result).
  void merge(const Welford& b) {
    if (b.n == 0) return;
    if (n == 0) { *this = b; return; }
    const double nn = n + b.n, d = b.mean - mean;
    mean += d * (b.n / nn);
    m2 += b.m2 + d * d * (n * b.n / nn);
    n = nn;
  }
  double var_population() const { return n > 0 ? m2 / n : 0.0; }
};

}  // namespace vc::numerics

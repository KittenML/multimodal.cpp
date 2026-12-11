// Shared scalar epilogue/prologue helpers (compiled with -ffp-contract=off everywhere they are used).
#pragma once

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>

#include "vc/cpu/kernels.h"

namespace vc::cpu::detail {

// acc -> (acc + bias) + residual -> act. Separate roundings, in this order.
inline float apply_epilogue(float acc, const Epilogue& ep, int channel, const float* res) {
  if (ep.bias) acc = acc + ep.bias[channel];
  if (res) acc = acc + *res;
  switch (ep.act) {
    case Act::kNone: break;
    case Act::kRelu: acc = acc > 0.0f ? acc : 0.0f; break;
    case Act::kLeakyRelu: acc = acc > 0.0f ? acc : acc * ep.slope; break;
  }
  return acc;
}

// Input prologue for conv1d packing: v = scale*x + shift (mul, then add), then the activation.
inline float apply_prologue(float x, const Prologue& p, int ci) {
  float v = x;
  if (p.scale) v = v * p.scale[ci];
  if (p.shift) v = v + p.shift[ci];
  switch (p.act) {
    case PreAct::kNone: break;
    case PreAct::kLeakyRelu: v = v > 0.0f ? v : v * p.slope; break;
    case PreAct::kSnake: {
      const float a = p.alpha[ci];
      const float s = std::sin(a * v);
      v = v + (1.0f / a) * (s * s);
      break;
    }
  }
  return v;
}

inline int64_t round_up(int64_t x, int64_t m) { return (x + m - 1) / m * m; }

// Task claiming for a kernel call: affine (each lane keeps the same slice across calls/layers, so its data stays in
// its own L2/L3) when the call touches more than 1 MiB of activations/weights; tiny calls stay dynamic (Zen 2
// screen, 5 threads: affine 4-19% faster on 14 shapes from 0.4 to 12 MB; 7% slower on a 0.2 MB conv).
inline vc::platform::Sched sched_for_bytes(double bytes) {
  return bytes > 1048576.0 ? vc::platform::Sched::kAffine : vc::platform::Sched::kDynamic;
}

// Pick the block size (from `cands`, largest first) that minimises the makespan of `extent` split into
// blocks over `threads` workers, times `other_tasks` independent blocks along the other axis:
// cost(b) = ceil(other_tasks * ceil(extent / b) / threads) * min(b, extent). Ties keep the larger b.
// (Zen 2 screen: 16 GEMM tasks on 5 threads ran at 80% balance; 64 tasks at 98%.)
template <size_t N>
inline int pick_block_makespan(int64_t extent, int64_t other_tasks, int threads, const int (&cands)[N]) {
  int best = cands[0];
  int64_t best_cost = -1;
  for (int b : cands) {
    const int64_t tasks = other_tasks * ((extent + b - 1) / b);
    const int64_t cost = (tasks + threads - 1) / threads * std::min<int64_t>(b, extent);
    if (best_cost < 0 || cost < best_cost) { best_cost = cost; best = b; }
  }
  return best;
}

}  // namespace vc::cpu::detail

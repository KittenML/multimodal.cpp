// Sampling that reproduces the reference's random stream exactly.
//
// The reference seeds every request with torch.manual_seed(seed) and samples each token with moshi
// sample_token(top_k): probs = softmax(logits / temp); top-k; q = exponential_(1) on the k probabilities;
// token = argmax(probs / q).  torch 2.9.1 CPU draws float32 exponential_ element by element from its
// mt19937 engine: u = (random64() & (2^53 - 1)) * 2^-53 (double), e = -log1p(-u), cast to float, where
// random64() = (first 32-bit output << 32) | second output.  Checked bit for bit against torch on the dev host
// (250/250 equal for four seeds). std::mt19937 has the same seeding
// (1812433253 recurrence) and tempering as at::mt19937.
//
// softmax uses std::exp instead of torch's vectorised exp, so probabilities can differ by an ulp; that only
// matters at exact near-ties of probs/q (the same class of difference as summation order in the GEMVs).
#pragma once
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <random>
#include <vector>

namespace mm_kyutai {

class TorchCpuGenerator {
 public:
  explicit TorchCpuGenerator(uint64_t seed = 67280421310721ULL) { reseed(seed); }
  void reseed(uint64_t seed) { mt_.seed(static_cast<uint32_t>(seed & 0xffffffffu)); }
  uint32_t random() { return mt_(); }
  uint64_t random64() {
    const uint64_t hi = mt_(), lo = mt_();
    return (hi << 32) | lo;
  }
  float exponential1() {
    const double u = static_cast<double>(random64() & ((1ULL << 53) - 1)) * 0x1p-53;
    return static_cast<float>(-1.0 / 1.0 * std::log1p(-u));
  }

 private:
  std::mt19937 mt_;
};

// moshi sample_token(logits, use_sampling=True, temp, top_k) for one row. `work` is scratch.
inline int64_t sample_top_k(const float* logits, int64_t V, float temp, int64_t top_k, TorchCpuGenerator& gen,
                            std::vector<float>& work, std::vector<int32_t>& idx) {
  work.resize(V);
  float mx = -INFINITY;
  for (int64_t i = 0; i < V; ++i) {
    work[i] = logits[i] / temp;
    mx = std::max(mx, work[i]);
  }
  float sum = 0.f;
  for (int64_t i = 0; i < V; ++i) {
    work[i] = std::exp(work[i] - mx);
    sum += work[i];
  }
  const float inv = 1.0f / sum;
  for (int64_t i = 0; i < V; ++i) work[i] *= inv;
  // torch.topk: values descending; ties broken by lower index first.
  idx.resize(V);
  for (int64_t i = 0; i < V; ++i) idx[i] = static_cast<int32_t>(i);
  const int64_t k = std::min(top_k, V);
  std::partial_sort(idx.begin(), idx.begin() + k, idx.end(), [&](int32_t a, int32_t b) {
    return work[a] > work[b] || (work[a] == work[b] && a < b);
  });
  // q = exponential_(1) drawn in top-k order; argmax(p / q), first max wins.
  int64_t best = 0;
  float bestv = -INFINITY;
  for (int64_t j = 0; j < k; ++j) {
    const float q = gen.exponential1();
    const float r = work[idx[j]] / q;
    if (r > bestv) {
      bestv = r;
      best = j;
    }
  }
  return idx[best];
}

}  // namespace mm_kyutai

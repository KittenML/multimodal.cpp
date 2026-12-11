"""Fused VieNeu `vendor_stream` sampler: ONE kernel per codebook step.

Replaces, per codebook and frame, the vendor's GpuRepHistory.penalise + sample_gpu_rows chain
(~25 kernels incl. a 1024-wide sort and torch.multinomial; ~245 us per codebook at B=1 on gfx1100/WSL).
Semantics are the vendor streaming server's (`v3_turbo_serve/fused.py:138-163`), row by row:
  1. repetition penalty on codes seen in the window: l<0 ? l*p : l/p
  2. nan_to_num; greedy = argmax (used when temperature <= 0)
  3. scaled = l / max(T, 1e-6); sort descending
  4. kth = sorted[top_k-1] (top_k <= 0: no top-k)
  5. nucleus on the FULL softmax: drop i >= 1 if cumsum(probs)[i-1] > top_p; also drop sorted < kth
  6. sample from the softmax over the kept prefix
Differences from the vendor: float summation order (block reductions), tie order in the sort (lower index
first), and the random stream (counter-based splitmix64 per row instead of torch.multinomial's Philox).
Same distribution; not the same draws. Graph-safe: per-row counters live on the device and are
incremented by the kernel, so every replay draws fresh numbers.
"""
import torch
from torch.utils.cpp_extension import load_inline

_SRC = r'''
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <cfloat>
#include <cstdint>

__device__ __forceinline__ unsigned long long sm64(unsigned long long x) {
  x += 0x9E3779B97F4A7C15ULL;
  x = (x ^ (x >> 30)) * 0xBF58476D1CE4E5B9ULL;
  x = (x ^ (x >> 27)) * 0x94D049BB133111EBULL;
  return x ^ (x >> 31);
}

template <int V, int NT>
__global__ void __launch_bounds__(NT) vs_sample_kernel(
    const float* __restrict__ logits, long lstride,
    const int* __restrict__ counts, long cstride,
    const float* __restrict__ penalty, const float* __restrict__ temperature,
    const long* __restrict__ top_k, const float* __restrict__ top_p,
    long* __restrict__ rng_ctr, unsigned long long seed, int ch,
    long* __restrict__ out_code) {
  const int r = blockIdx.x, tid = threadIdx.x;
  __shared__ float sv[V];
  __shared__ int si[V];
  __shared__ float rf[NT];
  __shared__ int ri[NT];
  const float* lg = logits + (long)r * lstride;
  const int* cn = counts + (long)r * cstride;
  const float p = penalty[r], T = temperature[r];
  const float tc = fmaxf(T, 1e-6f);
  // 1-2: penalty, nan_to_num, greedy argmax (first max index)
  float bm = -FLT_MAX; int bi = 0x7fffffff;
  for (int j = tid; j < V; j += NT) {
    float l = lg[j];
    if (cn[j] > 0) l = (l < 0.f) ? l * p : l / p;
    if (isnan(l)) l = 0.f; else if (isinf(l)) l = l > 0.f ? FLT_MAX : -FLT_MAX;
    if (l > bm || (l == bm && j < bi)) { bm = l; bi = j; }
    sv[j] = l / tc;  // 3: scaled
    si[j] = j;
  }
  rf[tid] = bm; ri[tid] = bi;
  __syncthreads();
  for (int s = NT / 2; s > 0; s >>= 1) {
    if (tid < s) {
      float a = rf[tid], b = rf[tid + s]; int ia = ri[tid], ib = ri[tid + s];
      if (b > a || (b == a && ib < ia)) { rf[tid] = b; ri[tid] = ib; }
    }
    __syncthreads();
  }
  const int greedy = ri[0];
  __syncthreads();
  // 3: bitonic sort, descending by value, ties by lower index first
  for (int k = 2; k <= V; k <<= 1) {
    for (int j = k >> 1; j > 0; j >>= 1) {
      for (int i = tid; i < V; i += NT) {
        int x = i ^ j;
        if (x > i) {
          float a = sv[i], b = sv[x]; int ia = si[i], ib = si[x];
          bool a_first = (a > b) || (a == b && ia < ib);
          bool swap = ((i & k) == 0) ? !a_first : a_first;
          if (swap) { sv[i] = b; sv[x] = a; si[i] = ib; si[x] = ia; }
        }
      }
      __syncthreads();
    }
  }
  // full-softmax normaliser
  const float m = sv[0];
  float z = 0.f;
  for (int j = tid; j < V; j += NT) z += __expf(sv[j] - m);
  rf[tid] = z;
  __syncthreads();
  for (int s = NT / 2; s > 0; s >>= 1) {
    if (tid < s) rf[tid] += rf[tid + s];
    __syncthreads();
  }
  if (tid == 0) {
    const float Z = rf[0];
    const long K = top_k[r];
    const float kth = K > 0 ? sv[K - 1 < V - 1 ? (K - 1 < 0 ? 0 : K - 1) : V - 1] : -FLT_MAX;
    const float P = top_p[r];
    // 4-5: kept prefix [0, n)
    float cum = 0.f, S = 0.f; int n = 0;
    for (int i = 0; i < V; ++i) {
      if (i > 0 && cum > P) break;
      if (K > 0 && sv[i] < kth) break;
      const float e = __expf(sv[i] - m);
      cum += e / Z; S += e; ++n;
    }
    // 6: inverse-CDF draw over the kept prefix (renormalised softmax)
    long c = rng_ctr[r];
    unsigned long long h = sm64(seed ^ sm64(((unsigned long long)c << 20) ^ ((unsigned long long)r << 5) ^ (unsigned long long)ch));
    const float u = (float)((h >> 40) * (1.0 / 16777216.0));  // 24-bit uniform in [0,1)
    const float target = u * S;
    float acc = 0.f; int pick = n - 1;
    for (int i = 0; i < n; ++i) { acc += __expf(sv[i] - m); if (acc > target) { pick = i; break; } }
    rng_ctr[r] = c + 1;
    out_code[r] = (T <= 0.f) ? (long)greedy : (long)si[pick];
  }
}

torch::Tensor vs_sample(torch::Tensor logits, torch::Tensor counts, torch::Tensor penalty, torch::Tensor temperature,
                        torch::Tensor top_k, torch::Tensor top_p, torch::Tensor rng_ctr, int64_t seed, int64_t ch) {
  TORCH_CHECK(logits.size(1) == 1024 && logits.stride(1) == 1 && counts.stride(1) == 1, "V=1024, unit inner stride");
  TORCH_CHECK(logits.scalar_type() == at::kFloat && counts.scalar_type() == at::kInt, "dtypes");
  const int B = logits.size(0);
  auto out = torch::empty({B}, logits.options().dtype(torch::kLong));
  auto stream = at::cuda::getCurrentCUDAStream();
  vs_sample_kernel<1024, 256><<<B, 256, 0, stream>>>(
      logits.data_ptr<float>(), logits.stride(0), counts.data_ptr<int>(), counts.stride(0),
      penalty.data_ptr<float>(), temperature.data_ptr<float>(), top_k.data_ptr<long>(), top_p.data_ptr<float>(),
      rng_ctr.data_ptr<long>(), (unsigned long long)seed, (int)ch, out.data_ptr<long>());
  return out;
}
'''

_CPP = 'torch::Tensor vs_sample(torch::Tensor logits, torch::Tensor counts, torch::Tensor penalty, torch::Tensor temperature, torch::Tensor top_k, torch::Tensor top_p, torch::Tensor rng_ctr, int64_t seed, int64_t ch);'
_ext = None


def ext():
    global _ext
    if _ext is None:
        _ext = load_inline('vieneu_vs_sampler', cpp_sources=_CPP, cuda_sources=_SRC, functions=['vs_sample'],
                           extra_cuda_cflags=['-O3'], verbose=False)
    return _ext


def install(seed: int = None):
    """Patch StreamFrame._sample (before the scheduler captures its frame graph)."""
    import random
    from vieneu.v3_turbo_serve.stream import StreamFrame
    sd = seed if seed is not None else random.getrandbits(62)
    e = ext()

    def _sample(self, logits, ch):
        if not hasattr(self, '_vs_ctr'):
            self._vs_ctr = torch.zeros(self.B, dtype=torch.long, device=logits.device)
        code = e.vs_sample(logits.float().contiguous(), self.rep.counts[:, ch], self.penalty.float().contiguous(),
                           self.temperature.float().contiguous(), self.top_k.contiguous(), self.top_p.float().contiguous(),
                           self._vs_ctr, sd, ch)
        self.rep.add(ch, code)
        return code
    StreamFrame._sample = _sample
    return sd

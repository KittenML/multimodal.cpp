// Chatterbox Turbo T3 on CPU, FP32 (X tier). See t3_cpu.h for the ABI.
//
// Bottleneck this file attacks: at batch 1 every decode step must stream all
// 309M FP32 decode-path weights (1.24 GB) from DRAM, so the step is
// memory-bound. The reference (HF GPT-2 eager on PyTorch) adds ~600 op
// dispatches per token and recomputes the 376-row voice prefix every request.
// Here: one pinned thread team, weights packed once into 16-column panels so
// every thread streams long contiguous runs, spin barriers between the 7
// phases of a layer, the constant prefix K/V computed once, and the sampler
// fused into the same team (no Python per token).
#include "t3_cpu.h"
#include "platform.h"

#include <sched.h>
#if defined(__aarch64__) && defined(__linux__)
#include <asm/hwcap.h>
#include <sys/auxv.h>
#elif defined(__APPLE__)
#include <sys/sysctl.h>
#endif
#include <sys/mman.h>
#include <time.h>

#include <algorithm>
#include <atomic>
#include <cmath>
#include <condition_variable>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <limits>
#include <mutex>
#include <thread>
#include <vector>

#include "kernels/cpu/turbo/f32_panel.h"
#include "kernels/cpu/turbo/q8_panel.h"

namespace {

using vck::cpu::turbo::gemm_q8_tile6;
using vck::cpu::turbo::gemm_tile6;
using vck::cpu::turbo::gemv_q8_panels;
using vck::cpu::turbo::gemv_panels;
using vck::cpu::turbo::kNR;
using vck::cpu::turbo::pack_kn;
using vck::cpu::turbo::pack_nk;

double now_ms() {
  timespec ts;
  clock_gettime(CLOCK_MONOTONIC, &ts);
  return ts.tv_sec * 1e3 + ts.tv_nsec * 1e-6;
}

// 2 MiB-aligned allocation with transparent huge pages requested before the
// first touch: streaming 1.24 GB per token through 4 KiB pages costs ~300k
// TLB misses per step.
float* alloc_floats(size_t n, bool huge = true) {
  // 2 MiB-aligned but sized to the 4 KiB page: rounding every matrix up to 2 MiB cost up to 2 MiB of RSS per matrix
  // (Android kernels run THP=always and fault the rounded tail in as one huge page).
  const size_t bytes = ((n * sizeof(float)) + 4095) & ~size_t(4095);
  void* p = nullptr;
  if (posix_memalign(&p, 2u << 20, bytes) != 0) return nullptr;
  // Weights: huge pages (streamed every token). KV: 4 KiB pages, so a slot only
  // pays RSS for the positions it actually writes (a 2 MiB page per layer per
  // slot was ~1.5 GB at 16 slots).
  mm_advise_huge(p, bytes, huge);
  return static_cast<float*>(p);
}

struct Linear {  // packed panels + bias: FP32 (P) or Q8_0 (Q + S, the GGUF blocks repacked; q8_panel.h)
  float* P = nullptr;
  int8_t* Q = nullptr;
  uint16_t* S = nullptr;
  std::vector<float> b;
  int K = 0, N = 0, np = 0;
};

// W = GGUF Q8_0 [N][K] blocks (row n = output n).
void make_q8(Linear& L, const uint8_t* W, const float* b, int N, int K) {
  L.K = K; L.N = N; L.np = (N + kNR - 1) / kNR;
  L.Q = reinterpret_cast<int8_t*>(alloc_floats((static_cast<size_t>(L.np) * K * kNR + 3) / 4));
  // scales: 3-200 KB, read sequentially; 4 KiB pages so a 2 MiB THP does not cost 2 MiB of RSS per matrix
  L.S = reinterpret_cast<uint16_t*>(alloc_floats((static_cast<size_t>(L.np) * (K / 32) * kNR + 1) / 2, false));
  vck::cpu::turbo::pack_q8_nk(W, N, K, L.Q, L.S);
  L.b.assign(static_cast<size_t>(L.np) * kNR, 0.0f);
  if (b) std::memcpy(L.b.data(), b, sizeof(float) * N);
}

void free_lin(Linear& L) {
  free(L.P); free(L.Q); free(L.S);
  L.P = nullptr; L.Q = nullptr; L.S = nullptr;
}

void make_kn(Linear& L, const float* W, const float* b, int K, int N) {
  L.K = K; L.N = N; L.np = (N + kNR - 1) / kNR;
  L.P = alloc_floats(static_cast<size_t>(L.np) * K * kNR);
  pack_kn(W, K, N, L.P);
  L.b.assign(static_cast<size_t>(L.np) * kNR, 0.0f);
  if (b) std::memcpy(L.b.data(), b, sizeof(float) * N);
}

void make_nk(Linear& L, const float* W, const float* b, int N, int K) {
  L.K = K; L.N = N; L.np = (N + kNR - 1) / kNR;
  L.P = alloc_floats(static_cast<size_t>(L.np) * K * kNR);
  pack_nk(W, N, K, L.P);
  L.b.assign(static_cast<size_t>(L.np) * kNR, 0.0f);
  if (b) std::memcpy(L.b.data(), b, sizeof(float) * N);
}

struct Layer {
  std::vector<float> ln1w, ln1b, ln2w, ln2b;
  Linear qkv, aproj, fc, mproj;
};

// Thread team: workers are pinned; the caller blocks on a condition variable
// while a job runs (it never spins), workers spin only inside a job.
class Team {
 public:
  Team(int n, const int* cpus) : n_(n), sense_local_(n, 0) {
    for (int i = 0; i < n; ++i)
      th_.emplace_back([this, i, cpu = cpus ? cpus[i] : -1] { loop(i, cpu); });
  }
  ~Team() {
    {
      std::lock_guard<std::mutex> g(m_);
      quit_ = true;
      ++gen_;
    }
    cv_.notify_all();
    for (auto& t : th_) t.join();
  }
  int size() const { return n_; }
  void run(const std::function<void(int)>& job) {
    std::unique_lock<std::mutex> g(m_);
    job_ = &job;
    left_ = n_;
    ++gen_;
    cv_.notify_all();
    done_cv_.wait(g, [this] { return left_ == 0; });
    job_ = nullptr;
    int used = 0;  // reset the cursors this job used (workers are idle now)
    for (auto& ph : phase_) { used = std::max(used, ph.v); ph.v = 0; }
    for (int i = 0; i < used; ++i) cur_[i].v.store(0, std::memory_order_relaxed);
  }
  // Dynamic self-scheduling over [0, total) in chunks of >= `grain` (see render_ops.cc Team::grab: big and small
  // cores, equal static shares idle the big ones). One cursor per work loop of a job; every thread calls grab()
  // until it returns false. Items are computed exactly as before, by whichever thread takes them.
  bool grab(int tid, int total, int& b, int& e, int grain = 1) {
    int& ph = phase_[tid].v;
    if (ph >= static_cast<int>(cur_.size())) std::abort();
    const int chunk = std::max(grain, total / (n_ * 8));
    b = cur_[ph].v.fetch_add(chunk, std::memory_order_relaxed);
    if (b >= total) { ++ph; return false; }
    e = std::min(total, b + chunk);
    return true;
  }
  // Sense-reversing centralized barrier for the n workers.
  void barrier(int tid) {
    const int s = (sense_local_[tid] ^= 1);
    if (count_.fetch_add(1, std::memory_order_acq_rel) == n_ - 1) {
      count_.store(0, std::memory_order_relaxed);
      sense_.store(s, std::memory_order_release);
    } else {
      while (sense_.load(std::memory_order_acquire) != s) _mm_pause();
    }
  }

 private:
  void loop(int tid, int cpu) {
    mm_pin_thread(cpu);
    uint64_t seen = 0;
    for (;;) {
      const std::function<void(int)>* job;
      {
        std::unique_lock<std::mutex> g(m_);
        cv_.wait(g, [&] { return gen_ != seen; });
        seen = gen_;
        if (quit_) return;
        job = job_;
      }
      (*job)(tid);
      {
        std::lock_guard<std::mutex> g(m_);
        if (--left_ == 0) done_cv_.notify_one();
      }
    }
  }
  int n_;
  std::vector<std::thread> th_;
  std::mutex m_;
  std::condition_variable cv_, done_cv_;
  uint64_t gen_ = 0;
  int left_ = 0;
  bool quit_ = false;
  const std::function<void(int)>* job_ = nullptr;
  std::atomic<int> count_{0};
  std::atomic<int> sense_{0};
  std::vector<int> sense_local_;  // each element touched by one thread only
  struct alignas(64) Cur { std::atomic<int> v{0}; };
  struct alignas(64) Ph { int v = 0; };
  std::vector<Cur> cur_ = std::vector<Cur>(512);  // a decode step uses 4 per layer + 1 (head)
  std::vector<Ph> phase_ = std::vector<Ph>(n_);
};

inline void split(int total, int parts, int i, int& b, int& e) {
  const int q = total / parts, r = total % parts;
  b = i * q + std::min(i, r);
  e = b + q + (i < r ? 1 : 0);
}

// HF gelu_new: 0.5*x*(1+tanh(sqrt(2/pi)*(x+0.044715*x^3))), float32 like torch.
inline float gelu_new(float x) {
  const float c = 0.7978845608028654f;
  return 0.5f * x * (1.0f + std::tanh(c * (x + 0.044715f * (x * x * x))));
}

void layer_norm(const float* x, const float* w, const float* b, int d, float* y) {
  double s = 0.0;
  for (int i = 0; i < d; ++i) s += x[i];
  const double mean = s / d;
  double v = 0.0;
  for (int i = 0; i < d; ++i) {
    const double t = x[i] - mean;
    v += t * t;
  }
  const float rstd = static_cast<float>(1.0 / std::sqrt(v / d + 1e-5));
  const float m = static_cast<float>(mean);
  for (int i = 0; i < d; ++i) y[i] = (x[i] - m) * rstd * w[i] + b[i];
}

uint64_t splitmix64(uint64_t& s) {
  uint64_t z = (s += 0x9E3779B97F4A7C15ull);
  z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ull;
  z = (z ^ (z >> 27)) * 0x94D049BB133111EBull;
  return z ^ (z >> 31);
}

}  // namespace
namespace {

// HF LogitsProcessorList as configured by T3.inference_turbo:
// Temperature -> TopK -> TopP -> RepetitionPenalty, then softmax + multinomial.
int sample_hf(const float* logits, int V, const vct3_sampling& s, const std::vector<int>& history,
              uint64_t& rng, std::vector<float>& sc, std::vector<int>& idx, std::vector<float>& tmpv,
              std::vector<uint8_t>& seen, bool& all_inf) {
  const float ninf = -std::numeric_limits<float>::infinity();
  sc.resize(V);
  if (s.temperature > 0.0f && s.temperature != 1.0f)
    for (int i = 0; i < V; ++i) sc[i] = logits[i] / s.temperature;
  else
    std::copy(logits, logits + V, sc.begin());
  if (s.top_k > 0) {
    const int k = std::min(std::max(s.top_k, 1), V);
    tmpv.assign(sc.begin(), sc.end());
    std::nth_element(tmpv.begin(), tmpv.begin() + (k - 1), tmpv.end(), std::greater<float>());
    const float thr = tmpv[k - 1];
    for (int i = 0; i < V; ++i)
      if (sc[i] < thr) sc[i] = ninf;
  }
  if (s.top_p < 1.0f) {
    // Only finite scores matter: -inf entries have probability exactly 0, add
    // exactly 0 to the cumulative sum and are already removed. Sorting the
    // survivors (top-k keeps ~1000 of 6563) gives the same kept set.
    idx.clear();
    for (int i = 0; i < V; ++i)
      if (sc[i] != ninf) idx.push_back(i);
    const int n = static_cast<int>(idx.size());
    std::stable_sort(idx.begin(), idx.end(), [&](int x, int y) { return sc[x] < sc[y]; });
    const float mx = sc[idx[n - 1]];
    double tot = 0.0;
    tmpv.resize(n);
    for (int i = 0; i < n; ++i) {
      tmpv[i] = std::exp(sc[idx[i]] - mx);
      tot += tmpv[i];
    }
    const float inv = static_cast<float>(1.0 / tot);
    float cum = 0.0f;
    const float thr = 1.0f - s.top_p;
    for (int i = 0; i < n - 1; ++i) {  // last (largest) always kept
      cum += tmpv[i] * inv;
      if (cum <= thr) sc[idx[i]] = ninf;
    }
  }
  if (s.repetition_penalty != 1.0f) {
    seen.assign(V, 0);
    for (int t : history) {
      if (t < 0 || t >= V || seen[t]) continue;
      seen[t] = 1;
      const float v = sc[t];
      sc[t] = v < 0 ? v * s.repetition_penalty : v / s.repetition_penalty;
    }
  }
  float mx = ninf;
  for (int i = 0; i < V; ++i) mx = std::max(mx, sc[i]);
  all_inf = (mx == ninf);
  if (all_inf) return -1;
  double tot = 0.0;
  tmpv.resize(V);
  for (int i = 0; i < V; ++i) {
    tmpv[i] = std::exp(sc[i] - mx);
    tot += tmpv[i];
  }
  const double u = (splitmix64(rng) >> 11) * (1.0 / 9007199254740992.0);
  const double target = u * tot;
  double c = 0.0;
  int last_nz = 0;
  for (int i = 0; i < V; ++i) {
    if (tmpv[i] <= 0.0f) continue;
    last_nz = i;
    c += tmpv[i];
    if (c > target) return i;
  }
  return last_nz;
}

}  // namespace

// One request's decode state. K/V for positions >= n_prefix live in the
// slot's own buffers ([L][cap][d]); positions < n_prefix are read from the
// shared prefix cache (computed once), so admission copies nothing.
struct Slot {
  float* K = nullptr;
  float* V = nullptr;
  size_t lstride = 0;  // floats per layer in K/V
  int cap = 0;         // positions available after the prefix
  bool own = false;
  // decode state
  bool active = false, done = false;
  int pos = 0;         // next position to write
  int last = -1;       // token to feed at the next step
  int count = 0, step = 0;
  bool first_hist = true;
  int status = 0;
  uint64_t rng = 0;
  vct3_sampling s{};
  std::vector<int> history, out;
  std::vector<float> sc, tmpv;
  std::vector<int> idx;
  std::vector<uint8_t> seen;
};

// Where row m of a forward pass reads/writes K/V.
struct RowKV {
  Slot* slot;
  int pos;
};

struct vct3 {
  int L, d, H, hd, ff, n_ctx;
  std::vector<Layer> layers;
  std::vector<float> wpe, lnfw, lnfb, semb;
  int n_pos = 0, n_semb = 0, n_vocab = 0;
  Linear head;
  bool int8 = false;  // Q8_0 matrices in the SDOT layout, M == 1 rows via gemv_q8_sdot (vct3_enable_int8)
  Team* team = nullptr;
  float* Kc = nullptr;  // shared prefix cache [L][n_ctx][d]; positions [0, n_prefix)
  float* Vc = nullptr;
  int n_prefix = 0;
  Slot legacy;          // the single-request path (vct3_generate / teacher_force)
  std::vector<Slot> slots;
  int max_rows = 0;
  std::vector<float> h, a, qkvq, att, ffb, logits;
  std::vector<RowKV> rows;
  std::mutex api;
  static constexpr int kChunk = 64;
  int max_chunks = 0;
  std::vector<float> part_m, part_l, part_o;
  std::vector<std::vector<float>> scratch_, tmp_;

  void ensure_rows(int m) {
    if (m <= max_rows) return;
    max_rows = m;
    h.assign(static_cast<size_t>(m) * d, 0.0f);
    a.assign(static_cast<size_t>(m) * d, 0.0f);
    qkvq.assign(static_cast<size_t>(m) * d, 0.0f);
    att.assign(static_cast<size_t>(m) * d, 0.0f);
    ffb.assign(static_cast<size_t>(m) * ff, 0.0f);
  }

  void ensure_logits(int n) {
    const size_t count = static_cast<size_t>(n) * head.np * kNR + kNR;
    if (count > logits.size()) logits.resize(count);
  }

  void ensure_decode_partials(int n) {
    // Only independent decode rows use chunked attention. A long voice prefix
    // uses causal prefill and does not need this storage.
    const size_t count = static_cast<size_t>(n) * H * max_chunks;
    if (count <= part_m.size()) return;
    part_m.resize(count);
    part_l.resize(count);
    part_o.resize(count * hd);
  }

  // K/V row pointer for position j, layer l, as seen from a row of `slot`
  // (shared_n = how many leading positions live in the shared prefix cache).
  inline const float* kptr(const Slot* s, int l, int j, int shared_n) const {
    return j < shared_n ? Kc + (static_cast<size_t>(l) * n_ctx + j) * d
                        : s->K + l * s->lstride + static_cast<size_t>(j - shared_n) * d;
  }
  inline const float* vptr(const Slot* s, int l, int j, int shared_n) const {
    return j < shared_n ? Vc + (static_cast<size_t>(l) * n_ctx + j) * d
                        : s->V + l * s->lstride + static_cast<size_t>(j - shared_n) * d;
  }

  template <class Epi>
  void linear(int tid, const Linear& Lw, const float* X, int M, float* tmp, Epi&& epi) {
    const size_t ps = static_cast<size_t>(Lw.K) * kNR;
#if defined(__aarch64__)
    if (int8 && Lw.Q) {  // approximation: int8 activations (ggml q8_0) x Q8_0 weights, one row at a time
      thread_local std::vector<int8_t> qx;
      thread_local std::vector<float> dx;
      if (qx.size() < static_cast<size_t>(M) * Lw.K) qx.resize(static_cast<size_t>(M) * Lw.K);
      if (dx.size() < static_cast<size_t>(M) * Lw.K / 32) dx.resize(static_cast<size_t>(M) * Lw.K / 32);
      for (int m = 0; m < M; ++m)
        vck::cpu::turbo::quant_row_q8(X + static_cast<size_t>(m) * Lw.K, Lw.K, qx.data() + static_cast<size_t>(m) * Lw.K,
                                      dx.data() + static_cast<size_t>(m) * (Lw.K / 32));
      const size_t ss = static_cast<size_t>(Lw.K / 32) * kNR;
      for (int pb, pe; team->grab(tid, Lw.np, pb, pe, 2);)
        for (int m = 0; m < M; ++m) {
          vck::cpu::turbo::gemv_q8_sdot(Lw.Q + pb * ps, Lw.S + pb * ss, qx.data() + static_cast<size_t>(m) * Lw.K,
                                        dx.data() + static_cast<size_t>(m) * (Lw.K / 32), Lw.K, pe - pb, tmp);
          for (int p = pb; p < pe; ++p) epi(m, p * kNR, tmp + (p - pb) * kNR);
        }
      return;
    }
#endif
    for (int pb, pe; team->grab(tid, Lw.np, pb, pe, 2);) {
    if (Lw.Q) {
      const size_t ss = static_cast<size_t>(Lw.K / 32) * kNR;
      if (M == 1) {
        gemv_q8_panels(Lw.Q + pb * ps, Lw.S + pb * ss, X, Lw.K, pe - pb, tmp);
        for (int p = pb; p < pe; ++p) epi(0, p * kNR, tmp + (p - pb) * kNR);
        continue;
      }
      for (int p = pb; p < pe; ++p)
        for (int m0 = 0; m0 < M; m0 += 6) {
          const int mr = std::min(6, M - m0);
          float out[6 * kNR];
          gemm_q8_tile6(Lw.Q + p * ps, Lw.S + p * ss, X + static_cast<size_t>(m0) * Lw.K, Lw.K, Lw.K, mr, out, kNR);
          for (int r = 0; r < mr; ++r) epi(m0 + r, p * kNR, out + r * kNR);
        }
      continue;
    }
    if (M == 1) {
      gemv_panels(Lw.P + pb * ps, X, Lw.K, pe - pb, tmp);
      for (int p = pb; p < pe; ++p) epi(0, p * kNR, tmp + (p - pb) * kNR);
      continue;
    }
    for (int p = pb; p < pe; ++p) {
      for (int m0 = 0; m0 < M; m0 += 6) {
        const int mr = std::min(6, M - m0);
        float out[6 * kNR];
        gemm_tile6(Lw.P + p * ps, X + static_cast<size_t>(m0) * Lw.K, Lw.K, Lw.K, mr, out, kNR);
        for (int r = 0; r < mr; ++r) epi(m0 + r, p * kNR, out + r * kNR);
      }
    }
    }
  }

  static inline float dot64(const float* q, const float* k) {
    __m256 acc = _mm256_setzero_ps();
    for (int t = 0; t < 64; t += 8) acc = _mm256_fmadd_ps(_mm256_loadu_ps(q + t), _mm256_loadu_ps(k + t), acc);
    __m128 lo = _mm256_castps256_ps128(acc), hi = _mm256_extractf128_ps(acc, 1);
    lo = _mm_add_ps(lo, hi);
    lo = _mm_hadd_ps(lo, lo);
    lo = _mm_hadd_ps(lo, lo);
    return _mm_cvtss_f32(lo);
  }

  // Decode attention for M independent rows, split over (row, head, chunk of
  // kChunk positions). Chunk boundaries are absolute positions (multiples of
  // 64) and the merge runs in chunk order, so a row's result depends only on
  // its own position and K/V: identical bits at batch 1 and batch 64, and for
  // any thread count.
  void attend_decode(int tid, int l, int M, int shared_n) {
    int maxp = 0;
    for (int m = 0; m < M; ++m) maxp = std::max(maxp, rows[m].pos);
    // flattened work list: for row m, chunks 0..nch(m)-1 per head
    int total = 0;
    int offs[1024];
    for (int m = 0; m < M; ++m) {
      offs[m] = total;
      total += H * ((rows[m].pos + 1 + kChunk - 1) / kChunk);
    }
    offs[M] = total;
    std::vector<float>& sc = scratch_[tid];
    for (int wb, we; team->grab(tid, total, wb, we);)
    for (int w = wb, m = 0; w < we; ++w) {
      while (w >= offs[m + 1]) ++m;
      const int p = rows[m].pos;
      const int nch = (p + 1 + kChunk - 1) / kChunk;
      const int r = w - offs[m];
      const int hh = r / nch, c = r % nch;
      const int j0 = c * kChunk, j1 = std::min(p + 1, j0 + kChunk);
      const Slot* s = rows[m].slot;
      const float* q = &qkvq[static_cast<size_t>(m) * d + hh * hd];
      float mx = -std::numeric_limits<float>::infinity();
      for (int j = j0; j < j1; ++j) {
        const float v = dot64(q, kptr(s, l, j, shared_n) + hh * hd) * 0.125f;
        sc[j - j0] = v;
        mx = std::max(mx, v);
      }
      float lsum = 0.0f;
      __m256 o[8];
      for (int t = 0; t < 8; ++t) o[t] = _mm256_setzero_ps();
      for (int j = j0; j < j1; ++j) {
        const float e = std::exp(sc[j - j0] - mx);
        lsum += e;
        const __m256 pj = _mm256_set1_ps(e);
        const float* v = vptr(s, l, j, shared_n) + hh * hd;
        for (int t = 0; t < 8; ++t) o[t] = _mm256_fmadd_ps(pj, _mm256_loadu_ps(v + 8 * t), o[t]);
      }
      const size_t pi = (static_cast<size_t>(m) * H + hh) * max_chunks + c;
      part_m[pi] = mx;
      part_l[pi] = lsum;
      for (int t = 0; t < 8; ++t) _mm256_storeu_ps(&part_o[pi * hd + 8 * t], o[t]);
    }
    team->barrier(tid);
    for (int hb, he; team->grab(tid, M * H, hb, he);)
    for (int x = hb; x < he; ++x) {
      const int mm = x / H, hh = x % H;
      const int nch = (rows[mm].pos + 1 + kChunk - 1) / kChunk;
      const size_t base = (static_cast<size_t>(mm) * H + hh) * max_chunks;
      float Mx = -std::numeric_limits<float>::infinity();
      for (int c = 0; c < nch; ++c) Mx = std::max(Mx, part_m[base + c]);
      float Ls = 0.0f;
      float acc[64];
      for (int t = 0; t < hd; ++t) acc[t] = 0.0f;
      for (int c = 0; c < nch; ++c) {
        const float sc2 = std::exp(part_m[base + c] - Mx);
        Ls += sc2 * part_l[base + c];
        const float* oc = &part_o[(base + c) * hd];
        for (int t = 0; t < hd; ++t) acc[t] += sc2 * oc[t];
      }
      const float inv = 1.0f / Ls;
      float* out = &att[static_cast<size_t>(mm) * d + hh * hd];
      for (int t = 0; t < hd; ++t) out[t] = acc[t] * inv;
    }
  }

  // Prefill attention: rows are consecutive positions of ONE slot; one pass
  // per (row, head) with causal limit.
  void attend_prefill(int tid, int l, int M, int shared_n) {
    std::vector<float>& sc = scratch_[tid];
    for (int wb, we; team->grab(tid, M * H, wb, we);)
    for (int w = wb; w < we; ++w) {
      const int m = w / H, hh = w % H;
      const int p = rows[m].pos;
      const Slot* s = rows[m].slot;
      const float* q = &qkvq[static_cast<size_t>(m) * d + hh * hd];
      float mx = -std::numeric_limits<float>::infinity();
      for (int j = 0; j <= p; ++j) {
        const float v = dot64(q, kptr(s, l, j, shared_n) + hh * hd) * 0.125f;
        sc[j] = v;
        mx = std::max(mx, v);
      }
      double sum = 0.0;
      for (int j = 0; j <= p; ++j) {
        sc[j] = std::exp(sc[j] - mx);
        sum += sc[j];
      }
      const float inv = static_cast<float>(1.0 / sum);
      __m256 o[8];
      for (int t = 0; t < 8; ++t) o[t] = _mm256_setzero_ps();
      for (int j = 0; j <= p; ++j) {
        const __m256 pj = _mm256_set1_ps(sc[j] * inv);
        const float* v = vptr(s, l, j, shared_n) + hh * hd;
        for (int t = 0; t < 8; ++t) o[t] = _mm256_fmadd_ps(pj, _mm256_loadu_ps(v + 8 * t), o[t]);
      }
      float* out = &att[static_cast<size_t>(m) * d + hh * hd];
      for (int t = 0; t < 8; ++t) _mm256_storeu_ps(out + 8 * t, o[t]);
    }
  }

  // Forward over M rows already embedded in h; rows[m] says where each row's
  // K/V goes. decode=true: independent rows (chunked attention); false: the
  // rows are one slot's consecutive prefill positions.
  void forward(int tid, int M, bool decode, int shared_n) {
    const int T = team->size();
    std::vector<float>& tmp = tmp_[tid];
    for (int l = 0; l < L; ++l) {
      Layer& Ly = layers[l];
      int rb, re;
      split(M, T, tid, rb, re);
      for (int m = rb; m < re; ++m)
        layer_norm(&h[static_cast<size_t>(m) * d], Ly.ln1w.data(), Ly.ln1b.data(), d, &a[static_cast<size_t>(m) * d]);
      team->barrier(tid);
      linear(tid, Ly.qkv, a.data(), M, tmp.data(), [&](int m, int c0, const float* y) {
        const float* bb = &Ly.qkv.b[c0];
        float* dst;
        const int c = c0;
        if (c < d) {
          dst = &qkvq[static_cast<size_t>(m) * d + c];
        } else {
          Slot* s = rows[m].slot;
          const int j = rows[m].pos;
          float* base = (c < 2 * d) ? (j < shared_n ? Kc + (static_cast<size_t>(l) * n_ctx + j) * d
                                                    : s->K + l * s->lstride + static_cast<size_t>(j - shared_n) * d)
                                    : (j < shared_n ? Vc + (static_cast<size_t>(l) * n_ctx + j) * d
                                                    : s->V + l * s->lstride + static_cast<size_t>(j - shared_n) * d);
          dst = base + (c < 2 * d ? c - d : c - 2 * d);
        }
        for (int jj = 0; jj < kNR; ++jj) dst[jj] = y[jj] + bb[jj];
      });
      team->barrier(tid);
      if (decode) attend_decode(tid, l, M, shared_n);
      else attend_prefill(tid, l, M, shared_n);
      team->barrier(tid);
      linear(tid, Ly.aproj, att.data(), M, tmp.data(), [&](int m, int c0, const float* y) {
        float* hp = &h[static_cast<size_t>(m) * d + c0];
        const float* bb = &Ly.aproj.b[c0];
        for (int j = 0; j < kNR; ++j) hp[j] = (y[j] + bb[j]) + hp[j];
      });
      team->barrier(tid);
      for (int m = rb; m < re; ++m)
        layer_norm(&h[static_cast<size_t>(m) * d], Ly.ln2w.data(), Ly.ln2b.data(), d, &a[static_cast<size_t>(m) * d]);
      team->barrier(tid);
      linear(tid, Ly.fc, a.data(), M, tmp.data(), [&](int m, int c0, const float* y) {
        float* f = &ffb[static_cast<size_t>(m) * ff + c0];
        const float* bb = &Ly.fc.b[c0];
        for (int j = 0; j < kNR; ++j) f[j] = gelu_new(y[j] + bb[j]);
      });
      team->barrier(tid);
      linear(tid, Ly.mproj, ffb.data(), M, tmp.data(), [&](int m, int c0, const float* y) {
        float* hp = &h[static_cast<size_t>(m) * d + c0];
        const float* bb = &Ly.mproj.b[c0];
        for (int j = 0; j < kNR; ++j) hp[j] = (y[j] + bb[j]) + hp[j];
      });
      team->barrier(tid);
    }
  }

  // ln_f + head for rows `sel` (indices into h) -> logits[i][V] for i < n_sel.
  void heads(int tid, const int* sel, int n_sel) {
    const int T = team->size();
    int rb, re;
    split(n_sel, T, tid, rb, re);
    for (int i = rb; i < re; ++i)
      layer_norm(&h[static_cast<size_t>(sel[i]) * d], lnfw.data(), lnfb.data(), d, &a[static_cast<size_t>(i) * d]);
    team->barrier(tid);
    const size_t ldl = static_cast<size_t>(head.np) * kNR;
    linear(tid, head, a.data(), n_sel, tmp_[tid].data(), [&](int m, int c0, const float* y) {
      float* lg = &logits[m * ldl + c0];
      for (int j = 0; j < kNR; ++j) lg[j] = y[j] + head.b[c0 + j];
    });
    team->barrier(tid);
  }

  void embed_rows(const float* emb, int M, int pos0) {
    for (int m = 0; m < M; ++m)
      for (int i = 0; i < d; ++i)
        h[static_cast<size_t>(m) * d + i] = emb[static_cast<size_t>(m) * d + i] + wpe[static_cast<size_t>(pos0 + m) * d + i];
  }
  void embed_token(int row, int tok, int pos) {
    const float* e = &semb[static_cast<size_t>(tok) * d];
    const float* pe = &wpe[static_cast<size_t>(pos) * d];
    float* hr = &h[static_cast<size_t>(row) * d];
    for (int i = 0; i < d; ++i) hr[i] = e[i] + pe[i];
  }

  // Sample the next token for slot s from logits row `lg`; update its state.
  void sample_slot(Slot& s, const float* lg) {
    bool all_inf = false;
    const int tok = sample_hf(lg, n_vocab, s.s, s.history, s.rng, s.sc, s.idx, s.tmpv, s.seen, all_inf);
    if (all_inf) { s.status = 1; s.done = true; return; }
    s.out.push_back(tok);
    ++s.count;
    if (s.first_hist) { s.history.clear(); s.first_hist = false; }
    s.history.push_back(tok);
    // s.pos is the next position this slot would write.
    const bool stop = (s.step >= 1 && tok == s.s.stop_token) || s.step >= s.s.max_new_tokens || tok >= n_semb ||
                      s.pos - n_prefix >= s.cap;
    ++s.step;
    if (stop) { s.done = true; return; }
    s.last = tok;
  }

  void reset_slot(Slot& s, const vct3_sampling* sp) {
    s.s = *sp;
    s.active = true;
    s.done = false;
    s.count = 0;
    s.step = 0;
    s.status = 0;
    s.first_hist = true;
    s.history.clear();
    s.history.push_back(sp->start_token);
    s.out.clear();
    s.rng = sp->seed * 0x9E3779B97F4A7C15ull + 0x632BE59BD9B4E019ull;
  }

  // Prefill `n` rows for slot s (positions n_prefix..), sample its first token.
  void prefill_slot(Slot& s, const float* embeds, int n) {
    ensure_rows(n);
    ensure_logits(1);
    rows.assign(n, RowKV{&s, 0});
    for (int m = 0; m < n; ++m) rows[m].pos = n_prefix + m;
    embed_rows(embeds, n, n_prefix);
    const int last = n - 1;
    team->run([&](int tid) {
      forward(tid, n, false, n_prefix);
      heads(tid, &last, 1);
    });
    s.pos = n_prefix + n;
    sample_slot(s, logits.data());
  }

  // One decode step for the given slots (all active, not done).
  void step_slots(Slot** ss, int M) {
    ensure_rows(M);
    ensure_logits(M);
    ensure_decode_partials(M);
    rows.resize(M);
    std::vector<int> sel(M);
    for (int m = 0; m < M; ++m) {
      rows[m] = RowKV{ss[m], ss[m]->pos};
      embed_token(m, ss[m]->last, ss[m]->pos);
      sel[m] = m;
    }
    const size_t ldl = static_cast<size_t>(head.np) * kNR;
    for (int m = 0; m < M; ++m) ++ss[m]->pos;  // rows[] keeps the write position; pos = next write
    team->run([&](int tid) {
      forward(tid, M, true, n_prefix);
      heads(tid, sel.data(), M);
      for (int m = tid; m < M; m += team->size()) sample_slot(*ss[m], &logits[m * ldl]);
    });
  }
};

namespace {

bool alloc_slot(vct3* m, Slot& s, int cap) {
  s.cap = cap;
  s.lstride = static_cast<size_t>(cap) * m->d;
  const size_t n = s.lstride * m->L;
  s.K = alloc_floats(n, false);
  s.V = alloc_floats(n, false);
  s.own = true;
  return s.K && s.V;
}

}  // namespace

extern "C" {

vct3* vct3_create(int n_layer, int d_model, int n_head, int d_ff, int n_ctx, int n_threads, const int* cpus) {
  if (n_layer <= 0 || d_model % kNR || d_model % n_head || d_ff % kNR || n_threads <= 0) return nullptr;
  auto* m = new vct3();
  m->L = n_layer; m->d = d_model; m->H = n_head; m->hd = d_model / n_head; m->ff = d_ff; m->n_ctx = n_ctx;
  if (m->hd != 64) { delete m; return nullptr; }
  m->layers.resize(n_layer);
  m->team = new Team(n_threads, cpus);
  const size_t kv = static_cast<size_t>(n_layer) * n_ctx * d_model;
  m->Kc = alloc_floats(kv, false);
  m->Vc = alloc_floats(kv, false);
  m->scratch_.assign(n_threads, std::vector<float>(n_ctx + 16));
  m->tmp_.assign(n_threads, std::vector<float>(std::max(d_ff, 3 * d_model) + 64 * kNR));
  m->max_chunks = (n_ctx + vct3::kChunk - 1) / vct3::kChunk;
  return m;
}

void vct3_destroy(vct3* m) {
  if (!m) return;
  delete m->team;
  for (auto& Ly : m->layers) { free_lin(Ly.qkv); free_lin(Ly.aproj); free_lin(Ly.fc); free_lin(Ly.mproj); }
  free_lin(m->head);
  free(m->Kc);
  free(m->Vc);
  for (auto& s : m->slots) if (s.own) { free(s.K); free(s.V); }
  delete m;
}

int vct3_set_layer(vct3* m, int l, const float* ln1_w, const float* ln1_b, const float* attn_w,
                   const float* attn_b, const float* aproj_w, const float* aproj_b, const float* ln2_w,
                   const float* ln2_b, const float* fc_w, const float* fc_b, const float* mproj_w,
                   const float* mproj_b) {
  if (!m || l < 0 || l >= m->L) return -1;
  Layer& Ly = m->layers[l];
  const int d = m->d, ff = m->ff;
  Ly.ln1w.assign(ln1_w, ln1_w + d); Ly.ln1b.assign(ln1_b, ln1_b + d);
  Ly.ln2w.assign(ln2_w, ln2_w + d); Ly.ln2b.assign(ln2_b, ln2_b + d);
  make_kn(Ly.qkv, attn_w, attn_b, d, 3 * d);
  make_kn(Ly.aproj, aproj_w, aproj_b, d, d);
  make_kn(Ly.fc, fc_w, fc_b, d, ff);
  make_kn(Ly.mproj, mproj_w, mproj_b, ff, d);
  return 0;
}

int vct3_set_layer_q8(vct3* m, int l, const float* ln1_w, const float* ln1_b, const uint8_t* attn_q8,
                      const float* attn_b, const uint8_t* aproj_q8, const float* aproj_b, const float* ln2_w,
                      const float* ln2_b, const uint8_t* fc_q8, const float* fc_b, const uint8_t* mproj_q8,
                      const float* mproj_b) {
  if (!m || l < 0 || l >= m->L || m->d % 32 || m->ff % 32) return -1;
  Layer& Ly = m->layers[l];
  const int d = m->d, ff = m->ff;
  Ly.ln1w.assign(ln1_w, ln1_w + d); Ly.ln1b.assign(ln1_b, ln1_b + d);
  Ly.ln2w.assign(ln2_w, ln2_w + d); Ly.ln2b.assign(ln2_b, ln2_b + d);
  free_lin(Ly.qkv); free_lin(Ly.aproj); free_lin(Ly.fc); free_lin(Ly.mproj);
  make_q8(Ly.qkv, attn_q8, attn_b, 3 * d, d);
  make_q8(Ly.aproj, aproj_q8, aproj_b, d, d);
  make_q8(Ly.fc, fc_q8, fc_b, ff, d);
  make_q8(Ly.mproj, mproj_q8, mproj_b, d, ff);
  return 0;
}

int vct3_set_head_q8(vct3* m, const uint8_t* head_q8, const float* head_b, int n_vocab) {
  if (!m || m->d % 32 || n_vocab != m->n_vocab) return -1;
  free_lin(m->head);
  make_q8(m->head, head_q8, head_b, n_vocab, m->d);
  return 0;
}

int vct3_set_globals(vct3* m, const float* wpe, int n_pos, const float* lnf_w, const float* lnf_b,
                     const float* speech_emb, int n_semb, const float* head_w, const float* head_b, int n_vocab) {
  if (!m) return -1;
  const int d = m->d;
  m->n_pos = n_pos;
  m->wpe.assign(wpe, wpe + static_cast<size_t>(n_pos) * d);
  m->lnfw.assign(lnf_w, lnf_w + d);
  m->lnfb.assign(lnf_b, lnf_b + d);
  m->n_semb = n_semb;
  m->semb.assign(speech_emb, speech_emb + static_cast<size_t>(n_semb) * d);
  m->n_vocab = n_vocab;
  if (head_w) {
    make_nk(m->head, head_w, head_b, n_vocab, d);
  } else {  // head set later by vct3_set_head_q8
    m->head.K = d; m->head.N = n_vocab; m->head.np = (n_vocab + kNR - 1) / kNR;
  }
  for (auto& t : m->tmp_)
    if (t.size() < static_cast<size_t>(m->head.np) * kNR + 64 * kNR) t.resize(static_cast<size_t>(m->head.np) * kNR + 64 * kNR);
  m->max_rows = 0;
  m->ensure_rows(8);
  return 0;
}

int vct3_enable_int8(vct3* m) {
#if defined(__aarch64__) && (defined(__linux__) || defined(__APPLE__))
#if defined(__linux__)
  if (!m || !(getauxval(AT_HWCAP) & HWCAP_ASIMDDP)) return -1;
#else
  int dp = 0;
  size_t sz = sizeof(dp);
  if (!m || sysctlbyname("hw.optional.arm.FEAT_DotProd", &dp, &sz, nullptr, 0) != 0 || !dp) return -1;
#endif
  std::vector<int8_t> tmp;
  auto conv = [&](Linear& L) {
    if (!L.Q) return;
    tmp.resize(static_cast<size_t>(L.K) * kNR);
    for (int p = 0; p < L.np; ++p) vck::cpu::turbo::q8_panel_to_sdot(L.Q + static_cast<size_t>(p) * L.K * kNR, L.K, tmp.data());
  };
  for (auto& Ly : m->layers) { conv(Ly.qkv); conv(Ly.aproj); conv(Ly.fc); conv(Ly.mproj); }
  conv(m->head);
  m->int8 = true;
  return 0;
#else
  (void)m;
  return -1;
#endif
}

int vct3_set_prefix(vct3* m, const float* embeds, int n) {
  if (!m || n <= 0 || n >= m->n_ctx || n > m->n_pos) return -1;
  std::lock_guard<std::mutex> g(m->api);
  m->ensure_rows(n);
  // The prefix writes straight into the shared cache: a pseudo-slot whose K/V
  // base is the shared cache itself, with shared_n = 0.
  Slot pre;
  pre.K = m->Kc; pre.V = m->Vc; pre.lstride = static_cast<size_t>(m->n_ctx) * m->d;
  m->rows.assign(n, RowKV{&pre, 0});
  for (int i = 0; i < n; ++i) m->rows[i].pos = i;
  m->embed_rows(embeds, n, 0);
  m->team->run([&](int tid) { m->forward(tid, n, false, 0); });
  m->n_prefix = n;
  // legacy single-request slot = the shared cache positions after the prefix
  m->legacy.K = m->Kc + static_cast<size_t>(n) * m->d;
  m->legacy.V = m->Vc + static_cast<size_t>(n) * m->d;
  m->legacy.lstride = static_cast<size_t>(m->n_ctx) * m->d;
  m->legacy.cap = m->n_ctx - n;
  m->legacy.own = false;
  return 0;
}

int vct3_prefill_logits(vct3* m, const float* embeds, int n, float* logits) {
  if (!m || n <= 0 || m->n_prefix + n > m->n_ctx) return -1;
  std::lock_guard<std::mutex> g(m->api);
  m->ensure_rows(n);
  m->ensure_logits(n);
  Slot& s = m->legacy;
  m->rows.assign(n, RowKV{&s, 0});
  for (int i = 0; i < n; ++i) m->rows[i].pos = m->n_prefix + i;
  m->embed_rows(embeds, n, m->n_prefix);
  std::vector<int> sel(n);
  for (int i = 0; i < n; ++i) sel[i] = i;
  const size_t ldl = static_cast<size_t>(m->head.np) * kNR;
  m->team->run([&](int tid) {
    m->forward(tid, n, false, m->n_prefix);
    m->heads(tid, sel.data(), n);
  });
  for (int i = 0; i < n; ++i) std::copy(&m->logits[i * ldl], &m->logits[i * ldl] + m->n_vocab, logits + static_cast<size_t>(i) * m->n_vocab);
  return 0;
}

int vct3_teacher_force(vct3* m, const float* embeds, int n, const int* tokens, int n_tok, float* logits) {
  if (!m || n <= 0 || m->n_prefix + n + n_tok > m->n_ctx) return -1;
  std::lock_guard<std::mutex> g(m->api);
  m->ensure_rows(n);
  m->ensure_logits(1);
  if (n_tok > 0) m->ensure_decode_partials(1);
  Slot& s = m->legacy;
  m->rows.assign(n, RowKV{&s, 0});
  for (int i = 0; i < n; ++i) m->rows[i].pos = m->n_prefix + i;
  m->embed_rows(embeds, n, m->n_prefix);
  const int V = m->n_vocab;
  const int last = n - 1;
  m->team->run([&](int tid) {
    m->forward(tid, n, false, m->n_prefix);
    m->heads(tid, &last, 1);
  });
  std::copy(m->logits.begin(), m->logits.begin() + V, logits);
  int pos = m->n_prefix + n;
  Slot* ss = &s;
  for (int i = 0; i < n_tok; ++i, ++pos) {
    m->rows.assign(1, RowKV{ss, pos});
    m->embed_token(0, tokens[i], pos);
    const int zero = 0;
    m->team->run([&](int tid) {
      m->forward(tid, 1, true, m->n_prefix);
      m->heads(tid, &zero, 1);
    });
    std::copy(m->logits.begin(), m->logits.begin() + V, logits + static_cast<size_t>(i + 1) * V);
  }
  return 0;
}

int vct3_generate(vct3* m, const float* embeds, int n, const vct3_sampling* s, int* out, int out_cap,
                  double* timings_ms) {
  if (!m || !s || n <= 0) return -1;
  const int max_total = 1 + s->max_new_tokens;
  if (m->n_prefix + n + max_total > m->n_ctx || m->n_prefix + n + max_total > m->n_pos) return -2;
  std::lock_guard<std::mutex> g(m->api);
  Slot& sl = m->legacy;
  m->reset_slot(sl, s);
  const double t0 = now_ms();
  m->prefill_slot(sl, embeds, n);
  const double t1 = now_ms();
  Slot* one = &sl;
  while (!sl.done) m->step_slots(&one, 1);
  const double t2 = now_ms();
  sl.active = false;
  if (static_cast<int>(sl.out.size()) > out_cap) return -3;
  std::copy(sl.out.begin(), sl.out.end(), out);
  if (timings_ms) { timings_ms[0] = t1 - t0; timings_ms[1] = t2 - t1; timings_ms[2] = sl.count; }
  return sl.count;
}

// ---- batched (continuous-batching) API: the caller's scheduler owns slot ids ----
int vct3_slots_init(vct3* m, int n_slots, int cap) {
  if (!m || n_slots <= 0 || cap <= 0 || m->n_prefix + cap > m->n_pos) return -1;
  std::lock_guard<std::mutex> g(m->api);
  m->slots.resize(n_slots);
  for (auto& s : m->slots)
    if (!s.own && !alloc_slot(m, s, cap)) return -2;
  return 0;
}

int vct3_slot_admit(vct3* m, int slot, const float* embeds, int n, const vct3_sampling* s) {
  if (!m || slot < 0 || slot >= static_cast<int>(m->slots.size()) || n <= 0) return -1;
  Slot& sl = m->slots[slot];
  if (n + 1 + s->max_new_tokens > sl.cap) return -2;
  std::lock_guard<std::mutex> g(m->api);
  m->reset_slot(sl, s);
  m->prefill_slot(sl, embeds, n);
  return sl.done ? 1 : 0;
}

// One decode step for the listed slots. done_out[i] = 1 when that slot finished.
int vct3_slots_step(vct3* m, const int* slot_ids, int n, int* done_out) {
  if (!m || n <= 0 || n > 1000) return -1;
  std::lock_guard<std::mutex> g(m->api);
  std::vector<Slot*> ss(n);
  for (int i = 0; i < n; ++i) {
    if (slot_ids[i] < 0 || slot_ids[i] >= static_cast<int>(m->slots.size())) return -1;
    ss[i] = &m->slots[slot_ids[i]];
    if (!ss[i]->active || ss[i]->done) return -2;
  }
  m->step_slots(ss.data(), n);
  for (int i = 0; i < n; ++i) done_out[i] = ss[i]->done ? 1 : 0;
  return 0;
}

int vct3_slot_tokens(vct3* m, int slot, int* out, int cap) {
  if (!m || slot < 0 || slot >= static_cast<int>(m->slots.size())) return -1;
  Slot& sl = m->slots[slot];
  const int n = static_cast<int>(sl.out.size());
  if (n > cap) return -3;
  std::copy(sl.out.begin(), sl.out.end(), out);
  sl.active = false;
  return n;
}

// Release a slot without reading its tokens (cancellation).
int vct3_slot_free(vct3* m, int slot) {
  if (!m || slot < 0 || slot >= static_cast<int>(m->slots.size())) return -1;
  std::lock_guard<std::mutex> g(m->api);
  m->slots[slot].active = false;
  return 0;
}

}  // extern "C"

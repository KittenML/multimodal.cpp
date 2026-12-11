// Multimodal.cpp Kyutai TTS 1.6B CPU engine core.
//
// Runs the two heavy parts of one decode step in C++ with fp32 arithmetic on the checkpoint's
// exact bf16 weights (X tier = the reference's fp32 precision class):
//   * backbone_step:     16-layer 2048-wide transformer (RMSNorm, RoPE self-attention with a
//                        500-step context, cross-attention to the voice, SiLU-gated FFN),
//                        out_norm and the 8001-way text head.
//   * depformer_substep: one of the 32 dependent depth-transformer sub-steps (4 layers,
//                        1024 wide, per-codebook weight schedule) and its 2048-way head.
// Everything else (text front end, state machine, sampling with torch's RNG, embeddings,
// Mimi decoder) stays in the vendor's Python so the random stream and control flow match.
//
// Threads: a private pinned spin pool (MM_LM_THREADS / MM_LM_CPUS).  torch's OpenMP pool is left
// to the Python-side ops (sampling, embeddings, Mimi), which can then run on other cores.
#include <torch/extension.h>
#include <ATen/Parallel.h>
#include <pthread.h>
#include <sched.h>

#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <string>
#include <thread>
#include <vector>

#include "../../../kernels/cpu/kyutai/gemv_bf16_avx2.h"

namespace vk = mm_kyutai_cpu;

namespace {

// ---------------------------------------------------------------------------------------------
// Pinned spin pool.  run(f) calls f(tid, nthreads) on every thread (caller is tid 0) and returns
// when all are done.  Workers spin on a generation counter for ~2 ms, then poll with short sleeps,
// so a burst of back-to-back GEMVs (one decode step) never pays an OS wake-up.
class Pool {
 public:
  Pool() {
    const char* t = std::getenv("MM_LM_THREADS");
    n_ = t ? std::max(1, std::atoi(t)) : 4;
    const char* c = std::getenv("MM_LM_CPUS");  // e.g. "1,2,3,4"; empty = unpinned
    if (c) {
      std::string str(c);
      size_t pos = 0;
      while (pos < str.size()) {
        size_t e = str.find(',', pos);
        if (e == std::string::npos) e = str.size();
        if (e > pos) cpus_.push_back(std::atoi(str.substr(pos, e - pos).c_str()));
        pos = e + 1;
      }
    }
    for (int i = 1; i < n_; ++i) th_.emplace_back([this, i] { loop(i); });
  }
  ~Pool() {
    stop_.store(true);
    gen_.fetch_add(1);
    for (auto& t : th_) t.join();
  }
  int size() const { return n_; }
  void run(const std::function<void(int, int)>& f) {
    if (!caller_pinned_ && !cpus_.empty()) { pin(0); caller_pinned_ = true; }
    job_ = &f;
    pending_.store(n_ - 1, std::memory_order_relaxed);
    gen_.fetch_add(1, std::memory_order_release);
    f(0, n_);
    while (pending_.load(std::memory_order_acquire) != 0) _mm_pause();
    job_ = nullptr;
  }

 private:
  void pin(int i) {
    if (cpus_.empty()) return;
    cpu_set_t set;
    CPU_ZERO(&set);
    CPU_SET(cpus_[i % cpus_.size()], &set);
    pthread_setaffinity_np(pthread_self(), sizeof(set), &set);
  }
  void loop(int i) {
    pin(i);
    uint64_t seen = 0;  // generation at construction; a job posted before this thread started is still seen
    while (true) {
      auto spin_start = std::chrono::steady_clock::now();
      uint64_t g;
      int it = 0;
      while ((g = gen_.load(std::memory_order_acquire)) == seen) {
        _mm_pause();
        if (++it == 4096) {
          it = 0;
          if (std::chrono::steady_clock::now() - spin_start > std::chrono::milliseconds(2))
            std::this_thread::sleep_for(std::chrono::microseconds(30));
        }
      }
      seen = g;
      if (stop_.load()) return;
      (*job_)(i, n_);
      pending_.fetch_sub(1, std::memory_order_release);
    }
  }
  int n_;
  std::vector<int> cpus_;
  std::vector<std::thread> th_;
  std::atomic<uint64_t> gen_{0};
  std::atomic<int> pending_{0};
  std::atomic<bool> stop_{false};
  const std::function<void(int, int)>* job_ = nullptr;
  bool caller_pinned_ = false;
};

Pool& pool() {
  static Pool p;
  return p;
}

// Static contiguous split of [0, n) into nthreads parts (aligned to `align`).
inline void split(int64_t n, int tid, int nt, int64_t align, int64_t& b, int64_t& e) {
  int64_t chunk = (n + nt - 1) / nt;
  chunk = (chunk + align - 1) / align * align;
  b = std::min<int64_t>(n, tid * chunk);
  e = std::min<int64_t>(n, b + chunk);
}

template <class F>
void par_for_blocks(int64_t n, F&& f) {
  pool().run([&](int tid, int nt) {
    int64_t b, e;
    split(n, tid, nt, 1, b, e);
    if (b < e) f(b, e);
  });
}

template <class F>
void par_for(int64_t n, F&& f) {
  pool().run([&](int tid, int nt) {
    int64_t b, e;
    split(n, tid, nt, 1, b, e);
    for (int64_t i = b; i < e; ++i) f(i);
  });
}

struct Lin {
  torch::Tensor w;  // bf16 [N][K], contiguous
  int64_t n = 0, k = 0;
  const uint16_t* ptr() const { return reinterpret_cast<const uint16_t*>(w.data_ptr<at::BFloat16>()); }
};

Lin make_lin(const torch::Tensor& w) {
  TORCH_CHECK(w.dim() == 2, "weight must be 2-D");
  Lin l;
  l.w = w.to(torch::kBFloat16).contiguous();
  l.n = l.w.size(0);
  l.k = l.w.size(1);
  TORCH_CHECK(l.k % 16 == 0, "K must be a multiple of 16");
  return l;
}

std::vector<float> to_f32_vec(const torch::Tensor& t) {
  auto c = t.to(torch::kFloat32).contiguous().view(-1);
  return std::vector<float>(c.data_ptr<float>(), c.data_ptr<float>() + c.numel());
}

// Y[M][N] = X[M][K] * W^T, parallel over output rows.
void gemv(const Lin& l, const float* X, int64_t M, float* Y) {
  const int64_t N = l.n, K = l.k;
  const uint16_t* W = l.ptr();
  pool().run([&](int tid, int nt) {
    int64_t n0, n1;
    split(N, tid, nt, 4, n0, n1);
    if (n0 < n1) vk::gemv_bf16_range(W, K, X, K, M, Y, N, n0, n1);
  });
}

void rms_norm(const float* x, const std::vector<float>& alpha, float eps, int64_t D, float* y) {
  // moshi _rms_norm: var = eps + mean(x^2); y = x * (alpha * rsqrt(var))
  double acc = 0.0;  // summation order differs from torch anyway; use a stable accumulator
  for (int64_t i = 0; i < D; ++i) acc += static_cast<double>(x[i]) * x[i];
  const float var = eps + static_cast<float>(acc / D);
  const float r = 1.0f / std::sqrt(var);
  for (int64_t i = 0; i < D; ++i) y[i] = x[i] * (alpha[i] * r);
}

void layer_norm(const float* x, const std::vector<float>& w, const std::vector<float>& b, float eps, int64_t D,
                float* y) {
  double s = 0.0;
  for (int64_t i = 0; i < D; ++i) s += x[i];
  const double mean = s / D;
  double v = 0.0;
  for (int64_t i = 0; i < D; ++i) { const double d = x[i] - mean; v += d * d; }
  const float rstd = 1.0f / std::sqrt(static_cast<float>(v / D) + eps);
  const float meanf = static_cast<float>(mean);
  for (int64_t i = 0; i < D; ++i) y[i] = (x[i] - meanf) * rstd * w[i] + b[i];
}

inline float dot(const float* a, const float* b, int64_t n) {
  __m256 s0 = _mm256_setzero_ps(), s1 = _mm256_setzero_ps();
  int64_t i = 0;
  for (; i + 16 <= n; i += 16) {
    s0 = _mm256_fmadd_ps(_mm256_loadu_ps(a + i), _mm256_loadu_ps(b + i), s0);
    s1 = _mm256_fmadd_ps(_mm256_loadu_ps(a + i + 8), _mm256_loadu_ps(b + i + 8), s1);
  }
  float r = vk::hsum8(_mm256_add_ps(s0, s1));
  for (; i < n; ++i) r += a[i] * b[i];
  return r;
}

// Single-query attention for one head: out[d] = sum_j softmax(scale * q.k_j) v_j over the given rows.
// keys/vals rows are at base + idx[j]*stride.
void attend(const float* q, const float* kbase, const float* vbase, int64_t stride, const int32_t* idx, int64_t T,
            int64_t hd, float scale, float* out, std::vector<float>& s) {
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
    for (; d + 8 <= hd; d += 8) _mm256_storeu_ps(out + d, _mm256_fmadd_ps(pv, _mm256_loadu_ps(v + d), _mm256_loadu_ps(out + d)));
    for (; d < hd; ++d) out[d] += p * v[d];
  }
}

inline float silu(float x) { return x / (1.0f + std::exp(-x)); }

struct BackboneLayer {
  std::vector<float> norm1, norm2, normc_w, normc_b;
  Lin in_proj, out_proj, cq, co, lin_in, lin_out;
};

struct DepLayer {
  std::vector<float> norm1, norm2;
  std::vector<Lin> in_proj, out_proj, lin_in, lin_out;  // per schedule index
};

}  // namespace

class KyutaiCpu {
 public:
  // Backbone geometry
  int64_t D = 2048, H = 16, HD = 128, CTX = 500, FF = 5632, NTEXT = 8001;
  // Depformer geometry
  int64_t DD = 1024, DH = 16, DHD = 64, DFF = 2048, NQ = 32, CARD = 2048;
  float eps_rms = 1e-8f, eps_ln = 1e-5f;

  std::vector<BackboneLayer> L;
  std::vector<float> out_norm;
  Lin text_linear;
  std::vector<DepLayer> DL;
  std::vector<Lin> dep_in;      // per schedule index (11)
  std::vector<Lin> heads;       // per codebook (32)
  std::vector<int64_t> sched;   // codebook -> weight-set index

  // Cross-attention K/V for the active voice: [layer][Tc][D] each.
  std::vector<std::vector<float>> ck, cv;
  int64_t Tc = 0;

  // Per-row backbone state
  int64_t B = 0;
  std::vector<int64_t> pos;                 // [B] next position (RoPE offset)
  std::vector<std::vector<float>> kcache;   // [layer] -> [B][CTX][D]
  std::vector<std::vector<float>> vcache;
  std::vector<float> rope_freq;             // [HD/2]

  // Per-frame depformer state
  std::vector<float> dk, dv;                // [layer][B][NQ][DD]
  std::vector<std::vector<float>> depin;    // [sched idx] -> [B][DD]
  std::vector<char> depin_valid;

  void add_backbone_layer(torch::Tensor norm1, torch::Tensor in_proj, torch::Tensor out_proj, torch::Tensor normc_w,
                          torch::Tensor normc_b, torch::Tensor cross_in_proj, torch::Tensor cross_out,
                          torch::Tensor norm2, torch::Tensor lin_in, torch::Tensor lin_out) {
    BackboneLayer l;
    l.norm1 = to_f32_vec(norm1);
    l.norm2 = to_f32_vec(norm2);
    l.normc_w = to_f32_vec(normc_w);
    l.normc_b = to_f32_vec(normc_b);
    l.in_proj = make_lin(in_proj);
    l.out_proj = make_lin(out_proj);
    l.cq = make_lin(cross_in_proj.narrow(0, 0, D));  // query third only; K/V come from the voice cache
    l.co = make_lin(cross_out);
    l.lin_in = make_lin(lin_in);
    l.lin_out = make_lin(lin_out);
    TORCH_CHECK(l.in_proj.n == 3 * D && l.lin_in.n == 2 * FF && l.lin_out.k == FF, "unexpected backbone shapes");
    L.push_back(std::move(l));
  }

  void set_backbone_head(torch::Tensor out_norm_alpha, torch::Tensor text_w) {
    out_norm = to_f32_vec(out_norm_alpha);
    text_linear = make_lin(text_w);
    NTEXT = text_linear.n;
    rope_freq.resize(HD / 2);
    // moshi apply_rope: freqs = exp(arange(D/2) * (-log(max_period) * 2 / D)), fp32
    const float c = static_cast<float>(-std::log(10000.0) * 2.0 / static_cast<double>(HD));
    for (int64_t i = 0; i < HD / 2; ++i) rope_freq[i] = std::exp(static_cast<float>(i) * c);
  }

  void add_dep_layer(torch::Tensor norm1, torch::Tensor norm2, std::vector<torch::Tensor> in_proj,
                     std::vector<torch::Tensor> out_proj, std::vector<torch::Tensor> lin_in,
                     std::vector<torch::Tensor> lin_out) {
    DepLayer l;
    l.norm1 = to_f32_vec(norm1);
    l.norm2 = to_f32_vec(norm2);
    for (auto& t : in_proj) l.in_proj.push_back(make_lin(t));
    for (auto& t : out_proj) l.out_proj.push_back(make_lin(t));
    for (auto& t : lin_in) l.lin_in.push_back(make_lin(t));
    for (auto& t : lin_out) l.lin_out.push_back(make_lin(t));
    DL.push_back(std::move(l));
  }

  void set_dep_io(std::vector<torch::Tensor> dep_in_w, std::vector<torch::Tensor> heads_w, std::vector<int64_t> schedule) {
    dep_in.clear();
    heads.clear();
    for (auto& t : dep_in_w) dep_in.push_back(make_lin(t));
    for (auto& t : heads_w) heads.push_back(make_lin(t));
    sched = schedule;
    NQ = static_cast<int64_t>(heads.size());
    CARD = heads[0].n;
  }

  // Cross K/V for the voice, already projected (fp32): k, v as [layers][Tc][D].
  void set_cross(torch::Tensor k, torch::Tensor v) {
    TORCH_CHECK(k.dim() == 3 && k.size(0) == static_cast<int64_t>(L.size()) && k.size(2) == D, "cross k shape");
    Tc = k.size(1);
    ck.assign(L.size(), {});
    cv.assign(L.size(), {});
    auto kc = k.to(torch::kFloat32).contiguous(), vc = v.to(torch::kFloat32).contiguous();
    for (size_t l = 0; l < L.size(); ++l) {
      ck[l].assign(kc[l].data_ptr<float>(), kc[l].data_ptr<float>() + Tc * D);
      cv[l].assign(vc[l].data_ptr<float>(), vc[l].data_ptr<float>() + Tc * D);
    }
  }

  // Projects a cross-attention source [Tc][D] with each layer's K/V weights (bf16 weights, fp32 math).
  std::vector<torch::Tensor> project_cross(torch::Tensor src, std::vector<torch::Tensor> kv_w) {
    auto s = src.to(torch::kFloat32).contiguous();
    const int64_t T = s.size(0);
    auto K = torch::empty({static_cast<int64_t>(kv_w.size()), T, D}, torch::kFloat32);
    auto V = torch::empty({static_cast<int64_t>(kv_w.size()), T, D}, torch::kFloat32);
    std::vector<float> tmp(T * 2 * D);
    for (size_t l = 0; l < kv_w.size(); ++l) {
      Lin lw = make_lin(kv_w[l]);
      gemv(lw, s.data_ptr<float>(), T, tmp.data());
      float* kp = K[l].data_ptr<float>();
      float* vp = V[l].data_ptr<float>();
      for (int64_t t = 0; t < T; ++t) {
        std::memcpy(kp + t * D, tmp.data() + t * 2 * D, D * sizeof(float));
        std::memcpy(vp + t * D, tmp.data() + t * 2 * D + D, D * sizeof(float));
      }
    }
    return {K, V};
  }

  void reset(int64_t batch) {
    B = batch;
    pos.assign(B, 0);
    // Only slots written in this request are ever read, so the cache is reused without zeroing.
    kcache.resize(L.size());
    vcache.resize(L.size());
    for (size_t l = 0; l < L.size(); ++l) {
      kcache[l].resize(static_cast<size_t>(B * CTX * D));
      vcache[l].resize(static_cast<size_t>(B * CTX * D));
    }
  }

  // Fixed-batch form used by the B=1 hybrid path: rows 0..B-1 are slots 0..B-1.
  std::vector<torch::Tensor> backbone_step(torch::Tensor x_in) {
    TORCH_CHECK(x_in.size(0) == B, "batch differs from reset()");
    std::vector<int64_t> slots(B);
    for (int64_t i = 0; i < B; ++i) slots[i] = i;
    return backbone_step_slots(x_in, slots);
  }

  // Start a new request in one slot (continuous batching): its position restarts at 0.
  void reset_slot(int64_t s) {
    TORCH_CHECK(s >= 0 && s < B, "slot out of range");
    pos[s] = 0;
  }

  // x: [n][D] fp32 summed input embeddings (incl. condition sum) for the rows in `slots` (slot ids into
  // the per-slot KV caches). Returns (hidden [n][D], text_logits [n][NTEXT]).
  // Every row's arithmetic is independent of n and of the other rows (batch-invariant kernels).
  std::vector<torch::Tensor> backbone_step_slots(torch::Tensor x_in, std::vector<int64_t> slots) {
    TORCH_CHECK(x_in.dim() == 2 && x_in.size(1) == D, "backbone input must be [n, D]");
    TORCH_CHECK(x_in.size(0) == static_cast<int64_t>(slots.size()), "one slot per row");
    for (auto sl : slots) TORCH_CHECK(sl >= 0 && sl < B, "slot out of range");
    TORCH_CHECK(Tc > 0, "cross K/V not set");
    const int64_t B = static_cast<int64_t>(slots.size());  // rows in this call (shadows the slot capacity)
    auto xt = x_in.to(torch::kFloat32).contiguous().clone();
    float* x = xt.data_ptr<float>();
    std::vector<float> h(B * D), qkv(B * 3 * D), att(B * D), y(B * D), u(B * 2 * FF), g(B * FF);
    const float scale = 1.0f / std::sqrt(static_cast<float>(HD));
    for (size_t li = 0; li < L.size(); ++li) {
      auto& l = L[li];
      // --- self-attention block
      for (int64_t b = 0; b < B; ++b) rms_norm(x + b * D, l.norm1, eps_rms, D, h.data() + b * D);
      gemv(l.in_proj, h.data(), B, qkv.data());
      for (int64_t b = 0; b < B; ++b) {
        float* q = qkv.data() + b * 3 * D;
        float* k = q + D;
        const float* v = q + 2 * D;
        const float t = static_cast<float>(pos[slots[b]]);
        for (int64_t hh = 0; hh < H; ++hh) {
          for (int64_t i = 0; i < HD / 2; ++i) {
            const float ang = rope_freq[i] * t;
            const float cr = std::cos(ang), ci = std::sin(ang);
            float* qp = q + hh * HD + 2 * i;
            float* kp = k + hh * HD + 2 * i;
            const float qr = qp[0], qi = qp[1], kr = kp[0], ki = kp[1];
            qp[0] = qr * cr - qi * ci;
            qp[1] = qr * ci + qi * cr;
            kp[0] = kr * cr - ki * ci;
            kp[1] = kr * ci + ki * cr;
          }
        }
        const int64_t ring = pos[slots[b]] % CTX;
        std::memcpy(kcache[li].data() + (slots[b] * CTX + ring) * D, k, D * sizeof(float));
        std::memcpy(vcache[li].data() + (slots[b] * CTX + ring) * D, v, D * sizeof(float));
      }
      par_for_blocks(B * H, [&](int64_t t0, int64_t t1) {
        std::vector<float> s;
        std::vector<int32_t> idx;
        for (int64_t t = t0; t < t1; ++t) {
          const int64_t b = t / H, hh = t % H;
          const int64_t p = pos[slots[b]];
          const int64_t first = std::max<int64_t>(0, p - CTX + 1);  // delta < context
          idx.clear();
          for (int64_t j = first; j <= p; ++j) idx.push_back(static_cast<int32_t>(j % CTX));
          const float* q = qkv.data() + b * 3 * D + hh * HD;
          attend(q, kcache[li].data() + slots[b] * CTX * D + hh * HD, vcache[li].data() + slots[b] * CTX * D + hh * HD, D, idx.data(),
                 static_cast<int64_t>(idx.size()), HD, scale, att.data() + b * D + hh * HD, s);
        }
      });
      gemv(l.out_proj, att.data(), B, y.data());
      for (int64_t i = 0; i < B * D; ++i) x[i] += y[i];
      // --- cross-attention block (LayerNorm, query projection, cached voice K/V)
      for (int64_t b = 0; b < B; ++b) layer_norm(x + b * D, l.normc_w, l.normc_b, eps_ln, D, h.data() + b * D);
      gemv(l.cq, h.data(), B, qkv.data());  // reuse buffer: [B][D] queries
      par_for_blocks(B * H, [&](int64_t t0, int64_t t1) {
        std::vector<float> s;
        std::vector<int32_t> idx(Tc);
        for (int64_t j = 0; j < Tc; ++j) idx[j] = static_cast<int32_t>(j);
        for (int64_t t = t0; t < t1; ++t) {
          const int64_t hh = t / B, b = t % B;  // head-major: one head's voice K/V is reused across rows in cache
          attend(qkv.data() + b * D + hh * HD, ck[li].data() + hh * HD, cv[li].data() + hh * HD, D, idx.data(), Tc, HD,
                 scale, att.data() + b * D + hh * HD, s);
        }
      });
      gemv(l.co, att.data(), B, y.data());
      for (int64_t i = 0; i < B * D; ++i) x[i] += y[i];
      // --- gated FFN
      for (int64_t b = 0; b < B; ++b) rms_norm(x + b * D, l.norm2, eps_rms, D, h.data() + b * D);
      gemv(l.lin_in, h.data(), B, u.data());
      for (int64_t b = 0; b < B; ++b)
        for (int64_t i = 0; i < FF; ++i) g[b * FF + i] = silu(u[b * 2 * FF + i]) * u[b * 2 * FF + FF + i];
      gemv(l.lin_out, g.data(), B, y.data());
      for (int64_t i = 0; i < B * D; ++i) x[i] += y[i];
    }
    for (int64_t b = 0; b < B; ++b) pos[slots[b]] += 1;
    auto hid = torch::empty({B, D}, torch::kFloat32);
    for (int64_t b = 0; b < B; ++b) rms_norm(x + b * D, out_norm, eps_rms, D, hid.data_ptr<float>() + b * D);
    auto logits = torch::empty({B, NTEXT}, torch::kFloat32);
    gemv(text_linear, hid.data_ptr<float>(), B, logits.data_ptr<float>());
    return {hid, logits};
  }

  // One depformer sub-step.  hidden: [B][D] backbone output (after out_norm); tok: [B][DD] token embedding.
  torch::Tensor depformer_substep(int64_t cb, torch::Tensor hidden, torch::Tensor tok) {
    TORCH_CHECK(cb >= 0 && cb < NQ, "codebook index");
    const int64_t Bd = hidden.size(0);
    auto hc = hidden.to(torch::kFloat32).contiguous();
    auto tc = tok.to(torch::kFloat32).contiguous();
    const int64_t nl = static_cast<int64_t>(DL.size());
    if (cb == 0) {
      dk.assign(static_cast<size_t>(nl * Bd * NQ * DD), 0.f);
      dv.assign(static_cast<size_t>(nl * Bd * NQ * DD), 0.f);
      depin.assign(dep_in.size(), std::vector<float>());
      depin_valid.assign(dep_in.size(), 0);
    }
    const int64_t s = sched[cb];
    // depformer_in[s](hidden) is identical for every codebook sharing weight set s within a frame: compute once.
    if (!depin_valid[s]) {
      depin[s].resize(Bd * DD);
      gemv(dep_in[s], hc.data_ptr<float>(), Bd, depin[s].data());
      depin_valid[s] = 1;
    }
    std::vector<float> x(Bd * DD), h(Bd * DD), qkv(Bd * 3 * DD), att(Bd * DD), y(Bd * DD), u(Bd * 2 * DFF), g(Bd * DFF);
    const float* tp = tc.data_ptr<float>();
    for (int64_t i = 0; i < Bd * DD; ++i) x[i] = depin[s][i] + tp[i];
    const float scale = 1.0f / std::sqrt(static_cast<float>(DHD));
    for (int64_t li = 0; li < nl; ++li) {
      auto& l = DL[li];
      for (int64_t b = 0; b < Bd; ++b) rms_norm(x.data() + b * DD, l.norm1, eps_rms, DD, h.data() + b * DD);
      gemv(l.in_proj[s], h.data(), Bd, qkv.data());
      float* kbase = dk.data() + li * Bd * NQ * DD;
      float* vbase = dv.data() + li * Bd * NQ * DD;
      for (int64_t b = 0; b < Bd; ++b) {
        std::memcpy(kbase + (b * NQ + cb) * DD, qkv.data() + b * 3 * DD + DD, DD * sizeof(float));
        std::memcpy(vbase + (b * NQ + cb) * DD, qkv.data() + b * 3 * DD + 2 * DD, DD * sizeof(float));
      }
      std::vector<int32_t> idx(cb + 1);
      for (int64_t j = 0; j <= cb; ++j) idx[j] = static_cast<int32_t>(j);
      std::vector<float> sc;
      for (int64_t b = 0; b < Bd; ++b)
        for (int64_t hh = 0; hh < DH; ++hh)
          attend(qkv.data() + b * 3 * DD + hh * DHD, kbase + b * NQ * DD + hh * DHD, vbase + b * NQ * DD + hh * DHD, DD,
                 idx.data(), cb + 1, DHD, scale, att.data() + b * DD + hh * DHD, sc);
      gemv(l.out_proj[s], att.data(), Bd, y.data());
      for (int64_t i = 0; i < Bd * DD; ++i) x[i] += y[i];
      for (int64_t b = 0; b < Bd; ++b) rms_norm(x.data() + b * DD, l.norm2, eps_rms, DD, h.data() + b * DD);
      gemv(l.lin_in[s], h.data(), Bd, u.data());
      for (int64_t b = 0; b < Bd; ++b)
        for (int64_t i = 0; i < DFF; ++i) g[b * DFF + i] = silu(u[b * 2 * DFF + i]) * u[b * 2 * DFF + DFF + i];
      gemv(l.lin_out[s], g.data(), Bd, y.data());
      for (int64_t i = 0; i < Bd * DD; ++i) x[i] += y[i];
    }
    auto logits = torch::empty({Bd, CARD}, torch::kFloat32);
    gemv(heads[cb], x.data(), Bd, logits.data_ptr<float>());
    return logits;
  }


  // ---------------------------------------------------------------------------------------------
  // Exact ports of the vendor's small per-step Python ops, issued as the same ATen ops on the same
  // shapes ([1, 1] per row), so every result is bit-identical to the reference while skipping the
  // Python interpreter (ScaledEmbedding.forward, moshi sample_token with top-k).
  struct ScaledEmb {
    torch::Tensor weight, low_rank, out1, out2;  // fp32; undefined when absent
    bool demux = false;
  };
  std::vector<ScaledEmb> audio_emb;   // backbone lm.emb[0..31]
  ScaledEmb text_emb;                 // backbone lm.text_emb (demux)
  std::vector<ScaledEmb> dep_emb;     // depformer_emb[0..30] (low rank)
  ScaledEmb dep_text_emb;             // depformer_text_emb (demux, low rank 128)
  torch::Tensor cond_sum;             // [1, 1, D]
  int64_t text_topk = 25, audio_topk = 250;
  double temp = 0.6;

  static ScaledEmb make_emb(torch::Tensor w, c10::optional<torch::Tensor> low_rank, c10::optional<torch::Tensor> out1,
                            c10::optional<torch::Tensor> out2) {
    ScaledEmb e;
    e.weight = w;
    if (low_rank) e.low_rank = *low_rank;
    if (out1 && out2) { e.out1 = *out1; e.out2 = *out2; e.demux = true; }
    return e;
  }
  void add_audio_emb(torch::Tensor w) { audio_emb.push_back(make_emb(w, {}, {}, {})); }
  void set_text_emb(torch::Tensor w, torch::Tensor out1, torch::Tensor out2) { text_emb = make_emb(w, {}, out1, out2); }
  void add_dep_emb(torch::Tensor w, torch::Tensor low_rank) { dep_emb.push_back(make_emb(w, low_rank, {}, {})); }
  void set_dep_text_emb(torch::Tensor w, torch::Tensor out1, torch::Tensor out2) { dep_text_emb = make_emb(w, {}, out1, out2); }
  void set_sampling(torch::Tensor condition_sum, double temperature, int64_t topk_text, int64_t topk_audio) {
    cond_sum = condition_sum;
    temp = temperature;
    text_topk = topk_text;
    audio_topk = topk_audio;
  }

  // moshi ScaledEmbedding.forward(input) for input of shape [1, 1] (norm=None, zero_idx=-1).
  static torch::Tensor emb_forward(const ScaledEmb& e, const torch::Tensor& input) {
    auto is_zero = input.eq(-1);
    auto zero = torch::zeros({1}, input.options());
    auto in = input.clamp_min(0);
    torch::Tensor y;
    if (e.demux) {
      const int64_t ne = e.weight.size(0);
      auto left = in.remainder(ne);
      auto right = in.div(ne, "floor") - 1;
      left = torch::embedding(e.weight, left);
      auto right_zero = right.lt(0).unsqueeze(-1);
      right.clamp_min_(0);
      auto r = torch::embedding(e.weight, right);
      y = torch::linear(left, e.out1) + torch::where(right_zero, zero, torch::linear(r, e.out2));
      y = torch::where(is_zero.unsqueeze(-1), zero, y);
    } else {
      y = torch::embedding(e.weight, in);
      y = torch::where(is_zero.unsqueeze(-1), zero, y);
      if (e.low_rank.defined()) y = torch::linear(y, e.low_rank);
    }
    return y;
  }

  // moshi sample_token(logits, True, temp, top_k) on a [1, 1, 1, V] row with an explicit generator.
  int64_t sample(const torch::Tensor& logits_row, int64_t top_k, at::Generator& gen) {
    auto probs = torch::softmax(logits_row / temp, -1);
    auto tk = torch::topk(probs, top_k, -1);
    auto p = std::get<0>(tk);
    auto idx = std::get<1>(tk);
    auto input = p.reshape({-1, p.size(-1)});
    auto q = torch::empty_like(input).exponential_(1, gen);
    q = input / q;
    auto out = q.argmax(-1, true).reshape({1, 1, 1, 1});
    return idx.gather(-1, out).item<int64_t>();
  }

  // Backbone input for n rows: seq [n][33] (text + 32 audio tokens). Returns [n][D] (vendor forward_text sum).
  torch::Tensor embed_rows(torch::Tensor seq) {
    const int64_t n = seq.size(0);
    std::vector<torch::Tensor> rows;
    for (int64_t r = 0; r < n; ++r) {
      torch::Tensor x;
      for (size_t cb = 0; cb < audio_emb.size(); ++cb) {
        auto e = emb_forward(audio_emb[cb], seq.index({r, static_cast<int64_t>(cb) + 1}).view({1, 1}));
        x = x.defined() ? x + e : e;
      }
      x = x + emb_forward(text_emb, seq.index({r, 0}).view({1, 1}));
      x = x + cond_sum.to(x.dtype());
      rows.push_back(x.reshape({1, -1}));
    }
    return torch::cat(rows);
  }

  // Text token per row (top-k text) from logits [n][NTEXT].
  std::vector<int64_t> sample_text(torch::Tensor logits, std::vector<at::Generator> gens) {
    std::vector<int64_t> out;
    for (int64_t r = 0; r < logits.size(0); ++r) out.push_back(sample(logits[r].view({1, 1, 1, -1}), text_topk, gens[r]));
    return out;
  }

  // All 32 depformer sub-steps for n rows (rows past the lead).  Equivalent to LMGen.depformer_step with
  // forward_depformer = depformer_substep and per-row sampling.  Returns codes [n][32].
  torch::Tensor depformer_frame(torch::Tensor hidden, std::vector<int64_t> text_tokens, std::vector<at::Generator> gens) {
    const int64_t n = hidden.size(0);
    std::vector<int64_t> prev = text_tokens;
    auto codes = torch::empty({n, NQ}, torch::kLong);
    for (int64_t cb = 0; cb < NQ; ++cb) {
      std::vector<torch::Tensor> embs;
      for (int64_t r = 0; r < n; ++r) {
        auto t = torch::full({1, 1}, prev[r], torch::kLong);
        embs.push_back(emb_forward(cb == 0 ? dep_text_emb : dep_emb[cb - 1], t).reshape({1, -1}));
      }
      torch::Tensor logits;
      {
        // the heavy part runs on the pinned pool
        logits = depformer_substep(cb, hidden, torch::cat(embs));
      }
      for (int64_t r = 0; r < n; ++r) {
        prev[r] = sample(logits[r].view({1, 1, 1, -1}), audio_topk, gens[r]);
        codes.index_put_({r, cb}, prev[r]);
      }
    }
    return codes;
  }

  // Microbenchmark helper: time one GEMV shape (M rows) for reps iterations; returns seconds per call.
  double bench_gemv(torch::Tensor w, int64_t M, int64_t reps) {
    // Cycle through 8 distinct copies so a >L3 working set streams from DRAM.
    std::vector<Lin> ls;
    for (int i = 0; i < 8; ++i) ls.push_back(make_lin(w.clone()));
    std::vector<float> X(M * ls[0].k, 0.5f), Y(M * ls[0].n);
    gemv(ls[0], X.data(), M, Y.data());
    auto t0 = std::chrono::steady_clock::now();
    for (int64_t r = 0; r < reps; ++r) gemv(ls[r % 8], X.data(), M, Y.data());
    auto t1 = std::chrono::steady_clock::now();
    return std::chrono::duration<double>(t1 - t0).count() / reps;
  }

  torch::Tensor gemv_test(torch::Tensor w, torch::Tensor x) {
    Lin l = make_lin(w);
    auto xc = x.to(torch::kFloat32).contiguous();
    auto y = torch::empty({xc.size(0), l.n}, torch::kFloat32);
    gemv(l, xc.data_ptr<float>(), xc.size(0), y.data_ptr<float>());
    return y;
  }
};

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
  pybind11::class_<KyutaiCpu>(m, "KyutaiCpu")
      .def(pybind11::init<>())
      .def("add_backbone_layer", &KyutaiCpu::add_backbone_layer)
      .def("set_backbone_head", &KyutaiCpu::set_backbone_head)
      .def("add_dep_layer", &KyutaiCpu::add_dep_layer)
      .def("set_dep_io", &KyutaiCpu::set_dep_io)
      .def("set_cross", &KyutaiCpu::set_cross)
      .def("project_cross", &KyutaiCpu::project_cross)
      .def("reset", &KyutaiCpu::reset)
      .def("reset_slot", &KyutaiCpu::reset_slot)
      .def("backbone_step_slots", &KyutaiCpu::backbone_step_slots, pybind11::call_guard<pybind11::gil_scoped_release>())
      .def("backbone_step", &KyutaiCpu::backbone_step, pybind11::call_guard<pybind11::gil_scoped_release>())
      .def("depformer_substep", &KyutaiCpu::depformer_substep, pybind11::call_guard<pybind11::gil_scoped_release>())
      .def("add_audio_emb", &KyutaiCpu::add_audio_emb)
      .def("set_text_emb", &KyutaiCpu::set_text_emb)
      .def("add_dep_emb", &KyutaiCpu::add_dep_emb)
      .def("set_dep_text_emb", &KyutaiCpu::set_dep_text_emb)
      .def("set_sampling", &KyutaiCpu::set_sampling)
      .def("embed_rows", &KyutaiCpu::embed_rows, pybind11::call_guard<pybind11::gil_scoped_release>())
      .def("sample_text", &KyutaiCpu::sample_text, pybind11::call_guard<pybind11::gil_scoped_release>())
      .def("depformer_frame", &KyutaiCpu::depformer_frame, pybind11::call_guard<pybind11::gil_scoped_release>())
      .def("bench_gemv", &KyutaiCpu::bench_gemv, pybind11::call_guard<pybind11::gil_scoped_release>())
      .def_static("pool_size", [] { return pool().size(); })
      .def("gemv_test", &KyutaiCpu::gemv_test);
}

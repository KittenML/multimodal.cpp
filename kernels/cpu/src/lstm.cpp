// Multimodal.cpp CPU LSTM: hoisted input GEMM + unit-partitioned recurrence with per-thread W_hh slices.
// See vc/cpu/lstm.h for the numerics contract.
#include "vc/cpu/lstm.h"

#include <algorithm>
#include <atomic>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <stdexcept>
#include <vector>

#include "epilogue.h"
#include "vc/numerics/portable_math.h"

#if defined(__x86_64__) || defined(_M_X64)
#include <immintrin.h>
#endif

namespace vc::cpu {
namespace detail {
// Recurrent GEMV for one 16-unit group: out[64] = chain_k(w[k][64] * h[k]); w = [H][64] (one stream).
void lstm_group_avx2(const float* w, const float* h, int H, float* out);
void lstm_group_neon(const float* w, const float* h, int H, float* out);
// Cell update for 8 units, bit-identical to the scalar cell8 (same op sequence, vectorised).
void lstm_cell8_avx2(const float* gi, const float* gf, const float* gg, const float* go, float* c, float* h);
}  // namespace detail

namespace {

void lstm_group_scalar(const float* w, const float* h, int H, float* out) {
  for (int l = 0; l < 64; ++l) {
    float acc = 0.0f;
    for (int k = 0; k < H; ++k) acc = std::fma(w[k * 64 + l], h[k], acc);
    out[l] = acc;
  }
}

using GroupFn = void (*)(const float*, const float*, int, float*);
GroupFn group_fn(Isa isa) {
#if defined(__x86_64__) || defined(_M_X64)
  if (isa == Isa::kAvx2Fma || isa == Isa::kAvx512) return detail::lstm_group_avx2;
#elif defined(__aarch64__)
  if (isa == Isa::kNeon) return detail::lstm_group_neon;
#endif
  (void)isa;
  return lstm_group_scalar;
}

inline void cpu_relax() {
#if defined(__x86_64__) || defined(_M_X64)
  _mm_pause();
#elif defined(__aarch64__)
  __asm__ __volatile__("yield");
#endif
}

struct SpinBarrier {
  explicit SpinBarrier(int n) : n_(n) {}
  // Every participant calls set() with the same count before its first wait() (the SPMD gang size is
  // only known inside the job, see ThreadPool::run_spmd).
  void set(int n) { n_.store(n, std::memory_order_relaxed); }
  void wait() {
    const int g = gen_.load(std::memory_order_acquire);
    if (count_.fetch_add(1, std::memory_order_acq_rel) == n_.load(std::memory_order_relaxed) - 1) {
      count_.store(0, std::memory_order_relaxed);
      gen_.fetch_add(1, std::memory_order_release);
    } else {
      while (gen_.load(std::memory_order_acquire) == g) cpu_relax();
    }
  }
  std::atomic<int> n_;
  alignas(64) std::atomic<int> count_{0};
  alignas(64) std::atomic<int> gen_{0};
};

// The cell update for 8 units given their 4 x 8 gate pre-activations (i, f, g, o).
inline void cell8(const float* gi, const float* gf, const float* gg, const float* go, float* c, float* h) {
  for (int l = 0; l < 8; ++l) {
    const float i = vc::numerics::sigmoid_f32(gi[l]);
    const float f = vc::numerics::sigmoid_f32(gf[l]);
    const float g = vc::numerics::tanh_f32(gg[l]);
    const float o = vc::numerics::sigmoid_f32(go[l]);
    const float cn = f * c[l] + i * g;
    c[l] = cn;
    h[l] = o * vc::numerics::tanh_f32(cn);
  }
}

using CellFn = void (*)(const float*, const float*, const float*, const float*, float*, float*);
CellFn cell_fn(Isa isa) {
#if defined(__x86_64__) || defined(_M_X64)
  if (isa == Isa::kAvx2Fma || isa == Isa::kAvx512) return detail::lstm_cell8_avx2;
#endif
  (void)isa;
  return cell8;
}

// One direction's recurrence, run SPMD by `n` threads (rank r). G = [T][4H] hoisted projection (+ b_ih).
struct Recurrence {
  const PackedLstm* w;
  const float* G;
  float* y;
  int64_t ldy;
  int T;
  bool reverse;
  float* hbuf;      // [2][H] double buffer
  float* c;         // [H]
  SpinBarrier* bar;
  GroupFn group;
  CellFn cell;

  void run(int r, int n) const {
    const int H = w->hidden, ng = H / 16;  // 16-unit groups: 64 gate rows each, one weight stream
    const int g0 = int(int64_t(ng) * r / n), g1 = int(int64_t(ng) * (r + 1) / n);
    alignas(32) float acc[64];
    alignas(32) float pre[4][16];
    for (int s = 0; s < T; ++s) {
      const int t = reverse ? T - 1 - s : s;
      const float* hp = hbuf + size_t(s & 1) * H;
      float* hn = hbuf + size_t((s + 1) & 1) * H;
      const float* g = G + int64_t(t) * 4 * H;
      for (int gi = g0; gi < g1; ++gi) {
        group(w->w_hh_rows.get() + size_t(gi) * H * 64, hp, H, acc);
        for (int q = 0; q < 4; ++q)
          for (int u = 0; u < 16; ++u) {
            const int row = q * H + gi * 16 + u;
            pre[q][u] = g[row] + (acc[q * 16 + u] + w->b_hh[row]);
          }
        for (int half = 0; half < 2; ++half)
          cell(pre[0] + 8 * half, pre[1] + 8 * half, pre[2] + 8 * half, pre[3] + 8 * half, c + gi * 16 + 8 * half,
               hn + gi * 16 + 8 * half);
        std::memcpy(y + int64_t(t) * ldy + gi * 16, hn + gi * 16, 16 * sizeof(float));
      }
      bar->wait();
    }
  }
};

}  // namespace

PackedLstm pack_lstm(const LstmWeights& w) {
  PackedLstm p;
  p.input = w.input;
  p.hidden = w.hidden;
  const int H = w.hidden, R = 4 * H;
  p.w_ih = pack_b(w.w_ih, w.input, R, w.input, true);
  if (H % 16 != 0) throw std::invalid_argument("vc::cpu::pack_lstm: hidden must be a multiple of 16");
  const int ng = H / 16;
  p.w_hh_rows = alloc_floats(size_t(ng) * H * 64);
  for (int gi = 0; gi < ng; ++gi)
    for (int k = 0; k < H; ++k)
      for (int q = 0; q < 4; ++q)
        for (int u = 0; u < 16; ++u)
          p.w_hh_rows[(size_t(gi) * H + k) * 64 + q * 16 + u] = w.w_hh[size_t(q * H + gi * 16 + u) * H + k];
  p.b_ih = alloc_floats(R);
  p.b_hh = alloc_floats(R);
  for (int i = 0; i < R; ++i) {
    p.b_ih[i] = w.b_ih ? w.b_ih[i] : 0.0f;
    p.b_hh[i] = w.b_hh ? w.b_hh[i] : 0.0f;
  }
  return p;
}

namespace {
void run_directions(const PackedLstm* const* ws, const float* const* Gs, float* const* ys, const int64_t* ldys,
                    const bool* revs, int ndir, int T, const float* const* h0s, const float* const* c0s,
                    ThreadPool* pool, int threads, Isa isa) {
  std::vector<std::vector<float>> state(ndir);
  std::vector<std::unique_ptr<SpinBarrier>> bars;
  std::vector<Recurrence> recs(ndir);
  for (int d = 0; d < ndir; ++d) {
    const int H = ws[d]->hidden;
    state[d].assign(size_t(3) * H, 0.0f);  // h[2][H], c[H]
    if (h0s && h0s[d]) std::memcpy(state[d].data(), h0s[d], H * sizeof(float));
    if (c0s && c0s[d]) std::memcpy(state[d].data() + 2 * H, c0s[d], H * sizeof(float));
    bars.push_back(std::make_unique<SpinBarrier>(1));
    recs[d] = Recurrence{ws[d], Gs[d], ys[d], ldys[d], T, revs[d], state[d].data(), state[d].data() + 2 * H,
                         bars.back().get(), group_fn(isa), cell_fn(isa)};
  }
  // SPMD body: n = the gang the pool actually gave this call (may be < pool size when other requests hold
  // lanes). Thread groups: one per direction when there are >= 2 participants, else directions run one
  // after another on the same participants. Every participant derives the same split from n.
  auto body = [&](int t, int n) {
    const int use = threads > 0 ? std::min(threads, n) : n;
    const bool concurrent = ndir == 2 && use >= 2;
    int gn[2] = {1, 1};
    for (int d = 0; d < ndir; ++d) {
      // (updated screen: giving the forward direction the larger, CCX-aligned half changed nothing, 3.415 vs 3.380 ms
      // t280 at 5 threads; the initial split is kept.)
      gn[d] = concurrent ? (d == 0 ? use / 2 : use - use / 2) : use;
      gn[d] = std::max(1, std::min(gn[d], ws[d]->hidden / 16));
      bars[d]->set(gn[d]);
    }
    if (concurrent) {
      const int d = t < gn[0] ? 0 : (t < gn[0] + gn[1] ? 1 : -1);
      if (d >= 0) recs[d].run(d == 0 ? t : t - gn[0], gn[d]);
    } else {
      for (int d = 0; d < ndir; ++d)
        if (t < gn[d]) recs[d].run(t, gn[d]);
    }
  };
  if (!pool) body(0, 1);
  else pool->run_spmd(body, threads > 0 ? threads : 0);
}

std::vector<float> project(const PackedLstm& w, const float* x, int64_t ldx, int T, ThreadPool* pool, Isa isa) {
  std::vector<float> G(size_t(T) * 4 * w.hidden);
  Epilogue ep;
  ep.bias = w.b_ih.get();
  gemm(x, ldx, w.w_ih, G.data(), 4 * w.hidden, T, ep, pool, isa);
  return G;
}
}  // namespace

void lstm(const PackedLstm& w, const float* x, int64_t ldx, int T, float* y, int64_t ldy, bool reverse, const float* h0,
          const float* c0, ThreadPool* pool, int threads, Isa isa) {
  if (T <= 0) return;
  const std::vector<float> G = project(w, x, ldx, T, pool, isa);
  const PackedLstm* ws[1] = {&w};
  const float* Gs[1] = {G.data()};
  float* ys[1] = {y};
  const int64_t ldys[1] = {ldy};
  const bool revs[1] = {reverse};
  const float* h0s[1] = {h0};
  const float* c0s[1] = {c0};
  run_directions(ws, Gs, ys, ldys, revs, 1, T, h0s, c0s, pool, threads, isa);
}

void bilstm(const PackedLstm& fwd, const PackedLstm& bwd, const float* x, int64_t ldx, int T, float* y, ThreadPool* pool,
            Isa isa) {
  if (T <= 0) return;
  const std::vector<float> Gf = project(fwd, x, ldx, T, pool, isa), Gb = project(bwd, x, ldx, T, pool, isa);
  const PackedLstm* ws[2] = {&fwd, &bwd};
  const float* Gs[2] = {Gf.data(), Gb.data()};
  float* ys[2] = {y, y + fwd.hidden};
  const int64_t ld = fwd.hidden + bwd.hidden;
  const int64_t ldys[2] = {ld, ld};
  const bool revs[2] = {false, true};
  run_directions(ws, Gs, ys, ldys, revs, 2, T, nullptr, nullptr, pool, 0, isa);
}

void lstm_ref(const LstmWeights& w, const float* x, int64_t ldx, int T, float* y, int64_t ldy, bool reverse,
              const float* h0, const float* c0) {
  const int H = w.hidden, R = 4 * H;
  std::vector<float> h(H, 0.0f), hn(H), c(H, 0.0f), pre(R);
  if (h0) std::copy(h0, h0 + H, h.begin());
  if (c0) std::copy(c0, c0 + H, c.begin());
  for (int s = 0; s < T; ++s) {
    const int t = reverse ? T - 1 - s : s;
    for (int row = 0; row < R; ++row) {
      float gx = 0.0f;
      for (int k = 0; k < w.input; ++k) gx = std::fma(x[int64_t(t) * ldx + k], w.w_ih[size_t(row) * w.input + k], gx);
      if (w.b_ih) gx = gx + w.b_ih[row];
      float rec = 0.0f;
      for (int k = 0; k < H; ++k) rec = std::fma(w.w_hh[size_t(row) * H + k], h[k], rec);
      pre[row] = gx + (rec + (w.b_hh ? w.b_hh[row] : 0.0f));
    }
    for (int j = 0; j < H; ++j) {
      const float i = vc::numerics::sigmoid_f32(pre[j]);
      const float f = vc::numerics::sigmoid_f32(pre[H + j]);
      const float g = vc::numerics::tanh_f32(pre[2 * H + j]);
      const float o = vc::numerics::sigmoid_f32(pre[3 * H + j]);
      c[j] = f * c[j] + i * g;
      hn[j] = o * vc::numerics::tanh_f32(c[j]);
      y[int64_t(t) * ldy + j] = hn[j];
    }
    h.swap(hn);
  }
}

}  // namespace vc::cpu

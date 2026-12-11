// FP32 (X tier) CPU ops for the S3Gen meanflow estimator (ConditionalDecoder:
// 14 causal ResNet blocks + 56 transformer blocks at 256 channels, T ~ 800
// frames). Python drives the op sequence (render_cpu.py); every heavy op runs
// here on one pinned thread team. Activations are time-major [T][C].
//
// Bottleneck this attacks: in PyTorch the estimator runs at ~45% of FP32 FMA
// peak (profile: flash-attention 30%, addmm/mm 42% of flow time) because the
// GEMMs are skinny (820 x 256 x 512) and every op is a separate pass. Here
// every GEMM uses the packed-panel 6x16 tile (kernels/cpu/turbo/f32_panel.h),
// bias/activation/residual are fused into the GEMM epilogue, and attention is
// two panel GEMMs per (head, 6-query tile) with the softmax in between.
#if defined(__APPLE__)
// Apple: products with at least kAccelRows rows run on Accelerate's sgemm (the AMX matrix units), which on M-series
// does several times the FP32 FLOP/s of the NEON panel tiles; the panel tiles stay for short products. FP32 in and
// out, but a different summation order, so outputs differ from the panel path in the last bits.
#include <Accelerate/Accelerate.h>
#include <sys/sysctl.h>
#endif
#include <sched.h>
#if defined(__aarch64__) && defined(__linux__)
#include <asm/hwcap.h>
#include <sys/auxv.h>
#endif
#include <sys/mman.h>

#include <algorithm>
#include <atomic>
#include <cmath>
#include <condition_variable>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <limits>
#include <mutex>
#include <thread>
#include <vector>

#include "kernels/cpu/turbo/f32_panel.h"
#include "kernels/cpu/turbo/q8_panel.h"
#include "kernels/cpu/turbo/vmath_avx2.h"
#include "platform.h"
#include "render_ops.h"

using vck::cpu::turbo::gemm_tile6;
using vck::cpu::turbo::kNR;
using vck::cpu::turbo::pack_kn;
using vck::cpu::turbo::pack_nk;
using vck::cpu::turbo::exp256;
using vck::cpu::turbo::gelu_erf256;
using vck::cpu::turbo::mish256;
using vck::cpu::turbo::sin256;

namespace {

class Team {
 public:
  Team(int n, const int* cpus) : n_(n), sense_local_(n, 0) {
    for (int i = 0; i < n; ++i) th_.emplace_back([this, i, cpu = cpus ? cpus[i] : -1] { loop(i, cpu); });
  }
  ~Team() {
    { std::lock_guard<std::mutex> g(m_); quit_ = true; ++gen_; }
    cv_.notify_all();
    for (auto& t : th_) t.join();
  }
  int size() const { return n_; }
  void run(const std::function<void(int)>& job) {
    std::unique_lock<std::mutex> g(m_);
    job_ = &job; left_ = n_; ++gen_;
    cv_.notify_all();
    done_cv_.wait(g, [this] { return left_ == 0; });
    job_ = nullptr;
    int used = 0;  // reset the cursors this job used (workers are idle now)
    for (auto& ph : phase_) { used = std::max(used, ph.v); ph.v = 0; }
    for (int i = 0; i < used; ++i) cur_[i].v.store(0, std::memory_order_relaxed);
  }
  // Dynamic self-scheduling: hands out the next chunk [b, e) of [0, total). The cores are not equal (SM8750: a prime
  // core does ~2.5x the FP32 work of a cluster-0 core), so equal static shares left the prime cores idle. Each work
  // loop of a job has its own cursor (per-thread loop counter); every thread calls grab() until it returns false.
  // Which thread computes an item never changes its arithmetic, so outputs are identical to the static split.
  bool grab(int tid, int total, int& b, int& e) {
    int& ph = phase_[tid].v;
    if (ph >= kCursors) std::abort();
    const int chunk = std::max(1, total / (n_ * 8));
    b = cur_[ph].v.fetch_add(chunk, std::memory_order_relaxed);
    if (b >= total) { ++ph; return false; }
    e = std::min(total, b + chunk);
    return true;
  }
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
      { std::unique_lock<std::mutex> g(m_); cv_.wait(g, [&] { return gen_ != seen; }); seen = gen_; if (quit_) return; job = job_; }
      (*job)(tid);
      { std::lock_guard<std::mutex> g(m_); if (--left_ == 0) done_cv_.notify_one(); }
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
  std::atomic<int> count_{0}, sense_{0};
  std::vector<int> sense_local_;
  static constexpr int kCursors = 16;
  struct alignas(64) Cur { std::atomic<int> v{0}; };
  struct alignas(64) Ph { int v = 0; };
  Cur cur_[kCursors];
  std::vector<Ph> phase_ = std::vector<Ph>(n_);
};


float* alloc_floats(size_t n) {
  // Huge pages only where a weight fills them: sized to the 4 KiB page, not rounded up to 2 MiB (most conv weights
  // are 0.1-1.6 MiB; with THP=always the rounded tail cost a whole 2 MiB page each).
  const size_t bytes = ((n * sizeof(float)) + 4095) & ~size_t(4095);
  void* p = nullptr;
  if (posix_memalign(&p, bytes >= (2u << 20) ? (2u << 20) : 64, bytes) != 0) return nullptr;
  mm_advise_huge(p, bytes, bytes >= (2u << 20));
  return static_cast<float*>(p);
}

// torch.nn.Mish: x * tanh(softplus(x)), softplus with threshold 20.
inline float mish(float x) {
  const float sp = x > 20.0f ? x : std::log1p(std::exp(x));
  return x * std::tanh(sp);
}
// exact (erf) GELU, F.gelu(approximate="none")
inline float gelu_erf(float x) { return 0.5f * x * (1.0f + std::erf(x * 0.70710678118654752440f)); }

void layer_norm_row(const float* x, const float* w, const float* b, int C, float* y) {
  double s = 0.0;
  for (int i = 0; i < C; ++i) s += x[i];
  const double mean = s / C;
  double v = 0.0;
  for (int i = 0; i < C; ++i) { const double t = x[i] - mean; v += t * t; }
  const float rstd = static_cast<float>(1.0 / std::sqrt(v / C + 1e-5));
  const float m = static_cast<float>(mean);
  for (int i = 0; i < C; ++i) y[i] = (x[i] - m) * rstd * w[i] + b[i];
}

}  // namespace

struct vcr_lin {  // packed linear: y = x W^T + b, K inputs, N outputs; FP32 panels (P) or Q8_0 panels (Q + S)
  float* P = nullptr;
  int8_t* Q = nullptr;
  uint16_t* S = nullptr;
  float* W = nullptr;  // Apple + Accelerate: row-major [N][K] FP32 for cblas_sgemm
  std::vector<float> b;
  int K = 0, N = 0, np = 0;
  bool has_bias = false;
};

struct vcr {
  Team* team;
  std::vector<std::vector<float>> scratch;  // per-thread
  bool bf16 = false;  // approximation (vcr_set_bf16): linears on BF16 BFMMLA, FP32 accumulate
  std::vector<uint16_t> abuf;  // BF16 activations of the current linear
  std::vector<float> gemm_out, col;  // Accelerate path: product output, im2col
};

#if defined(__APPLE__)
namespace {
constexpr int kAccelRows = 16;
// shortcut: env switch for same-binary A/B (MM_TURBO_NO_ACCELERATE=1 = NEON panels only); drop once the A/B is done.
const bool kAccel = std::getenv("MM_TURBO_NO_ACCELERATE") == nullptr;
float* grow(std::vector<float>& v, size_t n) {
  if (v.size() < n) v.resize(n);
  return v.data();
}
float* raw_rows(const float* W, int N, int K) {
  if (!kAccel) return nullptr;
  auto* w = static_cast<float*>(std::malloc(sizeof(float) * static_cast<size_t>(N) * K));
  if (w) std::memcpy(w, W, sizeof(float) * static_cast<size_t>(N) * K);
  return w;
}
}  // namespace
#endif

#if defined(__aarch64__)
namespace {
// ---- Optional approximation (vcr_set_bf16, aarch64 with BF16): linears on BFMMLA with FP32 accumulation. Activations
// and weights are rounded to BF16 (8-bit mantissa, ~2e-3 relative per product); NOT bit-identical to the FP32 path.
// A: activation rows packed [row pair][K/4][2 rows][4 k]; B: one 8-column half of a panel [K/4][4 col pairs][2][4].
__attribute__((target("bf16"))) void bf16_pack_a(const float* X, int T, int K, int ldx, uint16_t* A, int r0, int r1) {
  for (int r = r0; r < r1; r += 2) {
    const float* x0 = X + static_cast<size_t>(r) * ldx;
    const float* x1 = r + 1 < T ? x0 + ldx : x0;
    uint16_t* d = A + static_cast<size_t>(r / 2) * K * 2;
    for (int k = 0; k < K; k += 4)
      vst1q_bf16(reinterpret_cast<bfloat16_t*>(d + k * 2), vcvtq_high_bf16_f32(vcvtq_low_bf16_f32(vld1q_f32(x0 + k)), vld1q_f32(x1 + k)));
  }
}
// FP32 panel [K][16] -> two BF16 halves (columns 0-7, 8-15), each [K/4][4 pairs][2 cols][4 k]
__attribute__((target("bf16"))) void bf16_pack_b(const float* P, int K, uint16_t* B) {
  for (int h = 0; h < 2; ++h)
    for (int k = 0; k < K; k += 4)
      for (int c = 0; c < 8; ++c) {
        const float v[4] = {P[(k + 0) * kNR + h * 8 + c], P[(k + 1) * kNR + h * 8 + c], P[(k + 2) * kNR + h * 8 + c], P[(k + 3) * kNR + h * 8 + c]};
        vst1_bf16(reinterpret_cast<bfloat16_t*>(B + static_cast<size_t>(h) * K * 8 + (static_cast<size_t>(k / 4) * 8 + c) * 4), vcvt_bf16_f32(vld1q_f32(v)));
      }
}
// 12 rows x 8 columns: 6 row pairs x 4 column pairs of 2x2 FP32 accumulators; out row stride ldo
__attribute__((target("bf16"))) void bf16_tile12x8(const uint16_t* A, const uint16_t* B, int K4, int mr, float* out, int ldo) {
  float32x4_t c[6][4];
  for (auto& rr : c) for (auto& v : rr) v = vdupq_n_f32(0);
  for (int k = 0; k < K4; ++k) {
    const bfloat16_t* b = reinterpret_cast<const bfloat16_t*>(B) + static_cast<size_t>(k) * 32;
    const bfloat16x8_t b0 = vld1q_bf16(b), b1 = vld1q_bf16(b + 8), b2 = vld1q_bf16(b + 16), b3 = vld1q_bf16(b + 24);
#define MM_BF16_ROW(i)                                                                                         \
  {                                                                                                            \
    const bfloat16x8_t a = vld1q_bf16(reinterpret_cast<const bfloat16_t*>(A) + (static_cast<size_t>(i) * K4 + k) * 8); \
    c[i][0] = vbfmmlaq_f32(c[i][0], a, b0); c[i][1] = vbfmmlaq_f32(c[i][1], a, b1);                             \
    c[i][2] = vbfmmlaq_f32(c[i][2], a, b2); c[i][3] = vbfmmlaq_f32(c[i][3], a, b3);                             \
  }
    MM_BF16_ROW(0) MM_BF16_ROW(1) MM_BF16_ROW(2) MM_BF16_ROW(3) MM_BF16_ROW(4) MM_BF16_ROW(5)
#undef MM_BF16_ROW
  }
  for (int i = 0; i < 6; ++i)
    for (int h = 0; h < 2 && 2 * i + h < mr; ++h) {
      const float64x2_t p0 = vreinterpretq_f64_f32(c[i][0]), p1 = vreinterpretq_f64_f32(c[i][1]);
      const float64x2_t p2 = vreinterpretq_f64_f32(c[i][2]), p3 = vreinterpretq_f64_f32(c[i][3]);
      float* o = out + static_cast<size_t>(2 * i + h) * ldo;
      vst1q_f32(o, vreinterpretq_f32_f64(h ? vzip2q_f64(p0, p1) : vzip1q_f64(p0, p1)));
      vst1q_f32(o + 4, vreinterpretq_f32_f64(h ? vzip2q_f64(p2, p3) : vzip1q_f64(p2, p3)));
    }
}
template <class Epi>
void linear_bf16(vcr* r, const vcr_lin* L, const float* X, int T, int ldx, Epi&& epilogue) {
  const int K = L->K, K4 = K / 4, nrt = (T + 11) / 12;
  constexpr int kG = 8;  // row tiles per item: the panel is converted to BF16 once per 96 rows
  const int ngroup = (nrt + kG - 1) / kG, items = L->np * ngroup;
  const size_t ps = static_cast<size_t>(K) * kNR;
  if (r->abuf.size() < static_cast<size_t>(nrt) * 6 * K * 2) r->abuf.resize(static_cast<size_t>(nrt) * 6 * K * 2);
  uint16_t* A = r->abuf.data();
  r->team->run([&](int tid) {
    for (int b, e; r->team->grab(tid, (T + 1) / 2, b, e);) bf16_pack_a(X, T, K, ldx, A, 2 * b, std::min(T, 2 * e));
    r->team->barrier(tid);
    thread_local std::vector<float> wbuf;
    thread_local std::vector<uint16_t> bbuf;
    if (wbuf.size() < ps) wbuf.resize(ps);
    if (bbuf.size() < ps) bbuf.resize(ps);
    int have = -1;
    for (int b, e; r->team->grab(tid, items, b, e);)
      for (int w = b; w < e; ++w) {
        const int p = w / ngroup, g = w % ngroup;
        if (have != p) {
          const float* panel = L->P + p * ps;
          if (L->Q) {
            vck::cpu::turbo::dequant_q8_panel(L->Q + p * ps, L->S + static_cast<size_t>(p) * (K / 32) * kNR, K, wbuf.data());
            panel = wbuf.data();
          }
          bf16_pack_b(panel, K, bbuf.data());
          have = p;
        }
        for (int t = g * kG; t < std::min(nrt, (g + 1) * kG); ++t) {
          const int m0 = t * 12, mr = std::min(12, T - m0);
          float out[12 * kNR];
          const uint16_t* At = A + static_cast<size_t>(t) * 6 * K * 2;
          bf16_tile12x8(At, bbuf.data(), K4, mr, out, kNR);
          bf16_tile12x8(At, bbuf.data() + static_cast<size_t>(K) * 8, K4, mr, out + 8, kNR);
          epilogue(p, m0, std::min(6, mr), out);
          if (mr > 6) epilogue(p, m0 + 6, mr - 6, out + 6 * kNR);
        }
      }
  });
}
// Same approximation for the estimator self-attention (vcr_attention, D = 64): S = Q K^T and O = P V on BFMMLA
// (12 query rows per item), softmax in FP32 exactly as the FP32 path.
__attribute__((target("bf16"))) void bf16_pack_rows(const float* X, int rows, int K, int ldx, float scale, uint16_t* A) {
  for (int r = 0; r < rows; r += 2) {  // [row pair][K/4][2][4]; odd tail duplicates the last row
    const float* x0 = X + static_cast<size_t>(r) * ldx;
    const float* x1 = r + 1 < rows ? x0 + ldx : x0;
    uint16_t* d = A + static_cast<size_t>(r / 2) * K * 2;
    const float32x4_t sc = vdupq_n_f32(scale);
    for (int k = 0; k < K; k += 4)
      vst1q_bf16(reinterpret_cast<bfloat16_t*>(d + k * 2),
                 vcvtq_high_bf16_f32(vcvtq_low_bf16_f32(vmulq_f32(vld1q_f32(x0 + k), sc)), vmulq_f32(vld1q_f32(x1 + k), sc)));
  }
}
// columns c0..c0+7 of a [K][ldb] row-major matrix (rows >= K_valid are zero) -> [K/4][4 pairs][2][4]
__attribute__((target("bf16"))) void bf16_pack_cols(const float* Bm, size_t ldb, int K, int K_valid, uint16_t* d) {
  for (int k = 0; k < K; k += 4)
    for (int c = 0; c < 8; ++c) {
      float v[4];
      for (int j = 0; j < 4; ++j) v[j] = k + j < K_valid ? Bm[static_cast<size_t>(k + j) * ldb + c] : 0.0f;
      vst1_bf16(reinterpret_cast<bfloat16_t*>(d + (static_cast<size_t>(k / 4) * 8 + c) * 4), vcvt_bf16_f32(vld1q_f32(v)));
    }
}
// keys kb*8..kb*8+7 (rows of K, stride ld; t >= T zero) as the 8 columns of K^T -> [64/4][4 pairs][2][4]
__attribute__((target("bf16"))) void bf16_pack_keys(const float* K0, size_t ld, int T, int kb, uint16_t* d) {
  for (int k = 0; k < 64; k += 4)
    for (int c = 0; c < 8; ++c) {
      const int t = kb * 8 + c;
      const float32x4_t v = t < T ? vld1q_f32(K0 + static_cast<size_t>(t) * ld + k) : vdupq_n_f32(0);
      vst1_bf16(reinterpret_cast<bfloat16_t*>(d + (static_cast<size_t>(k / 4) * 8 + c) * 4), vcvt_bf16_f32(v));
    }
}
int attention_bf16(vcr* r, const float* QKV, int T, int H, float* O) {
  constexpr int D = 64;
  const int HD = H * D, ld = 3 * HD, Tp = (T + 15) / 16 * 16, nkb = Tp / 8, nq = (T + 11) / 12;
  // Kb[h][key block of 8][D/4][32] (keys are the columns of S), Vb[h][dim block of 8][Tp/4][32]
  std::vector<uint16_t> Kb(static_cast<size_t>(H) * nkb * D * 8), Vb(static_cast<size_t>(H) * 8 * Tp * 8);
  r->team->run([&](int tid) {
    for (int b, e; r->team->grab(tid, H * nkb, b, e);)
      for (int w = b; w < e; ++w) {
        const int h = w / nkb, kb = w % nkb;
        bf16_pack_keys(QKV + HD + h * D, ld, T, kb, &Kb[(static_cast<size_t>(h) * nkb + kb) * D * 8]);
      }
    for (int b, e; r->team->grab(tid, H * 8, b, e);)
      for (int w = b; w < e; ++w) {
        const int h = w / 8, cb = w % 8;
        bf16_pack_cols(QKV + 2 * HD + h * D + cb * 8, ld, Tp, T, &Vb[(static_cast<size_t>(h) * 8 + cb) * Tp * 8]);
      }
    r->team->barrier(tid);
    thread_local std::vector<float> S;
    thread_local std::vector<uint16_t> Aq, Ap;
    if (S.size() < static_cast<size_t>(12) * Tp) S.resize(static_cast<size_t>(12) * Tp);
    if (Ap.size() < static_cast<size_t>(12) * Tp) Ap.resize(static_cast<size_t>(12) * Tp);
    if (Aq.size() < static_cast<size_t>(12) * D) Aq.resize(static_cast<size_t>(12) * D);
    for (int b, e; r->team->grab(tid, H * nq, b, e);)
      for (int w = b; w < e; ++w) {
        const int h = w / nq, m0 = (w % nq) * 12, mr = std::min(12, T - m0);
        bf16_pack_rows(QKV + static_cast<size_t>(m0) * ld + h * D, mr, D, ld, 0.125f, Aq.data());  // 1/sqrt(64) is exact
        for (int kb = 0; kb < nkb; ++kb)
          bf16_tile12x8(Aq.data(), &Kb[(static_cast<size_t>(h) * nkb + kb) * D * 8], D / 4, mr, S.data() + kb * 8, Tp);
        for (int i = 0; i < mr; ++i) {  // softmax, as the FP32 path
          float* s = &S[static_cast<size_t>(i) * Tp];
          for (int t = T; t < Tp; ++t) s[t] = -std::numeric_limits<float>::infinity();
          __m256 vm = _mm256_set1_ps(-std::numeric_limits<float>::infinity());
          for (int t = 0; t < Tp; t += 8) vm = _mm256_max_ps(vm, _mm256_loadu_ps(s + t));
          float mm[8];
          _mm256_storeu_ps(mm, vm);
          float mx = mm[0];
          for (int k = 1; k < 8; ++k) mx = std::max(mx, mm[k]);
          const __m256 vmx = _mm256_set1_ps(mx);
          __m256 vs = _mm256_setzero_ps();
          for (int t = 0; t < Tp; t += 8) {
            const __m256 ev = exp256(_mm256_sub_ps(_mm256_loadu_ps(s + t), vmx));
            _mm256_storeu_ps(s + t, ev);
            vs = _mm256_add_ps(vs, ev);
          }
          float ss[8];
          _mm256_storeu_ps(ss, vs);
          double sum = 0.0;
          for (int k = 0; k < 8; ++k) sum += ss[k];
          const __m256 inv = _mm256_set1_ps(static_cast<float>(1.0 / sum));
          for (int t = 0; t < Tp; t += 8) _mm256_storeu_ps(s + t, _mm256_mul_ps(_mm256_loadu_ps(s + t), inv));
          for (int t = T; t < Tp; ++t) s[t] = 0.0f;
        }
        bf16_pack_rows(S.data(), mr, Tp, Tp, 1.0f, Ap.data());
        float out[12 * D];
        for (int cb = 0; cb < 8; ++cb)
          bf16_tile12x8(Ap.data(), &Vb[(static_cast<size_t>(h) * 8 + cb) * Tp * 8], Tp / 4, mr, out + cb * 8, D);
        for (int i = 0; i < mr; ++i) std::memcpy(O + static_cast<size_t>(m0 + i) * HD + h * D, out + i * D, sizeof(float) * D);
      }
  });
  return 0;
}
}  // namespace
#endif

extern "C" {

int vcr_threads(const vcr* r) { return r->team->size(); }
int vcr_set_bf16(vcr* r, int on) {
#if defined(__aarch64__) && defined(__linux__)
  if (on && !(getauxval(AT_HWCAP2) & HWCAP2_BF16)) return -1;
  r->bf16 = on != 0;
  return 0;
#elif defined(__aarch64__) && defined(__APPLE__)
  int bf = 0;
  size_t sz = sizeof(bf);
  if (on && (sysctlbyname("hw.optional.arm.FEAT_BF16", &bf, &sz, nullptr, 0) != 0 || !bf)) return -1;
  r->bf16 = on != 0;
  return 0;
#else
  return on ? -1 : 0;
#endif
}
int vcr_parallel_for(vcr* r, int n, void (*fn)(void* ctx, int b, int e, int tid), void* ctx) {
  r->team->run([&](int tid) {
    for (int b, e; r->team->grab(tid, n, b, e);) fn(ctx, b, e, tid);
  });
  return 0;
}
int vcr_lin_n(const vcr_lin* L) { return L->N; }
int vcr_lin_k(const vcr_lin* L) { return L->K; }

vcr* vcr_create(int n_threads, const int* cpus) {
  auto* r = new vcr();
  r->team = new Team(n_threads, cpus);
  r->scratch.assign(n_threads, std::vector<float>(1 << 16));
  return r;
}
void vcr_destroy(vcr* r) { if (r) { delete r->team; delete r; } }

// W given as torch Linear [N][K] (or a conv weight reshaped to [N][K]).
vcr_lin* vcr_lin_create(const float* W, const float* b, int N, int K) {
  auto* L = new vcr_lin();
  L->K = K; L->N = N; L->np = (N + kNR - 1) / kNR;
  L->P = alloc_floats(static_cast<size_t>(L->np) * K * kNR);
  pack_nk(W, N, K, L->P);
  L->b.assign(static_cast<size_t>(L->np) * kNR, 0.0f);
  if (b) { std::memcpy(L->b.data(), b, sizeof(float) * N); L->has_bias = true; }
#if defined(__APPLE__)
  L->W = raw_rows(W, N, K);
#endif
  return L;
}
// W given as GGUF Q8_0 blocks [N][K] (row n = output n, {f16 d; int8 q[32]} along K), kept Q8_0 (1.0625 B/weight):
// vcr_linear dequantises one panel at a time into an L1/L2 buffer, so outputs equal the FP32 lin on the dequantised W.
vcr_lin* vcr_lin_create_q8(const uint8_t* W, const float* b, int N, int K) {
  if (K % 32) return nullptr;
  auto* L = new vcr_lin();
  L->K = K; L->N = N; L->np = (N + kNR - 1) / kNR;
  const size_t nq = static_cast<size_t>(L->np) * K * kNR, ns = static_cast<size_t>(L->np) * (K / 32) * kNR;
  // one 64-byte-aligned block, no huge pages: these matrices are 0.02-1.6 MB, and a 2 MiB THP per allocation would
  // cost more RSS than the weights themselves
  if (posix_memalign(reinterpret_cast<void**>(&L->Q), 64, nq + ns * 2 + 64) != 0) { delete L; return nullptr; }
  L->S = reinterpret_cast<uint16_t*>(L->Q + ((nq + 63) & ~size_t(63)));
  vck::cpu::turbo::pack_q8_nk(W, N, K, L->Q, L->S);
  L->b.assign(static_cast<size_t>(L->np) * kNR, 0.0f);
  if (b) { std::memcpy(L->b.data(), b, sizeof(float) * N); L->has_bias = true; }
#if defined(__APPLE__)
  if (kAccel && (L->W = static_cast<float*>(std::malloc(sizeof(float) * static_cast<size_t>(N) * K)))) {
    for (size_t blk = 0, nb = static_cast<size_t>(N) * K / 32; blk < nb; ++blk) {  // exact d * q, as turbo_gguf::dequant
      const uint8_t* q = W + blk * 34;
      __fp16 d;
      std::memcpy(&d, q, 2);
      for (int i = 0; i < 32; ++i) L->W[blk * 32 + i] = static_cast<float>(d) * static_cast<int8_t>(q[2 + i]);
    }
  }
#endif
  return L;
}
void vcr_lin_destroy(vcr_lin* L) { if (L) { free(L->P); free(L->Q); free(L->W); delete L; } }  // S lives in Q's block

// Y[T][N] = act(X[T][K] W^T + b) (+ R[T][N] if R) ; act: 0 none, 1 gelu(erf), 2 mish
// Rows of X have stride ldx, Y/R stride ldy. Y may alias R (in-place residual).
int vcr_linear(vcr* r, const vcr_lin* L, const float* X, int T, int ldx, float* Y, int ldy, const float* R, int act) {
  const int ntile = (T + 5) / 6;
  const size_t ps = static_cast<size_t>(L->K) * kNR;
  // Q8_0 weights: items are (panel, group of up to 16 row tiles); each item dequantises its panel once (exact d*q)
  // into a per-thread aligned buffer and runs the same FP32 6x16 tiles on it, so results match the FP32 lin bit for bit.
  constexpr int kGroup = 16;
  const int ngroup = (ntile + kGroup - 1) / kGroup;
  const int items = L->Q ? L->np * ngroup : ntile * L->np;
  // y rows m0..m0+mr-1, columns of panel p, from out[i * kNR + j] (+ bias, activation, residual)
  auto epilogue = [&](int p, int m0, int mr, const float* out) {
    const int c0 = p * kNR, cn = std::min(kNR, L->N - c0);
    const __m256 b0 = _mm256_loadu_ps(&L->b[c0]), b1 = _mm256_loadu_ps(&L->b[c0 + 8]);
    for (int i = 0; i < mr; ++i) {
      float* y = Y + static_cast<size_t>(m0 + i) * ldy + c0;
      const float* rr = R ? R + static_cast<size_t>(m0 + i) * ldy + c0 : nullptr;
      __m256 v0 = _mm256_add_ps(_mm256_loadu_ps(out + i * kNR), b0);
      __m256 v1 = _mm256_add_ps(_mm256_loadu_ps(out + i * kNR + 8), b1);
      if (act == 1) { v0 = gelu_erf256(v0); v1 = gelu_erf256(v1); }
      else if (act == 2) { v0 = mish256(v0); v1 = mish256(v1); }
      else if (act == 3) {  // SiLU: x / (1 + exp(-x))
        const __m256 one = _mm256_set1_ps(1.0f), z = _mm256_setzero_ps();
        v0 = _mm256_div_ps(v0, _mm256_add_ps(one, exp256(_mm256_sub_ps(z, v0))));
        v1 = _mm256_div_ps(v1, _mm256_add_ps(one, exp256(_mm256_sub_ps(z, v1))));
      } else if (act == 4) {  // leaky_relu(0.01)
        const __m256 sl = _mm256_set1_ps(0.01f), z = _mm256_setzero_ps();
        v0 = _mm256_blendv_ps(v0, _mm256_mul_ps(v0, sl), _mm256_cmp_ps(v0, z, _CMP_LT_OQ));
        v1 = _mm256_blendv_ps(v1, _mm256_mul_ps(v1, sl), _mm256_cmp_ps(v1, z, _CMP_LT_OQ));
      } else if (act == 5) {  // ELU(alpha=1): x > 0 ? x : expm1(x)
        float tv[kNR];
        _mm256_storeu_ps(tv, v0);
        _mm256_storeu_ps(tv + 8, v1);
        for (int q = 0; q < kNR; ++q) tv[q] = tv[q] > 0.0f ? tv[q] : std::expm1(tv[q]);
        v0 = _mm256_loadu_ps(tv);
        v1 = _mm256_loadu_ps(tv + 8);
      }
      if (cn == kNR) {
        if (rr) { v0 = _mm256_add_ps(v0, _mm256_loadu_ps(rr)); v1 = _mm256_add_ps(v1, _mm256_loadu_ps(rr + 8)); }
        _mm256_storeu_ps(y, v0);
        _mm256_storeu_ps(y + 8, v1);
      } else {
        float tmpv[kNR];
        _mm256_storeu_ps(tmpv, v0);
        _mm256_storeu_ps(tmpv + 8, v1);
        for (int j = 0; j < cn; ++j) y[j] = rr ? tmpv[j] + rr[j] : tmpv[j];
      }
    }
  };
#if defined(__APPLE__)
  if (!r->bf16 && L->W && T >= kAccelRows) {  // Accelerate product, then the same epilogue on 6-row x 16-column blocks
    float* o = grow(r->gemm_out, static_cast<size_t>(T) * L->N + kNR);  // + kNR: the last block reads 16 floats
    cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasTrans, T, L->N, L->K, 1.0f, X, ldx, L->W, L->K, 0.0f, o, L->N);
    r->team->run([&](int tid) {
      float blk[6 * kNR];
      for (int b, e; r->team->grab(tid, ntile * L->np, b, e);)
        for (int w = b; w < e; ++w) {
          const int p = w % L->np, m0 = (w / L->np) * 6, mr = std::min(6, T - m0);
          for (int i = 0; i < mr; ++i) std::memcpy(blk + i * kNR, o + static_cast<size_t>(m0 + i) * L->N + p * kNR, sizeof(float) * kNR);
          epilogue(p, m0, mr, blk);
        }
    });
    return 0;
  }
#endif
#if defined(__aarch64__)
  if (r->bf16 && L->K % 4 == 0) return linear_bf16(r, L, X, T, ldx, epilogue), 0;
#endif
  r->team->run([&](int tid) {
    thread_local float* wbuf = nullptr;
    thread_local size_t wcap = 0;
    int have = -1;  // panel currently dequantised in wbuf
    for (int b, e; r->team->grab(tid, items, b, e);)
    for (int w = b; w < e; ++w) {
      int p, t0, t1;
      if (L->Q) {
        p = w / ngroup;
        t0 = (w % ngroup) * kGroup;
        t1 = std::min(ntile, t0 + kGroup);
        if (have != p) {
          if (wcap < ps) {
            free(wbuf);
            if (posix_memalign(reinterpret_cast<void**>(&wbuf), 64, ps * sizeof(float)) != 0) std::abort();
            wcap = ps;
          }
          vck::cpu::turbo::dequant_q8_panel(L->Q + p * ps, L->S + static_cast<size_t>(p) * (L->K / 32) * kNR, L->K, wbuf);
          have = p;
        }
      } else {
        p = w % L->np;  // panel-fastest: neighbours share X rows
        t0 = w / L->np;
        t1 = t0 + 1;
      }
      const float* panel = L->Q ? wbuf : L->P + p * ps;
      for (int tile = t0; tile < t1; ++tile) {
      const int m0 = tile * 6, mr = std::min(6, T - m0);
      float out[6 * kNR];
      gemm_tile6(panel, X + static_cast<size_t>(m0) * ldx, ldx, L->K, mr, out, kNR);
      epilogue(p, m0, mr, out);
      }
    }
  });
  return 0;
}

// Causal im2col for Conv1d(k, dilation 1, left pad k-1): col[t][k*C + c] = x[t-(K-1)+k][c].
int vcr_im2col_causal(vcr* r, const float* X, int T, int C, int ksz, float* col) {
  r->team->run([&](int tid) {
    for (int b, e; r->team->grab(tid, T, b, e);)
    for (int t = b; t < e; ++t)
      for (int k = 0; k < ksz; ++k) {
        const int s = t - (ksz - 1) + k;
        float* dst = col + static_cast<size_t>(t) * ksz * C + static_cast<size_t>(k) * C;
        if (s < 0) std::memset(dst, 0, sizeof(float) * C);
        else std::memcpy(dst, X + static_cast<size_t>(s) * C, sizeof(float) * C);
      }
  });
  return 0;
}

// Y[t] = act(LN(X[t]) ) (+ add_vec) ; act 0 none, 2 mish. In-place allowed.
int vcr_layernorm(vcr* r, const float* X, int T, int C, const float* w, const float* b, float* Y, int act,
                  const float* add_vec) {
  r->team->run([&](int tid) {
    for (int s, e; r->team->grab(tid, T, s, e);)
    for (int t = s; t < e; ++t) {
      float* y = Y + static_cast<size_t>(t) * C;
      layer_norm_row(X + static_cast<size_t>(t) * C, w, b, C, y);
      int c = 0;
      for (; c + 8 <= C; c += 8) {
        __m256 v = _mm256_loadu_ps(y + c);
        if (act == 2) v = mish256(v);
        if (add_vec) v = _mm256_add_ps(v, _mm256_loadu_ps(add_vec + c));
        _mm256_storeu_ps(y + c, v);
      }
      for (; c < C; ++c) {
        float v = y[c];
        if (act == 2) v = mish(v);
        if (add_vec) v = v + add_vec[c];
        y[c] = v;
      }
    }
  });
  return 0;
}

// Multi-head self-attention without mask (B=1, all frames valid).
// QKV [T][3*H*D] (q | k | v), out [T][H*D]. scale = 1/sqrt(D). D must be 64.
int vcr_attention(vcr* r, const float* QKV, int T, int H, int D, float* O) {
  if (D != 64) return -1;
#if defined(__aarch64__)
  if (r->bf16) return attention_bf16(r, QKV, T, H, O);
#endif
  const int HD = H * D, ld = 3 * HD;
#if defined(__APPLE__)
  if (kAccel && T >= kAccelRows) {
    // Each team thread takes (head, 128 query rows): S tile = Q K^T / 8 on Accelerate, softmax while the tile is in
    // that core's cache, O rows = S V, then 1/sum on the 64-wide output rows. No T x T score matrix goes through
    // memory, and several clusters' matrix units work at once (attbench on R3: 67.5 -> 42 ms per estimator pass).
    constexpr int RB = 128;
    const int nb = (T + RB - 1) / RB;
    r->team->run([&](int tid) {
      float* tile = grow(r->scratch[tid], static_cast<size_t>(RB) * T + RB);
      float* inv = tile + static_cast<size_t>(RB) * T;
      for (int b, e; r->team->grab(tid, H * nb, b, e);)
        for (int it = b; it < e; ++it) {
          const int h = it / nb, r0 = (it % nb) * RB, m = std::min(RB, T - r0);
          cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasTrans, m, T, D, 0.125f, QKV + static_cast<size_t>(r0) * ld + h * D,
                      ld, QKV + HD + h * D, ld, 0.0f, tile, T);
          for (int i = 0; i < m; ++i) {  // softmax on vDSP / vForce (native NEON)
            float* s = tile + static_cast<size_t>(i) * T;
            float mx, sum;
            vDSP_maxv(s, 1, &mx, T);
            const float neg = -mx;
            vDSP_vsadd(s, 1, &neg, s, 1, T);
            vvexpf(s, s, &T);
            vDSP_sve(s, 1, &sum, T);
            inv[i] = 1.0f / sum;
          }
          float* o = O + static_cast<size_t>(r0) * HD + h * D;
          cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasNoTrans, m, D, T, 1.0f, tile, T, QKV + 2 * HD + h * D, ld, 0.0f,
                      o, HD);
          for (int i = 0; i < m; ++i) vDSP_vsmul(o + static_cast<size_t>(i) * HD, 1, inv + i, o + static_cast<size_t>(i) * HD, 1, D);
        }
    });
    return 0;
  }
#endif
  const int npk = (T + kNR - 1) / kNR;  // key panels
  const int Tp = npk * kNR;
  // pack K^T panels and V panels per head: Kp[h][npk][64][16], Vp[h][4][Tp][16]
  // Panels are read with aligned AVX loads: allocate 64-byte aligned.
  struct Al { float* p = nullptr; explicit Al(size_t n) { if (posix_memalign(reinterpret_cast<void**>(&p), 64, n * sizeof(float))) p = nullptr; }
              ~Al() { free(p); } float& operator[](size_t i) { return p[i]; } };
  Al Kp(static_cast<size_t>(H) * npk * D * kNR), Vp(static_cast<size_t>(H) * 4 * Tp * kNR);
  if (!Kp.p || !Vp.p) return -2;
  r->team->run([&](int tid) {
    for (int b, e; r->team->grab(tid, H * npk, b, e);)
    for (int w = b; w < e; ++w) {
      const int h = w / npk, p = w % npk;
      float* dst = &Kp[(static_cast<size_t>(h) * npk + p) * D * kNR];
      for (int k = 0; k < D; ++k)
        for (int j = 0; j < kNR; ++j) {
          const int t = p * kNR + j;
          dst[k * kNR + j] = t < T ? QKV[static_cast<size_t>(t) * ld + HD + h * D + k] : 0.0f;
        }
    }
    for (int b, e; r->team->grab(tid, H * 4, b, e);)
    for (int w = b; w < e; ++w) {
      const int h = w / 4, p = w % 4;
      float* dst = &Vp[(static_cast<size_t>(h) * 4 + p) * Tp * kNR];
      for (int t = 0; t < Tp; ++t)
        for (int j = 0; j < kNR; ++j)
          dst[static_cast<size_t>(t) * kNR + j] = t < T ? QKV[static_cast<size_t>(t) * ld + 2 * HD + h * D + p * kNR + j] : 0.0f;
    }
    r->team->barrier(tid);
    const int nq = (T + 5) / 6;
    std::vector<float>& S = r->scratch[tid];
    if (S.size() < static_cast<size_t>(6) * Tp) S.resize(static_cast<size_t>(6) * Tp);
    for (int b, e; r->team->grab(tid, H * nq, b, e);)
    for (int w = b; w < e; ++w) {
      const int h = w / nq, qt = w % nq;
      const int m0 = qt * 6, mr = std::min(6, T - m0);
      const float* Q = QKV + static_cast<size_t>(m0) * ld + h * D;
      // S[6][Tp] = Q K^T
      for (int p = 0; p < npk; ++p) {
        float out[6 * kNR];
        gemm_tile6(&Kp[(static_cast<size_t>(h) * npk + p) * D * kNR], Q, ld, D, mr, out, kNR);
        for (int i = 0; i < mr; ++i)
          for (int j = 0; j < kNR; ++j) S[static_cast<size_t>(i) * Tp + p * kNR + j] = out[i * kNR + j] * 0.125f;
      }
      for (int i = 0; i < mr; ++i) {
        float* s = &S[static_cast<size_t>(i) * Tp];
        // padded keys (t >= T) carry score 0 from the zero K panels: mask them to -inf
        for (int t = T; t < Tp; ++t) s[t] = -std::numeric_limits<float>::infinity();
        __m256 vm = _mm256_set1_ps(-std::numeric_limits<float>::infinity());
        for (int t = 0; t < Tp; t += 8) vm = _mm256_max_ps(vm, _mm256_loadu_ps(s + t));
        float mm[8];
        _mm256_storeu_ps(mm, vm);
        float mx = mm[0];
        for (int k = 1; k < 8; ++k) mx = std::max(mx, mm[k]);
        const __m256 vmx = _mm256_set1_ps(mx);
        __m256 vs = _mm256_setzero_ps();
        for (int t = 0; t < Tp; t += 8) {
          const __m256 e = exp256(_mm256_sub_ps(_mm256_loadu_ps(s + t), vmx));
          _mm256_storeu_ps(s + t, e);
          vs = _mm256_add_ps(vs, e);
        }
        float ss[8];
        _mm256_storeu_ps(ss, vs);
        double sum = 0.0;
        for (int k = 0; k < 8; ++k) sum += ss[k];
        const __m256 inv = _mm256_set1_ps(static_cast<float>(1.0 / sum));
        for (int t = 0; t < Tp; t += 8) _mm256_storeu_ps(s + t, _mm256_mul_ps(_mm256_loadu_ps(s + t), inv));
        for (int t = T; t < Tp; ++t) s[t] = 0.0f;
      }
      // O[6][64] = P V
      for (int p = 0; p < 4; ++p) {
        float out[6 * kNR];
        gemm_tile6(&Vp[(static_cast<size_t>(h) * 4 + p) * Tp * kNR], S.data(), Tp, Tp, mr, out, kNR);
        for (int i = 0; i < mr; ++i)
          std::memcpy(O + static_cast<size_t>(m0 + i) * HD + h * D + p * kNR, out + i * kNR, sizeof(float) * kNR);
      }
    }
  });
  return 0;
}

}  // extern "C"

// ---------------- HiFT (vocoder) ops ----------------
namespace {
// 6-row x 16-col conv tile: rows are output positions m0..m0+mr-1; for tap k
// the input row of output t is Xp[t*stride + k*dil]. Accumulation order is
// (k ascending, c ascending) = the im2col column order [k*C + c], so this is
// bit-identical to im2col + gemm_tile6 with the same packed weight.
inline void conv_tile6(const float* __restrict P, const float* __restrict Xp, int C, int K, int dil, int stride,
                       int m0, int mr, float* __restrict out) {
  // Named accumulators (not an array): with r[12] GCC stored every accumulator
  // back to the stack after each FMA (12 stores per 12 FMAs), capping the
  // kernel at ~47% of FMA peak on Zen 2 (1 store/cycle).
  __m256 r00 = _mm256_setzero_ps(), r01 = _mm256_setzero_ps(), r10 = _mm256_setzero_ps(), r11 = _mm256_setzero_ps();
  __m256 r20 = _mm256_setzero_ps(), r21 = _mm256_setzero_ps(), r30 = _mm256_setzero_ps(), r31 = _mm256_setzero_ps();
  __m256 r40 = _mm256_setzero_ps(), r41 = _mm256_setzero_ps(), r50 = _mm256_setzero_ps(), r51 = _mm256_setzero_ps();
  const float* x0 = Xp + static_cast<size_t>((m0 + 0) * stride) * C;
  const float* x1 = Xp + static_cast<size_t>((m0 + std::min(1, mr - 1)) * stride) * C;
  const float* x2 = Xp + static_cast<size_t>((m0 + std::min(2, mr - 1)) * stride) * C;
  const float* x3 = Xp + static_cast<size_t>((m0 + std::min(3, mr - 1)) * stride) * C;
  const float* x4 = Xp + static_cast<size_t>((m0 + std::min(4, mr - 1)) * stride) * C;
  const float* x5 = Xp + static_cast<size_t>((m0 + std::min(5, mr - 1)) * stride) * C;
  const size_t tap = static_cast<size_t>(dil) * C;
  const float* w = P;
  for (int k = 0; k < K; ++k) {
    for (int c = 0; c < C; ++c, w += kNR) {
      const __m256 w0 = _mm256_load_ps(w), w1 = _mm256_load_ps(w + 8);
      __m256 xb = _mm256_broadcast_ss(x0 + c);
      r00 = _mm256_fmadd_ps(xb, w0, r00); r01 = _mm256_fmadd_ps(xb, w1, r01);
      xb = _mm256_broadcast_ss(x1 + c);
      r10 = _mm256_fmadd_ps(xb, w0, r10); r11 = _mm256_fmadd_ps(xb, w1, r11);
      xb = _mm256_broadcast_ss(x2 + c);
      r20 = _mm256_fmadd_ps(xb, w0, r20); r21 = _mm256_fmadd_ps(xb, w1, r21);
      xb = _mm256_broadcast_ss(x3 + c);
      r30 = _mm256_fmadd_ps(xb, w0, r30); r31 = _mm256_fmadd_ps(xb, w1, r31);
      xb = _mm256_broadcast_ss(x4 + c);
      r40 = _mm256_fmadd_ps(xb, w0, r40); r41 = _mm256_fmadd_ps(xb, w1, r41);
      xb = _mm256_broadcast_ss(x5 + c);
      r50 = _mm256_fmadd_ps(xb, w0, r50); r51 = _mm256_fmadd_ps(xb, w1, r51);
    }
    x0 += tap; x1 += tap; x2 += tap; x3 += tap; x4 += tap; x5 += tap;
  }
  _mm256_storeu_ps(out, r00); _mm256_storeu_ps(out + 8, r01);
  if (mr > 1) { _mm256_storeu_ps(out + 16, r10); _mm256_storeu_ps(out + 24, r11); }
  if (mr > 2) { _mm256_storeu_ps(out + 32, r20); _mm256_storeu_ps(out + 40, r21); }
  if (mr > 3) { _mm256_storeu_ps(out + 48, r30); _mm256_storeu_ps(out + 56, r31); }
  if (mr > 4) { _mm256_storeu_ps(out + 64, r40); _mm256_storeu_ps(out + 72, r41); }
  if (mr > 5) { _mm256_storeu_ps(out + 80, r50); _mm256_storeu_ps(out + 88, r51); }
}
}  // namespace

extern "C" {

// Y[t][co] = b[co] + sum_k sum_c W[co][c][k] * Xp[t*stride + k*dil][c]  (+ R[t][co])
// Xp: padded time-major input (caller adds the left/right zero rows).
// L packed from [Co][K*C] (column k*C + c). Y may alias R.
int vcr_conv1d(vcr* r, const vcr_lin* L, const float* Xp, int T_out, int C, int K, int dil, int stride,
               float* Y, int ldy, const float* R) {
  if (L->K != K * C || !L->P) return -1;  // conv weights are FP32 panels (the GGUF stores convs as F32)
#if defined(__APPLE__)
  // im2col (col[t][k*C + c] = Xp[t*stride + k*dil][c], the packed weight's column order) + Accelerate product,
  // while the column buffer stays moderate (HiFT's long low-channel convs keep the panel tiles).
  if (L->W && T_out >= kAccelRows && static_cast<size_t>(T_out) * L->K <= (size_t{16} << 20)) {
    float* col = grow(r->col, static_cast<size_t>(T_out) * L->K);
    r->team->run([&](int tid) {
      for (int b, e; r->team->grab(tid, T_out, b, e);)
        for (int t = b; t < e; ++t)
          for (int k = 0; k < K; ++k)
            std::memcpy(col + static_cast<size_t>(t) * L->K + static_cast<size_t>(k) * C,
                        Xp + (static_cast<size_t>(t) * stride + static_cast<size_t>(k) * dil) * C, sizeof(float) * C);
    });
    return vcr_linear(r, L, col, T_out, L->K, Y, ldy, R, 0);
  }
#endif
  const int ntile = (T_out + 5) / 6;
  const int items = ntile * L->np;
  const size_t ps = static_cast<size_t>(L->K) * kNR;
  r->team->run([&](int tid) {
    for (int b, e; r->team->grab(tid, items, b, e);)
    for (int w = b; w < e; ++w) {
      const int p = w / ntile, tile = w % ntile;  // tile-fastest: a thread keeps its panel hot
      const int m0 = tile * 6, mr = std::min(6, T_out - m0);
      float out[6 * kNR];
      conv_tile6(L->P + p * ps, Xp, C, K, dil, stride, m0, mr, out);
      const int c0 = p * kNR, cn = std::min(kNR, L->N - c0);
      for (int i = 0; i < mr; ++i) {
        float* y = Y + static_cast<size_t>(m0 + i) * ldy + c0;
        const float* rr = R ? R + static_cast<size_t>(m0 + i) * ldy + c0 : nullptr;
        for (int j = 0; j < cn; ++j) {
          const float v = out[i * kNR + j] + L->b[c0 + j];
          y[j] = rr ? v + rr[j] : v;
        }
      }
    }
  });
  return 0;
}

// Snake: Y = X + inv[c] * sin(X * alpha[c])^2, inv = 1/(alpha + 1e-9) (as torch). Row strides ldx/ldy.
int vcr_snake(vcr* r, const float* X, int T, int C, int ldx, const float* alpha, const float* inv, float* Y, int ldy) {
  r->team->run([&](int tid) {
    for (int b, e; r->team->grab(tid, T, b, e);)
    for (int t = b; t < e; ++t) {
      const float* x = X + static_cast<size_t>(t) * ldx;
      float* y = Y + static_cast<size_t>(t) * ldy;
      int c = 0;
      for (; c + 8 <= C; c += 8) {
        const __m256 xv = _mm256_loadu_ps(x + c);
        const __m256 sv = sin256(_mm256_mul_ps(xv, _mm256_loadu_ps(alpha + c)));
        _mm256_storeu_ps(y + c, _mm256_add_ps(xv, _mm256_mul_ps(_mm256_loadu_ps(inv + c), _mm256_mul_ps(sv, sv))));
      }
      for (; c < C; ++c) { const float sv = std::sin(x[c] * alpha[c]); y[c] = x[c] + inv[c] * (sv * sv); }
    }
  });
  return 0;
}

// leaky_relu with slope, row-strided copy allowed (X and Y can differ in stride).
int vcr_leaky(vcr* r, const float* X, int T, int C, int ldx, float slope, float* Y, int ldy) {
  r->team->run([&](int tid) {
    const __m256 sl = _mm256_set1_ps(slope), z = _mm256_setzero_ps();
    for (int b, e; r->team->grab(tid, T, b, e);)
    for (int t = b; t < e; ++t) {
      const float* x = X + static_cast<size_t>(t) * ldx;
      float* y = Y + static_cast<size_t>(t) * ldy;
      int c = 0;
      for (; c + 8 <= C; c += 8) {
        const __m256 v = _mm256_loadu_ps(x + c);
        _mm256_storeu_ps(y + c, _mm256_blendv_ps(v, _mm256_mul_ps(v, sl), _mm256_cmp_ps(v, z, _CMP_LT_OQ)));
      }
      for (; c < C; ++c) y[c] = x[c] < 0.0f ? x[c] * slope : x[c];
    }
  });
  return 0;
}

// ConvTranspose1d col2im: Z[T_in][Co*K] (column co*K + k) -> Y[T_out][Co],
// Y[t][co] = b[co] + sum_{k ascending, t_in = (t + pad - k)/stride integral, in range} Z[t_in][co*K + k]
int vcr_col2im_t(vcr* r, const float* Z, int T_in, int Co, int K, int stride, int pad, const float* bias, float* Y, int T_out) {
  r->team->run([&](int tid) {
    std::vector<float> acc(Co);
    for (int b, e; r->team->grab(tid, T_out, b, e);)
    for (int t = b; t < e; ++t) {
      for (int co = 0; co < Co; ++co) acc[co] = 0.0f;
      for (int k = 0; k < K; ++k) {
        const int q = t + pad - k;
        if (q < 0 || q % stride) continue;
        const int ti = q / stride;
        if (ti >= T_in) continue;
        const float* z = Z + static_cast<size_t>(ti) * Co * K + k;
        for (int co = 0; co < Co; ++co) acc[co] += z[static_cast<size_t>(co) * K];
      }
      float* y = Y + static_cast<size_t>(t) * Co;
      for (int co = 0; co < Co; ++co) y[co] = acc[co] + bias[co];
    }
  });
  return 0;
}

}  // extern "C"

// ---------------- flow encoder (conformer) ops ----------------
extern "C" {

// LayerNorm with an explicit eps (conformer layers use 1e-12). Same arithmetic as layer_norm_row.
int vcr_layernorm_eps(vcr* r, const float* X, int T, int C, const float* w, const float* b, float eps, float* Y) {
  r->team->run([&](int tid) {
    for (int s, e; r->team->grab(tid, T, s, e);)
    for (int t = s; t < e; ++t) {
      const float* x = X + static_cast<size_t>(t) * C;
      float* y = Y + static_cast<size_t>(t) * C;
      double sm = 0.0;
      for (int i = 0; i < C; ++i) sm += x[i];
      const double mean = sm / C;
      double v = 0.0;
      for (int i = 0; i < C; ++i) { const double d = x[i] - mean; v += d * d; }
      const float rstd = static_cast<float>(1.0 / std::sqrt(v / C + static_cast<double>(eps)));
      const float m = static_cast<float>(mean);
      for (int i = 0; i < C; ++i) y[i] = (x[i] - m) * rstd * w[i] + b[i];
    }
  });
  return 0;
}

// Relative-position MHA (espnet RelPositionMultiHeadedAttention, B=1, no mask):
//   s[i][j] = ((q_i + u)·k_j + (q_i + v)·p_{T-1-i+j}) / sqrt(64); softmax over j; o_i = sum_j a_ij v_j.
// p index m <-> relative position T-1-m (row 0 of the 2T-1 window is position T-1), i.e. rel_shift.
int vcr_relpos_attention(vcr* r, const float* QKV, const float* Pp, const float* u, const float* vb, int T, int H,
                         float* O) {
  constexpr int D = 64;
  const int HD = H * D, ld = 3 * HD;
  const int npk = (T + kNR - 1) / kNR, Tp = npk * kNR;
  const int M = 2 * T - 1, npp = (M + kNR - 1) / kNR;
  struct Al { float* p = nullptr; explicit Al(size_t n) { if (posix_memalign(reinterpret_cast<void**>(&p), 64, n * sizeof(float))) p = nullptr; }
              ~Al() { free(p); } };
  Al Kp(static_cast<size_t>(H) * npk * D * kNR), Pk(static_cast<size_t>(H) * npp * D * kNR),
      Vp(static_cast<size_t>(H) * 4 * Tp * kNR);
  if (!Kp.p || !Pk.p || !Vp.p) return -2;
  // pack K, P (as x @ W with W[k][n] = K[n][k]) and V (W[k][n] = V[k][n]) per head
  const int jobs = H * (npk + npp + 4);
  r->team->run([&](int tid) {
    for (int b, e; r->team->grab(tid, jobs, b, e);)
    for (int w = b; w < e; ++w) {
      const int h = w / (npk + npp + 4), q = w % (npk + npp + 4);
      if (q < npk) {
        float* dst = Kp.p + (static_cast<size_t>(h) * npk + q) * D * kNR;
        for (int k = 0; k < D; ++k)
          for (int j = 0; j < kNR; ++j) {
            const int n = q * kNR + j;
            dst[k * kNR + j] = n < T ? QKV[static_cast<size_t>(n) * ld + HD + h * D + k] : 0.0f;
          }
      } else if (q < npk + npp) {
        const int pp = q - npk;
        float* dst = Pk.p + (static_cast<size_t>(h) * npp + pp) * D * kNR;
        for (int k = 0; k < D; ++k)
          for (int j = 0; j < kNR; ++j) {
            const int n = pp * kNR + j;
            dst[k * kNR + j] = n < M ? Pp[static_cast<size_t>(n) * HD + h * D + k] : 0.0f;
          }
      } else {
        const int pv = q - npk - npp;
        float* dst = Vp.p + (static_cast<size_t>(h) * 4 + pv) * Tp * kNR;
        for (int t = 0; t < Tp; ++t)
          for (int j = 0; j < kNR; ++j)
            dst[static_cast<size_t>(t) * kNR + j] = t < T ? QKV[static_cast<size_t>(t) * ld + 2 * HD + h * D + pv * kNR + j] : 0.0f;
      }
    }
  });
  const int ntile = (T + 5) / 6;
  const int bdw = (npk + 2) * kNR;  // positions spanned by one 6-row tile, rounded to panels
  r->team->run([&](int tid) {
    std::vector<float> S(static_cast<size_t>(6) * Tp), BD(static_cast<size_t>(6) * bdw);
    alignas(64) float qu[6 * D], qv[6 * D], out[6 * kNR];
    for (int b, e; r->team->grab(tid, H * ntile, b, e);)
    for (int w = b; w < e; ++w) {
      const int h = w / ntile, tile = w % ntile;
      const int i0 = tile * 6, mr = std::min(6, T - i0);
      for (int i = 0; i < 6; ++i)
        for (int k = 0; k < D; ++k) {
          const float qq = QKV[static_cast<size_t>(i0 + std::min(i, mr - 1)) * ld + h * D + k];
          qu[i * D + k] = qq + u[h * D + k];
          qv[i * D + k] = qq + vb[h * D + k];
        }
      for (int p = 0; p < npk; ++p) {
        gemm_tile6(Kp.p + (static_cast<size_t>(h) * npk + p) * D * kNR, qu, D, D, mr, out, kNR);
        for (int i = 0; i < mr; ++i) std::memcpy(&S[static_cast<size_t>(i) * Tp + p * kNR], out + i * kNR, sizeof(float) * kNR);
      }
      const int m_lo = T - 1 - (i0 + mr - 1), m_hi = 2 * T - 2 - i0;
      const int pl = m_lo / kNR, ph = m_hi / kNR;
      for (int p = pl; p <= ph; ++p) {
        gemm_tile6(Pk.p + (static_cast<size_t>(h) * npp + p) * D * kNR, qv, D, D, mr, out, kNR);
        for (int i = 0; i < mr; ++i) std::memcpy(&BD[static_cast<size_t>(i) * bdw + (p - pl) * kNR], out + i * kNR, sizeof(float) * kNR);
      }
      for (int i = 0; i < mr; ++i) {
        float* s = &S[static_cast<size_t>(i) * Tp];
        const float* bd = &BD[static_cast<size_t>(i) * bdw];
        const int off = T - 1 - (i0 + i) - pl * kNR;
        float mx = -std::numeric_limits<float>::infinity();
        for (int j = 0; j < T; ++j) {
          s[j] = (s[j] + bd[off + j]) / 8.0f;
          mx = std::max(mx, s[j]);
        }
        const __m256 vmx = _mm256_set1_ps(mx);
        __m256 vs = _mm256_setzero_ps();
        int j = 0;
        for (; j + 8 <= T; j += 8) {
          const __m256 ev = exp256(_mm256_sub_ps(_mm256_loadu_ps(s + j), vmx));
          _mm256_storeu_ps(s + j, ev);
          vs = _mm256_add_ps(vs, ev);
        }
        float ss[8];
        _mm256_storeu_ps(ss, vs);
        double sum = 0.0;
        for (int k = 0; k < 8; ++k) sum += ss[k];
        for (; j < T; ++j) {
          float tmp[8] = {s[j] - mx, 0, 0, 0, 0, 0, 0, 0};
          _mm256_storeu_ps(tmp, exp256(_mm256_loadu_ps(tmp)));
          s[j] = tmp[0];
          sum += tmp[0];
        }
        const float inv = static_cast<float>(1.0 / sum);
        for (j = 0; j < T; ++j) s[j] *= inv;
        for (j = T; j < Tp; ++j) s[j] = 0.0f;
      }
      for (int p = 0; p < 4; ++p) {
        gemm_tile6(Vp.p + (static_cast<size_t>(h) * 4 + p) * Tp * kNR, S.data(), Tp, Tp, mr, out, kNR);
        for (int i = 0; i < mr; ++i)
          std::memcpy(O + static_cast<size_t>(i0 + i) * HD + h * D + p * kNR, out + i * kNR, sizeof(float) * kNR);
      }
    }
  });
  return 0;
}

}  // extern "C"

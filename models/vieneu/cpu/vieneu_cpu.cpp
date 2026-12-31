// VieNeu-TTS v3 Turbo CPU LM engine with cross-request continuous batching. See vieneu_cpu.h.
// Build: see build.sh (g++ -O3 -mavx2 -mfma -ffp-contract=off). Elementwise math is kept unfused
// (-ffp-contract=off) so norms/RoPE/residuals round like the vendor ONNX graph; GEMMs use explicit FMA.
#include "vieneu_cpu.h"

#include "vcpk.h"

#if defined(__linux__)
#include <pthread.h>
#include <sched.h>
#endif

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <deque>
#include <map>
#include <memory>
#include <string>
#include <unordered_map>
#if defined(__APPLE__) && defined(__aarch64__)
#define VN_ACCEL 1
#else
#define VN_ACCEL 0
#endif

#if defined(__aarch64__)
#include "../../../kernels/cpu/vieneu/vn_kernels_neon.h"
#define VN_NEON 1
#else
#include "../../../kernels/cpu/vieneu/vn_kernels.h"
#define VN_NEON 0
#endif

namespace vn {

void Pool::pin_self(int t) const {
#if defined(_WIN32)
  if (t < static_cast<int>(cpus_.size()) && cpus_[t] >= 0 && cpus_[t] < static_cast<int>(sizeof(DWORD_PTR)) * 8)
    SetThreadAffinityMask(GetCurrentThread(), DWORD_PTR{1} << cpus_[t]);
#elif defined(__linux__)
  if (t < (int)cpus_.size() && cpus_[t] >= 0) {
    cpu_set_t s;
    CPU_ZERO(&s);
    CPU_SET(cpus_[t], &s);
#if defined(__ANDROID__)
    sched_setaffinity(0, sizeof(s), &s);  // bionic has no pthread_setaffinity_np; 0 = the calling thread
#else
    pthread_setaffinity_np(pthread_self(), sizeof(s), &s);
#endif
  }
#else
  (void)t;
#endif
}

static thread_local std::string g_err;

// ---------------- model constants ----------------
constexpr int H = 768, L = 12, NQ = 12, NKV = 4, HD = 64, FF = 3072;
constexpr int QKV_N = NQ * HD + 2 * NKV * HD;  // 1280
constexpr int AH = 8, AHD = 96, AFF = 2048, NVQ = 16, AV = 1024, TV = 419, TVP = 432;
constexpr int SGS = 5, EOS_SPEECH = 6;
constexpr float EPS = 1e-6f;

// ---------------- pack ----------------
using Entry = vcvn::VcpkEntry;
struct Pack {
  vcvn::MappedPack mapping;
  std::unordered_map<std::string, Entry> idx;
  bool open(const char* path, bool prefetch = true) {
    if (!mapping.open(path, prefetch)) { g_err = "cannot map pack"; return false; }
    const char* p = mapping.data();
    std::vector<Entry> entries;
    std::string why;
    if (!vcvn::vcpk_entries(p, mapping.size(), &entries, &why)) { g_err = why + " " + path; return false; }
    for (const Entry& e : entries) idx[e.name] = e;
    return true;
  }
  template <class T> const T* get(const std::string& name, size_t expect_bytes = 0) const {
    auto it = idx.find(name);
    if (it == idx.end()) { g_err = "missing tensor " + name; return nullptr; }
    if (expect_bytes && it->second.nbytes != expect_bytes) { g_err = "size mismatch " + name; return nullptr; }
    return (const T*)(mapping.data() + it->second.offset);
  }
};

struct Layer {
  const float *ln1, *qn, *kn, *ln2;
  const uint16_t *qkv, *o, *gu, *down;
  // fp32 copies of the same panels (exact widening) for compute-bound prefill; empty if disabled
  std::vector<float> fqkv, fo, fgu, fdown;
};

struct Weights {
  Layer l[L];
  const float* norm;
  const float* inv_freq;  // [32]
  // acoustic
  const float *apos, *aln1, *aqn, *akn, *aln2, *alnf;
  const int8_t *aqkv, *ao, *agu, *adown;
  const float *aqkv_s, *ao_s, *agu_s, *adown_s;
  // heads / embeddings
  const uint16_t* htext;      // panels K=768 N=432
  const uint16_t* haudio;     // 16 x panels K=768 N=1024
  const uint16_t* etext;      // [419][768] bf16
  const uint16_t* eaudio;     // [16][1024][768] bf16
};

static inline float bf(uint16_t v) { uint32_t u = (uint32_t)v << 16; float f; memcpy(&f, &u, 4); return f; }

// ---------------- small numerics (vendor op order) ----------------
// RMSNorm as exported: inv = 1/sqrt(mean(x^2)+eps); y = w * (x * inv)
static inline void rmsnorm(const float* x, const float* w, float* y, int n) {
  float acc[8] = {0, 0, 0, 0, 0, 0, 0, 0};
  int i = 0;
  for (; i + 8 <= n; i += 8)
    for (int j = 0; j < 8; ++j) acc[j] += x[i + j] * x[i + j];
  float s = ((acc[0] + acc[1]) + (acc[2] + acc[3])) + ((acc[4] + acc[5]) + (acc[6] + acc[7]));
  for (; i < n; ++i) s += x[i] * x[i];
  float inv = 1.0f / std::sqrt(s / (float)n + EPS);
  for (int j = 0; j < n; ++j) y[j] = w[j] * (x[j] * inv);
}

// ONNX DynamicQuantizeLinear (uint8) over n values, emitting (q - zp) as int16 (what MatMulInteger uses).
static inline float dynquant(const float* x, int n, int16_t* a16, int* zp_out = nullptr) {
  float mn = x[0], mx = x[0];
  for (int i = 1; i < n; ++i) { mn = std::min(mn, x[i]); mx = std::max(mx, x[i]); }
  mn = std::min(mn, 0.0f);
  mx = std::max(mx, 0.0f);
  float scale = (mx == mn) ? 1.0f : (mx - mn) / 255.0f;
  float izp = 0.0f - mn / scale;
  float zpf = std::nearbyint(std::max(0.0f, std::min(255.0f, izp)));
  int zp = (int)zpf;
  if (zp_out) *zp_out = zp;
  float lo = (float)(0 - zp), hi = (float)(255 - zp);
  for (int i = 0; i < n; ++i) {
    float v = x[i] / scale;
    v = std::max(v, lo);
    v = std::min(v, hi);
    a16[i] = (int16_t)(int)std::nearbyint(v);
  }
  return scale;
}

static inline float silu_mul(float g, float u) {
  float sg = 1.0f / (1.0f + std::exp(-g));
  float a = g * sg;
  return a * u;
}

// ---------------- request / row state ----------------
struct Req {
  int64_t id;
  std::vector<float> prompt;  // [T][H]
  int T;
  float anchor[H];
  bool has_anchor;
  float temperature, top_p, rep_pen;
  int top_k, rep_window, max_frames;
  uint64_t rng[4];
  // output
  std::vector<int32_t> frames;  // n*16
  size_t returned = 0;
  bool finished = false, cancelled = false;
  // row binding
  int row = -1;
};

struct RowState {
  bool active = false;
  Req* req = nullptr;
  int pos = 0;      // next backbone position
  int nframes = 0;
  float h[H];       // backbone hidden feeding the next acoustic frame
  // repetition window per codebook
  std::vector<int32_t> hist;   // [16][window] ring
  std::vector<uint16_t> cnt;   // [16][1024]
  std::vector<int> hpos, hlen;
};

static inline uint64_t rotl(uint64_t x, int k) { return (x << k) | (x >> (64 - k)); }
static inline uint64_t xnext(uint64_t* s) {  // xoshiro256**
  uint64_t r = rotl(s[1] * 5, 7) * 9, t = s[1] << 17;
  s[2] ^= s[0]; s[3] ^= s[1]; s[1] ^= s[2]; s[0] ^= s[3]; s[2] ^= t; s[3] = rotl(s[3], 45);
  return r;
}
static inline double xuniform(uint64_t* s) { return (double)(xnext(s) >> 11) * (1.0 / 9007199254740992.0); }
static void seed_rng(uint64_t* s, uint64_t seed) {
  for (int i = 0; i < 4; ++i) {  // splitmix64
    seed += 0x9e3779b97f4a7c15ULL;
    uint64_t z = seed;
    z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
    z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
    s[i] = z ^ (z >> 31);
  }
}

}  // namespace vn

using namespace vn;

struct vcvn_engine {
  Pack pack;
  Weights w{};
  std::unique_ptr<Pool> pool;
  int max_rows = 8, max_pos = 1024;
  // KV caches: backbone [row][layer][kvh][pos][64] for K and V; acoustic [row][8][17][96]
  std::vector<float> kc, vc, akc, avc;
  std::vector<RowState> rows;  // max_rows + 1 (last = test row)
  // scratch (sized for max(max_rows*2, max_prompt) rows)
  int scratch_rows = 0;
  std::vector<float> x, xn, qkv, att, tmp, gu, hbuf, logits, tlogits;
  std::vector<int16_t> a16;
  std::vector<int32_t> acc;
#if VN_NEON
  // SDOT path: (q - 128) activations, per row-call zero points, weights repacked [N/16][K/4][16][4] + column sums
  struct QW { std::vector<int8_t> w; std::vector<int32_t> cs; };
  QW qqkv, qo, qgu, qdown;
  std::vector<int8_t> a8;
  std::vector<int> azp;
#endif
  std::vector<float> ascale;
  // scheduler
  std::thread sched;
  std::mutex m;
  std::condition_variable cv_work, cv_out;
  std::deque<vn::Req*> pending;
  std::unordered_map<int64_t, vn::Req*> reqs;
  int64_t next_id = 1;
  bool stop = false;
  double st[8] = {0, 0, 0, 0, 0, 0, 0, 0};
  double ph[32] = {0};
  double phn[32] = {0};
  bool profile = getenv("VCVN_PROFILE") != nullptr;
  // Threads that take part in the next phases: 0 = the whole pool (prefill / batched rows); decode phases of a
  // small batch can be capped with VCVN_DEC_THREADS (single-stream phones: memory-bound GEMVs scale only to a few
  // cores; the remaining pool threads return at once).
  int active = 0, dec_threads = 0;
  // Prefill (M >= 16) on ARM: A packed once per GEMM into a shared k-major buffer (pf_pack), and panels claimed
  // dynamically from an atomic counter (pf_dyn) so fast and slow cores (prime vs performance, X4 vs A720) finish
  // together. Every panel is computed by the same micro-kernel in the same order: results do not change.
  int pf_pack = VN_NEON, pf_dyn = VN_NEON;
  // ARM prefill: widen each claimed bf16 panel once into a per-thread fp32 scratch, then fp32-B micro-kernel
  // (bit-identical; VCVN_PF_WIDEN=0 reverts to the bf16-B kernel).
  int pf_widen = VN_NEON;
  std::vector<float> apk;
  std::atomic<int> claim{0};
  // Apple SME2 (M4 / A19 class): prefill GEMMs of M >= 48 rows go to Accelerate, which runs them on the SME units, one
  // caller per unit. Same per-element FMA order as the NEON kernel. VCVN_PF_ACCEL=0 reverts.
  int pf_accel = 0;
  bool accel = false;  // this backbone call
  static constexpr int kAccelThreads = 3, kAccelPanels = 16;
  template <class F> static void for_panels(std::atomic<int>& ctr, int t, int nt, int P, int ch, bool dyn, F&& f) {
    if (!dyn) {
      int p0, p1;
      split(P, nt, t, p0, p1);
      if (p0 < p1) f(p0, p1);
      return;
    }
    for (;;) {
      int p0 = ctr.fetch_add(1, std::memory_order_relaxed) * ch;
      if (p0 >= P) break;
      f(p0, std::min(P, p0 + ch));
    }
  }
  void pack_phase(int id, const float* A, size_t lda, int M, int K) {
#if VN_NEON
    const int nb = (M + 5) / 6;
    if (apk.size() < (size_t)nb * K * 8) apk.resize((size_t)nb * K * 8);
    prun(id, [&](int t, int nt) {
      int b0, b1;
      split(nb, nt, t, b0, b1);
      for (int b = b0; b < b1; ++b) pack_a6(A + (size_t)b * 6 * lda, lda, std::min(6, M - 6 * b), K, apk.data() + (size_t)b * K * 8);
    });
#else
    (void)id; (void)A; (void)lda; (void)M; (void)K;
#endif
  }
  inline void gemm_pf(bool pk, const float* A, size_t lda, int M, const uint16_t* Wb, const std::vector<float>& Wf,
                      int K, int p0, int p1, float* C, size_t ldc) {
#if VN_ACCEL
    if (accel) { gemm_accel(A, lda, M, Wb, K, p0, p1, C, ldc); return; }
#endif
#if VN_NEON
    if (pk && pf_widen) {
      static thread_local std::vector<float> wsc;
      if (wsc.size() < (size_t)K * 16) wsc.resize((size_t)K * 16);
      gemm_f32w_prepacked(apk.data(), M, Wb, K, p0, p1, C, ldc, wsc.data());
      return;
    }
    if (pk) { gemm_bf16_prepacked(apk.data(), M, Wb, K, p0, p1, C, ldc); return; }
#endif
    (void)pk;
    gemm(A, lda, M, Wb, Wf, K, p0, p1, C, ldc);
  }
  template <class F> void prun(int id, F&& f) {
    const int na = active > 0 ? std::min(active, pool->size()) : pool->size();
#if VN_NEON
    auto run = [&] { pool->run(f, na); };  // threads >= na stay parked (no spin) and their cores stay free
#else
    auto g = [&](int t, int) { if (t < na) f(t, na); };
    auto run = [&] { pool->run(g); };
#endif
    if (!profile) { run(); return; }
    auto t0 = std::chrono::steady_clock::now();
    run();
    ph[id] += std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    phn[id] += 1;
  }

  // A phase that splits n rows: with one row only one thread has work, so run it here without waking the pool.
  template <class F> void rows_run(int n, int id, F&& f) {
    if (VN_NEON && n == 1) f(0, 1);
    else prun(id, f);
  }

  float* K(int row, int l, int h) { return kc.data() + ((((size_t)row * L + l) * NKV + h) * max_pos) * HD; }
  float* V(int row, int l, int h) { return vc.data() + ((((size_t)row * L + l) * NKV + h) * max_pos) * HD; }
  float* AK(int row, int h) { return akc.data() + (((size_t)row * AH + h) * 17) * AHD; }
  float* AV_(int row, int h) { return avc.data() + (((size_t)row * AH + h) * 17) * AHD; }

  void ensure_scratch(int n) {
    if (n <= scratch_rows) return;
    scratch_rows = n;
    x.assign((size_t)n * H, 0);
    xn.assign((size_t)n * H, 0);
    qkv.assign((size_t)n * 2304, 0);
    att.assign((size_t)n * H, 0);
    tmp.assign((size_t)n * H, 0);
    gu.assign((size_t)n * 2 * FF, 0);
    hbuf.assign((size_t)n * FF, 0);
    a16.assign((size_t)n * FF, 0);
#if VN_NEON
    a8.assign((size_t)n * FF, 0);
    azp.assign((size_t)n, 0);
#endif
    acc.assign((size_t)n * 4096, 0);
    ascale.assign((size_t)n, 0);
    logits.assign((size_t)n * AV, 0);
    tlogits.assign((size_t)n * TVP, 0);
  }

  // BF16 acoustic decoder. The CPU pack holds only the int8 export, so these weights come from the CUDA pack:
  // matrices there are [out][in] (torch), here they are cut into the kernel's 16-column panels [panel][in][16].
  std::vector<uint16_t> aqkv16, ao16, agu16, adown16;  // empty: the int8 decoder
  std::vector<float> anorm[6];                          // apos, aln1, aqn, akn, aln2, alnf widened to fp32
  bool load_acoustic(const char* path) {
    Pack p;
    if (!p.open(path, false)) return false;  // a few of its tensors are read, once
    if (p.idx.count("loc.1.qkv")) { g_err = std::string("one acoustic layer expected in ") + path; return false; }
    struct { const char* name; int in, out; std::vector<uint16_t>* dst; } mats[] = {
        {"loc.0.qkv", H, 2304, &aqkv16}, {"loc.0.o", H, H, &ao16},
        {"loc.0.gu", H, 2 * AFF, &agu16}, {"loc.0.down", AFF, H, &adown16}};
    for (auto& t : mats) {
      const uint16_t* src = p.get<uint16_t>(t.name, (size_t)t.in * t.out * 2);
      if (!src) return false;
      t.dst->resize((size_t)t.in * t.out);
      const bool interleaved = t.dst == &agu16;
      for (int c = 0; c < t.out; ++c) {
        // The CUDA pack interleaves gate and up rows in blocks of 16; here column c is gate c, then up c - AFF.
        const int row = !interleaved ? c : (c % AFF) / 16 * 32 + (c >= AFF ? 16 : 0) + c % 16;
        for (int k = 0; k < t.in; ++k)
          (*t.dst)[((size_t)(c / 16) * t.in + k) * 16 + c % 16] = src[(size_t)row * t.in + k];
      }
    }
    struct { const char* name; size_t n; const float** dst; } vecs[] = {
        {"loc.pos", 17 * (size_t)H, &w.apos}, {"loc.0.n1", H, &w.aln1}, {"loc.0.qn", AHD, &w.aqn},
        {"loc.0.kn", AHD, &w.akn}, {"loc.0.n2", H, &w.aln2}, {"loc.norm", H, &w.alnf}};
    for (int i = 0; i < 6; ++i) {
      const uint16_t* src = p.get<uint16_t>(vecs[i].name, vecs[i].n * 2);
      if (!src) return false;
      widen(src, vecs[i].n, anorm[i]);
      *vecs[i].dst = anorm[i].data();
    }
    return true;
  }

  bool load() {
    auto g = [&](const std::string& n) { return pack.get<float>(n); };
    for (int i = 0; i < L; ++i) {
      std::string p = "bb." + std::to_string(i) + ".";
      Layer& l = w.l[i];
      l.ln1 = g(p + "ln1"); l.ln2 = g(p + "ln2"); l.qn = g(p + "qn"); l.kn = g(p + "kn");
      l.qkv = pack.get<uint16_t>(p + "qkv", (size_t)H * QKV_N * 2);
      l.o = pack.get<uint16_t>(p + "o", (size_t)H * H * 2);
      l.gu = pack.get<uint16_t>(p + "gu", (size_t)H * 2 * FF * 2);
      l.down = pack.get<uint16_t>(p + "down", (size_t)FF * H * 2);
      if (!l.ln1 || !l.ln2 || !l.qn || !l.kn || !l.qkv || !l.o || !l.gu || !l.down) return false;
    }
    {
      const char* fe = getenv("VCVN_F32_PREFILL");
      // default on for x86 (Zen 2 lane), off on ARM phones (+415 MB; NEON bf16 widening is 4 shifts per 24 FMAs)
      bool on = fe ? fe[0] != '0' : !VN_NEON;
      if (on)
        for (int i = 0; i < L; ++i) {
          Layer& l = w.l[i];
          widen(l.qkv, (size_t)H * QKV_N, l.fqkv); widen(l.o, (size_t)H * H, l.fo);
          widen(l.gu, (size_t)H * 2 * FF, l.fgu); widen(l.down, (size_t)FF * H, l.fdown);
        }
    }
    w.norm = g("bb.norm"); w.inv_freq = g("bb.inv_freq");
    w.apos = g("ac.pos"); w.aln1 = g("ac.ln1"); w.aqn = g("ac.qn"); w.akn = g("ac.kn"); w.aln2 = g("ac.ln2");
    w.alnf = g("ac.lnf");
    w.aqkv = pack.get<int8_t>("ac.qkv", (size_t)H * 2304); w.aqkv_s = g("ac.qkv.s");
    w.ao = pack.get<int8_t>("ac.o", (size_t)H * H); w.ao_s = g("ac.o.s");
    w.agu = pack.get<int8_t>("ac.gu", (size_t)H * 2 * AFF); w.agu_s = g("ac.gu.s");
    w.adown = pack.get<int8_t>("ac.down", (size_t)AFF * H); w.adown_s = g("ac.down.s");
#if VN_NEON
    if (w.aqkv && w.ao && w.agu && w.adown) {
      repack_i8_sdot(w.aqkv, H, 2304, qqkv.w, qqkv.cs);
      repack_i8_sdot(w.ao, H, H, qo.w, qo.cs);
      repack_i8_sdot(w.agu, H, 2 * AFF, qgu.w, qgu.cs);
      repack_i8_sdot(w.adown, AFF, H, qdown.w, qdown.cs);
    }
#endif
    w.htext = pack.get<uint16_t>("hd.text", (size_t)H * TVP * 2);
    w.haudio = pack.get<uint16_t>("hd.audio", (size_t)NVQ * H * AV * 2);
    w.etext = pack.get<uint16_t>("emb.text", (size_t)TV * H * 2);
    w.eaudio = pack.get<uint16_t>("emb.audio", (size_t)NVQ * AV * H * 2);
    return w.norm && w.inv_freq && w.apos && w.aln1 && w.aqn && w.akn && w.aln2 && w.alnf && w.aqkv && w.aqkv_s &&
           w.ao && w.ao_s && w.agu && w.agu_s && w.adown && w.adown_s && w.htext && w.haudio && w.etext &&
           w.eaudio;
  }

  int f32_min_rows = 16;  // M >= this uses the fp32 panel copies (prefill); env VCVN_F32_PREFILL=0 disables
  static void widen(const uint16_t* src, size_t n, std::vector<float>& dst) {
    dst.resize(n);
    for (size_t i = 0; i < n; ++i) dst[i] = bf(src[i]);
  }
  inline void gemm(const float* A, size_t lda, int M, const uint16_t* Wb, const std::vector<float>& Wf, int K, int p0,
                   int p1, float* C, size_t ldc) {
    if (M >= f32_min_rows && !Wf.empty()) gemm_f32_panels(A, lda, M, Wf.data(), K, p0, p1, C, ldc);
    else gemm_bf16_panels(A, lda, M, Wb, K, p0, p1, C, ldc);
  }

  // ======== backbone forward for M token rows ========
  // (Pool& P kept for readability; phases go through prun for optional timing)
  // rows_of[m] = row slot, pos_of[m] = absolute position. prefill: all rows same slot, causal over the
  // tokens of this call + cache. X: [M][H] input embeddings (overwritten with residual stream).
  void backbone(int M, const int* row_of, const int* pos_of, bool prefill, float* hidden_last) {
    active = M >= 16 ? 0 : dec_threads;
    accel = VN_ACCEL && pf_accel && M >= 48;
    const bool pk = VN_NEON && M >= 16 && pf_pack && !accel, dyn = accel || (VN_NEON && M >= 16 && pf_dyn);
    float* X = x.data();
    for (int l = 0; l < L; ++l) {
      const Layer& Lw = w.l[l];
      // qkv
      rows_run(M, 0, [&](int t, int nt) {
        int m0, m1;
        split(M, nt, t, m0, m1);
        for (int m = m0; m < m1; ++m) rmsnorm(X + (size_t)m * H, Lw.ln1, xn.data() + (size_t)m * H, H);
      });
      if (pk) pack_phase(8, xn.data(), H, M, H);
      claim.store(0, std::memory_order_relaxed);
      prun(1, [&](int t, int nt) {
        if (accel && t >= kAccelThreads) return;
        for_panels(claim, t, nt, QKV_N / 16, accel ? kAccelPanels : 2, dyn, [&](int p0, int p1) {
          gemm_pf(pk, xn.data(), H, M, Lw.qkv, Lw.fqkv, H, p0, p1, qkv.data(), QKV_N);
        });
      });
      // q/k norm + rope + cache write
      rows_run(M, 2, [&](int t, int nt) {
        int m0, m1;
        split(M, nt, t, m0, m1);
        for (int m = m0; m < m1; ++m) {
          float* q = qkv.data() + (size_t)m * QKV_N;
          float cs[HD], sn[HD];
          float posf = (float)pos_of[m];
          for (int i = 0; i < HD / 2; ++i) {
            float f = posf * w.inv_freq[i];
            cs[i] = cs[i + HD / 2] = std::cos(f);
            sn[i] = sn[i + HD / 2] = std::sin(f);
          }
          auto normrope = [&](float* v, const float* nw, float* out) {
            float tmpv[HD], r[HD];
            rmsnorm(v, nw, tmpv, HD);
            for (int i = 0; i < HD / 2; ++i) { r[i] = -tmpv[i + HD / 2]; r[i + HD / 2] = tmpv[i]; }
            for (int i = 0; i < HD; ++i) { float a = tmpv[i] * cs[i]; float b = r[i] * sn[i]; out[i] = a + b; }
          };
          for (int h = 0; h < NQ; ++h) normrope(q + h * HD, Lw.qn, q + h * HD);
          for (int h = 0; h < NKV; ++h) {
            float* kv = q + NQ * HD + h * HD;
            normrope(kv, Lw.kn, K(row_of[m], l, h) + (size_t)pos_of[m] * HD);
            memcpy(V(row_of[m], l, h) + (size_t)pos_of[m] * HD, q + NQ * HD + NKV * HD + h * HD, HD * 4);
          }
        }
      });
      // attention: task = (m, kv-head); the 3 query heads of a group share each K/V load (GQA)
      const float sh = std::sqrt(1.0f / std::sqrt((float)HD));
      prun(3, [&](int t, int nt) {
        int a, b;
        split(M * NKV, nt, t, a, b);
        std::vector<float> sc((size_t)(NQ / NKV) * max_pos);
        for (int task = a; task < b; ++task) {
          int m = task / NKV, kvh = task % NKV;
          int n = pos_of[m] + 1;  // keys 0..pos (prefill rows: causal; decode: whole cache)
          attn_gqa64<NQ / NKV>(qkv.data() + (size_t)m * QKV_N + kvh * (NQ / NKV) * HD, K(row_of[m], l, kvh),
                               V(row_of[m], l, kvh), n, sh, sc.data(), att.data() + (size_t)m * H + kvh * (NQ / NKV) * HD, HD);
        }
      });
      // o proj + residual
      if (pk) pack_phase(8, att.data(), H, M, H);
      claim.store(0, std::memory_order_relaxed);
      prun(4, [&](int t, int nt) {
        if (accel && t >= kAccelThreads) return;
        for_panels(claim, t, nt, H / 16, accel ? kAccelPanels : 1, dyn, [&](int p0, int p1) {
          gemm_pf(pk, att.data(), H, M, Lw.o, Lw.fo, H, p0, p1, tmp.data(), H);
          for (int m = 0; m < M; ++m)
            for (int c = p0 * 16; c < p1 * 16; ++c) X[(size_t)m * H + c] = X[(size_t)m * H + c] + tmp[(size_t)m * H + c];
        });
      });
      rows_run(M, 5, [&](int t, int nt) {
        int m0, m1;
        split(M, nt, t, m0, m1);
        for (int m = m0; m < m1; ++m) rmsnorm(X + (size_t)m * H, Lw.ln2, xn.data() + (size_t)m * H, H);
      });
      // gate|up + swiglu: each thread owns gate panels [p0,p1) and the matching up panels
      if (pk) pack_phase(8, xn.data(), H, M, H);
      claim.store(0, std::memory_order_relaxed);
      prun(6, [&](int t, int nt) {
        if (accel && t >= kAccelThreads) return;
        for_panels(claim, t, nt, FF / 16, accel ? kAccelPanels : 4, dyn, [&](int p0, int p1) {
          gemm_pf(pk, xn.data(), H, M, Lw.gu, Lw.fgu, H, p0, p1, gu.data(), 2 * FF);
          gemm_pf(pk, xn.data(), H, M, Lw.gu, Lw.fgu, H, p0 + FF / 16, p1 + FF / 16, gu.data(), 2 * FF);
          for (int m = 0; m < M; ++m)
            for (int c = p0 * 16; c < p1 * 16; ++c)
              hbuf[(size_t)m * FF + c] = silu_mul(gu[(size_t)m * 2 * FF + c], gu[(size_t)m * 2 * FF + FF + c]);
        });
      });
      if (pk) pack_phase(8, hbuf.data(), FF, M, FF);
      claim.store(0, std::memory_order_relaxed);
      prun(7, [&](int t, int nt) {
        if (accel && t >= kAccelThreads) return;
        for_panels(claim, t, nt, H / 16, accel ? kAccelPanels : 1, dyn, [&](int p0, int p1) {
          gemm_pf(pk, hbuf.data(), FF, M, Lw.down, Lw.fdown, FF, p0, p1, tmp.data(), H);
          for (int m = 0; m < M; ++m)
            for (int c = p0 * 16; c < p1 * 16; ++c) X[(size_t)m * H + c] = X[(size_t)m * H + c] + tmp[(size_t)m * H + c];
        });
      });
    }
    (void)prefill;
    // final norm (only rows we need)
    if (hidden_last) rmsnorm(X + (size_t)(M - 1) * H, w.norm, hidden_last, H);
  }

  // DynamicQuantizeLinear of one row-call (n values at offset off) -> a16 (q - zp); on ARM also a8 = q - 128.
  inline float dq(const float* xsrc, int n, size_t off, int r) {
    int zp = 0;
    float s = dynquant(xsrc, n, a16.data() + off, &zp);
#if VN_NEON
    const int16_t* p = a16.data() + off;
    int8_t* d = a8.data() + off;
    for (int i = 0; i < n; ++i) d[i] = (int8_t)(p[i] + zp - 128);
    azp[r] = zp;
#else
    (void)r;
#endif
    return s;
  }
  // exact int32 C[m][c] = sum_k (q - zp) * w for the columns of panels [p0,p1); S tokens per row-call.
  inline void qgemm(size_t lda, int M, const int8_t* Wx86, int which, int K, int p0, int p1, int32_t* C, size_t ldc,
                    int S) {
#if VN_NEON
    (void)Wx86;
    const QW& q = which == 0 ? qqkv : which == 1 ? qo : which == 2 ? qgu : qdown;
    qgemm_s8dot_panels(a8.data(), lda, M, q.w.data(), K, p0, p1, C, ldc);
    for (int m = 0; m < M; ++m) {
      int32_t corr = 128 - azp[m / S];
      int32_t* cr = C + (size_t)m * ldc;
      for (int c = p0 * 16; c < p1 * 16; ++c) cr[c] += corr * q.cs[c];
    }
#else
    (void)which; (void)S;
    qgemm_s16_panels(a16.data(), lda, M, Wx86, K, p0, p1, C, ldc);
#endif
  }

  // ======== acoustic step for all rows (batched). ========
  // nr rows; step s: s==0 -> 2 tokens/row (h, text_emb[sgs]) at positions 0,1; else 1 token at s+1.
  // in: xin [nr*S][H] token embeddings (pos emb added here). out: hidden for head tokens.
  void acoustic_step(int nr, int s, const int* row_of, float* hid_out /*[nr][H] head token*/,
                     float* slot0_out /*[nr][H] only s==0*/) {
    const int S = s == 0 ? 2 : 1;
    const int M = nr * S;
    active = M >= 16 ? 0 : dec_threads;
    float* X = x.data();
    // int8: dynamic quantisation of each matmul input, then exact int32 products. bf16: plain fp32 matmuls.
    const bool bf16 = !aqkv16.empty();
    // X already holds token embeddings; add pos emb
    for (int r = 0; r < nr; ++r)
      for (int j = 0; j < S; ++j) {
        int pos = s == 0 ? j : s + 1;
        float* xr = X + ((size_t)r * S + j) * H;
        const float* pe = w.apos + (size_t)pos * H;
        for (int c = 0; c < H; ++c) xr[c] = xr[c] + pe[c];
      }
    // norm1 + dynquant per row-call (over S tokens) -- small, every thread does its rows
    rows_run(nr, 10, [&](int t, int nt) {
      int r0, r1;
      split(nr, nt, t, r0, r1);
      for (int r = r0; r < r1; ++r) {
        for (int j = 0; j < S; ++j) rmsnorm(X + ((size_t)r * S + j) * H, w.aln1, xn.data() + ((size_t)r * S + j) * H, H);
        if (!bf16) ascale[r] = dq(xn.data() + (size_t)r * S * H, S * H, (size_t)r * S * H, r);
      }
    });
    prun(11, [&](int t, int nt) {
      int p0, p1;
      split(2304 / 16, nt, t, p0, p1);
      if (bf16) return gemm_bf16_panels(xn.data(), H, M, aqkv16.data(), H, p0, p1, qkv.data(), 2304);
      qgemm(H, M, w.aqkv, 0, H, p0, p1, acc.data(), 2304, S);
      for (int m = 0; m < M; ++m) {
        float as = ascale[m / S];
        for (int c = p0 * 16; c < p1 * 16; ++c) {
          float sc = as * w.aqkv_s[c];
          qkv[(size_t)m * 2304 + c] = (float)acc[(size_t)m * 2304 + c] * sc;
        }
      }
    });
    // q/k norm, cache, attention per (row, head)
    const float sh = std::sqrt(1.0f / std::sqrt((float)AHD));
    prun(12, [&](int t, int nt) {
      int a, b;
      split(nr * AH, nt, t, a, b);
      for (int task = a; task < b; ++task) {
        int r = task / AH, h = task % AH, row = row_of[r];
        float* Kc = AK(row, h);
        float* Vc = AV_(row, h);
        float qn[2][AHD];
        for (int j = 0; j < S; ++j) {
          int pos = s == 0 ? j : s + 1;
          float* base = qkv.data() + ((size_t)r * S + j) * 2304;
          rmsnorm(base + h * AHD, w.aqn, qn[j], AHD);
          rmsnorm(base + H + h * AHD, w.akn, Kc + (size_t)pos * AHD, AHD);
          memcpy(Vc + (size_t)pos * AHD, base + 2 * H + h * AHD, AHD * 4);
        }
        for (int j = 0; j < S; ++j) {
          int pos = s == 0 ? j : s + 1;
          float sc[17];
          float qs[AHD];
          for (int i = 0; i < AHD; ++i) qs[i] = qn[j][i] * sh;
          float mx = -INFINITY;
          for (int kk = 0; kk <= pos; ++kk) {
            float d = 0;
            for (int i = 0; i < AHD; ++i) d += qs[i] * (Kc[(size_t)kk * AHD + i] * sh);
            sc[kk] = d;
            mx = std::max(mx, d);
          }
          float sum = 0;
          for (int kk = 0; kk <= pos; ++kk) { sc[kk] = std::exp(sc[kk] - mx); sum += sc[kk]; }
          float out[AHD];
          for (int i = 0; i < AHD; ++i) out[i] = 0;
          for (int kk = 0; kk <= pos; ++kk) {
            float p = sc[kk] / sum;
            for (int i = 0; i < AHD; ++i) out[i] += p * Vc[(size_t)kk * AHD + i];
          }
          memcpy(att.data() + ((size_t)r * S + j) * H + h * AHD, out, AHD * 4);
        }
      }
    });
    // o proj (dynquant of attention output per row-call) + residual
    if (!bf16) rows_run(nr, 13, [&](int t, int nt) {
      int r0, r1;
      split(nr, nt, t, r0, r1);
      for (int r = r0; r < r1; ++r) ascale[r] = dq(att.data() + (size_t)r * S * H, S * H, (size_t)r * S * H, r);
    });
    prun(14, [&](int t, int nt) {
      int p0, p1;
      split(H / 16, nt, t, p0, p1);
      if (bf16) {
        gemm_bf16_panels(att.data(), H, M, ao16.data(), H, p0, p1, tmp.data(), H);
        for (int m = 0; m < M; ++m)
          for (int c = p0 * 16; c < p1 * 16; ++c) X[(size_t)m * H + c] += tmp[(size_t)m * H + c];
        return;
      }
      qgemm(H, M, w.ao, 1, H, p0, p1, acc.data(), H, S);
      for (int m = 0; m < M; ++m) {
        float as = ascale[m / S];
        for (int c = p0 * 16; c < p1 * 16; ++c) {
          float o = (float)acc[(size_t)m * H + c] * (as * w.ao_s[c]);
          X[(size_t)m * H + c] = X[(size_t)m * H + c] + o;
        }
      }
    });
    rows_run(nr, 15, [&](int t, int nt) {
      int r0, r1;
      split(nr, nt, t, r0, r1);
      for (int r = r0; r < r1; ++r) {
        for (int j = 0; j < S; ++j) rmsnorm(X + ((size_t)r * S + j) * H, w.aln2, xn.data() + ((size_t)r * S + j) * H, H);
        if (!bf16) ascale[r] = dq(xn.data() + (size_t)r * S * H, S * H, (size_t)r * S * H, r);
      }
    });
    // gate|up (same quantized activation for both, as in the graph) + swiglu
    prun(16, [&](int t, int nt) {
      int p0, p1;
      split(AFF / 16, nt, t, p0, p1);
      if (bf16) {
        for (int half = 0; half < 2; ++half)
          gemm_bf16_panels(xn.data(), H, M, agu16.data(), H, p0 + half * AFF / 16, p1 + half * AFF / 16, gu.data(),
                           2 * AFF);
        for (int m = 0; m < M; ++m)
          for (int c = p0 * 16; c < p1 * 16; ++c)
            hbuf[(size_t)m * AFF + c] = silu_mul(gu[(size_t)m * 2 * AFF + c], gu[(size_t)m * 2 * AFF + AFF + c]);
        return;
      }
      qgemm(H, M, w.agu, 2, H, p0, p1, acc.data(), 2 * AFF, S);
      qgemm(H, M, w.agu, 2, H, p0 + AFF / 16, p1 + AFF / 16, acc.data(), 2 * AFF, S);
      for (int m = 0; m < M; ++m) {
        float as = ascale[m / S];
        for (int c = p0 * 16; c < p1 * 16; ++c) {
          float g = (float)acc[(size_t)m * 2 * AFF + c] * (as * w.agu_s[c]);
          float u = (float)acc[(size_t)m * 2 * AFF + AFF + c] * (as * w.agu_s[AFF + c]);
          hbuf[(size_t)m * AFF + c] = silu_mul(g, u);
        }
      }
    });
    if (!bf16) rows_run(nr, 17, [&](int t, int nt) {
      int r0, r1;
      split(nr, nt, t, r0, r1);
      for (int r = r0; r < r1; ++r)
        ascale[r] = dq(hbuf.data() + (size_t)r * S * AFF, S * AFF, (size_t)r * S * AFF, r);
    });
    prun(18, [&](int t, int nt) {
      int p0, p1;
      split(H / 16, nt, t, p0, p1);
      if (bf16) {
        gemm_bf16_panels(hbuf.data(), AFF, M, adown16.data(), AFF, p0, p1, tmp.data(), H);
        for (int m = 0; m < M; ++m)
          for (int c = p0 * 16; c < p1 * 16; ++c) X[(size_t)m * H + c] += tmp[(size_t)m * H + c];
        return;
      }
      qgemm(AFF, M, w.adown, 3, AFF, p0, p1, acc.data(), H, S);
      for (int m = 0; m < M; ++m) {
        float as = ascale[m / S];
        for (int c = p0 * 16; c < p1 * 16; ++c) {
          float d = (float)acc[(size_t)m * H + c] * (as * w.adown_s[c]);
          X[(size_t)m * H + c] = X[(size_t)m * H + c] + d;
        }
      }
    });
    // final norm of the tokens we need
    for (int r = 0; r < nr; ++r) {
      int j = S - 1;  // head token: s==0 -> token 1 (sgs slot), else the single token
      rmsnorm(X + ((size_t)r * S + j) * H, w.alnf, hid_out + (size_t)r * H, H);
      if (s == 0 && slot0_out) rmsnorm(X + ((size_t)r * S) * H, w.alnf, slot0_out + (size_t)r * H, H);
    }
  }

  // logits for codebook ch for nr rows: hid [nr][H] -> logits [nr][1024]
  void heads(int nr, int ch, const float* hid, float* out) {
    prun(19, [&](int t, int nt) {
      int p0, p1;
      split(AV / 16, nt, t, p0, p1);
      gemm_bf16_panels(hid, H, nr, w.haudio + (size_t)ch * H * AV, H, p0, p1, out, AV);
    });
  }
  void text_heads(int nr, const float* hid, float* out) {
    prun(20, [&](int t, int nt) {
      int p0, p1;
      split(TVP / 16, nt, t, p0, p1);
      gemm_bf16_panels(hid, H, nr, w.htext, H, p0, p1, out, TVP);
    });
  }

  // vendor_offline sampler (onnx_runtime_lite.py _sample); returns code
  int sample(Req* q, RowState& rs, int ch, float* lg) {
    int W = q->rep_window;
    if (q->rep_pen != 1.0f && rs.hlen[ch] > 0) {
      const uint16_t* c = rs.cnt.data() + (size_t)ch * AV;
      for (int i = 0; i < AV; ++i)
        if (c[i]) lg[i] = lg[i] < 0 ? lg[i] * q->rep_pen : lg[i] / q->rep_pen;
    }
    (void)W;
    if (!(q->temperature > 0)) {
      return (int)(std::max_element(lg, lg + AV) - lg);
    }
    for (int i = 0; i < AV; ++i) lg[i] = lg[i] / q->temperature;
    int k = (q->top_k > 0 && q->top_k < AV) ? q->top_k : AV;
    std::vector<int> idx(AV);
    for (int i = 0; i < AV; ++i) idx[i] = i;
    std::partial_sort(idx.begin(), idx.begin() + k, idx.end(), [&](int a, int b) { return lg[a] > lg[b] || (lg[a] == lg[b] && a < b); });
    float mx = lg[idx[0]];
    std::vector<float> p(k);
    float sum = 0;
    for (int i = 0; i < k; ++i) { p[i] = std::exp(lg[idx[i]] - mx); sum += p[i]; }
    for (int i = 0; i < k; ++i) p[i] = p[i] / sum;
    if (q->top_p < 1.0f) {
      float cum = 0, s2 = 0;
      for (int i = 0; i < k; ++i) {
        float c = cum + p[i];
        bool keep = (c - p[i]) < q->top_p;
        cum = c;
        p[i] = keep ? p[i] : 0.0f;
        s2 += p[i];
      }
      for (int i = 0; i < k; ++i) p[i] = p[i] / s2;
    }
    // np.random.choice: cdf in float64, normalised by last, searchsorted side='right'
    double cdf[1024];
    double c = 0;
    for (int i = 0; i < k; ++i) { c += (double)p[i]; cdf[i] = c; }
    double u = xuniform(q->rng) * cdf[k - 1];
    int j = 0;
    while (j < k - 1 && cdf[j] <= u) ++j;
    return idx[j];
  }

  void hist_add(RowState& rs, int ch, int code, int W) {
    int32_t* ring = rs.hist.data() + (size_t)ch * 64;
    uint16_t* c = rs.cnt.data() + (size_t)ch * AV;
    c[code]++;
    if (W > 0) {
      if (rs.hlen[ch] == W) {
        int old = ring[rs.hpos[ch]];
        c[old]--;
      } else {
        rs.hlen[ch]++;
      }
      ring[rs.hpos[ch]] = code;
      rs.hpos[ch] = (rs.hpos[ch] + 1) % W;
    }
  }

  // ======== one tick over active rows ========
  void tick() {
    std::vector<int> act;
    for (int r = 0; r < max_rows; ++r)
      if (rows[r].active) act.push_back(r);
    int nr = (int)act.size();
    if (!nr) return;
    auto t0 = std::chrono::steady_clock::now();
    std::vector<float> hid((size_t)nr * H), slot0((size_t)nr * H);
    std::vector<int32_t> codes((size_t)nr * NVQ);
    std::vector<int> eos(nr, 0);
    for (int s = 0; s < NVQ; ++s) {
      // token embeddings
      for (int i = 0; i < nr; ++i) {
        RowState& rs = rows[act[i]];
        if (s == 0) {
          memcpy(x.data() + (size_t)(2 * i) * H, rs.h, H * 4);
          for (int c = 0; c < H; ++c) x[(size_t)(2 * i + 1) * H + c] = bf(w.etext[(size_t)SGS * H + c]);
        } else {
          const uint16_t* e = w.eaudio + ((size_t)(s - 1) * AV + codes[(size_t)i * NVQ + s - 1]) * H;
          for (int c = 0; c < H; ++c) x[(size_t)i * H + c] = bf(e[c]);
        }
      }
      acoustic_step(nr, s, act.data(), hid.data(), s == 0 ? slot0.data() : nullptr);
      if (s == 0) {
        text_heads(nr, slot0.data(), tlogits.data());
        for (int i = 0; i < nr; ++i) {
          const float* tl = tlogits.data() + (size_t)i * TVP;
          eos[i] = (int)(std::max_element(tl, tl + TV) - tl) == EOS_SPEECH;
        }
      }
      heads(nr, s, hid.data(), logits.data());
      rows_run(nr, 21, [&](int t, int nt) {
        int r0, r1;
        split(nr, nt, t, r0, r1);
        for (int i = r0; i < r1; ++i) {
          RowState& rs = rows[act[i]];
          int code = sample(rs.req, rs, s, logits.data() + (size_t)i * AV);
          codes[(size_t)i * NVQ + s] = code;
          if (rs.req->rep_pen != 1.0f) hist_add(rs, s, code, rs.req->rep_window);
        }
      });
    }
    auto t1 = std::chrono::steady_clock::now();
    // publish frames, decide continuation
    std::vector<int> cont;
    {
      std::lock_guard<std::mutex> g(m);
      for (int i = 0; i < nr; ++i) {
        RowState& rs = rows[act[i]];
        Req* q = rs.req;
        q->frames.insert(q->frames.end(), codes.begin() + (size_t)i * NVQ, codes.begin() + (size_t)(i + 1) * NVQ);
        rs.nframes++;
        if (eos[i] || rs.nframes >= q->max_frames || q->cancelled) {
          q->finished = true;
          q->row = -1;
          rs.active = false;
          rs.req = nullptr;
          if (q->cancelled) {  // the client already released it: free here
            reqs.erase(q->id);
            delete q;
          }
        } else {
          cont.push_back(i);
        }
      }
    }
    cv_out.notify_all();
    st[5] += 1;
    st[6] += nr;
    // backbone step for continuing rows
    int nc = (int)cont.size();
    if (nc) {
      std::vector<int> row_of(nc), pos_of(nc);
      for (int j = 0; j < nc; ++j) {
        int i = cont[j];
        RowState& rs = rows[act[i]];
        float* xr = x.data() + (size_t)j * H;
        const float* tx = nullptr; (void)tx;
        for (int c = 0; c < H; ++c) xr[c] = bf(w.etext[(size_t)SGS * H + c]);
        for (int ch = 0; ch < NVQ; ++ch) {
          const uint16_t* e = w.eaudio + ((size_t)ch * AV + codes[(size_t)i * NVQ + ch]) * H;
          for (int c = 0; c < H; ++c) xr[c] = xr[c] + bf(e[c]);
        }
        if (rs.req->has_anchor)
          for (int c = 0; c < H; ++c) xr[c] = xr[c] + rs.req->anchor[c];
        row_of[j] = act[i];
        pos_of[j] = rs.pos;
      }
      backbone_rows(nc, row_of.data(), pos_of.data());
      for (int j = 0; j < nc; ++j) {
        RowState& rs = rows[row_of[j]];
        rmsnorm(x.data() + (size_t)j * H, w.norm, rs.h, H);
        rs.pos++;
      }
    }
    auto t2 = std::chrono::steady_clock::now();
    st[2] += std::chrono::duration<double>(t1 - t0).count();
    st[1] += std::chrono::duration<double>(t2 - t1).count();
  }

  void backbone_rows(int M, const int* row_of, const int* pos_of) { backbone(M, row_of, pos_of, false, nullptr); }

  bool prefill_row(int row, const float* prompt, int T, float* hidden) {
    if (T + 1 > max_pos) return false;
    ensure_scratch(T);
    memcpy(x.data(), prompt, (size_t)T * H * 4);
    std::vector<int> row_of(T, row), pos_of(T);
    for (int i = 0; i < T; ++i) pos_of[i] = i;
    backbone(T, row_of.data(), pos_of.data(), true, hidden);
    return true;
  }

  void start_row(int r, Req* q) {
    RowState& rs = rows[r];
    auto t0 = std::chrono::steady_clock::now();
    prefill_row(r, q->prompt.data(), q->T, rs.h);
    st[0] += std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    st[7] += 1;
    rs.pos = q->T;
    rs.nframes = 0;
    std::fill(rs.cnt.begin(), rs.cnt.end(), 0);
    std::fill(rs.hpos.begin(), rs.hpos.end(), 0);
    std::fill(rs.hlen.begin(), rs.hlen.end(), 0);
    rs.req = q;
    q->row = r;
    std::vector<float>().swap(q->prompt);
    rs.active = true;
  }

  void loop() {
    pool->pin_self(0);
    for (;;) {
      Req* q = nullptr;
      int free_row = -1;
      {
        std::unique_lock<std::mutex> lk(m);
        for (;;) {
          if (stop) return;
          bool any = false;
          for (int r = 0; r < max_rows; ++r) {
            if (rows[r].active) any = true;
            else if (free_row < 0) free_row = r;
          }
          if (!pending.empty() && free_row >= 0) {
            q = pending.front();
            pending.pop_front();
            break;
          }
          if (any) break;
          free_row = -1;
          cv_work.wait(lk);
        }
      }
      if (q) {
        if (q->cancelled) {
          std::lock_guard<std::mutex> g(m);
          q->finished = true;
        } else {
          start_row(free_row, q);
        }
        continue;  // admit everything pending before ticking
      }
      tick();
    }
  }
};

static int env_int(const char* n, int d) {
  const char* v = getenv(n);
  return v ? atoi(v) : d;
}

extern "C" {

const char* vcvn_last_error(void) { return g_err.c_str(); }

vcvn_engine* vcvn_create(const char* pack_path, const int* cpus, int n_cpus, int max_rows, int max_pos) {
  auto* e = new vcvn_engine();
  if (!e->pack.open(pack_path) || !e->load()) { delete e; return nullptr; }
  e->max_rows = max_rows > 0 ? max_rows : 8;
  e->max_pos = max_pos > 0 ? max_pos : 1024;
  std::vector<int> c(cpus, cpus + n_cpus);
  if (c.empty()) c.push_back(-1);
  e->pool.reset(new Pool(c));
  int R = e->max_rows + 1;
  e->kc.assign((size_t)R * L * NKV * e->max_pos * HD, 0.0f);
  e->vc.assign((size_t)R * L * NKV * e->max_pos * HD, 0.0f);
  e->akc.assign((size_t)R * AH * 17 * AHD, 0.0f);
  e->avc.assign((size_t)R * AH * 17 * AHD, 0.0f);
  e->rows.resize(R);
  for (auto& rs : e->rows) {
    rs.hist.assign(NVQ * 64, 0);
    rs.cnt.assign((size_t)NVQ * AV, 0);
    rs.hpos.assign(NVQ, 0);
    rs.hlen.assign(NVQ, 0);
  }
  e->ensure_scratch(std::max(2 * e->max_rows, 512));
  if (const char* dt = getenv("VCVN_DEC_THREADS")) e->dec_threads = atoi(dt);
  if (const char* v = getenv("VCVN_PF_PACK")) e->pf_pack = atoi(v);
  if (const char* v = getenv("VCVN_PF_DYN")) e->pf_dyn = atoi(v);
  if (const char* v = getenv("VCVN_PF_WIDEN")) e->pf_widen = atoi(v);
#if VN_ACCEL
  e->pf_accel = apple_sme2();
  if (const char* v = getenv("VCVN_PF_ACCEL")) e->pf_accel = atoi(v);
#endif
  (void)env_int;
  e->sched = std::thread([e] { e->loop(); });
  return e;
}

int vcvn_load_acoustic(vcvn_engine* e, const char* cuda_pack_path) {
  return e->load_acoustic(cuda_pack_path) ? 0 : -1;
}

void vcvn_destroy(vcvn_engine* e) {
  if (!e) return;
  {
    std::lock_guard<std::mutex> g(e->m);
    e->stop = true;
  }
  e->cv_work.notify_all();
  if (e->sched.joinable()) e->sched.join();
  for (auto& kv : e->reqs) delete kv.second;
  delete e;
}

int64_t vcvn_submit(vcvn_engine* e, const float* prompt, int T, const float* anchor, float temperature, int top_k,
                    float top_p, float rep_pen, int rep_window, int max_frames, uint64_t seed) {
  if (T <= 0 || T + max_frames + 1 > e->max_pos) return -1;
  if (rep_window > 64 || rep_window <= 0) return -2;
  auto* q = new Req();
  q->prompt.assign(prompt, prompt + (size_t)T * H);
  q->T = T;
  q->has_anchor = anchor != nullptr;
  if (anchor) memcpy(q->anchor, anchor, H * 4);
  q->temperature = temperature; q->top_k = top_k; q->top_p = top_p; q->rep_pen = rep_pen;
  q->rep_window = rep_window; q->max_frames = max_frames;
  seed_rng(q->rng, seed);
  std::lock_guard<std::mutex> g(e->m);
  q->id = e->next_id++;
  e->reqs[q->id] = q;
  e->pending.push_back(q);
  e->cv_work.notify_all();
  return q->id;
}

int vcvn_poll(vcvn_engine* e, int64_t id, int32_t* out, int max_frames, int* done, int timeout_ms) {
  std::unique_lock<std::mutex> lk(e->m);
  auto it = e->reqs.find(id);
  if (it == e->reqs.end()) return -1;
  Req* q = it->second;
  auto avail = [&] { return q->frames.size() / NVQ > q->returned || q->finished; };
  if (!avail()) e->cv_out.wait_for(lk, std::chrono::milliseconds(timeout_ms), avail);
  size_t have = q->frames.size() / NVQ;
  int n = (int)std::min<size_t>(have - q->returned, (size_t)max_frames);
  memcpy(out, q->frames.data() + q->returned * NVQ, (size_t)n * NVQ * 4);
  q->returned += n;
  *done = q->finished && q->returned == have;
  return n;
}

void vcvn_release(vcvn_engine* e, int64_t id) {
  std::lock_guard<std::mutex> g(e->m);
  auto it = e->reqs.find(id);
  if (it == e->reqs.end()) return;
  Req* q = it->second;
  if (!q->finished) {
    q->cancelled = true;
    // pending requests are dropped by the scheduler; active rows finish at the next tick
    for (auto pit = e->pending.begin(); pit != e->pending.end(); ++pit)
      if (*pit == q) { e->pending.erase(pit); q->finished = true; break; }
    if (!q->finished) return;  // active row: the scheduler frees it at its next tick
  }
  e->reqs.erase(it);
  delete q;
}

void vcvn_stats(vcvn_engine* e, double* out8) {
  std::lock_guard<std::mutex> g(e->m);
  for (int i = 0; i < 8; ++i) out8[i] = e->st[i];
}

void vcvn_phase_stats(vcvn_engine* e, double* out64) {
  for (int i = 0; i < 32; ++i) { out64[i] = e->ph[i]; out64[32 + i] = e->phn[i]; }
}

// Synthetic timing on idle engine: B rows at position pos. out[0]=backbone step ms, out[1]=acoustic tick ms
// (16 steps + heads, no sampling), out[2]=prefill ms for T=pos tokens.
int vcvn_bench(vcvn_engine* e, int B, int pos, int iters, double* out3) {
  if (B > e->max_rows || pos + 2 > e->max_pos) return -1;
  std::vector<int> row_of(B), pos_of(B);
  for (int i = 0; i < B; ++i) { row_of[i] = i; pos_of[i] = pos; }
  std::vector<float> xin((size_t)B * H);
  for (size_t i = 0; i < xin.size(); ++i) xin[i] = 0.01f * (float)((i * 2654435761u) % 1000) / 1000.0f;
  auto now = [] { return std::chrono::steady_clock::now(); };
  memcpy(e->x.data(), xin.data(), xin.size() * 4);
  e->backbone_rows(B, row_of.data(), pos_of.data());
  auto t0 = now();
  for (int it = 0; it < iters; ++it) { memcpy(e->x.data(), xin.data(), xin.size() * 4); e->backbone_rows(B, row_of.data(), pos_of.data()); }
  out3[0] = std::chrono::duration<double, std::milli>(now() - t0).count() / iters;
  std::vector<float> hid((size_t)B * H), slot0((size_t)B * H);
  t0 = now();
  for (int it = 0; it < iters; ++it) {
    for (int s = 0; s < NVQ; ++s) {
      memcpy(e->x.data(), xin.data(), (size_t)B * H * 4);
      if (s == 0) memcpy(e->x.data() + (size_t)B * H, xin.data(), (size_t)B * H * 4);
      e->acoustic_step(B, s, row_of.data(), hid.data(), s == 0 ? slot0.data() : nullptr);
      if (s == 0) e->text_heads(B, slot0.data(), e->tlogits.data());
      e->heads(B, s, hid.data(), e->logits.data());
    }
  }
  out3[1] = std::chrono::duration<double, std::milli>(now() - t0).count() / iters;
  std::vector<float> prompt((size_t)pos * H);
  for (size_t i = 0; i < prompt.size(); ++i) prompt[i] = xin[i % xin.size()];
  std::vector<float> hl(H);
  t0 = now();
  e->prefill_row(e->max_rows, prompt.data(), pos, hl.data());
  out3[2] = std::chrono::duration<double, std::milli>(now() - t0).count();
  return 0;
}

int vcvn_test_prefill(vcvn_engine* e, const float* prompt, int T, float* hidden_out) {
  return e->prefill_row(e->max_rows, prompt, T, hidden_out) ? 0 : -1;
}

int vcvn_test_step(vcvn_engine* e, const float* xin, int pos, float* hidden_out) {
  int row = e->max_rows;
  memcpy(e->x.data(), xin, H * 4);
  e->backbone(1, &row, &pos, false, hidden_out);
  return 0;
}

int vcvn_test_acoustic(vcvn_engine* e, const float* h, const int32_t* codes, float* logits_out, float* text_out) {
  int row = e->max_rows;
  std::vector<float> hid(H), slot0(H);
  for (int s = 0; s < NVQ; ++s) {
    if (s == 0) {
      memcpy(e->x.data(), h, H * 4);
      for (int c = 0; c < H; ++c) e->x[H + c] = bf(e->w.etext[(size_t)SGS * H + c]);
    } else {
      const uint16_t* em = e->w.eaudio + ((size_t)(s - 1) * AV + codes[s - 1]) * H;
      for (int c = 0; c < H; ++c) e->x[c] = bf(em[c]);
    }
    e->acoustic_step(1, s, &row, hid.data(), s == 0 ? slot0.data() : nullptr);
    if (s == 0) {
      e->text_heads(1, slot0.data(), e->tlogits.data());
      memcpy(text_out, e->tlogits.data(), TV * 4);
    }
    e->heads(1, s, hid.data(), logits_out + (size_t)s * AV);
  }
  return 0;
}

}  // extern "C"

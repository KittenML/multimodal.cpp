// MOSS-Nano streaming codec decoder, native fp32 (see moss_codec.h for the semantics and exactness contract).
// Build flags: -O3 -mavx2 -mfma -ffp-contract=off (elementwise math unfused, like the ONNX graph; GEMMs and
// dot products use explicit FMA with a fixed per-row K order).
#include "moss_codec.h"

#include "../mapped_pack.h"
#if !defined(__aarch64__)
#include <immintrin.h>
#endif

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <unordered_map>

#if defined(__aarch64__)  // arm64 (vieneu-phone): NEON GEMM + the 8-lane AVX subset on NEON (same op order)
#include "../../../../kernels/cpu/vieneu/vn_avx2_neon.h"
#include "../../../../kernels/cpu/vieneu/vn_kernels_neon.h"
#else
#include "../../../../kernels/cpu/vieneu/vn_kernels.h"
#endif

namespace vcmc {

namespace {

constexpr int D = 256, NH = 4, HD = 64, FF = 1024, CB = 1024, CBD = 8, RVQ = 512, CODE = 768;
constexpr int TMAX = 256;  // max steps per stage sub-chunk (KV buffer slack)

struct StageSpec {
  int in, out, layers, ctx, steps_per_frame;
};
constexpr StageSpec kSt[4] = {{192, 768, 4, 500, 4}, {384, 768, 2, 800, 8}, {384, 768, 2, 1200, 16}, {384, 240, 4, 1600, 32}};

// sqrt(1 / sqrt(64)) as the graph computes it in fp32: q and k are each scaled by it before q.k^T.
const float kQKScale = std::sqrt(1.0f / std::sqrt(64.0f));
constexpr float kLnEps = 9.999999747378752e-06f;

struct Entry { char name[64]; uint32_t dtype, ndim; uint64_t shape[4]; uint64_t offset, nbytes; };

// fp32 [K][N] row-major -> panels [N/16][K][16]
std::vector<float> to_panels(const float* W, int K, int N) {
  const int P = (N + 15) / 16;
  std::vector<float> out((size_t)P * K * 16, 0.f);
  for (int p = 0; p < P; ++p)
    for (int k = 0; k < K; ++k)
      for (int c = 0; c < 16; ++c) {
        int n = p * 16 + c;
        out[((size_t)p * K + k) * 16 + c] = n < N ? W[(size_t)k * N + n] : 0.f;
      }
  return out;
}

struct Mat {  // GEMM weight in panels
  int K = 0, N = 0;
  std::vector<float> p;
};

}  // namespace

struct Layer {
  std::vector<float> ln1w, ln1b, ln2w, ln2b, ls1, ls2;
  Mat qkv, o, fc1, fc2;
};
struct StageW {
  Mat in, out;
  std::vector<Layer> layers;
};
struct Weights {
  std::vector<float> cb[kCodebooks], qw[kCodebooks], qb[kCodebooks];  // cb [1024][8], qw [512][8], qb [512]
  std::vector<float> qoutw, qoutb;                                    // [768][512], [768]
  StageW st[4];
  size_t bytes = 0;
};

// One layer's K/V history. K is kept pre-scaled (k_rot * kQKScale, the value the graph multiplies into q.k^T)
// in 8-position tiles [head][tile][64][8]; V is [head][pos][64]. Index i holds position start + i.
struct KV {
  int cap = 0;    // positions (multiple of 8)
  int start = 0;  // position of index 0 (multiple of 8)
  int n = 0;      // filled positions
  std::vector<float> k, v;
  void init(int ctx) {
    cap = ((ctx + TMAX + 8) + 7) / 8 * 8;
    k.assign((size_t)NH * cap * HD, 0.f);
    v.assign((size_t)NH * cap * HD, 0.f);
    start = 0;
    n = 0;
  }
  float* ktile(int h, int idx) { return k.data() + ((size_t)h * cap + (size_t)(idx / 8) * 8) * HD; }
  float* vrow(int h, int idx) { return v.data() + ((size_t)h * cap + idx) * HD; }
  // make room for T new positions [pos, pos+T) keeping every position >= pos - ctx + 1
  void reserve(int pos, int T, int ctx) {
    if (pos + T - start <= cap) return;
    int keep_from = std::max(start, pos - ctx + 1);
    int shift = (keep_from - start) / 8 * 8;
    int keep = n - shift;
    for (int h = 0; h < NH; ++h) {
      float* kb = k.data() + (size_t)h * cap * HD;
      float* vb = v.data() + (size_t)h * cap * HD;
      std::memmove(kb, kb + (size_t)shift * HD, (size_t)((keep + 7) / 8 * 8) * HD * sizeof(float));
      std::memmove(vb, vb + (size_t)shift * HD, (size_t)keep * HD * sizeof(float));
    }
    start += shift;
    n = keep;
  }
};

struct Stream {
  int pos[4] = {0, 0, 0, 0};
  std::vector<KV> kv[4];
  // workspace
  std::vector<float> x, h, a, qkv, att, y, f, out, lat;
  std::vector<float> rope;  // [T][32][2] cos/sin of the current stage's positions
};

void destroy_stream(Stream* s) { delete s; }

Codec::~Codec() = default;

size_t Codec::weight_bytes() const { return w_ ? w_->bytes : 0; }

std::unique_ptr<Codec> Codec::load(const std::string& path, std::string* err) {
  vcvn::MappedPack mapping;
  if (!mapping.open(path)) { if (err) *err = "cannot map codec pack " + path; return nullptr; }
  const char* p = mapping.data();
  const size_t size = mapping.size();
  std::unique_ptr<Codec> c(new Codec());
  c->w_.reset(new Weights());
  Weights& W = *c->w_;
  bool ok = true;
  std::string why;
  do {
    if (size < 16 || memcmp(p, "VCPKv001", 8) != 0) { ok = false; why = "bad codec pack magic"; break; }
    uint64_t ne;
    memcpy(&ne, p + 8, 8);
    std::unordered_map<std::string, const Entry*> idx;
    const Entry* e = (const Entry*)(p + 16);
    for (uint64_t i = 0; i < ne; ++i) idx[std::string(e[i].name)] = &e[i];
    auto get = [&](const std::string& name, size_t count) -> const float* {
      auto it = idx.find(name);
      if (it == idx.end() || it->second->dtype != 0 || it->second->nbytes != count * 4 ||
          it->second->offset + it->second->nbytes > size) {
        ok = false;
        why = "codec pack: missing or bad tensor " + name;
        return nullptr;
      }
      return (const float*)(p + it->second->offset);
    };
    auto vec = [&](const std::string& name, size_t count) {
      const float* f = get(name, count);
      return f ? std::vector<float>(f, f + count) : std::vector<float>(count, 0.f);
    };
    auto mat = [&](const std::string& name, int K, int N) {
      Mat m;
      m.K = K;
      m.N = N;
      const float* f = get(name, (size_t)K * N);
      if (f) m.p = to_panels(f, K, N);
      return m;
    };
    for (int q = 0; q < kCodebooks; ++q) {
      W.cb[q] = vec("q.cb." + std::to_string(q), CB * CBD);
      W.qw[q] = vec("q.w." + std::to_string(q), RVQ * CBD);
      W.qb[q] = vec("q.b." + std::to_string(q), RVQ);
    }
    W.qoutw = vec("q.out.w", (size_t)CODE * RVQ);
    W.qoutb = vec("q.out.b", CODE);
    for (int s = 0; s < 4; ++s) {
      std::string S = "s" + std::to_string(s);
      W.st[s].in = mat(S + ".in", kSt[s].in, D);
      W.st[s].out = mat(S + ".out", D, kSt[s].out);
      W.st[s].layers.resize(kSt[s].layers);
      for (int j = 0; j < kSt[s].layers; ++j) {
        std::string L = S + ".l" + std::to_string(j) + ".";
        Layer& l = W.st[s].layers[j];
        l.ln1w = vec(L + "ln1.w", D); l.ln1b = vec(L + "ln1.b", D);
        l.ln2w = vec(L + "ln2.w", D); l.ln2b = vec(L + "ln2.b", D);
        l.ls1 = vec(L + "ls1", D); l.ls2 = vec(L + "ls2", D);
        l.qkv = mat(L + "qkv", D, 3 * D);
        l.o = mat(L + "o", D, D);
        l.fc1 = mat(L + "fc1", D, FF);
        l.fc2 = mat(L + "fc2", FF, D);
      }
    }
  } while (false);
  if (!ok) { if (err) *err = why; return nullptr; }
  size_t b = 0;
  for (int q = 0; q < kCodebooks; ++q) b += (W.cb[q].size() + W.qw[q].size() + W.qb[q].size()) * 4;
  b += (W.qoutw.size() + W.qoutb.size()) * 4;
  for (auto& s : W.st) {
    b += (s.in.p.size() + s.out.p.size()) * 4;
    for (auto& l : s.layers) b += (l.qkv.p.size() + l.o.p.size() + l.fc1.p.size() + l.fc2.p.size() + 6 * D) * 4;
  }
  W.bytes = b;
  return c;
}

StreamPtr Codec::new_stream() const {
  StreamPtr s(new Stream());
  for (int st = 0; st < 4; ++st) {
    s->kv[st].resize(kSt[st].layers);
    for (auto& kv : s->kv[st]) kv.init(kSt[st].ctx);
  }
  return s;
}

namespace {

constexpr int RB = 48;  // GEMM row block per task (multiple of 6)

// C[M,N] = A[M,K] x W (panels). Tasks = row blocks x panels; each row's result is independent of the split.
void gemm(const float* A, int M, const Mat& W, float* C, Par& par) {
  const int P = (W.N + 15) / 16;
  const int nrb = (M + RB - 1) / RB;
  const int ldc = P * 16;
  par.run(nrb * P, [&](int t) {
    int rb = t / P, pnl = t % P;
    int m0 = rb * RB, m1 = std::min(M, m0 + RB);
    vn::gemm_f32_panels(A + (size_t)m0 * W.K, W.K, m1 - m0, W.p.data(), W.K, pnl, pnl + 1, C + (size_t)m0 * ldc, ldc);
  });
}

// ORT LayerNormalization (opset 17, float): mean and E[x^2] accumulated in float, var = E[x^2] - mean^2.
inline void layernorm_row(const float* x, const float* w, const float* b, float* y) {
  float mean = 0.f, msq = 0.f;
  for (int i = 0; i < D; ++i) { mean += x[i]; msq += x[i] * x[i]; }
  mean = mean / (float)D;
  float denom = std::sqrt(msq / (float)D - mean * mean + kLnEps);
  for (int i = 0; i < D; ++i) y[i] = (x[i] - mean) / denom * w[i] + b[i];
}

struct RopeTable {
  float freq[HD / 2];
  RopeTable() {
    // graph: exp(range(32) * (1/64 * -18.42068099975586)) in fp32
    const float m = (1.0f / 64.0f) * -18.42068099975586f;
    for (int i = 0; i < HD / 2; ++i) freq[i] = std::exp((float)i * m);
  }
};
const RopeTable& rope_table() {
  static RopeTable t;
  return t;
}

// one head of one row in place: interleaved pairs (x0, x1) -> (x0 c - x1 s, x0 s + x1 c)
inline void rope_fill(float* cs, float pos) {
  const RopeTable& rt = rope_table();
  for (int i = 0; i < HD / 2; ++i) {
    float ang = rt.freq[i] * pos;
    cs[2 * i] = std::cos(ang);
    cs[2 * i + 1] = std::sin(ang);
  }
}
inline void rope_head_cs(float* x, const float* cs) {
  for (int i = 0; i < HD / 2; ++i) {
    float c = cs[2 * i], s = cs[2 * i + 1];
    float x0 = x[2 * i], x1 = x[2 * i + 1];
    float a = x0 * c, b = x1 * s, d = x0 * s, e = x1 * c;
    x[2 * i] = a - b;
    x[2 * i + 1] = d + e;
  }
}
[[maybe_unused]] inline void rope_head(float* x, float pos) {
  const RopeTable& rt = rope_table();
  for (int i = 0; i < HD / 2; ++i) {
    float ang = rt.freq[i] * pos;
    float c = std::cos(ang), s = std::sin(ang);
    float x0 = x[2 * i], x1 = x[2 * i + 1];
    float a = x0 * c, b = x1 * s, d = x0 * s, e = x1 * c;
    x[2 * i] = a - b;
    x[2 * i + 1] = d + e;
  }
}

constexpr int QB = 4;  // queries per attention block

// Attention for queries t in [t0, t1) of one head. Q rows at qkv (stride 3*D), positions pos0 + t.
// Writes att[t][h*64 .. +64]. Each query's arithmetic depends only on its own q, its window and the cache.
void attend(KV& kv, int h, const float* qkv, int t0, int t1, int pos0, int ctx, float* att, std::vector<float>& sc) {
  for (int tb = t0; tb < t1; tb += QB) {
    const int nq = std::min(QB, t1 - tb);
    alignas(32) float qs[QB][HD];
    int lo[QB], hi[QB];
    for (int q = 0; q < nq; ++q) {
      const float* src = qkv + (size_t)(tb + q) * 3 * D + h * HD;
      for (int d = 0; d < HD; ++d) qs[q][d] = src[d] * kQKScale;
      int p = pos0 + tb + q;
      lo[q] = std::max(0, p - ctx + 1);
      hi[q] = p;
    }
    const int ilo = lo[0] - kv.start, ihi = hi[nq - 1] - kv.start;  // buffer index range (inclusive)
    const int tlo = ilo / 8, thi = ihi / 8;
    const int span = (thi - tlo + 1) * 8;
    if ((int)sc.size() < QB * span) sc.resize((size_t)QB * span);
    // scores: 8 keys x nq queries per tile, d ascending (one FMA chain per (query,key) lane)
    for (int tile = tlo; tile <= thi; ++tile) {
      const float* kt = kv.k.data() + ((size_t)h * kv.cap + (size_t)tile * 8) * HD;
      __m256 acc[QB];
      for (int q = 0; q < QB; ++q) acc[q] = _mm256_setzero_ps();
      for (int d = 0; d < HD; ++d) {
        __m256 kk = _mm256_loadu_ps(kt + d * 8);
        for (int q = 0; q < nq; ++q) acc[q] = _mm256_fmadd_ps(_mm256_broadcast_ss(&qs[q][d]), kk, acc[q]);
      }
      for (int q = 0; q < nq; ++q) _mm256_storeu_ps(&sc[(size_t)q * span + (tile - tlo) * 8], acc[q]);
    }
    for (int q = 0; q < nq; ++q) {
      float* s = &sc[(size_t)q * span + (lo[q] - kv.start - tlo * 8)];
      const int n = hi[q] - lo[q] + 1;
      float mx = -INFINITY;
      for (int j = 0; j < n; ++j) mx = s[j] > mx ? s[j] : mx;
      __m256 vm = _mm256_set1_ps(mx), vs = _mm256_setzero_ps();
      int j = 0;
      for (; j + 8 <= n; j += 8) {
        __m256 e = vn::exp256(_mm256_sub_ps(_mm256_loadu_ps(s + j), vm));
        _mm256_storeu_ps(s + j, e);
        vs = _mm256_add_ps(vs, e);
      }
      float sum = vn::hsum256(vs);
      for (; j < n; ++j) { s[j] = std::exp(s[j] - mx); sum += s[j]; }
      const float inv = 1.0f / sum;
      __m256 vinv = _mm256_set1_ps(inv);
      j = 0;
      for (; j + 8 <= n; j += 8) _mm256_storeu_ps(s + j, _mm256_mul_ps(_mm256_loadu_ps(s + j), vinv));
      for (; j < n; ++j) s[j] *= inv;
      // PV, j ascending
      __m256 o[8];
      for (int i = 0; i < 8; ++i) o[i] = _mm256_setzero_ps();
      const int ib = lo[q] - kv.start;
      for (int jj = 0; jj < n; ++jj) {
        const float* vr = kv.v.data() + ((size_t)h * kv.cap + ib + jj) * HD;
        __m256 pj = _mm256_set1_ps(s[jj]);
        for (int i = 0; i < 8; ++i) o[i] = _mm256_fmadd_ps(pj, _mm256_loadu_ps(vr + 8 * i), o[i]);
      }
      float* dst = att + (size_t)(tb + q) * D + h * HD;
      for (int i = 0; i < 8; ++i) _mm256_storeu_ps(dst + 8 * i, o[i]);
    }
  }
}

inline float gelu_erf(float x) { return (x * (std::erf(x / 1.4142135381698608f) + 1.0f)) * 0.5f; }

// erf(x) for 8 lanes: odd/even rational approximation on [-4, 4] (Eigen/TensorFlow generic_fast_erf_float
// coefficients), max abs error ~1e-7 against libm erff; erf(+-4) = +-1 in fp32 anyway.
inline __m256 erf256(__m256 x) {
  const __m256 c4 = _mm256_set1_ps(4.0f);
  x = _mm256_min_ps(_mm256_max_ps(x, _mm256_sub_ps(_mm256_setzero_ps(), c4)), c4);
  const __m256 x2 = _mm256_mul_ps(x, x);
  __m256 p = _mm256_set1_ps(-2.72614225801306e-10f);
  p = _mm256_fmadd_ps(p, x2, _mm256_set1_ps(2.77068142495902e-08f));
  p = _mm256_fmadd_ps(p, x2, _mm256_set1_ps(-2.10102402082508e-06f));
  p = _mm256_fmadd_ps(p, x2, _mm256_set1_ps(-5.69250639462346e-05f));
  p = _mm256_fmadd_ps(p, x2, _mm256_set1_ps(-7.34990630326855e-04f));
  p = _mm256_fmadd_ps(p, x2, _mm256_set1_ps(-2.95459980854025e-03f));
  p = _mm256_fmadd_ps(p, x2, _mm256_set1_ps(-1.60960333262415e-02f));
  p = _mm256_mul_ps(p, x);
  __m256 q = _mm256_set1_ps(-1.45660718464996e-05f);
  q = _mm256_fmadd_ps(q, x2, _mm256_set1_ps(-2.13374055278905e-04f));
  q = _mm256_fmadd_ps(q, x2, _mm256_set1_ps(-1.68282697438203e-03f));
  q = _mm256_fmadd_ps(q, x2, _mm256_set1_ps(-7.37332916720468e-03f));
  q = _mm256_fmadd_ps(q, x2, _mm256_set1_ps(-1.42647390514189e-02f));
  return _mm256_div_ps(p, q);
}
inline bool exact_erf() {
  static const bool e = [] { const char* v = getenv("VCMC_EXACT_ERF"); return v && v[0] == '1'; }();
  return e;
}
// GELU over a row: 8 lanes at a time with erf256 (same elementwise formula order as the graph)
inline void gelu_row(float* f, int n) {
  if (exact_erf()) {
    for (int i = 0; i < n; ++i) f[i] = gelu_erf(f[i]);
    return;
  }
  const __m256 inv_sqrt2 = _mm256_set1_ps(1.4142135381698608f), one = _mm256_set1_ps(1.0f), half = _mm256_set1_ps(0.5f);
  int i = 0;
  for (; i + 8 <= n; i += 8) {
    const __m256 x = _mm256_loadu_ps(f + i);
    const __m256 e = erf256(_mm256_div_ps(x, inv_sqrt2));
    _mm256_storeu_ps(f + i, _mm256_mul_ps(_mm256_mul_ps(x, _mm256_add_ps(e, one)), half));
  }
  for (; i < n; ++i) f[i] = gelu_erf(f[i]);
}

// One stage over T steps (T <= TMAX): x [T, in] -> out [T, out_dim]
void run_stage(const StageW& W, const StageSpec& S, std::vector<KV>& kvs, int& pos, const float* x, int T,
               float* out, Stream& st, Par& par) {
  st.h.resize((size_t)T * D);
  st.a.resize((size_t)T * D);
  st.qkv.resize((size_t)T * 3 * D);
  st.att.resize((size_t)T * D);
  st.y.resize((size_t)T * D);
  st.f.resize((size_t)T * FF);
  float* H = st.h.data();
  gemm(x, T, W.in, H, par);
  st.rope.resize((size_t)T * HD);
  for (int r = 0; r < T; ++r) rope_fill(st.rope.data() + (size_t)r * HD, (float)(pos + r));
  const int rows_per_task = 16;
  const int nrt = (T + rows_per_task - 1) / rows_per_task;
  for (size_t li = 0; li < W.layers.size(); ++li) {
    const Layer& L = W.layers[li];
    KV& kv = kvs[li];
    kv.reserve(pos, T, S.ctx);
    // LN1
    par.run(nrt, [&](int t) {
      for (int r = t * rows_per_task, e = std::min(T, r + rows_per_task); r < e; ++r)
        layernorm_row(H + (size_t)r * D, L.ln1w.data(), L.ln1b.data(), st.a.data() + (size_t)r * D);
    });
    gemm(st.a.data(), T, L.qkv, st.qkv.data(), par);
    // RoPE on q and k, append k (pre-scaled) and v to the cache
    const int base = pos - kv.start;  // buffer index of step 0
    par.run(nrt, [&](int t) {
      for (int r = t * rows_per_task, e = std::min(T, r + rows_per_task); r < e; ++r) {
        float* row = st.qkv.data() + (size_t)r * 3 * D;
        for (int h = 0; h < NH; ++h) {
          const float* cs = st.rope.data() + (size_t)r * HD;
          rope_head_cs(row + h * HD, cs);
          rope_head_cs(row + D + h * HD, cs);
          const int idx = base + r;
          float* kt = kv.k.data() + ((size_t)h * kv.cap + (size_t)(idx / 8) * 8) * HD;
          const float* ks = row + D + h * HD;
          for (int d = 0; d < HD; ++d) kt[d * 8 + (idx % 8)] = ks[d] * kQKScale;
          std::memcpy(kv.v.data() + ((size_t)h * kv.cap + idx) * HD, row + 2 * D + h * HD, HD * sizeof(float));
        }
      }
    });
    kv.n = pos + T - kv.start;
    // attention: tasks = head x query blocks of 16
    const int qblk = 16, nqb = (T + qblk - 1) / qblk;
    par.run(NH * nqb, [&](int t) {
      thread_local std::vector<float> sc;
      int h = t % NH, b = t / NH;
      attend(kv, h, st.qkv.data(), b * qblk, std::min(T, (b + 1) * qblk), pos, S.ctx, st.att.data(), sc);
    });
    gemm(st.att.data(), T, L.o, st.y.data(), par);
    // H += ls1 * Y ; A = LN2(H)
    par.run(nrt, [&](int t) {
      for (int r = t * rows_per_task, e = std::min(T, r + rows_per_task); r < e; ++r) {
        float* hr = H + (size_t)r * D;
        const float* yr = st.y.data() + (size_t)r * D;
        for (int i = 0; i < D; ++i) {
          float m = L.ls1[i] * yr[i];
          hr[i] = hr[i] + m;
        }
        layernorm_row(hr, L.ln2w.data(), L.ln2b.data(), st.a.data() + (size_t)r * D);
      }
    });
    gemm(st.a.data(), T, L.fc1, st.f.data(), par);
    par.run(nrt, [&](int t) {
      for (int r = t * rows_per_task, e = std::min(T, r + rows_per_task); r < e; ++r) {
        float* fr = st.f.data() + (size_t)r * FF;
        gelu_row(fr, FF);
      }
    });
    gemm(st.f.data(), T, L.fc2, st.y.data(), par);
    par.run(nrt, [&](int t) {
      for (int r = t * rows_per_task, e = std::min(T, r + rows_per_task); r < e; ++r) {
        float* hr = H + (size_t)r * D;
        const float* yr = st.y.data() + (size_t)r * D;
        for (int i = 0; i < D; ++i) {
          float m = L.ls2[i] * yr[i];
          hr[i] = hr[i] + m;
        }
      }
    });
  }
  pos += T;
  // output projection (N padded to 16 for 240 -> 240 exactly divisible)
  const int P = (W.out.N + 15) / 16;
  if (P * 16 == W.out.N) {
    gemm(H, T, W.out, out, par);
  } else {
    std::vector<float> tmp((size_t)T * P * 16);
    gemm(H, T, W.out, tmp.data(), par);
    for (int r = 0; r < T; ++r) std::memcpy(out + (size_t)r * W.out.N, tmp.data() + (size_t)r * P * 16, W.out.N * 4);
  }
}

}  // namespace

void Codec::decode(Stream& s, const int32_t* codes, int n, float* mono, float* stereo, Par& par) const {
  if (n <= 0) return;
  const Weights& W = *w_;
  // ---- dequantize: n frames -> lat [n][768] ----
  s.lat.resize((size_t)n * CODE);
  par.run(n, [&](int f) {
    float acc[RVQ];
    for (int o = 0; o < RVQ; ++o) acc[o] = 0.f;
    for (int q = 0; q < kCodebooks; ++q) {
      int c = codes[(size_t)f * kCodebooks + q];
      c = c < 0 ? 0 : (c >= CB ? CB - 1 : c);
      const float* e = W.cb[q].data() + (size_t)c * CBD;
      const float* w = W.qw[q].data();
      for (int o = 0; o < RVQ; ++o) {
        float y = 0.f;
        for (int k = 0; k < CBD; ++k) y = std::fma(w[o * CBD + k], e[k], y);
        y = y + W.qb[q][o];
        acc[o] = acc[o] + y;
      }
    }
    float* z = s.lat.data() + (size_t)f * CODE;
    for (int o = 0; o < CODE; ++o) {
      const float* w = W.qoutw.data() + (size_t)o * RVQ;
      __m256 a0 = _mm256_setzero_ps();
      for (int k = 0; k < RVQ; k += 8) a0 = _mm256_fmadd_ps(_mm256_loadu_ps(w + k), _mm256_loadu_ps(acc + k), a0);
      z[o] = vn::hsum256(a0) + W.qoutb[o];
    }
  });
  // ---- stage 0 input: patch 4 (768 -> 4 x 192) ----
  // Stages run in sub-chunks of at most TMAX steps of the last stage; frames per sub-chunk = TMAX / 32.
  const int fpc = TMAX / kSt[3].steps_per_frame;  // 8 frames
  for (int f0 = 0; f0 < n; f0 += fpc) {
    const int nf = std::min(fpc, n - f0);
    int T = nf * 4;
    s.x.resize((size_t)T * 192);
    for (int t = 0; t < nf; ++t)
      for (int h = 0; h < 4; ++h)
        for (int c = 0; c < 192; ++c)
          s.x[(size_t)(4 * t + h) * 192 + c] = s.lat[(size_t)(f0 + t) * CODE + c * 4 + h];
    for (int st = 0; st < 4; ++st) {
      const StageSpec& S = kSt[st];
      s.out.resize((size_t)T * S.out);
      run_stage(W.st[st], S, s.kv[st], s.pos[st], s.x.data(), T, s.out.data(), s, par);
      if (st < 3) {  // patch 2: [T, 768] -> [2T, 384]
        s.x.resize((size_t)2 * T * 384);
        for (int t = 0; t < T; ++t)
          for (int h = 0; h < 2; ++h)
            for (int c = 0; c < 384; ++c) s.x[(size_t)(2 * t + h) * 384 + c] = s.out[(size_t)t * 768 + c * 2 + h];
        T *= 2;
      }
    }
    // patch 240 + channel de-interleave: flat[240 t + h] = out[t][h]; L = flat[2i], R = flat[2i+1]
    const size_t ns = (size_t)nf * kSamplesPerFrame;
    float* m = mono + (size_t)f0 * kSamplesPerFrame;
    const float* flat = s.out.data();
    for (size_t i = 0; i < ns; ++i) {
      float l = flat[2 * i], r = flat[2 * i + 1];
      m[i] = (l + r) / 2.0f;
    }
    if (stereo) std::memcpy(stereo + (size_t)f0 * kSamplesPerFrame * 2, flat, ns * 2 * sizeof(float));
  }
}

}  // namespace vcmc

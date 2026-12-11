// Multimodal.cpp IndicConformer 600M HIP engine (F32 class), initial lane prototype (indic-hip).
// PCM16-as-float in -> CTC frame ids out. Frontend, subsampling, 24 FastConformer layers and the CTC head all run
// on the GPU; requests in one call are packed varlen (no padding). GEMMs: rocBLAS SGEMM (FP32). Optional hipGraph
// replay per (batch layout) keyed cache. C ABI at the bottom (models/indic/hip/indic_engine.h).
#include <hip/hip_runtime.h>
#define ROCBLAS_BETA_FEATURES_API   // rocblas_gemm_ex_get_solutions (solution tuning)
#include <rocblas/rocblas.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <cstdlib>
#include <fstream>
#include <iterator>
#include <map>
#include <tuple>
#include <memory>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <vector>

#include "../../../kernels/hip/indic/indic_kernels.h"
#include "../../../kernels/hip/indic/sgemm_nt.h"
#include "../../../kernels/hip/indic/indic_rnnt.h"
#include "indic_engine.h"

namespace {

using vci::kHop; using vci::AQ; using vci::kH;

#define HIPC(x) do { hipError_t e_ = (x); if (e_ != hipSuccess) throw std::runtime_error(std::string(#x) + ": " + hipGetErrorString(e_)); } while (0)
#define BLASC(x) do { rocblas_status s_ = (x); if (s_ != rocblas_status_success) throw std::runtime_error(std::string(#x) + ": " + rocblas_status_to_string(s_)); } while (0)

// ---- minimal JSON reader for the pack header (flat, trusted, produced by make_pack.py)
struct TensorInfo { size_t offset; std::vector<int64_t> shape; };

static size_t skip_ws(const std::string& s, size_t i) { while (i < s.size() && isspace((unsigned char)s[i])) ++i; return i; }

static std::map<std::string, TensorInfo> parse_tensors(const std::string& js) {
  std::map<std::string, TensorInfo> out;
  size_t p = js.find("\"tensors\"");
  if (p == std::string::npos) throw std::runtime_error("pack: no tensors");
  p = js.find('{', p) + 1;
  while (true) {
    p = skip_ws(js, p);
    if (js[p] == '}') break;
    if (js[p] == ',') { ++p; continue; }
    size_t q = js.find('"', p + 1);
    std::string name = js.substr(p + 1, q - p - 1);
    size_t o = js.find("\"offset\"", q);
    size_t c = js.find(':', o);
    TensorInfo ti;
    ti.offset = std::stoull(js.substr(c + 1));
    size_t sh = js.find('[', js.find("\"shape\"", o));
    size_t she = js.find(']', sh);
    std::string dims = js.substr(sh + 1, she - sh - 1);
    size_t a = 0;
    while (a < dims.size()) {
      size_t e = dims.find(',', a);
      if (e == std::string::npos) e = dims.size();
      std::string tok = dims.substr(a, e - a);
      if (tok.find_first_not_of(" ") != std::string::npos) ti.shape.push_back(std::stoll(tok));
      a = e + 1;
    }
    out[name] = ti;
    p = js.find('}', she) + 1;
  }
  return out;
}

static std::vector<int> parse_lang_cols(const std::string& js, const std::string& lang) {
  size_t p = js.find("\"languages\"");
  if (p == std::string::npos) throw std::runtime_error("pack: no languages");
  p = js.find("\"" + lang + "\"", p);
  if (p == std::string::npos) throw std::runtime_error("pack: unknown language " + lang);
  size_t a = js.find('[', p), b = js.find(']', a);
  std::vector<int> cols;
  std::string s = js.substr(a + 1, b - a - 1);
  size_t i = 0;
  while (i < s.size()) {
    size_t e = s.find(',', i);
    if (e == std::string::npos) e = s.size();
    cols.push_back(std::stoi(s.substr(i, e - i)));
    i = e + 1;
  }
  return cols;
}

// every language of meta.languages, in pack order: {"as": [257 global columns], "bn": [...], ...}
static std::vector<std::pair<std::string, std::vector<int>>> parse_all_langs(const std::string& js) {
  std::vector<std::pair<std::string, std::vector<int>>> out;
  size_t p = js.find("\"languages\"");
  if (p == std::string::npos) throw std::runtime_error("pack: no languages");
  p = js.find('{', p) + 1;
  while (true) {
    p = skip_ws(js, p);
    if (p >= js.size()) throw std::runtime_error("pack: truncated languages");
    if (js[p] == '}') break;
    if (js[p] == ',') { ++p; continue; }
    const size_t q = js.find('"', p + 1);
    std::string name = js.substr(p + 1, q - p - 1);
    const size_t a = js.find('[', q), b = js.find(']', a);
    std::vector<int> cols;
    const std::string body = js.substr(a + 1, b - a - 1);
    size_t i = 0;
    while (i < body.size()) {
      size_t e = body.find(',', i);
      if (e == std::string::npos) e = body.size();
      cols.push_back(std::stoi(body.substr(i, e - i)));
      i = e + 1;
    }
    out.emplace_back(std::move(name), std::move(cols));
    p = b + 1;
  }
  return out;
}

static double json_num(const std::string& js, const std::string& key) {
  size_t p = js.find("\"" + key + "\"");
  if (p == std::string::npos) throw std::runtime_error("pack: missing " + key);
  return std::stod(js.substr(js.find(':', p) + 1));
}

struct Layer {
  const float *ln_ff1_w, *ln_ff1_b, *ln_att_w, *ln_att_b, *ln_conv_w, *ln_conv_b, *ln_ff2_w, *ln_ff2_b, *ln_out_w, *ln_out_b;
  const float *ff1_w1, *ff1_b1, *ff1_w2, *ff1_b2, *ff2_w1, *ff2_b1, *ff2_w2, *ff2_b2;
  const float *qkv_w, *qkv_b, *o_w, *o_b, *pos_u, *pos_v;
  const float *pw1_w, *pw1_b, *dw_w, *dw_b, *pw2_w, *pw2_b;
  float* PP;  // linear_pos(pe) for relative offsets -(Tmax-1)..(Tmax-1)
};

// bitwise compare of n 32-bit words (pin_tune's invariance filter)
__global__ void count_diff_u32(const uint32_t* __restrict__ a, const uint32_t* __restrict__ b, size_t n, unsigned long long* d) {
  const size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (i < n && a[i] != b[i]) atomicAdd(d, 1ull);
}

static int vci_frames_of(int nsamp) {   // encoder frames for n samples (NeMo calc_length, 3 stride-2 convs)
  if (nsamp < 512) return 0;
  const int nf = nsamp / 160 + 1, t1 = (nf - 1) / 2 + 1, t2 = (t1 - 1) / 2 + 1;
  return (t2 - 1) / 2 + 1;
}

struct Engine {
  struct Layout;   // defined below; used by rnnt_run
  hipStream_t st{};
  rocblas_handle blas{};
  int n3max, bmax, tmax, nfmax, n1max, n2max;
  float preemph, guard, std_eps, ln_eps = 1e-5f, xscale = 32.f;
  float* wbuf = nullptr;                    // all pack tensors, device
  std::map<std::string, TensorInfo> tinfo;
  size_t data_start = 0;
  std::vector<Layer> L;
  const float *win, *dft_w, *mel_w;         // dft_w [514][400], mel_w [80][257] (transposed for Y = X W^T)
  float *head_w, *head_b; int ncol = 257;
  // all language heads (updated): heads_w[l] = 257 x 1024 rows of ctc.w for language l, heads_b[l] = 257 biases
  float *heads_w = nullptr, *heads_b = nullptr;
  std::vector<std::string> lang_names;
  std::string header_json;                  // the pack header (vocab, languages, frontend meta) for the plugin
  std::vector<int> batch_lang;              // per-request language index of the current call (empty = head_w)
  // ---- RNNT (updated; present when the pack has rnnt.* tensors) ----
  bool has_rnnt = false;
  const float *r_W1, *r_R0, *r_Rb0, *r_R1, *r_Wb1, *r_Rb1, *r_je_w, *r_je_b, *r_jp_w, *r_jp_b;
  float* r_tab = nullptr;                   // [257][2560] layer-0 input table
  const float** r_post_w = nullptr;         // device arrays of per-language post-net pointers
  const float** r_post_b = nullptr;
  vci::RnntRow* r_rows = nullptr; vci::RnntRow* r_rows_h = nullptr;
  float *r_h, *r_c, *r_hn, *r_cn, *r_g;
  int* r_tok = nullptr; int* r_active = nullptr; int* r_active_h = nullptr;
  int r_cap = 0, rnnt_w = 16;
  std::vector<int> batch_dec;               // per-request decoder of the current call (0 CTC, 1 RNNT; empty = CTC)
  int last_rnnt_steps = 0;
  const float *c0w, *c0b, *c2w, *c2b, *c3w, *c3b, *c5w, *c5b, *c6w, *c6b, *ow, *ob;
  // activations
  float *pcm, *F, *S, *P, *X0, *A1, *A2a, *A2, *A3a, *A3, *Y, *X, *XN, *O, *Hh, *QKV, *ATT, *G, *U, *DW, *LG;
  int* ids;
  int* meta;                                // device copy of per-batch metadata
  std::vector<int> hmeta;                   // host staging (pinned not required for small sizes)
  int* hmeta_pinned = nullptr; size_t hmeta_cap = 0;
  float* hpcm_pinned = nullptr; size_t hpcm_cap = 0;
  int* hids_pinned = nullptr;
  bool timing = false; hipEvent_t ev[6]{}; float stage_ms[5] = {0, 0, 0, 0, 0};
  bool use_graph = false;
  std::unordered_map<std::string, hipGraphExec_t> graphs;
  size_t vram_bytes = 0;

  const float* T(const std::string& n) {
    auto it = tinfo.find(n);
    if (it == tinfo.end()) throw std::runtime_error("pack: missing tensor " + n);
    return wbuf + it->second.offset / sizeof(float);
  }
  std::vector<void*> allocs;   // every device allocation, freed in the destructor
  size_t arena_floats = 0;     // phase-shared activation arena (0 = VCI_NO_ALIAS)
  template <class Tp> Tp* dalloc(size_t n) {
    void* p; HIPC(hipMalloc(&p, n * sizeof(Tp))); vram_bytes += n * sizeof(Tp); allocs.push_back(p); return (Tp*)p;
  }

  // Pre-tune every 16-row M bucket <= kTuneMaxM for the encoder GEMM shapes at load time (buffers zeroed; timing
  // only). The bucket representative is its upper edge, the largest M that will use it.
  void pretune() {
    HIPC(hipMemsetAsync(XN, 0, (size_t)n3max * 1024 * 4, st)); HIPC(hipMemsetAsync(Hh, 0, (size_t)n3max * 4096 * 4, st));
    HIPC(hipMemsetAsync(ATT, 0, (size_t)n3max * 1024 * 4, st)); HIPC(hipMemsetAsync(A3, 0, (size_t)n3max * 2560 * 4, st));
    const Layer& l = L[0];
    struct S { const float* X; const float* W; float* Y; int N, K; };
    const S shapes[] = {{XN, l.ff1_w1, Hh, 4096, 1024}, {Hh, l.ff1_w2, O, 1024, 4096}, {XN, l.qkv_w, QKV, 3072, 1024},
                        {ATT, l.o_w, O, 1024, 1024}, {XN, l.pw1_w, G, 2048, 1024}, {A3, ow, Y, 1024, 2560},
                        {XN, head_w, LG, 257, 1024}};
    for (int Mb = 16; Mb <= std::min(kTuneMaxM, n3max); Mb += 16)
      for (const S& sh : shapes) blas_sol[std::make_tuple(Mb, sh.N, sh.K)] = pick_solution(sh.X, sh.W, sh.Y, Mb, sh.N, sh.K);
    HIPC(hipStreamSynchronize(st));
  }
  // own FP32 GEMM (vci::sgemm_nt): batch-invariant fixed reduction order, fused epilogues
  int gemm_mode = 0;   // 0 = rocBLAS + separate epilogues, 1 = own sgemm_nt everywhere, 2 = hybrid (own at small M)
  template <int BM, int BN, int BK, int TM, int TN, int E>
  void nt(const float* Xm, const float* W, const float* b, float* Ym, int M, int N, int K, int ldy, int split = 1) {
    dim3 g(N / BN, (M + BM - 1) / BM, split);
    hipLaunchKernelGGL((vci::sgemm_nt<BM, BN, BK, TM, TN, E>), g, dim3((BM / TM) * (BN / TN)), 0, st, Xm, W, b, Ym, M, N,
                       K / split, ldy, K);
  }
  template <int E>
  void gemm_nt(const float* Xm, const float* W, const float* b, float* Ym, int M, int N, int K, int ldy, int split = 1) {
    // tile choice from the S0 micro-bench (models/indic/hip/micro/gemm_bench.cpp); any choice gives identical bits
    if (M <= GEMM_SMALL_M && N >= 2048 && E == vci::EPI_BIAS_SWISH) nt<64, 64, 16, 8, 4, E>(Xm, W, b, Ym, M, N, K, ldy, split);
    else if (M <= GEMM_MID_M) nt<64, 64, 16, 4, 4, E>(Xm, W, b, Ym, M, N, K, ldy, split);
    else nt<64, 64, 16, 8, 4, E>(Xm, W, b, Ym, M, N, K, ldy, split);
  }
  int split_down = 4, split_1024 = 2, hybrid_max_m = 512;
  // Ablation attribution (rocprof is unavailable on WSL2): bit0 attention, bit1 dwconv, bit2 res_ln, bit3 encoder
  // GEMMs, bit4 swish/glu epilogue kernels, bit5 frontend+subsampling. Outputs are meaningless when non-zero.
  int skip = 0;
  bool attn_v2 = false;   // float4 attention variant (opt-in until screened)
  int GEMM_SMALL_M = 256, GEMM_MID_M = 1024;
  // rocBLAS solution tuning (TunableOp-style): per exact (M, N, K), time every Tensile solution rocBLAS lists for this
  // FP32 problem once and keep the fastest (solution 0 = rocBLAS's own heuristic choice). Off by default.
  bool blas_tune = false;
  std::string tune_file;
  bool tune_frozen = false;   // VCI_BLAS_TUNE_FROZEN=1: never tune inside a request (production mode)
  void load_tune_file() {
    FILE* f = fopen(tune_file.c_str(), "r");
    if (!f) return;
    int m, n, k, sol;
    while (fscanf(f, "%d %d %d %d", &m, &n, &k, &sol) == 4) blas_sol[std::make_tuple(m, n, k)] = sol;
    fclose(f);
  }
  static constexpr int kTuneMaxM = 512;   // tuned region: 16-row buckets up to 512 rows (c1..c4 encoder shapes)
  std::map<std::tuple<int, int, int>, int> blas_sol;
  std::map<std::string, std::pair<double, double>> tune_log;   // key -> (default us, best us)
  int pick_solution(const float* Xm, const float* W, float* Ym, int M, int N, int K) {
    const float one = 1.f, zero = 0.f;
    rocblas_int n = 0;
    auto get = [&](rocblas_int* list, rocblas_int* sz) {
      return rocblas_gemm_ex_get_solutions(blas, rocblas_operation_transpose, rocblas_operation_none, N, M, K, &one, W,
          rocblas_datatype_f32_r, K, Xm, rocblas_datatype_f32_r, K, &zero, Ym, rocblas_datatype_f32_r, N, Ym,
          rocblas_datatype_f32_r, N, rocblas_datatype_f32_r, rocblas_gemm_algo_solution_index, rocblas_gemm_flags_none, list, sz);
    };
    if (get(nullptr, &n) != rocblas_status_success || n <= 0) return 0;
    std::vector<rocblas_int> sols(n);
    if (get(sols.data(), &n) != rocblas_status_success) return 0;
    hipEvent_t a, b; HIPC(hipEventCreate(&a)); HIPC(hipEventCreate(&b));
    auto run = [&](int idx, int reps) -> double {
      HIPC(hipEventRecord(a, st));
      for (int r = 0; r < reps; ++r)
        if (rocblas_gemm_ex(blas, rocblas_operation_transpose, rocblas_operation_none, N, M, K, &one, W, rocblas_datatype_f32_r, K,
                            Xm, rocblas_datatype_f32_r, K, &zero, Ym, rocblas_datatype_f32_r, N, Ym, rocblas_datatype_f32_r, N,
                            rocblas_datatype_f32_r, rocblas_gemm_algo_solution_index, idx, rocblas_gemm_flags_none) != rocblas_status_success)
          return 1e30;
      HIPC(hipEventRecord(b, st)); HIPC(hipEventSynchronize(b));
      float ms; HIPC(hipEventElapsedTime(&ms, a, b)); return ms * 1000.0 / reps;
    };
    run(0, 1);
    const double t0 = run(0, 3);
    double best = t0; int bi = 0;
    for (rocblas_int s : sols) { run(s, 1); const double t = run(s, 3); if (t < best) { best = t; bi = s; } }
    (void)hipEventDestroy(a); (void)hipEventDestroy(b);
    tune_log[std::to_string(M) + "x" + std::to_string(N) + "x" + std::to_string(K)] = {t0, best};
    return bi;
  }
  // ---- batch-invariant rocBLAS (updated): ONE Tensile solution per (N, K), used at every M ----
  // A fixed Tensile kernel fixes each output element's K-reduction order (macro tile, depth-U, split-U and the unroll
  // do not depend on M; M only changes the grid), so a request's bits do not depend on how many rows share the GEMM,
  // i.e. on batch composition. rocBLAS's default heuristic and the per-M tuned table pick DIFFERENT kernels per M,
  // which is why they are not invariant. Atomics are disallowed (a global split-U with atomic adds would make the
  // order run-dependent). The solution per shape is chosen offline by pin_tune() (best mean time ratio over a probe
  // set of M) and shipped as "0 N K solution" lines in the pack's .blas.tsv.
  bool blas_pinned = false;
  long pin_misses = 0;            // pinned-mode GEMMs that used the default heuristic (not invariant); must stay 0
  bool pin_record = false;        // record (N, K) -> buffers and the largest M seen (pin_tune's synthetic forward)
  struct ShapeRec { const float* X; const float* W; float* Y; int Mmax; };
  std::map<std::pair<int, int>, ShapeRec> pin_shapes;
  void set_atomics(bool allowed) {
    BLASC(rocblas_set_atomics_mode(blas, allowed ? rocblas_atomics_allowed : rocblas_atomics_not_allowed));
  }
  bool list_solutions(const float* Xm, const float* W, float* Ym, int M, int N, int K, std::vector<rocblas_int>* out) {
    const float one = 1.f, zero = 0.f;
    rocblas_int n = 0;
    auto get = [&](rocblas_int* list, rocblas_int* sz) {
      return rocblas_gemm_ex_get_solutions(blas, rocblas_operation_transpose, rocblas_operation_none, N, M, K, &one, W,
          rocblas_datatype_f32_r, K, Xm, rocblas_datatype_f32_r, K, &zero, Ym, rocblas_datatype_f32_r, N, Ym,
          rocblas_datatype_f32_r, N, rocblas_datatype_f32_r, rocblas_gemm_algo_solution_index, rocblas_gemm_flags_none, list, sz);
    };
    if (get(nullptr, &n) != rocblas_status_success || n <= 0) return false;
    out->resize(n);
    if (get(out->data(), &n) != rocblas_status_success) return false;
    out->resize(n);
    std::sort(out->begin(), out->end());
    return true;
  }
  double time_solution(const float* Xm, const float* W, float* Ym, int M, int N, int K, int idx, int reps) {
    const float one = 1.f, zero = 0.f;
    hipEvent_t a, b; HIPC(hipEventCreate(&a)); HIPC(hipEventCreate(&b));
    double us = 1e30;
    auto call = [&]() {
      return idx == 0 ? rocblas_sgemm(blas, rocblas_operation_transpose, rocblas_operation_none, N, M, K, &one, W, K, Xm, K, &zero, Ym, N)
                      : rocblas_gemm_ex(blas, rocblas_operation_transpose, rocblas_operation_none, N, M, K, &one, W, rocblas_datatype_f32_r, K,
                                        Xm, rocblas_datatype_f32_r, K, &zero, Ym, rocblas_datatype_f32_r, N, Ym, rocblas_datatype_f32_r, N,
                                        rocblas_datatype_f32_r, rocblas_gemm_algo_solution_index, idx, rocblas_gemm_flags_none);
    };
    if (call() == rocblas_status_success) {   // warm-up (first call loads the code object)
      HIPC(hipEventRecord(a, st));
      bool ok = true;
      for (int r = 0; r < reps && ok; ++r) ok = call() == rocblas_status_success;
      HIPC(hipEventRecord(b, st)); HIPC(hipEventSynchronize(b));
      float ms; HIPC(hipEventElapsedTime(&ms, a, b));
      if (ok) us = ms * 1000.0 / reps;
    }
    (void)hipEventDestroy(a); (void)hipEventDestroy(b);
    return us;
  }
  // Y[M,N] = X[M,K] * W[N,K]^T (row-major), FP32
  void gemm(const float* Xm, const float* W, float* Ym, int M, int N, int K) {
    const float one = 1.f, zero = 0.f;
    if (pin_record) {
      ShapeRec& r = pin_shapes[std::make_pair(N, K)];
      if (M > r.Mmax) r = ShapeRec{Xm, W, Ym, M};
    }
    if (blas_pinned) {
      auto it = blas_sol.find(std::make_tuple(0, N, K));
      if (it != blas_sol.end() && it->second != 0 &&
          rocblas_gemm_ex(blas, rocblas_operation_transpose, rocblas_operation_none, N, M, K, &one, W, rocblas_datatype_f32_r, K,
                          Xm, rocblas_datatype_f32_r, K, &zero, Ym, rocblas_datatype_f32_r, N, Ym, rocblas_datatype_f32_r, N,
                          rocblas_datatype_f32_r, rocblas_gemm_algo_solution_index, it->second, rocblas_gemm_flags_none) == rocblas_status_success)
        return;
      ++pin_misses;   // shape not pinned or solution refused: default heuristic (counted; invariance not guaranteed)
    } else if (blas_tune && !capturing && M <= kTuneMaxM) {
      // exact-M key: a solution tuned at a bucket edge (M=160) ran 30% slower at M=149 (S1 screens4), so each exact M
      // is tuned once, at first use (~25 ms per shape). Serving must warm every expected M first (rounds.py warms
      // every fixture at every level); an offline table for all M <= 512 is the production form (next sprint).
      auto key = std::make_tuple(M, N, K);
      auto it = blas_sol.find(key);
      if (it == blas_sol.end() && tune_frozen) it = blas_sol.emplace(key, 0).first;   // frozen table: unseen M -> default
      if (it == blas_sol.end()) {
        it = blas_sol.emplace(key, pick_solution(Xm, W, Ym, M, N, K)).first;
        if (!tune_file.empty()) {   // append so later (fresh) processes reuse it, like a TunableOp CSV / MIOpen find-db
          FILE* f = fopen(tune_file.c_str(), "a");
          if (f) { fprintf(f, "%d %d %d %d\n", M, N, K, it->second); fclose(f); }
        }
      }
      if (it->second != 0 &&
          rocblas_gemm_ex(blas, rocblas_operation_transpose, rocblas_operation_none, N, M, K, &one, W, rocblas_datatype_f32_r, K,
                          Xm, rocblas_datatype_f32_r, K, &zero, Ym, rocblas_datatype_f32_r, N, Ym, rocblas_datatype_f32_r, N,
                          rocblas_datatype_f32_r, rocblas_gemm_algo_solution_index, it->second, rocblas_gemm_flags_none) == rocblas_status_success)
        return;   // otherwise fall through to the default solution
    }
    BLASC(rocblas_sgemm(blas, rocblas_operation_transpose, rocblas_operation_none, N, M, K, &one, W, K, Xm, K, &zero, Ym, N));
  }

  Engine(const char* pack_path, const char* lang, int n3max_, int bmax_, int tmax_) : n3max(n3max_), bmax(bmax_), tmax(tmax_) {
    struct LoadGuard {
      Engine* engine;
      ~LoadGuard() { if (engine) engine->release(); }
    } load_guard{this};
    HIPC(hipStreamCreateWithFlags(&st, hipStreamNonBlocking));
    BLASC(rocblas_create_handle(&blas));
    BLASC(rocblas_set_stream(blas, st));
    std::ifstream f(pack_path, std::ios::binary);
    if (!f) throw std::runtime_error(std::string("cannot open pack ") + pack_path);
    char magic[8]; uint64_t hl;
    if (!f.read(magic, 8) || !f.read(reinterpret_cast<char*>(&hl), 8)) throw std::runtime_error("pack: incomplete header");
    if (memcmp(magic, "VCPK0001", 8) != 0) throw std::runtime_error("bad pack magic");
    std::string js(hl, '\0');
    if (!f.read(js.data(), hl)) throw std::runtime_error("pack: incomplete metadata");
    header_json = js;
    tinfo = parse_tensors(js);
    data_start = (size_t)json_num(js, "data_start");
    preemph = (float)json_num(js, "preemph"); guard = (float)json_num(js, "log_guard"); std_eps = (float)json_num(js, "std_eps");
    f.seekg(0, std::ios::end);
    const auto end = f.tellg();
    if (end < 0 || static_cast<size_t>(end) <= data_start) throw std::runtime_error("pack: missing data");
    const size_t total = static_cast<size_t>(end) - data_start;
    if (total % sizeof(float) != 0) throw std::runtime_error("pack: unaligned data");
    auto read_pack = [&](size_t offset, void* dst, size_t bytes) {
      if (offset > total || bytes > total - offset || !f.seekg(data_start + offset) ||
          !f.read(static_cast<char*>(dst), bytes))
        throw std::runtime_error("pack: incomplete tensor data");
    };
    auto upload = [&](void* dst, const void* src, size_t bytes) {
      HIPC(hipMemcpyAsync(dst, src, bytes, hipMemcpyHostToDevice, st));
      HIPC(hipStreamSynchronize(st));  // The next read may reuse this host buffer.
    };
    wbuf = dalloc<float>(total / sizeof(float));
    {
      constexpr size_t chunk_bytes = 32 * 1024 * 1024;
      std::vector<char> host(std::min(total, chunk_bytes));
      for (size_t offset = 0; offset < total; offset += host.size()) {
        const size_t bytes = std::min(host.size(), total - offset);
        read_pack(offset, host.data(), bytes);
        upload(reinterpret_cast<char*>(wbuf) + offset, host.data(), bytes);
      }
    }
    auto read_tensor = [&](const std::string& name, std::vector<float>& tensor) {
      read_pack(tinfo.at(name).offset, tensor.data(), tensor.size() * sizeof(float));
    };
    // pointwise_conv1: interleave the GLU halves (row 2c = a_c, row 2c+1 = g_c) so a GEMM epilogue (or the glu
    // kernel) sees each (a, g) pair in adjacent columns. Retain only one layer's tensors on the host.
    {
      std::vector<float> w((size_t)2048 * 1024), b(2048), tw(w.size()), tb(b.size());
      for (int i = 0; i < 24; ++i) {
        const std::string p = "L" + std::to_string(i) + ".";
        read_tensor(p + "pw1.w", w);
        read_tensor(p + "pw1.b", b);
        for (int c = 0; c < 1024; ++c) {
          memcpy(&tw[(size_t)(2 * c) * 1024], w.data() + (size_t)c * 1024, 4096);
          memcpy(&tw[(size_t)(2 * c + 1) * 1024], w.data() + (size_t)(1024 + c) * 1024, 4096);
          tb[2 * c] = b[c]; tb[2 * c + 1] = b[1024 + c];
        }
        upload(reinterpret_cast<char*>(wbuf) + tinfo.at(p + "pw1.w").offset, tw.data(), tw.size() * sizeof(float));
        upload(reinterpret_cast<char*>(wbuf) + tinfo.at(p + "pw1.b").offset, tb.data(), tb.size() * sizeof(float));
      }
    }
    // frontend constants: DFT basis (window applied separately), transposed mel filterbank
    {
      std::vector<float> dft((size_t)514 * 400), melT((size_t)80 * 257);
      for (int m = 0; m < 257; ++m)
        for (int k = 0; k < 400; ++k) {
          const double ang = 2.0 * M_PI * (double)m * (double)(k + 56) / 512.0;
          dft[(size_t)m * 400 + k] = (float)std::cos(ang);
          dft[(size_t)(257 + m) * 400 + k] = (float)(-std::sin(ang));
        }
      std::vector<float> fb((size_t)257 * 80);
      HIPC(hipMemcpy(fb.data(), T("fe.melfb"), fb.size() * 4, hipMemcpyDeviceToHost));
      for (int m = 0; m < 257; ++m) for (int j = 0; j < 80; ++j) melT[(size_t)j * 257 + m] = fb[(size_t)m * 80 + j];
      float* d1 = dalloc<float>(dft.size()); float* d2 = dalloc<float>(melT.size());
      HIPC(hipMemcpy(d1, dft.data(), dft.size() * 4, hipMemcpyHostToDevice));
      HIPC(hipMemcpy(d2, melT.data(), melT.size() * 4, hipMemcpyHostToDevice));
      dft_w = d1; mel_w = d2; win = T("fe.window");
    }
    c0w = T("pre.c0.w"); c0b = T("pre.c0.b"); c2w = T("pre.c2.w"); c2b = T("pre.c2.b"); c3w = T("pre.c3.w"); c3b = T("pre.c3.b");
    c5w = T("pre.c5.w"); c5b = T("pre.c5.b"); c6w = T("pre.c6.w"); c6b = T("pre.c6.b"); ow = T("pre.out.w"); ob = T("pre.out.b");
    // language-sliced CTC heads (257 columns each, blank last). lang "*" = every language of the pack (plugin);
    // otherwise the one language (initial C ABI). Gathered on the host from the uploaded pack bytes.
    {
      std::vector<std::pair<std::string, std::vector<int>>> all;
      if (std::string(lang) == "*") all = parse_all_langs(js);
      else all.emplace_back(lang, parse_lang_cols(js, lang));
      const int nl = (int)all.size();
      const auto& shape = tinfo.at("ctc.w").shape;
      if (shape.size() != 2 || shape[1] != 1024 || shape[0] <= 0 ||
          static_cast<size_t>(shape[0]) > total / (1024 * sizeof(float)))
        throw std::runtime_error("pack: invalid CTC head shape");
      const size_t columns = static_cast<size_t>(shape[0]);
      std::vector<float> cw(columns * 1024), cb(columns);
      read_tensor("ctc.w", cw);
      read_tensor("ctc.b", cb);
      std::vector<float> hw((size_t)nl * 257 * 1024), hb((size_t)nl * 257);
      for (int l = 0; l < nl; ++l) {
        const std::vector<int>& cols = all[l].second;
        if ((int)cols.size() != 257) throw std::runtime_error("language mask must have 257 columns");
        for (int j = 0; j < 257; ++j) {
          if (cols[j] < 0 || static_cast<size_t>(cols[j]) >= columns) throw std::runtime_error("pack: invalid CTC language column");
          memcpy(&hw[((size_t)l * 257 + j) * 1024], cw.data() + (size_t)cols[j] * 1024, 4096);
          hb[(size_t)l * 257 + j] = cb[cols[j]];
        }
        lang_names.push_back(all[l].first);
      }
      heads_w = dalloc<float>(hw.size()); heads_b = dalloc<float>(hb.size());
      HIPC(hipMemcpy(heads_w, hw.data(), hw.size() * 4, hipMemcpyHostToDevice));
      HIPC(hipMemcpy(heads_b, hb.data(), hb.size() * 4, hipMemcpyHostToDevice));
      head_w = heads_w; head_b = heads_b;
    }
    // hipMemcpy from pageable memory / device-to-device may return before the DMA lands, and `st` is a
    // non-blocking stream that does not order after the null stream: wait for every upload before using weights.
    HIPC(hipDeviceSynchronize());
    // capacity
    nfmax = 8 * n3max + 8 * bmax; n1max = 4 * n3max + 4 * bmax; n2max = 2 * n3max + 2 * bmax;
    pcm = dalloc<float>((size_t)kHop * nfmax);
    A1 = nullptr;  // conv.0 output is never materialised (fused into sub_conv0_dw2)
    X = dalloc<float>((size_t)n3max * 1024); XN = dalloc<float>((size_t)n3max * 1024);   // live across phases
    ids = dalloc<int>(n3max);
    // Phase-scoped activations share one arena (updated; VRAM target <= 3,600 MiB). Lifetimes in forward():
    //   frontend:    pcm -> F -> S -> P -> X0
    //   subsampling: X0 -> A2a -> A2 -> A3a -> A3 -> Y -> X, XN
    //   layers+head: X, XN, O, Hh, QKV, ATT, G, U, DW, LG (RNNT: XN, Hh)
    // X0 sits at the arena start in both of its phases, so the frontend's F/S/P and the subsampling buffers overlap
    // only dead data; the layer buffers reuse everything once X/XN are written. VCI_NO_ALIAS=1 gives every buffer its
    // own allocation (parity tools that read intermediate buffers after a run).
    {
      const size_t nX0 = (size_t)nfmax * 80, nF = (size_t)nfmax * 400, nS = (size_t)nfmax * 514, nP = (size_t)nfmax * 257;
      const size_t nA2 = (size_t)n2max * 20 * 256, nA3 = (size_t)n3max * 10 * 256, nY = (size_t)n3max * 1024;
      const size_t nO = (size_t)4 * n3max * 1024, nH = (size_t)n3max * 4096, nQ = (size_t)n3max * 3072, n1 = (size_t)n3max * 1024,
                   nG = (size_t)n3max * 2048, nL = (size_t)n3max * 257;
      auto up = [](size_t n) { return (n + 63) / 64 * 64; };   // 256-byte alignment
      const size_t fe = up(nX0) + up(nF) + up(nS) + up(nP);
      const size_t sub = up(nX0) + 2 * up(nA2) + 2 * up(nA3) + up(nY);
      const size_t lay = up(nO) + up(nH) + up(nQ) + 4 * up(n1) + up(nG) + up(nL);
      const char* na = getenv("VCI_NO_ALIAS");
      if (na && na[0] == '1') {
        F = dalloc<float>(nF); S = dalloc<float>(nS); P = dalloc<float>(nP); X0 = dalloc<float>(nX0);
        A2a = dalloc<float>(nA2); A2 = dalloc<float>(nA2); A3a = dalloc<float>(nA3); A3 = dalloc<float>(nA3); Y = dalloc<float>(nY);
        O = dalloc<float>(nO); Hh = dalloc<float>(nH); QKV = dalloc<float>(nQ); ATT = dalloc<float>(n1); G = dalloc<float>(nG);
        U = dalloc<float>(n1); DW = dalloc<float>(n1); LG = dalloc<float>(nL);
      } else {
        float* ar = dalloc<float>(std::max(fe, std::max(sub, lay)));
        arena_floats = std::max(fe, std::max(sub, lay));
        float* q = ar;
        auto take = [&](size_t n) { float* r = q; q += up(n); return r; };
        X0 = take(nX0); F = take(nF); S = take(nS); P = take(nP);
        q = ar + up(nX0);
        A2a = take(nA2); A2 = take(nA2); A3a = take(nA3); A3 = take(nA3); Y = take(nY);
        q = ar;
        O = take(nO); Hh = take(nH); QKV = take(nQ); ATT = take(n1); G = take(nG); U = take(n1); DW = take(n1); LG = take(nL);
      }
    }
    meta = dalloc<int>(meta_capacity());
    HIPC(hipHostMalloc((void**)&hids_pinned, sizeof(int) * n3max, hipHostMallocDefault));
    // layers + PP tables
    const float* pe = T("pe");
    const int prow = 2 * tmax - 1;
    if (tmax > 5000) throw std::runtime_error("tmax > 5000");
    for (int i = 0; i < 24; ++i) {
      const std::string p = "L" + std::to_string(i) + ".";
      Layer l{};
      l.ln_ff1_w = T(p + "ln_ff1.w"); l.ln_ff1_b = T(p + "ln_ff1.b"); l.ln_att_w = T(p + "ln_att.w"); l.ln_att_b = T(p + "ln_att.b");
      l.ln_conv_w = T(p + "ln_conv.w"); l.ln_conv_b = T(p + "ln_conv.b"); l.ln_ff2_w = T(p + "ln_ff2.w"); l.ln_ff2_b = T(p + "ln_ff2.b");
      l.ln_out_w = T(p + "ln_out.w"); l.ln_out_b = T(p + "ln_out.b");
      l.ff1_w1 = T(p + "ff1.w1"); l.ff1_b1 = T(p + "ff1.b1"); l.ff1_w2 = T(p + "ff1.w2"); l.ff1_b2 = T(p + "ff1.b2");
      l.ff2_w1 = T(p + "ff2.w1"); l.ff2_b1 = T(p + "ff2.b1"); l.ff2_w2 = T(p + "ff2.w2"); l.ff2_b2 = T(p + "ff2.b2");
      l.qkv_w = T(p + "qkv.w"); l.qkv_b = T(p + "qkv.b"); l.o_w = T(p + "o.w"); l.o_b = T(p + "o.b");
      l.pos_u = T(p + "pos_u"); l.pos_v = T(p + "pos_v");
      l.pw1_w = T(p + "pw1.w"); l.pw1_b = T(p + "pw1.b"); l.dw_w = T(p + "dw.w"); l.dw_b = T(p + "dw.b");
      l.pw2_w = T(p + "pw2.w"); l.pw2_b = T(p + "pw2.b");
      l.PP = dalloc<float>((size_t)prow * 1024);
      // pe row for relative offset (j - i) is 4999 + (j - i); PP row (tmax-1) + (j - i)
      gemm(pe + (size_t)(4999 - (tmax - 1)) * 1024, T(p + "pos.w"), l.PP, prow, 1024, 1024);
      L.push_back(l);
    }
    if (tinfo.count("rnnt.lstm0.W")) init_rnnt();
    HIPC(hipDeviceSynchronize());
    for (auto& e : ev) HIPC(hipEventCreate(&e));
    load_guard.engine = nullptr;
  }

  void init_rnnt() {
    using vci::kLstm;
    r_R0 = T("rnnt.lstm0.R"); r_Rb0 = T("rnnt.lstm0.Rb");
    r_W1 = T("rnnt.lstm1.W"); r_Wb1 = T("rnnt.lstm1.Wb"); r_R1 = T("rnnt.lstm1.R"); r_Rb1 = T("rnnt.lstm1.Rb");
    r_je_b = T("rnnt.joint_enc.b");
    {   // joint_enc.w is stored [in 1024][out 640]; keep a [640][1024] copy so the projection is one gemm() (pinnable)
      float* wt = dalloc<float>((size_t)1024 * kLstm);
      hipLaunchKernelGGL(vci::rnnt_transpose, dim3((1024 * kLstm + 255) / 256), dim3(256), 0, st, T("rnnt.joint_enc.w"), wt, 1024, kLstm);
      r_je_w = wt;
    } r_jp_w = T("rnnt.joint_pred.w"); r_jp_b = T("rnnt.joint_pred.b");
    r_tab = dalloc<float>((size_t)vci::kRVocab * 4 * kLstm);
    const size_t thr = (size_t)vci::kRVocab * 4 * kLstm * 32;
    hipLaunchKernelGGL(vci::rnnt_lstm_table, dim3((thr + 255) / 256), dim3(256), 0, st, T("rnnt.embed"), T("rnnt.lstm0.W"),
                       T("rnnt.lstm0.Wb"), r_tab);
    std::vector<const float*> pw, pb;
    for (const std::string& l : lang_names) { pw.push_back(T("rnnt.post." + l + ".w")); pb.push_back(T("rnnt.post." + l + ".b")); }
    r_post_w = (const float**)dalloc<char>(pw.size() * sizeof(float*));
    r_post_b = (const float**)dalloc<char>(pb.size() * sizeof(float*));
    HIPC(hipMemcpy((void*)r_post_w, pw.data(), pw.size() * sizeof(float*), hipMemcpyHostToDevice));
    HIPC(hipMemcpy((void*)r_post_b, pb.data(), pb.size() * sizeof(float*), hipMemcpyHostToDevice));
    r_rows = (vci::RnntRow*)dalloc<char>((size_t)bmax * sizeof(vci::RnntRow));
    HIPC(hipHostMalloc((void**)&r_rows_h, (size_t)bmax * sizeof(vci::RnntRow), 0));
    r_h = dalloc<float>((size_t)bmax * 2 * kLstm); r_c = dalloc<float>((size_t)bmax * 2 * kLstm);
    r_hn = dalloc<float>((size_t)bmax * 2 * kLstm); r_cn = dalloc<float>((size_t)bmax * 2 * kLstm);
    r_g = dalloc<float>((size_t)bmax * kLstm);
    r_cap = vci::kRnntMaxSymbols * tmax;
    r_tok = dalloc<int>((size_t)bmax * r_cap);
    r_active = dalloc<int>(1);
    HIPC(hipHostMalloc((void**)&r_active_h, sizeof(int), 0));
    if (const char* w = getenv("VCI_RNNT_W")) rnnt_w = std::max(1, atoi(w));
    has_rnnt = true;
  }

  // Greedy RNNT for the requests with batch_dec[r] == 1, after forward() (XN = encoder output of every row).
  // F (joint_enc output, N3 x 640) lives in Hh, which the encoder no longer needs. Tokens stay on the device
  // until rnnt_fetch().
  int rnnt_nr = 0;
  std::vector<int> rnnt_req;                // compacted row -> request index
  void rnnt_run(const Layout& lo) {
    using vci::kLstm;
    rnnt_req.clear();
    for (int r = 0; r < lo.B; ++r) if (r < (int)batch_dec.size() && batch_dec[r] == 1) rnnt_req.push_back(r);
    rnnt_nr = (int)rnnt_req.size();
    if (!rnnt_nr) return;
    if (!has_rnnt) throw std::runtime_error("this pack has no RNNT tensors");
    float* F = Hh;
    gemm(XN, r_je_w, F, lo.N3, kLstm, 1024);   // F[N3, 640] = XN[N3, 1024] @ joint_enc.w (r_je_w = its transpose)
    const size_t nf = (size_t)lo.N3 * kLstm;
    hipLaunchKernelGGL(vci::rnnt_add_bias640, dim3((nf + 255) / 256), dim3(256), 0, st, F, r_je_b, nf);
    const int n = rnnt_nr;
    for (int i = 0; i < n; ++i) {
      const int r = rnnt_req[i];
      const int o3 = hmeta[lo.o_off3 + r], t3 = hmeta[lo.o_off3 + r + 1] - o3;
      r_rows_h[i] = vci::RnntRow{0, 0, vci::kRBlank, 1, 0, t3, o3, 0, batch_lang.empty() ? 0 : batch_lang[r], 0, 0, 0};
    }
    HIPC(hipMemcpyAsync(r_rows, r_rows_h, n * sizeof(vci::RnntRow), hipMemcpyHostToDevice, st));
    HIPC(hipMemsetAsync(r_h, 0, (size_t)n * 2 * kLstm * 4, st));
    HIPC(hipMemsetAsync(r_c, 0, (size_t)n * 2 * kLstm * 4, st));
    const unsigned lstm_blocks = (unsigned)(((size_t)n * kLstm * 32 + 255) / 256);
    int steps = 0, active = n;
    while (active > 0) {
      for (int k = 0; k < 8; ++k) {  // 8 steps between host checks
        hipLaunchKernelGGL(vci::rnnt_lstm_step, dim3(lstm_blocks), dim3(256), 0, st, r_rows, n, 0, (const float*)nullptr, 0,
                           r_tab, (const float*)nullptr, (const float*)nullptr, r_R0, r_Rb0, r_h, r_c, r_hn, r_cn);
        hipLaunchKernelGGL(vci::rnnt_lstm_step, dim3(lstm_blocks), dim3(256), 0, st, r_rows, n, 1, r_hn, 2 * kLstm,
                           (const float*)nullptr, r_W1, r_Wb1, r_R1, r_Rb1, r_h, r_c, r_hn, r_cn);
        hipLaunchKernelGGL(vci::rnnt_joint_pred, dim3(n), dim3(640), 0, st, r_rows, n, r_hn, r_jp_w, r_jp_b, r_g);
        hipLaunchKernelGGL(vci::rnnt_joint_step, dim3(n), dim3(256), 0, st, r_rows, n, F, r_g, r_post_w, r_post_b, r_h, r_c,
                           r_hn, r_cn, r_tok, r_cap, rnnt_w);
        ++steps;
      }
      HIPC(hipMemsetAsync(r_active, 0, sizeof(int), st));
      hipLaunchKernelGGL(vci::rnnt_count_active, dim3((n + 127) / 128), dim3(128), 0, st, r_rows, n, r_active);
      HIPC(hipMemcpyAsync(r_active_h, r_active, sizeof(int), hipMemcpyDeviceToHost, st));
      HIPC(hipStreamSynchronize(st));
      active = *r_active_h;
    }
    HIPC(hipMemcpyAsync(r_rows_h, r_rows, n * sizeof(vci::RnntRow), hipMemcpyDeviceToHost, st));
    last_rnnt_steps = steps;
  }
  // tokens of request r (if it was an RNNT request) -> tok (cap entries); returns the count (may exceed cap: truncated)
  void rnnt_fetch(int* tok_out, int tok_cap, int* tok_n, int B) {
    for (int r = 0; r < B; ++r) tok_n[r] = -1;
    if (!rnnt_nr) return;
    std::vector<int> buf((size_t)rnnt_nr * r_cap);
    HIPC(hipMemcpyAsync(buf.data(), r_tok, buf.size() * 4, hipMemcpyDeviceToHost, st));
    HIPC(hipStreamSynchronize(st));
    for (int i = 0; i < rnnt_nr; ++i) {
      const int r = rnnt_req[i];
      const int n = std::min(r_rows_h[i].nout, r_cap);
      tok_n[r] = r_rows_h[i].nout;
      memcpy(tok_out + (size_t)r * tok_cap, buf.data() + (size_t)i * r_cap, sizeof(int) * std::min(n, tok_cap));
    }
  }

  size_t meta_capacity() const { return (size_t)8 * (bmax + 1) + nfmax + n1max + n2max + n3max + 4 * (n3max / AQ + bmax + 1) + 16; }

  ~Engine() { release(); }
  void release() noexcept {
    if (st) (void)hipStreamSynchronize(st);
    for (auto& kv : graphs) (void)hipGraphExecDestroy(kv.second);
    for (auto& e : ev) if (e) (void)hipEventDestroy(e);
    for (auto& e : pev) (void)hipEventDestroy(e);
    for (void* p : allocs) (void)hipFree(p);
    if (hmeta_pinned) (void)hipHostFree(hmeta_pinned);
    if (hpcm_pinned) (void)hipHostFree(hpcm_pinned);
    if (hids_pinned) (void)hipHostFree(hids_pinned);
    if (r_rows_h) (void)hipHostFree(r_rows_h);
    if (r_active_h) (void)hipHostFree(r_active_h);
    if (blas) rocblas_destroy_handle(blas);
    if (st) (void)hipStreamDestroy(st);
  }

  struct Layout {
    int B, NF, N1, N2, N3, ntiles;
    // offsets into meta (ints)
    int o_soff, o_foff, o_off1, o_off2, o_off3, o_rr0, o_rr1, o_rr2, o_rr3, o_tiles, o_ntiles;
    size_t nmeta, nsamp;
  };

  Layout plan(int B, const int* nsamp, std::vector<int>& hm) {
    if (B < 1 || B > bmax) throw std::runtime_error("batch size out of range");
    Layout lo{}; lo.B = B;
    std::vector<int> soff(B + 1, 0), foff(B + 1, 0), off1(B + 1, 0), off2(B + 1, 0), off3(B + 1, 0);
    for (int r = 0; r < B; ++r) {
      if (nsamp[r] < 512) throw std::runtime_error("request shorter than 512 samples");
      const int nf = nsamp[r] / kHop + 1, t1 = (nf - 1) / 2 + 1, t2 = (t1 - 1) / 2 + 1, t3 = (t2 - 1) / 2 + 1;
      if (t3 > tmax) throw std::runtime_error("request longer than tmax encoder frames");
      soff[r + 1] = soff[r] + nsamp[r]; foff[r + 1] = foff[r] + nf; off1[r + 1] = off1[r] + t1; off2[r + 1] = off2[r] + t2; off3[r + 1] = off3[r] + t3;
    }
    lo.NF = foff[B]; lo.N1 = off1[B]; lo.N2 = off2[B]; lo.N3 = off3[B]; lo.nsamp = soff[B];
    if (lo.N3 > n3max || lo.NF > nfmax || lo.N1 > n1max || lo.N2 > n2max) throw std::runtime_error("batch exceeds engine capacity");
    hm.clear();
    auto put = [&](const std::vector<int>& v) { int o = (int)hm.size(); hm.insert(hm.end(), v.begin(), v.end()); return o; };
    lo.o_soff = put(soff); lo.o_foff = put(foff); lo.o_off1 = put(off1); lo.o_off2 = put(off2); lo.o_off3 = put(off3);
    auto rowmap = [&](const std::vector<int>& off) { std::vector<int> m(off[B]); for (int r = 0; r < B; ++r) for (int i = off[r]; i < off[r + 1]; ++i) m[i] = r; return m; };
    lo.o_rr0 = put(rowmap(foff)); lo.o_rr1 = put(rowmap(off1)); lo.o_rr2 = put(rowmap(off2)); lo.o_rr3 = put(rowmap(off3));
    while (hm.size() % 4) hm.push_back(0);
    lo.o_tiles = (int)hm.size();
    int nt = 0;
    for (int r = 0; r < B; ++r) {
      const int T3 = off3[r + 1] - off3[r];
      for (int q0 = 0; q0 < T3; q0 += AQ) { hm.push_back(off3[r]); hm.push_back(T3); hm.push_back(q0); hm.push_back(0); ++nt; }
    }
    lo.ntiles = nt;
    lo.o_ntiles = (int)hm.size(); hm.push_back(nt);
    lo.nmeta = hm.size();
    if (lo.nmeta > meta_capacity()) throw std::runtime_error("metadata overflow");
    return lo;
  }

  bool capturing = false;
  void rec(int i) { if (timing && !capturing) HIPC(hipEventRecord(ev[i], st)); }
  // per-op GPU time (hipEvent pairs on the compute stream); rocprofv3 is NOT available on WSL2 (/dev/dxg)
  bool op_prof = false;
  std::vector<hipEvent_t> pev;
  std::vector<std::string> pname;
  size_t pn = 0;
  std::map<std::string, std::pair<double, int>> pacc;
  void PR(const char* name) {
    if (!op_prof || capturing) return;
    if (pn + 1 >= pev.size()) { for (int i = 0; i < 64; ++i) { hipEvent_t e; HIPC(hipEventCreate(&e)); pev.push_back(e); } }
    if (pn >= pname.size()) pname.resize(pn + 64);
    pname[pn] = name;
    HIPC(hipEventRecord(pev[pn], st));
    ++pn;
  }
  void prof_collect() {
    for (size_t i = 0; i + 1 < pn; ++i) {
      float ms; HIPC(hipEventElapsedTime(&ms, pev[i], pev[i + 1]));
      auto& a = pacc[pname[i]]; a.first += ms; a.second += 1;
    }
    pn = 0;
  }

  void forward(const Layout& lo) {
    const int* M = meta;
    const int NF = lo.NF, N1 = lo.N1, N2 = lo.N2, N3 = lo.N3, B = lo.B;
    rec(0);
    // frontend
    PR("fe_frames");
    hipLaunchKernelGGL(vci::fe_frames, dim3(NF), dim3(256), 0, st, pcm, M + lo.o_rr0, M + lo.o_soff, M + lo.o_foff, win, F, NF, preemph);
    PR("fe_dft_gemm");
    gemm(F, dft_w, S, NF, 514, 400);
    PR("fe_power");
    hipLaunchKernelGGL(vci::fe_power, dim3((NF * 257 + 255) / 256), dim3(256), 0, st, S, P, NF);
    PR("fe_mel_gemm");
    gemm(P, mel_w, X0, NF, 80, 257);
    PR("fe_lognorm");
    hipLaunchKernelGGL(vci::fe_lognorm, dim3(B, 80), dim3(256), 0, st, X0, M + lo.o_foff, B, guard, std_eps);
    rec(1);
    // subsampling
    PR("sub_conv0_dw2");
    hipLaunchKernelGGL(vci::sub_conv0_dw2, dim3(N2), dim3(256), 0, st, X0, M + lo.o_rr2, M + lo.o_foff, M + lo.o_off1, M + lo.o_off2,
                       c0w, c0b, c2w, c2b, A2a, N2);
    PR("sub_pw3_gemm");
    if (gemm_mode == 1) gemm_nt<vci::EPI_BIAS_RELU>(A2a, c3w, c3b, A2, N2 * 20, 256, 256, 256);
    else {
      gemm(A2a, c3w, A2, N2 * 20, 256, 256);
      PR("sub_bias_relu");
      hipLaunchKernelGGL(vci::bias_relu256, dim3(((size_t)N2 * 20 * 256 + 255) / 256), dim3(256), 0, st, A2, c3b, (size_t)N2 * 20);
    }
    PR("sub_dw5");
    hipLaunchKernelGGL(vci::sub_dwconv, dim3(N3), dim3(256), 0, st, A2, M + lo.o_rr3, M + lo.o_off2, M + lo.o_off3, c5w, c5b, A3a, N3, 20);
    PR("sub_pw6_gemm");
    if (gemm_mode == 1) gemm_nt<vci::EPI_BIAS_RELU>(A3a, c6w, c6b, A3, N3 * 10, 256, 256, 256);
    else {
      gemm(A3a, c6w, A3, N3 * 10, 256, 256);
      PR("sub_bias_relu");
      hipLaunchKernelGGL(vci::bias_relu256, dim3(((size_t)N3 * 10 * 256 + 255) / 256), dim3(256), 0, st, A3, c6b, (size_t)N3 * 10);
    }
    PR("sub_out_gemm");
    if (gemm_mode == 1) gemm_nt<vci::EPI_NONE>(A3, ow, nullptr, Y, N3, 1024, 2560, 1024); else gemm(A3, ow, Y, N3, 1024, 2560);
    PR("bias_scale_ln");
    hipLaunchKernelGGL(vci::bias_scale_ln, dim3(N3), dim3(256), 0, st, Y, ob, xscale, X, XN, L[0].ln_ff1_w, L[0].ln_ff1_b, N3, ln_eps);
    rec(2);
    const size_t nh = (size_t)N3 * 4096;
    const int tiles_grid = lo.ntiles;
    // gemm_mode 0: rocBLAS + separate epilogue kernels; 1: own sgemm_nt everywhere; 2: own kernels (fused epilogues,
    // split-K for the N=1024 GEMMs) when N3 <= hybrid_max_m, rocBLAS above it.
    const bool own = gemm_mode == 1 || (gemm_mode == 2 && N3 <= hybrid_max_m);
    const int sd = own ? split_down : 1, s1 = own ? split_1024 : 1;
    const size_t plane = (size_t)N3 * 1024;
    const bool sk_att = skip & 1, sk_dw = skip & 2, sk_ln = skip & 4, sk_gemm = skip & 8, sk_ew = skip & 16;
    auto ffn_up = [&](const float* w, const float* b) {
      PR("ffn_up_gemm");
      if (own) { if (!sk_gemm) gemm_nt<vci::EPI_BIAS_SWISH>(XN, w, b, Hh, N3, 4096, 1024, 4096); }
      else {
        if (!sk_gemm) gemm(XN, w, Hh, N3, 4096, 1024);
        PR("bias_swish");
        if (!sk_ew) hipLaunchKernelGGL(vci::bias_swish, dim3((nh + 255) / 256), dim3(256), 0, st, Hh, b, nh, 4096);
      }
    };
    auto to_O = [&](const char* name, const float* Xin, const float* w, int K, int split) {
      PR(name);
      if (sk_gemm) return;
      if (own) gemm_nt<vci::EPI_NONE>(Xin, w, nullptr, O, N3, 1024, K, 1024, split); else gemm(Xin, w, O, N3, 1024, K);
    };
    auto resln = [&](const float* b, float alpha, const float* w1, const float* b1, const float* w2, const float* b2, int split) {
      PR("res_ln");
      if (sk_ln) return;
      hipLaunchKernelGGL(vci::res_ln, dim3(N3), dim3(256), 0, st, X, O, b, alpha, XN, w1, b1, w2, b2, N3, ln_eps, split, plane);
    };
    for (int i = 0; i < 24; ++i) {
      const Layer& l = L[i];
      // FFN1 (macaron half step)
      ffn_up(l.ff1_w1, l.ff1_b1);
      to_O("ffn_down_gemm", Hh, l.ff1_w2, 4096, sd);
      resln(l.ff1_b2, 0.5f, l.ln_att_w, l.ln_att_b, nullptr, nullptr, sd);
      // relative-position MHSA
      PR("qkv_gemm");
      if (!sk_gemm) { if (own) gemm_nt<vci::EPI_NONE>(XN, l.qkv_w, nullptr, QKV, N3, 3072, 1024, 3072); else gemm(XN, l.qkv_w, QKV, N3, 3072, 1024); }
      PR("attention");
      if (!sk_att) hipLaunchKernelGGL(attn_v2 ? vci::attn_relpos_v2 : vci::attn_relpos, dim3(tiles_grid, kH), dim3(256), 0, st, QKV, l.qkv_b, l.pos_u, l.pos_v, l.PP, tmax,
                         (const int4*)(M + lo.o_tiles), M + lo.o_ntiles, ATT);
      to_O("out_gemm", ATT, l.o_w, 1024, s1);
      resln(l.o_b, 1.0f, l.ln_conv_w, l.ln_conv_b, nullptr, nullptr, s1);
      // convolution module
      PR("pw1_gemm");
      if (own) { if (!sk_gemm) gemm_nt<vci::EPI_BIAS_GLU>(XN, l.pw1_w, l.pw1_b, U, N3, 2048, 1024, 1024); }
      else {
        if (!sk_gemm) gemm(XN, l.pw1_w, G, N3, 2048, 1024);
        PR("glu");
        if (!sk_ew) hipLaunchKernelGGL(vci::glu_bias, dim3(((size_t)N3 * 1024 + 255) / 256), dim3(256), 0, st, G, l.pw1_b, U, N3);
      }
      PR("dwconv9");
      if (!sk_dw) hipLaunchKernelGGL(vci::dwconv9_swish, dim3(N3), dim3(256), 0, st, U, M + lo.o_rr3, M + lo.o_off3, l.dw_w, l.dw_b, DW, N3);
      to_O("pw2_gemm", DW, l.pw2_w, 1024, s1);
      resln(l.pw2_b, 1.0f, l.ln_ff2_w, l.ln_ff2_b, nullptr, nullptr, s1);
      // FFN2 (half step) + norm_out (+ next layer's norm_feed_forward1)
      ffn_up(l.ff2_w1, l.ff2_b1);
      to_O("ffn_down_gemm", Hh, l.ff2_w2, 4096, sd);
      if (i + 1 < 24) resln(l.ff2_b2, 0.5f, l.ln_out_w, l.ln_out_b, L[i + 1].ln_ff1_w, L[i + 1].ln_ff1_b, sd);
      else resln(l.ff2_b2, 0.5f, l.ln_out_w, l.ln_out_b, nullptr, nullptr, sd);
    }
    rec(3);
    // CTC head on the encoder output (XN holds norm_out of the last layer)
    PR("head_gemm");
    bool mixed = false;
    for (int r = 1; r < (int)batch_lang.size(); ++r) mixed |= batch_lang[r] != batch_lang[0];
    if (!mixed) {
      const size_t l = batch_lang.empty() ? 0 : (size_t)batch_lang[0];
      const float* hw = batch_lang.empty() ? head_w : heads_w + l * 257 * 1024;
      const float* hb = batch_lang.empty() ? head_b : heads_b + l * 257;
      gemm(XN, hw, LG, N3, 257, 1024);
      PR("head_argmax");
      hipLaunchKernelGGL(vci::ctc_argmax, dim3(N3), dim3(64), 0, st, LG, hb, 257, ids, N3);
    } else {   // mixed-language batch: one head GEMM + argmax per request over its own rows (same per-row maths)
      for (int r = 0; r < B; ++r) {
        const int o3 = hmeta[lo.o_off3 + r], t3 = hmeta[lo.o_off3 + r + 1] - o3;
        const size_t l = (size_t)batch_lang[r];
        gemm(XN + (size_t)o3 * 1024, heads_w + l * 257 * 1024, LG + (size_t)o3 * 257, t3, 257, 1024);
        hipLaunchKernelGGL(vci::ctc_argmax, dim3(t3), dim3(64), 0, st, LG + (size_t)o3 * 257, heads_b + l * 257, 257,
                           ids + o3, t3);
      }
    }
    PR("d2h_ids");
    HIPC(hipMemcpyAsync(hids_pinned, ids, sizeof(int) * N3, hipMemcpyDeviceToHost, st));
    PR("end");
    rec(4);
  }

  void ensure_pinned(size_t nmeta, size_t nsamp) {
    if (nmeta > hmeta_cap) { if (hmeta_pinned) (void)hipHostFree(hmeta_pinned); HIPC(hipHostMalloc((void**)&hmeta_pinned, nmeta * 4 * 2, 0)); hmeta_cap = nmeta * 2; }
    if (nsamp > hpcm_cap) { if (hpcm_pinned) (void)hipHostFree(hpcm_pinned); HIPC(hipHostMalloc((void**)&hpcm_pinned, nsamp * 4 * 2, 0)); hpcm_cap = nsamp * 2; }
  }

  int run(int B, const float* const* pcm_in, const int* nsamp, int* ids_out, int* t_out) {
    Layout lo = plan(B, nsamp, hmeta);
    ensure_pinned(lo.nmeta, lo.nsamp);
    memcpy(hmeta_pinned, hmeta.data(), lo.nmeta * 4);
    size_t o = 0;
    for (int r = 0; r < B; ++r) { memcpy(hpcm_pinned + o, pcm_in[r], (size_t)nsamp[r] * 4); o += nsamp[r]; }
    HIPC(hipMemcpyAsync(meta, hmeta_pinned, lo.nmeta * 4, hipMemcpyHostToDevice, st));
    HIPC(hipMemcpyAsync(pcm, hpcm_pinned, lo.nsamp * 4, hipMemcpyHostToDevice, st));
    if (use_graph) {
      // key: exact batch layout (kernel grids and GEMM shapes depend on it)
      // kernels read per-request offsets from device metadata, so only the grid/GEMM sizes key the graph
      std::string key = std::to_string(lo.B) + "/" + std::to_string(lo.NF) + "/" + std::to_string(lo.N1) + "/" +
                        std::to_string(lo.N2) + "/" + std::to_string(lo.N3) + "/" + std::to_string(lo.ntiles);
      for (int l : batch_lang) key += "," + std::to_string(l);   // the head GEMMs depend on the languages
      auto it = graphs.find(key);
      if (it == graphs.end()) {
        hipGraph_t g;
        HIPC(hipStreamBeginCapture(st, hipStreamCaptureModeThreadLocal));
        capturing = true;
        try { forward(lo); } catch (...) { capturing = false; (void)hipStreamEndCapture(st, &g); throw; }
        capturing = false;
        HIPC(hipStreamEndCapture(st, &g));
        hipGraphExec_t ge;
        HIPC(hipGraphInstantiate(&ge, g, nullptr, nullptr, 0));
        HIPC(hipGraphDestroy(g));
        it = graphs.emplace(key, ge).first;
      }
      HIPC(hipGraphLaunch(it->second, st));
    } else {
      forward(lo);
    }
    rnnt_run(lo);
    HIPC(hipStreamSynchronize(st));
    if (timing && !use_graph) for (int i = 0; i < 4; ++i) HIPC(hipEventElapsedTime(&stage_ms[i], ev[i], ev[i + 1]));
    if (op_prof) prof_collect();
    std::vector<int> off3(hmeta.begin() + lo.o_off3, hmeta.begin() + lo.o_off3 + B + 1);
    memcpy(ids_out, hids_pinned, sizeof(int) * lo.N3);
    for (int r = 0; r < B; ++r) t_out[r] = off3[r + 1] - off3[r];
    return lo.N3;
  }

  // Offline: choose one solution per GEMM shape for the pinned (batch-invariant) mode. One synthetic forward that fills
  // n3max records every (N, K) and its largest M; then for each shape every solution rocBLAS lists as valid at ALL
  // probe sizes M (atomics disallowed) is timed at every probe M, and the one with the lowest mean (time / best time
  // at that M) is kept. Returns a JSON report; the table rows are "0 N K solution" (pin_save()).
  std::string pin_tune(int reps) {
    const bool pinned0 = blas_pinned, tune0 = blas_tune, graph0 = use_graph;
    blas_pinned = false; blas_tune = false; use_graph = false;
    set_atomics(false);
    // 1. synthetic batch: 20-s requests of deterministic noise until n3max frames
    const int per = 20 * 16000, t3 = vci_frames_of(per);
    const int B = std::max(1, std::min(bmax, n3max / std::max(1, t3)));
    std::vector<std::vector<float>> pcm(B, std::vector<float>(per));
    uint32_t sd = 12345;
    for (auto& v : pcm) for (float& x : v) { sd = sd * 1664525u + 1013904223u; x = float(int32_t(sd >> 16) - 32768) / 32768.f * 0.05f; }
    std::vector<const float*> ptr(B); std::vector<int> ns(B, per), tout(B); std::vector<int> idsb((size_t)n3max);
    for (int r = 0; r < B; ++r) ptr[r] = pcm[r].data();
    pin_shapes.clear(); pin_record = true;
    run(B, ptr.data(), ns.data(), idsb.data(), tout.data());
    pin_record = false;
    if (has_rnnt) {   // the RNNT joint projection F = XN @ joint_enc (N3 x 640 x 1024) runs only for RNNT requests
      int n3 = 0; for (int r = 0; r < B; ++r) n3 += tout[r];
      pin_shapes[std::make_pair(vci::kLstm, 1024)] = ShapeRec{XN, r_je_w, Hh, n3};
    }
    // 2. per shape: candidates valid at every probe M, timed at every probe M
    static const int kProbe[] = {7, 16, 61, 97, 149, 151, 196, 257, 301, 512, 777, 1024, 1500, 2048, 3001, 4096,
                                 8192, 16384, 32768, 65536};
    std::string js = "{\"shapes\":[";
    bool first = true;
    for (auto& kv : pin_shapes) {
      const int N = kv.first.first, K = kv.first.second;
      const ShapeRec& r = kv.second;
      std::vector<int> Ms;
      for (int m : kProbe) if (m < r.Mmax) Ms.push_back(m);
      Ms.push_back(r.Mmax);
      std::vector<rocblas_int> cand;
      bool okc = true;
      for (size_t i = 0; i < Ms.size() && okc; ++i) {
        std::vector<rocblas_int> l;
        if (!list_solutions(r.X, r.W, r.Y, Ms[i], N, K, &l)) { okc = false; break; }
        if (i == 0) cand = l;
        else { std::vector<rocblas_int> o; std::set_intersection(cand.begin(), cand.end(), l.begin(), l.end(), std::back_inserter(o)); cand.swap(o); }
      }
      cand.erase(std::remove(cand.begin(), cand.end(), 0), cand.end());   // 0 = the M-dependent default heuristic
      // Deterministic inputs in private buffers (the recorded X/Y live in the shared activation arena).
      float *Xt = nullptr, *Ys = nullptr, *Yb = nullptr; unsigned long long* dd = nullptr;
      HIPC(hipMalloc(&Xt, (size_t)r.Mmax * K * 4)); HIPC(hipMalloc(&Ys, (size_t)r.Mmax * N * 4));
      HIPC(hipMalloc(&Yb, (size_t)r.Mmax * N * 4)); HIPC(hipMalloc(&dd, 8));
      {
        std::vector<float> hx((size_t)r.Mmax * K);
        uint32_t sd2 = 0x9e3779b9u ^ (uint32_t)(N * 131 + K);
        for (float& v : hx) { sd2 = sd2 * 1664525u + 1013904223u; v = float(int32_t(sd2 >> 8) - (1 << 23)) / float(1 << 23); }
        HIPC(hipMemcpy(Xt, hx.data(), hx.size() * 4, hipMemcpyHostToDevice));
      }
      // invariance filter: rows [s, s+m) of the M = Mmax product must equal, bit for bit, a standalone M = m product
      // of the same rows, for several (m, s) (a Stream-K or M-dependent split-U kernel fails this)
      const std::pair<int, int> chk[] = {{1, 0}, {7, 0}, {97, 37}, {151, 0}, {301, 129}, {1024, 5}, {2401, 1000}};
      auto invariant = [&](int idx) -> bool {
        const float one = 1.f, zero = 0.f;
        auto call = [&](const float* Xp, float* Yp, int M) {
          return rocblas_gemm_ex(blas, rocblas_operation_transpose, rocblas_operation_none, N, M, K, &one, r.W, rocblas_datatype_f32_r, K,
                                 Xp, rocblas_datatype_f32_r, K, &zero, Yp, rocblas_datatype_f32_r, N, Yp, rocblas_datatype_f32_r, N,
                                 rocblas_datatype_f32_r, rocblas_gemm_algo_solution_index, idx, rocblas_gemm_flags_none) == rocblas_status_success;
        };
        if (!call(Xt, Yb, r.Mmax)) return false;
        for (const auto& ms : chk) {
          const int m = ms.first, s0 = ms.second;
          if (s0 + m > r.Mmax) continue;
          if (!call(Xt + (size_t)s0 * K, Ys, m)) return false;
          HIPC(hipMemsetAsync(dd, 0, 8, st));
          const size_t n = (size_t)m * N;
          hipLaunchKernelGGL(count_diff_u32, dim3((unsigned)((n + 255) / 256)), dim3(256), 0, st, (const uint32_t*)Ys,
                             (const uint32_t*)(Yb + (size_t)s0 * N), n, dd);
          unsigned long long h = 0;
          HIPC(hipMemcpyAsync(&h, dd, 8, hipMemcpyDeviceToHost, st)); HIPC(hipStreamSynchronize(st));
          if (h) return false;
        }
        return true;
      };
      std::vector<char> inv(cand.size(), 0);
      size_t ninv = 0;
      for (size_t c = 0; c < cand.size(); ++c) { inv[c] = invariant(cand[c]) ? 1 : 0; ninv += inv[c]; }
      std::vector<double> tdef(Ms.size()), tbest(Ms.size(), 1e30), tbest_inv(Ms.size(), 1e30);
      for (size_t i = 0; i < Ms.size(); ++i) { tdef[i] = time_solution(Xt, r.W, Ys, Ms[i], N, K, 0, reps); tbest[i] = tdef[i]; }
      std::vector<std::vector<double>> t(cand.size(), std::vector<double>(Ms.size(), 1e30));
      for (size_t c = 0; c < cand.size(); ++c)
        for (size_t i = 0; i < Ms.size(); ++i) {
          if (!inv[c]) continue;   // only invariant candidates are timed
          t[c][i] = time_solution(Xt, r.W, Ys, Ms[i], N, K, cand[c], reps);
          tbest_inv[i] = std::min(tbest_inv[i], t[c][i]);
        }
      for (size_t i = 0; i < Ms.size(); ++i) tbest[i] = std::min(tbest[i], tbest_inv[i]);
      (void)hipFree(Xt); (void)hipFree(Ys); (void)hipFree(Yb); (void)hipFree(dd);
      // objective over the probe sizes (VCI_PIN_OBJECTIVE): "mean" = mean time ratio vs the best at each M;
      // "split" = 0.5 x mean ratio over M <= Mmax/10 (single-request sizes) + 0.5 x mean over M >= Mmax/4 (batches);
      // "minimax" = worst ratio over all M
      const char* objv = getenv("VCI_PIN_OBJECTIVE");
      const std::string obj = objv ? objv : "mean";
      auto score = [&](const std::vector<double>& tc) {
        if (obj == "minimax") { double w = 0; for (size_t i = 0; i < Ms.size(); ++i) w = std::max(w, tc[i] / tbest[i]); return w; }
        if (obj == "split") {
          double a = 0, b = 0; int na = 0, nb = 0;
          for (size_t i = 0; i < Ms.size(); ++i) {
            // regimes relative to the shape's largest M (a full n3max batch): single requests use <= ~4% of it
            if (Ms[i] * 10 <= r.Mmax) { a += tc[i] / tbest[i]; ++na; } else if (Ms[i] * 4 >= r.Mmax) { b += tc[i] / tbest[i]; ++nb; }
          }
          return 0.5 * (na ? a / na : 1.0) + 0.5 * (nb ? b / nb : 1.0);
        }
        double m = 0; for (size_t i = 0; i < Ms.size(); ++i) m += tc[i] / tbest[i];
        return m / double(Ms.size());
      };
      int bi = -1; double bs = 1e30;
      for (size_t c = 0; c < cand.size(); ++c) {
        if (!inv[c]) continue;
        const double sc = score(t[c]);
        if (sc < bs) { bs = sc; bi = int(c); }
      }
      const double sdef = score(tdef);
      if (bi >= 0) blas_sol[std::make_tuple(0, N, K)] = cand[bi];
      char b[256];
      snprintf(b, sizeof(b), "%s{\"N\":%d,\"K\":%d,\"Mmax\":%d,\"candidates\":%zu,\"invariant\":%zu,\"solution\":%d,\"score\":%.4f,\"default_score\":%.4f,\"per_M\":[",
               first ? "" : ",", N, K, r.Mmax, cand.size(), ninv, bi >= 0 ? cand[bi] : 0, bs, sdef);
      js += b; first = false;
      for (size_t i = 0; i < Ms.size(); ++i) {
        snprintf(b, sizeof(b), "%s{\"M\":%d,\"default_us\":%.2f,\"pinned_us\":%.2f,\"best_us\":%.2f}", i ? "," : "", Ms[i], tdef[i],
                 bi >= 0 ? t[bi][i] : 0.0, tbest[i]);
        js += b;
      }
      js += "]}";
    }
    js += "]}";
    blas_pinned = pinned0; blas_tune = tune0; use_graph = graph0;
    return js;
  }
  int pin_save(const char* path) const {
    FILE* f = fopen(path, "w");
    if (!f) return -1;
    int n = 0;
    for (const auto& kv : blas_sol)
      if (std::get<0>(kv.first) == 0) { fprintf(f, "0 %d %d %d\n", std::get<1>(kv.first), std::get<2>(kv.first), kv.second); ++n; }
    fclose(f);
    return n;
  }

  long copy_buffer(const char* name, float* host, long n) {
    const std::map<std::string, float*> m = {{"X0", X0}, {"X", X}, {"XN", XN}, {"A3", A3}, {"Y", Y}, {"LG", LG}};
    auto it = m.find(name);
    if (it == m.end()) throw std::runtime_error("unknown buffer");
    HIPC(hipMemcpy(host, it->second, (size_t)n * 4, hipMemcpyDeviceToHost));
    return n;
  }
};

thread_local std::string g_err;

}  // namespace

extern "C" {

const char* vci_error(void) { return g_err.c_str(); }

void* vci_create(const char* pack, const char* lang, int n3max, int bmax, int tmax) {
  try { return new Engine(pack, lang, n3max, bmax, tmax); } catch (const std::exception& e) { g_err = e.what(); return nullptr; }
}

int vci_set_options(void* e, int use_graph, int timing) {
  auto* en = (Engine*)e; en->use_graph = use_graph != 0; en->timing = timing != 0; return 0;
}

int vci_set_gemm(void* e, int mode, int split_down, int split_1024, int hybrid_max_m) {
  auto* en = (Engine*)e; en->gemm_mode = mode;
  if (split_down > 0) en->split_down = split_down;
  if (split_1024 > 0) en->split_1024 = split_1024;
  if (hybrid_max_m > 0) en->hybrid_max_m = hybrid_max_m;
  if (en->split_down > 4 || en->split_1024 > 4 || 4096 % (16 * en->split_down) || 1024 % (16 * en->split_1024)) { g_err = "bad split"; return -1; }
  en->graphs.clear(); return 0;
}

int vci_run(void* e, int B, const float* const* pcm, const int* nsamp, int* ids_out, int* t_out) {
  try { return ((Engine*)e)->run(B, pcm, nsamp, ids_out, t_out); } catch (const std::exception& ex) { g_err = ex.what(); return -1; }
}

int vci_stage_ms(void* e, float* out4) { memcpy(out4, ((Engine*)e)->stage_ms, 4 * sizeof(float)); return 0; }

long vci_vram_bytes(void* e) { return (long)((Engine*)e)->vram_bytes; }

long vci_copy_buffer(void* e, const char* name, float* host, long n) {
  try { return ((Engine*)e)->copy_buffer(name, host, n); } catch (const std::exception& ex) { g_err = ex.what(); return -1; }
}

int vci_set_blas_tune(void* e, int on) {
  try {
    auto* en = (Engine*)e;
    // lazy exact-M tuning; pretune() (bucket edges) was refuted in S1 screens4. Optional persisted table:
    if (const char* p = getenv("VCI_BLAS_TUNE_FILE")) { en->tune_file = p; en->load_tune_file(); }
    if (const char* fz = getenv("VCI_BLAS_TUNE_FROZEN")) en->tune_frozen = fz[0] == '1';
    en->blas_tune = on != 0;
    return 0;
  } catch (const std::exception& ex) { g_err = ex.what(); return -1; }
}

// Production form of the rocBLAS solution table (updated): load `path` ("M N K solution" lines, built offline per
// GPU SKU) and use it; frozen = 1 never tunes inside a request (unseen M -> rocBLAS default solution).
int vci_set_blas_table(void* e, const char* path, int frozen) {
  try {
    auto* en = (Engine*)e;
    en->tune_file = path ? path : "";
    if (!en->tune_file.empty()) en->load_tune_file();
    en->tune_frozen = frozen != 0;
    en->blas_tune = true;
    return (int)en->blas_sol.size();
  } catch (const std::exception& ex) { g_err = ex.what(); return -1; }
}

// "MxNxK default_us best_us\n" lines for every tuned shape
int vci_blas_tune_dump(void* e, char* out, int cap) {
  std::string s;
  for (auto& kv : ((Engine*)e)->tune_log) s += kv.first + " " + std::to_string(kv.second.first) + " " + std::to_string(kv.second.second) + "\n";
  int n = (int)std::min<size_t>(s.size(), (size_t)cap - 1); memcpy(out, s.data(), n); out[n] = 0; return n;
}

int vci_set_attn(void* e, int v2) { ((Engine*)e)->attn_v2 = v2 != 0; ((Engine*)e)->graphs.clear(); return 0; }

int vci_set_skip(void* e, int mask) { ((Engine*)e)->skip = mask; ((Engine*)e)->graphs.clear(); return 0; }

int vci_set_profile(void* e, int on) { auto* en = (Engine*)e; en->op_prof = on != 0; en->pacc.clear(); return 0; }

// writes "name ms_total count\n" lines; returns bytes written
int vci_profile_dump(void* e, char* out, int cap) {
  auto* en = (Engine*)e;
  std::string s;
  for (auto& kv : en->pacc) s += kv.first + " " + std::to_string(kv.second.first) + " " + std::to_string(kv.second.second) + "\n";
  int n = (int)std::min<size_t>(s.size(), (size_t)cap - 1);
  memcpy(out, s.data(), n); out[n] = 0;
  return n;
}

void vci_destroy(void* e) { delete (Engine*)e; }

// ---- updated: every language head in one engine (plugin path) ----
void* vci_create_all(const char* pack, int n3max, int bmax, int tmax) { return vci_create(pack, "*", n3max, bmax, tmax); }

int vci_num_langs(void* e) { return (int)((Engine*)e)->lang_names.size(); }

const char* vci_lang_name(void* e, int i) {
  auto* en = (Engine*)e;
  return i >= 0 && i < (int)en->lang_names.size() ? en->lang_names[i].c_str() : nullptr;
}

const char* vci_header(void* e) { return ((Engine*)e)->header_json.c_str(); }

// lang[r]: index into vci_lang_name order, per request. Same outputs as vci_run otherwise.
int vci_run_lang(void* e, int B, const float* const* pcm, const int* nsamp, const int* lang, int* ids_out, int* t_out) {
  auto* en = (Engine*)e;
  try {
    for (int r = 0; r < B; ++r)
      if (lang[r] < 0 || lang[r] >= (int)en->lang_names.size()) throw std::runtime_error("language index out of range");
    en->batch_lang.assign(lang, lang + B);
    const int n = en->run(B, pcm, nsamp, ids_out, t_out);
    en->batch_lang.clear();
    return n;
  } catch (const std::exception& ex) { en->batch_lang.clear(); g_err = ex.what(); return -1; }
}

// Per-request decoder (dec[r]: 0 CTC, 1 RNNT). CTC requests fill ids_out/t_out as vci_run_lang; RNNT requests get
// their emitted token ids in tok_out[r * tok_cap ...] and tok_n[r] tokens (-1 for CTC requests).
int vci_run_dec(void* e, int B, const float* const* pcm, const int* nsamp, const int* lang, const int* dec, int* ids_out,
                int* t_out, int* tok_out, int tok_cap, int* tok_n) {
  auto* en = (Engine*)e;
  try {
    for (int r = 0; r < B; ++r) {
      if (lang[r] < 0 || lang[r] >= (int)en->lang_names.size()) throw std::runtime_error("language index out of range");
      if (dec[r] == 1 && !en->has_rnnt) throw std::runtime_error("this pack has no RNNT tensors");
    }
    en->batch_lang.assign(lang, lang + B);
    en->batch_dec.assign(dec, dec + B);
    const int n = en->run(B, pcm, nsamp, ids_out, t_out);
    en->rnnt_fetch(tok_out, tok_cap, tok_n, B);
    en->batch_lang.clear(); en->batch_dec.clear();
    return n;
  } catch (const std::exception& ex) { en->batch_lang.clear(); en->batch_dec.clear(); g_err = ex.what(); return -1; }
}

// Pinned (batch-invariant) rocBLAS: tune one solution per shape (offline), save/load the table, switch the mode.
int vci_blas_pin_tune(void* e, int reps, char* report, int cap) {
  try {
    const std::string js = ((Engine*)e)->pin_tune(std::max(1, reps));
    if (report && cap > 0) { strncpy(report, js.c_str(), (size_t)cap - 1); report[cap - 1] = 0; }
    return (int)js.size();
  } catch (const std::exception& ex) { g_err = ex.what(); return -1; }
}
int vci_blas_pin_save(void* e, const char* path) {
  const int n = ((Engine*)e)->pin_save(path);
  if (n < 0) g_err = std::string("cannot write ") + path;
  return n;
}
// on = 1: every GEMM uses its pinned solution (atomics disallowed); the table must hold "0 N K sol" rows (load it
// with vci_set_blas_table or tune with vci_blas_pin_tune first). Returns the number of pinned shapes.
int vci_set_blas_pinned(void* e, int on) {
  try {
    auto* en = (Engine*)e;
    int n = 0;
    for (const auto& kv : en->blas_sol) n += std::get<0>(kv.first) == 0;
    if (on && n == 0) { g_err = "no pinned (M = 0) rows in the rocBLAS table"; return -1; }
    en->set_atomics(!on);
    en->blas_pinned = on != 0;
    if (on) en->blas_tune = false;
    en->graphs.clear();
    return n;
  } catch (const std::exception& ex) { g_err = ex.what(); return -1; }
}
long vci_blas_pin_misses(void* e) { return ((Engine*)e)->pin_misses; }

int vci_has_rnnt(void* e) { return ((Engine*)e)->has_rnnt ? 1 : 0; }
int vci_rnnt_cap(void* e) { return ((Engine*)e)->r_cap; }

int vci_set_device(int dev) {
  const hipError_t e = hipSetDevice(dev);
  if (e != hipSuccess) { g_err = std::string("hipSetDevice: ") + hipGetErrorString(e); return -1; }
  return 0;
}

// Frames the engine produces for n samples (0 when shorter than 512 samples); callers size batches with it.
int vci_frames_for(int nsamp) { return vci_frames_of(nsamp); }

}  // extern "C"

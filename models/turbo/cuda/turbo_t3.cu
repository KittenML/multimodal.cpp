// Chatterbox Turbo T3 engine: continuous-batching FP32 decode for the GPT-2 medium speech-token LM.
//
// One engine step runs a ragged set of rows through all 24 layers: prefill rows of newly admitted requests
// (text tokens + the start token) and one decode row per active request. Each request owns a KV slot; the
// voice-conditioning prefix (speaker projection + 375 prompt speech tokens) is computed once into a shared prefix
// cache and every request attends to it. Steps that are pure decode replay one recorded graph per row bucket.
// The sampler runs on the device; the host reads back one (slot, token, done) triple per sampling row per step.
//
// C ABI (ctypes): see turbo_t3.h. Weights are device pointers owned by the caller (initial: the reference
// model's tensors), in the order documented in turbo_t3.h.
#include "gpu_compat.h"
#include "turbo_t3.h"
#include "t3_kernels.cuh"

#if !defined(MM_HIP)
#include <cublas_v2.h>
#endif
#include <cstdlib>

#include <algorithm>
#include <cstdio>
#include <cstring>
#include <cstdlib>
#include <map>
#include <vector>

using namespace vct3;

#define MM_CHECK(x)                                                                         \
  do {                                                                                      \
    cudaError_t err__ = (x);                                                                \
    if (err__ != cudaSuccess) {                                                             \
      std::snprintf(g_err, sizeof g_err, "%s:%d %s: %s", __FILE__, __LINE__, #x,           \
                    cudaGetErrorString(err__));                                             \
      return -1;                                                                            \
    }                                                                                       \
  } while (0)

static char g_err[512];

namespace {
// Epilogue over a dense [M][N] product (cuBLAS path): the same epi_apply the split-K kernel runs.
__global__ void k_epi_dense(const float* __restrict__ c, int M, int N, Epi e) {
  const size_t total = (size_t)M * N;
  for (size_t i = blockIdx.x * (size_t)blockDim.x + threadIdx.x; i < total; i += (size_t)gridDim.x * blockDim.x)
    epi_apply(e, (int)(i / N), (int)(i % N), c[i]);
}
}  // namespace

namespace {

struct Layer {
  const float *ln1_g, *ln1_b, *attn_w, *attn_b, *proj_w, *proj_b, *ln2_g, *ln2_b, *fc_w, *fc_b, *fcp_w, *fcp_b;
  const uint8_t *attn_q = nullptr, *proj_q = nullptr, *fc_q = nullptr, *fcp_q = nullptr;  // Q8_0 [out][in] (t3_set_q8)
};

struct Engine {
  // weights
  const float *wpe, *text_emb, *speech_emb, *lnf_g, *lnf_b, *head_w, *head_b;
  const uint8_t* text_q8 = nullptr;  // t3_set_text_q8
  Layer L[NL];
  // geometry
  int S;      // request slots (+1 dummy slot at index S for graph padding)
  int T;      // suffix positions per slot
  int maxR;   // rows per step
  int P = 0;  // prefix length (set by set_prefix)
  cudaStream_t st;
  // activations
  float *h, *x, *q, *att, *ff, *part, *xs, *logits, *ext = nullptr;
  float *apm, *apl, *apacc;      // chunked-attention partials [rows][heads][MAXC](x HD)
  unsigned* tile_count;          // split-K tile arrival counters (reset by the last block)
  int ext_rows = 0;
  RowDesc* d_rows;
  int* d_samp;
  int* d_out;
  // caches
  // Paged per-request KV: per-layer pools [pages][PAGE][D] (one allocation per layer: WSL caps single device
  // allocations near 4 GiB). Page 0 belongs to the dummy slot. The pool size is the byte budget for KV.
  float* kc[NL] = {};
  float* vc[NL] = {};
  float *kp = nullptr, *vp = nullptr;
  int npages = 0, mps = 0;            // pool pages; max pages per slot = ceil(T / PAGE)
  int* d_pt = nullptr;                // page table [S+1][mps]
  std::vector<int> pt;                // host mirror
  std::vector<int> npg;               // pages held per slot
  std::vector<int> resv;              // pages expected per slot (admission estimate)
  std::vector<int> free_pages;
  SlotState ss;
  // host staging
  RowDesc* h_rows;
  int* h_samp;
  int* h_out;
  // host bookkeeping
  std::vector<int> pos_next;   // next position per slot
  std::vector<int> active;     // 0 free, 1 waiting prefill, 2 decoding, 3 finished (until released)
  std::vector<std::vector<int>> pending_text;
  std::map<int, cudaGraphExec_t> graphs;
  int use_graphs = 1;
  size_t part_floats;
#if !defined(MM_HIP)
  cublasHandle_t blas = nullptr;  // TURBO_T3_CUBLAS: cuBLAS fp32 (pedantic) for M >= cublas_min rows (not batch-invariant)
  void* blas_ws = nullptr;
  float* cbuf = nullptr;          // dense product [maxR][VS_PAD]
#endif
  int cublas_min = 0;             // 0 = off
  int qkv_pad = 1;                // TURBO_T3_QKV_PAD: QKV at 12-23 rows on cuBLAS with 32 rows
  int prefix_attn = 1;            // TURBO_T3_PREFIX_ATTN: shared-prefix attention chunks computed once per 8 rows
};

// K per split = 32 k-groups x KPT; KPT 16 (klen 512) everywhere except the 1024x1024 projection (KPT 8, klen 256).
// Fixed per weight shape, never per batch size, so a row's bits do not depend on its batch.
constexpr int kSplitQKV = 2, kSplitProj = 4, kSplitFC = 2, kSplitFCP = 8, kSplitHead = 2;

int gemm(Engine& e, const float* x, int M, int K, const float* W, int N, int splits, const Epi& ep,
         const uint8_t* Wq = nullptr) {
  if (M <= 0) return 0;
#if !defined(MM_HIP)
  // Per-shape row thresholds for the cuBLAS path (sm_86 screen, t3-prof): FFN-down (K = 4096) wins from 8 rows,
  // FFN-up and the projections from 16, the fused QKV (N = 3072) only from 24 (cuBLAS picks a slow tile at 16).
  int thr = e.cublas_min;
  if (thr == 1) thr = (N == 3 * D) ? 24 : (K == FF ? 8 : 16);
  // QKV at 12-23 rows: cuBLAS on 32 rows (the extra rows read stale activations, their products are never used)
  // beats both the custom kernel and cuBLAS's own 12-23-row tile.
  int Mc = M;
  if (e.cublas_min == 1 && e.qkv_pad && N == 3 * D && M >= 12 && M < 24) Mc = 32, thr = 12;
  if (!Wq && e.cublas_min > 0 && M >= thr && e.blas) {
    // y[M][N] = x[M][K] @ W[K][N] (row-major) == column-major C[N x M] = W[N x K] * x[K x M]
    const float one = 1.f, zero = 0.f;
    if (cublasSgemm(e.blas, CUBLAS_OP_N, CUBLAS_OP_N, N, Mc, K, &one, W, N, x, K, &zero, e.cbuf, N) !=
        CUBLAS_STATUS_SUCCESS) {
      std::snprintf(g_err, sizeof g_err, "cublasSgemm failed");
      return -1;
    }
    const size_t total = (size_t)M * N;
    const int blocks = (int)std::min<size_t>((total + 255) / 256, 4096);
    k_epi_dense<<<blocks, 256, 0, e.st>>>(e.cbuf, M, N, ep);
    return 0;
  }
#endif
  const int klen = K / splits;
  float* part = splits > 1 ? e.part : nullptr;
  if (splits > 1 && (size_t)splits * M * N > e.part_floats) {
    std::snprintf(g_err, sizeof g_err, "split-K workspace too small");
    return -1;
  }
  dim3 grid(N / 32, splits);
  if (Wq) {
    if (klen == 512) k_gemm_q8<16><<<grid, 256, 0, e.st>>>(x, M, K, Wq, N, part, e.tile_count, ep);
    else if (klen == 256) k_gemm_q8<8><<<grid, 256, 0, e.st>>>(x, M, K, Wq, N, part, e.tile_count, ep);
    else {
      std::snprintf(g_err, sizeof g_err, "unsupported K split %d", klen);
      return -1;
    }
    return 0;
  }
  if (klen == 512) k_gemm<16><<<grid, 256, 0, e.st>>>(x, M, K, W, N, part, e.tile_count, ep);
  else if (klen == 256) k_gemm<8><<<grid, 256, 0, e.st>>>(x, M, K, W, N, part, e.tile_count, ep);
  else {
    std::snprintf(g_err, sizeof g_err, "unsupported K split %d", klen);
    return -1;
  }
  return 0;
}

// Full 64-position chunks inside the shared voice prefix: attended by k_attn_prefix for all rows at once, from 8 rows
// (below that the per-row kernel is faster: 1 row 0.49 vs 0.70 ms, 4 rows 0.62 vs 0.76 ms of attention per step).
// Both paths give bit-identical partials, so the switch never changes a row's output.
constexpr int kPrefixAttnMinRows = 8;
static int prefix_chunks(const Engine& e, int n) {
  return (e.prefix_attn && n >= kPrefixAttnMinRows) ? e.P / ACH : 0;
}
static void attn_prefix(Engine& e, int n, const float* kp, const float* vp) {
  const int fc = prefix_chunks(e, n);
  if (fc > 0)
    k_attn_prefix<<<dim3(NH, fc, (n + ARB - 1) / ARB), 256, 0, e.st>>>(e.d_rows, n, e.q, kp, vp, e.apm, e.apl, e.apacc);
}

// Enqueue one forward over n rows already staged in d_rows; if ns > 0, sample ns rows listed in d_samp.
int enqueue_forward(Engine& e, int n, int ns) {
  k_embed<<<n, 256, 0, e.st>>>(e.d_rows, e.text_emb, e.speech_emb, e.ext, e.ss.next_tok, e.wpe, e.h, e.text_q8);
  for (int l = 0; l < NL; ++l) {
    const Layer& w = e.L[l];
    k_layernorm<<<n, 256, 0, e.st>>>(e.h, nullptr, w.ln1_g, w.ln1_b, e.x);
    Epi qkv{};
    qkv.mode = EPI_QKV;
    qkv.bias = w.attn_b;
    qkv.q = e.q;
    qkv.kc = e.kc[l];
    qkv.vc = e.vc[l];
    qkv.kp = e.kp + (size_t)l * e.P * D;
    qkv.vp = e.vp + (size_t)l * e.P * D;
    qkv.rows = e.d_rows;
    qkv.P = e.P;
    qkv.pt = e.d_pt;
    qkv.mps = e.mps;
    if (gemm(e, e.x, n, D, w.attn_w, 3 * D, kSplitQKV, qkv, w.attn_q)) return -1;
    attn_prefix(e, n, qkv.kp, qkv.vp);
    k_attn_chunk<<<dim3(n, NH, MAXC), 64, 0, e.st>>>(e.d_rows, e.q, qkv.kc, qkv.vc, qkv.kp, qkv.vp, e.d_pt, e.P,
                                                     e.mps, e.apm, e.apl, e.apacc, prefix_chunks(e, n));
    k_attn_merge<<<dim3(n, NH), 64, 0, e.st>>>(e.d_rows, e.apm, e.apl, e.apacc, e.att);
    Epi res{};
    res.mode = EPI_RESID;
    res.bias = w.proj_b;
    res.out = e.h;
    res.ldo = D;
    if (gemm(e, e.att, n, D, w.proj_w, D, kSplitProj, res, w.proj_q)) return -1;
    k_layernorm<<<n, 256, 0, e.st>>>(e.h, nullptr, w.ln2_g, w.ln2_b, e.x);
    Epi gl{};
    gl.mode = EPI_GELU;
    gl.bias = w.fc_b;
    gl.out = e.ff;
    gl.ldo = FF;
    if (gemm(e, e.x, n, D, w.fc_w, FF, kSplitFC, gl, w.fc_q)) return -1;
    Epi r2{};
    r2.mode = EPI_RESID;
    r2.bias = w.fcp_b;
    r2.out = e.h;
    r2.ldo = D;
    if (gemm(e, e.ff, n, FF, w.fcp_w, D, kSplitFCP, r2, w.fcp_q)) return -1;
  }
  if (ns > 0) {
    k_layernorm<<<ns, 256, 0, e.st>>>(e.h, e.d_samp, e.lnf_g, e.lnf_b, e.xs);
    Epi hd{};
    hd.mode = EPI_STORE;
    hd.bias = e.head_b;
    hd.out = e.logits;
    hd.ldo = VS_PAD;
    if (gemm(e, e.xs, ns, D, e.head_w, VS_PAD, kSplitHead, hd)) return -1;
    k_sample<<<ns, 1024, 0, e.st>>>(e.logits, VS_PAD, e.d_rows, e.d_samp, e.ss, e.d_out);
    MM_CHECK(cudaMemcpyAsync(e.h_out, e.d_out, sizeof(int) * 3 * ns, cudaMemcpyDeviceToHost, e.st));
  }
  MM_CHECK(cudaGetLastError());
  return 0;
}

int bucket_for(int n) {
  static const int b[] = {1, 2, 3, 4, 6, 8, 12, 16, 20, 24, 32, 40, 48, 56, 64, 80, 96, 112, 128};
  for (int v : b)
    if (v >= n) return v;
  return -1;
}

}  // namespace

extern "C" {

const char* t3_last_error() { return g_err; }

int t3_set_text_q8(void* engine, const void* text_q8) {
  static_cast<Engine*>(engine)->text_q8 = static_cast<const uint8_t*>(text_q8);
  return 0;
}

int t3_set_q8(void* engine, const uint64_t* ptrs, int n) {
  Engine* e = static_cast<Engine*>(engine);
  if (n != NL * 4) {
    std::snprintf(g_err, sizeof g_err, "expected %d Q8_0 weight pointers, got %d", NL * 4, n);
    return -1;
  }
  if (e->cublas_min > 0) {
    std::snprintf(g_err, sizeof g_err, "Q8_0 T3 weights need t3_cublas 0");
    return -1;
  }
  for (int l = 0; l < NL; ++l) {
    Layer& w = e->L[l];
    w.attn_q = reinterpret_cast<const uint8_t*>(ptrs[4 * l + 0]);
    w.proj_q = reinterpret_cast<const uint8_t*>(ptrs[4 * l + 1]);
    w.fc_q = reinterpret_cast<const uint8_t*>(ptrs[4 * l + 2]);
    w.fcp_q = reinterpret_cast<const uint8_t*>(ptrs[4 * l + 3]);
  }
  return 0;
}

void* t3_create(const uint64_t* ptrs, int nptrs, int max_slots, int max_suffix, int max_rows, int kv_pages) {
  if (nptrs != T3_NUM_PTRS) {
    std::snprintf(g_err, sizeof g_err, "expected %d weight pointers, got %d", T3_NUM_PTRS, nptrs);
    return nullptr;
  }
  if (max_slots < 1 || max_suffix < 8 || max_rows < 1 || kv_pages < 2) {
    std::snprintf(g_err, sizeof g_err, "bad geometry");
    return nullptr;
  }
  Engine* e = new Engine();
  int p = 0;
  auto f = [&]() { return reinterpret_cast<const float*>(ptrs[p++]); };
  e->wpe = f();
  e->text_emb = f();
  e->speech_emb = f();
  e->lnf_g = f();
  e->lnf_b = f();
  e->head_w = f();
  e->head_b = f();
  for (int l = 0; l < NL; ++l) {
    Layer& w = e->L[l];
    w.ln1_g = f(); w.ln1_b = f(); w.attn_w = f(); w.attn_b = f(); w.proj_w = f(); w.proj_b = f();
    w.ln2_g = f(); w.ln2_b = f(); w.fc_w = f(); w.fc_b = f(); w.fcp_w = f(); w.fcp_b = f();
  }
  e->S = max_slots;
  e->T = max_suffix;
  e->maxR = max_rows;
  const int S1 = max_slots + 1;
  auto fail = [&](const char* what) -> void* {
    std::snprintf(g_err, sizeof g_err, "allocation failed: %s", what);
    delete e;
    return nullptr;
  };
  {
    // The decode step is latency-critical and tiny next to the render kernels sharing the GPU: highest priority,
    // so its kernels are scheduled ahead of queued render work (turbo-cuda updated).
    int least = 0, greatest = 0;
    cudaDeviceGetStreamPriorityRange(&least, &greatest);
    // TURBO_T3_PRIO: 0 = lowest .. k = k steps above lowest (clamped); default 0 (render-bound pipeline: the render
    // stages get the priority, T3 fills the gaps with growing batches; see turbo-cuda DECISIONS 17)
    const char* tp = std::getenv("TURBO_T3_PRIO");
    int pr = least - (tp ? std::atoi(tp) : 0);
    if (pr < greatest) pr = greatest;
    if (cudaStreamCreateWithPriority(&e->st, cudaStreamNonBlocking, pr) != cudaSuccess) return fail("stream");
  }
#if !defined(MM_HIP)
  {
    // TURBO_T3_CUBLAS: unset/0 = off (batch-invariant T3 kernels only); 1 = per-shape thresholds; N >= 2 = from N rows
    if (const char* pa = std::getenv("TURBO_T3_PREFIX_ATTN")) e->prefix_attn = std::atoi(pa);
    if (const char* qp = std::getenv("TURBO_T3_QKV_PAD")) e->qkv_pad = std::atoi(qp);
    const char* cb = std::getenv("TURBO_T3_CUBLAS");
    e->cublas_min = cb ? std::atoi(cb) : 0;
    if (e->cublas_min > 0) {
      if (cublasCreate(&e->blas) != CUBLAS_STATUS_SUCCESS) return fail("cublas");
      cublasSetStream(e->blas, e->st);
      cublasSetMathMode(e->blas, CUBLAS_PEDANTIC_MATH);  // fp32 FFMA, no TF32
      if (cudaMalloc(&e->blas_ws, 32u << 20) != cudaSuccess) return fail("cublas workspace");
      cublasSetWorkspace(e->blas, e->blas_ws, 32u << 20);
      if (cudaMalloc(&e->cbuf, (size_t)max_rows * VS_PAD * 4) != cudaSuccess) return fail("cublas cbuf");
    }
  }
#endif
  const size_t R = max_rows;
  e->part_floats = R * 2 * VS_PAD;  // max splits*N: head 2*6592 (fc 2*4096, fcp 8*1024, qkv 2*3072, proj 4*1024)
  if (cudaMalloc(&e->h, R * D * 4) || cudaMalloc(&e->x, R * D * 4) || cudaMalloc(&e->q, R * D * 4) ||
      cudaMalloc(&e->att, R * D * 4) || cudaMalloc(&e->ff, R * FF * 4) || cudaMalloc(&e->part, e->part_floats * 4) ||
      cudaMalloc(&e->xs, R * D * 4) || cudaMalloc(&e->logits, R * VS_PAD * 4) ||
      cudaMalloc(&e->d_rows, R * sizeof(RowDesc)) || cudaMalloc(&e->d_samp, R * sizeof(int)) ||
      cudaMalloc(&e->d_out, R * 3 * sizeof(int)) || cudaMalloc(&e->apm, R * NH * MAXC * 4) ||
      cudaMalloc(&e->apl, R * NH * MAXC * 4) || cudaMalloc(&e->apacc, R * NH * MAXC * HD * 4) ||
      cudaMalloc(&e->tile_count, 1024 * sizeof(unsigned)) ||
      cudaMemsetAsync(e->tile_count, 0, 1024 * sizeof(unsigned), e->st) ||
      cudaMemsetAsync(e->x, 0, (size_t)R * D * 4, e->st))  // rows past a step's n are read by the padded QKV
    return fail("activations");
  e->npages = kv_pages;
  e->mps = (e->T + PAGE - 1) / PAGE;
  const size_t cache = (size_t)kv_pages * PAGE * D * 4;
  for (int l = 0; l < NL; ++l)
    if (cudaMalloc(&e->kc[l], cache) || cudaMalloc(&e->vc[l], cache)) return fail("kv cache");
  if (cudaMalloc(&e->d_pt, (size_t)S1 * e->mps * sizeof(int))) return fail("page table");
  e->pt.assign((size_t)S1 * e->mps, 0);  // unassigned entries point at page 0 (dummy slot's page)
  e->npg.assign(S1, 0);
  e->resv.assign(S1, 0);
  for (int pg = kv_pages - 1; pg >= 1; --pg) e->free_pages.push_back(pg);
  e->npg[max_slots] = 1;  // dummy slot: page 0
  SlotState& s = e->ss;
  if (cudaMalloc(&s.next_tok, S1 * 4) || cudaMalloc(&s.gen_count, S1 * 4) || cudaMalloc(&s.done, S1 * 4) ||
      cudaMalloc(&s.max_new, S1 * 4) || cudaMalloc(&s.presence, (size_t)S1 * PRES_WORDS * 4) ||
      cudaMalloc(&s.temperature, S1 * 4) || cudaMalloc(&s.top_k, S1 * 4) || cudaMalloc(&s.top_p, S1 * 4) ||
      cudaMalloc(&s.rep_penalty, S1 * 4) || cudaMalloc(&s.seed, S1 * 8))
    return fail("slot state");
  if (cudaHostAlloc(&e->h_rows, R * sizeof(RowDesc), cudaHostAllocDefault) ||
      cudaHostAlloc(&e->h_samp, R * sizeof(int), cudaHostAllocDefault) ||
      cudaHostAlloc(&e->h_out, R * 3 * sizeof(int), cudaHostAllocDefault))
    return fail("pinned host");
  e->pos_next.assign(S1, 0);
  e->active.assign(S1, 0);
  e->pending_text.assign(S1, {});
  // dummy slot: always done, so padded rows sample nothing
  k_slot_init<<<1, 256, 0, e->st>>>(e->ss, max_slots, 1.f, 1, 1.f, 1.f, 0, 0);
  int one = 1;
  cudaMemcpyAsync(e->ss.done + max_slots, &one, 4, cudaMemcpyHostToDevice, e->st);
  if (cudaStreamSynchronize(e->st) != cudaSuccess) return fail("init");
  return e;
}

void t3_destroy(void* hnd) {
  Engine* e = static_cast<Engine*>(hnd);
  if (!e) return;
  cudaStreamSynchronize(e->st);
  for (auto& g : e->graphs) cudaGraphExecDestroy(g.second);
  cudaFree(e->h); cudaFree(e->x); cudaFree(e->q); cudaFree(e->att); cudaFree(e->ff); cudaFree(e->part);
  cudaFree(e->xs); cudaFree(e->logits); cudaFree(e->d_rows); cudaFree(e->d_samp); cudaFree(e->d_out);
  cudaFree(e->apm); cudaFree(e->apl); cudaFree(e->apacc); cudaFree(e->tile_count);
  for (int l = 0; l < NL; ++l) { cudaFree(e->kc[l]); cudaFree(e->vc[l]); }
  cudaFree(e->kp); cudaFree(e->vp); cudaFree(e->ext); cudaFree(e->d_pt);
  SlotState& s = e->ss;
  cudaFree(s.next_tok); cudaFree(s.gen_count); cudaFree(s.done); cudaFree(s.max_new); cudaFree(s.presence);
  cudaFree(s.temperature); cudaFree(s.top_k); cudaFree(s.top_p); cudaFree(s.rep_penalty); cudaFree(s.seed);
  cudaFreeHost(e->h_rows); cudaFreeHost(e->h_samp); cudaFreeHost(e->h_out);
#if !defined(MM_HIP)
  if (e->blas) cublasDestroy(e->blas);
  cudaFree(e->blas_ws);
  cudaFree(e->cbuf);
#endif
  cudaStreamDestroy(e->st);
  delete e;
}

void t3_set_graphs(void* hnd, int on) { static_cast<Engine*>(hnd)->use_graphs = on; }

// Compute the shared prefix K/V from P host-provided embedding rows (fp32 [P][1024], before wpe).
int t3_set_prefix(void* hnd, const float* emb_host, int P) {
  Engine* e = static_cast<Engine*>(hnd);
  if (P < 1 || P + e->T > MAXL) {
    std::snprintf(g_err, sizeof g_err, "prefix length %d with suffix %d exceeds %d", P, e->T, MAXL);
    return -1;
  }
  for (auto& g : e->graphs) cudaGraphExecDestroy(g.second);
  e->graphs.clear();
  cudaFree(e->kp); cudaFree(e->vp); cudaFree(e->ext);
  e->P = P;
  MM_CHECK(cudaMalloc(&e->kp, (size_t)NL * P * D * 4));
  MM_CHECK(cudaMalloc(&e->vp, (size_t)NL * P * D * 4));
  // The shared-prefix attention also loads chunks that this loop has not computed yet, and drops those results. Zeroed,
  // they are not uninitialized reads, which drown out real ones in compute-sanitizer initcheck.
  MM_CHECK(cudaMemsetAsync(e->kp, 0, (size_t)NL * P * D * 4, e->st));
  MM_CHECK(cudaMemsetAsync(e->vp, 0, (size_t)NL * P * D * 4, e->st));
  MM_CHECK(cudaMalloc(&e->ext, (size_t)P * D * 4));
  MM_CHECK(cudaMemcpyAsync(e->ext, emb_host, (size_t)P * D * 4, cudaMemcpyHostToDevice, e->st));
  for (int r0 = 0; r0 < P; r0 += e->maxR) {
    const int n = std::min(e->maxR, P - r0);
    for (int i = 0; i < n; ++i) e->h_rows[i] = RowDesc{-1, r0 + i, 3, r0 + i};
    MM_CHECK(cudaMemcpyAsync(e->d_rows, e->h_rows, n * sizeof(RowDesc), cudaMemcpyHostToDevice, e->st));
    if (enqueue_forward(*e, n, 0)) return -1;
    MM_CHECK(cudaStreamSynchronize(e->st));
  }
  return 0;
}

// Admit one request into a free slot. Returns 0, or -1 (slot busy / text too long).
int t3_admit(void* hnd, int slot, const int* text, int n_text, float temperature, int top_k, float top_p,
             float rep_penalty, uint64_t seed, int max_new) {
  Engine* e = static_cast<Engine*>(hnd);
  if (slot < 0 || slot >= e->S || e->active[slot] != 0 || e->P == 0) {
    std::snprintf(g_err, sizeof g_err, "slot %d not free or no prefix", slot);
    return -1;
  }
  if (n_text < 1 || n_text + 1 + max_new > e->T || n_text + 1 > e->maxR) {
    std::snprintf(g_err, sizeof g_err, "request too long: %d text + %d new > %d", n_text, max_new, e->T);
    return -1;
  }
  // Byte admission: free pages minus what admitted requests are still expected to take must cover this request's
  // expected pages (text + start + an estimated 6 speech tokens per text token + 64, capped by max_new). A request
  // that outgrows the estimate stalls; if every request stalls, t3_step preempts one (recomputed later, same bytes).
  const int need = (n_text + 1 + PAGE - 1) / PAGE;
  const int est = std::min(e->mps, (n_text + 1 + std::min(max_new, 6 * n_text + 64) + PAGE - 1) / PAGE);
  int owed = 0;
  for (int s2 = 0; s2 < e->S; ++s2)
    if (e->active[s2] == 1 || e->active[s2] == 2) owed += std::max(0, e->resv[s2] - e->npg[s2]);
  if ((int)e->free_pages.size() - owed < est) {
    std::snprintf(g_err, sizeof g_err, "kv pool full");
    return 1;  // retry later
  }
  e->resv[slot] = est;
  for (int i = 0; i < need; ++i) {
    e->pt[(size_t)slot * e->mps + i] = e->free_pages.back();
    e->free_pages.pop_back();
  }
  e->npg[slot] = need;
  e->pending_text[slot].assign(text, text + n_text);
  e->active[slot] = 1;
  k_slot_init<<<1, 256, 0, e->st>>>(e->ss, slot, temperature, top_k, top_p, rep_penalty, seed, max_new);
  MM_CHECK(cudaGetLastError());
  return 0;
}

void t3_release(void* hnd, int slot) {
  Engine* e = static_cast<Engine*>(hnd);
  if (slot >= 0 && slot < e->S) {
    for (int i = 0; i < e->npg[slot]; ++i) {
      e->free_pages.push_back(e->pt[(size_t)slot * e->mps + i]);
      e->pt[(size_t)slot * e->mps + i] = 0;
    }
    e->npg[slot] = 0;
    e->resv[slot] = 0;
    e->active[slot] = 0;
    e->pending_text[slot].clear();
  }
}

// One engine step. Writes up to n triples (slot, token, done) into out; returns the count, or -1 on error.
// Finished slots stay reserved until t3_release.
int t3_step(void* hnd, int* out, int out_cap) {
  Engine* e = static_cast<Engine*>(hnd);
  int n = 0, ns = 0;
  bool prefill = false;
  // prefill rows first (whole requests that fit), then one decode row per decoding slot
  for (int s = 0; s < e->S; ++s) {
    if (e->active[s] != 1) continue;
    const auto& tx = e->pending_text[s];
    const int need = (int)tx.size() + 1;
    if (n + need > e->maxR) continue;  // next step
    for (size_t i = 0; i < tx.size(); ++i) e->h_rows[n++] = RowDesc{s, e->P + (int)i, 0, tx[i]};
    e->h_rows[n] = RowDesc{s, e->P + (int)tx.size(), 1, START_TOK};
    e->h_samp[ns++] = n++;
    e->pos_next[s] = e->P + (int)tx.size() + 1;
    e->active[s] = 2;
    prefill = true;
  }
  for (int s = 0; s < e->S; ++s) {
    if (e->active[s] != 2) continue;
    bool fresh = false;  // admitted in this step: its first draw is already staged
    for (int i = 0; i < ns; ++i)
      if (e->h_rows[e->h_samp[i]].slot == s && e->h_rows[e->h_samp[i]].kind == 1) fresh = true;
    if (fresh) continue;
    if (n >= e->maxR) break;
    const int t = e->pos_next[s] - e->P;  // suffix index of this decode row
    if (t / PAGE >= e->npg[s]) {          // crosses into a new page
      if (e->free_pages.empty() || t / PAGE >= e->mps) continue;  // stall this row until pages free up
      e->pt[(size_t)s * e->mps + e->npg[s]++] = e->free_pages.back();
      e->free_pages.pop_back();
    }
    e->h_rows[n] = RowDesc{s, e->pos_next[s]++, 2, 0};
    e->h_samp[ns++] = n++;
  }
  if (n == 0) {
    // Every decoding request is stalled on pages: preempt the one with the fewest pages (least work lost).
    int victim = -1;
    for (int s = 0; s < e->S; ++s)
      if (e->active[s] == 2 && (victim < 0 || e->npg[s] < e->npg[victim])) victim = s;
    if (victim < 0 || out_cap < 1) return 0;
    t3_release(e, victim);
    out[0] = victim; out[1] = -2; out[2] = 1;  // token -2: preempted, resubmit the request
    return 1;
  }
  if (ns > out_cap) {
    std::snprintf(g_err, sizeof g_err, "output capacity %d < %d", out_cap, ns);
    return -1;
  }
  MM_CHECK(cudaMemcpyAsync(e->d_pt, e->pt.data(), e->pt.size() * sizeof(int), cudaMemcpyHostToDevice, e->st));
  const int b = prefill ? -1 : bucket_for(n);
  if (e->use_graphs && b > 0 && b <= e->maxR) {
    for (int i = n; i < b; ++i) {  // padding rows on the always-done dummy slot
      e->h_rows[i] = RowDesc{e->S, e->P, 1, 0};
      e->h_samp[i] = i;
    }
    MM_CHECK(cudaMemcpyAsync(e->d_rows, e->h_rows, b * sizeof(RowDesc), cudaMemcpyHostToDevice, e->st));
    MM_CHECK(cudaMemcpyAsync(e->d_samp, e->h_samp, b * sizeof(int), cudaMemcpyHostToDevice, e->st));
    auto it = e->graphs.find(b);
    if (it == e->graphs.end()) {
      cudaGraph_t g;
      MM_CHECK(cudaStreamBeginCapture(e->st, cudaStreamCaptureModeThreadLocal));
      const int rc = enqueue_forward(*e, b, b);
      cudaError_t ce = cudaStreamEndCapture(e->st, &g);
      if (rc || ce != cudaSuccess) {
        if (!rc) std::snprintf(g_err, sizeof g_err, "graph capture failed: %s", cudaGetErrorString(ce));
        return -1;
      }
      cudaGraphExec_t ge;
      MM_CHECK(cudaGraphInstantiateWithFlags(&ge, g, 0));
      cudaGraphDestroy(g);
      it = e->graphs.emplace(b, ge).first;
    }
    MM_CHECK(cudaGraphLaunch(it->second, e->st));
  } else {
    MM_CHECK(cudaMemcpyAsync(e->d_rows, e->h_rows, n * sizeof(RowDesc), cudaMemcpyHostToDevice, e->st));
    MM_CHECK(cudaMemcpyAsync(e->d_samp, e->h_samp, ns * sizeof(int), cudaMemcpyHostToDevice, e->st));
    if (enqueue_forward(*e, n, ns)) return -1;
  }
  MM_CHECK(cudaStreamSynchronize(e->st));
  int k = 0;
  for (int i = 0; i < ns; ++i) {
    const int s = e->h_out[3 * i];
    out[3 * k] = s;
    out[3 * k + 1] = e->h_out[3 * i + 1];
    out[3 * k + 2] = e->h_out[3 * i + 2];
    if (e->h_out[3 * i + 2]) e->active[s] = 3;
    ++k;
  }
  return k;
}

// Debug/parity: run arbitrary rows eagerly (no sampling) and copy the head logits of rows `samp` to host.
int t3_forward_logits(void* hnd, const int* rows4, int n, const int* samp, int ns, float* logits_host) {
  Engine* e = static_cast<Engine*>(hnd);
  if (n > e->maxR || ns > e->maxR) return -1;
  for (int i = 0; i < n; ++i) e->h_rows[i] = RowDesc{rows4[4 * i], rows4[4 * i + 1], rows4[4 * i + 2], rows4[4 * i + 3]};
  for (int i = 0; i < ns; ++i) e->h_samp[i] = samp[i];
  // debug path: give slot 0 enough pages for the rows (released at the end)
  int maxt = 0;
  for (int i = 0; i < n; ++i) maxt = std::max(maxt, e->h_rows[i].pos - e->P + 1);
  const int need = (maxt + PAGE - 1) / PAGE;
  if (e->active[0] != 0 || need > (int)e->free_pages.size() || need > e->mps) return -1;
  for (int i = 0; i < need; ++i) {
    e->pt[i] = e->free_pages.back();
    e->free_pages.pop_back();
  }
  e->npg[0] = need;
  MM_CHECK(cudaMemcpyAsync(e->d_pt, e->pt.data(), e->pt.size() * sizeof(int), cudaMemcpyHostToDevice, e->st));
  MM_CHECK(cudaMemcpyAsync(e->d_rows, e->h_rows, n * sizeof(RowDesc), cudaMemcpyHostToDevice, e->st));
  MM_CHECK(cudaMemcpyAsync(e->d_samp, e->h_samp, ns * sizeof(int), cudaMemcpyHostToDevice, e->st));
  if (enqueue_forward(*e, n, 0)) return -1;
  if (ns > 0) {
    k_layernorm<<<ns, 256, 0, e->st>>>(e->h, e->d_samp, e->lnf_g, e->lnf_b, e->xs);
    Epi hd{};
    hd.mode = EPI_STORE;
    hd.bias = e->head_b;
    hd.out = e->logits;
    hd.ldo = VS_PAD;
    if (gemm(*e, e->xs, ns, D, e->head_w, VS_PAD, kSplitHead, hd)) return -1;
    MM_CHECK(cudaMemcpyAsync(logits_host, e->logits, (size_t)ns * VS_PAD * 4, cudaMemcpyDeviceToHost, e->st));
  }
  MM_CHECK(cudaStreamSynchronize(e->st));
  t3_release(e, 0);
  return 0;
}

// Debug attribution: one eager forward of n decode-like rows on the dummy slot (positions P..P+n-1, attention over
// about P+n positions), with events between kernel groups; ms_out[0..7] = embed, ln, qkv, attn, proj, fc, fcp,
// head+sample, summed over layers and averaged over iters. Not for timed paths.
int t3_profile(void* hnd, int n, int iters, float* ms_out) {
  Engine* e = static_cast<Engine*>(hnd);
  if (n < 1 || n > e->maxR || n > PAGE) return -1;
  for (int i = 0; i < n; ++i) {
    e->h_rows[i] = RowDesc{e->S, e->P + i, 1, 0};
    e->h_samp[i] = i;
  }
  MM_CHECK(cudaMemcpyAsync(e->d_rows, e->h_rows, n * sizeof(RowDesc), cudaMemcpyHostToDevice, e->st));
  MM_CHECK(cudaMemcpyAsync(e->d_samp, e->h_samp, n * sizeof(int), cudaMemcpyHostToDevice, e->st));
  MM_CHECK(cudaMemcpyAsync(e->d_pt, e->pt.data(), e->pt.size() * sizeof(int), cudaMemcpyHostToDevice, e->st));
  std::vector<cudaEvent_t> ev(2 + NL * 7 + 2);
  for (auto& x : ev) cudaEventCreate(&x);
  double acc[8] = {0};
  for (int it = 0; it < iters + 1; ++it) {
    int k = 0;
    cudaEventRecord(ev[k++], e->st);
    k_embed<<<n, 256, 0, e->st>>>(e->d_rows, e->text_emb, e->speech_emb, e->ext, e->ss.next_tok, e->wpe, e->h, e->text_q8);
    cudaEventRecord(ev[k++], e->st);
    for (int l = 0; l < NL; ++l) {
      const Layer& w = e->L[l];
      k_layernorm<<<n, 256, 0, e->st>>>(e->h, nullptr, w.ln1_g, w.ln1_b, e->x);
      cudaEventRecord(ev[k++], e->st);
      Epi qkv{};
      qkv.mode = EPI_QKV; qkv.bias = w.attn_b; qkv.q = e->q; qkv.kc = e->kc[l]; qkv.vc = e->vc[l];
      qkv.kp = e->kp + (size_t)l * e->P * D; qkv.vp = e->vp + (size_t)l * e->P * D; qkv.rows = e->d_rows;
      qkv.P = e->P; qkv.pt = e->d_pt; qkv.mps = e->mps;
      if (gemm(*e, e->x, n, D, w.attn_w, 3 * D, kSplitQKV, qkv, w.attn_q)) return -1;
      cudaEventRecord(ev[k++], e->st);
      attn_prefix(*e, n, qkv.kp, qkv.vp);
      k_attn_chunk<<<dim3(n, NH, MAXC), 64, 0, e->st>>>(e->d_rows, e->q, qkv.kc, qkv.vc, qkv.kp, qkv.vp, e->d_pt,
                                                        e->P, e->mps, e->apm, e->apl, e->apacc, prefix_chunks(*e, n));
      k_attn_merge<<<dim3(n, NH), 64, 0, e->st>>>(e->d_rows, e->apm, e->apl, e->apacc, e->att);
      cudaEventRecord(ev[k++], e->st);
      Epi res{}; res.mode = EPI_RESID; res.bias = w.proj_b; res.out = e->h; res.ldo = D;
      if (gemm(*e, e->att, n, D, w.proj_w, D, kSplitProj, res, w.proj_q)) return -1;
      cudaEventRecord(ev[k++], e->st);
      k_layernorm<<<n, 256, 0, e->st>>>(e->h, nullptr, w.ln2_g, w.ln2_b, e->x);
      cudaEventRecord(ev[k++], e->st);
      Epi gl{}; gl.mode = EPI_GELU; gl.bias = w.fc_b; gl.out = e->ff; gl.ldo = FF;
      if (gemm(*e, e->x, n, D, w.fc_w, FF, kSplitFC, gl, w.fc_q)) return -1;
      cudaEventRecord(ev[k++], e->st);
      Epi r2{}; r2.mode = EPI_RESID; r2.bias = w.fcp_b; r2.out = e->h; r2.ldo = D;
      if (gemm(*e, e->ff, n, FF, w.fcp_w, D, kSplitFCP, r2, w.fcp_q)) return -1;
      cudaEventRecord(ev[k++], e->st);
    }
    k_layernorm<<<n, 256, 0, e->st>>>(e->h, e->d_samp, e->lnf_g, e->lnf_b, e->xs);
    Epi hd{}; hd.mode = EPI_STORE; hd.bias = e->head_b; hd.out = e->logits; hd.ldo = VS_PAD;
    if (gemm(*e, e->xs, n, D, e->head_w, VS_PAD, kSplitHead, hd)) return -1;
    k_sample<<<n, 1024, 0, e->st>>>(e->logits, VS_PAD, e->d_rows, e->d_samp, e->ss, e->d_out);
    cudaEventRecord(ev[k++], e->st);
    MM_CHECK(cudaStreamSynchronize(e->st));
    if (it == 0) continue;  // warm
    float t;
    cudaEventElapsedTime(&t, ev[0], ev[1]); acc[0] += t;
    for (int l = 0; l < NL; ++l) {
      const int b = 2 + l * 7;
      const int phase[7] = {1, 2, 3, 4, 1, 5, 6};  // ln1, qkv, attn, proj, ln2, fc, fcp
      for (int j = 0; j < 7; ++j) {
        cudaEventElapsedTime(&t, ev[b + j - 1], ev[b + j]);
        acc[phase[j]] += t;
      }
    }
    cudaEventElapsedTime(&t, ev[1 + NL * 7], ev[2 + NL * 7]); acc[7] += t;
  }
  for (int i = 0; i < 8; ++i) ms_out[i] = (float)(acc[i] / iters);
  for (auto& x : ev) cudaEventDestroy(x);
  return 0;
}

int t3_prefix_len(void* hnd) { return static_cast<Engine*>(hnd)->P; }
int t3_free_pages(void* hnd) { return (int)static_cast<Engine*>(hnd)->free_pages.size(); }

}  // extern "C"

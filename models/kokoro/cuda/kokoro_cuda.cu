// Kokoro-82M on CUDA (RTX 3060, sm_86), fp32 X tier.
// Forked from the HIP backend (models/kokoro/hip/kokoro_hip.cpp @ 43a38ca): stage A (PL-BERT,
// duration predictor, text encoder), F0/N and the decoder run time-major over packed segments with cuBLAS (pedantic
// fp32, no TF32) and the kk_kernels.cuh kernels. The iSTFTNet generator (~85% of GPU time) is replaced by a
// channel-major per-request path on the core vck conv family, see gen_cm() and kernels/gpu/kokoro/kc_gen.cuh.
#include "../../../kernels/gpu/kokoro/kk_kernels.cuh"
#include "../../../kernels/gpu/kokoro/kc_gen.cuh"
#include "../../../kernels/gpu/kokoro/adain_act.cuh"
#include "vck/vck.h"
#include "kokoro_cuda.h"
#include "../gguf_pack.h"


#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <map>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

#define HC(x) do { hipError_t e_ = (x); if (e_ != hipSuccess) throw std::runtime_error(std::string("HIP ") + hipGetErrorString(e_) + " at " + __FILE__ + ":" + std::to_string(__LINE__)); } while (0)
#define BC(x) do { int s_ = (x); if (s_ != 0) throw std::runtime_error(std::string("BLAS ") + kk_blas_err(s_) + " at " + std::to_string(__LINE__)); } while (0)

static thread_local std::string g_err;

namespace {

struct Dom {  // packed layout of one length domain for one batch
  int n = 0, rows = 0;
  std::vector<int> start, len;
  int2* rmap = nullptr;
  int *d_start = nullptr, *d_len = nullptr;
  int *cbeg = nullptr, *cend = nullptr, *sc0 = nullptr, *sc1 = nullptr;
  int nchunks = 0;
};

struct AdaIN { int side; int C; int off; const float *inw, *inb; };

struct Engine {
  hipStream_t st{};
  kk_blas_t blas{};
  char* wdev = nullptr;
  std::map<std::string, std::pair<std::vector<int64_t>, float*>> W;
  // concatenated AdaIN fc: side 0 = decoder style (ref_s[:128]), side 1 = predictor style (ref_s[128:])
  float *fcw[2] = {nullptr, nullptr}, *fcb[2] = {nullptr, nullptr};
  int fcn[2] = {0, 0};
  std::map<std::string, AdaIN> ada;
  // Activation arena: a bump allocator over a list of device blocks. arena_top counts through the blocks in order; a
  // block is added only when an allocation does not fit in the ones held, so nothing in use ever moves. arena_peak
  // leaves out the block tails skipped that way (gap): it is what one block would need.
  struct Block { char* p; size_t size, gap; };
  std::vector<Block> blocks;
  size_t arena_top = 0, arena_peak = 0;
  int microbatch = 8;
  int prof = 0;  // KK_PROFILE: 1 = keep stage timings (kk_last_profile), 2 = also print them
  std::string last_prof;
  std::vector<std::pair<std::string, float>> times;
  hipEvent_t ev0{}, ev1{};

  ~Engine() {  // free everything kk_create allocated (model unload must return device memory)
    if (st) cudaStreamSynchronize(st);
    if (owner) {
      for (auto& kv : WT) cudaFree(kv.second);
      for (auto& kv : WTT) cudaFree(kv.second);
      for (auto& kv : VP) cudaFree(kv.second);
      for (auto& kv : VL) cudaFree(kv.second);
      for (int s = 0; s < 2; ++s) { if (fcw[s]) cudaFree(fcw[s]); if (fcb[s]) cudaFree(fcb[s]); }
      if (wdev) cudaFree(wdev);
    }
    free_blocks();
    if (hostbuf) cudaFreeHost(hostbuf);
    if (stage) cudaFreeHost(stage);
    if (blas) cublasDestroy(blas);
    if (ev0) cudaEventDestroy(ev0);
    if (ev1) cudaEventDestroy(ev1);
    for (auto& ev : pev) if (ev) cudaEventDestroy(ev);
    if (st) cudaStreamDestroy(st);
  }

  float* w(const std::string& k) {
    auto it = W.find(k);
    if (it == W.end()) throw std::runtime_error("missing weight " + k);
    return it->second.second;
  }
  const std::vector<int64_t>& shape(const std::string& k) { return W.at(k).first; }

  void add_block(size_t bytes) {
    constexpr size_t step = size_t{32} << 20;
    const size_t size = (bytes + step - 1) & ~(step - 1);
    char* p = nullptr;
    const hipError_t e = hipMalloc(&p, size);
    if (e != hipSuccess) cudaGetLastError();  // else this thread's next launch check reports it for another request
    HC(e);
    blocks.push_back({p, size, 0});
  }
  void free_blocks() {
    for (auto& k : blocks) cudaFree(k.p);
    blocks.clear();
  }

  void* alloc(size_t bytes, bool zero = true) {
    const size_t b = (bytes + 255) & ~size_t(255);
    size_t base = 0, gaps = 0, i = 0;  // block i covers [base, base + its size) of arena_top's range
    for (;;) {
      if (i == blocks.size()) add_block(b);
      const size_t end = base + blocks[i].size;
      if (arena_top + b <= end) break;
      if (arena_top <= base) {  // too small and nothing live in it: give it back, not hold it beside a larger one
        HC(hipStreamSynchronize(st));
        HC(cudaFree(blocks[i].p));
        blocks.erase(blocks.begin() + i);
        continue;
      }
      if (arena_top < end) {  // does not fit: skip the rest of this block
        blocks[i].gap = end - arena_top;
        arena_top = end;
      }
      base = end;
      gaps += blocks[i++].gap;
    }
    blocks[i].gap = 0;
    void* p = blocks[i].p + (arena_top - base);
    arena_top += b;
    arena_peak = std::max(arena_peak, arena_top - gaps);
    if (zero) HC(hipMemsetAsync(p, 0, b, st));
    return p;
  }
  float* falloc(size_t n, bool zero = true) { return (float*)alloc(n * sizeof(float), zero); }

  char* stage = nullptr;  // pinned host staging; reset only after a stream sync
  size_t stage_size = 64 << 20, stage_top = 0;
  template <class T> T* upload(const std::vector<T>& v) {
    T* p = (T*)alloc(std::max<size_t>(1, v.size()) * sizeof(T), false);
    if (v.empty()) return p;
    size_t b = (v.size() * sizeof(T) + 255) & ~size_t(255);
    if (stage_top + b > stage_size) { HC(hipStreamSynchronize(st)); stage_top = 0; }
    if (b > stage_size) throw std::runtime_error("upload larger than staging");
    char* h = stage + stage_top;
    stage_top += b;
    memcpy(h, v.data(), v.size() * sizeof(T));
    HC(hipMemcpyAsync(p, h, v.size() * sizeof(T), hipMemcpyHostToDevice, st));
    return p;
  }

  Dom make_dom(const std::vector<int>& lens, int gap = KK_GAP) {
    Dom d;
    d.n = (int)lens.size();
    d.len = lens;
    int r = gap;
    for (int L : lens) { d.start.push_back(r); r += L + gap; }
    d.rows = r;
    std::vector<int2> rm(r, make_int2(-1, 0));
    std::vector<int> cb, ce, s0, s1;
    for (int s = 0; s < d.n; ++s) {
      for (int i = 0; i < lens[s]; ++i) rm[d.start[s] + i] = make_int2(s, i);
      s0.push_back((int)cb.size());
      for (int i = 0; i < lens[s]; i += 1024) { cb.push_back(d.start[s] + i); ce.push_back(d.start[s] + std::min(lens[s], i + 1024)); }
      s1.push_back((int)cb.size());
    }
    d.nchunks = (int)cb.size();
    d.rmap = upload(rm);
    d.d_start = upload(d.start);
    d.d_len = upload(d.len);
    d.cbeg = upload(cb); d.cend = upload(ce); d.sc0 = upload(s0); d.sc1 = upload(s1);
    return d;
  }

  static int nblk(size_t n) { return (int)std::min<size_t>((n + 255) / 256, 65536); }

  std::string dumpdir;
  // debug: write segment 0 of a packed tensor as raw fp32 <dumpdir>/<name>.<rows>x<C>.f32
  void dump(const char* name, const float* x, int ld, int C, int start, int len) {
    if (dumpdir.empty()) return;
    std::vector<float> h((size_t)len * ld);
    HC(hipStreamSynchronize(st));
    HC(hipMemcpy(h.data(), x + (size_t)start * ld, h.size() * 4, hipMemcpyDeviceToHost));
    std::string fn = dumpdir + "/" + name + "." + std::to_string(len) + "x" + std::to_string(C) + ".f32";
    FILE* f = fopen(fn.c_str(), "wb");
    for (int r = 0; r < len; ++r) fwrite(&h[(size_t)r * ld], 4, C, f);
    fclose(f);
  }
  void dumpd(const char* name, const float* x, int ld, int C, const Dom& d) { dump(name, x, ld, C, d.start[0], d.len[0]); }

  void tic() { if (prof) HC(hipEventRecord(ev0, st)); }
  void toc(const char* name) {
    if (!prof) return;
    HC(hipEventRecord(ev1, st));
    HC(hipEventSynchronize(ev1));
    float ms = 0;
    HC(hipEventElapsedTime(&ms, ev0, ev1));
    times.push_back({name, ms});
    HC(hipEventRecord(ev0, st));
  }

  // Y (rows x N, ldy) = X (rows x K, ldx) @ Wt^T, Wt row-major (N x K) [PyTorch Linear layout]. beta 0 or 1.
  // GEMM backend. 0 (default) = k_gemm: own fp32 kernel, one fixed-order fmaf chain per output, batch-invariant bytes.
  // 1 = cuBLAS sgemm (KK_GEMM=blas; cuBLAS picks kernels per M, so outputs change with the batch).
  int gemm_mode = 0;
  int gemm_mid = 1;  // KK_GEMM_MID=0 disables the 64x64 k_gemm tile (A/B)
  std::map<const float*, float*> WTT;  // Linear weight (N x K) -> its transpose (K x N) for k_gemm
  void gemm(const float* X, int ldx, const float* Wt, int K, int N, float* Y, int ldy, int rows, float beta = 0.f) {
    if (rows <= 0) return;
    if (gemm_mode == 1 || beta != 0.f) {
      BC(kk_sgemm_tn(blas, N, rows, K, Wt, K, X, ldx, beta, Y, ldy));
      return;
    }
    auto it = WTT.find(Wt);
    if (it == WTT.end()) throw std::runtime_error("k_gemm: no transposed copy of a weight");
    const float* wt = it->second;
    const bool vec = (ldx % 4 == 0) && (N % 4 == 0) && (((uintptr_t)X & 15) == 0) && (((uintptr_t)wt & 15) == 0);
    const long big = (long)((rows + 127) / 128) * ((N + 127) / 128);
    const long mid = (long)((rows + 63) / 64) * ((N + 63) / 64);
    if (big >= 56) {  // enough 128x128 tiles for 28 SMs x 2; else 64x64, else 32x64 (same per-output order -> same bytes)
      dim3 g((rows + 127) / 128, (N + 127) / 128);
      if (vec) k_gemm<128, 128, true><<<g, 256, 0, st>>>(X, ldx, wt, K, N, Y, ldy, rows);
      else k_gemm<128, 128, false><<<g, 256, 0, st>>>(X, ldx, wt, K, N, Y, ldy, rows);
    } else if (gemm_mid && mid >= 56) {
      dim3 g((rows + 63) / 64, (N + 63) / 64);
      if (vec) k_gemm<64, 64, true><<<g, 256, 0, st>>>(X, ldx, wt, K, N, Y, ldy, rows);
      else k_gemm<64, 64, false><<<g, 256, 0, st>>>(X, ldx, wt, K, N, Y, ldy, rows);
    } else {
      dim3 g((rows + 31) / 32, (N + 63) / 64);
      if (vec) k_gemm<32, 64, true><<<g, 256, 0, st>>>(X, ldx, wt, K, N, Y, ldy, rows);
      else k_gemm<32, 64, false><<<g, 256, 0, st>>>(X, ldx, wt, K, N, Y, ldy, rows);
    }
  }

  // Conv1d 'same' (stride 1) on a packed domain: taps (K, Cout, Cin), dilation dil. y must not alias x.
  void conv(const float* x, int ldx, int Cin, const std::string& name, int Cout, int dil, float* y, int ldy, const Dom& d) {
    auto& sh = shape(name + ".w");
    int K = (int)sh[0];
    if (sh[1] != Cout || sh[2] != Cin) throw std::runtime_error("conv shape " + name);
    int pad = (K - 1) * dil / 2;
    if (pad > KK_GAP) throw std::runtime_error("pad > gap");
    const float* Wk = w(name + ".w");
    int M = d.rows - 2 * KK_GAP;
    for (int k = 0; k < K; ++k)
      gemm(x + (size_t)(KK_GAP + k * dil - pad) * ldx, ldx, Wk + (size_t)k * Cout * Cin, Cin, Cout, y + (size_t)KK_GAP * ldy, ldy, M,
           k == 0 ? 0.f : 1.f);
  }

  // 0 = BLAS per-tap GEMMs, 1 = k_conv_tile, 2 = k_conv_v2 (KK_CONV=blas|tile|v2). Default: v2 on HIP (block-001 winner,
  // measured there via KK_CONV=v2), BLAS on CUDA (cuBLAS per-tap was faster than v2 on an RTX 3060 screen).
  int conv_mode = 2;  // v2 by default: fixed-order FFMA, batch-invariant (cuBLAS per-tap picks kernels per M)
  std::map<std::string, float*> WT;  // conv taps transposed to (K, Cin, Cout) for k_conv_v2
  std::map<std::string, float*> VP;  // generator convs packed for vck (vck_conv1d_pack / vck_convt1d_pack)
  int gen_mode = 1;                  // 1 = channel-major vck generator (default), 0 = kokoro-hip time-major path
  float* nc0_cm = nullptr;           // noise_convs[0] weight (256, 264) as exported (row-major)

  template <int K>
  void launch_v2(const float* x, int Cin, const float* wt, int Cout, int dil, int pad, float* y, const Dom& d, const float* bias,
                 const float* res, int ldr, float scale) {
    int nb = (d.rows + 128 * dil - 1) / (128 * dil);
    dim3 grid(nb * dil, (Cout + 63) / 64);
    k_conv_v2<K><<<grid, 256, 0, st>>>(x, Cin, wt, Cout, dil, pad, d.rows, bias, res, ldr, scale, y, d.rmap);
  }
  // y = ((conv(x) + bias) + res) * scale over the whole packed domain, gap rows -> 0
  void conv_ep(const float* x, int Cin, const std::string& name, int Cout, int dil, float* y, const Dom& d, const float* bias,
               const float* res, int ldr, float scale) {
    if (conv_mode == 0) {
      conv(x, Cin, Cin, name, Cout, dil, y, Cout, d);
      epilogue(y, Cout, Cout, d, bias, res, ldr, scale);
      return;
    }
    auto& sh = shape(name + ".w");
    int K = (int)sh[0];
    if (sh[1] != Cout || sh[2] != Cin) throw std::runtime_error("conv shape " + name);
    int pad = (K - 1) * dil / 2;
    if (pad > KK_GAP) throw std::runtime_error("pad > gap");
    if (conv_mode == 2) {
      const float* wt = WT.at(name + ".w");
      switch (K) {
        case 3: launch_v2<3>(x, Cin, wt, Cout, dil, pad, y, d, bias, res, ldr, scale); return;
        case 5: launch_v2<5>(x, Cin, wt, Cout, dil, pad, y, d, bias, res, ldr, scale); return;
        case 7: launch_v2<7>(x, Cin, wt, Cout, dil, pad, y, d, bias, res, ldr, scale); return;
        case 11: launch_v2<11>(x, Cin, wt, Cout, dil, pad, y, d, bias, res, ldr, scale); return;
        default: break;
      }
    }
    dim3 grid((d.rows + KK_CT_BM - 1) / KK_CT_BM, (Cout + KK_CT_BN - 1) / KK_CT_BN);
    k_conv_tile<<<grid, 256, 0, st>>>(x, Cin, w(name + ".w"), Cout, K, dil, pad, 0, d.rows, bias, res, ldr, scale, y, Cout, d.rmap, d.rows);
  }

  void epilogue(float* y, int ldy, int C, const Dom& d, const float* bias, const float* res, int ldr, float scale) {
    k_epilogue<<<nblk((size_t)d.rows * C), 256, 0, st>>>(y, ldy, C, d.rows, bias, res, ldr, scale, d.rmap);
  }

  float2* in_stats(const float* x, int ldx, int C, const Dom& d) {
    float4* part = (float4*)alloc((size_t)d.nchunks * C * sizeof(float4), false);
    float2* stats = (float2*)alloc((size_t)d.n * C * sizeof(float2), false);
    k_in_partial<<<dim3(d.nchunks, (C + 63) / 64), dim3(64, 4), 0, st>>>(x, ldx, C, d.cbeg, d.cend, part);
    k_in_final<<<dim3(d.n, (C + 63) / 64), 64, 0, st>>>(part, C, d.sc0, d.sc1, 1e-5f, stats);
    return stats;
  }

  void adain_act(const float* x, int ldx, float* y, int ldy, int C, const Dom& d, const std::string& name, const float* gb[2],
                 const int ldgb[2], int act, float slope, const float* alpha) {
    auto& a = ada.at(name);
    if (a.C != C) throw std::runtime_error("adain C " + name);
    float2* stats = in_stats(x, ldx, C, d);
    k_adain_act<<<nblk((size_t)d.rows * C), 256, 0, st>>>(x, ldx, y, ldy, C, d.rows, stats, a.inw, a.inb, gb[a.side],
                                                           ldgb[a.side], a.off, act, slope, alpha, d.rmap);
  }

  // StyleTTS2 AdainResBlk1d. x on domain din (Cin, ld ldx); out y on dout (Cout, ld Cout). upsample: dout = 2x din.
  void resblk1d(const std::string& n, const float* x, int ldx, int Cin, int Cout, bool up, const Dom& din, const Dom& dout,
                float* y, const float* gb[2], const int ldgb[2]) {
    size_t mark = arena_top;
    float* t1 = falloc((size_t)din.rows * Cin, false);
    adain_act(x, ldx, t1, Cin, Cin, din, n + ".n1", gb, ldgb, ACT_LEAKY, 0.2f, nullptr);
    const float* c1in = t1;
    if (up) {
      float* t1u = falloc((size_t)dout.rows * Cin, false);
      k_dwconvT<<<nblk((size_t)dout.rows * Cin), 256, 0, st>>>(t1, din.d_start, din.d_len, w(n + ".pool.w"), w(n + ".pool.b"), t1u, Cin,
                                                                dout.rows, dout.rmap);
      c1in = t1u;
    }
    float* t2 = falloc((size_t)dout.rows * Cout);
    conv_ep(c1in, Cin, n + ".c1", Cout, 1, t2, dout, w(n + ".c1.b"), nullptr, 0, 1.f);
    float* t3 = falloc((size_t)dout.rows * Cout, false);
    adain_act(t2, Cout, t3, Cout, Cout, dout, n + ".n2", gb, ldgb, ACT_LEAKY, 0.2f, nullptr);
    // shortcut
    const float* sc = x;
    int ldsc = ldx;
    if (up) {
      float* xu = falloc((size_t)dout.rows * Cin, false);
      k_upsample2<<<nblk((size_t)dout.rows * Cin), 256, 0, st>>>(x, din.d_start, xu, Cin, dout.rows, dout.rmap);
      if (ldx != Cin) throw std::runtime_error("upsample expects dense x");
      sc = xu;
      ldsc = Cin;
    }
    if (Cin != Cout) {
      float* scp = falloc((size_t)dout.rows * Cout, false);
      gemm(sc, ldsc, w(n + ".sc.w"), Cin, Cout, scp, Cout, dout.rows);
      sc = scp;
      ldsc = Cout;
    }
    conv_ep(t3, Cout, n + ".c2", Cout, 1, y, dout, w(n + ".c2.b"), sc, ldsc, 0.70710677f);
    arena_top = mark;
  }

  // generator AdaINResBlock1 applied to x (C channels) on domain d; result in y (may not alias x)
  void adainres1(const std::string& n, const float* x, int C, const Dom& d, float* y, const float* gb[2], const int ldgb[2]) {
    static const int dils[3] = {1, 3, 5};
    size_t mark = arena_top;
    float* t1 = falloc((size_t)d.rows * C, false);
    float* t2 = falloc((size_t)d.rows * C);
    float* cur = y;
    HC(hipMemcpyAsync(cur, x, (size_t)d.rows * C * sizeof(float), hipMemcpyDeviceToDevice, st));
    for (int j = 0; j < 3; ++j) {
      std::string p = n + "." + std::to_string(j);
      adain_act(cur, C, t1, C, C, d, p + ".n1", gb, ldgb, ACT_SNAKE, 0.f, w(p + ".a1"));
      conv_ep(t1, C, p + ".c1", C, dils[j], t2, d, w(p + ".c1.b"), nullptr, 0, 1.f);
      adain_act(t2, C, t1, C, C, d, p + ".n2", gb, ldgb, ACT_SNAKE, 0.f, w(p + ".a2"));
      conv_ep(t1, C, p + ".c2", C, 1, t2, d, w(p + ".c2.b"), cur, C, 1.f);  // x = xt + x
      std::swap(cur, t2);
    }
    if (cur != y) HC(hipMemcpyAsync(y, cur, (size_t)d.rows * C * sizeof(float), hipMemcpyDeviceToDevice, st));
    arena_top = mark;
  }

  // LSTM recurrence: 1 = core vck persistent LSTM (default: W_hh in registers across 32 co-resident blocks, one flag
  // exchange per step), 0 = k_lstm
  // (KK_LSTM=k_lstm: one block per segment and direction, W_hh^T streamed from L2 every step). Both batch-invariant.
  // vck: batch-1 predictor 15.8 -> 3.0 ms, F0/N 9.7 -> 3.6 ms; c1 p50 111 -> 92 ms (dev host).
  int lstm_mode = 1;
  // PL-BERT row layout: dense (no gap rows); the bytes are identical to the gapped layout. With the 64x64 k_gemm tile,
  // dense is never slower (dev, BERT ms at batch 1/4/8/16: dense 7.4/17.1/31.3/47.1 vs gapped 12.2/25.5/31.6/56.2 without
  // the mid tile). KK_BERT_GAP=<n> forces a layout for A/B runs (-1 = automatic = dense).
  int bert_gap = -1;
  std::map<std::string, float*> VL;  // vck-packed W_hh [2][1024][256] per LSTM
  void lstm(const std::string& n, const float* x, int ldx, int In, const Dom& d, float* out, int ldo) {
    size_t mark = arena_top;
    float* G = falloc((size_t)d.rows * 2048, false);
    gemm(x, ldx, w(n + ".wih"), In, 2048, G, 2048, d.rows);
    if (lstm_mode == 1) {
      int Tmax = 0;
      for (int L : d.len) Tmax = std::max(Tmax, L);
      // vck picks its block shape (units per block) from the rows in each group of 16: <= 4 rows -> 8, else 16, and
      // the per-row reduction tree follows it. Pad with zero-length rows so every group has >= 5 rows: a request then
      // always takes the 16-unit path (batch-invariant), without touching vck's process-global setting that other
      // plugins (mithi) rely on.
      int Bp = d.n;
      if (Bp % 16 != 0 && Bp % 16 < 5) Bp += 5 - Bp % 16;
      std::vector<int> lens(d.len);
      lens.resize(Bp, 0);
      int* d_lens = upload(lens);
      float* gin = falloc((size_t)Bp * Tmax * 2048, true);  // padded rows stay zero
      k_lstm_gather_launch(G, w(n + ".b"), d, Tmax, gin);
      float* vout = falloc((size_t)Bp * 512 * Tmax, false);
      void* ws = alloc(vck_lstm_workspace_bytes(Bp, 256, 2), false);
      const int rc = vck_lstm_persistent(gin, VL.at(n), d_lens, Bp, Tmax, 256, 2, vout, ws, st);
      if (rc != 0) throw std::runtime_error("vck_lstm_persistent " + n + " rc " + std::to_string(rc));
      kc::k_lstm_scatter<<<dim3(cdiv(Tmax, 32), 16, d.n), dim3(32, 8), 0, st>>>(vout, d.d_start, d.d_len, Tmax, out, ldo);
    } else {
      k_lstm<<<dim3(d.n, 2), 256, 0, st>>>(G, w(n + ".b"), w(n + ".whhT_f"), w(n + ".whhT_b"), d.d_start, d.d_len, out, ldo, 0);
    }
    arena_top = mark;
  }
  void k_lstm_gather_launch(const float* G, const float* bias, const Dom& d, int Tmax, float* gin) {
    kc::k_lstm_gather<<<dim3(Tmax, d.n), 256, 0, st>>>(G, bias, d.d_start, d.d_len, Tmax, gin);
  }

  // ---------------- channel-major generator on vck  ----------------
  static int cdiv(long long a, long long b) { return (int)((a + b - 1) / b); }
  // y[Cout][lout] = conv(x[Cin][lin]) (+ bias) (+ res, read with y's strides); K taps, dilation dil, padding pad.
  // transposed: ConvTranspose1d with stride `dil`. y_cs: channel stride of y/res (0 = lout).
  void vconv(const std::string& name, const float* x, int Cin, int lin, float* y, int Cout, int lout, int K, int dil,
             int pad, int transposed, const float* bias, const float* res, long long y_cs = 0) {
    vck_conv1d_args a{};
    a.x = x; a.x_bstride = (long long)Cin * lin;
    a.y = y; a.y_bstride = (long long)Cout * (y_cs ? y_cs : lout);
    a.wp = VP.at(name); a.bias = bias; a.res = res; a.res_bstride = a.y_bstride; a.out_scale = 1.f;
    a.B = 1; a.cin = Cin; a.cout = Cout; a.lin = lin; a.lout = lout; a.K = K; a.dil = dil; a.pad = pad;
    a.transposed = transposed; a.pre = VCK_PRE_NONE;
    a.y_cstride = y_cs; a.y_tstride = y_cs ? 1 : 0;
    int rc = vck_conv1d(&a, st);
    if (rc != 0) throw std::runtime_error("vck_conv1d " + name + " rc " + std::to_string(rc));
  }
  void adain_cm(const float* x, float* y, int C, int T, const std::string& name, const float* const gbi[2], const float* alpha) {
    auto& a = ada.at(name);
    if (a.C != C) throw std::runtime_error("adain C " + name);
    const size_t mark = arena_top;
    auto* part = (kokoro::Welford*)alloc((size_t)C * kokoro::adain_nchunks(T) * sizeof(kokoro::Welford), false);
    HC(kokoro::adain_act(x, y, part, nullptr, a.inw, a.inb, gbi[a.side] + a.off, alpha, kokoro::ACT_SNAKE, 0.f, 1e-5,
                         1, C, T, st));
    arena_top = mark;
  }
  // generator AdaINResBlock1 (3 x [AdaIN+Snake, conv(K, d), AdaIN+Snake, conv(K, 1), + x]) on one request; out != x.
  void adainres1_cm(const std::string& n, const float* x, int C, int T, float* out, const float* const gbi[2]) {
    static const int dils[3] = {1, 3, 5};
    size_t mark = arena_top;
    const int K = (int)shape(n + ".0.c1.w")[0];
    float* t1 = falloc((size_t)C * T, false);
    float* t2 = falloc((size_t)C * T, false);
    float* t3 = falloc((size_t)C * T, false);
    // buffer schedule: it0 x -> t3, it1 t3 -> t2, it2 t2 -> out (no copies, no aliasing between conv x/y/res)
    const float* cur = x;
    float* nxt[3] = {t3, t2, out};
    float* c1o[3] = {t2, t2, t3};
    for (int j = 0; j < 3; ++j) {
      std::string p = n + "." + std::to_string(j);
      adain_cm(cur, t1, C, T, p + ".n1", gbi, w(p + ".a1"));
      vconv(p + ".c1.w", t1, C, T, c1o[j], C, T, K, dils[j], dils[j] * (K - 1) / 2, 0, w(p + ".c1.b"), nullptr);
      adain_cm(c1o[j], t1, C, T, p + ".n2", gbi, w(p + ".a2"));
      vconv(p + ".c2.w", t1, C, T, nxt[j], C, T, K, 1, (K - 1) / 2, 0, w(p + ".c2.b"), cur);
      cur = nxt[j];
      checkpoint();
    }
    arena_top = mark;
  }
  // One request's generator: xg rows [row0, row0 + 2F) of the packed decoder output (ld 512), its harmonic source
  // har[0 .. 600F), style rows gbi; writes 600F samples to wav. Its scratch sits above the stage data in the arena and
  // is released on return, also when the request is cancelled.
  void gen_cm(const float* xg, int row0, int F, const float* har, const float* const gbi[2], float* wav) {
    struct Rewind {
      Engine* e;
      size_t top;
      ~Rewind() { e->arena_top = top; }
    } rewind{this, arena_top};
    gen_cm_body(xg, row0, F, har, gbi, wav);
  }
  void gen_cm_body(const float* xg, int row0, int F, const float* har, const float* const gbi[2], float* wav) {
    const int L2 = 2 * F, T1 = 20 * F, T2 = 120 * F + 1, S = 600 * F;
    size_t mark = arena_top;
    // Live across both stages: h22 (STFT of the source, read by noise_convs[1]) and xs (stage-1 output). Everything
    // else of stage 1 is released before stage 2 (arena peak ~0.55 MB per frame instead of ~0.7).
    float* h22 = falloc((size_t)22 * T2, false);
    kc::k_stft_cm<<<cdiv(T2, 128), 128, 0, st>>>(har, S, T2, h22);
    float* xs = falloc((size_t)256 * T1, false);
    const size_t mark1 = arena_top;
    float* x0 = falloc((size_t)512 * L2, false);
    kc::k_tm2cm_leaky<<<dim3(cdiv(L2, 32), 16), dim3(32, 8), 0, st>>>(xg, 512, row0, 512, L2, 0.1f, x0);
    // noise_convs[0]: Conv1d(22 -> 256, k12, s6, p3) = im2col + SGEMM: xs0[256][T1] = W[256][264] @ col[264][T1]
    float* col = falloc((size_t)264 * T1, false);
    kc::k_im2col_nc0_cm<<<kc::nblk((size_t)264 * T1), 256, 0, st>>>(h22, T2, col, T1);
    float* xs0 = falloc((size_t)256 * T1, false);
    {
      const float one = 1.f, zero = 0.f;
      BC(cublasSgemm(blas, CUBLAS_OP_N, CUBLAS_OP_N, T1, 256, 264, &one, col, T1, w("gen.nc0.w"), 264, &zero, xs0, T1));
    }
    kc::k_bias_cm<<<kc::nblk((size_t)256 * T1), 256, 0, st>>>(xs0, w("gen.nc0.b"), 256, T1);
    float* xsrc1 = falloc((size_t)256 * T1, false);
    adainres1_cm("gen.nres0", xs0, 256, T1, xsrc1, gbi);
    // x = ups[0](leaky(x, 0.1)) + x_source   (ConvT 512 -> 256, k20, s10, p5; bias + residual in the vck epilogue)
    float* x1 = falloc((size_t)256 * T1, false);
    vconv("gen.ups0.w", x0, 512, L2, x1, 256, T1, 20, 10, 5, 1, w("gen.ups0.b"), xsrc1);
    float* rbo = falloc((size_t)256 * T1, false);
    for (int j = 0; j < 3; ++j) {
      adainres1_cm("gen.rb" + std::to_string(j), x1, 256, T1, j == 0 ? xs : rbo, gbi);
      if (j) kc::k_axpy_cm<<<kc::nblk((size_t)256 * T1), 256, 0, st>>>(xs, rbo, (size_t)256 * T1, 1);
    }
    kc::k_div_leaky<<<kc::nblk((size_t)256 * T1), 256, 0, st>>>(xs, (size_t)256 * T1, 3.f, 0.1f);
    arena_top = mark1;  // stage-1 temporaries are dead (stream order keeps reuse safe)
    // stage 2 (128 ch, 120F + 1 frames)
    float* xs1 = falloc((size_t)128 * T2, false);
    vconv("gen.nc1.w", h22, 22, T2, xs1, 128, T2, 1, 1, 0, 0, w("gen.nc1.b"), nullptr);
    float* xsrc2 = falloc((size_t)128 * T2, false);
    adainres1_cm("gen.nres1", xs1, 128, T2, xsrc2, gbi);
    // x = reflection_pad(ups[1](x)) + x_source: ConvT (256 -> 128, k12, s6, p3, 120F frames) written at frame offset 1
    // with x_source[1:] fused as the residual; frame 0 (= ConvT frame 1 + bias + x_source[0]) by k_reflect_frame0.
    float* x2 = falloc((size_t)128 * T2, false);
    vconv("gen.ups1.w", xs, 256, T1, x2 + 1, 128, T2 - 1, 12, 6, 3, 1, w("gen.ups1.b"), xsrc2 + 1, T2);
    kc::k_reflect_frame0<<<1, 128, 0, st>>>(xs, 256, T1, w("gen.ups1.w"), w("gen.ups1.b"), 128, 12, 6, 3, xsrc2, T2, x2);
    // The queued upsampling and reflection kernels finish reading the source before the residual blocks run.
    float* xs2 = xs1;
    float* rbo2 = xsrc2;
    for (int j = 0; j < 3; ++j) {
      adainres1_cm("gen.rb" + std::to_string(3 + j), x2, 128, T2, j == 0 ? xs2 : rbo2, gbi);
      if (j) kc::k_axpy_cm<<<kc::nblk((size_t)128 * T2), 256, 0, st>>>(xs2, rbo2, (size_t)128 * T2, 1);
    }
    kc::k_div_leaky<<<kc::nblk((size_t)128 * T2), 256, 0, st>>>(xs2, (size_t)128 * T2, 3.f, 0.01f);
    float* post = falloc((size_t)22 * T2, false);
    vconv("gen.post.w", xs2, 128, T2, post, 22, T2, 7, 1, 3, 0, w("gen.post.b"), nullptr);
    float* spec = falloc((size_t)22 * T2, false);
    kc::k_spec_cm2tm<<<cdiv(T2, 128), 128, 0, st>>>(post, T2, spec);
    kc::k_istft1<<<cdiv(S, 256), 256, 0, st>>>(spec, T2, S, wav);
    arena_top = mark;
  }

  void load(const std::string& path, size_t arena_mb) {
    std::istringstream idx;
    std::vector<char> host;
    size_t sz = 0;
    if (path.size() > 5 && path.compare(path.size() - 5, 5, ".gguf") == 0) {
      // GGUF pack: the export_weights.py tensors derived from the publisher tensors (models/kokoro/gguf_pack.cc)
      std::string err, text;
      auto g = mm_kokoro::Gguf::open(path, &err);
      if (!g) throw std::runtime_error(err);
      sz = mm_kokoro::gpu_export(*g, &text, {});
      host.assign(sz, 0);
      text.clear();
      mm_kokoro::gpu_export(*g, &text, [&](size_t off, const float* d, size_t n) { memcpy(host.data() + off, d, n * 4); });
      idx.str(text);
    } else {
      std::ifstream fidx(path + ".idx");
      if (!fidx) throw std::runtime_error("cannot open " + path + ".idx");
      std::ifstream bin(path + ".bin", std::ios::binary | std::ios::ate);
      if (!bin) throw std::runtime_error("cannot open " + path + ".bin");
      sz = (size_t)bin.tellg();
      bin.seekg(0);
      host.resize(sz);
      bin.read(host.data(), sz);
      std::stringstream ss;
      ss << fidx.rdbuf();
      idx.str(ss.str());
    }
    const char* gmenv = getenv("KK_GEMM");
    if (gmenv) gemm_mode = std::string(gmenv) == "blas" ? 1 : 0;
    const char* cvenv = getenv("KK_CONV");
    const bool want_wt = !(cvenv && std::string(cvenv) != "v2");
    if (const char* gm = getenv("KC_GEN")) gen_mode = std::string(gm) == "tm" ? 0 : 1;
    if (const char* lm = getenv("KK_LSTM")) lstm_mode = std::string(lm) == "k_lstm" ? 0 : 1;
    if (const char* bg = getenv("KK_BERT_GAP")) bert_gap = atoi(bg);
    if (const char* gmid = getenv("KK_GEMM_MID")) gemm_mid = atoi(gmid);
    // A tensor goes to the card as exported only if the forward reads it that way. The others are read through a
    // rearranged copy made below (WTT, WT, VL, VP, fcw). The debug switches read exported layouts: with one set, all go.
    const bool debug = gemm_mode != 0 || !want_wt || gen_mode != 1 || lstm_mode != 1;
    auto has = [](const std::string& n, const char* part) { return n.find(part) != std::string::npos; };
    auto exported = [&](const std::string& n, size_t nd) {
      return debug || nd < 2 || has(n, "emb") || has(n, ".pool.") || n == "gen.nc0.w" /* cuBLAS */ ||
             n == "gen.ups1.w" /* k_reflect_frame0 */;
    };
    std::map<std::string, const float*> H;  // every tensor in host memory
    std::vector<std::pair<std::string, size_t>> at;
    std::vector<char> up;
    std::string line;
    while (std::getline(idx, line)) {
      if (line.empty()) continue;
      std::istringstream ss(line);
      std::string name;
      int nd;
      ss >> name >> nd;
      std::vector<int64_t> dims(nd);
      for (auto& v : dims) ss >> v;
      size_t off;
      ss >> off;
      H[name] = (const float*)(host.data() + off);
      W[name] = {dims, nullptr};
      if (!exported(name, dims.size())) continue;
      size_t bytes = 4;
      for (auto v : dims) bytes *= (size_t)v;
      at.push_back({name, up.size()});
      up.insert(up.end(), host.data() + off, host.data() + off + bytes);
      up.resize((up.size() + 255) & ~size_t(255));
    }
    HC(hipMalloc(&wdev, up.size()));
    HC(hipMemcpy(wdev, up.data(), up.size(), hipMemcpyHostToDevice));
    for (auto& a : at) W[a.first].second = (float*)(wdev + a.second);
    // AdaIN registry: every "<p>.fc.w" with "<p>.inw" (AdaIN1d), and predictor AdaLayerNorm "pred.te.alnI.fc"
    std::vector<std::pair<std::string, int>> layers[2];
    for (auto& kv : W) {
      const std::string& k = kv.first;
      if (k.size() < 5 || k.compare(k.size() - 5, 5, ".fc.w") != 0) continue;
      std::string p = k.substr(0, k.size() - 5);
      int side = (p.rfind("pred.", 0) == 0) ? 1 : 0;
      int twoC = (int)kv.second.first[0];
      layers[side].push_back({p, twoC});
    }
    for (int s = 0; s < 2; ++s) {
      int tot = 0;
      for (auto& l : layers[s]) tot += l.second;
      std::vector<float> hw((size_t)tot * 128), hb(tot);
      int off = 0;
      for (auto& l : layers[s]) {
        const float* srcw = H.at(l.first + ".fc.w");
        const float* srcb = H.at(l.first + ".fc.b");
        memcpy(&hw[(size_t)off * 128], srcw, (size_t)l.second * 128 * 4);
        memcpy(&hb[off], srcb, (size_t)l.second * 4);
        AdaIN a{s, l.second / 2, off, nullptr, nullptr};
        if (W.count(l.first + ".inw")) { a.inw = W[l.first + ".inw"].second; a.inb = W[l.first + ".inb"].second; }
        ada[l.first] = a;
        off += l.second;
      }
      HC(hipMalloc(&fcw[s], hw.size() * 4));
      HC(hipMalloc(&fcb[s], hb.size() * 4));
      HC(hipMemcpy(fcw[s], hw.data(), hw.size() * 4, hipMemcpyHostToDevice));
      HC(hipMemcpy(fcb[s], hb.data(), hb.size() * 4, hipMemcpyHostToDevice));
      fcn[s] = tot;
    }
    // Linear weights (N x K) -> (K x N) copies for k_gemm. k_gemm only looks the given pointer up, so where the exported
    // layout stayed in host memory, w() gives the copy itself.
    auto add_t = [&](const float* hostw, float*& devw, int N, int K) {
      std::vector<float> t((size_t)K * N);
      for (int n_ = 0; n_ < N; ++n_)
        for (int k = 0; k < K; ++k) t[(size_t)k * N + n_] = hostw[(size_t)n_ * K + k];
      float* dptr;
      HC(hipMalloc(&dptr, t.size() * 4));
      HC(hipMemcpy(dptr, t.data(), t.size() * 4, hipMemcpyHostToDevice));
      if (!devw) devw = dptr;
      WTT[devw] = dptr;
    };
    for (auto& kv : W) {
      const std::string& k = kv.first;
      auto& dims = kv.second.first;
      if (dims.size() != 2) continue;
      // the other 2-D tensors are embeddings, pools, AdaIN fc (in fcw), LSTM W_hh (in VL) and generator packs
      if (!debug && (has(k, "emb") || has(k, ".pool.") || has(k, ".fc.w") || has(k, ".whhT_") || k.rfind("gen.", 0) == 0))
        continue;
      add_t(H.at(k), kv.second.second, (int)dims[0], (int)dims[1]);
    }
    for (int s = 0; s < 2; ++s) {
      std::vector<float> hw((size_t)fcn[s] * 128);
      HC(hipMemcpy(hw.data(), fcw[s], hw.size() * 4, hipMemcpyDeviceToHost));
      add_t(hw.data(), fcw[s], fcn[s], 128);
    }
    // conv taps (K, Cout, Cin) -> (K, Cin, Cout) copies for k_conv_v2 (the default time-major conv: fixed order)
    if (lstm_mode == 1) {
      for (auto& kv : W) {
        const std::string& k = kv.first;
        const size_t pos = k.rfind(".whhT_f");
        if (pos == std::string::npos || pos + 7 != k.size()) continue;
        const std::string base = k.substr(0, pos);
        std::vector<float> pk(vck_lstm_packed_floats(256, 2));
        for (int dir = 0; dir < 2; ++dir) {
          const float* t = H.at(base + (dir ? ".whhT_b" : ".whhT_f"));
          for (int g = 0; g < 1024; ++g)
            for (int kk = 0; kk < 256; ++kk) pk[((size_t)dir * 1024 + g) * 256 + kk] = t[(size_t)kk * 1024 + g];
        }
        float* dptr;
        HC(hipMalloc(&dptr, pk.size() * 4));
        HC(hipMemcpy(dptr, pk.data(), pk.size() * 4, hipMemcpyHostToDevice));
        VL[base] = dptr;
      }
    }
    for (auto& kv : W) {
      auto& dims = kv.second.first;
      if (dims.size() != 3 || !want_wt) continue;
      if (gen_mode == 1 && kv.first.rfind("gen.", 0) == 0) continue;  // the channel-major generator uses vck packs
      int K = (int)dims[0], Co = (int)dims[1], Ci = (int)dims[2];
      const float* src = H.at(kv.first);
      std::vector<float> t((size_t)K * Ci * Co);
      for (int k = 0; k < K; ++k)
        for (int co = 0; co < Co; ++co)
          for (int ci = 0; ci < Ci; ++ci) t[((size_t)k * Ci + ci) * Co + co] = src[((size_t)k * Co + co) * Ci + ci];
      float* dptr;
      HC(hipMalloc(&dptr, t.size() * 4));
      HC(hipMemcpy(dptr, t.data(), t.size() * 4, hipMemcpyHostToDevice));
      WT[kv.first] = dptr;
    }
    // Generator weights packed for the core vck conv family (PyTorch layouts rebuilt from the export layouts).
    auto hostp = [&](const std::string& k) { return H.at(k); };
    auto put_dev = [&](const std::string& k, const std::vector<float>& v) {
      float* d;
      HC(hipMalloc(&d, v.size() * 4));
      HC(hipMemcpy(d, v.data(), v.size() * 4, hipMemcpyHostToDevice));
      VP[k] = d;
    };
    for (auto& kv : W) {
      const std::string& k = kv.first;
      auto& dims = kv.second.first;
      if (k.rfind("gen.", 0) != 0) continue;
      if (dims.size() == 3) {  // conv taps (K, Cout, Cin) -> PyTorch (Cout, Cin, K) -> vck pack
        int K = (int)dims[0], Co = (int)dims[1], Ci = (int)dims[2];
        const float* src = hostp(k);
        std::vector<float> pt((size_t)Co * Ci * K), pk(vck_conv1d_packed_floats(Ci, Co, K));
        for (int kk = 0; kk < K; ++kk)
          for (int co = 0; co < Co; ++co)
            for (int ci = 0; ci < Ci; ++ci) pt[((size_t)co * Ci + ci) * K + kk] = src[((size_t)kk * Co + co) * Ci + ci];
        vck_conv1d_pack(pt.data(), Ci, Co, K, pk.data());
        put_dev(k, pk);
      } else if (k == "gen.ups0.w" || k == "gen.ups1.w") {  // GEMM layout (K*Cout, Cin) -> PyTorch (Cin, Cout, K)
        int K = k == "gen.ups0.w" ? 20 : 12, S = k == "gen.ups0.w" ? 10 : 6;
        int Ci = (int)dims[1], Co = (int)dims[0] / K;
        const float* src = hostp(k);
        std::vector<float> pt((size_t)Ci * Co * K), pk(vck_convt1d_packed_floats(Ci, Co, K, S));
        for (int kk = 0; kk < K; ++kk)
          for (int co = 0; co < Co; ++co)
            for (int ci = 0; ci < Ci; ++ci) pt[((size_t)ci * Co + co) * K + kk] = src[((size_t)kk * Co + co) * Ci + ci];
        vck_convt1d_pack(pt.data(), Ci, Co, K, S, pk.data());
        put_dev(k, pk);
      } else if (k == "gen.nc1.w") {  // (128, 22) = Conv1d K=1
        int Co = (int)dims[0], Ci = (int)dims[1];
        std::vector<float> pk(vck_conv1d_packed_floats(Ci, Co, 1));
        vck_conv1d_pack(hostp(k), Ci, Co, 1, pk.data());
        put_dev(k, pk);
      }
    }
    // STFT tables (double precision, cast once)
    float c[11][20], s_[11][20], hw20[20];
    // exact twiddles: reduce k*n mod 20 so sin/cos are exactly 0 / +-1 at multiples of a quarter turn (as an FFT would be)
    for (int k = 0; k < 11; ++k)
      for (int n = 0; n < 20; ++n) {
        int q = (k * n) % 20;
        double a = 2.0 * 3.14159265358979323846 * q / 20.0;
        double cv = std::cos(a), sv = std::sin(a);
        if (q % 5 == 0) { cv = (q == 0) ? 1 : (q == 10 ? -1 : 0); sv = (q == 5) ? 1 : (q == 15 ? -1 : 0); }
        c[k][n] = (float)cv;
        s_[k][n] = (float)sv;
      }
    for (int n = 0; n < 20; ++n) hw20[n] = (float)(0.5 - 0.5 * std::cos(2.0 * 3.14159265358979323846 * n / 20.0));
    HC(hipMemcpyToSymbol(HIP_SYMBOL(kk_cos20), c, sizeof(c)));
    HC(hipMemcpyToSymbol(HIP_SYMBOL(kk_sin20), s_, sizeof(s_)));
    HC(hipMemcpyToSymbol(HIP_SYMBOL(kk_hann20), hw20, sizeof(hw20)));
    init_context(arena_mb);
  }

  // Per-context state (stream, cuBLAS handle, activation arena, pinned staging, events). A clone shares every weight
  // with its base engine (read-only after load) and owns only this, so two engine threads overlap on the GPU (stage A
  // of one batch runs beside the generator of the other) without a second weight copy.
  bool owner = true;
  void init_context(size_t arena_mb) {
    HC(hipHostMalloc(&stage, stage_size));
    add_block(arena_mb << 20);
    HC(cudaStreamCreateWithFlags(&st, cudaStreamNonBlocking));
    BC(kk_blas_create(&blas, st));
    HC(hipEventCreate(&ev0));
    HC(hipEventCreate(&ev1));
    HC(cudaEventCreateWithFlags(&pev[0], cudaEventDisableTiming));
    HC(cudaEventCreateWithFlags(&pev[1], cudaEventDisableTiming));
    const char* e = getenv("KK_PROFILE");
    prof = e ? atoi(e) : 0;
    const char* dd = getenv("KK_DUMP");
    if (dd) dumpdir = dd;
    const char* cv = getenv("KK_CONV");
    if (cv) conv_mode = std::string(cv) == "tile" ? 1 : (std::string(cv) == "v2" ? 2 : 0);
    const char* mb = getenv("KK_MICROBATCH");
    if (mb) microbatch = std::max(1, atoi(mb));
  }

  struct Req { int ntok; const int* tok; const float* ref; float speed; unsigned long long seed; };
  // Per-call hooks (kk_synth2): skip(user, i) != 0 drops request i before its generator runs (cancellation: no GPU
  // work is spent on it after that point); ready(user, i, audio, n, frames) hands request i's audio over as soon as
  // its own generator has finished (early per-request release; audio is valid only during the call).
  kk_skip_fn skip_fn = nullptr;
  kk_ready_fn ready_fn = nullptr;
  void* hook_user = nullptr;
  float* hostbuf = nullptr;  // pinned D2H buffer for ready_fn
  size_t hostbuf_n = 0;
  // Cancellation inside one request's generator: checkpoint() after every AdaIN-conv pair (27 per request) polls
  // skip_fn and keeps the CPU at most one pair ahead of the GPU (two events), so after a cancel the GPU runs at most
  // about two pairs (~1/14 of the request) of work that nobody will read.
  struct Cancelled {};
  int cur_req = -1;
  cudaEvent_t pev[2] = {nullptr, nullptr};
  int pev_i = 0;
  bool pev_live = false;
  void checkpoint() {
    if (!skip_fn) return;
    HC(cudaEventRecord(pev[pev_i], st));
    if (pev_live) HC(cudaEventSynchronize(pev[pev_i ^ 1]));
    pev_live = true;
    pev_i ^= 1;
    if (skip_fn(hook_user, cur_req)) throw Cancelled{};
  }

  // Returns per request audio (host vectors). forced_dur (optional): per request token durations.
  void synth(const std::vector<Req>& R, const float* ext_noise, const int* forced_dur, std::vector<std::vector<float>>& audio,
             std::vector<int>& frames) {
    times.clear();
    arena_top = 0;
    HC(hipStreamSynchronize(st));
    stage_top = 0;
    tic();
    int n = (int)R.size();
    std::vector<int> tl(n);
    for (int i = 0; i < n; ++i) tl[i] = R[i].ntok;
    Dom dt = make_dom(tl);
    // PL-BERT runs on DENSE rows (no zero gaps: it has no convolution), then its output is scattered into the gapped
    // layout the convolution stages need. Each output row depends only on its own row and segment, so the bytes are
    // the same as on gapped rows; at batch 1 the GEMMs see 50 rows instead of ~114.
    Dom dd = make_dom(tl, bert_gap >= 0 ? bert_gap : 0);
    std::vector<int> tokd(std::max(dd.rows, 1), 0);
    for (int i = 0; i < n; ++i) memcpy(&tokd[dd.start[i]], R[i].tok, sizeof(int) * R[i].ntok);
    int* d_tok = upload(tokd);
    std::vector<int> g2d(dt.rows, -1);  // gapped row -> dense row (-1 for gap rows)
    for (int i = 0; i < n; ++i)
      for (int t = 0; t < R[i].ntok; ++t) g2d[dt.start[i] + t] = dd.start[i] + t;
    int* d_g2d = upload(g2d);
    std::vector<int> tok(dt.rows, 0);
    for (int i = 0; i < n; ++i) memcpy(&tok[dt.start[i]], R[i].tok, sizeof(int) * R[i].ntok);
    int* d_tokg = upload(tok);
    std::vector<float> sd(n * 128), sp(n * 128), spd(n);
    for (int i = 0; i < n; ++i) {
      memcpy(&sd[i * 128], R[i].ref, 128 * 4);
      memcpy(&sp[i * 128], R[i].ref + 128, 128 * 4);
      spd[i] = R[i].speed;
    }
    float* d_sd = upload(sd);
    float* d_sp = upload(sp);
    float* d_spd = upload(spd);
    // AdaIN gamma/beta for every layer, per request: gb[side] (n x fcn[side])
    const float* gb[2];
    int ldgb[2] = {fcn[0], fcn[1]};
    {
      std::vector<int2> allv(std::max(n, 1), make_int2(0, 0));
      int2* av = upload(allv);
      for (int s = 0; s < 2; ++s) {
        float* g = falloc((size_t)n * fcn[s], false);
        gemm(s == 0 ? d_sd : d_sp, 128, fcw[s], 128, fcn[s], g, fcn[s], n);
        k_bias_act<<<nblk((size_t)n * fcn[s]), 256, 0, st>>>(g, fcn[s], fcn[s], n, fcb[s], ACT_NONE, 0.f, av);
        gb[s] = g;
      }
    }
    toc("style_fc");
    // ---- PL-BERT (dense rows) ----
    const int TR = dt.rows;
    float* x640d = nullptr;
    {
    const int TR = dd.rows;
    const Dom& dt = dd;
    float* e128 = falloc((size_t)TR * 128, false);
    k_bert_embed<<<TR, 128, 0, st>>>(d_tok, dt.rmap, w("bert.wemb"), w("bert.pemb"), w("bert.temb"), w("bert.eln.g"), w("bert.eln.b"), e128);
    float* hb = falloc((size_t)TR * 768, false);
    gemm(e128, 128, w("bert.map.w"), 128, 768, hb, 768, TR);
    k_bias_act<<<nblk((size_t)TR * 768), 256, 0, st>>>(hb, 768, 768, TR, w("bert.map.b"), ACT_NONE, 0.f, dt.rmap);
    float* qkv = falloc((size_t)TR * 2304, false);
    float* ctx = falloc((size_t)TR * 768);
    float* ao = falloc((size_t)TR * 768, false);
    float* ff = falloc((size_t)TR * 2048, false);
    float* fo = falloc((size_t)TR * 768, false);
    int maxT = 0;
    for (int L : tl) maxT = std::max(maxT, L);
    for (int layer = 0; layer < 12; ++layer) {
      gemm(hb, 768, w("bert.qkv.w"), 768, 2304, qkv, 2304, TR);
      k_attention<<<dim3(n, 12, (maxT + 63) / 64), 64, 0, st>>>(qkv, w("bert.qkv.b"), dt.d_start, dt.d_len, ctx);
      gemm(ctx, 768, w("bert.o.w"), 768, 768, ao, 768, TR);
      k_layernorm<<<TR, 256, 0, st>>>(ao, 768, w("bert.o.b"), hb, 768, w("bert.aln.g"), w("bert.aln.b"), 1e-12f, ACT_NONE, 0.f, ao, 768, 768, dt.rmap);
      gemm(ao, 768, w("bert.ffn.w"), 768, 2048, ff, 2048, TR);
      k_bias_act<<<nblk((size_t)TR * 2048), 256, 0, st>>>(ff, 2048, 2048, TR, w("bert.ffn.b"), ACT_GELU_NEW, 0.f, dt.rmap);
      gemm(ff, 2048, w("bert.ffo.w"), 2048, 768, fo, 768, TR);
      k_layernorm<<<TR, 256, 0, st>>>(fo, 768, w("bert.ffo.b"), ao, 768, w("bert.fln.g"), w("bert.fln.b"), 1e-12f, ACT_NONE, 0.f, hb, 768, 768, dt.rmap);
    }
    // bert_encoder -> d_en, concat predictor style -> x0 (T x 640), dense; then scattered to the gapped rows
    x640d = falloc((size_t)TR * 640, false);
    gemm(hb, 768, w("benc.w"), 768, 512, x640d, 640, TR);
    k_bias_style<<<TR, 256, 0, st>>>(x640d, w("benc.b"), d_sp, 128, dt.rmap);
    dumpd("bert", hb, 768, 768, dt);
    }
    float* x640 = falloc((size_t)TR * 640, false);
    k_gather_rows<<<nblk((size_t)TR * 640), 256, 0, st>>>(x640d, 640, d_g2d, x640, 640, 640, TR);
    dumpd("d_en", x640, 640, 640, dt);
    toc("bert");
    // ---- DurationEncoder: 3 x (biLSTM -> AdaLayerNorm + style) ----
    float* h512 = falloc((size_t)TR * 512);
    for (int i = 0; i < 3; ++i) {
      lstm("pred.te.lstm" + std::to_string(i), x640, 640, 640, dt, h512, 512);
      auto& a = ada.at("pred.te.aln" + std::to_string(i));
      k_adaln_cat<<<TR, 256, 0, st>>>(h512, 512, gb[1], ldgb[1], a.off, d_sp, 128, x640, dt.rmap);
    }
    // predictor.lstm -> duration_proj -> durations
    lstm("pred.lstm", x640, 640, 640, dt, h512, 512);
    float* proj = falloc((size_t)TR * 50, false);
    gemm(h512, 512, w("pred.dur.w"), 512, 50, proj, 50, TR);
    int* d_dur = (int*)alloc((size_t)TR * sizeof(int), false);
    k_duration<<<(TR + 255) / 256, 256, 0, st>>>(proj, w("pred.dur.b"), d_spd, d_dur, dt.rmap, TR);
    // text encoder (token level)
    float* te = falloc((size_t)TR * 512, false);
    {
      size_t mark = arena_top;
      float* a = falloc((size_t)TR * 512, false);
      float* b = falloc((size_t)TR * 512);
      k_embed<<<nblk((size_t)TR * 512), 256, 0, st>>>(d_tokg, w("te.emb"), 512, a, dt.rmap, TR);
      for (int i = 0; i < 3; ++i) {
        std::string p = "te.cnn" + std::to_string(i);
        if (conv_mode == 0) conv(a, 512, 512, p, 512, 1, b, 512, dt);
        else conv_ep(a, 512, p, 512, 1, b, dt, nullptr, nullptr, 0, 1.f);
        k_layernorm<<<TR, 256, 0, st>>>(b, 512, w(p + ".b"), nullptr, 0, w(p + ".ln.g"), w(p + ".ln.b"), 1e-5f, ACT_LEAKY, 0.2f, a, 512, 512, dt.rmap);
      }
      lstm("te.lstm", a, 512, 512, dt, te, 512);
      arena_top = mark;
    }
    dumpd("pred_d", x640, 640, 640, dt);
    dumpd("t_en", te, 512, 512, dt);
    std::vector<int> dur(TR);
    HC(hipMemcpyAsync(dur.data(), d_dur, TR * sizeof(int), hipMemcpyDeviceToHost, st));
    HC(hipStreamSynchronize(st));
    toc("predictor_A");
    if (forced_dur) {
      int o = 0;
      for (int i = 0; i < n; ++i)
        for (int t = 0; t < R[i].ntok; ++t) dur[dt.start[i] + t] = forced_dur[o++];
    }
    std::vector<int> F(n, 0);
    for (int i = 0; i < n; ++i)
      for (int t = 0; t < R[i].ntok; ++t) F[i] += dur[dt.start[i] + t];
    frames = F;
    audio.assign(n, {});
    size_t markA = arena_top;
    long long noise_off = 0;
    // ---- stage B in micro-batches ----
    for (int b0 = 0; b0 < n; b0 += microbatch) {
      arena_top = markA;
      HC(hipStreamSynchronize(st));
      stage_top = 0;
      int m = std::min(microbatch, n - b0);
      std::vector<int> lF(m), l2F(m), lG1(m), lG2(m), lS(m);
      for (int i = 0; i < m; ++i) {
        int f = F[b0 + i];
        lF[i] = f; l2F[i] = 2 * f; lG1[i] = 20 * f; lG2[i] = 120 * f + 1; lS[i] = 600 * f;
      }
      Dom dF = make_dom(lF), d2F = make_dom(l2F), dG1 = make_dom(lG1), dG2 = make_dom(lG2);
      int stot = 0;
      for (int v : lS) stot += v;
      // The generator reads only xg, har and the style rows, and writes wav. They come first, so that everything above
      // `keep` can be released before it runs.
      float* xg = falloc((size_t)d2F.rows * 512, false);
      float* har = falloc((size_t)stot, false);
      float* wav = gen_mode == 1 ? falloc((size_t)stot, false) : nullptr;
      const size_t keep = arena_top;
      // frame -> token row map
      std::vector<int> f2t(dF.rows, -1);
      for (int i = 0; i < m; ++i) {
        int r = dF.start[i], ts = dt.start[b0 + i];
        for (int t = 0; t < R[b0 + i].ntok; ++t)
          for (int k = 0; k < dur[ts + t]; ++k) f2t[r++] = ts + t;
      }
      int* d_f2t = upload(f2t);
      // sub-batch style rows: gb rows offset by b0
      const float* gbm[2] = {gb[0] + (size_t)b0 * ldgb[0], gb[1] + (size_t)b0 * ldgb[1]};
      // ---- F0Ntrain ----
      float* en = falloc((size_t)dF.rows * 640, false);
      k_gather_rows<<<nblk((size_t)dF.rows * 640), 256, 0, st>>>(x640, 640, d_f2t, en, 640, 640, dF.rows);
      float* sh = falloc((size_t)dF.rows * 512);
      lstm("pred.shared", en, 640, 640, dF, sh, 512);
      float* f0n = falloc((size_t)d2F.rows * 2);  // col 0 = F0_pred, col 1 = N_pred
      for (int br = 0; br < 2; ++br) {
        std::string p = br == 0 ? "pred.F0." : "pred.N.";
        size_t mark = arena_top;
        float* a = falloc((size_t)dF.rows * 512, false);
        resblk1d(p + "0", sh, 512, 512, 512, false, dF, dF, a, gbm, ldgb);
        float* b2 = falloc((size_t)d2F.rows * 256, false);
        resblk1d(p + "1", a, 512, 512, 256, true, dF, d2F, b2, gbm, ldgb);
        float* c2 = falloc((size_t)d2F.rows * 256, false);
        resblk1d(p + "2", b2, 256, 256, 256, false, d2F, d2F, c2, gbm, ldgb);
        std::string pj = br == 0 ? "pred.F0proj" : "pred.Nproj";
        float* pr = falloc((size_t)d2F.rows, false);
        gemm(c2, 256, w(pj + ".w"), 256, 1, pr, 1, d2F.rows);
        k_epilogue<<<nblk(d2F.rows), 256, 0, st>>>(pr, 1, 1, d2F.rows, w(pj + ".b"), nullptr, 0, 1.f, d2F.rmap);
        k_copy_cols<<<nblk(d2F.rows), 256, 0, st>>>(f0n, 2, br, pr, 1, 0, 1, d2F.rows);
        arena_top = mark;
      }
      dumpd("shared", sh, 512, 512, dF);
      dumpd("f0n", f0n, 2, 2, d2F);
      toc("f0n");
      // ---- decoder ----
      float* asr = falloc((size_t)dF.rows * 512, false);
      k_gather_rows<<<nblk((size_t)dF.rows * 512), 256, 0, st>>>(te, 512, d_f2t, asr, 512, 512, dF.rows);
      float* cat = falloc((size_t)dF.rows * 1090, false);
      // cat layout for decode blocks: [x 1024 | asr_res 64 | F0 | N]; encode input: [asr 512 | F0 | N]
      float* enc_in = falloc((size_t)dF.rows * 514, false);
      k_copy_cols<<<nblk((size_t)dF.rows * 512), 256, 0, st>>>(enc_in, 514, 0, asr, 512, 0, 512, dF.rows);
      k_conv_s2<<<(dF.rows + 255) / 256, 256, 0, st>>>(f0n, 2, d2F.d_start, d2F.d_len, w("dec.F0conv.w"), w("dec.F0conv.b"), enc_in, 514, 512, dF.rows, dF.rmap);
      k_conv_s2<<<(dF.rows + 255) / 256, 256, 0, st>>>(f0n + 1, 2, d2F.d_start, d2F.d_len, w("dec.Nconv.w"), w("dec.Nconv.b"), enc_in, 514, 513, dF.rows, dF.rmap);
      float* x1024 = falloc((size_t)dF.rows * 1024, false);
      resblk1d("dec.enc", enc_in, 514, 514, 1024, false, dF, dF, x1024, gbm, ldgb);
      float* ares = falloc((size_t)dF.rows * 64, false);
      gemm(asr, 512, w("dec.asr.w"), 512, 64, ares, 64, dF.rows);
      epilogue(ares, 64, 64, dF, w("dec.asr.b"), nullptr, 0, 1.f);
      k_copy_cols<<<nblk((size_t)dF.rows * 64), 256, 0, st>>>(cat, 1090, 1024, ares, 64, 0, 64, dF.rows);
      k_copy_cols<<<nblk((size_t)dF.rows * 2), 256, 0, st>>>(cat, 1090, 1088, enc_in, 514, 512, 2, dF.rows);
      for (int i = 0; i < 3; ++i) {
        k_copy_cols<<<nblk((size_t)dF.rows * 1024), 256, 0, st>>>(cat, 1090, 0, x1024, 1024, 0, 1024, dF.rows);
        resblk1d("dec.dec" + std::to_string(i), cat, 1090, 1090, 1024, false, dF, dF, x1024, gbm, ldgb);
      }
      k_copy_cols<<<nblk((size_t)dF.rows * 1024), 256, 0, st>>>(cat, 1090, 0, x1024, 1024, 0, 1024, dF.rows);
      resblk1d("dec.dec3", cat, 1090, 1090, 512, true, dF, d2F, xg, gbm, ldgb);
      dumpd("dec_enc", x1024, 1024, 1024, dF);
      dumpd("dec_out", xg, 512, 512, d2F);
      toc("decoder");
      // ---- generator source ----
      std::vector<int> pst(m), sst(m);
      int ptot = 0;
      for (int i = 0, s = 0; i < m; ++i) { pst[i] = ptot; ptot += l2F[i]; sst[i] = s; s += lS[i]; }
      int* d_pst = upload(pst);
      int* d_sst = upload(sst);
      int* d_slen = upload(lS);
      float* P = falloc((size_t)ptot * 9, false);
      k_src_phase<<<m, 32, 0, st>>>(f0n, 2, d2F.d_start, d2F.d_len, P, d_pst);
      std::vector<unsigned long long> seeds(m);
      std::vector<long long> eoff(m);
      for (int i = 0; i < m; ++i) {
        seeds[i] = R[b0 + i].seed;
        eoff[i] = noise_off;
        noise_off += (long long)lS[i] * 9;
      }
      unsigned long long* d_seeds = upload(seeds);
      long long* d_eoff = upload(eoff);
      const float* d_ext = nullptr;
      if (ext_noise) {
        float* e = falloc((size_t)stot * 9, false);
        HC(hipMemcpyAsync(e, ext_noise + eoff[0], (size_t)stot * 9 * 4, hipMemcpyHostToDevice, st));
        d_ext = e;
        std::vector<long long> eo(m);
        for (int i = 0; i < m; ++i) eo[i] = eoff[i] - eoff[0];
        d_eoff = upload(eo);
      }
      int maxS = 0;
      for (int v : lS) maxS = std::max(maxS, v);
      k_source<<<dim3((maxS + 255) / 256, m), 256, 0, st>>>(f0n, 2, d2F.d_start, d2F.d_len, P, d_pst, d_sst, d_slen, m, d_seeds, d_ext,
                                                            d_eoff, w("gen.src.w"), w("gen.src.b"), har);
      if (gen_mode == 1) {
        toc("gen_source");
        arena_top = keep;  // the decoder's buffers are dead (stream order keeps reuse safe)
        if (ready_fn) {
          for (int i = 0; i < m; ++i) {
            if (skip_fn && skip_fn(hook_user, b0 + i)) continue;
            const float* gbi[2] = {gbm[0] + (size_t)i * ldgb[0], gbm[1] + (size_t)i * ldgb[1]};
            cur_req = b0 + i;
            pev_live = false;
            try {
              gen_cm(xg, d2F.start[i], lF[i], har + sst[i], gbi, wav + sst[i]);
            } catch (const Cancelled&) {
              continue;  // gen_cm's guard released its scratch; nothing of this request is read
            }
            if ((size_t)lS[i] > hostbuf_n) {
              if (hostbuf) HC(cudaFreeHost(hostbuf));
              hostbuf = nullptr;
              hostbuf_n = (size_t)lS[i] * 5 / 4;
              HC(hipHostMalloc(&hostbuf, hostbuf_n * 4));
            }
            HC(hipMemcpyAsync(hostbuf, wav + sst[i], (size_t)lS[i] * 4, hipMemcpyDeviceToHost, st));
            HC(hipStreamSynchronize(st));
            ready_fn(hook_user, b0 + i, hostbuf, lS[i], lF[i]);
          }
          toc("gen_cm");
          continue;
        }
        for (int i = 0; i < m; ++i) {
          if (skip_fn && skip_fn(hook_user, b0 + i)) continue;
          const float* gbi[2] = {gbm[0] + (size_t)i * ldgb[0], gbm[1] + (size_t)i * ldgb[1]};
          gen_cm(xg, d2F.start[i], lF[i], har + sst[i], gbi, wav + sst[i]);
        }
        std::vector<float> hostwav(stot);
        HC(hipMemcpyAsync(hostwav.data(), wav, (size_t)stot * 4, hipMemcpyDeviceToHost, st));
        HC(hipStreamSynchronize(st));
        toc("gen_cm");
        for (int i = 0; i < m; ++i) audio[b0 + i].assign(hostwav.begin() + sst[i], hostwav.begin() + sst[i] + lS[i]);
        continue;
      }
      float* har22 = falloc((size_t)dG2.rows * 22, false);
      k_stft<<<(dG2.rows + 255) / 256, 256, 0, st>>>(har, d_sst, d_slen, har22, dG2.rows, dG2.rmap);
      if (b0 == 0 && getenv("KK_HAR_INJECT")) {  // debug: replace segment 0's harmonic source with a reference file
        std::vector<float> hh(lS[0]);
        FILE* f = fopen(getenv("KK_HAR_INJECT"), "rb");
        if (!f || fread(hh.data(), 4, hh.size(), f) != hh.size()) throw std::runtime_error("KK_HAR_INJECT read");
        fclose(f);
        HC(hipMemcpy(har, hh.data(), hh.size() * 4, hipMemcpyHostToDevice));
        k_stft<<<(dG2.rows + 255) / 256, 256, 0, st>>>(har, d_sst, d_slen, har22, dG2.rows, dG2.rmap);
      }
      if (b0 == 0) dump("har_src", har, 1, 1, 0, lS[0]);
      dumpd("har22", har22, 22, 22, dG2);
      toc("gen_source");
      // ---- generator stage 1 (256 ch, 20F) ----
      k_scale_act<<<nblk((size_t)d2F.rows * 512), 256, 0, st>>>(xg, 512, d2F.rows, 1.f, ACT_LEAKY, 0.1f, d2F.rmap);
      float* col = falloc((size_t)dG1.rows * 264, false);
      k_im2col_nc0<<<nblk((size_t)dG1.rows * 264), 256, 0, st>>>(har22, dG2.d_start, dG2.d_len, col, dG1.rows, dG1.rmap);
      float* xs0 = falloc((size_t)dG1.rows * 256, false);
      gemm(col, 264, w("gen.nc0.w"), 264, 256, xs0, 256, dG1.rows);
      epilogue(xs0, 256, 256, dG1, w("gen.nc0.b"), nullptr, 0, 1.f);
      float* xsrc = falloc((size_t)dG1.rows * 256, false);
      adainres1("gen.nres0", xs0, 256, dG1, xsrc, gbm, ldgb);
      float* Y = falloc((size_t)d2F.rows * 20 * 256, false);
      gemm(xg, 512, w("gen.ups0.w"), 512, 20 * 256, Y, 20 * 256, d2F.rows);
      float* x1 = falloc((size_t)dG1.rows * 256, false);
      k_convT_gather<<<nblk((size_t)dG1.rows * 256), 256, 0, st>>>(Y, d2F.d_start, d2F.d_len, 20, 10, 5, 256, w("gen.ups0.b"), xsrc, 0, x1,
                                                                    dG1.rows, dG1.rmap);
      float* xs = falloc((size_t)dG1.rows * 256, false);
      float* rbo = falloc((size_t)dG1.rows * 256, false);
      for (int j = 0; j < 3; ++j) {
        adainres1("gen.rb" + std::to_string(j), x1, 256, dG1, rbo, gbm, ldgb);
        k_axpy<<<nblk((size_t)dG1.rows * 256), 256, 0, st>>>(xs, rbo, (size_t)dG1.rows * 256, j == 0 ? 0 : 1);
      }
      k_scale_act<<<nblk((size_t)dG1.rows * 256), 256, 0, st>>>(xs, 256, dG1.rows, 3.f, ACT_LEAKY, 0.1f, dG1.rmap);
      dumpd("xsrc1", xsrc, 256, 256, dG1);
      dumpd("x1", x1, 256, 256, dG1);
      dumpd("stage1", xs, 256, 256, dG1);
      toc("gen_stage1");
      // ---- generator stage 2 (128 ch, 120F+1) ----
      float* xs1 = falloc((size_t)dG2.rows * 128, false);
      gemm(har22, 22, w("gen.nc1.w"), 22, 128, xs1, 128, dG2.rows);
      epilogue(xs1, 128, 128, dG2, w("gen.nc1.b"), nullptr, 0, 1.f);
      float* xsrc2 = falloc((size_t)dG2.rows * 128, false);
      adainres1("gen.nres1", xs1, 128, dG2, xsrc2, gbm, ldgb);
      float* Y2 = falloc((size_t)dG1.rows * 12 * 128, false);
      gemm(xs, 256, w("gen.ups1.w"), 256, 12 * 128, Y2, 12 * 128, dG1.rows);
      float* x2 = falloc((size_t)dG2.rows * 128, false);
      k_convT_gather<<<nblk((size_t)dG2.rows * 128), 256, 0, st>>>(Y2, dG1.d_start, dG1.d_len, 12, 6, 3, 128, w("gen.ups1.b"), xsrc2, 1, x2,
                                                                    dG2.rows, dG2.rmap);
      float* xs2 = falloc((size_t)dG2.rows * 128, false);
      float* rbo2 = falloc((size_t)dG2.rows * 128, false);
      for (int j = 0; j < 3; ++j) {
        adainres1("gen.rb" + std::to_string(3 + j), x2, 128, dG2, rbo2, gbm, ldgb);
        k_axpy<<<nblk((size_t)dG2.rows * 128), 256, 0, st>>>(xs2, rbo2, (size_t)dG2.rows * 128, j == 0 ? 0 : 1);
      }
      // x = leaky_relu(xs/3) with default slope 0.01
      k_scale_act<<<nblk((size_t)dG2.rows * 128), 256, 0, st>>>(xs2, 128, dG2.rows, 3.f, ACT_LEAKY, 0.01f, dG2.rmap);
      dumpd("x2", x2, 128, 128, dG2);
      dumpd("stage2", xs2, 128, 128, dG2);
      toc("gen_stage2");
      float* post = falloc((size_t)dG2.rows * 22);
      conv_ep(xs2, 128, "gen.post", 22, 1, post, dG2, w("gen.post.b"), nullptr, 0, 1.f);
      dumpd("post", post, 22, 22, dG2);
      k_spec<<<(dG2.rows + 255) / 256, 256, 0, st>>>(post, dG2.rows);
      wav = falloc((size_t)stot, false);
      k_istft<<<dim3((maxS + 255) / 256, m), 256, 0, st>>>(post, dG2.d_start, dG2.d_len, d_sst, d_slen, m, wav);
      std::vector<float> hostwav(stot);
      HC(hipMemcpyAsync(hostwav.data(), wav, (size_t)stot * 4, hipMemcpyDeviceToHost, st));
      HC(hipStreamSynchronize(st));
      toc("gen_post");
      for (int i = 0; i < m; ++i) audio[b0 + i].assign(hostwav.begin() + sst[i], hostwav.begin() + sst[i] + lS[i]);
    }
    HC(hipStreamSynchronize(st));
    // The arena grew: one block of the high-water size replaces the list, now so that no idle engine holds the pieces.
    if (blocks.size() > 1) {
      free_blocks();
      try {
        add_block(arena_peak);
      } catch (const std::runtime_error&) {
        // no room any more: the audio is complete, and the next batch grows the arena again
      }
    }
    if (prof) {
      std::string o = "n=" + std::to_string(n);
      char b[64];
      for (auto& t : times) {
        snprintf(b, sizeof b, " %s=%.2f", t.first.c_str(), t.second);
        o += b;
      }
      last_prof = o;
      if (prof > 1) fprintf(stderr, "[kk] %s\n", o.c_str());
    }
  }
};

}  // namespace

extern "C" {

kk_engine* kk_create(const char* weights, int device, int arena_mb) {
  try {
    HC(hipSetDevice(device));
    auto* e = new Engine();
    e->load(weights, arena_mb > 0 ? (size_t)arena_mb : 6144);
    return (kk_engine*)e;
  } catch (std::exception& ex) {
    g_err = ex.what();
    return nullptr;
  }
}

// A second execution context on the same device that shares base's weights (base must outlive it).
kk_engine* kk_clone(kk_engine* base, int arena_mb) {
  try {
    const Engine* b = (const Engine*)base;
    auto* e = new Engine();
    e->owner = false;
    e->wdev = b->wdev;
    e->W = b->W;
    for (int s = 0; s < 2; ++s) { e->fcw[s] = b->fcw[s]; e->fcb[s] = b->fcb[s]; e->fcn[s] = b->fcn[s]; }
    e->ada = b->ada;
    e->microbatch = b->microbatch;
    e->gemm_mode = b->gemm_mode;
    e->WTT = b->WTT;
    e->conv_mode = b->conv_mode;
    e->WT = b->WT;
    e->VP = b->VP;
    e->gen_mode = b->gen_mode;
    e->lstm_mode = b->lstm_mode;
    e->bert_gap = b->bert_gap;
    e->gemm_mid = b->gemm_mid;
    e->VL = b->VL;
    e->init_context(arena_mb > 0 ? (size_t)arena_mb : 6144);
    return (kk_engine*)e;
  } catch (std::exception& ex) {
    g_err = ex.what();
    return nullptr;
  }
}

// Peak bytes of the activation arena used by kk_synth on this context since creation.
size_t kk_arena_peak(kk_engine* h) { return ((Engine*)h)->arena_peak; }

const char* kk_last_error() { return g_err.c_str(); }

void kk_set_microbatch(kk_engine* h, int mb) { ((Engine*)h)->microbatch = std::max(1, mb); }

// tokens: concatenated token ids of n requests (counts in ntok). ref: n x 256. Outputs: audio malloc'ed per request.
int kk_synth(kk_engine* h, int n, const int* ntok, const int* tokens, const float* ref, const float* speed,
             const unsigned long long* seeds, const float* ext_noise, const int* forced_dur, float** out_audio, int* out_len,
             int* out_frames) {
  try {
    Engine* e = (Engine*)h;
    std::vector<Engine::Req> R(n);
    int o = 0;
    for (int i = 0; i < n; ++i) {
      R[i] = {ntok[i], tokens + o, ref + (size_t)i * 256, speed[i], seeds[i]};
      o += ntok[i];
    }
    std::vector<std::vector<float>> audio;
    std::vector<int> frames;
    e->synth(R, ext_noise, forced_dur, audio, frames);
    for (int i = 0; i < n; ++i) {
      out_len[i] = (int)audio[i].size();
      out_frames[i] = frames[i];
      out_audio[i] = (float*)malloc(audio[i].size() * sizeof(float));
      memcpy(out_audio[i], audio[i].data(), audio[i].size() * sizeof(float));
    }
    return 0;
  } catch (std::exception& ex) {
    g_err = ex.what();
    return -1;
  }
}

int kk_synth2(kk_engine* h, int n, const int* ntok, const int* tokens, const float* ref, const float* speed,
              const unsigned long long* seeds, kk_skip_fn skip, kk_ready_fn ready, void* user, int* out_frames) {
  Engine* e = (Engine*)h;
  e->skip_fn = skip;
  e->ready_fn = ready;
  e->hook_user = user;
  int rc = 0;
  try {
    std::vector<Engine::Req> R(n);
    int o = 0;
    for (int i = 0; i < n; ++i) {
      R[i] = {ntok[i], tokens + o, ref + (size_t)i * 256, speed[i], seeds[i]};
      o += ntok[i];
    }
    std::vector<std::vector<float>> audio;
    std::vector<int> frames;
    e->synth(R, nullptr, nullptr, audio, frames);
    if (out_frames)
      for (int i = 0; i < n; ++i) out_frames[i] = frames[i];
  } catch (std::exception& ex) {
    g_err = ex.what();
    rc = -1;
  }
  e->skip_fn = nullptr;
  e->ready_fn = nullptr;
  e->hook_user = nullptr;
  return rc;
}

void kk_free(float* p) { free(p); }

void kk_destroy(kk_engine* h) { delete (Engine*)h; }

const char* kk_last_profile(kk_engine* h) { return ((Engine*)h)->last_prof.c_str(); }
}

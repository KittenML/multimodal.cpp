// Kokoro-82M on HIP (RX 7900 XTX, gfx1100), fp32 X tier.
// Batched forward over packed segments (see kernels/hip/kokoro/kk_kernels.h for the layout contract).
// GEMM-shaped work goes to rocBLAS sgemm (fp32 FMA); recurrent, norm, signal and elementwise work are custom kernels.
#include "../../../kernels/hip/kokoro/kk_kernels.h"
#include "kokoro_hip.h"
#include "../gguf_pack.h"


#include <algorithm>
#include <chrono>
#include <functional>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <map>
#include <memory>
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
  size_t arena_top = 0, arena_peak = 0, arena_kept = 0;  // arena_kept: arena_peak before the batch that runs
  int microbatch = 8;
  int device = 0;
  int prof = 0;  // KK_PROFILE: 1 = keep stage timings (kk_last_profile), 2 = also print them
  std::string last_prof;

  std::vector<float*> owned;  // second copies of weights (debug modes only; see load)

  ~Engine() {  // free everything kk_create allocated (model unload must return device memory)
    // teardown: errors are ignored on purpose (nothing useful can be done with them in a destructor)
    if (st) (void)hipStreamSynchronize(st);
    for (float* p : owned) (void)hipFree(p);
    for (int s = 0; s < 2; ++s) { if (fcw[s]) (void)hipFree(fcw[s]); if (fcb[s]) (void)hipFree(fcb[s]); }
    free_blocks();
    if (wdev) (void)hipFree(wdev);
    if (stage) (void)hipHostFree(stage);
    if (blas) kk_blas_destroy(blas);
    if (ev0) (void)hipEventDestroy(ev0);
    if (ev1) (void)hipEventDestroy(ev1);
    if (st) (void)hipStreamDestroy(st);
  }
  std::vector<std::pair<std::string, float>> times;
  hipEvent_t ev0{}, ev1{};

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
    HC(hipMalloc(&p, size));
    blocks.push_back({p, size, 0});
  }
  void free_blocks() {
    for (auto& k : blocks) (void)hipFree(k.p);
    blocks.clear();
  }
  // After a failed batch: one block of the size needed before it, as if it had not run. Otherwise its blocks and the peak
  // it reached would stay, and the next merge would take a block of that size.
  void undo_batch() {
    (void)hipStreamSynchronize(st);  // what was launched may still use the blocks
    free_blocks();
    arena_top = 0;
    arena_peak = arena_kept;
    try {
      add_block(std::max(arena_peak, size_t{64} << 20));
    } catch (const std::exception&) {
      // no room: the next batch adds what it needs
    }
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
        HC(hipFree(blocks[i].p));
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

  Dom make_dom(const std::vector<int>& lens) {
    Dom d;
    d.n = (int)lens.size();
    d.len = lens;
    int r = KK_GAP;
    for (int L : lens) { d.start.push_back(r); r += L + KK_GAP; }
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

  // GEMM backend. 0 (default) = k_gemm: own fp32 kernel, one fixed-order fmaf chain per output, batch-invariant bytes.
  // 1 = rocBLAS/cuBLAS sgemm (KK_GEMM=blas; picks kernels per M, so outputs change with the batch: initial config).
  int gemm_mode = 0;
  std::map<const float*, float*> WTT;  // Linear weight (N x K) -> its transpose (K x N) for k_gemm

  // Y (rows x N, ldy) = X (rows x K, ldx) @ Wt^T, Wt row-major (N x K) [PyTorch Linear layout]. beta 0 or 1.
  void gemm(const float* X, int ldx, const float* Wt, int K, int N, float* Y, int ldy, int rows, float beta = 0.f) {
    if (rows <= 0) return;
    if (gemm_mode == 1 || beta != 0.f) {
      if (!blas) BC(kk_blas_create(&blas, st));  // on first use: the default modes never call BLAS
      BC(kk_sgemm_tn(blas, N, rows, K, Wt, K, X, ldx, beta, Y, ldy));
      return;
    }
    auto it = WTT.find(Wt);
    if (it == WTT.end()) throw std::runtime_error("k_gemm: no transposed copy of a weight");
    const float* wt = it->second;
    const bool vec = (ldx % 4 == 0) && (N % 4 == 0) && (((uintptr_t)X & 15) == 0) && (((uintptr_t)wt & 15) == 0);
    const long big = (long)((rows + 127) / 128) * ((N + 127) / 128);
    if (big >= 192) {  // enough 128x128 tiles for 96 CUs; otherwise 32x64 tiles (same per-output order -> same bytes)
      dim3 g((rows + 127) / 128, (N + 127) / 128);
      if (vec) k_gemm<128, 128, true><<<g, 256, 0, st>>>(X, ldx, wt, K, N, Y, ldy, rows);
      else k_gemm<128, 128, false><<<g, 256, 0, st>>>(X, ldx, wt, K, N, Y, ldy, rows);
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
  int conv_mode = std::string(KK_BACKEND) == "hip" ? 2 : 0;
  std::map<std::string, float*> WT;  // conv taps transposed to (K, Cin, Cout) for k_conv_v2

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

  void lstm(const std::string& n, const float* x, int ldx, int In, const Dom& d, float* out, int ldo) {
    size_t mark = arena_top;
    float* G = falloc((size_t)d.rows * 2048, false);
    gemm(x, ldx, w(n + ".wih"), In, 2048, G, 2048, d.rows);
    k_lstm<<<dim3(d.n, 2), 256, 0, st>>>(G, w(n + ".b"), w(n + ".whhT_f"), w(n + ".whhT_b"), d.d_start, d.d_len, out, ldo, 0);
    arena_top = mark;
  }

  void load(const std::string& path, size_t arena_mb) {
    const bool gguf = path.size() > 5 && path.compare(path.size() - 5, 5, ".gguf") == 0;
    std::istringstream idx;
    std::ifstream bin;
    size_t sz = 0;
    std::unique_ptr<mm_kokoro::Gguf> g;
    if (gguf) {
      // GGUF pack: the export_weights.py tensors derived from the publisher tensors (models/kokoro/gguf_pack.cc),
      // uploaded one tensor at a time (no host copy of the whole set); later reads come back from the device.
      std::string err, text;
      g = mm_kokoro::Gguf::open(path, &err);
      if (!g) throw std::runtime_error(err);
      sz = mm_kokoro::gpu_export(*g, &text, {});
      idx.str(text);
    } else {
      std::ifstream fidx(path + ".idx");
      if (!fidx) throw std::runtime_error("cannot open " + path + ".idx");
      bin.open(path + ".bin", std::ios::binary | std::ios::ate);
      if (!bin) throw std::runtime_error("cannot open " + path + ".bin");
      const auto end = bin.tellg();
      if (end <= 0) throw std::runtime_error("empty weight file " + path + ".bin");
      sz = static_cast<size_t>(end);
      std::stringstream ss;
      ss << fidx.rdbuf();
      idx.str(ss.str());
    }
    auto read_at = [&](size_t offset, void* dst, size_t bytes) {
      if (offset > sz || bytes > sz - offset) throw std::runtime_error("incomplete weight data in " + path);
      if (gguf) {
        HC(hipMemcpy(dst, wdev + offset, bytes, hipMemcpyDeviceToHost));
      } else if (!bin.seekg(offset) || !bin.read(static_cast<char*>(dst), bytes)) {
        throw std::runtime_error("incomplete weight data in " + path + ".bin");
      }
    };
    HC(hipMalloc(&wdev, sz));
    if (gguf) {
      std::string text;
      mm_kokoro::gpu_export(*g, &text, [&](size_t off, const float* d, size_t n) {
        HC(hipMemcpy(wdev + off, d, n * 4, hipMemcpyHostToDevice));
      });
      g.reset();
    } else {
      constexpr size_t chunk_bytes = 8 << 20;
      std::vector<char> chunk(std::min(sz, chunk_bytes));
      for (size_t offset = 0; offset < sz;) {
        const size_t count = std::min(chunk.size(), sz - offset);
        read_at(offset, chunk.data(), count);
        HC(hipMemcpy(wdev + offset, chunk.data(), count, hipMemcpyHostToDevice));
        offset += count;
      }
    }
    auto read_weight = [&](const float* source, float* dst, size_t count) {
      read_at(reinterpret_cast<const char*>(source) - wdev, dst, count * sizeof(float));
    };
    const char* cv = getenv("KK_CONV");
    if (cv) conv_mode = std::string(cv) == "tile" ? 1 : (std::string(cv) == "v2" ? 2 : 0);
    const char* gm = getenv("KK_GEMM");
    if (gm) gemm_mode = std::string(gm) == "blas" ? 1 : 0;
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
      if (!(ss >> off) || off >= sz) throw std::runtime_error("invalid offset for weight " + name);
      W[name] = {dims, reinterpret_cast<float*>(wdev + off)};
    }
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
        read_weight(w(l.first + ".fc.w"), &hw[(size_t)off * 128], (size_t)l.second * 128);
        read_weight(w(l.first + ".fc.b"), &hb[off], l.second);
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
    // k_conv_v2 and k_gemm read a weight transposed, and in the default modes no kernel reads it the other way too: the
    // transpose is written over the uploaded tensor, so the card holds each weight once. KK_CONV and KK_GEMM, and the
    // CUDA parity build, read both layouts and get a second copy.
    const bool once = conv_mode == 2 && gemm_mode == 0;
    auto place = [&](const float* devw, const std::vector<float>& t, bool over) {
      float* dptr = const_cast<float*>(devw);
      if (!over) {
        HC(hipMalloc(&dptr, t.size() * 4));
        owned.push_back(dptr);
      }
      HC(hipMemcpy(dptr, t.data(), t.size() * 4, hipMemcpyHostToDevice));
      return dptr;
    };
    // conv taps (K, Cout, Cin) -> (K, Cin, Cout) for k_conv_v2
    for (auto& kv : W) {
      auto& dims = kv.second.first;
      if (dims.size() != 3) continue;
      int K = (int)dims[0], Co = (int)dims[1], Ci = (int)dims[2];
      std::vector<float> src((size_t)K * Ci * Co), t(src.size());
      read_weight(kv.second.second, src.data(), src.size());
      for (int k = 0; k < K; ++k)
        for (int co = 0; co < Co; ++co)
          for (int ci = 0; ci < Ci; ++ci) t[((size_t)k * Ci + ci) * Co + co] = src[((size_t)k * Co + co) * Ci + ci];
      WT[kv.first] = place(kv.second.second, t, once && (K == 3 || K == 5 || K == 7 || K == 11));  // else k_conv_tile
    }
    // Linear weights (N x K) -> (K x N) for k_gemm
    auto add_t = [&](const float* hostw, const float* devw, int N, int K) {
      std::vector<float> t((size_t)K * N);
      for (int n_ = 0; n_ < N; ++n_)
        for (int k = 0; k < K; ++k) t[(size_t)k * N + n_] = hostw[(size_t)n_ * K + k];
      WTT[devw] = place(devw, t, once);
    };
    // 2-D tensors that no gemm takes: kernels index them as stored, and the .fc.w are read into fcw above
    auto not_linear = [](const std::string& k) {
      auto ends = [&](const char* s) { return k.size() >= strlen(s) && k.compare(k.size() - strlen(s), strlen(s), s) == 0; };
      return k == "bert.wemb" || k == "bert.pemb" || k == "te.emb" || ends(".whhT_f") || ends(".whhT_b") ||
             ends(".pool.w") || ends(".fc.w");
    };
    for (auto& kv : W) {
      auto& dims = kv.second.first;
      if (dims.size() != 2 || (once && not_linear(kv.first))) continue;
      std::vector<float> src((size_t)dims[0] * dims[1]);
      read_weight(kv.second.second, src.data(), src.size());
      add_t(src.data(), kv.second.second, (int)dims[0], (int)dims[1]);
    }
    for (int s = 0; s < 2; ++s) {
      std::vector<float> hw((size_t)fcn[s] * 128);
      HC(hipMemcpy(hw.data(), fcw[s], hw.size() * 4, hipMemcpyDeviceToHost));
      add_t(hw.data(), fcw[s], fcn[s], 128);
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
    HC(hipHostMalloc(&stage, stage_size));
    add_block(arena_mb << 20);
    HC(hipStreamCreate(&st));
    HC(hipEventCreate(&ev0));
    HC(hipEventCreate(&ev1));
    const char* e = getenv("KK_PROFILE");
    prof = e ? atoi(e) : 0;
    const char* dd = getenv("KK_DUMP");
    if (dd) dumpdir = dd;
    const char* mb = getenv("KK_MICROBATCH");
    if (mb) microbatch = std::max(1, atoi(mb));
  }

  struct Req { int ntok; const int* tok; const float* ref; float speed; unsigned long long seed; };

  // Returns per request audio (host vectors). forced_dur (optional): per request token durations.
  // on_ready (optional): called on this thread for each request as soon as its stage-B micro-batch is on the host, so
  // a server can publish the first micro-batches while later ones are still computing.
  void synth(const std::vector<Req>& R, const float* ext_noise, const int* forced_dur, std::vector<std::vector<float>>& audio,
             std::vector<int>& frames, const std::function<void(int, const std::vector<float>&, int)>& on_ready = {}) {
    HC(hipSetDevice(device));  // per thread, and the arena may grow here: a caller may synthesize on another thread
    times.clear();
    arena_top = 0;
    arena_kept = arena_peak;
    HC(hipStreamSynchronize(st));
    stage_top = 0;
    tic();
    int n = (int)R.size();
    std::vector<int> tl(n);
    for (int i = 0; i < n; ++i) tl[i] = R[i].ntok;
    Dom dt = make_dom(tl);
    std::vector<int> tok(dt.rows, 0);
    for (int i = 0; i < n; ++i) memcpy(&tok[dt.start[i]], R[i].tok, sizeof(int) * R[i].ntok);
    int* d_tok = upload(tok);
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
    // ---- PL-BERT ----
    int TR = dt.rows;
    float* x640 = falloc((size_t)TR * 640, false);  // these two are all that stage B reads of what follows
    float* te = falloc((size_t)TR * 512, false);
    const size_t markA = arena_top;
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
    // bert_encoder -> d_en, concat predictor style -> x0 (T x 640)
    gemm(hb, 768, w("benc.w"), 768, 512, x640, 640, TR);
    k_bias_style<<<TR, 256, 0, st>>>(x640, w("benc.b"), d_sp, 128, dt.rmap);
    dumpd("bert", hb, 768, 768, dt);
    dumpd("d_en", x640, 640, 640, dt);
    toc("bert");
    // ---- DurationEncoder: 3 x (biLSTM -> AdaLayerNorm + style) ----
    arena_top = markA;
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
    {
      size_t mark = arena_top;
      float* a = falloc((size_t)TR * 512, false);
      float* b = falloc((size_t)TR * 512);
      k_embed<<<nblk((size_t)TR * 512), 256, 0, st>>>(d_tok, w("te.emb"), 512, a, dt.rmap, TR);
      for (int i = 0; i < 3; ++i) {
        std::string p = "te.cnn" + std::to_string(i);
        if (gemm_mode == 1) conv(a, 512, 512, p, 512, 1, b, 512, dt);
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
    long long noise_off = 0;
    // ---- stage B in micro-batches ----
    // Its memory grows with the frames of a batch. Long texts gain nothing from more than a minute of audio at once.
    constexpr int kFrames = 2400;
    for (int b0 = 0, m; b0 < n; b0 += m) {
      m = 1;
      for (int f = F[b0]; b0 + m < n && m < microbatch && (f += F[b0 + m]) <= kFrames;) ++m;
      arena_top = markA;
      HC(hipStreamSynchronize(st));
      stage_top = 0;
      std::vector<int> lF(m), l2F(m), lG1(m), lG2(m), lS(m);
      for (int i = 0; i < m; ++i) {
        int f = F[b0 + i];
        lF[i] = f; l2F[i] = 2 * f; lG1[i] = 20 * f; lG2[i] = 120 * f + 1; lS[i] = 600 * f;
      }
      Dom dF = make_dom(lF), d2F = make_dom(l2F), dG1 = make_dom(lG1), dG2 = make_dom(lG2);
      // frame -> token row map
      std::vector<int> f2t(dF.rows, -1);
      for (int i = 0; i < m; ++i) {
        int r = dF.start[i], ts = dt.start[b0 + i];
        for (int t = 0; t < R[b0 + i].ntok; ++t)
          for (int k = 0; k < dur[ts + t]; ++k) f2t[r++] = ts + t;
      }
      int* d_f2t = upload(f2t);
      std::vector<int> pst(m), sst(m);
      int ptot = 0, stot = 0;
      for (int i = 0; i < m; ++i) { pst[i] = ptot; ptot += l2F[i]; sst[i] = stot; stot += lS[i]; }
      int* d_sst = upload(sst);
      int* d_slen = upload(lS);
      // The generator reads only xg, har22 and what is allocated before them. Everything after `keep` is released before
      // it runs (one stream runs the kernels in order, so the reuse is safe).
      float* xg = falloc((size_t)d2F.rows * 512, false);
      float* har22 = falloc((size_t)dG2.rows * 22, false);
      const size_t keep = arena_top;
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
      int* d_pst = upload(pst);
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
      float* har = falloc((size_t)stot, false);
      int maxS = 0;
      for (int v : lS) maxS = std::max(maxS, v);
      k_source<<<dim3((maxS + 255) / 256, m), 256, 0, st>>>(f0n, 2, d2F.d_start, d2F.d_len, P, d_pst, d_sst, d_slen, m, d_seeds, d_ext,
                                                            d_eoff, w("gen.src.w"), w("gen.src.b"), har);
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
      arena_top = keep;
      float* xs = falloc((size_t)dG1.rows * 256, false);
      const size_t stage2 = arena_top;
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
      arena_top = stage2;  // it reads xs and har22
      float* x2 = falloc((size_t)dG2.rows * 128, false);
      const size_t resblocks = arena_top;
      float* xs1 = falloc((size_t)dG2.rows * 128, false);
      gemm(har22, 22, w("gen.nc1.w"), 22, 128, xs1, 128, dG2.rows);
      epilogue(xs1, 128, 128, dG2, w("gen.nc1.b"), nullptr, 0, 1.f);
      float* xsrc2 = falloc((size_t)dG2.rows * 128, false);
      adainres1("gen.nres1", xs1, 128, dG2, xsrc2, gbm, ldgb);
      float* Y2 = falloc((size_t)dG1.rows * 12 * 128, false);
      gemm(xs, 256, w("gen.ups1.w"), 256, 12 * 128, Y2, 12 * 128, dG1.rows);
      k_convT_gather<<<nblk((size_t)dG2.rows * 128), 256, 0, st>>>(Y2, dG1.d_start, dG1.d_len, 12, 6, 3, 128, w("gen.ups1.b"), xsrc2, 1, x2,
                                                                    dG2.rows, dG2.rmap);
      arena_top = resblocks;  // they read x2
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
      float* wav = falloc((size_t)stot, false);
      k_istft<<<dim3((maxS + 255) / 256, m), 256, 0, st>>>(post, dG2.d_start, dG2.d_len, d_sst, d_slen, m, wav);
      std::vector<float> hostwav(stot);
      HC(hipMemcpyAsync(hostwav.data(), wav, (size_t)stot * 4, hipMemcpyDeviceToHost, st));
      HC(hipStreamSynchronize(st));
      toc("gen_post");
      for (int i = 0; i < m; ++i) audio[b0 + i].assign(hostwav.begin() + sst[i], hostwav.begin() + sst[i] + lS[i]);
      if (on_ready)
        for (int i = 0; i < m; ++i) {
          on_ready(b0 + i, audio[b0 + i], F[b0 + i]);
          std::vector<float>().swap(audio[b0 + i]);  // delivered: release the host copy
        }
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
      snprintf(b, sizeof b, " arena_peak_mb=%zu", arena_peak >> 20);
      o += b;
      last_prof = o;
      if (prof > 1) fprintf(stderr, "[kk] %s\n", o.c_str());
    }
  }
};

}  // namespace

extern "C" {

struct kk_engine;

kk_engine* kk_create(const char* weights, int device, int arena_mb) {
  try {
    HC(hipSetDevice(device));
    auto e = std::make_unique<Engine>();
    e->device = device;
    e->load(weights, arena_mb > 0 ? (size_t)arena_mb : 64);
    return reinterpret_cast<kk_engine*>(e.release());
  } catch (std::exception& ex) {
    g_err = ex.what();
    return nullptr;
  }
}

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
    ((Engine*)h)->undo_batch();
    return -1;
  }
}

int kk_synth_cb(kk_engine* h, int n, const int* ntok, const int* tokens, const float* ref, const float* speed,
                const unsigned long long* seeds, kk_ready_fn cb, void* ctx) {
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
    e->synth(R, nullptr, nullptr, audio, frames,
             [&](int i, const std::vector<float>& a, int fr) { cb(ctx, i, a.data(), (int)a.size(), fr); });
    return 0;
  } catch (std::exception& ex) {
    g_err = ex.what();
    ((Engine*)h)->undo_batch();
    return -1;
  }
}

void kk_free(float* p) { free(p); }

void kk_destroy(kk_engine* h) { delete (Engine*)h; }

const char* kk_last_profile(kk_engine* h) { return ((Engine*)h)->last_prof.c_str(); }
}

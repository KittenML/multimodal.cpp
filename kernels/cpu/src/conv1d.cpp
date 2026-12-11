// Multimodal.cpp CPU direct conv1d driver: weight packing, input-window packing (with prologue),
// tiling, threading and ISA dispatch (portable TU). No im2col: each task packs one zero-padded
// input window [ci_block][t_block + halo] and every output channel reuses it.
#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <cstring>

#include "epilogue.h"
#include "vc/cpu/kernels.h"

namespace vc::cpu {

namespace {
struct ThreadScratch {
  FloatBuf buf;
  size_t cap = 0;
  float* get(size_t n) {
    if (n > cap) { buf = alloc_floats(n); cap = n; }
    return buf.get();
  }
};
thread_local ThreadScratch tl_window;

int microtile_width(Isa isa) {
  switch (isa) {
    case Isa::kAvx2Fma:
    case Isa::kAvx512: return 24;
    case Isa::kNeon: return 16;
    default: return 8;
  }
}

int default_cl_width(Isa isa) {
  switch (isa) {
    case Isa::kAvx2Fma:
    case Isa::kAvx512: return 16;
    case Isa::kNeon: return 8;  // 10x8 (kokoro-phone tile): best or within 2% at 1-2 threads on S25 and A36 (s1screen)
    default: return 8;
  }
}
int default_cl_rows(Isa isa, int w, int c_in) {
  switch (isa) {
    case Isa::kAvx2Fma:
    case Isa::kAvx512: return 6;
    // NEON W=8: 12 rows (24 accumulators, 3 full input quads per tap) on Kokoro-width layers, 2-3% faster than 10 rows
    // on the S25 (s3screen); 10 rows on narrow (Sano 24/48-ch) layers, where 12 was 1-4% slower.
    case Isa::kNeon: return w == 12 ? 8 : (c_in >= 128 ? 12 : 10);
    default: return 4;
  }
}
// Conv task claiming is affine by data footprint on x86 and dynamic on ARM64.
vc::platform::Sched conv_sched(Isa isa, double bytes) {
  return isa == Isa::kNeon ? vc::platform::Sched::kDynamic : detail::sched_for_bytes(bytes);
}
}  // namespace

int conv1d_auto_algo(const Conv1dShape& s, Isa isa) {
  // Wide layers with long kernels use the 6x16 output-channel tile on x86.
  const bool x86 = isa == Isa::kAvx2Fma || isa == Isa::kAvx512;
  if (x86 && s.k >= 9 && s.c_in >= 128) return 2;
  // ARM64 uses the 10x8 tile except for short, very wide layers, where it uses implicit GEMM.
  if (isa == Isa::kNeon) return (s.k <= 3 && s.c_in >= 512) ? 1 : 2;
  return (s.c_in >= 256 || (s.k <= 3 && s.c_in >= 128)) ? 1 : 0;
}

PackedConv1d pack_conv1d(const float* w, const Conv1dShape& s, unsigned layouts, Isa isa, int cl_w) {
  PackedConv1d p;
  p.s = s;
  p.isa = isa;
  if (layouts == kConvLayoutAuto) {
    const int a = conv1d_auto_algo(s, isa);
    layouts = a == 0 ? kConvLayoutDirect4 : a == 1 ? kConvLayoutIgemm6 : kConvLayoutCoLanes;
  }
  if (layouts & kConvLayoutDirect4) {
    p.co_pad = int(detail::round_up(s.c_out, 4));
    p.data = alloc_floats(size_t(p.co_pad) * s.c_in * s.k);
    for (int co = 0; co < s.c_out; ++co)
      for (int ci = 0; ci < s.c_in; ++ci)
        for (int k = 0; k < s.k; ++k)
          p.data[((size_t(co / 4) * s.c_in + ci) * s.k + k) * 4 + (co % 4)] = w[(size_t(co) * s.c_in + ci) * s.k + k];
  }
  if (layouts & kConvLayoutIgemm6) {
    // Implicit-GEMM layout: reduction index r = ci*k + tap (the same chain order as the direct kernel).
    const size_t R = size_t(s.c_in) * s.k;
    p.co_pad6 = int(detail::round_up(s.c_out, 6));
    p.data_g = alloc_floats(size_t(p.co_pad6) * R);
    for (int co = 0; co < s.c_out; ++co)
      for (size_t r = 0; r < R; ++r) p.data_g[(size_t(co / 6) * R + r) * 6 + (co % 6)] = w[size_t(co) * R + r];
  }
  if (layouts & kConvLayoutCoLanes) {
    const int W = cl_w > 0 ? cl_w : default_cl_width(isa);
    p.cl_w = W;
    p.co_padw = int(detail::round_up(s.c_out, W));
    p.data_cl = alloc_floats(size_t(p.co_padw) * s.c_in * s.k);
    for (int co = 0; co < s.c_out; ++co)
      for (int ci = 0; ci < s.c_in; ++ci)
        for (int k = 0; k < s.k; ++k)
          p.data_cl[((size_t(co / W) * s.c_in + ci) * s.k + k) * W + (co % W)] = w[(size_t(co) * s.c_in + ci) * s.k + k];
  }
  return p;
}

namespace detail {

void conv_tile_scalar(const ConvTile& t) {
  const int tv = 8;
  for (int t0 = 0; t0 < t.t_len; t0 += tv)
    for (int r = 0; r < t.co_valid; ++r)
      for (int j = t0; j < t0 + tv && j < t.t_valid; ++j) {
        float acc = t.accumulate ? t.y[r * t.ldy + j] : 0.0f;
        for (int ci = 0; ci < t.n_ci; ++ci)
          for (int k = 0; k < t.k; ++k)
            acc = std::fma(t.wp[(size_t(ci) * t.k + k) * 4 + r], t.xw[ci * t.tw + j + k * t.dilation], acc);
        if (t.ep) {
          const float* res = t.ep->residual ? t.ep->residual + int64_t(t.co0 + r) * t.ep->ld_residual + t.t0 + j : nullptr;
          acc = apply_epilogue(acc, *t.ep, t.co0 + r, res);
        }
        t.y[r * t.ldy + j] = acc;
      }
}

void conv_tile_cl_scalar(const ConvTileCL& t) {
  for (int co = 0; co < t.co_valid; ++co)
    for (int j = 0; j < t.t_len; ++j) {
      float acc = t.accumulate ? t.y[co * t.ldy + j] : 0.0f;
      for (int ci = 0; ci < t.n_ci; ++ci)
        for (int k = 0; k < t.k; ++k)
          acc = std::fma(t.wp[(size_t(ci) * t.k + k) * t.w + co], t.xw[ci * t.tw + j + k * t.dilation], acc);
      if (t.ep) {
        const float* res = t.ep->residual ? t.ep->residual + int64_t(t.co0 + co) * t.ep->ld_residual + t.t0 + j : nullptr;
        acc = apply_epilogue(acc, *t.ep, t.co0 + co, res);
      }
      t.y[co * t.ldy + j] = acc;
    }
}

}  // namespace detail

namespace {
thread_local ThreadScratch tl_panel;

// Implicit GEMM: Y[co][t] = sum_r Wg[co][r] * P[r][t], r = ci*k + tap, P = im2col of ONE 16-step panel,
// built from the zero-padded (prologue-applied) input window and kept in L1 (KC x 16 floats).
// The 6x16 GEMM microkernel then runs with aligned B loads and broadcast weights: 8 loads per 12 FMAs,
// no cache-line-split loads. Per output the chain is r ascending == ci ascending, tap ascending:
// bit-identical to the direct kernel and conv1d_ref.
void conv1d_igemm(const PackedConv1d& w, const float* x, int64_t ldx, int64_t t_in, float* y, int64_t ldy,
                  const Prologue& pro, const Epilogue& ep, ThreadPool* pool, Isa isa, Conv1dTiling tiling) {
  constexpr int MR = 6, NR = 16;
  const Conv1dShape& s = w.s;
  const int64_t T = s.t_out(t_in);
  const int R = s.c_in * s.k;
  auto tile = detail::gemm_tile_scalar;
#if defined(__x86_64__) || defined(_M_X64)
  if (isa == Isa::kAvx2Fma || isa == Isa::kAvx512) tile = detail::gemm_tile_avx2;
#elif defined(__aarch64__)
  if (isa == Isa::kNeon) tile = detail::gemm_tile_neon;
#endif
  const int threads = pool ? pool->size() : 1;
  const int halo = s.dilation * (s.k - 1);
  // KC screen (1 thread): 256/512/768/1024 -> 68.3/68.3/67.4/66.6 ms (256ch k11 d5).
  int KC = std::min(R, 1024);
  if (const char* e = std::getenv("MM_IGEMM_KC")) KC = std::max(16, std::atoi(e));
  static constexpr int kTbCands[] = {512, 384, 256, 192, 128, 96, 64, 48, 32};
  // Window cap: a task packs c_in x (TB + halo) inputs; above ~384 KB it no longer fits a Zen 2 L2 next to the
  // im2col panels (1024-ch k3: TB 128 -> 532 KB). Tasks per lane: >= 6 (was 2: 10 tasks on 5 lanes = 2 rounds of
  // 5 with one lane idle in the second). Screen (3700X, 5 threads, 3 passes): 1024-ch k3 t560 7.20-7.22 ->
  // 6.84-6.87 ms; 256-ch k3 3.92-3.96 -> 3.90-3.91 ms. MM_IGEMM_TPT / MM_IGEMM_WIN_KB are screen knobs.
  static const int env_tpt = std::getenv("MM_IGEMM_TPT") ? std::atoi(std::getenv("MM_IGEMM_TPT")) : 0;
  static const int env_win = std::getenv("MM_IGEMM_WIN_KB") ? std::atoi(std::getenv("MM_IGEMM_WIN_KB")) : 0;
  const int tpt = env_tpt > 0 ? env_tpt : 6;
  const int64_t win_cap = int64_t(env_win > 0 ? env_win : 384) * 1024;
  int TB = tiling.t_block > 0 ? int(detail::round_up(tiling.t_block, NR))
                              : (threads > 1 ? detail::pick_block_makespan(T, 1, threads, kTbCands) : 256);
  if (tiling.t_block <= 0 && threads > 1)  // (1 thread: the cap cost 1%, 28.6 -> 28.9 ms on 1024-ch k3; not applied)
    for (int c : kTbCands)
      if (c < TB && int64_t(s.c_in) * (TB + halo) * 4 > win_cap) TB = c;
  int COG = tiling.co_group > 0 ? int(detail::round_up(tiling.co_group, MR)) : w.co_pad6;
  COG = std::min(COG, w.co_pad6);
  auto n_tasks = [&] { return ((T + TB - 1) / TB) * ((w.co_pad6 + COG - 1) / COG); };
  if (tiling.co_group <= 0 && threads > 1)
    while (n_tasks() < tpt * threads && COG > 48) COG = int(detail::round_up(COG / 2, MR));
  const int64_t n_tb = (T + TB - 1) / TB;
  const int n_cg = (w.co_pad6 + COG - 1) / COG;
  const int64_t TW = detail::round_up(TB + halo, 8) + 8;
  const bool plain = !pro.scale && !pro.shift && pro.act == PreAct::kNone;

  auto body = [&](int64_t task, int) {
    const int64_t tb = task / n_cg;
    const int cg = int(task % n_cg);
    const int64_t t0 = tb * TB;
    const int tl = int(std::min<int64_t>(TB, T - t0));
    const int n_pan = (tl + NR - 1) / NR;
    float* xw = tl_window.get(size_t(s.c_in) * TW);
    float* pan = tl_panel.get(size_t(KC) * NR * n_pan);
    const int64_t j_end = std::min<int64_t>(TW, int64_t(n_pan) * NR + halo);
    for (int ci = 0; ci < s.c_in; ++ci) {
      float* dst = xw + ci * TW;
      const float* src = x + int64_t(ci) * ldx;
      const int64_t base = t0 - s.pad_left;
      const int64_t j_lo = std::clamp<int64_t>(-base, 0, j_end);
      const int64_t j_hi = std::clamp<int64_t>(t_in - base, j_lo, j_end);
      std::memset(dst, 0, sizeof(float) * size_t(j_lo));
      if (plain) std::memcpy(dst + j_lo, src + base + j_lo, sizeof(float) * size_t(j_hi - j_lo));
      else for (int64_t j = j_lo; j < j_hi; ++j) dst[j] = detail::apply_prologue(src[base + j], pro, ci);
      std::memset(dst + j_hi, 0, sizeof(float) * size_t(TW - j_hi));
    }
    const int co_beg = cg * COG, co_end = std::min(w.co_pad6, co_beg + COG);
    for (int r0 = 0; r0 < R; r0 += KC) {
      const int kc = std::min(KC, R - r0);
      const bool last = r0 + kc == R;
      // im2col panels for this KC block: pan[p][rr][16]
      for (int p = 0; p < n_pan; ++p) {
        float* dp = pan + size_t(p) * KC * NR;
        int ci = r0 / s.k, k = r0 % s.k;
        for (int rr = 0; rr < kc; ++rr) {
          std::memcpy(dp + rr * NR, xw + ci * TW + p * NR + k * s.dilation, NR * sizeof(float));
          if (++k == s.k) { k = 0; ++ci; }
        }
      }
      for (int p = 0; p < n_pan; ++p) {
        const int nr = std::min(NR, tl - p * NR);
        for (int co = co_beg; co < co_end && co < s.c_out; co += MR) {
          const int mr = std::min(MR, s.c_out - co);
          tile(w.data_g.get() + (size_t(co / MR) * R + r0) * MR, pan + size_t(p) * KC * NR, kc,
               y + int64_t(co) * ldy + t0 + p * NR, ldy, mr, nr, r0 > 0, last ? &ep : nullptr,
               ep.bias ? ep.bias + co : nullptr, true, int64_t(co) * ep.ld_residual + t0 + p * NR);
        }
      }
    }
  };
  if (pool) pool->parallel_for(n_tb * n_cg, body, 0,
                               conv_sched(isa, 4.0 * (double(s.c_in) * double(t_in) + double(s.c_out) * double(T))));
  else for (int64_t i = 0; i < n_tb * n_cg; ++i) body(i, 0);
}

// Algo 2: direct conv with output channels in vector lanes (W per block) and R time steps per register tile.
// Each task packs a zero-padded window [cb][TW] (prologue applied) for its t-block and walks every W-block
// of its channel group over it; inputs are broadcast from the window, weights load as aligned vectors.
// Chain per output: ci ascending (across ci blocks, partial sums stored exactly), tap ascending == conv1d_ref.
void conv1d_cl(const PackedConv1d& w, const float* x, int64_t ldx, int64_t t_in, float* y, int64_t ldy,
               const Prologue& pro, const Epilogue& ep, ThreadPool* pool, Isa isa, Conv1dTiling tiling) {
  const Conv1dShape& s = w.s;
  const int64_t T = s.t_out(t_in);
  const int W = w.cl_w;
  int R = tiling.rows > 0 ? tiling.rows : default_cl_rows(w.isa, W, s.c_in);
  auto tile = detail::conv_tile_cl_scalar;
#if defined(__x86_64__) || defined(_M_X64)
  if ((isa == Isa::kAvx2Fma || isa == Isa::kAvx512) && W == 16 && R == 6) tile = detail::conv_tile_cl_avx2;
#elif defined(__aarch64__)
  if (isa == Isa::kNeon && ((W == 12 && (R == 7 || R == 8)) || (W == 8 && (R == 8 || R == 10 || R == 12))))
    tile = detail::conv_tile_cl_neon;
#endif
  const int threads = pool ? pool->size() : 1;
  const int halo = s.dilation * (s.k - 1);
  static const int env_cb = std::getenv("MM_CL_CB") ? std::atoi(std::getenv("MM_CL_CB")) : 0;
  // CB: input channels per packed window. x86 256 (Zen 2 screen: 256-ch k3/k11 and 1024-ch k3 2-7% faster than 128;
  // the window, 256 x ~400 floats = 400 KB, still fits the 512 KB L2); arm64 128 (as screened on the phones).
  const int cb_default = (w.isa == Isa::kAvx2Fma || w.isa == Isa::kAvx512) ? 256 : 128;
  int CB = tiling.ci_block > 0 ? tiling.ci_block : env_cb > 0 ? env_cb : cb_default;
  CB = std::min(CB, s.c_in);
  int TB;
  if (tiling.t_block > 0) {
    TB = int(detail::round_up(tiling.t_block, R));
  } else {
    const int cands[] = {64 * R, 48 * R, 32 * R, 24 * R, 16 * R, 8 * R};
    TB = threads > 1 ? detail::pick_block_makespan(T, 1, threads, cands) : 64 * R;
  }
  int COG = tiling.co_group > 0 ? int(detail::round_up(tiling.co_group, W)) : w.co_padw;
  COG = std::min(COG, w.co_padw);
  auto n_tasks = [&] { return ((T + TB - 1) / TB) * ((w.co_padw + COG - 1) / COG); };
  // Tasks per lane: dynamic claiming balances unequal cores (phone big.LITTLE) only with enough tasks.
  static const int env_tpt = std::getenv("MM_CL_TPT") ? std::atoi(std::getenv("MM_CL_TPT")) : 0;
  // arm64 at > 2 threads: 8 tasks per lane (S25/A36 screens at 8 threads: Kokoro convs 5-25% faster on unequal cores).
  const int tpt = env_tpt > 0 ? env_tpt : (w.isa == Isa::kNeon && threads > 2 ? 8 : 3);
  if (tiling.co_group <= 0)
    while (n_tasks() < tpt * threads && COG > 2 * W) COG = int(detail::round_up(COG / 2, W));
  if (tiling.t_block <= 0)
    while (n_tasks() < tpt * threads && TB > 8 * R) TB -= 8 * R;
  const int64_t n_tb = (T + TB - 1) / TB;
  const int n_cg = (w.co_padw + COG - 1) / COG;
  const int64_t TW = detail::round_up(TB + halo, 8) + 16;
  const bool plain = !pro.scale && !pro.shift && pro.act == PreAct::kNone;
  auto body = [&](int64_t task, int) {
    const int64_t tb = task / n_cg;
    const int cg = int(task % n_cg);
    const int64_t t0 = tb * TB;
    const int tl = int(std::min<int64_t>(TB, T - t0));
    const int64_t j_end = std::min<int64_t>(TW, detail::round_up(tl, R) + halo + 4);
    float* xw = tl_window.get(size_t(CB) * TW);
    const int co_beg = cg * COG, co_end = std::min(w.co_padw, co_beg + COG);
    for (int ci0 = 0; ci0 < s.c_in; ci0 += CB) {
      const int cb = std::min(CB, s.c_in - ci0);
      for (int c = 0; c < cb; ++c) {
        const int ci = ci0 + c;
        float* dst = xw + c * TW;
        const float* src = x + int64_t(ci) * ldx;
        const int64_t base = t0 - s.pad_left;
        const int64_t j_lo = std::clamp<int64_t>(-base, 0, j_end);
        const int64_t j_hi = std::clamp<int64_t>(t_in - base, j_lo, j_end);
        std::memset(dst, 0, sizeof(float) * size_t(j_lo));
        if (plain) std::memcpy(dst + j_lo, src + base + j_lo, sizeof(float) * size_t(j_hi - j_lo));
        else for (int64_t j = j_lo; j < j_hi; ++j) dst[j] = detail::apply_prologue(src[base + j], pro, ci);
        std::memset(dst + j_hi, 0, sizeof(float) * size_t(TW - j_hi));
      }
      const bool last = ci0 + cb == s.c_in;
      for (int co = co_beg; co < co_end && co < s.c_out; co += W) {
        detail::ConvTileCL t;
        t.xw = xw;
        t.tw = TW;
        t.wp = w.data_cl.get() + (size_t(co / W) * s.c_in + ci0) * s.k * W;
        t.w = W;
        t.rows = R;
        t.n_ci = cb;
        t.k = s.k;
        t.dilation = s.dilation;
        t.y = y + int64_t(co) * ldy + t0;
        t.ldy = ldy;
        t.co_valid = std::min(W, s.c_out - co);
        t.t_len = tl;
        t.accumulate = ci0 > 0;
        t.ep = last ? &ep : nullptr;
        t.co0 = co;
        t.t0 = t0;
        tile(t);
      }
    }
  };
  if (pool) pool->parallel_for(n_tb * n_cg, body, 0,
                               conv_sched(isa, 4.0 * (double(s.c_in) * double(t_in) + double(s.c_out) * double(T))));
  else for (int64_t i = 0; i < n_tb * n_cg; ++i) body(i, 0);
}
}  // namespace

void conv1d(const PackedConv1d& w, const float* x, int64_t ldx, int64_t t_in, float* y, int64_t ldy,
            const Prologue& pro, const Epilogue& ep, ThreadPool* pool, Isa isa, Conv1dTiling tiling) {
  const Conv1dShape& s = w.s;
  const int64_t T = s.t_out(t_in);
  if (T <= 0) return;
  // Auto algorithm: conv1d_auto_algo (screen-derived). A requested algorithm whose weight layout was not
  // packed falls back to a packed one (same output bits either way).
  int algo = tiling.algo >= 0 ? tiling.algo : conv1d_auto_algo(s, isa);
  const bool have[3] = {bool(w.data), bool(w.data_g), bool(w.data_cl)};
  if (algo < 0 || algo > 2 || !have[algo]) algo = have[0] ? 0 : have[1] ? 1 : 2;
  if (algo == 1) return conv1d_igemm(w, x, ldx, t_in, y, ldy, pro, ep, pool, isa, tiling);
  if (algo == 2) return conv1d_cl(w, x, ldx, t_in, y, ldy, pro, ep, pool, isa, tiling);
  auto tile = detail::conv_tile_scalar;
  int tv = microtile_width(Isa::kScalar);
#if defined(__x86_64__) || defined(_M_X64)
  if (isa == Isa::kAvx2Fma || isa == Isa::kAvx512) { tile = detail::conv_tile_avx2; tv = microtile_width(isa); }
#elif defined(__aarch64__)
  if (isa == Isa::kNeon) { tile = detail::conv_tile_neon; tv = microtile_width(isa); }
#endif
  const int threads = pool ? pool->size() : 1;
  const int halo = s.dilation * (s.k - 1);
  // Long t-blocks (16 microtiles)
  // and up to 256 input channels per window pass minimise weight re-streaming; then split output
  // channels, then shorten t-blocks, until there are >= 3 tasks per thread.
  int TB = tiling.t_block > 0 ? int(detail::round_up(tiling.t_block, tv)) : 16 * tv;
  if (tiling.t_block <= 0 && threads > 1) {
    const int cands[] = {16 * tv, 12 * tv, 8 * tv, 6 * tv, 4 * tv};
    TB = detail::pick_block_makespan(T, 1, threads, cands);
  }
  int CB = tiling.ci_block > 0 ? std::min(tiling.ci_block, s.c_in) : std::min(s.c_in, 256);
  int COG = tiling.co_group > 0 ? int(detail::round_up(tiling.co_group, 4)) : w.co_pad;
  COG = std::min(COG, w.co_pad);
  auto n_tasks = [&] { return ((T + TB - 1) / TB) * ((w.co_pad + COG - 1) / COG); };
  if (tiling.co_group <= 0)
    while (n_tasks() < 3 * threads && COG > 32) COG = int(detail::round_up(COG / 2, 4));
  if (tiling.t_block <= 0)
    while (n_tasks() < 3 * threads && TB > 4 * tv) TB -= 4 * tv;
  const int64_t n_tb = (T + TB - 1) / TB;
  const int n_cg = (w.co_pad + COG - 1) / COG;
  const int64_t TW = detail::round_up(TB + halo, 8) + 8;
  const int order = tiling.order;

  auto body = [&](int64_t task, int) {
    const int64_t tb = task / n_cg;
    const int cg = int(task % n_cg);
    const int64_t t0 = tb * TB;
    const int tl = int(std::min<int64_t>(TB, T - t0));
    const int t_len = int(detail::round_up(tl, tv));
    float* xw = tl_window.get(size_t(CB) * TW);
    for (int ci0 = 0; ci0 < s.c_in; ci0 += CB) {
      const int cb = std::min(CB, s.c_in - ci0);
      // Pack window: column j <-> input step t0 + j - pad_left. Zero outside [0, t_in) and past t_len + halo.
      const int64_t j_end = std::min<int64_t>(TW, t_len + halo);
      for (int c = 0; c < cb; ++c) {
        const int ci = ci0 + c;
        float* dst = xw + c * TW;
        const float* src = x + int64_t(ci) * ldx;
        const int64_t base = t0 - s.pad_left;
        const int64_t j_lo = std::clamp<int64_t>(-base, 0, j_end);
        const int64_t j_hi = std::clamp<int64_t>(t_in - base, j_lo, j_end);
        std::memset(dst, 0, sizeof(float) * size_t(j_lo));
        const bool plain = !pro.scale && !pro.shift && pro.act == PreAct::kNone;
        if (plain) {
          std::memcpy(dst + j_lo, src + base + j_lo, sizeof(float) * size_t(j_hi - j_lo));
        } else {
          for (int64_t j = j_lo; j < j_hi; ++j) dst[j] = detail::apply_prologue(src[base + j], pro, ci);
        }
        std::memset(dst + j_hi, 0, sizeof(float) * size_t(TW - j_hi));
      }
      const bool last = ci0 + cb == s.c_in;
      const int co_beg = cg * COG, co_end = std::min(w.co_pad, co_beg + COG);
      auto run_tile = [&](int co, int j0, int len) {
        detail::ConvTile t;
        t.xw = xw + j0;
        t.tw = TW;
        t.wp = w.data.get() + (size_t(co / 4) * s.c_in + ci0) * s.k * 4;
        t.n_ci = cb;
        t.k = s.k;
        t.dilation = s.dilation;
        t.y = y + int64_t(co) * ldy + t0 + j0;
        t.ldy = ldy;
        t.co_valid = std::min(4, s.c_out - co);
        t.t_valid = tl - j0;
        t.t_len = len;
        t.accumulate = ci0 > 0;
        t.ep = last ? &ep : nullptr;
        t.co0 = co;
        t.t0 = t0 + j0;
        tile(t);
      };
      if (order == 0) {
        // co4 outer, microtiles inner: one co4 weight slice stays in L1 across the t-block.
        for (int co = co_beg; co < co_end && co < s.c_out; co += 4) run_tile(co, 0, t_len);
      } else {
        // microtile outer, co4 inner (BLIS order): one microtile's input window (cb x (tv + halo))
        // stays in L1 while the co-group's weights (cog x cb x k) stream from L2.
        for (int j0 = 0; j0 < t_len; j0 += tv)
          for (int co = co_beg; co < co_end && co < s.c_out; co += 4) run_tile(co, j0, tv);
      }
    }
  };
  if (pool) pool->parallel_for(n_tb * n_cg, body, 0,
                               conv_sched(isa, 4.0 * (double(s.c_in) * double(t_in) + double(s.c_out) * double(T))));
  else for (int64_t i = 0; i < n_tb * n_cg; ++i) body(i, 0);
}

void conv1d_ref(const float* w, const Conv1dShape& s, const float* x, int64_t ldx, int64_t t_in, float* y,
                int64_t ldy, const Prologue& pro, const Epilogue& ep) {
  const int64_t T = s.t_out(t_in);
  for (int co = 0; co < s.c_out; ++co)
    for (int64_t t = 0; t < T; ++t) {
      float acc = 0.0f;
      for (int ci = 0; ci < s.c_in; ++ci)
        for (int k = 0; k < s.k; ++k) {
          const int64_t src = t + int64_t(k) * s.dilation - s.pad_left;
          const float xv = (src >= 0 && src < t_in) ? detail::apply_prologue(x[int64_t(ci) * ldx + src], pro, ci) : 0.0f;
          acc = std::fma(w[(size_t(co) * s.c_in + ci) * s.k + k], xv, acc);
        }
      const float* res = ep.residual ? ep.residual + int64_t(co) * ep.ld_residual + t : nullptr;
      y[int64_t(co) * ldy + t] = detail::apply_epilogue(acc, ep, co, res);
    }
}

}  // namespace vc::cpu

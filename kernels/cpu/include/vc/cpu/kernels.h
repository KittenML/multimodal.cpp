// Multimodal.cpp CPU kernel library: fp32 GEMM and direct conv1d with runtime ISA dispatch.
//
// Numerics contract (X tier, fp32):
//   * Every output element is ONE fp32 fused-multiply-add chain over the reduction index in a
//     fixed order (GEMM: k = 0..K-1; conv1d: ci = 0..Cin-1 outer, tap = 0..K-1 inner), started
//     from +0.0f; then `+ bias`, then `+ residual`, then the activation. Blocking, threading and
//     ISA (scalar std::fma, AVX2 vfmadd, NEON vfma) do not change that chain, so the output is
//     bit-identical across thread counts, tile sizes, and x86-64 vs AArch64.
//   * The *_ref functions are the scalar executable spec of that chain (compiled with
//     -ffp-contract=off and explicit std::fma).
//   * Weights are packed once at load time (pack_*); activations are never copied k-fold
//     (no im2col): conv1d packs a small zero-padded input window per tile, optionally applying a
//     per-channel affine + activation prologue (AdaIN/InstanceNorm affine, LeakyReLU, Snake).
#pragma once

#include <cstddef>
#include <cstdint>
#include <memory>
#include <vector>

#include "vc/platform/cpu_features.h"
#include "vc/platform/thread_pool.h"

namespace vc::cpu {

using vc::platform::Isa;
using vc::platform::ThreadPool;

// 64-byte aligned float buffer.
struct AlignedFree { void operator()(float* p) const; };
using FloatBuf = std::unique_ptr<float[], AlignedFree>;
FloatBuf alloc_floats(size_t n);  // zero-initialised

enum class Act : int { kNone = 0, kRelu = 1, kLeakyRelu = 2 };

struct Epilogue {
  const float* bias = nullptr;      // per output column (GEMM) / per output channel (conv1d)
  const float* residual = nullptr;  // added after bias; same layout as the output
  int64_t ld_residual = 0;
  Act act = Act::kNone;
  float slope = 0.01f;              // LeakyReLU negative slope
};

// ---------------- GEMM: C[M,N] = A[M,K] * B[K,N] (+ epilogue), row-major ----------------
struct PackedB {
  int K = 0, N = 0, n_pad = 0;      // n_pad = N rounded up to the panel width nr
  int nr = 16;                      // panel width: 16 (6x16 tile, AVX2/NEON/scalar) or 12 (8x12 NEON tile)
  FloatBuf data;                    // [n_pad/nr][K][nr]
};
// B given as [K][N] row-major (ld = ldb), or with b_is_nk as [N][K] (a PyTorch Linear weight).
// The panel width follows the ISA the GEMM will run with (NEON: 12, for the 8x12 tile adopted from lane
// indic-phone; elsewhere 16). Any width gives the same output bits (one FMA chain per output).
PackedB pack_b(const float* B, int K, int N, int64_t ldb, bool b_is_nk, Isa isa = vc::platform::best_isa());
PackedB pack_b_nr(const float* B, int K, int N, int64_t ldb, bool b_is_nk, int nr);

void gemm(const float* A, int64_t lda, const PackedB& B, float* C, int64_t ldc, int M,
          const Epilogue& ep, ThreadPool* pool, Isa isa = vc::platform::best_isa());
// The same GEMM for callers that bring their own threads (e.g. a GGML custom op): participant `rank` of `nrank`
// computes its share of gemm()'s task grid; all nrank participants together write C once, with gemm()'s bits.
// Needs a 16-wide panel (pack_b on x86, or pack_b_nr(..., 16)).
void gemm_rank(const float* A, int64_t lda, const PackedB& B, float* C, int64_t ldc, int M, const Epilogue& ep,
               int rank, int nrank, Isa isa = vc::platform::best_isa());
// Scalar executable spec (same fp32 FMA chain). Unpacked B [K][N].
void gemm_ref(const float* A, int64_t lda, const float* B, int64_t ldb, float* C, int64_t ldc,
              int M, int N, int K, const Epilogue& ep);

// ---------------- conv1d (stride 1, groups 1, zero padding), NCT layout ----------------
// x: [c_in][t_in] with row stride ldx; y: [c_out][t_out] with row stride ldy.
// t_out = t_in + pad_left + pad_right - dilation*(k-1).
struct Conv1dShape {
  int c_in = 0, c_out = 0, k = 1, dilation = 1, pad_left = 0, pad_right = 0;
  int64_t t_out(int64_t t_in) const { return t_in + pad_left + pad_right - int64_t(dilation) * (k - 1); }
};
// Optional prologue applied to the input while packing it: x' = act(scale[ci] * x + shift[ci]).
// Padding zeros are inserted AFTER the prologue (PyTorch semantics: conv(pad(act(norm(x))))).
enum class PreAct : int { kNone = 0, kLeakyRelu = 1, kSnake = 2 };
struct Prologue {
  const float* scale = nullptr;  // per input channel; nullptr = 1
  const float* shift = nullptr;  // per input channel; nullptr = 0
  PreAct act = PreAct::kNone;
  float slope = 0.1f;            // LeakyReLU slope
  const float* alpha = nullptr;  // Snake alpha per input channel: x + sin(a x)^2 / a
};
// Conv algorithms (all give the same output bits):
//   0 direct, time in vector lanes: 4 co x 24 t (AVX2) / 4 co x 16 t (NEON) register tile.
//   1 implicit GEMM: 6 co x 16 t GEMM tile over an im2col panel of 16 steps kept in L1.
//   2 direct, output channels in vector lanes ("co-in-lanes"): R time steps x W channels, inputs broadcast
//     from the packed window, weights loaded as aligned vectors: AVX2 6 t x 16 co (12 accumulators; the
//     Kokoro CPU backend’s 6x16 tile), NEON 8 t x 12 co / 10 t x 8 co / 7 t x 12 co (24/20/21 accumulators;
//     the indic-phone 8x12, kokoro-phone 10x8 and mithi-phone 7x12 tiles).
enum ConvLayout : unsigned { kConvLayoutAuto = 0, kConvLayoutDirect4 = 1, kConvLayoutIgemm6 = 2, kConvLayoutCoLanes = 4,
                             kConvLayoutAll = 7 };
struct PackedConv1d {
  Conv1dShape s;
  Isa isa = Isa::kScalar;        // ISA the layouts were chosen for
  int co_pad = 0;                // c_out rounded up to 4
  FloatBuf data;                 // [co_pad/4][c_in][k][4]   (algo 0; empty if not packed)
  int co_pad6 = 0;               // c_out rounded up to 6
  FloatBuf data_g;               // [co_pad6/6][c_in*k][6]   (algo 1: W as GEMM A panels; empty if not packed)
  int cl_w = 0;                  // algo 2 channel width W (16 AVX2, 12 or 8 NEON, 8 scalar); 0 = not packed
  int co_padw = 0;               // c_out rounded up to cl_w
  FloatBuf data_cl;              // [co_padw/W][c_in][k][W]
};
// w: PyTorch Conv1d weight [c_out][c_in][k]. `layouts` = kConvLayoutAuto packs only what the automatic
// algorithm choice for this shape and ISA needs (one weight copy); tests pass kConvLayoutAll.
// cl_w = 0 picks the ISA default channel width for algo 2.
PackedConv1d pack_conv1d(const float* w, const Conv1dShape& s, unsigned layouts = kConvLayoutAuto,
                         Isa isa = vc::platform::best_isa(), int cl_w = 0);
// The algorithm conv1d() uses for this shape/ISA when Conv1dTiling::algo = -1.
int conv1d_auto_algo(const Conv1dShape& s, Isa isa);

struct Conv1dTiling {             // 0 = choose automatically
  int t_block = 0;                // output steps per task (multiple of the microtile width)
  int ci_block = 0;               // input channels per packed window
  int co_group = 0;               // output channels per task (multiple of 4)
  int order = 0;                  // 0: co4-outer/microtile-inner; 1: microtile-outer/co4-inner (BLIS)
  int algo = -1;                  // -1 auto, else 0/1/2 (see above); falls back to a packed layout if absent
  int rows = 0;                   // algo 2: time rows per register tile (0 = ISA default: AVX2 6, NEON 8 for
                                  // W=12, 10 for W=8); NEON accepts 7/8 (W=12) and 8/10/12 (W=8)
};
void conv1d(const PackedConv1d& w, const float* x, int64_t ldx, int64_t t_in, float* y, int64_t ldy,
            const Prologue& pro, const Epilogue& ep, ThreadPool* pool,
            Isa isa = vc::platform::best_isa(), Conv1dTiling tiling = {});
void conv1d_ref(const float* w, const Conv1dShape& s, const float* x, int64_t ldx, int64_t t_in,
                float* y, int64_t ldy, const Prologue& pro, const Epilogue& ep);

// FLOP counts (one FMA = 2 FLOP), for GFLOP/s reports.
inline double gemm_flop(int M, int N, int K) { return 2.0 * M * N * K; }
inline double conv1d_flop(const Conv1dShape& s, int64_t t_out) { return 2.0 * s.c_in * s.c_out * s.k * double(t_out); }

namespace detail {  // ISA entry points (one translation unit per ISA)
void gemm_tile_avx2(const float* a_packed, const float* b_panel, int kc, float* c, int64_t ldc, int mr, int nr,
                    bool accumulate, const Epilogue* ep_last, const float* bias, bool row_bias, int64_t res_off);
void gemm_tile_neon(const float* a_packed, const float* b_panel, int kc, float* c, int64_t ldc, int mr, int nr,
                    bool accumulate, const Epilogue* ep_last, const float* bias, bool row_bias, int64_t res_off);
void gemm_tile_scalar(const float* a_packed, const float* b_panel, int kc, float* c, int64_t ldc, int mr, int nr,
                    bool accumulate, const Epilogue* ep_last, const float* bias, bool row_bias, int64_t res_off);
// A read in place (row stride lda) instead of a packed micro-panel (x86 only).
void gemm_tile_avx2_rows(const float* a, int64_t lda, const float* b_panel, int kc, float* c, int64_t ldc, int mr, int nr,
                         bool accumulate, const Epilogue* ep_last, const float* bias, bool row_bias, int64_t res_off);
struct ConvTile {
  const float* xw;      // packed window, row stride tw; column 0 = output step t0 tap 0
  int64_t tw;
  const float* wp;      // packed weights for this co4 block, at ci0: [ci][k][4]
  int n_ci, k, dilation;
  float* y;             // y + co*ldy + t0
  int64_t ldy;
  int co_valid;         // 1..4
  int t_valid;          // valid output steps in this microtile run
  int t_len;            // steps to compute (multiple of the microtile width)
  bool accumulate;      // load partial sums from y
  const Epilogue* ep;   // non-null on the last ci block
  int co0;              // absolute output channel of row 0 (bias/residual index)
  int64_t t0;           // absolute output step of column 0 (residual index)
};
void conv_tile_avx2(const ConvTile& t);
void conv_tile_neon(const ConvTile& t);
void conv_tile_scalar(const ConvTile& t);
// Algo 2 (co-in-lanes) tile: output steps [0, t_len) x channels [co0, co0 + co_valid) of one W-wide block.
struct ConvTileCL {
  const float* xw;      // packed window, row stride tw; column 0 = output step t0 tap 0
  int64_t tw;
  const float* wp;      // packed weights of this W-block at ci0: [ci][k][W]
  int w;                // W (channels per block)
  int rows;             // R (time steps per register tile)
  int n_ci, k, dilation;
  float* y;             // y + co0*ldy + t0
  int64_t ldy;
  int co_valid;         // 1..W
  int t_len;            // output steps to compute and store (window must cover round_up(t_len, R) + halo)
  bool accumulate;
  const Epilogue* ep;
  int co0;
  int64_t t0;
};
void conv_tile_cl_avx2(const ConvTileCL& t);
void conv_tile_cl_neon(const ConvTileCL& t);
void conv_tile_cl_scalar(const ConvTileCL& t);
// NEON 8x12 GEMM tile: a = [kc][8] packed A, b = [kc][12] B panel.
void gemm_tile_neon_8x12(const float* a_packed, const float* b_panel, int kc, float* c, int64_t ldc, int mr, int nr,
                         bool accumulate, const Epilogue* ep_last, const float* bias, const float* res, int64_t ldr);
}  // namespace detail

}  // namespace vc::cpu

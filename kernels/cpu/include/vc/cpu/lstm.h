// Multimodal.cpp CPU LSTM (used by Kokoro/Mithi predictor and text-encoder bi-LSTMs,
// Indic RNNT predictor). PyTorch nn.LSTM semantics, batch 1, gate order i, f, g, o.
//
// Requires hidden % 16 == 0 (Kokoro/Mithi 256, Indic RNNT 640). Structure:
//   1. Hoisted input projection: G = X * W_ih^T + b_ih for ALL time steps in one GEMM (compute-bound,
//      runs at GEMM speed) instead of T small matrix-vector products.
//   2. Recurrence: hidden units are partitioned across threads; each thread keeps its slice of W_hh
//      (4 gate rows per unit) packed in its own L2 (W_hh is 1 MiB fp32 at H=256: it does not fit one
//      Zen 2 L2 of 512 KiB, but 1/3 of it does), computes its units' gates, cell and hidden state, then
//      meets the others at one spin barrier per step. Forward and backward directions of a bi-LSTM run
//      on disjoint thread groups at the same time.
// Numerics: per gate row, rec = fp32 FMA chain over k (h index ascending) from 0; then
//   gate = G[t][row] + (rec + b_hh[row]); i,f,o = sigmoid_f32, g = tanh_f32 (vc/numerics/portable_math.h);
//   c = f*c + i*g (mul, mul, add); h = o * tanh_f32(c). Thread count and ISA never change the bits;
//   lstm_ref is the scalar executable spec.
#pragma once

#include <cstdint>

#include "vc/cpu/kernels.h"

namespace vc::cpu {

struct LstmWeights {             // one direction, PyTorch layouts
  int input = 0, hidden = 0;
  const float* w_ih = nullptr;   // [4H][input]
  const float* w_hh = nullptr;   // [4H][H]
  const float* b_ih = nullptr;   // [4H] or null
  const float* b_hh = nullptr;   // [4H] or null
};

struct PackedLstm {
  int input = 0, hidden = 0;
  PackedB w_ih;                  // GEMM-packed input weights (N = 4H)
  FloatBuf w_hh_rows;            // [H/16 groups][H][64]: lane q*16+u = gate q of unit 16g+u (one stream per group)
  FloatBuf b_ih, b_hh;           // [4H] (zeros when absent)
};
PackedLstm pack_lstm(const LstmWeights& w);

// x: [T][input] (row stride ldx). y: [T][H] (row stride ldy; for a bi-LSTM pass y + H with ldy = 2H for
// the backward half). reverse = process t = T-1 .. 0 (backward direction). h0/c0 may be null (zeros).
// `threads` <= pool size workers take part (0 = all).
void lstm(const PackedLstm& w, const float* x, int64_t ldx, int T, float* y, int64_t ldy, bool reverse,
          const float* h0, const float* c0, ThreadPool* pool, int threads = 0, Isa isa = vc::platform::best_isa());
// Both directions at once on two halves of the pool: y = [T][2H] (forward | backward).
void bilstm(const PackedLstm& fwd, const PackedLstm& bwd, const float* x, int64_t ldx, int T, float* y,
            ThreadPool* pool, Isa isa = vc::platform::best_isa());

void lstm_ref(const LstmWeights& w, const float* x, int64_t ldx, int T, float* y, int64_t ldy, bool reverse,
              const float* h0, const float* c0);

}  // namespace vc::cpu

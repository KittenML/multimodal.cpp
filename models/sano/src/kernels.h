// SPDX-License-Identifier: Apache-2.0
// Sano CPU kernels: direct (no im2col) dilated conv1d and polyphase ConvTranspose1d
// with fused epilogues, AVX2+FMA, fp32.
//
// Numerics contract (plan Option B): every output sample is accumulated as
//   acc = 0; for ci ascending: for tap k ascending: acc = fma(w[co][ci][k], x[ci][t + k*d - pad], acc)
//   y = acc + bias  (then the epilogue chain, in the reference's op order)
// The order does not depend on tile boundaries, thread count or batch, so the
// output bytes are tile-, thread- and batch-invariant.
#pragma once
#include <cstddef>
#include <cstdint>
#include <memory>
#include <vector>

namespace sano::k {

// Activation layout: C rows, time contiguous. Each row has kMargin zero floats
// on both sides (conv "same" padding and block tails read them; nothing writes them).
constexpr int kMargin = 64;

struct Act {
    float * base = nullptr;
    int C = 0;
    int T = 0;
    size_t S = 0;  // row stride in floats
    ptrdiff_t off = 0;  // global time index of local column 0 (0 for full-length tensors; >0 for tile windows)
    float * row(int c) const { return base + (ptrdiff_t(size_t(c) * S) + kMargin - off); }
};
// A window over global times [t_begin, t_begin + len) with kMargin zero-able columns on both sides,
// backed by `mem` (C * stride_for(len) floats). Margins are NOT zeroed (callers zero what conv reads).
Act make_window(float * mem, int C, int t_begin, int len);

// 64-byte aligned float storage.
struct Buf {
    float * p = nullptr;
    size_t n = 0;
    Buf() = default;
    explicit Buf(size_t count);
    ~Buf();
    Buf(const Buf &) = delete;
    Buf & operator=(const Buf &) = delete;
    Buf(Buf && o) noexcept : p(o.p), n(o.n) { o.p = nullptr; o.n = 0; }
    Buf & operator=(Buf && o) noexcept;
};

// Row stride for T samples (rounded up to a multiple of 16 floats).
inline size_t stride_for(int T) { return (size_t(T) + 2 * kMargin + 15) / 16 * 16; }
// Make an Act view over storage `mem` (must hold C*stride_for(T) floats). Zeroes margins.
Act make_act(float * mem, int C, int T);
// Zero the whole buffer (margins included).
void zero_act(const Act & a);

// Conv weights packed for the 4(co) x 24(t) microkernel: [co/4][ci][k][4].
struct ConvW {
    int cout = 0, cin = 0, k = 0, cout_pad = 0;
    std::vector<float> wp;    // packed weights (cout_pad/4 * cin * k * 4)
    std::vector<float> bias;  // cout_pad (zero padded)
#if defined(__APPLE__) && defined(__aarch64__)
    std::vector<float> wp_sme;  // [co/16][ci][k][16], empty when SME is unavailable
#endif
};
// From torch Conv1d layout w[co][ci][k].
ConvW pack_conv(const float * w, const float * b, int cout, int cin, int k);
// Polyphase ConvTranspose1d (torch weight w[ci][co][K], stride S, K = 2*S):
// phase r is a 2-tap conv over the input with taps {x[q-1] * w[..][r+S], x[q] * w[..][r]}.
std::vector<ConvW> pack_convt_phases(const float * w, const float * b, int cin, int cout, int K, int stride);

// Epilogue chain applied to y = acc + bias, in this order:
//   silu          : y = y / (1 + exp(-y))                      (front-stage conv1)
//   scale         : y = y * scale                              (front-stage conv2)
//   residual      : y = residual + y                           (front conv2; bank conv1/conv2)
//   out           : store y
//   out_lrelu     : store lrelu(y, slope)
//   sum_mode 1    : sum = y
//   sum_mode 2    : sum = sum + y
//   sum_mode 3    : f = (sum + y) * (1/3);  out_lrelu <- lrelu(f, slope)  (out/out_lrelu above unused)
//   tanh_out      : store tanh(y) into a plain float array (post conv, Cout=1)
struct Epi {
    bool silu = false;
    bool has_scale = false;
    float scale = 1.0f;
    const Act * residual = nullptr;
    const Act * out = nullptr;
    const Act * out_lrelu = nullptr;
    float slope = 0.1f;
    int sum_mode = 0;
    const Act * sum = nullptr;
    float * tanh_out = nullptr;
};

// out[co][t] for t in [t0, t1): direct conv with dilation d and padding pad
// (output length == input length for "same" convs).
void conv1d(const Act & in, const ConvW & w, int d, int pad, int t0, int t1, const Epi & e);

// Polyphase ConvTranspose1d, input-rate positions q in [q0, q1) of [0, Tin],
// writes out[co][q*S + r - P] for valid output t in [0, S*Tin): x and lrelu(x, slope).
// Tout: global output length (outputs outside [0, Tout) are not written).
void convt(const Act & in, const std::vector<ConvW> & phases, int stride, int padding, int q0, int q1, int Tout,
           const Act & out, const Act & out_lrelu, float slope);

// Microbenchmark hook: GFLOP/s of one conv on random data (single thread).
double bench_conv(int cin, int cout, int k, int d, int T, int reps);

}  // namespace sano::k

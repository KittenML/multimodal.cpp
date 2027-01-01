// SPDX-License-Identifier: Apache-2.0
// Sano CPU kernels (AVX2 + FMA). See kernels.h for the numerics contract.
#include "kernels.h"

#include <immintrin.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <new>
#include <random>
#include <stdexcept>

namespace sano::k {

Buf::Buf(size_t count) : n(count) {
    const size_t bytes = (count * sizeof(float) + 63) / 64 * 64;
    p = static_cast<float *>(::operator new(bytes ? bytes : 64, std::align_val_t{64}));
}
Buf::~Buf() { ::operator delete(p, std::align_val_t{64}); }
Buf & Buf::operator=(Buf && o) noexcept {
    if (this != &o) {
        ::operator delete(p, std::align_val_t{64});
        p = o.p; n = o.n;
        o.p = nullptr; o.n = 0;
    }
    return *this;
}

Act make_act(float * mem, int C, int T) {
    Act a;
    a.base = mem;
    a.C = C;
    a.T = T;
    a.S = stride_for(T);
    for (int c = 0; c < C; ++c) {
        float * r = mem + size_t(c) * a.S;
        std::memset(r, 0, sizeof(float) * kMargin);
        std::memset(r + kMargin + T, 0, sizeof(float) * (a.S - kMargin - size_t(T)));
    }
    return a;
}

Act make_window(float * mem, int C, int t_begin, int len) {
    Act a;
    a.base = mem;
    a.C = C;
    a.T = len;
    a.S = stride_for(len);
    a.off = t_begin;
    return a;
}

void zero_act(const Act & a) { std::memset(a.base, 0, sizeof(float) * a.S * size_t(a.C)); }

ConvW pack_conv(const float * w, const float * b, int cout, int cin, int k) {
    ConvW p;
    p.cout = cout;
    p.cin = cin;
    p.k = k;
    p.cout_pad = (cout + 3) / 4 * 4;
    p.wp.assign(size_t(p.cout_pad) * cin * k, 0.0f);
    p.bias.assign(size_t(p.cout_pad), 0.0f);
    for (int co = 0; co < cout; ++co) {
        p.bias[co] = b ? b[co] : 0.0f;
        const int cb = co / 4, j = co % 4;
        for (int ci = 0; ci < cin; ++ci)
            for (int kk = 0; kk < k; ++kk)
                p.wp[((size_t(cb) * cin + ci) * k + kk) * 4 + j] = w[(size_t(co) * cin + ci) * k + kk];
    }
    return p;
}

std::vector<ConvW> pack_convt_phases(const float * w, const float * b, int cin, int cout, int K, int stride) {
    if (K != 2 * stride) throw std::runtime_error("polyphase ConvT expects kernel == 2*stride");
    std::vector<ConvW> phases;
    std::vector<float> tmp(size_t(cout) * cin * 2);
    for (int r = 0; r < stride; ++r) {
        for (int co = 0; co < cout; ++co)
            for (int ci = 0; ci < cin; ++ci) {
                // tap 0 reads x[q-1] (kernel index r + stride), tap 1 reads x[q] (kernel index r)
                tmp[(size_t(co) * cin + ci) * 2 + 0] = w[(size_t(ci) * cout + co) * K + r + stride];
                tmp[(size_t(co) * cin + ci) * 2 + 1] = w[(size_t(ci) * cout + co) * K + r];
            }
        phases.push_back(pack_conv(tmp.data(), b, cout, cin, 2));
    }
    return phases;
}

namespace {

// 4 output channels x 24 time samples, accumulated over (ci, k) in order.
// 12 accumulators + 3 inputs + 1 broadcast weight = 16 ymm registers.
template <int K>
inline void mk4x24(const float * __restrict x, size_t S, int cin, int d, const float * __restrict w,
                   float * __restrict o) {
    __m256 a00 = _mm256_setzero_ps(), a01 = _mm256_setzero_ps(), a02 = _mm256_setzero_ps();
    __m256 a10 = _mm256_setzero_ps(), a11 = _mm256_setzero_ps(), a12 = _mm256_setzero_ps();
    __m256 a20 = _mm256_setzero_ps(), a21 = _mm256_setzero_ps(), a22 = _mm256_setzero_ps();
    __m256 a30 = _mm256_setzero_ps(), a31 = _mm256_setzero_ps(), a32 = _mm256_setzero_ps();
    for (int ci = 0; ci < cin; ++ci, x += S) {
#pragma GCC unroll 8
        for (int kk = 0; kk < K; ++kk) {
            const float * p = x + kk * d;
            const __m256 x0 = _mm256_loadu_ps(p);
            const __m256 x1 = _mm256_loadu_ps(p + 8);
            const __m256 x2 = _mm256_loadu_ps(p + 16);
            __m256 wv = _mm256_broadcast_ss(w + 0);
            a00 = _mm256_fmadd_ps(wv, x0, a00);
            a01 = _mm256_fmadd_ps(wv, x1, a01);
            a02 = _mm256_fmadd_ps(wv, x2, a02);
            wv = _mm256_broadcast_ss(w + 1);
            a10 = _mm256_fmadd_ps(wv, x0, a10);
            a11 = _mm256_fmadd_ps(wv, x1, a11);
            a12 = _mm256_fmadd_ps(wv, x2, a12);
            wv = _mm256_broadcast_ss(w + 2);
            a20 = _mm256_fmadd_ps(wv, x0, a20);
            a21 = _mm256_fmadd_ps(wv, x1, a21);
            a22 = _mm256_fmadd_ps(wv, x2, a22);
            wv = _mm256_broadcast_ss(w + 3);
            a30 = _mm256_fmadd_ps(wv, x0, a30);
            a31 = _mm256_fmadd_ps(wv, x1, a31);
            a32 = _mm256_fmadd_ps(wv, x2, a32);
            w += 4;
        }
    }
    _mm256_store_ps(o + 0, a00); _mm256_store_ps(o + 8, a01); _mm256_store_ps(o + 16, a02);
    _mm256_store_ps(o + 24, a10); _mm256_store_ps(o + 32, a11); _mm256_store_ps(o + 40, a12);
    _mm256_store_ps(o + 48, a20); _mm256_store_ps(o + 56, a21); _mm256_store_ps(o + 64, a22);
    _mm256_store_ps(o + 72, a30); _mm256_store_ps(o + 80, a31); _mm256_store_ps(o + 88, a32);
}

using MkFn = void (*)(const float *, size_t, int, int, const float *, float *);

MkFn pick(int k) {
    switch (k) {
        case 1: return mk4x24<1>;
        case 2: return mk4x24<2>;
        case 3: return mk4x24<3>;
        case 5: return mk4x24<5>;
        case 7: return mk4x24<7>;
        case 9: return mk4x24<9>;
        default: throw std::runtime_error("unsupported conv kernel size");
    }
}

inline float lrelu_s(float y, float s) {
    const float m = y * s;
    return y > m ? y : m;
}
inline __m256 lrelu_v(__m256 y, __m256 s) { return _mm256_max_ps(y, _mm256_mul_ps(y, s)); }

// Scalar epilogue for one element (tails and Cout=1 paths), same op order as the vector path.
inline void epi_scalar(float y, int co, int t, const Epi & e) {
    if (e.silu) y = y / (1.0f + std::exp(-y));
    if (e.has_scale) y = y * e.scale;
    if (e.residual) y = e.residual->row(co)[t] + y;
    if (e.out) e.out->row(co)[t] = y;
    if (e.sum_mode == 0) {
        if (e.out_lrelu) e.out_lrelu->row(co)[t] = lrelu_s(y, e.slope);
    } else if (e.sum_mode == 1) {
        e.sum->row(co)[t] = y;
        if (e.out_lrelu) e.out_lrelu->row(co)[t] = lrelu_s(y, e.slope);
    } else if (e.sum_mode == 2) {
        float * s = e.sum->row(co) + t;
        *s = *s + y;
    } else {
        const float f = (e.sum->row(co)[t] + y) * (1.0f / 3.0f);
        e.out_lrelu->row(co)[t] = lrelu_s(f, e.slope);
    }
    if (e.tanh_out && co == 0) e.tanh_out[t] = std::tanh(y);
}

inline void epilogue(const float * o, int cb, int t, int n, const ConvW & w, const Epi & e) {
    const bool vec = n == 24 && !e.silu && !e.tanh_out;
    const __m256 vs = _mm256_set1_ps(e.slope);
    const __m256 vscale = _mm256_set1_ps(e.scale);
    const __m256 vthird = _mm256_set1_ps(1.0f / 3.0f);
    for (int j = 0; j < 4; ++j) {
        const int co = cb * 4 + j;
        if (co >= w.cout) break;
        const float bias = w.bias[co];
        const float * oj = o + j * 24;
        if (!vec) {
            for (int i = 0; i < n; ++i) epi_scalar(oj[i] + bias, co, t + i, e);
            continue;
        }
        const __m256 vb = _mm256_set1_ps(bias);
        for (int v = 0; v < 3; ++v) {
            const int tt = t + v * 8;
            __m256 y = _mm256_add_ps(_mm256_load_ps(oj + v * 8), vb);
            if (e.has_scale) y = _mm256_mul_ps(y, vscale);
            if (e.residual) y = _mm256_add_ps(_mm256_loadu_ps(e.residual->row(co) + tt), y);
            if (e.out) _mm256_storeu_ps(e.out->row(co) + tt, y);
            if (e.sum_mode == 0) {
                if (e.out_lrelu) _mm256_storeu_ps(e.out_lrelu->row(co) + tt, lrelu_v(y, vs));
            } else if (e.sum_mode == 1) {
                _mm256_storeu_ps(e.sum->row(co) + tt, y);
                if (e.out_lrelu) _mm256_storeu_ps(e.out_lrelu->row(co) + tt, lrelu_v(y, vs));
            } else if (e.sum_mode == 2) {
                float * s = e.sum->row(co) + tt;
                _mm256_storeu_ps(s, _mm256_add_ps(_mm256_loadu_ps(s), y));
            } else {
                const __m256 f = _mm256_mul_ps(_mm256_add_ps(_mm256_loadu_ps(e.sum->row(co) + tt), y), vthird);
                _mm256_storeu_ps(e.out_lrelu->row(co) + tt, lrelu_v(f, vs));
            }
        }
    }
}

int sub_tile(int cin, int k, int d) {
    (void)k; (void)d;
    // keep the input window of one sub-tile around 32-48 KB
    const int ts = (12 * 1024) / std::max(1, cin);
    return std::max(24, std::min(384, ts / 24 * 24));
}

}  // namespace

void conv1d(const Act & in, const ConvW & w, int d, int pad, int t0, int t1, const Epi & e) {
    if (in.C != w.cin) throw std::runtime_error("conv1d: channel mismatch");
    alignas(32) float o[4 * 24];
    const MkFn mk = pick(w.k);
    const int ncb = w.cout_pad / 4;
    const size_t wblk = size_t(w.cin) * w.k * 4;
    const int TS = sub_tile(w.cin, w.k, d);
    for (int ts = t0; ts < t1; ts += TS) {
        const int te = std::min(t1, ts + TS);
        for (int cb = 0; cb < ncb; ++cb) {
            const float * wpb = w.wp.data() + cb * wblk;
            for (int t = ts; t < te; t += 24) {
                mk(in.row(0) + t - pad, in.S, w.cin, d, wpb, o);
                epilogue(o, cb, t, std::min(24, te - t), w, e);
            }
        }
    }
}

void convt(const Act & in, const std::vector<ConvW> & phases, int stride, int padding, int q0, int q1, int Tout,
           const Act & out, const Act & out_lrelu, float slope) {
    // For each (4-channel block, 24 input positions): run all `stride` phase kernels, then transpose the
    // [phase][q] results into contiguous output time [q*stride + r - padding] and store x and lrelu(x)
    // with full vectors. Same per-output arithmetic as the scatter version (acc + bias), so same bytes.
    alignas(32) float o[16][4 * 24];      // [phase][co j][q]
    alignas(32) float tb[4][24 * 16 + 8];  // [co j][i*stride + r]
    const ConvW & w0 = phases[0];
    const int ncb = w0.cout_pad / 4;
    const size_t wblk = size_t(w0.cin) * 2 * 4;
    const __m256 vs = _mm256_set1_ps(slope);
    for (int cb = 0; cb < ncb; ++cb) {
        for (int q = q0; q < q1; q += 24) {
            const int n = std::min(24, q1 - q);
            for (int r = 0; r < stride; ++r)
                mk4x24<2>(in.row(0) + q - 1, in.S, w0.cin, 1, phases[size_t(r)].wp.data() + cb * wblk, o[r]);
            const int base = q * stride - padding;  // output time of (i=0, r=0)
            const int len = n * stride;
            for (int j = 0; j < 4; ++j) {
                const int co = cb * 4 + j;
                if (co >= w0.cout) break;
                const float bias = w0.bias[size_t(co)];
                float * t = tb[j];
                for (int i = 0; i < n; ++i)
                    for (int r = 0; r < stride; ++r) t[i * stride + r] = o[r][j * 24 + i] + bias;
                float * xo = out.row(co);
                float * lo = out_lrelu.row(co);
                int a = 0, b = len;
                if (base + a < 0) a = -base;
                if (base + b > Tout) b = Tout - base;
                int u = a;
                for (; u + 8 <= b; u += 8) {
                    const __m256 y = _mm256_loadu_ps(t + u);
                    _mm256_storeu_ps(xo + base + u, y);
                    _mm256_storeu_ps(lo + base + u, lrelu_v(y, vs));
                }
                for (; u < b; ++u) {
                    xo[base + u] = t[u];
                    lo[base + u] = lrelu_s(t[u], slope);
                }
            }
        }
    }
}

double bench_conv(int cin, int cout, int k, int d, int T, int reps) {
    std::mt19937 rng(1);
    std::uniform_real_distribution<float> u(-1.0f, 1.0f);
    std::vector<float> w(static_cast<size_t>(cout) * cin * k), b(static_cast<size_t>(cout));
    for (auto & v : w) v = u(rng) * 0.1f;
    for (auto & v : b) v = u(rng);
    ConvW pw = pack_conv(w.data(), b.data(), cout, cin, k);
    Buf bi(size_t(cin) * stride_for(T)), bo(size_t(cout) * stride_for(T)), br(size_t(cout) * stride_for(T)),
        bl(size_t(cout) * stride_for(T));
    Act ai = make_act(bi.p, cin, T), ao = make_act(bo.p, cout, T), ar = make_act(br.p, cout, T),
        al = make_act(bl.p, cout, T);
    for (int c = 0; c < cin; ++c)
        for (int t = 0; t < T; ++t) ai.row(c)[t] = u(rng);
    for (int c = 0; c < cout; ++c)
        for (int t = 0; t < T; ++t) ar.row(c)[t] = u(rng);
    Epi e;
    e.residual = &ar;
    e.out = &ao;
    e.out_lrelu = &al;
    const int pad = d * (k / 2);
    conv1d(ai, pw, d, pad, 0, T, e);
    const auto t0 = std::chrono::steady_clock::now();
    for (int i = 0; i < reps; ++i) conv1d(ai, pw, d, pad, 0, T, e);
    const double s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    return 2.0 * cin * cout * k * double(T) * reps / s / 1e9;
}

}  // namespace sano::k

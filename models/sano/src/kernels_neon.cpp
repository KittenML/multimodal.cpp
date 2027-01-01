// SPDX-License-Identifier: Apache-2.0
// Sano CPU kernels, AArch64 NEON. Same interface and numerics contract as the AVX2
// kernels.cpp (see kernels.h): every output is acc = fma chain over (ci ascending, tap ascending), then
// + bias, then the epilogue chain in the reference op order. vfmaq_laneq_f32(acc, x, w4, j) is a single
// rounding of acc + x * w4[j], the same operation as AVX2's _mm256_fmadd_ps(w, x, acc), so the conv
// bytes match the x86 build exactly. Only libm calls (exp in SiLU, tanh in post) can differ across
// C libraries (glibc vs bionic).
//
// Microkernel: 4 output channels x 24 time steps = 24 q-register accumulators, 6 input vectors and one
// weight vector (the 4 channel weights of one (ci, tap)) = 31 of the 32 NEON registers. Per (ci, tap):
// 7 loads, 24 FMAs. The 24-step tile keeps every tiling decision identical to the AVX2 path.
// This translation unit replaces kernels.cpp on aarch64 builds (CMake picks one of the two).
#include "kernels.h"

#include <arm_neon.h>

#if defined(SANO_USE_APPLE_SME)
#include <arm_sme.h>
#include <arm_sve.h>
#include <sys/sysctl.h>
#endif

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
    // posix_memalign, not std::aligned_alloc: bionic has aligned_alloc only from API 28 and the Multimodal.cpp
    // android-arm64 preset targets API 24.
    void * mem = nullptr;
    if (::posix_memalign(&mem, 64, bytes ? bytes : 64) != 0 || !mem) throw std::bad_alloc();
    p = static_cast<float *>(mem);
}
Buf::~Buf() { std::free(p); }
Buf & Buf::operator=(Buf && o) noexcept {
    if (this != &o) {
        std::free(p);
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

#if defined(SANO_USE_APPLE_SME)
namespace {

__arm_locally_streaming __attribute__((target("sme"), noinline))
int streaming_fp32_lanes() { return static_cast<int>(svcntw()); }

bool has_sme16() {
    static const bool available = [] {
        int sme = 0;
        size_t length = sizeof(sme);
        return sysctlbyname("hw.optional.arm.FEAT_SME", &sme, &length, nullptr, 0) == 0 && sme == 1 &&
               streaming_fp32_lanes() == 16;
    }();
    return available;
}

}  // namespace
#endif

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
#if defined(SANO_USE_APPLE_SME)
    if (cout >= 16 && (k == 3 || k == 5 || k == 7) && has_sme16()) {
        p.wp_sme.resize(size_t((cout + 15) / 16) * cin * k * 16);
        for (int co = 0; co < cout; ++co)
            for (int ci = 0; ci < cin; ++ci)
                for (int tap = 0; tap < k; ++tap)
                    p.wp_sme[((size_t(co / 16) * cin + ci) * k + tap) * 16 + co % 16] =
                        w[(size_t(co) * cin + ci) * k + tap];
    }
#endif
    return p;
}

std::vector<ConvW> pack_convt_phases(const float * w, const float * b, int cin, int cout, int K, int stride) {
    if (K != 2 * stride) throw std::runtime_error("polyphase ConvT expects kernel == 2*stride");
    std::vector<ConvW> phases;
    std::vector<float> tmp(size_t(cout) * cin * 2);
    for (int r = 0; r < stride; ++r) {
        for (int co = 0; co < cout; ++co)
            for (int ci = 0; ci < cin; ++ci) {
                tmp[(size_t(co) * cin + ci) * 2 + 0] = w[(size_t(ci) * cout + co) * K + r + stride];
                tmp[(size_t(co) * cin + ci) * 2 + 1] = w[(size_t(ci) * cout + co) * K + r];
            }
        phases.push_back(pack_conv(tmp.data(), b, cout, cin, 2));
    }
    return phases;
}

namespace {

#define SANO_FMA_ROW(J)                                   \
    a##J##0 = vfmaq_laneq_f32(a##J##0, x0, wv, J);         \
    a##J##1 = vfmaq_laneq_f32(a##J##1, x1, wv, J);         \
    a##J##2 = vfmaq_laneq_f32(a##J##2, x2, wv, J);         \
    a##J##3 = vfmaq_laneq_f32(a##J##3, x3, wv, J);         \
    a##J##4 = vfmaq_laneq_f32(a##J##4, x4, wv, J);         \
    a##J##5 = vfmaq_laneq_f32(a##J##5, x5, wv, J);
#define SANO_STORE_ROW(J)                                 \
    vst1q_f32(o + J * 24 + 0, a##J##0);                    \
    vst1q_f32(o + J * 24 + 4, a##J##1);                    \
    vst1q_f32(o + J * 24 + 8, a##J##2);                    \
    vst1q_f32(o + J * 24 + 12, a##J##3);                   \
    vst1q_f32(o + J * 24 + 16, a##J##4);                   \
    vst1q_f32(o + J * 24 + 20, a##J##5);

// 4 output channels x 24 time samples, accumulated over (ci, k) in order.
template <int K>
inline void mk4x24(const float * __restrict x, size_t S, int cin, int d, const float * __restrict w,
                   float * __restrict o) {
    const float32x4_t z = vdupq_n_f32(0.0f);
    float32x4_t a00 = z, a01 = z, a02 = z, a03 = z, a04 = z, a05 = z;
    float32x4_t a10 = z, a11 = z, a12 = z, a13 = z, a14 = z, a15 = z;
    float32x4_t a20 = z, a21 = z, a22 = z, a23 = z, a24 = z, a25 = z;
    float32x4_t a30 = z, a31 = z, a32 = z, a33 = z, a34 = z, a35 = z;
    for (int ci = 0; ci < cin; ++ci, x += S) {
#pragma clang loop unroll(full)
        for (int kk = 0; kk < K; ++kk) {
            const float * p = x + kk * d;
            const float32x4_t x0 = vld1q_f32(p);
            const float32x4_t x1 = vld1q_f32(p + 4);
            const float32x4_t x2 = vld1q_f32(p + 8);
            const float32x4_t x3 = vld1q_f32(p + 12);
            const float32x4_t x4 = vld1q_f32(p + 16);
            const float32x4_t x5 = vld1q_f32(p + 20);
            const float32x4_t wv = vld1q_f32(w);
            SANO_FMA_ROW(0)
            SANO_FMA_ROW(1)
            SANO_FMA_ROW(2)
            SANO_FMA_ROW(3)
            w += 4;
        }
    }
    SANO_STORE_ROW(0)
    SANO_STORE_ROW(1)
    SANO_STORE_ROW(2)
    SANO_STORE_ROW(3)
}
#undef SANO_FMA_ROW
#undef SANO_STORE_ROW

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
// max(y, y*s): for finite inputs identical to the scalar select and to AVX2 _mm256_max_ps.
inline float32x4_t lrelu_v(float32x4_t y, float32x4_t s) { return vmaxq_f32(y, vmulq_f32(y, s)); }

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
    const float32x4_t vs = vdupq_n_f32(e.slope);
    const float32x4_t vscale = vdupq_n_f32(e.scale);
    const float32x4_t vthird = vdupq_n_f32(1.0f / 3.0f);
    for (int j = 0; j < 4; ++j) {
        const int co = cb * 4 + j;
        if (co >= w.cout) break;
        const float bias = w.bias[co];
        const float * oj = o + j * 24;
        if (!vec) {
            for (int i = 0; i < n; ++i) epi_scalar(oj[i] + bias, co, t + i, e);
            continue;
        }
        const float32x4_t vb = vdupq_n_f32(bias);
        float * res = e.residual ? e.residual->row(co) + t : nullptr;
        float * out = e.out ? e.out->row(co) + t : nullptr;
        float * outl = e.out_lrelu ? e.out_lrelu->row(co) + t : nullptr;
        float * sum = e.sum ? e.sum->row(co) + t : nullptr;
        for (int v = 0; v < 6; ++v) {
            const int u = v * 4;
            float32x4_t y = vaddq_f32(vld1q_f32(oj + u), vb);
            if (e.has_scale) y = vmulq_f32(y, vscale);
            if (res) y = vaddq_f32(vld1q_f32(res + u), y);
            if (out) vst1q_f32(out + u, y);
            if (e.sum_mode == 0) {
                if (outl) vst1q_f32(outl + u, lrelu_v(y, vs));
            } else if (e.sum_mode == 1) {
                vst1q_f32(sum + u, y);
                if (outl) vst1q_f32(outl + u, lrelu_v(y, vs));
            } else if (e.sum_mode == 2) {
                vst1q_f32(sum + u, vaddq_f32(vld1q_f32(sum + u), y));
            } else {
                const float32x4_t f = vmulq_f32(vaddq_f32(vld1q_f32(sum + u), y), vthird);
                vst1q_f32(outl + u, lrelu_v(f, vs));
            }
        }
    }
}

int sub_tile(int cin, int k, int d) {
    (void)k; (void)d;
    // keep the input window of one sub-tile around 32-48 KB (same rule as the AVX2 path)
    const int ts = (12 * 1024) / std::max(1, cin);
    return std::max(24, std::min(384, ts / 24 * 24));
}

#if defined(SANO_USE_APPLE_SME)
// Consume the ZA row in streaming mode so the dot product does not round-trip through a scratch tile.
__attribute__((target("sme"), always_inline))
inline void sme_epilogue(svfloat32_t y, svbool_t active, const ConvW & w, const Epi & e, int co, int t)
    __arm_streaming {
    y = svadd_n_f32_x(active, y, w.bias[co]);
    if (e.has_scale) y = svmul_n_f32_x(active, y, e.scale);
    if (e.residual) y = svadd_f32_x(active, svld1(active, e.residual->row(co) + t), y);
    if (e.out) svst1(active, e.out->row(co) + t, y);
    if (e.sum_mode == 2) {
        float * sum = e.sum->row(co) + t;
        svst1(active, sum, svadd_f32_x(active, svld1(active, sum), y));
        return;
    }
    if (e.sum_mode == 1) svst1(active, e.sum->row(co) + t, y);
    if (e.sum_mode == 3)
        y = svmul_n_f32_x(active, svadd_f32_x(active, svld1(active, e.sum->row(co) + t), y), 1.0f / 3.0f);
    if (e.out_lrelu) {
        const auto scaled = svmul_n_f32_x(active, y, e.slope);
        svst1(active, e.out_lrelu->row(co) + t, svmax_f32_x(active, y, scaled));
    }
}

// Each outer product performs the same FP32 FMA as NEON. Adding one outer product per
// (input channel, tap) preserves the accumulation order for every output sample.
template <bool SecondTile>
__arm_new("za") __arm_locally_streaming __attribute__((target("sme"), noinline))
void mk16x32_sme(const float * x, size_t stride, int cin, int taps, int dilation, const float * w,
                int channels, int samples, const ConvW & conv, const Epi & epi, int co, int t) {
    const auto rows = svwhilelt_b32(uint64_t(0), uint64_t(channels));
    const auto first = svwhilelt_b32(uint64_t(0), uint64_t(samples));
    const auto last = svwhilelt_b32(uint64_t(16), uint64_t(samples));
    svzero_za();
    for (int ci = 0; ci < cin; ++ci) {
        const float * channel_input = x + size_t(ci) * stride;
        for (int tap = 0; tap < taps; ++tap, w += 16) {
            const float * input = channel_input + tap * dilation;
            const auto coefficients = svld1(rows, w);
            svmopa_za32_f32_m(0, rows, first, coefficients, svld1(first, input));
            if constexpr (SecondTile)
                svmopa_za32_f32_m(1, rows, last, coefficients, svld1(last, input + 16));
        }
    }
    const auto zero = svdup_f32(0.0f);
    for (int row = 0; row < channels; ++row) {
        sme_epilogue(svread_hor_za32_f32_m(zero, first, 0, uint32_t(row)), first, conv, epi, co + row, t);
        if constexpr (SecondTile)
            sme_epilogue(svread_hor_za32_f32_m(zero, last, 1, uint32_t(row)), last, conv, epi, co + row, t + 16);
    }
}

void conv1d_sme(const Act & in, const ConvW & w, int d, int pad, int t0, int t1, const Epi & e) {
    // Two 16-lane ZA slices cover 32 times without a partial predicate in the steady state.
    constexpr int times_per_tile = 32;
    const size_t weight_block = size_t(w.cin) * w.k * 16;
    const int step = std::max(times_per_tile, sub_tile(w.cin, w.k, d) / times_per_tile * times_per_tile);
    for (int ts = t0; ts < t1; ts += step) {
        const int te = std::min(t1, ts + step);
        for (int co = 0; co < w.cout; co += 16) {
            const float * weights = w.wp_sme.data() + size_t(co / 16) * weight_block;
            const int channels = std::min(16, w.cout - co);
            for (int t = ts; t < te; t += times_per_tile) {
                const int samples = std::min(times_per_tile, te - t);
                const auto kernel = samples > 16 ? mk16x32_sme<true> : mk16x32_sme<false>;
                kernel(in.row(0) + t - pad, in.S, w.cin, w.k, d, weights, channels, samples, w, e, co, t);
            }
        }
    }
}
#endif

}  // namespace

void conv1d(const Act & in, const ConvW & w, int d, int pad, int t0, int t1, const Epi & e) {
    if (in.C != w.cin) throw std::runtime_error("conv1d: channel mismatch");
#if defined(SANO_USE_APPLE_SME)
    if (!w.wp_sme.empty() && !e.silu && !e.tanh_out) {
        conv1d_sme(in, w, d, pad, t0, t1, e);
        return;
    }
#endif
    alignas(64) float o[4 * 24];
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
    alignas(64) float o[16][4 * 24];      // [phase][co j][q]
    alignas(64) float tb[4][24 * 16 + 8];  // [co j][i*stride + r]
    const ConvW & w0 = phases[0];
    const int ncb = w0.cout_pad / 4;
    const size_t wblk = size_t(w0.cin) * 2 * 4;
    const float32x4_t vs = vdupq_n_f32(slope);
    for (int cb = 0; cb < ncb; ++cb) {
        for (int q = q0; q < q1; q += 24) {
            const int n = std::min(24, q1 - q);
            for (int r = 0; r < stride; ++r)
                mk4x24<2>(in.row(0) + q - 1, in.S, w0.cin, 1, phases[size_t(r)].wp.data() + cb * wblk, o[r]);
            const int base = q * stride - padding;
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
                for (; u + 4 <= b; u += 4) {
                    const float32x4_t y = vld1q_f32(t + u);
                    vst1q_f32(xo + base + u, y);
                    vst1q_f32(lo + base + u, lrelu_v(y, vs));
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

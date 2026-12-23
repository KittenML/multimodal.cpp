// The Radeon kernels (ltx_wmma.cuh) against a plain CPU version, with row, token and key counts that leave partial tiles.
// With an argument also their speed at the sizes of a 768x448 clip of 49 frames. Build, with <ggml> = third_party/ggml:
// clang++ -x hip --offload-arch=native -O3 -std=gnu++17 -DGGML_USE_HIP -I<ggml>/include -I<ggml>/src
//   -I<ggml>/src/ggml-cuda wmma_test.cu -L/opt/rocm/lib -lamdhip64 -o wmma_test
#include "../ltx_block_kernels.cuh"
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <ggml.h>
#include <random>
#include <string>
#include <vector>
using V = std::vector<float>;
static std::mt19937 rng(7);
static int bad = 0;
static void ck(hipError_t e) {
    if (e) printf("HIP: %s\n", hipGetErrorString(e)), exit(1);
}
static V rnd(size_t n, float s = 1.f) {
    std::normal_distribution<float> d(0.f, s);
    V v(n);
    for (float& x : v) x = d(rng);
    return v;
}
template <class T>
static T* dev(size_t n) {
    T* p;
    ck(hipMalloc((void**)&p, n * sizeof(T)));
    ck(hipMemset(p, 0, n * sizeof(T)));
    return p;
}
template <class T>
static T* up(const V& v) {
    std::vector<T> t(v.size());
    for (size_t i = 0; i < v.size(); ++i) t[i] = T(v[i]);
    T* p = dev<T>(v.size());
    ck(hipMemcpy(p, t.data(), v.size() * sizeof(T), hipMemcpyHostToDevice));
    return p;
}
template <class T>
static V down(const T* p, size_t n) {
    std::vector<T> t(n);
    ck(hipMemcpy(t.data(), p, n * sizeof(T), hipMemcpyDeviceToHost));
    return V(t.begin(), t.end());
}
static float half_of(float x) { return (float)(_Float16)x; }
static void check(const char* name, const V& got, const V& want, double limit) {
    double e = 0, s = 0;
    for (size_t i = 0; i < want.size(); ++i) {
        const double d = (double)got[i] - want[i];
        e += d * d;
        s += (double)want[i] * want[i];
    }
    const double r = std::sqrt(e / s);
    const bool ok = r <= limit;  // false for a NaN too
    bad += !ok;
    printf("%-28s relative error %.2e (limit %.0e) %s\n", name, r, limit, ok ? "ok" : "FAILED");
}
template <class Epi>
static void gemm(const half* w, const half* x, int SX, int M, int N, int K, Epi e) {
    ltx_gemm<<<dim3((N + kTN - 1) / kTN, (M + kTM - 1) / kTM), kGemmThreads>>>(w, x, SX, M, N, K, e);
}
static V rows(const V& a, int K) {  // with the gap between rows
    V b(a.size() / K * row_stride(K));
    for (size_t i = 0; i < a.size(); ++i) b[i / K * row_stride(K) + i % K] = a[i];
    return b;
}
// Stores v [batch * head][token][d] as EpiProj does. test_attn shows that the attention reads it back.
__global__ void put_values(const float* v, half* out, int T, int DH) {
    const int bh = blockIdx.y, t = blockIdx.x;
    for (int d = threadIdx.x * 4; d < DH; d += blockDim.x * 4)
        put_value(out + (size_t)bh * key_rows(T) * DH, DH, t, d, ((const float4*)(v + ((size_t)bh * T + t) * DH))[d / 4]);
}
static void test_gemm(int M, int N, int K, int DH, int T) {
    const V w = rnd((size_t)M * K, 0.02f), x = rnd((size_t)N * K), bias = rnd(M, 0.1f), s = rnd((size_t)N * M),
            t = rnd(M, 0.3f), g = rnd(M, 0.3f);
    V y((size_t)N * M);
    for (int n = 0; n < N; ++n)
        for (int m = 0; m < M; ++m) {
            double a = 0;
            for (int k = 0; k < K; ++k) a += (double)half_of(w[(size_t)m * K + k]) * half_of(x[(size_t)n * K + k]);
            y[(size_t)n * M + m] = (float)a;
        }
    half *dw = up<half>(rows(w, K)), *dx = up<half>(x);
    float *b = up<float>(bias), *st = up<float>(s), *dt = up<float>(t), *dg = up<float>(g);
    int* zero = dev<int>(N);
    printf("GEMM %d x %d x %d\n", M, N, K);
    const double f32 = 4e-9 * std::max(K, 512);  // RDNA3 sums one way off: the error grows with K, up to 3.1e-9 K
    gemm(dw, dx, K, M, N, K, EpiResid{st, M, b, Ada{dt, dg, M, zero}});
    V want = s;
    for (size_t i = 0; i < want.size(); ++i) want[i] += (y[i] + bias[i % M]) * (t[i % M] + g[i % M]);
    check("  residual", down(st, want.size()), want, f32);
    half* o = dev<half>((size_t)N * M);
    gemm(dw, dx, K, M, N, K, EpiGelu<half>{o, M, b});
    for (size_t i = 0; i < want.size(); ++i) {
        const float a = y[i] + bias[i % M];
        want[i] = 0.5f * a * (1.f + std::tanh(0.7978845608028654f * (a + 0.044715f * a * a * a)));
    }
    check("  GELU to F16", down(o, want.size()), want, 5e-4);
    // rows: D of q, D of v, 32 gates
    const int D = (M - 32) / 2, H = D / DH;
    float *q = dev<float>((size_t)N * D), *gate = dev<float>((size_t)N * 32);
    const size_t nv = (size_t)(N + T - 1) / T * H * key_rows(T) * DH;
    half* v = dev<half>(nv);
    gemm(dw, dx, K, M, N, K, EpiProj{0, -1, D, 2 * D, D, DH, T, q, nullptr, gate, v, b});
    V wq((size_t)N * D), wg((size_t)N * 32);
    for (int n = 0; n < N; ++n) {
        for (int d = 0; d < D; ++d) wq[(size_t)n * D + d] = y[(size_t)n * M + d] + bias[d];
        for (int h = 0; h < 32; ++h)
            wg[(size_t)n * 32 + h] = 2.f / (1.f + std::exp(-(y[(size_t)n * M + 2 * D + h] + bias[2 * D + h])));
    }
    const auto values = [&](int m0) {  // rows m0 to m0 + D as attention values
        V a((size_t)N * D);
        for (int n = 0; n < N; ++n)
            for (int d = 0; d < D; ++d)
                a[(((size_t)(n / T) * H + d / DH) * T + n % T) * DH + d % DH] = y[(size_t)n * M + m0 + d] + bias[m0 + d];
        float* f = up<float>(a);
        half* o = dev<half>(nv);
        put_values<<<dim3(T, N / T * H), 16>>>(f, o, T, DH);
        V r = down(o, nv);
        ck(hipFree(f));
        ck(hipFree(o));
        return r;
    };
    check("  q", down(q, wq.size()), wq, f32);
    check("  gate", down(gate, wg.size()), wg, f32);
    check("  v", down(v, nv), values(D), 5e-4);
    // rows: D of k, D of v, as for the text; q is the memory for k
    ck(hipMemset(v, 0, nv * sizeof(half)));
    gemm(dw, dx, K, 2 * D, N, K, EpiProj{-1, 0, D, -1, D, DH, T, nullptr, q, nullptr, v, b});
    check("  k", down(q, wq.size()), wq, f32);
    check("  v after k", down(v, nv), values(D), 5e-4);
    for (void* p : {(void*)dw, (void*)dx, (void*)b, (void*)st, (void*)dt, (void*)dg, (void*)zero, (void*)o, (void*)q, (void*)gate, (void*)v}) ck(hipFree(p));
}
template <int DH>
static void test_attn(int B, int H, int Tq, int Tk) {
    const int BH = B * H;
    const V q = rnd((size_t)BH * Tq * DH, 1.2f), k = rnd((size_t)BH * Tk * DH, 1.2f), v = rnd((size_t)BH * Tk * DH), g = rnd((size_t)B * Tq * H);
    V want((size_t)B * Tq * H * DH);
    for (int bh = 0; bh < BH; ++bh)
        for (int i = 0; i < Tq; ++i) {
            std::vector<double> p(Tk), o(DH);
            double top = -1e30, sum = 0;
            for (int j = 0; j < Tk; ++j) {
                for (int d = 0; d < DH; ++d)
                    p[j] += (double)half_of(q[((size_t)bh * Tq + i) * DH + d]) * half_of(k[((size_t)bh * Tk + j) * DH + d]);
                p[j] /= std::sqrt((double)DH);
                top = std::max(top, p[j]);
            }
            for (int j = 0; j < Tk; ++j) sum += p[j] = std::exp(p[j] - top);
            for (int j = 0; j < Tk; ++j)
                for (int d = 0; d < DH; ++d) o[d] += p[j] / sum * half_of(v[((size_t)bh * Tk + j) * DH + d]);
            const size_t n = (size_t)(bh / H) * Tq + i;
            for (int d = 0; d < DH; ++d) want[(n * H + bh % H) * DH + d] = (float)(o[d] * g[n * H + bh % H]);
        }
    half *dq = up<half>(q), *dk = up<half>(k), *dv = dev<half>((size_t)BH * key_rows(Tk) * DH), *out = dev<half>(want.size());
    float *fv = up<float>(v), *dg = up<float>(g);
    put_values<<<dim3(Tk, BH), 16>>>(fv, dv, Tk, DH);
    ltx_attn<DH><<<dim3((Tq + kAttnQ - 1) / kAttnQ, BH), kAttnQ * 2>>>(dq, dk, dv, dg, out, Tq, Tk, H);
    char name[64];
    snprintf(name, sizeof name, "attention %d, %d x %d", DH, Tq, Tk);
    check(name, down(out, want.size()), want, 1e-3);
    for (void* p : {(void*)dq, (void*)dk, (void*)dv, (void*)out, (void*)fv, (void*)dg}) ck(hipFree(p));
}
static void test_norm(int D) {
    const int N = 37, R = 3;  // tokens, and rows of per-token modulation
    const V x = rnd((size_t)N * D, 3.f), t = rnd(D, 0.3f), m = rnd((size_t)R * D, 0.3f);
    std::vector<int> at(N);
    for (int& i : at) i = rng() % R;
    float *dx = up<float>(x), *dt = up<float>(t), *dm = up<float>(m);
    int* da = dev<int>(N);
    ck(hipMemcpy(da, at.data(), N * sizeof(int), hipMemcpyHostToDevice));
    half *o0 = dev<half>(x.size()), *o1 = dev<half>(x.size());
    const Ada a{dt, dm, D, da}, none{dev<float>(D), dev<float>(D), 0, da};
    ltx_norm_mod_rows<half, true><<<N, 128>>>(FromState<float>{dx, D}, D, 2, NormOut{a, none, o0}, NormOut{none, a, o1});
    V scaled(x.size()), shifted(x.size());
    for (int n = 0; n < N; ++n) {
        double q = 0;
        for (int d = 0; d < D; ++d) q += (double)x[(size_t)n * D + d] * x[(size_t)n * D + d];
        const double inv = 1 / std::sqrt(q / D + 1e-6);
        for (int d = 0; d < D; ++d) {
            const size_t i = (size_t)n * D + d;
            const float c = t[d] + m[(size_t)at[n] * D + d];
            scaled[i] = (float)(x[i] * inv * (1 + c));
            shifted[i] = (float)(x[i] * inv + c);
        }
    }
    printf("RMS norm, %d values\n", D);
    check("  scale", down(o0, x.size()), scaled, 5e-4);
    check("  shift", down(o1, x.size()), shifted, 5e-4);
    for (void* p : {(void*)dx, (void*)dt, (void*)dm, (void*)da, (void*)o0, (void*)o1, (void*)none.t, (void*)none.m}) ck(hipFree(p));
}
template <int DH>
static void test_rope(int H, int Tq, int Tk) {  // q turns, k with a bias and without rotation, 2 batch items
    const int D = H * DH, h2 = DH / 2;
    const auto in = [&](int T) { return rnd((size_t)2 * T * D, 2.f); };
    const V q = in(Tq), k = in(Tk), w = rnd(D), bias = rnd(D), angle = rnd((size_t)H * Tq * h2, 3.f);
    V cs = angle, sn = angle;
    for (float& a : cs) a = std::cos(a);
    for (float& a : sn) a = std::sin(a);
    float *dq = up<float>(q), *dk = up<float>(k), *dw = up<float>(w), *db = up<float>(bias), *dc = up<float>(cs), *ds = up<float>(sn);
    half *oq = dev<half>(q.size()), *ok = dev<half>(k.size());
    ltx_qk_norm_rope_rows<DH><<<2 * (Tq + Tk), 128>>>(NormRope{dq, dw, dc, ds, oq, 2 * Tq, Tq, D}, NormRope{dk, dw, nullptr, nullptr, ok, 2 * Tk, Tk, D, db}, D);
    const auto want = [&](const V& x, int T, bool turn) {
        V o(x.size());
        for (int n = 0; n < 2 * T; ++n) {
            std::vector<double> r(D);
            double s = 0;
            for (int d = 0; d < D; ++d) r[d] = x[(size_t)n * D + d] + (turn ? 0.f : bias[d]), s += r[d] * r[d];
            for (int d = 0; d < D; ++d) r[d] *= w[d] / std::sqrt(s / D + 1e-6);
            for (int h = 0; h < H; ++h)
                for (int e = 0; e < h2; ++e) {
                    const size_t f = ((size_t)h * T + n % T) * h2 + e, at = (((size_t)(n / T) * H + h) * T + n % T) * DH + e;
                    const double a = r[h * DH + e], b = r[h * DH + e + h2], c = turn ? cs[f] : 1, z = turn ? sn[f] : 0;
                    o[at] = (float)(a * c - b * z);
                    o[at + h2] = (float)(b * c + a * z);
                }
        }
        return o;
    };
    printf("q and k norm, %d heads of %d\n", H, DH);
    check("  q, rotated", down(oq, q.size()), want(q, Tq, true), 5e-4);
    check("  k, with bias", down(ok, k.size()), want(k, Tk, false), 5e-4);
    for (void* p : {(void*)dq, (void*)dk, (void*)dw, (void*)db, (void*)dc, (void*)ds, (void*)oq, (void*)ok}) ck(hipFree(p));
}
// The CPU decoder of ggml, from its definition of the types.
static float decode(const block_q8_0* b, int v) { return half_of(*(const _Float16*)&b[v / 32].d) * b[v / 32].qs[v % 32]; }
template <class B>
static float decode(const B* b, int v) {
    uint32_t u[4];
    memcpy(u, b->scales, 12);
    u[3] = (u[2] >> 4 & 0x0f0f0f0f) | (u[1] >> 6 & 0x03030303) << 4;
    const uint32_t t = u[1] & 0x3f3f3f3f;
    u[1] = (u[2] & 0x0f0f0f0f) | (u[0] >> 6 & 0x03030303) << 4;
    u[2] = t;
    u[0] &= 0x3f3f3f3f;
    const uint8_t *scale = (const uint8_t*)u, *low = scale + 8, *q = b->qs + v / 64 * 32 + v % 32;
    int x = v % 64 < 32 ? *q & 15 : *q >> 4;
    if constexpr (std::is_same<B, block_q5_K>::value) x += b->qh[v % 32] >> (v / 32) & 1 ? 16 : 0;
    return (float)*(const _Float16*)&b->d * scale[v / 32] * x - (float)*(const _Float16*)&b->dmin * low[v / 32];
}
template <class B>
static void test_widen(const char* name, int type) {
    const int M = 13, K = 1024, per = std::is_same<B, block_q8_0>::value ? 32 : 256;
    std::vector<uint8_t> w(sizeof(B) * (M * K / per));
    for (auto& x : w) x = rng() & 255;
    for (size_t i = 0; i < w.size(); i += sizeof(B)) {
        *(_Float16*)&((B*)&w[i])->d = (_Float16)(1e-3f * (1 + i % 7));
        if constexpr (!std::is_same<B, block_q8_0>::value) *(_Float16*)&((B*)&w[i])->dmin = (_Float16)(1e-3f * (1 + i % 5));
    }
    uint8_t* p = dev<uint8_t>(w.size());
    ck(hipMemcpy(p, w.data(), w.size(), hipMemcpyHostToDevice));
    half* o = dev<half>((size_t)M * row_stride(K));
    widen_rows(type, p, o, M, K, nullptr);
    V want((size_t)M * K);
    for (int m = 0; m < M; ++m)
        for (int k = 0; k < K; ++k) want[(size_t)m * K + k] = decode((const B*)w.data() + (m * K + k) / per, k % per);
    check(name, down(o, (size_t)M * row_stride(K)), rows(want, K), 5e-4);
}
static double seconds(const std::function<void()>& f) {
    double best = 1e9;
    for (int i = 0; i < 6; ++i) {
        ck(hipDeviceSynchronize());
        const auto a = std::chrono::steady_clock::now();
        f();
        ck(hipDeviceSynchronize());
        best = std::min(best, std::chrono::duration<double>(std::chrono::steady_clock::now() - a).count());
    }
    return best;
}
static void rate(const char* name, double flop, const std::function<void()>& f) {
    const double s = seconds(f);
    printf("%-28s %8.0f us %7.1f TFLOP/s\n", name, s * 1e6, flop / s / 1e12);
}
static void speed() {
    const int N = 2 * 2352, C = 2 * 1024, D = 4096, F = 16384;
    half *w = dev<half>((size_t)F * row_stride(D)), *x = dev<half>((size_t)N * row_stride(F)), *o = dev<half>((size_t)N * row_stride(F)), *v = dev<half>((size_t)N * 2 * D);
    float *s = dev<float>((size_t)N * D), *q = dev<float>((size_t)N * D), *k = dev<float>((size_t)N * D), *g = dev<float>((size_t)N * 32), *b = dev<float>(F);
    int* zero = dev<int>(N);
    const Ada gate{b, b, D, zero};
    rate("up projection, GELU", 2. * F * D * N, [&] { gemm(w, x, D, F, N, D, EpiGelu<half>{o, row_stride(F), nullptr}); });
    rate("down projection, residual", 2. * F * D * N, [&] { gemm(w, x, row_stride(F), D, N, F, EpiResid{s, D, nullptr, gate}); });
    rate("q, k, v, gate", 2. * (3 * D + 32) * D * N, [&] { gemm(w, x, D, 3 * D + 32, N, D, EpiProj{0, D, 2 * D, 3 * D, D, 128, N / 2, q, k, g, v, b}); });
    rate("output, residual", 2. * D * D * N, [&] { gemm(w, x, D, D, N, D, EpiResid{s, D, b, gate}); });
    uint8_t* packed = dev<uint8_t>((size_t)F * D * 34 / 32);
    for (int t : {GGML_TYPE_Q8_0, GGML_TYPE_Q5_K, GGML_TYPE_Q4_K})
        rate(("widen type " + std::to_string(t)).c_str(), 0, [&] { widen_rows(t, packed, w, F, D, nullptr); });
    for (int m : {F, 4096, 2048, 1024})
        rate(("up, widen " + std::to_string(m) + " rows").c_str(), 2. * F * D * N, [&] {
            for (int i = 0; i < F; i += m) {
                widen_rows(GGML_TYPE_Q5_K, packed + (size_t)i * D / 256 * 176, w, m, D, nullptr);
                gemm(w, x, D, m, N, D, EpiGelu<half>{o + i, row_stride(F), nullptr});
            }
        });
    for (int m : {D, 1024, 512, 256})
        rate(("down, widen " + std::to_string(m) + " rows").c_str(), 2. * F * D * N, [&] {
            for (int i = 0; i < D; i += m) {
                widen_rows(GGML_TYPE_Q5_K, packed + (size_t)i * F / 256 * 176, w, m, F, nullptr);
                gemm(w, x, row_stride(F), m, N, F, EpiResid{s + i, D, nullptr, gate});
            }
        });
    rate("text k, v", 2. * 2 * D * D * C, [&] { gemm(w, x, D, 2 * D, C, D, EpiProj{-1, 0, D, -1, D, 128, C / 2, nullptr, k, nullptr, v, b}); });
    auto attn = [&](auto kernel, int Tq, int Tk) { kernel<<<dim3((Tq + kAttnQ - 1) / kAttnQ, 64), kAttnQ * 2>>>(x, w, v, g, o, Tq, Tk, 32); };
    rate("video self-attention", 4. * 64 * 128 * 2352 * 2352, [&] { attn(ltx_attn<128>, 2352, 2352); });
    rate("video to text", 4. * 64 * 128 * 2352 * 1024, [&] { attn(ltx_attn<128>, 2352, 1024); });
    rate("video to audio", 4. * 64 * 64 * 2352 * 49, [&] { attn(ltx_attn<64>, 2352, 49); });
    const NormOut n{gate, gate, o};
    rate("norm, 1 output", 0, [&] { ltx_norm_mod_rows<half, true><<<N, 128>>>(FromState<float>{s, D}, D, 1, n, NormOut{}); });
    rate("norm, 2 outputs", 0, [&] { ltx_norm_mod_rows<half, true><<<N, 128>>>(FromState<float>{s, D}, D, 2, n, NormOut{gate, gate, x}); });
    const NormRope a{q, b, s, s, o, N, N / 2, D}, c{k, b, s, s, x, N, N / 2, D};
    rate("q and k norm, rotation", 0, [&] { ltx_qk_norm_rope_rows<128><<<2 * N, 128>>>(a, c, D); });
}
static void test_chips() {
    for (const char* chip : {"gfx1100", "gfx1101", "gfx1102", "gfx1200", "gfx1201", "gfx1201:xnack-"})
        if (!ltx_wmma_chip(chip)) printf("%s is refused\n", chip), ++bad;
    for (const char* chip : {"", "gfx1030", "gfx1103", "gfx1150", "gfx1151", "gfx942:sramecc+:xnack-", "gfx950", "gfx12010"})
        if (ltx_wmma_chip(chip)) printf("%s is accepted, but its kernels are empty\n", chip), ++bad;
}
int main(int argc, char**) {
    test_chips();
    test_gemm(2 * 64 + 32, 98, 256, 64, 49);
    test_gemm(2 * 256 + 32, 300, 1024, 128, 150);
    test_widen<block_q8_0>("Q8_0 to F16", GGML_TYPE_Q8_0);
    test_widen<block_q5_K>("Q5_K to F16", GGML_TYPE_Q5_K);
    test_widen<block_q4_K>("Q4_K to F16", GGML_TYPE_Q4_K);
    for (int Tk : {1, 31, 49, 300, 1024}) test_attn<128>(2, 2, 300, Tk);
    for (int Tk : {17, 49, 700}) test_attn<64>(2, 3, 49, Tk);
    for (int D : {2048, 4096}) test_norm(D);
    test_rope<128>(32, 35, 17);
    test_rope<64>(32, 49, 5);
    if (argc > 1) speed();
    printf(bad ? "%d FAILED\n" : "all passed\n", bad);
    return bad != 0;
}

// Each fused kernel against a plain CPU version on random data, with token and row counts that leave partial tiles; the
// shared buffers of a whole block; the Q8_0 GEMM beside other kernels; and what is left behind by a failed allocation.
// No model files needed. Build:
// nvcc -O3 -std=c++17 -Xcompiler -fopenmp -arch=native -I <ggml>/include kernel_test.cu -lcublas -lcublasLt -o
// kernel_test
#include "../ltx25_dit.cuh"
#include <cmath>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <random>
#include <type_traits>
#include <vector>
using V = std::vector<float>;
static std::mt19937 rng(7);
static int bad = 0;
static V rnd(size_t n, float s = 1.f) {
    std::normal_distribution<float> d(0.f, s);
    V v(n);
    for (float& x : v) x = d(rng);
    return v;
}
static void ck(cudaError_t e) {
    if (e) {
        printf("CUDA: %s\n", cudaGetErrorString(e));
        exit(1);
    }
}
template <class T>
T* up(const std::vector<T>& v) {
    T* p;
    ck(cudaMalloc(&p, v.size() * sizeof(T)));
    ck(cudaMemcpy(p, v.data(), v.size() * sizeof(T), cudaMemcpyHostToDevice));
    return p;
}
template <class T>
T* dev(size_t n) {
    T* p;
    ck(cudaMalloc(&p, n * sizeof(T)));
    ck(cudaMemset(p, 0, n * sizeof(T)));
    return p;
}
template <class T>
std::vector<T> down(const T* p, size_t n) {
    std::vector<T> v(n);
    ck(cudaDeviceSynchronize());
    ck(cudaMemcpy(v.data(), p, n * sizeof(T), cudaMemcpyDeviceToHost));
    return v;
}
static void check(const char* name, const V& got, const V& want, double limit) {
    double e = 0, s = 0;
    for (size_t i = 0; i < want.size(); ++i) {
        const double d = (double)got[i] - want[i];
        e += d * d;
        s += (double)want[i] * want[i];
    }
    const double r = std::sqrt(e / s);
    const bool ok = r <= limit;
    bad += !ok;
    printf("%-34s relative error %.2e (limit %.0e) %s\n", name, r, limit, ok ? "ok" : "FAILED");  // a NaN fails too
}
static V half_down(const half* p, size_t n) {
    auto h = down(p, n);
    V v(n);
    for (size_t i = 0; i < n; ++i) v[i] = __half2float(h[i]);
    return v;
}
struct Q8 {
    std::vector<int8_t> v;
    V s;
    int N, K;
    V dense() const {
        V d(v.size());
        for (size_t i = 0; i < d.size(); ++i) d[i] = v[i] * s[i / 32];
        return d;
    }
};
static Q8 quant(const V& x, int N, int K, bool half_scale) {  // ggml's rule: scale = absmax / 127 per 32 values
    Q8 q{std::vector<int8_t>(x.size()), V(x.size() / 32), N, K};
    for (size_t b = 0; b < q.s.size(); ++b) {
        float m = 0;
        for (int i = 0; i < 32; ++i) m = std::fmax(m, std::fabs(x[b * 32 + i]));
        float d = m / 127.f;
        if (!half_scale) {  // as store(): ltx_gemm needs scales with 22 significant bits
            uint32_t bits;
            memcpy(&bits, &d, 4);
            bits &= ~3u;
            memcpy(&d, &bits, 4);
        }
        const float id = d > 0 ? 1.f / d : 0.f;
        for (int i = 0; i < 32; ++i) q.v[b * 32 + i] = (int8_t)std::lrint(x[b * 32 + i] * id);
        q.s[b] = half_scale ? __half2float(__float2half(d)) : d;
    }
    return q;
}
template <class Stage>
static std::vector<Stage> tiles(const Q8& q) {
    const int nk = q.K / 64;
    std::vector<Stage> t((size_t)(q.N + 127) / 128 * nk);
    memset((void*)t.data(), 0, t.size() * sizeof(Stage));
    for (int n = 0; n < q.N; ++n)
        for (int k = 0; k < nk; ++k) {
            Stage& s = t[(size_t)(n / 128) * nk + k];
            const int r = n & 127;
            for (int c = 0; c < 4; ++c)
                memcpy(&s.v[r * 64 + ((c ^ ((r >> 1) & 3)) << 4)], &q.v[(size_t)n * q.K + k * 64 + c * 16], 16);
            for (int b = 0; b < 2; ++b) {
                if constexpr (sizeof(s.s[0][0]) == 2)
                    s.s[r][b] = __float2half(q.s[((size_t)n * q.K + k * 64) / 32 + b]);
                else
                    s.s[r][b] = q.s[((size_t)n * q.K + k * 64) / 32 + b];
            }
        }
    return t;
}
static V dense(const std::vector<bf16>& t, int, int) {
    V d(t.size());
    for (size_t i = 0; i < d.size(); ++i) d[i] = __bfloat162float(t[i]);
    return d;
}
static V dense(const std::vector<XStage>& t, int N, int K) {
    V d((size_t)N * K);
    const int nk = K / 64;
    for (int n = 0; n < N; ++n)
        for (int i = 0; i < K; ++i) {
            const XStage& s = t[(size_t)(n / 128) * nk + i / 64];
            const int r = n & 127, c = (i % 64) / 16;
            d[(size_t)n * K + i] = s.v[r * 64 + ((c ^ ((r >> 1) & 3)) << 4) + i % 16] * s.s[r][(i % 64) / 32];
        }
    return d;
}
// Q4_K and Q5_K: the tile of row r and column k, and where its value is
template <class Stage>
static Stage& tile_at(std::vector<Stage>& t, int r, int k, int K, int& i) {
    i = (r & 127) * 64 + (((k % 64 / 16) ^ ((r >> 1) & 3)) << 4) + k % 16;
    return t[(size_t)(r / 128) * (K / 64) + k / 64];
}
// Random blocks in the file's format, and the weights they stand for (see ggml's dequantize_row_q4_K and q5_K)
static std::vector<uint8_t> kquant(int type, int M, int K, V* w = nullptr) {
    const bool q5 = type == GGML_TYPE_Q5_K;
    const size_t bytes = q5 ? 176 : 144, n = (size_t)M * (K / 256);
    std::vector<uint8_t> b(n * bytes);
    for (auto& x : b) x = (uint8_t)rng();
    if (w) w->resize(n * 256);
    for (size_t i = 0; i < n; ++i) {
        uint8_t* p = &b[i * bytes];
        const half scale[2] = {__float2half(1e-4f * (1 + i % 7)), __float2half((q5 ? 1.6e-3f : 8e-4f) * (1 + i % 5))};
        memcpy(p, scale, 4);
        const uint8_t *s = p + 4, *high = p + 16, *low = p + (q5 ? 48 : 16);
        for (int k = 0; w && k < 256; ++k) {
            const int g = k / 32, l = k % 32;
            const int sc = g < 4 ? s[g] & 63 : (s[g + 4] & 15) | (s[g - 4] >> 6) << 4;
            const int mn = g < 4 ? s[g + 4] & 63 : s[g + 4] >> 4 | (s[g] >> 6) << 4;
            const int q = (low[g / 2 * 32 + l] >> (g & 1) * 4 & 15) | (q5 ? (high[l] >> g & 1) << 4 : 0);
            (*w)[i * 256 + k] = __half2float(scale[0]) * sc * q - __half2float(scale[1]) * mn;
        }
    }
    return b;
}
// x as the input of a GEMM: an XStage or BF16
template <class X>
static std::vector<X> input(const V& x, int N, int K) {
    if constexpr (std::is_same<X, bf16>::value) {
        std::vector<bf16> t(x.size());
        for (size_t i = 0; i < t.size(); ++i) t[i] = __float2bfloat16(x[i]);
        return t;
    } else
        return tiles<XStage>(quant(x, N, K, false));
}
// The state of the blocks: BF16 with BF16 weights, F32 with Q8_0 weights
template <class X>
static auto state(const V& x) {
    if constexpr (std::is_same<X, bf16>::value)
        return up(input<bf16>(x, 0, 0));
    else
        return up(x);
}
static V values(const bf16* p, size_t n) { return dense(down(p, n), 0, 0); }
static V values(const float* p, size_t n) { return down(p, n); }
static V matmul(const V& W, const V& X, int M, int N, int K) {
    V y((size_t)N * M);
#pragma omp parallel for
    for (int n = 0; n < N; ++n)
        for (int m = 0; m < M; ++m) {
            double a = 0;
            for (int k = 0; k < K; ++k) a += (double)W[(size_t)m * K + k] * X[(size_t)n * K + k];
            y[(size_t)n * M + m] = (float)a;
        }
    return y;
}

// Two blocks with more audio than video tokens, and the other way round: the same result from buffers that Work::init
// sizes and from buffers sized for the longest input. A buffer that is too small runs into the next one and changes it.
template <class X>
static void block(int TV, int TA, int type) {
    using namespace ltx25;
    const int B = 2, TC = 200;
    static const WStage tile = tiles<WStage>(quant(rnd(128 * 64, .02f), 128, 64, true))[0];
    Block b;
    auto mat = [&](int M, int K) {
        if (ltx25::is_kquant(type)) {
            b.mats.push_back({up(kquant(type, M, K)), M, K, type, b.tiles});
            b.tiles += (size_t)(M + 127) / 128 * (K / 64);
            return b.mats.back();
        }
        if (std::is_same<X, bf16>::value) return Mat{up(input<bf16>(rnd((size_t)M * K, .02f), M, K)), M, K};
        return Mat{up(std::vector<WStage>((size_t)(M + 127) / 128 * (K / 64), tile)), M, K};
    };
    auto table = [](size_t n) { return up(rnd(n, .1f)); };
    auto proj = [&](int D, int DQ, int DC, bool self) {
        Proj p;
        p.D = D;
        p.DH = D / kH;
        if (self) {
            p.all = mat(3 * D + kH, DQ);
            p.b_all = table(p.all.M);
        } else {
            p.qg = mat(D + kH, DQ);
            p.b_qg = table(p.qg.M);
            p.kv = mat(2 * D, DC);
            p.b_kv = table(p.kv.M);
        }
        p.qn = table(D);
        p.kn = table(D);
        p.out = mat(DQ, D);
        p.b_out = table(DQ);
        return p;
    };
    b.v1 = proj(kDV, kDV, kDV, true);
    b.v2 = proj(kDV, kDV, kDV, false);
    b.a1 = proj(kDA, kDA, kDA, true);
    b.a2 = proj(kDA, kDA, kDA, false);
    b.av = proj(kDA, kDV, kDA, false);
    b.va = proj(kDA, kDA, kDV, false);
    b.f1 = mat(4 * kDV, kDV);
    b.f2 = mat(kDV, 4 * kDV);
    b.g1 = mat(4 * kDA, kDA);
    b.g2 = mat(kDA, 4 * kDA);
    b.bg1 = table(4 * kDA);
    b.bg2 = table(kDA);
    b.sv = b.pv = b.cv = table(9 * kDV);
    b.sa = b.pa = b.ca = table(9 * kDA);
    Cond c{};
    c.v_ctx = table((size_t)B * TC * kDV);
    c.a_ctx = table((size_t)B * TC * kDA);
    c.v_mod = c.v_pmod = c.v_cmod = c.v_cgate = table(9 * kDV);
    c.a_mod = c.a_pmod = c.a_cmod = c.a_cgate = table(9 * kDA);
    c.v_cos = c.v_sin = table((size_t)TV * kDV / 2);
    c.a_cos = c.a_sin = table((size_t)TA * kDA / 2);
    c.vc_cos = c.vc_sin = table((size_t)TV * kDA / 2);
    c.ac_cos = c.ac_sin = table((size_t)TA * kDA / 2);
    c.idx_v = c.idx_a = c.idx_0 = dev<int>((size_t)B * std::max({TV, TA, TC}));
    const V v0 = rnd((size_t)B * TV * kDV), a0 = rnd((size_t)B * TA * kDA);
    auto *v1 = state<X>(v0), *a1 = state<X>(a0);
    Blas blas;
    blas.open();
    std::vector<V> out;
    cudaStream_t beside;
    ck(cudaStreamCreate(&beside));
    for (int n : {0, std::max({TV, TA, TC}), -1}) {  // -1: BF16 only, audio on a stream of its own, two blocks
        if (n < 0 && !std::is_same<X, bf16>::value) break;
        Pool P;
        Work w, a;
        P.plan = true;
        for (int pass : {0, 1}) {
            if (pass) P.reserve(P.bytes + (1 << 20));
            w.init<X>(P, B, std::max(TV, n), std::max(TA, n), TC, b.tiles);
            a = n < 0 ? w.audio(P, beside) : w;
        }
        w.TV = a.TV = TV;
        w.TA = a.TA = TA;
        ck(cudaMemcpy(w.vx, v1, v0.size() * sizeof(*v1), cudaMemcpyDeviceToDevice));
        ck(cudaMemcpy(w.ax, a1, a0.size() * sizeof(*a1), cudaMemcpyDeviceToDevice));
        run_block<X>(b, &b, 0, c, w, a, blas);
        run_block<X>(b, nullptr, 1, c, w, a, blas);
        ck(cudaGetLastError());
        V v = values((decltype(v1))w.vx, v0.size());
        const V va = values((decltype(a1))w.ax, a0.size());
        v.insert(v.end(), va.begin(), va.end());
        out.push_back(v);
    }
    ck(cudaStreamDestroy(beside));
    const std::string s = TV < TA ? "blocks, more audio tokens" : "blocks, more video tokens";
    check(s.c_str(), out[0], out[1], 0);
    if (out.size() > 2) check((s + ", 2 streams").c_str(), out[2], out[0], 0);
}
// After a failed allocation we hand the clip over to ggml, which must not find our error.
static void failed_allocation() {
    using namespace ltx25;
    int left = 0;
    void* d;
    auto fails = [&](auto f) {
        try {
            f();
            ++left;  // it must throw
        } catch (const OutOfMemory&) { left += cudaGetLastError() != cudaSuccess; }
    };
    fails([&] { LTX_CK(cudaMalloc(&d, size_t(1) << 50)); });
    fails([&] {
        cudaMalloc(&d, size_t(1) << 50);  // leaves an error behind, as an allocation inside cuBLAS would
        LTX_CK(CUBLAS_STATUS_ALLOC_FAILED);
    });
    bad += left != 0;
    printf("%-34s %s\n", "failed allocation leaves no error", left ? "FAILED" : "ok");
}

// A Q8_0 product must not depend on what else the card runs. Small blocks with many memory accesses share the SMs with
// its blocks here and delay their reads. On an RTX 5090 about 1 product in 80 was wrong before async_fence().
static void beside_other_kernels() {
    using namespace ltx25;
    const int M = 4096, N = 512, K = 16384, rounds = 1000;  // 128 blocks: all run at once
    // every 128 rows or tokens are the same, the stages along K are not
    const auto wt = tiles<WStage>(quant(rnd((size_t)128 * K, .02f), 128, K, true));
    const auto xt = tiles<XStage>(quant(rnd((size_t)128 * K), 128, K, false));
    std::vector<WStage> w;
    std::vector<XStage> x;
    for (int i = 0; i < M / 128; ++i) w.insert(w.end(), wt.begin(), wt.end());
    for (int i = 0; i < N / 128; ++i) x.insert(x.end(), xt.begin(), xt.end());
    const size_t n = input_size<XStage>(N, M);
    const WStage* gw = up(w);
    const XStage* gx = up(x);
    XStage* out = dev<XStage>(n);
    const uint16_t* rows = dev<uint16_t>((size_t)M * (K / 32) * 17);
    WStage* sink[2] = {dev<WStage>(w.size()), dev<WStage>(w.size())};
    cudaStream_t st[3];  // not the default stream: it waits for the others
    for (auto& s : st) ck(cudaStreamCreate(&s));
    std::vector<XStage> want;
    int wrong = 0;
    for (int r = 0; r <= rounds; ++r) {
        auto neighbours = [&] {
            for (int i = 0; i < 2 && r; ++i) ltx_tile_rows<<<M, 32, 0, st[i]>>>(rows, sink[i], 0, K);
        };
        neighbours();
        launch_gemm(gw, gx, M, N, K, EpiGelu<XStage>{out, row_stride(M), nullptr}, st[2]);
        neighbours();
        const auto got = down(out, n);
        if (r)
            wrong += memcmp(got.data(), want.data(), n * sizeof(XStage)) != 0;
        else
            want = got;
    }
    for (auto& s : st) ck(cudaStreamDestroy(s));
    ck(cudaGetLastError());  // of the launches
    bad += wrong != 0;
    printf("%-34s %s, %d of %d products differ\n", "Q8_0 GEMM beside other kernels", wrong ? "FAILED" : "ok", wrong,
           rounds);
}

template <class X>
static void kernels(const char* format, int type) {
    using ltx25::input_size;
    constexpr bool kBF16 = std::is_same<X, bf16>::value;
    using State = std::conditional_t<kBF16, bf16, float>;
    const bool kquants = ltx25::is_kquant(type);
    const double exact = 2e-6;
    printf("-- %s weights\n", format);
    ltx25::Blas blas;
    blas.open();
    const int D = 2048, N = 150, H = 32, DH = 64;
    // modulation: two rows, chosen per token; scale, shift and gate have their own tables
    std::vector<int> row(N);
    for (int i = 0; i < N; ++i) row[i] = i % 3 == 0;
    struct Mod {
        V tab = rnd(D, .3f), mod = rnd(2 * D, .3f);
        Ada ada;
        float at(int r, int d) const { return tab[d] + mod[(size_t)r * D + d]; }
    } scale, shift, gate;
    for (Mod* m : {&scale, &shift, &gate}) m->ada = {up(m->tab), up(m->mod), D, up(row)};
    V x = rnd((size_t)N * D, 2.f);
    if (kBF16) x = dense(input<bf16>(x, N, D), N, D);
    V nx(x.size());
    for (int n = 0; n < N; ++n) {
        double ms = 0;
        for (int d = 0; d < D; ++d) ms += (double)x[(size_t)n * D + d] * x[(size_t)n * D + d];
        const float inv = 1.f / std::sqrt((float)(ms / D) + 1e-6f);
        for (int d = 0; d < D; ++d) nx[(size_t)n * D + d] = x[(size_t)n * D + d] * inv;
    }
    {
        const Mod *of[2][2] = {{&scale, &shift}, {&shift, &gate}};
        NormOut out[2];
        for (int o = 0; o < 2; ++o) out[o] = {of[o][0]->ada, of[o][1]->ada, dev<X>(input_size<X>(N, D))};
        ltx_norm_mod<X, true><<<N, 128>>>(FromState<State>{state<X>(x), D}, D, 2, out[0], out[1]);
        for (int o = 0; o < 2; ++o) {
            V y(x.size());
            for (int n = 0; n < N; ++n)
                for (int d = 0; d < D; ++d)
                    y[(size_t)n * D + d] =
                        nx[(size_t)n * D + d] * (1.f + of[o][0]->at(row[n], d)) + of[o][1]->at(row[n], d);
            check("norm + modulation", dense(down((X*)out[o].out, input_size<X>(N, D)), N, D),
                  dense(input<X>(y, N, D), N, D), 1e-3);
        }
    }
    const std::vector<X> hx = input<X>(x, N, D);
    const X* gx = up(hx);
    const V dx = dense(hx, N, D);
    bf16* y0 = dev<bf16>((size_t)N * 4 * D);
    // Random weights of M rows: on the device, and the values they hold
    auto weights = [&](int M, V& dense_w) {
        if (kquants) {
            const size_t n = (size_t)(M + 127) / 128 * (D / 64);
            KStage* t = dev<KStage>(n);
            V stored;
            const auto run = [&](auto* kernel) {
                kernel<<<dim3((M + 127) / 128, D / 256), 128>>>((const uint4*)up(kquant(type, M, D, &stored)), t, M, D);
            };
            run(type == GGML_TYPE_Q5_K ? ltx_tile_k<5> : ltx_tile_k<4>);
            auto tiles = down(t, n);
            dense_w.resize((size_t)M * D);
            float worst = 0;
            for (int m = 0, at; m < M; ++m)
                for (int k = 0; k < D; ++k) {
                    const KStage& s = tile_at(tiles, m, k, D, at);
                    const float d = __half2float(s.D[m & 127]);
                    dense_w[(size_t)m * D + k] = s.v[at] * d;
                    worst = std::fmax(worst, std::fabs(s.v[at] * d - stored[(size_t)m * D + k]) / d);
                }
            bad += !(worst < .6f);
            printf("%-34s off by up to %.2f steps (limit 0.6) %s\n", "weights as int8", worst,
                   worst < .6f ? "ok" : "FAILED");
            return ltx25::Mat{t, M, D, type};
        }
        const V w = rnd((size_t)M * D, .02f);
        if (kBF16) {
            const auto t = input<bf16>(w, M, D);
            dense_w = dense(t, M, D);
            return ltx25::Mat{up(t), M, D};
        }
        const Q8 q = quant(w, M, D, true);
        dense_w = q.dense();
        return ltx25::Mat{up(tiles<WStage>(q)), M, D};
    };
    // sms: 0 makes a Q8_0 GEMM take the block size for many tokens
    auto gemm_n = [&](const ltx25::Mat& a, int N, auto e, int sms) {
        if constexpr (kBF16) {
            blas.run(a, gx, y0, N, false, nullptr);
            ltx_epilogue<<<N, 128>>>(y0, a.M, 0, e);
        } else if (kquants)
            ltx_gemm_k<<<(a.M + 127) / 128 * ((N + 127) / 128), 256, sizeof(KSh)>>>((const KStage*)a.w, (const XStage*)gx,
                                                                                    a.M, N, D, e);
        else
            launch_gemm((const WStage*)a.w, (const XStage*)gx, a.M, N, D, e, nullptr, sms);
    };
    auto gemm = [&](const ltx25::Mat& a, auto e) { gemm_n(a, N, e, 0); };
    // What a BF16 GEMM returns is checked here against the sums y. Then it takes their place, so that the kernels which
    // read it are checked without the error of the rounding.
    auto rounded = [&](const ltx25::Mat& a, V& y) {
        if (!kBF16) return;
        blas.run(a, gx, y0, N, false, nullptr);
        const V got = dense(down(y0, y.size()), N, a.M);
        check("cuBLAS alone (BF16)", got, y, 2.5e-3);
        LTX_CK(cudaMemset(y0, 0, y.size() * 2));
        blas.part(a, gx, y0, 0, 128, false, nullptr);
        blas.part(a, gx, y0, 128, N - 128, false, nullptr);
        check("cuBLAS in two parts (BF16)", dense(down(y0, y.size()), N, a.M), y, 2.5e-3);
        y = got;
    };
    {
        const int M = D;
        V w;
        const ltx25::Mat a = weights(M, w);
        const V bias = rnd(M);
        auto* r = state<X>(rnd((size_t)N * M, 3.f));
        const V r0 = values(r, (size_t)N * M);
        V y = matmul(w, dx, M, N, D);
        rounded(a, y);
        for (int n = 0; n < N; ++n)
            for (int m = 0; m < M; ++m)
                y[(size_t)n * M + m] = r0[(size_t)n * M + m] + (y[(size_t)n * M + m] + bias[m]) * gate.at(row[n], m);
        if (kBF16) y = dense(input<bf16>(y, N, M), N, M);
        gemm(a, EpiResid{r, M, up(bias), gate.ada});
        // BF16: a few sums lie so close to the middle of two values that they round to the other one
        check("GEMM + bias + gate + residual", values(r, r0.size()), y, kBF16 ? 1e-4 : exact);
        if constexpr (kBF16) {  // the update and the norm after it in one launch: the same bits as in two
            const size_t n = (size_t)N * M;
            bf16* o[4];
            for (bf16*& p : o) p = dev<bf16>(n);
            ltx_norm_mod<bf16, true><<<N, 128>>>(FromState<bf16>{r, M}, M, 2, NormOut{scale.ada, shift.ada, o[0]},
                                                NormOut{shift.ada, scale.ada, o[1]});
            auto* s = state<X>(r0);
            ltx_norm_mod<bf16, true><<<N, 128>>>(FromGemm{y0, EpiResid{s, M, up(bias), gate.ada}}, M, 2,
                                                NormOut{scale.ada, shift.ada, o[2]}, NormOut{shift.ada, scale.ada, o[3]});
            check("residual + norm: residual", values(s, n), values(r, n), 0);
            for (int i = 0; i < 2; ++i)
                check("residual + norm: norm", dense(down(o[i + 2], n), N, M), dense(down(o[i], n), N, M), 0);
        }
    }
    // The last block has 160 or 96 rows, and few or odd numbers of tokens; nothing outside may change.
    for (const int M : {D - 96, D - 160}) {
        if (kBF16) break;  // cuBLAS has no blocks
        V w;
        const ltx25::Mat a = weights(M, w);
        const V r0 = rnd((size_t)N * D, 3.f), y = matmul(w, dx, M, N, D);
        for (const int T : {1, 33, 129, 149}) {
            V want = r0;
            for (int n = 0; n < T; ++n)
                for (int m = 0; m < M; ++m) want[(size_t)n * D + m] += y[(size_t)n * M + m] * gate.at(row[n], m);
            const std::string name = "GEMM of " + std::to_string(M) + " x " + std::to_string(T);
            for (const int sms : {0, 1 << 30}) {
                auto* r = state<X>(r0);
                gemm_n(a, T, EpiResid{r, D, nullptr, gate.ada}, sms);
                check(name.c_str(), values(r, r0.size()), want, exact);
            }
        }
    }
    for (const bool with_bias : {false, true}) {  // as the video and the audio feed-forward
        const int M = 4 * D;
        V w;
        const ltx25::Mat a = weights(M, w);
        const V bias = with_bias ? rnd(M, .1f) : V(M);
        X* o = dev<X>(input_size<X>(N, M));
        V y = matmul(w, dx, M, N, D);
        // cuBLASLt's GELU epilogue gets the F32 sums, but on compute capability 8.0 (GA100) the product already rounded
        // to BF16, as in a PyTorch BF16 layer followed by GELU.
        int major = 0, minor = 0, device = 0;
        LTX_CK(cudaGetDevice(&device));
        LTX_CK(cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, device));
        LTX_CK(cudaDeviceGetAttribute(&minor, cudaDevAttrComputeCapabilityMinor, device));
        if (with_bias || (kBF16 && major == 8 && minor == 0)) rounded(a, y);
        for (size_t i = 0; i < y.size(); ++i) {
            const float v = y[i] + bias[i % M];
            y[i] = .5f * v * (1.f + std::tanh(.7978845608028654f * (v + .044715f * v * v * v)));
        }
        if (kBF16 && !with_bias)
            blas.run(a, gx, o, N, true, nullptr);
        else
            gemm(a, EpiGelu<X>{o, M, with_bias ? up(bias) : nullptr});
        check(with_bias ? "GEMM + bias + GELU" : "GEMM + GELU", dense(down(o, input_size<X>(N, M)), N, M),
              dense(input<X>(y, N, M), N, M), 1e-3);
    }
    // rows of one GEMM: [query key value gate] for self-attention, [query gate] and [key value] for cross-attention
    auto project = [&](const char* name, int oq, int ok, int ov, int og, int M) {
        const int T = N / 2;
        V w;
        const ltx25::Mat a = weights(M, w);
        const V bias = rnd(M, .1f);
        V y = matmul(w, dx, M, N, D);
        rounded(a, y);
        float *q = dev<float>((size_t)N * D), *k = dev<float>((size_t)N * D), *g = dev<float>((size_t)N * H);
        half* v = dev<half>((size_t)N * D);
        gemm(a, EpiProj{oq, ok, ov, og, D, DH, T, oq < 0 ? nullptr : q, ok < 0 ? nullptr : k, og < 0 ? nullptr : g,
                        ov < 0 ? nullptr : v, up(bias)});
        V yq((size_t)N * D), yk(yq.size()), yv(yq.size()), yg((size_t)N * H);
        for (int n = 0; n < N; ++n) {
            auto p = [&](int m) { return y[(size_t)n * M + m] + bias[m]; };
            for (int d = 0; d < D; ++d) {
                if (oq >= 0) yq[(size_t)n * D + d] = p(oq + d);
                if (ok >= 0) yk[(size_t)n * D + d] = p(ok + d);
                if (ov >= 0) yv[((size_t)((n / T) * H + d / DH) * T + n % T) * DH + d % DH] = p(ov + d);
            }
            for (int h = 0; h < H && og >= 0; ++h) yg[(size_t)n * H + h] = 2.f / (1.f + std::exp(-p(og + h)));
        }
        const std::string s = std::string(name) + " -> ";
        if (oq >= 0) check((s + "query").c_str(), down(q, yq.size()), yq, exact);
        if (ok >= 0) check((s + "key").c_str(), down(k, yk.size()), yk, exact);
        if (ov >= 0) check((s + "value (F16)").c_str(), half_down(v, yv.size()), yv, 5e-4);
        if (og >= 0) check((s + "gate").c_str(), down(g, yg.size()), yg, exact);
    };
    project("self GEMM", 0, D, 2 * D, 3 * D, 3 * D + H);
    project("cross GEMM", 0, -1, -1, D, D + H);
    project("cross GEMM", -1, 0, D, -1, 2 * D);
    {
        const int T = N / 2, h2 = DH / 2;
        const V w = rnd(D), an = rnd((size_t)H * T * h2);
        V c(an.size()), s(an.size());
        for (size_t i = 0; i < an.size(); ++i) c[i] = std::cos(an[i]), s[i] = std::sin(an[i]);
        half *hq = dev<half>((size_t)N * D), *hk = dev<half>((size_t)N * D);
        auto rows = [&](const V& v, int row) { return kBF16 ? (const void*)up(input<bf16>(v, N, row)) : up(v); };
        const NormRope a{rows(x, D), up(w), up(c), up(s), hq, N, T, D};
        NormRope b = a;
        b.out = hk;
        b.cs = b.sn = nullptr;
        ltx_qk_norm_rope<DH, State><<<2 * N, 128>>>(a, b, D);
        V yq((size_t)N * D), yk(yq.size());
        for (int n = 0; n < N; ++n)
            for (int h = 0; h < H; ++h)
                for (int d = 0; d < h2; ++d) {
                    const int i = h * DH + d, j = i + h2;
                    const float u = nx[(size_t)n * D + i] * w[i], v = nx[(size_t)n * D + j] * w[j];
                    const size_t f = ((size_t)h * T + n % T) * h2 + d, o = ((size_t)((n / T) * H + h) * T + n % T) * DH;
                    yq[o + d] = u * c[f] - v * s[f];
                    yq[o + d + h2] = v * c[f] + u * s[f];
                    yk[o + d] = u;
                    yk[o + d + h2] = v;
                }
        check("query norm + rotary (F16)", half_down(hq, yq.size()), yq, 5e-4);
        check("key norm (F16)", half_down(hk, yk.size()), yk, 5e-4);
        // The same rows without their bias, inside a wider matrix, as after a BF16 GEMM: the same bits.
        const int row = 2 * D;
        const V bias = rnd(D, .1f);
        V in((size_t)N * row), sum(x.size());
        for (size_t i = 0; i < x.size(); ++i) {
            in[i / D * row + D + i % D] = x[i];
            sum[i] = x[i] + bias[i % D];
        }
        NormRope whole = a, wide = a, none = a;
        whole.in = up(sum);
        none.N = 0;
        ltx_qk_norm_rope<DH, float><<<N, 128>>>(whole, none, D);
        const V y0 = half_down(hq, yq.size());
        wide.in = kBF16 ? (const void*)(up(input<bf16>(in, N, row)) + D) : up(in) + D;
        wide.row = row;
        wide.bias = up(bias);
        wide.out = hk;
        ltx_qk_norm_rope<DH, State><<<N, 128>>>(wide, none, D);
        check("the same from a GEMM's output", half_down(hk, yq.size()), y0, 0);
    }
    auto attention = [&](auto dh, const char* name) {
        constexpr int P = decltype(dh)::value;
        const int B = 2, Tq = 150, Tk = 139, E = H * P;
        auto h16 = [&](size_t n, float s) {
            std::vector<half> v(n);
            const V r = rnd(n, s);
            for (size_t i = 0; i < n; ++i) v[i] = __float2half(r[i]);
            return v;
        };
        const auto q = h16((size_t)B * H * Tq * P, 1.f), k = h16((size_t)B * H * Tk * P, 1.f),
                   v = h16((size_t)B * H * Tk * P, 1.f);
        const V g = rnd((size_t)B * Tq * H, .5f);
        X* o = dev<X>(input_size<X>(B * Tq, E));
        V y((size_t)B * Tq * E);
        for (int bh = 0; bh < B * H; ++bh)
            for (int t = 0; t < Tq; ++t) {
                std::vector<double> p(Tk), a(P);
                double mx = -1e30, sum = 0;
                for (int j = 0; j < Tk; ++j) {
                    double d = 0;
                    for (int i = 0; i < P; ++i)
                        d += (double)__half2float(q[((size_t)bh * Tq + t) * P + i]) *
                             __half2float(k[((size_t)bh * Tk + j) * P + i]);
                    p[j] = d / std::sqrt((double)P);
                    mx = std::fmax(mx, p[j]);
                }
                for (int j = 0; j < Tk; ++j) {
                    p[j] = std::exp(p[j] - mx);
                    sum += p[j];
                    for (int i = 0; i < P; ++i) a[i] += p[j] * __half2float(v[((size_t)bh * Tk + j) * P + i]);
                }
                const int n = bh / H * Tq + t, h = bh % H;
                for (int i = 0; i < P; ++i) y[(size_t)n * E + h * P + i] = (float)(a[i] / sum) * g[(size_t)n * H + h];
            }
        ltx_attn<X, P>
            <<<dim3((Tq + 127) / 128, B * H), 256, ltx25::attn_shared<P>()>>>(up(q), up(k), up(v), up(g), o, Tq, Tk,
                                                                              H);
        check(name, dense(down(o, input_size<X>(B * Tq, E)), B * Tq, E), dense(input<X>(y, B * Tq, E), B * Tq, E),
              2e-3);
    };
    attention(std::integral_constant<int, 128>{}, "attention, 128 per head");
    attention(std::integral_constant<int, 64>{}, "attention, 64 per head");
    ck(cudaGetLastError());
    block<X>(40, 150, type);
    block<X>(150, 40, type);
}

// Q8_0 matrices that are read again in every step are tiled on the CPU while they are copied: the values and scales the
// GEMM reads must be the card kernel's, also in the zero rows of a last band that is not full. K 16384: a band over 2 MB.
static void cpu_tiles() {
    using namespace ltx25;
    for (const auto [M, K] : {std::make_pair(4128, 4096), std::make_pair(300, 16384)}) {
        std::vector<char> rows((size_t)M * (K / 32) * 34);
        for (char& c : rows) c = (char)rng();
        const size_t n = (size_t)((M + 127) / 128) * (K / 64);
        WStage *card = dev<WStage>(n), *host = up(std::vector<WStage>(n, WStage{{1}, {{1.f}}}));
        const uint16_t* q = (const uint16_t*)up(rows);
        ltx_tile_rows<<<M, 64>>>(q, card, 0, K);
        Uploader U;
        U.add(host, rows.data(), rows.size(), -1, 0, K);
        U.run();
        const auto a = down(card, n), b = down(host, n);
        size_t wrong = 0;
        for (size_t i = 0; i < n; ++i) {
            wrong += memcmp(a[i].v, b[i].v, sizeof a[i].v) != 0;
            for (int j = 0; j < 256; ++j) wrong += memcmp(&a[i].s[j / 2][j % 2], &b[i].s[j / 2][j % 2], 2) != 0;
        }
        bad += wrong != 0;
        printf("%-34s %s, %zu differences (%d x %d)\n", "Q8_0 tiles made by the copy", wrong ? "FAILED" : "ok", wrong, M, K);
        cudaFree(card), cudaFree(host), cudaFree((void*)q);
    }
}

#ifndef _WIN32
// The limits that decide whether blocks are read again, from files laid out as Linux shows them.
static void limits() {
    using namespace ltx25;
    char tmp[] = "/tmp/ltx25-limits-XXXXXX";
    if (!mkdtemp(tmp)) exit(1);
    const std::string top = tmp, meminfo = top + "/meminfo", self = top + "/cgroup", root = top + "/fs";
    const auto put = [](const std::string& file, const std::string& text) {
        std::filesystem::create_directories(std::filesystem::path(file).parent_path());
        std::ofstream(file) << text << "\n";
    };
    const long long G = 1ll << 30;
    const auto n = [&](long long gib) { return std::to_string(gib * G); };
    int wrong = 0;
    const auto memory = [&](long long gib, const char* what) {
        const size_t got = memory_left(meminfo, self, root);
        if (got != (size_t)(gib * G)) printf("    %s: %zu bytes, not %lld GiB\n", what, got, gib), ++wrong;
    };
    put(meminfo, "MemTotal: 67108864 kB\nMemAvailable:    33554432 kB");
    put(self, "0::/a/b");
    put(root + "/a/b/memory.max", "max");
    memory(32, "v2, no limit");
    put(root + "/a/memory.max", n(8));
    put(root + "/a/memory.current", n(3));
    put(root + "/a/memory.stat", "anon 1\nfile 2\nactive_file " + n(1) + "\ninactive_file " + n(1));
    memory(7, "v2, a limit on the parent");
    put(root + "/a/memory.high", n(4));
    memory(3, "v2, memory.high below the limit");
    put(self, "0::/");
    memory(32, "v2, this cgroup is the root and has no limit");
    put(self, "5:memory:/docker/x\n3:cpu,cpuacct:/docker/x\n2:cpuset:/");
    put(root + "/memory/memory.limit_in_bytes", n(4));
    put(root + "/memory/memory.usage_in_bytes", n(1));
    put(root + "/memory/memory.stat", "total_active_file 0\ntotal_inactive_file 0");
    memory(3, "v1, the container's own tree mounted at the top");
    const int bound = usable_cpus(top + "/none", root);  // no cgroup: the CPUs this process is bound to
    const auto cpus = [&](int quota, const char* what) {
        const int got = usable_cpus(self, root), want = std::min(bound, quota);
        if (got != want) printf("    %s: %d CPUs, not %d\n", what, got, want), ++wrong;
    };
    cpus(1 << 20, "v1, no quota files");
    put(root + "/cpu/cpu.cfs_quota_us", "-1");
    put(root + "/cpu/cpu.cfs_period_us", "100000");
    cpus(1 << 20, "v1, no quota");
    put(root + "/cpu/cpu.cfs_quota_us", "300000");
    cpus(3, "v1 quota");
    put(self, "0::/a/b");
    put(root + "/a/b/cpu.max", "max 100000");
    cpus(1 << 20, "v2, no quota");
    put(root + "/a/cpu.max", "200000 100000");
    cpus(2, "v2, a quota on the parent");
    std::filesystem::remove_all(top);
    bad += wrong != 0;
    printf("%-34s %s\n", "memory and CPU limits", wrong ? "FAILED" : "ok");
    printf("    here: %.1f GiB of memory left, %d CPUs\n", memory_left() / (double)G, usable_cpus());
}
#endif

int main() {
    ltx25::allow_shared_memory();
    kernels<XStage>("Q8_0", GGML_TYPE_Q8_0);
    kernels<bf16>("BF16", GGML_TYPE_BF16);
    kernels<XStage>("Q4_K", GGML_TYPE_Q4_K);
    kernels<XStage>("Q5_K", GGML_TYPE_Q5_K);
    beside_other_kernels();
    cpu_tiles();
#ifndef _WIN32
    limits();
#endif
    failed_allocation();
    printf(bad ? "%d checks FAILED\n" : "all checks passed\n", bad);
    return bad != 0;
}

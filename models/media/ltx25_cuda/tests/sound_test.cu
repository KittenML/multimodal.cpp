// The vocoder's activation kernel against the reference's steps in double precision: repeat the ends, upsample by 2,
// SnakeBeta, repeat the ends, low-pass with stride 2. Lengths around the block size, with the filter in F32 and F16.
// Build and run in a patched edge-dit.cpp tree: nvcc -O2 -std=c++17 -use_fast_math -I src/core
// -I src/core/backend/ggml/cuda -I third_party/ggml/include <this file> -L <ggml libraries> -lggml-base -lgomp -ldl -o sound_test
#include "ed_cuda_ltx_decode.cu"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <random>
#include <vector>

template <class T>
static T* to_gpu(const std::vector<T>& v) {
    T* p = nullptr;
    cudaMalloc(&p, v.size() * sizeof(T));
    cudaMemcpy(p, v.data(), v.size() * sizeof(T), cudaMemcpyHostToDevice);
    return p;
}

template <class F>
static double largest_error(int T, int C, std::mt19937& gen) {
    std::normal_distribution<float> normal;
    std::vector<float> up(TAPS), x((T + 7) * C), alpha(C), beta(C), y(T * C);
    std::vector<F> down(TAPS);
    for (int k = 0; k < TAPS; ++k) {
        const float t = k - 5.5f, d = 0.19f * std::exp(-t * t / 7) * (1 + 0.1f * normal(gen));
        up[k] = 0.19f * std::exp(-t * t / 9) * (1 + 0.1f * normal(gen));
        if constexpr (std::is_same_v<F, half>) down[k] = __float2half(d); else down[k] = d;
    }
    for (auto& v : x) v = 3 * normal(gen);
    for (auto& v : alpha) v = normal(gen);
    for (auto& v : beta) v = normal(gen);
    const int64_t stride = T + 7;
    float *dx = to_gpu(x), *du = to_gpu(up), *da = to_gpu(alpha), *db = to_gpu(beta), *dy = to_gpu(y);
    F* dd = to_gpu(down);
    sound_activation<<<dim3((T + CHUNK - 1) / CHUNK, C), CHUNK>>>(dx, du, da, db, (const F*) dd, dy, stride, T);
    cudaMemcpy(y.data(), dy, y.size() * sizeof(float), cudaMemcpyDeviceToHost);
    for (void* p : {(void*) dx, (void*) du, (void*) da, (void*) db, (void*) dd, (void*) dy}) cudaFree(p);
    if (cudaGetLastError() != cudaSuccess) return INFINITY;

    double worst = 0;
    for (int c = 0; c < C; ++c) {
        std::vector<double> fine((T + 9) * 2 + TAPS, 0.0), s(2 * T);
        for (int i = 0; i < T + 10; ++i)
            for (int k = 0; k < TAPS; ++k) fine[2 * i + k] += 2.0 * x[c * stride + std::clamp(i - 5, 0, T - 1)] * up[k];
        const double a = std::exp((double) alpha[c]), b = std::exp((double) beta[c]) + 1e-9;
        for (int i = 0; i < 2 * T; ++i) s[i] = fine[i + 15] + std::pow(std::sin(a * fine[i + 15]), 2) / b;
        for (int i = 0; i < T; ++i) {
            double want = 0;
            for (int k = 0; k < TAPS; ++k) {
                double d;
                if constexpr (std::is_same_v<F, half>) d = __half2float(down[k]); else d = down[k];
                want += d * s[std::clamp(2 * i + k - 5, 0, 2 * T - 1)];
            }
            worst = std::max(worst, std::abs(want - y[c * T + i]) / (1 + 1 / b));
        }
    }
    return worst;
}

int main() {
    std::mt19937 gen(1);
    double f32 = 0, f16 = 0;
    for (int T : {1, 2, 5, 6, 255, 256, 257, 2420})
        for (int C : {1, 3, 40}) {
            f32 = std::max(f32, largest_error<float>(T, C, gen));
            f16 = std::max(f16, largest_error<half>(T, C, gen));
        }
    const bool ok = f32 < 2e-5 && f16 < 2e-5;
    printf("largest error: F32 filter %.1e, F16 filter %.1e: %s\n", f32, f16, ok ? "PASS" : "FAIL");
    return !ok;
}

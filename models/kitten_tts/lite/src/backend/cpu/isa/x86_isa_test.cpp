// The two x86_64 copies of the GEMM kernels (see ../x86_isa.hpp) on the same random inputs: every output bit must be
// the same, at 1 and at 4 threads. Exits 77 (skipped) on a CPU without AVX-512 + VNNI, which cannot run the second copy.
//   cmake --build <build dir> --target kt_x86_isa_test && ctest --test-dir <build dir>
#include "../x86_isa.hpp"
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <random>
#include <vector>
#ifdef _OPENMP
#include <omp.h>
#endif

#define KT_DECLARE(s)                                                                                                  \
    float* pack_weights_f32_##s(const float* w, int C_out, int K);                                                     \
    float* pack_merged_weights_f32_##s(const float* w, int C_out, int C_in, int kernel_size);                          \
    void free_packed_f32_##s(float* p);                                                                                \
    void sgemm_f32_##s(const float* A, const float* B_packed, const float* bias, float* C, bool relu, int M, int K,    \
                       int N, bool in_parallel, void* stream);                                                         \
    void conv1d_kfused_sgemm_f32_##s(const float* A, const float* B_merged, const float* bias, float* C, bool relu,    \
                                     int M, int K, int N, int kernel_size, int dilation, bool in_parallel,             \
                                     const float* residual);                                                           \
    int8_t* pack_weights_sdot_##s(const int8_t* w, int C_out, int K);                                                  \
    void free_packed_##s(int8_t* p);                                                                                   \
    void gemm_int8_##s(const int8_t* A, const int8_t* B_packed, const int64_t* eff_bias, const int32_t* req_mult,      \
                       const int32_t* req_exp, const float* req_scale_f, int8_t out_zp, void* C, bool is_float, int M, \
                       int K, int N, bool nchw_out, bool in_parallel, const int32_t* b_row_sums, void* stream);        \
    void gemm_int8_int32_##s(const int8_t* A, const int8_t* B_packed, int32_t* C, int M, int K, int N,                 \
                             const int32_t* b_row_sums, void* stream);                                                 \
    void gemm_int8_dequant_accum_##s(const int8_t* A, const int8_t* B_packed, float* C, int M, int K, int N,           \
                                     const float* w_scales, const float* row_scales, const float* bias,                \
                                     bool accumulate, const int32_t* b_row_sums, void* stream);
KT_DECLARE(avx2)
KT_DECLARE(avx512)
#undef KT_DECLARE

namespace {

int failures = 0;
int M = 0, K = 0, N = 0, threads = 1;

template <class T>
void same(const char* what, const std::vector<T>& a, const std::vector<T>& b)
{
    if (std::memcmp(a.data(), b.data(), a.size() * sizeof(T)) == 0) return;
    if (failures++ < 20) std::fprintf(stderr, "%s differs: M %d K %d N %d, %d thread(s)\n", what, M, K, N, threads);
}

std::mt19937 rng(1);

std::vector<float> random_f32(size_t n)
{
    std::uniform_real_distribution<float> d(-1.f, 1.f);
    std::vector<float> v(n);
    for (auto& x : v) x = d(rng);
    return v;
}

std::vector<int8_t> random_i8(size_t n, int lowest)
{
    std::uniform_int_distribution<int> d(lowest, 127);
    std::vector<int8_t> v(n);
    for (auto& x : v) x = (int8_t)d(rng);
    return v;
}

void fp32()
{
    const size_t out = (size_t)M * N;
    const std::vector<float> A = random_f32((size_t)(M + 64) * K), bias = random_f32(N), residual = random_f32(out);
    std::vector<float> a(out), b(out);

    const std::vector<float> W = random_f32((size_t)N * K);
    float* p2 = pack_weights_f32_avx2(W.data(), N, K);
    float* p512 = pack_weights_f32_avx512(W.data(), N, K);
    for (bool relu : {false, true}) {
        sgemm_f32_avx2(A.data(), p2, bias.data(), a.data(), relu, M, K, N, false, nullptr);
        sgemm_f32_avx512(A.data(), p512, bias.data(), b.data(), relu, M, K, N, false, nullptr);
        same("sgemm_f32", a, b);
    }
    free_packed_f32_avx2(p2);
    free_packed_f32_avx512(p512);

    for (int ks : {3, 7}) {
        const std::vector<float> Wk = random_f32((size_t)N * ks * K);
        float* m2 = pack_merged_weights_f32_avx2(Wk.data(), N, K, ks);
        float* m512 = pack_merged_weights_f32_avx512(Wk.data(), N, K, ks);
        for (int dilation : {1, 3}) {
            struct { bool relu; const float* residual; } const cases[] = {
                {false, nullptr}, {true, nullptr}, {false, residual.data()}};
            for (const auto& c : cases) {
                conv1d_kfused_sgemm_f32_avx2(A.data(), m2, bias.data(), a.data(), c.relu, M, K, N, ks, dilation, false,
                                             c.residual);
                conv1d_kfused_sgemm_f32_avx512(A.data(), m512, bias.data(), b.data(), c.relu, M, K, N, ks, dilation,
                                               false, c.residual);
                same("conv1d_kfused_sgemm_f32", a, b);
            }
        }
        free_packed_f32_avx2(m2);
        free_packed_f32_avx512(m512);
    }
}

void int8()
{
    const size_t out = (size_t)M * N;
    // The activation quantizer stays within [-127, 127]; weights may use the whole int8 range.
    const std::vector<int8_t> A = random_i8((size_t)M * K, -127), W = random_i8((size_t)N * K, -128);
    std::vector<int32_t> row_sums(N, 0);
    for (int n = 0; n < N; ++n)
        for (int k = 0; k < K; ++k) row_sums[n] += W[(size_t)n * K + k];
    std::vector<float> w_scales = random_f32(N), row_scales = random_f32(M);
    for (auto& x : w_scales) x = 0.001f + std::fabs(x) * 0.01f;
    for (auto& x : row_scales) x = 0.001f + std::fabs(x) * 0.01f;
    const std::vector<float> bias = random_f32(N), start = random_f32(out);
    const std::vector<int64_t> eff_bias(N, 0);

    int8_t* p2 = pack_weights_sdot_avx2(W.data(), N, K);
    int8_t* p512 = pack_weights_sdot_avx512(W.data(), N, K);

    std::vector<int32_t> i2(out), i512(out);
    gemm_int8_int32_avx2(A.data(), p2, i2.data(), M, K, N, row_sums.data(), nullptr);
    gemm_int8_int32_avx512(A.data(), p512, i512.data(), M, K, N, row_sums.data(), nullptr);
    same("gemm_int8_int32", i2, i512);

    std::vector<float> a(start), b(start);
    for (bool accumulate : {false, true}) {
        gemm_int8_dequant_accum_avx2(A.data(), p2, a.data(), M, K, N, w_scales.data(), row_scales.data(), bias.data(),
                                     accumulate, row_sums.data(), nullptr);
        gemm_int8_dequant_accum_avx512(A.data(), p512, b.data(), M, K, N, w_scales.data(), row_scales.data(),
                                       bias.data(), accumulate, row_sums.data(), nullptr);
        same("gemm_int8_dequant_accum", a, b);
    }

    gemm_int8_avx2(A.data(), p2, eff_bias.data(), nullptr, nullptr, w_scales.data(), 0, a.data(), true, M, K, N, false,
                   false, row_sums.data(), nullptr);
    gemm_int8_avx512(A.data(), p512, eff_bias.data(), nullptr, nullptr, w_scales.data(), 0, b.data(), true, M, K, N,
                     false, false, row_sums.data(), nullptr);
    same("gemm_int8", a, b);

    free_packed_avx2(p2);
    free_packed_avx512(p512);
}

}  // namespace

int main()
{
    if (!kt_x86_avx512_vnni_hw()) {
        std::puts("skipped: this CPU has no AVX-512 VNNI");
        return 77;
    }
    int cases = 0;
    for (int t : {1, 4}) {
        threads = t;
#ifdef _OPENMP
        omp_set_num_threads(t);
#endif
        for (int m : {1, 3, 8, 9, 33, 100})
            for (int k : {1, 3, 4, 5, 64, 127, 256})
                for (int n : {1, 7, 8, 9, 16, 17, 31, 32, 33, 64, 128, 255}) {
                    M = m, K = k, N = n;
                    fp32();
                    int8();
                    ++cases;
                }
    }
    std::printf("%d shapes, %d differences\n", cases, failures);
    return failures != 0;
}

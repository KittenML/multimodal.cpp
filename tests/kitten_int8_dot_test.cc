// Every int8 x int8 routine of a KittenTTS engine's ops/gemm.cpp against the scalar product, for all 65,536 (a, b) byte
// pairs (a: activation, b: weight). Built once per instruction-set level and engine (tests/CMakeLists.txt), each build
// with that level's compiler flags; a level this CPU lacks exits 77 (skipped).
#include "backend/cpu/ops/gemm.cpp"

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <vector>
#if defined(__x86_64__)
#include <cpuid.h>
#elif defined(__aarch64__) && defined(__linux__)
#include <asm/hwcap.h>
#include <sys/auxv.h>
#endif

namespace {

int g_failed = 0;

int8_t byte(int v) { return (int8_t)((v & 255) - 128); }

struct Pairs {
    std::vector<char> bad = std::vector<char>(65536, 0);
    long wrong_sums = 0;
    void note(int a, int b) { bad[(size_t)((a + 128) * 256 + b + 128)] = 1; }
    void report(const char* name, long total = 65536) {
        long n = 0;
        int first = -1;
        for (int i = 0; i < 65536; ++i)
            if (bad[(size_t)i]) { ++n; if (first < 0) first = i; }
        if (!n && !wrong_sums) { std::printf("  ok    %s: %ld pairs\n", name, total); return; }
        ++g_failed;
        std::printf("  WRONG %s: %ld of %ld pairs, %ld wrong mixed sums", name, n, total, wrong_sums);
        if (first >= 0) std::printf(" (first: a=%d b=%d)", first / 256 - 128, first % 256 - 128);
        std::printf("\n");
    }
};

// One matrix routine: run(A[M,K], W[N,K]) returns C[M,N]. Rows of A hold a, rows of W hold b, so C[m][n] = K * a * b:
// each pair alone, and twice side by side, where a 16-bit intermediate sum is largest. Mixed fill: the values change
// with k, so a product taken at the wrong position or lane shows. a_min: the smallest activation the routine takes.
template <class Run>
void check_matrix(const char* name, Run run, int a_min = -128) {
    static const int shapes[][3] = {  // M, N, K: every tile and tail loop of the AVX2, AVX-512 and NEON kernels
        {8, 16, 4}, {8, 32, 4}, {8, 48, 4}, {8, 80, 19}, {3, 16, 19}, {13, 50, 7}, {8, 8, 16}, {16, 256, 35},
        {1, 64, 67}, {5, 24, 3}};
    Pairs pairs;
    for (const auto& s : shapes) {
        const int M = s[0], N = s[1], K = s[2];
        for (int mixed = 0; mixed < 2; ++mixed) {
            std::vector<int8_t> A((size_t)M * K), W((size_t)N * K);
            for (int ia = 0; ia < 256; ia += M) {
                for (int m = 0; m < M; ++m)
                    for (int k = 0; k < K; ++k)
                        A[(size_t)m * K + k] = (int8_t)std::max<int>(a_min, byte(ia + m + mixed * 67 * k));
                for (int ib = 0; ib < 256; ib += N) {
                    for (int n = 0; n < N; ++n)
                        for (int k = 0; k < K; ++k) W[(size_t)n * K + k] = byte(ib + n + mixed * 101 * k);
                    const std::vector<double> C = run(A.data(), W.data(), M, K, N);
                    for (int m = 0; m < M; ++m)
                        for (int n = 0; n < N; ++n) {
                            long want = 0;
                            for (int k = 0; k < K; ++k) want += (long)A[(size_t)m * K + k] * (long)W[(size_t)n * K + k];
                            if (C[(size_t)m * N + n] == (double)want) continue;
                            if (mixed) ++pairs.wrong_sums;
                            else pairs.note(A[(size_t)m * K], W[(size_t)n * K]);
                        }
                }
            }
        }
    }
    pairs.report(name, (128 - a_min) * 256L);
}

std::vector<int32_t> row_sums(const int8_t* W, int N, int K) {
    std::vector<int32_t> sums((size_t)N, 0);
    for (int n = 0; n < N; ++n)
        for (int k = 0; k < K; ++k) sums[(size_t)n] += W[(size_t)n * K + k];
    return sums;
}

// The public entry points, without and with the weight row sums: the VNNI kernels run only with them, and calls
// without them take the signed x signed path.
void check_gemms() {
    for (int with_sums = 0; with_sums < 2; ++with_sums) {
        std::printf(" weight row sums: %s\n", with_sums ? "given" : "not given");
        check_matrix("gemm_int8", [&](const int8_t* A, const int8_t* W, int M, int K, int N) {
            const auto sums = row_sums(W, N, K);
            const std::vector<int64_t> bias((size_t)N, 0);
            const std::vector<float> scale((size_t)N, 1.f);
            std::vector<float> C((size_t)M * N);
            int8_t* packed = pack_weights_sdot(W, N, K);
            gemm_int8(A, packed, bias.data(), nullptr, nullptr, scale.data(), 0, C.data(), true, M, K, N, false, false,
                      with_sums ? sums.data() : nullptr, nullptr);
            free_packed(packed);
            return std::vector<double>(C.begin(), C.end());
        });
        check_matrix("gemm_int8_int32", [&](const int8_t* A, const int8_t* W, int M, int K, int N) {
            const auto sums = row_sums(W, N, K);
            std::vector<int32_t> C((size_t)M * N);
            int8_t* packed = pack_weights_sdot(W, N, K);
            gemm_int8_int32(A, packed, C.data(), M, K, N, with_sums ? sums.data() : nullptr, nullptr);
            free_packed(packed);
            return std::vector<double>(C.begin(), C.end());
        });
        check_matrix("gemm_int8_dequant_accum", [&](const int8_t* A, const int8_t* W, int M, int K, int N) {
            const auto sums = row_sums(W, N, K);
            // w_scales is padded to whole blocks of 8: the AVX2 kernel loads 8 of them even for a shorter last block.
            const std::vector<float> w_scales((size_t)(N + 7) / 8 * 8, 1.f), row_scales((size_t)M, 1.f);
            std::vector<float> C((size_t)M * N);
            int8_t* packed = pack_weights_sdot(W, N, K);
            gemm_int8_dequant_accum(A, packed, C.data(), M, K, N, w_scales.data(), row_scales.data(), nullptr, false,
                                    with_sums ? sums.data() : nullptr, nullptr);
            free_packed(packed);
            return std::vector<double>(C.begin(), C.end());
        });
    }
}

// The per-lane helpers, called as the kernels do: 4 activation bytes repeated in every lane, against 4 weights a lane.
#if defined(__AVX2__) || defined(__AVX512F__)
template <int LANES, class Dot>
void check_helper(const char* name, Dot dot) {
    Pairs pairs;
    for (int mixed = 0; mixed < 2; ++mixed)
        for (int ia = 0; ia < 256; ++ia)
            for (int ib = 0; ib < 256; ib += LANES) {
                // On the heap: with ASan, GCC 13 loads a 64-byte stack array as aligned, which it may not be.
                std::vector<int8_t> a(4 * LANES), b(4 * LANES);
                for (int l = 0; l < LANES; ++l)
                    for (int j = 0; j < 4; ++j) {
                        a[4 * l + j] = byte(ia + mixed * 67 * j);
                        b[4 * l + j] = byte(ib + l + mixed * 101 * j);
                    }
                std::vector<int32_t> got(LANES);
                dot(got.data(), a.data(), b.data());
                for (int l = 0; l < LANES; ++l) {
                    int32_t want = 0;
                    for (int j = 0; j < 4; ++j) want += (int32_t)a[4 * l + j] * (int32_t)b[4 * l + j];
                    if (got[l] == want) continue;
                    if (mixed) ++pairs.wrong_sums;
                    else pairs.note(a[0], b[4 * l]);
                }
            }
    pairs.report(name);
}

void check_helpers() {
    check_helper<8>("dpbssd_avx2", [](int32_t* out, const int8_t* a, const int8_t* b) {
        const __m256i r = dpbssd_avx2(_mm256_setzero_si256(), _mm256_loadu_si256((const __m256i*)a),
                                      _mm256_loadu_si256((const __m256i*)b));
        _mm256_storeu_si256((__m256i*)out, r);
    });
#ifdef __AVX512BW__
    check_helper<16>("dpbssd_avx512bw", [](int32_t* out, const int8_t* a, const int8_t* b) {
        const __m512i r = dpbssd_avx512bw(_mm512_setzero_si512(), _mm512_loadu_si512(a), _mm512_loadu_si512(b));
        _mm512_storeu_si512(out, r);
    });
#ifdef __AVX512VNNI__
    check_helper<16>("dpbssd_avx512bw<true>", [](int32_t* out, const int8_t* a, const int8_t* b) {
        const __m512i r = dpbssd_avx512bw<true>(_mm512_setzero_si512(), _mm512_loadu_si512(a), _mm512_loadu_si512(b));
        _mm512_storeu_si512(out, r);
    });
#endif
#endif
}
#elif defined(__ARM_NEON)
// The int8 tile of conv1d_int8_fused (MR rows x NR columns) and the single-row product of seqgemm_int8_matvec.
void check_helpers() {
#if !defined(__ARM_FEATURE_DOTPROD) && !defined(__ARM_FEATURE_MATMUL_INT8)
    // The Armv8.0 tile adds two products in int16, which holds them for activations in [-127, 127]. Its caller,
    // conv1d_int8_fused, quantizes the activations itself, to that range, so -128 is not an input here.
    const int a_min = -127;
#else
    const int a_min = -128;
#endif
    check_matrix("conv1d_int8_fused tile", [](const int8_t* A, const int8_t* W, int M, int K, int N) {
        std::vector<double> C((size_t)M * N);
        std::vector<int8_t> rows((size_t)KT_C1_MR * (K + 64), 0);  // the tile reads a few bytes past K
        int8_t* packed = pack_weights_c1i8(W, N, K);
        const size_t block = kt_c1i8_packed_bytes(KT_C1_NR, K);
        for (int m0 = 0; m0 < M; m0 += KT_C1_MR) {
            const int8_t* a[KT_C1_MR];
            for (int r = 0; r < KT_C1_MR; ++r) {
                int8_t* row = rows.data() + (size_t)r * (K + 64);
                std::memset(row, 0, (size_t)K + 64);
                if (m0 + r < M) std::memcpy(row, A + (size_t)(m0 + r) * K, (size_t)K);
                a[r] = row;
            }
            for (int n0 = 0; n0 < N; n0 += KT_C1_NR) {
                int32x4_t ra[8], rb[8];
                kt_c1_int_tile(a, packed + (size_t)(n0 / KT_C1_NR) * block, K, ra, rb);
                for (int r = 0; r < KT_C1_MR && m0 + r < M; ++r) {
                    int32_t v[8] = {0};
                    vst1q_s32(v, ra[r]);
                    if (KT_C1_NR == 8) vst1q_s32(v + 4, rb[r]);
                    for (int c = 0; c < KT_C1_NR && n0 + c < N; ++c) C[(size_t)(m0 + r) * N + n0 + c] = v[c];
                }
            }
        }
        free_packed(packed);
        return C;
    }, a_min);
    check_matrix("kt_int8_matvec_rows", [](const int8_t* A, const int8_t* W, int M, int K, int N) {
        std::vector<double> C((size_t)M * N);
        const std::vector<float> scale((size_t)N, 1.f);
        std::vector<float> out((size_t)N);
        for (int m = 0; m < M; ++m) {
            kt_int8_matvec_rows(W, A + (size_t)m * K, 1.f, scale.data(), nullptr, out.data(), K, N);
            for (int n = 0; n < N; ++n) C[(size_t)m * N + n] = out[(size_t)n];
        }
        return C;
    });
}
#else
void check_helpers() {}
#endif

bool cpu_has_level() {
#if defined(__x86_64__)
    __builtin_cpu_init();
    bool ok = __builtin_cpu_supports("avx2") && __builtin_cpu_supports("fma");
#ifdef __AVX512BW__
    ok = ok && __builtin_cpu_supports("avx512f") && __builtin_cpu_supports("avx512bw") &&
         __builtin_cpu_supports("avx512cd") && __builtin_cpu_supports("avx512dq") && __builtin_cpu_supports("avx512vl");
#endif
#ifdef __AVX512VNNI__
    ok = ok && __builtin_cpu_supports("avx512vnni");
#endif
#ifdef __AVXVNNI__
    unsigned a = 0, b = 0, c = 0, d = 0;
    ok = ok && __get_cpuid_count(7, 1, &a, &b, &c, &d) && (a & (1u << 4));
#endif
    return ok;
#elif defined(__aarch64__) && defined(__linux__)
#ifdef __ARM_FEATURE_DOTPROD
    if (!(getauxval(AT_HWCAP) & HWCAP_ASIMDDP)) return false;
#endif
#ifdef __ARM_FEATURE_MATMUL_INT8
    if (!(getauxval(AT_HWCAP2) & HWCAP2_I8MM)) return false;
#endif
    return true;
#else
    return true;  // Apple: built for the baseline of its own Macs
#endif
}

__attribute__((noinline)) int run_checks() {
    check_helpers();
    check_gemms();
    return g_failed ? 1 : 0;
}

}  // namespace

int main() {
    if (!cpu_has_level()) {
        std::printf("this CPU lacks the instructions this build uses: skipped\n");
        return 77;
    }
    return run_checks();
}

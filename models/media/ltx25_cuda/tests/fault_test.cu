// CUDA and cuBLAS calls that fail once, at chosen places of a clip. After each failure the caller must find no error
// left behind, be able to allocate, and have all memory back; the next clip must have the same bytes as before. Build
// and run: nvcc -O3 -std=c++17 -arch=native -I <ggml>/include fault_test.cu <ggml>/libggml-base.a -lcublas -lcublasLt
// -lgomp -o fault_test
// ./fault_test ltx-2.5-22b-dev-q8_0.gguf (or the bf16 file, on a card that can hold it)
#include <cublasLt.h>
#include <cublas_v2.h>
#include <atomic>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <random>
#include <string>
#include <thread>
#include <vector>
static const char* fail = "";                // which call fails
static std::atomic<int> left{-1}, calls{0};  // after how many of them; how many there were
static const std::thread::id home = std::this_thread::get_id();
static bool now_fails(const char* name) {
    if (strcmp(name, fail)) return false;
    ++calls;
    return left-- == 0;
}
static bool capturing(cudaStream_t s) {
    cudaStreamCaptureStatus c = cudaStreamCaptureStatusNone;
    cudaStreamIsCapturing(s, &c);
    return c != cudaStreamCaptureStatusNone;
}
__global__ void nothing() {}
template <class T>
static cudaError_t test_malloc(T** p, size_t n) {
    return cudaMalloc(p, now_fails("malloc") ? size_t(1) << 50 : n);
}
static cudaError_t test_copy(void* d, const void* s, size_t n, cudaMemcpyKind k, cudaStream_t st = nullptr) {
    const bool bad = std::this_thread::get_id() != home && now_fails("copy on an upload thread");
    return cudaMemcpyAsync(bad ? nullptr : d, s, n, k, st);
}
static cudaError_t test_launch(cudaGraphExec_t g, cudaStream_t s) {
    return cudaGraphLaunch(now_fails("graph launch") ? nullptr : g, s);
}
static cublasStatus_t test_create(cublasHandle_t* h) {
    return now_fails("cublasCreate") ? CUBLAS_STATUS_ALLOC_FAILED : cublasCreate(h);
}
static cublasStatus_t test_gemm(cublasHandle_t h, cublasOperation_t a, cublasOperation_t b, int m, int n, int k,
                                const float* x, const float* A, int la, const float* B, int lb, const float* y,
                                float* C, int lc) {
    cudaStream_t st;
    cublasGetStream(h, &st);
    const bool cap = capturing(st);
    if (now_fails(cap ? "cublasSgemm in capture" : "cublasSgemm in prepare")) return CUBLAS_STATUS_INTERNAL_ERROR;
    if (now_fails(cap ? "launch in capture" : "launch in prepare")) {  // no result, and only the last error tells
        nothing<<<1, 1 << 20, 0, st>>>();
        return CUBLAS_STATUS_SUCCESS;
    }
    return cublasSgemm(h, a, b, m, n, k, x, A, la, B, lb, y, C, lc);
}
template <class... Args>
static cublasStatus_t test_matmul(Args... args) {
    return now_fails("cublasLtMatmul") ? CUBLAS_STATUS_INTERNAL_ERROR : cublasLtMatmul(args...);
}
#define cudaMalloc test_malloc
#define cudaMemcpyAsync test_copy
#define cudaGraphLaunch test_launch
#undef cublasCreate
#define cublasCreate test_create
#undef cublasSgemm
#define cublasSgemm test_gemm
#define cublasLtMatmul test_matmul
#include "../ltx25_dit_api.cu"
#undef cudaMalloc

static int bad = 0;
static void expect(bool ok, const char* what) {
    if (!ok) printf("    FAILED: %s\n", what), ++bad;
}
static size_t free_bytes() {
    size_t f, t;
    cudaMemGetInfo(&f, &t);
    return f;
}
static void clean(size_t before) {
    expect(cudaGetLastError() == cudaSuccess, "an error is left behind");
    void* p = nullptr;
    expect(cudaMalloc(&p, 1 << 20) == cudaSuccess, "cannot allocate");
    cudaFree(p);
    expect(free_bytes() + (64 << 20) > before, "memory is not back");
}
int main(int argc, char** argv) {
    if (argc != 2) return printf("usage: fault_test DENOISER.gguf\n"), 2;
    const int W = 16, H = 8, F = 2, A = 26, T = 1024, S = 2;
    const size_t n = (size_t)W * H * F * 128 + (size_t)A * 128;
    std::mt19937 rng(7);
    std::normal_distribution<float> d;
    std::vector<float> x(n), c((size_t)T * 6144), u(c.size()), sigmas{1.f, .5f};
    for (auto* v : {&x, &c, &u})
        for (float& f : *v) f = d(rng);
    char error[256] = "";
    const size_t at_start = free_bytes();
    ltx25_dit* e = ltx25_dit_open(argv[1], 0, 0, error, sizeof error);
    if (!e) return printf("open: %s\n", error), 2;
    auto clip = [&](float shift, std::vector<float>& out) {
        std::vector<float> s = sigmas;
        s[1] += shift;  // another schedule
        ltx25_request q{W, H, F, A, T, S, 25.f, s.data(), c.data(), u.data(), nullptr};
        int r = ltx25_dit_begin(e, &q);
        out.assign(n * S, 0.f);
        for (int i = 0; i < S && !r; ++i) r = ltx25_dit_velocity(e, i, x.data(), 3.f, &out[n * i]);
        if (r) printf("    returned %d: %s\n", r, ltx25_dit_message(e));
        return r;
    };
    std::vector<float> want, got;
    if (clip(0, want)) return 2;
    // One pass must give what two passes with equal contexts give. Not to the bit: cuBLASLt can pick another algorithm
    // for another number of rows.
    const std::vector<float> uncond = u;
    u = c;
    if (clip(0, got)) return 2;
    std::vector<float> one(n);
    ltx25_request alone{W, H, F, A, T, S, 25.f, sigmas.data(), c.data(), nullptr, nullptr};
    expect(!ltx25_dit_begin(e, &alone) && !ltx25_dit_velocity(e, 0, x.data(), 3.f, one.data()), "one pass failed");
    double off = 0, size = 0;
    for (size_t i = 0; i < n; ++i) off += std::pow(one[i] - got[i], 2), size += std::pow(got[i], 2);
    printf("one pass against two equal ones: %.1e of the size\n", std::sqrt(off / size));
    expect(size > 0 && off <= 1e-6 * size, "one pass is different");
    u = uncond;
    unsigned long long graph_memory = 0;
    cudaDeviceGetGraphMemAttribute(0, cudaGraphMemAttrReservedMemHigh, &graph_memory);
    ltx25_dit_release(e);
    unsigned long long kept = 0;
    cudaDeviceGetGraphMemAttribute(0, cudaGraphMemAttrReservedMemCurrent, &kept);
    printf("graph memory: %llu bytes reserved, %llu after release\n", graph_memory, kept);
    const size_t before = free_bytes();
    // Opens the denoiser again and runs another schedule, so that the next clip has to compute its timestep tables.
    auto fresh = [&] {
        ltx25_dit_close(e);
        e = ltx25_dit_open(argv[1], 0, 0, error, sizeof error);
        clip(.1f, got);
    };
    auto run = [&](const char* name, int nth) {
        printf("%s, call %d\n", name, nth + 1);
        fresh();
        ltx25_dit_release(e);
        fail = name;
        left = nth;
        calls = 0;
        const int r = clip(0, got);
        fail = "";
        expect(calls > nth, "the call was never made");
        expect(r != 0, "the clip did not report the failure");
        ltx25_dit_release(e);
        clean(before);
        expect(clip(0, got) == 0 && got == want, "the next clip is different");
        ltx25_dit_release(e);
        clean(before);
    };
    fail = "malloc", left = -1, calls = 0;
    clip(.1f, got);  // computes the tables, as the failing clips do
    ltx25_dit_release(e);
    const int mallocs = calls;
    printf("%d allocations in a clip\n", mallocs);
    for (int i : {0, 5, mallocs / 2, mallocs * 3 / 4, mallocs - 3, mallocs - 2, mallocs - 1})
        run("malloc", i);  // the last: weights
    for (const char* s : {"cublasSgemm in prepare", "launch in prepare", "cublasSgemm in capture", "launch in capture",
                          "copy on an upload thread", "graph launch"})
        run(s, 0);
    run("launch in prepare", 4);
    run("graph launch", 1);
    fail = "cublasLtMatmul", left = -1, calls = 0;
    clip(.1f, got);
    ltx25_dit_release(e);
    if (calls) run("cublasLtMatmul", 100);  // BF16 weights
    printf("weights kept between clips\n");
    fresh();
    ltx25_dit_make_room(e, 0);
    const size_t beside = free_bytes(), weights = before - beside;
    expect(weights > size_t(10) << 30, "the weights are not kept");
    fail = "malloc", left = -1, calls = 0;
    expect(clip(0, got) == 0 && got == want, "a clip on kept weights is different");
    const int fewer = calls;
    expect(fewer < mallocs, "the weights were loaded again");
    ltx25_dit_make_room(e, beside);  // leaves no margin
    clean(before);
    for (int i : {0, fewer / 2, fewer - 1}) {  // the weights go, are loaded again, and the clip does not fail
        printf("malloc with kept weights, call %d of %d\n", i + 1, fewer);
        fresh();
        ltx25_dit_make_room(e, 0);
        fail = "malloc", left = i, calls = 0;
        const int r = clip(0, got);
        fail = "";
        expect(calls > i, "the call was never made");
        expect(r == 0 && got == want, "the clip after a failed allocation is different");
    }
    fresh();
    ltx25_dit_make_room(e, 0);
    fail = "launch in prepare", left = 0;
    expect(clip(0, got) != 0, "the clip did not report the failure");
    fail = "";
    clean(before);
    printf("cublasCreate at open\n");
    fail = "cublasCreate", left = 0;
    expect(!ltx25_dit_open(argv[1], 0, 0, error, sizeof error), "open did not report the failure");
    fail = "";
    clean(before);
    ltx25_dit_close(e);
    e = ltx25_dit_open(argv[1], 0, size_t(256) << 20, error, sizeof error);
    printf("256 MB limit\n");
    expect(e && clip(0, got) == 2, "a clip above the limit was not refused");
    ltx25_dit_close(e);
    e = ltx25_dit_open(argv[1], 0, weights + (size_t(8) << 30), error, sizeof error);
    printf("limit of 8 GB above the weights\n");
    expect(e && clip(0, got) == 0 && got == want, "a clip under the limit is different");
    ltx25_dit_make_room(e, size_t(3) << 30);
    expect(free_bytes() < before - weights / 2, "the weights are not kept under the limit");
    ltx25_dit_make_room(e, size_t(9) << 30);
    clean(before);
    ltx25_dit_close(e);
    const double held = ((double)at_start - free_bytes()) / (1 << 20);
    printf("device memory kept at the end: %.0f MB\n", held);  // code and cuBLAS
    expect(held < 512, "the driver keeps much more memory than before the first clip");
    printf(bad ? "%d checks FAILED\n" : "all checks passed\n", bad);
    return bad != 0;
}

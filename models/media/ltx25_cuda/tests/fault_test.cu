// CUDA, cuBLAS and file calls that fail once, at chosen places of a clip, uploads that take long, and another model
// beside the recording of a step. After each failure the caller must find no error left behind, be able to allocate, and
// have all memory back; the next clip must have the same bytes as before.
// Build and run: nvcc -O3 -std=c++17 -arch=native -I <ggml>/include fault_test.cu <ggml>/libggml-base.a -lcublas
// -lcublasLt -lgomp -o fault_test
// ./fault_test ltx-2.5-22b-dev-q8_0.gguf (or the bf16 file, on a card that can hold it)
#include <cublasLt.h>
#include <cublas_v2.h>
#include <unistd.h>
#include <atomic>
#include <cerrno>
#include <chrono>
#include <cmath>
#include <cstdlib>
#include <cstdio>
#include <cstring>
#include <random>
#include <string>
#include <thread>
#include <tuple>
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
// Slow uploads: the card waits 20 ms before some of the copies of the upload threads, of the loader's kernels and of the
// BF16 multiplications.
static bool slow = false;
static std::atomic<int> turn{0};
static void hold(cudaStream_t s, int every) {
    if (slow && turn++ % every == 0)
        cudaLaunchHostFunc(s, [](void*) { std::this_thread::sleep_for(std::chrono::milliseconds(20)); }, nullptr);
}
// Another model in this process: it uses the default stream and gives memory back while our step is recorded.
static bool neighbour = false;
static std::atomic<int> uses{0}, refused{0}, device_waits{0};
static void other_model() {
    void* p = nullptr;
    const size_t n = 64 << 20;
    ++uses;
    for (cudaError_t e : {cudaMalloc(&p, n), cudaMemset(p, 0, n), cudaFree(p), cudaDeviceGraphMemTrim(0)})
        if (e) ++refused;
}
static cudaError_t test_wait() {
    ++device_waits;
    return cudaDeviceSynchronize();
}
static cudaError_t test_memset(void* d, int v, size_t n, cudaStream_t s = nullptr) {
    if (s) hold(s, 16);
    return cudaMemsetAsync(d, v, n, s);
}
static ssize_t test_pread(int fd, void* d, size_t n, off_t o) {
    if (!now_fails("read")) return pread(fd, d, n, o);
    errno = EIO;
    return -1;
}
template <class T>
static cudaError_t test_malloc(T** p, size_t n) {
    return cudaMalloc(p, now_fails("malloc") ? size_t(1) << 50 : n);
}
static cudaError_t test_copy(void* d, const void* s, size_t n, cudaMemcpyKind k, cudaStream_t st = nullptr) {
    const bool bad = std::this_thread::get_id() != home && now_fails("copy on an upload thread");
    if (st) hold(st, k == cudaMemcpyHostToDevice ? 64 : 16);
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
    if (cap && neighbour) std::thread(other_model).join();
    if (now_fails(cap ? "cublasSgemm in capture" : "cublasSgemm")) return CUBLAS_STATUS_INTERNAL_ERROR;
    if (now_fails(cap ? "launch in capture" : "launch")) {  // no result, and only the last error tells
        nothing<<<1, 1 << 20, 0, st>>>();
        return CUBLAS_STATUS_SUCCESS;
    }
    return cublasSgemm(h, a, b, m, n, k, x, A, la, B, lb, y, C, lc);
}
template <class... Args>
static cublasStatus_t test_matmul(Args... args) {
    // Late kernels too: with BF16 the sound has its own stream, and its weights must not be replaced under it.
    const cudaStream_t st = std::get<sizeof...(args) - 1>(std::tie(args...));
    if (!capturing(st)) hold(st, 7);
    return now_fails("cublasLtMatmul") ? CUBLAS_STATUS_INTERNAL_ERROR : cublasLtMatmul(args...);
}
static size_t card_size = 0;  // what the card says it holds, 0 for the truth
static cudaError_t test_mem_info(size_t* free, size_t* total) {
    const cudaError_t e = cudaMemGetInfo(free, total);
    if (!e && card_size) *total = card_size;
    return e;
}
#define cudaMemGetInfo test_mem_info
#define cudaMalloc test_malloc
#define cudaMemcpyAsync test_copy
#define cudaMemsetAsync test_memset
#define cudaDeviceSynchronize test_wait
#define pread test_pread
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
static void spoil() {  // leaves no weights of an earlier clip in free memory
    void* p = nullptr;
    const size_t n = free_bytes() - (size_t(512) << 20);
    expect(cudaMalloc(&p, n) == cudaSuccess && cudaMemset(p, 0xff, n) == cudaSuccess, "cannot fill the memory");
    cudaFree(p);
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
    int W = 16, H = 8, F = 2;
    const int A = 26, T = 1024, S = 2;
    size_t n = (size_t)W * H * F * 128 + (size_t)A * 128;
    std::mt19937 rng(7);
    std::normal_distribution<float> d;
    std::vector<float> x(n), c((size_t)T * 6144), u(c.size()), sigmas{1.f, .5f};
    for (auto* v : {&x, &c, &u})
        for (float& f : *v) f = d(rng);
    char error[256] = "";
    const size_t at_start = free_bytes();
    ltx25_dit* e = ltx25_dit_open(argv[1], 0, 0, error, sizeof error);
    if (!e) return printf("open: %s\n", error), 2;
    int major = 0, minor = 0;
    cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, 0);
    cudaDeviceGetAttribute(&minor, cudaDevAttrComputeCapabilityMinor, 0);
    const int cc = major * 10 + minor, type = ltx25_dit_weights(e);
    // The smallest card, in GiB, that Q8_0 and BF16 run on.
    const int least = cc == 80 ? 38 : cc == 86 ? 23 : 0;
    if (type == GGML_TYPE_Q8_0) {
        printf("Q8_0 on cards of several sizes\n");
        for (int card : {22, 24, 40}) {
            card_size = size_t(card) << 30;
            ltx25_dit* d = ltx25_dit_open(argv[1], 0, 0, error, sizeof error);
            printf("    %d GiB card: %s\n", card, d ? "opens" : error);
            expect(!d == (card < least), "wrong");
            ltx25_dit_close(d);
        }
        card_size = 0;
    }
    if (type == GGML_TYPE_BF16) {
        printf("BF16 is read again in every step on 30 GiB or more, or under a limit below the card\n");
        using Case = std::tuple<int, int, int>;  // card GiB, limit GiB, streams
        for (auto [card, limit, streams] :
             std::vector<Case>{{22, 20, 1}, {24, 0, 0}, {24, 1000, 0}, {24, 20, 1}, {32, 0, 1}, {32, 1000, 1}, {40, 0, 1}}) {
            card_size = size_t(card) << 30;
            ltx25_dit* d = ltx25_dit_open(argv[1], 0, size_t(limit) << 30, error, sizeof error);
            printf("    %d GiB card, %d GiB limit: %d\n", card, limit, d ? ltx25_dit_for_small_cards(d) : -1);
            // where it cannot read blocks again it can never run, and does not open
            expect(streams && card >= least ? d && ltx25_dit_for_small_cards(d) : !d, "wrong");
            ltx25_dit_close(d);
        }
        card_size = 0;
    }
    int whole = 1;  // the first clip fails on a card that cannot hold every block: most checks need that
    size_t spike = 0;  // how far ltx25_dit_begin went below the free memory it left
    auto clip = [&](float shift, std::vector<float>& out) {
        std::vector<float> s = sigmas;
        s[1] += shift;  // another schedule
        ltx25_request q{W, H, F, A, T, S, 25.f, s.data(), c.data(), u.data(), nullptr, whole};
        std::atomic<bool> done{false};
        size_t low = free_bytes();
        std::thread watch([&] {
            while (!done) low = std::min(low, free_bytes()), std::this_thread::sleep_for(std::chrono::microseconds(200));
        });
        int r = ltx25_dit_begin(e, &q);
        done = true;
        watch.join();
        spike = free_bytes() - std::min(low, free_bytes());
        out.assign(n * S, 0.f);
        for (int i = 0; i < S && !r; ++i) r = ltx25_dit_velocity(e, i, x.data(), 3.f, &out[n * i]);
        if (r) printf("    returned %d: %s\n", r, ltx25_dit_message(e));
        return r;
    };
    std::vector<float> want, got;
    if (clip(0, want)) return 2;
    whole = 0;
    // One pass must give what two passes with equal contexts give. Not to the bit: cuBLASLt can pick another algorithm
    // for another number of rows. For BF16 weights some of its algorithms apply GELU to the BF16-rounded product (as
    // PyTorch does) and others to the F32 sum, which moves the result by more (3.6e-3 of its size on an A100).
    const double apart = ltx25_dit_weights(e) == GGML_TYPE_BF16 ? 1e-2 : 1e-3;
    const std::vector<float> uncond = u;
    u = c;
    if (clip(0, got)) return 2;
    std::vector<float> one(n);
    ltx25_request alone{W, H, F, A, T, S, 25.f, sigmas.data(), c.data(), nullptr, nullptr};
    expect(!ltx25_dit_begin(e, &alone) && !ltx25_dit_velocity(e, 0, x.data(), 3.f, one.data()), "one pass failed");
    double off = 0, size = 0;
    for (size_t i = 0; i < n; ++i) off += std::pow(one[i] - got[i], 2), size += std::pow(got[i], 2);
    printf("one pass against two equal ones: %.1e of the size\n", std::sqrt(off / size));
    expect(size > 0 && off <= apart * apart * size, "one pass is different");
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
        spoil();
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
    for (const char* s : {"cublasSgemm", "launch", "cublasSgemm in capture", "launch in capture",
                          "copy on an upload thread", "graph launch"})
        run(s, 0);
    run("launch", 4);
    // The first step reads the weights: failures before, between and after the blocks.
    auto count = [&](const char* name) {
        fresh();
        ltx25_dit_release(e);
        fail = name, left = -1, calls = 0;
        clip(0, got);
        ltx25_dit_release(e);
        return (int)calls;
    };
    const int sgemms = count("launch");  // the first step makes the last four
    for (int i : {sgemms - 4, sgemms - 1}) run("launch", i);
    const int reads = count("read"), copies = count("copy on an upload thread");
    for (int i : {0, reads / 2, reads - 1}) run("read", i);
    run("copy on an upload thread", copies / 2);
    if (const int n = count("cublasLtMatmul"))  // BF16 weights: while the step is recorded, then in the first step
        for (int i : {100, n * 3 / 4}) run("cublasLtMatmul", i);
    printf("no allocation after begin\n");
    ltx25_request first{W, H, F, A, T, S, 25.f, sigmas.data(), c.data(), u.data(), nullptr};
    std::vector<float> out(n);
    fail = "malloc", left = -1, calls = 0;
    expect(ltx25_dit_begin(e, &first) == 0, "begin failed");
    const int in_begin = calls;
    expect(ltx25_dit_velocity(e, 0, x.data(), 3.f, out.data()) == 0 && calls == in_begin, "the first step allocates");
    fail = "";
    if (!kWsl) {  // under WSL2 begin() reads them
        printf("the blocks are read by the first step, not before it\n");
        ltx25_dit_release(e);
        ltx25_request all = first;
        all.whole = 1;  // none read again in every step
        expect(ltx25_dit_begin(e, &all) == 0 && !e->m->loaded(), "begin read the blocks");
        expect(ltx25_dit_velocity(e, 0, x.data(), 3.f, out.data()) == 0 && e->m->loaded(), "the first step read none");
    }
    for (int how = 0; how < 3; ++how) {
        printf("cancelled before the first step, then %s\n", how == 0 ? "release" : how == 1 ? "make_room" : "nothing");
        ltx25_dit_release(e);
        spoil();
        expect(ltx25_dit_begin(e, &first) == 0, "begin failed");
        if (how == 0) ltx25_dit_release(e);
        if (how == 1) ltx25_dit_make_room(e, 0);
        // Under WSL2 begin() has read the blocks, so make_room(0) keeps them.
        if (how == 0 || (how == 1 && !kWsl)) clean(before);
        expect(clip(0, got) == 0 && got == want, "the next clip is different");
    }
    printf("a failed first step, then the next clip at once\n");
    ltx25_dit_release(e);
    fail = "read", left = reads / 2, calls = 0;
    expect(clip(0, got) != 0, "the clip did not report the failure");
    fail = "";
    expect(ltx25_dit_velocity(e, 1, x.data(), 3.f, out.data()) != 0, "a step without weights");
    expect(clip(0, got) == 0 && got == want, "the next clip is different");
    printf("slow uploads\n");
    ltx25_dit_release(e);
    spoil();
    slow = true;
    expect(clip(0, got) == 0 && got == want, "a clip with slow uploads is different");
    slow = false;
    printf("%d copies, fills and BF16 multiplications, some held back\n", (int)turn);
    printf("another model uses the default stream while the step is recorded\n");
    ltx25_dit_release(e);
    neighbour = true;
    expect(clip(0, got) == 0 && got == want, "the clip is different");
    neighbour = false;
    expect(uses > 0 && refused == 0, "the other model's calls failed");
    expect(device_waits == 0, "cudaDeviceSynchronize() would spoil the other model's recording");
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
    fail = "launch", left = 0;
    expect(clip(0, got) != 0, "the clip did not report the failure");
    fail = "";
    clean(before);
    // With room asked for another phase, the last blocks leave the card until the next first step reads them again.
    if (e->m->gives_back()) {
        auto given_up = [&] {
            fresh();
            ltx25_dit_make_room(e, size_t(1) << 30);
        };
        printf("the last blocks given up between clips\n");
        given_up();
        const size_t gave = free_bytes() - beside;
        expect(gave > weights / 10 && gave < weights / 4, "not an eighth of the weights was given up");
        fail = "malloc", left = -1, calls = 0;
        expect(clip(0, got) == 0 && got == want, "a clip after giving up blocks is different");
        const int again = calls;
        fail = "";
        expect(again < mallocs, "all weights were loaded again");
        for (int i : {0, again / 2, again - 1}) {
            printf("malloc after giving up blocks, call %d of %d\n", i + 1, again);
            given_up();
            fail = "malloc", left = i, calls = 0;
            const int r = clip(0, got);
            fail = "";
            expect(calls > i && r == 0 && got == want, "the clip after a failed allocation is different");
        }
        given_up();
        fail = "read", left = -1, calls = 0;
        clip(0, got);
        const int back = calls;  // the last of these reads is a block that was given up
        given_up();
        fail = "read", left = back - 1, calls = 0;
        expect(clip(0, got) != 0, "the clip did not report the failure");
        fail = "";
        clean(before);
        expect(clip(0, got) == 0 && got == want, "the next clip is different");
        ltx25_dit_release(e);
        clean(before);
    }
    printf("cublasCreate at open\n");
    fail = "cublasCreate", left = 0;
    expect(!ltx25_dit_open(argv[1], 0, 0, error, sizeof error), "open did not report the failure");
    fail = "";
    clean(before);
    ltx25_dit_close(e);
    e = ltx25_dit_open(argv[1], 0, size_t(256) << 20, error, sizeof error);
    printf("256 MB limit\n");
    expect(!e || clip(0, got) == 2, "a clip above the limit was not refused");  // no e: it can never run under it
    ltx25_dit_close(e);
    e = ltx25_dit_open(argv[1], 0, weights + (size_t(8) << 30), error, sizeof error);
    printf("limit of 8 GB above the weights\n");
    expect(e && clip(0, got) == 0 && got == want, "a clip under the limit is different");
    ltx25_dit_make_room(e, size_t(3) << 30);
    expect(free_bytes() < before - weights / 2, "the weights are not kept under the limit");
    ltx25_dit_make_room(e, size_t(9) << 30);
    clean(before);
    for (int part : {3, 1}) {
        ltx25_dit_close(e);
        e = ltx25_dit_open(argv[1], 0, weights * part / 4, error, sizeof error);
        if (!e || !ltx25_dit_for_small_cards(e)) continue;
        printf("%d/4 of the weights' memory: the other blocks are read again in every pass\n", part);
        whole = 1;
        expect(e && clip(0, got) == 2, "a clip that needs every block was not refused");
        whole = 0;
        expect(clip(0, got) == 0 && got == want, "a clip with streamed blocks is different");
        expect(ltx25_dit_weights(e) != GGML_TYPE_BF16 || spike < (size_t(256) << 20),
               "loading streamed blocks takes a buffer beside them");
        slow = true;
        expect(clip(0, got) == 0 && got == want, "a clip with streamed blocks and slow uploads is different");
        slow = false;
        ltx25_dit_release(e);
        clean(before);
    }
    ltx25_dit_close(e);
    e = ltx25_dit_open(argv[1], 0, 0, error, sizeof error);
    if (e && ltx25_dit_weights(e) == GGML_TYPE_BF16 && ltx25_dit_for_small_cards(e)) {
        printf("another program holds memory, then leaves: blocks read again are not kept\n");
        void* theirs = nullptr;
        expect(cudaMalloc(&theirs, free_bytes() - weights * 3 / 4) == cudaSuccess, "cannot take the memory");
        const size_t left_free = free_bytes();
        expect(clip(0, got) == 0 && got == want, "a clip with the default share is different");
        expect(left_free - free_bytes() < weights / 3, "more than the default share is used");
        ltx25_dit_make_room(e, 0);
        expect(left_free - free_bytes() < weights / 32, "blocks read again are kept");
        cudaFree(theirs);
        expect(clip(0, got) == 0 && got == want, "a clip planned again is different");
        ltx25_dit_make_room(e, 0);
        expect(before - free_bytes() > weights * 3 / 4, "all blocks fit now and they are not kept on the card");
        ltx25_dit_release(e);
        clean(before);
    }
    if (type == GGML_TYPE_Q8_0 && !kWsl) {
        printf("4,096 video tokens: 20 of the 48 blocks are read again in every step\n");
        setenv("ED_LTX_STREAM_Q8", "20", 1);  // on any card, not only where it is the default
        H = 16, F = 8;                        // 2,048 tokens in each of the two passes
        n = (size_t)W * H * F * 128 + (size_t)A * 128;
        x.resize(n);
        for (float& f : x) f = d(rng);
        ltx25_dit_close(e);
        e = ltx25_dit_open(argv[1], 0, 0, error, sizeof error);
        whole = 1;
        expect(clip(0, want) == 0 && e->m->blocks_read_again() == 0, "a clip that must stay whole reads blocks again");
        ltx25_dit_release(e);
        whole = 0;
        expect(clip(0, got) == 0 && e->m->blocks_read_again() == 20, "no blocks are read again");
        expect(got == want, "a clip with blocks read again is different");
        ltx25_dit_make_room(e, 0);  // the weights do not stay
        clean(before);
        const int allocs = count("malloc"), launches = count("launch"), reads = count("read"),
                  copies = count("copy on an upload thread");
        printf("%d allocations, %d reads, %d copies on upload threads\n", allocs, reads, copies);
        for (int i : {0, allocs / 2, allocs - 1}) run("malloc", i);
        run("cublasSgemm", 0);
        for (int i : {0, launches - 4, launches - 1}) run("launch", i);
        // Before the last block that is read ahead, which no step uses (below).
        for (int i : {0, reads / 4, reads / 2, reads * 3 / 4}) run("read", i);
        for (int i : {0, copies / 4, copies / 2, copies * 3 / 4}) run("copy on an upload thread", i);
        // The last step reads the first block ahead for a pass that never comes: its failure must not matter.
        for (auto [name, total] : {std::pair{"read", reads}, std::pair{"copy on an upload thread", copies}}) {
            printf("%s, the last one\n", name);
            fresh();
            ltx25_dit_release(e);
            spoil();
            fail = name, left = total - 1, calls = 0;
            expect(clip(0, got) == 0 && got == want, "the clip is different");
            ltx25_dit_release(e);  // waits for the reader
            expect(calls >= total, "the call was never made");
            fail = "";
            clean(before);
            expect(clip(0, got) == 0 && got == want, "the next clip is different");
        }
        ltx25_request big{W, H, F, A, T, S, 25.f, sigmas.data(), c.data(), u.data(), nullptr};
        for (int how = 0; how < 3; ++how) {
            printf("cancelled before the first step, then %s\n", how == 0   ? "release"
                                                                : how == 1 ? "make_room"
                                                                           : "nothing");
            ltx25_dit_release(e);
            spoil();
            expect(ltx25_dit_begin(e, &big) == 0 && e->m->blocks_read_again() == 20, "begin failed");
            if (how == 0) ltx25_dit_release(e);
            if (how == 1) ltx25_dit_make_room(e, 0);
            if (how < 2) clean(before);
            expect(clip(0, got) == 0 && got == want, "the next clip is different");
        }
        printf("a read fails in the second step, then the next clip on the weights that stayed\n");
        ltx25_dit_release(e);
        std::vector<float> first_step(n);
        expect(ltx25_dit_begin(e, &big) == 0, "begin failed");
        expect(ltx25_dit_velocity(e, 0, x.data(), 3.f, first_step.data()) == 0, "the first step failed");
        fail = "read", left = 5, calls = 0;
        expect(ltx25_dit_velocity(e, 1, x.data(), 3.f, first_step.data()) != 0, "the step did not report the failure");
        fail = "";
        expect(clip(0, got) == 0 && got == want, "the next clip is different");
        printf("slow uploads\n");
        ltx25_dit_release(e);
        spoil();
        slow = true;
        expect(clip(0, got) == 0 && got == want, "a clip with slow uploads is different");
        slow = false;
        ltx25_dit_make_room(e, 0);
        clean(before);
    }
    ltx25_dit_close(e);
    const double held = ((double)at_start - free_bytes()) / (1 << 20);
    printf("device memory kept at the end: %.0f MB\n", held);  // code and cuBLAS
    expect(held < 512, "the driver keeps much more memory than before the first clip");
    printf(bad ? "%d checks FAILED\n" : "all checks passed\n", bad);
    return bad != 0;
}

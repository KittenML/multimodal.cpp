// LTX-2.5 video+audio denoiser on CUDA, and on HIP for Radeon RX 7000 and 9000. Written from Lightricks' LTX-2 reference
// (c3a7efb): model.py, transformer.py, transformer_args.py, rope.py. Precision: Q8_0 weights with Q8_0-quantized inputs,
// Q4_K and Q5_K weights as in ltx_kquant.cuh with the same inputs, or BF16 weights with BF16 inputs, and F32 sums, which a
// BF16 multiplication rounds to BF16 (HIP: Q8_0, Q5_K and Q4_K weights, widened to F16, with F16 inputs and F32 sums);
// attention F16 q/k/v with F32 sums; everything else F32.
#pragma once
#include "ltx_block_kernels.cuh"
#ifndef __HIP__
#include "ltx_kquant.cuh"
#include <cublasLt.h>
#include <cublas_v2.h>
#endif
#include <gguf.h>
#ifdef _WIN32
#include <windows.h>
#include "utils/windows_files.h"
#else
#include <dlfcn.h>
#include <fcntl.h>
#include <sched.h>
#include <sys/stat.h>
#include <unistd.h>
#endif
#include <algorithm>
#include <array>
#include <atomic>
#include <cerrno>
#include <chrono>
#include <cmath>
#include <cstring>
#include <exception>
#include <functional>
#include <future>
#include <map>
#include <memory>
#include <stdexcept>
#include <string>
#include <thread>
#include <type_traits>
#include <vector>

namespace ltx25 {
struct OutOfMemory : std::runtime_error {
    explicit OutOfMemory(const char* s = "this clip does not fit in free device memory") : std::runtime_error(s) {}
};
// CUDA keeps each thread's last error until it is read. After an error we hand the clip over, and ggml would take ours
// for its own and abort, so read it before throwing.
inline void ck(cudaError_t e, const char* f, int l) {
    if (e == cudaSuccess) return;
    cudaGetLastError();
    if (e == cudaErrorMemoryAllocation) throw OutOfMemory();
    throw std::runtime_error(std::string(f) + ":" + std::to_string(l) + ": " + cudaGetErrorString(e));
}
inline void ck(cublasStatus_t e, const char* f, int l) {
    if (e == CUBLAS_STATUS_SUCCESS) return;
    cudaGetLastError();
    if (e == CUBLAS_STATUS_ALLOC_FAILED) throw OutOfMemory();
    throw std::runtime_error(std::string(f) + ":" + std::to_string(l) + ": " + cublasGetStatusString(e));
}
#define LTX_CK(x) ::ltx25::ck((x), __FILE__, __LINE__)
constexpr int kH = 32, kDV = 4096, kDA = 2048, kBlocks = 48;

struct Src {  // a tensor in the GGUF file; ggml type and dimension order
    int type;
    int64_t ne[4];
    size_t bytes;
    int fd;
    size_t off;
};
using Find = std::function<Src(const std::string&)>;

struct Piece {  // of a tensor, from mem or from a file to the device
    char* dst;
    const char* mem;
    int fd;
    size_t off, n;
    int K = 0;  // CUDA, Q8_0 rows of this width: they arrive as the GEMM's tiles
};

// ---- device memory, freed together ----
// Free memory is checked first: Windows and WSL do not fail an allocation that is too big, they move some process's
// memory to system RAM and everything slows down. There CUDA does not count what other programs hold; NVML does.
constexpr size_t kMargin = 256u << 20;
#ifdef __HIP__
constexpr bool kWsl = false;  // the rule is made for and measured on NVIDIA cards
#elif defined(_WIN32)
constexpr bool kWsl = true;  // the same driver model
#else
inline const bool kWsl = access("/dev/dxg", F_OK) == 0;
#endif
inline void* nvml(const char* name) {
#ifdef _WIN32
    static const HMODULE lib = LoadLibraryExW(L"nvml.dll", nullptr, LOAD_LIBRARY_SEARCH_SYSTEM32);
    return lib ? (void*)GetProcAddress(lib, name) : nullptr;
#else
    static void* const lib = dlopen("libnvidia-ml.so.1", RTLD_NOW);
    return lib ? dlsym(lib, name) : nullptr;
#endif
}
inline void* nvml_card() {  // one denoiser per process, so one card
    static void* const card = []() -> void* {
        const auto init = (int (*)())nvml("nvmlInit_v2");
        const auto find = (int (*)(const char*, void**))nvml("nvmlDeviceGetHandleByPciBusId_v2");
        int gpu;
        char bus[32];
        void* c = nullptr;
        LTX_CK(cudaGetDevice(&gpu));
        LTX_CK(cudaDeviceGetPCIBusId(bus, sizeof bus, gpu));
        return init && find && !init() && !find(bus, &c) ? c : nullptr;
    }();
    return card;
}
inline size_t nvml_free() {
    struct {
        unsigned long long total, free, used;
    } m{};
    static const auto get = (int (*)(void*, void*))nvml("nvmlDeviceGetMemoryInfo");
    if (!get || !nvml_card() || get(nvml_card(), &m)) throw std::runtime_error("NVML does not tell how much GPU memory is free");
    return m.free;
}
// Moves this thread to the cores next to the card, if it may run on four or more of them. On a computer with two sockets
// the card reads the other one's memory at 16 to 18 GB/s instead of 26. With one socket, or on Radeon (no NVML), nothing
// changes. Nor on Windows.
inline void near_card() {
#ifndef _WIN32
    static const cpu_set_t cores = [] {
        const auto get = (int (*)(void*, unsigned, unsigned long*))nvml("nvmlDeviceGetCpuAffinity");
        cpu_set_t mine, card;
        CPU_ZERO(&mine);
        CPU_ZERO(&card);
        if (get && nvml_card() && !get(nvml_card(), sizeof card / sizeof(long), (unsigned long*)&card))
            sched_getaffinity(0, sizeof mine, &mine);
        CPU_AND(&card, &card, &mine);
        return card;
    }();
    if (CPU_COUNT(&cores) >= 4) sched_setaffinity(0, sizeof cores, &cores);
#endif
}
#ifndef _WIN32
// The first number in `file`, or the one after `key` on its line; `none` if there is none: no file, no such line, "max".
inline long long read_number(const std::string& file, const char* key = "", long long none = -1) {
    long long v = none;
    if (FILE* f = fopen(file.c_str(), "r")) {
        const size_t k = strlen(key);
        for (char line[128]; fgets(line, sizeof line, f);)
            if (!strncmp(line, key, k) && (!k || line[k] == ' ')) {
                if (sscanf(line + k, "%lld", &v) != 1) v = none;
                break;
            }
        fclose(f);
    }
    return v;
}
// f(directory) for this process's cgroup and each one above it. A line of /proc/self/cgroup is "0::/path" under cgroup
// v2; under v1 there is one such as "4:memory:/path" for each controller.
template <class F>
inline void each_cgroup(const std::string& root, const std::string& self, const std::string& controller, F f) {
    FILE* in = fopen(self.c_str(), "r");
    if (!in) return;
    for (char line[1024]; fgets(line, sizeof line, in);) {
        const std::string s(line, strcspn(line, "\n"));
        const size_t a = s.find(':'), b = a == std::string::npos ? a : s.find(':', a + 1);
        if (b == std::string::npos) continue;
        const std::string names = s.substr(a + 1, b - a - 1);
        if (!names.empty() && ("," + names + ",").find("," + controller + ",") == std::string::npos) continue;
        const std::string tree = names.empty() ? root : root + "/" + controller;
        for (std::string path = s.substr(b + 1);;) {
            f(tree + path);
            const size_t up = path.rfind('/');
            if (up == std::string::npos) break;
            path.resize(up);
        }
    }
    fclose(in);
}
// What this process may still take without swapping: MemAvailable, and in a container no more than the limit of its
// cgroup, or of one above, leaves. The cgroup's cache of files counts as free.
inline size_t memory_left(const std::string& meminfo = "/proc/meminfo", const std::string& self = "/proc/self/cgroup",
                          const std::string& root = "/sys/fs/cgroup") {
    long long left = std::max(read_number(meminfo, "MemAvailable:"), 0ll) << 10;
    each_cgroup(root, self, "memory", [&](const std::string& d) {
        long long max = read_number(d + "/memory.max"), high = read_number(d + "/memory.high"), used, cache;
        if (high >= 0 && (max < 0 || high < max)) max = high;
        const std::string stat = d + "/memory.stat";
        if (max >= 0) {
            used = read_number(d + "/memory.current", "", 0);
            cache = read_number(stat, "active_file", 0) + read_number(stat, "inactive_file", 0);
        } else if ((max = read_number(d + "/memory.limit_in_bytes")) >= 0) {  // v1, where no limit is a huge number
            used = read_number(d + "/memory.usage_in_bytes", "", 0);
            cache = read_number(stat, "total_active_file", 0) + read_number(stat, "total_inactive_file", 0);
        } else
            return;
        left = std::min(left, std::max(max - std::max(used - cache, 0ll), 0ll));  // v1 without a limit: a huge max
    });
    return (size_t)left;
}
// The CPUs this process may use: those it is bound to, and no more than the CPU time its cgroups grant.
inline int usable_cpus(const std::string& self = "/proc/self/cgroup", const std::string& root = "/sys/fs/cgroup") {
    cpu_set_t set;
    long long n = sched_getaffinity(0, sizeof set, &set) ? 0 : CPU_COUNT(&set);
    each_cgroup(root, self, "cpu", [&](const std::string& d) {
        long long quota = -1, period = 0;
        if (FILE* f = fopen((d + "/cpu.max").c_str(), "r")) {  // v2: "400000 100000", or "max 100000"
            if (fscanf(f, "%lld %lld", &quota, &period) != 2) quota = -1;
            fclose(f);
        } else {
            quota = read_number(d + "/cpu.cfs_quota_us");  // -1: none
            period = read_number(d + "/cpu.cfs_period_us");
        }
        if (quota >= 0 && period > 0) n = std::min(n, quota / period);
    });
    return (int)n;
}
#endif
#if !defined(__HIP__) && !defined(_WIN32)
// Whether a denoise step can read 8 GB of weights again without waiting long for them. Measured only on an RTX 4090
// behind PCIe 4 x16. With 8 to 16 CPUs of a Core i5-13400 the default clip took about 1 % longer; with 4 of them 5 % (two
// P-cores) to 56 % (four E-cores) longer.
inline bool can_reread() {
    const auto name = (int (*)(void*, char*, unsigned))nvml("nvmlDeviceGetName");
    const auto gen = (int (*)(void*, unsigned*))nvml("nvmlDeviceGetMaxPcieLinkGeneration");
    const auto width = (int (*)(void*, unsigned*))nvml("nvmlDeviceGetCurrPcieLinkWidth");
    char card[96] = "";
    unsigned g = 0, w = 0;
    return name && gen && width && nvml_card() && !name(nvml_card(), card, sizeof card) &&
           !strcmp(card, "NVIDIA GeForce RTX 4090") && !gen(nvml_card(), &g) && !width(nvml_card(), &w) && g >= 4 &&
           w >= 16 && usable_cpus() >= 8;
}
#endif
// 16 GiB to be had, so that the weights file can stay cached while the clip is made. A margin, not a measured limit:
// with the file read from the NVMe disk in every step a clip took 33 s instead of 17.
inline bool ram_for_cache() {
#ifdef _WIN32
    return false;  // the blocks are not read again there
#else
    return memory_left() >= size_t{16} << 30;
#endif
}
// Whether another program computes on the card: NVML's utilization, averaged because a program can pause for a moment. Our
// own work has to leave the reading first. A free card shows 1 to 2 %. The answer is kept for ten seconds.
inline bool nvml_busy() {
    using Clock = std::chrono::steady_clock;
    static const auto get = (int (*)(void*, void*))nvml("nvmlDeviceGetUtilizationRates");
    static Clock::time_point until;
    static bool busy = false;
    if (Clock::now() < until) return busy;
    constexpr int kReadings = 15;
    unsigned percent[2]{}, sum = 0;  // GPU, memory
    std::this_thread::sleep_for(std::chrono::seconds(1));
    for (int i = 0; i < kReadings; ++i) {
        std::this_thread::sleep_for(std::chrono::milliseconds(100));
        if (get && nvml_card() && !get(nvml_card(), percent)) sum += percent[0];
    }
    until = Clock::now() + std::chrono::seconds(10);
    return busy = sum > 5 * kReadings;
}
// Under Windows and WSL2 memory of other programs counts only while they compute: Windows moves an idle program's memory out.
inline bool has_room(size_t n) {
    size_t f, t;
    LTX_CK(cudaMemGetInfo(&f, &t));
    return f >= n && !(kWsl && nvml_free() < n && nvml_busy());
}
inline void* device_alloc(size_t n) {
    if (!has_room(n + kMargin)) throw OutOfMemory();
    void* d;
    LTX_CK(cudaMalloc(&d, n));
    return d;
}
// Waits for the work of a stream. Not cudaDeviceSynchronize(): it fails while another model of this process records its
// step, and spoils the recording. On HIP nothing is recorded, and part of the work runs on the default stream.
inline cudaError_t finish([[maybe_unused]] cudaStream_t s) {
#ifdef __HIP__
    return cudaDeviceSynchronize();
#else
    return cudaStreamSynchronize(s);
#endif
}

struct Pool {
    Pool() = default;
    Pool(const Pool&) = delete;
    std::vector<void*> p;
    size_t bytes = 0;
    char* arena = nullptr;
    size_t used = 0, cap = 0;
    bool plan = false;  // plan: only add up sizes, so one exact arena can follow; with an arena: also say where
    cudaStream_t st = nullptr;            // what fills the memory runs here
    std::vector<Piece>* later = nullptr;  // matrices are not read now but listed here
    void* raw(size_t n) {
        n = (std::max<size_t>(n, 16) + 255) & ~size_t(255);
        bytes += n;
        if (plan && !arena) return nullptr;
        if (arena) {
            if (used + n > cap) throw std::runtime_error("LTX-2.5: weight arena is too small");
            void* d = arena + used;
            used += n;
            return d;
        }
        void* d = device_alloc(n);
        p.push_back(d);
        return d;
    }
    void reserve(size_t n) {  // one allocation for the next n bytes
        p.push_back(arena = (char*)device_alloc(n));
        cap = n;
        used = 0;
        plan = false;
    }
    template <class T>
    T* get(size_t n) {
        T* d = (T*)raw(n * sizeof(T));
        if (!plan) LTX_CK(cudaMemsetAsync(d, 0, n * sizeof(T), st));
        return d;
    }
    void clear() {
        for (void* d : p) cudaFree(d);
        p.clear();
        bytes = used = cap = 0;
        arena = nullptr;
        later = nullptr;
        plan = false;
    }
    ~Pool() { clear(); }
};

#ifndef __HIP__
// Q8_0 rows (34-byte groups: F16 scale + 32 int8) -> the GEMM's 128-row x 64-column tiles. One CTA per row. A group is
// read as 9 aligned words and its values are stored 16 bytes at a time: 2-byte loads and stores ran at a quarter of the
// speed, and blocks that are read again are tiled in every step.
__global__ void ltx_tile_rows(const uint16_t* __restrict__ q, WStage* __restrict__ out, int m0, int K) {
    const int m = m0 + blockIdx.x, l = m & 127, nk = K / 64;
    const uint32_t* row = (const uint32_t*)(q + (size_t)blockIdx.x * (K / 32) * 17);  // 4-byte aligned: K / 32 is even
    for (int k = threadIdx.x; k < K / 32; k += blockDim.x) {
        const bool odd = k & 1;  // the group starts at byte 0 (even k) or 2 (odd k) of its first word
        const uint32_t* s = row + (k * 34 >> 2);
        uint32_t x[9];
#pragma unroll
        for (int i = 0; i < 9; ++i) x[i] = s[i];  // ends at the group's last byte (odd) or 2 bytes into the next group
        WStage& w = out[(size_t)(m >> 7) * nk + (k >> 1)];
        *(uint16_t*)&w.s[l][k & 1] = (uint16_t)(odd ? x[0] >> 16 : x[0]);
#pragma unroll
        for (int h = 0; h < 2; ++h) {
            const uint32_t* v = x + 4 * h;
            uint4 d;
            d.x = odd ? v[1] : __funnelshift_r(v[0], v[1], 16);
            d.y = odd ? v[2] : __funnelshift_r(v[1], v[2], 16);
            d.z = odd ? v[3] : __funnelshift_r(v[2], v[3], 16);
            d.w = odd ? v[4] : __funnelshift_r(v[3], v[4], 16);
            *(uint4*)&w.v[swz(l, (k & 1) * 2 + h)] = d;
        }
    }
}

// ltx_tile_rows on the CPU, for the blocks that are read again in every step: tiling them on the card cost 14 ms of its
// memory bandwidth per step. A band of 128 rows takes as many bytes as its tiles, so the copy to the card can do it.
inline void tile_q8(const char* q, WStage* out, int rows, int K) {
    for (int m = 0; m < rows; ++m) {
        WStage* band = out + (size_t)(m >> 7) * (K / 64);
        for (int k = 0; k < K / 32; ++k, q += 34) {
            WStage& w = band[k >> 1];
            memcpy(&w.s[m & 127][k & 1], q, 2);
            for (int h = 0; h < 2; ++h) memcpy(&w.v[swz(m & 127, (k & 1) * 2 + h)], q + 2 + 16 * h, 16);
        }
    }
}
#endif

__global__ void ltx_widen(const uint16_t* q, float* out, size_t n) {  // BF16 -> F32, exact
    for (size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x; i < n; i += (size_t)gridDim.x * blockDim.x)
        out[i] = __int_as_float((int)((uint32_t)q[i] << 16));
}

// Host -> device. Each thread reads 2 MB into its own pinned buffer and sends it while it reads the next 2 MB. Pieces
// this small stay in the CPU cache: 30 GB/s from the page cache on a Ryzen 9950X3D, against 21 GB/s with two 64 MB
// buffers, which go out to RAM and back. Write-combined memory goes the same way: 22 against 31 GB/s on a Ryzen 9950X.
// Only on an EPYC with eight memory channels it is faster, 26 against 22 GB/s.
struct Uploader {
    Uploader(const Uploader&) = delete;
#ifdef __HIP__
    // Under WSL a copy waits about 15 ms while kernels run, whatever its size. So one thread sends long stretches:
    // tensors side by side on the device go together.
    static constexpr int kThreads = 1;
    static constexpr size_t kPiece = 64u << 20, kBuffer = kPiece;
    static constexpr bool kJoin = true;
#else
    static constexpr int kThreads = 4;
    static constexpr size_t kPiece = 2u << 20;
    static constexpr size_t kBuffer = 2 * kPiece;  // 128 rows of 16384 Q8_0 values are 2.2 MB
    static constexpr bool kJoin = false;
#endif
    char *pin = nullptr, *scratch = nullptr;
    size_t cap = 0;
    cudaStream_t st[kThreads];
    cudaStream_t user = nullptr;  // what reads scratch and fills the targets runs here
    cudaEvent_t ev[kThreads][2];
    std::vector<Piece> todo;
    std::vector<Src> want;
    std::map<size_t, char*> held;  // file offset -> tensor in scratch
    Uploader() {
        int gpu;
        LTX_CK(cudaGetDevice(&gpu));
        std::async(std::launch::async, [&] {  // the memory comes from the socket of the thread that asks for it
            LTX_CK(cudaSetDevice(gpu));
            near_card();
            LTX_CK(cudaHostAlloc((void**)&pin, kThreads * 2 * kBuffer, 0));
        }).get();
        for (int i = 0; i < kThreads; ++i) {
            LTX_CK(cudaStreamCreate(&st[i]));
            for (auto& e : ev[i]) LTX_CK(cudaEventCreate(&e));
        }
    }
    ~Uploader() {
        release();
        for (int i = 0; i < kThreads; ++i) {
            cudaStreamDestroy(st[i]);
            for (auto& e : ev[i]) cudaEventDestroy(e);
        }
        cudaFreeHost(pin);
    }
    void release() {
        finish(user);
        cudaFree(scratch);
        scratch = nullptr;
        cap = 0;
        held.clear();
    }
    char* tmp(size_t n) {
        if (n > cap) {
            release();
            scratch = (char*)device_alloc(n);
            cap = n;
        }
        return scratch;
    }
    void add(void* dst, const void* mem, size_t n, int fd = -1, size_t off = 0, int K = 0) {
        size_t piece = kPiece;
        if (K) {  // whole bands of 128 rows, which become whole tiles
            const size_t band = (size_t)K / 32 * 34 * 128;
            piece = band * std::max<size_t>(1, kPiece / band);
            if (piece > kBuffer) throw std::runtime_error("LTX-2.5: a row of the weights is too long");
        }
        for (size_t o = 0; o < n; o += piece)
            todo.push_back(
                {(char*)dst + o, mem ? (const char*)mem + o : nullptr, fd, off + o, std::min(piece, n - o), K});
    }
    void run(bool idle = true) {  // returns when every added piece is on the device; idle: starts when the device is
        if (idle) LTX_CK(finish(user));
        int gpu;
        LTX_CK(cudaGetDevice(&gpu));
        std::vector<size_t> first;  // piece of each copy
        for (size_t i = 0; i < todo.size(); ++i) {
            const Piece& p = todo[i];
            const ptrdiff_t gap = i ? p.dst - (todo[i - 1].dst + todo[i - 1].n) : -1;  // to the next multiple of 256
            if (!kJoin || gap < 0 || gap > 255 || p.dst + p.n > todo[first.back()].dst + kPiece) first.push_back(i);
        }
        const size_t copies = first.size();
        first.push_back(todo.size());
        std::atomic<size_t> next{0};
        std::exception_ptr failed[kThreads];
        auto work = [&](int w) {
            try {
                LTX_CK(cudaSetDevice(gpu));
                std::vector<char> rows;  // what is tiled is read here first
                for (int b = 0;; b ^= 1) {
                    const size_t i = next++;
                    if (i >= copies) break;
                    char *const to = todo[first[i]].dst, *const from = pin + (w * 2 + b) * kBuffer;
                    size_t n = 0;
                    LTX_CK(cudaEventSynchronize(ev[w][b]));
                    for (size_t j = first[i]; j < first[i + 1]; ++j) {
                        const Piece& p = todo[j];
                        char* d = from + (p.dst - to);
                        n = p.dst - to + p.n;
                        const auto read = [&](char* at, size_t skip, size_t len) {  // [skip, skip + len) of the piece
                            if (p.mem)
                                memcpy(at, p.mem + skip, len);
                            else
#ifdef _WIN32
                                if (!ed_win::read_at(p.fd, at, len, p.off + skip)) throw std::runtime_error("LTX-2.5: cannot read the weights file");
#else
                                for (size_t g = 0; g < len;) {
                                    const ssize_t k = pread(p.fd, at + g, len - g, p.off + skip + g);
                                    if (k < 0 && errno == EINTR) continue;
                                    if (k <= 0) throw std::runtime_error("LTX-2.5: cannot read the weights file");
                                    g += k;
                                }
#endif
                        };
#ifndef __HIP__
                        if (p.K) {  // the only piece of this copy: kJoin is off
                            const size_t row = (size_t)p.K / 32 * 34, band = row * 128;
                            n = (p.n + band - 1) / band * band;
                            if (n > p.n) memset(from, 0, n);  // the tiles' rows beyond M are zero
                            // A band at a time, so that its rows are still in the CPU's cache when they are tiled.
                            rows.resize(band);
                            for (size_t o = 0; o < p.n; o += band) {
                                const size_t len = std::min(band, p.n - o);
                                read(rows.data(), o, len);
                                tile_q8(rows.data(), (WStage*)(from + o), (int)(len / row), p.K);
                            }
                            continue;
                        }
#endif
                        read(d, 0, p.n);
                    }
                    LTX_CK(cudaMemcpyAsync(to, from, n, cudaMemcpyHostToDevice, st[w]));
                    LTX_CK(cudaEventRecord(ev[w][b], st[w]));
                }
                LTX_CK(cudaStreamSynchronize(st[w]));
            } catch (...) {
                failed[w] = std::current_exception();
                next = copies;
            }
        };
        std::vector<std::thread> t;
        if (kThreads > 1 && copies > 1)
            for (int w = 0; w < kThreads; ++w)
                t.emplace_back([&, w] {
                    near_card();  // where the buffers are
                    work(w);
                });
        else
            work(0);
        for (auto& x : t) x.join();
        todo.clear();
        for (auto& e : failed)
            if (e) {
                for (cudaStream_t s : st) finish(s);
                std::rethrow_exception(e);
            }
    }
    void copy(void* dst, const void* mem, size_t n) {
        add(dst, mem, n);
        run();
    }
    size_t wanted() const {
        size_t n = 0;
        for (auto& t : want) n += (t.bytes + 255) & ~size_t(255);
        return n;
    }
    // Reads all tensors in `want` into device scratch together: a block has 84, many of them tiny.
    void fetch(bool idle) {
        char* d = tmp(wanted());
        held.clear();
        for (auto& t : want) {
            held[t.off] = d;
            add(d, nullptr, t.bytes, t.fd, t.off);
            d += (t.bytes + 255) & ~size_t(255);
        }
        want.clear();
        run(idle);
    }
    const char* get(const Src& t) {
        auto i = held.find(t.off);
        if (i != held.end()) return i->second;
        char* d = tmp(t.bytes);
        add(d, nullptr, t.bytes, t.fd, t.off);
        run();
        return d;
    }
};

struct Mat {
    void* w = nullptr;  // Q8_0 on CUDA: WStage tiles; else rows as in the file
    int M = 0, K = 0;
    int type = 0;
    size_t at = 0;  // Q4_K, Q5_K: its first tile in Work::tiles
};
inline bool is_kquant(int type) { return type == GGML_TYPE_Q4_K || type == GGML_TYPE_Q5_K; }
inline float* load_f32(Pool& P, Uploader& U, std::initializer_list<Src> ts) {  // concatenated
    size_t n = 0;
    for (auto& t : ts) {
        if (t.type != GGML_TYPE_F32 && t.type != GGML_TYPE_BF16)
            throw std::runtime_error("LTX-2.5: expected an F32 or BF16 tensor");
        n += t.type == GGML_TYPE_F32 ? t.bytes : t.bytes * 2;
    }
    float* d = (float*)P.raw(n);
    if (P.plan) {
        U.want.insert(U.want.end(), ts);
        return d;
    }
    size_t o = 0;
    for (auto& t : ts) {
        const char* s = U.get(t);
        if (t.type == GGML_TYPE_F32) {
            LTX_CK(cudaMemcpyAsync((char*)d + o, s, t.bytes, cudaMemcpyDeviceToDevice, P.st));
            o += t.bytes;
        } else {
            ltx_widen<<<1024, 256, 0, P.st>>>((const uint16_t*)s, d + o / 4, t.bytes / 2);
            o += t.bytes * 2;
        }
    }
    LTX_CK(cudaGetLastError());
    return d;
}
// Concatenated along rows. `type` is Q8_0 or BF16 and the same for all matrices of the blocks; a file with Q4_K and
// Q5_K mixes the two, but not in one of our matrices.
inline Mat load_mat(Pool& P, Uploader& U, int type, std::initializer_list<Src> ts) {
    if (is_kquant(type) && is_kquant(ts.begin()->type)) type = ts.begin()->type;
    Mat a;
    a.type = type;
    size_t bytes = 0;
    for (auto& t : ts) {
        if (t.type != type || (type != GGML_TYPE_Q8_0 && type != GGML_TYPE_BF16 && !is_kquant(type)) ||
            (a.K && a.K != t.ne[0]) || t.ne[0] % (is_kquant(type) ? 256 : 64))
            throw std::runtime_error("LTX-2.5: expected matching Q8_0, BF16, Q4_K or Q5_K tensors");
        a.K = (int)t.ne[0];
        a.M += (int)t.ne[1];
        bytes += t.bytes;
    }
#ifdef __HIP__
    if (a.K % 256) throw std::runtime_error("LTX-2.5: expected rows of a multiple of 256 values");  // ltx_widen_rows
    a.w = P.raw(bytes);
#else
    const bool q8 = type == GGML_TYPE_Q8_0;
    a.w = q8 ? (void*)P.get<WStage>((size_t)((a.M + 127) / 128) * (a.K / 64)) : P.raw(bytes);
#endif
    if (P.later) {
        size_t o = 0;
        for (auto& t : ts) {
            int K = 0;
#ifndef __HIP__
            if (q8) K = a.K;  // tiled on the way, so each tensor has to start a band of 128 rows
            if (K && o % ((size_t)K / 32 * 34 * 128)) throw std::runtime_error("LTX-2.5: cannot re-read this matrix");
#endif
            if (a.w) P.later->push_back({(char*)a.w + o, nullptr, t.fd, t.off, t.bytes, K});  // null: only adding up sizes
            o += t.bytes;
        }
        return a;
    }
    if (P.plan) {
        U.want.insert(U.want.end(), ts);
        return a;
    }
    int m = 0;
    size_t o = 0;
    for (auto& t : ts) {
        const char* s = U.get(t);
#ifndef __HIP__
        if (q8)
            ltx_tile_rows<<<(int)t.ne[1], 64, 0, P.st>>>((const uint16_t*)s, (WStage*)a.w, m, a.K);
        else
#endif
            LTX_CK(cudaMemcpyAsync((char*)a.w + o, s, t.bytes, cudaMemcpyDeviceToDevice, P.st));
        m += (int)t.ne[1];
        o += t.bytes;
    }
    LTX_CK(cudaGetLastError());
    return a;
}

struct Proj {
    Mat all, qg, kv, out;
    float *b_all = nullptr, *b_qg = nullptr, *b_kv = nullptr, *b_out = nullptr, *qn = nullptr, *kn = nullptr;
    int D = 0, DH = 0;
};
struct Block {
    Proj v1, v2, a1, a2, av, va;
    Mat f1, f2, g1, g2;
    float *bg1, *bg2, *sv, *sa, *pv, *pa, *cv, *ca;
    size_t tiles = 0;  // of all matrices, in Work::tiles
    std::vector<Mat> mats;
    static Block load(Pool& P, Pool& matrices, Uploader& U, int type, const Find& w) {
        Block b;
        auto mat = [&](std::initializer_list<Src> ts) {
            Mat a = load_mat(matrices, U, type, ts);
            a.at = b.tiles;
            b.tiles += (size_t)((a.M + 127) / 128) * (a.K / 64);
            b.mats.push_back(a);
            return a;
        };
        auto proj = [&](const std::string& p, int D, bool self) {
            Proj o;
            o.D = D;
            o.DH = D / kH;
            auto W = [&](const char* s) { return w(p + s + ".weight"); };
            auto B = [&](const char* s) { return w(p + s + ".bias"); };
            if (self) {
                o.all = mat({W("to_q"), W("to_k"), W("to_v"), W("to_gate_logits")});
                o.b_all = load_f32(P, U, {B("to_q"), B("to_k"), B("to_v"), B("to_gate_logits")});
            } else {
                o.qg = mat({W("to_q"), W("to_gate_logits")});
                o.b_qg = load_f32(P, U, {B("to_q"), B("to_gate_logits")});
                o.kv = mat({W("to_k"), W("to_v")});
                o.b_kv = load_f32(P, U, {B("to_k"), B("to_v")});
            }
            o.qn = load_f32(P, U, {W("q_norm")});
            o.kn = load_f32(P, U, {W("k_norm")});
            o.out = mat({W("to_out.0")});
            o.b_out = load_f32(P, U, {B("to_out.0")});
            return o;
        };
        b.v1 = proj("attn1.", kDV, true);
        b.v2 = proj("attn2.", kDV, false);
        b.a1 = proj("audio_attn1.", kDA, true);
        b.a2 = proj("audio_attn2.", kDA, false);
        b.av = proj("audio_to_video_attn.", kDA, false);
        b.va = proj("video_to_audio_attn.", kDA, false);
        b.f1 = mat({w("ff.net.0.proj.weight")});
        b.f2 = mat({w("ff.net.2.weight")});
        b.g1 = mat({w("audio_ff.net.0.proj.weight")});
        b.g2 = mat({w("audio_ff.net.2.weight")});
        b.bg1 = load_f32(P, U, {w("audio_ff.net.0.proj.bias")});
        b.bg2 = load_f32(P, U, {w("audio_ff.net.2.bias")});
        b.sv = load_f32(P, U, {w("scale_shift_table")});
        b.sa = load_f32(P, U, {w("audio_scale_shift_table")});
        b.pv = load_f32(P, U, {w("prompt_scale_shift_table")});
        b.pa = load_f32(P, U, {w("audio_prompt_scale_shift_table")});
        b.cv = load_f32(P, U, {w("scale_shift_table_a2v_ca_video")});
        b.ca = load_f32(P, U, {w("scale_shift_table_a2v_ca_audio")});
        return b;
    }
};

// What every block reads besides its weights. Modulation tables are [rows][params*D]. idx_v: the row of each video
// token; idx_a: of each audio token; idx_0: all zeros, for tables with one row.
struct Cond {
    const float *v_ctx, *a_ctx, *v_mod, *a_mod, *v_pmod, *a_pmod, *v_cmod, *a_cmod, *v_cgate, *a_cgate, *v_cos, *v_sin,
        *a_cos, *a_sin, *vc_cos, *vc_sin, *ac_cos, *ac_sin;
    const int *idx_v, *idx_a, *idx_0;
};

// Elements of a GEMM input of N tokens with K values each: XStage tiles, or plain rows of 16-bit values
template <class X>
size_t input_size(int N, int K) {
    return std::is_same<X, XStage>::value ? (size_t)(N + 127) / 128 * (K / 64) : (size_t)N * row_stride(K);
}
struct Work {  // buffers shared by all blocks
    cudaStream_t st = nullptr;
    int B, TV, TA, TC;
    void *X1, *X2, *Xc, *Xf, *XA1, *XA2;  // GEMM inputs
    float *q = nullptr, *k = nullptr;     // not for BF16
    RowState* y = nullptr;                // BF16 only: the output of a GEMM
    half* wide = nullptr;                 // HIP only: the weights of the running GEMM
    float* g;
    KStage* tiles = nullptr;  // Q4_K, Q5_K only: the matrices of the block that runs, see ltx_tile_k
    void *vx, *ax;  // the states: BF16 or F32, see EpiResid
    half *hq, *hk, *hv;
    // Context inputs that each modality makes for the other, for even and for odd blocks
    void *v_for_a[2], *a_for_v[2];
    template <class X>
    void init(Pool& P, int b, int tv, int ta, int tc, size_t ntiles = 0) {
        B = b;
        TV = tv;
        TA = ta;
        TC = tc;
        // Both streams use q, k, v and g, and a small or slow clip has more audio than video tokens.
        const int Tq = std::max(tv, ta), T = std::max(Tq, tc);
        auto xs = [&](int N, int K) { return P.get<X>(input_size<X>(N, K)); };
        X1 = xs(B * TV, kDV);
        X2 = xs(B * TV, kDV);
        Xc = xs(B * TC, kDV);
        Xf = xs(B * std::max(TV, TA), 16384);
        XA1 = xs(B * TA, kDV);
        XA2 = xs(B * TA, kDV);
        if (std::is_same<X, bf16>::value)
            y = P.get<RowState>((size_t)B * std::max((size_t)Tq * (3 * kDV + kH), (size_t)T * 2 * kDV));
        else {
            q = P.get<float>((size_t)B * Tq * kDV);
            k = P.get<float>((size_t)B * T * kDV);
#ifndef __HIP__
            if (ntiles) tiles = P.get<KStage>(ntiles);
#endif
        }
        g = P.get<float>((size_t)B * Tq * kH);
        hq = P.get<half>((size_t)B * Tq * kDV);
        hk = P.get<half>((size_t)B * T * kDV);
#ifdef __HIP__
        wide = P.get<half>((size_t)16384 * row_stride(kDV));
        hv = P.get<half>((size_t)B * key_rows(T) * kDV);  // zeroed: ltx_attn also reads the padding after the last key
#else
        hv = P.get<half>((size_t)B * T * kDV);
#endif
        using State = std::conditional_t<std::is_same<X, bf16>::value, bf16, float>;
        vx = P.get<State>((size_t)B * TV * kDV);
        ax = P.get<State>((size_t)B * TA * kDA);
        v_for_a[0] = v_for_a[1] = Xf;
        a_for_v[0] = a_for_v[1] = XA1;
    }
#ifndef __HIP__
    // BF16 only: buffers for the audio kernels on a stream of their own. They then run beside the video kernels, on SMs
    // that those leave idle, for example in a GEMM's last round. The states and the GEMM inputs stay shared. What one
    // modality makes for the other has two buffers: block i + 1 may write while block i is still read.
    Work audio(Pool& P, cudaStream_t s) {
        for (void*& p : v_for_a) p = P.get<bf16>((size_t)B * TV * kDV);
        for (void*& p : a_for_v) p = P.get<bf16>((size_t)B * TA * kDA);
        Work a = *this;
        const size_t T = std::max({TV, TA, TC});
        a.st = s;
        a.Xc = P.get<bf16>((size_t)B * TC * kDA);
        a.Xf = P.get<bf16>((size_t)B * TA * 4 * kDA);
        a.y = P.get<bf16>(B * std::max((size_t)TA * (3 * kDA + kH), T * 2 * kDA));
        a.g = P.get<float>((size_t)B * TA * kH);
        a.hq = P.get<half>((size_t)B * TA * kDA);
        a.hk = P.get<half>(B * T * kDA);
        a.hv = P.get<half>(B * T * kDA);
        return a;
    }
#endif
};
#ifdef __HIP__
struct Blas {
    void open() { throw std::runtime_error("LTX-2.5: the Radeon denoiser takes Q8_0, Q5_K and Q4_K weights"); }
    void run(const Mat&, const void*, void*, int, bool, cudaStream_t) {}
};
#else
// Shared memory of one ltx_attn block. sm_90a code runs on compute capability 9.0 only and has a larger layout there.
// The other code also runs with that size, so a build without sm_90a is safe too.
template <int DH>
int attn_shared() {
    static_assert(sizeof(AttnSh90<DH>) >= sizeof(AttnSh<DH>), "both kernels must fit");
    int dev = 0, major = 0, minor = 0;
    LTX_CK(cudaGetDevice(&dev));
    LTX_CK(cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, dev));
    LTX_CK(cudaDeviceGetAttribute(&minor, cudaDevAttrComputeCapabilityMinor, dev));
    return major == 9 && minor == 0 ? sizeof(AttnSh90<DH>) : sizeof(AttnSh<DH>);
}
template <class Epi>
inline void allow_gemm_memory() {
    LTX_CK(cudaFuncSetAttribute(ltx_gemm<1, Epi>, cudaFuncAttributeMaxDynamicSharedMemorySize, sizeof(GemmSh<1>)));
    LTX_CK(cudaFuncSetAttribute(ltx_gemm<2, Epi>, cudaFuncAttributeMaxDynamicSharedMemorySize, sizeof(GemmSh<2>)));
    LTX_CK(cudaFuncSetAttribute(ltx_gemm_k<Epi>, cudaFuncAttributeMaxDynamicSharedMemorySize, sizeof(KSh)));
}
inline void allow_shared_memory() {
    allow_gemm_memory<EpiProj>();
    allow_gemm_memory<EpiResid<float>>();
    allow_gemm_memory<EpiGelu<XStage>>();
    LTX_CK(
        cudaFuncSetAttribute(ltx_attn<XStage, 128>, cudaFuncAttributeMaxDynamicSharedMemorySize, attn_shared<128>()));
    LTX_CK(cudaFuncSetAttribute(ltx_attn<XStage, 64>, cudaFuncAttributeMaxDynamicSharedMemorySize, attn_shared<64>()));
    LTX_CK(cudaFuncSetAttribute(ltx_attn<bf16, 128>, cudaFuncAttributeMaxDynamicSharedMemorySize, attn_shared<128>()));
    LTX_CK(cudaFuncSetAttribute(ltx_attn<bf16, 64>, cudaFuncAttributeMaxDynamicSharedMemorySize, attn_shared<64>()));
}

// BF16 GEMMs on cuBLASLt, sums in F32: y[N][M] = W[M][K] x[N][K]. y is BF16, on request after a GELU (tanh form) in
// F32. It could add a bias too, but only one that is rounded to BF16.
// cuBLASLt cuts y into tiles and gives each SM one at a time. A last round of a few tiles takes as long as a full one:
// 4096 x 4704 is 3.15 rounds on an RTX PRO 6000 and takes 4. There, tokens 0 to 4479 (2.98 rounds) and then the other
// 224 (smaller tiles) take 18% less. first() finds such a cut from the number of rounds that cuBLASLt reports.
class Blas {
    struct Plan {
        cublasLtMatmulDesc_t op = nullptr;
        cublasLtMatrixLayout_t w = nullptr, x = nullptr, y = nullptr;
        cublasLtMatmulHeuristicResult_t best{};
    };
    // Its best algorithms need less than 1 KB. With no workspace at all it picks others, up to 31% slower.
    static constexpr size_t kWork = 1u << 20;
    static constexpr int kStreams = 2;  // each has a workspace: GEMMs of two streams can run at the same time
    cublasLtHandle_t h_ = nullptr;
    void* work_ = nullptr;
    std::map<cudaStream_t, int> streams_;
    std::map<std::array<int, 4>, Plan> plans_;  // made once for each shape
    std::map<std::array<int, 4>, int> first_;
    const Plan& plan(int M, int K, int N, bool gelu) {
        const std::array<int, 4> shape{M, K, N, gelu};
        auto i = plans_.find(shape);
        if (i == plans_.end()) i = plans_.emplace(shape, make_plan(M, K, N, gelu)).first;
        return i->second;
    }
    Plan make_plan(int M, int K, int N, bool gelu) const {
        Plan p;
        const cublasOperation_t t = CUBLAS_OP_T;
        const cublasLtEpilogue_t e = gelu ? CUBLASLT_EPILOGUE_GELU : CUBLASLT_EPILOGUE_DEFAULT;
        LTX_CK(cublasLtMatmulDescCreate(&p.op, CUBLAS_COMPUTE_32F, CUDA_R_32F));
        LTX_CK(cublasLtMatmulDescSetAttribute(p.op, CUBLASLT_MATMUL_DESC_TRANSA, &t, sizeof t));
        LTX_CK(cublasLtMatmulDescSetAttribute(p.op, CUBLASLT_MATMUL_DESC_EPILOGUE, &e, sizeof e));
        LTX_CK(cublasLtMatrixLayoutCreate(&p.w, CUDA_R_16BF, K, M, K));
        LTX_CK(cublasLtMatrixLayoutCreate(&p.x, CUDA_R_16BF, K, N, K));
        LTX_CK(cublasLtMatrixLayoutCreate(&p.y, CUDA_R_16BF, M, N, M));
        cublasLtMatmulPreference_t limit;
        LTX_CK(cublasLtMatmulPreferenceCreate(&limit));
        LTX_CK(cublasLtMatmulPreferenceSetAttribute(limit, CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES, &kWork,
                                                    sizeof kWork));
        int found = 0;
        LTX_CK(cublasLtMatmulAlgoGetHeuristic(h_, p.op, p.w, p.x, p.y, p.y, limit, 1, &p.best, &found));
        cublasLtMatmulPreferenceDestroy(limit);
        if (!found) throw std::runtime_error("LTX-2.5: cuBLAS has no BF16 multiplication for this shape");
        // For few tokens it cuts the sums over K and rounds each part to BF16: 1.4 times the rounding error. Not here.
        const int parts = 1;
        const uint32_t none = CUBLASLT_REDUCTION_SCHEME_NONE;
        cublasLtMatmulAlgo_t* algo = &p.best.algo;
        LTX_CK(cublasLtMatmulAlgoConfigSetAttribute(algo, CUBLASLT_ALGO_CONFIG_SPLITK_NUM, &parts, sizeof parts));
        LTX_CK(cublasLtMatmulAlgoConfigSetAttribute(algo, CUBLASLT_ALGO_CONFIG_REDUCTION_SCHEME, &none, sizeof none));
        LTX_CK(cublasLtMatmulAlgoCheck(h_, p.op, p.w, p.x, p.y, p.y, algo, &p.best));  // counts the rounds again
        // The check also sets the workspace anew. More than kWork would reach into the other stream's part.
        if (p.best.workspaceSize > kWork) throw std::runtime_error("LTX-2.5: cuBLAS needs more workspace than there is");
        return p;
    }
    // How many tokens to multiply in a first call; N if one call is as good.
    int first(int M, int K, int N, bool gelu) {
        const std::array<int, 4> shape{M, K, N, gelu};
        const auto known = first_.find(shape);
        if (known != first_.end()) return known->second;
        auto room = [&](int n) {  // tokens that would fill the rounds of n tokens
            const float rounds = plan(M, K, n, gelu).best.wavesCount;
            return n * std::ceil(rounds) / rounds;
        };
        int best = N;
        float limit = .9f * room(N);  // the estimate is good to a few percent
        for (int n = (N - 1) / 128 * 128; n >= N / 2 && n > 0; n -= 128) {
            const float both = room(n) + room(N - n);
            if (both < limit) {
                best = n;
                limit = .99f * both;
            }
        }
        return first_[shape] = best;
    }

 public:
    Blas() = default;
    Blas(const Blas&) = delete;
    ~Blas() {
        for (auto& i : plans_) {
            cublasLtMatmulDescDestroy(i.second.op);
            for (auto l : {i.second.w, i.second.x, i.second.y}) cublasLtMatrixLayoutDestroy(l);
        }
        if (h_) cublasLtDestroy(h_);
        cudaFree(work_);
    }
    void open() {
        LTX_CK(cublasLtCreate(&h_));
        work_ = device_alloc(kStreams * kWork);
    }
    void run(const Mat& a, const void* x, void* y, int N, bool gelu, cudaStream_t st) {
        const int n = first(a.M, a.K, N, gelu);
        part(a, x, y, 0, n, gelu, st);
        if (n < N) part(a, x, y, n, N - n, gelu, st);
    }
    // tokens n0 to n0 + n - 1
    void part(const Mat& a, const void* x, void* y, int n0, int n, bool gelu, cudaStream_t st) {
        const Plan& p = plan(a.M, a.K, n, gelu);
        x = (const bf16*)x + (size_t)n0 * a.K;
        y = (bf16*)y + (size_t)n0 * a.M;
        const int i = streams_.emplace(st, (int)streams_.size()).first->second;
        if (i >= kStreams) throw std::runtime_error("LTX-2.5: more streams than cuBLAS workspaces");
        const float one = 1.f, zero = 0.f;
        LTX_CK(cublasLtMatmul(h_, p.op, &one, a.w, p.w, x, p.x, &zero, y, p.y, y, p.y, &p.best.algo,
                              (char*)work_ + i * kWork, p.best.workspaceSize, st));
    }
};
#endif

// One transformer block for a batch of w.B; updates w.vx and w.ax in place.
// Input: XStage for Q8_0, Q4_K and Q5_K weights, bf16 for BF16; half on HIP. A block's last updates also make the first
// inputs of the next block.
// i: the number of the block. video, audio: the same, or two streams for BF16 weights; see Work::audio.
template <class Input>
void run_block(const Block& b, const Block* next, int i, const Cond& c, const Work& video, const Work& audio,
               Blas& blas) {
    Work w = video;  // the buffers and the stream that the functions below use
    cudaStream_t st = video.st;
    auto now = [&](const Work& x) {
        w = x;
        st = x.st;
    };
    auto wait = [&](const Work& x, const Work& y) {  // what x does next starts after what y has done so far
        if (x.st == y.st) return;
        cudaEvent_t e;
        LTX_CK(cudaEventCreateWithFlags(&e, cudaEventDisableTiming));
        LTX_CK(cudaEventRecord(e, y.st));
        LTX_CK(cudaStreamWaitEvent(x.st, e));
        LTX_CK(cudaEventDestroy(e));
    };
    const int B = w.B, TV = w.TV, TA = w.TA, TC = w.TC, DV = kDV, DA = kDA, H = kH;
    static constexpr bool kBF16 = std::is_same<Input, bf16>::value;  // static: cl does not take it in a lambda otherwise
    using State = std::conditional_t<kBF16, bf16, float>;
#ifndef __HIP__
    for (const Mat& a : b.mats)
        if (is_kquant(a.type)) {
            const auto run = [&](auto* kernel) {
                kernel<<<dim3((a.M + 127) / 128, a.K / 256), 128, 0, st>>>((const uint4*)a.w, w.tiles + a.at, a.M, a.K);
            };
            run(a.type == GGML_TYPE_Q5_K ? ltx_tile_k<5> : ltx_tile_k<4>);
        }
#endif
    auto gemm = [&](const Mat& a, const void* x, int N, auto e) {
#ifdef __HIP__
        widen_rows(a.type, a.w, w.wide, a.M, a.K, st);
        ltx_gemm<<<dim3((N + kTN - 1) / kTN, (a.M + kTM - 1) / kTM), kGemmThreads, 0, st>>>(
            w.wide, (const half*)x, &a == &b.f2 || &a == &b.g2 ? row_stride(a.K) : a.K, a.M, N, a.K, e);
#else
        if constexpr (kBF16) {
            blas.run(a, x, w.y, N, false, st);
            ltx_epilogue<<<N, 128, 0, st>>>(w.y, a.M, 0, e);
        } else if (is_kquant(a.type))
            ltx_gemm_k<<<(a.M + 127) / 128 * ((N + 127) / 128), 256, sizeof(KSh), st>>>(
                w.tiles + a.at, (const XStage*)x, a.M, N, a.K, e);
        else
            launch_gemm((const WStage*)a.w, (const XStage*)x, a.M, N, a.K, e, st);
#endif
    };
    // the first feed-forward GEMM; its output, after bias and GELU, is the input of the second
    auto gemm_gelu = [&](const Mat& a, const void* x, int N, const float* bias) {
        if (kBF16 && !bias)
            blas.run(a, x, w.Xf, N, true, st);
        else
            gemm(a, x, N, EpiGelu<Input>{(Input*)w.Xf, row_stride(a.M), bias});
    };
    auto norm = [&](const void* x, int N, int D, NormOut o, NormOut p = {}) {
        ltx_norm_mod<Input, true><<<N, 128, 0, st>>>(FromState<State>{(const State*)x, D}, D, p.out ? 2 : 1, o, p);
    };
    auto context = [&](const float* x, int N, int D, NormOut o) {
        ltx_norm_mod<Input, false><<<N, 128, 0, st>>>(FromState<float>{x, D}, D, 1, o, NormOut{});
    };
    // the GEMM that updates the state, then the norm that reads it
    auto update = [&](const Mat& a, const void* x, int N, const EpiResid<State>& e, NormOut o, NormOut p = {}) {
        if constexpr (kBF16)
            if (o.out) {
                blas.run(a, x, w.y, N, false, st);
                ltx_norm_mod<Input, true><<<N, 128, 0, st>>>(FromGemm{w.y, e}, e.D, p.out ? 2 : 1, o, p);
                return;
            }
        gemm(a, x, N, e);
        if (o.out) norm(e.x, N, e.D, o, p);
    };
    auto norm_rope = [&](int DH, int D, const NormRope& q, const NormRope& k) {
        const auto run = [&](auto* kernel) { kernel<<<q.N + k.N, 128, 0, st>>>(q, k, D); };
        run(DH == 128 ? ltx_qk_norm_rope<128, State> : ltx_qk_norm_rope<64, State>);
    };
    // A GEMM that makes q or k. For BF16 their norm and rotary embedding read them from cuBLAS's output.
    auto project = [&](const Mat& a, const void* x, int N, const EpiProj& e, NormRope q, NormRope k) {
        if (!kBF16) return gemm(a, x, N, e);
        blas.run(a, x, w.y, N, false, st);
        ltx_epilogue<<<N, 128, 0, st>>>(w.y, a.M, e.ov >= 0 ? e.ov : e.og, e);
        auto from_y = [&](NormRope& r, int row) {
            r.in = w.y + row;
            r.bias = e.bias + row;
            r.N = row < 0 ? 0 : N;
            r.row = a.M;
        };
        from_y(q, e.oq);
        from_y(k, e.ok);
        norm_rope(e.DH, e.D, q, k);
    };
    // Attention; the output goes to Y.
    auto attention = [&](const Proj& p, void* Y, int Tq, int Tk, const NormRope& q, const NormRope& k) {
        if (!kBF16) norm_rope(p.DH, p.D, q, k);
#ifdef __HIP__
        const dim3 grid((Tq + kAttnQ - 1) / kAttnQ, B * H);
        const auto attn = p.DH == 128 ? ltx_attn<128> : ltx_attn<64>;
        attn<<<grid, kAttnQ * 2, 0, st>>>(w.hq, w.hk, w.hv, w.g, (half*)Y, Tq, Tk, H);
#else
        const dim3 grid((Tq + 127) / 128, B * H);
        if (p.DH == 128)
            ltx_attn<Input, 128><<<grid, 256, attn_shared<128>(), st>>>(w.hq, w.hk, w.hv, w.g, (Input*)Y, Tq, Tk, H);
        else
            ltx_attn<Input, 64><<<grid, 256, attn_shared<64>(), st>>>(w.hq, w.hk, w.hv, w.g, (Input*)Y, Tq, Tk, H);
#endif
    };
    auto self = [&](const Proj& p, void* x, int T, void* X, void* Y, Ada gate, const float* cs, const float* sn,
                    NormOut o) {
        const int D = p.D;
        const NormRope q{w.q, p.qn, cs, sn, w.hq, B * T, T, D}, k{w.k, p.kn, cs, sn, w.hk, B * T, T, D};
        project(p.all, X, B * T, EpiProj{0, D, 2 * D, 3 * D, D, p.DH, T, w.q, w.k, w.g, w.hv, p.b_all}, q, k);
        attention(p, Y, T, T, q, k);
        update(p.out, Y, B * T, EpiResid{(State*)x, D, p.b_out, gate}, o);
    };
    // X and C: query and context inputs, already normalised and modulated
    auto cross = [&](const Proj& p, void* x, int DX, int Tq, int Tk, void* X, void* C, void* Y, Ada gate,
                     const float* qc, const float* qs, const float* kc, const float* ks, NormOut o, NormOut o2 = {}) {
        const int D = p.D;
        const NormRope q{w.q, p.qn, qc, qs, w.hq, B * Tq, Tq, D}, k{w.k, p.kn, kc, ks, w.hk, B * Tk, Tk, D};
        project(p.qg, X, B * Tq, EpiProj{0, -1, -1, D, D, p.DH, Tq, w.q, nullptr, w.g, nullptr, p.b_qg}, q, k);
        project(p.kv, C, B * Tk, EpiProj{-1, 0, D, -1, D, p.DH, Tk, nullptr, w.k, nullptr, w.hv, p.b_kv}, q, k);
        attention(p, Y, Tq, Tk, q, k);
        update(p.out, Y, B * Tq, EpiResid{(State*)x, DX, p.b_out, gate}, o, o2);
    };
    auto V = [&](int p) { return Ada{b.sv + p * DV, c.v_mod + p * DV, 9 * DV, c.idx_v}; };
    auto A = [&](int p) { return Ada{b.sa + p * DA, c.a_mod + p * DA, 9 * DA, c.idx_a}; };
    auto CV = [&](int p) { return Ada{b.cv + p * DV, c.v_cmod + p * DV, 4 * DV, c.idx_v}; };
    auto CA = [&](int p) { return Ada{b.ca + p * DA, c.a_cmod + p * DA, 4 * DA, c.idx_a}; };

    auto first_v = [&](const Block& n) {
        return NormOut{{n.sv + DV, c.v_mod + DV, 9 * DV, c.idx_v}, {n.sv, c.v_mod, 9 * DV, c.idx_v}, w.X1};
    };
    auto first_a = [&](const Block& n) {
        return NormOut{{n.sa + DA, c.a_mod + DA, 9 * DA, c.idx_a}, {n.sa, c.a_mod, 9 * DA, c.idx_a}, w.XA1};
    };
    if (i == 0) {
        norm(w.vx, B * TV, DV, first_v(b));
        norm(w.ax, B * TA, DA, first_a(b));
        wait(audio, video);
    }
    void *const v_for_a = video.v_for_a[i % 2], *const a_for_v = video.a_for_v[i % 2];
    // video self-attention, then video to text. Both directions between video and audio read the state from after that,
    // so the two inputs of each stream are made in one pass.
    self(b.v1, w.vx, TV, w.X1, w.X2, V(2), c.v_cos, c.v_sin, {V(7), V(6), w.X1});
    context(c.v_ctx, B * TC, DV,
            {Ada{b.pv + DV, c.v_pmod + DV, 2 * DV, c.idx_0}, Ada{b.pv, c.v_pmod, 2 * DV, c.idx_0}, w.Xc});
    cross(b.v2, w.vx, DV, TV, TC, w.X1, w.Xc, w.X2, V(8), nullptr, nullptr, nullptr, nullptr, {CV(0), CV(1), w.X1},
          {CV(2), CV(3), v_for_a});
    // audio self-attention, then audio to text
    now(audio);
    self(b.a1, w.ax, TA, w.XA1, w.XA2, A(2), c.a_cos, c.a_sin, {A(7), A(6), w.XA1});
    context(c.a_ctx, B * TC, DA,
            {Ada{b.pa + DA, c.a_pmod + DA, 2 * DA, c.idx_0}, Ada{b.pa, c.a_pmod, 2 * DA, c.idx_0}, w.Xc});
    cross(b.a2, w.ax, DA, TA, TC, w.XA1, w.Xc, w.XA2, A(8), nullptr, nullptr, nullptr, nullptr, {CA(0), CA(1), a_for_v},
          {CA(2), CA(3), w.XA2});
    wait(audio, video);
    wait(video, audio);
    now(video);
    cross(b.av, w.vx, DV, TV, TA, w.X1, a_for_v, w.X2, Ada{b.cv + 4 * DV, c.v_cgate, DV, c.idx_0}, c.vc_cos, c.vc_sin,
          c.ac_cos, c.ac_sin, {V(4), V(3), w.X1});
    now(audio);
    cross(b.va, w.ax, DA, TA, TV, w.XA2, v_for_a, w.XA1, Ada{b.ca + 4 * DA, c.a_cgate, DA, c.idx_0}, c.ac_cos, c.ac_sin,
          c.vc_cos, c.vc_sin, {A(4), A(3), w.XA1});
    // feed-forward, video then audio
    now(video);
    gemm_gelu(b.f1, w.X1, B * TV, nullptr);
    update(b.f2, w.Xf, B * TV, EpiResid{(State*)w.vx, DV, nullptr, V(5)}, next ? first_v(*next) : NormOut{});
    now(audio);
    gemm_gelu(b.g1, w.XA1, B * TA, b.bg1);
    update(b.g2, w.Xf, B * TA, EpiResid{(State*)w.ax, DA, b.bg2, A(5)}, next ? first_a(*next) : NormOut{});
    if (!next) wait(video, audio);
}

// ---- outside the blocks ----
__global__ void ltx_bias_silu(float* y, const float* bias, int D, int silu) {
    for (int i = threadIdx.x; i < D; i += blockDim.x) {
        float v = y[(size_t)blockIdx.x * D + i] + (bias ? bias[i] : 0.f);
        y[(size_t)blockIdx.x * D + i] = silu ? v / (1.f + expf(-v)) : v;
    }
}
// Projected latent -> state, for every batch row, plus the keyframe marker on marked tokens.
template <class S>
__global__ void ltx_embed(const float* y, const float* bias, const float* key, const uint8_t* mark, S* x, int D,
                          int T) {
    const int t = blockIdx.x % T;
    const float m = mark && mark[t];
    for (int i = threadIdx.x; i < D; i += blockDim.x)
        put(x + (size_t)blockIdx.x * D + i, y[(size_t)t * D + i] + bias[i] + (key ? m * key[i] : 0.f));
}
// LayerNorm (no weights, eps 1e-6), then x * (1 + scale) + shift; table rows: 0 shift, 1 scale.
template <class S>
__global__ void ltx_out_norm(const S* x, float* out, const float* table, const float* emb, const int* idx, int D) {
    __shared__ float r[2][4];
    const S* p = x + (size_t)blockIdx.x * D;
    out += (size_t)blockIdx.x * D;
    const float* e = emb + (size_t)idx[blockIdx.x] * D;
    const int s = threadIdx.x >> 5;
    float a = 0.f, b = 0.f;
    for (int i = threadIdx.x; i < D; i += 128) a += get(p + i);
    for (int i = 16; i; i >>= 1) a += __shfl_xor_sync(~0u, a, i, 32);
    if (!(threadIdx.x & 31)) r[0][s] = a;
    __syncthreads();
    const float mean = (r[0][0] + r[0][1] + r[0][2] + r[0][3]) / D;
    for (int i = threadIdx.x; i < D; i += 128) {
        const float v = get(p + i) - mean;
        b += v * v;
    }
    for (int i = 16; i; i >>= 1) b += __shfl_xor_sync(~0u, b, i, 32);
    if (!(threadIdx.x & 31)) r[1][s] = b;
    __syncthreads();
    const float inv = rsqrtf((r[1][0] + r[1][1] + r[1][2] + r[1][3]) / D + 1e-6f);
    for (int i = threadIdx.x; i < D; i += 128)
        out[i] = (get(p + i) - mean) * inv * (1.f + table[D + i] + e[i]) + table[i] + e[i];
}

// One request's fixed inputs. Positions are [axis][token][start,end] as in the reference; axes: 3 for video, 1 for
// audio.
struct Clip {
    int tv, ta, tc;
    int passes = 2;  // conditional, or conditional and unconditional in one batch
    std::vector<float> v_pos, a_pos;
    std::vector<float> sigmas;  // sigma of every step
    std::vector<float> v_scale{1.f}, a_scale{1.f};
    std::vector<int> v_row, a_row;
    std::vector<uint8_t> v_mark;  // per-token timestep = sigma * v_scale[v_row[token]]; keyframe marker
    // The sigma of each part as the other part sees it, as a factor of sigma: 0 for a part that is kept as it is.
    float v_sigma = 1.f, a_sigma = 1.f;
};

class Dit {
    int fd_ = -1;
    gguf_context* g_ = nullptr;
    std::map<std::string, Src> t_;
    cublasHandle_t bl_ = nullptr;
    cudaGraph_t graph_ = nullptr;
    cudaGraphExec_t exec_ = nullptr;
    std::vector<Block> b_{kBlocks};
    Uploader up_;
    size_t total_ = 0;  // bytes of all weights on the device
    int ready_ = 0;     // so many blocks are on the device
    size_t limit_;      // of the caller, 0 for none
    int type_ = 0;      // of the first block's matrices: Q8_0, BF16, Q4_K or Q5_K
    bool reread_bf16_ = false;  // streams() for BF16
    // All types but Q8_0 on CUDA: when the weights do not fit, the matrices of kBlocks - streamed_ blocks are read again
    // in every pass, each into one of two buffers while the blocks before it run.
    int streamed_ = kBlocks;
    // Q8_0 on an RTX 4090 under Linux: this many blocks are read again in every pass although all would fit. The peak
    // is then the text encoder's (14.1 GiB at 768x448x49) instead of the denoiser's (20.5 GiB).
    int again_q8_ = 0;
    Pool buffer_[2];         // where the blocks that are read again go; parts of the weights arena
    std::unique_ptr<Uploader> ring_;  // reads them: the first step loads other blocks through up_ at the same time
    // Which block is the n-th of them.
    int again(int n) const {  // spread out: a copy may take longer than one block
        return (n + 1) * kBlocks / (kBlocks - streamed_) - 1;
    }
#ifdef __HIP__
    size_t stream_room() const { return ~size_t{0}; }  // reading blocks again is slow under WSL: keep all that fit
    // The driver rounds each allocation up to 2 MiB; the weights take one per block and three more.
    static constexpr size_t kRounding = (kBlocks + 3) * (size_t{2} << 20);
#else
    // For weights and buffers, once some blocks are read again in every pass. With Q4_K and Q5_K more saves little time.
    // With BF16 the copies set the time and every block that stays saves some: use what the caller allows if that is less
    // than the card has, else as much as the text encoder took in this clip, or 5 GiB: measured on an RTX 4090 and an
    // RTX 5090, the card then peaks no higher than with edge-dit.cpp's denoiser.
    // 8.0 and 8.6 take the smaller of the two: there edge-dit.cpp, which ran before, used no more under a limit either.
    size_t stream_room() const {
        if (!bf16_weights()) return size_t{4} << 30;
        size_t free, card;
        LTX_CK(cudaMemGetInfo(&free, &card));
        const size_t lean = std::max(other_phase, size_t{5} << 30);
        if (!limit_ || limit_ >= card) return lean;
        return gives_back_ ? std::min(limit_, lean) : limit_;
    }
    static constexpr size_t kRounding = 0;
#endif
    size_t bytes_[kBlocks];         // of the matrices of each block
    size_t size_[kBlocks];          // of each block
    // CUDA, all blocks on the card: the blocks from cut_ on are in tail_, which make_room() gives up between two clips
    // (gave_). About what the connectors need beside the denoiser.
    static constexpr int kTail = 6;
    bool gives_back_ = false;
    int cut_ = kBlocks;
    size_t tail_bytes_ = 0;
    bool gave_ = false;
    size_t block_ = 0, tiles_ = 0;  // the largest block: bytes of its matrices, and their tiles
    std::vector<Piece> pieces_[kBlocks];
    cudaEvent_t left_[2][2] = {};  // the block that used the buffer is done: on st, and on the sound's stream (BF16)
    std::future<void> coming_;
    Blas blas_;
    // modulation of every step, kept in host memory (8 to 13 MB): it depends only on the sigmas and token scales
    std::map<std::vector<float>, std::vector<float>> tables_;

    bool bf16_weights() const { return type_ == GGML_TYPE_BF16; }
    void read_ahead(int n) {
        int gpu;
        LTX_CK(cudaGetDevice(&gpu));
        if (again_q8_ && !ring_) ring_.reset(new Uploader);
        coming_ = std::async(std::launch::async, [this, n, gpu, &u = ring_ ? *ring_ : up_] {
            LTX_CK(cudaSetDevice(gpu));
            for (cudaEvent_t e : left_[n % 2]) LTX_CK(cudaEventSynchronize(e));
            for (const Piece& p : pieces_[again(n)]) u.add(p.dst, nullptr, p.n, p.fd, p.off, p.K);
            u.run(false);
        });
    }
    // Block i into P: its matrices too, or, if they are read again in every pass, only placed in their buffer. `list`
    // writes down where to copy them; only before the steps, because read_ahead() reads that list on its own thread.
    void block_at(Pool& P, int i, bool list) {
        const int s = kBlocks - streamed_;
        for (int n = 0; n < s; ++n)
            if (again(n) == i) {
                Pool M;  // only says where
                M.plan = true;
                M.arena = buffer_[n % 2].arena;
                M.cap = block_;
                std::vector<Piece> unused;
                M.later = list ? &pieces_[i] : &unused;
                M.later->clear();
                b_[i] = load_block(P, M, i);
                return;
            }
        b_[i] = load_block(P, P, i);
    }

 public:
    float *vin_, *vinb_, *vkey_, *vout_, *voutb_, *vtab_, *ain_, *ainb_, *aout_, *aoutb_, *atab_, *slot_, *table_,
        *tmp_;
    size_t slot_n_ = 0;
    size_t other_phase = 0;  // of the request
    uint8_t* mark_;
    float *v_emb_, *a_emb_;
    Pool weights, tail_, clip;
    Work w, wa_;
    Cond c{};
    // latents [T][128]; velocities [B][T][128], row 0 conditional
    float *v_lat = nullptr, *a_lat = nullptr, *v_vel = nullptr, *a_vel = nullptr;
    cudaStream_t st = nullptr, audio_st_ = nullptr;
    Src find(const std::string& n) const {
        auto i = t_.find(n);
        if (i == t_.end()) throw std::runtime_error("LTX-2.5: the GGUF has no tensor " + n);
        return i->second;
    }
    explicit Dit(size_t limit) : limit_(limit) {}
    Dit(const char* path, size_t limit) : Dit(limit) {  // delegates, so the destructor cleans up if this throws
#ifdef _WIN32
        size_t file_bytes = 0;
        fd_ = ed_win::open_file(path, &file_bytes);
        if (fd_ < 0) throw std::runtime_error(std::string("cannot open ") + path);
#else
        fd_ = open(path, O_RDONLY);
        struct stat s;
        if (fd_ < 0 || fstat(fd_, &s)) throw std::runtime_error(std::string("cannot open ") + path);
        const size_t file_bytes = s.st_size;
#endif
        ggml_context* gc = nullptr;
        g_ = gguf_init_from_file(path, {true, &gc});
        if (!g_) throw std::runtime_error("not a GGUF file");
        const size_t base = gguf_get_data_offset(g_);
        for (int64_t i = 0; i < gguf_get_n_tensors(g_); ++i) {
            const char* n = gguf_get_tensor_name(g_, i);
            ggml_tensor* t = ggml_get_tensor(gc, n);
            Src r{t->type,
                  {t->ne[0], t->ne[1], t->ne[2], t->ne[3]},
                  ggml_nbytes(t),
                  fd_,
                  base + gguf_get_tensor_offset(g_, i)};
            if (r.off + r.bytes > file_bytes) throw std::runtime_error("the GGUF file is truncated");
            t_[n] = r;
        }
        ggml_free(gc);
        LTX_CK(cublasCreate(&bl_));
#ifdef __HIP__
        LTX_CK(cudaStreamCreate(&st));
#else
        // While a stream without this flag is recorded, nothing in the process may use the default stream.
        for (cudaStream_t* s : {&st, &audio_st_}) LTX_CK(cudaStreamCreateWithFlags(s, cudaStreamNonBlocking));
        clip.st = weights.st = tail_.st = up_.user = st;  // what fills our memory runs here: not the default stream
#endif
        for (auto& both : left_)
            for (cudaEvent_t& e : both)
                LTX_CK(cudaEventCreateWithFlags(&e, cudaEventDisableTiming | cudaEventBlockingSync));
        LTX_CK(cublasSetStream(bl_, st));
#ifndef __HIP__
        allow_shared_memory();
#endif
        type_ = find("transformer_blocks.0.attn1.to_q.weight").type;
        if (bf16_weights()) blas_.open();
#ifndef __HIP__
        // q8_0 and BF16 on compute capability 8.0 and 8.6 ran on edge-dit.cpp's denoiser before, which frees its
        // weights after the steps. There make_room() gives up the last blocks, so that the peak does not pass that.
        int gpu, major, minor;
        LTX_CK(cudaGetDevice(&gpu));
        LTX_CK(cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, gpu));
        LTX_CK(cudaDeviceGetAttribute(&minor, cudaDevAttrComputeCapabilityMinor, gpu));
        gives_back_ = !is_kquant(type_) && major * 10 + minor < 89;
        // Without a limit below the card (--offload SIZE), BF16 is read again in every step only on 30 GiB or more: on an
        // RTX 4090 image-to-video has once taken over twice as long, cause unknown. Smaller cards use edge-dit.
        size_t free, card;
        LTX_CK(cudaMemGetInfo(&free, &card));
        reread_bf16_ = card >= size_t{30} << 30 || (limit_ && limit_ < card);
#ifndef _WIN32
        const char* again = getenv("ED_LTX_STREAM_Q8");  // how many blocks; 0: none
        if (type_ == GGML_TYPE_Q8_0 && !kWsl)
            again_q8_ = again ? std::max(0, std::min(kBlocks, atoi(again))) & ~1
                              : card < size_t{30} << 30 && can_reread() ? 20 : 0;
#endif
#endif
        Pool all;  // sizes only; also finds a missing tensor or a wrong type before the first clip
        all.plan = true;
        load_outer(all);
        for (int i = 0; i < kBlocks; ++i) {
            Pool matrices;
            matrices.plan = true;
            const size_t before = all.bytes;
            tiles_ = std::max(tiles_, load_block(all, matrices, i).tiles);
            all.bytes += bytes_[i] = matrices.bytes;
            size_[i] = all.bytes - before;
            block_ = std::max(block_, matrices.bytes);
        }
        up_.want.clear();
        total_ = all.bytes;
    }
    ~Dit() {
        drop_request();
        up_.user = nullptr;  // its destructor runs after the stream is gone
        if (bl_) cublasDestroy(bl_);
        for (cudaStream_t s : {st, audio_st_})
            if (s) cudaStreamDestroy(s);
        for (auto& both : left_)
            for (cudaEvent_t e : both)
                if (e) cudaEventDestroy(e);
        gguf_free(g_);
#ifdef _WIN32
        ed_win::close_file(fd_);
#else
        close(fd_);
#endif
    }
    // All weights, the buffer they are read through and the clip's own buffers must fit in free memory and stay under
    // the caller's limit. Asked before and after the clip's buffers are allocated, so weights are never loaded in vain.
    // whole: no block may be left to be read again in every pass. tokens: video tokens of all passes.
    void check_room(bool whole, size_t tokens) {
        if (loaded()) {
            if (limit_ && weights.bytes + tail_.bytes + clip.bytes > limit_) throw OutOfMemory();
            if (!has_room(kMargin)) throw OutOfMemory();
            return;
        }
        if (gave_) {  // only the blocks that make_room() gave up come back
            const size_t need = tail_bytes_ + total_ / kBlocks;
            const bool over = limit_ && weights.bytes + need + clip.bytes > limit_;
            if (over || !has_room(need + kMargin)) throw OutOfMemory();
            return;
        }
        for (streamed_ = kBlocks;;) {
            const size_t need = weight_bytes() + total_ / kBlocks + kRounding;
            const bool allowed = !limit_ || need + clip.bytes <= limit_;
            const bool lean = streamed_ == kBlocks || !streamed_ || need + clip.bytes <= stream_room();
            if (lean && allowed && has_room(need + kMargin)) break;
            if (!streams() || whole || !streamed_) {
                if (!allowed) throw OutOfMemory("this clip needs more than the memory limit");
                throw OutOfMemory();
            }
            // The two buffers take the place of two blocks. An even number, so that the first streamed block of the next
            // pass does not wait for the buffer of the last one.
            streamed_ -= streamed_ == kBlocks ? 4 : 2;
        }
        // Q8_0: all of it fits, so hold less of it all the same, in clips whose steps take longer than the reading. In
        // shorter ones the steps wait: at 512x320x25 (1,280 tokens) a clip took twice as long on a Core i5-13400, at
        // 768x448x25 (2,688 tokens) 42 % longer.
        if (streamed_ == kBlocks && !whole && again_q8_ && tokens >= 4096 && ram_for_cache())
            streamed_ = kBlocks - again_q8_;
    }
    size_t weight_bytes() const {
        return total_ + (streamed_ < kBlocks ? 2 * block_ : 0) - read_bytes();
    }
    size_t read_bytes() const {  // of the blocks that are read again in every pass
        size_t n = 0;
        for (int k = 0; k < kBlocks - streamed_; ++k) n += bytes_[again(k)];
        return n;
    }
    bool loaded() const { return ready_ == kBlocks; }
    int blocks_read_again() const { return kBlocks - streamed_; }  // in every pass
    bool gave() const { return gave_; }
    bool gives_back() const { return gives_back_; }  // whether make_room() gives up blocks on this card
    int type() const { return type_; }
    // False: no clip can ever run here, because weights that are not read again have to fit on the card whole.
    bool can_run() const {
        size_t free, card;
        LTX_CK(cudaMemGetInfo(&free, &card));
        return streams() || total_ <= (limit_ && limit_ < card ? limit_ : card);
    }
    // The blocks' matrices stay as they are in the file, so they can be read straight into place.
    bool streams() const {
#ifdef __HIP__
        return true;
#else
        return type_ != GGML_TYPE_Q8_0 && (!bf16_weights() || reread_bf16_);  // Q8_0 is rewritten in tiles when loaded
#endif
    }
    void make_room(size_t others) {
        drop_request();
        const size_t away = gave_ ? tail_bytes_ : 0;  // given up, and still part of the weights
        const size_t held = weights.bytes + tail_.bytes + away;
        bool keep = has_room(others + away + kMargin) && (!limit_ || held + others <= limit_);
#ifndef __HIP__
        // A plan that reads blocks again holds for one share, one clip size and the memory that was free then. Kept, it
        // would sit under the upscaler and the video decode, and stay after the other program that shaped it has left.
        keep = keep && (streamed_ == kBlocks || (!bf16_weights() && !again_q8_));
#endif
        if (!keep) return drop_all();
        // The text encoder, the connectors and the video decode come next. Without the last blocks they stay near what
        // the steps used; the next clip's first step reads those again while the card runs the blocks before them.
        if (others && cut_ < kBlocks && loaded()) {
            tail_.clear();
            ready_ = cut_;
            gave_ = true;
        }
    }
    // The memory of those blocks again. The first step reads them; under WSL2 they are read here, as in load_weights().
    void load_tail() {
        gave_ = false;  // from here on a failure drops everything
        if (!kWsl) return place_tail(0);
        tail_.reserve(tail_bytes_);
        for (; ready_ < kBlocks; ++ready_) {
            if (!has_room(kMargin)) throw OutOfMemory();
            load([&](Pool& P) { b_[ready_] = load_block(P, P, ready_); }, &tail_);
        }
        up_.release();
    }
    // Reads the weights that `part` asks for; they are in place when this returns. On CUDA the first step may be
    // running: files are read and copied beside its kernels, and what sorts the weights waits for them in weights.st.
    template <class F>
    void load(F part, Pool* to = nullptr) {  // to: where it goes, weights if not given (CUDA)
        Pool list;
        list.plan = true;
        part(list);
#ifdef __HIP__
        up_.fetch(true);
        weights.reserve(list.bytes);
        part(weights);
#else
        up_.fetch(false);
        part(to ? *to : weights);
        LTX_CK(cudaStreamSynchronize(weights.st));
#endif
    }
    // One allocation for all weights, filled block by block: each block's tensors are read together. On HIP one per
    // block (at most 465 MiB): under WSL, on one of five RX 9070 XT PCs, the driver hung on more than 512 MiB at once.
    // On CUDA, when all weights fit, the blocks only get their memory here. The first step reads them. Not under WSL2:
    // there another program can take memory meanwhile, and only begin() can still hand the clip to another engine.
    void load_weights() {
#ifndef __HIP__
        cut_ = streamed_ == kBlocks && gives_back_ ? kBlocks - kTail : kBlocks;
        tail_bytes_ = 0;
        for (int i = cut_; i < kBlocks; ++i) tail_bytes_ += size_[i];
        weights.reserve(weight_bytes() - tail_bytes_);
#endif
        load([&](Pool& P) { load_outer(P); });
        if (streamed_ < kBlocks)
            for (Pool& B : buffer_) {
#ifdef __HIP__
                weights.reserve(block_);
#endif
                B.arena = (char*)weights.raw(B.cap = block_);
            }
#ifndef __HIP__
        // Also when some Q8_0 blocks are read again: the others are read by the first step, as when all stay.
        if (!kWsl && (streamed_ == kBlocks || type_ == GGML_TYPE_Q8_0)) {
            const size_t most = place_blocks(weights, 0, cut_);
            if (cut_ < kBlocks) return place_tail(most);
            up_.tmp(most);
            return;
        }
        if (cut_ < kBlocks) tail_.reserve(tail_bytes_);
#endif
        for (int i = 0, n = 0; i < kBlocks; ++i) {
            if (kWsl && !has_room(kMargin)) throw OutOfMemory();  // another program took memory meanwhile
            const bool read = n < kBlocks - streamed_ && i == again(n);
            load([&](Pool& P) {
                Pool& M = read ? buffer_[n % 2] : P;  // where the matrices go
                if (read) M.used = 0;
                pieces_[i].clear();
                if (read || bf16_weights()) M.later = &pieces_[i];  // listed, not read now
                b_[i] = load_block(P, M, i);
                M.later = nullptr;
            }, i < cut_ ? nullptr : &tail_);
            // BF16 matrices stay as they are in the file: they go straight into place. Through the read buffer a block
            // would be on the card twice while it loads.
            if (!read && bf16_weights()) {
                for (const Piece& p : pieces_[i]) up_.add(p.dst, nullptr, p.n, p.fd, p.off);
                up_.run();
            }
            n += read;
        }
        up_.release();
        ready_ = kBlocks;
    }
    // Where blocks [from, to) will lie in the arena of `pool`, so that a step can be recorded before they are read.
    // Returns the largest scratch that reading one of them takes.
    size_t place_blocks(const Pool& pool, int from, int to) {
        Pool place;
        place.plan = true;
        place.arena = pool.arena;
        place.used = pool.used;
        place.cap = pool.cap;
        size_t most = 0;
        for (int i = from; i < to; ++i) {
            up_.want.clear();
            block_at(place, i, true);
            most = std::max(most, up_.wanted());
        }
        up_.want.clear();
        return most;
    }
    void place_tail(size_t most) {
        tail_.reserve(tail_bytes_);
        up_.tmp(std::max(most, place_blocks(tail_, cut_, kBlocks)));
    }
    Block load_block(Pool& P, Pool& matrices, int i) {
        const std::string p = "transformer_blocks." + std::to_string(i) + ".";
        return Block::load(P, matrices, up_, type_, [&](const std::string& n) { return find(p + n); });
    }
    void load_outer(Pool& P) {
        auto f = [&](const char* n) { return load_f32(P, up_, {find(n)}); };
        vin_ = f("patchify_proj.weight");
        vinb_ = f("patchify_proj.bias");
        vkey_ = f("keyframes_abs_pos_embedding");
        vout_ = f("proj_out.weight");
        voutb_ = f("proj_out.bias");
        vtab_ = f("scale_shift_table");
        ain_ = f("audio_patchify_proj.weight");
        ainb_ = f("audio_patchify_proj.bias");
        aout_ = f("audio_proj_out.weight");
        aoutb_ = f("audio_proj_out.bias");
        atab_ = f("audio_scale_shift_table");
    }
    void drop_request() {  // also called by the destructor, so it must not throw
        if (coming_.valid()) coming_.wait();
        coming_ = {};
        for (cudaStream_t s : {st, audio_st_})
            if (s) finish(s);
        if (exec_) cudaGraphExecDestroy(exec_);
        if (graph_) cudaGraphDestroy(graph_);
        exec_ = nullptr;
        graph_ = nullptr;
#ifndef __HIP__
        int gpu;
        if (cudaGetDevice(&gpu) == cudaSuccess) cudaDeviceGraphMemTrim(gpu);
#endif
        clip.clear();
        v_lat = nullptr;
        if (loaded() || gave_) return;
        ready_ = 0;  // the first step did not run or did not end
        for (Pool& B : buffer_) B.clear();
        weights.clear();
        tail_.clear();
        up_.release();
    }
    void drop_all() {
        ready_ = 0;
        gave_ = false;
        drop_request();
    }
    // y[n][M] = W[M][K] x[n][K]
    void linear(const float* W, const float* x, float* y, int M, int K, int n) {
        const float one = 1.f, zero = 0.f;
        LTX_CK(cublasSgemm(bl_, CUBLAS_OP_T, CUBLAS_OP_N, M, n, K, &one, W, K, x, K, &zero, y, M));
    }

    // Everything that does not depend on the latents: rotary tables, and the modulation of every step (the timestep
    // networks are 1.8 GB, so they run once per schedule and leave).
    void prepare(const Clip& r, const float* v_ctx, const float* a_ctx) {
        const int B = r.passes, S = (int)r.sigmas.size(), K = (int)r.v_scale.size(), KA = (int)r.a_scale.size();
        Uploader& U = up_;
        Pool& P = clip;
        auto up = [&](const void* s, size_t n) {
            void* d = P.raw(n);
            U.copy(d, s, n);
            return d;
        };
        // timestep networks: [S][K] video token timesteps, [S][KA] audio token timesteps, [S] video and audio sigma
        std::vector<float> ev((size_t)S * K * 256), ea((size_t)S * KA * 256), esv((size_t)S * 256), esa((size_t)S * 256);
        auto wave = [](float* e, float t) {
            for (int i = 0; i < 128; ++i) {
                const float a = t * std::exp(-std::log(10000.f) * i / 128.f);
                e[i] = std::cos(a);
                e[128 + i] = std::sin(a);
            }
        };
        for (int s = 0; s < S; ++s) {
            wave(&esv[(size_t)s * 256], r.sigmas[s] * r.v_sigma * 1000.f);
            wave(&esa[(size_t)s * 256], r.sigmas[s] * r.a_sigma * 1000.f);
            for (int k = 0; k < K; ++k) wave(&ev[((size_t)s * K + k) * 256], r.sigmas[s] * r.v_scale[k] * 1000.f);
            for (int k = 0; k < KA; ++k) wave(&ea[((size_t)s * KA + k) * 256], r.sigmas[s] * r.a_scale[k] * 1000.f);
        }
        // What a network takes: each video token's timestep, each audio token's, the video's sigma or the audio's. The
        // gate of each cross attention takes the other part's sigma.
        enum From { video_tokens, audio_tokens, video_sigma, audio_sigma };
        struct Net {
            const char* n;
            int D, P;
            From from;
            size_t off, eoff;
        };
        const int DV = kDV, DA = kDA;
        const int rows[] = {K, KA, 1, 1};
        Net nets[] = {{"adaln_single", DV, 9, video_tokens},
                      {"audio_adaln_single", DA, 9, audio_tokens},
                      {"prompt_adaln_single", DV, 2, video_sigma},
                      {"audio_prompt_adaln_single", DA, 2, audio_sigma},
                      {"av_ca_video_scale_shift_adaln_single", DV, 4, video_tokens},
                      {"av_ca_audio_scale_shift_adaln_single", DA, 4, audio_tokens},
                      {"av_ca_a2v_gate_adaln_single", DV, 1, audio_sigma},
                      {"av_ca_v2a_gate_adaln_single", DA, 1, video_sigma}};
        slot_n_ = 0;
        for (Net& n : nets) {
            const int k = rows[n.from];
            n.off = slot_n_;
            slot_n_ += (size_t)k * n.P * n.D;
            if (&n - nets < 2) {
                n.eoff = slot_n_;
                slot_n_ += (size_t)k * n.D;
            }
        }
        table_ = P.get<float>(slot_n_ * S);
        slot_ = P.get<float>(slot_n_);
        std::vector<float> key = r.sigmas;
        key.push_back(-1.f);
        key.insert(key.end(), r.v_scale.begin(), r.v_scale.end());
        key.push_back(-1.f);
        key.insert(key.end(), r.a_scale.begin(), r.a_scale.end());
        key.push_back(r.v_sigma);
        key.push_back(r.a_sigma);
        const auto known = tables_.find(key);
        if (known != tables_.end())
            U.copy(table_, known->second.data(), known->second.size() * 4);
        else {
            Pool T;
            const std::vector<float>* waves[] = {&ev, &ea, &esv, &esa};
            float* in[4];
            for (int f = 0; f < 4; ++f) {
                in[f] = (float*)T.raw(waves[f]->size() * 4);
                U.copy(in[f], waves[f]->data(), waves[f]->size() * 4);
            }
            LTX_CK(finish(st));
            for (Net& n : nets) {
                Pool Q;
                Q.st = P.st;
                const int k = rows[n.from], N = S * k;
                const std::string p = n.n;
                auto f = [&](const char* s) { return load_f32(Q, U, {find(p + s)}); };
                float *w1 = f(".emb.timestep_embedder.linear_1.weight"),
                      *b1 = f(".emb.timestep_embedder.linear_1.bias"),
                      *w2 = f(".emb.timestep_embedder.linear_2.weight"),
                      *b2 = f(".emb.timestep_embedder.linear_2.bias"), *w3 = f(".linear.weight"),
                      *b3 = f(".linear.bias");
                float *h = Q.get<float>((size_t)N * n.D), *e = Q.get<float>((size_t)N * n.D),
                      *a = Q.get<float>((size_t)N * n.D), *o = Q.get<float>((size_t)N * n.P * n.D);
                LTX_CK(finish(st));
                linear(w1, in[n.from], h, n.D, 256, N);
                ltx_bias_silu<<<N, 128, 0, st>>>(h, b1, n.D, 1);
                linear(w2, h, e, n.D, n.D, N);
                ltx_bias_silu<<<N, 128, 0, st>>>(e, b2, n.D, 0);
                LTX_CK(cudaMemcpyAsync(a, e, (size_t)N * n.D * 4, cudaMemcpyDeviceToDevice, st));
                ltx_bias_silu<<<N, 128, 0, st>>>(a, nullptr, n.D, 1);
                linear(w3, a, o, n.P * n.D, n.D, N);
                ltx_bias_silu<<<N, 128, 0, st>>>(o, b3, n.P * n.D, 0);
                const size_t row = (size_t)k * n.P * n.D * 4;
                LTX_CK(cudaMemcpy2DAsync(table_ + n.off, slot_n_ * 4, o, row, row, S, cudaMemcpyDeviceToDevice, st));
                if (&n - nets < 2) {
                    const size_t er = (size_t)k * n.D * 4;
                    LTX_CK(cudaMemcpy2DAsync(table_ + n.eoff, slot_n_ * 4, e, er, er, S, cudaMemcpyDeviceToDevice, st));
                }
                LTX_CK(cudaGetLastError());  // of the launches: a bad table must not be kept for the next clip
                LTX_CK(cudaStreamSynchronize(st));
            }
            std::vector<float> host(slot_n_ * S);
            LTX_CK(cudaMemcpy(host.data(), table_, host.size() * 4, cudaMemcpyDeviceToHost));
            if (tables_.size() == 4) tables_.clear();  // T2V and I2V of two sizes
            tables_[key] = std::move(host);
        }
        c.v_mod = slot_ + nets[0].off;
        v_emb_ = slot_ + nets[0].eoff;
        c.a_mod = slot_ + nets[1].off;
        a_emb_ = slot_ + nets[1].eoff;
        c.v_pmod = slot_ + nets[2].off;
        c.a_pmod = slot_ + nets[3].off;
        c.v_cmod = slot_ + nets[4].off;
        c.a_cmod = slot_ + nets[5].off;
        c.v_cgate = slot_ + nets[6].off;
        c.a_cgate = slot_ + nets[7].off;
        std::vector<int> iv((size_t)B * r.tv), z((size_t)B * std::max({r.tv, r.ta, r.tc}), 0);
        for (size_t i = 0; i < iv.size(); ++i) iv[i] = r.v_row.empty() ? 0 : r.v_row[i % r.tv];
        c.idx_v = (int*)up(iv.data(), iv.size() * 4);
        std::vector<int> ia((size_t)B * r.ta);
        for (size_t i = 0; i < ia.size(); ++i) ia[i] = r.a_row.empty() ? 0 : r.a_row[i % r.ta];
        c.idx_a = (int*)up(ia.data(), ia.size() * 4);
        c.idx_0 = (int*)up(z.data(), z.size() * 4);
        mark_ = r.v_mark.empty() ? nullptr : (uint8_t*)up(r.v_mark.data(), r.v_mark.size());
        // rotary tables, [head][token][DH/2]
        auto rope = [&](const std::vector<float>& pos, int axes, int stride, int T, int D, const float*& cs,
                        const float*& sn) {
            static const float maxp[3] = {20.f, 2048.f, 2048.f};
            const int n = D / (2 * axes), pad = D / 2 - n * axes, h2 = D / kH / 2;
            std::vector<float> f(n), C, Z;
            for (int i = 0; i < n; ++i) f[i] = (float)(std::pow(10000.0, n > 1 ? (double)i / (n - 1) : 0.0) * M_PI / 2);
            // An axis has few distinct positions (frames, rows or columns): take their cos and sin once, then copy.
            std::map<std::pair<int, float>, std::vector<float>> seen;
            std::vector<const float*> row((size_t)T * axes);
            for (int t = 0; t < T; ++t)
                for (int a = 0; a < axes; ++a) {
                    const float *q = &pos[((size_t)a * stride + t) * 2], sum = q[0] + q[1];
                    std::vector<float>& r = seen[{a, sum}];
                    for (int i = r.size() / 2; i < n; ++i) {
                        const float v = f[i] * (sum / 2.f / maxp[a] * 2.f - 1.f);
                        r.push_back(std::cos(v));
                        r.push_back(std::sin(v));
                    }
                    row[(size_t)t * axes + a] = r.data();
                }
            C.reserve((size_t)T * D / 2);
            Z.reserve((size_t)T * D / 2);
            for (int h = 0; h < kH; ++h)
                for (int t = 0; t < T; ++t)
                    for (int d = h * h2; d < (h + 1) * h2; ++d) {
                        const float* r =
                            d < pad ? nullptr : row[(size_t)t * axes + (d - pad) % axes] + (d - pad) / axes * 2;
                        C.push_back(r ? r[0] : 1.f);
                        Z.push_back(r ? r[1] : 0.f);
                    }
            cs = (float*)up(C.data(), C.size() * 4);
            sn = (float*)up(Z.data(), Z.size() * 4);
        };
        rope(r.v_pos, 3, r.tv, r.tv, kDV, c.v_cos, c.v_sin);
        rope(r.a_pos, 1, r.ta, r.ta, kDA, c.a_cos, c.a_sin);
        rope(r.v_pos, 1, r.tv, r.tv, kDA, c.vc_cos, c.vc_sin);
        rope(r.a_pos, 1, r.ta, r.ta, kDA, c.ac_cos, c.ac_sin);
        c.v_ctx = (float*)up(v_ctx, (size_t)B * r.tc * kDV * 4);
        c.a_ctx = (float*)up(a_ctx, (size_t)B * r.tc * kDA * 4);
#ifdef __HIP__
        w.init<half>(P, B, r.tv, r.ta, r.tc);
#else
        if (bf16_weights())
            w.init<bf16>(P, B, r.tv, r.ta, r.tc);
        else
            w.init<XStage>(P, B, r.tv, r.ta, r.tc, is_kquant(type_) ? tiles_ : 0);
#endif
        w.st = st;
        wa_ = w;
#ifndef __HIP__
        if (bf16_weights()) wa_ = w.audio(P, audio_st_);
#endif
        v_lat = P.get<float>((size_t)r.tv * 128);
        a_lat = P.get<float>((size_t)r.ta * 128);
        v_vel = P.get<float>((size_t)B * r.tv * 128);
        a_vel = P.get<float>((size_t)B * r.ta * 128);
        tmp_ = P.get<float>((size_t)std::max(r.tv, r.ta) * kDV);
        LTX_CK(finish(st));
        up_.release();  // the read buffer: check_room() counts it again for the weights
    }
    template <class X>
    void enqueue(bool first) {
        using State = std::conditional_t<std::is_same<X, bf16>::value, bf16, float>;
        State *vx = (State*)w.vx, *ax = (State*)w.ax;
        linear(vin_, v_lat, tmp_, kDV, 128, w.TV);
        ltx_embed<<<w.B * w.TV, 128, 0, st>>>(tmp_, vinb_, vkey_, mark_, vx, kDV, w.TV);
        linear(ain_, a_lat, tmp_, kDA, 128, w.TA);
        ltx_embed<<<w.B * w.TA, 128, 0, st>>>(tmp_, ainb_, nullptr, nullptr, ax, kDA, w.TA);
        for (int i = 0, n = 0; i < kBlocks; ++i) {
            // The card runs block i - 1 meanwhile. One more than i, because the last norms read the next block's tables.
            for (; first && ready_ < std::min(i + 2, kBlocks); ++ready_)
                load([&](Pool& P) { block_at(P, ready_, false); }, ready_ < cut_ ? nullptr : &tail_);
            const bool read = n < kBlocks - streamed_ && i == again(n);
            if (read) {
                if (!coming_.valid()) read_ahead(n);
                coming_.get();
            }
            run_block<X>(b_[i], i + 1 < kBlocks ? &b_[i + 1] : nullptr, i, c, w, wa_, blas_);
            if (read) {
                LTX_CK(cudaEventRecord(left_[n % 2][0], st));
                if (wa_.st != st) LTX_CK(cudaEventRecord(left_[n % 2][1], wa_.st));
                n = (n + 1) % (kBlocks - streamed_);
                read_ahead(n);  // after the last block: the first, for the next pass
            }
        }
        // F32 from here on: in place, or in the BF16 blocks' largest buffer
        float *v = w.y ? (float*)w.y : (float*)w.vx, *a = w.y ? (float*)w.y : (float*)w.ax;
        ltx_out_norm<<<w.B * w.TV, 128, 0, st>>>(vx, v, vtab_, v_emb_, c.idx_v, kDV);
        linear(vout_, v, v_vel, 128, kDV, w.B * w.TV);
        ltx_bias_silu<<<w.B * w.TV, 128, 0, st>>>(v_vel, voutb_, 128, 0);
        ltx_out_norm<<<w.B * w.TA, 128, 0, st>>>(ax, a, atab_, a_emb_, c.idx_a, kDA);
        linear(aout_, a, a_vel, 128, kDA, w.B * w.TA);
        ltx_bias_silu<<<w.B * w.TA, 128, 0, st>>>(a_vel, aoutb_, 128, 0);
    }
    void enqueue(bool first) {
#ifdef __HIP__
        enqueue<half>(first);
#else
        bf16_weights() ? enqueue<bf16>(first) : enqueue<XStage>(first);
#endif
    }
    void select_step(int s) {
        LTX_CK(cudaMemcpyAsync(slot_, table_ + slot_n_ * s, slot_n_ * 4, cudaMemcpyDeviceToDevice, st));
    }
    // CUDA: records one whole step as a graph; after this a step allocates nothing. Streamed weights need the host in
    // every step, so there each step is launched kernel by kernel.
    void record() {
#ifndef __HIP__
        if (exec_ || streamed_ < kBlocks) return;
        LTX_CK(cudaStreamBeginCapture(st, cudaStreamCaptureModeThreadLocal));
        try {
            enqueue(false);
            LTX_CK(cudaGetLastError());
        } catch (...) {
            cudaStreamEndCapture(st,
                                 &graph_);  // else this thread stays in capture mode, where cudaMalloc is not allowed
            throw;
        }
        LTX_CK(cudaStreamEndCapture(st, &graph_));
        LTX_CK(cudaGraphInstantiate(&exec_, graph_, 0));
        if (loaded()) upload();
#endif
    }
    // cuBLAS allocates 32 MB inside the graph. Not beside the read buffer of the first step, which is larger.
    void upload() {
#ifndef __HIP__
        if (exec_) LTX_CK(cudaGraphUpload(exec_, st));  // none when blocks are read again
#endif
    }
    // Velocity of step s for v_lat and a_lat; asynchronous on st.
    void step(int s) {
        select_step(s);
        record();
        const bool first = !loaded();
        try {
            if (exec_ && !first)
                LTX_CK(cudaGraphLaunch(exec_, st));
            else
                enqueue(first);
            LTX_CK(cudaGetLastError());
            if (first) {
                up_.release();
                upload();
            }
        } catch (...) {
            if (first) drop_all();  // part of the weights may be missing
            throw;
        }
    }
};
}  // namespace ltx25

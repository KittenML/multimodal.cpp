// mm_kokoro.cpp - Multimodal.cpp Kokoro-82M CPU plugin, initial.
// Runs the Kokoro graph (models/kokoro/cpu/tools/kokoro_convert.py) on the tts08 graph executor and its AVX2 kernels,
// and registers the Kokoro SineGen (torch CPU RNG stream, torch op order) as the tts08 sine-gen hook.
#include "mm_kokoro.h"
#include "torch_cpu_rng.hpp"

#include "engine/model.hpp"
#include "engine/weights_loader.hpp"
#include "utils/json.hpp"
#include "gguf_pack.h"
#include "kokoro_arch.h"
#include "layers/signal.hpp"
#include "backend/cpu/ops_neon.hpp"
#include "engine/cpu_affinity.hpp"
#include "layers/conv1d.hpp"
#include "backend/cpu/ops/work_split.hpp"
#include <fstream>
#if defined(__APPLE__)
#include <TargetConditionals.h>
#include <sys/sysctl.h>
#endif
#if defined(__linux__)
#include <sched.h>
#endif

#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <mutex>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>
#ifdef _OPENMP
#include <omp.h>
#endif

struct vck_rng { TorchCpuRng r; };
struct vck_model {
    std::unique_ptr<InferenceModel> m;
    int threads = 0;
    std::vector<int> cpus;   // kokoro-phone: cores this model's calls run on (empty: the caller's own set)
};

bool kitten_cpu_backend_linked();  // models/kitten_tts/tts08 backend/cpu/cpu_backend.cpp

static thread_local std::string t_err;
static thread_local TorchCpuRng* t_rng = nullptr;
static std::mutex g_load_mutex;

static int fail(const std::string& e) { t_err = e; return 1; }

// Kokoro SineGen._f02sine + SineGen.forward (kokoro 0.9.4 istftnet.py), torch op order, fp32 tensors:
//   rad = (f0*(h+1) / sr) % 1;  rad[0,h] += rand_ini[h] (h>0)
//   rad_dn = interpolate(rad, 1/s, linear);  phase = cumsum(rad_dn) (double accumulator) * 2 * pi
//   up = interpolate(phase * s, s, linear);  sines = sin(up) * sine_amp
// torch's CPU linear interpolation evaluates t0*w0 + t1*w1 as fma(t0, w0, t1*w1) (GCC contraction in the AVX2
// kernel build); matching it makes the phase bit-identical. torch.sin uses SLEEF (<=1 ulp): ~10% of sines differ
// by 1 ulp of a 0.1-amplitude signal.
//   out = sines * uv + amp(uv) * randn   (randn drawn harmonic-major: the tensor is a transposed view)
// out layout: [T][H] (tts08 channels-last).
static void kokoro_sine_gen(const float* f0, float* out, int T, int harmonic_num, int sample_rate, float sine_amp,
                            float voiced_threshold, float noise_std, int upsample_scale, int rng_mode) {
    if (rng_mode != 1 || upsample_scale <= 0) throw std::runtime_error("kokoro sine gen: unsupported mode");
    TorchCpuRng* rng = t_rng;
    if (!rng) throw std::runtime_error("kokoro sine gen: no request RNG (vck_synthesize needs an rng)");
    const int H = harmonic_num + 1;
    const int s = upsample_scale;
    const int T_dn = (int)std::floor((double)T * (1.0 / (double)s));
    // rand_ini = torch.rand(1, H); rand_ini[:, 0] = 0
    std::vector<float> rand_ini(H);
    for (int h = 0; h < H; ++h) rand_ini[h] = rng->uniform_float();
    rand_ini[0] = 0.0f;
    const float sr = (float)sample_rate;
    const float scale_dn = (float)(1.0 / (1.0 / (double)s));   // area_pixel_compute_scale with scale_factor 1/s
    const float scale_up = (float)(1.0 / (double)s);
    const float two = 2.0f, pi_f = 3.14159265358979323846f, s_f = (float)s;
    // kokoro-phone: the H x T normal draws (one sequential torch-CPU stream, harmonic-major) run on one thread while
    // the other threads compute the harmonics' sines (each harmonic is independent; only rand_ini, drawn above, feeds
    // them). Same values in the same order as the serial loops, so the output bytes do not change.
    std::vector<float> noise((size_t)H * T);
    auto harmonic = [&](int h, std::vector<float>& rad, std::vector<float>& rad_dn, std::vector<float>& phase) {
        const float mult = (float)(h + 1);
        for (int t = 0; t < T; ++t) {
            const float fn = f0[t] * mult;
            float r = std::fmod(fn / sr, 1.0f);
            if (r != 0.0f && r < 0.0f) r += 1.0f;
            rad[t] = r;
        }
        rad[0] = rad[0] + rand_ini[h];
        for (int i = 0; i < T_dn; ++i) {
            float src = scale_dn * ((float)i + 0.5f) - 0.5f;
            if (src < 0.0f) src = 0.0f;
            const int i0 = (int)src;
            const int off = (i0 < T - 1) ? 1 : 0;
            const float l1 = std::min(std::max(src - (float)i0, 0.0f), 1.0f);
            const float l0 = 1.0f - l1;
            rad_dn[i] = std::fma(rad[i0], l0, rad[i0 + off] * l1);   // torch: t0*w0 + t1*w1, contracted
        }
        double acc = 0.0;
        for (int i = 0; i < T_dn; ++i) {
            acc += (double)rad_dn[i];
            const float c = (float)acc;
            phase[i] = ((c * two) * pi_f) * s_f;
        }
        for (int j = 0; j < T; ++j) {
            float src = scale_up * ((float)j + 0.5f) - 0.5f;
            if (src < 0.0f) src = 0.0f;
            const int i0 = (int)src;
            const int off = (i0 < T_dn - 1) ? 1 : 0;
            const float l1 = std::min(std::max(src - (float)i0, 0.0f), 1.0f);
            const float l0 = 1.0f - l1;
            const float up = std::fma(phase[i0], l0, phase[i0 + off] * l1);  // matches torch bits (measured 100%)
            out[(size_t)j * H + h] = std::sin(up) * sine_amp;
        }
    };
    // updated (kokoro-cpu, c1 latency): the H x T normals are split into a sequential part and a parallel part.
    // Each Box-Muller pair consumes exactly 4 mt19937 draws (two random64), so one thread draws the raw 32-bit stream
    // (cheap) while the others compute the harmonics; then every thread transforms its share of the pairs (log1p,
    // sqrt, cos, sin: the expensive part). Same draws, same double-precision expressions, same float casts, same
    // generator state and cache afterwards as rng->normal_double() called H*T times, so the output bytes do not
    // change (checked against the initial engine, models/kokoro/cpu/tools/plugin_parity.py).
    const size_t N = (size_t)H * (size_t)T;
    size_t k0 = 0;
    if (N > 0 && rng->has_cached) {  // the first normal is the one torch cached at the previous call
        noise[0] = (float)rng->cached;
        rng->has_cached = false;
        k0 = 1;
    }
    const size_t R = N - k0, P = (R + 1) / 2;
    std::vector<uint32_t> raw(4 * P);
    auto draw_raw = [&]() {
        for (size_t i = 0; i < 4 * P; ++i) raw[i] = rng->random();
    };
    const double two_pi = 2.0 * 3.14159265358979323846;  // the constant normal_double() folds
    const double u53 = std::ldexp(1.0, -53);
    auto transform = [&](size_t p0, size_t p1) {
        for (size_t q = p0; q < p1; ++q) {
            const uint64_t a = ((uint64_t)raw[4 * q] << 32) | raw[4 * q + 1];
            const uint64_t b = ((uint64_t)raw[4 * q + 2] << 32) | raw[4 * q + 3];
            const double u1 = (double)(a & ((1ULL << 53) - 1)) * u53;
            const double u2 = (double)(b & ((1ULL << 53) - 1)) * u53;
            const double r = std::sqrt(-2.0 * std::log1p(-u2));
            const double theta = two_pi * u1;
            const size_t i = k0 + 2 * q;
            noise[i] = (float)(r * std::cos(theta));
            if (i + 1 < N) {
                noise[i + 1] = (float)(r * std::sin(theta));
            } else {  // odd count: torch keeps the second value of the last pair for the next normal
                rng->cached = r * std::sin(theta);
                rng->has_cached = true;
            }
        }
    };
    // noise = noise_amp * randn_like(sine_waves); sine_waves = sine_waves * uv + noise
    const float amp_v = noise_std, amp_u = (float)(sine_amp / 3.0);
    auto apply = [&](int t0, int t1) {
        for (int t = t0; t < t1; ++t) {
            const float uv = f0[t] > voiced_threshold ? 1.0f : 0.0f;
            const float amp = uv * amp_v + (1.0f - uv) * amp_u;
            for (int h = 0; h < H; ++h) {
                const float n = noise[(size_t)h * T + t];
                float& o = out[(size_t)t * H + h];
                o = o * uv + amp * n;
            }
        }
    };
    constexpr size_t kPairChunk = 4096;
    const long n_chunks = (long)((P + kPairChunk - 1) / kPairChunk);
#ifdef _OPENMP
    const int nth = std::min(omp_get_max_threads(), std::max(H + 1, 16));
    if (nth > 1 && !omp_in_parallel()) {
#pragma omp parallel num_threads(nth)
        {
            {
                std::vector<float> rad(T), rad_dn(T_dn), phase(T_dn);
#pragma omp single nowait
                draw_raw();
#pragma omp for schedule(dynamic, 1)
                for (int h = 0; h < H; ++h) harmonic(h, rad, rad_dn, phase);
            }  // implicit barrier: the raw stream is complete
#pragma omp for schedule(static)
            for (long c = 0; c < n_chunks; ++c)
                transform((size_t)c * kPairChunk, std::min(P, (size_t)(c + 1) * kPairChunk));
            const int nt = omp_get_num_threads(), me = omp_get_thread_num();
            apply((int)((long)T * me / nt), (int)((long)T * (me + 1) / nt));
        }
    } else
#endif
    {
        std::vector<float> rad(T), rad_dn(T_dn), phase(T_dn);
        for (int h = 0; h < H; ++h) harmonic(h, rad, rad_dn, phase);
        draw_raw();
        transform(0, P);
        apply(0, T);
    }
    // SourceModuleHnNSF: noise = torch.randn_like(uv) (contiguous [1,T,1]); unused, but it advances the stream.
    rng->skip_normal_fill_float(T);
}

// kokoro-phone updated: requested dynamic split ("" = leave tts08's setting, "auto", or a number), applied at load.
static std::string g_dyn_request;

// cpu_capacity of every CPU this thread may run on; true when they differ (big.LITTLE / prime + performance mixes).
static bool vck_mixed_capacity_cpus() {
#if defined(__linux__)
    cpu_set_t set;
    CPU_ZERO(&set);
    if (sched_getaffinity(0, sizeof(set), &set) != 0) return false;
    long first = -1;
    for (int c = 0; c < CPU_SETSIZE; ++c) {
        if (!CPU_ISSET(c, &set)) continue;
        std::ifstream f("/sys/devices/system/cpu/cpu" + std::to_string(c) + "/cpu_capacity");
        long v = -1;
        if (!(f >> v)) continue;
        if (first < 0) first = v;
        else if (v != first) return true;
    }
#endif
    return false;
}

static void vck_apply_dyn(int threads) {
    if (g_dyn_request.empty()) return;
    int n = 0;
    if (g_dyn_request == "auto") n = (threads > 1 && vck_mixed_capacity_cpus()) ? 4 : 0;
    else n = std::max(0, std::atoi(g_dyn_request.c_str()));
    kt_dynamic_chunks_setting().store(n);
}

namespace {
struct HookInstaller {
    HookInstaller() {
        kt_sine_gen_hook = &kokoro_sine_gen;
        // 6x16 conv tile (same values as the 4x24 tile; generator C_out 128/256 has no 8-col remainder).
        // S0 (models/kokoro/cpu/bench/convbench.cpp, one Zen 2 core): 1.25-1.29x faster on all 9 generator shapes,
        // bit-identical outputs. On by default; VCK_CONV_6X16=0 restores the 4x24 tile.
        const char* e = std::getenv("VCK_CONV_6X16");
        kt_conv_6x16 = !(e && e[0] == '0');
        // Thread-count-invariant AdaIN statistics: output bytes do not depend on the thread count (adaptive
        // parallelism, c1 vs c64). VCK_ADAIN_DET=0 restores the tts08 per-thread partials.
        const char* d = std::getenv("VCK_ADAIN_DET");
        kt_adain_det = !(d && d[0] == '0');
        // kokoro-phone: ARM AdaIN->Snake/LeakyReLU epilogue + conv->Add residual fusions (the x86 Q2/Q2b plans, with a
        // NEON epilogue that repeats the unfused ops exactly). On by default for Kokoro; VCK_ARM_FUSE=0 turns it off.
        const char* f = std::getenv("VCK_ARM_FUSE");
        kt_arm_fuse = !(f && f[0] == '0');
        // kokoro-phone: NEON K-fused conv / sgemm tile (0 = tts08 8x8, 1 = 10x8, 2 = 6x16; all bit-identical).
        // Default 1: +3.6-10.2% on every Kokoro conv shape and +2.6-7.2% on the GEMM shapes on an S25 prime core
        // (S0, s001/s003); 2 spills registers (0.55x). VCK_NEON_TILE overrides. No effect off ARM.
        const char* nt = std::getenv("VCK_NEON_TILE");
        kt_neon_tile = nt ? std::atoi(nt) : 1;
        // kokoro-phone: VCK_WINO_CHUNK=N runs Winograd convs in chunks of N output rows (same bytes, ~8x less touched
        // scratch). OFF by default: on the S25 it was ~40% slower per request (s005 x02 vs x03; cause not found yet;
        // neutral on x86), so it stays opt-in until profiled on the phone.
        const char* wc = std::getenv("VCK_WINO_CHUNK");
        kt_wino_chunk_rows = wc ? std::atoi(wc) : 0;
        // kokoro-phone: VCK_WINO_MAX_CIN=N keeps convs wider than N input channels on the direct kernel (default 0: no cap).
        const char* wm = std::getenv("VCK_WINO_MAX_CIN");
        kt_wino_max_cin = wm ? std::atoi(wm) : 0;
        // kokoro-phone updated: VCK_WINO_BLOCK=N runs Winograd convs as per-thread blocks of N output rows (same bytes;
        // scratch per thread instead of per conv). VCK_DYN=N|auto: tts08's dynamic tile split (N chunks per thread;
        // auto = 4 when the cores this process may run on differ in cpu_capacity, e.g. the S24's X4 + A720 pair).
        // On by default on Arm, where the convs run Winograd: without it one conv of the vocoder needs working memory
        // that grows with the sentence (0.75 GB at 450 characters) in every executor. VCK_WINO_BLOCK=0 turns it off.
#if defined(__aarch64__) || defined(_M_ARM64)
        kt_wino_block_rows = 320;
#endif
        if (const char* wb = std::getenv("VCK_WINO_BLOCK")) kt_wino_block_rows = std::atoi(wb);
        if (const char* dy = std::getenv("VCK_DYN")) g_dyn_request = dy;
    }
} g_hook_installer;

class ThreadsScope {
public:
    explicit ThreadsScope(int n) {
#ifdef _OPENMP
        if (n > 0) { saved_ = omp_get_max_threads(); omp_set_num_threads(n); }
#endif
    }
    ~ThreadsScope() {
#ifdef _OPENMP
        if (saved_ > 0) omp_set_num_threads(saved_);
#endif
    }
private:
    int saved_ = 0;
};
}  // namespace

extern "C" {

int vck_load(const char* arch_json, const char* weights, int threads, vck_model** out) {
    if (!arch_json || !weights || !out) return fail("arguments required");
    // Static-library builds (the Multimodal.cpp plugin) drop unreferenced objects and their static initialisers; this
    // reference keeps the tts08 CPU backend (and its registration) in the link.
    if (!kitten_cpu_backend_linked()) return fail("tts08 CPU backend not linked");
    try {
        std::lock_guard<std::mutex> lk(g_load_mutex);
        auto* m = new vck_model;
        m->threads = threads;
        // kokoro-phone: VCK_PIN_FASTEST=N runs this model's load and every call on the N fastest cores (the tts08 phone
        // default, engine/cpu_affinity.hpp: the OpenMP team is created inside the scope and keeps the set; the caller's
        // own thread gets its CPU set back after each call). Only which core computes a tile changes, never a value.
        if (const char* pf = std::getenv("VCK_PIN_FASTEST")) {
            const int n = std::atoi(pf);
            const auto by_speed = kt_cpus_by_speed();
            for (int i = 0; i < n && i < (int)by_speed.size(); ++i) m->cpus.push_back(by_speed[i].id);
        }
        KtAffinityScope cores(m->cpus);
        ThreadsScope ts(threads);
        vck_apply_dyn(threads);
#if TARGET_OS_OSX && defined(KITTEN_HAVE_ACCELERATE)
        // A Mac with SME2 (M4 and later) runs large convolutions and matrix products (M >= 16, 262144+ multiply-adds)
        // on the matrix unit, through Accelerate: no NEON tiles, and no Winograd with its copies of the weights. A value
        // already in the environment wins, and KITTEN_ACCEL_SGEMM=0 turns it off.
        // shortcut: timed on an M6 only; M1 to M3 keep the NEON kernels. KITTEN_ACCEL_SGEMM is process-wide and cached
        // on first use, so a custom Kokoro + Mithi build shares it; releases hold one model per process.
        int sme2 = 0;
        size_t sme2_size = sizeof sme2;
        if (sysctlbyname("hw.optional.arm.FEAT_SME2", &sme2, &sme2_size, nullptr, 0) == 0 && sme2)
            setenv("KITTEN_ACCEL_SGEMM", "1", 0);
        if (const char* accel = std::getenv("KITTEN_ACCEL_SGEMM"); accel && accel[0] == '1') {
            setenv("KITTEN_FP32_CONV1D_DIRECT", "1", 0);
            if (!std::getenv("VCK_NEON_TILE")) kt_neon_tile = 0;
        }
#endif
        // kokoro-phone: VCK_MEMORY_MODE = latency (default) | low | extreme (tts08 memory modes; on ARM the low modes
        // also pack kernel-3 convs for direct conv instead of Winograd, and free working memory after each call).
#if defined(__APPLE__)
        // Working buffers of 1 MiB and more come from mmap, so one that is replaced by a larger one (a longer sentence)
        // leaves the process footprint at once. macOS libmalloc keeps freed large blocks and counts them: one executor
        // that has spoken 24 sentences holds 2.6 GB with malloc and 1.3 GB with mmap. The tts08 allocator reads this on
        // its first use; a value already in the environment wins, and 0 turns it off.
        setenv("KITTEN_MMAP_ALLOC_MIN", "1048576", 0);
        // With that variable set the allocator would also remap the pages of large blocks just before freeing them.
        // Every executor's load then faults its buffers in again (0.4 s later ready with 12 executors) for about 0.1 GB
        // less at peak, so that step is off here.
        setenv("KITTEN_FREE_HINT", "0", 0);
#endif
        InferenceMemoryMode mode = InferenceMemoryMode::Latency;
        if (const char* mm = std::getenv("VCK_MEMORY_MODE")) {
            if (!std::strcmp(mm, "low")) mode = InferenceMemoryMode::LowMemory;
            else if (!std::strcmp(mm, "extreme")) mode = InferenceMemoryMode::ExtremeLowMemory;
        }
        const std::string wpath = weights;
        if (wpath.size() > 5 && wpath.compare(wpath.size() - 5, 5, ".gguf") == 0) {
            // GGUF pack: the graph is built in (kokoro_arch.h) and every W1X1 tensor is derived from the pack's
            // publisher tensors as it is read (models/kokoro/gguf_pack.cc); arch_json is ignored.
            std::string err;
            std::unique_ptr<mm_kokoro::Gguf> g = mm_kokoro::Gguf::open(wpath, &err);
            if (!g) { delete m; return fail(err); }
            const std::string arch_key = wpath + "#kokoro_fp32_arch.json";
            struct Registered {
                std::string arch, weights;
                ~Registered() { json_memory_files().erase(arch); set_weight_source(weights, {}); }
            } reg{arch_key, wpath};
            json_memory_files()[arch_key] = kKokoroFp32Arch;
            const mm_kokoro::Gguf* gp = g.get();
            set_weight_source(wpath, [gp](const std::string& name, std::vector<int32_t>& shape, std::vector<uint8_t>& bytes) {
                return mm_kokoro::cpu_tensor(*gp, name, &shape, &bytes);
            });
            try {
                m->m = std::make_unique<InferenceModel>(arch_key, wpath, mode);
            } catch (...) { delete m; throw; }
            g->release_pages();
        } else {
            m->m = std::make_unique<InferenceModel>(arch_json, weights, mode);
        }
        *out = m;
        return 0;
    } catch (const std::exception& e) {
        return fail(e.what());
    }
}

void vck_free_model(vck_model* m) { delete m; }

int vck_load_shared(const char* arch_json, const char* weights, int threads, vck_model* donor, vck_model** out,
                    size_t* shared_bytes) {
    if (!donor) return fail("donor required");
    if (int rc = vck_load(arch_json, weights, threads, out)) return rc;
    try {
        std::lock_guard<std::mutex> lk(g_load_mutex);
        const auto st = (*out)->m->share_weights_from(*donor->m);
        if (shared_bytes) *shared_bytes = st.bytes;
        return 0;
    } catch (const std::exception& e) {
        vck_free_model(*out);
        *out = nullptr;
        return fail(e.what());
    }
}

void vck_set_cancel_flag(vck_model* m, const void* flag) {
    if (m) m->m->set_cancel_flag(static_cast<const std::atomic<int>*>(flag));
}

size_t vck_memory_json(vck_model* m, char* buf, size_t cap) {
    if (!m) return 0;
    const ModelMemoryReport r = m->m->memory_report();
    char tmp[512];
    const int n = std::snprintf(tmp, sizeof tmp,
        "{\"weights\":%zu,\"activations\":%zu,\"slots\":%d,\"scratch\":%zu,\"layer_local\":%zu,\"state\":%zu,\"staging\":%zu}",
        r.persistent_weights_bytes, r.activation_slots_bytes, r.activation_slot_count, r.scratch_buffers_bytes,
        r.layer_local_scratch_bytes, r.persistent_state_bytes, r.staging_buffers_bytes);
    if (buf && cap) std::snprintf(buf, cap, "%s", tmp);
    return (size_t)n + 1;
}

size_t vck_activation_bytes(vck_model* m) {
    if (!m) return 0;
    const ModelMemoryReport r = m->m->memory_report();
    return r.activation_slots_bytes + r.scratch_buffers_bytes + r.layer_local_scratch_bytes;
}
void vck_set_threads(vck_model* m, int threads) { if (m && threads > 0) m->threads = threads; }

vck_rng* vck_rng_new(uint64_t seed) { return new vck_rng{TorchCpuRng(seed)}; }
void vck_rng_free(vck_rng* r) { delete r; }

int vck_synthesize(vck_model* m, const int32_t* ids, size_t n_ids, const float* style, float speed, vck_rng* rng,
                   float** out_audio, size_t* out_samples) {
    if (!m || !ids || !n_ids || !style || !out_audio || !out_samples) return fail("arguments required");
    *out_audio = nullptr;
    *out_samples = 0;
    if (n_ids > 512) return fail("too many tokens (max 512 incl. start/end)");
    try {
        std::vector<float> idf(ids, ids + n_ids);
        std::vector<float> sdec(style, style + 128), spred(style + 128, style + 256);
        std::unordered_map<std::string, ModelIOTensor> in;
        in["phoneme_ids"] = ModelIOTensor(idf.data(), {(int)n_ids, 1});
        in["style_dec"] = ModelIOTensor(sdec.data(), {128});
        in["style_pred"] = ModelIOTensor(spred.data(), {128});
        std::unordered_map<std::string, ModelIOTensor> outs;
        {
            KtAffinityScope cores(m->cpus);
            ThreadsScope ts(m->threads);
            t_rng = rng ? &rng->r : nullptr;
            m->m->set_speed(speed);
            outs = m->m->forward(in);
            t_rng = nullptr;
        }
        auto it = outs.find("t_audio");
        if (it == outs.end()) return fail("no t_audio output");
        const size_t n = it->second.numel();
        float* a = (float*)std::malloc(std::max<size_t>(n, 1) * sizeof(float));
        if (!a) return fail("out of memory");
        std::memcpy(a, it->second.as_float(), n * sizeof(float));
        *out_audio = a;
        *out_samples = n;
        return 0;
    } catch (const InferenceCancelled&) {
        t_rng = nullptr;
        t_err = "cancelled";
        return VCK_CANCELLED;
    } catch (const std::exception& e) {
        t_rng = nullptr;
        return fail(e.what());
    }
}

// Debug: forward and return a named graph output (the arch must list it in "outputs").
int vck_forward_named(vck_model* m, const int32_t* ids, size_t n_ids, const float* style, float speed, vck_rng* rng,
                      const char* name, float** out, size_t* n_out, int* shape3) {
    try {
        std::vector<float> idf(ids, ids + n_ids);
        std::vector<float> sdec(style, style + 128), spred(style + 128, style + 256);
        std::unordered_map<std::string, ModelIOTensor> in;
        in["phoneme_ids"] = ModelIOTensor(idf.data(), {(int)n_ids, 1});
        in["style_dec"] = ModelIOTensor(sdec.data(), {128});
        in["style_pred"] = ModelIOTensor(spred.data(), {128});
        ThreadsScope ts(m->threads);
        t_rng = rng ? &rng->r : nullptr;
        m->m->set_speed(speed);
        auto outs = m->m->forward(in);
        t_rng = nullptr;
        auto it = outs.find(name);
        if (it == outs.end()) return fail(std::string("no output ") + name);
        const size_t n = it->second.numel();
        float* a = (float*)std::malloc(std::max<size_t>(n, 1) * sizeof(float));
        std::memcpy(a, it->second.as_float(), n * sizeof(float));
        for (int i = 0; i < 3; ++i) shape3[i] = it->second.dim(i);
        *out = a;
        *n_out = n;
        return 0;
    } catch (const std::exception& e) {
        t_rng = nullptr;
        return fail(e.what());
    }
}

// Debug: run the Kokoro sine generator alone on audio-rate f0 [T] with a fresh seeded stream; out [T][9].
int vck_debug_sine_gen(const float* f0, int T, uint64_t seed, float* out) {
    try {
        TorchCpuRng r(seed);
        t_rng = &r;
        kokoro_sine_gen(f0, out, T, 8, 24000, 0.1f, 10.0f, 0.003f, 300, 1);
        t_rng = nullptr;
        return 0;
    } catch (const std::exception& e) {
        t_rng = nullptr;
        return fail(e.what());
    }
}

// kokoro-phone updated: the VCK_* environment switches as a call (the plugin's load options). Process-wide; call before
// vck_load (conv, wino_*, neon_tile and memory_mode take effect when weights are packed). Returns 0, or 1 for an
// unknown key or value.
static void set_runtime_option(const char* key, const char* value) {
#if defined(_WIN32)
    _putenv_s(key, value);
#else
    setenv(key, value, 1);
#endif
}

int vck_set_option(const char* key, const char* value) {
    if (!key || !value) return 1;
    const std::string k = key, v = value;
    std::lock_guard<std::mutex> lk(g_load_mutex);
    if (k == "conv") {
        if (v == "direct") set_runtime_option("KITTEN_FP32_CONV1D_DIRECT", "1");
        else if (v == "winograd") set_runtime_option("KITTEN_FP32_CONV1D_DIRECT", "0");
        else return 1;
    } else if (k == "wino_block") { kt_wino_block_rows = std::max(0, std::atoi(value)); }
    else if (k == "wino_max_cin") { kt_wino_max_cin = std::max(0, std::atoi(value)); }
    else if (k == "wino_block_odd") { kt_wino_block_odd = std::atoi(value) != 0; }
    else if (k == "neon_tile") { const int t = std::atoi(value); if (t < 0 || t > 2) return 1; kt_neon_tile = t; set_runtime_option("VCK_NEON_TILE", value); }
    else if (k == "dyn") { if (v != "auto" && (v.empty() || v.find_first_not_of("0123456789") != std::string::npos)) return 1; g_dyn_request = v; }
    else if (k == "pin_fastest") { set_runtime_option("VCK_PIN_FASTEST", value); }
    else if (k == "memory_mode") { if (v != "latency" && v != "low" && v != "extreme") return 1; set_runtime_option("VCK_MEMORY_MODE", value); }
    else return 1;
    return 0;
}

void vck_free(void* p) { std::free(p); }
const char* vck_last_error(void) { return t_err.c_str(); }

void vck_set_profile(vck_model* m, int enabled) { if (m) m->m->set_profile_enabled(enabled != 0); }

size_t vck_profile_dump(vck_model* m, char* buf, size_t cap, int reset) {
    if (!m) return 0;
    std::ostringstream os;
    const auto& types = m->m->layer_op_types();
    for (const auto& kv : m->m->layer_profile()) {
        auto t = types.find(kv.first);
        os << kv.first << '\t' << (t == types.end() ? "?" : t->second) << '\t' << kv.second << '\n';
    }
    const std::string s = os.str();
    if (buf && cap) {
        const size_t k = std::min(cap - 1, s.size());
        std::memcpy(buf, s.data(), k);
        buf[k] = 0;
    }
    if (reset) m->m->reset_profile();
    return s.size() + 1;
}

const char* vck_build_info(void) {
#ifdef _OPENMP
    return "mm_kokoro; tts08 executor; OpenMP";
#else
    return "mm_kokoro; tts08 executor; no OpenMP";
#endif
}

}  // extern "C"

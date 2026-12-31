// conv1d.cpp — Conv1dFp32 and ConvTranspose1dFp32 layer implementations
//
// Layout convention: 1-D tensors use shape {C, T, 1}.
// Buffer memory: [T, C] (NHWC with H=T, W=1).
//
// Conv1dFp32 reuses conv2d_fp32_nhwc with kH=kernel_size, kW=1.
// ConvTranspose1dFp32 uses GEMM-per-kernel-position + scatter-add (groups==1)
// or scalar scatter-add fallback (groups > 1).

#include "conv1d.hpp"
#include <atomic>
#include "backend/cpu/ops_neon.hpp"
#include "backend/cpu/arm_isa.hpp"
#include "engine/load_options.hpp"
#include "backend/cpu/ops/profile_internal.hpp"
#include "backend/backend.hpp"
#include <cstdlib>
#include <cstring>
#include <vector>
#include <new>
#include <algorithm>
#ifdef _OPENMP
#include <omp.h>
#endif

// kfp32 Q6a: the fp32 conv input pad copy was a single-threaded memcpy of the whole [T, C_in] input (2.4 MB per audio
// second at C=128 in the generator's last stage) in front of every K-split conv. Split it over the team (pure copy).
static void kfp32_par_memcpy(float* dst, const float* src, size_t n)
{
#ifdef _OPENMP
    static const bool par = [] { const char* v = std::getenv("KITTEN_FP32_PAR_PAD"); return !(v && v[0] == '0'); }();
    const int nt = omp_get_max_threads();
    if (par && nt > 1 && !omp_in_parallel() && n >= (size_t)1 << 16) {
#pragma omp parallel num_threads(nt)
        {
            const size_t t = (size_t)omp_get_thread_num(), k = (size_t)omp_get_num_threads();
            const size_t per = (n + k - 1) / k, b = std::min(n, t * per), e = std::min(n, b + per);
            if (e > b) memcpy(dst + b, src + b, (e - b) * sizeof(float));
        }
        return;
    }
#endif
    memcpy(dst, src, n * sizeof(float));
}

// ─────────────────────────────────────────────────────────────────
// helpers — use shared read_f32_tensor() from layer.hpp
// ─────────────────────────────────────────────────────────────────
static inline bool read_f32(const ReadTensorFn& r, const std::string& k,
                             std::vector<float>& out)
{ return read_f32_tensor(r, k, out); }

template <typename T>
static void release_vector(std::vector<T>& v)
{
    kitten_hint_vector(v);  // Q21 (Apple low-memory): drop the pages from phys_footprint before the free
    std::vector<T>().swap(v);
}

static float* conv1d_float_scratch(BufferView view,
                                   std::vector<float>& fallback,
                                   size_t elems)
{
    const size_t bytes = elems * sizeof(float);
    if (view.valid() && view.bytes >= bytes) return view.as<float>();
    if (fallback.size() < elems) fallback.resize(elems);
    return fallback.data();
}

// kokoro-phone: Winograd convs run in chunks of this many output rows (0 = off, the tts08 default); see forward().
int kt_wino_chunk_rows = 0;
// Per-thread blocked Winograd (0 = off, the tts08 default); see forward().
int kt_wino_block_rows = 0;
int kt_wino_block_odd = 1;

// Per-thread scratch of the blocked Winograd path: one anonymous mapping per OpenMP thread, grown (never shrunk) to
// the largest block any conv needs. A mapping, not a heap vector, so a grown buffer's old pages go back to the OS at
// once (glibc/scudo keep freed large heap blocks around, which showed up as extra peak RSS on x86).
#if defined(__unix__) || defined(__APPLE__)
#include <sys/mman.h>
static float* wino_block_scratch(size_t floats) {
    struct Map { void* p = nullptr; size_t bytes = 0; ~Map() { if (p) munmap(p, bytes); } };
    static thread_local Map m;
    const size_t need = floats * sizeof(float);
    if (need > m.bytes) {
        if (m.p) munmap(m.p, m.bytes);
        const size_t bytes = (need + ((size_t)1 << 20) - 1) & ~(((size_t)1 << 20) - 1);
        void* p = mmap(nullptr, bytes, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
        if (p == MAP_FAILED) { m.p = nullptr; m.bytes = 0; return nullptr; }
        m.p = p; m.bytes = bytes;
    }
    return static_cast<float*>(m.p);
}
#else
static float* wino_block_scratch(size_t floats) {
    static thread_local std::vector<float> v;
    if (v.size() < floats) v.resize(floats);
    return v.data();
}
#endif
// kokoro-phone: Winograd only for convs with at most this many input channels (0 = no limit, the tts08 default).
int kt_wino_max_cin = 0;

// mode-kitten Q17: rows per block of the streamed in-place K-fused conv (0 = off: full padded copy, as before).
static int conv1d_stream_rows()
{
    static const int rows = [] {
        const char* v = std::getenv("KITTEN_FP32_CONV_STREAM_ROWS");
        return (v && v[0]) ? std::max(0, std::atoi(v)) : 2048;
    }();
    return rows;
}

// track-a-android: set by InferenceModel before it loads weights (true for the low-memory and extreme-low-memory
// modes). The fp32 kernel-3 convs choose their kernel when their weights are packed, from this hint.
static std::atomic<bool> g_conv1d_low_memory_hint{false};
void kitten_conv1d_set_low_memory_hint(bool low_memory) { g_conv1d_low_memory_hint.store(low_memory); }

static bool conv1d_direct_by_default()
{
#if defined(__AVX2__) || defined(__AVX512F__)
    return true;
#else
    // ARM: Winograd F(4,3) keeps 6 transformed copies of each kernel-3 weight (+131 MiB after load for mini, peak
    // 820 vs 370 MiB on the va set, GB10 1 thread, MEASURED in notes/android.md) and is faster (direct conv +16% CPU
    // time on GB10, +26-28% RTF on the Mac). So the low-memory modes use direct conv; latency mode keeps Winograd.
    // KITTEN_FP32_CONV1D_DIRECT still overrides both.
    return g_conv1d_low_memory_hint.load();
#endif
}

// track-c-armkern C2 (LOSSY, gated): fp16 compute for the K-fused direct conv1d (backend/cpu/isa/conv_fp16.cpp) when
// KITTEN_FP16_COMPUTE=1 and the CPU has FEAT_FP16 (not A53: then the fp32 kernels run). Forces direct conv (no
// Winograd) for kernel_size > 1 and keeps those weights only in fp16. Read once.
static bool conv1d_fp16_compute_on()
{
#if defined(KT_ARM_ISA_DISPATCH)
    static const bool env_on = [] {
        const char* e = std::getenv("KITTEN_FP16_COMPUTE");
        return e && e[0] == '1';
    }();
    const int o = kt_load_overrides().fp16_compute;  // C API option for this load, if set
    return (o >= 0 ? o == 1 : env_on) && kt_arm_has_fp16();
#else
    return false;
#endif
}

static bool conv1d_use_direct_kernel(int kernel_size)
{
    const char* v = std::getenv("KITTEN_FP32_CONV1D_DIRECT");
    if (!v || !v[0]) return conv1d_direct_by_default();
    if (v[0] == '0' || !std::strcmp(v, "wino")) return false;
    if (!std::strcmp(v, "1") || !std::strcmp(v, "all")) return true;

    const char* p = v;
    while (*p) {
        while (*p == ',' || *p == ':' || *p == ';' || *p == ' ') ++p;
        char* end = nullptr;
        const long k = std::strtol(p, &end, 10);
        if (end == p) break;
        if (k == kernel_size) return true;
        p = end;
    }
    return false;
}

// ─────────────────────────────────────────────────────────────────
// Conv1dFp32
// ─────────────────────────────────────────────────────────────────

void Conv1dFp32::load_weights(const ReadTensorFn& read)
{
    std::vector<float> raw_weight;
    read_f32(read, name + ".weight", raw_weight);
    read_f32(read, name + ".bias",   bias_fp32);

    const int C_in_g = C_in / std::max(groups, 1);
    const int K      = kernel_size * C_in_g;
    if (groups > 1 && C_in % groups != 0) bad_weights(name + ": C_in is not a multiple of groups");
    need_values(raw_weight, layer_elems(name, {C_out, C_in_g, kernel_size}), name + ".weight");
    allow_values(bias_fp32, (size_t)C_out, name + ".bias");

    // Reorder NCHW [C_out, C_in/g, kH] → NHWC [C_out, kH, C_in/g]
    weight_fp32.resize((size_t)C_out * K);
    for (int co = 0; co < C_out; ++co)
        for (int kh = 0; kh < kernel_size; ++kh)
            for (int ci = 0; ci < C_in_g; ++ci)
                weight_fp32[(size_t)co * K + kh * C_in_g + ci] =
                    raw_weight[(size_t)co * C_in_g * kernel_size + ci * kernel_size + kh];
    release_vector(raw_weight);  // Q22: no longer needed; give its pages back before packing

    if (groups == 1 && stride == 1) {
        std::vector<float> w_k((size_t)C_out * C_in_g);
        const size_t nb_per_pack = packed_f32_elems(C_out, C_in_g) * sizeof(float);

        const bool fp16c = kernel_size > 1 && conv1d_fp16_compute_on();
        // kokoro-phone (opt-in, kt_wino_max_cin > 0): convs wider than this many input channels stay on the direct
        // kernel (Kokoro's 512-1090-channel decoder convs: ~5% of the time but ~130 MB of Winograd weight copies).
        const bool use_direct = fp16c || conv1d_use_direct_kernel(kernel_size) ||
                                (kt_wino_max_cin > 0 && C_in_g > kt_wino_max_cin);

        if (kernel_size == 3 && wino_dil_ok() && !use_direct) {
            // Winograd F(4,3) filter transform G (6×3)
            static const float G[6][3] = {
                { 1.f/4,    0.f,      0.f   },
                {-1.f/6,  -1.f/6,  -1.f/6  },
                {-1.f/6,   1.f/6,  -1.f/6  },
                { 1.f/24,  1.f/12,  1.f/6  },
                { 1.f/24, -1.f/12,  1.f/6  },
                {   0.f,    0.f,     1.f   },
            };
            w_wino_packed_.resize(6);
            for (int p = 0; p < 6; ++p) {
                for (int co = 0; co < C_out; ++co) {
                    for (int ci = 0; ci < C_in_g; ++ci) {
                        float g0 = weight_fp32[(size_t)co*K + 0*C_in_g + ci];
                        float g1 = weight_fp32[(size_t)co*K + 1*C_in_g + ci];
                        float g2 = weight_fp32[(size_t)co*K + 2*C_in_g + ci];
                        w_k[co * C_in_g + ci] = G[p][0]*g0 + G[p][1]*g1 + G[p][2]*g2;
                    }
                }
                float* pk = pack_weights_f32(w_k.data(), C_out, C_in_g);
                w_wino_packed_[p] = Buffer(pk, nb_per_pack, MemSpace::Host,
                    [](void* p){ kitten_delete_floats(p); });
            }
        } else if (kernel_size == 7 && wino_dil_ok() && !use_direct) {
            // Winograd F(2,7) filter transform G (8×7)
            static const float G[8][7] = {
                {-1.f/36,      0.f,      0.f,      0.f,      0.f,       0.f,     0.f},
                { 1.f/48,  1.f/48,  1.f/48,  1.f/48,  1.f/48,  1.f/48,  1.f/48},
                { 1.f/48, -1.f/48,  1.f/48, -1.f/48,  1.f/48, -1.f/48,  1.f/48},
                {-1.f/120,-1.f/60, -1.f/30, -1.f/15, -2.f/15, -4.f/15, -8.f/15},
                {-1.f/120, 1.f/60, -1.f/30,  1.f/15, -2.f/15,  4.f/15, -8.f/15},
                { 1.f/720, 1.f/240, 1.f/80,  3.f/80,  9.f/80, 27.f/80, 81.f/80},
                { 1.f/720,-1.f/240, 1.f/80, -3.f/80,  9.f/80,-27.f/80, 81.f/80},
                {      0.f,     0.f,     0.f,     0.f,     0.f,      0.f,    1.f},
            };
            w_wino_packed_.resize(8);
            for (int p = 0; p < 8; ++p) {
                for (int co = 0; co < C_out; ++co) {
                    for (int ci = 0; ci < C_in_g; ++ci) {
                        float acc = 0.f;
                        for (int k = 0; k < 7; ++k)
                            acc += G[p][k] * weight_fp32[(size_t)co*K + k*C_in_g + ci];
                        w_k[co * C_in_g + ci] = acc;
                    }
                }
                float* pk = pack_weights_f32(w_k.data(), C_out, C_in_g);
                w_wino_packed_[p] = Buffer(pk, nb_per_pack, MemSpace::Host,
                    [](void* p){ kitten_delete_floats(p); });
            }
        } else if (kernel_size == 11 && wino_dil_ok() && !use_direct) {
            // Winograd F(2,11) filter transform G (12×11)
            static const float G[12][11] = {
                {-1.f/14400,      0.f,      0.f,      0.f,      0.f,       0.f,       0.f,       0.f,       0.f,       0.f,       0.f},
                { 1.f/17280, 1.f/17280, 1.f/17280, 1.f/17280, 1.f/17280, 1.f/17280, 1.f/17280, 1.f/17280, 1.f/17280, 1.f/17280, 1.f/17280},
                { 1.f/17280,-1.f/17280, 1.f/17280,-1.f/17280, 1.f/17280,-1.f/17280, 1.f/17280,-1.f/17280, 1.f/17280,-1.f/17280, 1.f/17280},
                {-1.f/30240,-2.f/30240,-4.f/30240,-8.f/30240,-16.f/30240,-32.f/30240,-64.f/30240,-128.f/30240,-256.f/30240,-512.f/30240,-1024.f/30240},
                {-1.f/30240, 2.f/30240,-4.f/30240, 8.f/30240,-16.f/30240, 32.f/30240,-64.f/30240, 128.f/30240,-256.f/30240, 512.f/30240,-1024.f/30240},
                { 1.f/80640, 3.f/80640, 9.f/80640,27.f/80640,81.f/80640,243.f/80640,729.f/80640,2187.f/80640,6561.f/80640,19683.f/80640,59049.f/80640},
                { 1.f/80640,-3.f/80640, 9.f/80640,-27.f/80640,81.f/80640,-243.f/80640,729.f/80640,-2187.f/80640,6561.f/80640,-19683.f/80640,59049.f/80640},
                {-1.f/362880,-4.f/362880,-16.f/362880,-64.f/362880,-256.f/362880,-1024.f/362880,-4096.f/362880,-16384.f/362880,-65536.f/362880,-262144.f/362880,-1048576.f/362880},
                {-1.f/362880, 4.f/362880,-16.f/362880,64.f/362880,-256.f/362880,1024.f/362880,-4096.f/362880,16384.f/362880,-65536.f/362880,262144.f/362880,-1048576.f/362880},
                { 1.f/3628800, 5.f/3628800,25.f/3628800,125.f/3628800,625.f/3628800,3125.f/3628800,15625.f/3628800,78125.f/3628800,390625.f/3628800,1953125.f/3628800,9765625.f/3628800},
                { 1.f/3628800,-5.f/3628800,25.f/3628800,-125.f/3628800,625.f/3628800,-3125.f/3628800,15625.f/3628800,-78125.f/3628800,390625.f/3628800,-1953125.f/3628800,9765625.f/3628800},
                {0.f,0.f,0.f,0.f,0.f,0.f,0.f,0.f,0.f,0.f,1.f},
            };
            w_wino_packed_.resize(12);
            for (int p = 0; p < 12; ++p) {
                for (int co = 0; co < C_out; ++co) {
                    for (int ci = 0; ci < C_in_g; ++ci) {
                        float acc = 0.f;
                        for (int k = 0; k < 11; ++k)
                            acc += G[p][k] * weight_fp32[(size_t)co*K + k*C_in_g + ci];
                        w_k[co * C_in_g + ci] = acc;
                    }
                }
                float* pk = pack_weights_f32(w_k.data(), C_out, C_in_g);
                w_wino_packed_[p] = Buffer(pk, nb_per_pack, MemSpace::Host,
                    [](void* p){ kitten_delete_floats(p); });
            }
        } else if (kernel_size == 1) {
            // Single kernel: use per-k pack (fast path via sgemm_f32).
            w_per_k_packed_.resize(1);
            for (int co = 0; co < C_out; ++co)
                memcpy(w_k.data() + (size_t)co * C_in_g,
                       weight_fp32.data() + (size_t)co * K,
                       C_in_g * sizeof(float));
            float* pk = pack_weights_f32(w_k.data(), C_out, C_in_g);
            w_per_k_packed_[0] = Buffer(pk, nb_per_pack, MemSpace::Host,
                [](void* p){ kitten_delete_floats(p); });
        } else {
            // K-split path: merged pack [Co_t, kernel_size, C_in_g, TILE] for kfused GEMM.
            kfused_path = true;
#if defined(KT_ARM_ISA_DISPATCH)
            if (fp16c) {
                size_t hb = 0;
                uint16_t* ph = kt_pack_kmerged_f16(weight_fp32.data(), C_out, C_in_g, kernel_size, &hb);
                w_kmerged_h_ = Buffer(ph, hb, MemSpace::Host, [](void* p){ kt_free_f16(static_cast<uint16_t*>(p)); });
            } else
#endif
            {
            float* pk = pack_merged_weights_f32(weight_fp32.data(), C_out, C_in_g, kernel_size);
            const size_t nb = packed_f32_elems(C_out, C_in_g) * kernel_size * sizeof(float);
            w_kmerged_packed_ = Buffer(pk, nb, MemSpace::Host,
                [](void* p){ kitten_delete_floats(p); });
            }
        }

        kitten_hint_vector(w_k);  // Q22: w_k is freed at the end of this block
        // Keep weight_fp32 alive for CUDA cuDNN path (passed as raw weight pointer)
        if (active_backend()->mem_space == MemSpace::Host) {
            release_vector(weight_fp32);
        }
    } else {
        // Fallback path (stride>1, dilation>1, or groups>1): full-K pack
        // Always pack using CPU format: this layer always runs on CPU (required_mem_space=Host).
        float* packed = pack_weights_f32(weight_fp32.data(), C_out, K);
        size_t nb = (size_t)((C_out+3)/4) * K * 4 * sizeof(float);
        w_packed_f32 = Buffer(packed, nb, MemSpace::Host,
            [](void* p){ kitten_delete_floats(p); });
        if (active_backend()->mem_space == MemSpace::Host && groups == 1) {
            release_vector(weight_fp32);
        }
    }
}

void Conv1dFp32::upload_weights(Allocator& /*alloc*/)
{
    // GPU path uses weight_fp32 (CPU buffer) directly; cuDNN uploads it via get_weight_gpu().
    // No persistent GPU copy needed here.
}

void Conv1dFp32::release_runtime_scratch()
{
    release_vector(pad_buf_);
    release_vector(tmp_buf_);
}

Shape Conv1dFp32::forward(const TensorView* inputs, int n_inputs,
                               BufferView out, ScratchPads& sc)
{
    BufferView  in1      = inputs[0].view;
    Shape sh       = inputs[0].shape;
    (void)n_inputs;
    const bool _profile_conv1d_fp32 = g_ops_profile_enabled;
    const double _t0_conv1d_fp32 = _profile_conv1d_fp32 ? now_ms() : 0.0;
    const Shape out_sh_early = output_shape(sh);
    if (_profile_conv1d_fp32)
        g_conv1d_fp32_gmac += 1e-9 * (double)out_sh_early.d1 * C_out * (C_in / std::max(groups, 1)) * kernel_size;

    // ── GPU path: delegate to backend conv2d_fp32_nhwc (cuDNN / CUDA only) ──
    if (in1.where == MemSpace::CUDA || in1.where == MemSpace::HIP) {
        active_backend()->conv2d_fp32_nhwc(
            in1.as<float>(), weight_fp32.data(),
            bias_fp32.empty() ? nullptr : bias_fp32.data(),
            out.as<float>(),
            sh.d0, sh.d1, sh.d2,   // C_in, H=T, W=1
            C_out, kernel_size, 1,
            stride, 1, padding, 0,
            relu,
            nullptr,            // w_packed unused by cuDNN path
            sc.buffers[Scratch::F32_A].as<float>(),
            dilation, 1, sc.stream);
        if (_profile_conv1d_fp32) g_conv1d_fp32_ms += now_ms() - _t0_conv1d_fp32;
        return out_sh_early;
    }

    // ── Metal GPU path: im2col + MPS MatMul via conv1d_fp32_nhwc ─────────────
    // groups > 1 not supported by metal_conv1d_fp32; falls through to CPU path.
    if (in1.where == MemSpace::Metal && groups == 1 && active_backend()->conv1d_fp32_nhwc) {
        active_backend()->conv1d_fp32_nhwc(
            in1.as<float>(), weight_fp32.data(),
            bias_fp32.empty() ? nullptr : bias_fp32.data(),
            out.as<float>(),
            sh.d0, sh.d1, C_out,  // C_in, T, C_out
            kernel_size, stride, padding, dilation,
            relu, sc.stream);
        if (_profile_conv1d_fp32) g_conv1d_fp32_ms += now_ms() - _t0_conv1d_fp32;
        return out_sh_early;
    }

    // ── CPU path ─────────────────────────────────────────────────────────────
    const float* in_buf  = in1.as<float>();
    float*       out_buf = out.as<float>();
    const Shape out_sh = output_shape(sh);

    // ── multimodal kokoro: dilated "same" conv as `dilation` Winograd phase convs (algorithm row, opt-in) ──
    if (dilation > 1 && wino_phase_ok() && !w_wino_packed_.empty()) {
        const int d = dilation, T = sh.d1, pp = (kernel_size - 1) / 2;
        const int Tr_max = (T + d - 1) / d;
        // Gather every phase first (the planner may run this conv in place): xg[r][u] = x[r + d*u].
        tmp_buf_.resize((size_t)d * Tr_max * C_in);
        pad_buf_.resize((size_t)Tr_max * C_out);
        for (int r = 0; r < d; ++r) {
            const int Tr = (T - r + d - 1) / d;
            for (int u = 0; u < Tr; ++u)
                std::memcpy(tmp_buf_.data() + ((size_t)r * Tr_max + u) * C_in, in_buf + (size_t)(r + d * u) * C_in,
                            (size_t)C_in * sizeof(float));
        }
        const int np = (int)w_wino_packed_.size();
        const float* ptrs[12];
        for (int p = 0; p < np; ++p) ptrs[p] = w_wino_packed_[p].as<float>();
        const float* b = bias_fp32.empty() ? nullptr : bias_fp32.data();
        float* scratch = sc.buffers[Scratch::F32_A].as<float>();
        for (int r = 0; r < d; ++r) {
            const int Tr = (T - r + d - 1) / d;
            if (Tr <= 0) continue;
            const float* xr = tmp_buf_.data() + (size_t)r * Tr_max * C_in;
            float* yr = pad_buf_.data();
            if (np == 6)       conv1d_wino_f43_fp32(xr, ptrs, b, relu, Tr, Tr, C_in, C_out, pp, yr, scratch);
            else if (np == 8)  conv1d_wino_f27_fp32(xr, ptrs, b, relu, Tr, Tr, C_in, C_out, pp, yr, scratch);
            else               conv1d_wino_f211_fp32(xr, ptrs, b, relu, Tr, Tr, C_in, C_out, pp, yr, scratch);
            for (int u = 0; u < Tr; ++u)
                std::memcpy(out_buf + (size_t)(r + d * u) * C_out, yr + (size_t)u * C_out, (size_t)C_out * sizeof(float));
        }
        if (_profile_conv1d_fp32) g_conv1d_fp32_ms += now_ms() - _t0_conv1d_fp32;
        return out_sh;
    }

    // ── Winograd F(4,3) / F(2,7) / F(2,11) paths (groups=1, stride=1, kernel_size 3/7/11, dilation=1) ──
    if (w_wino_packed_.size() == 6 || w_wino_packed_.size() == 8 || w_wino_packed_.size() == 12) {
        const int np = (int)w_wino_packed_.size();
        const float* ptrs[12];
        for (int p = 0; p < np; ++p) ptrs[p] = w_wino_packed_[p].as<float>();
        const float* b = bias_fp32.empty() ? nullptr : bias_fp32.data();
        auto wino = [&](const float* x, int Tin, int Tout, int pad, float* y, float* scr) {
            if (np == 6)      conv1d_wino_f43_fp32(x, ptrs, b, relu, Tin, Tout, C_in, C_out, pad, y, scr);
            else if (np == 8) conv1d_wino_f27_fp32(x, ptrs, b, relu, Tin, Tout, C_in, C_out, pad, y, scr);
            else              conv1d_wino_f211_fp32(x, ptrs, b, relu, Tin, Tout, C_in, C_out, pad, y, scr);
        };
        float* scratch = sc.buffers[Scratch::F32_A].as<float>();
        const int T = sh.d1, T_out = out_sh.d1;
        // Per-thread blocked Winograd (kt_wino_block_rows > 0). One OpenMP team per conv;
        // each thread takes blocks of B output rows (dynamic schedule, so a slower core takes fewer blocks), copies the
        // block's input window with its halo into its own scratch and runs the unchanged single-call kernel on it
        // (transform, point GEMMs, inverse transform: the kernel's inner parallel loops run serialized inside the team).
        // Touched scratch per thread: (P x B/m) x (C_in + C_out) floats (~4-9 MB) instead of P x T/m x (C_in + C_out)
        // (~100-200 MB for a 7 s clip's generator stages), and the transformed block stays in cache between the three
        // phases. B = 10 x q x m rows, so every block's point GEMM has M = B/m rows, a multiple of the NEON tile's 10
        // (no tail call inside the team); the last block is computed whole on zero rows and only its valid rows are
        // copied. Each Winograd tile reads the same input rows as in one call over all rows, and the point GEMM rows are
        // independent: the same output bytes.
#ifdef _OPENMP
        // Rows per block: tiles = 10 x q (a multiple of the NEON tile's 10 rows). With kt_wino_block_odd (default on), q
        // is odd, so the kernel's point arrays (V/M: one [tiles x C] slab per Winograd point) are spaced by an ODD
        // multiple of 10 x C x 4 bytes, never a multiple of 16 KiB for power-of-two C: with an even q (e.g. 160 tiles of
        // 128 channels = 80 KiB) all 12 point streams of F(2,11) map to the same L1 sets of a 16 KiB-per-way cache and
        // thrash (S25 s101: blocked 1.6x slower than unblocked per request).
        const int m_tile = np == 6 ? 4 : 2;
        int blk = 0;
        if (kt_wino_block_rows > 0) {
            int q = std::max(1, (kt_wino_block_rows + 5 * m_tile) / (10 * m_tile));
            if (kt_wino_block_odd && q % 2 == 0) ++q;
            blk = 10 * m_tile * q;
        }
#if defined(_MSC_VER) && _OPENMP < 200805
        const bool nested_teams = omp_get_nested() != 0;
#else
        const bool nested_teams = omp_get_max_active_levels() > 1;
#endif
        if (blk > 0 && T_out > blk && T_out == T && 2 * padding == kernel_size - 1 &&
            ((const void*)in_buf != (const void*)out_buf || C_out == C_in) &&
            !omp_in_parallel() && !nested_teams) {
            const int B = blk, halo = 2 * padding, nblk = (T_out + B - 1) / B;
            // In place (the planner may give this conv its input's slot when kt_wino_block_rows > 0 and C_out == C_in,
            // model.cpp plan_inplace_convs): a block writes only its own rows, after copying them into its window; the rows it
            // reads outside its range (its halo, `padding` rows each side) are snapshotted for every block before any
            // block writes, so no block ever reads a row another block has already overwritten.
            const bool inplace = (const void*)in_buf == (const void*)out_buf;
            static thread_local std::vector<float> t_halo;
            if (inplace && t_halo.size() < (size_t)nblk * halo * C_in) t_halo.resize((size_t)nblk * halo * C_in);
            float* halo_buf = t_halo.data();
            const int m = m_tile, tiles = B / m;
            const size_t win_n = (size_t)(B + halo) * C_in;
            // the kernel's own scratch for (T = B + halo, T_out = B, padding 0): padded rows + V + M
            const size_t pad_ext = (size_t)std::max(B + halo, m * tiles + np - m);
            const size_t scr_n = pad_ext * C_in + (size_t)np * tiles * ((size_t)C_in + C_out);
            const size_t tmp_n = (size_t)B * C_out;
            const size_t rowb = (size_t)C_in * sizeof(float);
            std::atomic<bool> scratch_failed{false};
#pragma omp parallel num_threads(omp_get_max_threads())
            {
                float* win = wino_block_scratch(win_n + scr_n + tmp_n);
                if (!win) scratch_failed.store(true);
                float* scr = win + win_n;
                float* tmp = scr + scr_n;
                // halo row h of block bi: h < padding -> input row a - padding + h, else row a + B + (h - padding)
                auto halo_row = [&](int bi, int h) { const int a = bi * B; return h < padding ? a - padding + h : a + B + (h - padding); };
                if (inplace) {
#pragma omp for schedule(static)
                    for (int bi = 0; bi < nblk; ++bi)
                        for (int h = 0; h < halo; ++h) {
                            const int r = halo_row(bi, h);
                            float* dst = halo_buf + ((size_t)bi * halo + h) * C_in;
                            if (r < 0 || r >= T) std::memset(dst, 0, rowb);
                            else std::memcpy(dst, in_buf + (size_t)r * C_in, rowb);
                        }
                }
#pragma omp barrier
#pragma omp for schedule(dynamic, 1)
                for (int bi = 0; bi < nblk; ++bi) {
                    if (scratch_failed.load(std::memory_order_relaxed)) continue;
                    const int a = bi * B, rows_valid = std::min(B, T_out - a);
                    if (inplace) {
                        for (int h = 0; h < padding; ++h)   // left halo
                            std::memcpy(win + (size_t)h * C_in, halo_buf + ((size_t)bi * halo + h) * C_in, rowb);
                        std::memcpy(win + (size_t)padding * C_in, in_buf + (size_t)a * C_in, (size_t)rows_valid * rowb);
                        if (rows_valid < B) std::memset(win + (size_t)(padding + rows_valid) * C_in, 0, (size_t)(B - rows_valid) * rowb);
                        for (int h = padding; h < halo; ++h) // right halo
                            std::memcpy(win + (size_t)(B + h) * C_in, halo_buf + ((size_t)bi * halo + h) * C_in, rowb);
                    } else {
                        for (int j = 0; j < B + halo; ) {
                            const int r = a - padding + j;
                            if (r < 0 || r >= T) { std::memset(win + (size_t)j * C_in, 0, rowb); ++j; continue; }
                            const int n = std::min(B + halo - j, T - r);
                            std::memcpy(win + (size_t)j * C_in, in_buf + (size_t)r * C_in, (size_t)n * rowb);
                            j += n;
                        }
                    }
                    float* y = rows_valid == B ? out_buf + (size_t)a * C_out : tmp;
                    wino(win, B + halo, B, 0, y, scr);
                    if (rows_valid < B)
                        std::memcpy(out_buf + (size_t)a * C_out, tmp, (size_t)rows_valid * C_out * sizeof(float));
                }
            }
            if (scratch_failed.load()) throw std::bad_alloc();
            if (_profile_conv1d_fp32) g_conv1d_fp32_ms += now_ms() - _t0_conv1d_fp32;
            return out_sh;
        }
#endif
        // kokoro-phone (opt-in, kt_wino_chunk_rows > 0): run a long "same" conv in chunks of output rows, each from a
        // window of input rows with its halo, so the transformed input/output matrices (points x tiles x channels) only
        // ever cover one chunk: ~200 MB -> ~25 MB of touched scratch for a 33,600-row stage-1 conv. The chunk is a
        // multiple of 4 (every tile size), so every Winograd tile reads the same input rows and the point GEMMs are
        // row-independent: the same output bytes as one call over all rows.
        const int chunk = kt_wino_chunk_rows & ~3;
        if (chunk > 0 && T_out > chunk && T_out == T && 2 * padding == kernel_size - 1 &&
            (const void*)in_buf != (const void*)out_buf) {
            float* win = scratch;
            float* scr2 = scratch + (size_t)(chunk + 2 * padding + 16) * C_in;
            const size_t rowb = (size_t)C_in * sizeof(float);
            for (int a = 0; a < T_out; a += chunk) {
                const int m = std::min(T_out, a + chunk) - a, rows = m + 2 * padding;
                for (int j = 0; j < rows; ) {
                    const int r = a - padding + j;
                    if (r < 0 || r >= T) { std::memset(win + (size_t)j * C_in, 0, rowb); ++j; continue; }
                    const int n = std::min(rows - j, T - r);
                    std::memcpy(win + (size_t)j * C_in, in_buf + (size_t)r * C_in, (size_t)n * rowb);
                    j += n;
                }
                wino(win, rows, m, 0, out_buf + (size_t)a * C_out, scr2);
            }
        } else {
            wino(in_buf, T, T_out, padding, out_buf, scratch);
        }
        if (_profile_conv1d_fp32) g_conv1d_fp32_ms += now_ms() - _t0_conv1d_fp32;
        return out_sh;
    }

    // ── K-split path (groups=1, stride=1): kernel_size==1 or kfused GEMM ──
    if (!w_per_k_packed_.empty() || w_kmerged_packed_.valid() || w_kmerged_h_.valid()) {
        // track-c-armkern C2: the K-fused GEMM in fp32, or in fp16 (KITTEN_FP16_COMPUTE=1, LOSSY) when packed so.
        auto kfused = [&](const float* A, float* Cp, int Mrows, const float* res) {
#if defined(KT_ARM_ISA_DISPATCH)
            if (w_kmerged_h_.valid()) {
                conv1d_kfused_hgemm(A, w_kmerged_h_.as<uint16_t>(), bias_fp32.empty() ? nullptr : bias_fp32.data(), Cp,
                                    relu, Mrows, C_in, C_out, kernel_size, dilation, res, omp_get_max_threads());
                return;
            }
#endif
            conv1d_kfused_sgemm_f32(A, w_kmerged_packed_.as<float>(), bias_fp32.empty() ? nullptr : bias_fp32.data(),
                                    Cp, relu, Mrows, C_in, C_out, kernel_size, dilation, false, res);
        };
        const int T      = sh.d1;
        const int T_out  = out_sh.d1;
        const int C_in_g = C_in;

        // mode-kitten Q17: the planner put this conv in place (output slot == input slot, T_out == T, C_out <= C_in;
        // model.cpp plan_inplace_convs). Instead of a full padded copy of the input, stream it through a window of
        // B + halo rows: block [a, b) reads input rows [a - padding, b + padding); the `halo` rows it shares with the next
        // block are carried in the window, so later blocks never read rows that earlier blocks' outputs overwrote. Same
        // kernel, same per-element accumulation (checked bit-identical end to end). KITTEN_FP32_CONV_STREAM_ROWS=0 = off.
        const int stream_rows = conv1d_stream_rows();
        if (padding > 0 && (w_kmerged_packed_.valid() || w_kmerged_h_.valid()) && (const void*)in_buf == (const void*)out_buf && stream_rows > 0 &&
            T_out == T && C_out <= C_in_g) {
            const int halo = dilation * (kernel_size - 1);
            // B <= T_out keeps the window (B + halo rows) within the scratch the planner sized for a full padded copy,
            // so short inputs never fall back to the layer's own pad_buf_ (which low-memory mode keeps per layer).
            const int B = std::max(1, std::min(T_out, std::max(stream_rows, halo)));
            float* win = conv1d_float_scratch(sc.buffers[Scratch::F32_A], pad_buf_, (size_t)(B + halo) * C_in_g);
            const size_t rowb = (size_t)C_in_g * sizeof(float);
            int carry = 0;
            for (int a = 0; a < T_out; a += B) {
                const int b = std::min(T_out, a + B), m = b - a;
                // window row j <-> input row a - padding + j, j in [0, m + halo)
                for (int j = carry; j < m + halo; ) {
                    const int r = a - padding + j;
                    if (r < 0 || r >= T) { std::memset(win + (size_t)j * C_in_g, 0, rowb); ++j; continue; }
                    const int n = std::min(m + halo - j, T - r);   // contiguous valid rows
                    std::memcpy(win + (size_t)j * C_in_g, in_buf + (size_t)r * C_in_g, (size_t)n * rowb);
                    j += n;
                }
                kfused(win, out_buf + (size_t)a * C_out, m, fused_residual ? fused_residual + (size_t)a * C_out : nullptr);
                std::memmove(win, win + (size_t)m * C_in_g, (size_t)halo * rowb);  // input rows [b - padding, b + padding)
                carry = halo;
            }
            if (fused_residual) fused_residual_done = true;
            if (_profile_conv1d_fp32) g_conv1d_fp32_ms += now_ms() - _t0_conv1d_fp32;
            return out_sh;
        }

        // Pad input once (zero-pad left and right by `padding` time steps)
        const float* A_base;
        if (padding > 0) {
            const int T_padded = T + 2 * padding;
            const size_t pad_need = (size_t)T_padded * C_in_g;
            float* pad_buf = conv1d_float_scratch(sc.buffers[Scratch::F32_A], pad_buf_, pad_need);
            memset(pad_buf, 0,
                   (size_t)padding * C_in_g * sizeof(float));
            kfp32_par_memcpy(pad_buf + (size_t)padding * C_in_g, in_buf, (size_t)T * C_in_g);
            memset(pad_buf + (size_t)(T + padding) * C_in_g, 0,
                   (size_t)padding * C_in_g * sizeof(float));
            A_base = pad_buf;
        } else {
            A_base = in_buf;
        }

        if (!w_per_k_packed_.empty()) {
            // kernel_size == 1: single sgemm with bias+relu fused
            sgemm_f32(A_base, w_per_k_packed_[0].as<float>(),
                      bias_fp32.empty() ? nullptr : bias_fp32.data(),
                      out_buf, relu, T_out, C_in_g, C_out);
        } else {
            // kernel_size > 1: fused K-split GEMM (accumulates all kp in one pass)
            kfused(A_base, out_buf, T_out, fused_residual);
            if (fused_residual) fused_residual_done = true;
        }
        if (_profile_conv1d_fp32) g_conv1d_fp32_ms += now_ms() - _t0_conv1d_fp32;
        return out_sh;
    }

    // ── Fallback: im2col + single SGEMM (stride>1 or groups>1) ──────────────
    const int T_out  = out_sh.d1;
    const int C_in_g = C_in / std::max(groups, 1);
    const size_t col_elems = (size_t)T_out * kernel_size * C_in_g;
    float* col_buf = conv1d_float_scratch(sc.buffers[Scratch::F32_A], pad_buf_, col_elems);
    conv2d_fp32_nhwc(
        in_buf, weight_fp32.data(),
        bias_fp32.empty() ? nullptr : bias_fp32.data(),
        out_buf,
        sh.d0, sh.d1, sh.d2, C_out,
        kernel_size, 1, stride, 1, padding, 0, relu,
        w_packed_f32.as<float>(), col_buf,
        dilation, 1);

    if (_profile_conv1d_fp32) g_conv1d_fp32_ms += now_ms() - _t0_conv1d_fp32;
    return out_sh;
}

// ─────────────────────────────────────────────────────────────────
// Conv1dInt8
// ─────────────────────────────────────────────────────────────────

static int8_t* conv1d_int8_scratch(BufferView view,
                                   std::vector<int8_t>& fallback,
                                   size_t elems)
{
    if (view.valid() && view.bytes >= elems) return view.as<int8_t>();
    if (fallback.size() < elems) fallback.resize(elems);
    return fallback.data();
}

// track-c-armkern: fused int8 conv1d on ARM (ops_neon.hpp conv1d_int8_fused), on by default;
// KITTEN_INT8_FUSED=0 restores the per-tap path (kept for A/B and the bit-identity test).
static bool conv1d_int8_fused_on()
{
#ifdef __ARM_NEON
    static const bool on = [] { const char* e = std::getenv("KITTEN_INT8_FUSED"); return !(e && e[0] == '0'); }();
    return on;
#else
    return false;
#endif
}

void Conv1dInt8::scratch_needed(Shape in, size_t out[Scratch::N]) const
{
    if (active_backend()->mem_space != MemSpace::Host) return;

    const int T = std::max(in.d1, 1);
    const int T_out = std::max(output_shape(in).d1, 1);
    const int C_in_g = C_in / std::max(groups, 1);
    if (C_in_g <= 0 || C_out <= 0 || kernel_size <= 0) return;

    if (!w_per_k_packed_.empty()) {
        const int T_padded = T + 2 * padding;
        if (conv1d_int8_fused_on()) {   // quantized padded input (+64 bytes of read slack) and row scales only
            out[Scratch::I8_A] = std::max(out[Scratch::I8_A], (size_t)T_padded * C_in_g + 64);
            out[Scratch::F32_C] = std::max(out[Scratch::F32_C], (size_t)T_padded * sizeof(float));
            return;
        }
        if (padding > 0) {
            out[Scratch::F32_A] = std::max(
                out[Scratch::F32_A],
                (size_t)T_padded * C_in_g * sizeof(float));
        }
        out[Scratch::I8_A] = std::max(
            out[Scratch::I8_A],
            (size_t)T_padded * C_in_g);
        if (kernel_size > 1) {
            out[Scratch::F32_B] = std::max(
                out[Scratch::F32_B],
                (size_t)T_out * C_out * sizeof(float));
        }
        out[Scratch::F32_C] = std::max(
            out[Scratch::F32_C],
            (size_t)T_padded * sizeof(float));
        return;
    }

    const int K = kernel_size * C_in_g;
    const size_t im2col_need = (size_t)T_out * K;
    out[Scratch::F32_A] = std::max(out[Scratch::F32_A],
                                   im2col_need * sizeof(float));
    out[Scratch::I8_A] = std::max(out[Scratch::I8_A], im2col_need);
    out[Scratch::F32_C] = std::max(out[Scratch::F32_C],
                                   (size_t)C_out * sizeof(float));
}

void Conv1dInt8::load_weights(const ReadTensorFn& read)
{
    std::vector<int32_t> shape;
    std::vector<uint8_t> data;
    std::vector<int8_t>  weight_i8;

    if (read(name + ".weight_i8", shape, data)) tensor_values(data, weight_i8, name + ".weight_i8");
    if (read(name + ".w_scales", shape, data)) tensor_values(data, w_scales, name + ".w_scales");
    if (read(name + ".bias", shape, data)) tensor_values(data, bias_fp32, name + ".bias");

    const int C_in_g = C_in / std::max(groups, 1);
    const int K      = kernel_size * C_in_g;
    if (groups > 1 && C_in % groups != 0) bad_weights(name + ": C_in is not a multiple of groups");
    need_values(weight_i8, layer_elems(name, {C_out, C_in_g, kernel_size}), name + ".weight_i8");
    need_values(w_scales, (size_t)C_out, name + ".w_scales");
    allow_values(bias_fp32, (size_t)C_out, name + ".bias");
    if (!weight_i8.empty()) {
        if (stride == 1 && groups <= 1) {
            // Fast path: pack one [C_out, C_in_g] sub-matrix per kernel position.
            // weight_i8 layout: [C_out, K] with K = kernel_size * C_in_g (NHWC order).
            w_per_k_packed_.resize(kernel_size);
            w_per_k_row_sums_.resize(kernel_size);
            std::vector<int8_t> w_k((size_t)C_out * C_in_g);
            for (int k = 0; k < kernel_size; ++k) {
                w_per_k_row_sums_[k].assign(C_out, 0);
                for (int co = 0; co < C_out; ++co)
                    memcpy(w_k.data() + (size_t)co * C_in_g,
                           weight_i8.data() + (size_t)co * K + (size_t)k * C_in_g,
                           C_in_g * sizeof(int8_t));
                for (int co = 0; co < C_out; ++co) {
                    int32_t s = 0;
                    for (int ci = 0; ci < C_in_g; ++ci)
                        s += w_k[(size_t)co * C_in_g + ci];
                    w_per_k_row_sums_[k][co] = s;
                }
#ifdef __ARM_NEON
                // track-c-armkern: the fused kernel's layout (differs from the SDOT layout only on Armv8.0)
                const bool fz = conv1d_int8_fused_on();
                int8_t* pk = fz ? pack_weights_c1i8(w_k.data(), C_out, C_in_g)
                                : pack_weights_sdot(w_k.data(), C_out, C_in_g);
                size_t nb = fz ? kt_c1i8_packed_bytes(C_out, C_in_g) : kt_int8_packed_bytes(C_out, C_in_g);
#else
                int8_t* pk = pack_weights_sdot(w_k.data(), C_out, C_in_g);
                size_t nb = kt_int8_packed_bytes(C_out, C_in_g);
#endif
                w_per_k_packed_[k] = Buffer(pk, nb, MemSpace::Host,
                    [](void* p){ delete[] static_cast<int8_t*>(p); });
            }
        } else {
            // Fallback: pack full [C_out, K] matrix.
            w_full_row_sums_.assign(C_out, 0);
            for (int co = 0; co < C_out; ++co) {
                int32_t s = 0;
                for (int ki = 0; ki < K; ++ki)
                    s += weight_i8[(size_t)co * K + ki];
                w_full_row_sums_[co] = s;
            }
            int8_t* pk = pack_weights_sdot(weight_i8.data(), C_out, K);
            size_t nb = kt_int8_packed_bytes(C_out, K);
            w_packed_full_ = Buffer(pk, nb, MemSpace::Host,
                [](void* p){ delete[] static_cast<int8_t*>(p); });
        }

        if (active_backend()->mem_space != MemSpace::Host) {
            // GPU path: dense [C_out, K_pad] row-major INT8.
            // K_pad = ceil4(K) to satisfy GPU GEMM leading-dimension requirements.
            const int K_pad = (K + 3) / 4 * 4;
            std::vector<int8_t> w_dense((size_t)C_out * K_pad, 0);
            for (int co = 0; co < C_out; ++co)
                memcpy(w_dense.data() + (size_t)co * K_pad,
                       weight_i8.data() + (size_t)co * K,
                       K * sizeof(int8_t));
            int8_t* pd = new int8_t[(size_t)C_out * K_pad];
            memcpy(pd, w_dense.data(), (size_t)C_out * K_pad);
            w_gpu_packed_ = Buffer(pd, (size_t)C_out * K_pad, MemSpace::Host,
                [](void* p){ delete[] static_cast<int8_t*>(p); });
        }
    }
    eff_zeros.assign(C_out, 0LL);
}

void Conv1dInt8::upload_weights(Allocator& alloc)
{
    if (alloc.mem_space() == MemSpace::Host) return;
    if (!w_gpu_packed_.valid()) return;
    Buffer d = alloc.make_buffer(w_gpu_packed_.bytes());
    alloc.copy_h2d(d.ptr(), w_gpu_packed_.ptr(), w_gpu_packed_.bytes());
    w_gpu_packed_ = std::move(d);
}

void Conv1dInt8::release_runtime_scratch()
{
    release_vector(im2col_buf_);
    release_vector(pad_buf_);
    release_vector(tmp_buf_);
    release_vector(inp_scratch_);
    release_vector(req_scratch_);
    release_vector(row_scale_buf_);
}

Shape Conv1dInt8::forward(const TensorView* inputs, int n_inputs,
                               BufferView out, ScratchPads& sc)
{
    BufferView  in1      = inputs[0].view;
    Shape sh       = inputs[0].shape;
    (void)n_inputs;
    const Shape out_sh = output_shape(sh);

    // ── GPU path ──────────────────────────────────────────────────────────────
    if (in1.is_gpu()) {
        active_backend()->conv1d_int8_nhwc(
            in1.as<float>(), w_gpu_packed_.as<int8_t>(),
            w_scales.data(), bias_fp32.empty() ? nullptr : bias_fp32.data(),
            out.as<float>(),
            sh.d1, sh.d0, C_out,
            kernel_size, stride, padding, dilation,
            sc.stream);
        return out_sh;
    }

    // ── CPU path ──────────────────────────────────────────────────────────────
    const bool _profile_conv1d_int8 = g_ops_profile_enabled;
    const double _t0_conv1d_int8 = _profile_conv1d_int8 ? now_ms() : 0.0;
    const float* in_buf  = in1.as<float>();
    float*       out_buf = out.as<float>();
    const int T      = sh.d1;
    const int T_out  = out_sh.d1;
    const int C_in_g = C_in / std::max(groups, 1);
    if (_profile_conv1d_int8) g_conv1d_int8_gmac += 1e-9 * (double)T_out * C_out * C_in_g * kernel_size;

    // ── Fast K-split path (stride=1, groups=1) ───────────────────────────────
    // Per-row activation quantization: each time-step [1, C_in_g] gets its own
    // scale = max|row| / 127.  This avoids the "outlier inflation" issue with
    // per-tensor quantization, improving accuracy by ~5 dB SNR at negligible cost.
    //
    // GEMM is called once per kernel position k with req_scale = w_scales (no
    // in_scale multiplier).  After GEMM, each row t of the output is multiplied
    // by row_scale[t] to dequantize.
#ifdef __ARM_NEON
    if (!w_per_k_packed_.empty() && conv1d_int8_fused_on()) {
        const int T_padded = T + 2 * padding;
        int8_t* q = conv1d_int8_scratch(sc.buffers[Scratch::I8_A], inp_scratch_, (size_t)T_padded * C_in_g + 64);
        float* row_scale = conv1d_float_scratch(sc.buffers[Scratch::F32_C], row_scale_buf_, T_padded);
        const int8_t* k_ptrs_stack[32];
        std::vector<const int8_t*> k_ptrs_heap;
        const int8_t** k_ptrs = k_ptrs_stack;
        if (kernel_size > 32) { k_ptrs_heap.resize(kernel_size); k_ptrs = k_ptrs_heap.data(); }
        for (int k = 0; k < kernel_size; ++k) k_ptrs[k] = w_per_k_packed_[k].as<int8_t>();
        conv1d_int8_fused(in_buf, q, row_scale, k_ptrs, w_scales.data(),
                          bias_fp32.empty() ? nullptr : bias_fp32.data(), out_buf,
                          T, padding, T_out, C_in_g, C_out, kernel_size, dilation, omp_get_max_threads());
        if (_profile_conv1d_int8) g_conv1d_int8_ms += now_ms() - _t0_conv1d_int8;
        return out_sh;
    }
#endif
    if (!w_per_k_packed_.empty()) {
        // Pad input (single-threaded, outside OMP region)
        const float* A_base;
        const int T_padded = T + 2 * padding;
        if (padding > 0) {
            const size_t pad_need = (size_t)T_padded * C_in_g;
            float* pad_buf = conv1d_float_scratch(sc.buffers[Scratch::F32_A], pad_buf_, pad_need);
            memset(pad_buf, 0,
                   (size_t)padding * C_in_g * sizeof(float));
            memcpy(pad_buf + (size_t)padding * C_in_g, in_buf,
                   (size_t)T * C_in_g * sizeof(float));
            memset(pad_buf + (size_t)(T + padding) * C_in_g, 0,
                   (size_t)padding * C_in_g * sizeof(float));
            A_base = pad_buf;
        } else {
            A_base = in_buf;
        }

        const size_t inp_need = (size_t)T_padded * C_in_g;
        int8_t* inp_scratch = conv1d_int8_scratch(sc.buffers[Scratch::I8_A], inp_scratch_, inp_need);
        const float* req_scale = w_scales.data();
        float* row_scale = conv1d_float_scratch(sc.buffers[Scratch::F32_C], row_scale_buf_, T_padded);
        float* tmp_buf = nullptr;
        if (kernel_size > 1) {
            const size_t tmp_need = (size_t)T_out * C_out;
            tmp_buf = conv1d_float_scratch(sc.buffers[Scratch::F32_B], tmp_buf_, tmp_need);
        }

        const int nthreads = omp_get_max_threads();

        // ── Single-thread path ────────────────────────────────────────────────
        if (nthreads <= 1) {
            const float* bias_ptr = bias_fp32.empty() ? nullptr : bias_fp32.data();
            for (int t = 0; t < T_padded; ++t)
                quantize_row_fp32_to_int8(A_base + (size_t)t * C_in_g,
                                         inp_scratch + (size_t)t * C_in_g,
                                         row_scale[t], C_in_g);

            for (int k = 0; k < kernel_size; ++k) {
                const int tap_row = k * dilation;
                const int8_t* q_src = inp_scratch + (size_t)tap_row * C_in_g;
                const float* tap_row_scale = row_scale + tap_row;

                // Fused INT8 GEMM + dequantization. Conv1dInt8 always runs on
                // CPU (required_mem_space=Host), so call the CPU helper directly.
                gemm_int8_dequant_accum(q_src, w_per_k_packed_[k].as<int8_t>(),
                                        out_buf,
                                        T_out, C_in_g, C_out,
                                        w_scales.data(), tap_row_scale,
                                        bias_ptr, k != 0,
                                        w_per_k_row_sums_[k].empty() ? nullptr : w_per_k_row_sums_[k].data(),
                                        nullptr);
            }
            if (_profile_conv1d_int8) g_conv1d_int8_ms += now_ms() - _t0_conv1d_int8;
            return out_sh;
        }

        // ── Multi-thread path ─────────────────────────────────────────────────
        {
            const int8_t* k_ptrs_stack[32];
            std::vector<const int8_t*> k_ptrs_heap;
            const int8_t** k_ptrs = k_ptrs_stack;
            if (kernel_size > (int)(sizeof(k_ptrs_stack) / sizeof(k_ptrs_stack[0]))) {
                k_ptrs_heap.resize(kernel_size);
                k_ptrs = k_ptrs_heap.data();
            }
            for (int k = 0; k < kernel_size; ++k)
                k_ptrs[k] = w_per_k_packed_[k].as<int8_t>();
            const float* bias_ptr = bias_fp32.empty() ? nullptr : bias_fp32.data();
            conv1d_int8_ksplit(
                A_base, k_ptrs, eff_zeros.data(), req_scale,
                bias_ptr, out_buf, tmp_buf,
                inp_scratch, row_scale,
                T_out, C_in_g, C_out, kernel_size, dilation, nthreads);
        }

        if (_profile_conv1d_int8) g_conv1d_int8_ms += now_ms() - _t0_conv1d_int8;
        return out_sh;
    }

    // ── Fallback: stride>1 or groups>1 — im2col + single seqgemm_int8 ────────
    const int K = kernel_size * C_in_g;
    const size_t im2col_need = (size_t)T_out * K;
    float* im2col_buf = conv1d_float_scratch(sc.buffers[Scratch::F32_A], im2col_buf_, im2col_need);
    for (int t = 0; t < T_out; ++t) {
        float* row = im2col_buf + (size_t)t * K;
        for (int k = 0; k < kernel_size; ++k) {
            const int t_in = t * stride + k * dilation - padding;
            float* dst = row + (size_t)k * C_in_g;
            if (t_in >= 0 && t_in < T)
                memcpy(dst, in_buf + (size_t)t_in * C_in_g, C_in_g * sizeof(float));
            else
                memset(dst, 0, C_in_g * sizeof(float));
        }
    }
    int8_t* inp_scratch = conv1d_int8_scratch(sc.buffers[Scratch::I8_A], inp_scratch_, im2col_need);
    float* req_scratch = conv1d_float_scratch(sc.buffers[Scratch::F32_C], req_scratch_, C_out);
    // Use CPU seqgemm_int8 directly: Conv1dInt8 always runs on CPU.
    seqgemm_int8_with_rows(im2col_buf, w_packed_full_.as<int8_t>(),
                           w_scales.data(), eff_zeros.data(),
                           bias_fp32.empty() ? nullptr : bias_fp32.data(),
                           inp_scratch, req_scratch, out_buf,
                           T_out, K, C_out, false,
                           w_full_row_sums_.empty() ? nullptr : w_full_row_sums_.data(),
                           nullptr);
    if (_profile_conv1d_int8) g_conv1d_int8_ms += now_ms() - _t0_conv1d_int8;
    return out_sh;
}

// ─────────────────────────────────────────────────────────────────
// ConvTranspose1dFp32
// ─────────────────────────────────────────────────────────────────

void ConvTranspose1dFp32::load_weights(const ReadTensorFn& read)
{
    // PyTorch ConvTranspose1d weight: [C_in, C_out/groups, kernel_size]
    read_f32(read, name + ".weight", weight_fp32);
    read_f32(read, name + ".bias",   bias_fp32);

    // Pre-pack one [C_out_g, C_in_g] GEMM matrix per (group, kernel position)
    const int C_in_g  = C_in  / (groups > 0 ? groups : 1);
    const int C_out_g = C_out / (groups > 0 ? groups : 1);
    if (groups < 1 || C_in % groups != 0 || C_out % groups != 0)
        bad_weights(name + ": C_in and C_out must be multiples of groups");
    need_values(weight_fp32, layer_elems(name, {C_in, C_out_g, kernel_size}), name + ".weight");
    allow_values(bias_fp32, (size_t)C_out, name + ".bias");
    w_packed_k.resize((size_t)groups * kernel_size);
    std::vector<float> tmp((size_t)C_out_g * C_in_g);
    for (int g = 0; g < groups; ++g) {
        for (int k = 0; k < kernel_size; ++k) {
            for (int co = 0; co < C_out_g; ++co)
                for (int ci = 0; ci < C_in_g; ++ci)
                    tmp[(size_t)co * C_in_g + ci] =
                        weight_fp32[((size_t)(g*C_in_g + ci) * C_out_g + co) * kernel_size + k];
            float* packed = pack_weights_f32(tmp.data(), C_out_g, C_in_g);
            size_t nb = (size_t)(((C_out_g+3)/4)) * C_in_g * 4 * sizeof(float);
            w_packed_k[g * kernel_size + k] = Buffer(packed, nb, MemSpace::Host,
                [](void* p){ kitten_delete_floats(p); });
        }
    }
    release_vector(tmp);  // Q22

    if (active_backend()->mem_space == MemSpace::Host) {
        if (groups == 1) release_vector(weight_fp32);
    } else {
        // GPU weight packing:
        // groups == 1: [kernel_size, C_out, C_in] row-major for MPS matmul.
        //   W_gpu[k, c_out, c_in] = weight_fp32[(c_in * C_out + c_out) * kernel_size + k]
        // depthwise (groups == C_in == C_out): [C, kernel_size] row-major.
        //   W_gpu[c, k] = weight_fp32[c * kernel_size + k]  (PyTorch [C,1,ksz] flattened)
        const bool is_depthwise = (groups > 1 && C_in_g == 1 && C_out_g == 1);
        if (groups == 1) {
            w_gpu_data.resize((size_t)kernel_size * C_out_g * C_in_g);
            for (int k = 0; k < kernel_size; ++k)
                for (int co = 0; co < C_out_g; ++co)
                    for (int ci = 0; ci < C_in_g; ++ci)
                        w_gpu_data[(size_t)k * C_out_g * C_in_g + (size_t)co * C_in_g + ci] =
                            weight_fp32[((size_t)ci * C_out_g + co) * kernel_size + k];
        } else if (is_depthwise) {
            // PyTorch layout: [C_in, C_out/groups, kernel_size] = [C, 1, ksz]
            // GPU layout: [C, ksz] — same order, just drop the trivial middle dim
            w_gpu_data.assign(weight_fp32.begin(), weight_fp32.end());
        }
    }
}

void ConvTranspose1dFp32::release_runtime_scratch()
{
    release_vector(pad_buf_);
}

Shape ConvTranspose1dFp32::forward(const TensorView* inputs, int n_inputs,
                                       BufferView out, ScratchPads& sc)
{
    BufferView  in1      = inputs[0].view;
    Shape sh       = inputs[0].shape;
    (void)n_inputs;
    const Shape out_sh = output_shape(sh);

    // ── Metal GPU path ────────────────────────────────────────────────────────
    // Supports groups==1 (GEMM+scatter) and depthwise (groups==C_in==C_out).
    const int C_in_g_  = C_in  / (groups > 0 ? groups : 1);
    const int C_out_g_ = C_out / (groups > 0 ? groups : 1);
    const bool is_depthwise_ = (groups > 1 && C_in_g_ == 1 && C_out_g_ == 1);
    if (in1.where == MemSpace::Metal &&
        (groups == 1 || is_depthwise_) &&
        !w_gpu_data.empty() &&
        active_backend()->conv_transpose1d_fp32_nhwc) {
        active_backend()->conv_transpose1d_fp32_nhwc(
            in1.as<float>(), w_gpu_data.data(),
            bias_fp32.empty() ? nullptr : bias_fp32.data(),
            out.as<float>(),
            sh.d0, sh.d1, C_out,
            kernel_size, stride, padding, output_padding,
            groups,
            sc.stream);
        return out_sh;
    }

    // ── CPU path ──────────────────────────────────────────────────────────────
    const bool _profile_conv_transpose = g_ops_profile_enabled;
    const double _t0_conv_transpose = _profile_conv_transpose ? now_ms() : 0.0;
    const float* in_buf  = in1.as<float>();
    float*       out_buf = out.as<float>();

    const int T     = sh.d1;
    const int C_in_ = sh.d0;
    const int T_out = out_sh.d1;
    const int C_out_g = C_out / (groups > 0 ? groups : 1);
    const int C_in_g  = C_in_ / (groups > 0 ? groups : 1);

    memset(out_buf, 0, (size_t)C_out * T_out * sizeof(float));

    if (groups == 1 && !w_packed_k.empty()) {
        // GEMM path: one sgemm per kernel position, then scatter-add.
        const size_t scratch_need = (size_t)T * C_out_g;
        float* scratch = conv1d_float_scratch(sc.buffers[Scratch::F32_A], pad_buf_, scratch_need);

        for (int k = 0; k < kernel_size; ++k) {
            sgemm_f32(in_buf, w_packed_k[k].as<float>(), nullptr, scratch,
                      false, T, C_in_g, C_out_g);

            // kfp32: for a fixed k the rows t map to distinct rows t_out, so the scatter-add runs on all threads
            // (was serial: gen_up1 66 ms per long text at 16 threads on dev-k); the k order is unchanged.
#ifdef _OPENMP
            #pragma omp parallel for schedule(static) if(!omp_in_parallel() && (size_t)T * C_out_g >= 65536)
#endif
            for (int t = 0; t < T; ++t) {
                int t_out = t * stride + k - padding;
                if (t_out < 0 || t_out >= T_out) continue;
                float*       y = out_buf + (size_t)t_out * C_out;
                const float* s = scratch  + (size_t)t   * C_out_g;
                add_vectors_fp32(y, s, C_out_g);
            }
        }
    } else {
        conv_transpose1d_grouped_fp32(
            in_buf, out_buf, weight_fp32.data(),
            T, T_out, C_in_, C_out, C_in_g, C_out_g,
            groups, stride, padding, kernel_size);
    }

    if (!bias_fp32.empty())
        bias_add_rows_fp32(out_buf, bias_fp32.data(), T_out, C_out);

    if (_profile_conv_transpose) g_conv_transpose_ms += now_ms() - _t0_conv_transpose;
    return out_sh;
}

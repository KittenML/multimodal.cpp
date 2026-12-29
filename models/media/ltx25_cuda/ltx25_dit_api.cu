#include "ltx25_dit_api.h"
#include "ltx25_dit.cuh"
#include <atomic>
#include <chrono>
#include <memory>
#include <thread>
using namespace ltx25;
struct ltx25_dit {
    std::unique_ptr<Dit> m;
    std::string message;
    int device = 0;
    int steps = 0;
    double fastest = 0;  // step of this clip, in seconds
    std::vector<float> v, a, vv, av;
};
static double now() {
    return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count();
}
// Ends the process when launched work does not finish in time (see ltx25_dit_api.h). Nothing less ends it: cudaDeviceReset
// and cuCtxDestroy wait for it too.
class Watchdog {
    std::atomic<double> due_{INFINITY};

public:
    Watchdog() {
        const char* code = getenv("ED_LTX_STUCK_EXIT");
        if (!kWsl || !code) return;
        std::thread([this, code = atoi(code)] {
            for (;; std::this_thread::sleep_for(std::chrono::milliseconds(50))) {
                if (now() < due_) continue;
                fprintf(stderr, "LTX fused denoiser: another program keeps the GPU busy and its memory full, so this step "
                                "does not finish. This process ends now.\n");
#ifdef _WIN32
                TerminateProcess(GetCurrentProcess(), code);  // _exit would first call the driver's DLL, which can wait too
#else
                _exit(code);
#endif
            }
        }).detach();
    }
    void set(double seconds) { due_ = now() + seconds; }
};
struct Limit {
    static Watchdog& dog() {
        static Watchdog* const d = new Watchdog;
        return *d;
    }
    explicit Limit(double seconds) { dog().set(seconds); }
    ~Limit() { dog().set(INFINITY); }
};
template <class F>
static int guard(ltx25_dit* d, F f) {
    int r = 1;
    try {
        d->message.clear();
        LTX_CK(cudaSetDevice(d->device));
        if ((r = f()) == 0) LTX_CK(cudaGetLastError());
    } catch (const std::exception& e) {
        d->message = e.what();
        r = 1;
    }
    if (r) cudaGetLastError();  // leave no error behind for the engine that takes over
    return r;
}

ltx25_dit* ltx25_dit_open(const char* gguf, int device, size_t memory_limit, char* error, size_t n) {
    try {
        std::unique_ptr<ltx25_dit> d(new ltx25_dit);
        d->device = device;
        LTX_CK(cudaSetDevice(device));
#ifdef __HIP__
        hipDeviceProp_t card;
        LTX_CK(hipGetDeviceProperties(&card, device));
        if (!ltx_wmma_chip(card.gcnArchName))
            throw std::runtime_error(std::string("no matrix kernels for ") + card.gcnArchName);
#else
        int major, minor;
        LTX_CK(cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, device));
        LTX_CK(cudaDeviceGetAttribute(&minor, cudaDevAttrComputeCapabilityMinor, device));
        cudaFuncAttributes built;
        LTX_CK(cudaFuncGetAttributes(&built, ltx_gemm<1, EpiProj>));
        if (built.ptxVersion < 80) throw std::runtime_error("built without code for compute capability 8.0 or higher");
#endif
        d->m.reset(new Dit(gguf, memory_limit));
#ifndef __HIP__
        // The kernels need 8.0. Add a version here once tests/kernel_test.cu and a clip pass on such a card.
        const int version = major * 10 + minor;
        const bool k = is_kquant(d->m->type());
#ifdef _WIN32
        const bool older = false;  // Q8_0 and BF16 on 8.0 and 8.6 have had no clip on native Windows
#else
        // Q8_0 and BF16 on 8.0 and 8.6: only on cards as large as those that had clips. Smaller ones, and the A10 and
        // A30, stay on edge-dit.cpp's denoiser.
        size_t free, card;
        LTX_CK(cudaMemGetInfo(&free, &card));
        const bool older = !k && ((version == 80 && card >= size_t{38} << 30) ||
                                  (version == 86 && card >= size_t{23} << 30));
#endif
        if (version != 89 && version != 120 && version != (k ? 86 : 90) && !older)
            throw std::runtime_error(std::string("not tested with ") + ggml_type_name((ggml_type)d->m->type()) +
                                     " weights on compute capability " + std::to_string(major) + "." +
                                     std::to_string(minor));
        // Kept open beside edge-dit.cpp's denoiser it would only hold card memory (cuBLAS workspaces, streams).
        if (!d->m->can_run())
            throw std::runtime_error("the weights do not fit in the card's memory or --offload (bf16 can read them in parts)");
#endif
        return d.release();
    } catch (const std::exception& e) {
        cudaGetLastError();
        if (error && n) snprintf(error, n, "%s", e.what());
        return nullptr;
    }
}
int ltx25_dit_begin(ltx25_dit* d, const ltx25_request* q) {
    return guard(d, [&] {
        if (!q || q->width < 1 || q->height < 1 || q->frames < 1 || q->audio_length < 1 || q->context_tokens < 1 ||
            q->steps < 1 || q->fps <= 0 || !q->sigmas || !q->cond) {
            d->message = "unsupported request";
            return 2;
        }
        Clip c;
        c.tv = q->width * q->height * q->frames;
        c.ta = q->audio_length;
        c.tc = q->context_tokens;
        c.passes = q->uncond ? 2 : 1;
        c.sigmas.assign(q->sigmas, q->sigmas + q->steps);
        // positions are [start, end) in seconds and pixels; the first latent frame covers one video frame
        auto frame = [](int i) { return std::max(0.f, (float)(i * 8 - 7)); };
        c.v_pos.resize((size_t)c.tv * 6);
        c.v_mark.resize(c.tv);
        for (int t = 0, i = 0; t < q->frames; ++t)
            for (int h = 0; h < q->height; ++h)
                for (int w = 0; w < q->width; ++w, ++i) {
                    const float p[3][2] = {{frame(t) / q->fps, frame(t + 1) / q->fps},
                                           {h * 32.f, (h + 1) * 32.f},
                                           {w * 32.f, (w + 1) * 32.f}};
                    for (int k = 0; k < 3; ++k)
                        for (int e = 0; e < 2; ++e) c.v_pos[((size_t)k * c.tv + i) * 2 + e] = p[k][e];
                    c.v_mark[i] = t == 0;
                }
        if (q->positions)  // the caller's, stored per axis here
            for (int i = 0; i < c.tv; ++i)
                for (int k = 0; k < 3; ++k)
                    for (int e = 0; e < 2; ++e) c.v_pos[((size_t)k * c.tv + i) * 2 + e] = q->positions[(i * 3 + k) * 2 + e];
        auto sec = [](int i) { return std::max(0.f, (float)(i * 4 - 3)) * 160.f / 16000.f; };
        for (int i = 0; i < c.ta; ++i) {
            c.a_pos.push_back(sec(i));
            c.a_pos.push_back(sec(i + 1));
        }
        // One table row per distinct timestep factor.
        auto rows = [](const float* factor, int n, std::vector<float>& scale, std::vector<int>& row) {
            if (!factor) return true;
            scale.clear();
            for (int i = 0; i < n; ++i) {
                auto f = std::find(scale.begin(), scale.end(), factor[i]);
                row.push_back((int)(f - scale.begin()));
                if (f == scale.end()) scale.push_back(factor[i]);
                if (scale.size() > 64) return false;
            }
            return true;
        };
        if (!rows(q->token_scale, c.tv, c.v_scale, c.v_row) || !rows(q->audio_scale, c.ta, c.a_scale, c.a_row)) {
            d->message = "too many distinct token timesteps";
            return 2;
        }
        c.v_sigma = q->video_kept ? 0.f : 1.f;
        c.a_sigma = q->audio_kept ? 0.f : 1.f;
        std::vector<float> vc((size_t)c.passes * c.tc * kDV), ac((size_t)c.passes * c.tc * kDA);
        for (int b = 0; b < c.passes; ++b)
            for (int t = 0; t < c.tc; ++t) {
                const float* s = (b ? q->uncond : q->cond) + (size_t)t * (kDV + kDA);
                memcpy(&vc[((size_t)b * c.tc + t) * kDV], s, kDV * 4);
                memcpy(&ac[((size_t)b * c.tc + t) * kDA], s + kDV, kDA * 4);
            }
        d->steps = q->steps;
        d->fastest = 0;
        const double t0 = now();
        double t1 = 0;
        Dit& m = *d->m;
        m.drop_request();
        m.other_phase = q->other_phase;
        bool kept = m.loaded() || m.gave(), fits = false;
        for (;; kept = fits = false) {
            try {
                m.check_room(q->whole, (size_t)c.passes * c.tv);
                {
                    const Limit limit(30 + 1.8e9 / 2e7);  // it reads 1.8 GB, and a disk with 20 MB/s is not stuck
                    m.prepare(c, vc.data(), ac.data());
                }
                m.check_room(q->whole, (size_t)c.passes * c.tv);
                fits = true;
                t1 = now();
                if (!kept) m.load_weights();
                else if (m.gave()) m.load_tail();
                m.record();
                break;
            } catch (const OutOfMemory& e) {
                m.drop_all();
                if (kept) continue;  // the memory of the kept weights may be enough: start again without them
                d->message = kWsl && fits ? "another program took GPU memory while the weights loaded" : e.what();
                return kWsl && nvml_busy() ? 3 : 2;
            } catch (...) {
                m.drop_all();
                throw;
            }
        }
        char text[200], again[64] = "";
        if (m.blocks_read_again())
            snprintf(again, sizeof again, ", %d of %d blocks read again in every step", m.blocks_read_again(), kBlocks);
        snprintf(text, sizeof text, "tables %.0f ms, weights %s %.0f ms, %.2f GB weights + %.2f GB buffers%s",
                 (t1 - t0) * 1e3, kept ? "kept" : m.loaded() ? "loaded" : "reserved", (now() - t1) * 1e3,
                 m.weight_bytes() / 1e9, m.clip.bytes / 1e9, again);
        d->message = text;
        return 0;
    });
}
int ltx25_dit_velocity(ltx25_dit* d, int step, const float* x, float g, float* out) {
    return guard(d, [&] {
        Dit& m = *d->m;
        const int tv = m.w.TV, ta = m.w.TA;
        if (step < 0 || step >= d->steps || !m.v_lat) throw std::runtime_error("no such step");
        d->v.resize((size_t)tv * 128);
        d->a.resize((size_t)ta * 128);
        d->vv.resize((size_t)m.w.B * tv * 128);
        d->av.resize((size_t)m.w.B * ta * 128);
        const float* xa = x + (size_t)tv * 128;
        for (int c = 0; c < 128; ++c)
            for (int t = 0; t < tv; ++t) d->v[(size_t)t * 128 + c] = x[(size_t)c * tv + t];
        for (int c = 0; c < 8; ++c)
            for (int t = 0; t < ta; ++t) memcpy(&d->a[(size_t)t * 128 + c * 16], xa + ((size_t)c * ta + t) * 16, 64);
        // A program that only computes makes a step three to four times slower; that is not stuck, and neither is a
        // pause of a second in a short clip. The first step: an RTX 4090 needs 0.3 s for 1,000 video tokens, slower
        // cards and longer clips more. Blocks that are read from disk: at least 100 MB/s.
        const Limit limit(m.read_bytes() / 1e8 + (d->fastest > 0 ? std::max(3., 10 * d->fastest) : 5 + tv / 250.));
        LTX_CK(cudaMemcpyAsync(m.v_lat, d->v.data(), d->v.size() * 4, cudaMemcpyHostToDevice, m.st));
        LTX_CK(cudaMemcpyAsync(m.a_lat, d->a.data(), d->a.size() * 4, cudaMemcpyHostToDevice, m.st));
        const double t0 = now();
        m.step(step);
        LTX_CK(cudaMemcpyAsync(d->vv.data(), m.v_vel, d->vv.size() * 4, cudaMemcpyDeviceToHost, m.st));
        LTX_CK(cudaMemcpyAsync(d->av.data(), m.a_vel, d->av.size() * 4, cudaMemcpyDeviceToHost, m.st));
        LTX_CK(cudaStreamSynchronize(m.st));
        d->fastest = d->fastest > 0 ? std::min(d->fastest, now() - t0) : now() - t0;
        // One pass: "unconditional" is the same row, so the guidance below adds 0.
        const size_t second = m.w.B - 1;
        const float *vc = d->vv.data(), *vu = vc + second * tv * 128, *ac = d->av.data(), *au = ac + second * ta * 128;
        float* oa = out + (size_t)tv * 128;
        for (int c = 0; c < 128; ++c)
            for (int t = 0; t < tv; ++t) {
                const size_t i = (size_t)t * 128 + c;
                out[(size_t)c * tv + t] = vu[i] + g * (vc[i] - vu[i]);
            }
        for (int c = 0; c < 8; ++c)
            for (int t = 0; t < ta; ++t)
                for (int f = 0; f < 16; ++f) {
                    const size_t i = (size_t)t * 128 + c * 16 + f;
                    oa[((size_t)c * ta + t) * 16 + f] = au[i] + g * (ac[i] - au[i]);
                }
        return 0;
    });
}
void ltx25_dit_make_room(ltx25_dit* d, size_t others) {
    guard(d, [&] {
        d->m->make_room(others);
        return 0;
    });
}
void ltx25_dit_release(ltx25_dit* d) {
    guard(d, [&] {
        d->m->drop_all();
        return 0;
    });
}
int ltx25_dit_for_small_cards(const ltx25_dit* d) { return d->m->streams(); }
int ltx25_dit_weights(const ltx25_dit* d) { return d->m->type(); }
const char* ltx25_dit_message(const ltx25_dit* d) { return d->message.c_str(); }
void ltx25_dit_close(ltx25_dit* d) { delete d; }

// model.cc - Multimodal.cpp Mithi v1 Flash model stages on the CPU (see model.h for the stage list and sources).
#include "model.h"

#include <omp.h>
#if defined(__linux__)
#include <sched.h>
#endif

#include <algorithm>
#include <atomic>
#include <cstdlib>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <deque>
#include <fstream>
#include <stdexcept>

#include <nlohmann/json.hpp>
#if defined(__unix__) || defined(__APPLE__)
#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>
#endif

#include "backend/cpu/ops_neon.hpp"  // tts08 fp32 SGEMM: pack_weights_f32 / sgemm_f32 / free_packed_f32
#include "engine/model.hpp"          // tts08 InferenceModel (decoder graph)
#include "engine/weights_loader.hpp"  // tts08 set_weight_source
#include "../../../turbo/gguf_table.h"

#if defined(__AVX2__)
#include <immintrin.h>
#elif defined(__ARM_NEON)
#include <arm_neon.h>
#endif

namespace mithi {

float TorchCPURng::exponential() {
    const double u = (double)(random64() & ((1ULL << 53) - 1)) * 0x1.0p-53;
    return (float)(-std::log1p(-u));
}

namespace {

constexpr double kPi = 3.14159265358979323846;

// ------------------------------------------------------------------ weights (MSW1)
struct Ten { std::vector<int> dims; std::vector<float> f; std::vector<uint16_t> h; size_t n = 0; };
using Store = std::unordered_map<std::string, Ten>;

void load_msw(const std::string& path, Store& st) {
    FILE* f = std::fopen(path.c_str(), "rb");
    if (!f) throw std::runtime_error("cannot open " + path);
    char magic[4];
    uint32_t cnt;
    if (std::fread(magic, 1, 4, f) != 4 || std::memcmp(magic, "MSW1", 4) || std::fread(&cnt, 4, 1, f) != 1) {
        std::fclose(f);
        throw std::runtime_error("bad msw " + path);
    }
    auto need = [&](bool ok) { if (!ok) { std::fclose(f); throw std::runtime_error("msw truncated"); } };
    for (uint32_t i = 0; i < cnt; ++i) {
        uint16_t nl;
        uint8_t dt, nd;
        need(std::fread(&nl, 2, 1, f) == 1);
        std::string name(nl, '\0');
        need(std::fread(name.data(), 1, nl, f) == nl && std::fread(&dt, 1, 1, f) == 1 && std::fread(&nd, 1, 1, f) == 1);
        Ten t;
        t.dims.resize(nd);
        if (nd) need(std::fread(t.dims.data(), 4, nd, f) == nd);
        t.n = 1;
        for (int d : t.dims) t.n *= (size_t)d;
        if (dt == 1) {
            t.h.resize(t.n);
            need(std::fread(t.h.data(), 2, t.n, f) == t.n);
        } else {
            t.f.resize(t.n);
            need(std::fread(t.f.data(), 4, t.n, f) == t.n);
        }
        st[name] = std::move(t);
    }
    std::fclose(f);
}

// ------------------------------------------------------------------ weights (GGUF, tools/mithi_pack_to_gguf.py)
// One file: "small/<name>" holds the MSW1 tensors, "decoder/<name>" the decoder's W1X1 tensors, bytes unchanged.
struct GgufPack {
    std::unique_ptr<FILE, int (*)(FILE*)> f{nullptr, std::fclose};
    turbo_gguf::Table table;

    explicit GgufPack(const std::string& path) {
        f.reset(std::fopen(path.c_str(), "rb"));
        if (!f || std::fseek(f.get(), 0, SEEK_END)) throw std::runtime_error("cannot open " + path);
        const long size = std::ftell(f.get());  // the pack is 312 MB: fits the 32-bit long of Windows
        // shortcut: the header (tensor table) must fit in 8 MiB; this pack uses under 64 KiB.
        std::vector<uint8_t> head(size > 0 ? (size_t)std::min(size, 8L << 20) : 0);
        std::rewind(f.get());
        if (std::fread(head.data(), 1, head.size(), f.get()) != head.size())
            throw std::runtime_error("cannot read " + path);
        table = turbo_gguf::table(head.data(), head.size(), (uint64_t)std::max(size, 0L));
        map_file(path);
    }

    // The decoder tensors are copied once from the mapped file (the tts08 weight-source view); where there is no
    // mmap (Windows) the view stays empty and the staging-vector path reads them with fread.
#if defined(__unix__) || defined(__APPLE__)
    const uint8_t* map = nullptr;
    size_t map_size = 0;
    void map_file(const std::string& path) {
        const int fd = ::open(path.c_str(), O_RDONLY);
        if (fd < 0) return;
        struct stat st {};
        if (::fstat(fd, &st) == 0 && st.st_size > 0) {
            void* m = ::mmap(nullptr, (size_t)st.st_size, PROT_READ, MAP_PRIVATE, fd, 0);
            if (m != MAP_FAILED) { map = (const uint8_t*)m; map_size = (size_t)st.st_size; }
        }
        ::close(fd);
    }
    // The pages stay in the page cache; dropping the mapping keeps the process's resident size at the copies only.
    void drop_pages() { if (map) ::madvise(const_cast<uint8_t*>(map), map_size, MADV_DONTNEED); }
    ~GgufPack() { if (map) ::munmap(const_cast<uint8_t*>(map), map_size); }
    bool view(const turbo_gguf::Slot& s, const uint8_t*& bytes, size_t& n) const {
        if (!map || s.offset > map_size || s.nbytes > map_size - s.offset) return false;
        bytes = map + s.offset;
        n = (size_t)s.nbytes;
        return true;
    }
#else
    void map_file(const std::string&) {}
    void drop_pages() {}
    bool view(const turbo_gguf::Slot&, const uint8_t*&, size_t&) const { return false; }
#endif

    void read(const turbo_gguf::Slot& s, void* dst) {
        if (std::fseek(f.get(), (long)s.offset, SEEK_SET) || std::fread(dst, 1, s.nbytes, f.get()) != s.nbytes)
            throw std::runtime_error("gguf truncated");
    }
};

void load_gguf_small(GgufPack& pack, Store& st) {
    for (const auto& [name, s] : pack.table.tensors) {
        if (name.rfind("small/", 0) != 0) continue;
        Ten t;
        t.dims.assign(s.shape.begin(), s.shape.end());
        t.n = 1;
        for (int d : t.dims) t.n *= (size_t)d;
        if (s.type == 30) {
            t.h.resize(t.n);
            pack.read(s, t.h.data());
        } else if (s.type == 0) {
            t.f.resize(t.n);
            pack.read(s, t.f.data());
        } else {
            throw std::runtime_error("gguf: " + name + " is neither f32 nor bf16");
        }
        st[name.substr(6)] = std::move(t);
    }
}

inline float bf2f(uint16_t v) {
    uint32_t u = (uint32_t)v << 16;
    float x;
    std::memcpy(&x, &u, 4);
    return x;
}

Ten& W(Store& st, const std::string& k) {
    auto it = st.find(k);
    if (it == st.end()) throw std::runtime_error("missing weight " + k);
    return it->second;
}
// fp32 view (widens a bf16 tensor once, at load; exact)
const std::vector<float>& Wf(Store& st, const std::string& k) {
    Ten& t = W(st, k);
    if (t.f.empty()) {
        t.f.resize(t.n);
        for (size_t i = 0; i < t.n; ++i) t.f[i] = bf2f(t.h[i]);
    }
    return t.f;
}
std::vector<float> Wcopy(Store& st, const std::string& k) { return Wf(st, k); }

// ------------------------------------------------------------------ batched linear on the tts08 SGEMM
struct PL { float* packed = nullptr; std::vector<float> b; int N = 0, K = 0; };
PL make_pl(Store& st, const std::string& w, const std::string& b, size_t* bytes) {
    PL p;
    const auto& wf = Wf(st, w);
    p.N = W(st, w).dims[0];
    p.K = (int)(W(st, w).n / (size_t)p.N);
    p.packed = pack_weights_f32(wf.data(), p.N, p.K);
    p.b = b.empty() ? std::vector<float>(p.N, 0.f) : Wcopy(st, b);
    *bytes += packed_f32_elems(p.N, p.K) * 4;
    Ten& t = W(st, w);   // only the packed copy is used from here on
    std::vector<float>().swap(t.f);
    std::vector<uint16_t>().swap(t.h);
    return p;
}
void free_pl(PL& p) { if (p.packed) free_packed_f32(p.packed); p.packed = nullptr; }
// Y[M,N] = X[M,K] W^T + b (team of the calling thread)
inline void linear(const float* X, int M, const PL& p, float* Y) {
    sgemm_f32(X, p.packed, p.b.data(), Y, false, M, p.K, p.N, false, nullptr);
}

void layernorm_rows(float* x, int M, int C, const float* g, const float* b, float eps, float* y = nullptr) {
    if (!y) y = x;
    for (int r = 0; r < M; ++r) {
        const float* xr = x + (size_t)r * C;
        float* yr = y + (size_t)r * C;
        double m = 0, v = 0;
        for (int i = 0; i < C; ++i) m += xr[i];
        m /= C;
        for (int i = 0; i < C; ++i) { double d = xr[i] - m; v += d * d; }
        v /= C;
        const float rs = (float)(1.0 / std::sqrt(v + eps)), mf = (float)m;
        for (int i = 0; i < C; ++i) yr[i] = (xr[i] - mf) * rs * g[i] + b[i];
    }
}

inline float hsum8(
#if defined(__AVX2__)
    __m256 v
#else
    float v
#endif
) {
#if defined(__AVX2__)
    __m128 lo = _mm_add_ps(_mm256_castps256_ps128(v), _mm256_extractf128_ps(v, 1));
    lo = _mm_hadd_ps(lo, lo);
    lo = _mm_hadd_ps(lo, lo);
    return _mm_cvtss_f32(lo);
#else
    return v;
#endif
}

inline float dot_f32(const float* w, const float* x, int in) {
    float s = 0.f;
    int i = 0;
#if defined(__AVX2__)
    __m256 a0 = _mm256_setzero_ps(), a1 = a0;
    for (; i + 16 <= in; i += 16) {
        a0 = _mm256_fmadd_ps(_mm256_loadu_ps(w + i), _mm256_loadu_ps(x + i), a0);
        a1 = _mm256_fmadd_ps(_mm256_loadu_ps(w + i + 8), _mm256_loadu_ps(x + i + 8), a1);
    }
    s = hsum8(_mm256_add_ps(a0, a1));
#elif defined(__ARM_NEON)
    float32x4_t a0 = vdupq_n_f32(0), a1 = a0;
    for (; i + 8 <= in; i += 8) {
        a0 = vfmaq_f32(a0, vld1q_f32(w + i), vld1q_f32(x + i));
        a1 = vfmaq_f32(a1, vld1q_f32(w + i + 4), vld1q_f32(x + i + 4));
    }
    s = vaddvq_f32(vaddq_f32(a0, a1));
#endif
    for (; i < in; ++i) s += w[i] * x[i];
    return s;
}

inline float dot_bf16(const uint16_t* w, const float* x, int in) {
    int i = 0;
    float s = 0.f;
#if defined(__AVX2__)
    __m256 a0 = _mm256_setzero_ps(), a1 = a0;
    for (; i + 16 <= in; i += 16) {
        a0 = _mm256_fmadd_ps(_mm256_castsi256_ps(_mm256_slli_epi32(_mm256_cvtepu16_epi32(_mm_loadu_si128((const __m128i*)(w + i))), 16)),
                             _mm256_loadu_ps(x + i), a0);
        a1 = _mm256_fmadd_ps(_mm256_castsi256_ps(_mm256_slli_epi32(_mm256_cvtepu16_epi32(_mm_loadu_si128((const __m128i*)(w + i + 8))), 16)),
                             _mm256_loadu_ps(x + i + 8), a1);
    }
    s = hsum8(_mm256_add_ps(a0, a1));
#elif defined(__ARM_NEON)
    float32x4_t a0 = vdupq_n_f32(0), a1 = a0, a2 = a0, a3 = a0;
    for (; i + 16 <= in; i += 16) {
        const uint16x8_t w0 = vld1q_u16(w + i), w1 = vld1q_u16(w + i + 8);
        a0 = vfmaq_f32(a0, vreinterpretq_f32_u32(vshll_n_u16(vget_low_u16(w0), 16)), vld1q_f32(x + i));
        a1 = vfmaq_f32(a1, vreinterpretq_f32_u32(vshll_n_u16(vget_high_u16(w0), 16)), vld1q_f32(x + i + 4));
        a2 = vfmaq_f32(a2, vreinterpretq_f32_u32(vshll_n_u16(vget_low_u16(w1), 16)), vld1q_f32(x + i + 8));
        a3 = vfmaq_f32(a3, vreinterpretq_f32_u32(vshll_n_u16(vget_high_u16(w1), 16)), vld1q_f32(x + i + 12));
    }
    s = vaddvq_f32(vaddq_f32(vaddq_f32(a0, a1), vaddq_f32(a2, a3)));
#endif
    for (; i < in; ++i) s += bf2f(w[i]) * x[i];
    return s;
}

// full (unmasked) multi-head attention: Q,K,V [S, H*Dh] with row strides; out [S, H*Dh]; team of the caller
void mha(const float* Q, const float* K, const float* V, int S, int H, int Dh, int ldq, int ldk, float* out) {
    const float scale = 1.0f / std::sqrt((float)Dh);
#pragma omp parallel
    {
        std::vector<float> s(S);
#pragma omp for schedule(static)
        for (int hs = 0; hs < H * S; ++hs) {
            const int h = hs / S, i = hs % S;
            const float* q = Q + (size_t)i * ldq + h * Dh;
            float mx = -INFINITY;
            for (int j = 0; j < S; ++j) {
                s[j] = dot_f32(K + (size_t)j * ldk + h * Dh, q, Dh) * scale;
                mx = std::max(mx, s[j]);
            }
            float sum = 0.f;
            for (int j = 0; j < S; ++j) { s[j] = std::exp(s[j] - mx); sum += s[j]; }
            const float inv = 1.0f / sum;
            float* o = out + (size_t)i * (H * Dh) + h * Dh;
            for (int d = 0; d < Dh; ++d) o[d] = 0.f;
            for (int j = 0; j < S; ++j) {
                const float p = s[j] * inv;
                const float* v = V + (size_t)j * ldk + h * Dh;
                for (int d = 0; d < Dh; ++d) o[d] += p * v[d];
            }
        }
    }
}

inline void gelu_erf(float* z, size_t n) {
    auto g = [&](int64_t i) { z[i] = 0.5f * z[i] * (1.0f + std::erf(z[i] * 0.70710678118654752f)); };
    if (n >= 16384) {
#pragma omp parallel for schedule(static)
        for (int64_t i = 0; i < (int64_t)n; ++i) g(i);
    } else {
        for (int64_t i = 0; i < (int64_t)n; ++i) g(i);
    }
}

// ------------------------------------------------------------------ 1. IndicBERT
struct Bert {
    PL map, q, k, v, o, ffn, ffo;
    std::vector<float> word_f, pos, typ, eln_w, eln_b, aw, ab, fw, fb;
    std::vector<uint16_t> word_h;
    int vocab = 0;
    void init(Store& st, size_t* bytes) {
        map = make_pl(st, "bert.map.w", "bert.map.b", bytes);
        q = make_pl(st, "bert.q.w", "bert.q.b", bytes);
        k = make_pl(st, "bert.k.w", "bert.k.b", bytes);
        v = make_pl(st, "bert.v.w", "bert.v.b", bytes);
        o = make_pl(st, "bert.o.w", "bert.o.b", bytes);
        ffn = make_pl(st, "bert.ffn.w", "bert.ffn.b", bytes);
        ffo = make_pl(st, "bert.ffo.w", "bert.ffo.b", bytes);
        Ten& w = W(st, "bert.word");
        vocab = w.dims[0];
        if (!w.h.empty()) word_h = w.h; else word_f = w.f;   // bf16 table stays bf16 (exact, half the bytes)
        *bytes += word_h.size() * 2 + word_f.size() * 4;
        pos = Wcopy(st, "bert.pos");
        typ = Wcopy(st, "bert.type");
        eln_w = Wcopy(st, "bert.emb_ln.w"); eln_b = Wcopy(st, "bert.emb_ln.b");
        aw = Wcopy(st, "bert.attn_ln.w"); ab = Wcopy(st, "bert.attn_ln.b");
        fw = Wcopy(st, "bert.full_ln.w"); fb = Wcopy(st, "bert.full_ln.b");
    }
    void release() { for (PL* p : {&map, &q, &k, &v, &o, &ffn, &ffo}) free_pl(*p); }
    // ids: old2new-remapped SentencePiece ids incl. CLS/SEP; returns last_hidden_state [S, 768]
    std::vector<float> run(const std::vector<int>& ids) const {
        const int S = (int)ids.size(), E = 128, D = 768, F = 3072;
        if ((size_t)S * E > pos.size()) throw std::runtime_error("IndicBERT input longer than its position table");
        std::vector<float> e((size_t)S * E);
        for (int t = 0; t < S; ++t) {
            if (ids[t] < 0 || ids[t] >= vocab) throw std::runtime_error("SentencePiece id out of range");
            for (int c = 0; c < E; ++c) {
                const size_t wi = (size_t)ids[t] * E + c;
                const float wv = word_h.empty() ? word_f[wi] : bf2f(word_h[wi]);
                e[(size_t)t * E + c] = (wv + typ[c]) + pos[(size_t)t * E + c];   // inputs_embeds + token_type, + position
            }
        }
        layernorm_rows(e.data(), S, E, eln_w.data(), eln_b.data(), 1e-12f);
        std::vector<float> x((size_t)S * D), qq((size_t)S * D), kk((size_t)S * D), vv((size_t)S * D), ctx((size_t)S * D),
            a((size_t)S * D), ff((size_t)S * F), y((size_t)S * D);
        linear(e.data(), S, map, x.data());
        for (int l = 0; l < 12; ++l) {
            linear(x.data(), S, q, qq.data());
            linear(x.data(), S, k, kk.data());
            linear(x.data(), S, v, vv.data());
            mha(qq.data(), kk.data(), vv.data(), S, 12, 64, D, D, ctx.data());
            linear(ctx.data(), S, o, a.data());
            for (size_t i = 0; i < a.size(); ++i) a[i] = x[i] + a[i];
            layernorm_rows(a.data(), S, D, aw.data(), ab.data(), 1e-12f);
            linear(a.data(), S, ffn, ff.data());
            gelu_erf(ff.data(), ff.size());   // hidden_act "gelu" (erf)
            linear(ff.data(), S, ffo, y.data());
            for (size_t i = 0; i < y.size(); ++i) x[i] = y[i] + a[i];
            layernorm_rows(x.data(), S, D, fw.data(), fb.data(), 1e-12f);
        }
        return x;
    }
};

// ------------------------------------------------------------------ 2. writer.read (encoder)
struct WriterEnc {
    struct L { PL qkv, o, ff1, ff2; std::vector<float> n1w, n1b, n2w, n2b; };
    std::vector<L> layers;
    PL word;
    std::vector<float> tok, no_word, se, le, pw, pb, enw, enb;
    void init(Store& st, size_t* bytes) {
        word = make_pl(st, "wr.word.w", "wr.word.b", bytes);
        for (int l = 0; l < 4; ++l) {
            std::string p = "wr.enc." + std::to_string(l) + ".";
            L x;
            x.qkv = make_pl(st, p + "qkv.w", p + "qkv.b", bytes);
            x.o = make_pl(st, p + "o.w", p + "o.b", bytes);
            x.ff1 = make_pl(st, p + "ff1.w", p + "ff1.b", bytes);
            x.ff2 = make_pl(st, p + "ff2.w", p + "ff2.b", bytes);
            x.n1w = Wcopy(st, p + "norm1.w"); x.n1b = Wcopy(st, p + "norm1.b");
            x.n2w = Wcopy(st, p + "norm2.w"); x.n2b = Wcopy(st, p + "norm2.b");
            layers.push_back(std::move(x));
        }
        tok = Wcopy(st, "wr.tok"); no_word = Wcopy(st, "wr.no_word"); se = Wcopy(st, "wr.spk"); le = Wcopy(st, "wr.lang");
        pw = Wcopy(st, "wr.enc_pos.w"); pb = Wcopy(st, "wr.enc_pos.b");
        enw = Wcopy(st, "wr.enc_norm.w"); enb = Wcopy(st, "wr.enc_norm.b");
        *bytes += (tok.size() + se.size() + le.size()) * 4;
    }
    void release() { free_pl(word); for (auto& l : layers) for (PL* p : {&l.qkv, &l.o, &l.ff1, &l.ff2}) free_pl(*p); }
    std::vector<float> run(const std::vector<int>& ids, const std::vector<int>& tok_word, bool has_words,
                           const std::vector<float>& word_vec, int spk, int lang) const {
        const int N = (int)ids.size(), D = 384;
        const int nw = has_words ? (int)(word_vec.size() / 768) : 0;
        std::vector<float> wproj;
        if (nw) {
            wproj.resize((size_t)nw * D);
            linear(word_vec.data(), nw, word, wproj.data());
        }
        std::vector<float> x((size_t)N * D);
        for (int t = 0; t < N; ++t) {
            const bool hw = has_words && tok_word[t] >= 0;
            const float* wv = hw ? wproj.data() + (size_t)tok_word[t] * D : no_word.data();
            for (int c = 0; c < D; ++c) {
                const float sl = se[(size_t)spk * D + c] + le[(size_t)lang * D + c];
                x[(size_t)t * D + c] = (tok[(size_t)ids[t] * D + c] + wv[c]) + sl;
            }
        }
        std::vector<float> y((size_t)N * D);   // x = x + depthwise conv k7 (pad 3) of x
        for (int t = 0; t < N; ++t)
            for (int c = 0; c < D; ++c) {
                float s = 0.f;
                for (int k = 0; k < 7; ++k) {
                    const int tt = t + k - 3;
                    if (tt >= 0 && tt < N) s += pw[(size_t)c * 7 + k] * x[(size_t)tt * D + c];
                }
                y[(size_t)t * D + c] = s + pb[c];
            }
        for (size_t i = 0; i < x.size(); ++i) x[i] = x[i] + y[i];
        std::vector<float> h((size_t)N * D), qkv((size_t)N * 3 * D), ctx((size_t)N * D), ff((size_t)N * 1536);
        for (const auto& L : layers) {
            layernorm_rows(x.data(), N, D, L.n1w.data(), L.n1b.data(), 1e-5f, h.data());
            linear(h.data(), N, L.qkv, qkv.data());
            mha(qkv.data(), qkv.data() + D, qkv.data() + 2 * D, N, 6, 64, 3 * D, 3 * D, ctx.data());
            linear(ctx.data(), N, L.o, h.data());
            for (size_t i = 0; i < x.size(); ++i) x[i] += h[i];
            layernorm_rows(x.data(), N, D, L.n2w.data(), L.n2b.data(), 1e-5f, h.data());
            linear(h.data(), N, L.ff1, ff.data());
            for (float& z : ff) z = z > 0.f ? z : 0.f;
            linear(ff.data(), N, L.ff2, h.data());
            for (size_t i = 0; i < x.size(); ++i) x[i] += h[i];
        }
        layernorm_rows(x.data(), N, D, enw.data(), enb.data(), 1e-5f);
        return x;
    }
};

// ------------------------------------------------------------------ 3. writer decode
constexpr int D = 384, NH = 6, DH = 64, FF = 1536, HID = 256, NK = 13;
constexpr int VOICED = 1, BREATH_NEXT = 12, PITCH_NONE = 81, D_P = 80, N_ST = 81, D_E = 64, N_E = 65;

struct Lin { std::vector<float> w, b; std::vector<uint16_t> wh; int out = 0, in = 0; };
Lin to_lin(Store& st, const std::string& wn, const std::string& bn, size_t* bytes) {
    Lin l;
    Ten& t = W(st, wn);
    l.out = t.dims[0];
    l.in = (int)(t.n / (size_t)l.out);
    l.b = Wcopy(st, bn);
    if (!t.h.empty() && l.in % 8 == 0) l.wh = t.h;   // stored bf16 = exact
    else l.w = Wcopy(st, wn);
    *bytes += l.wh.size() * 2 + l.w.size() * 4;
    return l;
}

// nth > 1: the request's whole OpenMP team (never a num_threads() clause: a region with a smaller team makes libgomp
// shrink the master's thread pool, and the threads it re-creates later inherit the master's one-CPU affinity, which
// put a 10-thread decoder on one core). nth == 1: serial.
void gemv(const Lin& L, const float* x, float* y, int nth) {
    auto row = [&](int o) {
        return (L.wh.empty() ? dot_f32(L.w.data() + (size_t)o * L.in, x, L.in) : dot_bf16(L.wh.data() + (size_t)o * L.in, x, L.in)) + L.b[o];
    };
    if (nth > 1) {
#pragma omp parallel for schedule(static)
        for (int o = 0; o < L.out; ++o) y[o] = row(o);
    } else {   // no OpenMP region at all (not even a serialized one-thread team)
        for (int o = 0; o < L.out; ++o) y[o] = row(o);
    }
}

void attend(const float* q, const float* K, const float* V, int T, int ld, float* out, std::vector<float>& s) {
    s.resize(T);
    const float scale = 1.0f / std::sqrt((float)DH);
    float mx = -INFINITY;
    for (int j = 0; j < T; ++j) { s[j] = dot_f32(K + (size_t)j * ld, q, DH) * scale; mx = std::max(mx, s[j]); }
    float sum = 0.f;
    for (int j = 0; j < T; ++j) { s[j] = std::exp(s[j] - mx); sum += s[j]; }
    const float inv = 1.0f / sum;
    for (int d = 0; d < DH; ++d) out[d] = 0.f;
    for (int j = 0; j < T; ++j) {
        const float p = s[j] * inv;
        const float* v = V + (size_t)j * ld;
        for (int d = 0; d < DH; ++d) out[d] += p * v[d];
    }
}

// Debug capture (MITHI_DUMP_DIR only): every sampled head's logits, in decision order (near-tie analysis, tier A).
thread_local std::vector<float>* t_logit_dump = nullptr;
thread_local std::vector<int>* t_logit_lens = nullptr;
thread_local std::vector<float>* t_state_dump = nullptr;   // per decoder token: dec_norm(h) (MITHI_DUMP_DIR only)
thread_local std::vector<float>* t_rows_dump = nullptr;    // per decoder token: the 13 absolute codes (debug only)
thread_local std::vector<float>* t_pick_dump = nullptr;    // per decision: class, sorted top-2 classes and their p (debug)

int64_t sample_one(const float* logits, int C, float temp, float top_p, TorchCPURng& rng) {
    if (t_logit_dump) { t_logit_dump->insert(t_logit_dump->end(), logits, logits + C); t_logit_lens->push_back(C); }
    if (temp <= 0.f) {   // argmax (first maximum, as torch's CPU argmax)
        int best = 0;
        for (int i = 1; i < C; ++i) if (logits[i] > logits[best]) best = i;
        if (t_pick_dump) { const float rec[5] = {(float)best, (float)best, -1.f, 0.f, 0.f}; t_pick_dump->insert(t_pick_dump->end(), rec, rec + 5); }
        return best;
    }
    std::vector<float> p(C);
    float mx = -INFINITY;
    for (int i = 0; i < C; ++i) { p[i] = logits[i] / temp; mx = std::max(mx, p[i]); }
    float sum = 0.f;
    for (int i = 0; i < C; ++i) { p[i] = std::exp(p[i] - mx); sum += p[i]; }
    for (int i = 0; i < C; ++i) p[i] /= sum;
    std::vector<int> idx(C);
    for (int i = 0; i < C; ++i) idx[i] = i;
    std::stable_sort(idx.begin(), idx.end(), [&](int a, int b) { return p[a] > p[b]; });
    std::vector<float> sp(C);
    double cum = 0;
    float ssum = 0.f;
    for (int j = 0; j < C; ++j) {
        const float v = p[idx[j]];
        cum += v;
        const bool keep = ((float)cum - v) < top_p;
        sp[j] = keep ? v : 0.f;
        ssum += sp[j];
    }
    int best = 0;
    float bestv = -1.f;
    for (int j = 0; j < C; ++j) {   // torch.multinomial(p, 1) on CPU = argmax(p / q), q ~ Exp(1), one draw per class
        const float q = rng.exponential();
        const float r = (sp[j] / ssum) / q;
        if (r > bestv) { bestv = r; best = j; }
    }
    if (t_pick_dump) {
        const float rec[5] = {(float)idx[best], (float)idx[0], (float)(C > 1 ? idx[1] : -1), p[idx[0]], C > 1 ? p[idx[1]] : 0.f};
        t_pick_dump->insert(t_pick_dump->end(), rec, rec + 5);
    }
    return idx[best];
}

struct WriterDec {
    struct Layer { std::vector<float> ln1g, ln1b, ln2g, ln2b, ln3g, ln3b; Lin qkv, sa_out, ca_q, ca_out, ff1, ff2; PL ca_k, ca_v; };
    std::vector<Layer> layers;
    std::vector<Lin> h1, h2;
    std::vector<std::vector<float>> code_emb;
    std::vector<float> tok, start, dng, dnb;
    void init(Store& st, size_t* bytes) {
        tok = Wcopy(st, "wr.tok");
        start = Wcopy(st, "wr.start");
        dng = Wcopy(st, "wr.dec_norm.w");
        dnb = Wcopy(st, "wr.dec_norm.b");
        for (int l = 0; l < 4; ++l) {
            std::string p = "wr.dec." + std::to_string(l) + ".";
            Layer L;
            L.ln1g = Wcopy(st, p + "norm1.w"); L.ln1b = Wcopy(st, p + "norm1.b");
            L.ln2g = Wcopy(st, p + "norm2.w"); L.ln2b = Wcopy(st, p + "norm2.b");
            L.ln3g = Wcopy(st, p + "norm3.w"); L.ln3b = Wcopy(st, p + "norm3.b");
            L.qkv = to_lin(st, p + "qkv.w", p + "qkv.b", bytes);
            L.sa_out = to_lin(st, p + "o.w", p + "o.b", bytes);
            L.ca_q = to_lin(st, p + "ca_q.w", p + "ca_q.b", bytes);
            L.ca_out = to_lin(st, p + "ca_o.w", p + "ca_o.b", bytes);
            L.ff1 = to_lin(st, p + "ff1.w", p + "ff1.b", bytes);
            L.ff2 = to_lin(st, p + "ff2.w", p + "ff2.b", bytes);
            L.ca_k = make_pl(st, p + "ca_k.w", p + "ca_k.b", bytes);
            L.ca_v = make_pl(st, p + "ca_v.w", p + "ca_v.b", bytes);
            layers.push_back(std::move(L));
        }
        for (int k = 0; k < NK; ++k) {
            std::string p = "wr.depth." + std::to_string(k) + ".";
            h1.push_back(to_lin(st, p + "0.w", p + "0.b", bytes));
            h2.push_back(to_lin(st, p + "2.w", p + "2.b", bytes));
            code_emb.push_back(Wcopy(st, "wr.code_emb." + std::to_string(k)));
        }
    }
    void release() { for (auto& l : layers) { free_pl(l.ca_k); free_pl(l.ca_v); } }
    // H [S, D]; returns dec_ids and codes [N, 12] (P5 + breath_next); rng continues for the caller
    void sample(const std::vector<float>& H, int S, const std::vector<int>& enc_ids, const std::vector<int>& pause_ids,
                int breath_id, float temp, const std::array<float, NK>& head_temp, const std::array<float, NK>& head_top_p,
                int threads, TorchCPURng& rng, std::vector<int>& dec_ids, std::vector<std::array<int, 12>>& codes) const {
        std::vector<std::vector<float>> ck(4), cv(4);
        for (int l = 0; l < 4; ++l) {   // cross-attention K/V computed once per sentence
            ck[l].resize((size_t)S * D);
            cv[l].resize((size_t)S * D);
            linear(H.data(), S, layers[l].ca_k, ck[l].data());
            linear(H.data(), S, layers[l].ca_v, cv[l].data());
        }
        std::deque<std::pair<int, int>> queue;
        for (int i = 0; i < (int)enc_ids.size(); ++i) queue.emplace_back(enc_ids[i], i);
        std::vector<std::array<int64_t, NK>> rows;
        int64_t prev_p5 = 20, prev_e3 = 24;   // REF_P = round((0+10)/0.5), REF_E = round((0+6)/0.25)
        std::vector<std::vector<float>> Kc(4), Vc(4);
        for (int l = 0; l < 4; ++l) { Kc[l].reserve((size_t)enc_ids.size() * 2 * D); Vc[l].reserve((size_t)enc_ids.size() * 2 * D); }
        std::vector<float> x(D), h(D), t(3 * D), att(D), tmp(FF), acc(D), hid(HID), logits(256), prevc(start.begin(), start.end()), sc;
        dec_ids.clear();
        while (!queue.empty()) {
            auto [tk, i] = queue.front();
            queue.pop_front();
            dec_ids.push_back(tk);
            const int T = (int)dec_ids.size();
            for (int c = 0; c < D; ++c) x[c] = (H[(size_t)i * D + c] + tok[(size_t)tk * D + c]) + prevc[c];
            for (int l = 0; l < 4; ++l) {
                const Layer& L = layers[l];
                layernorm_rows(x.data(), 1, D, L.ln1g.data(), L.ln1b.data(), 1e-5f, h.data());
                gemv(L.qkv, h.data(), t.data(), threads);
                Kc[l].insert(Kc[l].end(), t.begin() + D, t.begin() + 2 * D);
                Vc[l].insert(Vc[l].end(), t.begin() + 2 * D, t.begin() + 3 * D);
                for (int hh = 0; hh < NH; ++hh)
                    attend(t.data() + hh * DH, Kc[l].data() + hh * DH, Vc[l].data() + hh * DH, T, D, att.data() + hh * DH, sc);
                gemv(L.sa_out, att.data(), h.data(), threads);
                for (int c = 0; c < D; ++c) x[c] += h[c];
                layernorm_rows(x.data(), 1, D, L.ln2g.data(), L.ln2b.data(), 1e-5f, h.data());
                gemv(L.ca_q, h.data(), t.data(), threads);
                for (int hh = 0; hh < NH; ++hh)
                    attend(t.data() + hh * DH, ck[l].data() + hh * DH, cv[l].data() + hh * DH, S, D, att.data() + hh * DH, sc);
                gemv(L.ca_out, att.data(), h.data(), threads);
                for (int c = 0; c < D; ++c) x[c] += h[c];
                layernorm_rows(x.data(), 1, D, L.ln3g.data(), L.ln3b.data(), 1e-5f, h.data());
                gemv(L.ff1, h.data(), tmp.data(), threads);
                for (int c = 0; c < FF; ++c) tmp[c] = tmp[c] > 0.f ? tmp[c] : 0.f;
                gemv(L.ff2, tmp.data(), h.data(), threads);
                for (int c = 0; c < D; ++c) x[c] += h[c];
            }
            layernorm_rows(x.data(), 1, D, dng.data(), dnb.data(), 1e-5f, acc.data());
            if (t_state_dump) t_state_dump->insert(t_state_dump->end(), acc.begin(), acc.end());   // debug only
            std::array<int64_t, NK> row{};
            for (int k = 0; k < NK; ++k) {
                int64_t a;
                if (k >= 2 && k <= 8 && row[VOICED] == 0) {
                    a = k >= 4 ? PITCH_NONE : 0;
                } else {
                    gemv(h1[k], acc.data(), hid.data(), 1);
                    for (int c = 0; c < HID; ++c) hid[c] = 0.5f * hid[c] * (1.0f + std::erf(hid[c] * 0.70710678118654752f));
                    const int C = h2[k].out;
                    gemv(h2[k], hid.data(), logits.data(), 1);
                    int64_t c = sample_one(logits.data(), C, head_temp[k] >= 0 ? head_temp[k] : temp, head_top_p[k], rng);
                    if (k == 4) a = std::clamp<int64_t>(prev_p5 + c - D_P, 0, N_ST - 1);
                    else if (k >= 5 && k <= 8) a = std::clamp<int64_t>(row[k - 1] + c - D_P, 0, N_ST - 1);
                    else if (k == 9) a = std::clamp<int64_t>(prev_e3 + c - D_E, 0, N_E - 1);
                    else if (k >= 10 && k <= 11) a = std::clamp<int64_t>(row[k - 1] + c - D_E, 0, N_E - 1);
                    else a = c;
                }
                if (k == BREATH_NEXT) {
                    const bool pause = std::find(pause_ids.begin(), pause_ids.end(), tk) != pause_ids.end();
                    if (!pause || tk == breath_id || queue.empty()) a = 0;
                }
                row[k] = a;
                const float* e = code_emb[k].data() + (size_t)a * D;
                for (int c2 = 0; c2 < D; ++c2) acc[c2] += e[c2];
            }
            rows.push_back(row);
            if (t_rows_dump) for (int k = 0; k < NK; ++k) t_rows_dump->push_back((float)row[k]);   // debug only
            for (int c = 0; c < D; ++c) {
                float s = code_emb[0][(size_t)row[0] * D + c];
                for (int k = 1; k < NK; ++k) s += code_emb[k][(size_t)row[k] * D + c];
                prevc[c] = s;
            }
            if (row[VOICED] == 1) prev_p5 = row[8];
            prev_e3 = row[11];
            if (row[BREATH_NEXT] == 1) queue.emplace_front(breath_id, i);
        }
        codes.resize(rows.size());
        for (size_t r = 0; r < rows.size(); ++r) {
            codes[r][0] = (int)rows[r][0];
            for (int c = 2; c < 12; ++c) codes[r][c - 1] = (int)rows[r][c];
            codes[r][11] = (int)rows[r][BREATH_NEXT];
        }
    }
};

// ------------------------------------------------------------------ 4. decode() (numpy semantics, double)
double np_interp1(double x, const std::vector<double>& xp, const std::vector<double>& fp) {
    const size_t n = xp.size();
    if (x < xp[0]) return fp[0];
    if (x >= xp[n - 1]) return fp[n - 1];
    size_t j = 0;
    while (j + 1 < n && !(x < xp[j + 1])) ++j;
    if (x == xp[j]) return fp[j];
    const double slope = (fp[j + 1] - fp[j]) / (xp[j + 1] - xp[j]);
    return slope * (x - xp[j]) + fp[j];
}
std::vector<double> interp_points(const std::vector<double>& pts, int n) {
    const int k = (int)pts.size();
    std::vector<double> pos(k), out(n);
    for (int i = 0; i < k; ++i) pos[i] = ((double)i + 0.5) / k * n - 0.5;
    for (int i = 0; i < n; ++i) out[i] = np_interp1((double)i, pos, pts);
    return out;
}
void decode_codes(const std::vector<std::array<int, 12>>& codes, std::vector<int>& dur, std::vector<float>& f0,
                  std::vector<float>& en) {
    const int Tn = (int)codes.size();
    dur.resize(Tn);
    long tot = 0;
    for (int t = 0; t < Tn; ++t) { dur[t] = codes[t][0]; tot += dur[t]; }
    const int n = 2 * (int)tot;
    f0.assign(n, 0.f);
    en.assign(n, 0.f);
    int s = 0;
    for (int t = 0; t < Tn; ++t) {
        const int d = dur[t];
        if (d == 0) continue;
        const int a = 2 * s, b = 2 * (s + d);
        s += d;
        std::vector<double> ep(3);
        for (int j = 0; j < 3; ++j) ep[j] = -6.0 + 0.25 * (double)codes[t][8 + j];
        auto e = interp_points(ep, b - a);
        for (int i = 0; i < b - a; ++i) en[a + i] = (float)e[i];
        bool none = false;
        for (int j = 0; j < 5; ++j) none |= codes[t][3 + j] == PITCH_NONE;
        if (none) continue;
        const int v0 = a + std::min(codes[t][1], b - a), v1 = b - std::min(codes[t][2], b - a);
        if (v1 > v0) {
            std::vector<double> pp(5);
            for (int j = 0; j < 5; ++j) pp[j] = -10.0 + 0.5 * (double)codes[t][3 + j];
            auto st = interp_points(pp, v1 - v0);
            for (int i = 0; i < v1 - v0; ++i) f0[v0 + i] = (float)(100.0 * std::pow(2.0, st[i] / 12.0));
        }
    }
}

// ------------------------------------------------------------------ 5. Kokoro text encoder
struct TextEnc {
    PL conv[3];
    std::vector<float> g[3], be[3], emb;
    PL ih[2];
    std::vector<float> whh[2], bhh[2];
    void init(Store& st, size_t* bytes) {
        for (int i = 0; i < 3; ++i) {
            const std::string p = "te.cnn." + std::to_string(i) + ".";
            conv[i] = make_pl(st, p + "w", p + "b", bytes);   // [512, 512*5] = (in, k) per out: im2col column i*5+k
            g[i] = Wcopy(st, p + "g");
            be[i] = Wcopy(st, p + "beta");
        }
        const char* sfx[2] = {"", "_reverse"};
        for (int d = 0; d < 2; ++d) {
            const std::string s = sfx[d];
            ih[d] = make_pl(st, "te.lstm.weight_ih_l0" + s, "te.lstm.bias_ih_l0" + s, bytes);
            whh[d] = Wcopy(st, "te.lstm.weight_hh_l0" + s);
            bhh[d] = Wcopy(st, "te.lstm.bias_hh_l0" + s);
            *bytes += whh[d].size() * 4;
        }
        emb = Wcopy(st, "te.emb");
        *bytes += emb.size() * 4;
    }
    void release() { for (auto& p : conv) free_pl(p); for (auto& p : ih) free_pl(p); }
    static float sigm(float x) { return 1.0f / (1.0f + std::exp(-x)); }
    std::vector<float> run(const std::vector<int>& ids) const {   // ids -> [N, 512]
        const int N = (int)ids.size(), C = 512;
        std::vector<float> x((size_t)N * C), col((size_t)N * C * 5), y((size_t)N * C);
        for (int t = 0; t < N; ++t) std::memcpy(&x[(size_t)t * C], &emb[(size_t)ids[t] * C], C * 4);
        for (int l = 0; l < 3; ++l) {
            for (int t = 0; t < N; ++t)
                for (int i = 0; i < C; ++i)
                    for (int k = 0; k < 5; ++k) {
                        const int tt = t + k - 2;
                        col[(size_t)t * C * 5 + (size_t)i * 5 + k] = (tt >= 0 && tt < N) ? x[(size_t)tt * C + i] : 0.f;
                    }
            linear(col.data(), N, conv[l], y.data());
            layernorm_rows(y.data(), N, C, g[l].data(), be[l].data(), 1e-5f);
            for (size_t i = 0; i < y.size(); ++i) x[i] = y[i] >= 0.f ? y[i] : 0.2f * y[i];
        }
        std::vector<float> out((size_t)N * C), pre[2];
        for (int d = 0; d < 2; ++d) {
            pre[d].resize((size_t)N * 1024);
            linear(x.data(), N, ih[d], pre[d].data());
        }
        // the two directions are independent: two threads of the request's team (same team size as every other
        // region of the request; see gemv)
#pragma omp parallel for schedule(static) if (omp_get_max_threads() > 1)
        for (int d = 0; d < 2; ++d) {
            std::vector<float> gates(1024), hcur(256, 0.f), c(256, 0.f);
            for (int s = 0; s < N; ++s) {
                const int t = d == 0 ? s : N - 1 - s;
                for (int o = 0; o < 1024; ++o)
                    gates[o] = pre[d][(size_t)t * 1024 + o] + (dot_f32(&whh[d][(size_t)o * 256], hcur.data(), 256) + bhh[d][o]);
                for (int j = 0; j < 256; ++j) {
                    const float ig = sigm(gates[j]), fg = sigm(gates[256 + j]), gg = std::tanh(gates[512 + j]),
                                og = sigm(gates[768 + j]);
                    c[j] = fg * c[j] + ig * gg;
                    hcur[j] = og * std::tanh(c[j]);
                }
                std::memcpy(&out[(size_t)t * C + d * 256], hcur.data(), 256 * 4);
            }
        }
        return out;
    }
};

// ------------------------------------------------------------------ 6. SineGen + STFT (torch CPU op order)
struct Source {
    std::vector<float> lw;
    float lb = 0.f;
    double cs[11][20], sn[11][20], win[20];
    void init(Store& st) {
        lw = Wcopy(st, "src.l_linear.w");
        lb = Wf(st, "src.l_linear.b")[0];
        for (int n = 0; n < 20; ++n) win[n] = (float)(0.5 - 0.5 * std::cos(2.0 * kPi * n / 20));
        for (int k = 0; k <= 10; ++k)
            for (int n = 0; n < 20; ++n) { cs[k][n] = std::cos(2.0 * kPi * k * n / 20); sn[k][n] = -std::sin(2.0 * kPi * k * n / 20); }
    }
    // f0: [2T] (Hz, after pitch shift); returns har [F, 22] time-major (mag 0..10, phase 11..21)
    std::vector<float> run(const std::vector<float>& f0, TorchCPURng& rng, int& Fout) const {
        const int T2 = (int)f0.size(), L = T2 * 300, H = 9;
        const float sc = (float)(1.0 / 300.0);   // nn.Upsample(scale_factor=300, nearest): src = min(floor(dst * float(1/300)), in-1)
        std::vector<float> f0u(L);
        for (int t = 0; t < L; ++t) {
            int64_t s = (int64_t)std::floor((float)t * sc);
            f0u[t] = f0[std::min<int64_t>(s, T2 - 1)];
        }
        std::vector<float> rad((size_t)L * H);   // rad = (fn / 24000) % 1, fn = f0u * (h+1)
        for (int t = 0; t < L; ++t)
            for (int h = 0; h < H; ++h) {
                const float fn = f0u[t] * (float)(h + 1);
                const float r = fn / 24000.0f;
                float m = std::fmod(r, 1.0f);
                if (m != 0.f && m < 0.f) m += 1.0f;
                rad[(size_t)t * H + h] = m;
            }
        float rand_ini[9];
        for (int h = 0; h < H; ++h) rand_ini[h] = rng.uniform_f();
        rand_ini[0] = 0.f;
        for (int h = 0; h < H; ++h) rad[h] = rad[h] + rand_ini[h];
        std::vector<float> phase((size_t)T2 * H);   // linear downsample by 300, cumsum (double on CPU), *2pi
        for (int h = 0; h < H; ++h) {
            double cum = 0;
            for (int j = 0; j < T2; ++j) {
                const float src = std::max(300.0f * ((float)j + 0.5f) - 0.5f, 0.0f);
                int64_t i0 = std::min<int64_t>((int64_t)std::floor(src), L - 1);
                const float l1 = std::min(std::max(src - (float)i0, 0.f), 1.f), l0 = 1.0f - l1;
                const int64_t i1 = i0 + (i0 < L - 1 ? 1 : 0);
                const float v = rad[(size_t)i0 * H + h] * l0 + rad[(size_t)i1 * H + h] * l1;
                cum += (double)v;
                phase[(size_t)j * H + h] = ((float)cum * 2.0f) * (float)kPi;
            }
        }
        std::vector<float> sw((size_t)L * H);   // (phase * 300) linear upsample x300, sin
        {
            const float rs = (float)(1.0 / 300.0);
#pragma omp parallel for schedule(static)
            for (int t = 0; t < L; ++t) {
                const float src = std::max(rs * ((float)t + 0.5f) - 0.5f, 0.0f);
                const int64_t i0 = std::min<int64_t>((int64_t)std::floor(src), T2 - 1);
                const float l1 = std::min(std::max(src - (float)i0, 0.f), 1.f), l0 = 1.0f - l1;
                const int64_t i1 = i0 + (i0 < T2 - 1 ? 1 : 0);
                for (int h = 0; h < H; ++h) {
                    const float a = phase[(size_t)i0 * H + h] * 300.0f, b = phase[(size_t)i1 * H + h] * 300.0f;
                    // torch's AVX2 linear-interpolation kernel is FMA-contracted: fma(t0, w0, t1*w1) (100% bit-identical)
                    const float p = std::fma(a, l0, b * l1);
                    // torch.sin (SLEEF u10) is correctly rounded on ~98% of these arguments: sin in double, rounded once
                    sw[(size_t)t * H + h] = (float)std::sin((double)p) * 0.1f;
                }
            }
        }
        // noise: randn_like(sine_waves) on a non-contiguous (transposed) tensor -> torch's serial path: one
        // normal_distribution<double> per element in memory order (harmonic-major), Box-Muller on two 53-bit uniforms,
        // the sin half cached for the next element. Raw mt19937 words drawn sequentially, transforms in parallel.
        const size_t sz = (size_t)L * H, npair = (sz + 1) / 2;
        std::vector<uint32_t> raw(npair * 4);
        for (auto& r : raw) r = rng.random();
        std::vector<float> nz(sz);   // logical [t][h]
#pragma omp parallel for schedule(static)
        for (int64_t pi = 0; pi < (int64_t)npair; ++pi) {
            const uint32_t* q = &raw[(size_t)pi * 4];
            const uint64_t r1 = ((uint64_t)q[0] << 32) | q[1], r2 = ((uint64_t)q[2] << 32) | q[3];
            const double u1 = (double)(r1 & ((1ULL << 53) - 1)) * 0x1.0p-53, u2 = (double)(r2 & ((1ULL << 53) - 1)) * 0x1.0p-53;
            const double rr = std::sqrt(-2.0 * std::log1p(-u2)), th = 2.0 * kPi * u1;
            const size_t m0 = (size_t)pi * 2, m1 = m0 + 1;   // memory index m = h * L + t
            nz[(m0 % L) * H + m0 / L] = (float)(rr * std::cos(th));
            if (m1 < sz) nz[(m1 % L) * H + m1 / L] = (float)(rr * std::sin(th));
        }
        std::vector<float> x(L);
#pragma omp parallel for schedule(static)
        for (int t = 0; t < L; ++t) {
            const float uv = f0u[t] > 10.0f ? 1.0f : 0.0f;
            const float na = uv * 0.003f + ((1.0f - uv) * 0.1f) / 3.0f;
            float s = 0.f;
            for (int h = 0; h < H; ++h) {
                const float v = sw[(size_t)t * H + h] * uv + na * nz[(size_t)t * H + h];
                s += lw[h] * v;
            }
            x[t] = std::tanh(s + lb);
        }
        // torch.stft(n_fft 20, hop 5, hann periodic, center, reflect pad), abs + angle
        const int NF = 20, HOP = 5, PAD = 10, F = L / HOP + 1;
        std::vector<float> har((size_t)F * 22);
        Fout = F;
#pragma omp parallel for schedule(static)
        for (int f = 0; f < F; ++f) {
            double fr[20];
            for (int n = 0; n < NF; ++n) {
                int idx = f * HOP + n - PAD;
                if (idx < 0) idx = -idx;
                if (idx >= L) idx = 2 * (L - 1) - idx;
                fr[n] = (double)x[idx] * (double)(float)win[n];
            }
            for (int k = 0; k <= 10; ++k) {
                double re = 0, im = 0;
                for (int n = 0; n < NF; ++n) { re += fr[n] * cs[k][n]; im += fr[n] * sn[k][n]; }
                // a real FFT returns exactly +0 imaginary parts for the DC and Nyquist bins (phase +pi, not -pi).
                // Frame 0 is centred on sample 0 with reflect padding, so frame and periodic Hann window are both
                // symmetric about n = 10 and every bin is real in exact arithmetic: its computed imaginary part is
                // rounding noise whose sign is FFT-implementation dependent (torch/MKL: 57% >= +0, numpy pocketfft and
                // a direct DFT ~50%), and angle() turns that sign into +-pi. We take the exact value (+0 -> phase 0 or
                // +pi, independent of ISA and summation order). Measured: reference(MKL) vs reference(numpy FFT) =
                // min 68 dB SNR / 141 LSB on quality-en-v1, i.e. the reference's own floor for this op.
                const float rf = (float)re, imf = (k == 0 || k == 10 || f == 0) ? 0.0f : (float)im;
                har[(size_t)f * 22 + k] = std::hypot(rf, imf);
                har[(size_t)f * 22 + 11 + k] = std::atan2(imf, rf);
            }
        }
        return har;
    }
};

inline double now_s() {
    return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count();
}

}  // namespace

// Debug only (parity tools): MITHI_DUMP_DIR=<dir> writes every piece's decoder inputs and output as raw f32 files
// <dir>/<n>.{asr,f0,en,style,har,audio}.f32, n = process-wide piece counter. Never set in serving.
static void dump_f32(const char* dir, long n, const char* what, const float* p, size_t cnt) {
    const std::string path = std::string(dir) + "/" + std::to_string(n) + "." + what + ".f32";
    if (FILE* f = std::fopen(path.c_str(), "wb")) { std::fwrite(p, 4, cnt, f); std::fclose(f); }
}

void bind_team(const std::vector<int>& cpus) {
    if (cpus.empty()) return;
    const int team = (int)cpus.size();
    omp_set_num_threads(team);
#if defined(__linux__)
#pragma omp parallel num_threads(team)
    {
        cpu_set_t set;
        CPU_ZERO(&set);
        CPU_SET(cpus[omp_get_thread_num()], &set);
        sched_setaffinity(0, sizeof(set), &set);
    }
#endif
}

struct Model::Impl {
    Bert bert;
    WriterEnc wenc;
    WriterDec wdec;
    TextEnc tenc;
    Source src;
    std::vector<std::vector<float>> packs;   // per voice [rows, width]
    std::vector<int> pack_rows, pack_w;
    std::vector<int> pause_ids;
    int breath_id = 7;
    std::string arch_path, weights_path;
    std::unique_ptr<GgufPack> gguf;  // set for a GGUF pack: the decoder weights come from it too
    ~Impl() { bert.release(); wenc.release(); wdec.release(); tenc.release(); }
};

Model::~Model() = default;

std::unique_ptr<Model> Model::load(const std::string& dir, std::string* err) {
    try {
        std::unique_ptr<Model> m(new Model());
        m->pack_dir_ = dir;
        std::ifstream mf(dir + "/manifest.json");
        if (!mf) throw std::runtime_error("missing " + dir + "/manifest.json");
        nlohmann::json man = nlohmann::json::parse(mf);
        m->manifest_ = man.dump();
        m->voices_ = man.at("voices").get<std::vector<std::string>>();
        m->langs_ = man.at("languages").get<std::vector<std::string>>();
        m->writer_langs_ = man.at("writer_langs").get<std::vector<std::string>>();
        const auto& s = man.at("settings");
        m->defaults_.writer_temp = s.value("writer_temp", 0.7f);
        m->defaults_.top_p = s.value("writer_top_p", 1.0f);
        m->defaults_.voicing_temp = s.value("voicing_temp", 0.0f);
        m->defaults_.edge_max = s.value("edge_max", 2);
        m->defaults_.pitch_shift = s.value("pitch_shift", 0.6);
        m->defaults_.max_phonemes = s.value("max_phonemes_per_piece", 400);
        m->defaults_.seed = s.value("seed", 0);
        auto impl = std::make_unique<Impl>();
        impl->pause_ids = man.at("pause_ids").get<std::vector<int>>();
        impl->breath_id = man.value("breath_id", 7);
        impl->arch_path = dir + "/mithi_decoder_fp32_arch.json";
        Store st;
        const std::string gguf = dir + "/mithi-v1-flash-cpu.gguf";
        if (std::ifstream(gguf, std::ios::binary).good()) {  // the published pack; local conversions write .bin/.msw
            impl->gguf = std::make_unique<GgufPack>(gguf);
            impl->weights_path = gguf;
            load_gguf_small(*impl->gguf, st);
        } else {
            impl->weights_path = dir + "/mithi_decoder_fp32.bin";
            load_msw(dir + "/mithi_small.msw", st);
        }
        size_t bytes = 0;
        impl->bert.init(st, &bytes);
        impl->wenc.init(st, &bytes);
        impl->wdec.init(st, &bytes);
        impl->tenc.init(st, &bytes);
        impl->src.init(st);
        for (const auto& v : m->voices_) {
            Ten& t = W(st, "pack." + v);
            impl->pack_rows.push_back(t.dims[0]);
            impl->pack_w.push_back((int)(t.n / (size_t)t.dims[0]));
            impl->packs.push_back(Wcopy(st, "pack." + v));
            bytes += impl->packs.back().size() * 4;
        }
        m->weight_bytes_ = bytes;
        m->impl_ = std::move(impl);
        return m;
    } catch (const std::exception& e) {
        if (err) *err = e.what();
        return nullptr;
    }
}

std::unique_ptr<InferenceModel> Model::new_decoder() const {
    // A GGUF pack hands tts08 each "decoder/" tensor as it loads; the file path is only the source's key.
    struct Source {
        std::string key;
        ~Source() {
            if (!key.empty()) set_weight_source(key, {});
        }
    } source;
    if (GgufPack* pack = impl_->gguf.get()) {
        source.key = impl_->weights_path;
        set_weight_source(source.key, [pack](const std::string& name, std::vector<int32_t>& shape,
                                             std::vector<uint8_t>& bytes) {
            const auto it = pack->table.tensors.find("decoder/" + name);
            if (it == pack->table.tensors.end()) return false;
            shape.assign(it->second.shape.begin(), it->second.shape.end());
            bytes.resize(it->second.nbytes);
            pack->read(it->second, bytes.data());
            return true;
        }, [pack](const std::string& name, std::vector<int32_t>& shape, const uint8_t*& bytes, size_t& n) {
            const auto it = pack->table.tensors.find("decoder/" + name);
            if (it == pack->table.tensors.end() || !pack->view(it->second, bytes, n)) return false;
            shape.assign(it->second.shape.begin(), it->second.shape.end());
            return true;
        });
    }
    auto model = std::make_unique<InferenceModel>(impl_->arch_path, impl_->weights_path, InferenceMemoryMode::Latency);
    if (impl_->gguf) impl_->gguf->drop_pages();  // the layers hold their own copies now
    return model;
}

int Model::voice_index(const std::string& v) const {
    for (size_t i = 0; i < voices_.size(); ++i) if (voices_[i] == v) return (int)i;
    return -1;
}
int Model::writer_lang_index(const std::string& l) const {
    for (size_t i = 0; i < writer_langs_.size(); ++i) if (writer_langs_[i] == l) return (int)i;
    return -1;
}
bool Model::has_language(const std::string& l) const {
    return std::find(langs_.begin(), langs_.end(), l) != langs_.end();
}

std::vector<float> Model::synth_piece(const Piece& e, int spk, int lang, int voice_idx, const Settings& s, uint64_t seed,
                                      const std::vector<int>& cpus, InferenceModel& dec, PieceTiming* tm,
                                      PieceTrace* trace, const std::atomic<bool>* cancel) const {
    const Impl& I = *impl_;
    auto check = [&] { if (cancel && cancel->load(std::memory_order_relaxed)) throw Cancelled{}; };
    const int threads = std::max(1, (int)cpus.size());
    bind_team(cpus);   // every piece starts with the request's team pinned one thread per claimed CPU
    double ts[7];
    ts[0] = now_s();
    if (e.ids.size() < 2) throw std::runtime_error("empty phoneme sequence");
    // torch.manual_seed(seed) at the start of synth_sentence (tts.py:70): one generator stream per piece
    TorchCPURng rng(seed);
    // 1. IndicBERT word vectors (mean of each word's piece states)
    std::vector<float> wv;
    if (e.has_words && e.n_words > 0) {
        auto hs = I.bert.run(e.sp_ids);
        wv.assign((size_t)e.n_words * 768, 0.f);
        std::vector<float> cnt(e.n_words, 0.f);
        for (size_t t = 0; t < e.sp_owner.size(); ++t) {
            const int w = e.sp_owner[t];
            if (w < 0 || w >= e.n_words) continue;
            for (int c = 0; c < 768; ++c) wv[(size_t)w * 768 + c] += hs[t * 768 + c];
            cnt[w] += 1.f;
        }
        for (int w = 0; w < e.n_words; ++w)
            for (int c = 0; c < 768; ++c) wv[(size_t)w * 768 + c] /= std::max(cnt[w], 1.f);
    }
    ts[1] = now_s();
    // 2. writer.read
    auto H = I.wenc.run(e.ids, e.tok_word, e.has_words != 0, wv, spk, lang);
    ts[2] = now_s();
    // 3. writer decode
    std::array<float, NK> ht, tp;
    for (int k = 0; k < NK; ++k) { ht[k] = (k >= 1 && k <= 3) ? s.voicing_temp : -1.f; tp[k] = k == 12 ? 1.0f : s.top_p; }
    std::vector<int> dec_ids;
    std::vector<std::array<int, 12>> codes;
    const char* dump_dir = std::getenv("MITHI_DUMP_DIR");
    std::vector<float> logit_dump;
    std::vector<int> logit_lens;
    std::vector<float> state_dump;
    std::vector<float> rows_dump, pick_dump;
    if (dump_dir) {
        t_logit_dump = &logit_dump; t_logit_lens = &logit_lens; t_state_dump = &state_dump; t_rows_dump = &rows_dump;
        t_pick_dump = &pick_dump;
    }
    I.wdec.sample(H, (int)e.ids.size(), e.ids, I.pause_ids, I.breath_id, s.writer_temp, ht, tp, threads, rng, dec_ids,
                  codes);
    t_logit_dump = nullptr;
    t_logit_lens = nullptr;
    t_state_dump = nullptr;
    t_rows_dump = nullptr;
    t_pick_dump = nullptr;
    ts[3] = now_s();
    check();
    // 4. decode(): edge clamp first (tts.py:80), then pitch shift in float32 (np.float32(2 ** (shift / 12)))
    codes.front()[0] = std::min(codes.front()[0], s.edge_max);
    codes.back()[0] = std::min(codes.back()[0], s.edge_max);
    if (trace) { trace->dec_ids = dec_ids; trace->codes = codes; }
    std::vector<int> dur;
    std::vector<float> f0, en;
    decode_codes(codes, dur, f0, en);
    const float ps = (float)std::pow(2.0, s.pitch_shift / 12.0);
    for (float& v : f0) v = v * ps;
    // 5. text encoder + frame gather (h @ aln with a 0/1 alignment = row copies)
    auto te = I.tenc.run(dec_ids);
    int T = 0;
    for (int d : dur) T += d;
    if (T <= 0) throw std::runtime_error("writer produced zero frames");
    std::vector<float> asr((size_t)T * 512);
    for (int i = 0, t = 0; i < (int)dur.size(); ++i)
        for (int r = 0; r < dur[i]; ++r, ++t) std::memcpy(&asr[(size_t)t * 512], &te[(size_t)i * 512], 512 * 4);
    ts[4] = now_s();
    check();
    // 6. source. Re-pin first (cheap: one empty region): any thread libgomp had to re-create since the last bind
    // inherited the master's single-CPU mask.
    bind_team(cpus);
    int F = 0;
    auto har = I.src.run(f0, rng, F);
    ts[5] = now_s();
    check();
    // 7. decoder graph; style = voice pack row min(len(ps), rows) - 1 (Python index: -1 = last row)
    const int rows = I.pack_rows[voice_idx], pw = I.pack_w[voice_idx];
    int row = std::min(e.n_ps, rows) - 1;
    if (row < 0) row += rows;
    std::vector<float> style(I.packs[voice_idx].begin() + (size_t)row * pw, I.packs[voice_idx].begin() + (size_t)row * pw + 128);
    std::unordered_map<std::string, ModelIOTensor> in;
    in["asr"] = ModelIOTensor(asr.data(), {T, 512});
    in["f0"] = ModelIOTensor(f0.data(), {2 * T, 1});
    in["n"] = ModelIOTensor(en.data(), {2 * T, 1});
    in["style_dec"] = ModelIOTensor(style.data(), std::vector<int>{1, 1, 128});
    in["har"] = ModelIOTensor(har.data(), {F, 22});
    bind_team(cpus);
    auto o = dec.forward(in);
    const ModelIOTensor& a = o.at("t_audio");
    std::vector<float> audio(a.begin(), a.end());
    if (const char* dd = std::getenv("MITHI_DUMP_DIR")) {
        static std::atomic<long> counter{0};
        const long n = counter++;
        dump_f32(dd, n, "asr", asr.data(), asr.size());
        dump_f32(dd, n, "f0", f0.data(), f0.size());
        dump_f32(dd, n, "en", en.data(), en.size());
        dump_f32(dd, n, "style", style.data(), style.size());
        dump_f32(dd, n, "har", har.data(), har.size());
        dump_f32(dd, n, "audio", audio.data(), audio.size());
        dump_f32(dd, n, "logits", logit_dump.data(), logit_dump.size());
        std::vector<float> lens(logit_lens.begin(), logit_lens.end());
        dump_f32(dd, n, "loglens", lens.data(), lens.size());
        dump_f32(dd, n, "state", state_dump.data(), state_dump.size());
        dump_f32(dd, n, "rows", rows_dump.data(), rows_dump.size());
        dump_f32(dd, n, "picks", pick_dump.data(), pick_dump.size());
    }
    ts[6] = now_s();
    if (tm) {
        tm->bert += ts[1] - ts[0]; tm->read += ts[2] - ts[1]; tm->writer += ts[3] - ts[2];
        tm->textenc += ts[4] - ts[3]; tm->source += ts[5] - ts[4]; tm->decoder += ts[6] - ts[5];
        tm->n_dec += (int)dec_ids.size();
    }
    return audio;
}

}  // namespace mithi

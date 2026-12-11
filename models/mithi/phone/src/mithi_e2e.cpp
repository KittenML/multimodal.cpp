// mithi_e2e.cpp - Multimodal.cpp Mithi v1 Flash, native model pipeline for phones (Android arm64 NEON; also builds on x86).
//
// From front-end products (phoneme ids, word groups, SentencePiece ids; tools/export_e2e.py writes fe.txt) to 24 kHz
// audio, every model stage native, fp32 arithmetic (X tier):
//   1. IndicBERT (ALBERT, 12 shared layers, exact-erf GELU)  -> word vectors (mean of pieces)  [indic_encoder.py:42-52]
//   2. writer.read: token+word+speaker+language embeddings, depthwise k7 position conv, 4 pre-norm encoder layers
//                                                                                                [prosody.py:98-103]
//   3. writer decode: KV-cached 4-layer decoder, 13 depth heads, torch-CPU sampler replayed exactly (mt19937 stream,
//      exponential via random64, multinomial = argmax(p/q))   (port of models/mithi/native/writer.cpp, NEON + AVX2)
//   4. decode(): codes -> durations, F0, energy (double, numpy.interp semantics)               [prosody.py:37-56]
//   5. Kokoro text encoder: embedding, 3 x (conv k5 + channel LayerNorm + LeakyReLU 0.2), BiLSTM 2x256; frame gather
//   6. SineGen + torch.stft: same op order as istftnet.py:148-158/185-205/313-319, torch's CPU RNG continued from the
//      writer (torch.rand(1,9) then randn_like, AVX2 normal_fill semantics)
//   7. decoder blocks + generator + iSTFT: tts08 graph (tools/export_mithi_decoder.py) on the tts08 NEON kernels
// GEMMs of stages 1, 2, 5 use the tts08 fp32 SGEMM (pack_weights_f32 / sgemm_f32); stage 3 uses bf16-stored
// weights (exact: the checkpoint is bf16) widened in registers.
//
// usage: mithi_e2e --msw mithi_small.msw --arch mithi_decoder_fp32_arch.json --weights mithi_decoder_fp32.bin
//                  --fixtures DIR [--threads N] [--cpus 6,7] [--voice charvi] [--first N] [--out DIR] [--dump]
#include <omp.h>

#include <array>
#include <deque>
#include <map>
#include <random>
#include <unordered_map>

#include "backend/cpu/ops_neon.hpp"
#include "backend/cpu/ops/work_split.hpp"
#include "bench_common.hpp"
#include "engine/model.hpp"

#if defined(__ARM_NEON)
#include <arm_neon.h>
#elif defined(__AVX2__)
#include <immintrin.h>
#endif

namespace {

// ------------------------------------------------------------------ weights (MSW1)
struct Ten { std::vector<int> dims; std::vector<float> f; std::vector<uint16_t> h; size_t n = 0; };
std::unordered_map<std::string, Ten> g_w;

void load_msw(const std::string& path) {
    FILE* f = std::fopen(path.c_str(), "rb");
    if (!f) throw std::runtime_error("cannot open " + path);
    char magic[4];
    uint32_t cnt;
    if (std::fread(magic, 1, 4, f) != 4 || std::memcmp(magic, "MSW1", 4) || std::fread(&cnt, 4, 1, f) != 1)
        throw std::runtime_error("bad msw");
    for (uint32_t i = 0; i < cnt; ++i) {
        uint16_t nl;
        uint8_t dt, nd;
        if (std::fread(&nl, 2, 1, f) != 1) throw std::runtime_error("msw truncated");
        std::string name(nl, '\0');
        if (std::fread(name.data(), 1, nl, f) != nl || std::fread(&dt, 1, 1, f) != 1 || std::fread(&nd, 1, 1, f) != 1)
            throw std::runtime_error("msw truncated");
        Ten t;
        t.dims.resize(nd);
        if (nd && std::fread(t.dims.data(), 4, nd, f) != nd) throw std::runtime_error("msw truncated");
        t.n = 1;
        for (int d : t.dims) t.n *= (size_t)d;
        if (dt == 1) {
            t.h.resize(t.n);
            if (std::fread(t.h.data(), 2, t.n, f) != t.n) throw std::runtime_error("msw truncated");
        } else {
            t.f.resize(t.n);
            if (std::fread(t.f.data(), 4, t.n, f) != t.n) throw std::runtime_error("msw truncated");
        }
        g_w[name] = std::move(t);
    }
    std::fclose(f);
}

inline float bf2f(uint16_t v) {
    uint32_t u = (uint32_t)v << 16;
    float x;
    std::memcpy(&x, &u, 4);
    return x;
}

Ten& W(const std::string& k) {
    auto it = g_w.find(k);
    if (it == g_w.end()) throw std::runtime_error("missing weight " + k);
    return it->second;
}
// fp32 view (widens a bf16 tensor once; exact)
const std::vector<float>& Wf(const std::string& k) {
    Ten& t = W(k);
    if (t.f.empty()) {
        t.f.resize(t.n);
        for (size_t i = 0; i < t.n; ++i) t.f[i] = bf2f(t.h[i]);
    }
    return t.f;
}

// ------------------------------------------------------------------ batched linear on the tts08 SGEMM
struct PL { float* packed = nullptr; std::vector<float> b; int N = 0, K = 0; };
PL make_pl(const std::string& w, const std::string& b) {
    PL p;
    const auto& wf = Wf(w);
    p.N = W(w).dims[0];
    p.K = (int)(W(w).n / (size_t)p.N);
    p.packed = pack_weights_f32(wf.data(), p.N, p.K);
    if (!b.empty()) p.b = Wf(b);
    else p.b.assign(p.N, 0.f);
    Ten& t = W(w);   // only the packed copy is used from here on: drop the file copy and the widened copy
    std::vector<float>().swap(t.f);
    std::vector<uint16_t>().swap(t.h);
    return p;
}
// Y[M,N] = X[M,K] W^T + b
void linear(const float* X, int M, const PL& p, float* Y) {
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

// full (unmasked) multi-head attention: Q,K,V [S, H*Dh] row-major with row stride ld; out [S, H*Dh]
void mha(const float* Q, const float* K, const float* V, int S, int H, int Dh, int ldq, int ldk, float* out) {
    const float scale = 1.0f / std::sqrt((float)Dh);
#pragma omp parallel for schedule(static)
    for (int hs = 0; hs < H * S; ++hs) {
        const int h = hs / S, i = hs % S;
        std::vector<float> s(S);
        const float* q = Q + (size_t)i * ldq + h * Dh;
        float mx = -INFINITY;
        for (int j = 0; j < S; ++j) {
            const float* k = K + (size_t)j * ldk + h * Dh;
            float a = 0.f;
            for (int d = 0; d < Dh; ++d) a += q[d] * k[d];
            s[j] = a * scale;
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

// ------------------------------------------------------------------ 1. IndicBERT
struct Bert {
    PL map, q, k, v, o, ffn, ffo;
    void init() {
        map = make_pl("bert.map.w", "bert.map.b");
        q = make_pl("bert.q.w", "bert.q.b");
        k = make_pl("bert.k.w", "bert.k.b");
        v = make_pl("bert.v.w", "bert.v.b");
        o = make_pl("bert.o.w", "bert.o.b");
        ffn = make_pl("bert.ffn.w", "bert.ffn.b");
        ffo = make_pl("bert.ffo.w", "bert.ffo.b");
    }
    // ids: old2new-remapped SentencePiece ids incl. CLS/SEP; returns last_hidden_state [S, 768]
    std::vector<float> run(const std::vector<int>& ids) {
        const int S = (int)ids.size(), E = 128, D = 768, F = 3072;
        Ten& word = W("bert.word");
        const auto& pos = Wf("bert.pos");
        const auto& typ = Wf("bert.type");
        std::vector<float> e((size_t)S * E);
        for (int t = 0; t < S; ++t)
            for (int c = 0; c < E; ++c) {
                const size_t wi = (size_t)ids[t] * E + c;
                const float wv = word.h.empty() ? word.f[wi] : bf2f(word.h[wi]);
                e[(size_t)t * E + c] = (wv + typ[c]) + pos[(size_t)t * E + c];   // inputs_embeds + token_type, + position
            }
        layernorm_rows(e.data(), S, E, Wf("bert.emb_ln.w").data(), Wf("bert.emb_ln.b").data(), 1e-12f);
        std::vector<float> x((size_t)S * D), qq((size_t)S * D), kk((size_t)S * D), vv((size_t)S * D), ctx((size_t)S * D),
            a((size_t)S * D), ff((size_t)S * F), y((size_t)S * D);
        linear(e.data(), S, map, x.data());
        const float *aw = Wf("bert.attn_ln.w").data(), *ab = Wf("bert.attn_ln.b").data();
        const float *fw = Wf("bert.full_ln.w").data(), *fb = Wf("bert.full_ln.b").data();
        for (int l = 0; l < 12; ++l) {
            linear(x.data(), S, q, qq.data());
            linear(x.data(), S, k, kk.data());
            linear(x.data(), S, v, vv.data());
            mha(qq.data(), kk.data(), vv.data(), S, 12, 64, D, D, ctx.data());
            linear(ctx.data(), S, o, a.data());
            for (size_t i = 0; i < a.size(); ++i) a[i] = x[i] + a[i];
            layernorm_rows(a.data(), S, D, aw, ab, 1e-12f);
            linear(a.data(), S, ffn, ff.data());
            for (float& z : ff) z = 0.5f * z * (1.0f + std::erf(z * 0.70710678118654752f));   // hidden_act "gelu" (erf)
            linear(ff.data(), S, ffo, y.data());
            for (size_t i = 0; i < y.size(); ++i) x[i] = y[i] + a[i];
            layernorm_rows(x.data(), S, D, fw, fb, 1e-12f);
        }
        return x;
    }
};

// ------------------------------------------------------------------ 2. writer.read (encoder)
struct WriterEnc {
    struct L { PL qkv, o, ff1, ff2; const float *n1w, *n1b, *n2w, *n2b; };
    std::vector<L> layers;
    PL word;
    void init() {
        word = make_pl("wr.word.w", "wr.word.b");
        for (int l = 0; l < 4; ++l) {
            std::string p = "wr.enc." + std::to_string(l) + ".";
            L x{make_pl(p + "qkv.w", p + "qkv.b"), make_pl(p + "o.w", p + "o.b"), make_pl(p + "ff1.w", p + "ff1.b"),
                make_pl(p + "ff2.w", p + "ff2.b"), Wf(p + "norm1.w").data(), Wf(p + "norm1.b").data(),
                Wf(p + "norm2.w").data(), Wf(p + "norm2.b").data()};
            layers.push_back(x);
        }
    }
    // word_vec: [n_words, 768] (or empty); tok_word: per token word index or -1
    std::vector<float> run(const std::vector<int>& ids, const std::vector<int>& tok_word, bool has_words,
                           const std::vector<float>& word_vec, int spk, int lang) {
        const int N = (int)ids.size(), D = 384;
        const auto& tok = Wf("wr.tok");
        const auto& no_word = Wf("wr.no_word");
        const auto& se = Wf("wr.spk");
        const auto& le = Wf("wr.lang");
        std::vector<float> wproj;
        int nw = has_words ? (int)(word_vec.size() / 768) : 0;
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
        // x = x + depthwise conv k7 (pad 3) of x
        const auto& pw = Wf("wr.enc_pos.w");
        const auto& pb = Wf("wr.enc_pos.b");
        std::vector<float> y((size_t)N * D);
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
        for (auto& L : layers) {
            layernorm_rows(x.data(), N, D, L.n1w, L.n1b, 1e-5f, h.data());
            linear(h.data(), N, L.qkv, qkv.data());
            mha(qkv.data(), qkv.data() + D, qkv.data() + 2 * D, N, 6, 64, 3 * D, 3 * D, ctx.data());
            linear(ctx.data(), N, L.o, h.data());
            for (size_t i = 0; i < x.size(); ++i) x[i] += h[i];
            layernorm_rows(x.data(), N, D, L.n2w, L.n2b, 1e-5f, h.data());
            linear(h.data(), N, L.ff1, ff.data());
            for (float& z : ff) z = z > 0.f ? z : 0.f;
            linear(ff.data(), N, L.ff2, h.data());
            for (size_t i = 0; i < x.size(); ++i) x[i] += h[i];
        }
        layernorm_rows(x.data(), N, D, Wf("wr.enc_norm.w").data(), Wf("wr.enc_norm.b").data(), 1e-5f);
        return x;
    }
};

// ------------------------------------------------------------------ torch CPU generator (mt19937)
struct TorchCPURng {
    std::mt19937 mt;
    explicit TorchCPURng(uint64_t seed) : mt((uint32_t)(seed & 0xffffffffu)) {}
    uint32_t random() { return mt(); }
    uint64_t random64() { uint64_t hi = mt(), lo = mt(); return (hi << 32) | lo; }
    float exponential() {   // at::exponential on CPU via a 53-bit double uniform (writer.cpp, measured bit-exact)
        const double u = (double)(random64() & ((1ULL << 53) - 1)) * 0x1.0p-53;
        return (float)(-std::log1p(-u));
    }
    float uniform_f() { return (float)(random() & ((1u << 24) - 1)) * (1.0f / 16777216.0f); }
};

// ------------------------------------------------------------------ 3. writer decode (port of native/writer.cpp)
constexpr int D = 384, NH = 6, DH = 64, FF = 1536, HID = 256, NK = 13;
constexpr int VOICED = 1, BREATH_NEXT = 12, PITCH_NONE = 81, D_P = 80, N_ST = 81, D_E = 64, N_E = 65;

struct Lin { std::vector<float> w, b; std::vector<uint16_t> wh; int out = 0, in = 0; };
Lin to_lin(const std::string& wn, const std::string& bn) {
    Lin l;
    Ten& t = W(wn);
    l.out = t.dims[0];
    l.in = (int)(t.n / (size_t)l.out);
    l.b = Wf(bn);
    if (!t.h.empty() && l.in % 8 == 0) l.wh = t.h;   // stored bf16 = exact
    else l.w = Wf(wn);
    return l;
}
Lin to_lin_f(const std::vector<float>& w, int out, int in, const std::vector<float>& b) {
    Lin l;
    l.out = out; l.in = in; l.b = b;
    bool exact = in % 8 == 0;
    for (size_t i = 0; exact && i < w.size(); ++i) { uint32_t u; std::memcpy(&u, &w[i], 4); exact = (u & 0xffffu) == 0; }
    if (exact) { l.wh.resize(w.size()); for (size_t i = 0; i < w.size(); ++i) { uint32_t u; std::memcpy(&u, &w[i], 4); l.wh[i] = (uint16_t)(u >> 16); } }
    else l.w = w;
    return l;
}

inline float dot_bf16(const uint16_t* w, const float* x, int in) {
    int i = 0;
    float s;
#if defined(__ARM_NEON)
    float32x4_t a0 = vdupq_n_f32(0), a1 = a0, a2 = a0, a3 = a0;
    for (; i + 16 <= in; i += 16) {
        const uint16x8_t w0 = vld1q_u16(w + i), w1 = vld1q_u16(w + i + 8);
        a0 = vfmaq_f32(a0, vreinterpretq_f32_u32(vshll_n_u16(vget_low_u16(w0), 16)), vld1q_f32(x + i));
        a1 = vfmaq_f32(a1, vreinterpretq_f32_u32(vshll_n_u16(vget_high_u16(w0), 16)), vld1q_f32(x + i + 4));
        a2 = vfmaq_f32(a2, vreinterpretq_f32_u32(vshll_n_u16(vget_low_u16(w1), 16)), vld1q_f32(x + i + 8));
        a3 = vfmaq_f32(a3, vreinterpretq_f32_u32(vshll_n_u16(vget_high_u16(w1), 16)), vld1q_f32(x + i + 12));
    }
    s = vaddvq_f32(vaddq_f32(vaddq_f32(a0, a1), vaddq_f32(a2, a3)));
#elif defined(__AVX2__)
    __m256 a0 = _mm256_setzero_ps(), a1 = a0;
    for (; i + 16 <= in; i += 16) {
        a0 = _mm256_fmadd_ps(_mm256_castsi256_ps(_mm256_slli_epi32(_mm256_cvtepu16_epi32(_mm_loadu_si128((const __m128i*)(w + i))), 16)), _mm256_loadu_ps(x + i), a0);
        a1 = _mm256_fmadd_ps(_mm256_castsi256_ps(_mm256_slli_epi32(_mm256_cvtepu16_epi32(_mm_loadu_si128((const __m128i*)(w + i + 8))), 16)), _mm256_loadu_ps(x + i + 8), a1);
    }
    __m256 v = _mm256_add_ps(a0, a1);
    __m128 lo = _mm_add_ps(_mm256_castps256_ps128(v), _mm256_extractf128_ps(v, 1));
    lo = _mm_hadd_ps(lo, lo); lo = _mm_hadd_ps(lo, lo);
    s = _mm_cvtss_f32(lo);
#else
    s = 0.f;
#endif
    for (; i < in; ++i) s += bf2f(w[i]) * x[i];
    return s;
}
inline float dot_f32(const float* w, const float* x, int in) {
    float s = 0.f;
    int i = 0;
#if defined(__ARM_NEON)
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
void gemv(const Lin& L, const float* x, float* y, int nth) {
    if (!L.wh.empty()) {
#pragma omp parallel for schedule(static) num_threads(nth) if (nth > 1)
        for (int o = 0; o < L.out; ++o) y[o] = dot_bf16(L.wh.data() + (size_t)o * L.in, x, L.in) + L.b[o];
    } else {
#pragma omp parallel for schedule(static) num_threads(nth) if (nth > 1)
        for (int o = 0; o < L.out; ++o) y[o] = dot_f32(L.w.data() + (size_t)o * L.in, x, L.in) + L.b[o];
    }
}
void attend(const float* q, const float* K, const float* V, int T, int ld, float* out) {
    std::vector<float> s(T);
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

struct WriterDec {
    struct Layer { const float *ln1g, *ln1b, *ln2g, *ln2b, *ln3g, *ln3b; Lin qkv, sa_out, ca_q, ca_out, ff1, ff2; PL ca_k, ca_v; };
    std::vector<Layer> layers;
    std::vector<Lin> h1, h2;
    std::vector<const float*> code_emb;
    const float *tok, *start, *dng, *dnb;
    void init() {
        tok = Wf("wr.tok").data();
        start = Wf("wr.start").data();
        dng = Wf("wr.dec_norm.w").data();
        dnb = Wf("wr.dec_norm.b").data();
        for (int l = 0; l < 4; ++l) {
            std::string p = "wr.dec." + std::to_string(l) + ".";
            Layer L{Wf(p + "norm1.w").data(), Wf(p + "norm1.b").data(), Wf(p + "norm2.w").data(), Wf(p + "norm2.b").data(),
                    Wf(p + "norm3.w").data(), Wf(p + "norm3.b").data(), to_lin(p + "qkv.w", p + "qkv.b"),
                    to_lin(p + "o.w", p + "o.b"), to_lin(p + "ca_q.w", p + "ca_q.b"), to_lin(p + "ca_o.w", p + "ca_o.b"),
                    to_lin(p + "ff1.w", p + "ff1.b"), to_lin(p + "ff2.w", p + "ff2.b"), make_pl(p + "ca_k.w", p + "ca_k.b"),
                    make_pl(p + "ca_v.w", p + "ca_v.b")};
            layers.push_back(std::move(L));
        }
        for (int k = 0; k < NK; ++k) {
            std::string p = "wr.depth." + std::to_string(k) + ".";
            h1.push_back(to_lin(p + "0.w", p + "0.b"));
            h2.push_back(to_lin(p + "2.w", p + "2.b"));
            code_emb.push_back(Wf("wr.code_emb." + std::to_string(k)).data());
        }
    }
    static int64_t sample_one(const float* logits, int C, float temp, float top_p, TorchCPURng& rng) {
        if (temp <= 0.f) {
            int best = 0;
            for (int i = 1; i < C; ++i) if (logits[i] > logits[best]) best = i;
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
        for (int j = 0; j < C; ++j) {
            const float q = rng.exponential();
            const float r = (sp[j] / ssum) / q;
            if (r > bestv) { bestv = r; best = j; }
        }
        return idx[best];
    }
    // H [S, D]; returns dec_ids and codes [N, 12] (P5 + breath_next layout); rng continues for the caller
    void sample(const std::vector<float>& H, int S, const std::vector<int>& enc_ids, const std::vector<int>& pause_ids,
                int breath_id, float temp, const std::array<float, NK>& head_temp, const std::array<float, NK>& head_top_p,
                int threads, TorchCPURng& rng, std::vector<int>& dec_ids, std::vector<std::array<int, 12>>& codes) {
        std::vector<std::vector<float>> ck(4), cv(4);
        for (int l = 0; l < 4; ++l) {
            ck[l].resize((size_t)S * D);
            cv[l].resize((size_t)S * D);
            linear(H.data(), S, layers[l].ca_k, ck[l].data());
            linear(H.data(), S, layers[l].ca_v, cv[l].data());
        }
        std::deque<std::pair<int, int>> queue;
        for (int i = 0; i < (int)enc_ids.size(); ++i) queue.emplace_back(enc_ids[i], i);
        std::vector<std::array<int64_t, NK>> rows;
        int64_t n_breath = 0, prev_p5 = 20, prev_e3 = 24;   // REF_P = round((0+10)/0.5), REF_E = round((0+6)/0.25)
        std::vector<std::vector<float>> Kc(4), Vc(4);
        std::vector<float> x(D), h(D), t(3 * D), att(D), tmp(FF), acc(D), hid(HID), logits(256), prevc(start, start + D);
        dec_ids.clear();
        while (!queue.empty()) {
            auto [tk, i] = queue.front();
            queue.pop_front();
            dec_ids.push_back(tk);
            const int T = (int)dec_ids.size();
            for (int c = 0; c < D; ++c) x[c] = (H[(size_t)i * D + c] + tok[(size_t)tk * D + c]) + prevc[c];
            for (int l = 0; l < 4; ++l) {
                Layer& L = layers[l];
                layernorm_rows(x.data(), 1, D, L.ln1g, L.ln1b, 1e-5f, h.data());
                gemv(L.qkv, h.data(), t.data(), threads);
                Kc[l].insert(Kc[l].end(), t.begin() + D, t.begin() + 2 * D);
                Vc[l].insert(Vc[l].end(), t.begin() + 2 * D, t.begin() + 3 * D);
                for (int hh = 0; hh < NH; ++hh)
                    attend(t.data() + hh * DH, Kc[l].data() + hh * DH, Vc[l].data() + hh * DH, T, D, att.data() + hh * DH);
                gemv(L.sa_out, att.data(), h.data(), threads);
                for (int c = 0; c < D; ++c) x[c] += h[c];
                layernorm_rows(x.data(), 1, D, L.ln2g, L.ln2b, 1e-5f, h.data());
                gemv(L.ca_q, h.data(), t.data(), threads);
                for (int hh = 0; hh < NH; ++hh)
                    attend(t.data() + hh * DH, ck[l].data() + hh * DH, cv[l].data() + hh * DH, S, D, att.data() + hh * DH);
                gemv(L.ca_out, att.data(), h.data(), threads);
                for (int c = 0; c < D; ++c) x[c] += h[c];
                layernorm_rows(x.data(), 1, D, L.ln3g, L.ln3b, 1e-5f, h.data());
                gemv(L.ff1, h.data(), tmp.data(), threads);
                for (int c = 0; c < FF; ++c) tmp[c] = tmp[c] > 0.f ? tmp[c] : 0.f;
                gemv(L.ff2, tmp.data(), h.data(), threads);
                for (int c = 0; c < D; ++c) x[c] += h[c];
            }
            layernorm_rows(x.data(), 1, D, dng, dnb, 1e-5f, acc.data());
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
                    bool pause = std::find(pause_ids.begin(), pause_ids.end(), tk) != pause_ids.end();
                    if (!pause || tk == breath_id || queue.empty()) a = 0;
                }
                row[k] = a;
                const float* e = code_emb[k] + (size_t)a * D;
                for (int c2 = 0; c2 < D; ++c2) acc[c2] += e[c2];
            }
            rows.push_back(row);
            for (int c = 0; c < D; ++c) {
                float s = code_emb[0][(size_t)row[0] * D + c];
                for (int k = 1; k < NK; ++k) s += code_emb[k][(size_t)row[k] * D + c];
                prevc[c] = s;
            }
            if (row[VOICED] == 1) prev_p5 = row[8];
            prev_e3 = row[11];
            if (row[BREATH_NEXT] == 1) { queue.emplace_front(breath_id, i); ++n_breath; }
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
    const float *g[3], *be[3];
    PL ih[2];
    std::vector<float> whh[2], bhh[2];
    void init() {
        for (int i = 0; i < 3; ++i) {
            const std::string p = "te.cnn." + std::to_string(i) + ".";
            conv[i] = make_pl(p + "w", p + "b");   // [512, 512*5] = (in, k) per out: im2col column i*5+k
            g[i] = Wf(p + "g").data();
            be[i] = Wf(p + "beta").data();
        }
        const char* sfx[2] = {"", "_reverse"};
        for (int d = 0; d < 2; ++d) {
            const std::string s = sfx[d];
            // fold b_hh into the input projection's bias? No: torch adds (W_ih x + b_ih) + (W_hh h + b_hh); keep both
            ih[d] = make_pl("te.lstm.weight_ih_l0" + s, "te.lstm.bias_ih_l0" + s);
            whh[d] = Wf("te.lstm.weight_hh_l0" + s);
            bhh[d] = Wf("te.lstm.bias_hh_l0" + s);
        }
    }
    static float sigm(float x) { return 1.0f / (1.0f + std::exp(-x)); }
    // ids -> [N, 512]
    std::vector<float> run(const std::vector<int>& ids) {
        const int N = (int)ids.size(), C = 512;
        const auto& emb = Wf("te.emb");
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
            layernorm_rows(y.data(), N, C, g[l], be[l], 1e-5f);
            for (size_t i = 0; i < y.size(); ++i) x[i] = y[i] >= 0.f ? y[i] : 0.2f * y[i];
        }
        std::vector<float> out((size_t)N * C), pre((size_t)N * 1024), gates(1024), hcur(256), c(256);
        for (int d = 0; d < 2; ++d) {
            linear(x.data(), N, ih[d], pre.data());
            std::fill(hcur.begin(), hcur.end(), 0.f);
            std::fill(c.begin(), c.end(), 0.f);
            for (int s = 0; s < N; ++s) {
                const int t = d == 0 ? s : N - 1 - s;
                for (int o = 0; o < 1024; ++o)
                    gates[o] = pre[(size_t)t * 1024 + o] + (dot_f32(&whh[d][(size_t)o * 256], hcur.data(), 256) + bhh[d][o]);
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
// f0: [2T] (Hz, after pitch shift); returns har [F, 22] time-major (mag 0..10, phase 11..21)
std::vector<float> har_source(const std::vector<float>& f0, TorchCPURng& rng, int& Fout) {
    const int T2 = (int)f0.size(), L = T2 * 300, H = 9;
    // nn.Upsample(scale_factor=300, nearest): src = min(floor(dst * float(1/300)), in-1)
    const float sc = (float)(1.0 / 300.0);
    std::vector<float> f0u(L);
    for (int t = 0; t < L; ++t) {
        int64_t s = (int64_t)std::floor((float)t * sc);
        f0u[t] = f0[std::min<int64_t>(s, T2 - 1)];
    }
    // rad = (fn / 24000) % 1, fn = f0u * (h+1)
    std::vector<float> rad((size_t)L * H);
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
    const bool dbg = std::getenv("MITHI_DEBUG") != nullptr;
    if (dbg) { std::fprintf(stderr, "rand_ini"); for (float v : rand_ini) std::fprintf(stderr, " %.9g", v); std::fprintf(stderr, "\n"); }
    // linear downsample by 300 (align_corners=False, scale given): src = 300*(j+0.5)-0.5 -> 0.5/0.5 weights
    std::vector<float> phase((size_t)T2 * H);
    for (int h = 0; h < H; ++h) {
        double cum = 0;
        for (int j = 0; j < T2; ++j) {
            const float src = std::max(300.0f * ((float)j + 0.5f) - 0.5f, 0.0f);
            int64_t i0 = std::min<int64_t>((int64_t)std::floor(src), L - 1);
            const float l1 = std::min(std::max(src - (float)i0, 0.f), 1.f), l0 = 1.0f - l1;
            const int64_t i1 = i0 + (i0 < L - 1 ? 1 : 0);
            const float v = rad[(size_t)i0 * H + h] * l0 + rad[(size_t)i1 * H + h] * l1;
            cum += (double)v;                            // CPU cumsum accumulates in double
            phase[(size_t)j * H + h] = ((float)cum * 2.0f) * (float)M_PI;
        }
    }
    if (const char* dp = std::getenv("MITHI_DUMP_PHASE")) mb::write_f32(dp, phase);
    // (phase * 300) linear upsample x300: real_scale = float(1/300)
    std::vector<float> sw((size_t)L * H);
    {
        const float rs = (float)(1.0 / 300.0);
        std::vector<int> i0v(L), i1v(L);
        std::vector<float> l0v(L), l1v(L);
        for (int t = 0; t < L; ++t) {
            const float src = std::max(rs * ((float)t + 0.5f) - 0.5f, 0.0f);
            int64_t i0 = std::min<int64_t>((int64_t)std::floor(src), T2 - 1);
            const float l1 = std::min(std::max(src - (float)i0, 0.f), 1.f);
            i0v[t] = (int)i0;
            i1v[t] = (int)(i0 + (i0 < T2 - 1 ? 1 : 0));
            l1v[t] = l1;
            l0v[t] = 1.0f - l1;
        }
#pragma omp parallel for schedule(static)
        for (int t = 0; t < L; ++t)
            for (int h = 0; h < H; ++h) {
                const float a = phase[(size_t)i0v[t] * H + h] * 300.0f, b = phase[(size_t)i1v[t] * H + h] * 300.0f;
                // torch's AVX2 linear-interpolation kernel is compiled with FMA contraction: t0*w0 + t1*w1 ==
                // fma(t0, w0, t1*w1) (MEASURED: 100% of elements bit-identical on a 7-s clip, 86% without the fma)
                const float p = std::fma(a, l0v[t], b * l1v[t]);
                // torch.sin (SLEEF u10) is correctly rounded on 98% of these arguments: sin in double, rounded once
                sw[(size_t)t * H + h] = (float)std::sin((double)p) * 0.1f;
            }
    }
    // noise: randn_like(sine_waves). sine_waves is a transposed view (strides [9L, 1, L]: sin/mul keep the
    // interpolate output's layout), so randn_like is NOT contiguous and torch takes the serial path: one
    // at::normal_distribution<double> per element in memory order (harmonic-major), Box-Muller on two 53-bit uniforms
    // (u1 -> angle, u2 -> radius via log1p(-u2)), the sin half cached in the generator for the next element.
    // The raw mt19937 stream is drawn sequentially (4 words per pair), the transforms run in parallel.
    const size_t sz = (size_t)L * H, npair = (sz + 1) / 2;
    std::vector<uint32_t> raw(npair * 4);
    for (auto& r : raw) r = rng.random();
    std::vector<float> nz(sz);   // logical [t][h]
#pragma omp parallel for schedule(static)
    for (int64_t pi = 0; pi < (int64_t)npair; ++pi) {
        const uint32_t* q = &raw[(size_t)pi * 4];
        const uint64_t r1 = ((uint64_t)q[0] << 32) | q[1], r2 = ((uint64_t)q[2] << 32) | q[3];
        const double u1 = (double)(r1 & ((1ULL << 53) - 1)) * 0x1.0p-53, u2 = (double)(r2 & ((1ULL << 53) - 1)) * 0x1.0p-53;
        const double rr = std::sqrt(-2.0 * std::log1p(-u2)), th = 2.0 * M_PI * u1;
        const size_t m0 = (size_t)pi * 2, m1 = m0 + 1;               // memory index m = h * L + t
        nz[(m0 % L) * H + m0 / L] = (float)(rr * std::cos(th));
        if (m1 < sz) nz[(m1 % L) * H + m1 / L] = (float)(rr * std::sin(th));
    }
    if (dbg) {
        std::fprintf(stderr, "phase_down[1..3][0..2]"); for (int j = 1; j < 4; ++j) for (int h = 0; h < 3; ++h) std::fprintf(stderr, " %.9g", phase[(size_t)j * H + h]); std::fprintf(stderr, "\n");
        std::fprintf(stderr, "sw[1000][0..3]"); for (int h = 0; h < 4; ++h) std::fprintf(stderr, " %.9g", sw[(size_t)1000 * H + h]); std::fprintf(stderr, "\n");
        std::fprintf(stderr, "noise[0..3]"); for (int h = 0; h < 4; ++h) std::fprintf(stderr, " %.9g", nz[h]); std::fprintf(stderr, "\n");
    }
    const auto& lw = Wf("src.l_linear.w");
    const float lb = Wf("src.l_linear.b")[0];
    const float namp_u = (0.1f / 3.0f);
    std::vector<float> x(L);
#pragma omp parallel for schedule(static)
    for (int t = 0; t < L; ++t) {
        const float uv = f0u[t] > 10.0f ? 1.0f : 0.0f;
        const float na = uv * 0.003f + ((1.0f - uv) * 0.1f) / 3.0f;
        (void)namp_u;
        float s = 0.f;
        for (int h = 0; h < H; ++h) {
            const float v = sw[(size_t)t * H + h] * uv + na * nz[(size_t)t * H + h];
            s += lw[h] * v;
        }
        x[t] = std::tanh(s + lb);
    }
    if (const char* dp = std::getenv("MITHI_DUMP_SRC")) mb::write_f32(dp, x);
    if (dbg) { std::fprintf(stderr, "merged[1000..1003]"); for (int t = 1000; t < 1004; ++t) std::fprintf(stderr, " %.9g", x[t]); std::fprintf(stderr, "\n"); }
    // torch.stft(n_fft 20, hop 5, hann periodic, center, reflect pad), abs + angle
    const int NF = 20, HOP = 5, PAD = 10, F = L / HOP + 1;
    static double cs[11][20], sn[11][20], win[20];
    static bool init = false;
    if (!init) {
        for (int n = 0; n < NF; ++n) win[n] = (float)(0.5 - 0.5 * std::cos(2.0 * M_PI * n / NF));
        for (int k = 0; k <= 10; ++k)
            for (int n = 0; n < NF; ++n) { cs[k][n] = std::cos(2.0 * M_PI * k * n / NF); sn[k][n] = -std::sin(2.0 * M_PI * k * n / NF); }
        init = true;
    }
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
            // a real FFT returns exactly +0 imaginary parts for the DC and Nyquist bins; the decoder sees their phase
            // (atan2(+0, re < 0) = +pi), so a rounding-noise imaginary part would flip it to -pi
            const float rf = (float)re, imf = (k == 0 || k == 10) ? 0.0f : (float)im;
            har[(size_t)f * 22 + k] = std::hypot(rf, imf);
            har[(size_t)f * 22 + 11 + k] = std::atan2(imf, rf);
        }
    }
    return har;
}

// ------------------------------------------------------------------ fe.txt
struct FE {
    std::vector<int> ids, tok_word, sp_ids, sp_owner, pause_ids, ref_dec_ids, ref_codes;
    int has_words = 0, n_words = 0, spk = 0, lang = 0, style_row = 0, breath_id = 0;
    long seed = 0;
    float temp = 0.7f, top_p = 1.0f, voicing_temp = 0.f;
    double pitch_shift = 0.6;   // Python float: 2 ** (pitch_shift / 12) is computed in double
    int edge_max = 2;
};
FE read_fe(const std::string& path) {
    std::ifstream in(path);
    if (!in) throw std::runtime_error("cannot open " + path);
    FE e;
    std::string k;
    auto vec = [&](std::vector<int>& v) { int n; in >> n; v.resize(n); for (int& x : v) in >> x; };
    while (in >> k) {
        if (k == "ids") vec(e.ids);
        else if (k == "tok_word") vec(e.tok_word);
        else if (k == "sp_ids") vec(e.sp_ids);
        else if (k == "sp_owner") vec(e.sp_owner);
        else if (k == "pause_ids") vec(e.pause_ids);
        else if (k == "ref_dec_ids") vec(e.ref_dec_ids);
        else if (k == "ref_codes") vec(e.ref_codes);
        else if (k == "has_words") in >> e.has_words;
        else if (k == "n_words") in >> e.n_words;
        else if (k == "spk") in >> e.spk;
        else if (k == "lang") in >> e.lang;
        else if (k == "style_row") in >> e.style_row;
        else if (k == "seed") in >> e.seed;
        else if (k == "breath_id") in >> e.breath_id;
        else if (k == "settings") in >> e.temp >> e.top_p >> e.voicing_temp >> e.edge_max >> e.pitch_shift;
        else throw std::runtime_error("fe.txt key " + k);
    }
    return e;
}

}  // namespace

#ifndef MITHI_E2E_NO_MAIN  // phone/engine/phone_engine.cc includes this file for the stages only
int main(int argc, char** argv) {
    try {
        const std::string cpus = mb::pin_process(mb::arg(argc, argv, "--cpus"));
        const int threads = std::atoi(mb::arg(argc, argv, "--threads", "2").c_str());
        omp_set_num_threads(threads);
        // --dyn N: tts08's dynamic tile split (N chunks per thread; values unchanged, only which thread computes which
        // tile), for phones whose cores run at different speeds (S25: 2 prime + 6 performance cores). Set once, here.
        if (const int dyn = std::atoi(mb::arg(argc, argv, "--dyn", "0").c_str())) kt_dynamic_chunks_setting().store(dyn);
        std::string autocfg = "\"auto\":null";
        if (mb::flag(argc, argv, "--auto")) {   // per-device choice of tile + dynamic split (bench_common.hpp)
            int dyn = 0;
            autocfg = mb::auto_config(threads, dyn);
            if (dyn && !kt_dynamic_chunks()) kt_dynamic_chunks_setting().store(dyn);
        }
        std::fprintf(stderr, "%s\n", autocfg.c_str());
        const std::string dir = mb::arg(argc, argv, "--fixtures"), outdir = mb::arg(argc, argv, "--out");
        const std::string voice = mb::arg(argc, argv, "--voice", "charvi");
        const bool dump = mb::flag(argc, argv, "--dump");
        const double t0 = mb::now_s();
        load_msw(mb::arg(argc, argv, "--msw"));
        Bert bert; bert.init();
        WriterEnc wenc; wenc.init();
        WriterDec wdec; wdec.init();
        TextEnc tenc; tenc.init();
        InferenceModel dec(mb::arg(argc, argv, "--arch"), mb::arg(argc, argv, "--weights"), InferenceMemoryMode::Latency);
        const Ten& pack = W("pack." + voice);
        const int pack_rows = pack.dims[0], pack_w = (int)(pack.n / (size_t)pack.dims[0]);
        const double t_load = mb::now_s() - t0;
        std::printf("{\"arm\":\"multimodal-e2e\",\"event\":\"load\",\"s\":%.3f,\"threads\":%d,\"cpus\":\"%s\",\"vmhwm_kb\":%ld}\n",
                    t_load, threads, cpus.c_str(), mb::proc_kb("VmHWM:"));
        auto fx = mb::read_manifest(dir);
        const int first = std::atoi(mb::arg(argc, argv, "--first", "0").c_str());
        if (first > 0 && (size_t)first < fx.size()) fx.resize(first);
        size_t longest = 0;
        for (size_t i = 0; i < fx.size(); ++i) if (fx[i].n > fx[longest].n) longest = i;
        double tot = 0, tot_audio = 0;
        int code_same = 0, n_req = 0;
        for (int pass = 0; pass <= (int)fx.size(); ++pass) {
            const bool warm = pass == 0;
            const mb::Fx& f = warm ? fx[longest] : fx[pass - 1];
            FE e = read_fe(dir + "/" + f.id + "/fe.txt");
            std::vector<float> ref = mb::read_f32(dir + "/" + f.id + "/ref.f32");
            double ts[8];
            ts[0] = mb::now_s();
            // 1. IndicBERT word vectors
            std::vector<float> wv;
            if (e.has_words) {
                auto hs = bert.run(e.sp_ids);
                wv.assign((size_t)e.n_words * 768, 0.f);
                std::vector<float> cnt(e.n_words, 0.f);
                for (size_t t = 0; t < e.sp_owner.size(); ++t) {
                    const int w = e.sp_owner[t];
                    if (w < 0) continue;
                    for (int c = 0; c < 768; ++c) wv[(size_t)w * 768 + c] += hs[t * 768 + c];
                    cnt[w] += 1.f;
                }
                for (int w = 0; w < e.n_words; ++w)
                    for (int c = 0; c < 768; ++c) wv[(size_t)w * 768 + c] /= std::max(cnt[w], 1.f);
            }
            ts[1] = mb::now_s();
            // 2. writer.read
            auto H = wenc.run(e.ids, e.tok_word, e.has_words != 0, wv, e.spk, e.lang);
            ts[2] = mb::now_s();
            // 3. writer decode
            TorchCPURng rng((uint64_t)e.seed);
            std::array<float, NK> ht, tp;
            for (int k = 0; k < NK; ++k) { ht[k] = (k >= 1 && k <= 3) ? e.voicing_temp : -1.f; tp[k] = k == 12 ? 1.0f : e.top_p; }
            std::vector<int> dec_ids;
            std::vector<std::array<int, 12>> codes;
            wdec.sample(H, (int)e.ids.size(), e.ids, e.pause_ids, e.breath_id, e.temp, ht, tp, threads, rng, dec_ids, codes);
            ts[3] = mb::now_s();
            // 4. decode()  (the edge clamp first: the captured reference codes are post-clamp)
            codes.front()[0] = std::min(codes.front()[0], e.edge_max);
            codes.back()[0] = std::min(codes.back()[0], e.edge_max);
            bool same = dec_ids == e.ref_dec_ids && codes.size() * 12 == e.ref_codes.size();
            int first_diff = -1;
            for (size_t r = 0; same && r < codes.size(); ++r)
                for (int c = 0; c < 12; ++c)
                    if (codes[r][c] != e.ref_codes[r * 12 + c]) { same = false; first_diff = (int)(r * 12 + c); break; }
            std::vector<int> dur;
            std::vector<float> f0, en;
            decode_codes(codes, dur, f0, en);
            const float ps = (float)std::pow(2.0, (double)e.pitch_shift / 12.0);
            for (float& v : f0) v = v * ps;
            // 5. text encoder + frame gather
            auto te = tenc.run(dec_ids);
            int T = 0;
            for (int d : dur) T += d;
            std::vector<float> asr((size_t)T * 512);
            for (int i = 0, t = 0; i < (int)dur.size(); ++i)
                for (int r = 0; r < dur[i]; ++r, ++t) std::memcpy(&asr[(size_t)t * 512], &te[(size_t)i * 512], 512 * 4);
            ts[4] = mb::now_s();
            // 6. source
            int F = 0;
            auto har = har_source(f0, rng, F);
            ts[5] = mb::now_s();
            // 7. decoder graph
            const int row = std::min(e.style_row, pack_rows - 1);
            std::vector<float> style(pack.f.begin() + (size_t)row * pack_w, pack.f.begin() + (size_t)row * pack_w + 128);
            std::unordered_map<std::string, ModelIOTensor> in;
            in["asr"] = ModelIOTensor(asr.data(), {T, 512});
            in["f0"] = ModelIOTensor(f0.data(), {2 * T, 1});
            in["n"] = ModelIOTensor(en.data(), {2 * T, 1});
            in["style_dec"] = ModelIOTensor(style.data(), std::vector<int>{1, 1, 128});
            in["har"] = ModelIOTensor(har.data(), {F, 22});
            auto o = dec.forward(in);
            const ModelIOTensor& a = o.at("t_audio");
            std::vector<float> audio(a.begin(), a.end());
            // (Mithi.synthesize() clips to [-1, 1] after concatenating pieces; the stage output is compared unclipped)
            ts[6] = mb::now_s();
            const double dt = ts[6] - ts[0], as = audio.size() / 24000.0;
            mb::Cmp c = mb::compare(ref, audio.data(), (long)audio.size());
            std::printf("{\"arm\":\"multimodal-e2e\",\"event\":\"%s\",\"id\":\"%s\",\"s\":%.5f,\"audio_s\":%.4f,\"rtf\":%.5f,"
                        "\"bert_s\":%.4f,\"read_s\":%.4f,\"writer_s\":%.4f,\"textenc_s\":%.4f,\"source_s\":%.4f,\"decoder_s\":%.4f,"
                        "\"codes_identical\":%s,\"first_code_diff\":%d,\"n_dec\":%zu,\"len\":%zu,\"ref_len\":%zu,\"snr_db\":%.2f,\"max_abs\":%.3g}\n",
                        warm ? "warmup" : "req", f.id.c_str(), dt, as, dt / as, ts[1] - ts[0], ts[2] - ts[1], ts[3] - ts[2],
                        ts[4] - ts[3], ts[5] - ts[4], ts[6] - ts[5], same ? "true" : "false", first_diff, dec_ids.size(), audio.size(),
                        ref.size(), c.snr_db, c.max_abs);
            std::fflush(stdout);
            if (dump && !outdir.empty()) {
                mb::write_f32(outdir + "/" + f.id + ".har.f32", har);
                mb::write_f32(outdir + "/" + f.id + ".asr.f32", asr);
                mb::write_f32(outdir + "/" + f.id + ".H.f32", H);
                mb::write_f32(outdir + "/" + f.id + ".wv.f32", wv);
                mb::write_f32(outdir + "/" + f.id + ".f0.f32", f0);
            }
            if (!warm) {
                tot += dt;
                tot_audio += as;
                code_same += same;
                ++n_req;
                if (!outdir.empty()) mb::write_f32(outdir + "/" + f.id + ".f32", audio);
            }
        }
        std::printf("{\"arm\":\"multimodal-e2e\",\"event\":\"summary\",\"n\":%d,\"total_s\":%.4f,\"audio_s\":%.4f,\"rtf\":%.5f,"
                    "\"codes_identical\":%d,\"vmhwm_kb\":%ld,\"vmrss_kb\":%ld,\"threads\":%d,\"cpus\":\"%s\",\"load_s\":%.3f}\n",
                    n_req, tot, tot_audio, tot / tot_audio, code_same, mb::proc_kb("VmHWM:"), mb::proc_kb("VmRSS:"), threads,
                    cpus.c_str(), t_load);
        return 0;
    } catch (const std::exception& ex) {
        std::fprintf(stderr, "mithi_e2e: %s\n", ex.what());
        std::printf("{\"arm\":\"multimodal-e2e\",\"event\":\"error\",\"what\":\"%s\"}\n", ex.what());
        return 1;
    }
}
#endif  // MITHI_E2E_NO_MAIN

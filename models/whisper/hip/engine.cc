// Multimodal.cpp Whisper large-v3-turbo engine on HIP (models/whisper/hip). Served through the
// Multimodal.cpp plugin "whisper-turbo" (plugin_hip.cc, multimodal.h); vcwhisper.h is the lane's parity C ABI.
//
// Design (why it is faster than one-request-per-process engines):
//  * one process, one fp16 weight copy, one conductor thread (no GPU time-slicing between replicas);
//  * the decoder step is batched across ALL in-flight requests: rows = 5 beams x requests, so each
//    316 MB weight read per step serves every request (decode is memory/launch bound);
//  * beam search bookkeeping stays on the host, but the GPU only returns top-6 (logprob, id) per row
//    (log-softmax + suppression + top-k fused on device): 48 bytes per row instead of a 207 KB logits row;
//  * encoder: hipBLAS GEMMs (fp16 in, fp32 accumulate) with attention as two strided-batched GEMMs around an
//    fp32 softmax, processed in head chunks so the score matrix stays in the 96 MB Infinity Cache.
// Numerics: T0 reference class (fp16 weights/activations, fp32 accumulate, fp32 LayerNorm/softmax, fp16 logits
// then fp32 log-softmax), decoding = openai-whisper transcribe(beam_size=5, temperature=0, without_timestamps,
// no fallback thresholds) for clips <= 30 s.
#include "vcwhisper.h"
#include "engine_api.h"
#include "../gguf_pack.h"
#include "../../../kernels/hip/whisper/whisper_kernels.h"

#include <hip/hip_runtime.h>
#include <hip/hip_fp16.h>
#include <hipblas/hipblas.h>
#include <hipblaslt/hipblaslt.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <cstdio>
#include <cstring>
#include <deque>
#include <functional>
#include <iterator>
#include <fstream>
#include <map>
#include <memory>
#include <mutex>
#include <sstream>
#include <stdexcept>
#include <string>
#include <thread>
#include <unordered_map>
#include <vector>

#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

#define HIPCHK(x) do { hipError_t _e = (x); if (_e != hipSuccess) throw std::runtime_error(std::string("HIP: ") + hipGetErrorString(_e) + " at " #x); } while (0)
#define BLASCHK(x) do { hipblasStatus_t _s = (x); if (_s != HIPBLAS_STATUS_SUCCESS) throw std::runtime_error(std::string("hipBLAS status ") + std::to_string((int)_s) + " at " #x); } while (0)

namespace {

using clk = std::chrono::steady_clock;
static double ms_since(clk::time_point t) { return std::chrono::duration<double, std::milli>(clk::now() - t).count(); }

// Per-op GPU timing with hipEvents (VCW_PROFILE=2). rocprofv3 aborts under WSL2, so this is the attribution tool.
struct OpProf {
    bool on = false;
    hipStream_t st = nullptr;
    std::vector<hipEvent_t> pool;
    std::vector<const char*> labels;
    size_t n = 0;
    std::map<std::string, double> acc;
    std::map<std::string, long> cnt;
    void init(hipStream_t s) { st = s; pool.resize(4096); for (auto& e : pool) HIPCHK(hipEventCreate(&e)); }
    void begin() { if (!on) return; n = 0; labels.clear(); HIPCHK(hipEventRecord(pool[n++], st)); }
    void tick(const char* label) {
        if (!on || n >= pool.size()) return;
        HIPCHK(hipEventRecord(pool[n++], st)); labels.push_back(label);
    }
    void flush() {
        if (!on || n < 2) return;
        HIPCHK(hipEventSynchronize(pool[n - 1]));
        for (size_t i = 1; i < n; ++i) {
            float ms = 0; HIPCHK(hipEventElapsedTime(&ms, pool[i - 1], pool[i]));
            acc[labels[i - 1]] += ms; cnt[labels[i - 1]] += 1;
        }
        n = 0;
    }
    std::string json() const {
        std::ostringstream o; o << "{"; bool first = true;
        for (auto& kv : acc) { if (!first) o << ","; first = false; o << "\"" << kv.first << "\":[" << kv.second << "," << cnt.at(kv.first) << "]"; }
        o << "}"; return o.str();
    }
};

constexpr int N_MELS = 128, N_FFT = 400, HOP = 160, N_FRAMES = 3000, N_SAMPLES = 480000;
constexpr int D = 1280, H = 20, HD = 64, T_ENC = 1500, FFN = 5120, ENC_L = 32, DEC_L = 4;
constexpr int BEAM = 5, TOPK = BEAM + 1, SAMPLE_LEN = 224, PROMPT = 4;
constexpr int CTX = 232;            // self-KV positions per row: 4 prompt + 224 sampled (last sampled is never fed) + pad
constexpr int SLOTS_PER_REQ = BEAM;  // see advance(): moves + copies into dead slots
constexpr int KVW = DEC_L * 2 * D;  // cross K|V for all decoder layers, per encoder position

// ------------------------------------------------------------------ per-shape GEMM backend choice
// For each fixed encoder shape we time hipBLAS (rocBLAS) against every hipBLASLt heuristic algorithm once at load and
// keep the fastest. One algorithm per shape for the life of the process (the encoder always runs M = 1500 rows).
struct LtPlan {
    bool use_lt = false;
    hipblasLtMatmulDesc_t op = nullptr;
    hipblasLtMatrixLayout_t la = nullptr, lb = nullptr, lc = nullptr;
    hipblasLtMatmulAlgo_t algo{};
    float ms_blas = 0, ms_lt = 0;
};

// ------------------------------------------------------------------ model file (whisper.cpp ggml, f16)
struct HostTensor { std::vector<int64_t> ne; int type = 0; const uint8_t* ptr = nullptr; size_t bytes = 0; };

// Read-only mapping of the model file for the duration of the load (weights are copied to the device from it).
struct MappedFile {
    const uint8_t* base = nullptr;
    size_t size = 0;
    explicit MappedFile(const std::string& path) {
        int fd = ::open(path.c_str(), O_RDONLY | O_CLOEXEC);
        if (fd < 0) throw std::runtime_error("cannot open model " + path);
        struct stat st {};
        if (::fstat(fd, &st) != 0 || st.st_size <= 0) { ::close(fd); throw std::runtime_error("cannot stat model " + path); }
        size = (size_t)st.st_size;
        void* m = ::mmap(nullptr, size, PROT_READ, MAP_PRIVATE | MAP_POPULATE, fd, 0);
        ::close(fd);
        if (m == MAP_FAILED) throw std::runtime_error("cannot map model " + path);
        ::madvise(m, size, MADV_SEQUENTIAL);
        base = (const uint8_t*)m;
    }
    ~MappedFile() { if (base) ::munmap((void*)base, size); }
    MappedFile(const MappedFile&) = delete;
    MappedFile& operator=(const MappedFile&) = delete;
};

struct GgmlFile {
    int hp[11];
    int n_mel = 0, n_fft = 0;
    std::vector<float> filters;
    std::vector<std::string> vocab;
    std::unordered_map<std::string, HostTensor> t;

    std::unique_ptr<MappedFile> map;
    std::unique_ptr<vc::whisper::gguf::Pack> pack;
    // The Whisper GGUF pack: the same hparams, filters, vocab and tensors (types and bytes) as the ggml .bin.
    void load_gguf(const std::string& path) {
        pack.reset(new vc::whisper::gguf::Pack(path));
        int i = 0;
        for (const char* key : {"n_vocab", "n_audio_ctx", "n_audio_state", "n_audio_head", "n_audio_layer", "n_text_ctx",
                                "n_text_state", "n_text_head", "n_text_layer", "n_mels", "ftype"})
            hp[i++] = (int)pack->integer(std::string("whisper.") + key);
        if (hp[0] != 51866 || hp[1] != T_ENC || hp[2] != D || hp[3] != H || hp[4] != ENC_L || hp[6] != D || hp[8] != DEC_L || hp[9] != N_MELS || hp[10] != 1)
            throw std::runtime_error("model is not whisper large-v3-turbo f16");
        const auto& mel = pack->tensor("whisper.mel_filters");
        n_fft = (int)mel.ne.at(0); n_mel = (int)mel.ne.at(1);
        filters.resize((size_t)n_mel * n_fft);
        std::memcpy(filters.data(), mel.data, filters.size() * 4);
        const auto& vb = pack->tensor("whisper.vocab");
        size_t off = 0;
        auto rd = [&](void* p, size_t n) {
            if (n > vb.nbytes - off) throw std::runtime_error("truncated vocab in GGUF");
            std::memcpy(p, vb.data + off, n); off += n;
        };
        int nv; rd(&nv, 4);
        vocab.resize(nv);
        for (int k = 0; k < nv; ++k) { uint32_t len; rd(&len, 4); vocab[k].resize(len); if (len) rd(&vocab[k][0], len); }
        for (const auto& name : pack->order()) {
            if (name.rfind("whisper.", 0) == 0) continue;
            const auto& src = pack->tensor(name);
            HostTensor ht; ht.type = (int)src.type; ht.ne = src.ne; ht.ptr = src.data; ht.bytes = src.nbytes;
            t.emplace(name, std::move(ht));
        }
    }
    void load(const std::string& path) {
        if (const std::string gguf = vc::whisper::gguf::find_pack(path); !gguf.empty()) { load_gguf(gguf); return; }
        map.reset(new MappedFile(path));
        size_t off = 0;
        auto rd = [&](void* p, size_t n) {
            if (n > map->size - off) throw std::runtime_error("truncated model");
            std::memcpy(p, map->base + off, n); off += n;
        };
        uint32_t magic; rd(&magic, 4);
        if (magic != 0x67676d6c) throw std::runtime_error("bad ggml magic");
        rd(hp, sizeof(hp));
        if (hp[0] != 51866 || hp[1] != T_ENC || hp[2] != D || hp[3] != H || hp[4] != ENC_L || hp[6] != D || hp[8] != DEC_L || hp[9] != N_MELS || hp[10] != 1)
            throw std::runtime_error("model is not whisper large-v3-turbo f16");
        rd(&n_mel, 4); rd(&n_fft, 4);
        filters.resize((size_t)n_mel * n_fft);
        rd(filters.data(), filters.size() * 4);
        int nv; rd(&nv, 4);
        vocab.resize(nv);
        for (int i = 0; i < nv; ++i) { uint32_t len; rd(&len, 4); vocab[i].resize(len); if (len) rd(&vocab[i][0], len); }
        while (true) {
            int32_t nd, nl, tt;
            if (off == map->size) break;
            rd(&nd, 4);
            rd(&nl, 4); rd(&tt, 4);
            HostTensor ht; ht.type = tt; ht.ne.resize(nd);
            size_t ne = 1;
            for (int i = 0; i < nd; ++i) { int32_t x; rd(&x, 4); ht.ne[i] = x; ne *= x; }
            std::string name(nl, '\0'); rd(&name[0], nl);
            size_t es = tt == 0 ? 4 : tt == 1 ? 2 : 0;
            if (!es) throw std::runtime_error("unsupported tensor type in " + name);
            ht.bytes = ne * es;
            if (ht.bytes > map->size - off) throw std::runtime_error("truncated model at " + name);
            ht.ptr = map->base + off; off += ht.bytes;
            t.emplace(name, std::move(ht));
        }
    }
    // GGUF: drop a tensor's file pages once uploaded (bounds peak RSS while loading; see gguf_pack.h).
    void release(const HostTensor& h) const { if (pack) pack->release(h.ptr, h.bytes); }
    const HostTensor& get(const std::string& n, int type) const {
        auto it = t.find(n);
        if (it == t.end()) throw std::runtime_error("missing tensor " + n);
        if (it->second.type != type) throw std::runtime_error("unexpected type for " + n);
        return it->second;
    }
};

struct DevBuf {
    void* p = nullptr;
    size_t bytes = 0;
    void alloc(size_t n) { bytes = n; HIPCHK(hipMalloc(&p, n)); }
    template <class T> T* as() const { return (T*)p; }
};

// ------------------------------------------------------------------ weights on device
struct EncLayer { __half *wqkv, *wo, *w1, *w2; float *bqkv, *bo, *b1, *b2, *ln1g, *ln1b, *ln2g, *ln2b; };
struct DecLayer { __half *wqkv, *wo, *wq_c, *wo_c, *w1, *w2; float *bqkv, *bo, *bq_c, *bo_c, *b1, *b2, *ln1g, *ln1b, *lncg, *lncb, *ln2g, *ln2b; };

struct Weights {
    std::vector<DevBuf> bufs;
    __half *conv1_w, *conv2_w, *tok_emb, *wckv;
    float *conv1_b, *conv2_b, *enc_pos, *lnpost_g, *lnpost_b, *dec_pos, *bckv, *lnd_g, *lnd_b;
    EncLayer enc[ENC_L];
    DecLayer dec[DEC_L];
    size_t total_bytes = 0;

    template <class T> T* up(const void* src, size_t bytes) {
        DevBuf b; b.alloc(bytes); HIPCHK(hipMemcpy(b.p, src, bytes, hipMemcpyHostToDevice));
        bufs.push_back(b); total_bytes += bytes; return (T*)b.p;
    }
    __half* h16(const GgmlFile& g, const std::string& n) { auto& t = g.get(n, 1); auto* d = up<__half>(t.ptr, t.bytes); g.release(t); return d; }
    float* f32(const GgmlFile& g, const std::string& n) { auto& t = g.get(n, 0); auto* d = up<float>(t.ptr, t.bytes); g.release(t); return d; }
    // concatenate row blocks [N_i][K] (fp16) into one [sum N_i][K] matrix
    __half* cat16(const GgmlFile& g, const std::vector<std::string>& names) {
        std::vector<uint8_t> all;
        for (auto& n : names) { auto& t = g.get(n, 1); all.insert(all.end(), t.ptr, t.ptr + t.bytes); g.release(t); }
        return up<__half>(all.data(), all.size());
    }
    // concatenate bias vectors; empty name = zeros of length D
    float* catb(const GgmlFile& g, const std::vector<std::string>& names) {
        std::vector<float> all;
        for (auto& n : names) {
            if (n.empty()) { all.insert(all.end(), D, 0.f); continue; }
            auto& t = g.get(n, 0); const float* p = (const float*)t.ptr; all.insert(all.end(), p, p + t.bytes / 4); g.release(t);
        }
        return up<float>(all.data(), all.size() * 4);
    }

    void load(const GgmlFile& g) {
        conv1_w = h16(g, "encoder.conv1.weight"); conv1_b = f32(g, "encoder.conv1.bias");
        conv2_w = h16(g, "encoder.conv2.weight"); conv2_b = f32(g, "encoder.conv2.bias");
        enc_pos = f32(g, "encoder.positional_embedding");
        for (int i = 0; i < ENC_L; ++i) {
            std::string p = "encoder.blocks." + std::to_string(i) + ".";
            auto& L = enc[i];
            L.wqkv = cat16(g, {p + "attn.query.weight", p + "attn.key.weight", p + "attn.value.weight"});
            L.bqkv = catb(g, {p + "attn.query.bias", "", p + "attn.value.bias"});
            L.wo = h16(g, p + "attn.out.weight"); L.bo = f32(g, p + "attn.out.bias");
            L.ln1g = f32(g, p + "attn_ln.weight"); L.ln1b = f32(g, p + "attn_ln.bias");
            L.w1 = h16(g, p + "mlp.0.weight"); L.b1 = f32(g, p + "mlp.0.bias");
            L.w2 = h16(g, p + "mlp.2.weight"); L.b2 = f32(g, p + "mlp.2.bias");
            L.ln2g = f32(g, p + "mlp_ln.weight"); L.ln2b = f32(g, p + "mlp_ln.bias");
        }
        lnpost_g = f32(g, "encoder.ln_post.weight"); lnpost_b = f32(g, "encoder.ln_post.bias");
        tok_emb = h16(g, "decoder.token_embedding.weight");
        dec_pos = f32(g, "decoder.positional_embedding");
        std::vector<std::string> ckv_w, ckv_b;
        for (int i = 0; i < DEC_L; ++i) {
            std::string p = "decoder.blocks." + std::to_string(i) + ".";
            auto& L = dec[i];
            L.wqkv = cat16(g, {p + "attn.query.weight", p + "attn.key.weight", p + "attn.value.weight"});
            L.bqkv = catb(g, {p + "attn.query.bias", "", p + "attn.value.bias"});
            L.wo = h16(g, p + "attn.out.weight"); L.bo = f32(g, p + "attn.out.bias");
            L.ln1g = f32(g, p + "attn_ln.weight"); L.ln1b = f32(g, p + "attn_ln.bias");
            L.wq_c = h16(g, p + "cross_attn.query.weight"); L.bq_c = f32(g, p + "cross_attn.query.bias");
            L.wo_c = h16(g, p + "cross_attn.out.weight"); L.bo_c = f32(g, p + "cross_attn.out.bias");
            L.lncg = f32(g, p + "cross_attn_ln.weight"); L.lncb = f32(g, p + "cross_attn_ln.bias");
            L.w1 = h16(g, p + "mlp.0.weight"); L.b1 = f32(g, p + "mlp.0.bias");
            L.w2 = h16(g, p + "mlp.2.weight"); L.b2 = f32(g, p + "mlp.2.bias");
            L.ln2g = f32(g, p + "mlp_ln.weight"); L.ln2b = f32(g, p + "mlp_ln.bias");
            ckv_w.push_back(p + "cross_attn.key.weight"); ckv_w.push_back(p + "cross_attn.value.weight");
            ckv_b.push_back(""); ckv_b.push_back(p + "cross_attn.value.bias");
        }
        wckv = cat16(g, ckv_w); bckv = catb(g, ckv_b);
        lnd_g = f32(g, "decoder.ln.weight"); lnd_b = f32(g, "decoder.ln.bias");
    }
};

// ------------------------------------------------------------------ tokens (from the reference tokenizer)
#include "whisper_turbo_tokens.inc"  // kTok*: generated by tools/whisper_tokens.py --cpp (reference tokenizer)

struct Tokens {
    int eot = -1, sot = -1, en = -1, transcribe = -1, translate = -1, notimestamps = -1;
    std::vector<int> suppress, blank;
    std::map<std::string, int> lang;  // language code -> token id (sot + 1 + index in whisper.tokenizer.LANGUAGES)
    void builtin() {
        eot = kTokEot; sot = kTokSot; transcribe = kTokTranscribe; translate = kTokTranslate; notimestamps = kTokNoTimestamps;
        suppress.assign(std::begin(kTokSuppress), std::end(kTokSuppress));
        blank.assign(std::begin(kTokBlank), std::end(kTokBlank));
        for (int i = 0; i < (int)(sizeof(kTokLanguages) / sizeof(kTokLanguages[0])); ++i) lang[kTokLanguages[i]] = sot + 1 + i;
        en = lang.at("en");
    }
    void load(const std::string& path) {
        builtin();  // languages and translate; the file must agree on every id it carries
        const int b_eot = eot, b_sot = sot, b_en = en, b_tr = transcribe, b_nt = notimestamps;
        const std::vector<int> b_sup = suppress, b_blank = blank;
        std::ifstream f(path);
        if (!f) throw std::runtime_error("cannot open tokens file " + path);
        std::stringstream ss; ss << f.rdbuf(); std::string s = ss.str();
        auto num = [&](const char* key) {
            auto p = s.find(std::string("\"") + key + "\"");
            if (p == std::string::npos) throw std::runtime_error(std::string("tokens file lacks ") + key);
            p = s.find(':', p); return std::stoi(s.substr(p + 1));
        };
        auto arr = [&](const char* key) {
            std::vector<int> v;
            auto p = s.find(std::string("\"") + key + "\"");
            if (p == std::string::npos) throw std::runtime_error(std::string("tokens file lacks ") + key);
            p = s.find('[', p); auto q = s.find(']', p);
            std::stringstream a(s.substr(p + 1, q - p - 1)); std::string x;
            while (std::getline(a, x, ',')) if (x.find_first_of("0123456789") != std::string::npos) v.push_back(std::stoi(x));
            return v;
        };
        eot = num("eot"); sot = num("sot"); en = num("en"); transcribe = num("transcribe"); notimestamps = num("no_timestamps");
        suppress = arr("suppress"); blank = arr("blank");
        if (eot != b_eot || sot != b_sot || en != b_en || transcribe != b_tr || notimestamps != b_nt || suppress != b_sup || blank != b_blank)
            throw std::runtime_error("tokens file " + path + " disagrees with the built-in table (whisper_turbo_tokens.inc)");
    }
    std::vector<int> prompt(const vcwh::Prompt& p) const {
        auto it = lang.find(p.language);
        if (it == lang.end()) throw std::runtime_error("unknown language " + p.language);
        return {sot, it->second, p.translate ? translate : transcribe, notimestamps};
    }
};

// ------------------------------------------------------------------ log-mel, exactly the transcribe() form
struct MelFront {
    // Tables are laid out so the inner loops are independent multiply-adds over the output index (k or mel bin),
    // which the compiler vectorises without reassociating any sum (strict IEEE order kept per output).
    std::vector<float> cosT, sinT, hann, filtT;  // cosT/sinT [400][201], filtT [201][128]
    MelFront(const std::vector<float>& f) {
        cosT.resize(N_FFT * 201); sinT.resize(N_FFT * 201); hann.resize(N_FFT); filtT.resize(201 * N_MELS);
        for (int m = 0; m < N_FFT; ++m) hann[m] = (float)(0.5 - 0.5 * std::cos(2.0 * M_PI * m / N_FFT));
        for (int m = 0; m < N_FFT; ++m)
            for (int k = 0; k <= 200; ++k) {
                double a = 2.0 * M_PI * (double)((long)k * m % N_FFT) / N_FFT;
                cosT[m * 201 + k] = (float)std::cos(a); sinT[m * 201 + k] = (float)std::sin(a);
            }
        for (int b = 0; b < N_MELS; ++b)
            for (int k = 0; k <= 200; ++k) filtT[k * N_MELS + b] = f[(size_t)b * 201 + k];
    }
    // Long-form: normalised log-mel of every content frame, [128][C] (C = n / 160), global max over the whole padded
    // signal exactly like log_mel_spectrogram(audio, padding=N_SAMPLES). Window s of transcribe() = frames
    // [s*3000, s*3000 + min(3000, C - s*3000)), zero-padded (normalised domain) to 3000 by pad_or_trim.
    int compute_full(const float* x, int n, std::vector<float>& outn) const {
        return compute_impl(x, n, &outn, nullptr);
    }
    static void segment(const std::vector<float>& full, int C, int s, std::vector<__half>& out) {
        out.assign((size_t)N_MELS * N_FRAMES, __float2half(0.f));
        const int t0 = s * N_FRAMES, len = std::min(N_FRAMES, C - t0);
        for (int b = 0; b < N_MELS; ++b)
            for (int t = 0; t < len; ++t) out[(size_t)b * N_FRAMES + t] = __float2half(full[(size_t)b * C + t0 + t]);
    }
    // out: [128][3000] fp16 (bins major). Returns content frames.
    int compute(const float* x, int n, std::vector<__half>& out) const { return compute_impl(x, n, nullptr, &out); }
    int compute_impl(const float* x, int n, std::vector<float>* outn, std::vector<__half>* outp) const {
        const long L = (long)n + N_SAMPLES;
        auto sample = [&](long i) -> float {  // reflect-padded (200) view of audio padded with 30 s zeros
            long idx = i - N_FFT / 2;
            if (idx < 0) idx = -idx;
            if (idx >= L) idx = 2 * (L - 1) - idx;
            return idx < n ? x[idx] : 0.f;
        };
        const int content = n / HOP;
        const int used = std::min(content, N_FRAMES);
        const int nmax = (int)std::min<long>(content + 3, L / HOP);  // frames that can see audio; the rest are exact zeros (-10)
        std::vector<float> logm((size_t)N_MELS * nmax);
        alignas(32) float frame[N_FFT], re[208], im[208], power[208], mel[N_MELS];
        float gmax = -10.0f;  // pure-zero frames always exist (30 s of padding): log10(1e-10)
        for (int t = 0; t < nmax; ++t) {
            for (int m = 0; m < N_FFT; ++m) frame[m] = sample((long)t * HOP + m) * hann[m];
            for (int k = 0; k < 201; ++k) { re[k] = 0.f; im[k] = 0.f; }
            for (int m = 0; m < N_FFT; ++m) {
                const float fm = frame[m];
                if (fm == 0.f) continue;
                const float* c = &cosT[m * 201]; const float* sn = &sinT[m * 201];
                for (int k = 0; k < 201; ++k) { re[k] += fm * c[k]; im[k] += fm * sn[k]; }
            }
            for (int k = 0; k < 201; ++k) power[k] = re[k] * re[k] + im[k] * im[k];
            for (int b = 0; b < N_MELS; ++b) mel[b] = 0.f;
            for (int k = 0; k < 201; ++k) {
                const float pk = power[k];
                const float* fk = &filtT[k * N_MELS];
                for (int b = 0; b < N_MELS; ++b) mel[b] += fk[b] * pk;
            }
            for (int b = 0; b < N_MELS; ++b) {
                float v = std::log10(std::max(mel[b], 1e-10f));
                logm[(size_t)b * nmax + t] = v;
                gmax = std::max(gmax, v);
            }
        }
        if (outp) {
            auto& out = *outp;
            out.assign((size_t)N_MELS * N_FRAMES, __float2half(0.f));
            for (int b = 0; b < N_MELS; ++b)
                for (int t = 0; t < used; ++t) {
                    float v = std::max(logm[(size_t)b * nmax + t], gmax - 8.0f);
                    out[(size_t)b * N_FRAMES + t] = __float2half((v + 4.0f) / 4.0f);
                }
        }
        if (outn) {
            auto& out = *outn;
            out.assign((size_t)N_MELS * content, 0.f);
            for (int b = 0; b < N_MELS; ++b)
                for (int t = 0; t < content; ++t) {
                    float v = std::max(logm[(size_t)b * nmax + t], gmax - 8.0f);
                    out[(size_t)b * content + t] = (v + 4.0f) / 4.0f;
                }
        }
        return content;
    }
};

// ------------------------------------------------------------------ requests
struct Beam { std::vector<int> seq; float lp = 0.f; int slot = -1; };

struct Job;

struct Request {
    std::vector<__half> mel;
    std::vector<int> prompt;   // sot, language, task, notimestamps
    bool greedy = false;       // GreedyDecoder (beam_size None) instead of BeamSearchDecoder(5)
    std::shared_ptr<Job> job;  // the client request this window belongs to
    int content_frames = 0;
    int req_slot = -1;
    int phase = 0;             // 0 prefill, 1 beam
    int prompt_pos = 0;
    std::vector<Beam> beams;   // phase 0: one beam holding the prompt
    std::vector<int> free_slots;
    std::vector<std::pair<std::vector<int>, float>> finished;  // insertion ordered
    int n_sampled = 0;
    // results
    std::string text;
    std::string error;
    bool done = false;
    std::mutex m;
    std::condition_variable cv;
    clk::time_point t_submit, t_queued, t_admit, t_enc_done, t_done;
    double mel_ms = 0;
    int n_tokens = 0;
    bool cancelled = false;
};

// One client request: one or more 30-s windows (Requests) decoded concurrently, joined in order at the end.
struct Job {
    uint64_t id = 0;
    std::vector<float> pcm;
    std::vector<int> prompt;
    bool greedy = false;
    vcwh::DoneFn done;
    std::atomic<bool> cancelled{false};
    std::atomic<int> remaining{0};
    std::vector<std::shared_ptr<Request>> segs;
    clk::time_point t_submit, t_queued;
    double mel_ms = 0, audio_ms = 0;
};

class EngineImpl final : public vcwh::Engine {
public:
    explicit EngineImpl(const vcwh::Options& o) : max_active_(o.max_active > 0 ? o.max_active : 16) {
        const auto t_load = clk::now();
        GgmlFile g; g.load(o.model_path);
        if (o.tokens_path.empty()) tok_.builtin(); else tok_.load(o.tokens_path);
        vocab_ = g.vocab;
        if (g.n_mel != N_MELS || g.n_fft != 201) throw std::runtime_error("unexpected mel filter shape");
        mel_.reset(new MelFront(g.filters));
        HIPCHK(hipSetDevice(o.device));
        HIPCHK(hipFree(nullptr));  // create the context before measuring
        HIPCHK(hipMemGetInfo(&mem_free0_, &mem_total_));
        // VCW_OVERLAP=1: the encoder runs on its own thread, stream (lowest priority) and hipBLAS handle, concurrently
        // with the decoder steps (highest priority). Every kernel and GEMM shape is the same as in the serial mode, so a
        // row's bits do not depend on the overlap (only on its own inputs).
        overlap_ = getenv("VCW_OVERLAP") ? atoi(getenv("VCW_OVERLAP")) == 1 : o.overlap;
        if (overlap_) {
            // VCW_PRIO: "dec" (default: decoder steps on the highest priority), "enc" (encoder highest), "eq" (both default)
            int lo = 0, hi = 0;
            HIPCHK(hipDeviceGetStreamPriorityRange(&lo, &hi));
            const std::string pr = getenv("VCW_PRIO") ? getenv("VCW_PRIO") : "dec";
            const int pd = pr == "dec" ? hi : pr == "enc" ? lo : 0, pe = pr == "dec" ? lo : pr == "enc" ? hi : 0;
            HIPCHK(hipStreamCreateWithPriority(&st_, hipStreamNonBlocking, pd));
            HIPCHK(hipStreamCreateWithPriority(&es_, hipStreamNonBlocking, pe));
        } else {
            HIPCHK(hipStreamCreateWithFlags(&st_, hipStreamNonBlocking));
        }
        BLASCHK(hipblasCreate(&blas_));
        BLASCHK(hipblasSetStream(blas_, st_));
        if (overlap_) {
            BLASCHK(hipblasCreate(&eb_));
            BLASCHK(hipblasSetStream(eb_, es_));
        } else {
            es_ = st_;
            eb_ = blas_;
        }
        w_.load(g);
        const char* hc = getenv("VCW_HEAD_CHUNK");
        head_chunk_ = hc ? std::max(1, std::min(H, atoi(hc))) : 4;
        attn_flash_ = !(getenv("VCW_ATTN") && std::string(getenv("VCW_ATTN")) == "gemm");
        attn_check_ = getenv("VCW_ATTN_CHECK") ? atoi(getenv("VCW_ATTN_CHECK")) : 0;
        fa3_ = !(getenv("VCW_FA3") && atoi(getenv("VCW_FA3")) == 0);  // encoder attention v3 (default) or v2
        enc_pair_ = !(getenv("VCW_ENC_PAIR") && atoi(getenv("VCW_ENC_PAIR")) == 0);
        dec_m_ = getenv("VCW_DEC_M") ? atoi(getenv("VCW_DEC_M")) : 80;
        pair_check_ = getenv("VCW_PAIR_CHECK") && atoi(getenv("VCW_PAIR_CHECK")) == 1;
        fuse_ = !(getenv("VCW_FUSE") && atoi(getenv("VCW_FUSE")) == 0);
        cross_v3_ = !(getenv("VCW_CROSS") && atoi(getenv("VCW_CROSS")) == 2);
        cross_mode_ = getenv("VCW_CROSS") ? atoi(getenv("VCW_CROSS")) : 4;  // 4 = head-major K/V + v4 kernel; 3 = v3; 2 = v2
        if (!fuse_) cross_mode_ = 1;
        fa_waves_ = getenv("VCW_FA2") ? atoi(getenv("VCW_FA2")) : 8;  // 8 or 4 waves; 0 = v1 kernel + bias pass
        if (!attn_flash_) fa_waves_ = 0;
        profile_ = getenv("VCW_PROFILE") && atoi(getenv("VCW_PROFILE"));
        max_samples_ = (getenv("VCW_MAX_SECONDS") ? atol(getenv("VCW_MAX_SECONDS")) : o.max_seconds) * 16000L;
        prof_.on = getenv("VCW_PROFILE") && atoi(getenv("VCW_PROFILE")) >= 2 && !overlap_;
        prof_.init(st_);
        alloc();
        tune_gemms();
        HIPCHK(hipMemGetInfo(&mem_free1_, &mem_total_));
        g.map.reset();  // weights are on the device: drop the file mapping
        load_ms_ = ms_since(t_load);
        thread_ = std::thread([this] { loop(); });
        if (overlap_) enc_thread_ = std::thread([this] { enc_loop(); });
        const int nm = std::max(1, o.mel_threads);
        for (int i = 0; i < nm; ++i) mel_threads_.emplace_back([this] { mel_loop(); });
    }
    ~EngineImpl() override { shutdown(); }

    void shutdown() override {
        {
            std::lock_guard<std::mutex> lk(mm_);
            if (mel_stop_) return;
            mel_stop_ = true;
        }
        mcv_.notify_all();
        for (auto& t : mel_threads_) if (t.joinable()) t.join();
        { std::lock_guard<std::mutex> lk(qm_); stop_ = true; }
        qcv_.notify_all();
        if (thread_.joinable()) thread_.join();  // the conductor cancels every queued and active window on exit
    }

    bool language_known(const std::string& code) const override { return tok_.lang.count(code) != 0; }
    uint64_t device_bytes() const override { return (uint64_t)(mem_free0_ - mem_free1_); }
    std::string stats_json() override { return stats(); }

    uint64_t submit(std::vector<float> pcm, const vcwh::Prompt& prompt, vcwh::DoneFn done) override {
        auto job = std::make_shared<Job>();
        job->id = next_job_.fetch_add(1);
        job->t_submit = clk::now();
        job->done = std::move(done);
        job->audio_ms = pcm.size() / 16.0;
        if ((long)pcm.size() > max_samples_) {
            complete_now(*job, vcwh::Result::kTooLong, "audio longer than the configured maximum (max_seconds)");
            return job->id;
        }
        try {
            job->prompt = tok_.prompt(prompt);
            if (prompt.beam_size != 1 && prompt.beam_size != BEAM) throw std::runtime_error("beam_size must be 1 (greedy) or 5");
            job->greedy = prompt.beam_size == 1;
        } catch (std::exception& e) {
            complete_now(*job, vcwh::Result::kInvalid, e.what());
            return job->id;
        }
        job->pcm = std::move(pcm);
        {
            std::lock_guard<std::mutex> lk(mm_);
            if (mel_stop_) { complete_now(*job, vcwh::Result::kCancelled, "engine is shutting down"); return job->id; }
            jobs_[job->id] = job;
            mel_q_.push_back(job);
        }
        mcv_.notify_one();
        return job->id;
    }

    void cancel(uint64_t id) override {
        std::lock_guard<std::mutex> lk(mm_);
        auto it = jobs_.find(id);
        if (it != jobs_.end()) it->second->cancelled = true;
        qcv_.notify_one();
    }

    vcwh::Result transcribe(std::vector<float> pcm, const vcwh::Prompt& prompt) override {
        std::mutex m; std::condition_variable cv; bool fin = false; vcwh::Result out;
        submit(std::move(pcm), prompt, [&](uint64_t, const vcwh::Result& r) {
            std::lock_guard<std::mutex> lk(m); out = r; fin = true; cv.notify_all();
        });
        std::unique_lock<std::mutex> lk(m);
        cv.wait(lk, [&] { return fin; });
        return out;
    }

    void complete_now(Job& job, vcwh::Result::Status st, const std::string& msg) {
        vcwh::Result r; r.status = st; r.text = msg; r.audio_ms = job.audio_ms;
        r.timings_ms[4] = ms_since(job.t_submit);
        if (job.done) job.done(job.id, r);
    }

    void mel_loop() {
        while (true) {
            std::shared_ptr<Job> job;
            {
                std::unique_lock<std::mutex> lk(mm_);
                mcv_.wait(lk, [&] { return mel_stop_ || !mel_q_.empty(); });
                if (mel_q_.empty()) return;  // stopping and drained
                job = mel_q_.front(); mel_q_.pop_front();
                if (mel_stop_) { jobs_.erase(job->id); lk.unlock(); complete_now(*job, vcwh::Result::kCancelled, "cancelled (shutdown)"); continue; }
            }
            if (job->cancelled) { forget(job->id); complete_now(*job, vcwh::Result::kCancelled, "cancelled"); continue; }
            try {
                mel_stage(job);
            } catch (std::exception& e) {
                forget(job->id); complete_now(*job, vcwh::Result::kFailed, e.what());
            }
        }
    }

    void forget(uint64_t id) { std::lock_guard<std::mutex> lk(mm_); jobs_.erase(id); }

    void mel_stage(const std::shared_ptr<Job>& jobp) {
        Job& job = *jobp;
        const auto t_submit = job.t_submit;
        const int n = (int)job.pcm.size();
        const std::vector<float>& x = job.pcm;
        std::vector<std::shared_ptr<Request>> segs;
        double mel_ms = 0;
        if (n / HOP <= N_FRAMES) {
            auto r = std::make_shared<Request>();
            r->content_frames = mel_->compute(x.data(), n, r->mel);
            if (r->content_frames > 0) segs.push_back(r);
        } else {
            std::vector<float> full;
            const int C = mel_->compute_full(x.data(), n, full);
            for (int sidx = 0; sidx * N_FRAMES < C; ++sidx) {
                auto r = std::make_shared<Request>();
                MelFront::segment(full, C, sidx, r->mel);
                r->content_frames = std::min(N_FRAMES, C - sidx * N_FRAMES);
                segs.push_back(r);
            }
        }
        mel_ms = ms_since(t_submit);
        job.pcm.clear(); job.pcm.shrink_to_fit();
        if (segs.empty()) {  // < 10 ms of audio: transcribe() runs no window and returns ""
            forget(job.id);
            vcwh::Result r; r.audio_ms = job.audio_ms; r.timings_ms[1] = mel_ms; r.timings_ms[4] = ms_since(t_submit);
            if (job.done) job.done(job.id, r);
            return;
        }
        job.t_queued = clk::now();
        job.mel_ms = mel_ms;
        job.segs = segs;
        job.remaining = (int)segs.size();
        {
            std::lock_guard<std::mutex> lk(qm_);
            for (auto& r : segs) {
                r->t_submit = t_submit; r->t_queued = job.t_queued; r->mel_ms = mel_ms;
                r->prompt = job.prompt; r->greedy = job.greedy; r->job = jobp;
                pending_.push_back(r);
            }
        }
        qcv_.notify_one();
    }

    // Called on the conductor thread when one window of a job ends (done, failed or cancelled).
    void segment_done(Request& r) {
        std::shared_ptr<Job> job = r.job;
        r.job.reset();
        if (!job || --job->remaining > 0) return;
        forget(job->id);
        vcwh::Result res; res.audio_ms = job->audio_ms;
        std::string bytes; int ntok = 0;
        for (auto& sg : job->segs) {
            if (sg->cancelled) { res.status = vcwh::Result::kCancelled; res.text = sg->error; break; }
            if (!sg->error.empty()) { res.status = vcwh::Result::kFailed; res.text = sg->error; break; }
            bytes += sg->text;  // raw token bytes of this window (special tokens removed)
            ntok += sg->n_tokens;
        }
        if (res.status == vcwh::Result::kOk) {
            size_t a = bytes.find_first_not_of(" \t\n\r"), b = bytes.find_last_not_of(" \t\n\r");
            res.text = a == std::string::npos ? "" : bytes.substr(a, b - a + 1);
        }
        auto& f = *job->segs.front(); auto& l = *job->segs.back();
        double* tm = res.timings_ms;
        tm[0] = std::chrono::duration<double, std::milli>(f.t_admit - job->t_queued).count();
        tm[1] = job->mel_ms;
        tm[2] = std::chrono::duration<double, std::milli>(f.t_enc_done - f.t_admit).count();
        tm[3] = std::chrono::duration<double, std::milli>(l.t_done - f.t_enc_done).count();
        tm[4] = ms_since(job->t_submit);
        tm[5] = ntok;
        job->segs.clear();
        if (job->done) job->done(job->id, res);
    }

    std::string stats() {
        std::ostringstream o;
        o << "{\"completed\":" << completed_.load() << ",\"steps\":" << steps_ << ",\"rows\":" << rows_
          << ",\"encodes\":" << encodes_ << ",\"enc_ms\":" << enc_ms_ << ",\"step_ms\":" << step_ms_
          << ",\"load_ms\":" << load_ms_ << ",\"enc_pairs\":" << pairs_ << ",\"overlap\":" << overlap_ << ",\"fa3\":" << fa3_ << ",\"dec_m\":" << dec_m_ << ",\"weights_bytes\":" << w_.total_bytes << ",\"device_mem_total_mib\":" << (mem_total_ >> 20) << ",\"engine_mem_delta_mib\":" << ((mem_free0_ - mem_free1_) >> 20) << ",\"max_active\":" << max_active_ << ",\"head_chunk\":" << head_chunk_ << ",\"attn_flash\":" << attn_flash_ << ",\"fuse\":" << fuse_ << ",\"cross_mode\":" << cross_mode_ << ",\"fa_waves\":" << fa_waves_ << ",\"gemm_plans\":" << plans_json() << ",\"prof\":" << prof_.json() << "}";
        return o.str();
    }

private:
    // ---------------- buffers
    void alloc() {
        const size_t h2 = sizeof(__half);
        const size_t eb = pair_ok() ? 2 : 1;  // encoder pairs: two windows share the qkv / o GEMMs and the attention launch
        e_x_.alloc(eb * T_ENC * D * h2);
        e_h_.alloc(eb * T_ENC * D * h2);
        e_qkv_.alloc(eb * T_ENC * 3 * D * h2);
        e_o_.alloc(eb * T_ENC * D * h2);
        e_t_.alloc(eb * T_ENC * D * h2);
        e_f_.alloc((size_t)T_ENC * FFN * h2);
        // The conv stem runs before the encoder layers on the same stream, so its scratch lives inside layer buffers
        // the stem does not touch (22 MB of GPU memory): mel in e_t, conv1 im2col in e_o, conv1 output in e_qkv,
        // conv2 im2col in e_f. The stem writes only e_x.
        auto alias = [](DevBuf& scratch, const DevBuf& host, size_t n) {
            if (n > host.bytes) throw std::runtime_error("whisper hip: conv-stem scratch does not fit");
            scratch.p = host.p; scratch.bytes = n;
        };
        alias(e_mel_, e_t_, (size_t)N_MELS * N_FRAMES * h2);
        alias(e_col1_, e_o_, (size_t)N_FRAMES * N_MELS * 3 * h2);
        alias(e_h1_, e_qkv_, (size_t)N_FRAMES * D * h2);
        alias(e_col2_, e_f_, (size_t)T_ENC * D * 3 * h2);
        if (!attn_flash_ || attn_check_ == 1) {  // score buffers only for the GEMM-softmax-GEMM path
            e_s_.alloc((size_t)head_chunk_ * T_ENC * T_ENC * sizeof(float));
            e_p_.alloc((size_t)head_chunk_ * T_ENC * T_ENC * h2);
        }
        cross_.alloc((size_t)max_active_ * T_ENC * KVW * h2);
        cross_stride_ = (size_t)T_ENC * KVW;
        slot_stride_ = (size_t)DEC_L * 2 * CTX * D;
        kv_.alloc((size_t)max_active_ * SLOTS_PER_REQ * slot_stride_ * h2);
        const int R = max_active_ * BEAM;
        rmax_ = R;
        // GEMM activation buffers padded to whole decode-GEMM chunks (dec_m_ rows) and zeroed: padding rows are finite
        // and never read back (every row of a GEMM depends only on its own input row).
        const size_t RP = dec_m_ > 0 ? (size_t)((R + dec_m_ - 1) / dec_m_) * dec_m_ : (size_t)R;
        d_x_.alloc(RP * D * h2); d_h_.alloc(RP * D * h2); d_qkv_.alloc(RP * 3 * D * h2);
        d_o_.alloc(RP * D * h2); d_t_.alloc(RP * D * h2); d_q_.alloc(RP * D * h2);
        d_f_.alloc(RP * FFN * h2); d_logits_.alloc(RP * 51866 * h2);
        for (DevBuf* b : {&d_x_, &d_h_, &d_qkv_, &d_o_, &d_t_, &d_q_, &d_f_, &d_logits_}) HIPCHK(hipMemset(b->p, 0, b->bytes));
        d_lp_.alloc((size_t)R * TOPK * 4); d_id_.alloc((size_t)R * TOPK * 4);
        idx_ints_ = 6 * R + 3 * max_active_ * 2 + 3 * max_active_ * BEAM;
        d_idx_.alloc((size_t)idx_ints_ * 4);
        HIPCHK(hipHostMalloc(&h_idx_, (size_t)idx_ints_ * 4, hipHostMallocDefault));
        HIPCHK(hipHostMalloc(&h_lp_, (size_t)R * TOPK * 4, hipHostMallocDefault));
        HIPCHK(hipHostMalloc(&h_id_, (size_t)R * TOPK * 4, hipHostMallocDefault));
        d_sup_.alloc(tok_.suppress.size() * 4 + 4);
        HIPCHK(hipMemcpy(d_sup_.p, tok_.suppress.data(), tok_.suppress.size() * 4, hipMemcpyHostToDevice));
        d_blank_.alloc(tok_.blank.size() * 4 + 4);
        HIPCHK(hipMemcpy(d_blank_.p, tok_.blank.data(), tok_.blank.size() * 4, hipMemcpyHostToDevice));
        d_part_.alloc(vcwk_cross_attn_part_floats(max_active_, H) * sizeof(float));
        d_zero_.alloc(3 * D * sizeof(float));
        HIPCHK(hipMemset(d_zero_.p, 0, d_zero_.bytes));
        {
            std::vector<unsigned int> mask((51866 + 31) / 32, 0u);
            for (int id : tok_.suppress) mask[id >> 5] |= 1u << (id & 31);
            d_supmask_.alloc(mask.size() * 4);
            HIPCHK(hipMemcpy(d_supmask_.p, mask.data(), mask.size() * 4, hipMemcpyHostToDevice));
        }
        if (tok_.blank.size() > 4) throw std::runtime_error("more than 4 blank-suppress ids");
        for (int s = max_active_ - 1; s >= 0; --s) free_req_slots_.push_back(s);
    }

    // ---------------- GEMM helpers (row-major Y[M][N] = X[M][K] * W[N][K]^T, fp16 in/out, fp32 accumulate)
    void linear(const __half* X, const __half* W, __half* Y, int M, int N, int K, hipblasHandle_t hb = nullptr) {
        const float a = 1.f, b = 0.f;
        if (!hb) hb = blas_;
        if (M == T_ENC && !plans_.empty() && !overlap_) {
            auto it = plans_.find(((long)N << 20) | K);
            if (it != plans_.end() && it->second.use_lt) {
                auto& P = it->second;
                BLASCHK(hipblasLtMatmul(lt_, P.op, &a, W, P.la, X, P.lb, &b, Y, P.lc, Y, P.lc, &P.algo, lt_ws_.p, lt_ws_.bytes, st_));
                return;
            }
        }
        BLASCHK(hipblasGemmEx(hb, HIPBLAS_OP_T, HIPBLAS_OP_N, N, M, K, &a, W, HIP_R_16F, K, X, HIP_R_16F, K, &b, Y, HIP_R_16F, N,
                              HIPBLAS_COMPUTE_32F, HIPBLAS_GEMM_DEFAULT));
    }

    // Decoder GEMMs, batch invariant by construction: every hipBLAS call has exactly dec_m_ rows (the live rows padded,
    // more rows split into dec_m_-row chunks), so hipBLAS always runs the same kernel for a given (N, K) and a row's bits
    // depend only on that row, never on how many requests share the step. dec_m_ = 0 restores one call with M = R.
    // Measured before the change (68b600a, test-other, beam 5): c1 == c16 on 2932/2932 but c64 (R up to 160) changed
    // 10/2932 near-tie transcripts.
    void dlinear(const __half* X, const __half* W, __half* Y, int M, int N, int K) {
        if (dec_m_ <= 0) { linear(X, W, Y, M, N, K); return; }
        for (int r0 = 0; r0 < M; r0 += dec_m_) linear(X + (size_t)r0 * K, W, Y + (size_t)r0 * N, dec_m_, N, K);
    }

    void tune_gemms() {
        // Default OFF (refuted on this host): hipBLASLt won the isolated GEMM micro-benchmark for qkv/fc2 but not
        // end to end (CLI c4 15.63 vs 15.83 req/s) and flipped one near-tie transcript. VCW_LT=1 re-enables the tuner.
        if (!(getenv("VCW_LT") && atoi(getenv("VCW_LT")) == 1)) return;
        BLASCHK(hipblasLtCreate(&lt_));
        lt_ws_.alloc(32 << 20);
        const int shapes[][2] = {{3 * D, D}, {D, D}, {FFN, D}, {D, FFN}, {D, 3 * D}, {KVW, D}};
        const int M = T_ENC;
        DevBuf A, B, C; A.alloc((size_t)KVW * FFN * 2 / 2 + (size_t)FFN * D * 2); B.alloc((size_t)M * FFN * 2); C.alloc((size_t)M * KVW * 2);
        HIPCHK(hipMemset(A.p, 0, A.bytes)); HIPCHK(hipMemset(B.p, 0, B.bytes));
        hipEvent_t e0, e1; HIPCHK(hipEventCreate(&e0)); HIPCHK(hipEventCreate(&e1));
        const float one = 1.f, zero = 0.f;
        const int iters = 10;
        for (auto& sh : shapes) {
            int N = sh[0], K = sh[1];
            LtPlan P;
            auto time_it = [&](auto fn) {
                for (int i = 0; i < 2; ++i) fn();
                HIPCHK(hipEventRecord(e0, st_));
                for (int i = 0; i < iters; ++i) fn();
                HIPCHK(hipEventRecord(e1, st_)); HIPCHK(hipEventSynchronize(e1));
                float ms; HIPCHK(hipEventElapsedTime(&ms, e0, e1)); return ms / iters;
            };
            P.ms_blas = time_it([&] {
                BLASCHK(hipblasGemmEx(blas_, HIPBLAS_OP_T, HIPBLAS_OP_N, N, M, K, &one, A.p, HIP_R_16F, K, B.p, HIP_R_16F, K, &zero, C.p, HIP_R_16F, N,
                                      HIPBLAS_COMPUTE_32F, HIPBLAS_GEMM_DEFAULT));
            });
            BLASCHK(hipblasLtMatmulDescCreate(&P.op, HIPBLAS_COMPUTE_32F, HIP_R_32F));
            hipblasOperation_t ta = HIPBLAS_OP_T, tb = HIPBLAS_OP_N;
            BLASCHK(hipblasLtMatmulDescSetAttribute(P.op, HIPBLASLT_MATMUL_DESC_TRANSA, &ta, sizeof(ta)));
            BLASCHK(hipblasLtMatmulDescSetAttribute(P.op, HIPBLASLT_MATMUL_DESC_TRANSB, &tb, sizeof(tb)));
            BLASCHK(hipblasLtMatrixLayoutCreate(&P.la, HIP_R_16F, K, N, K));
            BLASCHK(hipblasLtMatrixLayoutCreate(&P.lb, HIP_R_16F, K, M, K));
            BLASCHK(hipblasLtMatrixLayoutCreate(&P.lc, HIP_R_16F, N, M, N));
            hipblasLtMatmulPreference_t pref; BLASCHK(hipblasLtMatmulPreferenceCreate(&pref));
            size_t wsb = lt_ws_.bytes;
            BLASCHK(hipblasLtMatmulPreferenceSetAttribute(pref, HIPBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES, &wsb, sizeof(wsb)));
            hipblasLtMatmulHeuristicResult_t res[16]; int nres = 0;
            float best = 1e30f;
            if (hipblasLtMatmulAlgoGetHeuristic(lt_, P.op, P.la, P.lb, P.lc, P.lc, pref, 16, res, &nres) == HIPBLAS_STATUS_SUCCESS) {
                for (int i = 0; i < nres; ++i) {
                    auto run = [&] { return hipblasLtMatmul(lt_, P.op, &one, A.p, P.la, B.p, P.lb, &zero, C.p, P.lc, C.p, P.lc, &res[i].algo, lt_ws_.p, wsb, st_); };
                    if (run() != HIPBLAS_STATUS_SUCCESS) continue;
                    float ms = time_it([&] { run(); });
                    if (ms < best) { best = ms; P.algo = res[i].algo; }
                }
            }
            hipblasLtMatmulPreferenceDestroy(pref);
            P.ms_lt = best < 1e29f ? best : 0.f;
            P.use_lt = best < 0.97f * P.ms_blas;  // keep rocBLAS unless hipBLASLt is clearly faster
            plans_[((long)N << 20) | K] = P;
        }
        HIPCHK(hipEventDestroy(e0)); HIPCHK(hipEventDestroy(e1));
        HIPCHK(hipFree(A.p)); HIPCHK(hipFree(B.p)); HIPCHK(hipFree(C.p));
    }

    std::string plans_json() const {
        std::ostringstream o; o << "{"; bool first = true;
        for (auto& kv : plans_) {
            if (!first) o << ","; first = false;
            o << "\"" << (kv.first >> 20) << "x" << (kv.first & 0xfffff) << "\":{\"lt\":" << kv.second.use_lt << ",\"blas_ms\":" << kv.second.ms_blas
              << ",\"lt_ms\":" << kv.second.ms_lt << "}";
        }
        o << "}"; return o.str();
    }

    // ---------------- encoder for one request; writes its cross K/V slot
    void encode(Request& r) {
        auto t0 = clk::now();
        prof_.begin();
        HIPCHK(hipMemcpyAsync(e_mel_.p, r.mel.data(), r.mel.size() * sizeof(__half), hipMemcpyHostToDevice, es_));
        prof_.tick("e.mel_h2d");
        // conv1 (128 -> 1280, k3, pad1) as im2col + GEMM, then GELU
        vcwk_im2col_k3(e_mel_.p, e_col1_.p, N_MELS, N_FRAMES, N_FRAMES, 1, 1, es_);
        linear(e_col1_.as<__half>(), w_.conv1_w, e_h1_.as<__half>(), N_FRAMES, D, N_MELS * 3, eb_);
        vcwk_bias_act(e_h1_.p, w_.conv1_b, N_FRAMES, D, 1, es_);
        // conv2 (1280 -> 1280, k3, stride 2, pad 1), GELU, + positional embedding
        vcwk_im2col_k3(e_h1_.p, e_col2_.p, D, N_FRAMES, T_ENC, 2, 0, es_);
        linear(e_col2_.as<__half>(), w_.conv2_w, e_x_.as<__half>(), T_ENC, D, D * 3, eb_);
        vcwk_conv_gelu_pos(e_x_.p, w_.conv2_b, w_.enc_pos, T_ENC, D, es_);
        prof_.tick("e.conv_stem");
        __half* x = e_x_.as<__half>(); __half* h = e_h_.as<__half>(); __half* qkv = e_qkv_.as<__half>();
        const float scale = 1.0f / 8.0f, one = 1.f, zero = 0.f;
        if (fuse_) { vcwk_layernorm(x, h, w_.enc[0].ln1g, w_.enc[0].ln1b, T_ENC, D, 1e-5f, es_); prof_.tick("e.ln"); }
        for (int l = 0; l < ENC_L; ++l) {
            auto& L = w_.enc[l];
            if (!fuse_) { vcwk_layernorm(x, h, L.ln1g, L.ln1b, T_ENC, D, 1e-5f, es_); prof_.tick("e.ln"); }
            linear(h, L.wqkv, qkv, T_ENC, 3 * D, D, eb_);
            prof_.tick("e.gemm_qkv");
            const bool check_now = attn_check_ == 1 && l == 0 && encodes_ == 0;
            if (attn_check_ == 3 && l == 0 && encodes_ == 0) {  // v3 vs v2 on real data, bitwise
                vcwk_enc_flash_attn2(qkv, L.bqkv, e_t_.p, T_ENC, D, H, 1, scale, 8, es_);
                vcwk_enc_flash_attn3(qkv, L.bqkv, e_o_.p, T_ENC, D, H, 1, scale, es_);
                std::vector<__half> a((size_t)T_ENC * D), b((size_t)T_ENC * D);
                HIPCHK(hipMemcpyAsync(a.data(), e_o_.p, a.size() * 2, hipMemcpyDeviceToHost, es_));
                HIPCHK(hipMemcpyAsync(b.data(), e_t_.p, b.size() * 2, hipMemcpyDeviceToHost, es_));
                HIPCHK(hipStreamSynchronize(es_));
                size_t neq = 0; double mx = 0;
                for (size_t i = 0; i < a.size(); ++i) {
                    neq += std::memcmp(&a[i], &b[i], 2) != 0;
                    mx = std::max(mx, std::fabs((double)__half2float(a[i]) - (double)__half2float(b[i])));
                }
                std::fprintf(stderr, "attn_check v3 vs v2 layer0: differing %zu of %zu (max_abs_diff %.6g)\n", neq, a.size(), mx);
            }
            if (fa_waves_ > 0 && !check_now) {
                if (fa3_) vcwk_enc_flash_attn3(qkv, L.bqkv, e_o_.p, T_ENC, D, H, 1, scale, es_);  // q/v bias folded in
                else vcwk_enc_flash_attn2(qkv, L.bqkv, e_o_.p, T_ENC, D, H, 1, scale, fa_waves_, es_);
                prof_.tick("e.attn_flash2");
            } else {
            vcwk_bias_act(qkv, L.bqkv, T_ENC, 3 * D, 0, es_);
            prof_.tick("e.bias");
            }
            if (fa_waves_ > 0 && !check_now) {
            } else if (attn_flash_ && !check_now) {
                vcwk_enc_flash_attn(qkv, e_o_.p, T_ENC, D, H, 1, scale, es_);
                prof_.tick("e.attn_flash");
            } else {
                for (int h0 = 0; h0 < H; h0 += head_chunk_) {
                    int G = std::min(head_chunk_, H - h0);
                    // S[g][q][k] = (Q_g K_g^T) / 8   (fp32)
                    BLASCHK(hipblasGemmStridedBatchedEx(eb_, HIPBLAS_OP_T, HIPBLAS_OP_N, T_ENC, T_ENC, HD, &scale,
                        qkv + D + h0 * HD, HIP_R_16F, 3 * D, HD, qkv + h0 * HD, HIP_R_16F, 3 * D, HD, &zero,
                        e_s_.p, HIP_R_32F, T_ENC, (long long)T_ENC * T_ENC, G, HIPBLAS_COMPUTE_32F, HIPBLAS_GEMM_DEFAULT));
                    prof_.tick("e.attn_qk");
                    vcwk_softmax_rows(e_s_.as<float>(), e_p_.p, G * T_ENC, T_ENC, es_);
                    prof_.tick("e.attn_softmax");
                    // O[q][h*64+d] = sum_k P[q][k] V[k][d]
                    BLASCHK(hipblasGemmStridedBatchedEx(eb_, HIPBLAS_OP_N, HIPBLAS_OP_N, HD, T_ENC, T_ENC, &one,
                        qkv + 2 * D + h0 * HD, HIP_R_16F, 3 * D, HD, e_p_.p, HIP_R_16F, T_ENC, (long long)T_ENC * T_ENC, &zero,
                        e_o_.as<__half>() + h0 * HD, HIP_R_16F, D, HD, G, HIPBLAS_COMPUTE_32F, HIPBLAS_GEMM_DEFAULT));
                    prof_.tick("e.attn_pv");
                }
                if (attn_check_ && l == 0 && encodes_ == 0) {
                    if (fa_waves_ > 0) vcwk_enc_flash_attn2(qkv, d_zero_.as<float>(), e_t_.p, T_ENC, D, H, 1, scale, fa_waves_, es_);
                    else vcwk_enc_flash_attn(qkv, e_t_.p, T_ENC, D, H, 1, scale, es_);
                    std::vector<__half> a((size_t)T_ENC * D), b((size_t)T_ENC * D);
                    HIPCHK(hipMemcpyAsync(a.data(), e_o_.p, a.size() * 2, hipMemcpyDeviceToHost, es_));
                    HIPCHK(hipMemcpyAsync(b.data(), e_t_.p, b.size() * 2, hipMemcpyDeviceToHost, es_));
                    HIPCHK(hipStreamSynchronize(es_));
                    double mx = 0, sum = 0; size_t neq = 0;
                    for (size_t i = 0; i < a.size(); ++i) {
                        double d = std::fabs((double)__half2float(a[i]) - (double)__half2float(b[i]));
                        mx = std::max(mx, d); sum += d; neq += d != 0;
                    }
                    std::fprintf(stderr, "attn_check layer0: max_abs_diff %.6g mean_abs_diff %.6g differing %zu of %zu\n", mx, sum / a.size(), neq, a.size());
                }
            }
            linear(e_o_.as<__half>(), L.wo, e_t_.as<__half>(), T_ENC, D, D, eb_);
            prof_.tick("e.gemm_o");
            if (fuse_) { vcwk_resid_ln(x, e_t_.p, L.bo, L.ln2g, L.ln2b, h, T_ENC, D, 1e-5f, es_); prof_.tick("e.resid_ln"); }
            else {
                vcwk_bias_residual(x, e_t_.p, L.bo, T_ENC, D, es_);
                prof_.tick("e.resid");
                vcwk_layernorm(x, h, L.ln2g, L.ln2b, T_ENC, D, 1e-5f, es_);
                prof_.tick("e.ln");
            }
            linear(h, L.w1, e_f_.as<__half>(), T_ENC, FFN, D, eb_);
            prof_.tick("e.gemm_fc1");
            vcwk_bias_act(e_f_.p, L.b1, T_ENC, FFN, 1, es_);
            prof_.tick("e.gelu");
            linear(e_f_.as<__half>(), L.w2, e_t_.as<__half>(), T_ENC, D, FFN, eb_);
            prof_.tick("e.gemm_fc2");
            if (fuse_) {
                const float* ng = l + 1 < ENC_L ? w_.enc[l + 1].ln1g : w_.lnpost_g;
                const float* nb = l + 1 < ENC_L ? w_.enc[l + 1].ln1b : w_.lnpost_b;
                vcwk_resid_ln(x, e_t_.p, L.b2, ng, nb, h, T_ENC, D, 1e-5f, es_);
                prof_.tick("e.resid_ln");
            } else {
                vcwk_bias_residual(x, e_t_.p, L.b2, T_ENC, D, es_);
                prof_.tick("e.resid");
            }
        }
        if (!fuse_) vcwk_layernorm(x, h, w_.lnpost_g, w_.lnpost_b, T_ENC, D, 1e-5f, es_);
        __half* ckv = cross_.as<__half>() + (size_t)r.req_slot * cross_stride_;
        if (cross_mode_ == 4) {
            cross_kv(h, ckv);  // head-major + bias
        } else {
            linear(h, w_.wckv, ckv, T_ENC, KVW, D, eb_);
            vcwk_bias_act(ckv, w_.bckv, T_ENC, KVW, 0, es_);
        }
        prof_.tick("e.post_ckv");
        prof_.flush();
        if (profile_) { HIPCHK(hipStreamSynchronize(es_)); enc_ms_ += ms_since(t0); }
        ++encodes_;
    }

    // Encoder pairing (VCW_ENC_PAIR, default on with the default kernel set): two windows are encoded together; the
    // qkv and attention-output GEMMs run once with M = 3000 rows and attention / LayerNorm / residual kernels once over
    // both. Only GEMM shapes whose rows are bitwise identical at M = 1500 and M = 3000 with hipBLAS's default algorithm
    // are shared (tools/gemm_inv.cc on gfx1100: qkv, o, fc1, cross-KV yes; fc2 and conv2 NO, so those stay per window),
    // so every window's encoder output is bitwise the single-window output (checked by VCW_PAIR_CHECK=1).
    // With one request slot two windows are never encoded together, so no pair buffers either.
    bool pair_ok() const { return enc_pair_ && fuse_ && fa_waves_ > 0 && cross_mode_ == 4 && !attn_check_ && !prof_.on && max_active_ >= 2; }

    // Cross-attention K|V of one encoded window into its head-major slot, one decoder layer at a time: the GEMM output of
    // a layer ([T][2D], 7.7 MB) is staged in the FFN buffer, which is free once the encoder layers are done, instead of a
    // dedicated [T][L*2D] buffer (30.7 MB of GPU memory).
    void cross_kv(const __half* h, __half* ckv) {
        static_assert((size_t)FFN >= 2 * D, "FFN buffer stages one layer of cross K|V");
        for (int l = 0; l < DEC_L; ++l) {
            linear(h, w_.wckv + (size_t)l * 2 * D * D, e_f_.as<__half>(), T_ENC, 2 * D, D, eb_);
            vcwk_cross_relayout(e_f_.p, w_.bckv + (size_t)l * 2 * D, ckv + (size_t)l * 2 * D * T_ENC, T_ENC, 1, D, H, es_);
        }
    }

    void conv_stem(const Request& r, __half* x) {
        HIPCHK(hipMemcpyAsync(e_mel_.p, r.mel.data(), r.mel.size() * sizeof(__half), hipMemcpyHostToDevice, es_));
        vcwk_im2col_k3(e_mel_.p, e_col1_.p, N_MELS, N_FRAMES, N_FRAMES, 1, 1, es_);
        linear(e_col1_.as<__half>(), w_.conv1_w, e_h1_.as<__half>(), N_FRAMES, D, N_MELS * 3, eb_);
        vcwk_bias_act(e_h1_.p, w_.conv1_b, N_FRAMES, D, 1, es_);
        vcwk_im2col_k3(e_h1_.p, e_col2_.p, D, N_FRAMES, T_ENC, 2, 0, es_);
        linear(e_col2_.as<__half>(), w_.conv2_w, x, T_ENC, D, D * 3, eb_);
        vcwk_conv_gelu_pos(x, w_.conv2_b, w_.enc_pos, T_ENC, D, es_);
    }

    void encode_pair(Request& r0, Request& r1) {
        auto t0 = clk::now();
        Request* rs[2] = {&r0, &r1};
        const size_t TD = (size_t)T_ENC * D;
        __half* x = e_x_.as<__half>(); __half* h = e_h_.as<__half>(); __half* qkv = e_qkv_.as<__half>();
        __half* o = e_o_.as<__half>(); __half* t = e_t_.as<__half>(); __half* f = e_f_.as<__half>();
        for (int b = 0; b < 2; ++b) conv_stem(*rs[b], x + b * TD);
        const float scale = 1.0f / 8.0f;
        const int R2 = 2 * T_ENC;
        vcwk_layernorm(x, h, w_.enc[0].ln1g, w_.enc[0].ln1b, R2, D, 1e-5f, es_);
        for (int l = 0; l < ENC_L; ++l) {
            auto& L = w_.enc[l];
            linear(h, L.wqkv, qkv, R2, 3 * D, D, eb_);
            if (fa3_) vcwk_enc_flash_attn3(qkv, L.bqkv, o, T_ENC, D, H, 2, scale, es_);
            else vcwk_enc_flash_attn2(qkv, L.bqkv, o, T_ENC, D, H, 2, scale, fa_waves_, es_);
            linear(o, L.wo, t, R2, D, D, eb_);
            vcwk_resid_ln(x, t, L.bo, L.ln2g, L.ln2b, h, R2, D, 1e-5f, es_);
            for (int b = 0; b < 2; ++b) {  // MLP per window (fc2 is not row-invariant across M)
                linear(h + b * TD, L.w1, f, T_ENC, FFN, D, eb_);
                vcwk_bias_act(f, L.b1, T_ENC, FFN, 1, es_);
                linear(f, L.w2, t + b * TD, T_ENC, D, FFN, eb_);
            }
            const float* ng = l + 1 < ENC_L ? w_.enc[l + 1].ln1g : w_.lnpost_g;
            const float* nb = l + 1 < ENC_L ? w_.enc[l + 1].ln1b : w_.lnpost_b;
            vcwk_resid_ln(x, t, L.b2, ng, nb, h, R2, D, 1e-5f, es_);
        }
        for (int b = 0; b < 2; ++b) {
            __half* ckv = cross_.as<__half>() + (size_t)rs[b]->req_slot * cross_stride_;
            cross_kv(h + b * TD, ckv);
        }
        if (profile_) { HIPCHK(hipStreamSynchronize(es_)); enc_ms_ += ms_since(t0); }
        encodes_ += 2;
        ++pairs_;
        if (pair_check_ && pairs_ == 1) {  // first pair: re-encode window 1 alone into a scratch slot and compare bitwise
            HIPCHK(hipStreamSynchronize(es_));
            const size_t n = (size_t)T_ENC * KVW;
            std::vector<__half> a(n), c(n);
            HIPCHK(hipMemcpy(a.data(), cross_.as<__half>() + (size_t)r1.req_slot * cross_stride_, n * 2, hipMemcpyDeviceToHost));
            Request tmp; tmp.mel = r1.mel; tmp.req_slot = r1.req_slot;
            encode(tmp);
            HIPCHK(hipStreamSynchronize(es_));
            HIPCHK(hipMemcpy(c.data(), cross_.as<__half>() + (size_t)r1.req_slot * cross_stride_, n * 2, hipMemcpyDeviceToHost));
            size_t neq = 0;
            for (size_t i = 0; i < n; ++i) neq += std::memcmp(&a[i], &c[i], 2) != 0;
            std::fprintf(stderr, "pair_check: window-1 cross K/V paired vs alone: differing %zu of %zu\n", neq, n);
        }
    }

    // ---------------- one decoder step over every active row
    struct RowRef { Request* r; int beam; };

    // Decode-side setup of an encoded window: its 5 self-KV slots and the prompt beam.
    void start_decode(const std::shared_ptr<Request>& r) {
        int base = r->req_slot * SLOTS_PER_REQ;
        for (int s = SLOTS_PER_REQ - 1; s >= 1; --s) r->free_slots.push_back(base + s);
        Beam b; b.seq = r->prompt; b.slot = base; b.lp = 0.f;
        r->beams = {b};
    }

    // VCW_OVERLAP=1: encoder thread. Encodes admitted windows one at a time on es_ (its own hipBLAS handle and the
    // encoder workspace, which only this thread touches) and hands them back to the conductor through ready_.
    void enc_loop() {
        while (true) {
            std::vector<std::shared_ptr<Request>> rs;
            {
                std::unique_lock<std::mutex> lk(qm_);
                ecv_.wait(lk, [&] { return enc_stop_ || !enc_q_.empty(); });
                if (enc_stop_) return;  // the conductor cancels what is left in enc_q_
                while (!enc_q_.empty() && (int)rs.size() < (pair_ok() ? 2 : 1)) {
                    auto r = enc_q_.front(); enc_q_.pop_front();
                    if (r->job && r->job->cancelled) { ready_.push_back(r); continue; }  // conductor cancels it
                    rs.push_back(r);
                }
            }
            if (rs.empty()) { qcv_.notify_one(); continue; }
            for (auto& r : rs) r->t_admit = clk::now();
            try {
                if (rs.size() == 2) encode_pair(*rs[0], *rs[1]);
                else encode(*rs[0]);
                HIPCHK(hipStreamSynchronize(es_));
            } catch (std::exception& e) {
                for (auto& r : rs) r->error = e.what();
            }
            for (auto& r : rs) r->t_enc_done = clk::now();
            { std::lock_guard<std::mutex> lk(qm_); for (auto& r : rs) ready_.push_back(r); }
            qcv_.notify_one();
        }
    }

    void step(std::vector<Request*>& act) {
        auto t0 = clk::now();
        rowrefs_.clear();
        std::vector<int> tokens, positions, slots, blank;
        std::vector<int> g_row0, g_n, g_slot;
        for (Request* r : act) {
            g_row0.push_back((int)rowrefs_.size()); g_slot.push_back(r->req_slot);
            int nb = (int)r->beams.size();
            g_n.push_back(nb);
            for (int b = 0; b < nb; ++b) {
                auto& bm = r->beams[b];
                rowrefs_.push_back({r, b});
                if (r->phase == 0) {
                    tokens.push_back(bm.seq[r->prompt_pos]); positions.push_back(r->prompt_pos);
                    blank.push_back(r->prompt_pos == PROMPT - 1);
                } else {
                    tokens.push_back(bm.seq.back()); positions.push_back((int)bm.seq.size() - 1);
                    blank.push_back(0);
                }
                slots.push_back(bm.slot);
            }
        }
        const int R = (int)rowrefs_.size(), G = (int)act.size();
        int* hi = h_idx_;
        int o_tok = 0, o_pos = R, o_slot = 2 * R, o_blank = 3 * R, o_g0 = 4 * R, o_gn = 4 * R + G, o_gs = 4 * R + 2 * G;
        std::copy(tokens.begin(), tokens.end(), hi + o_tok); std::copy(positions.begin(), positions.end(), hi + o_pos);
        std::copy(slots.begin(), slots.end(), hi + o_slot); std::copy(blank.begin(), blank.end(), hi + o_blank);
        std::copy(g_row0.begin(), g_row0.end(), hi + o_g0); std::copy(g_n.begin(), g_n.end(), hi + o_gn);
        std::copy(g_slot.begin(), g_slot.end(), hi + o_gs);
        const int nints = 4 * R + 3 * G;
        HIPCHK(hipMemcpyAsync(d_idx_.p, hi, (size_t)nints * 4, hipMemcpyHostToDevice, st_));
        int* di = d_idx_.as<int>();
        __half* x = d_x_.as<__half>(); __half* h = d_h_.as<__half>(); __half* qkv = d_qkv_.as<__half>();
        __half* o = d_o_.as<__half>(); __half* t = d_t_.as<__half>(); __half* q = d_q_.as<__half>(); __half* f = d_f_.as<__half>();
        prof_.begin();
        vcwk_embed(w_.tok_emb, w_.dec_pos, di + o_tok, di + o_pos, x, R, D, st_);
        prof_.tick("d.embed");
        const float scale = 1.0f / 8.0f;
        if (fuse_) { vcwk_layernorm(x, h, w_.dec[0].ln1g, w_.dec[0].ln1b, R, D, 1e-5f, st_); prof_.tick("d.ln"); }
        for (int l = 0; l < DEC_L; ++l) {
            auto& L = w_.dec[l];
            if (!fuse_) { vcwk_layernorm(x, h, L.ln1g, L.ln1b, R, D, 1e-5f, st_); prof_.tick("d.ln"); }
            dlinear(h, L.wqkv, qkv, R, 3 * D, D);
            prof_.tick("d.gemm_qkv");
            vcwk_bias_act(qkv, L.bqkv, R, 3 * D, 0, st_);
            prof_.tick("d.bias");
            vcwk_self_attn(qkv, o, kv_.p, di + o_slot, di + o_pos, l, CTX, slot_stride_, R, D, H, scale, st_);
            prof_.tick("d.self_attn");
            dlinear(o, L.wo, t, R, D, D);
            prof_.tick("d.gemm_o");
            if (fuse_) { vcwk_resid_ln(x, t, L.bo, L.lncg, L.lncb, h, R, D, 1e-5f, st_); prof_.tick("d.resid_ln"); }
            else {
                vcwk_bias_residual(x, t, L.bo, R, D, st_);
                prof_.tick("d.resid");
                vcwk_layernorm(x, h, L.lncg, L.lncb, R, D, 1e-5f, st_);
                prof_.tick("d.ln");
            }
            dlinear(h, L.wq_c, q, R, D, D);
            prof_.tick("d.gemm_qc");
            vcwk_bias_act(q, L.bq_c, R, D, 0, st_);
            prof_.tick("d.bias");
            if (cross_mode_ == 4) vcwk_cross_attn_v4(q, o, cross_.p, di + o_g0, di + o_gn, di + o_gs, G, cross_stride_, l, T_ENC, D, H, scale, d_part_.as<float>(), st_);
            else if (fuse_ && cross_v3_) vcwk_cross_attn_v3(q, o, cross_.p, di + o_g0, di + o_gn, di + o_gs, G, cross_stride_, l, T_ENC, KVW, D, H, scale, d_part_.as<float>(), st_);
            else if (fuse_) vcwk_cross_attn_split(q, o, cross_.p, di + o_g0, di + o_gn, di + o_gs, G, cross_stride_, l, T_ENC, KVW, D, H, scale, d_part_.as<float>(), st_);
            else vcwk_cross_attn(q, o, cross_.p, di + o_g0, di + o_gn, di + o_gs, G, BEAM, cross_stride_, l, T_ENC, KVW, D, H, scale, st_);
            prof_.tick("d.cross_attn");
            dlinear(o, L.wo_c, t, R, D, D);
            prof_.tick("d.gemm_oc");
            if (fuse_) { vcwk_resid_ln(x, t, L.bo_c, L.ln2g, L.ln2b, h, R, D, 1e-5f, st_); prof_.tick("d.resid_ln"); }
            else {
                vcwk_bias_residual(x, t, L.bo_c, R, D, st_);
                prof_.tick("d.resid");
                vcwk_layernorm(x, h, L.ln2g, L.ln2b, R, D, 1e-5f, st_);
                prof_.tick("d.ln");
            }
            dlinear(h, L.w1, f, R, FFN, D);
            prof_.tick("d.gemm_fc1");
            vcwk_bias_act(f, L.b1, R, FFN, 1, st_);
            prof_.tick("d.gelu");
            dlinear(f, L.w2, t, R, D, FFN);
            prof_.tick("d.gemm_fc2");
            if (fuse_) {
                const float* ng = l + 1 < DEC_L ? w_.dec[l + 1].ln1g : w_.lnd_g;
                const float* nb = l + 1 < DEC_L ? w_.dec[l + 1].ln1b : w_.lnd_b;
                vcwk_resid_ln(x, t, L.b2, ng, nb, h, R, D, 1e-5f, st_);
                prof_.tick("d.resid_ln");
            } else {
                vcwk_bias_residual(x, t, L.b2, R, D, st_);
                prof_.tick("d.resid");
            }
        }
        if (!fuse_) { vcwk_layernorm(x, h, w_.lnd_g, w_.lnd_b, R, D, 1e-5f, st_); prof_.tick("d.ln"); }
        dlinear(h, w_.tok_emb, d_logits_.as<__half>(), R, 51866, D);
        prof_.tick("d.gemm_logits");
        if (fuse_) vcwk_logsoftmax_top6_v2(d_logits_.p, R, 51866, d_supmask_.as<unsigned int>(), di + o_blank, d_blank_.as<int>(),
                                          (int)tok_.blank.size(), d_lp_.as<float>(), d_id_.as<int>(), st_);
        else vcwk_logsoftmax_top6(d_logits_.p, R, 51866, d_sup_.as<int>(), (int)tok_.suppress.size(), di + o_blank, d_blank_.as<int>(),
                                 (int)tok_.blank.size(), d_lp_.as<float>(), d_id_.as<int>(), st_);
        prof_.tick("d.topk");
        HIPCHK(hipMemcpyAsync(h_lp_, d_lp_.p, (size_t)R * TOPK * 4, hipMemcpyDeviceToHost, st_));
        HIPCHK(hipMemcpyAsync(h_id_, d_id_.p, (size_t)R * TOPK * 4, hipMemcpyDeviceToHost, st_));
        HIPCHK(hipStreamSynchronize(st_));
        prof_.flush();
        ++steps_; rows_ += R;
        if (profile_) step_ms_ += ms_since(t0);
        // ---- host: advance each request
        copy_dst_.clear(); copy_src_.clear(); copy_len_.clear();
        int row = 0;
        for (Request* r : act) {
            int nb = (int)r->beams.size();
            advance(*r, row);
            row += nb;
        }
        if (!copy_dst_.empty()) {
            int P = (int)copy_dst_.size();
            std::copy(copy_dst_.begin(), copy_dst_.end(), hi); std::copy(copy_src_.begin(), copy_src_.end(), hi + P);
            std::copy(copy_len_.begin(), copy_len_.end(), hi + 2 * P);
            HIPCHK(hipMemcpyAsync(d_idx_.p, hi, (size_t)3 * P * 4, hipMemcpyHostToDevice, st_));
            vcwk_kv_copy(kv_.p, di, di + P, di + 2 * P, P, slot_stride_, DEC_L, CTX, D, st_);
            HIPCHK(hipStreamSynchronize(st_));  // h_idx_ is reused next step
        }
    }

    // OpenAI BeamSearchDecoder.update for one audio, given its rows' top-6 candidates.
    void advance(Request& r, int row0) {
        if (r.phase == 0) {
            if (r.prompt_pos < PROMPT - 1) { r.prompt_pos++; return; }
            r.phase = 1;  // logits of the last prompt token: first sampling step (all 5 reference beams are identical)
        }
        if (r.greedy) {
            // GreedyDecoder.update at T=0: argmax of the filtered logits = top-1 of the fused log-softmax/top-k kernel
            // (higher value first, lower id on ties = torch.argmax's first maximal index; log-softmax is monotonic).
            const float* lp = h_lp_ + (size_t)row0 * TOPK;
            const int* id = h_id_ + (size_t)row0 * TOPK;
            const int t = (id[0] >= 0 && id[0] < 51866 && std::isfinite(lp[0])) ? id[0] : tok_.eot;
            Beam& b = r.beams[0];
            b.seq.push_back(t);
            b.lp += lp[0];
            r.n_sampled++;
            if (t == tok_.eot) {  // completed: the one sequence (ending in EOT) is the result
                r.finished.push_back({b.seq, b.lp});
                r.beams.clear();
                finish(r);
            } else if (r.n_sampled >= SAMPLE_LEN) {
                finish(r);  // finalize pads with EOT (GreedyDecoder.finalize)
            }
            return;
        }
        const int nb = (int)r.beams.size();
        struct Cand { std::vector<int> seq; float score; int src; };
        std::vector<Cand> cands;
        std::map<std::vector<int>, size_t> where;
        for (int b = 0; b < nb; ++b) {
            const float* lp = h_lp_ + (size_t)(row0 + b) * TOPK;
            const int* id = h_id_ + (size_t)(row0 + b) * TOPK;
            for (int k = 0; k < TOPK; ++k) {
                if (id[k] < 0 || id[k] >= 51866 || !std::isfinite(lp[k])) continue;
                std::vector<int> s = r.beams[b].seq; s.push_back(id[k]);
                float sc = r.beams[b].lp + lp[k];
                auto it = where.find(s);
                if (it == where.end()) { where.emplace(s, cands.size()); cands.push_back({std::move(s), sc, b}); }
                else { cands[it->second].score = sc; cands[it->second].src = b; }
            }
        }
        std::stable_sort(cands.begin(), cands.end(), [](const Cand& a, const Cand& b) { return a.score > b.score; });
        std::vector<Beam> next;
        std::vector<std::pair<std::vector<int>, float>> newly;
        for (auto& c : cands) {
            if (c.seq.back() == tok_.eot) newly.push_back({c.seq, c.score});
            else {
                Beam nbm; nbm.seq = c.seq; nbm.lp = c.score; nbm.slot = c.src;  // temporarily the source beam index
                next.push_back(std::move(nbm));
                if ((int)next.size() == BEAM) break;
            }
        }
        // newly finished: already in score order; add while the candidate list is not full
        for (auto& nf : newly) {
            if ((int)r.finished.size() >= BEAM) break;
            r.finished.push_back(nf);
        }
        r.n_sampled++;
        // KV slot assignment with 5 slots per request (no spare set): a new beam whose source is itself keeps its
        // slot; the first other consumer of an old slot nobody kept takes that slot over (move, no copy); every further
        // consumer copies into an old slot that no new beam references (its contents are dead) or a never-used slot.
        // Copies = 5 - distinct sources = number of dead slots, so 5 slots always suffice. KV bytes are unchanged.
        std::vector<int> old_slots(nb);
        for (int b = 0; b < nb; ++b) old_slots[b] = r.beams[b].slot;
        const int nn = (int)next.size();
        std::vector<char> owned(nb, 0);
        std::vector<int> new_slots(nn, -1);
        for (int j = 0; j < nn; ++j) if (j < nb && next[j].slot == j) { new_slots[j] = old_slots[j]; owned[j] = 1; }
        for (int j = 0; j < nn; ++j) {
            if (new_slots[j] >= 0) continue;
            int src = next[j].slot;
            if (!owned[src]) { new_slots[j] = old_slots[src]; owned[src] = 1; }
        }
        for (int b = 0; b < nb; ++b) if (!owned[b]) r.free_slots.push_back(old_slots[b]);
        const int len = (int)r.beams[0].seq.size();  // positions written so far for every current beam
        for (int j = 0; j < nn; ++j) {
            if (new_slots[j] >= 0) continue;
            int fs = r.free_slots.back(); r.free_slots.pop_back();
            copy_dst_.push_back(fs); copy_src_.push_back(old_slots[next[j].slot]); copy_len_.push_back(len);
            new_slots[j] = fs;
        }
        for (int j = 0; j < nn; ++j) next[j].slot = new_slots[j];
        r.beams.swap(next);
        bool complete = (int)r.finished.size() >= BEAM || r.n_sampled >= SAMPLE_LEN || r.beams.empty();
        if (complete) finish(r);
    }

    void finish(Request& r) {
        // finalize: top up with unfinished beams (descending sum logprob), then rank by sum_lp / length
        if ((int)r.finished.size() < BEAM) {
            std::vector<int> order(r.beams.size());
            for (size_t i = 0; i < order.size(); ++i) order[i] = (int)i;
            std::stable_sort(order.begin(), order.end(), [&](int a, int b) { return r.beams[a].lp > r.beams[b].lp; });
            for (int j : order) {
                std::vector<int> s = r.beams[j].seq; s.push_back(tok_.eot);
                bool dup = false;
                for (auto& fsq : r.finished) if (fsq.first == s) { fsq.second = r.beams[j].lp; dup = true; }
                if (!dup) r.finished.push_back({s, r.beams[j].lp});
                if ((int)r.finished.size() >= BEAM) break;
            }
        }
        double best = -INFINITY; int bi = -1;
        for (size_t i = 0; i < r.finished.size(); ++i) {
            auto& s = r.finished[i].first;
            int n = 0;
            for (size_t k = PROMPT; k < s.size() && s[k] != tok_.eot; ++k) ++n;
            double score = n > 0 ? (double)r.finished[i].second / n : -INFINITY;
            if (score > best) { best = score; bi = (int)i; }
        }
        std::string out;
        int nt = 0;
        if (bi >= 0) {
            auto& s = r.finished[bi].first;
            for (size_t k = PROMPT; k < s.size() && s[k] != tok_.eot; ++k) {
                ++nt;
                if (s[k] < (int)vocab_.size() && s[k] < tok_.eot) out += vocab_[s[k]];
            }
        }
        r.text = out;  // stripped once, after all windows of the request are joined
        r.n_tokens = nt;
        r.phase = 2;
    }

    void release(Request& r) {
        if (r.req_slot >= 0) { free_req_slots_.push_back(r.req_slot); r.req_slot = -1; }
        r.t_done = clk::now();
        if (r.t_admit == clk::time_point{}) r.t_admit = r.t_enc_done = r.t_done;
        {
            std::lock_guard<std::mutex> lk(r.m);
            r.done = true;
        }
        r.cv.notify_all();
        if (r.error.empty()) completed_++;
        segment_done(r);
    }

    void cancel_window(Request& r, const char* why) {
        r.cancelled = true; r.error = why; release(r);
    }

    void loop() {
        std::vector<std::shared_ptr<Request>> active, dropped;
        while (true) {
            std::vector<std::shared_ptr<Request>> admit, ready;
            {
                std::unique_lock<std::mutex> lk(qm_);
                if (active.empty())
                    qcv_.wait(lk, [&] {
                        return stop_ || !ready_.empty() ||
                               (!pending_.empty() && !free_req_slots_.empty() && encoding_ < max_active_);
                    });
                if (stop_) break;
                for (auto it = pending_.begin(); it != pending_.end();) {  // cancelled before admission
                    if ((*it)->job && (*it)->job->cancelled) { dropped.push_back(*it); it = pending_.erase(it); }
                    else ++it;
                }
                while (!pending_.empty() && !free_req_slots_.empty() &&
                       (int)(active.size() + admit.size()) + encoding_ < max_active_) {
                    auto r = pending_.front(); pending_.pop_front();
                    r->req_slot = free_req_slots_.back(); free_req_slots_.pop_back();
                    admit.push_back(r);
                }
                if (overlap_) {
                    for (auto& r : admit) enc_q_.push_back(r);
                    encoding_ += (int)admit.size();
                    ready.assign(ready_.begin(), ready_.end());
                    ready_.clear();
                }
            }
            if (overlap_) {
                if (!admit.empty()) ecv_.notify_one();
                admit.clear();
                for (auto& r : ready) {  // encoded on the encoder stream (synchronised there): join the decode set
                    encoding_--;
                    if (!r->error.empty()) { release(*r); continue; }
                    if (r->job && r->job->cancelled) { cancel_window(*r, "cancelled"); continue; }
                    start_decode(r);
                    active.push_back(r);
                }
                ready.clear();
            }
            for (auto& r : dropped) cancel_window(*r, "cancelled");
            dropped.clear();
            for (auto& r : admit) {
                try {
                    r->t_admit = clk::now();
                    encode(*r);
                    r->t_enc_done = clk::now();
                    start_decode(r);
                    active.push_back(r);
                } catch (std::exception& e) {
                    r->error = e.what(); r->t_enc_done = clk::now(); release(*r);
                }
            }
            if (active.empty()) continue;
            std::vector<Request*> act;
            for (auto& r : active) act.push_back(r.get());
            try {
                step(act);
            } catch (std::exception& e) {
                for (auto& r : active) { r->error = e.what(); release(*r); }
                active.clear();
                continue;
            }
            std::vector<std::shared_ptr<Request>> keep;
            for (auto& r : active) {
                if (r->phase == 2) release(*r);
                else if (r->job && r->job->cancelled) cancel_window(*r, "cancelled");  // stops at a step boundary
                else keep.push_back(r);
            }
            active.swap(keep);
        }
        // shutdown: every queued and active window ends as cancelled, so every job gets its done callback
        std::deque<std::shared_ptr<Request>> rest;
        if (overlap_) {
            { std::lock_guard<std::mutex> lk(qm_); enc_stop_ = true; }
            ecv_.notify_all();
            if (enc_thread_.joinable()) enc_thread_.join();
            std::lock_guard<std::mutex> lk(qm_);
            for (auto& r : enc_q_) rest.push_back(r);
            for (auto& r : ready_) rest.push_back(r);
            enc_q_.clear(); ready_.clear();
        }
        { std::lock_guard<std::mutex> lk(qm_); for (auto& r : pending_) rest.push_back(r); pending_.clear(); }
        for (auto& r : rest) cancel_window(*r, "cancelled (shutdown)");
        for (auto& r : active) cancel_window(*r, "cancelled (shutdown)");
    }

    int max_active_;
    Tokens tok_;
    std::vector<std::string> vocab_;
    std::unique_ptr<MelFront> mel_;
    hipStream_t st_ = nullptr;
    hipblasHandle_t blas_ = nullptr;
    hipStream_t es_ = nullptr;        // encoder stream (== st_ unless VCW_OVERLAP=1)
    hipblasHandle_t eb_ = nullptr;    // encoder hipBLAS handle (== blas_ unless VCW_OVERLAP=1)
    bool overlap_ = false;
    bool fa3_ = true;
    bool enc_pair_ = true, pair_check_ = false;
    long pairs_ = 0;
    int dec_m_ = 80;
    std::deque<std::shared_ptr<Request>> enc_q_, ready_;  // overlap mode, guarded by qm_
    std::condition_variable ecv_;
    bool enc_stop_ = false;
    int encoding_ = 0;                // conductor-only: admitted windows not yet back from the encoder thread
    std::thread enc_thread_;
    Weights w_;
    int head_chunk_ = 4;
    size_t mem_free0_ = 0, mem_free1_ = 0, mem_total_ = 0;
    long max_samples_ = 3600L * 16000;
    bool attn_flash_ = true, fuse_ = true, cross_v3_ = true;
    int attn_check_ = 0;
    int fa_waves_ = 8;
    int cross_mode_ = 4;
    bool profile_ = false;
    OpProf prof_;
    hipblasLtHandle_t lt_ = nullptr;
    DevBuf lt_ws_;
    std::map<long, LtPlan> plans_;
    DevBuf e_mel_, e_col1_, e_h1_, e_col2_, e_x_, e_h_, e_qkv_, e_o_, e_t_, e_f_, e_s_, e_p_;
    DevBuf cross_, kv_;
    size_t cross_stride_ = 0, slot_stride_ = 0;
    DevBuf d_part_, d_supmask_, d_zero_;
    DevBuf d_x_, d_h_, d_qkv_, d_o_, d_t_, d_q_, d_f_, d_logits_, d_lp_, d_id_, d_idx_, d_sup_, d_blank_;
    int rmax_ = 0, idx_ints_ = 0;
    int* h_idx_ = nullptr; float* h_lp_ = nullptr; int* h_id_ = nullptr;
    std::vector<RowRef> rowrefs_;
    std::vector<int> copy_dst_, copy_src_, copy_len_;
    std::vector<int> free_req_slots_;
    std::mutex qm_;
    std::condition_variable qcv_;
    std::deque<std::shared_ptr<Request>> pending_;
    bool stop_ = false;
    std::thread thread_;
    std::mutex mm_;
    std::condition_variable mcv_;
    std::deque<std::shared_ptr<Job>> mel_q_;
    std::unordered_map<uint64_t, std::shared_ptr<Job>> jobs_;
    std::vector<std::thread> mel_threads_;
    bool mel_stop_ = false;
    std::atomic<uint64_t> next_job_{1};
    double load_ms_ = 0;
    std::atomic<long> completed_{0};
    long steps_ = 0, rows_ = 0, encodes_ = 0;
    double enc_ms_ = 0, step_ms_ = 0;
};

}  // namespace

namespace vcwh {
std::unique_ptr<Engine> create(const Options& opt) { return std::make_unique<EngineImpl>(opt); }
}  // namespace vcwh

// The lane's standalone parity C ABI (vcwhisper.h: build_hip.sh -> libvcwhisper.so + vcw_cli). Not compiled into the
// Multimodal.cpp plugin: the CPU and CUDA Whisper backends export C symbols of the same names in their standalone builds.
#if defined(VCW_STANDALONE_ABI)
struct vcw_engine { std::unique_ptr<vcwh::Engine> e; };

extern "C" {

vcw_engine* vcw_create(const char* model_path, const char* tokens_path, int max_active, char* err, int errlen) {
    try {
        vcwh::Options o;
        o.model_path = model_path; o.tokens_path = tokens_path ? tokens_path : "";
        o.max_active = max_active > 0 ? max_active : 16;
        o.mel_threads = getenv("VCW_MEL_THREADS") ? atoi(getenv("VCW_MEL_THREADS")) : 4;
        auto* h = new vcw_engine{vcwh::create(o)};
        return h;
    } catch (std::exception& ex) {
        if (err && errlen > 0) { std::snprintf(err, errlen, "%s", ex.what()); }
        return nullptr;
    }
}

int vcw_transcribe_pcm16(vcw_engine* h, const int16_t* pcm, int n, char* text, int cap, double* tm) {
    std::string out;
    int rc;
    try {
        if (n < 0) throw std::runtime_error("negative length");
        std::vector<float> x(n);
        for (int i = 0; i < n; ++i) x[i] = pcm[i] / 32768.0f;
        vcwh::Result r = h->e->transcribe(std::move(x), vcwh::Prompt{});
        out = r.text;
        rc = r.status == vcwh::Result::kOk ? 0 : r.status == vcwh::Result::kTooLong ? -2 : -3;
        if (tm) for (int i = 0; i < 6; ++i) tm[i] = r.timings_ms[i];
    } catch (std::exception& ex) { out = ex.what(); rc = -9; }
    if (text && cap > 0) std::snprintf(text, cap, "%s", out.c_str());
    return rc;
}

int vcw_stats(vcw_engine* h, char* out, int cap) {
    std::string s = h->e->stats_json();
    if (out && cap > 0) std::snprintf(out, cap, "%s", s.c_str());
    return 0;
}

void vcw_destroy(vcw_engine* h) {
    if (!h) return;
    h->e->shutdown();
    delete h;
}

}  // extern "C"
#endif  // VCW_STANDALONE_ABI

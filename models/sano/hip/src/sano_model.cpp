// Multimodal.cpp Sano model: GGUF/config loading, host token stages, scalar reference.
#include "sano_model.h"

#include <nlohmann/json.hpp>

#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <fcntl.h>
#include <immintrin.h>
#include <fstream>
#include <stdexcept>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

namespace vc::sano {

// ---------------------------------------------------------------- GGUF -----
namespace {
struct Reader {
    const uint8_t * p;
    size_t n, o = 0;
    template <class T> T get() {
        if (o + sizeof(T) > n) throw std::runtime_error("gguf: truncated");
        T v;
        std::memcpy(&v, p + o, sizeof(T));
        o += sizeof(T);
        return v;
    }
    std::string str() {
        const auto len = get<uint64_t>();
        if (o + len > n) throw std::runtime_error("gguf: truncated string");
        std::string s(reinterpret_cast<const char *>(p + o), len);
        o += len;
        return s;
    }
    void skip_value(uint32_t type, std::string * as_string, uint64_t * as_u64) {
        switch (type) {
        case 0: case 1: case 7: o += 1; break;
        case 2: case 3: o += 2; break;
        case 4: { auto v = get<uint32_t>(); if (as_u64) *as_u64 = v; break; }
        case 5: case 6: o += 4; break;
        case 10: { auto v = get<uint64_t>(); if (as_u64) *as_u64 = v; break; }
        case 11: case 12: o += 8; break;
        case 8: { auto s = str(); if (as_string) *as_string = std::move(s); break; }
        case 9: {
            const auto et = get<uint32_t>();
            const auto cnt = get<uint64_t>();
            for (uint64_t i = 0; i < cnt; ++i) skip_value(et, nullptr, nullptr);
            break;
        }
        default: throw std::runtime_error("gguf: unknown kv type");
        }
    }
};
}  // namespace

Gguf::Gguf(const std::string & path) {
    const int fd = ::open(path.c_str(), O_RDONLY);
    if (fd < 0) throw std::runtime_error("gguf: cannot open " + path);
    struct stat st {};
    if (fstat(fd, &st) != 0) { ::close(fd); throw std::runtime_error("gguf: stat failed"); }
    bytes_ = static_cast<size_t>(st.st_size);
    map_ = mmap(nullptr, bytes_, PROT_READ, MAP_PRIVATE, fd, 0);
    ::close(fd);
    if (map_ == MAP_FAILED) { map_ = nullptr; throw std::runtime_error("gguf: mmap failed"); }
    Reader r{static_cast<const uint8_t *>(map_), bytes_};
    if (r.get<uint32_t>() != 0x46554747u) throw std::runtime_error("gguf: bad magic");
    const auto version = r.get<uint32_t>();
    if (version < 2) throw std::runtime_error("gguf: unsupported version");
    const auto n_tensors = r.get<uint64_t>();
    const auto n_kv = r.get<uint64_t>();
    uint64_t alignment = 32;
    for (uint64_t i = 0; i < n_kv; ++i) {
        const auto key = r.str();
        const auto type = r.get<uint32_t>();
        std::string s;
        uint64_t u = 0;
        r.skip_value(type, &s, &u);
        if (type == 8) strings_[key] = s;
        if (key == "general.alignment") alignment = u;
    }
    struct Info { std::string name; std::vector<int64_t> dims; uint32_t type; uint64_t off; };
    std::vector<Info> infos;
    for (uint64_t i = 0; i < n_tensors; ++i) {
        Info info;
        info.name = r.str();
        const auto nd = r.get<uint32_t>();
        for (uint32_t d = 0; d < nd; ++d) info.dims.push_back(static_cast<int64_t>(r.get<uint64_t>()));
        info.type = r.get<uint32_t>();
        info.off = r.get<uint64_t>();
        infos.push_back(std::move(info));
    }
    const size_t data_start = (r.o + alignment - 1) / alignment * alignment;
    for (auto & info : infos) {
        if (info.type != 0) throw std::runtime_error("gguf: only F32 tensors are supported: " + info.name);
        size_t count = 1;
        for (auto d : info.dims) count *= static_cast<size_t>(d);
        if (data_start + info.off + count * 4 > bytes_) throw std::runtime_error("gguf: tensor out of range");
        GgufTensor t;
        t.dims = info.dims;
        t.count = count;
        t.data = reinterpret_cast<const float *>(static_cast<const uint8_t *>(map_) + data_start + info.off);
        tensors_.emplace(info.name, std::move(t));
    }
}

Gguf::~Gguf() {
    if (map_ != nullptr) munmap(map_, bytes_);
}

const GgufTensor & Gguf::at(const std::string & name) const {
    const auto it = tensors_.find(name);
    if (it == tensors_.end()) throw std::runtime_error("sano: missing tensor " + name);
    return it->second;
}

std::string Gguf::string_kv(const std::string & key) const {
    const auto it = strings_.find(key);
    return it == strings_.end() ? std::string() : it->second;
}

// --------------------------------------------------------------- config ----
SanoConfig load_config(const std::string & path) {
    std::ifstream in(path);
    if (!in) throw std::runtime_error("sano: cannot open config " + path);
    const auto j = nlohmann::json::parse(in);
    SanoConfig c;
    c.sample_rate = j.at("sample_rate").get<int>();
    c.espeak_voice = j.value("espeak_voice", std::string("en-us"));
    // audio.cpp: static_cast<double>(root.require("duration_length_scale").as_f32())
    c.duration_length_scale = static_cast<double>(j.at("duration_length_scale").get<float>());
    const auto & d = j.at("duration");
    c.duration_vocab = d.at("vocab_size").get<int>();
    c.duration_hidden = d.at("hidden").get<int>();
    c.duration_depth = d.at("depth").get<int>();
    c.duration_kernel = d.at("kernel").get<int>();
    c.duration_max_tokens = d.at("max_tokens").get<int>();
    c.duration_max_frames = d.at("max_duration").get<int>();
    const auto & a = j.at("acoustic");
    c.acoustic_vocab = a.at("vocab_size").get<int>();
    c.acoustic_hidden = a.at("hidden").get<int>();
    c.acoustic_depth = a.at("depth").get<int>();
    c.acoustic_token_depth = a.at("token_depth").get<int>();
    c.acoustic_kernel = a.at("kernel").get<int>();
    c.acoustic_out = a.at("out_channels").get<int>();
    const auto & dec = j.at("decoder");
    const auto ch = dec.at("channels");
    for (int i = 0; i < 4; ++i) c.channels[i] = ch.at(i).get<int>();
    c.post_filter_channels = dec.value("post_filter_channels", 0);
    for (const char * key : {"stage0_branches", "stage1_branches", "stage2_branches"}) {
        const auto br = dec.at(key);
        if (br.size() != 3 || br[0] != 0 || br[1] != 1 || br[2] != 2)
            throw std::runtime_error("sano: only all-3-branch residual banks are implemented");
    }
    if (c.post_filter_channels != 0) throw std::runtime_error("sano: post filter voices are not implemented");
    if (j.contains("adapter") && !j.at("adapter").is_null())
        throw std::runtime_error("sano: acoustic output adapters are not implemented");
    for (const auto & [k, v] : j.at("phoneme_id_map").items())
        c.phoneme_id_map[k] = v.is_array() ? v.at(0).get<int32_t>() : v.get<int32_t>();
    if (c.channels[0] != 192 || c.channels[1] != 96 || c.channels[2] != 48 || c.channels[3] != 24 ||
        c.acoustic_hidden != 64 || c.acoustic_out != 192 || c.acoustic_kernel != 5 || c.acoustic_depth != 4)
        throw std::runtime_error("sano: the HIP kernels are instantiated for the amy geometry only");
    return c;
}

// -------------------------------------------------------------- weights ----
namespace {
ConvW conv(const Gguf & g, const std::string & prefix) {
    const auto & w = g.at(prefix + ".weight");
    const auto & b = g.at(prefix + ".bias");
    if (w.dims.size() != 3) throw std::runtime_error("sano: conv rank " + prefix);
    ConvW c;
    c.k = static_cast<int>(w.dims[0]);
    c.cin = static_cast<int>(w.dims[1]);
    c.cout = static_cast<int>(w.dims[2]);
    c.w.assign(w.data, w.data + w.count);  // ggml (K, Cin, Cout) == torch [Cout][Cin][K]
    c.b.assign(b.data, b.data + b.count);
    if (static_cast<int>(c.b.size()) != c.cout) throw std::runtime_error("sano: bias " + prefix);
    return c;
}
ConvTW convt(const Gguf & g, const std::string & prefix) {
    const auto & w = g.at(prefix + ".weight");
    const auto & b = g.at(prefix + ".bias");
    ConvTW c;
    c.k = static_cast<int>(w.dims[0]);
    c.cout = static_cast<int>(w.dims[1]);
    c.cin = static_cast<int>(w.dims[2]);
    c.w.assign(w.data, w.data + w.count);  // ggml (K, Cout, Cin) == torch [Cin][Cout][K]
    c.b.assign(b.data, b.data + b.count);
    return c;
}
ResBlockW block(const Gguf & g, const std::string & prefix) {
    ResBlockW r;
    r.conv1 = conv(g, prefix + ".net.0");
    r.conv2 = conv(g, prefix + ".net.2");
    r.scale = g.at(prefix + ".scale").data[0];
    return r;
}
std::vector<float> table(const Gguf & g, const std::string & name) {
    const auto & t = g.at(name);
    return std::vector<float>(t.data, t.data + t.count);
}
}  // namespace

SanoWeights load_weights(const Gguf & g, const SanoConfig & c) {
    SanoWeights w;
    w.dur_embedding = table(g, "duration.embedding.weight");
    w.dur_input_proj = conv(g, "duration.input_proj");
    for (int i = 0; i < c.duration_depth; ++i) w.dur_blocks.push_back(block(g, "duration.blocks." + std::to_string(i)));
    w.dur_output = conv(g, "duration.output");
    w.ac_embedding = table(g, "acoustic.embedding.weight");
    w.ac_token_input_proj = conv(g, "acoustic.token_input_proj");
    for (int i = 0; i < c.acoustic_token_depth; ++i)
        w.ac_token_blocks.push_back(block(g, "acoustic.token_blocks." + std::to_string(i)));
    w.ac_frame_input_proj = conv(g, "acoustic.frame_input_proj");
    for (int i = 0; i < c.acoustic_depth; ++i)
        w.ac_frame_blocks.push_back(block(g, "acoustic.frame_blocks." + std::to_string(i)));
    w.ac_output = conv(g, "acoustic.output");
    w.dec_pre = conv(g, "decoder.pre");
    for (int s = 0; s < 3; ++s) {
        w.dec_up[s] = convt(g, "decoder.up" + std::to_string(s));
        for (int b = 0; b < 3; ++b) {
            const std::string p = "decoder.res" + std::to_string(s) + ".0.blocks." + std::to_string(b);
            w.dec_res[s][b][0] = conv(g, p + ".conv1");
            w.dec_res[s][b][1] = conv(g, p + ".conv2");
        }
    }
    w.dec_post = conv(g, "decoder.post");
    if (g.tensor_count() != 108) throw std::runtime_error("sano: expected 108 tensors for amy");
    return w;
}

// ----------------------------------------------------------- host math -----
void linspace01(float * dst, int64_t n) {
    if (n <= 0) return;
    if (n == 1) { dst[0] = 0.0F; return; }
    const auto step = 1.0F / static_cast<float>(n - 1);
    const int64_t half = n / 2;
    for (int64_t i = 0; i < half; ++i) dst[i] = step * static_cast<float>(i);
    for (int64_t i = half; i < n; ++i) dst[i] = std::fma(-step, static_cast<float>(n - 1 - i), 1.0F);
}

namespace {
inline float silu(float x) { return x / (1.0F + std::exp(-x)); }

// 'same' conv1d over channel-major x[cin][T]: out = conv + bias (ggml order: sum, then + b).
void conv_same(const ConvW & c, const float * x, int64_t T, float * out, int dilation = 1) {
    const int pad = dilation * (c.k / 2);
    std::vector<float> acc(static_cast<size_t>(T));
    for (int co = 0; co < c.cout; ++co) {
        std::fill(acc.begin(), acc.end(), 0.0F);
        for (int ci = 0; ci < c.cin; ++ci) {
            const float * xr = x + static_cast<int64_t>(ci) * T;
            for (int k = 0; k < c.k; ++k) {
                const float wv = c.w[(static_cast<size_t>(co) * c.cin + ci) * c.k + k];
                const int64_t shift = static_cast<int64_t>(k) * dilation - pad;
                const int64_t t0 = std::max<int64_t>(0, -shift);
                const int64_t t1 = std::min<int64_t>(T, T - shift);
                float * a = acc.data();
                const float * xs = xr + shift;
                for (int64_t t = t0; t < t1; ++t) a[t] += wv * xs[t];
            }
        }
        float * o = out + static_cast<int64_t>(co) * T;
        const float bv = c.b[co];
        for (int64_t t = 0; t < T; ++t) o[t] = acc[t] + bv;
    }
}

// AVX2 'same' conv (dilation 1) for the host token stages. Register block: NC output channels x 24
// time steps (3 ymm) per inner loop, input copied once into a zero-padded buffer. Per output the FMA
// order is the same as conv_same (ci outer, k inner, fused multiply-add, then + bias), so the result is
// bit-identical to the scalar loop (checked by sano_bench --check-host). Before: 4.3 ms of host stages
// per request on one Zen 2 thread (screen-vc-v2-001 metrics); the scalar loop re-loads and re-stores
// the accumulator row for every (ci, k), so it is load/store-bound, not FMA-bound.
template <int NC>
void conv_same_avx2_block(const ConvW & c, const float * xp, int64_t W, int64_t T, int64_t Tp, int co0, float * out) {
    const int K = c.k, CIN = c.cin;
    for (int64_t t0 = 0; t0 < Tp; t0 += 24) {
        __m256 a[NC][3];
        for (int q = 0; q < NC; ++q) a[q][0] = a[q][1] = a[q][2] = _mm256_setzero_ps();
        for (int ci = 0; ci < CIN; ++ci) {
            const float * xr = xp + static_cast<int64_t>(ci) * W + t0;
            const float * wr = c.w.data() + (static_cast<size_t>(co0) * CIN + ci) * K;
            for (int k = 0; k < K; ++k) {
                const __m256 x0 = _mm256_loadu_ps(xr + k);
                const __m256 x1 = _mm256_loadu_ps(xr + k + 8);
                const __m256 x2 = _mm256_loadu_ps(xr + k + 16);
                for (int q = 0; q < NC; ++q) {
                    const __m256 wv = _mm256_broadcast_ss(wr + static_cast<size_t>(q) * CIN * K + k);
                    a[q][0] = _mm256_fmadd_ps(wv, x0, a[q][0]);
                    a[q][1] = _mm256_fmadd_ps(wv, x1, a[q][1]);
                    a[q][2] = _mm256_fmadd_ps(wv, x2, a[q][2]);
                }
            }
        }
        for (int q = 0; q < NC; ++q) {
            alignas(32) float tmp[24];
            const __m256 bv = _mm256_set1_ps(c.b[co0 + q]);
            _mm256_store_ps(tmp, _mm256_add_ps(a[q][0], bv));
            _mm256_store_ps(tmp + 8, _mm256_add_ps(a[q][1], bv));
            _mm256_store_ps(tmp + 16, _mm256_add_ps(a[q][2], bv));
            const int64_t n = std::min<int64_t>(24, T - t0);
            std::memcpy(out + static_cast<int64_t>(co0 + q) * T + t0, tmp, static_cast<size_t>(n) * sizeof(float));
        }
    }
}

void conv_same_fast(const ConvW & c, const float * x, int64_t T, float * out) {
    const int pad = c.k / 2;
    const int64_t Tp = (T + 23) / 24 * 24;
    const int64_t W = Tp + 2 * pad;
    thread_local std::vector<float> xp;
    xp.assign(static_cast<size_t>(c.cin) * W, 0.0F);
    for (int ci = 0; ci < c.cin; ++ci)
        std::memcpy(xp.data() + static_cast<int64_t>(ci) * W + pad, x + static_cast<int64_t>(ci) * T,
                    static_cast<size_t>(T) * sizeof(float));
    int co0 = 0;
    for (; co0 + 4 <= c.cout; co0 += 4) conv_same_avx2_block<4>(c, xp.data(), W, T, Tp, co0, out);
    for (; co0 < c.cout; ++co0) conv_same_avx2_block<1>(c, xp.data(), W, T, Tp, co0, out);
}

bool g_host_scalar = std::getenv("SANO_HOST_SCALAR") != nullptr;  // A/B switch for screens
inline void conv_host(const ConvW & c, const float * x, int64_t T, float * out) {
    if (g_host_scalar) conv_same(c, x, T, out);
    else conv_same_fast(c, x, T, out);
}

// x + scale * conv2(silu(conv1(x))), in place on h[64][T].
template <class Conv>
void res_block_with(Conv conv, const ResBlockW & r, std::vector<float> & h, int64_t T, std::vector<float> & t1,
                    std::vector<float> & t2) {
    const size_t n = static_cast<size_t>(r.conv1.cout) * T;
    t1.resize(n);
    t2.resize(n);
    conv(r.conv1, h.data(), T, t1.data());
    for (auto & v : t1) v = silu(v);
    conv(r.conv2, t1.data(), T, t2.data());
    for (size_t i = 0; i < n; ++i) h[i] = h[i] + t2[i] * r.scale;
}
void res_block(const ResBlockW & r, std::vector<float> & h, int64_t T, std::vector<float> & t1,
               std::vector<float> & t2) {
    res_block_with([](const ConvW & c, const float * x, int64_t TT, float * o) { conv_same(c, x, TT, o); }, r, h, T,
                   t1, t2);
}
void res_block_host(const ResBlockW & r, std::vector<float> & h, int64_t T, std::vector<float> & t1,
                    std::vector<float> & t2) {
    res_block_with([](const ConvW & c, const float * x, int64_t TT, float * o) { conv_host(c, x, TT, o); }, r, h, T,
                   t1, t2);
}

std::vector<int32_t> clamp_ids(const std::vector<int32_t> & ids, int vocab) {
    const int32_t fallback = 59 < vocab ? 59 : 0;
    std::vector<int32_t> out(ids.size());
    for (size_t i = 0; i < ids.size(); ++i) out[i] = (ids[i] < 0 || ids[i] >= vocab) ? fallback : ids[i];
    return out;
}

// embedding [hidden][T] rows, then extra feature rows -> input projection (k1) -> blocks.
std::vector<float> token_trunk(const std::vector<float> & emb, int hidden, const std::vector<int32_t> & ids,
                               const std::vector<float> & feats, int feat_rows, const ConvW & proj,
                               const std::vector<ResBlockW> & blocks) {
    const int64_t T = static_cast<int64_t>(ids.size());
    std::vector<float> x(static_cast<size_t>(hidden + feat_rows) * T);
    for (int c = 0; c < hidden; ++c)
        for (int64_t t = 0; t < T; ++t) x[c * T + t] = emb[static_cast<size_t>(ids[t]) * hidden + c];
    std::copy(feats.begin(), feats.end(), x.begin() + static_cast<int64_t>(hidden) * T);
    std::vector<float> h(static_cast<size_t>(proj.cout) * T), t1, t2;
    conv_host(proj, x.data(), T, h.data());
    for (const auto & b : blocks) res_block_host(b, h, T, t1, t2);
    return h;
}
}  // namespace

std::vector<float> HostStages::log_durations(const std::vector<int32_t> & ids_in) const {
    const auto ids = clamp_ids(ids_in, c_.duration_vocab);
    const int64_t T = static_cast<int64_t>(ids.size());
    std::vector<float> feats(static_cast<size_t>(3 * T));
    linspace01(feats.data(), T);
    const auto hint = static_cast<float>(std::log1p(static_cast<double>(T)) /
                                         std::log1p(static_cast<double>(c_.duration_max_tokens)));
    std::fill_n(feats.begin() + T, T, hint);
    std::fill_n(feats.begin() + 2 * T, T, 1.0F);
    const auto h = token_trunk(w_.dur_embedding, c_.duration_hidden, ids, feats, 3, w_.dur_input_proj, w_.dur_blocks);
    std::vector<float> out(static_cast<size_t>(T));
    conv_host(w_.dur_output, h.data(), T, out.data());
    return out;
}

PreparedSegment HostStages::prepare(const std::vector<int32_t> & ids, float speaking_rate) const {
    PreparedSegment seg;
    const int64_t T = static_cast<int64_t>(ids.size());
    if (T <= 0) throw std::runtime_error("sano: empty token sequence");
    seg.tokens = T;
    // -- durations: exp -> clamp_min(1) -> *scale -> rint -> clamp, in double (audio.cpp round_durations)
    const auto logd = log_durations(ids);
    const double scale = c_.duration_length_scale * static_cast<double>(speaking_rate);
    const int64_t max_total = static_cast<int64_t>(c_.duration_max_tokens) * c_.duration_max_frames;
    seg.durations.resize(static_cast<size_t>(T));
    int64_t frames = 0;
    for (int64_t i = 0; i < T; ++i) {
        double v = std::exp(static_cast<double>(logd[i]));
        if (!std::isfinite(v)) throw std::runtime_error("sano: non-finite duration");
        if (v < 1.0) v = 1.0;
        v = std::rint(v * scale);
        if (v < 1.0) v = 1.0;
        if (v > static_cast<double>(c_.duration_max_frames)) v = static_cast<double>(c_.duration_max_frames);
        seg.durations[i] = static_cast<int64_t>(v);
        frames += seg.durations[i];
    }
    if (frames < 1 || frames > max_total) throw std::runtime_error("sano: frame total out of range");
    seg.frames = frames;
    // -- token stage
    const auto ac_ids = clamp_ids(ids, c_.acoustic_vocab);
    std::vector<float> tfeats(static_cast<size_t>(2 * T));
    linspace01(tfeats.data(), T);
    double max_d = 1.0;
    for (auto d : seg.durations) max_d = std::max(max_d, static_cast<double>(d));
    const double log_max = std::log1p(max_d);
    for (int64_t t = 0; t < T; ++t)
        tfeats[T + t] = static_cast<float>(std::log1p(static_cast<double>(seg.durations[t])) / log_max);
    const auto ctx = token_trunk(w_.ac_embedding, c_.acoustic_hidden, ac_ids, tfeats, 2, w_.ac_token_input_proj,
                                 w_.ac_token_blocks);
    // -- expand_context + frame_features into [67][frames]
    const int H = c_.acoustic_hidden;
    seg.frame_input.resize(static_cast<size_t>(H + 3) * frames);
    float * fi = seg.frame_input.data();
    for (int c = 0; c < H; ++c) {
        const float * row = ctx.data() + static_cast<int64_t>(c) * T;
        float * o = fi + static_cast<int64_t>(c) * frames;
        int64_t at = 0;
        for (int64_t t = 0; t < T; ++t)
            for (int64_t j = 0; j < seg.durations[t]; ++j) o[at++] = row[t];
    }
    float * fpos = fi + static_cast<int64_t>(H) * frames;
    linspace01(fpos, frames);
    float * tpos = fpos + frames;
    float * dpos = tpos + frames;
    const int64_t denom = T > 1 ? T - 1 : 1;
    int64_t at = 0;
    for (int64_t t = 0; t < T; ++t) {
        const int64_t count = seg.durations[t];
        const auto position = static_cast<float>(static_cast<double>(t) / static_cast<double>(denom));
        for (int64_t j = 0; j < count; ++j) {
            tpos[at] = position;
            dpos[at] = count == 1 ? 0.0F : static_cast<float>(static_cast<double>(j) / static_cast<double>(count - 1));
            ++at;
        }
    }
    return seg;
}

// ---------------------------------------------------- scalar reference -----
namespace {
inline float lrelu(float x, float s) { return x > 0.0F ? x : s * x; }

std::vector<float> convt_ref(const ConvTW & c, const std::vector<float> & x, int64_t Tin, int stride, int pad) {
    const int64_t Tout = Tin * stride;
    std::vector<float> out(static_cast<size_t>(c.cout) * Tout, 0.0F);
    for (int ci = 0; ci < c.cin; ++ci)
        for (int64_t m = 0; m < Tin; ++m) {
            const float xv = x[ci * Tin + m];
            for (int co = 0; co < c.cout; ++co)
                for (int k = 0; k < c.k; ++k) {
                    const int64_t t = m * stride + k - pad;
                    if (t < 0 || t >= Tout) continue;
                    out[co * Tout + t] += xv * c.w[(static_cast<size_t>(ci) * c.cout + co) * c.k + k];
                }
        }
    for (int co = 0; co < c.cout; ++co)
        for (int64_t t = 0; t < Tout; ++t) out[co * Tout + t] += c.b[co];
    return out;
}
}  // namespace

std::vector<float> reference_decoder(const SanoWeights & w, const SanoConfig & c, const std::vector<float> & fin,
                                     int64_t F) {
    (void)c;
    std::vector<float> h(static_cast<size_t>(64) * F), t1, t2;
    conv_same(w.ac_frame_input_proj, fin.data(), F, h.data());
    for (const auto & b : w.ac_frame_blocks) res_block(b, h, F, t1, t2);
    std::vector<float> lat(static_cast<size_t>(192) * F);
    conv_same(w.ac_output, h.data(), F, lat.data());
    std::vector<float> x(static_cast<size_t>(192) * F);
    conv_same(w.dec_pre, lat.data(), F, x.data());
    static const int strides[3] = {8, 8, 4}, pads[3] = {4, 4, 2};
    static const int dil1[3] = {1, 2, 3}, dil2[3] = {2, 6, 12};
    int64_t T = F;
    for (int s = 0; s < 3; ++s) {
        for (auto & v : x) v = lrelu(v, 0.1F);
        x = convt_ref(w.dec_up[s], x, T, strides[s], pads[s]);
        T *= strides[s];
        const int C = w.dec_up[s].cout;
        const size_t n = static_cast<size_t>(C) * T;
        std::vector<float> sum(n), a(n), y1(n), y2(n);
        for (int b = 0; b < 3; ++b) {
            for (size_t i = 0; i < n; ++i) a[i] = lrelu(x[i], 0.1F);
            conv_same(w.dec_res[s][b][0], a.data(), T, y1.data(), dil1[b]);
            for (size_t i = 0; i < n; ++i) y1[i] = y1[i] + x[i];
            for (size_t i = 0; i < n; ++i) a[i] = lrelu(y1[i], 0.1F);
            conv_same(w.dec_res[s][b][1], a.data(), T, y2.data(), dil2[b]);
            for (size_t i = 0; i < n; ++i) {
                const float v = y2[i] + y1[i];
                sum[i] = b == 0 ? v : sum[i] + v;
            }
        }
        for (size_t i = 0; i < n; ++i) sum[i] = sum[i] * (1.0F / 3.0F);
        x.swap(sum);
    }
    for (auto & v : x) v = lrelu(v, 0.01F);
    std::vector<float> audio(static_cast<size_t>(T));
    conv_same(w.dec_post, x.data(), T, audio.data());
    for (auto & v : audio) v = std::tanh(v);
    return audio;
}

}  // namespace vc::sano

// SPDX-License-Identifier: Apache-2.0
// SanoTTS piperlite forward pass. Op order follows audio.cpp pin 44ec8089
// (graph_common.h, piper_runtime.cpp), which mirrors the numpy reference.
#include "model.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <initializer_list>
#include <sstream>
#include <stdexcept>
#include <string_view>
#include <thread>
#if defined(__unix__) || defined(__APPLE__)
#if defined(__unix__) || defined(__APPLE__)
#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>
#endif
#endif

#include "json.h"

namespace sano {
namespace {

// ---- minimal GGUF v3 reader (F32 tensors only) ----------------------------
// The file is memory-mapped read-only (POSIX); tensors are read in place and packed once. Before sano-phone
// updated the whole file was copied through std::istreambuf_iterator, one byte per iteration with vector
// regrowth, which dominated phone model-load time (23-41 ms vs audio.cpp's 8-20 ms). Same bytes either way.
struct FileView {
    const uint8_t * p = nullptr;
    size_t n = 0;
    void * map = nullptr;
    std::vector<uint8_t> copy;  // fallback when mmap is unavailable
    explicit FileView(const std::string & path) {
#if defined(__unix__) || defined(__APPLE__)
        const int fd = ::open(path.c_str(), O_RDONLY | O_CLOEXEC);
        if (fd < 0) throw std::runtime_error("cannot open " + path);
        struct stat st {};
        if (::fstat(fd, &st) != 0) { ::close(fd); throw std::runtime_error("cannot stat " + path); }
        n = size_t(st.st_size);
        if (n > 0) {
            void * m = ::mmap(nullptr, n, PROT_READ, MAP_PRIVATE, fd, 0);
            if (m != MAP_FAILED) {
                map = m;
                p = static_cast<const uint8_t *>(m);
            }
        }
        ::close(fd);
        if (map) return;
#endif
        std::FILE * f = std::fopen(path.c_str(), "rb");
        if (!f) throw std::runtime_error("cannot open " + path);
        std::fseek(f, 0, SEEK_END);
        const long len = std::ftell(f);
        std::fseek(f, 0, SEEK_SET);
        copy.resize(len > 0 ? size_t(len) : 0);
        const size_t got = copy.empty() ? 0 : std::fread(copy.data(), 1, copy.size(), f);
        std::fclose(f);
        if (got != copy.size()) throw std::runtime_error("short read " + path);
        p = copy.data();
        n = copy.size();
    }
    ~FileView() {
#if defined(__unix__) || defined(__APPLE__)
        if (map) ::munmap(map, n);
#endif
    }
    FileView(const FileView &) = delete;
    FileView & operator=(const FileView &) = delete;
    size_t size() const { return n; }
    const uint8_t & operator[](size_t i) const { return p[i]; }
    const uint8_t * data() const { return p; }
};

uint64_t checked_integer(const json::Value & value, uint64_t max, const std::string & field) {
    if (value.kind != json::Value::Number || !std::isfinite(value.num) || value.num < 0 ||
        value.num > double(max) || std::floor(value.num) != value.num)
        throw std::runtime_error("invalid PiperLite " + field);
    return uint64_t(value.num);
}

float from_half(uint16_t bits) {
    const int exponent = (bits >> 10) & 31;
    const int fraction = bits & 1023;
    if (exponent == 31) throw std::runtime_error("nonfinite PiperLite FP16 tensor");
    const auto value = exponent ? std::ldexp(float(1024 + fraction), exponent - 25) : std::ldexp(float(fraction), -24);
    return bits & 0x8000 ? -value : value;
}

struct Gguf {
    FileView data;
    struct T {
        std::vector<uint64_t> dims;
        uint32_t type = 0;
        uint64_t offset = 0;
        size_t raw_count = 0;
        std::vector<float> widened;
    };
    std::unordered_map<std::string, T> tensors;
    size_t data_start = 0;
    bool raw = false;

    Gguf(const std::string & path, const json::Value & manifest) : data(path), raw(manifest.kind != json::Value::Null) {
        if (raw) {
            read_raw(manifest);
            return;
        }
        size_t o = 0;
        auto need = [&](size_t n) { if (o + n > data.size()) throw std::runtime_error("truncated GGUF"); };
        auto u32 = [&] { need(4); uint32_t v; std::memcpy(&v, &data[o], 4); o += 4; return v; };
        auto u64 = [&] { need(8); uint64_t v; std::memcpy(&v, &data[o], 8); o += 8; return v; };
        auto str = [&] { uint64_t n = u64(); need(n); std::string s(reinterpret_cast<const char *>(&data[o]), n); o += n; return s; };
        if (data.size() < 4 || std::memcmp(data.data(), "GGUF", 4) != 0) throw std::runtime_error("not a GGUF file");
        o = 4;
        if (u32() != 3) throw std::runtime_error("unsupported GGUF version");
        const uint64_t nt = u64(), nkv = u64();
        uint32_t alignment = 32;
        std::function<void(uint32_t)> skip = [&](uint32_t t) {
            static const size_t sz[] = {1, 1, 2, 2, 4, 4, 4, 1, 0, 0, 8, 8, 8};
            if (t == 8) { str(); return; }
            if (t == 9) { uint32_t at = u32(); uint64_t n = u64(); for (uint64_t i = 0; i < n; ++i) skip(at); return; }
            if (t > 12) throw std::runtime_error("bad GGUF kv type");
            need(sz[t]); o += sz[t];
        };
        for (uint64_t i = 0; i < nkv; ++i) {
            const std::string k = str();
            const uint32_t t = u32();
            if (k == "general.alignment" && t == 4) alignment = u32();
            else skip(t);
        }
        for (uint64_t i = 0; i < nt; ++i) {
            const std::string name = str();
            T t;
            const uint32_t nd = u32();
            for (uint32_t d = 0; d < nd; ++d) t.dims.push_back(u64());
            t.type = u32();
            t.offset = u64();
            tensors.emplace(name, std::move(t));
        }
        data_start = (o + alignment - 1) / alignment * alignment;
    }

    void read_raw(const json::Value & manifest) {
        if (checked_integer(manifest.at("weights_size_bytes"), data.size(), "weights size") != data.size())
            throw std::runtime_error("PiperLite weights do not match the manifest size");
        std::vector<std::pair<size_t, size_t>> extents;
        const auto & components = manifest.at("components");
        for (const std::string component : {"duration", "acoustic", "decoder"}) {
            const auto & entries = components.at(component).at("tensors");
            if (entries.kind != json::Value::Array || entries.arr.empty())
                throw std::runtime_error("missing raw PiperLite " + component + " tensors");
            for (const auto & entry : entries.arr) {
                const auto & name = entry.at("name").str;
                const auto & shape = entry.at("shape");
                if (name.empty() || entry.at("dtype").str != "float16" || shape.kind != json::Value::Array ||
                    shape.arr.empty() || shape.arr.size() > 4)
                    throw std::runtime_error("invalid raw PiperLite tensor: " + name);
                const auto offset = checked_integer(entry.at("offset_bytes"), data.size(), name + " offset");
                const auto count_limit = (data.size() - offset) / 2;
                T tensor;
                size_t count = 1;
                for (auto it = shape.arr.rbegin(); it != shape.arr.rend(); ++it) {
                    const auto dim = checked_integer(*it, count_limit, name + " dimension");
                    if (dim == 0 || count > count_limit / dim)
                        throw std::runtime_error("raw PiperLite tensor out of range: " + name);
                    count *= dim;
                    tensor.dims.push_back(dim);
                }
                const auto bytes = count * 2;
                if (checked_integer(entry.at("nbytes"), data.size(), name + " size") != bytes)
                    throw std::runtime_error("raw PiperLite tensor size mismatch: " + name);
                extents.emplace_back(offset, offset + bytes);
                tensor.offset = offset;
                tensor.raw_count = count;
                if (!tensors.emplace(component + "." + name, std::move(tensor)).second)
                    throw std::runtime_error("duplicate raw PiperLite tensor: " + name);
            }
        }
        std::sort(extents.begin(), extents.end());
        for (size_t i = 1; i < extents.size(); ++i) {
            if (extents[i].first < extents[i - 1].second)
                throw std::runtime_error("overlapping raw PiperLite tensors");
        }
        for (auto & entry : tensors) {
            auto & tensor = entry.second;
            tensor.widened.resize(tensor.raw_count);
            for (size_t i = 0; i < tensor.raw_count; ++i) {
                const auto * src = data.data() + tensor.offset + 2 * i;
                tensor.widened[i] = from_half(uint16_t(src[0]) | (uint16_t(src[1]) << 8));
            }
        }
    }

    const float * f32(const std::string & name, size_t expect_elems) const {
        auto it = tensors.find(name);
        if (it == tensors.end()) throw std::runtime_error("missing tensor " + name);
        if (raw) {
            const auto & values = it->second.widened;
            if (expect_elems && values.size() != expect_elems) throw std::runtime_error("unexpected size for " + name);
            return values.data();
        }
        if (it->second.type != 0) throw std::runtime_error("tensor is not F32: " + name);
        size_t n = 1;
        for (auto d : it->second.dims) n *= d;
        if (expect_elems && n != expect_elems) throw std::runtime_error("unexpected size for " + name);
        const size_t off = data_start + it->second.offset;
        if (off + n * 4 > data.size()) throw std::runtime_error("tensor out of range: " + name);
        return reinterpret_cast<const float *>(&data[off]);
    }
    bool has(const std::string & name) const { return tensors.count(name) != 0; }
    // Releases the resident pages of a tensor that was copied out (packed), so the mapped file and the packed copy
    // are never both fully resident: peak RSS during load ~ one copy of the weights, not two.
    void drop(const float * p, size_t elems) const {
#if defined(__unix__) || defined(__APPLE__)
        if (raw || !data.map) return;
        const uintptr_t page = 4096, a = (reinterpret_cast<uintptr_t>(p) + page - 1) & ~(page - 1),
                        b = (reinterpret_cast<uintptr_t>(p + elems)) & ~(page - 1);
        if (b > a) ::madvise(reinterpret_cast<void *>(a), b - a, MADV_DONTNEED);
#else
        (void)p; (void)elems;
#endif
    }
    std::vector<uint64_t> dims(const std::string & name) const {
        auto it = tensors.find(name);
        if (it == tensors.end()) throw std::runtime_error("missing tensor " + name);
        return it->second.dims;
    }
};

std::string read_file(const std::string & path) {
    std::ifstream f(path, std::ios::binary);
    if (!f) throw std::runtime_error("cannot open " + path);
    std::stringstream ss;
    ss << f.rdbuf();
    return ss.str();
}

int64_t i64(const json::Value & v, const char * k) { return int64_t(v.at(k).num); }

json::Value raw_config(const json::Value & manifest, const std::string & phonemes_path, const RawVoicePack & raw) {
    if (manifest.at("format").str != "roota.raw-fp16.v1" || manifest.at("package_name").str != raw.package ||
        manifest.at("sample_rate").num != 22050 || manifest.at("hop_length").num != 256)
        throw std::runtime_error("raw PiperLite package identity, version or audio format does not match");
    const auto & components = manifest.at("components");
    const auto & duration = components.at("duration").at("config");
    const auto & acoustic = components.at("acoustic").at("config");
    const auto & decoder = components.at("decoder").at("config");
    if (duration.at("architecture").str != "duration_conv" || acoustic.at("architecture").str != "token_context" ||
        decoder.at("variant").str != "piperlite" || decoder.at("activation").str != "leaky_relu" ||
        decoder.at("res_layers").num != 1)
        throw std::runtime_error("unsupported raw PiperLite graph");
    const auto enabled = [](const json::Value & config, const char * name) {
        const auto * value = config.find(name);
        return value && (value->num != 0 || value->b || !value->arr.empty() || !value->obj.empty() || !value->str.empty());
    };
    if (enabled(acoustic, "output_adapter") || enabled(acoustic, "base_config") || enabled(decoder, "stage_affine") ||
        enabled(decoder, "factorized_pre_rank") || enabled(decoder, "stage_projection_bottlenecks") ||
        enabled(decoder, "piper_res_factor_rank_ratio") || enabled(decoder, "pre_tanh_repair_channels") ||
        enabled(decoder, "post_filter_channels") || enabled(duration, "pause_preserve_scale") ||
        enabled(duration, "long_preserve_scale"))
        throw std::runtime_error("unsupported raw PiperLite graph options");

    if (const auto * target = duration.find("target_duration_scale"); target && target->num != 1)
        throw std::runtime_error("unsupported raw PiperLite duration target scale");

    const auto phonemes = json::parse(read_file(phonemes_path));
    const auto * type = phonemes.find("phoneme_type");
    const auto & espeak = phonemes.at("espeak").at("voice");
    if ((type && type->str != "espeak") || espeak.str.empty() || phonemes.at("audio").at("sample_rate").num != 22050)
        throw std::runtime_error("unsupported raw PiperLite phoneme configuration");
    if (enabled(phonemes, "phoneme_map"))
        throw std::runtime_error("raw PiperLite phoneme substitutions are unsupported");
    json::Value config;
    config.kind = json::Value::Object;
    config.obj["graph"].kind = json::Value::String;
    config.obj["graph"].str = "piperlite";
    config.obj["voice"].kind = json::Value::String;
    config.obj["voice"].str = raw.voice;
    config.obj["language"] = manifest.at("language");
    config.obj["sample_rate"] = manifest.at("sample_rate");
    config.obj["espeak_voice"] = espeak;
    const auto & scale = manifest.at("inference").at("duration_length_scale");
    if (scale.kind != json::Value::Number || !std::isfinite(scale.num) || scale.num <= 0 || scale.num > 10)
        throw std::runtime_error("invalid raw PiperLite duration scale");
    config.obj["duration_length_scale"] = scale;
    auto shape = [](const json::Value & source, std::initializer_list<const char *> keys, bool has_kernel) {
        json::Value result;
        result.kind = json::Value::Object;
        for (const char * key : keys) {
            const auto & n = source.at(key);
            if (checked_integer(n, 65535, key) == 0 && std::string_view(key) != "token_depth")
                throw std::runtime_error(std::string("empty raw PiperLite dimension: ") + key);
            result.obj[key] = n;
        }
        if (has_kernel) {
            const auto & kernel = source.at("kernel_size");
            if (checked_integer(kernel, 65535, "kernel_size") % 2 == 0)
                throw std::runtime_error("raw PiperLite convolution needs an odd kernel");
            result.obj["kernel"] = kernel;
        }
        return result;
    };
    config.obj["duration"] = shape(duration, {"vocab_size", "hidden", "depth", "max_tokens", "max_duration"}, true);
    config.obj["acoustic"] = shape(acoustic, {"vocab_size", "hidden", "depth", "token_depth", "out_channels"}, true);
    config.obj["decoder"] = decoder;
    const auto & channels = decoder.at("channels");
    if (channels.kind != json::Value::Array || channels.arr.size() != 4 ||
        std::any_of(channels.arr.begin(), channels.arr.end(), [](const json::Value & n) { return checked_integer(n, 65535, "channels") == 0; }))
        throw std::runtime_error("invalid raw PiperLite decoder channels");

    const auto & ids = phonemes.at("phoneme_id_map");
    if (ids.kind != json::Value::Object || ids.obj.empty()) throw std::runtime_error("empty raw PiperLite vocabulary");
    auto & map = config.obj["phoneme_id_map"];
    map.kind = json::Value::Object;
    for (const auto & [symbol, values] : ids.obj) {
        if (values.kind != json::Value::Array || values.arr.size() != 1)
            throw std::runtime_error("raw PiperLite phonemes need one ID per symbol");
        checked_integer(values.arr.front(), 65535, "phoneme ID");
        map.obj[symbol] = values.arr.front();
    }
    return config;
}

// torch.linspace(0, 1, n) with exact CPU-kernel float semantics (audio.cpp graph_common.h).
void linspace01(float * dst, int64_t n) {
    if (n <= 0) return;
    if (n == 1) { dst[0] = 0.0F; return; }
    const auto step = 1.0F / static_cast<float>(n - 1);
    const int64_t half = n / 2;
    for (int64_t i = 0; i < half; ++i) dst[i] = step * static_cast<float>(i);
    for (int64_t i = half; i < n; ++i) dst[i] = std::fma(-step, static_cast<float>(n - 1 - i), 1.0F);
}

// Pre-packed weight file (sano-phone updated): the same GGUF v3 container, written by Model::write_packed from the
// packed ConvW (k::pack_conv), with "<prefix>.wp" = the [co/4][ci][k][4] block and "<prefix>.bp" = the bias padded
// to cout_pad; embeddings and scales keep their names. Loading copies each tensor once (no repack), so the weights
// are byte-identical to packing the original GGUF at load time.
k::ConvW load_packed(const Gguf & g, const std::string & prefix, int cout, int cin, int kk) {
    k::ConvW p;
    p.cout = cout;
    p.cin = cin;
    p.k = kk;
    p.cout_pad = (cout + 3) / 4 * 4;
    const size_t nw = size_t(p.cout_pad) * size_t(cin) * size_t(kk), nb = size_t(p.cout_pad);
    const float * w = g.f32(prefix + ".wp", nw);
    const float * b = g.f32(prefix + ".bp", nb);
    p.wp.assign(w, w + nw);
    p.bias.assign(b, b + nb);
    g.drop(w, nw);
    return p;
}

k::ConvW load_conv(const Gguf & g, const std::string & prefix, int cout, int cin, int kk) {
    if (g.has(prefix + ".wp")) return load_packed(g, prefix, cout, cin, kk);
    const float * w = g.f32(prefix + ".weight", size_t(cout) * cin * kk);
    k::ConvW p = k::pack_conv(w, g.f32(prefix + ".bias", size_t(cout)), cout, cin, kk);
    g.drop(w, size_t(cout) * cin * kk);
    return p;
}

// Kernel width of a conv: from the original weight's dims, or from the packed block's size.
int kernel_of(const Gguf & g, const std::string & prefix, int cout, int cin) {
    if (g.has(prefix + ".wp")) {
        const auto d = g.dims(prefix + ".wp");
        size_t n = 1;
        for (auto x : d) n *= x;
        return int(n / (size_t((cout + 3) / 4 * 4) * size_t(cin)));
    }
    return int(g.dims(prefix + ".weight")[0]);
}

FrontW load_front(const Gguf & g, const char * emb, const char * proj, const char * blocks, const char * out,
                  int64_t vocab, int64_t hidden, int64_t depth, int64_t kernel, int feat_rows) {
    FrontW f;
    f.vocab = vocab;
    f.hidden = hidden;
    const float * e = g.f32(emb, size_t(vocab * hidden));
    f.embedding.assign(e, e + vocab * hidden);
    g.drop(e, size_t(vocab * hidden));
    f.input_proj = load_conv(g, proj, int(hidden), int(hidden) + feat_rows, 1);
    for (int64_t b = 0; b < depth; ++b) {
        const std::string p = std::string(blocks) + std::to_string(b);
        ResBlockW r;
        r.c1 = load_conv(g, p + ".net.0", int(hidden), int(hidden), int(kernel));
        r.c2 = load_conv(g, p + ".net.2", int(hidden), int(hidden), int(kernel));
        r.scale = g.f32(p + ".scale", 1)[0];
        f.blocks.push_back(std::move(r));
    }
    if (out) f.output = load_conv(g, out, 1, int(hidden), 1);
    return f;
}

constexpr int kBankKernels[3] = {3, 5, 7};
constexpr int kBankD1[3] = {1, 2, 3};
constexpr int kBankD2[3] = {2, 6, 12};
constexpr int32_t kSchwaFallbackId = 59;
constexpr int kPostFilterChannels = 8;
constexpr int kPostFilterKernel = 9;
constexpr const char * kPostFilterInput = "decoder.post_filter.in_conv";
constexpr const char * kPostFilterConv1 = "decoder.post_filter.units.0.conv1";
constexpr const char * kPostFilterConv2 = "decoder.post_filter.units.0.conv2";
constexpr const char * kPostFilterUnitScale = "decoder.post_filter.units.0.scale";
constexpr const char * kPostFilterOutput = "decoder.post_filter.out_conv";

int round24(int64_t v) { return int((v + 23) / 24 * 24); }

size_t frame_storage_size(const Config & c, int frames) {
    // The acoustic output and the decoder pre output can have different channel counts.
    const size_t rows = 4 * size_t(c.ac_hidden) + 3 + size_t(c.ac_out) + size_t(c.channels[0]);
    return k::stride_for(frames) * rows;
}

}  // namespace

Model::Model(const std::string & weights_path, const std::string & config_path, const RawVoicePack & raw) {
    const bool is_raw = !raw.manifest.empty();
    const json::Value manifest = is_raw ? json::parse(read_file(raw.manifest)) : json::Value{};
    const json::Value root = is_raw ? raw_config(manifest, config_path, raw) : json::parse(read_file(config_path));
    if (root.at("graph").str != "piperlite") throw std::runtime_error("only the piperlite graph is supported");
    cfg_.voice = root.at("voice").str;
    cfg_.language = root.at("language").str;
    cfg_.espeak_voice = root.at("espeak_voice").str;
    cfg_.sample_rate = i64(root, "sample_rate");
    cfg_.length_scale = static_cast<double>(static_cast<float>(root.at("duration_length_scale").num));
    const auto & d = root.at("duration");
    cfg_.dur_vocab = i64(d, "vocab_size"); cfg_.dur_hidden = i64(d, "hidden"); cfg_.dur_depth = i64(d, "depth");
    cfg_.dur_kernel = i64(d, "kernel"); cfg_.max_tokens = i64(d, "max_tokens"); cfg_.max_duration = i64(d, "max_duration");
    const auto & a = root.at("acoustic");
    cfg_.ac_vocab = i64(a, "vocab_size"); cfg_.ac_hidden = i64(a, "hidden"); cfg_.ac_depth = i64(a, "depth");
    cfg_.ac_token_depth = i64(a, "token_depth"); cfg_.ac_kernel = i64(a, "kernel"); cfg_.ac_out = i64(a, "out_channels");
    const auto & dec = root.at("decoder");
    for (const auto & c : dec.at("channels").arr) cfg_.channels.push_back(int64_t(c.num));
    if (cfg_.channels.size() != 4) throw std::runtime_error("decoder.channels must have 4 entries");
    for (int s = 0; s < 3; ++s) {
        const auto & br = dec.at("stage" + std::to_string(s) + "_branches").arr;
        if (br.size() != 3 || br[0].num != 0 || br[1].num != 1 || br[2].num != 2)
            throw std::runtime_error("only full 3-branch residual banks are supported");
    }
    const auto * post_channels = dec.find("post_filter_channels");
    const bool has_post_filter = post_channels && (post_channels->kind != json::Value::Number || post_channels->num != 0);
    if (has_post_filter) {
        const auto matches = [&](const char * key, double expected) {
            const auto * value = dec.find(key);
            return value && value->kind == json::Value::Number && value->num == expected;
        };
        if (cfg_.voice != "kristin" || root.at("package").str != "kristin-en-1p4m" ||
            !matches("post_filter_channels", kPostFilterChannels) || !matches("post_filter_layers", 1) ||
            !matches("post_filter_kernel", kPostFilterKernel) || !matches("post_filter_scale", 0.1))
            throw std::runtime_error("unsupported PiperLite post-filter configuration");
    }
    if (root.find("acoustic_adapter")) {
        const auto & ad = root.at("acoustic_adapter");
        if (ad.kind == json::Value::Object) throw std::runtime_error("acoustic adapters are not supported yet");
    }
    for (const auto & [sym, id] : root.at("phoneme_id_map").obj) cfg_.phoneme_id_map.emplace(sym, int32_t(id.num));

    const auto tl0 = std::chrono::steady_clock::now();
    const Gguf g(weights_path, manifest);
    const auto tl1 = std::chrono::steady_clock::now();
    load_ms_[0] = std::chrono::duration<double, std::milli>(tl1 - tl0).count();
    const int H = int(cfg_.ac_hidden);
    w_.duration = load_front(g, "duration.embedding.weight", "duration.input_proj", "duration.blocks.", "duration.output",
                             cfg_.dur_vocab, cfg_.dur_hidden, cfg_.dur_depth, cfg_.dur_kernel, 3);
    w_.token = load_front(g, "acoustic.embedding.weight", "acoustic.token_input_proj", "acoustic.token_blocks.", nullptr,
                          cfg_.ac_vocab, cfg_.ac_hidden, cfg_.ac_token_depth, cfg_.ac_kernel, 2);
    w_.frame_input_proj = load_conv(g, "acoustic.frame_input_proj", H, H + 3, 1);
    for (int64_t b = 0; b < cfg_.ac_depth; ++b) {
        const std::string p = "acoustic.frame_blocks." + std::to_string(b);
        ResBlockW r;
        r.c1 = load_conv(g, p + ".net.0", H, H, int(cfg_.ac_kernel));
        r.c2 = load_conv(g, p + ".net.2", H, H, int(cfg_.ac_kernel));
        r.scale = g.f32(p + ".scale", 1)[0];
        w_.frame_blocks.push_back(std::move(r));
    }
    w_.ac_output = load_conv(g, "acoustic.output", int(cfg_.ac_out), H, 1);
    const auto & ch = cfg_.channels;
    w_.pre = load_conv(g, "decoder.pre", int(ch[0]), int(cfg_.ac_out), kernel_of(g, "decoder.pre", int(ch[0]), int(cfg_.ac_out)));
    for (int s = 0; s < 3; ++s) {
        const std::string up = "decoder.up" + std::to_string(s);
        if (g.has(up + ".p0.wp")) {
            w_.up_phases[s].clear();
            for (int r = 0; r < w_.up_stride[s]; ++r)
                w_.up_phases[s].push_back(load_packed(g, up + ".p" + std::to_string(r), int(ch[s + 1]), int(ch[s]), 2));
        } else {
            const int K = int(g.dims(up + ".weight")[0]);
            const float * uw = g.f32(up + ".weight", size_t(ch[s]) * ch[s + 1] * K);
            w_.up_phases[s] = k::pack_convt_phases(uw, g.f32(up + ".bias", size_t(ch[s + 1])), int(ch[s]),
                                                   int(ch[s + 1]), K, w_.up_stride[s]);
            g.drop(uw, size_t(ch[s]) * ch[s + 1] * K);
        }
        for (int b = 0; b < 3; ++b)
            for (int c = 0; c < 2; ++c)
                w_.bank[s][b][c] = load_conv(g, "decoder.res" + std::to_string(s) + ".0.blocks." + std::to_string(b) +
                                                    ".conv" + std::to_string(c + 1),
                                             int(ch[s + 1]), int(ch[s + 1]), kBankKernels[b]);
    }
    w_.post = load_conv(g, "decoder.post", 1, int(ch[3]), kernel_of(g, "decoder.post", 1, int(ch[3])));
    if (has_post_filter) {
        auto & filter = w_.post_filter;
        filter.input = load_conv(g, kPostFilterInput, kPostFilterChannels, 1, kPostFilterKernel);
        filter.unit.c1 = load_conv(g, kPostFilterConv1, kPostFilterChannels, kPostFilterChannels, 3);
        filter.unit.c2 = load_conv(g, kPostFilterConv2, kPostFilterChannels, kPostFilterChannels, 3);
        filter.unit.scale = g.f32(kPostFilterUnitScale, 1)[0];
        if (!std::isfinite(filter.unit.scale)) throw std::runtime_error("invalid PiperLite post-filter unit scale");
        filter.output = load_conv(g, kPostFilterOutput, 1, kPostFilterChannels, kPostFilterKernel);
        filter.scale = float(dec.at("post_filter_scale").num);
    }
    load_ms_[1] = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - tl1).count();
}

namespace {
// Minimal GGUF v3 writer for Model::write_packed (F32 tensors, one u32 alignment key + a marker key).
struct GgufWriter {
    struct T { std::string name; std::vector<uint64_t> dims; const float * p; size_t n; };
    std::vector<T> ts;
    void add(const std::string & name, const float * p, size_t n) { ts.push_back({name, {uint64_t(n)}, p, n}); }
    void add(const std::string & name, const std::vector<float> & v) { add(name, v.data(), v.size()); }
    void write(const std::string & path) const {
        std::string h;
        auto u32 = [&](uint32_t v) { h.append(reinterpret_cast<const char *>(&v), 4); };
        auto u64 = [&](uint64_t v) { h.append(reinterpret_cast<const char *>(&v), 8); };
        auto str = [&](const std::string & x) { u64(x.size()); h += x; };
        h += "GGUF";
        u32(3);
        u64(ts.size());
        u64(2);
        str("general.alignment"); u32(4); u32(64);
        str("sano.packed_layout"); u32(8); str("conv [co/4][ci][k][4] + bias padded to co4 (sano-phone)");
        uint64_t off = 0;
        for (const auto & t : ts) {
            str(t.name);
            u32(uint32_t(t.dims.size()));
            for (auto d : t.dims) u64(d);
            u32(0);
            u64(off);
            off += (t.n * 4 + 63) / 64 * 64;
        }
        h.resize((h.size() + 63) / 64 * 64, '\0');
        std::FILE * f = std::fopen(path.c_str(), "wb");
        if (!f) throw std::runtime_error("cannot write " + path);
        std::fwrite(h.data(), 1, h.size(), f);
        static const char zeros[64] = {0};
        for (const auto & t : ts) {
            std::fwrite(t.p, 4, t.n, f);
            const size_t pad = (t.n * 4 + 63) / 64 * 64 - t.n * 4;
            if (pad) std::fwrite(zeros, 1, pad, f);
        }
        if (std::fclose(f) != 0) throw std::runtime_error("write failed " + path);
    }
};
void add_conv(GgufWriter & w, const std::string & prefix, const k::ConvW & c) {
    w.add(prefix + ".wp", c.wp);
    w.add(prefix + ".bp", c.bias);
}
void add_front(GgufWriter & w, const FrontW & f, const char * emb, const char * proj, const char * blocks,
               const char * out) {
    w.add(emb, f.embedding);
    add_conv(w, proj, f.input_proj);
    for (size_t b = 0; b < f.blocks.size(); ++b) {
        const std::string p = std::string(blocks) + std::to_string(b);
        add_conv(w, p + ".net.0", f.blocks[b].c1);
        add_conv(w, p + ".net.2", f.blocks[b].c2);
        w.add(p + ".scale", &f.blocks[b].scale, 1);
    }
    if (out) add_conv(w, out, f.output);
}
}  // namespace

void Model::write_packed(const std::string & path) const {
    GgufWriter w;
    add_front(w, w_.duration, "duration.embedding.weight", "duration.input_proj", "duration.blocks.", "duration.output");
    add_front(w, w_.token, "acoustic.embedding.weight", "acoustic.token_input_proj", "acoustic.token_blocks.", nullptr);
    add_conv(w, "acoustic.frame_input_proj", w_.frame_input_proj);
    for (size_t b = 0; b < w_.frame_blocks.size(); ++b) {
        const std::string p = "acoustic.frame_blocks." + std::to_string(b);
        add_conv(w, p + ".net.0", w_.frame_blocks[b].c1);
        add_conv(w, p + ".net.2", w_.frame_blocks[b].c2);
        w.add(p + ".scale", &w_.frame_blocks[b].scale, 1);
    }
    add_conv(w, "acoustic.output", w_.ac_output);
    add_conv(w, "decoder.pre", w_.pre);
    for (int s = 0; s < 3; ++s) {
        const std::string up = "decoder.up" + std::to_string(s);
        for (size_t r = 0; r < w_.up_phases[s].size(); ++r) add_conv(w, up + ".p" + std::to_string(r), w_.up_phases[s][r]);
        for (int b = 0; b < 3; ++b)
            for (int c = 0; c < 2; ++c)
                add_conv(w, "decoder.res" + std::to_string(s) + ".0.blocks." + std::to_string(b) + ".conv" +
                                std::to_string(c + 1),
                         w_.bank[s][b][c]);
    }
    add_conv(w, "decoder.post", w_.post);
    if (const auto & filter = w_.post_filter; filter.input.cout != 0) {
        add_conv(w, kPostFilterInput, filter.input);
        add_conv(w, kPostFilterConv1, filter.unit.c1);
        add_conv(w, kPostFilterConv2, filter.unit.c2);
        w.add(kPostFilterUnitScale, &filter.unit.scale, 1);
        add_conv(w, kPostFilterOutput, filter.output);
    }
    w.write(path);
}

std::shared_ptr<k::Buf> ArenaPool::get(size_t floats) {
    std::lock_guard<std::mutex> lk(m_);
    size_t best = free_.size();
    for (size_t i = 0; i < free_.size(); ++i)
        if (free_[i]->n >= floats && (best == free_.size() || free_[i]->n < free_[best]->n)) best = i;
    if (best != free_.size()) {
        auto b = free_[best];
        free_.erase(free_.begin() + long(best));
        return b;
    }
    // grow: drop the smallest free arena to bound RSS, allocate with 25% headroom
    if (!free_.empty()) {
        auto smallest = std::min_element(free_.begin(), free_.end(), [](auto & x, auto & y) { return x->n < y->n; });
        free_.erase(smallest);
    }
    return std::make_shared<k::Buf>(floats + floats / 4);
}

void ArenaPool::put(std::shared_ptr<k::Buf> b) {
    if (!b) return;
    std::lock_guard<std::mutex> lk(m_);
    free_.push_back(std::move(b));
}

ChunkJob::ChunkJob(const Model & model, ArenaPool & pool, std::vector<int32_t> ids, double speaking_rate, int workers,
                   std::function<void(std::vector<float> &&, std::exception_ptr)> done, int fused_stages)
    : m_(model), pool_(pool), ids_(std::move(ids)), rate_(speaking_rate), workers_(workers < 1 ? 1 : workers),
      done_(std::move(done)) {
    fused_stages_ = fused_stages;
    steps_.push_back(Step{Front, 0, 0, 1, 1});
}

namespace {

// Front-stage helper: run conv over a small tensor in one call.
void front_stack(const FrontW & f, const std::vector<int32_t> & ids, const float * feats, int feat_rows,
                 k::Buf & mem, k::Act & out_final, bool with_output, std::vector<float> * output_row) {
    const int T = int(ids.size());
    const int H = int(f.hidden);
    const size_t sT = k::stride_for(T);
    mem = k::Buf(sT * size_t(H + feat_rows + 3 * H + 4));
    float * p = mem.p;
    k::Act x = k::make_act(p, H + feat_rows, T); p += sT * size_t(H + feat_rows);
    k::Act h0 = k::make_act(p, H, T); p += sT * size_t(H);
    k::Act h1 = k::make_act(p, H, T); p += sT * size_t(H);
    k::Act a = k::make_act(p, H, T); p += sT * size_t(H);
    k::Act o = k::make_act(p, 1, T);
    const int32_t fallback = kSchwaFallbackId < f.vocab ? kSchwaFallbackId : 0;
    for (int t = 0; t < T; ++t) {
        int32_t id = ids[size_t(t)];
        if (id < 0 || id >= f.vocab) id = fallback;
        const float * e = f.embedding.data() + size_t(id) * size_t(H);
        for (int c = 0; c < H; ++c) x.row(c)[t] = e[c];
    }
    for (int r = 0; r < feat_rows; ++r) std::memcpy(x.row(H + r), feats + size_t(r) * T, sizeof(float) * size_t(T));
    k::Epi e0; e0.out = &h0;
    k::conv1d(x, f.input_proj, 1, 0, 0, T, e0);
    k::Act * cur = &h0, * nxt = &h1;
    const int pad = int(f.blocks.empty() ? 0 : f.blocks[0].c1.k / 2);
    for (const auto & b : f.blocks) {
        k::Epi e1; e1.silu = true; e1.out = &a;
        k::conv1d(*cur, b.c1, 1, pad, 0, T, e1);
        k::Epi e2; e2.has_scale = true; e2.scale = b.scale; e2.residual = cur; e2.out = nxt;
        k::conv1d(a, b.c2, 1, pad, 0, T, e2);
        std::swap(cur, nxt);
    }
    out_final = *cur;
    if (with_output) {
        k::Epi eo; eo.out = &o;
        k::conv1d(*cur, f.output, 1, 0, 0, T, eo);
        output_row->assign(o.row(0), o.row(0) + T);
    }
}

}  // namespace

void ChunkJob::run_front() {
    const Config & c = m_.config();
    const Weights & w = m_.weights();
    const int T = int(ids_.size());
    if (T <= 0) throw std::runtime_error("sano requires at least one phoneme token");
    // -- durations
    std::vector<float> dfeats(size_t(3) * T);
    linspace01(dfeats.data(), T);
    const auto hint = static_cast<float>(std::log1p(double(T)) / std::log1p(double(c.max_tokens)));
    std::fill_n(dfeats.begin() + T, T, hint);
    std::fill_n(dfeats.begin() + 2 * T, T, 1.0F);
    k::Buf dmem;
    k::Act dfinal;
    std::vector<float> logd;
    front_stack(w.duration, ids_, dfeats.data(), 3, dmem, dfinal, true, &logd);
    const double scale = c.length_scale * rate_;
    std::vector<int64_t> dur(static_cast<size_t>(T));
    int64_t frames = 0;
    for (int t = 0; t < T; ++t) {
        double v = std::exp(static_cast<double>(logd[size_t(t)]));
        if (!std::isfinite(v)) throw std::runtime_error("sano duration predictor produced a non-finite duration");
        if (v < 1.0) v = 1.0;
        v = std::rint(v * scale);
        if (v < 1.0) v = 1.0;
        if (v > double(c.max_duration)) v = double(c.max_duration);
        dur[size_t(t)] = int64_t(v);
        frames += dur[size_t(t)];
    }
    if (frames < 1 || frames > c.max_tokens * c.max_duration)
        throw std::runtime_error("sano expanded to " + std::to_string(frames) + " frames, outside the supported range");
    frames_ = frames;
    // -- token-stage context
    std::vector<float> tfeats(size_t(2) * T);
    linspace01(tfeats.data(), T);
    double maxd = 1.0;
    for (auto v : dur) maxd = std::max(maxd, double(v));
    const double lmax = std::log1p(maxd);
    for (int t = 0; t < T; ++t) tfeats[size_t(T + t)] = static_cast<float>(std::log1p(double(dur[size_t(t)])) / lmax);
    k::Buf tmem;
    k::Act ctx;
    front_stack(w.token, ids_, tfeats.data(), 2, tmem, ctx, false, nullptr);
    // -- arena for the frame stage and decoder
    const int F = int(frames);
    const auto & ch = c.channels;
    const int H = int(c.ac_hidden);
    const size_t sF = k::stride_for(F);
    const size_t frame_sz = frame_storage_size(c, F);
    const size_t st[3] = {5 * size_t(ch[1]) * k::stride_for(F * 8), 5 * size_t(ch[2]) * k::stride_for(F * 64),
                          5 * size_t(ch[3]) * k::stride_for(F * 256)};
    const size_t P = std::max(frame_sz + st[0], st[2]);
    // streaming units: stage-0 full tensors are only used when stage 0 runs globally (unit_stages 2);
    // with unit_stages 3 every decoder stage lives in per-thread windows, so the arena is the frame prefix only
    arena_ = pool_.get(stream_ ? frame_sz + (unit_stages_ == 3 ? 0 : st[0]) : P + st[1]);
    float * p = arena_->p;
    xf_ = k::make_act(p, H + 3, F); p += sF * size_t(H + 3);
    h_ = k::make_act(p, H, F); p += sF * size_t(H);
    h2_ = k::make_act(p, H, F); p += sF * size_t(H);
    a_ = k::make_act(p, H, F); p += sF * size_t(H);
    lat_ = k::make_act(p, int(c.ac_out), F); p += sF * size_t(c.ac_out);
    A0_ = k::make_act(p, int(ch[0]), F);
    // expand context + frame features into xf
    for (int cc = 0; cc < H; ++cc) {
        const float * row = ctx.row(cc);
        float * out = xf_.row(cc);
        int64_t at = 0;
        for (int t = 0; t < T; ++t)
            for (int64_t j = 0; j < dur[size_t(t)]; ++j) out[at++] = row[t];
    }
    linspace01(xf_.row(H), F);  // frame features (rows H..H+2)
    const int64_t den = T > 1 ? T - 1 : 1;
    float * tp = xf_.row(H + 1);
    float * dp = xf_.row(H + 2);
    int64_t at = 0;
    for (int t = 0; t < T; ++t) {
        const int64_t cnt = dur[size_t(t)];
        const auto pos = static_cast<float>(double(t) / double(den));
        for (int64_t j = 0; j < cnt; ++j) {
            tp[at] = pos;
            dp[at] = cnt == 1 ? 0.0F : static_cast<float>(double(j) / double(cnt - 1));
            ++at;
        }
    }
    plan_steps();
    if (stream_ && !prefix_tiled_ && lazy_prefix_ > 0 && unit_stages_ == 3) {
        ftile_lo_.clear();
        for (int f = 0; f < F; f += (ftile_lo_.empty() ? lazy_prefix_ : 3 * lazy_prefix_)) ftile_lo_.push_back(f);
        ftile_lo_.push_back(F);
        ftile_state_.reset(new std::atomic<int>[ftile_lo_.size()]);
        for (size_t i = 0; i < ftile_lo_.size(); ++i) ftile_state_[i].store(0, std::memory_order_relaxed);
    } else if (stream_ && !prefix_tiled_) {
        lazy_prefix_ = 0;
        run_frame_inline();
    } else {
        lazy_prefix_ = 0;
    }
}


// The frame-rate prefix (input projection, residual blocks, latent output, pre conv) as one task:
// ~4% of the work, and one task avoids ~11 barrier hand-offs on the onset path under load.
void ChunkJob::run_frame_inline() {
    const Weights & w = m_.weights();
    const int F = int(frames_);
    const int depth = int(w.frame_blocks.size());
    { k::Epi e; e.out = &h_; k::conv1d(xf_, w.frame_input_proj, 1, 0, 0, F, e); }
    for (int b = 0; b < depth; ++b) {
        const k::Act & in = (b % 2 == 0) ? h_ : h2_;
        const k::Act & out = (b % 2 == 0) ? h2_ : h_;
        { k::Epi e; e.silu = true; e.out = &a_; k::conv1d(in, w.frame_blocks[size_t(b)].c1, 1, w.frame_blocks[size_t(b)].c1.k / 2, 0, F, e); }
        { k::Epi e; e.has_scale = true; e.scale = w.frame_blocks[size_t(b)].scale; e.residual = &in; e.out = &out;
          k::conv1d(a_, w.frame_blocks[size_t(b)].c2, 1, w.frame_blocks[size_t(b)].c2.k / 2, 0, F, e); }
    }
    { const k::Act & in = (depth % 2 == 0) ? h_ : h2_; k::Epi e; e.out = &lat_; k::conv1d(in, w.ac_output, 1, 0, 0, F, e); }
    { k::Epi e; e.out_lrelu = &A0_; e.slope = 0.1f; k::conv1d(lat_, w.pre, 1, w.pre.k / 2, 0, F, e); }
}

void ChunkJob::plan_steps() {
    const int F = int(frames_);
    const int W = workers_;
    auto ftile = [&](int T) { return std::max(24, round24((T + 2 * W - 1) / (2 * W))); };
    auto atile = [&](int T) { return std::max(96, round24((T + 3 * W - 1) / (3 * W))); };
    if (!(stream_ && !prefix_tiled_)) {
        steps_.push_back(Step{FrameProj, 0, 0, F, ftile(F)});
        for (int b = 0; b < int(m_.weights().frame_blocks.size()); ++b) {
            steps_.push_back(Step{FrameConv1, b, 0, F, ftile(F)});
            steps_.push_back(Step{FrameConv2, b, 0, F, ftile(F)});
        }
        steps_.push_back(Step{AcOut, 0, 0, F, ftile(F)});
        steps_.push_back(Step{Pre, 0, 0, F, ftile(F)});
    }
    if (stream_) {
        const int C = int(m_.config().channels[1]);
        const int L = std::max(48, (40000 / C) / 24 * 24);
        if (unit_stages_ == 2) {
            steps_.push_back(Step{Up, 0, 0, F + 1, ftile(F + 1)});
            steps_.push_back(Step{BankFused, 0, 0, F * 8, std::min(L, std::max(48, round24((F * 8 + 2 * W - 1) / (2 * W))))});
        }
        for (int f = 0, i = 0; f < F; ++i) {
            const int n = unit_frames_[std::min(size_t(i), unit_frames_.size() - 1)];
            units_.emplace_back(f, std::min(F, f + n));
            f += n;
        }
        steps_.push_back(Step{Units, 0, 0, int(units_.size()), 1});
        return;
    }
    int Tin = F;
    for (int s = 0; s < 3; ++s) {
        const int Tout = Tin * m_.weights().up_stride[s];
        steps_.push_back(Step{Up, s, 0, Tin + 1, s == 0 ? ftile(Tin + 1) : atile(Tin + 1)});
        if ((fused_stages_ >> s) & 1) {
            // one fused stage: tiles sized so the per-thread window set (3 x C x (L+~200) floats) stays in L2
            const int C = int(m_.config().channels[size_t(s) + 1]);
            const int L = std::max(48, (40000 / C) / 24 * 24);  // ~res2: 1656, res1: 816, res0: 408
            const int cap = std::max(48, round24((Tout + 2 * W - 1) / (2 * W)));
            steps_.push_back(Step{BankFused, s, 0, Tout, std::min(L, cap)});
        } else {
            for (int b = 0; b < 3; ++b) {
                steps_.push_back(Step{Bank1, s, b, Tout, atile(Tout)});
                steps_.push_back(Step{Bank2, s, b, Tout, atile(Tout)});
            }
        }
        Tin = Tout;
    }
    steps_.push_back(Step{Post, 0, 0, Tin, atile(Tin)});
}

int ChunkJob::begin_stage(int i) {
    if (i >= int(steps_.size())) return 0;
    const Step & s = steps_[size_t(i)];
    if (s.kind == Up) {
        const auto & c = m_.config();
        const auto & ch = c.channels;
        const int C = int(ch[s.a + 1]);
        const int T = (s.T - 1) * m_.weights().up_stride[s.a];
        const size_t frame_sz = frame_storage_size(c, int(frames_));
        const size_t st0 = 5 * size_t(ch[1]) * k::stride_for(int(frames_) * 8);
        const size_t st2 = 5 * size_t(ch[3]) * k::stride_for(int(frames_) * 256);
        const size_t P = std::max(frame_sz + st0, st2);
        float * p = s.a == 0 ? arena_->p + frame_sz : s.a == 1 ? arena_->p + P : arena_->p;
        const size_t sz = k::stride_for(T) * size_t(C);
        X_[s.a] = k::make_act(p, C, T); p += sz;
        LX_[s.a] = k::make_act(p, C, T); p += sz;
        Y1_[s.a] = k::make_act(p, C, T); p += sz;
        LY1_[s.a] = k::make_act(p, C, T); p += sz;
        S_[s.a] = k::make_act(p, C, T);
    } else if (s.kind == Post) {
        audio_.assign(size_t(s.T), 0.0f);
    } else if (s.kind == Units) {
        audio_.assign(size_t(frames_) * 256, 0.0f);
        {
            std::lock_guard<std::mutex> lk(stream_->m);
            for (const auto & u : units_) stream_->units.emplace_back(int64_t(u.first) * 256, int64_t(u.second) * 256);
            stream_->done.assign(units_.size(), 0);
            stream_->audio = audio_.data();
            stream_->laid_out = true;
        }
        stream_->cv.notify_all();
    }
    return tiles_of(s);
}

void render_audio(const Weights & w, const k::Act & in, int total, int t0, int t1, float * audio) {
    const auto & filter = w.post_filter;
    if (filter.input.cout == 0) {
        k::Epi e;
        e.tanh_out = audio;
        k::conv1d(in, w.post, 1, w.post.k / 2, t0, t1, e);
        return;
    }

    const int out_radius = filter.output.k / 2;
    const int conv1_radius = out_radius + filter.unit.c2.k / 2;
    const int input_radius = conv1_radius + filter.unit.c1.k / 2;
    const int pcm_radius = filter.radius();
    const int channels = filter.input.cout;
    constexpr int tile_size = 384;
    thread_local k::Buf scratch;
    for (int a = t0; a < t1; a += tile_size) {
        const int b = std::min(t1, a + tile_size);
        const int origin = std::max(0, a - pcm_radius);
        const int length = std::min(total, b + pcm_radius) - origin;
        const size_t stride = k::stride_for(length);
        const size_t needed = size_t(2 + 4 * channels) * stride;
        if (scratch.n < needed) scratch = k::Buf(needed);
        std::fill_n(scratch.p, needed, 0.0f);

        float * storage = scratch.p;
        const auto take = [&](int c) {
            const auto act = k::make_window(storage, c, 0, length);
            storage += size_t(c) * stride;
            return act;
        };
        const auto pcm = take(1);
        const auto hidden = take(channels);
        const auto hidden_activated = take(channels);
        const auto unit_activated = take(channels);
        const auto residual = take(channels);
        const auto correction = take(1);

        // Translate the decoder view to the scratch origin, retaining its utterance-edge zero padding.
        k::Act local_input = in;
        local_input.off -= origin;
        k::Epi post;
        post.tanh_out = pcm.row(0);
        k::conv1d(local_input, w.post, 1, w.post.k / 2, 0, length, post);

        const auto conv = [&](const k::Act & input, const k::ConvW & weight, int radius, const k::Epi & e) {
            // Clip at the utterance edges before applying each layer so its bias never fills the zero padding.
            k::conv1d(input, weight, 1, weight.k / 2, std::max(0, a - radius) - origin,
                      std::min(total, b + radius) - origin, e);
        };
        k::Epi project;
        project.out = &hidden;
        project.out_lrelu = &hidden_activated;
        conv(pcm, filter.input, input_radius, project);
        k::Epi first;
        first.out_lrelu = &unit_activated;
        conv(hidden_activated, filter.unit.c1, conv1_radius, first);
        k::Epi second;
        second.has_scale = true;
        second.scale = filter.unit.scale;
        second.residual = &hidden;
        second.out = &residual;
        conv(unit_activated, filter.unit.c2, out_radius, second);
        k::Epi output;
        output.out = &correction;
        conv(residual, filter.output, 0, output);
        for (int t = a; t < b; ++t)
            audio[t] = std::tanh(pcm.row(0)[t - origin] + filter.scale * correction.row(0)[t - origin]);
    }
}

void ChunkJob::run_tile(int stage, int tile) {
    const Step s = steps_[size_t(stage)];  // by value: the Front stage appends to steps_
    const Weights & w = m_.weights();
    const int t0 = tile * s.tile;
    const int t1 = std::min(s.T, t0 + s.tile);
    const auto start = profile ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};
    const int depth = int(w.frame_blocks.size());
    switch (s.kind) {
        case Front: run_front(); break;
        case FrameProj: { k::Epi e; e.out = &h_; k::conv1d(xf_, w.frame_input_proj, 1, 0, t0, t1, e); break; }
        case FrameConv1: {
            const k::Act & in = (s.a % 2 == 0) ? h_ : h2_;
            k::Epi e; e.silu = true; e.out = &a_;
            k::conv1d(in, w.frame_blocks[size_t(s.a)].c1, 1, w.frame_blocks[size_t(s.a)].c1.k / 2, t0, t1, e);
            break;
        }
        case FrameConv2: {
            const k::Act & in = (s.a % 2 == 0) ? h_ : h2_;
            const k::Act & out = (s.a % 2 == 0) ? h2_ : h_;
            k::Epi e; e.has_scale = true; e.scale = w.frame_blocks[size_t(s.a)].scale; e.residual = &in; e.out = &out;
            k::conv1d(a_, w.frame_blocks[size_t(s.a)].c2, 1, w.frame_blocks[size_t(s.a)].c2.k / 2, t0, t1, e);
            break;
        }
        case AcOut: {
            const k::Act & in = (depth % 2 == 0) ? h_ : h2_;
            k::Epi e; e.out = &lat_; k::conv1d(in, w.ac_output, 1, 0, t0, t1, e);
            break;
        }
        case Pre: {
            k::Epi e; e.out_lrelu = &A0_; e.slope = 0.1f;
            k::conv1d(lat_, w.pre, 1, w.pre.k / 2, t0, t1, e);
            break;
        }
        case Up: {
            const k::Act & in = s.a == 0 ? A0_ : S_[s.a - 1];
            k::convt(in, w.up_phases[s.a], w.up_stride[s.a], w.up_pad[s.a], t0, t1, X_[s.a].T, X_[s.a], LX_[s.a], 0.1f);
            break;
        }
        case Bank1: {
            const auto & cw = w.bank[s.a][s.b][0];
            k::Epi e; e.residual = &X_[s.a]; e.out = &Y1_[s.a]; e.out_lrelu = &LY1_[s.a]; e.slope = 0.1f;
            k::conv1d(LX_[s.a], cw, kBankD1[s.b], kBankD1[s.b] * (cw.k / 2), t0, t1, e);
            break;
        }
        case Bank2: {
            const auto & cw = w.bank[s.a][s.b][1];
            k::Epi e; e.residual = &Y1_[s.a]; e.sum = &S_[s.a];
            e.sum_mode = s.b == 0 ? 1 : s.b == 1 ? 2 : 3;
            if (s.b == 2) e.out_lrelu = &S_[s.a];
            e.slope = s.a < 2 ? 0.1f : 0.01f;
            k::conv1d(LY1_[s.a], cw, kBankD2[s.b], kBankD2[s.b] * (cw.k / 2), t0, t1, e);
            break;
        }
        case BankFused: run_bank_fused(s.a, t0, t1); break;
        case Units: {
            if (!stream_->cancelled.load(std::memory_order_relaxed)) run_unit(tile);
            {
                std::lock_guard<std::mutex> lk(stream_->m);
                stream_->done[size_t(tile)] = 1;
            }
            stream_->cv.notify_all();
            break;
        }
        case Post: render_audio(w, S_[2], s.T, t0, t1, audio_.data()); break;
    }
    if (profile) {
        static const int group[16] = {0, 1, 1, 1, 1, 2, 3, 4, 5, 6, 7, 11};
        int gi = group[s.kind];
        if (s.kind == Up) gi = 4 + s.a;                 // 4,5,6
        if (s.kind == Bank1 || s.kind == Bank2 || s.kind == BankFused) gi = 7 + s.a;  // 7,8,9
        if (s.kind == Post) gi = 10;
        if (s.kind == Units) gi = 11;
        const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - start).count();
        std::lock_guard<std::mutex> lk(prof_mu_);
        times.ms[gi] += ms;
    }
}

namespace {
// Time-tiled residual bank over output range [ra, rb) of a stage with global length T:
// all 6 convs per sub-tile, with conv1 outputs (y1, lrelu(y1)) and the branch sum in per-thread
// windows (L2) instead of full-length tensors. X/LX/out may be full tensors or windows.
// Same per-output op order as the Bank1/Bank2 path, so the bytes are identical.
void bank_range(const Weights & w, int s, const k::Act & X, const k::Act & LX, const k::Act & out, int ra, int rb,
                int T) {
    const int C = X.C;
    constexpr int H2 = 36;  // max d2 * (k / 2) over branches (k7, d2 = 12)
    const int L = std::max(48, (40000 / C) / 24 * 24);
    const float slope_out = s < 2 ? 0.1f : 0.01f;
    thread_local k::Buf scratch;
    for (int t0 = ra; t0 < rb; t0 += L) {
        const int t1 = std::min(rb, t0 + L);
        const int wlen = (t1 - t0) + 2 * H2 + 24;
        const size_t sw = k::stride_for(wlen);
        const size_t need = 3 * size_t(C) * sw;
        if (scratch.n < need) scratch = k::Buf(need);
        const k::Act Y1w = k::make_window(scratch.p, C, t0 - H2, wlen);
        const k::Act LY1w = k::make_window(scratch.p + size_t(C) * sw, C, t0 - H2, wlen);
        const k::Act Sw = k::make_window(scratch.p + 2 * size_t(C) * sw, C, t0, wlen);
        for (int b = 0; b < 3; ++b) {
            const auto & c1 = w.bank[s][b][0];
            const auto & c2 = w.bank[s][b][1];
            const int h1 = kBankD1[b] * (c1.k / 2);
            const int h2 = kBankD2[b] * (c2.k / 2);
            const int a = std::max(0, t0 - h2);
            const int z = std::min(T, t1 + h2);
            k::Epi e1; e1.residual = &X; e1.out = &Y1w; e1.out_lrelu = &LY1w; e1.slope = 0.1f;
            k::conv1d(LX, c1, kBankD1[b], h1, a, z, e1);
            for (int c = 0; c < C; ++c) {  // conv2's zero padding at the utterance edges
                float * r = LY1w.row(c);
                for (int t = t0 - h2; t < 0; ++t) r[t] = 0.0f;
                for (int t = std::max(T, t0 - h2); t < t1 + h2 + 24; ++t) r[t] = 0.0f;
            }
            k::Epi e2; e2.residual = &Y1w; e2.sum = &Sw;
            e2.sum_mode = b == 0 ? 1 : b == 1 ? 2 : 3;
            if (b == 2) e2.out_lrelu = &out;
            e2.slope = slope_out;
            k::conv1d(LY1w, c2, kBankD2[b], h2, t0, t1, e2);
        }
    }
}

// Zero window columns outside the stage's [0, T) within [lo, hi).
void zero_outside(const k::Act & a, int lo, int hi, int T) {
    for (int c = 0; c < a.C; ++c) {
        float * r = a.row(c);
        for (int t = lo; t < std::min(hi, 0); ++t) r[t] = 0.0f;
        for (int t = std::max(lo, T); t < hi; ++t) r[t] = 0.0f;
    }
}

int floordiv(int a, int b) { return a >= 0 ? a / b : -((-a + b - 1) / b); }
}  // namespace

// Frame-rate stack for A0 frames [a, b) only: proj -> blocks -> latent -> pre (+lrelu) with exact halos in
// per-thread windows. Every output position gets the same arithmetic (fixed per-output FMA order) as
// run_frame_inline, and positions outside [0, F) read zeros exactly where the whole-utterance pass pads.
void ChunkJob::frame_range(int a, int b) {
    const Weights & w = m_.weights();
    const int F = int(frames_);
    const int H = int(m_.config().ac_hidden);
    const int depth = int(w.frame_blocks.size());
    int hk = 0;
    for (const auto & fb : w.frame_blocks) hk = std::max(hk, std::max(fb.c1.k / 2, fb.c2.k / 2));
    const int hp = w.pre.k / 2;
    const int halo = depth * 2 * hk + hp;
    const int lo = a - halo, hi = b + halo, len = hi - lo;
    const int latent_channels = int(m_.config().ac_out);
    const size_t sw = k::stride_for(len);
    thread_local k::Buf scratch;
    const size_t need = (3 * size_t(H) + size_t(latent_channels)) * sw;
    if (scratch.n < need) scratch = k::Buf(need);
    float * p = scratch.p;
    const k::Act hw[2] = {k::make_window(p, H, lo, len), k::make_window(p + size_t(H) * sw, H, lo, len)};
    const k::Act aw = k::make_window(p + 2 * size_t(H) * sw, H, lo, len);
    const k::Act latw = k::make_window(p + 3 * size_t(H) * sw, latent_channels, lo, len);
    auto rng = [&](int h, int & r0, int & r1) { r0 = std::max(0, a - h); r1 = std::min(F, b + h); };
    auto pad_zero = [&](const k::Act & x) { zero_outside(x, lo - k::kMargin, hi + k::kMargin, F); };
    int r0, r1;
    rng(halo, r0, r1);
    { k::Epi e; e.out = &hw[0]; k::conv1d(xf_, w.frame_input_proj, 1, 0, r0, r1, e); }
    pad_zero(hw[0]);
    for (int i = 0; i < depth; ++i) {
        const auto & fb = w.frame_blocks[size_t(i)];
        const k::Act & in = hw[i % 2];
        const k::Act & out = hw[(i + 1) % 2];
        rng(halo - (2 * i + 1) * hk, r0, r1);
        { k::Epi e; e.silu = true; e.out = &aw; k::conv1d(in, fb.c1, 1, fb.c1.k / 2, r0, r1, e); }
        pad_zero(aw);
        rng(halo - (2 * i + 2) * hk, r0, r1);
        { k::Epi e; e.has_scale = true; e.scale = fb.scale; e.residual = &in; e.out = &out;
          k::conv1d(aw, fb.c2, 1, fb.c2.k / 2, r0, r1, e); }
        pad_zero(out);
    }
    rng(hp, r0, r1);
    { k::Epi e; e.out = &latw; k::conv1d(hw[depth % 2], w.ac_output, 1, 0, r0, r1, e); }
    pad_zero(latw);
    { k::Epi e; e.out_lrelu = &A0_; e.slope = 0.1f; k::conv1d(latw, w.pre, 1, hp, a, b, e); }
}

void ChunkJob::ensure_frames(int fa, int fb) {
    if (fb <= fa) return;
    const size_t nt = ftile_lo_.size() - 1;
    for (size_t i = 0; i < nt; ++i) {
        if (ftile_lo_[i + 1] <= fa || ftile_lo_[i] >= fb) continue;
        std::atomic<int> & st = ftile_state_[i];
        int expect = 0;
        if (st.compare_exchange_strong(expect, 1, std::memory_order_acq_rel)) {
            try {
                frame_range(ftile_lo_[i], ftile_lo_[i + 1]);
            } catch (...) {
                st.store(3, std::memory_order_release);
                throw;
            }
            st.store(2, std::memory_order_release);
        } else {
            for (int v; (v = st.load(std::memory_order_acquire)) != 2;) {  // another worker is computing it
                if (v == 3) throw std::runtime_error("sano: frame tile failed in another worker");
                std::this_thread::yield();
            }
        }
    }
}

void ChunkJob::run_bank_fused(int s, int t0, int t1) {
    bank_range(m_.weights(), s, X_[s], LX_[s], S_[s], t0, t1, X_[s].T);
}

// One streaming unit: final samples [U0, U1) computed through decoder stages first_stage..2 and post,
// with exact halos in per-thread windows. The input of first_stage is a full tensor (A0 = lrelu(pre)
// for first_stage 0, B0 = S_[0] for first_stage 1). Every output position gets the same arithmetic as
// the whole-utterance path, so the bytes are identical.
void ChunkJob::run_unit(int u) {
    const Weights & w = m_.weights();
    const auto & ch = m_.config().channels;
    const int F = int(frames_);
    const int first = unit_stages_ == 3 ? 0 : 1;
    const int Tst[3] = {F * 8, F * 64, F * 256};
    const int U0 = units_[size_t(u)].first * 256, U1 = units_[size_t(u)].second * 256;
    // backward ranges
    int Ba[3], Bb[3], Xa[3], Xb[3], qa[3], qb[3];
    const int post_reach = w.post.k / 2 + w.post_filter.radius();
    Ba[2] = std::max(0, U0 - post_reach);
    Bb[2] = std::min(Tst[2], U1 + post_reach);
    for (int st = 2; st >= first; --st) {
        const int S = w.up_stride[st], P = w.up_pad[st];
        Xa[st] = std::max(0, Ba[st] - 45);
        Xb[st] = std::min(Tst[st], Bb[st] + 45);
        qa[st] = floordiv(Xa[st] + P, S);
        qb[st] = floordiv(Xb[st] - 1 + P, S) + 1;
        if (st > first) {
            Ba[st - 1] = std::max(0, qa[st] - 1);
            Bb[st - 1] = std::min(Tst[st - 1], qb[st]);
        }
    }
    if (lazy_prefix_ > 0 && first == 0) ensure_frames(std::max(0, qa[0] - 1), std::min(F, qb[0]));
    // windows: per stage X, LX (convt output span) and B (bank output range), each with 64 slack columns
    size_t need = 0;
    for (int st = first; st < 3; ++st) {
        const int S = w.up_stride[st], P = w.up_pad[st];
        need += 2 * size_t(ch[st + 1]) * k::stride_for((qb[st] - qa[st]) * S + 128);
        need += size_t(ch[st + 1]) * k::stride_for(Bb[st] - Ba[st] + 128);
        (void)P;
    }
    thread_local k::Buf scratch;
    if (scratch.n < need) scratch = k::Buf(need);
    float * p = scratch.p;
    k::Act Bw[3];
    for (int st = first; st < 3; ++st) {
        const int S = w.up_stride[st], P = w.up_pad[st];
        const int C = int(ch[st + 1]);
        const int xa = qa[st] * S - P, xb = qb[st] * S - P;
        const k::Act Xw = k::make_window(p, C, xa - 64, xb - xa + 128);
        p += size_t(C) * k::stride_for(xb - xa + 128);
        const k::Act LXw = k::make_window(p, C, xa - 64, xb - xa + 128);
        p += size_t(C) * k::stride_for(xb - xa + 128);
        Bw[st] = k::make_window(p, C, Ba[st] - 64, Bb[st] - Ba[st] + 128);
        p += size_t(C) * k::stride_for(Bb[st] - Ba[st] + 128);
        const k::Act & in = st == first ? (first == 0 ? A0_ : S_[0]) : Bw[st - 1];
        k::convt(in, w.up_phases[st], S, P, qa[st], qb[st], Tst[st], Xw, LXw, 0.1f);
        zero_outside(Xw, Ba[st] - 45 - 24, Bb[st] + 45 + 24, Tst[st]);
        zero_outside(LXw, Ba[st] - 45 - 24, Bb[st] + 45 + 24, Tst[st]);
        bank_range(w, st, Xw, LXw, Bw[st], Ba[st], Bb[st], Tst[st]);
        zero_outside(Bw[st], Ba[st] - 25, Bb[st] + 25, Tst[st]);
    }
    zero_outside(Bw[2], U0 - post_reach - 24, U1 + post_reach + 24, Tst[2]);
    render_audio(w, Bw[2], Tst[2], U0, U1, audio_.data());
}

void ChunkJob::enable_streaming(std::shared_ptr<StreamState> st, std::vector<int> unit_frames, int64_t arrival_ns,
                                int64_t offset_ns, int unit_stages, bool prefix_tiled, bool edf, int lazy_prefix) {
    edf_ = edf;
    lazy_prefix_ = lazy_prefix > 0 ? (lazy_prefix + 23) / 24 * 24 : 0;
    unit_stages_ = unit_stages == 3 ? 3 : 2;
    prefix_tiled_ = prefix_tiled;
    stream_ = std::move(st);
    unit_frames_ = std::move(unit_frames);
    if (unit_frames_.empty()) unit_frames_ = {16, 32, 64};
    arrival_ns_ = arrival_ns;
    offset_ns_ = offset_ns;
    fused_stages_ |= 1;
}

int64_t ChunkJob::deadline(int stage, int tile) const {
    if (!stream_ || !edf_) return int64_t(priority);
    if (stage < int(steps_.size()) && steps_[size_t(stage)].kind == Units)
        return arrival_ns_ + offset_ns_ + int64_t(units_[size_t(tile)].first) * 256 * 1000000000LL / 22050;
    return arrival_ns_ + offset_ns_;
}

void ChunkJob::finish(std::exception_ptr error) {
    pool_.put(std::move(arena_));
    auto cb = std::move(done_);
    if (stream_) {
        {
            std::lock_guard<std::mutex> lk(stream_->m);
            stream_->finished = true;
            stream_->error = error;
        }
        stream_->cv.notify_all();
        if (cb) cb(std::vector<float>(), error);
        return;
    }
    if (cb) cb(std::move(audio_), error);
}

}  // namespace sano

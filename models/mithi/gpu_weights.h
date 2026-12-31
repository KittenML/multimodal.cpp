// The GPU engines' tensors, made from the published GGUF (pack_file.h) and the manifest beside the text data. Same
// names, shapes and bytes as the packs that cuda/tools/convert_pack.py and hip/tools/export_pack.py write.
#pragma once

#include <fstream>
#include <map>

#include <nlohmann/json.hpp>

#include "pack_file.h"

namespace mithi {

struct GpuTensor {
    std::vector<int64_t> shape;
    std::vector<float> v;
};
using GpuTensors = std::map<std::string, GpuTensor>;

inline nlohmann::json read_manifest(const std::string& dir) {
    std::ifstream f(dir + "/manifest.json");
    if (!f) throw std::runtime_error("cannot open " + dir + "/manifest.json");
    return nlohmann::json::parse(f);
}

namespace gpu_detail {

inline float widen(uint16_t v) {
    const uint32_t u = (uint32_t)v << 16;
    float x;
    std::memcpy(&x, &u, 4);
    return x;
}

inline GpuTensor read(GgufPack& pack, const std::string& name) {
    const auto it = pack.table.tensors.find(name);
    if (it == pack.table.tensors.end()) throw std::runtime_error("mithi weights: missing tensor " + name);
    GpuTensor t{it->second.shape, {}};
    if (it->second.type == 30) {
        std::vector<uint16_t> h(it->second.nbytes / 2);
        pack.read(it->second, h.data());
        t.v.resize(h.size());
        for (size_t i = 0; i < h.size(); ++i) t.v[i] = widen(h[i]);
    } else if (it->second.type == 0) {
        t.v.resize(it->second.nbytes / 4);
        pack.read(it->second, t.v.data());
    } else {
        throw std::runtime_error("mithi weights: " + name + " is neither f32 nor bf16");
    }
    return t;
}

// Rows one after another.
inline GpuTensor cat(GpuTensor a, const GpuTensor& b) {
    a.shape[0] += b.shape[0];
    a.v.insert(a.v.end(), b.v.begin(), b.v.end());
    return a;
}

// out[i, j, k] = in[...] with the axes of `in` in the order given; a 2-D tensor has a last axis of 1.
inline GpuTensor permute(const GpuTensor& in, int a, int b, int c) {
    int64_t n[3] = {in.shape[0], in.shape[1], in.shape.size() > 2 ? in.shape[2] : 1};
    const int64_t step[3] = {n[1] * n[2], n[2], 1};
    GpuTensor out{{n[a], n[b], n[c]}, {}};
    out.v.reserve(in.v.size());
    for (int64_t i = 0; i < n[a]; ++i)
        for (int64_t j = 0; j < n[b]; ++j)
            for (int64_t k = 0; k < n[c]; ++k) out.v.push_back(in.v[(size_t)(i * step[a] + j * step[b] + k * step[c])]);
    return out;
}

inline GpuTensor shaped(GpuTensor t, std::vector<int64_t> shape) {
    t.shape = std::move(shape);
    return t;
}

}  // namespace gpu_detail

// The CUDA engine speaks with weights folded (v * g / |v|) on a GPU, the GGUF holds them folded on a CPU, and the last
// bits differ. v is BF16 in the checkpoint, so one factor per output channel turns the one into the other exactly:
// cuda_fold.f64 beside the manifest, in the order of the manifest's "cuda_fold" (tools/mithi_pack_to_gguf.py writes both).
inline void fold_for_cuda(const std::string& dir, const nlohmann::json& manifest, GgufPack& pack,
                          std::map<std::string, GpuTensor>& folded) {
    std::ifstream f(dir + "/cuda_fold.f64", std::ios::binary);
    for (const auto& entry : manifest.at("cuda_fold")) {
        const auto name = entry.get<std::string>();
        auto t = gpu_detail::read(pack, name);
        std::vector<double> scale((size_t)t.shape[0]);
        if (!f.read(reinterpret_cast<char*>(scale.data()), (std::streamsize)(scale.size() * 8)))
            throw std::runtime_error("cannot read " + dir + "/cuda_fold.f64");
        const size_t row = t.v.size() / scale.size();
        for (size_t i = 0; i < t.v.size(); ++i) {
            const double s = scale[i / row];
            const float x = (float)((double)t.v[i] / s);
            uint32_t u;
            std::memcpy(&u, &x, 4);
            u += 0x7fffu + ((u >> 16) & 1u);  // to the nearest BF16, ties to even: v
            t.v[i] = (float)((double)gpu_detail::widen((uint16_t)(u >> 16)) * s);
        }
        folded[name] = std::move(t);
    }
}

// The publisher's own state names, as cuda/tools/convert_pack.py writes them.
inline GpuTensors cuda_tensors(GgufPack& pack, const std::string& dir, const nlohmann::json& manifest) {
    using namespace gpu_detail;
    GpuTensors out, folded;
    fold_for_cuda(dir, manifest, pack, folded);
    const auto get = [&](const std::string& from) {
        const auto it = folded.find(from);
        if (it == folded.end()) return read(pack, from);
        auto t = std::move(it->second);
        folded.erase(it);
        return t;
    };
    const auto put = [&](const std::string& to, const std::string& from) { out[to] = get(from); };
    const auto small = [&](const std::string& to, const std::string& from) {
        put(to + ".weight", "small/" + from + ".w");
        put(to + ".bias", "small/" + from + ".b");
    };
    const auto deco = [&](const std::string& to, const std::string& from) {
        put(to + ".weight", "decoder/" + from + ".weight");
        put(to + ".bias", "decoder/" + from + ".bias");
    };
    const auto n = [](int i) { return std::to_string(i); };

    const std::string layer = "bert.encoder.albert_layer_groups.0.albert_layers.0.";
    put("bert.embeddings.word_embeddings.weight", "small/bert.word");
    put("bert.embeddings.position_embeddings.weight", "small/bert.pos");
    put("bert.embeddings.token_type_embeddings.weight", "small/bert.type");
    small("bert.embeddings.LayerNorm", "bert.emb_ln");
    small("bert.encoder.embedding_hidden_mapping_in", "bert.map");
    small(layer + "attention.query", "bert.q");
    small(layer + "attention.key", "bert.k");
    small(layer + "attention.value", "bert.v");
    small(layer + "attention.dense", "bert.o");
    small(layer + "attention.LayerNorm", "bert.attn_ln");
    small(layer + "ffn", "bert.ffn");
    small(layer + "ffn_output", "bert.ffo");
    small(layer + "full_layer_layer_norm", "bert.full_ln");

    put("writer.tok.weight", "small/wr.tok");
    small("writer.word", "wr.word");
    put("writer.no_word", "small/wr.no_word");
    put("writer.spk.weight", "small/wr.spk");
    put("writer.lang.weight", "small/wr.lang");
    small("writer.enc_pos", "wr.enc_pos");
    small("writer.enc_norm", "wr.enc_norm");
    put("writer.start", "small/wr.start");
    small("writer.dec_norm", "wr.dec_norm");
    for (const std::string side : {"enc", "dec"})
        for (int i = 0; i < 4; ++i) {
            const std::string to = "writer." + side + ".layers." + n(i) + ".", from = "wr." + side + "." + n(i) + ".";
            for (const char* x : {"weight", "bias"})
                put(to + "self_attn.in_proj_" + x, "small/" + from + "qkv." + x[0]);
            small(to + "self_attn.out_proj", from + "o");
            small(to + "linear1", from + "ff1");
            small(to + "linear2", from + "ff2");
            for (int k = 1; k <= (side == "enc" ? 2 : 3); ++k) small(to + "norm" + n(k), from + "norm" + n(k));
            if (side == "enc") continue;
            for (const char* x : {"weight", "bias"})
                out[to + "multihead_attn.in_proj_" + x] = cat(cat(get("small/" + from + "ca_q." + x[0]),
                                                                  get("small/" + from + "ca_k." + x[0])),
                                                              get("small/" + from + "ca_v." + x[0]));
            small(to + "multihead_attn.out_proj", from + "ca_o");
        }
    for (int i = 0; i < 13; ++i) {
        put("writer.code_emb." + n(i) + ".weight", "small/wr.code_emb." + n(i));
        small("writer.depth." + n(i) + ".0", "wr.depth." + n(i) + ".0");
        small("writer.depth." + n(i) + ".2", "wr.depth." + n(i) + ".2");
    }

    const std::string te = "kokoro.text_encoder.", d = "kokoro.decoder.", g = d + "generator.";
    put(te + "embedding.weight", "small/te.emb");
    for (int i = 0; i < 3; ++i) {
        small(te + "cnn." + n(i) + ".0", "te.cnn." + n(i));
        put(te + "cnn." + n(i) + ".1.gamma", "small/te.cnn." + n(i) + ".g");
        put(te + "cnn." + n(i) + ".1.beta", "small/te.cnn." + n(i) + ".beta");
    }
    for (const char* x : {"weight_ih_l0", "weight_hh_l0", "bias_ih_l0", "bias_hh_l0"})
        for (const char* way : {"", "_reverse"})
            put(te + "lstm." + x + way, std::string("small/te.lstm.") + x + way);
    deco(d + "F0_conv", "dec_f0_conv");
    deco(d + "N_conv", "dec_n_conv");
    deco(d + "asr_res.0", "asr_res");
    for (int i = -1; i < 4; ++i) {
        const std::string to = d + (i < 0 ? "encode" : "decode." + n(i)), from = i < 0 ? "enc" : "dec" + n(i);
        for (int k = 1; k <= 2; ++k) {
            deco(to + ".conv" + n(k), from + "_c" + n(k));
            deco(to + ".norm" + n(k) + ".fc", from + "_n" + n(k) + ".fc");
            deco(to + ".norm" + n(k) + ".norm", from + "_n" + n(k) + ".norm");
        }
        put(to + ".conv1x1.weight", "decoder/" + from + "_sc.weight");
    }
    deco(d + "decode.3.pool", "dec3_pool");
    small(g + "m_source.l_linear", "src.l_linear");
    const auto block = [&](const std::string& to, const std::string& from) {
        for (int j = 0; j < 3; ++j)
            for (int k = 1; k <= 2; ++k) {
                const std::string a = from + "_d" + n(j), end = n(k) + "." + n(j);
                deco(to + "convs" + end, a + "_c" + n(k));
                deco(to + "adain" + end + ".fc", a + "_n" + n(k) + ".fc");
                deco(to + "adain" + end + ".norm", a + "_n" + n(k) + ".norm");
                auto alpha = get("decoder/" + a + "_sk" + n(k) + ".alpha");
                const auto channels = (int64_t)alpha.v.size();
                out[to + "alpha" + end] = shaped(std::move(alpha), {1, channels, 1});
            }
    };
    for (int i = 0; i < 2; ++i) {
        deco(g + "noise_convs." + n(i), "gen_nc" + n(i));
        deco(g + "ups." + n(i), "gen_up" + n(i));
        block(g + "noise_res." + n(i) + ".", "gen_nr" + n(i));
        for (int j = 0; j < 3; ++j) block(g + "resblocks." + n(3 * i + j) + ".", "gen_rb" + n(i) + "_" + n(j));
    }
    deco(g + "conv_post", "gen_post");
    auto window = manifest.at("stft_window").get<std::vector<float>>();
    const auto size = (int64_t)window.size();
    out["stft.window"] = {{size}, std::move(window)};
    for (const auto& v : manifest.at("voices")) {
        const auto name = v.get<std::string>();
        put("voice." + name, "small/pack." + name);
    }
    return out;
}

// hip/tools/export_pack.py: linear (Out, In); conv (K, Cout, Cin); transposed conv (K*Cout, Cin).
inline GpuTensors hip_tensors(GgufPack& pack, const nlohmann::json& manifest) {
    using namespace gpu_detail;
    GpuTensors out;
    const auto n = [](int i) { return std::to_string(i); };
    const auto put = [&](const std::string& to, const std::string& from) { out[to] = read(pack, "small/" + from); };
    const auto lin = [&](const std::string& to, const std::string& from) {
        put(to + ".w", from + ".w");
        put(to + ".b", from + ".b");
    };
    const auto flat = [](GpuTensor t) {
        const auto rows = t.shape[0], rest = (int64_t)t.v.size() / rows;
        return shaped(std::move(t), rest == 1 || rows == 1 ? std::vector<int64_t>{rows * rest} : std::vector<int64_t>{rows, rest});
    };

    put("ib.wemb", "bert.word");
    put("ib.pemb", "bert.pos");
    auto type = read(pack, "small/bert.type");
    type.v.resize((size_t)type.shape[1]);  // row 0: one segment
    out["ib.temb"] = shaped(std::move(type), {out["ib.wemb"].shape[1]});
    const auto norm = [&](const std::string& to, const std::string& from) {
        put(to + ".g", from + ".w");
        put(to + ".b", from + ".b");
    };
    norm("ib.eln", "bert.emb_ln");
    norm("ib.aln", "bert.attn_ln");
    norm("ib.fln", "bert.full_ln");
    lin("ib.map", "bert.map");
    for (const std::string x : {".w", ".b"})
        out["ib.qkv" + x] = cat(cat(read(pack, "small/bert.q" + x), read(pack, "small/bert.k" + x)), read(pack, "small/bert.v" + x));
    lin("ib.o", "bert.o");
    lin("ib.ffn", "bert.ffn");
    lin("ib.ffo", "bert.ffo");

    put("wr.tok", "wr.tok");
    lin("wr.word", "wr.word");
    put("wr.no_word", "wr.no_word");
    put("wr.spk", "wr.spk");
    put("wr.lang", "wr.lang");
    out["wr.enc_pos.w"] = flat(read(pack, "small/wr.enc_pos.w"));
    put("wr.enc_pos.b", "wr.enc_pos.b");
    lin("wr.enc_norm", "wr.enc_norm");
    put("wr.start", "wr.start");
    lin("wr.dec_norm", "wr.dec_norm");
    for (const std::string side : {"enc", "dec"})
        for (int i = 0; i < 4; ++i) {
            const std::string to = "wr." + side + n(i) + ".", from = "wr." + side + "." + n(i) + ".";
            for (const char* x : {"qkv", "o", "ff1", "ff2"}) lin(to + x, from + x);
            for (int k = 1; k <= (side == "enc" ? 2 : 3); ++k) lin(to + "n" + n(k), from + "norm" + n(k));
            if (side == "enc") continue;
            lin(to + "caq", from + "ca_q");
            lin(to + "cao", from + "ca_o");
            for (const std::string x : {".w", ".b"})
                out[to + "cakv" + x] = cat(read(pack, "small/" + from + "ca_k" + x), read(pack, "small/" + from + "ca_v" + x));
        }
    for (int i = 0; i < 13; ++i) {
        put("wr.code" + n(i), "wr.code_emb." + n(i));
        lin("wr.h" + n(i) + ".1", "wr.depth." + n(i) + ".0");
        lin("wr.h" + n(i) + ".2", "wr.depth." + n(i) + ".2");
    }

    put("te.emb", "te.emb");
    for (int i = 0; i < 3; ++i) {
        const std::string to = "te.cnn" + n(i), from = "te.cnn." + n(i);
        out[to + ".w"] = permute(read(pack, "small/" + from + ".w"), 2, 0, 1);
        put(to + ".b", from + ".b");
        put(to + ".ln.g", from + ".g");
        put(to + ".ln.b", from + ".beta");
    }
    const auto lstm = [&](const char* x) { return read(pack, std::string("small/te.lstm.") + x); };
    out["te.lstm.wih"] = cat(lstm("weight_ih_l0"), lstm("weight_ih_l0_reverse"));
    auto bias = cat(lstm("bias_ih_l0"), lstm("bias_ih_l0_reverse"));
    const auto hidden = cat(lstm("bias_hh_l0"), lstm("bias_hh_l0_reverse"));
    for (size_t i = 0; i < bias.v.size(); ++i) bias.v[i] += hidden.v[i];
    out["te.lstm.b"] = std::move(bias);
    const auto turned = [](const GpuTensor& t) { return shaped(permute(t, 1, 0, 2), {t.shape[1], t.shape[0]}); };
    out["te.lstm.whhT_f"] = turned(lstm("weight_hh_l0"));
    out["te.lstm.whhT_b"] = turned(lstm("weight_hh_l0_reverse"));

    const auto deco = [&](const std::string& from) { return read(pack, "decoder/" + from); };
    const auto conv = [&](const std::string& to, const std::string& from) {
        out[to + ".w"] = permute(deco(from + ".weight"), 2, 0, 1);
        out[to + ".b"] = deco(from + ".bias");
    };
    const auto plain = [&](const std::string& to, const std::string& from) {
        out[to + ".w"] = flat(deco(from + ".weight"));
        out[to + ".b"] = deco(from + ".bias");
    };
    const auto adain = [&](const std::string& to, const std::string& from) {
        out[to + ".fc.w"] = deco(from + ".fc.weight");
        out[to + ".fc.b"] = deco(from + ".fc.bias");
        out[to + ".inw"] = deco(from + ".norm.weight");
        out[to + ".inb"] = deco(from + ".norm.bias");
    };
    plain("dec.F0conv", "dec_f0_conv");
    plain("dec.Nconv", "dec_n_conv");
    plain("dec.asr", "asr_res");
    for (int i = -1; i < 4; ++i) {
        const std::string to = i < 0 ? "dec.enc" : "dec.dec" + n(i), from = i < 0 ? "enc" : "dec" + n(i);
        for (int k = 1; k <= 2; ++k) {
            adain(to + ".n" + n(k), from + "_n" + n(k));
            conv(to + ".c" + n(k), from + "_c" + n(k));
        }
        out[to + ".sc.w"] = flat(deco(from + "_sc.weight"));
    }
    plain("dec.dec3.pool", "dec3_pool");
    out["gen.src.w"] = flat(read(pack, "small/src.l_linear.w"));
    put("gen.src.b", "src.l_linear.b");
    out["gen.nc0.w"] = flat(permute(deco("gen_nc0.weight"), 0, 2, 1));
    out["gen.nc0.b"] = deco("gen_nc0.bias");
    plain("gen.nc1", "gen_nc1");
    const auto block = [&](const std::string& to, const std::string& from) {
        for (int j = 0; j < 3; ++j)
            for (int k = 1; k <= 2; ++k) {
                const std::string a = to + "." + n(j) + ".", b = from + "_d" + n(j) + "_";
                adain(a + "n" + n(k), b + "n" + n(k));
                conv(a + "c" + n(k), b + "c" + n(k));
                out[a + "a" + n(k)] = deco(b + "sk" + n(k) + ".alpha");
            }
    };
    for (int i = 0; i < 2; ++i) {
        auto up = permute(deco("gen_up" + n(i) + ".weight"), 2, 1, 0);
        up.shape = {up.shape[0] * up.shape[1], up.shape[2]};
        out["gen.ups" + n(i) + ".w"] = std::move(up);
        out["gen.ups" + n(i) + ".b"] = deco("gen_up" + n(i) + ".bias");
        block("gen.nres" + n(i), "gen_nr" + n(i));
        for (int j = 0; j < 3; ++j) block("gen.rb" + n(3 * i + j), "gen_rb" + n(i) + "_" + n(j));
    }
    conv("gen.post", "gen_post");
    for (const auto& v : manifest.at("voices")) {
        const auto name = v.get<std::string>();
        put("voice." + name, "pack." + name);
    }
    return out;
}

}  // namespace mithi

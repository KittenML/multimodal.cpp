// Weights of a Mithi pack, for every engine.
//   GGUF (published, tools/mithi_pack_to_gguf.py): "small/<name>" holds IndicBERT, the prosody writer, the Kokoro text
//   encoder and the voice packs, "decoder/<name>" the decoder's folded weights. F32, or BF16 where every value is one.
//   MSW1 + W1X1 (engine/tools/export_mithi_pack.py): the same tensors as two files, in a pack converted on this computer.
#pragma once

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <memory>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <vector>

#include "../turbo/gguf_table.h"

namespace mithi {

struct Ten { std::vector<int> dims; std::vector<float> f; std::vector<uint16_t> h; size_t n = 0; };
using Store = std::unordered_map<std::string, Ten>;

inline void load_msw(const std::string& path, Store& st) {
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
    }

    void read(const turbo_gguf::Slot& s, void* dst) {
        if (std::fseek(f.get(), (long)s.offset, SEEK_SET) || std::fread(dst, 1, s.nbytes, f.get()) != s.nbytes)
            throw std::runtime_error("gguf truncated");
    }
};

inline void load_gguf_small(GgufPack& pack, Store& st) {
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

}  // namespace mithi

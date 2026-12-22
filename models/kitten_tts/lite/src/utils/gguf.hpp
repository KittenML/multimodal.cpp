// The header of a Kitten TTS 0.8 GGUF (tools/kitten08_to_gguf.py): string KVs and the tensor table. Weights keep their
// W1X1 names; "kitten.arch" is the architecture JSON and "kitten.json" / "kitten.vocab" / "voices.N" the voice pack.
#pragma once
#include <cstdint>
#include <cstdio>
#include <map>
#include <stdexcept>
#include <string>
#include <vector>

#include "../../../../turbo/gguf_read.h"  // header-only GGUF cursor
#include "file_open.hpp"

struct KtGgufTensor {
    std::vector<int32_t> shape;  // logical (torch) order
    uint64_t offset = 0;         // from the start of the file
    size_t nbytes = 0;
};

struct KtGguf {
    std::map<std::string, std::string> kv;
    std::map<std::string, KtGgufTensor> tensors;
};

// True and *out filled for a GGUF file, false for any other (or unreadable) file. Throws on a damaged GGUF.
inline bool kt_read_gguf(const std::string& path, KtGguf* out) {
    FILE* f = fopen_utf8(path, "rb");
    if (!f) return false;
    std::vector<uint8_t> head(4);
    if (std::fread(head.data(), 1, 4, f) != 4 || !turbo_gguf::is_gguf(head.data(), 4)) {
        std::fclose(f);
        return false;
    }
    std::fseek(f, 0, SEEK_END);
    const long size = std::ftell(f);
    std::fseek(f, 4, SEEK_SET);
    // shortcut: the header (arch, vocab, tensor table) must fit in 8 MiB; the 0.8 files use under 200 KiB.
    head.resize(size > (8 << 20) ? (8 << 20) : (size_t)size);
    const bool read = size >= 4 && std::fread(head.data() + 4, 1, head.size() - 4, f) == head.size() - 4;
    std::fclose(f);
    if (!read) throw std::runtime_error("cannot read " + path);

    turbo_gguf::detail::Cursor c{head.data() + 4, head.data() + head.size()};
    const uint32_t version = c.get<uint32_t>();
    if (version != 2 && version != 3) throw std::runtime_error("unsupported GGUF version in " + path);
    const uint64_t n_tensors = c.get<uint64_t>(), n_kv = c.get<uint64_t>();
    uint64_t alignment = 32;
    for (uint64_t i = 0; i < n_kv; ++i) {
        const std::string key(c.str());
        const uint32_t type = c.get<uint32_t>();
        if (type == 8) {
            out->kv[key] = std::string(c.str());
        } else if (type == 4 && key == "general.alignment") {
            alignment = c.get<uint32_t>();
        } else {  // the converter writes no other value types; arrays throw here
            const size_t n = turbo_gguf::detail::scalar_size(type);
            c.need(n);
            c.p += n;
        }
    }
    std::vector<std::pair<std::string, KtGgufTensor>> infos;
    for (uint64_t i = 0; i < n_tensors; ++i) {
        const std::string name(c.str());
        const uint32_t nd = c.get<uint32_t>();
        if (nd < 1 || nd > 4) throw std::runtime_error("bad GGUF tensor rank in " + path);
        KtGgufTensor t;
        t.shape.resize(nd);
        uint64_t values = 1;
        for (uint32_t d = 0; d < nd; ++d) {
            const uint64_t n = c.get<uint64_t>();
            if (n < 1 || n > (1u << 30) || values > (uint64_t)size / n) throw std::runtime_error("bad GGUF shape in " + path);
            values *= n;
            t.shape[nd - 1 - d] = (int32_t)n;
        }
        const uint32_t dtype = c.get<uint32_t>();
        const size_t width = dtype == 0 || dtype == 26 ? 4 : dtype == 1 || dtype == 30 ? 2 : dtype == 24 ? 1 : 0;
        if (!width) throw std::runtime_error("unsupported GGUF tensor type in " + path);
        t.nbytes = (size_t)values * width;
        t.offset = c.get<uint64_t>();
        infos.emplace_back(name, std::move(t));
    }
    if (!alignment) throw std::runtime_error("bad GGUF alignment in " + path);
    const uint64_t data = ((uint64_t)(c.p - head.data()) + alignment - 1) / alignment * alignment;
    for (auto& [name, t] : infos) {
        if (data > (uint64_t)size || t.offset > (uint64_t)size - data || t.nbytes > (uint64_t)size - data - t.offset)
            throw std::runtime_error("GGUF tensor " + name + " is outside " + path);
        t.offset += data;
        out->tensors[name] = std::move(t);
    }
    return true;
}

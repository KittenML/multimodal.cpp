// The header of a Kitten TTS 0.8 GGUF (tools/kitten08_to_gguf.py): string KVs and the tensor table. Weights keep their
// W1X1 names; "kitten.arch" is the architecture JSON and "kitten.json" / "kitten.vocab" / "voices.N" the voice pack.
#pragma once
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <iterator>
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

// The bytes of a data file. "<x>.gguf/<name>" names <name> inside <x>.gguf: its tensor (a bundle of files made by
// tools/kitten_tiny_to_gguf.py) or its string KV. Any other path is read as a file. False when there is none.
inline bool kt_read_data_file(const std::string& path, std::string& out) {
    std::ifstream plain(path, std::ios::binary);
    if (plain) {
        out.assign(std::istreambuf_iterator<char>(plain), {});
        return true;
    }
    const size_t at = path.rfind(".gguf");
    if (at == std::string::npos || at + 6 >= path.size() || (path[at + 5] != '/' && path[at + 5] != '\\')) return false;
    const std::string file = path.substr(0, at + 5), name = path.substr(at + 6);
    KtGguf gguf;
    if (!kt_read_gguf(file, &gguf)) return false;
    if (const auto kv = gguf.kv.find(name); kv != gguf.kv.end()) {
        out = kv->second;
        return true;
    }
    const auto tensor = gguf.tensors.find(name);
    if (tensor == gguf.tensors.end()) return false;
    std::ifstream bundle(file, std::ios::binary);
    out.resize(tensor->second.nbytes);
    return bool(bundle.seekg((std::streamoff)tensor->second.offset).read(out.data(), (std::streamsize)out.size()));
}

// The scales of a quantised tensor: F32 (int8) or F16 (int4) values.
inline std::vector<float> kt_scales(const std::vector<int32_t>& shape, const uint8_t* data, size_t bytes) {
    size_t n = 1;
    for (const int32_t d : shape) {
        if (d < 1 || n > bytes / (size_t)d) throw std::runtime_error("bad quantised tensor: scale shape");
        n *= (size_t)d;
    }
    std::vector<float> out(n);
    if (bytes == n * 4) {
        std::memcpy(out.data(), data, bytes);
    } else if (bytes == n * 2) {
        for (size_t i = 0; i < n; ++i) {
            uint16_t h;
            std::memcpy(&h, data + 2 * i, 2);
            out[i] = turbo_gguf::f16_to_f32(h);
        }
    } else {
        throw std::runtime_error("bad quantised tensor: scale size");
    }
    return out;
}

// Weight-only int8 / int4 (tools/kitten_tiny_to_gguf.py): value[i] = q[i] * scale[s], where s is i with its index
// along `axis` divided by `block`, and every dimension of length 1 in scale_shape shared. int4 packs each row
// (shape[0]) two values a byte, low nibble first. Throws when the sizes do not fit each other (a damaged file).
inline std::vector<float> kt_dequantize(const std::vector<int32_t>& shape, int bits, int axis, int64_t block,
                                        const uint8_t* q, size_t q_bytes, const std::vector<int32_t>& scale_shape,
                                        const float* scale, size_t n_scales) {
    const size_t rank = shape.size();
    const auto bad = [](const char* what) { throw std::runtime_error(std::string("bad quantised tensor: ") + what); };
    if (rank < 1 || rank > 4 || scale_shape.size() != rank || axis < 0 || (size_t)axis >= rank || block < 1 ||
        (bits != 4 && bits != 8))
        bad("shape, axis, block or bits");
    size_t values = 1, scales = 1;
    size_t dim[4] = {1, 1, 1, 1};
    std::vector<size_t> at[4];  // at[d][i]: what index i of dimension d adds to the scale's position
    for (size_t k = rank; k-- > 0;) {
        const size_t d = (size_t)shape[k], s = (size_t)scale_shape[k], p = 4 - rank + k;
        const size_t step = k == (size_t)axis ? (size_t)block : 1;
        if (shape[k] < 1 || d > (1u << 24) || values > (1u << 30) / d || (s != 1 && s != (d + step - 1) / step))
            bad("a dimension");
        dim[p] = d;
        at[p].resize(d);
        for (size_t i = 0; i < d; ++i) at[p][i] = s == 1 ? 0 : i / step * scales;
        values *= d;
        scales *= s;
    }
    for (size_t p = 0; p < 4 - rank; ++p) at[p] = {0};
    const size_t row = values / (size_t)shape[0], row_bytes = bits == 8 ? row : (row + 1) / 2;
    if (scales != n_scales || q_bytes != row_bytes * (size_t)shape[0]) bad("data or scale size");
    std::vector<float> out(values);
    size_t i = 0;
    for (size_t a = 0; a < dim[0]; ++a)
        for (size_t b = 0; b < dim[1]; ++b)
            for (size_t c = 0; c < dim[2]; ++c)
                for (size_t d = 0; d < dim[3]; ++d, ++i) {
                    int v;
                    if (bits == 8) {
                        v = (int8_t)q[i];
                    } else {
                        const size_t j = i % row;
                        v = (q[i / row * row_bytes + j / 2] >> (j % 2 * 4)) & 15;
                        v -= v > 7 ? 16 : 0;
                    }
                    out[i] = (float)v * scale[at[0][a] + at[1][b] + at[2][c] + at[3][d]];
                }
    return out;
}

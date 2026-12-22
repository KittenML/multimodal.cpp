// SPDX-License-Identifier: GPL-3.0-only (Multimodal.cpp GPL build; Sano plugin)
#include "pack.h"

#include <cstring>
#include <filesystem>
#include <fstream>
#include <sstream>
#include <stdexcept>

#include "../../../turbo/gguf_read.h"  // header-only GGUF cursor

namespace sano {

float half_to_float(uint16_t h) {
    const uint32_t sign = (h & 0x8000u) << 16;
    uint32_t exp = (h >> 10) & 0x1Fu;
    uint32_t mant = h & 0x3FFu;
    uint32_t bits;
    if (exp == 0) {
        if (mant == 0) {
            bits = sign;
        } else {  // subnormal half -> normal float (exact)
            exp = 127 - 15 + 1;
            while ((mant & 0x400u) == 0) { mant <<= 1; --exp; }
            mant &= 0x3FFu;
            bits = sign | (exp << 23) | (mant << 13);
        }
    } else if (exp == 31) {
        bits = sign | 0x7F800000u | (mant << 13);
    } else {
        bits = sign | ((exp + 127 - 15) << 23) | (mant << 13);
    }
    float f;
    std::memcpy(&f, &bits, 4);
    return f;
}

const Tensor & Pack::at(const std::string & name) const {
    auto it = tensors.find(name);
    if (it == tensors.end()) throw std::runtime_error("sano pack: missing tensor " + name);
    return it->second;
}

static std::vector<std::string> split(const std::string & s, char d) {
    std::vector<std::string> out;
    std::string cur;
    std::istringstream is(s);
    while (std::getline(is, cur, d)) out.push_back(cur);
    return out;
}

static void read_tables(std::istream & ph, std::istream & cf, Pack & p) {
    std::string line;
    while (std::getline(ph, line)) {
        if (line.empty()) continue;
        auto f = split(line, '\t');
        std::string sym;
        for (size_t i = 0; i + 1 < f[0].size(); i += 2) sym.push_back(static_cast<char>(std::stoi(f[0].substr(i, 2), nullptr, 16)));
        p.phoneme_ids.emplace(sym, std::stoi(f[1]));
    }
    while (std::getline(cf, line)) {
        if (line.empty()) continue;
        auto tab = line.find('\t');
        p.config[line.substr(0, tab)] = line.substr(tab + 1);
    }
}

static void add_f16(Pack & p, const std::string & name, Tensor t, const char * raw) {
    t.data.resize(t.numel());
    for (int64_t i = 0; i < t.numel(); ++i) {
        uint16_t h;
        std::memcpy(&h, raw + 2 * i, 2);
        t.data[i] = half_to_float(h);
    }
    p.tensors.emplace(name, std::move(t));
}

// One GGUF (tools/sano_pack_to_gguf.py): the same F16 tensors, the two tables as string KVs.
static void read_gguf(const std::vector<char> & file, Pack & p) {
    const auto * base = reinterpret_cast<const uint8_t *>(file.data());
    if (!turbo_gguf::is_gguf(base, file.size())) throw std::runtime_error("sano pack: not a GGUF file");
    turbo_gguf::detail::Cursor c{base + 4, base + file.size()};
    if (c.get<uint32_t>() != 3) throw std::runtime_error("sano pack: unsupported GGUF version");
    const uint64_t n_tensors = c.get<uint64_t>(), n_kv = c.get<uint64_t>();
    std::map<std::string, std::string> kv;
    for (uint64_t i = 0; i < n_kv; ++i) {
        const std::string key(c.str());
        if (c.get<uint32_t>() != 8) throw std::runtime_error("sano pack: unexpected GGUF value type");
        kv[key] = std::string(c.str());
    }
    std::vector<std::pair<std::string, std::pair<Tensor, uint64_t>>> infos;
    for (uint64_t i = 0; i < n_tensors; ++i) {
        const std::string name(c.str());
        const uint32_t nd = c.get<uint32_t>();
        if (nd < 1 || nd > 4) throw std::runtime_error("sano pack: bad tensor rank " + name);
        Tensor t;
        t.shape.resize(nd);
        uint64_t values = 1;
        for (uint32_t d = 0; d < nd; ++d) {
            const uint64_t n = c.get<uint64_t>();
            if (n < 1 || n > file.size() || values > file.size() / n) throw std::runtime_error("sano pack: bad shape " + name);
            values *= n;
            t.shape[nd - 1 - d] = static_cast<int64_t>(n);
        }
        if (c.get<uint32_t>() != 1) throw std::runtime_error("sano pack: tensor is not F16 " + name);
        infos.push_back({name, {std::move(t), c.get<uint64_t>()}});
    }
    const uint64_t data = (static_cast<uint64_t>(c.p - base) + 31) / 32 * 32;  // the converter's alignment
    for (auto & info : infos) {
        Tensor & t = info.second.first;
        const uint64_t off = info.second.second, nbytes = 2 * static_cast<uint64_t>(t.numel());
        if (data > file.size() || off > file.size() - data || nbytes > file.size() - data - off)
            throw std::runtime_error("sano pack: bad tensor extent " + info.first);
        add_f16(p, info.first, std::move(t), file.data() + data + off);
    }
    std::istringstream ph(kv["sano.phonemes"]), cf(kv["sano.config"]);
    read_tables(ph, cf, p);
}

Pack load_pack(const std::string & dir) {
    Pack p;
    p.dir = dir;
    if (std::filesystem::is_regular_file(dir)) {  // one .gguf file instead of the pack directory
        std::ifstream single(dir, std::ios::binary);
        std::vector<char> file((std::istreambuf_iterator<char>(single)), {});
        read_gguf(file, p);
    } else {
    std::ifstream blob_file(dir + "/weights.fp16.bin", std::ios::binary);
    if (!blob_file) throw std::runtime_error("sano pack: cannot open weights in " + dir);
    std::vector<char> blob((std::istreambuf_iterator<char>(blob_file)), {});
    std::ifstream index(dir + "/index.tsv");
    std::string line;
    while (std::getline(index, line)) {
        if (line.empty()) continue;
        auto f = split(line, '\t');
        if (f.size() != 5) throw std::runtime_error("sano pack: bad index line");
        Tensor t;
        for (auto & d : split(f[2], ',')) t.shape.push_back(std::stoll(d));
        const int64_t off = std::stoll(f[3]), nbytes = std::stoll(f[4]);
        if (nbytes != t.numel() * 2 || off + nbytes > static_cast<int64_t>(blob.size()))
            throw std::runtime_error("sano pack: bad tensor extent " + f[0]);
        add_f16(p, f[0], std::move(t), blob.data() + off);
    }
    std::ifstream ph(dir + "/phonemes.tsv"), cf(dir + "/config.tsv");
    read_tables(ph, cf, p);
    }
    if (p.tensors.size() != 108) throw std::runtime_error("sano pack: expected 108 tensors");
    return p;
}

}  // namespace sano

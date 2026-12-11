// SPDX-License-Identifier: GPL-3.0-only (Multimodal.cpp GPL build; Sano plugin)
#include "pack.h"

#include <cstring>
#include <fstream>
#include <sstream>
#include <stdexcept>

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

Pack load_pack(const std::string & dir) {
    Pack p;
    p.dir = dir;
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
        t.data.resize(t.numel());
        for (int64_t i = 0; i < t.numel(); ++i) {
            uint16_t h;
            std::memcpy(&h, blob.data() + off + 2 * i, 2);
            t.data[i] = half_to_float(h);
        }
        p.tensors.emplace(f[0], std::move(t));
    }
    std::ifstream ph(dir + "/phonemes.tsv");
    while (std::getline(ph, line)) {
        if (line.empty()) continue;
        auto f = split(line, '\t');
        std::string sym;
        for (size_t i = 0; i + 1 < f[0].size(); i += 2) sym.push_back(static_cast<char>(std::stoi(f[0].substr(i, 2), nullptr, 16)));
        p.phoneme_ids.emplace(sym, std::stoi(f[1]));
    }
    std::ifstream cf(dir + "/config.tsv");
    while (std::getline(cf, line)) {
        if (line.empty()) continue;
        auto tab = line.find('\t');
        p.config[line.substr(0, tab)] = line.substr(tab + 1);
    }
    if (p.tensors.size() != 108) throw std::runtime_error("sano pack: expected 108 tensors");
    return p;
}

}  // namespace sano

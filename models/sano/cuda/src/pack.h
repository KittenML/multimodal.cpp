// SPDX-License-Identifier: GPL-3.0-only (Multimodal.cpp GPL build; Sano plugin)
#pragma once
#include <cstdint>
#include <map>
#include <string>
#include <unordered_map>
#include <vector>

namespace sano {

struct Tensor {
    std::vector<int64_t> shape;
    std::vector<float> data;   // fp16 widened to fp32 (exact)
    int64_t numel() const { int64_t n = 1; for (auto d : shape) n *= d; return n; }
};

struct Pack {
    std::map<std::string, Tensor> tensors;
    std::unordered_map<std::string, int32_t> phoneme_ids;
    std::map<std::string, std::string> config;
    std::string dir;
    const Tensor & at(const std::string & name) const;
    int64_t cfg_i(const std::string & k) const { return std::stoll(config.at(k)); }
    double cfg_d(const std::string & k) const { return std::stod(config.at(k)); }
};

Pack load_pack(const std::string & dir);
float half_to_float(uint16_t h);

}  // namespace sano

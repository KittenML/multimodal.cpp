// torch_cpu_rng.hpp - the PyTorch CPU default-generator stream (mt19937), as Kokoro's SineGen consumes it.
//
// Why: Kokoro's vocoder source draws 3 random tensors per segment (rand_ini, sine noise, unused uv noise).
// Reproducing torch's stream lets a seeded Multimodal.cpp request use the same noise realisation as the PyTorch
// reference, so parity can be checked sample by sample and the quality gate pairs the same seed.
// Semantics follow aten/src/ATen/core/{MT19937RNGEngine.h,DistributionsHelper.h,TransformationHelper.h} and
// aten/src/ATen/native/cpu/DistributionTemplates.h (torch 2.8):
//   random()   = one mt19937 draw; random64() = (draw1 << 32) | draw2
//   uniform float  = (random() & 0xFFFFFF) * 2^-24
//   uniform double = (random64() & (2^53-1)) * 2^-53
//   normal (serial path, non-contiguous or < 16 elements): double Box-Muller with one cached sample
//   normal_fill (contiguous float, >= 16 elements): n uniform floats, +16 if n % 16 (values not needed here)
#pragma once
#include <cmath>
#include <cstdint>
#include <random>

struct TorchCpuRng {
    std::mt19937 eng;
    bool has_cached = false;
    double cached = 0.0;

    explicit TorchCpuRng(uint64_t seed = 0) { manual_seed(seed); }
    void manual_seed(uint64_t seed) {
        eng.seed(static_cast<uint32_t>(seed & 0xffffffffULL));
        has_cached = false;
    }
    uint32_t random() { return static_cast<uint32_t>(eng()); }
    uint64_t random64() {
        const uint64_t hi = random();
        const uint64_t lo = random();
        return (hi << 32) | lo;
    }
    float uniform_float() { return static_cast<float>(random() & 0xFFFFFFu) * (1.0f / 16777216.0f); }
    double uniform_double() { return static_cast<double>(random64() & ((1ULL << 53) - 1)) * std::ldexp(1.0, -53); }
    double normal_double() {
        if (has_cached) {
            has_cached = false;
            return cached;
        }
        const double u1 = uniform_double();
        const double u2 = uniform_double();
        const double r = std::sqrt(-2.0 * std::log1p(-u2));
        const double theta = 2.0 * 3.14159265358979323846 * u1;
        cached = r * std::sin(theta);
        has_cached = true;
        return r * std::cos(theta);
    }
    // torch.randn on a contiguous float tensor of n elements: only the draw count matters to later draws.
    void skip_normal_fill_float(int64_t n) {
        if (n >= 16) {
            const int64_t draws = n + ((n % 16) ? 16 : 0);
            eng.discard(static_cast<unsigned long long>(draws));
        } else {
            for (int64_t i = 0; i < n; ++i) (void)normal_double();
        }
    }
};

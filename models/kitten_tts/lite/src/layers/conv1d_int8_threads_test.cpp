// Conv1dInt8 on x86-64 Linux gives the same bytes at every thread count.
//   cmake --build <build dir> --target kt_conv1d_int8_threads_test && ctest --test-dir <build dir>
#include "backend/backend.hpp"
#include "layers/conv1d.hpp"
#include <cstdio>
#include <cstring>
#include <omp.h>
#include <random>
#include <vector>

bool kitten_cpu_backend_linked();  // backend/cpu/cpu_backend.cpp

int main()
{
    if (!kitten_cpu_backend_linked() || !set_active_backend("cpu")) return 1;
    const int C_in = 96, C_out = 80, kernel = 7, T = 500;
    std::mt19937 rng(1);
    std::uniform_int_distribution<int> i8(-127, 127);
    std::uniform_real_distribution<float> f32(-1.f, 1.f);
    std::vector<int8_t> weights((size_t)C_out * C_in * kernel);
    std::vector<float> scales(C_out), bias(C_out), in((size_t)T * C_in);
    for (auto& x : weights) x = (int8_t)i8(rng);
    for (auto& x : scales) x = (f32(rng) + 2.f) / 1000.f;
    for (auto& x : bias) x = f32(rng);
    for (auto& x : in) x = f32(rng);

    Conv1dInt8 conv;
    conv.name = "conv";
    conv.C_in = C_in;
    conv.C_out = C_out;
    conv.kernel_size = kernel;
    conv.padding = kernel / 2;
    conv.load_weights([&](const std::string& key, std::vector<int32_t>&, std::vector<uint8_t>& data) {
        const auto give = [&](const auto& v) {
            const auto* first = reinterpret_cast<const uint8_t*>(v.data());
            data.assign(first, first + v.size() * sizeof(v[0]));
            return true;
        };
        if (key == "conv.weight_i8") return give(weights);
        if (key == "conv.w_scales") return give(scales);
        return key == "conv.bias" && give(bias);
    });

    const TensorView input{{in.data(), MemSpace::Host, in.size() * sizeof(float)}, {C_in, T, 1}};
    std::vector<float> one, out((size_t)T * C_out);
    for (const int threads : {1, 2, 3, 4, 8}) {
        omp_set_num_threads(threads);
        ScratchPads scratch;
        conv.forward(&input, 1, {out.data(), MemSpace::Host, out.size() * sizeof(float)}, scratch);
        if (one.empty()) one = out;
        if (std::memcmp(one.data(), out.data(), out.size() * sizeof(float)) != 0) {
            std::fprintf(stderr, "int8 conv output with %d threads differs from 1 thread\n", threads);
            return 1;
        }
    }
    std::puts("conv1d_int8_threads=true");
    return 0;
}

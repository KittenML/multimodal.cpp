// The published Mithi weights as the GPU engines read them (models/mithi/gpu_weights.h): the CUDA fold comes back to the
// last bit, and the layouts keep each value where hip/tools/export_pack.py puts it.
#include <cstdio>
#include <filesystem>
#include <iostream>

#include "../models/mithi/gpu_weights.h"

namespace {

void require(bool ok, const char* what) {
    if (!ok) throw std::runtime_error(what);
}

template <class T>
void put(std::string& out, T v) {
    out.append(reinterpret_cast<const char*>(&v), sizeof v);
}

// One F32 tensor as a GGUF file.
void write_gguf(const std::filesystem::path& path, const std::string& name, std::vector<uint64_t> shape, const std::vector<float>& v) {
    std::string b = "GGUF";
    put<uint32_t>(b, 3);
    put<uint64_t>(b, 1);
    put<uint64_t>(b, 0);
    put<uint64_t>(b, name.size());
    b += name;
    put<uint32_t>(b, (uint32_t)shape.size());
    for (auto it = shape.rbegin(); it != shape.rend(); ++it) put<uint64_t>(b, *it);
    put<uint32_t>(b, 0);
    put<uint64_t>(b, 0);
    b.resize((b.size() + 31) / 32 * 32, '\0');
    b.append(reinterpret_cast<const char*>(v.data()), v.size() * 4);
    std::ofstream(path, std::ios::binary) << b;
}

}  // namespace

int main() try {
    const auto dir = std::filesystem::temp_directory_path() / "mm_mithi_weights_test";
    std::filesystem::remove_all(dir);
    std::filesystem::create_directories(dir);

    // Two channels of BF16 values, folded with a factor that a CPU rounded and one that a GPU rounded.
    const std::vector<uint16_t> v = {0x3f80, 0xbe9a, 0x0000, 0x3c21, 0xc013, 0x3dcd};
    const std::vector<double> cpu = {0.7312345678, 1.0912345678}, cuda = {0.7312345999, 1.0912345111};
    std::vector<float> folded(v.size()), wanted(v.size());
    for (size_t i = 0; i < v.size(); ++i) {
        const double x = mithi::gpu_detail::widen(v[i]);
        folded[i] = (float)(x * cpu[i / 3]);
        wanted[i] = (float)(x * cuda[i / 3]);
    }
    require(folded != wanted, "the two folds should differ here");
    write_gguf(dir / "w.gguf", "decoder/a.weight", {2, 1, 3}, folded);
    std::ofstream(dir / "cuda_fold.f64", std::ios::binary).write(reinterpret_cast<const char*>(cuda.data()), 16);
    {  // Windows deletes the folder only once the pack is closed.
        mithi::GgufPack pack((dir / "w.gguf").string());
        std::map<std::string, mithi::GpuTensor> out;
        mithi::fold_for_cuda(dir.string(), {{"cuda_fold", {"decoder/a.weight"}}}, pack, out);
        require(out.at("decoder/a.weight").v == wanted, "the CUDA fold is not exact");
        bool refused = false;
        try {
            mithi::fold_for_cuda(dir.string(), {{"cuda_fold", {"decoder/a.weight", "decoder/a.weight"}}}, pack, out);
        } catch (const std::runtime_error&) {
            refused = true;
        }
        require(refused, "a short factor file should be refused");
    }

    // (Cout, Cin, K) = (2, 1, 3) -> (K, Cout, Cin)
    const auto taps = mithi::gpu_detail::permute({{2, 1, 3}, {0, 1, 2, 10, 11, 12}}, 2, 0, 1);
    require(taps.shape == std::vector<int64_t>{3, 2, 1} && taps.v == std::vector<float>{0, 10, 1, 11, 2, 12}, "conv taps");
    const auto turned = mithi::gpu_detail::permute({{2, 3}, {0, 1, 2, 10, 11, 12}}, 1, 0, 2);
    require(turned.v == std::vector<float>{0, 10, 1, 11, 2, 12}, "transposed matrix");
    const auto rows = mithi::gpu_detail::cat({{1, 2}, {1, 2}}, {{1, 2}, {3, 4}});
    require(rows.shape == std::vector<int64_t>{2, 2} && rows.v == std::vector<float>{1, 2, 3, 4}, "joined rows");
    std::filesystem::remove_all(dir);
    std::puts("Mithi weights: exact CUDA fold and layouts");
    return 0;
} catch (const std::exception& e) {
    std::cerr << "FAIL: " << e.what() << '\n';
    return 1;
}

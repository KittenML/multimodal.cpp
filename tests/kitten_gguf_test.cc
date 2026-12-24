// The Lite engine's GGUF helpers (models/kitten_tts/lite/src/utils/gguf.hpp): int8 / int4 weights and data files
// kept inside a GGUF.
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <string>

#include "../models/kitten_tts/lite/src/utils/gguf.hpp"

#define CHECK(x) do { if (!(x)) { std::fprintf(stderr, "line %d: %s\n", __LINE__, #x); std::exit(1); } } while (0)

namespace {
template <class T>
void put(std::string& out, T value) {
    out.append(reinterpret_cast<const char*>(&value), sizeof value);
}
void text(std::string& out, const std::string& value) {
    put<uint64_t>(out, value.size());
    out += value;
}
template <class Call>
bool throws(Call call) {
    try { call(); } catch (const std::runtime_error&) { return true; }
    return false;
}
}  // namespace

int main() {
    // one string KV and one I8 tensor of 5 bytes named like a file
    std::string gguf = "GGUF";
    put<uint32_t>(gguf, 3);
    put<uint64_t>(gguf, 1);
    put<uint64_t>(gguf, 1);
    text(gguf, "kitten.vocab");
    put<uint32_t>(gguf, 8);
    text(gguf, "{\"$\": 0}");
    text(gguf, "g2p/config.json");
    put<uint32_t>(gguf, 1);
    put<uint64_t>(gguf, 5);
    put<uint32_t>(gguf, 24);
    put<uint64_t>(gguf, 0);
    gguf.resize((gguf.size() + 31) / 32 * 32);
    gguf += "hello";

    const auto path = (std::filesystem::temp_directory_path() / "mm_kitten_gguf_test.gguf").string();
    std::ofstream(path, std::ios::binary) << gguf;
    std::string out;
    CHECK(kt_read_data_file(path + "/g2p/config.json", out) && out == "hello");
    CHECK(kt_read_data_file(path + "/kitten.vocab", out) && out == "{\"$\": 0}");
    CHECK(kt_read_data_file(path, out) && out == gguf);
    CHECK(!kt_read_data_file(path + "/missing.json", out));
    CHECK(!kt_read_data_file(path + ".absent/kitten.vocab", out));
    std::filesystem::remove(path);

    // int4, two values a byte (low nibble first), scales in blocks of 2 along the row: {{1,-8,7},{-1,2,3}}
    const uint8_t q4[] = {0x81, 0x07, 0x2f, 0x03};
    const float s4[] = {2, 10, 0.5f, 100};
    CHECK((kt_dequantize({2, 3}, 4, 1, 2, q4, 4, {2, 2}, s4, 4) == std::vector<float>{2, -16, 70, -0.5f, 1, 300}));
    // int8, one scale a row of a [2, 1, 2] weight
    const uint8_t q8[] = {127, 0x81, 2, 3};
    const float s8[] = {1, 2};
    CHECK((kt_dequantize({2, 1, 2}, 8, 0, 1, q8, 4, {2, 1, 1}, s8, 2) == std::vector<float>{127, -127, 4, 6}));
    CHECK(throws([&] { kt_dequantize({2, 3}, 4, 1, 2, q4, 3, {2, 2}, s4, 4); }));
    CHECK(throws([&] { kt_dequantize({2, 3}, 8, 0, 1, q8, 4, {2, 1}, s8, 2); }));

    const uint8_t half[] = {0x00, 0x3e, 0x00, 0xc0};  // 1.5, -2 in float16
    CHECK((kt_scales({2, 1}, half, 4) == std::vector<float>{1.5f, -2.0f}));
    CHECK(throws([&] { kt_scales({3}, half, 4); }));
    return 0;
}

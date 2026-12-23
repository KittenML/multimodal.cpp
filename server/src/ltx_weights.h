// Tells the dev and the distilled LTX-2.5 transformer apart.
// Both files have the same tensor names, shapes and metadata, so a wrong pairing loads and only makes bad clips. The weight
// matrices do differ; converters keep this small one unquantised, so its first values identify the model.
#pragma once
#include <array>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <fstream>
#include <iterator>
#include <string>
#include <string_view>

namespace vc {

enum class LtxWeights { unknown, dev, distilled };

namespace ltx_weights_detail {

inline constexpr const char* kTensor = "audio_adaln_single.emb.timestep_embedder.linear_1.weight";
using Row = std::array<float, 16>;
inline constexpr Row kDev = {
    -0.000299453735f, -0.000237464905f, 0.000598907471f, -0.000843048096f, -0.00103759766f, 0.000846862793f,
    -0.000469207764f, -0.000434875488f, 0.000421524048f, 0.00093460083f, 0.000984191895f, 6.03199005e-05f,
    -0.0018081665f, -0.000801086426f, -0.00013256073f, -0.000126838684f};
inline constexpr Row kDistilled = {
    3.0040741e-05f, -0.00105285645f, -0.000602722168f, 0.000206947327f, -0.00152587891f, 0.00121307373f,
    -0.000442504883f, -0.00026512146f, -0.000919342041f, -0.000151634216f, -0.000667572021f, -0.0003490448f,
    -0.00194549561f, -0.000873565674f, -0.000173568726f, 0.000185012817f};

struct Reader {
  std::ifstream in;
  template <class T>
  T get() {
    T value{};
    in.read(reinterpret_cast<char*>(&value), sizeof(value));
    return value;
  }
  std::string text() {
    const auto size = get<uint64_t>();
    if (!in || size > (1u << 26)) {
      in.setstate(std::ios::failbit);
      return {};
    }
    std::string value(size, '\0');
    in.read(value.data(), std::streamsize(size));
    return value;
  }
  void skip(uint32_t type) {  // one GGUF metadata value
    static constexpr int kBytes[] = {1, 1, 2, 2, 4, 4, 4, 1, 0, 0, 8, 8, 8};
    if (type == 8) {
      text();
    } else if (type == 9) {
      const auto item = get<uint32_t>();
      const auto count = get<uint64_t>();
      if (item == 9) in.setstate(std::ios::failbit);
      for (uint64_t i = 0; in && i < count; ++i) skip(item);
    } else if (type < std::size(kBytes)) {
      in.ignore(kBytes[type]);
    } else {
      in.setstate(std::ios::failbit);
    }
  }
};

inline float widen(uint16_t bits, bool bf16) {
  if (bf16) {
    const uint32_t wide = uint32_t(bits) << 16;
    float value;
    std::memcpy(&value, &wide, sizeof(value));
    return value;
  }
  const int exponent = bits >> 10 & 31, fraction = bits & 1023;
  const float size = std::ldexp(float(exponent ? fraction | 1024 : fraction), (exponent ? exponent : 1) - 25);
  return bits >> 15 ? -size : size;
}

// The two models are a relative distance of 1.0 apart here; storing them as F32, BF16 or F16 moves them less than 0.001.
inline bool close_to(const Row& row, const Row& known) {
  float off = 0, size = 0;
  for (size_t i = 0; i < row.size(); ++i) off += (row[i] - known[i]) * (row[i] - known[i]), size += known[i] * known[i];
  return off < 0.01f * size;
}

}  // namespace ltx_weights_detail

// unknown: not a GGUF file, no such tensor, quantised, or other weights (a fine-tune).
inline LtxWeights identify_ltx_weights(const std::string& path) {
  using namespace ltx_weights_detail;
  Reader file{std::ifstream(path, std::ios::binary)};
  char magic[4]{};
  file.in.read(magic, 4);
  if (!file.in || std::memcmp(magic, "GGUF", 4) || file.get<uint32_t>() < 2) return LtxWeights::unknown;
  const auto tensors = file.get<uint64_t>(), entries = file.get<uint64_t>();
  uint64_t alignment = 32, offset = 0;
  uint32_t type = 0;
  bool found = false;
  for (uint64_t i = 0; file.in && i < entries; ++i) {
    const auto key = file.text();
    const auto kind = file.get<uint32_t>();
    if (key == "general.alignment" && kind == 4) alignment = file.get<uint32_t>();
    else file.skip(kind);
  }
  for (uint64_t i = 0; file.in && i < tensors; ++i) {
    const auto name = file.text();
    const auto dims = file.get<uint32_t>();
    if (dims > 4) return LtxWeights::unknown;
    file.in.ignore(dims * 8);
    const auto kind = file.get<uint32_t>();
    const auto at = file.get<uint64_t>();
    const std::string_view wanted = kTensor;
    if (name.size() >= wanted.size() && name.compare(name.size() - wanted.size(), wanted.size(), wanted) == 0)
      found = true, type = kind, offset = at;
  }
  if (!file.in || !found || !alignment) return LtxWeights::unknown;
  const auto data = (uint64_t(file.in.tellg()) + alignment - 1) / alignment * alignment;
  file.in.seekg(std::streamoff(data + offset));
  Row row{};
  for (auto& value : row) {
    if (type == 0) value = file.get<float>();
    else if (type == 1 || type == 30) value = widen(file.get<uint16_t>(), type == 30);
    else return LtxWeights::unknown;
  }
  if (!file.in) return LtxWeights::unknown;
  return close_to(row, kDistilled) ? LtxWeights::distilled : close_to(row, kDev) ? LtxWeights::dev : LtxWeights::unknown;
}

}  // namespace vc

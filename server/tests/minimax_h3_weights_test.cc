// Check that the weight loader copies only the selected tensors into the given buffer type, byte for byte, and leaves the
// others in the mapped file; and that a narrowing copy holds an F32 tensor as BF16, or refuses a value BF16 cannot hold.
#include "minimax_h3_weights.h"

#include <ggml-backend.h>
#include <gguf.h>

#include <cstdio>
#include <cstring>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

// Writes an F32 matrix that spans several narrowed parts, a BF16 matrix and an F32 matrix that stays in the file.
// inexact: one value of the first matrix needs more than BF16's 8 bits of mantissa.
bool write_narrow(const char* path, int64_t values, bool inexact) {
  const std::unique_ptr<ggml_context, decltype(&ggml_free)> context(
      ggml_init({3 * ggml_tensor_overhead() + size_t(values) * sizeof(float) + 4096, nullptr, false}), &ggml_free);
  const std::unique_ptr<gguf_context, decltype(&gguf_free)> file(gguf_init_empty(), &gguf_free);
  auto* narrow = ggml_new_tensor_2d(context.get(), GGML_TYPE_F32, 1024, values / 1024);
  auto* half = ggml_new_tensor_2d(context.get(), GGML_TYPE_BF16, 16, 4);
  auto* stays = ggml_new_tensor_2d(context.get(), GGML_TYPE_F32, 16, 4);
  ggml_set_name(narrow, "block.narrow");
  ggml_set_name(half, "block.half");
  ggml_set_name(stays, "other.stays");
  // Quarters below 64 are exact in BF16.
  for (int64_t i = 0; i < values; ++i) static_cast<float*>(narrow->data)[i] = float(i % 251) / 4.0f - 31.0f;
  if (inexact) static_cast<float*>(narrow->data)[values - 1] = 1.0f + 1.0f / 1048576.0f;
  for (int i = 0; i < 64; ++i) static_cast<ggml_bf16_t*>(half->data)[i] = ggml_fp32_to_bf16(float(i));
  for (int i = 0; i < 64; ++i) static_cast<float*>(stays->data)[i] = 0.1f * float(i);
  for (auto* tensor : {narrow, half, stays}) gguf_add_tensor(file.get(), tensor);
  return gguf_write_to_file(file.get(), path, false);
}

int narrowing(const std::string& path) {
  constexpr int64_t kValues = 1024 * 3000;  // 12 MB: two 8 MiB parts
  const auto selected = [](std::string_view name) { return name.starts_with("block."); };
  if (!write_narrow(path.c_str(), kValues, false)) return std::puts("FAIL: could not write the narrowing test file"), 1;
  {
    vc::media::MiniMaxH3Weights weights(path);
    weights.pin(ggml_backend_cpu_buffer_type(), selected, false, true);
    const auto &narrow = weights.at("block.narrow"), &half = weights.at("block.half"), &stays = weights.at("other.stays");
    if (narrow.type != GGML_TYPE_BF16 || narrow.bytes != size_t(kValues) * sizeof(ggml_bf16_t))
      return std::puts("FAIL: the F32 matrix was not narrowed"), 1;
    for (int64_t i = 0; i < kValues; ++i) {
      ggml_bf16_t value;
      std::memcpy(&value, narrow.data + i * sizeof(value), sizeof(value));
      if (ggml_bf16_to_fp32(value) != float(i % 251) / 4.0f - 31.0f)
        return std::printf("FAIL: narrowed element %lld\n", (long long)i), 1;
    }
    if (half.type != GGML_TYPE_BF16 || half.bytes != 64 * sizeof(ggml_bf16_t)) return std::puts("FAIL: BF16 matrix changed"), 1;
    for (int i = 0; i < 64; ++i) {
      ggml_bf16_t value;
      std::memcpy(&value, half.data + i * sizeof(value), sizeof(value));
      if (ggml_bf16_to_fp32(value) != float(i)) return std::printf("FAIL: BF16 element %d\n", i), 1;
    }
    if (stays.type != GGML_TYPE_F32 || stays.bytes != 64 * sizeof(float) || !weights.mapped(stays))
      return std::puts("FAIL: a tensor that was not selected changed"), 1;
  }
  if (!write_narrow(path.c_str(), kValues, true)) return std::puts("FAIL: could not write the inexact test file"), 1;
  vc::media::MiniMaxH3Weights weights(path);
  try {
    weights.pin(ggml_backend_cpu_buffer_type(), selected, false, true);
  } catch (const std::runtime_error& error) {
    if (std::string(error.what()).find("block.narrow") != std::string::npos) return 0;
    return std::printf("FAIL: unexpected error: %s\n", error.what()), 1;
  }
  return std::puts("FAIL: an inexact F32 value was narrowed"), 1;
}

}  // namespace

int main(int argc, char** argv) {
  if (argc != 2) return std::puts("usage: mm_minimax_h3_weights_test FILE.gguf"), 2;
  const std::vector<std::pair<std::string, int64_t>> shapes{{"block.0.kept", 4099}, {"block.0.mapped", 513}, {"block.1.kept", 7}, {"last.kept", 65537}};
  size_t bytes = ggml_tensor_overhead() * shapes.size();
  for (const auto& [name, count] : shapes) bytes += GGML_PAD(count * sizeof(float), 64);
  {
    const std::unique_ptr<ggml_context, decltype(&ggml_free)> context(ggml_init({bytes, nullptr, false}), &ggml_free);
    const std::unique_ptr<gguf_context, decltype(&gguf_free)> file(gguf_init_empty(), &gguf_free);
    for (size_t index = 0; index < shapes.size(); ++index) {
      auto* tensor = ggml_new_tensor_1d(context.get(), GGML_TYPE_F32, shapes[index].second);
      ggml_set_name(tensor, shapes[index].first.c_str());
      for (int64_t i = 0; i < shapes[index].second; ++i) static_cast<float*>(tensor->data)[i] = float(index * 100000 + i);
      gguf_add_tensor(file.get(), tensor);
    }
    if (!gguf_write_to_file(file.get(), argv[1], false)) return std::puts("FAIL: could not write the test file"), 1;
  }

  const auto selected = [](std::string_view name) { return name.find("mapped") == std::string_view::npos; };
  const vc::media::MiniMaxH3Weights mapped(argv[1]);
  const vc::media::MiniMaxH3Weights pinned(argv[1], false, ggml_backend_cpu_buffer_type(), selected);
  const auto distance = [](const vc::media::MiniMaxH3Weights& weights, const std::string& name) {
    return weights.at(name).data - weights.at("block.0.mapped").data;
  };
  for (size_t index = 0; index < shapes.size(); ++index) {
    const auto& [name, count] = shapes[index];
    const auto &before = mapped.at(name), &after = pinned.at(name);
    if (after.bytes != count * sizeof(float) || std::memcmp(before.data, after.data, after.bytes) != 0)
      return std::printf("FAIL: %s differs\n", name.c_str()), 1;
    for (int64_t i = 0; i < count; ++i) {
      float value;
      std::memcpy(&value, after.data + i * sizeof(float), sizeof(float));
      if (value != float(index * 100000 + i)) return std::printf("FAIL: %s element %lld\n", name.c_str(), (long long)i), 1;
    }
    // Tensors that stay in the file keep their distance to each other; copied ones leave it.
    if (selected(name) == (distance(mapped, name) == distance(pinned, name)))
      return std::printf("FAIL: %s is in the wrong memory\n", name.c_str()), 1;
  }
  if (narrowing(std::string(argv[1]) + ".narrow.gguf")) return 1;
  return std::puts("PASS"), 0;
}

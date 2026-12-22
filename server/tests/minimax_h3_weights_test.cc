// Check that the weight loader copies only the selected tensors into the given buffer type, byte for byte, and leaves the
// others in the mapped file.
#include "minimax_h3_weights.h"

#include <ggml-backend.h>
#include <gguf.h>

#include <cstdio>
#include <cstring>
#include <memory>
#include <string>
#include <vector>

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
  return std::puts("PASS"), 0;
}

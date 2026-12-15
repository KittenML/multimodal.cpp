#include "ggml.h"
#include "ggml-cpu.h"
#include "gguf.h"

#include <cmath>
#include <cstdio>
#include <fstream>
#include <memory>

int main(int argc, char **argv) {
  if (argc != 2) {
    std::fprintf(stderr, "usage: mm_mrt3_projection PROJECTION.gguf\n");
    return 2;
  }
  constexpr int input_width = 3072;
  constexpr int output_width = 1024;
  ggml_context *weight_context = nullptr;
  std::unique_ptr<gguf_context, decltype(&gguf_free)> file(
      gguf_init_from_file(argv[1], {true, &weight_context}), gguf_free);
  std::unique_ptr<ggml_context, decltype(&ggml_free)> weights(weight_context, ggml_free);
  constexpr const char *name = "mrt3.depth_input_adapter.weight";
  const auto *descriptor = weights ? ggml_get_tensor(weights.get(), name) : nullptr;
  if (!file || gguf_get_n_tensors(file.get()) != 1 || !descriptor ||
      descriptor->type != GGML_TYPE_F32 || ggml_n_dims(descriptor) != 2 ||
      descriptor->ne[0] != output_width || descriptor->ne[1] != input_width ||
      gguf_get_tensor_offset(file.get(), 0) != 0) {
    std::fprintf(stderr, "expected one F32 Magenta RealTime 3 Base depth input adapter [%d, %d]\n",
                 output_width, input_width);
    return 1;
  }
  std::unique_ptr<ggml_context, decltype(&ggml_free)> context(
      ggml_init({2 * ggml_nbytes(descriptor) + (2u << 20), nullptr, false}), ggml_free);
  if (!context) {
    return 1;
  }
  auto *kernel = ggml_dup_tensor(context.get(), descriptor);
  std::ifstream payload(argv[1], std::ios::binary);
  if (!payload.seekg(static_cast<std::streamoff>(gguf_get_data_offset(file.get()))) ||
      !payload.read(static_cast<char *>(kernel->data), ggml_nbytes(kernel))) {
    std::fprintf(stderr, "cannot read depth input adapter payload\n");
    return 1;
  }
  auto *input = ggml_new_tensor_1d(context.get(), GGML_TYPE_F32, input_width);
  for (int i = 0; i < input_width; ++i) {
    ggml_set_f32_1d(input, i, static_cast<float>((i % 31) - 15) / 32.0f);
  }
  // The publisher's kernel is stored input-major. ggml_mul_mat needs contiguous input rows.
  auto *matrix = ggml_cont(context.get(), ggml_transpose(context.get(), kernel));
  auto *output = ggml_mul_mat(context.get(), matrix, input);
  auto *graph = ggml_new_graph(context.get());
  ggml_build_forward_expand(graph, output);
  if (ggml_graph_compute_with_ctx(context.get(), graph, 1) != GGML_STATUS_SUCCESS) {
    std::fprintf(stderr, "projection graph failed\n");
    return 1;
  }
  for (int i = 0; i < output_width; ++i) {
    const float value = ggml_get_f32_1d(output, i);
    if (!std::isfinite(value)) {
      std::fprintf(stderr, "projection produced a nonfinite value\n");
      return 1;
    }
    std::printf("%.9g\n", value);
  }
}

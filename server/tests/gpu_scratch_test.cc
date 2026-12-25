// GpuScratch::release (media/gpu_scratch.h) on a graph that ggml has captured: a captured graph keeps the addresses of its
// scratch blocks, so after the release a run of the same graph must not touch the memory that was given back.
// Exits with 77 (skip) without an AMD GPU whose ggml can give scratch back.
#include "gpu_scratch.h"

#include <ggml-alloc.h>

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <random>
#include <vector>

namespace {

constexpr int64_t kWidth = 4096, kRows = 64;
constexpr size_t kBlock = size_t(68) << 20;  // the scratch block of the matmul below, 64 MiB and 5 % more
constexpr int kBlocks = 8;

size_t free_memory(ggml_backend_t backend) {
  size_t free = 0, total = 0;
  ggml_backend_dev_memory(ggml_backend_get_device(backend), &free, &total);
  return free;
}

}  // namespace

int main() {
  ggml_backend_load_all();
  ggml_backend_t backend = ggml_backend_init_by_name("ROCm0", nullptr);
  auto* device = backend ? ggml_backend_get_device(backend) : nullptr;
  if (!device || !vc::media::is_small_rocm(device) ||
      !ggml_backend_reg_get_proc_address(ggml_backend_dev_backend_reg(device), "ggml_backend_release_scratch"))
    return std::puts("SKIP no AMD GPU with up to 24 GB, or its ggml keeps its scratch"), 77;

  // An FP16 matrix that is multiplied in FP32: its FP32 copy is the scratch.
  auto* tensors = ggml_init({8 * ggml_tensor_overhead(), nullptr, true});
  auto* operations = ggml_init({1 << 20, nullptr, true});
  auto* matrix = ggml_new_tensor_2d(tensors, GGML_TYPE_F16, kWidth, kWidth);
  auto* input = ggml_new_tensor_2d(tensors, GGML_TYPE_F32, kWidth, kRows);
  auto* memory = ggml_backend_alloc_ctx_tensors(tensors, backend);
  std::mt19937 random(1);
  std::normal_distribution<float> normal;
  std::vector<float> values(size_t(kWidth * kWidth));
  for (auto& value : values) value = 0.02f * normal(random);
  std::vector<ggml_fp16_t> narrow(values.size());
  ggml_fp32_to_fp16_row(values.data(), narrow.data(), int64_t(values.size()));
  ggml_backend_tensor_set(matrix, narrow.data(), 0, ggml_nbytes(matrix));
  ggml_backend_tensor_set(input, values.data(), 0, ggml_nbytes(input));
  auto* output = ggml_mul_mat(operations, matrix, input);
  ggml_prec_set_acc(output, GGML_PREC_F32);
  ggml_set_output(output);
  auto* graph = ggml_new_graph(operations);
  ggml_build_forward_expand(graph, output);
  auto* workspace = ggml_gallocr_new(ggml_backend_get_default_buffer_type(backend));
  int failures = !ggml_gallocr_alloc_graph(workspace, graph);
  const auto run = [&] {
    failures += ggml_backend_graph_compute(backend, graph) != GGML_STATUS_SUCCESS;
    std::vector<float> result(size_t(ggml_nelements(output)));
    ggml_backend_tensor_get(output, result.data(), 0, ggml_nbytes(output));
    return result;
  };

  std::vector<float> expected;
  for (int i = 0; i < 4; ++i) expected = run();  // ggml captures the second run and replays it from the third on
  const size_t before = free_memory(backend);
  vc::media::GpuScratch(backend).release();
  const size_t after = free_memory(backend);
  const bool released = after >= before + (size_t(60) << 20);
  std::printf("release gave back %.0f MiB\n", (double(after) - double(before)) / (1 << 20));
  failures += !released;

  // The memory that was given back gets new owners.
  std::vector<ggml_context*> contexts;
  std::vector<ggml_tensor*> blocks;
  std::vector<ggml_backend_buffer_t> owners;
  std::vector<uint8_t> pattern(kBlock, 0x5a), found(kBlock);
  for (int i = 0; i < kBlocks; ++i) {
    contexts.push_back(ggml_init({ggml_tensor_overhead(), nullptr, true}));
    blocks.push_back(ggml_new_tensor_1d(contexts.back(), GGML_TYPE_I8, int64_t(kBlock)));
    owners.push_back(ggml_backend_alloc_ctx_tensors(contexts.back(), backend));
    ggml_backend_tensor_set(blocks.back(), pattern.data(), 0, kBlock);
  }
  const auto again = run();
  const bool same = !std::memcmp(again.data(), expected.data(), expected.size() * sizeof(float));
  std::printf("the graph's result after the release: %s\n", same ? "same bytes" : "DIFFERENT");
  failures += !same;
  int overwritten = 0;
  for (auto* block : blocks) {
    ggml_backend_tensor_get(block, found.data(), 0, kBlock);
    overwritten += found != pattern;
  }
  std::printf("blocks of other owners that the graph wrote to: %d of %d\n", overwritten, kBlocks);
  failures += overwritten;

  for (auto* owner : owners) ggml_backend_buffer_free(owner);
  for (auto* context : contexts) ggml_free(context);
  ggml_gallocr_free(workspace);
  ggml_backend_buffer_free(memory);
  ggml_free(operations);
  ggml_free(tensors);
  ggml_backend_free(backend);
  if (!failures) std::puts("PASS");
  return failures != 0;
}

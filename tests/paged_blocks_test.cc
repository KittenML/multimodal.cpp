// Blocks whose weights stay in a mapped file (models/media/paged_blocks.h) give the numbers of weights in memory, also
// when a weight is rewritten as it is read and when the graph runs again.
#include "paged_blocks.h"

#include <cstdio>
#include <cstring>
#include <memory>
#include <vector>

namespace {

constexpr int64_t kWidth = 64, kBlocks = 3;
constexpr size_t kBytes = size_t(kWidth * kWidth) * sizeof(float);

using Context = std::unique_ptr<ggml_context, decltype(&ggml_free)>;
using Buffer = std::unique_ptr<ggml_backend_buffer, decltype(&ggml_backend_buffer_free)>;

// Rows in reverse order, as a rewritten weight.
void reversed(const uint8_t* from, uint8_t* to) {
  const size_t row = size_t(kWidth) * sizeof(float);
  for (int64_t i = 0; i < kWidth; ++i) std::memcpy(to + size_t(i) * row, from + size_t(kWidth - 1 - i) * row, row);
}

std::vector<float> run(ggml_backend* backend, const float* file, bool paged) {
  Context weights(ggml_init({16 * ggml_tensor_overhead(), nullptr, true}), &ggml_free);
  Context c(ggml_init({64 * ggml_tensor_overhead() + ggml_graph_overhead_custom(64, false), nullptr, true}), &ggml_free);
  std::vector<std::pair<ggml_tensor*, ggml_tensor*>> blocks;  // a weight of the file, a rewritten one
  for (int b = 0; b < kBlocks; ++b)
    blocks.emplace_back(ggml_new_tensor_2d(weights.get(), GGML_TYPE_F32, kWidth, kWidth),
                        ggml_new_tensor_2d(weights.get(), GGML_TYPE_F32, kWidth, kWidth));
  const auto bytes = [&](int i) { return reinterpret_cast<const uint8_t*>(file) + size_t(i) * kBytes; };

  auto* x = ggml_new_tensor_1d(c.get(), GGML_TYPE_F32, kWidth);
  ggml_set_input(x);
  auto* y = x;
  for (const auto& [weight, made] : blocks) y = ggml_add(c.get(), y, ggml_mul_mat(c.get(), made, ggml_mul_mat(c.get(), weight, y)));
  ggml_set_output(y);
  auto* graph = ggml_new_graph_custom(c.get(), 64, false);
  ggml_build_forward_expand(graph, y);

  Buffer card(nullptr, &ggml_backend_buffer_free);
  std::unique_ptr<vc::media::PagedBlocks> pager;
  if (paged) {
    std::vector<std::vector<vc::media::PagedTensor>> list;
    for (int b = 0; b < kBlocks; ++b) {
      const uint8_t *first = bytes(2 * b), *second = bytes(2 * b + 1);
      list.push_back({{blocks[b].first, first, kBytes, {}},
                      {blocks[b].second, second, kBytes, [second](uint8_t* to) { reversed(second, to); }}});
    }
    pager = std::make_unique<vc::media::PagedBlocks>(backend, std::move(list));
  } else {
    card.reset(ggml_backend_alloc_ctx_tensors(weights.get(), backend));
    for (int b = 0; b < kBlocks; ++b) {
      std::vector<uint8_t> turned(kBytes);
      reversed(bytes(2 * b + 1), turned.data());
      ggml_backend_tensor_set(blocks[b].first, bytes(2 * b), 0, kBytes);
      ggml_backend_tensor_set(blocks[b].second, turned.data(), 0, kBytes);
    }
  }
  std::unique_ptr<ggml_gallocr, decltype(&ggml_gallocr_free)> memory(
      ggml_gallocr_new(ggml_backend_get_default_buffer_type(backend)), &ggml_gallocr_free);
  if (!ggml_gallocr_alloc_graph(memory.get(), graph)) return {};
  std::vector<float> result;
  for (int pass = 0; pass < 2; ++pass) {
    const std::vector<float> in(size_t(kWidth), 1.0f / float(pass + 1));
    ggml_backend_tensor_set(x, in.data(), 0, ggml_nbytes(x));
    if (pager) pager->compute(graph);
    else if (ggml_backend_graph_compute(backend, graph) != GGML_STATUS_SUCCESS) return {};
    result.resize(size_t(kWidth) * size_t(pass + 1));
    ggml_backend_tensor_get(y, &result[size_t(kWidth) * pass], 0, ggml_nbytes(y));
  }
  return result;
}

}  // namespace

int main() {
  ggml_backend_load_all();
  std::unique_ptr<ggml_backend, decltype(&ggml_backend_free)> cpu(
      ggml_backend_init_by_type(GGML_BACKEND_DEVICE_TYPE_CPU, nullptr), &ggml_backend_free);
  if (!cpu || !vc::media::PagedBlocks::supported(cpu.get())) return 77;  // a ggml without ggml_cpu_graph_part.patch

  // 32-byte aligned, as a GGUF's tensor data is
  std::vector<float> storage(size_t(2 * kBlocks) * kWidth * kWidth + 8);
  auto* file = storage.data();
  while (reinterpret_cast<uintptr_t>(file) % 32) ++file;
  for (size_t i = 0; i < size_t(2 * kBlocks) * kWidth * kWidth; ++i) file[i] = float(int(i * 2654435761u % 101) - 50) / 3200;

  // the CPU, and an Apple GPU when there is one
  std::unique_ptr<ggml_backend, decltype(&ggml_backend_free)> gpu(
      ggml_backend_init_by_type(GGML_BACKEND_DEVICE_TYPE_GPU, nullptr), &ggml_backend_free);
  for (auto* backend : {cpu.get(), gpu.get()}) {
    if (!backend || !vc::media::shares_memory(backend)) continue;
    if (!vc::media::PagedBlocks::supported(backend)) return std::puts("a device that shares memory cannot page"), 1;
    const auto whole = run(backend, file, false);
    if (whole.empty()) return std::puts("the ordinary run failed"), 1;
    if (run(backend, file, true) != whole) return std::puts("weights read from the file give other numbers"), 1;
    std::printf("%s: the same numbers\n", ggml_backend_name(backend));
  }
  return 0;
}

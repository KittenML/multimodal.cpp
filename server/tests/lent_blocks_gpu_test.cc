// Blocks that wait in system memory (lent_blocks.h) must give the same bytes as blocks that stay on the card: a chain of
// matmul blocks, computed with none, some and all of them lent, twice in a row, and again after they were brought back.
// Exit code 77 without an NVIDIA GPU or a ggml that computes a graph in parts.
#include "lent_blocks.h"

#include <ggml-alloc.h>
#include <ggml-backend.h>
#include <ggml.h>

#include <cstdio>
#include <cstring>
#include <memory>
#include <random>
#include <string>
#include <vector>

namespace {

constexpr int64_t kWidth = 256, kTokens = 64;
constexpr int kBlocks = 11;
using Context = std::unique_ptr<ggml_context, decltype(&ggml_free)>;
using Buffer = vc::media::LentBlocks::Buffer;

Context context() { return {ggml_init({size_t(1) << 20, nullptr, true}), &ggml_free}; }

struct Weights {
  Context tensors{context()};
  ggml_tensor* matrix;
  ggml_tensor* scale;
  std::vector<float> matrix_values, scale_values;
};

std::vector<float> noise(size_t count, std::mt19937& random) {
  std::uniform_real_distribution<float> value(-0.05f, 0.05f);
  std::vector<float> values(count);
  for (auto& v : values) v = value(random);
  return values;
}

void upload(const Weights& block) {
  ggml_backend_tensor_set(block.matrix, block.matrix_values.data(), 0, ggml_nbytes(block.matrix));
  ggml_backend_tensor_set(block.scale, block.scale_values.data(), 0, ggml_nbytes(block.scale));
}

std::vector<float> run(ggml_backend_t backend, const std::vector<Weights>& weights, const std::vector<float>& input,
                       vc::media::LentBlocks* lent) {
  auto data = context(), operations = context();
  auto* x = ggml_new_tensor_2d(data.get(), GGML_TYPE_F32, kWidth, kTokens);
  auto* hidden = x;
  for (const auto& block : weights)
    hidden = ggml_add(operations.get(), hidden, ggml_mul(operations.get(), ggml_mul_mat(operations.get(), block.matrix, hidden),
                                                         block.scale));
  auto* graph = ggml_new_graph(operations.get());
  ggml_build_forward_expand(graph, hidden);
  Buffer inputs(ggml_backend_alloc_ctx_tensors(data.get(), backend), &ggml_backend_buffer_free);
  std::unique_ptr<ggml_gallocr, decltype(&ggml_gallocr_free)> workspace(
      ggml_gallocr_new(ggml_backend_get_default_buffer_type(backend)), &ggml_gallocr_free);
  if (!inputs || !ggml_gallocr_alloc_graph(workspace.get(), graph)) return {};
  ggml_backend_tensor_set(x, input.data(), 0, ggml_nbytes(x));
  if (lent && lent->lent()) {
    if (!lent->reserve_places() || !lent->compute(graph)) return {};
  } else if (ggml_backend_graph_compute(backend, graph) != GGML_STATUS_SUCCESS) {
    return {};
  }
  std::vector<float> output(kWidth * kTokens);
  ggml_backend_tensor_get(hidden, output.data(), 0, ggml_nbytes(hidden));
  return output;
}

}  // namespace

int main() {
  ggml_backend_load_all();
  std::unique_ptr<ggml_backend, decltype(&ggml_backend_free)> backend(ggml_backend_init_by_name("CUDA0", nullptr),
                                                                     &ggml_backend_free);
  if (!backend || !vc::media::LentBlocks::supported(backend.get())) {
    std::puts("no NVIDIA GPU with graph parts; skipped");
    return 77;
  }
  std::mt19937 random(1);
  std::vector<Weights> weights(kBlocks);
  // as the FLUX checkpoint starts: every block in one buffer
  size_t bytes = 0;
  auto* type = ggml_backend_get_default_buffer_type(backend.get());
  for (auto& block : weights) {
    block.matrix = ggml_new_tensor_2d(block.tensors.get(), GGML_TYPE_F32, kWidth, kWidth);
    block.scale = ggml_new_tensor_1d(block.tensors.get(), GGML_TYPE_F32, kWidth);
    block.matrix_values = noise(kWidth * kWidth, random);
    block.scale_values = noise(kWidth, random);
    bytes += ggml_backend_alloc_ctx_tensors_from_buft_size(block.tensors.get(), type);
  }
  Buffer shared(ggml_backend_buft_alloc_buffer(type, bytes), &ggml_backend_buffer_free);
  if (!shared) return std::puts("no room for the weights"), 1;
  auto places = ggml_tallocr_new(shared.get());
  vc::media::LentBlocks::Source source;
  for (auto& block : weights) {
    for (auto* tensor : {block.matrix, block.scale})
      if (ggml_tallocr_alloc(&places, tensor) != GGML_STATUS_SUCCESS) return std::puts("no room for the weights"), 1;
    upload(block);
    source.tensors.push_back({block.matrix, block.scale});
  }
  source.release = [&] {
    for (auto& block : weights)
      for (auto* tensor : {block.matrix, block.scale}) tensor->buffer = nullptr, tensor->data = nullptr;
    shared.reset();
  };
  source.load = [&](size_t i) {
    Buffer card(ggml_backend_alloc_ctx_tensors(weights[i].tensors.get(), backend.get()), &ggml_backend_buffer_free);
    if (card) upload(weights[i]);
    return card;
  };
  std::vector<float> input(kWidth * kTokens);
  for (auto& v : input) v = std::uniform_real_distribution<float>(-1.0f, 1.0f)(random);
  vc::media::LentBlocks lent(backend.get(), std::move(source));
  const auto want = run(backend.get(), weights, input, &lent);
  if (want.empty()) return std::puts("the graph did not run"), 1;
  int failures = 0;
  const auto check = [&](const std::string& what) {
    for (int repeat = 0; repeat < 2; ++repeat) {
      const auto got = run(backend.get(), weights, input, &lent);
      const bool same = got.size() == want.size() && !std::memcmp(got.data(), want.data(), want.size() * sizeof(float));
      std::printf("%s, %zu lent, run %d: %s\n", what.c_str(), lent.lent(), repeat, same ? "same bytes" : "DIFFERENT");
      failures += !same;
    }
  };
  // three at a time: 3, 6, 9 and all 11 of them lent
  while (lent.lend()) {
    check("lent");
    lent.free_places();
  }
  if (lent.lent() != kBlocks) return std::puts("not every block was lent"), 1;
  lent.restore(4);
  check("some brought back");
  lent.free_places();
  lent.restore(0);
  check("all brought back");
  return failures ? 1 : 0;
}

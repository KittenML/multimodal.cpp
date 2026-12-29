// Blocks that wait in system memory (lent_blocks.h) must give the same bytes as blocks that stay on the card: a chain of
// matmul blocks, computed with none, some and all of them lent, twice in a row, and again after they were brought back.
// A shortage or a failed load while the blocks are divided must leave them usable by the next call. Exit code 77 without an NVIDIA GPU or a recent Radeon (radeon.h), or a ggml that computes a graph in
// parts.
#include "lent_blocks.h"

#include <ggml-alloc.h>
#include <ggml-backend.h>
#include <ggml.h>

#include <cstdio>
#include <cstring>
#include <functional>
#include <memory>
#include <random>
#include <stdexcept>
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
  if (lent && !lent->reserve_places()) return {};  // also places blocks that an earlier call could not
  if (lent && lent->lent()) {
    if (!lent->compute(graph)) return {};
  } else if (ggml_backend_graph_compute(backend, graph) != GGML_STATUS_SUCCESS) {
    return {};
  }
  std::vector<float> output(kWidth * kTokens);
  ggml_backend_tensor_get(hidden, output.data(), 0, ggml_nbytes(hidden));
  return output;
}

// Every block's weights in one buffer, as the FLUX checkpoint starts. load() fails as the test asks.
struct Model {
  std::vector<Weights> weights = std::vector<Weights>(kBlocks);
  Buffer shared{nullptr, &ggml_backend_buffer_free};
  std::function<bool(size_t)> full = [](size_t) { return false; };    // no room on the card for this block now
  std::function<bool(size_t)> broken = [](size_t) { return false; };  // the load fails after the block has a buffer

  bool fill(ggml_backend_t backend, vc::media::LentBlocks::Source& source) {
    std::mt19937 random(1);
    size_t bytes = 0;
    auto* type = ggml_backend_get_default_buffer_type(backend);
    for (auto& block : weights) {
      block.matrix = ggml_new_tensor_2d(block.tensors.get(), GGML_TYPE_F32, kWidth, kWidth);
      block.scale = ggml_new_tensor_1d(block.tensors.get(), GGML_TYPE_F32, kWidth);
      block.matrix_values = noise(kWidth * kWidth, random);
      block.scale_values = noise(kWidth, random);
      bytes += ggml_backend_alloc_ctx_tensors_from_buft_size(block.tensors.get(), type);
    }
    shared.reset(ggml_backend_buft_alloc_buffer(type, bytes));
    if (!shared) return false;
    auto places = ggml_tallocr_new(shared.get());
    for (auto& block : weights) {
      for (auto* tensor : {block.matrix, block.scale})
        if (ggml_tallocr_alloc(&places, tensor) != GGML_STATUS_SUCCESS) return false;
      upload(block);
      source.tensors.push_back({block.matrix, block.scale});
    }
    const auto forget = [](const Weights& block) {
      for (auto* tensor : {block.matrix, block.scale}) tensor->buffer = nullptr, tensor->data = nullptr;
    };
    source.release = [this, forget] {
      for (const auto& block : weights) forget(block);
      shared.reset();
    };
    source.load = [this, forget, backend](size_t i) {
      forget(weights[i]);
      Buffer card{nullptr, &ggml_backend_buffer_free};
      if (full(i)) return card;
      card.reset(ggml_backend_alloc_ctx_tensors(weights[i].tensors.get(), backend));
      if (broken(i)) throw std::runtime_error("the file could not be read");
      if (card) upload(weights[i]);
      return card;
    };
    return true;
  }
};

}  // namespace

int main() {
  ggml_backend_load_all();
  auto* card = ggml_backend_init_by_name("CUDA0", nullptr);
  if (!card) card = ggml_backend_init_by_name("ROCm0", nullptr);
  std::unique_ptr<ggml_backend, decltype(&ggml_backend_free)> backend(card, &ggml_backend_free);
  if (!backend || !vc::media::LentBlocks::supported(backend.get())) {
    std::puts("no NVIDIA or recent Radeon GPU with graph parts; skipped");
    return 77;
  }
  Model model;
  vc::media::LentBlocks::Source source;
  if (!model.fill(backend.get(), source)) return std::puts("no room for the weights"), 1;
  auto& weights = model.weights;
  std::mt19937 random(2);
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
  lent.trim();  // a lend() came before: the system memory copies stay
  lent.trim();  // none since: they are dropped, and the next shortage makes them again
  while (lent.lend()) lent.free_places();
  check("lent again after the copies were dropped");

  // A budget (hold): the blocks and their places stay within it, or all are lent when it is below the places alone.
  lent.free_places();
  lent.restore(0);
  const size_t one = lent.block_bytes();
  for (const size_t blocks : {size_t(0), size_t(6), size_t(kBlocks + 1), size_t(5)}) {
    lent.hold(blocks * one, true);
    const bool within = blocks ? lent.held(lent.on_card(), lent.lent()) <= blocks * one : lent.lent() == kBlocks;
    if (!within) std::printf("over a budget of %zu blocks: %zu lent\n", blocks, lent.lent()), ++failures;
    if (blocks > kBlocks && lent.lent()) std::puts("not every block came back"), ++failures;
    check("held to " + std::to_string(blocks) + " blocks");
  }

  // keep_out(): at least that many stay out, through restore() and hold().
  lent.free_places();
  lent.restore(0);
  lent.keep_out(5);
  check("5 kept out");
  lent.free_places();
  lent.restore(0);
  lent.hold((kBlocks + 1) * one, true);
  if (lent.lent() != 5) std::printf("5 kept out, then %zu lent\n", lent.lent()), ++failures;
  check("still 5 kept out");

  // Blocks without memory yet are not counted as the card's (room()): they are part of what is free.
  {
    Model empty;
    vc::media::LentBlocks::Source from;
    if (!empty.fill(backend.get(), from)) return std::puts("no room for the weights"), 1;
    from.release();
    vc::media::LentBlocks blocks(backend.get(), std::move(from));
    size_t free = 0, total = 0;
    ggml_backend_dev_memory(ggml_backend_get_device(backend.get()), &free, &total);
    const size_t room = blocks.room();
    const bool right = room < free + one * kBlocks / 2;  // another program's memory may move `free` a little
    std::printf("no block loaded: room %zu, free %zu: %s\n", room, free, right ? "right" : "COUNTED TWICE");
    failures += !right;
    blocks.keep_out(4);
    const auto got = run(backend.get(), empty.weights, input, &blocks);
    const bool same = got.size() == want.size() && !std::memcmp(got.data(), want.data(), want.size() * sizeof(float));
    std::printf("loaded with 4 kept out, %zu lent: %s\n", blocks.lent(), same ? "same bytes" : "DIFFERENT");
    failures += !same || blocks.lent() != 4;
  }

  // A shortage or a load failure while the blocks are divided: the call fails, the next ones work.
  const auto recovers = [&](const char* what, Model& faulty, const std::function<void()>& repair) {
    vc::media::LentBlocks::Source from;
    if (!faulty.fill(backend.get(), from)) return std::puts("no room for the weights"), void(++failures);
    vc::media::LentBlocks blocks(backend.get(), std::move(from));
    bool refused = false;
    try {
      blocks.lend();
    } catch (const std::runtime_error& error) {
      refused = true;
      std::printf("%s: %s\n", what, error.what());
    }
    repair();
    const auto got = run(backend.get(), faulty.weights, input, &blocks);
    const bool same = got.size() == want.size() && !std::memcmp(got.data(), want.data(), want.size() * sizeof(float));
    std::printf("%s, then %zu lent: %s%s\n", what, blocks.lent(), same ? "same bytes" : "DIFFERENT",
                refused ? "" : " BUT THE FIRST CALL DID NOT FAIL");
    failures += !same || !refused;
  };
  {
    Model faulty;
    bool full = true;
    faulty.full = [&](size_t i) { return full && i == 0; };
    recovers("no room for the first block", faulty, [&] { full = false; });
  }
  {
    Model faulty;
    bool full = true;
    faulty.full = [&](size_t i) { return full && i == 7; };  // every block before it can move out, and then none is left
    recovers("no room for a later block", faulty, [&] { full = false; });
  }
  {
    Model faulty;
    bool broken = true;
    faulty.broken = [&](size_t i) { return broken && i == 5; };
    recovers("a failed load part way", faulty, [&] { broken = false; });
  }
  return failures ? 1 : 0;
}

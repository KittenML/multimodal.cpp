// Layers that take turns in one place on the card (media/shared_layers.h) give the same bytes as layers that all stay there.
// Exits with 77 (skip) without an AMD GPU whose ggml runs a graph in parts.
#include "shared_layers.h"

#include <cstdio>
#include <cstring>
#include <random>
#include <vector>

namespace {

constexpr int kLayers = 9, kSteps = 4;
constexpr int64_t kWidth = 1024, kTokens = 256;

struct Layer {
  ggml_tensor *first, *second;
};

// The state after `kSteps` runs of the graph, each on the result of the one before.
std::vector<float> run(ggml_backend_t backend, int shared) {
  auto* card = ggml_init({64 * ggml_tensor_overhead(), nullptr, true});
  auto* host = ggml_init({64 * ggml_tensor_overhead(), nullptr, true});
  auto* operations = ggml_init({4 << 20, nullptr, true});
  const auto turns = vc::media::SharedLayers::positions(shared, kLayers);
  std::vector<Layer> layers;
  std::vector<std::vector<ggml_tensor**>> places;
  for (int i = 0, next = 0; i < kLayers; ++i) {
    const bool turn = next < shared && turns[size_t(next)] == i;
    next += turn;
    auto* context = turn ? host : card;
    layers.push_back({ggml_new_tensor_2d(context, GGML_TYPE_BF16, kWidth, 2 * kWidth), ggml_new_tensor_2d(context, GGML_TYPE_BF16, 2 * kWidth, kWidth)});
  }
  auto* input = ggml_new_tensor_2d(card, GGML_TYPE_F32, kWidth, kTokens);
  auto* card_memory = ggml_backend_alloc_ctx_tensors(card, backend);
  auto* host_memory = shared ? ggml_backend_alloc_ctx_tensors_from_buft(host, ggml_backend_dev_host_buffer_type(ggml_backend_get_device(backend))) : nullptr;
  std::mt19937 random(1);
  std::normal_distribution<float> normal;
  const auto fill = [&](ggml_tensor* tensor, float scale) {
    std::vector<float> values(size_t(ggml_nelements(tensor)));
    for (auto& value : values) value = scale * normal(random);
    std::vector<ggml_bf16_t> narrow(values.size());
    ggml_fp32_to_bf16_row(values.data(), narrow.data(), int64_t(values.size()));
    ggml_backend_tensor_set(tensor, tensor->type == GGML_TYPE_F32 ? static_cast<void*>(values.data()) : narrow.data(), 0, ggml_nbytes(tensor));
  };
  for (auto& layer : layers) fill(layer.first, 0.02f), fill(layer.second, 0.02f);
  fill(input, 1.0f);
  std::unique_ptr<vc::media::SharedLayers> moves;
  if (shared) {
    for (const int i : turns) places.push_back({&layers[size_t(i)].first, &layers[size_t(i)].second});
    moves = std::make_unique<vc::media::SharedLayers>(backend, places);
  }
  auto* graph = ggml_new_graph(operations);
  std::vector<vc::media::SharedLayers::Nodes> nodes;
  auto* state = input;
  for (int i = 0; i < kLayers; ++i) {
    ggml_build_forward_expand(graph, state);
    const int first = ggml_graph_n_nodes(graph);
    auto* wide = ggml_silu(operations, ggml_mul_mat(operations, layers[size_t(i)].first, state));
    state = ggml_add(operations, state, ggml_mul_mat(operations, layers[size_t(i)].second, wide));
    ggml_build_forward_expand(graph, state);
    if (std::find(turns.begin(), turns.end(), i) != turns.end()) nodes.push_back({first, ggml_graph_n_nodes(graph)});
  }
  ggml_set_output(state);
  auto* workspace = ggml_gallocr_new(ggml_backend_get_default_buffer_type(backend));
  bool good = ggml_gallocr_alloc_graph(workspace, graph);
  for (int step = 0; good && step < kSteps; ++step) {
    good = shared ? moves->compute(graph, nodes) : ggml_backend_graph_compute(backend, graph) == GGML_STATUS_SUCCESS;
    ggml_backend_tensor_copy(state, input);
  }
  std::vector<float> result(good ? size_t(ggml_nelements(state)) : 0);
  if (good) ggml_backend_tensor_get(state, result.data(), 0, ggml_nbytes(state));
  moves.reset();
  ggml_gallocr_free(workspace);
  ggml_backend_buffer_free(card_memory);
  if (host_memory) ggml_backend_buffer_free(host_memory);
  for (auto* context : {operations, host, card}) ggml_free(context);
  return result;
}

}  // namespace

int main() {
  ggml_backend_load_all();
  ggml_backend_t backend = ggml_backend_init_by_name("ROCm0", nullptr);
  if (!backend || !vc::media::SharedLayers::supported(backend)) return std::puts("SKIP no AMD GPU, or its ggml runs whole graphs only"), 77;
  const auto expected = run(backend, 0);
  int failures = expected.empty();
  for (const int shared : {2, 3, 4}) {
    const auto actual = run(backend, shared);
    const bool same = actual.size() == expected.size() && !std::memcmp(actual.data(), expected.data(), actual.size() * sizeof(float));
    std::printf("%d of %d layers share a place: %s\n", shared, kLayers, same ? "same bytes" : "DIFFERENT");
    failures += !same;
  }
  ggml_backend_free(backend);
  if (!failures) std::puts("PASS");
  return failures != 0;
}

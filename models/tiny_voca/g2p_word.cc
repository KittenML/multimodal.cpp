#include "g2p_word.h"

#include "g2p_convert.h"
#include "g2p_graph.h"
#include "pack.h"

#include <limits>
#include <memory>
#include <stdexcept>

namespace mm_tiny_voca {
namespace {

std::vector<int32_t> decode_word(const Pack& pack, ggml_backend_t backend, const G2PWordTables& tables,
                                 std::span<const int32_t> letters) {
  if (letters.empty()) return {};

  // Budget the unrolled recurrent graph from the actual checkpoint slot count.
  constexpr size_t fixed_nodes = 1024;
  const size_t slots = pack.g2p("slot")->ne[1];
  const size_t nodes_per_letter = 64 * slots * static_cast<size_t>(tables.recurrent_layers);
  const size_t overhead = ggml_tensor_overhead();
  const size_t node_limit = std::numeric_limits<int>::max();
  if (!slots || !nodes_per_letter || letters.size() > (node_limit - fixed_nodes) / nodes_per_letter) {
    throw std::length_error("Dizione word exceeds graph capacity");
  }
  const size_t nodes = fixed_nodes + nodes_per_letter * letters.size();
  const size_t graph_bytes = ggml_graph_overhead_custom(nodes, false);
  if (nodes > (std::numeric_limits<size_t>::max() - graph_bytes) / overhead) {
    throw std::length_error("Dizione word exceeds tensor capacity");
  }
  const std::unique_ptr<ggml_context, decltype(&ggml_free)> ctx(
      ggml_init({nodes * overhead + graph_bytes, nullptr, true}), ggml_free);
  if (!ctx) throw std::bad_alloc();
  auto* ids = ggml_new_tensor_1d(ctx.get(), GGML_TYPE_I32, letters.size());
  ggml_set_input(ids);
  auto* features = build_g2p_features(ctx.get(), pack, ids, tables.convolutions);
  auto* logits = build_g2p_logits(ctx.get(), pack, features, tables.recurrent_layers);
  ggml_set_output(logits);
  auto* graph = ggml_new_graph_custom(ctx.get(), nodes, false);
  ggml_build_forward_expand(graph, logits);

  const std::unique_ptr<ggml_backend_sched, decltype(&ggml_backend_sched_free)> scheduler(
      ggml_backend_sched_new(&backend, nullptr, 1, nodes, false, true), ggml_backend_sched_free);
  if (!scheduler || !ggml_backend_sched_alloc_graph(scheduler.get(), graph)) throw std::bad_alloc();
  ggml_backend_tensor_set(ids, letters.data(), 0, letters.size_bytes());
  if (ggml_backend_sched_graph_compute(scheduler.get(), graph) != GGML_STATUS_SUCCESS) {
    throw std::runtime_error("Dizione graph execution failed");
  }
  std::vector<float> output(ggml_nelements(logits));
  ggml_backend_tensor_get(logits, output.data(), 0, ggml_nbytes(logits));
  return collapse_g2p_ctc(output, logits->ne[0]);
}

}  // namespace

std::vector<Phone> guess_g2p_word(const Pack& pack, ggml_backend_t backend, const G2PWordTables& tables,
                                  std::string_view word) {
  if (!backend || tables.letters.size() + 1 != static_cast<size_t>(pack.g2p("embed__weight")->ne[1]) ||
      tables.symbols.size() + 1 != static_cast<size_t>(pack.g2p("out__weight")->ne[1]) ||
      tables.convolutions < 0 || tables.convolutions > 16 ||
      tables.recurrent_layers < 1 || tables.recurrent_layers > 16) {
    throw std::invalid_argument("invalid Dizione model or tables");
  }
  std::string spelling;
  spelling.reserve(word.size());
  for (unsigned char letter : word) {
    if (letter <= ' ' || letter >= 127 || (letter >= 'A' && letter <= 'Z')) {
      throw std::invalid_argument("Dizione requires a normalized lowercase ASCII bare word");
    }
    if (tables.letters.find(static_cast<char>(letter)) != std::string::npos) spelling.push_back(static_cast<char>(letter));
  }
  const auto first = spelling.find_first_not_of('\'');
  spelling = first == std::string::npos ? std::string{} : spelling.substr(first, spelling.find_last_not_of('\'') - first + 1);
  std::vector<int32_t> ids;
  ids.reserve(spelling.size());
  for (char letter : spelling) ids.push_back(static_cast<int32_t>(tables.letters.find(letter) + 1));

  const auto labels = decode_word(pack, backend, tables, ids);
  auto input = prepare_g2p_pronunciation(labels, tables.symbols, spelling, word, tables.alignment, tables.letter_names);
  if (input.fallback) return std::move(*input.fallback);
  auto output = convert_g2p_pronunciation(spelling, input.arpabet, input.runs);
  promote_g2p_stress(output);
  return output;
}

}  // namespace mm_tiny_voca

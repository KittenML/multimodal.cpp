#include "conditioning.h"

#include "acoustic_graph.h"
#include "pack.h"
#include "source_filter.h"

#include <ggml.h>

#include <stdexcept>
#include <string>

namespace mm_tiny_voca {
namespace {

constexpr int vocabulary = 76;
constexpr int stress_levels = 3;
constexpr int voices = 2;

bool matrix(const ggml_tensor* tensor, ggml_type type, int64_t width, int64_t rows) {
  return tensor && tensor->type == type && tensor->ne[0] == width && tensor->ne[1] == rows &&
         tensor->ne[2] == 1 && tensor->ne[3] == 1 && ggml_is_contiguous(tensor);
}

ggml_tensor* weight(const Pack& pack, const std::string& name, int64_t width, int64_t rows = 1) {
  auto* tensor = pack.model(name);
  if (!matrix(tensor, GGML_TYPE_F32, width, rows)) {
    throw std::invalid_argument("Unexpected tiny-voca conditioning weight shape: " + name);
  }
  return tensor;
}

ggml_tensor* project(ggml_context* graph, const Pack& pack, ggml_tensor* input,
                     const std::string& name, int output_channels) {
  auto* result = ggml_mul_mat(graph, weight(pack, name + ".weight", acoustic_channels, output_channels), input);
  ggml_prec_set_acc(result, GGML_PREC_F32);
  return ggml_add(graph, result, weight(pack, name + ".bias", output_channels));
}

}  // namespace

ggml_tensor* build_text_conditioning(ggml_context* graph, const Pack& pack,
                                      ggml_tensor* tokens, ggml_tensor* stress,
                                      ggml_tensor* voice, ggml_tensor* keep) {
  const int64_t count = tokens ? tokens->ne[0] : 0;
  if (!graph || count < 1 || count > 512 || !matrix(tokens, GGML_TYPE_I32, count, 1) ||
      !matrix(stress, GGML_TYPE_I32, count, 1) || !matrix(voice, GGML_TYPE_I32, 1, 1) ||
      (keep && !matrix(keep, GGML_TYPE_F32, 1, count))) {
    throw std::invalid_argument("Invalid tiny-voca text conditioning inputs");
  }
  auto* token_values = ggml_get_rows(graph, weight(pack, "tokens.weight", acoustic_channels, vocabulary), tokens);
  auto* stress_values = ggml_get_rows(graph, weight(pack, "stress.weight", acoustic_channels, stress_levels), stress);
  auto* voice_values = ggml_get_rows(graph, weight(pack, "voices.weight", acoustic_channels, voices), voice);
  auto* input = ggml_add(graph, ggml_add(graph, token_values, stress_values), voice_values);
  return keep ? ggml_mul(graph, input, keep) : input;
}

WaveformHeads build_waveform_heads(ggml_context* graph, const Pack& pack, ggml_tensor* acoustic) {
  const int64_t frames = acoustic ? acoustic->ne[1] : 0;
  if (!graph || frames < 1 || frames > static_cast<int64_t>(max_frames) ||
      !matrix(acoustic, GGML_TYPE_F32, acoustic_channels, frames)) {
    throw std::invalid_argument("Invalid tiny-voca acoustic projection input");
  }
  return {project(graph, pack, acoustic, "vocoder.harmonic", harmonic_channels),
          project(graph, pack, acoustic, "vocoder.noise", noise_channels)};
}

}  // namespace mm_tiny_voca

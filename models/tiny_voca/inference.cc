#include "inference.h"

#include "conditioning.h"
#include "duration_graph.h"
#include "pack.h"
#include "prosody_graph.h"
#include "source_filter.h"

#include "vc/portable_random.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <memory>
#include <numeric>
#include <random>
#include <stdexcept>
#include <string_view>
#include <utility>

namespace mm_tiny_voca {
namespace {

constexpr std::size_t graph_nodes = 2048;

class Pass {
 public:
  explicit Pass(ggml_backend_t backend)
      : context_(ggml_init({(graph_nodes + 64) * ggml_tensor_overhead() + ggml_graph_overhead_custom(graph_nodes, false),
                           nullptr, true}), ggml_free),
        scheduler_(ggml_backend_sched_new(&backend, nullptr, 1, graph_nodes, false, true), ggml_backend_sched_free) {
    if (!context_ || !scheduler_) throw std::bad_alloc();
    graph_ = ggml_new_graph_custom(context(), graph_nodes, false);
  }

  ggml_context* context() const { return context_.get(); }

  ggml_tensor* input(ggml_type type, int64_t width, int64_t count = 1) const {
    auto* tensor = ggml_new_tensor_2d(context(), type, width, count);
    ggml_set_input(tensor);
    return tensor;
  }

  void allocate(std::span<ggml_tensor* const> outputs) {
    for (auto* output : outputs) {
      ggml_set_output(output);
      ggml_build_forward_expand(graph_, output);
    }
    if (!ggml_backend_sched_alloc_graph(scheduler_.get(), graph_)) throw std::bad_alloc();
  }

  template <class Values>
  void upload(ggml_tensor* tensor, const Values& values) const {
    const auto bytes = std::as_bytes(std::span(values));
    if (ggml_nbytes(tensor) != bytes.size()) throw std::invalid_argument("Tiny-voca input length mismatch");
    ggml_backend_tensor_set(tensor, bytes.data(), 0, bytes.size());
  }

  void compute() {
    if (ggml_backend_sched_graph_compute(scheduler_.get(), graph_) != GGML_STATUS_SUCCESS) {
      throw std::runtime_error("Tiny-voca graph execution failed");
    }
  }

  std::vector<float> read(ggml_tensor* tensor) const {
    if (tensor->type != GGML_TYPE_F32 || !ggml_is_contiguous(tensor)) {
      throw std::runtime_error("Unsupported tiny-voca graph output layout");
    }
    std::vector<float> values(ggml_nelements(tensor));
    ggml_backend_tensor_get(tensor, values.data(), 0, ggml_nbytes(tensor));
    return values;
  }

 private:
  std::unique_ptr<ggml_context, decltype(&ggml_free)> context_;
  std::unique_ptr<ggml_backend_sched, decltype(&ggml_backend_sched_free)> scheduler_;
  ggml_cgraph* graph_;
};

std::vector<int32_t> positions(std::size_t count) {
  std::vector<int32_t> values(count);
  std::iota(values.begin(), values.end(), 0);
  return values;
}

struct EncoderResult {
  std::vector<float> hidden;
  std::vector<int32_t> durations;
};

EncoderResult encode(const Pack& pack, ggml_backend_t backend, const AcousticWeights& weights,
                     std::span<const int32_t> tokens, std::span<const int32_t> stress,
                     const SynthesisOptions& options) {
  Pass pass(backend);
  auto* ids = pass.input(GGML_TYPE_I32, tokens.size());
  auto* accents = pass.input(GGML_TYPE_I32, tokens.size());
  auto* voice = pass.input(GGML_TYPE_I32, 1);
  auto* sequence = pass.input(GGML_TYPE_I32, tokens.size());
  auto* input = build_text_conditioning(pass.context(), pack, ids, accents, voice);
  auto* encoded = build_acoustic_stack(pass.context(), weights, AcousticStack::encoder, input, sequence).output;
  auto* prediction = build_duration_predictor(pass.context(), weights, encoded);
  const std::array outputs{encoded, prediction};
  pass.allocate(outputs);
  pass.upload(ids, tokens);
  pass.upload(accents, stress);
  pass.upload(voice, std::array{options.voice});
  pass.upload(sequence, positions(tokens.size()));
  pass.compute();
  return {pass.read(encoded), decide_durations(pass.read(prediction), tokens, tokens.size(), options.speed)};
}

struct ProsodyResult {
  std::vector<float> hidden;
  ProsodyControls controls;
};

ProsodyResult estimate(ggml_backend_t backend, const AcousticWeights& weights, const EncoderResult& encoded,
                       std::span<const int32_t> tokens, const SynthesisOptions& options) {
  const auto frames = prepare_frames(encoded.durations, tokens.size());
  Pass pass(backend);
  auto* hidden = pass.input(GGML_TYPE_F32, acoustic_channels, tokens.size());
  auto* owner = pass.input(GGML_TYPE_I32, frames.owners.size());
  auto* location = pass.input(GGML_TYPE_F32, 3, frames.owners.size());
  auto* voice = pass.input(GGML_TYPE_I32, 1);
  auto* sequence = pass.input(GGML_TYPE_I32, frames.owners.size());
  auto* expanded = build_frame_expansion(pass.context(), weights, hidden, owner, location, voice);
  auto* prosody = build_acoustic_stack(pass.context(), weights, AcousticStack::prosody, expanded, sequence).output;
  auto* prediction = build_prosody_head(pass.context(), weights, prosody);
  const std::array outputs{prosody, prediction};
  pass.allocate(outputs);
  pass.upload(hidden, encoded.hidden);
  pass.upload(owner, frames.owners);
  pass.upload(location, frames.positions);
  pass.upload(voice, std::array{options.voice});
  pass.upload(sequence, positions(frames.owners.size()));
  pass.compute();
  return {pass.read(prosody), prepare_prosody(pass.read(prediction), frames.owners, tokens,
                                              frames.owners.size(), options.pitch_range, true)};
}

std::vector<float> render(const Pack& pack, ggml_backend_t backend, const AcousticWeights& weights,
                          const ProsodyResult& prosody, float pitch_shift, std::span<const float> noise) {
  const std::size_t frames = prosody.controls.condition.size() / 3;
  Pass pass(backend);
  auto* hidden = pass.input(GGML_TYPE_F32, acoustic_channels, frames);
  auto* condition = pass.input(GGML_TYPE_F32, 3, frames);
  auto* sequence = pass.input(GGML_TYPE_I32, frames);
  auto* projected = build_decoder_ingress(pass.context(), weights, hidden, condition);
  auto* acoustic = build_acoustic_stack(pass.context(), weights, AcousticStack::acoustic, projected, sequence).output;
  const auto heads = build_waveform_heads(pass.context(), pack, acoustic);
  const std::array outputs{heads.harmonic, heads.noise};
  pass.allocate(outputs);
  pass.upload(hidden, prosody.hidden);
  pass.upload(condition, prosody.controls.condition);
  pass.upload(sequence, positions(frames));
  pass.compute();

  std::vector<float> pitch(frames);
  for (std::size_t frame = 0; frame < frames; ++frame) {
    pitch[frame] = std::clamp(200.0f * std::exp(prosody.controls.adjusted[3 * frame] + pitch_shift), 50.0f, 600.0f);
  }
  return synthesize_pcm(pitch, pass.read(heads.harmonic), pass.read(heads.noise), noise);
}

}  // namespace

Inference::Inference(const Pack& pack, ggml_backend_t backend) : pack_(pack), backend_(backend) {
  if (!backend_) throw std::invalid_argument("Tiny-voca inference requires a backend");
  for (auto* tensor = ggml_get_first_tensor(pack.context()); tensor; tensor = ggml_get_next_tensor(pack.context(), tensor)) {
    const std::string_view name = ggml_get_name(tensor);
    if (name.starts_with("model.")) weights_.emplace(name, tensor);
  }
}

SynthesisResult Inference::synthesize(std::span<const int32_t> tokens, std::span<const int32_t> stress,
                                       const SynthesisOptions& options, std::span<const float> noise) const {
  if (tokens.empty() || tokens.size() > 512 || tokens.size() != stress.size() ||
      !std::ranges::all_of(tokens, [](auto id) { return id >= 0 && id < 76; }) ||
      !std::ranges::all_of(stress, [](auto value) { return value >= 0 && value <= 2; }) ||
      options.voice < 0 || options.voice > 1 || !std::isfinite(options.speed) ||
      options.speed < 0.25f || options.speed > 4.0f || !std::isfinite(options.pitch_shift) ||
      !std::isfinite(options.pitch_range) || options.pitch_range < 0.0f || options.pitch_range > 3.0f) {
    throw std::invalid_argument("Invalid tiny-voca phoneme synthesis request");
  }

  auto encoded = encode(pack_, backend_, weights_, tokens, stress, options);
  const auto prosody = estimate(backend_, weights_, encoded, tokens, options);
  std::vector<float> generated;
  if (noise.empty()) {
    std::mt19937 random(options.seed);
    vc::NormalDistribution normal;
    generated.resize(prosody.controls.condition.size() / 3 * frame_hop);
    std::ranges::generate(generated, [&] { return normal(random); });
    noise = generated;
  }
  auto pcm = render(pack_, backend_, weights_, prosody, options.pitch_shift, noise);
  return {std::move(encoded.durations), std::move(pcm)};
}

}  // namespace mm_tiny_voca

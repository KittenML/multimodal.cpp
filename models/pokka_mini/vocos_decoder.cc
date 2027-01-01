#include "vocos_decoder.h"

#include <stdexcept>

namespace mm_pokka {
namespace {

constexpr int64_t kLatentWidth = 32;

}  // namespace

VocosDecoder::VocosDecoder(ggml_backend_t backend, ggml_context* weights, Stream own)
    : backend_(backend), weights_(weights), own_(std::move(own)),
      context_(ggml_init({VocosStream::kStages * ggml_tensor_overhead(), nullptr, true}), ggml_free) {
  if (!context_) throw std::runtime_error("cannot allocate Vocos stream state context");
  if (own_) return;
  state_ = make_vocos_stream(context_.get());
  buffer_.reset(ggml_backend_alloc_ctx_tensors(context_.get(), backend_));
  if (!buffer_) throw std::runtime_error("cannot allocate Vocos stream state tensors");
  for (auto* cache : state_.cache) ggml_backend_tensor_memset(cache, 0, 0, ggml_nbytes(cache));
}

std::vector<float> VocosDecoder::push(std::span<const float> latents, std::vector<float>* spectral_trace) {
  if (finished_ || latents.empty() || latents.size() % kLatentWidth != 0) {
    throw std::invalid_argument("invalid Vocos stream chunk");
  }
  std::vector<float> output;
  if (own_) {
    wave(own_(latents, false), output, spectral_trace);
    return output;
  }
  GraphRun graph(backend_);
  auto* input = graph.input(kLatentWidth, static_cast<int64_t>(latents.size() / kLatentWidth));
  const auto step = build_vocos_stream_step(graph.get(), graph.execution(), weights_, state_, input, false);
  const GraphRun::Input data{input, latents.data(), latents.size_bytes()};
  if (step.spectrum) graph.compute({step.spectrum}, {data});
  else graph.compute({}, {data});
  state_.available = step.available;
  wave(step.spectrum, output, spectral_trace);
  return output;
}

std::vector<float> VocosDecoder::finish(std::vector<float>* spectral_trace) {
  if (finished_) return {};
  std::vector<float> output;
  if (own_) {
    wave(own_({}, true), output, spectral_trace);
  } else {
    GraphRun graph(backend_);
    const auto step = build_vocos_stream_step(graph.get(), graph.execution(), weights_, state_, nullptr, true);
    if (step.spectrum) {
      graph.compute({step.spectrum}, {});
      wave(step.spectrum, output, spectral_trace);
    }
  }
  istft_.finish(output);
  finished_ = true;
  return output;
}

void VocosDecoder::wave(const ggml_tensor* spectrum, std::vector<float>& output, std::vector<float>* spectral_trace) {
  if (!spectrum) return;
  wave(floats(spectrum), output, spectral_trace);
}

void VocosDecoder::wave(std::span<const float> rows, std::vector<float>& output, std::vector<float>* spectral_trace) {
  if (rows.empty()) return;
  if (spectral_trace) spectral_trace->insert(spectral_trace->end(), rows.begin(), rows.end());
  istft_.append(rows, output);
}

}  // namespace mm_pokka

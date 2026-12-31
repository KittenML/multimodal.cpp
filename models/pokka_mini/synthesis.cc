#include "synthesis.h"

#include "flow_graph.h"
#include "frame_noise.h"
#include "graph_run.h"
#include "lm_graph.h"
#include "vocos_decoder.h"

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <limits>
#include <mutex>
#include <numeric>
#include <stdexcept>
#include <string>
#include <vector>

namespace mm_pokka {
namespace {

constexpr int kWidth = FrameNoise::kWidth;
constexpr int kVocabulary = 12160;
constexpr int kPrimeFrames = 3;
constexpr int kMaxOnsetStep = kPrimeFrames + 8;
using Clock = std::chrono::steady_clock;

double elapsed_ms(Clock::time_point start) {
  return std::chrono::duration<double, std::milli>(Clock::now() - start).count();
}

class KvStorage {
 public:
  KvStorage(ggml_backend_t backend, int64_t capacity)
      : context_(ggml_init({2 * LmCache::kLayers * ggml_tensor_overhead(), nullptr, true}), ggml_free) {
    if (!context_) throw std::runtime_error("cannot allocate Pokka LM cache descriptors");
    cache = make_lm_cache(context_.get(), capacity);
    buffer_.reset(ggml_backend_alloc_ctx_tensors(context_.get(), backend));
    if (!buffer_) throw std::runtime_error("cannot allocate Pokka LM cache");
  }

  LmCache cache;

 private:
  ContextPtr context_;
  BufferPtr buffer_{nullptr, ggml_backend_buffer_free};
};

std::vector<float> latent_stats(ggml_context* weights, const char* name) {
  auto* value = ggml_get_tensor(weights, name);
  if (!value || ggml_nelements(value) != kWidth) throw std::runtime_error(std::string("missing ") + name);
  return floats(value);
}

bool speech_energy(std::span<const float> pcm) {
  const auto hop = std::min(pcm.size(), VocosIstft::kHopSize);
  if (!hop) return false;
  constexpr float threshold_sq = 0.005f * 0.005f;
  for (std::size_t i = 0; i + hop <= pcm.size(); i += hop) {
    float sum = 0.0f;
    for (float sample : pcm.subspan(i, hop)) sum += sample * sample;
    if (sum > threshold_sq * static_cast<float>(hop)) return true;
  }
  return false;
}

int64_t check_request(std::span<const int32_t> tokens, const ggml_tensor* voice, const SynthesisOptions& options,
                      std::span<const float> noise) {
  if (tokens.empty() || tokens.size() > static_cast<std::size_t>(std::numeric_limits<int32_t>::max())
      || std::any_of(tokens.begin(), tokens.end(), [](auto id) { return id < 0 || id >= kVocabulary; })) {
    throw std::invalid_argument("Pokka Mini needs tokens from its pinned vocabulary");
  }
  if (!voice || voice->type != GGML_TYPE_F32 || voice->ne[0] != kWidth || voice->ne[1] < 1
      || voice->ne[1] > std::numeric_limits<int32_t>::max() || voice->ne[2] != 1 || voice->ne[3] != 1) {
    throw std::invalid_argument("Pokka Mini preset voice needs float32 latent rows");
  }
  if (options.max_frames < 1 || options.chunk_frames < 1 || options.min_steps_before_eos < 0
      || options.steps_after_eos < 1 || options.temperature < 0.0f || !std::isfinite(options.temperature)
      || !std::isfinite(options.eos_threshold)) {
    throw std::invalid_argument("invalid Pokka Mini synthesis settings");
  }
  const auto length = 1 + voice->ne[1] + static_cast<int64_t>(tokens.size());
  if (length > std::numeric_limits<int32_t>::max() - options.max_frames) {
    throw std::invalid_argument("Pokka Mini sequence exceeds the cache position range");
  }
  if (!noise.empty() && (noise.size() % kWidth || noise.size() / kWidth < static_cast<std::size_t>(options.max_frames))) {
    throw std::invalid_argument("Pokka Mini noise fixture does not cover the requested frame limit");
  }
  return length;
}

}  // namespace

struct SynthesisRunner::Data {
  Data(ggml_backend_t backend, ggml_context* tensors)
      : device(backend), weights(tensors), time_graph(backend),
        offset(latent_stats(tensors, "lm.emb_mean")), scale(latent_stats(tensors, "lm.emb_std")) {
    time = build_flow_time_embedding(time_graph.get(), weights);
    time_graph.compute({time}, {});
  }

  ggml_backend_t device;
  ggml_context* weights;
  GraphRun time_graph;
  ggml_tensor* time = nullptr;
  std::vector<float> offset;
  std::vector<float> scale;
  std::unique_ptr<KvStorage> storage;
  std::mutex mutex;
};

SynthesisRunner::SynthesisRunner(ggml_backend_t backend, ggml_context* weights)
    : data_(std::make_unique<Data>(backend, weights)) {}

SynthesisRunner::~SynthesisRunner() = default;

SynthesisStats SynthesisRunner::synthesize(std::span<const int32_t> tokens, ggml_tensor* voice,
                                           const SynthesisOptions& options, const AudioSink& on_audio,
                                           const CancelCheck& cancelled, std::span<const float> noise,
                                           const FrameTrace& trace, const AudioSink& on_final_audio) {
  const auto length = check_request(tokens, voice, options, noise);
  if (!on_audio) throw std::invalid_argument("Pokka Mini needs an audio callback");
  std::lock_guard lock(data_->mutex);
  SynthesisStats stats;
  if (cancelled && cancelled()) {
    stats.cancelled = true;
    return stats;
  }

  const auto started = Clock::now();
  const auto capacity = length + options.max_frames;
  if (!data_->storage || data_->storage->cache.capacity < capacity) {
    data_->storage = std::make_unique<KvStorage>(data_->device, capacity);
  }
  const auto& cache = data_->storage->cache;
  {
    GraphRun graph(data_->device);
    std::vector<int32_t> positions(length);
    std::iota(positions.begin(), positions.end(), 0);
    auto* pos = graph.input(length, 1, GGML_TYPE_I32);
    auto* ids = graph.input(static_cast<int64_t>(tokens.size()), 1, GGML_TYPE_I32);
    build_lm_prefill(graph.get(), graph.execution(), data_->weights, cache, pos, ids, voice);
    graph.compute({}, {make_input(pos, positions), {ids, tokens.data(), tokens.size_bytes()}});
  }
  stats.prefill_ms = elapsed_ms(started);
  if (cancelled && cancelled()) {
    stats.cancelled = true;
    stats.total_ms = stats.prefill_ms;
    return stats;
  }

  VocosDecoder decoder(data_->device, data_->weights);
  FrameNoise random(options.seed);
  const float sigma = std::sqrt(options.temperature);
  std::array<float, kWidth> last;
  std::vector<float> pending;
  bool speech = false;
  const auto emit = [&](const std::vector<float>& wave, bool final = false) {
    if (wave.empty()) return;
    if (stats.samples == 0) stats.ttfa_ms = elapsed_ms(started);
    stats.samples += static_cast<int64_t>(wave.size());
    if (!speech && (stats.frames >= kMaxOnsetStep || speech_energy(wave))) speech = true;
    const auto& sink = final && on_final_audio ? on_final_audio : on_audio;
    if (!sink(wave)) stats.cancelled = true;
  };

  for (int32_t frame = 0; frame < options.max_frames && !stats.cancelled; ++frame) {
    if (stats.eos_frame >= 0 && int64_t(frame) >= int64_t(stats.eos_frame) + options.steps_after_eos) break;
    if (cancelled && cancelled()) {
      stats.cancelled = true;
      break;
    }
    GraphRun graph(data_->device);
    const auto position = static_cast<int32_t>(length + frame);
    auto* at = graph.input(1, 1, GGML_TYPE_I32);
    auto* previous = frame ? graph.input(kWidth, 1) : nullptr;
    auto* sample = graph.input(kWidth, 1);
    auto lm = build_lm_step(graph.get(), graph.execution(), data_->weights, cache, position, at, previous);
    auto* latent = build_flow_step(graph.get(), data_->weights, lm.conditioning, sample, data_->time);
    std::array<float, kWidth> random_frame;
    if (noise.empty()) random_frame = random.next(sigma);
    const auto* draw = noise.empty() ? random_frame.data() : noise.data() + std::size_t(frame) * kWidth;
    const GraphRun::Input pos_input{at, &position, sizeof(position)};
    const GraphRun::Input noise_input{sample, draw, sizeof(random_frame)};
    if (previous) {
      graph.compute({lm.eos, latent}, {pos_input, noise_input, {previous, last.data(), sizeof(last)}});
    } else {
      graph.compute({lm.eos, latent}, {pos_input, noise_input});
    }

    float eos = 0.0f;
    ggml_backend_tensor_get(lm.eos, &eos, 0, sizeof(eos));
    ggml_backend_tensor_get(latent, last.data(), 0, sizeof(last));
    if (stats.eos_frame < 0 && frame >= options.min_steps_before_eos && eos > options.eos_threshold) stats.eos_frame = frame;
    ++stats.frames;
    std::array<float, kWidth> denormalized;
    for (int i = 0; i < kWidth; ++i) denormalized[i] = last[i] * data_->scale[i] + data_->offset[i];
    if (trace) trace(eos, denormalized);
    pending.insert(pending.end(), denormalized.begin(), denormalized.end());

    const int32_t target = stats.samples == 0 ? kPrimeFrames : (speech ? options.chunk_frames : 1);
    if (pending.size() / kWidth >= static_cast<std::size_t>(target)) {
      emit(decoder.push(pending));
      pending.clear();
    }
  }
  if (cancelled && cancelled()) stats.cancelled = true;
  if (!stats.cancelled && !pending.empty()) emit(decoder.push(pending));
  if (!stats.cancelled) emit(decoder.finish(), true);
  stats.total_ms = elapsed_ms(started);
  return stats;
}

}  // namespace mm_pokka

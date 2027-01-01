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
constexpr int64_t kCacheRows = 256;  // cache sizes come in these steps, so that one step graph serves many texts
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
    ggml_backend_buffer_clear(buffer_.get(), 0);  // rows not yet written are masked, but must be finite
  }

  LmCache cache;

 private:
  ContextPtr context_;
  BufferPtr buffer_{nullptr, ggml_backend_buffer_free};
};

// One frame: the LM decode and the flow step, built once for a cache size and run for every frame.
struct StepGraph {
  StepGraph(ggml_backend_t backend, ggml_context* weights, int64_t capacity, ggml_tensor* time)
      : storage(backend, capacity), graph(backend), mask_values(capacity) {
    position = graph.input(1, 1, GGML_TYPE_I32);
    mask = graph.input(capacity, 1);
    previous = graph.input(kWidth, 1);
    noise = graph.input(kWidth, 1);
    const auto lm = build_lm_step(graph.get(), graph.execution(), weights, storage.cache, position, mask, previous);
    eos = lm.eos;
    latent = build_flow_step(graph.get(), weights, lm.conditioning, noise, time);
    graph.plan({eos, latent});
  }

  KvStorage storage;
  GraphRun graph;
  std::vector<float> mask_values;
  ggml_tensor* position;
  ggml_tensor* mask;
  ggml_tensor* previous;
  ggml_tensor* noise;
  ggml_tensor* eos;
  ggml_tensor* latent;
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
    time_graph.plan({time});
    auto* start = ggml_get_tensor(weights, "lm.bos_emb");
    if (!start || ggml_nelements(start) != kWidth) throw std::runtime_error("missing lm.bos_emb");
    bos.resize(kWidth);
    ggml_backend_tensor_get(start, bos.data(), 0, kWidth * sizeof(float));
  }

  ggml_backend_t device;
  ggml_context* weights;
  GraphRun time_graph;
  ggml_tensor* time = nullptr;
  bool time_computed = false;
  std::vector<float> offset;
  std::vector<float> scale;
  std::vector<float> bos;
  std::unique_ptr<StepGraph> step;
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
  // Computed here and not at load: OpenMP gives each calling thread its own pool of threads, and a second pool
  // that leaves more threads than CPUs makes every pool sleep at each barrier.
  if (!data_->time_computed) {
    data_->time_graph.run({});
    data_->time_computed = true;
  }
  const auto capacity = (length + options.max_frames + kCacheRows - 1) / kCacheRows * kCacheRows;
  // Never more than this text needs: attention covers every row of the cache, so one long text would slow the rest.
  if (!data_->step || data_->step->storage.cache.capacity != capacity) {
    data_->step.reset();
    data_->step = std::make_unique<StepGraph>(data_->device, data_->weights, capacity, data_->time);
  }
  auto& step = *data_->step;
  const auto& cache = step.storage.cache;
  stats.cache_rows = cache.capacity;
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
  std::copy(data_->bos.begin(), data_->bos.end(), last.begin());
  std::fill(step.mask_values.begin(), step.mask_values.end(), -std::numeric_limits<float>::infinity());
  std::fill_n(step.mask_values.begin(), length, 0.0f);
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
    const auto position = static_cast<int32_t>(length + frame);
    step.mask_values[static_cast<std::size_t>(position)] = 0.0f;
    std::array<float, kWidth> random_frame;
    if (noise.empty()) random_frame = random.next(sigma);
    const auto* draw = noise.empty() ? random_frame.data() : noise.data() + std::size_t(frame) * kWidth;
    step.graph.run({{step.position, &position, sizeof(position)}, make_input(step.mask, step.mask_values),
                    {step.noise, draw, sizeof(random_frame)}, {step.previous, last.data(), sizeof(last)}});

    float eos = 0.0f;
    ggml_backend_tensor_get(step.eos, &eos, 0, sizeof(eos));
    ggml_backend_tensor_get(step.latent, last.data(), 0, sizeof(last));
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

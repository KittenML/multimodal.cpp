#include "language.h"
#include "transcribe.h"

#include "bf16_matmul.h"
#include "decoder_io.h"
#include "cpu_backend.h"
#include "pack_file.h"
#include "word_timing.h"
#include <ggml-alloc.h>
#ifdef MM_COHERE_CUDA
#include <ggml-cuda.h>
#endif
#include <gguf.h>
#include <nlohmann/json.hpp>

#include <algorithm>
#include <array>
#include <cmath>
#include <complex>
#include <future>
#include <numbers>
#include <numeric>
#include <random>
#include <stdexcept>
#include <thread>
#include <unordered_map>
#include <utility>
#include <vector>

namespace mm_cohere_asr {
namespace {

using Tensor = ggml_tensor;
using Json = nlohmann::json;
using SetAbortCallback = void (*)(ggml_backend_t, ggml_abort_callback, void*);

constexpr int kGraphSize = 16384;
constexpr int kMaxDecoderLayers = 8;
// Decoder positions per transcription, prompt included. It bounds the transcript and sizes the self-attention cache.
constexpr int kContext = 512;
constexpr int kPromptTokens = 6;
constexpr int kEndOfText = 3;
constexpr int kMaxBeams = 8;
// Beam scores divide a hypothesis's log-probability by its generated length to this power, as Transformers does by
// default, so longer transcripts are not penalized for their extra tokens.
constexpr double kLengthPenalty = 1.0;
constexpr int kHop = 160;
constexpr int kFft = 512;
constexpr int kBins = 128;
constexpr int kMaxSamples = 35 * 16000;
constexpr float kNormEps = 2.44140625e-10f;
constexpr const char* kDecoder = "transf_decoder._decoder.";
constexpr const char* kEmbedding = "transf_decoder._decoder.embedding.token_embedding.weight";

// The tensors and nodes of one graph, built on the host. An Executor places and runs it.
struct Graph {
  std::unique_ptr<ggml_context, decltype(&ggml_free)> ctx{
      ggml_init({ggml_tensor_overhead() * (kGraphSize + 128) +
                     ggml_graph_overhead_custom(kGraphSize, false), nullptr, true}), ggml_free};
  ggml_cgraph* graph = nullptr;

  Graph() {
    if (!ctx) throw std::runtime_error("Cohere graph context allocation failed");
    graph = ggml_new_graph_custom(ctx.get(), kGraphSize, false);
  }

  void add_output(Tensor* output) {
    ggml_set_output(output);
    ggml_build_forward_expand(graph, output);
  }

  // Empties the graph for a rebuild. The context keeps its memory, so a graph built again in the same order
  // has its nodes at the same addresses, and ggml-cuda, which keys captured CUDA graphs by the first node,
  // updates its capture instead of keeping a stale one.
  void clear() {
    ggml_reset(ctx.get());
    graph = ggml_new_graph_custom(ctx.get(), kGraphSize, false);
  }
};

// Places and runs the graphs of one kind: the encoder, the decoder prefill or the decoder step. It lives as long
// as the model, so each graph reuses the compute buffers of the one before, which grow only when a graph needs more.
class Executor {
 public:
  // The weights' backend runs the whole graph when it supports every operation. Otherwise the scheduler gives the
  // CPU what the accelerator lacks, except on CUDA, which must run everything.
  void prepare(ggml_cgraph* graph, ggml_backend_t accelerator, ggml_backend_t cpu, bool direct_cuda) {
    backend_ = accelerator ? accelerator : cpu;
    for (int i = 0; backend_ && i < ggml_graph_n_nodes(graph); ++i) {
      const auto* node = ggml_graph_node(graph, i);
      if (ggml_backend_supports_op(backend_, node)) continue;
      if (direct_cuda) {
        throw std::runtime_error(std::string("Cohere CUDA does not support graph operation ") + ggml_op_name(node->op));
      }
      backend_ = nullptr;
    }
    if (backend_) {
      if (!alloc_) alloc_.reset(ggml_gallocr_new(ggml_backend_get_default_buffer_type(backend_)));
      if (!alloc_ || !ggml_gallocr_alloc_graph(alloc_.get(), graph)) {
        throw std::runtime_error("Cohere graph allocation failed");
      }
      return;
    }
    if (!scheduler_) {
      ggml_backend_t backends[] = {accelerator, cpu};
      scheduler_.reset(ggml_backend_sched_new(backends, nullptr, 2, kGraphSize, false, true));
      if (!scheduler_) throw std::runtime_error("Cohere scheduler allocation failed");
    }
    ggml_backend_sched_reset(scheduler_.get());
    if (!ggml_backend_sched_alloc_graph(scheduler_.get(), graph)) {
      throw std::runtime_error("Cohere accelerator graph allocation failed");
    }
    for (int i = 0; i < ggml_graph_n_nodes(graph); ++i) {
      auto* node = ggml_graph_node(graph, i);
      if (node->op == GGML_OP_MUL_MAT && ggml_backend_sched_get_tensor_backend(scheduler_.get(), node) == accelerator) {
        return;
      }
    }
    throw std::runtime_error(std::string("No Cohere matrix products scheduled on ") + ggml_backend_name(accelerator));
  }

  // A prepared graph can run many times. Callers change only the contents of its input tensors between runs.
  void compute(ggml_cgraph* graph) {
    start(graph);
    finish();
  }

  // Submits a prepared graph without waiting for it. The graph and its inputs must stay unchanged until finish.
  void start(ggml_cgraph* graph) {
    const auto status = backend_ ? ggml_backend_graph_compute_async(backend_, graph)
                                 : ggml_backend_sched_graph_compute_async(scheduler_.get(), graph);
    if (status != GGML_STATUS_SUCCESS) {
      throw std::runtime_error("Cohere graph execution failed");
    }
  }

  // Whether one backend runs the whole graph, so an event recorded on it after the graph marks its end.
  bool direct() const { return backend_ != nullptr; }

  void finish() {
    if (backend_) {
      ggml_backend_synchronize(backend_);
    } else if (scheduler_) {
      ggml_backend_sched_synchronize(scheduler_.get());
    }
  }

 private:
  ggml_backend_t backend_ = nullptr;
  std::unique_ptr<ggml_gallocr, decltype(&ggml_gallocr_free)> alloc_{nullptr, ggml_gallocr_free};
  std::unique_ptr<ggml_backend_sched, decltype(&ggml_backend_sched_free)> scheduler_{nullptr, ggml_backend_sched_free};
};

// FFT twiddle factors, stage by stage: the stage of width w starts at w / 2 - 1 and holds w / 2 phases.
const std::array<std::complex<float>, kFft - 1>& twiddles() {
  static const auto table = [] {
    std::array<std::complex<float>, kFft - 1> phases{};
    for (size_t width = 2; width <= kFft; width *= 2) {
      const auto angle = -2 * std::numbers::pi_v<float> / static_cast<float>(width);
      for (size_t j = 0; j < width / 2; ++j) phases[width / 2 - 1 + j] = std::polar(1.f, angle * static_cast<float>(j));
    }
    return phases;
  }();
  return table;
}

std::array<float, kFft / 2 + 1> power_spectrum(std::array<std::complex<float>, kFft> x) {
  const auto& phases = twiddles();
  for (size_t i = 1, j = 0; i < x.size(); ++i) {
    size_t bit = x.size() / 2;
    for (; j & bit; bit /= 2) j ^= bit;
    j ^= bit;
    if (i < j) std::swap(x[i], x[j]);
  }
  for (size_t width = 2; width <= x.size(); width *= 2) {
    for (size_t j = 0; j < width / 2; ++j) {
      const auto phase = phases[width / 2 - 1 + j];
      for (size_t i = j; i < x.size(); i += width) {
        const auto even = x[i];
        const auto odd = x[i + width / 2] * phase;
        x[i] = even + odd;
        x[i + width / 2] = even - odd;
      }
    }
  }
  std::array<float, kFft / 2 + 1> power{};
  std::transform(x.begin(), x.begin() + power.size(), power.begin(),
                 [](auto value) { return std::norm(value); });
  return power;
}

constexpr int kWindow = 400;

std::array<float, kWindow> hann_window() {
  std::array<float, kWindow> hann{};
  for (int i = 0; i < kWindow; ++i) {
    hann[i] = 0.5f - 0.5f * std::cos(2.f * std::numbers::pi_v<float> * i / (kWindow - 1));
  }
  return hann;
}

void preemphasize(std::span<const float> pcm, std::span<float> samples) {
  // Match the publisher's noise magnitude and length-based seed with the standard library RNG.
  std::mt19937 rng(static_cast<uint32_t>(pcm.size()));
  std::normal_distribution<float> gaussian;
  float previous = 0;
  for (size_t i = 0; i < pcm.size(); ++i) {
    const float sample = pcm[i] + 1e-5f * gaussian(rng);
    samples[i] = sample - 0.97f * previous;
    previous = sample;
  }
}

// Frames are independent, so threads split them. Each frame is computed exactly as on one thread.
std::vector<float> log_mel(std::span<const float> pcm, std::span<const ggml_bf16_t> mel, int threads) {
  constexpr int window_size = kWindow;
  const int frames = static_cast<int>(pcm.size()) / kHop;
  const auto hann = hann_window();
  std::vector<float> samples(pcm.size());
  preemphasize(pcm, samples);
  std::vector<float> filters(mel.size());
  ggml_bf16_to_fp32_row(mel.data(), filters.data(), static_cast<int64_t>(mel.size()));
  // Each triangular filter is nonzero over a few spectrum bins. Products with its zero weights add exact zeros
  // to the nonnegative sum, so summing only the nonzero span gives the same value.
  constexpr int spectrum = kFft / 2 + 1;
  std::array<std::pair<int, int>, kBins> spans{};
  for (int bin = 0; bin < kBins; ++bin) {
    const auto* row = filters.data() + bin * spectrum;
    int first = 0, last = spectrum;
    while (first < last && row[first] == 0.f) ++first;
    while (last > first && row[last - 1] == 0.f) --last;
    spans[bin] = {first, last};
  }
  std::vector<float> features(frames * kBins);
  const auto transform = [&](int begin, int end) {
    for (int frame = begin; frame < end; ++frame) {
      std::array<std::complex<float>, kFft> window{};
      for (int i = 0; i < window_size; ++i) {
        const int sample = frame * kHop + i - window_size / 2;
        if (sample >= 0 && sample < static_cast<int>(samples.size())) window[i] = samples[sample] * hann[i];
      }
      const auto power = power_spectrum(window);
      for (int bin = 0; bin < kBins; ++bin) {
        const auto [first, last] = spans[bin];
        const auto* row = filters.data() + bin * spectrum;
        const float sum = std::inner_product(power.begin() + first, power.begin() + last, row + first, 0.f);
        features[frame * kBins + bin] = std::log(sum + 0x1p-24f);
      }
    }
  };
  const int workers = std::clamp(threads, 1, std::max(1, frames / 64));
  {
    std::vector<std::thread> pool;
    // Joins when the block ends, even if a later thread fails to start, so no joinable thread is destroyed.
    struct JoinAll {
      std::vector<std::thread>& threads;
      ~JoinAll() {
        for (auto& thread : threads) thread.join();
      }
    } join_all{pool};
    for (int worker = 1; worker < workers; ++worker) {
      pool.emplace_back(transform, frames * worker / workers, frames * (worker + 1) / workers);
    }
    transform(0, frames / workers);
  }
  for (int bin = 0; bin < kBins; ++bin) {
    float mean = 0, variance = 0;
    for (int frame = 0; frame < frames; ++frame) mean += features[frame * kBins + bin];
    mean /= frames;
    for (int frame = 0; frame < frames; ++frame) {
      auto& value = features[frame * kBins + bin];
      value -= mean;
      variance += value * value;
    }
    const float divisor = std::sqrt(variance / (frames - 1)) + 1e-5f;
    for (int frame = 0; frame < frames; ++frame) features[frame * kBins + bin] /= divisor;
  }
  return features;
}

// Self-attention cache rows for a beam of the given width. The prompt rows come first and every hypothesis shares
// them. Each later position has one row per beam slot, so a step stores its new keys and values without moving any
// earlier row, and hypotheses that share a prefix share its rows. One beam gives one row per position.
constexpr int cache_rows(int beams) { return kPromptTokens + (kContext - kPromptTokens) * beams; }
constexpr int cache_row(int position, int slot, int beams) {
  return position < kPromptTokens ? position : kPromptTokens + (position - kPromptTokens) * beams + slot;
}

// The conformer convolution module's gate and depthwise convolution over frames, as one CPU operation.
// src[0] is the first pointwise convolution's output, [2 * channels, frames]: the first half of each frame is
// gated by the sigmoid of the second half. src[1] holds the F16 weights, taps per channel. dst is
// [channels, frames], the layout the next operations read.
// It rounds as the CPU backend's sigmoid, multiply and ggml_conv_2d_dw graph does: the gated values to F16, as for
// that graph's im2col matrix, and each output's taps summed from first to last in double. Its results are not
// bit-identical to that graph's, so a few borderline tokens can change.
// The 2B encoder spent a quarter of its time in that im2col matrix, one 9-element dot product per output
// and the transposes around them.
void gated_depthwise(ggml_tensor* dst, int ith, int nth, void*) {
  const auto* input = dst->src[0];
  const auto* weight = dst->src[1];
  const int64_t channels = dst->ne[0], frames = dst->ne[1], taps = weight->ne[0], pad = taps / 2;
  const int64_t begin = frames * ith / nth, end = frames * (ith + 1) / nth;
  if (begin == end) return;
  const int64_t first = std::max<int64_t>(0, begin - pad), last = std::min(frames, end + pad);
  thread_local std::vector<float> gated, taps_by_channel;
  thread_local std::vector<ggml_fp16_t> half;
  thread_local std::vector<double> sums;
  gated.resize(static_cast<size_t>((last - first) * channels));
  half.resize(gated.size());
  taps_by_channel.resize(static_cast<size_t>(taps * channels));
  sums.resize(static_cast<size_t>(channels));
  for (int64_t frame = first; frame < last; ++frame) {
    const auto* row = reinterpret_cast<const float*>(static_cast<const char*>(input->data) + frame * input->nb[1]);
    auto* out = gated.data() + (frame - first) * channels;
    for (int64_t c = 0; c < channels; ++c) out[c] = row[c] * (1.f / (1.f + std::exp(-row[channels + c])));
  }
  ggml_fp32_to_fp16_row(gated.data(), half.data(), static_cast<int64_t>(half.size()));
  ggml_fp16_to_fp32_row(half.data(), gated.data(), static_cast<int64_t>(gated.size()));
  const auto* kernel = static_cast<const ggml_fp16_t*>(weight->data);
  for (int64_t c = 0; c < channels; ++c) {
    for (int64_t k = 0; k < taps; ++k) taps_by_channel[k * channels + c] = ggml_fp16_to_fp32(kernel[c * taps + k]);
  }
  for (int64_t frame = begin; frame < end; ++frame) {
    std::fill(sums.begin(), sums.end(), 0.0);
    // Taps that fall in the zero padding add exact zeros, so they are skipped.
    for (int64_t k = std::max<int64_t>(0, pad - frame); k < std::min(taps, frames + pad - frame); ++k) {
      const auto* x = gated.data() + (frame + k - pad - first) * channels;
      const auto* w = taps_by_channel.data() + k * channels;
      for (int64_t c = 0; c < channels; ++c) sums[c] += static_cast<double>(w[c] * x[c]);
    }
    auto* out = reinterpret_cast<float*>(static_cast<char*>(dst->data) + frame * dst->nb[1]);
    for (int64_t c = 0; c < channels; ++c) out[c] = static_cast<float>(sums[c]);
  }
}

// A depthwise 2D convolution with stride 2 and padding 1 for CPU-only graphs, as in the subsampling stack.
// src[0] is [width, height, channels] F32, src[1] the [kernel width, kernel height, 1, channels] F16 weights.
// It rounds as ggml_conv_2d_dw on the CPU backend does, the inputs to F16 and each output's taps summed in double,
// but reads the input row by row instead of through the im2col matrix, which held nine F16 copies of the input.
// Its results are not bit-identical to that operation's.
void strided_depthwise(ggml_tensor* dst, int ith, int nth, void*) {
  constexpr int64_t stride = 2, pad = 1;
  const auto* input = dst->src[0];
  const auto* weight = dst->src[1];
  const int64_t width = input->ne[0], height = input->ne[1], channels = input->ne[2];
  const int64_t out_width = dst->ne[0], out_height = dst->ne[1];
  const int64_t kernel_width = weight->ne[0], kernel_height = weight->ne[1];
  std::vector<float> rows(static_cast<size_t>(kernel_height * width)), kernel(static_cast<size_t>(kernel_width * kernel_height));
  std::vector<ggml_fp16_t> half(static_cast<size_t>(width));
  for (int64_t c = channels * ith / nth; c < channels * (ith + 1) / nth; ++c) {
    const auto* source = static_cast<const char*>(input->data) + c * input->nb[2];
    ggml_fp16_to_fp32_row(static_cast<const ggml_fp16_t*>(weight->data) + c * kernel.size(), kernel.data(),
                          static_cast<int64_t>(kernel.size()));
    auto* out = reinterpret_cast<float*>(static_cast<char*>(dst->data) + c * dst->nb[2]);
    for (int64_t oy = 0; oy < out_height; ++oy) {
      // The input rows under this output row, rounded to F16 values.
      for (int64_t ky = 0; ky < kernel_height; ++ky) {
        const int64_t y = oy * stride + ky - pad;
        if (y < 0 || y >= height) continue;
        ggml_fp32_to_fp16_row(reinterpret_cast<const float*>(source + y * input->nb[1]), half.data(), width);
        ggml_fp16_to_fp32_row(half.data(), rows.data() + ky * width, width);
      }
      for (int64_t ox = 0; ox < out_width; ++ox) {
        double sum = 0;
        for (int64_t ky = 0; ky < kernel_height; ++ky) {
          const int64_t y = oy * stride + ky - pad;
          if (y < 0 || y >= height) continue;
          for (int64_t kx = 0; kx < kernel_width; ++kx) {
            const int64_t x = ox * stride + kx - pad;
            if (x < 0 || x >= width) continue;
            sum += static_cast<double>(kernel[ky * kernel_width + kx] * rows[ky * width + x]);
          }
        }
        out[oy * out_width + ox] = static_cast<float>(sum);
      }
    }
  }
}

// The values of a decoder pass's inputs besides its tokens, for count tokens at positions position, position + 1,
// ...: the positions, the same positions as 64-bit cache rows, and the mask over the cache rows each token sees.
struct StepInputs {
  std::vector<int32_t> positions;
  std::vector<int64_t> rows;
  std::vector<ggml_fp16_t> mask;

  StepInputs(int position, int count)
      : positions(count), mask(static_cast<size_t>(kContext) * count, ggml_fp32_to_fp16(-INFINITY)) {
    std::iota(positions.begin(), positions.end(), position);
    rows.assign(positions.begin(), positions.end());
    for (int q = 0; q < count; ++q) {
      std::fill_n(mask.begin() + static_cast<size_t>(q) * kContext, position + q + 1, ggml_fp32_to_fp16(0.f));
    }
  }
};

}  // namespace

// What the decoder reads besides its weights while it transcribes one chunk, placed in the model's memory buffer
// on the weights' backend. cross holds each layer's keys and values of the encoded audio, computed once with the
// encoder. self holds each layer's keys and values for every decoder position of every beam slot, one row per
// position and slot with every head's values, [head * kv heads, cache_rows(beams)], so a step computes them only for
// its new tokens.
struct DecoderMemory {
  std::unique_ptr<ggml_context, decltype(&ggml_free)> ctx{nullptr, ggml_free};
  std::array<std::array<Tensor*, 2>, kMaxDecoderLayers> cross{};
  std::array<std::array<Tensor*, 2>, kMaxDecoderLayers> self{};
  // Two one-token slots on the device: a queued pass writes its greedy token into one and the next pass reads it.
  std::array<Tensor*, 2> next{};
  // Hides the zero rows that pad the encoder frames in cross, one row of the mask per prompt token or beam
  // hypothesis. Null when cross is not padded.
  Tensor* padding_mask = nullptr;
};

// A decoder graph for a fixed number of new tokens. It is built and allocated once per chunk length and run
// for every step, so only its inputs change.
// A pass over one sequence (the prompt, or a greedy step) feeds count consecutive tokens. Their positions are also
// the cache rows their keys and values go to, and the mask covers the first kContext cache rows.
// A beam step feeds one token for each of beams hypotheses at the same position. rows holds the cache row of each
// new token, and kv_rows [kContext, beams] lists, for every position of each hypothesis, the cache row holding its
// keys and values. The mask [kContext, 1, 1, beams] hides the positions after the newest one.
struct DecoderPass {
  Graph build;
  Executor* run = nullptr;
  Tensor* tokens = nullptr;
  Tensor* positions = nullptr;
  Tensor* rows = nullptr;  // the cache rows, 64-bit row indices that ggml-cuda fuses into rope
  Tensor* mask = nullptr;
  Tensor* kv_rows = nullptr;
  // Set when the accelerator cannot attend through row lists: kv_rows as one list, [kContext * beams], to gather every
  // hypothesis's keys and values first.
  Tensor* gather = nullptr;
  Tensor* logits = nullptr;
  // The device slot this pass writes its greedy token into, when it feeds a queued pass.
  Tensor* next = nullptr;
  // Beam steps read back only each hypothesis's 2 * beams most likely tokens, [2 * beams, beams], with their logits
  // and probabilities.
  Tensor* top_tokens = nullptr;
  Tensor* top_logits = nullptr;
  Tensor* top_probs = nullptr;
};

// What one encoder pass computes: the decoder's memory, the timing heads' scores, or both.
enum class Pass { kText, kTextAndTiming, kTiming };

// The timing heads' outputs in a graph.
struct TimingTensors {
  Tensor* ctc = nullptr;        // [classes, frames] logits
  Tensor* log_total = nullptr;  // [1, frames]
  Tensor* boundary = nullptr;   // [2, spectrogram frames] logits
};

// Everything the device needs for chunks of one length and pass: the encoder graph, the decoder memory it fills
// and the decoder graphs that read it, built and allocated together. The next chunk or request of the
// same length and pass reuses them, so it builds and allocates nothing and its graphs keep the same nodes and
// buffers, which lets ggml-cuda replay them as captured CUDA graphs. Another length or pass rebuilds them in the
// same graph contexts. A timing-only pass has no decoder memory or decoder graphs.
struct LengthGraphs {
  int64_t mel_frames = 0;
  // The beam width the decoder memory and graphs were built for.
  int beams = 1;
  Pass pass = Pass::kText;
  Graph encoder;
  Tensor* audio = nullptr;
  // encode() uploads audio and positions before every run, because ggml-alloc can place later nodes in the
  // bytes of an input that no remaining node reads.
  Tensor* positions = nullptr;
  std::vector<int32_t> frame_indices;
  // Set unless the pass is kText.
  TimingTensors heads;
  DecoderMemory memory;
  DecoderPass prefill;
  // The second step is built only when steps are queued; the two then alternate.
  std::array<DecoderPass, 2> steps;
  // Built instead of the steps for a beam wider than one.
  DecoderPass beam_step;
};


class Transcriber::Model {
 public:
  Model(const std::filesystem::path& path, int threads, Backend accelerator, std::string_view checkpoint);
  std::string run(std::span<const float> pcm, std::string_view language, std::string_view mode, int beams,
                  const std::function<bool()>& cancelled, const std::function<void(std::string_view)>& progress,
                  TimingScores* timing);
  TimingScores score(std::span<const float> pcm, const std::function<bool()>& cancelled);
  const WordTimer& timer();

 private:
  Tensor* weight(const std::string& name, std::initializer_list<int64_t> shape, bool matrix = false) const;
  Tensor* vector_weight(const std::string& name, int64_t size) const;
  Tensor* half_weight(const std::string& name, std::initializer_list<int64_t> shape);
  Tensor* matmul(ggml_context* g, Tensor* weight, Tensor* x) const;
  void group_rows(const std::vector<std::string>& names, bool bias);
  Tensor* group(const std::string& name) const;
  Tensor* linear(ggml_context* g, Tensor* x, const std::string& name, int width, bool bias = false);
  std::vector<Tensor*> projections(ggml_context* g, Tensor* x, const std::vector<std::pair<std::string, int>>& parts,
                                   bool bias = false);
  Tensor* norm(ggml_context* g, Tensor* x, const std::string& name);
  Tensor* mlp(ggml_context* g, Tensor* x, const std::string& name, int width, bool bias);
  Tensor* split_heads(ggml_context* g, Tensor* projected, int head, const std::string& norm_name, Tensor* positions);
  Tensor* attention_projection(ggml_context* g, Tensor* projected, int head, const std::string& norm_name,
                               Tensor* positions);
  Tensor* attention(ggml_context* g, Tensor* x, const std::string& name,
                    int kv_heads, Tensor* positions, Tensor* mask, bool encoder,
                    const std::array<Tensor*, 2>& cached = {});
  Tensor* self_attention(ggml_context* g, Tensor* x, const std::string& name, DecoderPass& pass,
                         const std::array<Tensor*, 2>& cache);
  Tensor* self_cache(ggml_context* g, int beams = 1) const;
  std::array<Tensor*, 2> cross_keys_values(ggml_context* g, Tensor* encoded, int layer);
  Tensor* convolution(ggml_context* g, Tensor* x, const std::string& name);
  Tensor* spectrogram(ggml_context* g, Tensor* samples, int64_t frames);
  void prepare_spectrogram();
  Tensor* subsample(ggml_context* g, Tensor* x);
  Tensor* encoder(ggml_context* g, Tensor* audio, Tensor** positions, int depth, std::array<Tensor*, 2>* taps);
  Tensor* temporal_conv(ggml_context* g, Tensor* x, const std::string& name, int kernel, int dilation, int out);
  Tensor* pointwise(ggml_context* g, Tensor* x, const std::string& name, int out);
  TimingTensors timing_heads(ggml_context* g, Tensor* features, const std::array<Tensor*, 2>& taps);
  Tensor* decoder(ggml_context* g, DecoderPass& pass, const DecoderMemory& memory);
  void check_tensors();
  void convert_weights(std::span<const PackTensor> tensors);
  void load_timing_weights();
  void build_encoder(LengthGraphs& graphs, int64_t mel_frames, int beams, Pass pass);
  LengthGraphs& encode(std::span<const float> pcm, int beams, Pass pass, TimingScores* timing);
  void read_timing(const TimingTensors& heads, TimingScores& timing) const;
  void abort_with(const std::function<bool()>* cancelled);
  void decoder_pass(DecoderPass& pass, const DecoderMemory& memory, int count, Executor& run,
                    Tensor* input = nullptr, Tensor* next = nullptr);
  void beam_pass(DecoderPass& pass, const DecoderMemory& memory, int beams, Executor& run);
  void set_inputs(DecoderPass& pass, std::span<const int32_t> tokens, int position, int count);
  int greedy_token(DecoderPass& pass);
  int greedy_token(std::span<const float> scores) const;
  int predict(DecoderPass& pass, std::span<const int32_t> tokens, int position);
  std::string generate(LengthGraphs& graphs, std::vector<int32_t>& prompt, size_t start,
                       const std::function<bool()>& cancelled, const std::function<void(std::string_view)>& progress);
  std::vector<int32_t> beam_search(LengthGraphs& graphs, const std::vector<int32_t>& prompt,
                                   const std::function<bool()>& cancelled,
                                   const std::function<void(std::string_view)>& progress);
  std::string decode(const std::vector<int32_t>& ids, size_t start) const;

  Backend backend_{init_cpu_backend(), ggml_backend_free};
  SetAbortCallback set_abort_callback_ = nullptr;
  Backend accelerator_;
  // The whole graph runs on one CUDA or ROCm device, without the scheduler or CPU fallbacks.
  bool direct_cuda_ = false;
  int threads_ = 1;
  bool bf16_kernel_ = false;
  std::unique_ptr<ggml_context, decltype(&ggml_free)> weights_{nullptr, ggml_free};
  // Graph builds look up hundreds of weights by name; ggml_get_tensor scans the whole context for each.
  std::unordered_map<std::string_view, Tensor*> by_name_;
  // F32 copies of the BF16 vectors (norm weights, biases), converted once at load so graphs do not cast them.
  std::unordered_map<std::string_view, Tensor*> vectors_;
  // F16 copies of the BF16 convolution kernels, which im2col reads as F16. The graphs check_tensors builds
  // create them, so they exist before the weights are read.
  std::unordered_map<std::string_view, Tensor*> halves_;
  // Projections of the same input, the attention query, key and value and the feed-forward gate and up, are stored
  // as the rows of one matrix, in group_ctx_, so each group runs as one matrix product. The named weights and
  // their F32 biases are views of these rows. Keyed by the first name of each group.
  std::unordered_map<std::string_view, Tensor*> groups_;
  std::unique_ptr<ggml_context, decltype(&ggml_free)> group_ctx_{nullptr, ggml_free};
  // The open pack. Declared before the buffers because on the CPU and Metal the weights buffer is its mapping.
  std::unique_ptr<PackFile> pack_file_;
  std::vector<PackTensor> deferred_weights_;
  std::unique_ptr<ggml_backend_buffer, decltype(&ggml_backend_buffer_free)> timing_buffer_{
      nullptr, ggml_backend_buffer_free};
  std::unique_ptr<ggml_backend_buffer, decltype(&ggml_backend_buffer_free)> group_buffer_{
      nullptr, ggml_backend_buffer_free};
  std::unique_ptr<ggml_context, decltype(&ggml_free)> vector_ctx_{nullptr, ggml_free};
  std::unique_ptr<ggml_backend_buffer, decltype(&ggml_backend_buffer_free)> vector_buffer_{
      nullptr, ggml_backend_buffer_free};
  std::unique_ptr<ggml_backend_buffer, decltype(&ggml_backend_buffer_free)> buffer_{
      nullptr, ggml_backend_buffer_free};
  // Kept across chunks and requests: the decoder memory buffer, which grows to the longest chunk, and the executors
  // with their compute buffers.
  std::unique_ptr<ggml_backend_buffer, decltype(&ggml_backend_buffer_free)> memory_buffer_{
      nullptr, ggml_backend_buffer_free};
  Executor encoder_run_, prefill_run_, step_run_, queued_step_run_, beam_step_run_;
  // The graphs of the latest chunk length and beam width. Holding one at a time keeps the compute buffers at the size
  // of the largest chunk.
  std::unique_ptr<LengthGraphs> length_graphs_;
  // Whether decoder steps are queued on the accelerator one ahead of the host, with the device choosing each step's
  // token and the host checking it: for a device that shares memory with the host and has events.
  bool queue_steps_ = false;
  Tensor* stft_basis_ = nullptr;
  Tensor* mel_weights_ = nullptr;
  Json vocab_;
  std::vector<std::string> tokens_;
  std::vector<bool> special_;
  int encoder_width_ = 0;
  int encoder_layers_ = 0;
  int encoder_ffn_ = 0;
  int decoder_layers_ = 0;
  // The timing heads: the CTC head reads encoder block ctc_block_, the boundary head block boundary_block_.
  int ctc_block_ = 0;
  int boundary_block_ = 0;
  int ctc_classes_ = 0;
  int boundary_width_ = 0;
  int boundary_kernel_ = 0;
  std::vector<int> dilations_;
  // Tokenizers and processor settings for word timing, which is built on first use.
  std::array<std::string, 3> timing_sources_;
  std::unique_ptr<WordTimer> timer_;
};

Transcriber::Model::Model(const std::filesystem::path& path, int threads, Backend accelerator,
                          std::string_view checkpoint)
    : accelerator_(std::move(accelerator)), threads_(std::clamp(threads, 1, 64)) {
  if (!backend_) throw std::runtime_error("cannot initialize Cohere CPU backend. Install a matching ggml CPU module.");
  auto* registry = ggml_backend_dev_backend_reg(ggml_backend_get_device(backend_.get()));
  const auto set_threads = reinterpret_cast<ggml_backend_set_n_threads_t>(
      ggml_backend_reg_get_proc_address(registry, "ggml_backend_set_n_threads"));
  set_abort_callback_ = reinterpret_cast<SetAbortCallback>(
      ggml_backend_reg_get_proc_address(registry, "ggml_backend_set_abort_callback"));
  if (!set_threads || !set_abort_callback_) throw std::runtime_error("incompatible Cohere ggml CPU backend");
  set_threads(backend_.get(), threads_);
#ifdef MM_COHERE_CUDA
  // ggml's ROCm backend is its CUDA backend built with HIP, so this also holds on AMD GPUs.
  direct_cuda_ = accelerator_ && ggml_backend_is_cuda(accelerator_.get());
#endif
  auto* device = accelerator_ ? accelerator_.get() : backend_.get();
  // The first query of a device creates its context, about 0.1 s on CUDA, so it runs while the pack is checked.
  auto device_props = std::async(std::launch::async | std::launch::deferred, [device] {
    ggml_backend_dev_props props{};
    ggml_backend_dev_get_props(ggml_backend_get_device(device), &props);
    return props;
  });
  pack_file_ = std::make_unique<PackFile>(path);
  const auto read_pack = [](void* source, void* output, uint64_t offset, size_t length) {
    return static_cast<const PackFile*>(source)->read(offset, output, length);
  };
  ggml_context* tensors = nullptr;
  const std::unique_ptr<gguf_context, decltype(&gguf_free)> pack(
      gguf_init_from_callback(read_pack, pack_file_.get(), 1 << 20, pack_file_->size(), {true, &tensors}),
      gguf_free);
  weights_.reset(tensors);
  if (!pack || !weights_ || gguf_get_version(pack.get()) != 3 || gguf_get_alignment(pack.get()) != 32) {
    throw std::runtime_error("expected a converter v1 Cohere GGUF");
  }
  auto string_value = [&](const char* name) {
    const auto key = gguf_find_key(pack.get(), name);
    if (key < 0 || gguf_get_kv_type(pack.get(), key) != GGUF_TYPE_STRING) {
      throw std::runtime_error(std::string("missing Cohere GGUF metadata ") + name);
    }
    return std::string_view(gguf_get_val_str(pack.get(), key));
  };
  if (string_value("general.architecture") != "cohere_asr_v2" ||
      string_value("cohere_asr_v2.converter_version") != "1" ||
      string_value("cohere_asr_v2.source_sha256") != checkpoint) {
    throw std::runtime_error("unsupported Cohere GGUF architecture or checkpoint");
  }
  // The full and Nano checkpoints differ only in encoder size and decoder depth.
  const auto config = Json::parse(string_value("cohere_asr_v2.config"));
  const auto dimension = [](const Json& value, int maximum) {
    if (!value.is_number_integer() || value < 1 || value > maximum) {
      throw std::runtime_error("invalid Cohere model configuration");
    }
    return value.get<int>();
  };
  const auto& encoder_config = config.at("encoder_config");
  encoder_width_ = dimension(encoder_config.at("hidden_size"), 4096);
  encoder_layers_ = dimension(encoder_config.at("num_hidden_layers"), 128);
  encoder_ffn_ = dimension(encoder_config.at("intermediate_size"), 16384);
  decoder_layers_ = dimension(config.at("decoder_config").at("num_hidden_layers"), kMaxDecoderLayers);
  const auto& heads = config.at("alignment_head_config");
  ctc_block_ = dimension(heads.at("word_timestamp_layer"), encoder_layers_);
  boundary_block_ = dimension(heads.at("word_boundary_layer"), encoder_layers_);
  ctc_classes_ = dimension(heads.at("vocab_size"), 1 << 20);
  boundary_width_ = dimension(heads.at("hidden_size"), 4096);
  boundary_kernel_ = dimension(heads.at("kernel_size"), 31);
  for (const auto& dilation : heads.at("word_boundary_dilations")) dilations_.push_back(dimension(dilation, 1024));
  if (ctc_block_ >= encoder_layers_ || boundary_block_ >= encoder_layers_ || boundary_kernel_ % 2 == 0 ||
      dilations_.empty() || heads.value("hidden_act", std::string("gelu")) != "gelu") {
    throw std::runtime_error("invalid Cohere alignment head configuration");
  }
  // 51 shared tensors, 33 per encoder layer and 18 per decoder layer.
  if (encoder_width_ % 8 || gguf_get_n_tensors(pack.get()) != 51 + 33 * encoder_layers_ + 18 * decoder_layers_) {
    throw std::runtime_error("Cohere GGUF tensors do not match its configuration");
  }
  const auto start = gguf_get_data_offset(pack.get());
  const auto last = gguf_get_n_tensors(pack.get()) - 1;
  const auto tail = gguf_get_tensor_size(pack.get(), last);
  const auto file_size = pack_file_->size();
  const auto last_offset = gguf_get_tensor_offset(pack.get(), last);
  const auto padding = (32 - tail % 32) % 32;
  if (start > file_size || last_offset > file_size - start ||
      tail > file_size - start - last_offset || padding != file_size - start - last_offset - tail) {
    throw std::runtime_error("invalid Cohere GGUF payload length");
  }
  timing_sources_ = {std::string(string_value("tokenizer.huggingface.json")),
                     std::string(string_value("cohere_asr_v2.alignment_tokenizer")),
                     std::string(string_value("cohere_asr_v2.processor"))};
  const auto tokenizer = Json::parse(string_value("tokenizer.huggingface.json"));
  vocab_ = tokenizer.at("model").at("vocab");
  if (tokenizer.at("model").at("type") != "BPE" || !vocab_.is_object() || vocab_.size() != 16384) {
    throw std::runtime_error("incompatible Cohere tokenizer");
  }
  tokens_.resize(vocab_.size());
  special_.resize(vocab_.size());
  for (auto it = vocab_.begin(); it != vocab_.end(); ++it) {
    if (!it.value().is_number_integer() || it.value() < 0 || it.value() >= tokens_.size() ||
        it.key().empty() || !tokens_[it.value().get<size_t>()].empty()) {
      throw std::runtime_error("invalid Cohere tokenizer ID");
    }
    tokens_[it.value().get<size_t>()] = it.key();
  }
  for (const auto& entry : tokenizer.at("added_tokens")) {
    if (entry.at("special") == true) special_.at(entry.at("id").get<size_t>()) = true;
  }
  if (vocab_.at("<|endoftext|>") != 3 || vocab_.at("▁") != 13764) {
    throw std::runtime_error("invalid Cohere generation tokens");
  }
  for (int64_t i = 0; i <= last; ++i) {
    const auto type = gguf_get_tensor_type(pack.get(), i);
    if (type != GGML_TYPE_BF16 && !ggml_is_quantized(type)) {
      throw std::runtime_error("Cohere GGUF requires BF16 or ggml block-quantized tensors");
    }
  }
  auto* context = weights_.get();
  for (auto* tensor = ggml_get_first_tensor(context); tensor; tensor = ggml_get_next_tensor(context, tensor)) {
    by_name_.emplace(tensor->name, tensor);
  }
  vector_ctx_.reset(ggml_init({2 * ggml_tensor_overhead() * by_name_.size(), nullptr, true}));
  for (const auto& [name, tensor] : by_name_) {
    if (tensor->type != GGML_TYPE_BF16 || ggml_n_dims(tensor) != 1) continue;
    auto* copy = ggml_new_tensor_1d(vector_ctx_.get(), GGML_TYPE_F32, tensor->ne[0]);
    ggml_set_name(copy, tensor->name);
    vectors_.emplace(name, copy);
  }
  // The CPU backend multiplies BF16 weights with the runner's kernel where the build has one.
  bf16_kernel_ = !accelerator_ && has_bf16_matmul_kernel();
  const auto groups = static_cast<size_t>(3 * encoder_layers_ + 2 * decoder_layers_);
  group_ctx_.reset(ggml_init({2 * groups * ggml_tensor_overhead(), nullptr, true}));
  for (int layer = 0; layer < encoder_layers_; ++layer) {
    const auto name = "encoder.layers." + std::to_string(layer);
    for (const char* block : {".feed_forward1", ".feed_forward2"}) {
      group_rows({name + block + ".gate_proj", name + block + ".up_proj"}, true);
    }
    const auto attention = name + ".self_attn.linear_";
    group_rows({attention + "q", attention + "k", attention + "v"}, false);
  }
  for (int layer = 0; layer < decoder_layers_; ++layer) {
    const auto name = std::string(kDecoder) + "layers." + std::to_string(layer);
    group_rows({name + ".ffn.gate_proj", name + ".ffn.up_proj"}, false);
    const auto attention = name + ".self_attention.";
    group_rows({attention + "q_proj", attention + "k_proj", attention + "v_proj"}, false);
  }
  check_tensors();
  std::vector<PackTensor> placed;
  placed.reserve(by_name_.size());
  for (int64_t i = 0; i <= last; ++i) {
    placed.push_back({by_name_.at(gguf_get_tensor_name(pack.get(), i)), start + gguf_get_tensor_offset(pack.get(), i)});
  }
  std::sort(placed.begin(), placed.end(), [](const auto& a, const auto& b) { return a.offset < b.offset; });
  const auto props = device_props.get();
  if (direct_cuda_) prepare_spectrogram();
  // A device that can use host memory as its buffers shares the host's memory, so setting a pass's inputs and
  // reading its scores are plain copies that do not wait for the device's queue, and the host can do them while
  // another pass runs.
  if (accelerator_) queue_steps_ = props.caps.events && props.caps.buffer_from_host_ptr;
  // The groups are allocated first: placing the weights and allocating the vectors set their views into them.
  if (!groups_.empty()) {
    group_buffer_.reset(ggml_backend_alloc_ctx_tensors(group_ctx_.get(), device));
    if (!group_buffer_) throw std::runtime_error("cannot allocate Cohere weights");
    ggml_backend_buffer_set_usage(group_buffer_.get(), GGML_BACKEND_BUFFER_USAGE_WEIGHTS);
  }
  if (direct_cuda_ && !props.caps.buffer_from_host_ptr) {
    check_pack_ranges(*pack_file_, placed);
    const auto timing = std::stable_partition(placed.begin(), placed.end(), [](const PackTensor& entry) {
      return !std::string_view(entry.tensor->name).starts_with("aux_ctc.");
    });
    deferred_weights_.assign(timing, placed.end());
    placed.erase(timing, placed.end());
  }
  buffer_.reset(place_weights(*pack_file_, placed, deferred_weights_.empty() ? weights_.get() : nullptr, device));
  vector_buffer_.reset(ggml_backend_alloc_ctx_tensors(vector_ctx_.get(), device));
  if (!vector_buffer_) throw std::runtime_error("cannot allocate Cohere weights");
  ggml_backend_buffer_set_usage(buffer_.get(), GGML_BACKEND_BUFFER_USAGE_WEIGHTS);
  ggml_backend_buffer_set_usage(vector_buffer_.get(), GGML_BACKEND_BUFFER_USAGE_WEIGHTS);
  if (stft_basis_) {
    // Row k is bin k's windowed cosine, row kFft / 2 + 1 + k its windowed sine, so one product gives both parts.
    const auto hann = hann_window();
    constexpr int bins = kFft / 2 + 1;
    std::vector<float> basis(static_cast<size_t>(kWindow) * 2 * bins);
    for (int k = 0; k < bins; ++k) {
      for (int i = 0; i < kWindow; ++i) {
        const double phase = 2 * std::numbers::pi * static_cast<double>((static_cast<int64_t>(k) * i) % kFft) / kFft;
        basis[static_cast<size_t>(k) * kWindow + i] = static_cast<float>(hann[i] * std::cos(phase));
        basis[static_cast<size_t>(bins + k) * kWindow + i] = static_cast<float>(hann[i] * std::sin(phase));
      }
    }
    ggml_backend_tensor_set(stft_basis_, basis.data(), 0, basis.size() * sizeof(float));
  }
  convert_weights(placed);
}

void Transcriber::Model::convert_weights(std::span<const PackTensor> tensors) {
  // Read BF16 bytes from the pack because the weights may be on a device the host cannot read.
  std::vector<ggml_bf16_t> bf16;
  std::vector<float> converted;
  std::vector<ggml_fp16_t> half;
  for (const auto& [tensor, offset] : tensors) {
    const auto vector = vectors_.find(tensor->name);
    const auto kernel = halves_.find(tensor->name);
    const bool mel_filter = mel_weights_ && std::string_view(tensor->name) == "preprocessor.featurizer.fb";
    if (vector == vectors_.end() && kernel == halves_.end() && !mel_filter) continue;
    if (tensor->type != GGML_TYPE_BF16) {
      throw std::runtime_error(std::string("Cohere tensor is not BF16: ") + tensor->name);
    }
    const auto count = ggml_nelements(tensor);
    bf16.resize(count);
    converted.resize(count);
    if (pack_file_->read(offset, bf16.data(), ggml_nbytes(tensor)) != ggml_nbytes(tensor)) {
      throw std::runtime_error(std::string("cannot read Cohere tensor ") + tensor->name);
    }
    ggml_bf16_to_fp32_row(bf16.data(), converted.data(), count);
    if (mel_filter) ggml_backend_tensor_set(mel_weights_, converted.data(), 0, ggml_nbytes(mel_weights_));
    if (vector != vectors_.end()) {
      ggml_backend_tensor_set(vector->second, converted.data(), 0, ggml_nbytes(vector->second));
    }
    if (kernel != halves_.end()) {
      half.resize(count);
      ggml_fp32_to_fp16_row(converted.data(), half.data(), count);
      ggml_backend_tensor_set(kernel->second, half.data(), 0, ggml_nbytes(kernel->second));
    }
  }
}

void Transcriber::Model::load_timing_weights() {
  try {
    timing_buffer_.reset(place_weights(*pack_file_, deferred_weights_, nullptr, accelerator_.get()));
    ggml_backend_buffer_set_usage(timing_buffer_.get(), GGML_BACKEND_BUFFER_USAGE_WEIGHTS);
    convert_weights(deferred_weights_);
  } catch (const std::exception& error) {
    for (const auto& entry : deferred_weights_) {
      entry.tensor->data = nullptr;
      entry.tensor->buffer = nullptr;
    }
    timing_buffer_.reset();
    throw std::runtime_error(std::string("cannot load Cohere timing weights: ") + error.what());
  }
  deferred_weights_.clear();
}

Tensor* Transcriber::Model::weight(const std::string& name, std::initializer_list<int64_t> shape, bool matrix) const {
  const auto found = by_name_.find(name);
  if (found == by_name_.end()) throw std::runtime_error("missing Cohere tensor " + name);
  auto* tensor = found->second;
  size_t axis = 0;
  for (const auto dim : shape) {
    if (tensor->ne[axis++] != dim) throw std::runtime_error("invalid Cohere tensor shape " + name);
  }
  for (; axis < GGML_MAX_DIMS; ++axis) {
    if (tensor->ne[axis] != 1) throw std::runtime_error("invalid Cohere tensor rank " + name);
  }
  // ggml_mul_mat reads block-quantized weight matrices directly. Other weights are read or cast as BF16.
  if (tensor->type != GGML_TYPE_BF16 && !(matrix && ggml_is_quantized(tensor->type))) {
    throw std::runtime_error("unsupported Cohere tensor type " + name);
  }
  return tensor;
}

// The F32 copy of a BF16 vector weight, with the same exact values.
Tensor* Transcriber::Model::vector_weight(const std::string& name, int64_t size) const {
  weight(name, {size});
  return vectors_.at(name);
}

// The F16 copy of a BF16 convolution kernel. Converting BF16 to F16 rounds to nearest even, as the graph cast did.
Tensor* Transcriber::Model::half_weight(const std::string& name, std::initializer_list<int64_t> shape) {
  auto* tensor = weight(name, shape);
  if (const auto found = halves_.find(name); found != halves_.end()) return found->second;
  if (vector_buffer_) throw std::logic_error("Cohere F16 kernel requested after load: " + name);
  auto* copy = ggml_new_tensor(vector_ctx_.get(), GGML_TYPE_F16, GGML_MAX_DIMS, tensor->ne);
  ggml_set_name(copy, tensor->name);
  return halves_.emplace(tensor->name, copy).first->second;
}

Tensor* Transcriber::Model::matmul(ggml_context* g, Tensor* weight, Tensor* x) const {
  return bf16_kernel_ && weight->type == GGML_TYPE_BF16 ? bf16_matmul(g, weight, x) : ggml_mul_mat(g, weight, x);
}

// Makes the named weights, and their biases when bias is set, views of the consecutive rows of one new matrix, when
// they are all matrices of one type and input width. Otherwise each stays on its own.
void Transcriber::Model::group_rows(const std::vector<std::string>& names, bool bias) {
  std::vector<Tensor*> weights, biases;
  for (const auto& name : names) {
    const auto found = by_name_.find(name + ".weight");
    if (found == by_name_.end()) return;
    weights.push_back(found->second);
    if (bias) {
      const auto copy = vectors_.find(name + ".bias");
      if (copy == vectors_.end()) return;
      biases.push_back(copy->second);
    }
  }
  int64_t rows = 0;
  for (auto* tensor : weights) {
    if (tensor->type != weights[0]->type || tensor->ne[0] != weights[0]->ne[0] || ggml_n_dims(tensor) != 2) return;
    rows += tensor->ne[1];
  }
  const auto stack = [&](const std::vector<Tensor*>& parts, Tensor* whole) {
    size_t offset = 0;
    for (auto* part : parts) {
      part->view_src = whole;
      part->view_offs = offset;
      offset += ggml_nbytes(part);
    }
    groups_.emplace(parts[0]->name, whole);
  };
  stack(weights, ggml_new_tensor_2d(group_ctx_.get(), weights[0]->type, weights[0]->ne[0], rows));
  if (bias) stack(biases, ggml_new_tensor_1d(group_ctx_.get(), GGML_TYPE_F32, rows));
}

// The matrix or vector whose rows hold the group starting with the named weight or bias, or null.
Tensor* Transcriber::Model::group(const std::string& name) const {
  const auto found = groups_.find(name);
  return found == groups_.end() ? nullptr : found->second;
}

Tensor* Transcriber::Model::linear(ggml_context* g, Tensor* x, const std::string& name, int width, bool bias) {
  auto* y = matmul(g, weight(name + ".weight", {x->ne[0], width}, true), x);
  return bias ? ggml_add(g, y, vector_weight(name + ".bias", width)) : y;
}

// The projections of x by the named weights, of the given widths. A group runs as one matrix product and each
// projection is a view of its rows.
std::vector<Tensor*> Transcriber::Model::projections(ggml_context* g, Tensor* x,
                                                     const std::vector<std::pair<std::string, int>>& parts,
                                                     bool bias) {
  std::vector<Tensor*> outputs;
  auto* whole = group(parts[0].first + ".weight");
  if (!whole) {
    for (const auto& [name, width] : parts) outputs.push_back(linear(g, x, name, width, bias));
    return outputs;
  }
  int64_t rows = 0;
  for (const auto& [name, width] : parts) {
    weight(name + ".weight", {x->ne[0], width}, true);
    rows += width;
  }
  if (whole->ne[1] != rows) throw std::logic_error("Cohere projection group does not match its parts");
  auto* y = matmul(g, whole, x);
  if (bias) y = ggml_add(g, y, group(parts[0].first + ".bias"));
  size_t offset = 0;
  for (const auto& [name, width] : parts) {
    outputs.push_back(ggml_view_2d(g, y, width, y->ne[1], y->nb[1], offset));
    offset += width * y->nb[0];
  }
  return outputs;
}

Tensor* Transcriber::Model::norm(ggml_context* g, Tensor* x, const std::string& name) {
  return ggml_mul(g, ggml_rms_norm(g, x, kNormEps), vector_weight(name + ".weight", x->ne[0]));
}

Tensor* Transcriber::Model::mlp(ggml_context* g, Tensor* x, const std::string& name, int width, bool bias) {
  const auto gate_up = projections(g, x, {{name + ".gate_proj", width}, {name + ".up_proj", width}}, bias);
  // One kernel applies SiLU to the gate and multiplies by up. Its results can differ from the two separate ops in
  // the last bits, for example where a backend computes exp differently in each kernel.
  return linear(g, ggml_swiglu_split(g, gate_up[0], gate_up[1]), name + ".down_proj", static_cast<int>(x->ne[0]),
                bias);
}

// Splits a projection [heads * head, frames] into heads, normalises and rotates them when named, and returns them as
// [head, heads, frames].
Tensor* Transcriber::Model::split_heads(ggml_context* g, Tensor* projected, int head, const std::string& norm_name,
                                        Tensor* positions) {
  projected = ggml_view_3d(g, projected, head, projected->ne[0] / head, projected->ne[1], head * projected->nb[0],
                           projected->nb[1], 0);
  if (!norm_name.empty()) {
    projected = norm(g, projected, norm_name);
    if (positions) {
      projected = ggml_rope_ext(g, projected, positions, nullptr, head, GGML_ROPE_TYPE_NEOX, 0,
                               10000.f, 1.f, 0.f, 1.f, 0.f, 0.f);
    }
  }
  return projected;
}

// The same heads laid out per head, [head, frames, heads].
Tensor* Transcriber::Model::attention_projection(ggml_context* g, Tensor* projected, int head,
                                                     const std::string& norm_name, Tensor* positions) {
  // With one frame, as in a decoder step, the permuted heads are already contiguous and need no copy.
  auto* heads = ggml_permute(g, split_heads(g, projected, head, norm_name, positions), 0, 2, 1, 3);
  return ggml_is_contiguous(heads) ? heads : ggml_cont(g, heads);
}

Tensor* Transcriber::Model::attention(ggml_context* g, Tensor* x, const std::string& name,
                                     int kv_heads, Tensor* positions, Tensor* mask, bool encoder,
                                     const std::array<Tensor*, 2>& cached) {
  constexpr int heads = 8;
  const auto width = static_cast<int>(x->ne[0]);
  const int head = width / heads;
  const auto q_name = name + (encoder ? ".linear_q" : ".q_proj");
  Tensor* q = nullptr;
  Tensor* k = cached[0];
  Tensor* v = cached[1];
  if (k && v) {
    q = attention_projection(g, linear(g, x, q_name, width), head, name + ".q_norm", positions);
  } else {
    const auto rows = projections(g, x, {{q_name, width},
                                         {name + (encoder ? ".linear_k" : ".k_proj"), kv_heads * head},
                                         {name + (encoder ? ".linear_v" : ".v_proj"), kv_heads * head}});
    q = attention_projection(g, rows[0], head, name + ".q_norm", positions);
    k = attention_projection(g, rows[1], head, name + ".k_norm", positions);
    v = attention_projection(g, rows[2], head, "", nullptr);
  }
  const float scale = 1.f / std::sqrt(static_cast<float>(head));
  auto* y = ggml_flash_attn_ext(g, q, k, v, mask, scale, 0.f, 0.f);
  if (encoder && accelerator_ && !ggml_backend_supports_op(accelerator_.get(), y)) {
    // CUDA and Metal flash attention do not handle the encoder's 160-wide heads, which would otherwise run on the CPU.
    auto* scores = ggml_mul_mat(g, k, q);
    ggml_prec_set_acc(scores, GGML_PREC_F32);
    auto* probabilities = ggml_soft_max_ext(g, scores, nullptr, scale, 0.f);
    y = ggml_mul_mat(g, ggml_cont(g, ggml_transpose(g, v)), probabilities);
    ggml_prec_set_acc(y, GGML_PREC_F32);
    y = ggml_cont(g, ggml_permute(g, y, 0, 2, 1, 3));
  }
  y = ggml_reshape_2d(g, y, width, x->ne[1]);
  return linear(g, y, name + (encoder ? ".linear_out" : ".o_proj"), width, encoder);
}

// Decoder self-attention over the cache. The new tokens' keys and values are written to the cache rows
// at their positions, and each token attends to all kContext rows with the mask hiding later and
// unused rows, so the graph keeps the same shapes at every step. A cache row holds one position's keys or
// values for every head, so each token is stored with one row write, straight from the projection (on
// CUDA fused with the norm and the rotation), and attention reads the cache through a per-head view.
// Attention runs after the new rows are stored, because ggml_set_rows returns a view of the cache.
// A pass over one sequence reads the first kContext cache rows. In a beam step each hypothesis is a slice with one
// query, [head, 1, heads, beams], that reads its keys and values through its own list of cache rows.
Tensor* Transcriber::Model::self_attention(ggml_context* g, Tensor* x, const std::string& name, DecoderPass& pass,
                                          const std::array<Tensor*, 2>& cache) {
  constexpr int heads = 8;
  constexpr int kv_heads = 4;
  const auto width = static_cast<int>(x->ne[0]);
  const int head = width / heads;
  const auto count = x->ne[1];
  const auto parts = projections(g, x, {{name + ".q_proj", heads * head}, {name + ".k_proj", kv_heads * head},
                                        {name + ".v_proj", kv_heads * head}});
  const auto rows = pass.kv_rows ? cache[0]->ne[1] : kContext;
  auto store = [&](Tensor* cached, Tensor* split) {
    auto* flat = ggml_view_2d(g, split, head * kv_heads, count, split->nb[2], 0);
    return ggml_set_rows(g, cached, flat, pass.rows);
  };
  auto per_head = [&](Tensor* stored) {
    return ggml_view_3d(g, stored, head, rows, kv_heads, stored->nb[1], head * ggml_element_size(stored), 0);
  };
  const float scale = 1.f / std::sqrt(static_cast<float>(head));
  Tensor* y = nullptr;
  if (!pass.kv_rows) {
    auto* q = attention_projection(g, parts[0], head, name + ".q_norm", pass.positions);
    auto* keys = per_head(store(cache[0], split_heads(g, parts[1], head, name + ".k_norm", pass.positions)));
    auto* values = per_head(store(cache[1], split_heads(g, parts[2], head, "", nullptr)));
    y = ggml_flash_attn_ext(g, q, keys, values, pass.mask, scale, 0.f, 0.f);
  } else {
    auto* q = ggml_reshape_4d(g, split_heads(g, parts[0], head, name + ".q_norm", pass.positions), head, 1, heads,
                              count);
    auto* keys = store(cache[0], split_heads(g, parts[1], head, name + ".k_norm", pass.positions));
    auto* values = store(cache[1], split_heads(g, parts[2], head, "", nullptr));
    y = ggml_flash_attn_ext_rows(g, q, per_head(keys), per_head(values), pass.mask, pass.kv_rows, scale, 0.f, 0.f);
    if (accelerator_ && !ggml_backend_supports_op(accelerator_.get(), y)) {
      // The accelerator cannot read row lists, so each hypothesis's rows are copied out of the cache first,
      // [head, kContext, kv heads, beams], and attended as usual.
      if (!pass.gather) {
        pass.gather = ggml_new_tensor_1d(g, GGML_TYPE_I32, kContext * count);
        ggml_set_input(pass.gather);
      }
      const auto hypothesis_rows = [&](Tensor* stored) {
        auto* copied = ggml_get_rows(g, stored, pass.gather);
        return ggml_permute(g, ggml_reshape_4d(g, copied, head, kv_heads, kContext, count), 0, 2, 1, 3);
      };
      y = ggml_flash_attn_ext(g, q, hypothesis_rows(keys), hypothesis_rows(values), pass.mask, scale, 0.f, 0.f);
    }
  }
  y = ggml_reshape_2d(g, y, width, count);
  return linear(g, y, name + ".o_proj", width);
}

// One layer's self-attention keys or values for a beam of the given width: a row of every head's 128 values per cache
// row. Accelerators read a wider beam's cache through row lists, which Metal implements for F16 keys and values.
Tensor* Transcriber::Model::self_cache(ggml_context* g, int beams) const {
  const auto type = direct_cuda_ || (beams > 1 && accelerator_) ? GGML_TYPE_F16 : GGML_TYPE_F32;
  return ggml_new_tensor_2d(g, type, 128 * 4, cache_rows(beams));
}

std::array<Tensor*, 2> Transcriber::Model::cross_keys_values(ggml_context* g, Tensor* encoded, int layer) {
  const auto name = std::string(kDecoder) + "layers." + std::to_string(layer) + ".cross_attention";
  return {attention_projection(g, linear(g, encoded, name + ".k_proj", 1024), 128, name + ".k_norm", nullptr),
          attention_projection(g, linear(g, encoded, name + ".v_proj", 1024), 128, "", nullptr)};
}

void Transcriber::Model::prepare_spectrogram() {
  // Check the shared backend's support before replacing the CPU front end.
  if (weight("preprocessor.featurizer.fb", {kFft / 2 + 1, kBins})->type != GGML_TYPE_BF16) return;
  stft_basis_ = ggml_new_tensor_2d(vector_ctx_.get(), GGML_TYPE_F32, kWindow, 2 * (kFft / 2 + 1));
  mel_weights_ = ggml_new_tensor_2d(vector_ctx_.get(), GGML_TYPE_F32, kFft / 2 + 1, kBins);
  Graph probe;
  constexpr int frames = 64;
  auto* samples = ggml_new_tensor_1d(probe.ctx.get(), GGML_TYPE_F32, frames * kHop + kWindow);
  probe.add_output(spectrogram(probe.ctx.get(), samples, frames));
  for (int i = 0; i < ggml_graph_n_nodes(probe.graph); ++i) {
    if (!ggml_backend_supports_op(accelerator_.get(), ggml_graph_node(probe.graph, i))) {
      stft_basis_ = mel_weights_ = nullptr;
      return;
    }
  }
}

// The normalized log-mel features, [kBins, frames], of padded samples: frame f reads samples f * kHop to
// f * kHop + kWindow - 1. Each bin is normalized over the frames with its mean and sample standard deviation.
Tensor* Transcriber::Model::spectrogram(ggml_context* g, Tensor* samples, int64_t frames) {
  constexpr int bins = kFft / 2 + 1;
  auto* windows = ggml_cont(g, ggml_view_2d(g, samples, kWindow, frames, kHop * sizeof(float), 0));
  auto* parts = ggml_sqr(g, ggml_mul_mat(g, stft_basis_, windows));
  auto* power = ggml_add(g, ggml_view_2d(g, parts, bins, frames, parts->nb[1], 0),
                         ggml_view_2d(g, parts, bins, frames, parts->nb[1], bins * parts->nb[0]));
  auto* logs = ggml_log(g, ggml_scale_bias(g, ggml_mul_mat(g, mel_weights_, power), 1.f, 0x1p-24f));
  auto* by_bin = ggml_cont(g, ggml_transpose(g, logs));
  auto* centered = ggml_sub(g, by_bin, ggml_mean(g, by_bin));
  auto* variance = ggml_scale(g, ggml_sum_rows(g, ggml_sqr(g, centered)), 1.f / static_cast<float>(frames - 1));
  auto* normalized = ggml_div(g, centered, ggml_scale_bias(g, ggml_sqrt(g, variance), 1.f, 1e-5f));
  return ggml_cont(g, ggml_transpose(g, normalized));
}

Tensor* Transcriber::Model::subsample(ggml_context* g, Tensor* x) {
  constexpr int channels = 256;
  auto conv = [&](Tensor* input, int index, int kernel, int stride, bool depthwise) {
    const std::string name = "encoder.pre_encode.conv." + std::to_string(index);
    auto* w = half_weight(name + ".weight", {kernel, kernel, depthwise ? 1 : input->ne[2], channels});
    const int padding = kernel / 2;
    Tensor* y = nullptr;
    if (depthwise && !accelerator_ && stride == 2 && padding == 1) {
      Tensor* args[] = {input, w};
      y = ggml_custom_4d(g, GGML_TYPE_F32, (input->ne[0] - 1) / 2 + 1, (input->ne[1] - 1) / 2 + 1, channels, 1,
                         args, 2, strided_depthwise, GGML_N_TASKS_MAX, nullptr);
    } else if (depthwise) {
      // On the device a direct depthwise kernel replaces im2col plus a batched product of 3 x 3 patches.
      y = direct_cuda_ ? ggml_conv_2d_dw_direct(g, w, input, stride, stride, padding, padding, 1, 1)
                       : ggml_conv_2d_dw(g, w, input, stride, stride, padding, padding, 1, 1);
    } else {
      // ggml_conv_2d's product for one input already lies in [width, height, channels] order; ggml_conv_2d then
      // copies it only to move the batch axis of size 1.
      auto* columns = ggml_im2col(g, w, input, stride, stride, padding, padding, 1, 1, true, w->type);
      y = ggml_mul_mat(g, ggml_reshape_2d(g, columns, columns->ne[0], ggml_nelements(columns) / columns->ne[0]),
                       ggml_reshape_2d(g, w, w->ne[0] * w->ne[1] * w->ne[2], w->ne[3]));
      y = ggml_reshape_3d(g, y, columns->ne[1], columns->ne[2], w->ne[3]);
    }
    auto* b = vector_weight(name + ".bias", channels);
    return ggml_add_inplace(g, y, ggml_reshape_3d(g, b, 1, 1, channels));
  };
  // The bias and activation write over each product in place. The first product is the largest tensor in the
  // encoder (115 MB for a 35 s chunk); with a separate sum the allocator held it twice beside the next convolution's
  // columns, which set the size of the whole encoder buffer.
  x = ggml_silu_inplace(g, conv(x, 0, 3, 2, false));
  x = ggml_silu_inplace(g, conv(conv(x, 2, 3, 2, true), 3, 1, 1, false));
  x = ggml_silu_inplace(g, conv(conv(x, 5, 3, 2, true), 6, 1, 1, false));
  const auto frames = x->ne[1];
  x = ggml_cont(g, ggml_permute(g, x, 0, 2, 1, 3));
  return linear(g, ggml_reshape_2d(g, x, 16 * channels, frames), "encoder.pre_encode.out", encoder_width_, true);
}

Tensor* Transcriber::Model::convolution(ggml_context* g, Tensor* x, const std::string& name) {
  const int width = encoder_width_;
  const auto frames = x->ne[1];
  auto pointwise = [&](Tensor* input, int index, int out) {
    const auto prefix = name + ".pointwise_conv" + std::to_string(index);
    auto* w = weight(prefix + ".weight", {1, input->ne[0], out});
    auto* y = matmul(g, ggml_reshape_2d(g, w, input->ne[0], out), input);
    return ggml_add(g, y, vector_weight(prefix + ".bias", out));
  };
  x = pointwise(x, 1, 2 * width);
  auto* w = half_weight(name + ".depthwise_conv.weight", {9, 1, width});
  if (!accelerator_) {
    Tensor* args[] = {x, ggml_reshape_4d(g, w, 9, 1, 1, width)};
    x = ggml_custom_4d(g, GGML_TYPE_F32, width, frames, 1, 1, args, 2, gated_depthwise, GGML_N_TASKS_MAX, nullptr);
  } else {
    auto* a = ggml_view_2d(g, x, width, frames, x->nb[1], 0);
    auto* b = ggml_view_2d(g, x, width, frames, x->nb[1], width * x->nb[0]);
    x = ggml_mul(g, a, ggml_sigmoid(g, b));
    if (direct_cuda_) {
      // The direct depthwise kernel reads channel-interleaved data, so x stays [width, frames], viewed as
      // frames x 1 x width with the channel stride smallest; its output has the same layout. In that
      // layout the kernel also reads the weights tap-major, [9][width], so the kernel is transposed.
      auto* taps = ggml_cont(g, ggml_transpose(g, ggml_reshape_2d(g, w, 9, width)));
      auto* kernel = ggml_permute(g, ggml_reshape_4d(g, taps, width, 9, 1, 1), 3, 0, 1, 2);
      auto* view = ggml_permute(g, ggml_reshape_4d(g, x, width, frames, 1, 1), 2, 0, 1, 3);
      x = ggml_conv_2d_dw_direct(g, kernel, view, 1, 1, 4, 0, 1, 1);
      x = ggml_reshape_2d(g, ggml_permute(g, x, 1, 2, 0, 3), width, frames);
    } else {
      x = ggml_cont(g, ggml_transpose(g, x));
      auto* kernel = ggml_reshape_4d(g, w, 9, 1, 1, width);
      x = ggml_conv_2d_dw(g, kernel, ggml_reshape_4d(g, x, frames, 1, width, 1), 1, 1, 4, 0, 1, 1);
      x = ggml_cont(g, ggml_transpose(g, ggml_reshape_2d(g, x, frames, width)));
    }
  }
  auto channel = [&](const char* suffix) { return vector_weight(name + suffix, width); };
  x = ggml_add(g, x, channel(".depthwise_conv.bias"));
  x = ggml_sub(g, x, channel(".batch_norm.running_mean"));
  auto* variance = ggml_scale_bias(g, channel(".batch_norm.running_var"), 1.f, 1e-5f);
  x = ggml_div(g, x, ggml_sqrt(g, variance));
  x = ggml_add(g, ggml_mul(g, x, channel(".batch_norm.weight")), channel(".batch_norm.bias"));
  return pointwise(ggml_silu(g, x), 2, width);
}

// Runs the first `depth` encoder blocks; all of them end with the final norm and the decoder bridge. `taps`
// receives the outputs of the blocks the timing heads read.
Tensor* Transcriber::Model::encoder(ggml_context* g, Tensor* audio, Tensor** positions_out, int depth,
                                    std::array<Tensor*, 2>* taps) {
  auto* x = subsample(g, audio);
  auto* positions = *positions_out = ggml_new_tensor_1d(g, GGML_TYPE_I32, x->ne[1]);
  ggml_set_input(positions);
  for (int layer = 0; layer < depth; ++layer) {
    const auto name = "encoder.layers." + std::to_string(layer);
    auto feed_forward = [&](const char* suffix) {
      const auto block = std::string("feed_forward") + suffix;
      auto* ff = mlp(g, norm(g, x, name + ".norm_" + block), name + "." + block, encoder_ffn_, true);
      x = ggml_add(g, x, ggml_scale(g, ff, 0.5f));
    };
    feed_forward("1");
    auto* y = attention(g, norm(g, x, name + ".norm_self_att"), name + ".self_attn",
                        8, positions, nullptr, true);
    x = ggml_add(g, x, y);
    x = ggml_add(g, x, convolution(g, norm(g, x, name + ".norm_conv"), name + ".conv"));
    feed_forward("2");
    if (taps && layer == ctc_block_) (*taps)[0] = x;
    if (taps && layer == boundary_block_) (*taps)[1] = x;
  }
  if (depth < encoder_layers_) return x;
  x = norm(g, x, "encoder.final_norm");
  return linear(g, x, std::string(kDecoder) + "encoder_bridge", 1024);
}

// A convolution over time of x [channels, frames] with weight [kernel, channels, out] and same-length padding.
Tensor* Transcriber::Model::temporal_conv(ggml_context* g, Tensor* x, const std::string& name, int kernel,
                                          int dilation, int out) {
  auto* w = weight(name + ".weight", {kernel, x->ne[0], out});
  auto* rows = ggml_cont(g, ggml_transpose(g, x));
  auto* columns = ggml_im2col(g, w, rows, 1, 0, dilation * (kernel / 2), 0, dilation, 0, false, GGML_TYPE_F32);
  auto* y = matmul(g, ggml_reshape_2d(g, w, kernel * x->ne[0], out), columns);
  return ggml_add(g, y, vector_weight(name + ".bias", out));
}

// A kernel-size-one convolution of x [channels, frames].
Tensor* Transcriber::Model::pointwise(ggml_context* g, Tensor* x, const std::string& name, int out) {
  auto* w = weight(name + ".weight", {1, x->ne[0], out});
  auto* y = matmul(g, ggml_reshape_2d(g, w, x->ne[0], out), x);
  return ggml_add(g, y, vector_weight(name + ".bias", out));
}

// The checkpoint's two timing heads, with F32 activations. The CTC head labels each
// 80 ms encoder frame; the boundary head scores each 10 ms log-mel frame as a word start or end, from the
// projected states of its encoder block (one learned offset per spectrogram frame within an encoder frame) plus a
// convolution of the log-mel features, through dilated residual convolution blocks.
TimingTensors Transcriber::Model::timing_heads(ggml_context* g, Tensor* features, const std::array<Tensor*, 2>& taps) {
  TimingTensors out;
  const auto head = "aux_ctc.heads." + std::to_string(ctc_block_) + ".net.1";
  auto* w = weight(head + ".weight", {1, encoder_width_, ctc_classes_});
  out.ctc = matmul(g, ggml_reshape_2d(g, w, encoder_width_, ctc_classes_), taps[0]);
  out.ctc = ggml_add(g, out.ctc, vector_weight(head + ".bias", ctc_classes_));
  // log(sum(exp(logit))) per frame. The head's logits reach the thousands, so each frame is first shifted by its
  // largest logit (a max pool over the whole row) to keep exp finite.
  auto* top = ggml_pool_2d(g, out.ctc, GGML_OP_POOL_MAX, ctc_classes_, 1, ctc_classes_, 1, 0, 0);
  out.log_total = ggml_add(g, top, ggml_log(g, ggml_sum_rows(g, ggml_exp(g, ggml_sub(g, out.ctc, top)))));

  const std::string name = "aux_ctc.boundary_head.";
  const int width = boundary_width_;
  const auto frames = features->ne[1];
  const auto steps = taps[1]->ne[1];
  auto* x = linear(g, taps[1], name + "enc_proj", width, true);
  x = ggml_repeat_4d(g, ggml_reshape_3d(g, x, width, 1, steps), width, 8, steps, 1);
  x = ggml_add(g, x, ggml_cast(g, weight(name + "sub", {width, 8}), GGML_TYPE_F32));
  x = ggml_view_2d(g, ggml_reshape_2d(g, x, width, 8 * steps), width, frames, width * sizeof(float), 0);
  x = ggml_add(g, x, temporal_conv(g, features, name + "mel_proj", 5, 1, width));
  for (size_t block = 0; block < dilations_.size(); ++block) {
    const auto prefix = name + "blocks." + std::to_string(block);
    // GroupNorm with one group: over every channel and frame together.
    auto* y = ggml_reshape_2d(g, ggml_norm(g, ggml_reshape_1d(g, x, ggml_nelements(x)), 1e-5f), width, frames);
    y = ggml_add(g, ggml_mul(g, y, vector_weight(prefix + ".norm.weight", width)),
                 vector_weight(prefix + ".norm.bias", width));
    y = ggml_gelu_erf(g, temporal_conv(g, y, prefix + ".conv", boundary_kernel_, dilations_[block], width));
    x = ggml_add(g, x, pointwise(g, y, prefix + ".pw", width));
  }
  out.boundary = pointwise(g, x, name + "out", 2);
  return out;
}

// Builds the encoder graph of one pass for chunks of mel_frames frames in the graphs' kept context, and places it.
// kText and kTextAndTiming also build the decoder memory the encoder fills, for a beam of the given width. kTiming runs
// only the encoder blocks the timing heads read and has no decoder memory. Every pass but kText adds the heads' outputs
// to the graph.
void Transcriber::Model::build_encoder(LengthGraphs& graphs, int64_t mel_frames, int beams, Pass pass) {
  // Marked unbuilt until the rebuild completes.
  graphs.mel_frames = 0;
  graphs.pass = pass;
  graphs.encoder.clear();
  auto* g = graphs.encoder.ctx.get();
  graphs.audio = stft_basis_ ? ggml_new_tensor_1d(g, GGML_TYPE_F32, mel_frames * kHop + kWindow)
                              : ggml_new_tensor_2d(g, GGML_TYPE_F32, kBins, mel_frames);
  ggml_set_input(graphs.audio);
  auto* features = stft_basis_ ? spectrogram(g, graphs.audio, mel_frames) : graphs.audio;
  std::array<Tensor*, 2> taps{};
  // Forced alignment needs only the encoder blocks up to the last one the timing heads read.
  const int depth = pass == Pass::kTiming ? std::max(ctc_block_, boundary_block_) + 1 : encoder_layers_;
  auto* x = encoder(g, features, &graphs.positions, depth, pass == Pass::kText ? nullptr : &taps);
  const auto frames = x->ne[1];
  graphs.frame_indices.resize(frames);
  std::iota(graphs.frame_indices.begin(), graphs.frame_indices.end(), 0);
  graphs.heads = {};
  if (pass != Pass::kText) {
    graphs.heads = timing_heads(g, features, taps);
    for (auto* output : {graphs.heads.ctc, graphs.heads.log_total, graphs.heads.boundary}) {
      graphs.encoder.add_output(output);
    }
  }
  auto& memory = graphs.memory;
  memory = {};
  if (pass != Pass::kTiming) {
    memory.ctx.reset(ggml_init({(4 * decoder_layers_ + 3) * ggml_tensor_overhead(), nullptr, true}));
    if (!memory.ctx) throw std::runtime_error("cannot allocate Cohere decoder memory context");
    // CUDA flash attention converts F32 keys and values to F16 at every call, so on CUDA they are stored as F16,
    // the same values, converted once.
    const auto type = direct_cuda_ ? GGML_TYPE_F16 : GGML_TYPE_F32;
    auto* m = memory.ctx.get();
    // ggml-cuda's single-query attention kernel takes keys in blocks of 256 rows, so on CUDA and ROCm the
    // encoder frames are padded to whole blocks with zero rows that a mask hides.
    const auto padded = direct_cuda_ ? GGML_PAD(frames, 256) : frames;
    const int queries = std::max(kPromptTokens, beams);
    if (padded != frames) memory.padding_mask = ggml_new_tensor_2d(m, GGML_TYPE_F16, padded, queries);
    for (int layer = 0; layer < decoder_layers_; ++layer) {
      const auto cross = cross_keys_values(g, x, layer);
      auto& cache = memory.cross[layer];
      for (int i = 0; i < 2; ++i) {
        cache[i] = ggml_new_tensor_3d(m, type, cross[i]->ne[0], padded, cross[i]->ne[2]);
        auto* rows = ggml_view_3d(g, cache[i], cross[i]->ne[0], frames, cross[i]->ne[2], cache[i]->nb[1],
                                  cache[i]->nb[2], 0);
        graphs.encoder.add_output(ggml_cpy(g, cross[i], rows));
      }
      for (auto& rows : memory.self[layer]) rows = self_cache(m, beams);
    }
    if (queue_steps_) {
      for (auto& slot : memory.next) slot = ggml_new_tensor_1d(m, GGML_TYPE_I32, 1);
    }
    // The memory goes at the start of the model's buffer, which grows first when this chunk needs more.
    auto* buffer_type = ggml_backend_get_default_buffer_type(accelerator_ ? accelerator_.get() : backend_.get());
    const auto alignment = ggml_backend_buft_get_alignment(buffer_type);
    size_t size = 0;
    for (auto* tensor = ggml_get_first_tensor(m); tensor; tensor = ggml_get_next_tensor(m, tensor)) {
      size += GGML_PAD(ggml_backend_buft_get_alloc_size(buffer_type, tensor), alignment);
    }
    if (!memory_buffer_ || ggml_backend_buffer_get_size(memory_buffer_.get()) < size) {
      memory_buffer_.reset();
      memory_buffer_.reset(ggml_backend_buft_alloc_buffer(buffer_type, size));
      if (!memory_buffer_) throw std::runtime_error("cannot allocate Cohere decoder memory");
    }
    auto placement = ggml_tallocr_new(memory_buffer_.get());
    for (auto* tensor = ggml_get_first_tensor(m); tensor; tensor = ggml_get_next_tensor(m, tensor)) {
      if (ggml_tallocr_alloc(&placement, tensor) != GGML_STATUS_SUCCESS) {
        throw std::runtime_error("cannot place Cohere decoder memory");
      }
    }
    // Attention weights masked rows by zero, so unused cache rows must hold finite values. Rows left by an earlier
    // chunk of this length are finite too, so a reused cache needs no clearing.
    ggml_backend_buffer_clear(memory_buffer_.get(), 0);
    if (memory.padding_mask) {
      std::vector<ggml_fp16_t> mask(static_cast<size_t>(padded) * queries, ggml_fp32_to_fp16(-INFINITY));
      for (int q = 0; q < queries; ++q) {
        std::fill_n(mask.begin() + static_cast<size_t>(q) * padded, frames, ggml_fp32_to_fp16(0.f));
      }
      ggml_backend_tensor_set(memory.padding_mask, mask.data(), 0, mask.size() * sizeof(ggml_fp16_t));
    }
  }
  encoder_run_.prepare(graphs.encoder.graph, accelerator_.get(), backend_.get(), direct_cuda_);
}

// Runs the encoder of one pass on pcm and returns the graphs of its length, beam width and pass, with the decoder
// memory filled unless the pass is kTiming. A new length, width or pass builds them first, and its decoder graphs are
// built while the encoder runs. Every pass but kText copies the timing heads' scores into timing once the encoder has
// finished.
LengthGraphs& Transcriber::Model::encode(std::span<const float> pcm, int beams, Pass pass, TimingScores* timing) {
  // A failed timing-weight allocation must leave the cached text graph usable.
  if (pass != Pass::kText && !deferred_weights_.empty()) load_timing_weights();
  const auto mel_frames = static_cast<int64_t>(pcm.size()) / kHop;
  if (!length_graphs_) length_graphs_ = std::make_unique<LengthGraphs>();
  auto& graphs = *length_graphs_;
  const bool build = graphs.mel_frames != mel_frames || graphs.beams != beams || graphs.pass != pass;
  if (build) build_encoder(graphs, mel_frames, beams, pass);
  std::vector<float> input;
  if (stft_basis_) {
    input.resize(mel_frames * kHop + kWindow);
    preemphasize(pcm, std::span(input).subspan(kWindow / 2, pcm.size()));
  } else {
    const auto* filters = weight("preprocessor.featurizer.fb", {257, 128});
    std::vector<ggml_bf16_t> mel_filters(257 * 128);
    ggml_backend_tensor_get(filters, mel_filters.data(), 0, ggml_nbytes(filters));
    input = log_mel(pcm, mel_filters, threads_);
  }
  ggml_backend_tensor_set(graphs.audio, input.data(), 0, input.size() * sizeof(float));
  ggml_backend_tensor_set(graphs.positions, graphs.frame_indices.data(), 0,
                          graphs.frame_indices.size() * sizeof(int32_t));
  encoder_run_.start(graphs.encoder.graph);
  {
    struct Finish {
      Executor& run;
      ~Finish() { run.finish(); }
    } encoded{encoder_run_};
    // A timing-only pass has no decoder graphs.
    if (build && pass != Pass::kTiming) {
      const auto& memory = graphs.memory;
      if (beams > 1) {
        decoder_pass(graphs.prefill, memory, kPromptTokens, prefill_run_);
        beam_pass(graphs.beam_step, memory, beams, beam_step_run_);
      } else if (queue_steps_) {
        decoder_pass(graphs.prefill, memory, kPromptTokens, prefill_run_, nullptr, memory.next[0]);
        decoder_pass(graphs.steps[0], memory, 1, step_run_, memory.next[0], memory.next[1]);
        decoder_pass(graphs.steps[1], memory, 1, queued_step_run_, memory.next[1], memory.next[0]);
      } else {
        decoder_pass(graphs.prefill, memory, kPromptTokens, prefill_run_);
        decoder_pass(graphs.steps[0], memory, 1, step_run_);
      }
    }
    if (build) {
      graphs.mel_frames = mel_frames;
      graphs.beams = beams;
    }
  }
  if (timing) read_timing(graphs.heads, *timing);
  return graphs;
}

// Copies the timing heads' scores of a finished encoder run to the host.
void Transcriber::Model::read_timing(const TimingTensors& heads, TimingScores& timing) const {
  timing.frames = static_cast<int>(heads.ctc->ne[1]);
  timing.classes = ctc_classes_;
  timing.spectrogram_frames = static_cast<int>(heads.boundary->ne[1]);
  timing.ctc.resize(ggml_nelements(heads.ctc));
  timing.log_total.resize(timing.frames);
  timing.boundary.resize(ggml_nelements(heads.boundary));
  ggml_backend_tensor_get(heads.ctc, timing.ctc.data(), 0, ggml_nbytes(heads.ctc));
  ggml_backend_tensor_get(heads.log_total, timing.log_total.data(), 0, ggml_nbytes(heads.log_total));
  ggml_backend_tensor_get(heads.boundary, timing.boundary.data(), 0, ggml_nbytes(heads.boundary));
  for (const float total : timing.log_total) {
    if (!std::isfinite(total)) throw std::runtime_error("nonfinite Cohere CTC logits");
  }
}

// Logits for the next token: after the last token of one sequence, or after each hypothesis of a beam step.
// Cross-attention treats the hypotheses as tokens of one sequence, since they all read the same audio.
Tensor* Transcriber::Model::decoder(ggml_context* g, DecoderPass& pass, const DecoderMemory& memory) {
  auto* embedding = weight(kEmbedding, {1024, 16384});
  auto* input = pass.tokens;
  auto* x = ggml_cast(g, embed_tokens(g, embedding, input), GGML_TYPE_F32);
  // One row of the padding mask per new token.
  auto* padding_mask = memory.padding_mask;
  if (padding_mask) {
    padding_mask = ggml_view_2d(g, padding_mask, padding_mask->ne[0], input->ne[0], padding_mask->nb[1], 0);
  }
  for (int layer = 0; layer < decoder_layers_; ++layer) {
    const auto name = std::string(kDecoder) + "layers." + std::to_string(layer);
    x = ggml_add(g, x, self_attention(g, norm(g, x, name + ".self_norm"), name + ".self_attention",
                                      pass, memory.self[layer]));
    auto* y = attention(g, norm(g, x, name + ".cross_norm"), name + ".cross_attention",
                        8, nullptr, padding_mask, false, memory.cross[layer]);
    x = ggml_add(g, x, y);
    x = ggml_add(g, x, mlp(g, norm(g, x, name + ".ffn_norm"), name + ".ffn", 3072, false));
  }
  x = norm(g, x, std::string(kDecoder) + "final_norm");
  if (!pass.kv_rows) {
    const auto count = input->ne[0];
    x = ggml_view_2d(g, x, 1024, 1, x->nb[1], (count - 1) * x->nb[1]);
  }
  return ggml_cast(g, project_logits(g, embedding, ggml_cast(g, x, GGML_TYPE_BF16),
                                     bf16_kernel_ ? bf16_matmul : ggml_mul_mat), GGML_TYPE_F32);
}

// Builds the graphs from tensor metadata only, so a pack with a missing or misshapen tensor fails
// at load, before the weights are read.
void Transcriber::Model::check_tensors() {
  weight("preprocessor.featurizer.fb", {257, 128});
  // The full converter pack also carries tensors outside the buffered transcription graphs.
  weight("preprocessor.featurizer.window", {400});
  Graph encoder_graph;
  auto* e = encoder_graph.ctx.get();
  auto* audio = ggml_new_tensor_2d(e, GGML_TYPE_F32, kBins, 64);
  Tensor* positions = nullptr;
  std::array<Tensor*, 2> taps{};
  auto* encoded = encoder(e, audio, &positions, encoder_layers_, &taps);
  timing_heads(e, audio, taps);
  Graph decoder_graph;
  auto* g = decoder_graph.ctx.get();
  DecoderMemory memory;
  for (int layer = 0; layer < decoder_layers_; ++layer) {
    memory.cross[layer] = cross_keys_values(e, encoded, layer);
    for (auto& rows : memory.self[layer]) rows = self_cache(g);
  }
  DecoderPass pass;
  pass.tokens = ggml_new_tensor_1d(g, GGML_TYPE_I32, 2);
  pass.positions = ggml_new_tensor_1d(g, GGML_TYPE_I32, 2);
  pass.rows = ggml_new_tensor_1d(g, GGML_TYPE_I64, 2);
  pass.mask = ggml_new_tensor_2d(g, GGML_TYPE_F16, kContext, 2);
  decoder(g, pass, memory);
}

// A decoder pass reads its tokens from the host, or from the device slot input that the pass before it wrote. When
// next is set, the pass also writes its greedy token into that slot.
void Transcriber::Model::decoder_pass(DecoderPass& pass, const DecoderMemory& memory, int count, Executor& run,
                                      Tensor* input, Tensor* next) {
  pass.build.clear();
  pass.run = &run;
  pass.next = next;
  auto* g = pass.build.ctx.get();
  pass.tokens = input ? input : ggml_new_tensor_1d(g, GGML_TYPE_I32, count);
  pass.positions = ggml_new_tensor_1d(g, GGML_TYPE_I32, count);
  pass.rows = ggml_new_tensor_1d(g, GGML_TYPE_I64, count);
  pass.mask = ggml_new_tensor_2d(g, GGML_TYPE_F16, kContext, count);
  for (auto* tensor : {pass.positions, pass.rows, pass.mask}) ggml_set_input(tensor);
  if (!input) ggml_set_input(pass.tokens);
  pass.logits = decoder(g, pass, memory);
  pass.build.add_output(pass.logits);
  if (next) pass.build.add_output(ggml_cpy(g, ggml_argmax(g, pass.logits), next));
  run.prepare(pass.build.graph, accelerator_.get(), backend_.get(), direct_cuda_);
}

// A decoder step for a beam: one token for each of beams hypotheses. The device ranks each hypothesis's scores and
// returns only its 2 * beams most likely tokens, so the host never reads the whole vocabulary.
void Transcriber::Model::beam_pass(DecoderPass& pass, const DecoderMemory& memory, int beams, Executor& run) {
  pass.build.clear();
  pass.run = &run;
  pass.next = nullptr;
  pass.gather = nullptr;
  auto* g = pass.build.ctx.get();
  pass.tokens = ggml_new_tensor_1d(g, GGML_TYPE_I32, beams);
  pass.positions = ggml_new_tensor_1d(g, GGML_TYPE_I32, beams);
  pass.rows = ggml_new_tensor_1d(g, GGML_TYPE_I64, beams);
  pass.mask = ggml_new_tensor_4d(g, GGML_TYPE_F16, kContext, 1, 1, beams);
  pass.kv_rows = ggml_new_tensor_2d(g, GGML_TYPE_I32, kContext, beams);
  for (auto* tensor : {pass.tokens, pass.positions, pass.rows, pass.mask, pass.kv_rows}) ggml_set_input(tensor);
  pass.logits = decoder(g, pass, memory);
  const auto vocab = pass.logits->ne[0];
  pass.top_tokens = ggml_top_k(g, pass.logits, 2 * beams);
  const auto pick = [&](Tensor* scores) {
    return ggml_get_rows(g, ggml_reshape_3d(g, scores, 1, vocab, beams), pass.top_tokens);
  };
  pass.top_logits = pick(pass.logits);
  pass.top_probs = pick(ggml_soft_max(g, pass.logits));
  for (auto* tensor : {pass.top_tokens, pass.top_logits, pass.top_probs}) pass.build.add_output(tensor);
  run.prepare(pass.build.graph, accelerator_.get(), backend_.get(), direct_cuda_);
}

// Sets a pass's inputs for count tokens at positions position, position + 1, ...; tokens is empty when the pass
// reads them from the device.
void Transcriber::Model::set_inputs(DecoderPass& pass, std::span<const int32_t> tokens, int position, int count) {
  const StepInputs inputs(position, count);
  if (!tokens.empty()) ggml_backend_tensor_set(pass.tokens, tokens.data(), 0, tokens.size_bytes());
  ggml_backend_tensor_set(pass.positions, inputs.positions.data(), 0, inputs.positions.size() * sizeof(int32_t));
  ggml_backend_tensor_set(pass.rows, inputs.rows.data(), 0, inputs.rows.size() * sizeof(int64_t));
  ggml_backend_tensor_set(pass.mask, inputs.mask.data(), 0, inputs.mask.size() * sizeof(ggml_fp16_t));
}

// Runs the decoder on tokens at positions position, position + 1, ... and returns the greedy next token.
int Transcriber::Model::predict(DecoderPass& pass, std::span<const int32_t> tokens, int position) {
  const auto count = static_cast<int>(tokens.size());
  if (!direct_cuda_) {
    set_inputs(pass, tokens, position, count);
    pass.run->compute(pass.build.graph);
    return greedy_token(pass);
  }
  // One device stream runs the copies, the graph and the read back in order, so a step waits once, at the end.
  // The host vectors outlive the wait.
  const StepInputs inputs(position, count);
  std::vector<float> scores(tokens_.size());
  auto* device = accelerator_.get();
  ggml_backend_tensor_set_async(device, pass.tokens, tokens.data(), 0, tokens.size_bytes());
  ggml_backend_tensor_set_async(device, pass.positions, inputs.positions.data(), 0,
                                inputs.positions.size() * sizeof(int32_t));
  ggml_backend_tensor_set_async(device, pass.rows, inputs.rows.data(), 0, inputs.rows.size() * sizeof(int64_t));
  ggml_backend_tensor_set_async(device, pass.mask, inputs.mask.data(), 0, inputs.mask.size() * sizeof(ggml_fp16_t));
  pass.run->start(pass.build.graph);
  ggml_backend_tensor_get_async(device, pass.logits, scores.data(), 0, scores.size() * sizeof(float));
  ggml_backend_synchronize(device);
  return greedy_token(scores);
}

// The greedy token of a finished pass, the first of the highest scores, read on the host.
int Transcriber::Model::greedy_token(DecoderPass& pass) {
  std::vector<float> scores(tokens_.size());
  ggml_backend_tensor_get(pass.logits, scores.data(), 0, scores.size() * sizeof(float));
  return greedy_token(scores);
}

int Transcriber::Model::greedy_token(std::span<const float> scores) const {
  if (!std::all_of(scores.begin(), scores.end(), [](float score) { return std::isfinite(score); })) {
    throw std::runtime_error("nonfinite Cohere logits");
  }
  return static_cast<int>(std::max_element(scores.begin(), scores.end()) - scores.begin());
}

std::string Transcriber::Model::decode(const std::vector<int32_t>& ids, size_t start) const {
  std::string text;
  for (size_t i = start; i < ids.size(); ++i) {
    if (special_[ids[i]]) continue;
    const auto& token = tokens_[ids[i]];
    if (token.size() == 6 && token.starts_with("<0x") && token.back() == '>') {
      text += static_cast<char>(std::stoi(token.substr(3, 2), nullptr, 16));
    } else {
      text += token;
    }
  }
  constexpr std::string_view space = "▁";
  for (size_t i = text.find(space); i != std::string::npos; i = text.find(space, i + 1)) {
    text.replace(i, space.size(), 1, ' ');
  }
  if (!text.empty() && text.front() == ' ') text.erase(0, 1);
  return text;
}

namespace {

void check_chunk(std::span<const float> pcm) {
  if (pcm.size() < 2 * kHop || pcm.size() > kMaxSamples ||
      !std::all_of(pcm.begin(), pcm.end(), [](float sample) { return std::isfinite(sample); })) {
    throw std::invalid_argument("Cohere requires finite 16 kHz audio lasting 0.02 to 35 seconds");
  }
}

}  // namespace

// Lets the CPU backend stop a graph when the request is cancelled; null clears the callback.
void Transcriber::Model::abort_with(const std::function<bool()>* cancelled) {
  if (!cancelled) {
    set_abort_callback_(backend_.get(), nullptr, nullptr);
    return;
  }
  set_abort_callback_(
      backend_.get(),
      [](void* data) {
        const auto& callback = *static_cast<const std::function<bool()>*>(data);
        return callback && callback();
      },
      const_cast<std::function<bool()>*>(cancelled));
}

TimingScores Transcriber::Model::score(std::span<const float> pcm, const std::function<bool()>& cancelled) {
  check_chunk(pcm);
  struct ResetAbort {
    Model* model;
    ~ResetAbort() { model->abort_with(nullptr); }
  } reset{this};
  abort_with(&cancelled);
  TimingScores scores;
  try {
    encode(pcm, 1, Pass::kTiming, &scores);
  } catch (...) {
    // As in run(): a failed pass may leave the kept graphs part built, so the next request rebuilds them.
    if (length_graphs_) length_graphs_->mel_frames = 0;
    throw;
  }
  return scores;
}

const WordTimer& Transcriber::Model::timer() {
  if (!timer_) timer_ = std::make_unique<WordTimer>(timing_sources_[0], timing_sources_[1], timing_sources_[2]);
  return *timer_;
}

std::string Transcriber::Model::run(std::span<const float> pcm, std::string_view language, std::string_view mode,
                                    int beams, const std::function<bool()>& cancelled,
                                    const std::function<void(std::string_view)>& progress, TimingScores* timing) {
  if (beams < 1 || beams > kMaxBeams) throw std::invalid_argument("Cohere beam size must be 1 to 8");
  check_chunk(pcm);
  const std::string lang = language.empty() || language == "auto" ? "unklang" : std::string(language);
  const std::string transcript_mode = mode.empty() ? "verbatim" : std::string(mode);
  std::vector<int32_t> prompt;
  for (const auto& token : {std::string("▁"), std::string("<|startofcontext|>"),
                           std::string("<|startoftranscript|>"), std::string("<|pnc|>"),
                           "<|" + transcript_mode + "|>", "<|" + lang + "|>"}) {
    prompt.push_back(vocab_.at(token).get<int32_t>());
  }
  const size_t start = prompt.size();
  if (start != kPromptTokens) throw std::logic_error("unexpected Cohere prompt length");
  struct ResetAbort {
    Model* model;
    ~ResetAbort() { model->abort_with(nullptr); }
  } reset{this};
  abort_with(&cancelled);
  try {
    auto& graphs = encode(pcm, beams, timing ? Pass::kTextAndTiming : Pass::kText, timing);
    if (beams > 1) return decode(beam_search(graphs, prompt, cancelled, progress), 0);
    return generate(graphs, prompt, start, cancelled, progress);
  } catch (...) {
    // The kept graphs carry their decoder memory into the next run of the same length. A failed run may have
    // left unfinished or nonfinite rows there, so the next run rebuilds the graphs and clears that memory.
    if (length_graphs_) length_graphs_->mel_frames = 0;
    throw;
  }
}

// Greedy decoding of the transcript after the prompt. The prompt runs as one prefill pass. Each later step feeds
// only the newest token.
std::string Transcriber::Model::generate(LengthGraphs& graphs, std::vector<int32_t>& prompt, size_t start,
                                         const std::function<bool()>& cancelled,
                                         const std::function<void(std::string_view)>& progress) {
  const auto limit = [] {
    return std::runtime_error("Cohere transcription reached its token limit before end of transcript");
  };
  const auto check_cancelled = [&] {
    if (cancelled && cancelled()) throw std::runtime_error("Cohere transcription cancelled");
  };
  auto& prefill = graphs.prefill;
  auto& steps = graphs.steps;
  if (!queue_steps_ || !prefill_run_.direct() || !step_run_.direct() || !queued_step_run_.direct()) {
    while (prompt.size() < kContext) {
      check_cancelled();
      const auto position = static_cast<int>(prompt.size()) - 1;
      const auto token = prompt.size() == start ? predict(prefill, prompt, 0)
                                                : predict(steps[0], std::span(prompt).last(1), position);
      if (token == kEndOfText) return decode(prompt, start);
      prompt.push_back(token);
      if (progress) progress(decode(prompt, start));
    }
    throw limit();
  }
  // Each step is queued before the host waits for the pass before it, so the accelerator does not wait for the host
  // between steps. A pass writes its greedy token into the slot the queued step reads. The host still reads every
  // pass's scores and picks the token itself. Where the device broke a tie between equal scores differently, the
  // queued step runs again with the host's token, so the transcript is the one host-chosen tokens give.
  auto* backend = accelerator_.get();
  using Event = std::unique_ptr<ggml_backend_event, decltype(&ggml_backend_event_free)>;
  std::array<Event, 3> done{Event{ggml_backend_event_new(ggml_backend_get_device(backend)), ggml_backend_event_free},
                            Event{ggml_backend_event_new(ggml_backend_get_device(backend)), ggml_backend_event_free},
                            Event{ggml_backend_event_new(ggml_backend_get_device(backend)), ggml_backend_event_free}};
  for (const auto& event : done) {
    if (!event) throw std::runtime_error("cannot create Cohere accelerator event");
  }
  struct Drain {
    ggml_backend_t backend;
    ~Drain() { ggml_backend_synchronize(backend); }
  } drain{backend};
  // A backend records a failed command when it synchronizes and reports it at its next submission. The steps below
  // do not synchronize, so the end of a transcript waits for the device and submits an empty graph to report one.
  const std::unique_ptr<ggml_context, decltype(&ggml_free)> idle_ctx{
      ggml_init({ggml_graph_overhead_custom(1, false), nullptr, true}), ggml_free};
  if (!idle_ctx) throw std::runtime_error("Cohere graph context allocation failed");
  auto* idle = ggml_new_graph_custom(idle_ctx.get(), 1, false);
  const auto check_device = [&] {
    ggml_backend_synchronize(backend);
    if (ggml_backend_graph_compute_async(backend, idle) != GGML_STATUS_SUCCESS) {
      throw std::runtime_error("Cohere graph execution failed");
    }
  };
  set_inputs(prefill, prompt, 0, static_cast<int>(prompt.size()));
  prefill.run->start(prefill.build.graph);
  ggml_backend_event_record(done[2].get(), backend);
  DecoderPass* pending = &prefill;
  ggml_backend_event_t pending_done = done[2].get();
  for (int slot = 0;; slot ^= 1) {
    check_cancelled();
    // pending predicts the token at index prompt.size(); the queued step reads it at that position.
    const auto position = static_cast<int>(prompt.size());
    DecoderPass* queued = nullptr;
    if (position + 1 < kContext) {
      queued = &steps[slot];
      set_inputs(*queued, {}, position, 1);
      queued->run->start(queued->build.graph);
      ggml_backend_event_record(done[slot].get(), backend);
    }
    ggml_backend_event_synchronize(pending_done);
    const int32_t token = greedy_token(*pending);
    if (token == kEndOfText) {
      check_device();
      return decode(prompt, start);
    }
    prompt.push_back(token);
    if (!queued) {
      check_device();
      throw limit();
    }
    int32_t chosen = -1;
    ggml_backend_tensor_get(pending->next, &chosen, 0, sizeof(chosen));
    if (chosen != token) {
      ggml_backend_synchronize(backend);
      ggml_backend_tensor_set(pending->next, &token, 0, sizeof(token));
      // The pass may have reused the memory of its inputs, so they are set again.
      set_inputs(*queued, {}, position, 1);
      queued->run->start(queued->build.graph);
      ggml_backend_event_record(done[slot].get(), backend);
    }
    if (progress) progress(decode(prompt, start));
    pending = queued;
    pending_done = done[slot].get();
  }
}

// Beam search over the decoder, with the scoring and stopping rule of Transformers' default beam search, for the
// beam width the graphs were built for. Every step extends each of the beams best hypotheses, keeps the 2 * beams
// best extensions by summed log-probability, and moves those among the first beams ranks that end the transcript to
// the finished list, scored per generated token. It stops once no running hypothesis, scored at its current length,
// can beat the worst of beams finished ones, and returns the best finished hypothesis's tokens. At the context limit
// the running hypotheses are dropped, as greedy decoding fails there too: with none finished, the transcription fails.
std::vector<int32_t> Transcriber::Model::beam_search(LengthGraphs& graphs, const std::vector<int32_t>& prompt,
                                                     const std::function<bool()>& cancelled,
                                                     const std::function<void(std::string_view)>& progress) {
  struct Hypothesis {
    std::vector<int32_t> tokens;      // generated so far, without the prompt
    std::vector<int32_t> cache_rows;  // the cache row of each position the decoder has read
    double log_prob = 0;
  };
  struct Finished {
    std::vector<int32_t> tokens;
    double score;
  };
  struct Extension {
    double log_prob;
    int parent;
    int32_t token;
  };
  const int beams = graphs.beams;
  const auto vocab = static_cast<int>(tokens_.size());
  const int keep = 2 * beams;
  auto& prefill = graphs.prefill;
  auto& step = graphs.beam_step;
  // On CUDA and ROCm one device stream runs the copies, the graph and the read-back in order, so a pass waits once.
  auto* device = accelerator_.get();
  const auto put = [&](Tensor* tensor, const void* data, size_t bytes) {
    if (direct_cuda_) {
      ggml_backend_tensor_set_async(device, tensor, data, 0, bytes);
    } else {
      ggml_backend_tensor_set(tensor, data, 0, bytes);
    }
  };
  const auto get = [&](Tensor* tensor, void* data, size_t bytes) {
    if (direct_cuda_) {
      ggml_backend_tensor_get_async(device, tensor, data, 0, bytes);
    } else {
      ggml_backend_tensor_get(tensor, data, 0, bytes);
    }
  };
  const auto run = [&](DecoderPass& pass) {
    if (direct_cuda_) {
      pass.run->start(pass.build.graph);
    } else {
      pass.run->compute(pass.build.graph);
    }
  };
  const auto wait = [&] {
    if (direct_cuda_) ggml_backend_synchronize(device);
  };
  std::vector<Hypothesis> live(1);
  live[0].cache_rows.resize(kPromptTokens);
  std::iota(live[0].cache_rows.begin(), live[0].cache_rows.end(), 0);
  std::vector<Finished> finished;
  std::vector<Extension> extensions;

  // The prompt's scores come back whole, so its extensions are ranked here.
  {
    const StepInputs inputs(0, kPromptTokens);
    std::vector<float> scores(vocab);
    put(prefill.tokens, prompt.data(), prompt.size() * sizeof(int32_t));
    put(prefill.positions, inputs.positions.data(), inputs.positions.size() * sizeof(int32_t));
    put(prefill.rows, inputs.rows.data(), inputs.rows.size() * sizeof(int64_t));
    put(prefill.mask, inputs.mask.data(), inputs.mask.size() * sizeof(ggml_fp16_t));
    run(prefill);
    get(prefill.logits, scores.data(), scores.size() * sizeof(float));
    wait();
    if (!std::all_of(scores.begin(), scores.end(), [](float score) { return std::isfinite(score); })) {
      throw std::runtime_error("nonfinite Cohere logits");
    }
    const float top = *std::max_element(scores.begin(), scores.end());
    double sum = 0;
    for (const float logit : scores) sum += std::exp(static_cast<double>(logit) - top);
    const double log_sum = top + std::log(sum);
    std::vector<int32_t> order(vocab);
    std::iota(order.begin(), order.end(), 0);
    std::partial_sort(order.begin(), order.begin() + keep, order.end(), [&](int32_t a, int32_t b) {
      return scores[a] > scores[b] || (scores[a] == scores[b] && a < b);
    });
    for (int rank = 0; rank < keep; ++rank) extensions.push_back({scores[order[rank]] - log_sum, 0, order[rank]});
  }

  std::vector<int32_t> ids(beams), positions(beams), kv_rows(static_cast<size_t>(kContext) * beams);
  std::vector<int64_t> rows(beams);
  std::vector<int32_t> gather(step.gather ? kv_rows.size() : 0);
  std::vector<ggml_fp16_t> mask(kv_rows.size());
  std::vector<int32_t> top_tokens(static_cast<size_t>(keep) * beams);
  std::vector<float> top_logits(top_tokens.size()), top_probs(top_tokens.size());
  size_t reported = 0;
  for (int generated = 1;; ++generated) {
    // Each hypothesis contributes at most keep extensions, so the keep best overall are among them.
    std::sort(extensions.begin(), extensions.end(), [](const Extension& a, const Extension& b) {
      if (a.log_prob != b.log_prob) return a.log_prob > b.log_prob;
      return a.parent != b.parent ? a.parent < b.parent : a.token < b.token;
    });
    std::vector<Hypothesis> next;
    for (int rank = 0; rank < keep; ++rank) {
      const auto& extension = extensions[rank];
      const auto& parent = live[extension.parent];
      if (extension.token == kEndOfText) {
        // An end among the first beams ranks finishes a hypothesis. Later ranks only keep the beam full.
        if (rank < beams) finished.push_back({parent.tokens, extension.log_prob / std::pow(generated, kLengthPenalty)});
      } else if (static_cast<int>(next.size()) < beams) {
        auto& child = next.emplace_back(Hypothesis{parent.tokens, parent.cache_rows, extension.log_prob});
        child.tokens.push_back(extension.token);
      }
    }
    // A hypothesis has one end token among its keep extensions, so at least beams of them continue.
    if (static_cast<int>(next.size()) != beams) throw std::logic_error("Cohere beam lost a hypothesis");
    std::stable_sort(finished.begin(), finished.end(),
                     [](const Finished& a, const Finished& b) { return a.score > b.score; });
    if (static_cast<int>(finished.size()) > beams) finished.resize(beams);
    if (progress) {
      // The result is a finished hypothesis or extends a running one, so the tokens all of them share are final.
      const auto& first = next.front().tokens;
      size_t shared = first.size();
      const auto narrow = [&](const std::vector<int32_t>& tokens) {
        shared = std::mismatch(first.begin(), first.begin() + std::min(shared, tokens.size()), tokens.begin()).first -
                 first.begin();
      };
      for (const auto& hypothesis : next) narrow(hypothesis.tokens);
      for (const auto& candidate : finished) narrow(candidate.tokens);
      if (shared > reported) {
        reported = shared;
        progress(decode(std::vector<int32_t>(first.begin(), first.begin() + shared), 0));
      }
    }
    const int position = kPromptTokens + generated - 1;
    const bool settled = static_cast<int>(finished.size()) == beams &&
                         next.front().log_prob / std::pow(generated, kLengthPenalty) <= finished.back().score;
    if (settled || position + 1 >= kContext) break;
    if (cancelled && cancelled()) throw std::runtime_error("Cohere transcription cancelled");

    // Feed each hypothesis's newest token in its own slot. Its list of cache rows covers the shared prompt, the rows
    // its ancestors wrote and the row this step writes.
    std::fill(mask.begin(), mask.end(), ggml_fp32_to_fp16(-INFINITY));
    std::fill(kv_rows.begin(), kv_rows.end(), -1);
    for (int slot = 0; slot < beams; ++slot) {
      auto& hypothesis = next[slot];
      ids[slot] = hypothesis.tokens.back();
      positions[slot] = position;
      rows[slot] = cache_row(position, slot, beams);
      hypothesis.cache_rows.push_back(static_cast<int32_t>(rows[slot]));
      std::copy(hypothesis.cache_rows.begin(), hypothesis.cache_rows.end(), kv_rows.begin() + slot * kContext);
      std::fill_n(mask.begin() + slot * kContext, position + 1, ggml_fp32_to_fp16(0.f));
    }
    put(step.tokens, ids.data(), ids.size() * sizeof(int32_t));
    put(step.positions, positions.data(), positions.size() * sizeof(int32_t));
    put(step.rows, rows.data(), rows.size() * sizeof(int64_t));
    put(step.mask, mask.data(), mask.size() * sizeof(ggml_fp16_t));
    // The gathering graph reads the row lists as one list instead of kv_rows, which it leaves unallocated. It copies
    // every listed row, so padding points at row 0, which the mask hides.
    if (step.gather) {
      std::transform(kv_rows.begin(), kv_rows.end(), gather.begin(), [](int32_t row) { return std::max(0, row); });
      put(step.gather, gather.data(), gather.size() * sizeof(int32_t));
    } else {
      put(step.kv_rows, kv_rows.data(), kv_rows.size() * sizeof(int32_t));
    }
    live = std::move(next);
    run(step);
    get(step.top_tokens, top_tokens.data(), top_tokens.size() * sizeof(int32_t));
    get(step.top_logits, top_logits.data(), top_logits.size() * sizeof(float));
    get(step.top_probs, top_probs.data(), top_probs.size() * sizeof(float));
    wait();

    // log p = logit - log(sum of exp(logits)). The most likely token's probability is at least 1 / vocab, so its
    // logit and probability give that sum without underflow.
    extensions.clear();
    for (int parent = 0; parent < beams; ++parent) {
      const auto offset = static_cast<size_t>(parent) * keep;
      const auto best = std::max_element(top_logits.begin() + offset, top_logits.begin() + offset + keep) -
                        top_logits.begin();
      if (!std::isfinite(top_logits[best]) || !(top_probs[best] > 0)) throw std::runtime_error("nonfinite Cohere logits");
      const double log_sum = top_logits[best] - std::log(static_cast<double>(top_probs[best]));
      for (size_t i = offset; i < offset + keep; ++i) {
        if (!std::isfinite(top_logits[i]) || top_tokens[i] < 0 || top_tokens[i] >= vocab) {
          throw std::runtime_error("nonfinite Cohere logits");
        }
        extensions.push_back({live[parent].log_prob + (top_logits[i] - log_sum), parent, top_tokens[i]});
      }
    }
  }
  if (finished.empty()) throw std::runtime_error("Cohere transcription reached its token limit before end of transcript");
  return finished.front().tokens;
}

Transcriber::Transcriber(const std::filesystem::path& path, int threads, Backend accelerator,
                         std::string_view checkpoint)
    : model_(std::make_unique<Model>(path, threads, std::move(accelerator), checkpoint)) {}
Transcriber::~Transcriber() = default;

void Transcriber::validate_options(std::string_view lang, std::string_view mode) {
  if (!valid_language(lang)) {
    throw std::invalid_argument("unsupported Cohere language, use auto or a supported language code");
  }
  if (!mode.empty() && mode != "clean" && mode != "verbatim") {
    throw std::invalid_argument("unsupported Cohere transcript mode, use clean or verbatim");
  }
}

std::string Transcriber::run(std::span<const float> pcm, std::string_view language, std::string_view mode, int beams,
                             const std::function<bool()>& cancelled,
                             const std::function<void(std::string_view)>& progress, TimingScores* timing) {
  validate_options(language, mode);
  return model_->run(pcm, language, mode, beams, cancelled, progress, timing);
}

TimingScores Transcriber::score(std::span<const float> pcm, const std::function<bool()>& cancelled) {
  return model_->score(pcm, cancelled);
}

Alignment Transcriber::time_words(std::string_view text, std::string_view language, const TimingScores& chunk) {
  validate_options(language, "");
  return model_->timer().time(text, language, chunk);
}

std::unique_ptr<TextAligner> Transcriber::aligner(std::string_view text, std::string_view language, int chunks) {
  validate_options(language, "");
  return std::make_unique<TextAligner>(model_->timer(), text, language, chunks);
}

}  // namespace mm_cohere_asr

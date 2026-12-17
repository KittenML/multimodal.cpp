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
// A shared batch of chunks holds at most kMaxBatchSlots chunks and kBatchMemory bytes of decoder memory.
constexpr size_t kMaxBatchSlots = 32;
constexpr size_t kBatchMemory = size_t{1} << 30;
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
  std::unique_ptr<ggml_context, decltype(&ggml_free)> ctx{nullptr, ggml_free};
  ggml_cgraph* graph = nullptr;
  int capacity = 0;

  Graph() { clear(); }

  void add_output(Tensor* output) {
    ggml_set_output(output);
    ggml_build_forward_expand(graph, output);
  }

  // Empties the graph for a rebuild. The context keeps its memory, so a graph built again in the same order
  // has its nodes at the same addresses, and ggml-cuda, which keys captured CUDA graphs by the first node,
  // updates its capture instead of keeping a stale one.
  void clear(int required = kGraphSize) {
    if (required > capacity) {
      auto* resized = ggml_init({ggml_tensor_overhead() * (required + 128) +
                                    ggml_graph_overhead_custom(required, false), nullptr, true});
      if (!resized) throw std::runtime_error("Cohere graph context allocation failed");
      ctx.reset(resized);
      capacity = required;
    } else {
      ggml_reset(ctx.get());
    }
    graph = ggml_new_graph_custom(ctx.get(), capacity, false);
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
    const int capacity = ggml_graph_size(graph);
    if (!scheduler_ || capacity > scheduler_capacity_) {
      ggml_backend_t backends[] = {accelerator, cpu};
      scheduler_.reset(ggml_backend_sched_new(backends, nullptr, 2, capacity, false, true));
      if (!scheduler_) throw std::runtime_error("Cohere scheduler allocation failed");
      scheduler_capacity_ = capacity;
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
  int scheduler_capacity_ = 0;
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

// Frames are independent, so threads split them. Each frame is computed exactly as on one thread.
std::vector<float> log_mel(std::span<const float> pcm, std::span<const ggml_bf16_t> mel, int threads) {
  constexpr int window_size = 400;
  const int frames = static_cast<int>(pcm.size()) / kHop;
  std::array<float, window_size> hann{};
  for (int i = 0; i < window_size; ++i) {
    hann[i] = 0.5f - 0.5f * std::cos(2.f * std::numbers::pi_v<float> * i / (window_size - 1));
  }
  // Match the publisher's noise magnitude and length-based seed with the standard library RNG.
  std::mt19937 rng(static_cast<uint32_t>(pcm.size()));
  std::normal_distribution<float> gaussian;
  std::vector<float> samples(pcm.size());
  float previous = 0;
  for (size_t i = 0; i < pcm.size(); ++i) {
    const float sample = pcm[i] + 1e-5f * gaussian(rng);
    samples[i] = sample - 0.97f * previous;
    previous = sample;
  }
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

// Self-attention cache rows for a beam of the given width over one chunk. The prompt rows come first and every
// hypothesis shares them. Each later position has one row per beam slot, so a step stores its new keys and values
// without moving any earlier row, and hypotheses that share a prefix share its rows.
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

// The values of a decoder pass's inputs besides its tokens, for count tokens per chunk in the chunks of slots first,
// first + 1, ..., whose tokens sit at positions starts[i], starts[i] + 1, ...: each token's position, its cache row,
// which is its slot's first row plus its position, and the mask over its chunk's cache rows that each token sees,
// [kContext, count, 1, chunks]. Chunks of a shared batch stand at different positions.
struct StepInputs {
  std::vector<int32_t> positions;
  std::vector<int64_t> rows;
  std::vector<ggml_fp16_t> mask;

  StepInputs(std::span<const int> starts, int count, int first, bool separate_positions)
      : mask(static_cast<size_t>(kContext) * count * (separate_positions ? starts.size() : 1),
             ggml_fp32_to_fp16(-INFINITY)) {
    for (size_t chunk = 0; chunk < starts.size(); ++chunk) {
      for (int q = 0; q < count; ++q) {
        const int position = starts[chunk] + q;
        positions.push_back(position);
        rows.push_back((first + static_cast<int64_t>(chunk)) * kContext + position);
        if (separate_positions || chunk == 0) {
          std::fill_n(mask.begin() + (chunk * count + q) * kContext, position + 1, ggml_fp32_to_fp16(0.f));
        }
      }
    }
  }

  // Every chunk starts at the same position.
  StepInputs(int position, int count, int first, int chunks)
      : StepInputs(std::vector<int>(static_cast<size_t>(chunks), position), count, first, false) {}
};

// The encoder frames of mel_frames log-mel frames: each of the subsampling's three 3 x 3 convolutions of stride 2
// and padding 1 halves the frames, rounding up.
int64_t encoder_frames(int64_t mel_frames) {
  for (int i = 0; i < 3; ++i) mel_frames = (mel_frames - 1) / 2 + 1;
  return mel_frames;
}

// Heads [head, heads, count * chunks] of count tokens per chunk, chunk after chunk, laid out as attention takes
// them, [head, count, heads, chunks].
Tensor* chunk_heads(ggml_context* g, Tensor* heads, int chunks) {
  const auto count = heads->ne[2] / chunks;
  auto* split = ggml_permute(g, ggml_reshape_4d(g, heads, heads->ne[0], heads->ne[1], count, chunks), 0, 2, 1, 3);
  // With one token per chunk, as in a decoder step, the permuted heads are already contiguous and need no copy.
  return ggml_is_contiguous(split) ? split : ggml_cont(g, split);
}

// Concatenates adjacent groups of frames in pairs to keep the copy depth logarithmic.
Tensor* join_frames(ggml_context* g, std::vector<Tensor*> parts) {
  while (parts.size() > 1) {
    size_t next = 0;
    for (size_t i = 0; i + 1 < parts.size(); i += 2) parts[next++] = ggml_concat(g, parts[i], parts[i + 1], 1);
    if (parts.size() % 2) parts[next++] = parts.back();
    parts.resize(next);
  }
  return parts.front();
}

// Keeps each projection's matrix dimensions independent of the request count.
template <class Project>
Tensor* project_chunks(ggml_context* g, Tensor* x, int64_t columns, const Project& project, bool grouped = false) {
  if (columns == 0 || (!grouped && x->ne[1] == columns)) return project(x);
  if (grouped) {
    const auto padded_columns = (x->ne[1] + columns - 1) / columns * columns;
    auto* input = x;
    if (padded_columns != x->ne[1]) input = ggml_pad(g, x, 0, padded_columns - x->ne[1], 0, 0);
    else if (!ggml_is_contiguous(input)) input = ggml_cont(g, input);
    auto* grouped_input = ggml_reshape_3d(g, input, x->ne[0], columns, padded_columns / columns);
    auto* out = project(grouped_input);
    auto* flat = ggml_reshape_2d(g, out, out->ne[0], padded_columns);
    return ggml_view_2d(g, flat, flat->ne[0], x->ne[1], flat->nb[1], 0);
  }
  std::vector<Tensor*> parts;
  for (int64_t first = 0; first < x->ne[1]; first += columns) {
    auto* part = ggml_view_2d(g, x, x->ne[0], columns, x->nb[1], first * x->nb[1]);
    parts.push_back(project(part));
  }
  return join_frames(g, std::move(parts));
}

Tensor* attention_chunk(ggml_context* g, Tensor* batch, int64_t slot, int64_t frames) {
  if (!batch) return nullptr;
  return ggml_view_3d(g, batch, batch->ne[0], frames, batch->ne[2], batch->nb[1], batch->nb[2],
                      (batch->ne[3] == 1 ? 0 : slot) * batch->nb[3]);
}

// Attention kernels can change the reduction when the total number of queries changes, even if each slot has
// the same queries and keys. Give every slot a separate operation in the same scheduled graph.
Tensor* attend_chunks(ggml_context* g, Tensor* q, Tensor* k, Tensor* v, Tensor* mask, float scale,
                       std::span<const int64_t> kv_widths = {}) {
  if (q->ne[3] == 1 && (kv_widths.empty() || kv_widths.front() == k->ne[1])) {
    return ggml_reshape_2d(g, ggml_flash_attn_ext(g, q, k, v, mask, scale, 0.f, 0.f),
                          q->ne[0] * q->ne[2], q->ne[1]);
  }
  std::vector<Tensor*> parts;
  for (int64_t slot = 0; slot < q->ne[3]; ++slot) {
    const auto frames = kv_widths.empty() ? k->ne[1] : kv_widths[slot];
    auto* rows = mask ? attention_chunk(g, mask, slot, mask->ne[1]) : nullptr;
    if (rows && frames != rows->ne[0]) {
      rows = ggml_cont(g, ggml_view_2d(g, rows, frames, rows->ne[1], rows->nb[1], 0));
    }
    auto* out = ggml_flash_attn_ext(g, attention_chunk(g, q, slot, q->ne[1]), attention_chunk(g, k, slot, frames),
                                   attention_chunk(g, v, slot, frames), rows, scale, 0.f, 0.f);
    parts.push_back(ggml_reshape_2d(g, out, q->ne[0] * q->ne[2], q->ne[1]));
  }
  return join_frames(g, std::move(parts));
}

// An encoder or decoder pass sets its projection width while it builds the graph.
struct ProjectionColumns {
  ProjectionColumns(int64_t& columns, int64_t value) : columns(columns), previous(columns) { columns = value; }
  ~ProjectionColumns() { columns = previous; }
  int64_t& columns;
  int64_t previous;
};

}  // namespace

// What the decoder reads besides its weights while it transcribes a group of chunks, placed in the model's memory
// buffer on the weights' backend, one slot per chunk. cross holds each layer's keys and values of the encoded audio,
// computed once with the encoder: rows of 128 values, slot after slot, head after head, frames rows per head. self
// holds each layer's keys and values for every decoder position: kContext rows per slot, one per position with every
// head's values, so a step computes them only for its new tokens. A beam search over one chunk has one slot and lays
// its self rows out as cache_rows describes.
struct DecoderMemory {
  std::unique_ptr<ggml_context, decltype(&ggml_free)> ctx{nullptr, ggml_free};
  int64_t frames = 0;  // cross rows per head and slot; 0 until the memory is placed
  int slots = 0;
  int beams = 1;  // the beam width of a beam search, 1 for greedy decoding
  // Whether a chunk can have fewer encoder frames than frames, so a mask hides its other rows.
  bool masked = false;
  std::array<std::array<Tensor*, 2>, kMaxDecoderLayers> cross{};
  std::array<std::array<Tensor*, 2>, kMaxDecoderLayers> self{};
  // Two slots of one token per chunk on the device: a queued pass writes its greedy tokens into one and the next
  // pass reads them.
  std::array<Tensor*, 2> next{};
  // Hide each slot's cross rows past its chunk's encoder frames: [frames, tokens, 1, slots] for the prompt's
  // tokens or a beam step's hypotheses, whichever are more, and for one token. Null unless masked.
  std::array<Tensor*, 2> cross_mask{};
};

// A decoder graph for count new tokens in each of the chunks in slots first to first + chunks - 1. It is built and
// allocated once and run for every step, so only its inputs change: the token IDs, their positions, their cache
// rows and the mask over the cache rows each token may attend to.
// A beam step feeds one token for each of count hypotheses of one chunk at the same position. rows holds the cache row
// of each new token, and kv_rows [kContext, count] lists, for every position of each hypothesis, the cache row holding
// its keys and values. The mask [kContext, 1, 1, count] hides the positions after the newest one.
struct DecoderPass {
  Graph build;
  Executor* run = nullptr;
  int first = 0;
  int chunks = 0;  // 0 until built
  int count = 0;
  bool separate_positions = false;
  std::vector<int64_t> cross_widths;
  Tensor* tokens = nullptr;
  Tensor* positions = nullptr;
  Tensor* rows = nullptr;  // the cache rows, 64-bit as ggml-cuda fuses them into rope
  Tensor* mask = nullptr;
  Tensor* logits = nullptr;  // [vocabulary, chunks], or [vocabulary, count] for a beam step
  // The device slot this pass writes its greedy tokens into, when it feeds a queued pass.
  Tensor* next = nullptr;
  Tensor* kv_rows = nullptr;
  // Set when the accelerator cannot attend through row lists: kv_rows as one list, [kContext * count], to gather every
  // hypothesis's keys and values first.
  Tensor* gather = nullptr;
  // Beam steps read back only each hypothesis's 2 * count most likely tokens, [2 * count, count], with their logits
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

// The encoder graph for chunks of one length and pass. It writes a chunk's cross keys and values to the decoder memory
// rows its rows input names, so every chunk of that length in any slot reuses it.
struct EncoderGraph {
  std::vector<int64_t> mel_frames;  // empty until built
  Pass pass = Pass::kText;
  Graph build;
  std::vector<Tensor*> audio;
  // encode() uploads every input before every run, because ggml-alloc can place later nodes in the bytes of an
  // input that no remaining node reads.
  Tensor* positions = nullptr;
  Tensor* rows = nullptr;  // null for a timing-only pass, which writes no decoder memory
  std::vector<int32_t> frame_indices;
  // Set unless the pass is kText.
  TimingTensors heads;
};

// The decoder memory of one group shape, its slots and their cross rows, and the graphs that read or write it, built
// and allocated together. The next group of that shape, such as the next request of the same length, reuses them,
// so it builds and allocates nothing and its graphs keep the same nodes and buffers, which lets ggml-cuda replay them
// as captured CUDA graphs. Another shape rebuilds them in the same graph contexts.
struct GroupGraphs {
  DecoderMemory memory;
  std::vector<int64_t> cross_widths;
  EncoderGraph encoder;
  DecoderPass first;  // the first chunk's prompt, alone, so its text starts before the other chunks are encoded
  DecoderPass rest;   // the other chunks' prompts
  // The second step is built only when steps are queued; the two then alternate.
  std::array<DecoderPass, 2> steps;
  // A beam search's step, built instead of the steps when the memory is laid out for a beam.
  DecoderPass beam_step;
};

// A queued decode can hand its live slots and token histories to the shared batch at a step boundary.
using PauseDecode = std::function<bool(std::span<const int>, std::vector<std::vector<int32_t>>&)>;

class Transcriber::Model {
 public:
  Model(const std::filesystem::path& path, int threads, Backend accelerator, std::string_view checkpoint);
  std::vector<std::string> run_chunks(std::span<const std::span<const float>> chunks, std::string_view language,
                                      std::string_view mode, const std::function<bool()>& cancelled,
                                      const Transcriber::ChunkText& text, bool partial,
                                      TimingScores* timing = nullptr);
  std::string run_beam(std::span<const float> pcm, std::string_view language, std::string_view mode, int beams,
                       const std::function<bool()>& cancelled, const std::function<void(std::string_view)>& progress,
                       TimingScores* timing);
  TimingScores score(std::span<const float> pcm, const std::function<bool()>& cancelled);
  const WordTimer& timer();
  void run_batch(Transcriber::BatchFeed& feed);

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
  Tensor* attention(ggml_context* g, Tensor* x, const std::string& name, Tensor* positions,
                    std::span<const int64_t> lengths);
  Tensor* self_attention(ggml_context* g, Tensor* x, const std::string& name, DecoderPass& pass, int chunks,
                         const std::array<Tensor*, 2>& cache);
  Tensor* cross_attention(ggml_context* g, Tensor* x, const std::string& name, Tensor* mask,
                          const std::array<Tensor*, 2>& memory, int64_t frames, int first, int chunks,
                          std::span<const int64_t> kv_widths);
  Tensor* self_cache(ggml_context* g, int64_t rows) const;
  std::array<Tensor*, 2> cross_keys_values(ggml_context* g, Tensor* encoded, int layer);
  Tensor* convolution(ggml_context* g, Tensor* x, const std::string& name, std::span<const int64_t> lengths);
  Tensor* depthwise(ggml_context* g, Tensor* x, Tensor* w);
  Tensor* subsample(ggml_context* g, Tensor* x);
  Tensor* subsample_convolutions(ggml_context* g, Tensor* x);
  Tensor* encoder(ggml_context* g, std::span<Tensor* const> audio, Tensor** positions, int depth,
                  std::array<Tensor*, 2>* taps);
  Tensor* temporal_conv(ggml_context* g, Tensor* x, const std::string& name, int kernel, int dilation, int out);
  Tensor* pointwise(ggml_context* g, Tensor* x, const std::string& name, int out);
  TimingTensors timing_heads(ggml_context* g, Tensor* features, const std::array<Tensor*, 2>& taps);
  void encode_batch(std::span<const std::vector<float>> features, std::span<const int> slots,
                    const std::function<void()>& while_running);
  void set_encoder_rows(std::span<const int> slots);
  Tensor* decoder(ggml_context* g, DecoderPass& pass, int chunks, const DecoderMemory& memory);
  void check_tensors();
  void place_memory(int64_t frames, int slots, bool masked, int beams = 1);
  void place_chunks(std::span<const int64_t> frames, int beams);
  void guarded(const std::function<bool()>& cancelled, const std::function<void()>& work);
  void set_cross_masks(std::span<const int64_t> frames);
  void build_encoder(std::span<const int64_t> mel_frames, Pass pass);
  void read_timing(const TimingTensors& heads, TimingScores& timing) const;
  std::vector<float> features(std::span<const float> pcm);
  void encode(const std::vector<float>& features, int slot, const std::function<void()>& while_running = {},
              TimingScores* timing = nullptr);
  void decoder_pass(DecoderPass& pass, int first, int chunks, int count, Executor& run, Tensor* input = nullptr,
                    Tensor* next = nullptr, bool separate_positions = false);
  bool decoder_matches(const DecoderPass& pass, int first, int chunks) const;
  void build_steps(int chunks, bool separate_positions = false);
  void beam_pass(DecoderPass& pass, int beams, Executor& run);
  void set_inputs(DecoderPass& pass, std::span<const int32_t> tokens, int position);
  void set_inputs(DecoderPass& pass, std::span<const int32_t> tokens, std::span<const int> starts);
  std::vector<int32_t> greedy_tokens(DecoderPass& pass, bool isolate_errors = false);
  std::vector<int32_t> greedy_tokens(std::span<const float> scores, bool isolate_errors) const;
  std::vector<int32_t> predict(DecoderPass& pass, std::span<const int32_t> tokens, int position,
                                bool isolate_errors = false);
  std::vector<int32_t> predict(DecoderPass& pass, std::span<const int32_t> tokens, std::span<const int> starts,
                                bool isolate_errors = false);
  void grow_memory(int64_t frames, int slots, std::span<const int> rows);
  void move_chunk(int from, int to, int rows);
  void clear_chunk(size_t slot);
  std::vector<int32_t> beam_search(int beams, const std::vector<int32_t>& prompt,
                                   const std::function<bool()>& cancelled,
                                   const std::function<void(std::string_view)>& progress);
  std::vector<std::string> transcribe(std::span<const std::span<const float>> chunks, std::span<const int64_t> frames,
                                      const std::vector<int32_t>& prompt, const std::function<bool()>& cancelled,
                                      const Transcriber::ChunkText& text, bool partial, TimingScores* timing,
                                      const PauseDecode& pause = {});
  std::vector<int32_t> prompt_tokens(std::string_view language, std::string_view mode) const;
  std::string decode(const std::vector<int32_t>& ids, size_t start) const;

  // Keep the pool alive until the backend that borrows it has been destroyed.
  std::unique_ptr<ggml_threadpool, void (*)(ggml_threadpool_t)> cpu_pool_{nullptr, nullptr};
  Backend backend_{init_cpu_backend(), ggml_backend_free};
  SetAbortCallback set_abort_callback_ = nullptr;
  Backend accelerator_;
  // The whole graph runs on one CUDA or ROCm device, without the scheduler or CPU fallbacks.
  bool direct_cuda_ = false;
  bool nvidia_cuda_ = false;
  int threads_ = 1;
  bool cpu_matmul_kernel_ = false;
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
  std::unique_ptr<ggml_backend_buffer, decltype(&ggml_backend_buffer_free)> group_buffer_{
      nullptr, ggml_backend_buffer_free};
  std::unique_ptr<ggml_context, decltype(&ggml_free)> vector_ctx_{nullptr, ggml_free};
  std::unique_ptr<ggml_backend_buffer, decltype(&ggml_backend_buffer_free)> vector_buffer_{
      nullptr, ggml_backend_buffer_free};
  std::unique_ptr<ggml_backend_buffer, decltype(&ggml_backend_buffer_free)> buffer_{
      nullptr, ggml_backend_buffer_free};
  // Kept across chunks and requests: the decoder memory buffer, which grows to the largest group, and the executors
  // with their compute buffers.
  std::unique_ptr<ggml_backend_buffer, decltype(&ggml_backend_buffer_free)> memory_buffer_{
      nullptr, ggml_backend_buffer_free};
  Executor encoder_run_, first_run_, rest_run_, step_run_, queued_step_run_, beam_step_run_;
  // The memory and graphs of the latest group shape and chunk length. Holding one at a time keeps the compute
  // buffers at the size of the largest.
  std::unique_ptr<GroupGraphs> group_;
  // Whether decoder steps are queued on the accelerator one ahead of the host, with the device choosing each step's
  // token and the host checking it: for a device that shares memory with the host and has events.
  bool queue_steps_ = false;
  int64_t projection_columns_ = 0;
  // The number of decoder slots that fit even if all active chunks are as long as the model allows.
  size_t batch_slots_ = 1;
  int64_t widest_frames_ = 0;
  std::vector<ggml_bf16_t> mel_filters_;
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
  if (!accelerator_) {
    const auto get_features = reinterpret_cast<ggml_backend_get_features_t>(
        ggml_backend_reg_get_proc_address(registry, "ggml_backend_get_features"));
    const auto* feature = get_features ? get_features(registry) : nullptr;
    // Query the loaded backend because its OpenMP setting can differ from the runner's.
    bool use_pool = feature != nullptr;
    for (; feature && feature->name; ++feature) {
      if (std::string_view(feature->name) == "OPENMP") {
        use_pool = false;
        break;
      }
    }
    if (use_pool) {
      const auto new_pool = reinterpret_cast<ggml_threadpool_t (*)(ggml_threadpool_params*)>(
          ggml_backend_reg_get_proc_address(registry, "ggml_threadpool_new"));
      const auto free_pool = reinterpret_cast<void (*)(ggml_threadpool_t)>(
          ggml_backend_reg_get_proc_address(registry, "ggml_threadpool_free"));
      const auto set_pool = reinterpret_cast<void (*)(ggml_backend_t, ggml_threadpool_t)>(
          ggml_backend_reg_get_proc_address(registry, "ggml_backend_cpu_set_threadpool"));
      if (new_pool && free_pool && set_pool) {
        // The request worker runs graphs serially. Reuse its workers across the encoder and decoder steps.
        auto params = ggml_threadpool_params_default(threads_);
        cpu_pool_ = decltype(cpu_pool_)(new_pool(&params), free_pool);
        if (cpu_pool_) set_pool(backend_.get(), cpu_pool_.get());
      }
    }
  }
#ifdef MM_COHERE_CUDA
  // ggml's ROCm backend is its CUDA backend built with HIP, so this also holds on AMD GPUs.
  direct_cuda_ = accelerator_ && ggml_backend_is_cuda(accelerator_.get());
  if (direct_cuda_) {
    auto* gpu_registry = ggml_backend_dev_backend_reg(ggml_backend_get_device(accelerator_.get()));
    nvidia_cuda_ = std::string_view(ggml_backend_reg_name(gpu_registry)) == "CUDA";
  }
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
  // The CPU backend uses the runner's matrix kernels where the build and CPU support them.
  cpu_matmul_kernel_ = !accelerator_ && has_cpu_matmul_kernel();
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
  // A device that can use host memory as its buffers shares the host's memory, so setting a pass's inputs and
  // reading its scores are plain copies that do not wait for the device's queue, and the host can do them while
  // another pass runs. CUDA can queue writes from host memory and report when each pass finishes.
  if (accelerator_) {
    queue_steps_ = props.caps.events && (props.caps.buffer_from_host_ptr ||
                                        (nvidia_cuda_ && props.caps.fast_async_host_input));
  }
  // The groups are allocated first: placing the weights and allocating the vectors set their views into them.
  if (!groups_.empty()) {
    group_buffer_.reset(ggml_backend_alloc_ctx_tensors(group_ctx_.get(), device));
    if (!group_buffer_) throw std::runtime_error("cannot allocate Cohere weights");
    ggml_backend_buffer_set_usage(group_buffer_.get(), GGML_BACKEND_BUFFER_USAGE_WEIGHTS);
  }
  buffer_.reset(place_weights(*pack_file_, placed, weights_.get(), device));
  vector_buffer_.reset(ggml_backend_alloc_ctx_tensors(vector_ctx_.get(), device));
  if (!vector_buffer_) throw std::runtime_error("cannot allocate Cohere weights");
  ggml_backend_buffer_set_usage(buffer_.get(), GGML_BACKEND_BUFFER_USAGE_WEIGHTS);
  ggml_backend_buffer_set_usage(vector_buffer_.get(), GGML_BACKEND_BUFFER_USAGE_WEIGHTS);
  // The F32 vector and F16 kernel copies are converted from the BF16 bytes in the pack: the weights themselves may
  // be on a device the host cannot read.
  std::vector<ggml_bf16_t> bf16;
  std::vector<float> converted;
  std::vector<ggml_fp16_t> half;
  for (const auto& [tensor, offset] : placed) {
    const auto vector = vectors_.find(tensor->name);
    const auto kernel = halves_.find(tensor->name);
    if (vector == vectors_.end() && kernel == halves_.end()) continue;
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
    if (vector != vectors_.end()) {
      ggml_backend_tensor_set(vector->second, converted.data(), 0, ggml_nbytes(vector->second));
    }
    if (kernel != halves_.end()) {
      half.resize(count);
      ggml_fp32_to_fp16_row(converted.data(), half.data(), count);
      ggml_backend_tensor_set(kernel->second, half.data(), 0, ggml_nbytes(kernel->second));
    }
  }
  // A shared batch places one slot of decoder memory per chunk, wide enough for the longest chunk: each decoder
  // layer's cross keys and values of every head's frames and its self keys and values of every position, stored as
  // place_memory stores them. Reserve at most one eighth of free backend memory and at most kBatchMemory for decoder caches.
  const auto longest = encoder_frames(kMaxSamples / kHop);
  widest_frames_ = direct_cuda_ ? GGML_PAD(longest, 256) : longest;
  const size_t slot_bytes = static_cast<size_t>(decoder_layers_) * 2 *
                            (static_cast<size_t>(widest_frames_) * 8 * 128 + static_cast<size_t>(kContext) * 128 * 4) *
                            sizeof(float);
  size_t free_bytes = 0;
  size_t total_bytes = 0;
  ggml_backend_dev_memory(ggml_backend_get_device(device), &free_bytes, &total_bytes);
  const auto budget = total_bytes == 0 ? kBatchMemory : std::min(kBatchMemory, free_bytes / 8);
  batch_slots_ = std::clamp<size_t>(budget / slot_bytes, 1, kMaxBatchSlots);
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
  const bool grouped = nvidia_cuda_ && projection_columns_ > 0 && projection_columns_ <= kPromptTokens &&
                       weight->type == GGML_TYPE_BF16 && x->type == GGML_TYPE_F32;
  return project_chunks(g, x, projection_columns_, [&](Tensor* input) {
    return cpu_matmul_kernel_ ? cpu_matmul(g, weight, input) : ggml_mul_mat(g, weight, input);
  }, grouped);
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

// Each recording attends only to its own frames, with the same reduction whether the graph contains one or many.
Tensor* Transcriber::Model::attention(ggml_context* g, Tensor* x, const std::string& name, Tensor* positions,
                                      std::span<const int64_t> lengths) {
  constexpr int heads = 8;
  const auto width = static_cast<int>(x->ne[0]);
  const int head = width / heads;
  const auto rows = projections(g, x, {{name + ".linear_q", width}, {name + ".linear_k", width},
                                       {name + ".linear_v", width}});
  auto* q = split_heads(g, rows[0], head, name + ".q_norm", positions);
  auto* k = split_heads(g, rows[1], head, name + ".k_norm", positions);
  auto* v = split_heads(g, rows[2], head, "", nullptr);
  const float scale = 1.f / std::sqrt(static_cast<float>(head));
  const auto attend = [&](Tensor* queries, Tensor* keys, Tensor* values) {
    auto* y = ggml_flash_attn_ext(g, queries, keys, values, nullptr, scale, 0.f, 0.f);
    if (accelerator_ && !ggml_backend_supports_op(accelerator_.get(), y)) {
      // Some accelerator kernels do not support the encoder's 160-wide heads.
      auto* scores = ggml_mul_mat(g, keys, queries);
      ggml_prec_set_acc(scores, GGML_PREC_F32);
      auto* probabilities = ggml_soft_max_ext(g, scores, nullptr, scale, 0.f);
      y = ggml_mul_mat(g, ggml_cont(g, ggml_transpose(g, values)), probabilities);
      ggml_prec_set_acc(y, GGML_PREC_F32);
      y = ggml_cont(g, ggml_permute(g, y, 0, 2, 1, 3));
    }
    return ggml_reshape_2d(g, y, width, queries->ne[1] * queries->ne[3]);
  };
  Tensor* attended = nullptr;
  if (lengths.size() == 1) {
    const auto per_head = [&](Tensor* part) {
      auto* heads_by_frame = ggml_permute(g, part, 0, 2, 1, 3);
      return ggml_is_contiguous(heads_by_frame) ? heads_by_frame : ggml_cont(g, heads_by_frame);
    };
    attended = attend(per_head(q), per_head(k), per_head(v));
  } else {
    const auto chunks = static_cast<int>(lengths.size());
    if (!ggml_is_contiguous(v)) v = ggml_cont(g, v);
    q = chunk_heads(g, q, chunks);
    k = chunk_heads(g, k, chunks);
    v = chunk_heads(g, v, chunks);
    std::vector<Tensor*> parts;
    for (int slot = 0; slot < chunks; ++slot) {
      parts.push_back(attend(attention_chunk(g, q, slot, q->ne[1]), attention_chunk(g, k, slot, k->ne[1]),
                             attention_chunk(g, v, slot, v->ne[1])));
    }
    attended = join_frames(g, std::move(parts));
  }
  return linear(g, attended, name + ".linear_out", width, true);
}

// Decoder self-attention over the cache, for count new tokens in each of chunks chunks, chunk after chunk, in the
// slots from first. The new tokens' keys and values are written to the cache rows at their slots and positions, and
// each token attends to all kContext rows of its slot with the mask hiding later and unused rows, so the graph keeps
// the same shapes at every step. A cache row holds one position's keys or values for every head, so each token is
// stored with one row write, straight from the projection (on CUDA fused with the norm and the rotation), and
// attention reads the cache through a per-head view. Attention runs after the new rows are stored, because
// ggml_set_rows returns a view of the cache.
// In a beam step each hypothesis is a slice with one query, [head, 1, heads, hypotheses], that reads its keys and
// values through its own list of cache rows.
Tensor* Transcriber::Model::self_attention(ggml_context* g, Tensor* x, const std::string& name, DecoderPass& pass,
                                          int chunks, const std::array<Tensor*, 2>& cache) {
  constexpr int heads = 8;
  constexpr int kv_heads = 4;
  const auto width = static_cast<int>(x->ne[0]);
  const int head = width / heads;
  const auto tokens = x->ne[1];
  const auto parts = projections(g, x, {{name + ".q_proj", heads * head}, {name + ".k_proj", kv_heads * head},
                                        {name + ".v_proj", kv_heads * head}});
  auto store = [&](Tensor* cached, Tensor* split) {
    auto* flat = ggml_view_2d(g, split, head * kv_heads, tokens, split->nb[2], 0);
    return ggml_set_rows(g, cached, flat, pass.rows);
  };
  const float scale = 1.f / std::sqrt(static_cast<float>(head));
  Tensor* y = nullptr;
  if (!pass.kv_rows) {
    // The chunks' slots, [head, kContext, kv heads, chunks].
    const auto slots = [&](Tensor* stored) {
      const auto slot = kContext * stored->nb[1];
      return ggml_view_4d(g, stored, head, kContext, kv_heads, chunks, stored->nb[1],
                          head * ggml_element_size(stored), slot, pass.first * slot);
    };
    auto* q = chunk_heads(g, split_heads(g, parts[0], head, name + ".q_norm", pass.positions), chunks);
    auto* keys = slots(store(cache[0], split_heads(g, parts[1], head, name + ".k_norm", pass.positions)));
    auto* values = slots(store(cache[1], split_heads(g, parts[2], head, "", nullptr)));
    y = attend_chunks(g, q, keys, values, pass.mask, scale);
  } else {
    const auto per_head = [&](Tensor* stored) {
      return ggml_view_3d(g, stored, head, stored->ne[1], kv_heads, stored->nb[1], head * ggml_element_size(stored),
                          0);
    };
    auto* q = ggml_reshape_4d(g, split_heads(g, parts[0], head, name + ".q_norm", pass.positions), head, 1, heads,
                              tokens);
    auto* keys = store(cache[0], split_heads(g, parts[1], head, name + ".k_norm", pass.positions));
    auto* values = store(cache[1], split_heads(g, parts[2], head, "", nullptr));
    y = ggml_flash_attn_ext_rows(g, q, per_head(keys), per_head(values), pass.mask, pass.kv_rows, scale, 0.f, 0.f);
    if (accelerator_ && !ggml_backend_supports_op(accelerator_.get(), y)) {
      // The accelerator cannot read row lists, so each hypothesis's rows are copied out of the cache first,
      // [head, kContext, kv heads, hypotheses], and attended as usual.
      if (!pass.gather) {
        pass.gather = ggml_new_tensor_1d(g, GGML_TYPE_I32, kContext * tokens);
        ggml_set_input(pass.gather);
      }
      const auto hypothesis_rows = [&](Tensor* stored) {
        auto* copied = ggml_get_rows(g, stored, pass.gather);
        return ggml_permute(g, ggml_reshape_4d(g, copied, head, kv_heads, kContext, tokens), 0, 2, 1, 3);
      };
      y = ggml_flash_attn_ext(g, q, hypothesis_rows(keys), hypothesis_rows(values), pass.mask, scale, 0.f, 0.f);
    }
  }
  y = ggml_reshape_2d(g, y, width, tokens);
  return linear(g, y, name + ".o_proj", width);
}

// Decoder cross-attention: each chunk's tokens attend to its slot's encoded audio, frames rows per head, with mask
// hiding the rows past the chunk's encoder frames.
Tensor* Transcriber::Model::cross_attention(ggml_context* g, Tensor* x, const std::string& name, Tensor* mask,
                                           const std::array<Tensor*, 2>& memory, int64_t frames, int first,
                                           int chunks, std::span<const int64_t> kv_widths) {
  constexpr int heads = 8;
  const auto width = static_cast<int>(x->ne[0]);
  const int head = width / heads;
  auto* q = chunk_heads(g, split_heads(g, linear(g, x, name + ".q_proj", width), head, name + ".q_norm", nullptr),
                        chunks);
  // The chunks' slots, [head, frames, heads, chunks].
  const auto slots = [&](Tensor* rows) {
    const auto slot = heads * frames * rows->nb[1];
    return ggml_view_4d(g, rows, head, frames, heads, chunks, rows->nb[1], frames * rows->nb[1], slot, first * slot);
  };
  const auto scale = 1.f / std::sqrt(static_cast<float>(head));
  auto* y = kv_widths.empty()
      ? ggml_reshape_2d(g, ggml_flash_attn_ext(g, q, slots(memory[0]), slots(memory[1]), mask, scale, 0.f, 0.f),
                        width, x->ne[1])
      : attend_chunks(g, q, slots(memory[0]), slots(memory[1]), direct_cuda_ ? mask : nullptr, scale, kv_widths);
  return linear(g, y, name + ".o_proj", width);
}

// One layer's self-attention keys or values: rows of every head's 128 values, kContext per slot or cache_rows for a
// beam. Keep the projected values in F32 in memory. The attention backend chooses its own arithmetic.
Tensor* Transcriber::Model::self_cache(ggml_context* g, int64_t rows) const {
  return ggml_new_tensor_2d(g, GGML_TYPE_F32, 128 * 4, rows);
}

std::array<Tensor*, 2> Transcriber::Model::cross_keys_values(ggml_context* g, Tensor* encoded, int layer) {
  const auto name = std::string(kDecoder) + "layers." + std::to_string(layer) + ".cross_attention";
  return {attention_projection(g, linear(g, encoded, name + ".k_proj", 1024), 128, name + ".k_norm", nullptr),
          attention_projection(g, linear(g, encoded, name + ".v_proj", 1024), 128, "", nullptr)};
}

Tensor* Transcriber::Model::subsample_convolutions(ggml_context* g, Tensor* x) {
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
      // On a device with a direct depthwise kernel, it replaces im2col plus a batched product of 3 x 3 patches.
      if (accelerator_) y = ggml_conv_2d_dw_direct(g, w, input, stride, stride, padding, padding, 1, 1);
      if (!y || !ggml_backend_supports_op(accelerator_.get(), y)) {
        y = ggml_conv_2d_dw(g, w, input, stride, stride, padding, padding, 1, 1);
      }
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
  return ggml_reshape_2d(g, x, 16 * channels, frames);
}

Tensor* Transcriber::Model::subsample(ggml_context* g, Tensor* x) {
  constexpr int64_t stride = 8;
  constexpr int64_t tile = 64;
  const auto frames = encoder_frames(x->ne[1]);
  Tensor* features = nullptr;
  if (direct_cuda_ && frames > tile) {
    // The three stride-two convolutions see seven mel frames on either side of an output frame. Keep one extra
    // output frame on the left of interior tiles and include the right halo in the last stride of each tile.
    // The allocator can then reuse the large intermediate convolution activations between tiles.
    for (int64_t begin = 0; begin < frames; begin += tile) {
      const auto end = std::min(frames, begin + tile);
      const auto start = std::max<int64_t>(0, begin - 1);
      const auto first_mel = start * stride;
      const auto last_mel = std::min(x->ne[1], end * stride);
      auto* audio = ggml_view_2d(g, x, x->ne[0], last_mel - first_mel, x->nb[1], first_mel * x->nb[1]);
      auto* part = subsample_convolutions(g, audio);
      part = ggml_view_2d(g, part, part->ne[0], end - begin, part->nb[1], (begin - start) * part->nb[1]);
      features = features ? ggml_concat(g, features, part, 1) : part;
    }
  } else {
    features = subsample_convolutions(g, x);
  }
  return linear(g, features, "encoder.pre_encode.out", encoder_width_, true);
}

Tensor* Transcriber::Model::depthwise(ggml_context* g, Tensor* x, Tensor* w) {
  const auto width = x->ne[0] / 2;
  const auto frames = x->ne[1];
  if (!accelerator_) {
    Tensor* args[] = {x, ggml_reshape_4d(g, w, 9, 1, 1, width)};
    x = ggml_custom_4d(g, GGML_TYPE_F32, width, frames, 1, 1, args, 2, gated_depthwise, GGML_N_TASKS_MAX, nullptr);
  } else {
    auto* a = ggml_view_2d(g, x, width, frames, x->nb[1], 0);
    auto* b = ggml_view_2d(g, x, width, frames, x->nb[1], width * x->nb[0]);
    x = ggml_mul(g, a, ggml_sigmoid(g, b));
    // A device's direct depthwise kernel reads channel-interleaved data, so x stays [width, frames], viewed as
    // frames x 1 x width with the channel stride smallest; its output has the same layout. In that
    // layout the kernel also reads the weights tap-major, [9][width], so the kernel is transposed.
    auto* taps = ggml_cont(g, ggml_transpose(g, ggml_reshape_2d(g, w, 9, width)));
    auto* kernel = ggml_permute(g, ggml_reshape_4d(g, taps, width, 9, 1, 1), 3, 0, 1, 2);
    auto* view = ggml_permute(g, ggml_reshape_4d(g, x, width, frames, 1, 1), 2, 0, 1, 3);
    auto* direct = ggml_conv_2d_dw_direct(g, kernel, view, 1, 1, 4, 0, 1, 1);
    if (ggml_backend_supports_op(accelerator_.get(), direct)) {
      x = ggml_reshape_2d(g, ggml_permute(g, direct, 1, 2, 0, 3), width, frames);
    } else {
      x = ggml_cont(g, ggml_transpose(g, x));
      x = ggml_conv_2d_dw(g, ggml_reshape_4d(g, w, 9, 1, 1, width), ggml_reshape_4d(g, x, frames, 1, width, 1), 1, 1,
                          4, 0, 1, 1);
      x = ggml_cont(g, ggml_transpose(g, ggml_reshape_2d(g, x, frames, width)));
    }
  }
  return x;
}

Tensor* Transcriber::Model::convolution(ggml_context* g, Tensor* x, const std::string& name,
                                        std::span<const int64_t> lengths) {
  const int width = encoder_width_;
  auto pointwise = [&](Tensor* input, int index, int out) {
    const auto prefix = name + ".pointwise_conv" + std::to_string(index);
    auto* w = weight(prefix + ".weight", {1, input->ne[0], out});
    auto* y = matmul(g, ggml_reshape_2d(g, w, input->ne[0], out), input);
    return ggml_add(g, y, vector_weight(prefix + ".bias", out));
  };
  x = pointwise(x, 1, 2 * width);
  auto* w = half_weight(name + ".depthwise_conv.weight", {9, 1, width});
  if (lengths.size() == 1) {
    x = depthwise(g, x, w);
  } else {
    // Per-recording views keep the convolution's zero padding at each recording boundary.
    std::vector<Tensor*> parts;
    int64_t offset = 0;
    for (const auto frames : lengths) {
      auto* part = ggml_view_2d(g, x, 2 * width, frames, x->nb[1], offset * x->nb[1]);
      parts.push_back(depthwise(g, part, w));
      offset += frames;
    }
    x = join_frames(g, std::move(parts));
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
Tensor* Transcriber::Model::encoder(ggml_context* g, std::span<Tensor* const> audio, Tensor** positions_out,
                                    int depth, std::array<Tensor*, 2>* taps) {
  std::vector<Tensor*> parts;
  std::vector<int64_t> lengths;
  for (auto* input : audio) {
    auto* part = subsample(g, input);
    parts.push_back(part);
    lengths.push_back(part->ne[1]);
  }
  auto* x = join_frames(g, std::move(parts));
  const ProjectionColumns columns(projection_columns_, lengths.front());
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
    auto* y = attention(g, norm(g, x, name + ".norm_self_att"), name + ".self_attn", positions, lengths);
    x = ggml_add(g, x, y);
    x = ggml_add(g, x, convolution(g, norm(g, x, name + ".norm_conv"), name + ".conv", lengths));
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

// Places the decoder memory for slots chunks of up to frames encoder frames each, or for a beam of the given width
// over one chunk, at the start of the model's memory buffer, which grows first when it needs more, unless the memory
// in place has this shape. A new memory needs new graphs, so they are marked unbuilt. Greedy groups and beam searches
// share this one memory, its graphs and their executors, so switching between them always places the memory again.
void Transcriber::Model::place_memory(int64_t frames, int slots, bool masked, int beams) {
  if (!group_) group_ = std::make_unique<GroupGraphs>();
  auto& group = *group_;
  auto& memory = group.memory;
  if (memory.frames == frames && memory.slots == slots && memory.masked == masked && memory.beams == beams) return;
  group.encoder.mel_frames.clear();
  group.first.chunks = 0;
  group.rest.chunks = 0;
  for (auto& step : group.steps) step.chunks = 0;
  group.beam_step.chunks = 0;
  memory = {};
  memory.ctx.reset(ggml_init({(4 * decoder_layers_ + 4) * ggml_tensor_overhead(), nullptr, true}));
  if (!memory.ctx) throw std::runtime_error("cannot allocate Cohere decoder memory context");
  auto* m = memory.ctx.get();
  for (int layer = 0; layer < decoder_layers_; ++layer) {
    for (auto& rows : memory.cross[layer]) rows = ggml_new_tensor_2d(m, GGML_TYPE_F32, 128, frames * 8 * slots);
    for (auto& rows : memory.self[layer]) {
      rows = self_cache(m, beams > 1 ? cache_rows(beams) : static_cast<int64_t>(kContext) * slots);
    }
  }
  if (queue_steps_) {
    for (auto& slot : memory.next) slot = ggml_new_tensor_1d(m, GGML_TYPE_I32, slots);
  }
  if (masked) {
    memory.cross_mask[0] = ggml_new_tensor_4d(m, GGML_TYPE_F16, frames, std::max(kPromptTokens, beams), 1, slots);
    memory.cross_mask[1] = ggml_new_tensor_4d(m, GGML_TYPE_F16, frames, 1, 1, slots);
  }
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
  // chunk in this memory are finite too, so a reused memory needs no clearing.
  ggml_backend_buffer_clear(memory_buffer_.get(), 0);
  memory.frames = frames;
  memory.slots = slots;
  memory.masked = masked;
  memory.beams = beams;
}

// Places the memory for chunks of the given encoder frames, or for a beam over one chunk, and sets the cross masks.
void Transcriber::Model::place_chunks(std::span<const int64_t> frames, int beams) {
  const auto longest = *std::max_element(frames.begin(), frames.end());
  // ggml-cuda's single-query attention kernel takes keys in blocks of 256 rows, so on CUDA and ROCm every slot's cross
  // rows are padded to whole blocks. Rows past a chunk's frames, padding or a shorter chunk's, are masked.
  const auto width = direct_cuda_ ? GGML_PAD(longest, 256) : longest;
  const bool masked = (direct_cuda_ && beams == 1) ||
                      std::any_of(frames.begin(), frames.end(), [&](int64_t value) { return value != width; });
  place_memory(width, static_cast<int>(frames.size()), masked, beams);
  set_cross_masks(frames);
}

// Lets each slot's tokens see the cross rows of its chunk's encoder frames, given per slot. Later slots see none.
void Transcriber::Model::set_cross_masks(std::span<const int64_t> frames) {
  auto& widths = group_->cross_widths;
  widths.clear();
  for (const auto used : frames) widths.push_back(direct_cuda_ ? GGML_PAD(used, 256) : used);
  for (auto* mask : group_->memory.cross_mask) {
    if (!mask) continue;
    const auto width = mask->ne[0];
    const auto count = mask->ne[1];
    std::vector<ggml_fp16_t> values(static_cast<size_t>(ggml_nelements(mask)), ggml_fp32_to_fp16(-INFINITY));
    for (size_t slot = 0; slot < frames.size(); ++slot) {
      for (int64_t q = 0; q < count; ++q) {
        std::fill_n(values.begin() + (static_cast<int64_t>(slot) * count + q) * width, frames[slot],
                    ggml_fp32_to_fp16(0.f));
      }
    }
    ggml_backend_tensor_set(mask, values.data(), 0, ggml_nbytes(mask));
  }
}

// Builds the encoder graph of one pass for chunks of mel_frames frames in its kept context, and places it. kText and
// kTextAndTiming write the chunk's cross keys and values into the placed decoder memory. kTiming runs only the encoder
// blocks the timing heads read and writes no decoder memory. Every pass but kText adds the heads' outputs to the graph.
void Transcriber::Model::build_encoder(std::span<const int64_t> mel_frames, Pass pass) {
  auto& group = *group_;
  auto& graph = group.encoder;
  // Marked unbuilt until the rebuild completes.
  graph.mel_frames.clear();
  graph.pass = pass;
  // Each recording adds projection slices, attention (including the unfused path) and depthwise
  // convolution in every encoder block. Reserve their metadata before ggml builds the graph.
  const int chunks = static_cast<int>(mel_frames.size());
  const int depth = pass == Pass::kTiming ? std::max(ctc_block_, boundary_block_) + 1 : encoder_layers_;
  const int capacity = 1024 + 256 * chunks + depth * (64 + 96 * chunks);
  graph.build.clear(std::max(kGraphSize, capacity));
  auto* g = graph.build.ctx.get();
  graph.audio.clear();
  for (const auto frames : mel_frames) {
    auto* input = ggml_new_tensor_2d(g, GGML_TYPE_F32, kBins, frames);
    ggml_set_input(input);
    graph.audio.push_back(input);
  }
  std::array<Tensor*, 2> taps{};
  // Forced alignment needs only the encoder blocks up to the last one the timing heads read.
  auto* x = encoder(g, graph.audio, &graph.positions, depth, pass == Pass::kText ? nullptr : &taps);
  const auto frames = x->ne[1];
  graph.frame_indices.clear();
  for (const auto mel : mel_frames) {
    const auto count = encoder_frames(mel);
    if (pass != Pass::kTiming && count > group.memory.frames) {
      throw std::logic_error("Cohere encoder frames do not fit the decoder memory");
    }
    const auto offset = graph.frame_indices.size();
    graph.frame_indices.resize(offset + count);
    std::iota(graph.frame_indices.begin() + offset, graph.frame_indices.end(), 0);
  }
  graph.heads = {};
  if (pass != Pass::kText) {
    graph.heads = timing_heads(g, graph.audio.front(), taps);
    for (auto* output : {graph.heads.ctc, graph.heads.log_total, graph.heads.boundary}) graph.build.add_output(output);
  }
  graph.rows = nullptr;
  if (pass != Pass::kTiming) {
    // The memory rows of each head's frames, in the chunk's slot.
    const ProjectionColumns columns(projection_columns_, encoder_frames(mel_frames.front()));
    graph.rows = ggml_new_tensor_1d(g, GGML_TYPE_I64, frames * 8);
    ggml_set_input(graph.rows);
    for (int layer = 0; layer < decoder_layers_; ++layer) {
      const auto cross = cross_keys_values(g, x, layer);
      for (int i = 0; i < 2; ++i) {
        auto* rows = ggml_reshape_2d(g, cross[i], cross[i]->ne[0], cross[i]->ne[1] * cross[i]->ne[2]);
        graph.build.add_output(ggml_set_rows(g, group.memory.cross[layer][i], rows, graph.rows));
      }
    }
  }
  encoder_run_.prepare(graph.build.graph, accelerator_.get(), backend_.get(), direct_cuda_);
  graph.mel_frames.assign(mel_frames.begin(), mel_frames.end());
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

// The log-mel features of a chunk, which the encoder reads.
std::vector<float> Transcriber::Model::features(std::span<const float> pcm) {
  if (mel_filters_.empty()) {
    // The filters are copied from the weights at the first chunk, not at load, and kept for later chunks.
    const auto* filters = weight("preprocessor.featurizer.fb", {257, 128});
    mel_filters_.resize(257 * 128);
    ggml_backend_tensor_get(filters, mel_filters_.data(), 0, ggml_nbytes(filters));
  }
  return log_mel(pcm, mel_filters_, threads_);
}

// Runs the encoder on a chunk's features and writes its cross keys and values to the given slot of the placed decoder
// memory. A new length or pass builds the encoder graph first. while_running, when set, runs on the host while the
// encoder runs. With timing, the timing heads run too and their scores are copied there once the encoder has finished;
// a negative slot then runs only the blocks they read, without the decoder memory (forced alignment).
void Transcriber::Model::encode(const std::vector<float>& features, int slot,
                                const std::function<void()>& while_running, TimingScores* timing) {
  const auto mel_frames = static_cast<int64_t>(features.size() / kBins);
  const auto pass = !timing ? Pass::kText : slot < 0 ? Pass::kTiming : Pass::kTextAndTiming;
  auto& group = *group_;
  auto& graph = group.encoder;
  if (graph.mel_frames.size() != 1 || graph.mel_frames.front() != mel_frames || graph.pass != pass) {
    build_encoder({&mel_frames, 1}, pass);
  }
  set_encoder_rows({&slot, 1});
  ggml_backend_tensor_set(graph.audio.front(), features.data(), 0, features.size() * sizeof(float));
  encoder_run_.start(graph.build.graph);
  {
    struct Finish {
      Executor& run;
      ~Finish() { run.finish(); }
    } encoded{encoder_run_};
    if (while_running) while_running();
  }
  if (timing) read_timing(graph.heads, *timing);
}

void Transcriber::Model::set_encoder_rows(std::span<const int> slots) {
  auto& group = *group_;
  auto& graph = group.encoder;
  ggml_backend_tensor_set(graph.positions, graph.frame_indices.data(), 0,
                          graph.frame_indices.size() * sizeof(int32_t));
  if (!graph.rows) return;
  std::vector<int64_t> rows;
  rows.reserve(graph.frame_indices.size() * 8);
  // The projection lays out all frames per head. Scatter those rows to the corresponding head in each slot.
  for (int head = 0; head < 8; ++head) {
    for (size_t i = 0; i < slots.size(); ++i) {
      const auto first = (static_cast<int64_t>(slots[i]) * 8 + head) * group.memory.frames;
      const auto frames = encoder_frames(graph.mel_frames[i]);
      for (int64_t frame = 0; frame < frames; ++frame) rows.push_back(first + frame);
    }
  }
  ggml_backend_tensor_set(graph.rows, rows.data(), 0, rows.size() * sizeof(int64_t));
}

void Transcriber::Model::encode_batch(std::span<const std::vector<float>> features, std::span<const int> slots,
                                      const std::function<void()>& while_running) {
  std::vector<int64_t> lengths;
  for (const auto& part : features) lengths.push_back(static_cast<int64_t>(part.size() / kBins));
  auto& graph = group_->encoder;
  if (graph.mel_frames != lengths || graph.pass != Pass::kText) build_encoder(lengths, Pass::kText);
  set_encoder_rows(slots);
  for (size_t i = 0; i < features.size(); ++i) {
    ggml_backend_tensor_set(graph.audio[i], features[i].data(), 0, features[i].size() * sizeof(float));
  }
  encoder_run_.start(graph.build.graph);
  struct Finish {
    Executor& run;
    ~Finish() { run.finish(); }
  } encoded{encoder_run_};
  if (while_running) while_running();
}

// The decoder for the pass's count tokens per chunk, chunk after chunk, in the chunks of slots first to
// first + chunks - 1. The hidden states are [1024, count * chunks], and attention runs per chunk over its slot's
// memory. Returns scores for each chunk's next token, or for each hypothesis in a beam step. Cross-attention treats a
// beam's hypotheses as tokens of one sequence since they all read the same audio.
Tensor* Transcriber::Model::decoder(ggml_context* g, DecoderPass& pass, int chunks, const DecoderMemory& memory) {
  auto* embedding = weight(kEmbedding, {1024, 16384});
  auto* x = ggml_cast(g, embed_tokens(g, embedding, pass.tokens), GGML_TYPE_F32);
  const auto count = pass.count;
  const auto first = pass.first;
  const ProjectionColumns columns(projection_columns_, pass.kv_rows ? 0 : count);
  // The chunks' cross masks for count tokens each.
  Tensor* cross_mask = nullptr;
  if (memory.masked) {
    auto* whole = memory.cross_mask[count == 1 ? 1 : 0];
    if (whole->ne[1] < count) throw std::logic_error("Cohere cross mask does not match the decoder pass");
    cross_mask = ggml_view_4d(g, whole, whole->ne[0], count, 1, chunks, whole->nb[1], whole->nb[2], whole->nb[3],
                              first * whole->nb[3]);
  }
  for (int layer = 0; layer < decoder_layers_; ++layer) {
    const auto name = std::string(kDecoder) + "layers." + std::to_string(layer);
    x = ggml_add(g, x, self_attention(g, norm(g, x, name + ".self_norm"), name + ".self_attention", pass, chunks,
                                      memory.self[layer]));
    x = ggml_add(g, x, cross_attention(g, norm(g, x, name + ".cross_norm"), name + ".cross_attention", cross_mask,
                                       memory.cross[layer], memory.frames, first, chunks, pass.cross_widths));
    x = ggml_add(g, x, mlp(g, norm(g, x, name + ".ffn_norm"), name + ".ffn", 3072, false));
  }
  x = norm(g, x, std::string(kDecoder) + "final_norm");
  // Each chunk's last token; every hypothesis of a beam step.
  if (!pass.kv_rows) x = ggml_view_2d(g, x, 1024, chunks, count * x->nb[1], (count - 1) * x->nb[1]);
  if (nvidia_cuda_ && !pass.kv_rows) {
    // The batched product uses the same BF16 rounding as project_logits, with one column per group.
    auto* rounded = ggml_cast(g, x, GGML_TYPE_BF16);
    return project_chunks(g, rounded, 1, [&](Tensor* input) {
      return ggml_cast(g, ggml_cast(g, ggml_mul_mat(g, embedding, input), GGML_TYPE_BF16), GGML_TYPE_F32);
    }, true);
  }
  const auto project = [&](Tensor* input) {
    return ggml_cast(g, project_logits(g, embedding, ggml_cast(g, input, GGML_TYPE_BF16),
                                       cpu_matmul_kernel_ ? cpu_matmul : ggml_mul_mat), GGML_TYPE_F32);
  };
  return project_chunks(g, x, pass.kv_rows ? 0 : 1, project);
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
  auto* encoded = encoder(e, {&audio, 1}, &positions, encoder_layers_, &taps);
  timing_heads(e, audio, taps);
  Graph decoder_graph;
  auto* g = decoder_graph.ctx.get();
  DecoderMemory memory;
  memory.slots = 1;
  for (int layer = 0; layer < decoder_layers_; ++layer) {
    const auto cross = cross_keys_values(e, encoded, layer);
    memory.frames = cross[0]->ne[1];
    for (int i = 0; i < 2; ++i) {
      memory.cross[layer][i] = ggml_new_tensor_2d(g, GGML_TYPE_F32, cross[i]->ne[0], cross[i]->ne[1] * cross[i]->ne[2]);
    }
    for (auto& rows : memory.self[layer]) rows = self_cache(g, kContext);
  }
  DecoderPass pass;
  pass.count = 2;
  pass.tokens = ggml_new_tensor_1d(g, GGML_TYPE_I32, 2);
  pass.positions = ggml_new_tensor_1d(g, GGML_TYPE_I32, 2);
  pass.rows = ggml_new_tensor_1d(g, GGML_TYPE_I64, 2);
  pass.mask = ggml_new_tensor_2d(g, GGML_TYPE_F16, kContext, 2);
  decoder(g, pass, 1, memory);
}

// A decoder pass reads its tokens from the host, or from the device slot input that the pass before it wrote. When
// next is set, the pass also writes its greedy tokens into that slot.
void Transcriber::Model::decoder_pass(DecoderPass& pass, int first, int chunks, int count, Executor& run,
                                      Tensor* input, Tensor* next, bool separate_positions) {
  // Marked unbuilt until the rebuild completes.
  pass.chunks = 0;
  pass.build.clear();
  pass.run = &run;
  pass.first = first;
  pass.count = count;
  pass.separate_positions = separate_positions;
  const auto& widths = group_->cross_widths;
  pass.cross_widths.assign(widths.begin() + first, widths.begin() + first + chunks);
  pass.next = next;
  pass.kv_rows = nullptr;
  pass.gather = nullptr;
  auto* g = pass.build.ctx.get();
  const auto tokens = static_cast<int64_t>(count) * chunks;
  pass.tokens = input ? ggml_view_1d(g, input, tokens, 0) : ggml_new_tensor_1d(g, GGML_TYPE_I32, tokens);
  pass.positions = ggml_new_tensor_1d(g, GGML_TYPE_I32, tokens);
  pass.rows = ggml_new_tensor_1d(g, GGML_TYPE_I64, tokens);
  pass.mask = ggml_new_tensor_4d(g, GGML_TYPE_F16, kContext, count, 1, separate_positions ? chunks : 1);
  for (auto* tensor : {pass.positions, pass.rows, pass.mask}) ggml_set_input(tensor);
  if (!input) ggml_set_input(pass.tokens);
  pass.logits = decoder(g, pass, chunks, group_->memory);
  pass.build.add_output(pass.logits);
  if (next) pass.build.add_output(ggml_cpy(g, ggml_argmax(g, pass.logits), ggml_view_1d(g, next, chunks, 0)));
  run.prepare(pass.build.graph, accelerator_.get(), backend_.get(), direct_cuda_);
  pass.chunks = chunks;
}

bool Transcriber::Model::decoder_matches(const DecoderPass& pass, int first, int chunks) const {
  if (pass.first != first || pass.chunks != chunks) return false;
  const auto& widths = group_->cross_widths;
  return std::equal(pass.cross_widths.begin(), pass.cross_widths.end(), widths.begin() + first);
}

// Builds the step graphs for one token in each of the chunks in slots 0 to chunks - 1, unless they are built.
void Transcriber::Model::build_steps(int chunks, bool separate_positions) {
  auto& steps = group_->steps;
  const auto& memory = group_->memory;
  const bool queued = queue_steps_ && !separate_positions;
  if (decoder_matches(steps[0], 0, chunks) && steps[0].separate_positions == separate_positions &&
      (!queued || decoder_matches(steps[1], 0, chunks))) return;
  if (queued) {
    decoder_pass(steps[0], 0, chunks, 1, step_run_, memory.next[0], memory.next[1]);
    decoder_pass(steps[1], 0, chunks, 1, queued_step_run_, memory.next[1], memory.next[0]);
  } else {
    decoder_pass(steps[0], 0, chunks, 1, step_run_, nullptr, nullptr, separate_positions);
  }
}

// A decoder step for a beam: one token for each of beams hypotheses of the chunk in slot 0. The device ranks each
// hypothesis's scores and returns only its 2 * beams most likely tokens, so the host never reads the whole vocabulary.
void Transcriber::Model::beam_pass(DecoderPass& pass, int beams, Executor& run) {
  pass.chunks = 0;
  pass.build.clear();
  pass.run = &run;
  pass.first = 0;
  pass.count = beams;
  pass.cross_widths.clear();
  pass.next = nullptr;
  pass.gather = nullptr;
  auto* g = pass.build.ctx.get();
  pass.tokens = ggml_new_tensor_1d(g, GGML_TYPE_I32, beams);
  pass.positions = ggml_new_tensor_1d(g, GGML_TYPE_I32, beams);
  pass.rows = ggml_new_tensor_1d(g, GGML_TYPE_I64, beams);
  pass.mask = ggml_new_tensor_4d(g, GGML_TYPE_F16, kContext, 1, 1, beams);
  pass.kv_rows = ggml_new_tensor_2d(g, GGML_TYPE_I32, kContext, beams);
  for (auto* tensor : {pass.tokens, pass.positions, pass.rows, pass.mask, pass.kv_rows}) ggml_set_input(tensor);
  pass.logits = decoder(g, pass, 1, group_->memory);
  const auto vocab = pass.logits->ne[0];
  pass.top_tokens = ggml_top_k(g, pass.logits, 2 * beams);
  const auto pick = [&](Tensor* scores) {
    return ggml_get_rows(g, ggml_reshape_3d(g, scores, 1, vocab, beams), pass.top_tokens);
  };
  pass.top_logits = pick(pass.logits);
  pass.top_probs = pick(ggml_soft_max(g, pass.logits));
  for (auto* tensor : {pass.top_tokens, pass.top_logits, pass.top_probs}) pass.build.add_output(tensor);
  run.prepare(pass.build.graph, accelerator_.get(), backend_.get(), direct_cuda_);
  pass.chunks = 1;
}

// Sets a pass's inputs for its tokens at positions position, position + 1, ... in every chunk; tokens is empty when
// the pass reads them from the device.
void Transcriber::Model::set_inputs(DecoderPass& pass, std::span<const int32_t> tokens, int position) {
  set_inputs(pass, tokens, std::vector<int>(static_cast<size_t>(pass.chunks), position));
}

// The same with each chunk's tokens starting at its own position.
void Transcriber::Model::set_inputs(DecoderPass& pass, std::span<const int32_t> tokens, std::span<const int> starts) {
  const StepInputs inputs(starts, pass.count, pass.first, pass.separate_positions);
  if (!tokens.empty()) ggml_backend_tensor_set(pass.tokens, tokens.data(), 0, tokens.size_bytes());
  ggml_backend_tensor_set(pass.positions, inputs.positions.data(), 0, inputs.positions.size() * sizeof(int32_t));
  ggml_backend_tensor_set(pass.rows, inputs.rows.data(), 0, inputs.rows.size() * sizeof(int64_t));
  ggml_backend_tensor_set(pass.mask, inputs.mask.data(), 0, inputs.mask.size() * sizeof(ggml_fp16_t));
}

// Runs the decoder on tokens, the pass's count per chunk, at positions position, position + 1, ... and returns each
// chunk's greedy next token.
std::vector<int32_t> Transcriber::Model::predict(DecoderPass& pass, std::span<const int32_t> tokens, int position,
                                                 bool isolate_errors) {
  return predict(pass, tokens, std::vector<int>(static_cast<size_t>(pass.chunks), position), isolate_errors);
}

// The same with each chunk's tokens starting at its own position.
std::vector<int32_t> Transcriber::Model::predict(DecoderPass& pass, std::span<const int32_t> tokens,
                                                 std::span<const int> starts, bool isolate_errors) {
  if (!direct_cuda_) {
    set_inputs(pass, tokens, starts);
    pass.run->compute(pass.build.graph);
    return greedy_tokens(pass, isolate_errors);
  }
  // One device stream runs the copies, the graph and the read back in order, so a step waits once, at the end.
  // The host vectors outlive the wait.
  const StepInputs inputs(starts, pass.count, pass.first, pass.separate_positions);
  std::vector<float> scores(tokens_.size() * pass.chunks);
  auto* device = accelerator_.get();
  ggml_backend_tensor_set_async(device, pass.tokens, tokens.data(), 0, tokens.size_bytes());
  ggml_backend_tensor_set_async(device, pass.positions, inputs.positions.data(), 0,
                                inputs.positions.size() * sizeof(int32_t));
  ggml_backend_tensor_set_async(device, pass.rows, inputs.rows.data(), 0, inputs.rows.size() * sizeof(int64_t));
  ggml_backend_tensor_set_async(device, pass.mask, inputs.mask.data(), 0, inputs.mask.size() * sizeof(ggml_fp16_t));
  pass.run->start(pass.build.graph);
  ggml_backend_tensor_get_async(device, pass.logits, scores.data(), 0, scores.size() * sizeof(float));
  ggml_backend_synchronize(device);
  return greedy_tokens(scores, isolate_errors);
}

// The greedy tokens of a finished pass, one per chunk, read on the host.
std::vector<int32_t> Transcriber::Model::greedy_tokens(DecoderPass& pass, bool isolate_errors) {
  std::vector<float> scores(tokens_.size() * pass.chunks);
  ggml_backend_tensor_get(pass.logits, scores.data(), 0, scores.size() * sizeof(float));
  return greedy_tokens(scores, isolate_errors);
}

// The first of the highest scores in each row. A shared batch can fail a bad row without discarding other requests.
std::vector<int32_t> Transcriber::Model::greedy_tokens(std::span<const float> scores, bool isolate_errors) const {
  std::vector<int32_t> tokens;
  for (auto row = scores.begin(); row != scores.end(); row += static_cast<std::ptrdiff_t>(tokens_.size())) {
    const auto end = row + tokens_.size();
    if (!std::all_of(row, end, [](float score) { return std::isfinite(score); })) {
      if (!isolate_errors) throw std::runtime_error("nonfinite Cohere logits");
      tokens.push_back(-1);
    } else {
      tokens.push_back(static_cast<int32_t>(std::max_element(row, end) - row));
    }
  }
  return tokens;
}

// Moves the decoder memory of the chunk in slot from to slot to: its cross rows and its first rows self rows. The
// device must be idle.
void Transcriber::Model::move_chunk(int from, int to, int rows) {
  const auto& memory = group_->memory;
  const std::unique_ptr<ggml_context, decltype(&ggml_free)> views{
      ggml_init({4 * kMaxDecoderLayers * 2 * ggml_tensor_overhead(), nullptr, true}), ggml_free};
  if (!views) throw std::runtime_error("Cohere graph context allocation failed");
  const auto copy = [&](Tensor* whole, size_t slot, size_t bytes) {
    const auto values = static_cast<int64_t>(bytes / ggml_element_size(whole));
    auto* source = ggml_view_1d(views.get(), whole, values, from * slot);
    auto* target = ggml_view_1d(views.get(), whole, values, to * slot);
    for (auto* view : {source, target}) {
      if (ggml_backend_view_init(view) != GGML_STATUS_SUCCESS) throw std::runtime_error("cannot move Cohere memory");
    }
    ggml_backend_tensor_copy(source, target);
  };
  for (int layer = 0; layer < decoder_layers_; ++layer) {
    for (auto* cross : memory.cross[layer]) {
      const auto slot = ggml_nbytes(cross) / memory.slots;
      copy(cross, slot, slot);
    }
    for (auto* self : memory.self[layer]) copy(self, kContext * self->nb[1], rows * self->nb[1]);
  }
}

// A failed chunk may have written nonfinite KV rows. Clear its whole slot before it is reused.
void Transcriber::Model::clear_chunk(size_t slot) {
  const auto& memory = group_->memory;
  for (int layer = 0; layer < decoder_layers_; ++layer) {
    for (auto* rows : {memory.cross[layer][0], memory.cross[layer][1],
                       memory.self[layer][0], memory.self[layer][1]}) {
      const auto bytes = ggml_nbytes(rows) / memory.slots;
      ggml_backend_tensor_memset(rows, 0, slot * bytes, bytes);
    }
  }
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

std::vector<int32_t> Transcriber::Model::prompt_tokens(std::string_view language, std::string_view mode) const {
  const std::string lang = language.empty() || language == "auto" ? "unklang" : std::string(language);
  const std::string transcript_mode = mode.empty() ? "verbatim" : std::string(mode);
  std::vector<int32_t> prompt;
  for (const auto& token : {std::string("▁"), std::string("<|startofcontext|>"),
                           std::string("<|startoftranscript|>"), std::string("<|pnc|>"),
                           "<|" + transcript_mode + "|>", "<|" + lang + "|>"}) {
    prompt.push_back(vocab_.at(token).get<int32_t>());
  }
  if (prompt.size() != kPromptTokens) throw std::logic_error("unexpected Cohere prompt length");
  return prompt;
}

std::vector<std::string> Transcriber::Model::run_chunks(std::span<const std::span<const float>> chunks,
                                                        std::string_view language, std::string_view mode,
                                                        const std::function<bool()>& cancelled,
                                                        const Transcriber::ChunkText& text, bool partial,
                                                        TimingScores* timing) {
  if (chunks.empty() || chunks.size() > Transcriber::kBatchChunks || (timing && chunks.size() != 1)) {
    throw std::logic_error("Cohere transcribes 1 to 8 chunks at once, and times one");
  }
  std::vector<int64_t> frames;
  for (const auto& pcm : chunks) {
    if (pcm.size() < 2 * kHop || pcm.size() > kMaxSamples ||
        !std::all_of(pcm.begin(), pcm.end(), [](float sample) { return std::isfinite(sample); })) {
      throw std::invalid_argument("Cohere requires finite 16 kHz audio lasting 0.02 to 35 seconds");
    }
    frames.push_back(encoder_frames(static_cast<int64_t>(pcm.size()) / kHop));
  }
  const auto prompt = prompt_tokens(language, mode);
  std::vector<std::string> texts;
  guarded(cancelled, [&] { texts = transcribe(chunks, frames, prompt, cancelled, text, partial, timing); });
  return texts;
}

std::string Transcriber::Model::run_beam(std::span<const float> pcm, std::string_view language,
                                         std::string_view mode, int beams, const std::function<bool()>& cancelled,
                                         const std::function<void(std::string_view)>& progress,
                                         TimingScores* timing) {
  if (beams < 2 || beams > kMaxBeams) throw std::invalid_argument("Cohere beam size must be 1 to 8");
  if (pcm.size() < 2 * kHop || pcm.size() > kMaxSamples ||
      !std::all_of(pcm.begin(), pcm.end(), [](float sample) { return std::isfinite(sample); })) {
    throw std::invalid_argument("Cohere requires finite 16 kHz audio lasting 0.02 to 35 seconds");
  }
  const auto prompt = prompt_tokens(language, mode);
  const std::array<int64_t, 1> frames{encoder_frames(static_cast<int64_t>(pcm.size()) / kHop)};
  std::string text;
  guarded(cancelled, [&] {
    place_chunks(frames, beams);
    auto& group = *group_;
    encode(features(pcm), 0, [&] {
      if (group.first.chunks == 0) decoder_pass(group.first, 0, 1, kPromptTokens, first_run_);
      if (group.beam_step.chunks == 0) beam_pass(group.beam_step, beams, beam_step_run_);
    }, timing);
    text = decode(beam_search(beams, prompt, cancelled, progress), 0);
  });
  return text;
}

TimingScores Transcriber::Model::score(std::span<const float> pcm, const std::function<bool()>& cancelled) {
  if (pcm.size() < 2 * kHop || pcm.size() > kMaxSamples ||
      !std::all_of(pcm.begin(), pcm.end(), [](float sample) { return std::isfinite(sample); })) {
    throw std::invalid_argument("Cohere requires finite 16 kHz audio lasting 0.02 to 35 seconds");
  }
  TimingScores scores;
  guarded(cancelled, [&] {
    if (!group_) group_ = std::make_unique<GroupGraphs>();
    encode(features(pcm), -1, {}, &scores);
  });
  return scores;
}

const WordTimer& Transcriber::Model::timer() {
  if (!timer_) timer_ = std::make_unique<WordTimer>(timing_sources_[0], timing_sources_[1], timing_sources_[2]);
  return *timer_;
}

// Runs work with the ggml CPU backend's abort callback set to cancelled.
void Transcriber::Model::guarded(const std::function<bool()>& cancelled, const std::function<void()>& work) {
  struct ResetAbort {
    ggml_backend_t backend;
    SetAbortCallback set;
    ~ResetAbort() { set(backend, nullptr, nullptr); }
  } abort{backend_.get(), set_abort_callback_};
  set_abort_callback_(
      abort.backend,
      [](void* data) {
        const auto& callback = *static_cast<const std::function<bool()>*>(data);
        return callback && callback();
      },
      const_cast<std::function<bool()>*>(&cancelled));
  try {
    work();
  } catch (...) {
    // The kept memory and graphs carry over to the next group of the same shape. A failed run may have left
    // unfinished or nonfinite rows in the memory, so the next run places it again, clears it and rebuilds the graphs.
    if (group_) {
      group_->memory.frames = 0;
      group_->encoder.mel_frames.clear();
    }
    throw;
  }
}

// Greedy decoding of a group of chunks of encoder frames frames. The first chunk is encoded and its prompt decoded
// alone, so its text starts as soon as it would alone; then the other chunks are encoded, each into its own slot of
// the decoder memory, and their prompts decoded together. Every later step feeds each unfinished chunk's newest token
// in one pass. A chunk leaves the group at the end of its transcript: the last unfinished chunk moves into its slot,
// and the steps are built again for one chunk fewer.
std::vector<std::string> Transcriber::Model::transcribe(std::span<const std::span<const float>> chunks,
                                                        std::span<const int64_t> frames,
                                                        const std::vector<int32_t>& prompt,
                                                        const std::function<bool()>& cancelled,
                                                        const Transcriber::ChunkText& text, bool partial,
                                                        TimingScores* timing, const PauseDecode& pause) {
  const auto limit = [] {
    return std::runtime_error("Cohere transcription reached its token limit before end of transcript");
  };
  const auto check_cancelled = [&] {
    if (cancelled && cancelled()) throw std::runtime_error("Cohere transcription cancelled");
  };
  const int count = static_cast<int>(chunks.size());
  place_chunks(frames, 1);
  auto& group = *group_;

  std::vector<std::vector<int32_t>> ids(count, prompt);
  std::vector<bool> ended(count, false);
  std::vector<int> held(count);  // the chunk in each slot; slots 0 to active - 1 hold the unfinished chunks
  std::iota(held.begin(), held.end(), 0);
  int active = count;
  // Takes the greedy tokens of the chunks in slots from first: a chunk ends at end of text and otherwise gains its
  // token. Returns whether a chunk ended.
  const auto take = [&](std::span<const int32_t> next, int first) {
    bool any = false;
    for (size_t i = 0; i < next.size(); ++i) {
      const auto chunk = held[first + i];
      if (next[i] == kEndOfText) {
        ended[chunk] = any = true;
        if (text) text(chunk, decode(ids[chunk], kPromptTokens), true);
        continue;
      }
      ids[chunk].push_back(next[i]);
      if (text && partial) text(chunk, decode(ids[chunk], kPromptTokens), false);
    }
    return any;
  };
  // Moves the last unfinished chunk into each slot an ended chunk left, so the unfinished chunks keep the first slots.
  // rows is how many self-attention rows each chunk has filled. The device must be idle.
  const auto drop_ended = [&](int rows) {
    const int before = active;
    for (int slot = 0; slot < active; ++slot) {
      if (!ended[held[slot]]) continue;
      while (active > slot + 1 && ended[held[active - 1]]) --active;
      if (active == slot + 1) {
        active = slot;
        break;
      }
      move_chunk(active - 1, slot, rows);
      held[slot] = held[--active];
    }
    if (active < before && active > 0 && group.memory.masked) {
      std::vector<int64_t> kept;
      for (int slot = 0; slot < active; ++slot) kept.push_back(frames[held[slot]]);
      set_cross_masks(kept);
    }
  };

  // The first chunk is encoded and its prompt decoded alone, so its text starts as soon as it would alone. The other
  // decoder graphs are built while the second chunk is encoded, and each later chunk's features are computed while
  // the chunk before it is encoded.
  encode(features(chunks[0]), 0, [&] {
    if (!decoder_matches(group.first, 0, 1)) decoder_pass(group.first, 0, 1, kPromptTokens, first_run_);
    if (count == 1) build_steps(1);
  }, timing);
  check_cancelled();
  take(predict(group.first, prompt, 0), 0);
  if (count > 1) {
    auto following = features(chunks[1]);
    for (int chunk = 1; chunk < count; ++chunk) {
      check_cancelled();
      const auto mel = std::move(following);
      encode(mel, chunk, [&] {
        if (chunk == 1) {
          if (!decoder_matches(group.rest, 1, count - 1)) {
            decoder_pass(group.rest, 1, count - 1, kPromptTokens, rest_run_);
          }
          build_steps(count);
        }
        if (chunk + 1 < count) following = features(chunks[chunk + 1]);
      });
    }
    check_cancelled();
    std::vector<int32_t> prompts;
    for (int chunk = 1; chunk < count; ++chunk) prompts.insert(prompts.end(), prompt.begin(), prompt.end());
    take(predict(group.rest, prompts, 0), 1);
  }
  // Every unfinished chunk holds the same number of tokens, so each step feeds all their newest at one position.
  int position = kPromptTokens;
  drop_ended(position);
  const auto newest = [&] {
    std::vector<int32_t> tokens;
    for (int slot = 0; slot < active; ++slot) tokens.push_back(ids[held[slot]].back());
    return tokens;
  };
  const auto finish = [&] {
    std::vector<std::string> texts;
    for (const auto& sequence : ids) texts.push_back(decode(sequence, kPromptTokens));
    return texts;
  };
  const auto paused = [&] {
    return pause && pause(std::span(held).first(active), ids);
  };
  if (!queue_steps_) {
    while (active > 0) {
      check_cancelled();
      if (paused()) return {};
      build_steps(active);
      const bool any = take(predict(group.steps[0], newest(), position), 0);
      ++position;
      if (any) drop_ended(position);
      if (active > 0 && position + 1 >= kContext) throw limit();
    }
    return finish();
  }
  // Each step is queued before the host waits for the pass before it, so the accelerator does not wait for the host
  // between steps. A pass writes its greedy tokens into the slot the queued step reads. The host still reads every
  // pass's scores and picks the tokens itself. Where the device broke a tie between equal scores differently, the
  // queued step runs again with the host's tokens, so the transcript is the one host-chosen tokens give. When a chunk
  // ends, the queued step is dropped and the queue starts again without that chunk.
  auto* backend = accelerator_.get();
  using Event = std::unique_ptr<ggml_backend_event, decltype(&ggml_backend_event_free)>;
  std::array<Event, 2> done{Event{ggml_backend_event_new(ggml_backend_get_device(backend)), ggml_backend_event_free},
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
  while (active > 0) {
    check_cancelled();
    if (paused()) return {};
    build_steps(active);
    auto& steps = group.steps;
    if (!step_run_.direct() || !queued_step_run_.direct()) {
      // Without one backend for the whole step, the host waits for every step.
      const bool any = take(predict(steps[0], newest(), position), 0);
      ++position;
      if (any) drop_ended(position);
      if (active > 0 && position + 1 >= kContext) throw limit();
      continue;
    }
    // The host's newest tokens start the queue.
    const auto start = newest();
    ggml_backend_tensor_set(group.memory.next[0], start.data(), 0, start.size() * sizeof(int32_t));
    set_inputs(steps[0], {}, position);
    steps[0].run->start(steps[0].build.graph);
    ggml_backend_event_record(done[0].get(), backend);
    DecoderPass* pending = &steps[0];
    ggml_backend_event_t pending_done = done[0].get();
    for (int slot = 1;; slot ^= 1) {
      check_cancelled();
      // pending feeds the tokens at position and predicts those the queued step feeds at position + 1.
      DecoderPass* queued = nullptr;
      if (position + 2 < kContext) {
        queued = &steps[slot];
        set_inputs(*queued, {}, position + 1);
        queued->run->start(queued->build.graph);
        ggml_backend_event_record(done[slot].get(), backend);
      }
      ggml_backend_event_synchronize(pending_done);
      const auto next = greedy_tokens(*pending);
      ++position;
      if (take(next, 0)) {
        ggml_backend_synchronize(backend);
        drop_ended(position);
        break;
      }
      if (!queued) {
        check_device();
        throw limit();
      }
      if (paused()) {
        // The speculative step may have written the next KV row. The first shared step overwrites that row.
        check_device();
        return {};
      }
      std::vector<int32_t> chosen(next.size());
      ggml_backend_tensor_get(pending->next, chosen.data(), 0, chosen.size() * sizeof(int32_t));
      if (chosen != next) {
        ggml_backend_synchronize(backend);
        ggml_backend_tensor_set(pending->next, next.data(), 0, next.size() * sizeof(int32_t));
        // The pass may have reused the memory of its inputs, so they are set again.
        set_inputs(*queued, {}, position);
        queued->run->start(queued->build.graph);
        ggml_backend_event_record(done[slot].get(), backend);
      }
      pending = queued;
      pending_done = done[slot].get();
    }
    if (active > 0 && position + 1 >= kContext) {
      check_device();
      throw limit();
    }
  }
  check_device();
  return finish();
}

// Places a larger decoder memory, for slots chunks of up to frames encoder frames each, and moves the chunks of the
// first rows.size() slots into it: their cross rows and their first rows[i] self rows. The device must be idle.
void Transcriber::Model::grow_memory(int64_t frames, int slots, std::span<const int> rows) {
  auto& group = *group_;
  // The old memory and its buffer stay until their rows are copied.
  const DecoderMemory old = std::move(group.memory);
  const auto old_buffer = std::move(memory_buffer_);
  group.memory = {};
  place_memory(frames, slots, true);
  const auto& memory = group.memory;
  const auto live = rows.size();
  if (live == 0) return;
  const std::unique_ptr<ggml_context, decltype(&ggml_free)> views{
      ggml_init({(live * 8 + live) * 4 * kMaxDecoderLayers * ggml_tensor_overhead(), nullptr, true}), ggml_free};
  if (!views) throw std::runtime_error("Cohere graph context allocation failed");
  const auto copy = [&](Tensor* from, Tensor* to, size_t source, size_t target, size_t bytes) {
    const auto values = static_cast<int64_t>(bytes / ggml_element_size(from));
    auto* a = ggml_view_1d(views.get(), from, values, source);
    auto* b = ggml_view_1d(views.get(), to, values, target);
    for (auto* view : {a, b}) {
      if (ggml_backend_view_init(view) != GGML_STATUS_SUCCESS) throw std::runtime_error("cannot move Cohere memory");
    }
    ggml_backend_tensor_copy(a, b);
  };
  for (int layer = 0; layer < decoder_layers_; ++layer) {
    for (int i = 0; i < 2; ++i) {
      // Cross rows run slot after slot, head after head, frames rows per head, so each head's rows move on their own.
      auto* from = old.cross[layer][i];
      auto* to = memory.cross[layer][i];
      if (frames == old.frames) {
        copy(from, to, 0, 0, live * 8 * frames * from->nb[1]);
      } else {
        for (size_t slot = 0; slot < live; ++slot) {
          for (size_t head = 0; head < 8; ++head) {
            copy(from, to, (slot * 8 + head) * old.frames * from->nb[1], (slot * 8 + head) * frames * to->nb[1],
                 old.frames * from->nb[1]);
          }
        }
      }
      auto* self_from = old.self[layer][i];
      auto* self_to = memory.self[layer][i];
      for (size_t slot = 0; slot < live; ++slot) {
        const auto first = slot * kContext * self_from->nb[1];
        copy(self_from, self_to, first, first, rows[slot] * self_from->nb[1]);
      }
    }
  }
}

// Greedy decoding of chunks that come and go: the shared batch. Every step feeds the newest token of each chunk in
// flight, chunk i in slot i at its own position, in one decoder pass. Between steps, chunks that ended or were cancelled
// leave, the last chunk moving into each slot they free, and waiting chunks join: each is encoded into the next free
// slot, then their prompts are decoded together. The first chunks get memory of their own shape, as run_chunks gives
// them. When joining chunks do not fit, new slots accommodate the longest supported chunk so active audio stays
// in place on subsequent arrivals. A memory of batch_slots_ slots is reused when a new batch starts.
// When one recording starts alone, it uses the same steps as run_chunks until another request is ready.
void Transcriber::Model::run_batch(Transcriber::BatchFeed& feed) {
  struct Live {
    uint64_t id;
    std::vector<int32_t> ids;  // the prompt, then the generated tokens; the newest one is fed at the next step
    int64_t frames;            // encoder frames
    bool partial;
  };
  // The position of a chunk's next token, which is also how many of its self rows are filled.
  const auto position = [](const Live& chunk) { return static_cast<int>(chunk.ids.size()) - 1; };
  std::vector<Live> live;  // live[i] holds slot i
  std::vector<Transcriber::BatchChunk> joining;
  std::vector<bool> gone;
  if (!group_) group_ = std::make_unique<GroupGraphs>();
  const auto cross_masks = [&] {
    if (live.empty()) return;
    std::vector<int64_t> frames;
    for (const auto& chunk : live) frames.push_back(chunk.frames);
    set_cross_masks(frames);
  };
  // Drops the chunks marked gone, moving the last chunk in flight into each slot they free. The device must be idle.
  const auto leave = [&] {
    auto active = live.size();
    for (size_t slot = 0; slot < active; ++slot) {
      if (!gone[slot]) continue;
      while (active > slot + 1 && gone[active - 1]) --active;
      if (active == slot + 1) {
        active = slot;
        break;
      }
      move_chunk(static_cast<int>(active - 1), static_cast<int>(slot), position(live[active - 1]));
      live[slot] = std::move(live[active - 1]);
      gone[slot] = false;
      --active;
    }
    live.resize(active);
    gone.assign(active, false);
    cross_masks();
  };
  // Takes the greedy tokens of the chunks in slots from first: a chunk ends at end of text and otherwise gains its
  // token. A chunk that would pass the last position fails. Returns whether a chunk left.
  const auto take = [&](std::span<const int32_t> next, size_t first) {
    bool any = false;
    for (size_t i = 0; i < next.size(); ++i) {
      auto& chunk = live[first + i];
      if (next[i] < 0) {
        clear_chunk(first + i);
        gone[first + i] = any = true;
        feed.failed(chunk.id, "nonfinite Cohere logits");
        continue;
      }
      if (next[i] == kEndOfText) {
        gone[first + i] = any = true;
        feed.text(chunk.id, decode(chunk.ids, kPromptTokens), true);
        continue;
      }
      chunk.ids.push_back(next[i]);
      if (position(chunk) + 1 >= kContext) {
        gone[first + i] = any = true;
        feed.failed(chunk.id, "Cohere transcription reached its token limit before end of transcript");
        continue;
      }
      if (chunk.partial) feed.text(chunk.id, decode(chunk.ids, kPromptTokens), false);
    }
    return any;
  };
  try {
    for (;;) {
      bool cancelled = false;
      for (size_t slot = 0; slot < live.size(); ++slot) {
        if (!feed.cancelled(live[slot].id)) continue;
        gone[slot] = cancelled = true;
        feed.failed(live[slot].id, "Cohere transcription cancelled");
      }
      if (cancelled) leave();
      joining.clear();
      if (live.size() < batch_slots_) joining = feed.take(batch_slots_ - live.size());
      if (joining.empty() && live.empty()) return;
      std::vector<int64_t> frames;
      std::vector<std::vector<int32_t>> prompts;
      for (auto it = joining.begin(); it != joining.end();) {
        const auto& pcm = it->pcm;
        try {
          if (pcm.size() < 2 * kHop || pcm.size() > kMaxSamples ||
              !std::all_of(pcm.begin(), pcm.end(), [](float sample) { return std::isfinite(sample); })) {
            throw std::invalid_argument("Cohere requires finite 16 kHz audio lasting 0.02 to 35 seconds");
          }
          Transcriber::validate_options(it->language, it->mode);
          prompts.push_back(prompt_tokens(it->language, it->mode));
        } catch (const std::exception& error) {
          feed.failed(it->id, error.what());
          it = joining.erase(it);
          continue;
        }
        frames.push_back(encoder_frames(static_cast<int64_t>(pcm.size()) / kHop));
        ++it;
      }
      auto& memory = group_->memory;
      const bool kept = memory.frames > 0 && memory.slots == static_cast<int>(batch_slots_) &&
                        memory.masked && memory.beams == 1;
      const bool alone = live.empty() && !joining.empty() && joining.size() <= Transcriber::kBatchChunks &&
                         std::all_of(joining.begin(), joining.end(), [&](const auto& chunk) {
                           return chunk.request == joining[0].request && chunk.partial == joining[0].partial;
                         });
      if (!kept && alone && !feed.waiting()) {
        // One recording's chunks alone, as run_chunks decodes them.
        std::vector<std::span<const float>> parts;
        for (const auto& chunk : joining) parts.push_back(chunk.pcm);
        const auto text = [&](size_t chunk, std::string_view decoded, bool final) {
          feed.text(joining[chunk].id, decoded, final);
        };
        const auto pause = [&](std::span<const int> held, std::vector<std::vector<int32_t>>& ids) {
          if (!feed.waiting()) return false;
          for (const auto chunk : held) {
            live.push_back({joining[chunk].id, std::move(ids[chunk]), frames[chunk], joining[chunk].partial});
          }
          gone.assign(live.size(), false);
          return true;
        };
        const auto cancelled = [&] { return feed.cancelled(joining[0].id); };
        guarded(cancelled, [&] {
          transcribe(parts, frames, prompts[0], cancelled, text, joining[0].partial, nullptr, pause);
        });
        for (const auto& chunk : joining) {
          if (feed.cancelled(chunk.id)) feed.failed(chunk.id, "Cohere transcription cancelled");
        }
        joining.clear();
        continue;
      }
      if (!joining.empty()) {
        const auto first = live.size();
        const auto count = live.size() + joining.size();
        const auto longest = *std::max_element(frames.begin(), frames.end());
        if (live.empty() && !kept) {
          place_chunks(frames, 1);
        } else if (static_cast<size_t>(memory.slots) < count || memory.frames < longest || !memory.masked) {
          std::vector<int> rows;
          for (const auto& chunk : live) rows.push_back(position(chunk));
          const auto slots = std::clamp<size_t>(2 * static_cast<size_t>(memory.slots), count, batch_slots_);
          grow_memory(widest_frames_, static_cast<int>(slots), rows);
        }
        auto& group = *group_;
        for (size_t i = 0; i < joining.size(); ++i) {
          live.push_back({joining[i].id, prompts[i], frames[i], joining[i].partial});
        }
        gone.assign(live.size(), false);
        cross_masks();
        // Match spectrogram shapes within each encoder pass. A clip's unpadded frames and convolution boundaries
        // are the same as if it ran on its own. Limit the total audio in a pass to bound its workspace.
        constexpr size_t kEncoderBatchSamples = 2 * kMaxSamples;
        std::vector<std::vector<int>> encoder_batches;
        std::vector<bool> assigned(joining.size(), false);
        for (size_t next = 0; next < joining.size(); ++next) {
          if (assigned[next]) continue;
          const auto length = joining[next].pcm.size() / kHop;
          auto& batch = encoder_batches.emplace_back();
          size_t samples = 0;
          for (size_t i = next; i < joining.size() && batch.size() < Transcriber::kBatchChunks; ++i) {
            const auto pcm = joining[i].pcm;
            if (assigned[i] || pcm.size() / kHop != length || samples + pcm.size() > kEncoderBatchSamples) continue;
            assigned[i] = true;
            samples += pcm.size();
            batch.push_back(static_cast<int>(first + i));
          }
        }
        const auto prepare = [&](const std::vector<int>& slots) {
          std::vector<std::vector<float>> mels;
          for (const int slot : slots) mels.push_back(features(joining[slot - first].pcm));
          return mels;
        };
        auto following = prepare(encoder_batches.front());
        for (size_t i = 0; i < encoder_batches.size(); ++i) {
          const auto mels = std::move(following);
          encode_batch(mels, encoder_batches[i], [&] {
            if (i + 1 < encoder_batches.size()) following = prepare(encoder_batches[i + 1]);
          });
        }
        joining.clear();
        auto& prompt = group.rest;
        const auto added = static_cast<int>(count - first);
        if (!decoder_matches(prompt, static_cast<int>(first), added)) {
          decoder_pass(prompt, static_cast<int>(first), added, kPromptTokens, rest_run_);
        }
        std::vector<int32_t> tokens;
        for (const auto& ids : prompts) tokens.insert(tokens.end(), ids.begin(), ids.end());
        if (take(predict(prompt, tokens, 0, true), first)) leave();
      }
      if (live.empty()) continue;
      build_steps(static_cast<int>(live.size()), true);
      std::vector<int32_t> newest;
      std::vector<int> starts;
      for (const auto& chunk : live) {
        newest.push_back(chunk.ids.back());
        starts.push_back(position(chunk));
      }
      if (take(predict(group_->steps[0], newest, starts, true), 0)) leave();
    }
  } catch (const std::exception& error) {
    // A failed pass may have left unfinished or nonfinite rows in the memory, so the next batch places it again.
    group_->memory.frames = 0;
    group_->encoder.mel_frames.clear();
    for (const auto& chunk : live) feed.failed(chunk.id, error.what());
    for (const auto& chunk : joining) feed.failed(chunk.id, error.what());
  }
}

// Beam search over the decoder, with the scoring and stopping rule of Transformers' default beam search, for the
// given beam width, over the chunk the memory holds. Every step extends each of the beams best hypotheses, keeps the
// 2 * beams best extensions by summed log-probability, and moves those among the first beams ranks that end the
// transcript to the finished list, scored per generated token. It stops once no running hypothesis, scored at its
// current length, can beat the worst of beams finished ones, and returns the best finished hypothesis's tokens. At the
// context limit the running hypotheses are dropped, as greedy decoding fails there too: with none finished, the
// transcription fails.
std::vector<int32_t> Transcriber::Model::beam_search(int beams, const std::vector<int32_t>& prompt,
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
  const auto vocab = static_cast<int>(tokens_.size());
  const int keep = 2 * beams;
  auto& prefill = group_->first;
  auto& step = group_->beam_step;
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
    const StepInputs inputs(0, kPromptTokens, 0, 1);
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

std::vector<std::string> Transcriber::run_chunks(std::span<const std::span<const float>> chunks,
                                                 std::string_view language, std::string_view mode,
                                                 const std::function<bool()>& cancelled, const ChunkText& text,
                                                 bool partial) {
  validate_options(language, mode);
  return model_->run_chunks(chunks, language, mode, cancelled, text, partial);
}

void Transcriber::run_batch(BatchFeed& feed) { model_->run_batch(feed); }

std::string Transcriber::run(std::span<const float> pcm, std::string_view language, std::string_view mode, int beams,
                             const std::function<bool()>& cancelled,
                             const std::function<void(std::string_view)>& progress, TimingScores* timing) {
  validate_options(language, mode);
  if (beams < 1 || beams > kMaxBeams) throw std::invalid_argument("Cohere beam size must be 1 to 8");
  if (beams > 1) return model_->run_beam(pcm, language, mode, beams, cancelled, progress, timing);
  const std::array<std::span<const float>, 1> chunk{pcm};
  ChunkText text;
  if (progress) {
    text = [&](size_t, std::string_view decoded, bool final) {
      if (!final) progress(decoded);
    };
  }
  return model_->run_chunks(chunk, language, mode, cancelled, text, static_cast<bool>(progress), timing).front();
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

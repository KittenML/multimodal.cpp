#include "language.h"
#include "transcribe.h"

#include "bf16_matmul.h"
#include "decoder_io.h"
#include "cpu_backend.h"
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
#include <fstream>
#include <numbers>
#include <numeric>
#include <optional>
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

size_t read_at(void* source, void* output, uint64_t offset, size_t length) {
  auto& file = *static_cast<std::ifstream*>(source);
  file.seekg(static_cast<std::streamoff>(offset));
  file.read(static_cast<char*>(output), static_cast<std::streamsize>(length));
  return static_cast<size_t>(file.gcount());
}

constexpr int kGraphSize = 16384;
constexpr int kMaxDecoderLayers = 8;
// Decoder positions per transcription, prompt included. It bounds the transcript and sizes the self-attention cache.
constexpr int kContext = 512;
constexpr int kPromptTokens = 6;
constexpr int kEndOfText = 3;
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

// The conformer convolution module's gate and depthwise convolution over frames, as one CPU operation.
// src[0] is the first pointwise convolution's output, [2 * channels, frames]: the first half of each frame is
// gated by the sigmoid of the second half. src[1] holds the F16 weights, taps per channel. dst is
// [channels, frames], the layout the next operations read.
// It gives the same values as the CPU backend's sigmoid, multiply and ggml_conv_2d_dw graph on x86 and on Arm
// without SVE: that graph rounds the gated values to F16 for its im2col matrix, and ggml_vec_dot_f16 sums each
// output's taps from first to last in double there. ggml's SVE and RISC-V vector builds sum the taps in F32
// instead, so on those CPUs the last bits can differ from that graph.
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
// It gives the values of ggml_conv_2d_dw on the CPU backend on x86 and on Arm without SVE: inputs rounded to F16
// and each output's taps summed in double, row by row, without the im2col matrix, which held nine F16 copies of
// the input. As in gated_depthwise, ggml's SVE and RISC-V vector builds sum in F32, so the last bits can differ.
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

}  // namespace

// What the decoder reads besides its weights while it transcribes one chunk, placed in the model's memory buffer
// on the weights' backend. cross holds each layer's keys and values of the encoded audio, computed once with the
// encoder. self holds each layer's keys and values for every decoder position, [head, kContext, kv heads],
// so a step computes them only for its new tokens.
struct DecoderMemory {
  std::unique_ptr<ggml_context, decltype(&ggml_free)> ctx{nullptr, ggml_free};
  std::array<std::array<Tensor*, 2>, kMaxDecoderLayers> cross{};
  std::array<std::array<Tensor*, 2>, kMaxDecoderLayers> self{};
  // Two one-token slots on the device: a queued pass writes its greedy token into one and the next pass reads it.
  std::array<Tensor*, 2> next{};
};

// A decoder graph for a fixed number of new tokens. It is built and allocated once per chunk and run
// for every step, so only its inputs change: the token IDs, their positions, which are also the cache
// rows their keys and values go to, and the mask over the cache rows each token may attend to.
struct DecoderPass {
  Graph build;
  Executor* run = nullptr;
  Tensor* tokens = nullptr;
  Tensor* positions = nullptr;
  Tensor* mask = nullptr;
  Tensor* logits = nullptr;
  // The device slot this pass writes its greedy token into, when it feeds a queued pass.
  Tensor* next = nullptr;
};

class Transcriber::Model {
 public:
  Model(const std::filesystem::path& path, int threads, Backend accelerator, std::string_view checkpoint);
  std::string run(std::span<const float> pcm, std::string_view language, std::string_view mode,
                  const std::function<bool()>& cancelled, const std::function<void(std::string_view)>& progress);
  std::vector<std::string> run_chunks(std::span<const std::span<const float>> chunks, std::string_view language,
                                      std::string_view mode, const std::function<bool()>& cancelled);
  bool batches_chunks() const { return !accelerator_; }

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
  Tensor* attention_projection(ggml_context* g, Tensor* projected, int head, const std::string& norm_name,
                               Tensor* positions);
  Tensor* attention(ggml_context* g, Tensor* x, const std::string& name,
                    int kv_heads, Tensor* positions, Tensor* mask, bool encoder,
                    const std::array<Tensor*, 2>& cached = {});
  Tensor* self_attention(ggml_context* g, Tensor* x, const std::string& name, Tensor* positions,
                         Tensor* mask, const std::array<Tensor*, 2>& cache);
  std::array<Tensor*, 2> cross_keys_values(ggml_context* g, Tensor* encoded, int layer);
  Tensor* convolution(ggml_context* g, Tensor* x, const std::string& name);
  Tensor* subsample(ggml_context* g, Tensor* x);
  Tensor* encoder(ggml_context* g, Tensor* audio, Tensor** positions);
  Tensor* decoder(ggml_context* g, Tensor* input, Tensor* positions, Tensor* mask, const DecoderMemory& memory);
  Tensor* decoder_batch(ggml_context* g, Tensor* input, Tensor* positions, Tensor* mask,
                        std::span<const DecoderMemory* const> memories, int count);
  void check_tensors();
  DecoderMemory encode(std::span<const float> pcm, Graph& build, size_t slot = 0);
  DecoderPass decoder_pass(const DecoderMemory& memory, int count, Executor& run, Tensor* input = nullptr,
                           Tensor* next = nullptr);
  DecoderPass decoder_batch_pass(std::span<const DecoderMemory* const> memories, int count, Executor& run);
  void set_inputs(DecoderPass& pass, std::span<const int32_t> tokens, int position, int count);
  int greedy_token(DecoderPass& pass, int64_t chunk = 0);
  std::vector<int32_t> prompt_tokens(std::string_view language, std::string_view mode) const;
  int predict(DecoderPass& pass, std::span<const int32_t> tokens, int position);
  std::string generate(const DecoderMemory& memory, std::vector<int32_t>& prompt, size_t start,
                       const std::function<bool()>& cancelled, const std::function<void(std::string_view)>& progress);
  std::string decode(const std::vector<int32_t>& ids, size_t start) const;

  Backend backend_{init_cpu_backend(), ggml_backend_free};
  SetAbortCallback set_abort_callback_ = nullptr;
  Backend accelerator_;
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
  std::unique_ptr<ggml_backend_buffer, decltype(&ggml_backend_buffer_free)> group_buffer_{
      nullptr, ggml_backend_buffer_free};
  std::unique_ptr<ggml_context, decltype(&ggml_free)> vector_ctx_{nullptr, ggml_free};
  std::unique_ptr<ggml_backend_buffer, decltype(&ggml_backend_buffer_free)> vector_buffer_{
      nullptr, ggml_backend_buffer_free};
  std::unique_ptr<ggml_backend_buffer, decltype(&ggml_backend_buffer_free)> buffer_{
      nullptr, ggml_backend_buffer_free};
  // Kept across chunks and requests: the decoder memory buffers, each of which grows to the longest chunk, and the
  // executors with their compute buffers. Chunks decoded together each use their own memory buffer.
  std::vector<std::unique_ptr<ggml_backend_buffer, decltype(&ggml_backend_buffer_free)>> memory_buffers_;
  Executor encoder_run_, prefill_run_, step_run_, queued_step_run_;
  // Whether decoder steps are queued on the accelerator one ahead of the host, with the device choosing each step's
  // token and the host checking it: for a device that shares memory with the host and has events.
  bool queue_steps_ = false;
  Json vocab_;
  std::vector<std::string> tokens_;
  std::vector<bool> special_;
  int encoder_width_ = 0;
  int encoder_layers_ = 0;
  int encoder_ffn_ = 0;
  int decoder_layers_ = 0;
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
  direct_cuda_ = accelerator_ && ggml_backend_is_cuda(accelerator_.get());
#endif
  if (accelerator_) {
    // A device that can use host memory as its buffers shares the host's memory, so setting a pass's inputs and
    // reading its scores are plain copies that do not wait for the device's queue, and the host can do them while
    // another pass runs.
    ggml_backend_dev_props props{};
    ggml_backend_dev_get_props(ggml_backend_get_device(accelerator_.get()), &props);
    queue_steps_ = props.caps.events && props.caps.buffer_from_host_ptr;
  }
  std::ifstream file(path, std::ios::binary | std::ios::ate);
  const auto length = file.tellg();
  if (length <= 0) throw std::runtime_error("cannot open Cohere GGUF");
  ggml_context* tensors = nullptr;
  const std::unique_ptr<gguf_context, decltype(&gguf_free)> pack(
      gguf_init_from_callback(read_at, &file, 1 << 20, static_cast<uint64_t>(length), {true, &tensors}),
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
  // 51 shared tensors, 33 per encoder layer and 18 per decoder layer.
  if (encoder_width_ % 8 || gguf_get_n_tensors(pack.get()) != 51 + 33 * encoder_layers_ + 18 * decoder_layers_) {
    throw std::runtime_error("Cohere GGUF tensors do not match its configuration");
  }
  const auto start = gguf_get_data_offset(pack.get());
  const auto last = gguf_get_n_tensors(pack.get()) - 1;
  const auto tail = gguf_get_tensor_size(pack.get(), last);
  const auto file_size = static_cast<uint64_t>(length);
  const auto last_offset = gguf_get_tensor_offset(pack.get(), last);
  const auto padding = (32 - tail % 32) % 32;
  if (start > file_size || last_offset > file_size - start ||
      tail > file_size - start - last_offset || padding != file_size - start - last_offset - tail) {
    throw std::runtime_error("invalid Cohere GGUF payload length");
  }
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
  auto* device = accelerator_ ? accelerator_.get() : backend_.get();
  // The groups are allocated first: allocating the weights and vectors sets their views into them.
  if (!groups_.empty()) {
    group_buffer_.reset(ggml_backend_alloc_ctx_tensors(group_ctx_.get(), device));
    if (!group_buffer_) throw std::runtime_error("cannot allocate Cohere weights");
    ggml_backend_buffer_set_usage(group_buffer_.get(), GGML_BACKEND_BUFFER_USAGE_WEIGHTS);
  }
  buffer_.reset(ggml_backend_alloc_ctx_tensors(weights_.get(), device));
  vector_buffer_.reset(ggml_backend_alloc_ctx_tensors(vector_ctx_.get(), device));
  if (!buffer_ || !vector_buffer_) throw std::runtime_error("cannot allocate Cohere weights");
  ggml_backend_buffer_set_usage(buffer_.get(), GGML_BACKEND_BUFFER_USAGE_WEIGHTS);
  ggml_backend_buffer_set_usage(vector_buffer_.get(), GGML_BACKEND_BUFFER_USAGE_WEIGHTS);
  std::vector<char> staging;
  std::vector<float> converted;
  for (int64_t i = 0; i <= last; ++i) {
    auto* tensor = by_name_.at(gguf_get_tensor_name(pack.get(), i));
    const auto size = ggml_nbytes(tensor);
    void* target = tensor->data;
    if (accelerator_) {
      staging.resize(size);
      target = staging.data();
    }
    if (read_at(&file, target, start + gguf_get_tensor_offset(pack.get(), i), size) != size) {
      throw std::runtime_error(std::string("cannot read Cohere tensor ") + tensor->name);
    }
    if (accelerator_) ggml_backend_tensor_set(tensor, staging.data(), 0, size);
    if (const auto copy = vectors_.find(tensor->name); copy != vectors_.end()) {
      converted.resize(tensor->ne[0]);
      ggml_bf16_to_fp32_row(static_cast<const ggml_bf16_t*>(target), converted.data(), tensor->ne[0]);
      ggml_backend_tensor_set(copy->second, converted.data(), 0, ggml_nbytes(copy->second));
    }
    if (const auto copy = halves_.find(tensor->name); copy != halves_.end()) {
      const auto count = ggml_nelements(tensor);
      converted.resize(count);
      std::vector<ggml_fp16_t> half(count);
      ggml_bf16_to_fp32_row(static_cast<const ggml_bf16_t*>(target), converted.data(), count);
      ggml_fp32_to_fp16_row(converted.data(), half.data(), count);
      ggml_backend_tensor_set(copy->second, half.data(), 0, ggml_nbytes(copy->second));
    }
  }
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
// projection is a view of its rows. x may hold several chunks' tokens as [width, tokens, chunks].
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
    outputs.push_back(ggml_view_3d(g, y, width, y->ne[1], y->ne[2], y->nb[1], y->nb[2], offset));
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
// [head, frames, heads].
Tensor* Transcriber::Model::attention_projection(ggml_context* g, Tensor* projected, int head,
                                                     const std::string& norm_name, Tensor* positions) {
  projected = ggml_view_3d(g, projected, head, projected->ne[0] / head, projected->ne[1], head * projected->nb[0],
                           projected->nb[1], 0);
  if (!norm_name.empty()) {
    projected = norm(g, projected, norm_name);
    if (positions) {
      projected = ggml_rope_ext(g, projected, positions, nullptr, head, GGML_ROPE_TYPE_NEOX, 0,
                               10000.f, 1.f, 0.f, 1.f, 0.f, 0.f);
    }
  }
  // With one frame, as in a decoder step, the permuted heads are already contiguous and need no copy.
  auto* heads = ggml_permute(g, projected, 0, 2, 1, 3);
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
// unused rows, so the graph keeps the same shapes at every step.
Tensor* Transcriber::Model::self_attention(ggml_context* g, Tensor* x, const std::string& name, Tensor* positions,
                                          Tensor* mask, const std::array<Tensor*, 2>& cache) {
  constexpr int heads = 8;
  constexpr int kv_heads = 4;
  const auto width = static_cast<int>(x->ne[0]);
  const int head = width / heads;
  const auto rows = projections(g, x, {{name + ".q_proj", heads * head}, {name + ".k_proj", kv_heads * head},
                                       {name + ".v_proj", kv_heads * head}});
  auto* q = attention_projection(g, rows[0], head, name + ".q_norm", positions);
  auto* k = attention_projection(g, rows[1], head, name + ".k_norm", positions);
  auto* v = attention_projection(g, rows[2], head, "", nullptr);
  // ggml_set_rows returns a view of the cache, so attention runs after the new rows are stored.
  auto* keys = ggml_set_rows(g, cache[0], k, positions);
  auto* values = ggml_set_rows(g, cache[1], v, positions);
  auto* y = ggml_flash_attn_ext(g, q, keys, values, mask, 1.f / std::sqrt(static_cast<float>(head)), 0.f, 0.f);
  y = ggml_reshape_2d(g, y, width, x->ne[1]);
  return linear(g, y, name + ".o_proj", width);
}

std::array<Tensor*, 2> Transcriber::Model::cross_keys_values(ggml_context* g, Tensor* encoded, int layer) {
  const auto name = std::string(kDecoder) + "layers." + std::to_string(layer) + ".cross_attention";
  return {attention_projection(g, linear(g, encoded, name + ".k_proj", 1024), 128, name + ".k_norm", nullptr),
          attention_projection(g, linear(g, encoded, name + ".v_proj", 1024), 128, "", nullptr)};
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
    } else {
      y = depthwise ? ggml_conv_2d_dw(g, w, input, stride, stride, padding, padding, 1, 1)
                    : ggml_conv_2d(g, w, input, stride, stride, padding, padding, 1, 1);
    }
    auto* b = vector_weight(name + ".bias", channels);
    return ggml_add(g, y, ggml_reshape_3d(g, b, 1, 1, channels));
  };
  x = ggml_silu(g, conv(x, 0, 3, 2, false));
  x = ggml_silu(g, conv(conv(x, 2, 3, 2, true), 3, 1, 1, false));
  x = ggml_silu(g, conv(conv(x, 5, 3, 2, true), 6, 1, 1, false));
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
  auto* w = ggml_reshape_4d(g, half_weight(name + ".depthwise_conv.weight", {9, 1, width}), 9, 1, 1, width);
  if (!accelerator_) {
    Tensor* args[] = {x, w};
    x = ggml_custom_4d(g, GGML_TYPE_F32, width, frames, 1, 1, args, 2, gated_depthwise, GGML_N_TASKS_MAX, nullptr);
  } else {
    auto* a = ggml_view_2d(g, x, width, frames, x->nb[1], 0);
    auto* b = ggml_view_2d(g, x, width, frames, x->nb[1], width * x->nb[0]);
    x = ggml_mul(g, a, ggml_sigmoid(g, b));
    x = ggml_cont(g, ggml_transpose(g, x));
    x = ggml_conv_2d_dw(g, w, ggml_reshape_4d(g, x, frames, 1, width, 1), 1, 1, 4, 0, 1, 1);
    x = ggml_cont(g, ggml_transpose(g, ggml_reshape_2d(g, x, frames, width)));
  }
  auto channel = [&](const char* suffix) { return vector_weight(name + suffix, width); };
  x = ggml_add(g, x, channel(".depthwise_conv.bias"));
  x = ggml_sub(g, x, channel(".batch_norm.running_mean"));
  auto* variance = ggml_scale_bias(g, channel(".batch_norm.running_var"), 1.f, 1e-5f);
  x = ggml_div(g, x, ggml_sqrt(g, variance));
  x = ggml_add(g, ggml_mul(g, x, channel(".batch_norm.weight")), channel(".batch_norm.bias"));
  return pointwise(ggml_silu(g, x), 2, width);
}

Tensor* Transcriber::Model::encoder(ggml_context* g, Tensor* audio, Tensor** positions_out) {
  auto* x = subsample(g, audio);
  auto* positions = *positions_out = ggml_new_tensor_1d(g, GGML_TYPE_I32, x->ne[1]);
  ggml_set_input(positions);
  for (int layer = 0; layer < encoder_layers_; ++layer) {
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
  }
  x = norm(g, x, "encoder.final_norm");
  return linear(g, x, std::string(kDecoder) + "encoder_bridge", 1024);
}

// Starts the encoder graph, built in build, which must outlive the run; encoder_run_.finish() waits for it. The
// decoder memory goes in memory buffer slot, so chunks decoded together each encode into their own slot.
DecoderMemory Transcriber::Model::encode(std::span<const float> pcm, Graph& build, size_t slot) {
  const auto* filters = weight("preprocessor.featurizer.fb", {257, 128});
  std::vector<ggml_bf16_t> mel_filters(257 * 128);
  ggml_backend_tensor_get(filters, mel_filters.data(), 0, ggml_nbytes(filters));
  const auto features = log_mel(pcm, mel_filters, threads_);
  auto* g = build.ctx.get();
  auto* audio = ggml_new_tensor_2d(g, GGML_TYPE_F32, kBins, static_cast<int64_t>(features.size() / kBins));
  ggml_set_input(audio);
  Tensor* positions = nullptr;
  auto* x = encoder(g, audio, &positions);
  const auto frames = x->ne[1];
  DecoderMemory memory;
  memory.ctx.reset(ggml_init({(4 * decoder_layers_ + 2) * ggml_tensor_overhead(), nullptr, true}));
  if (!memory.ctx) throw std::runtime_error("cannot allocate Cohere decoder memory context");
  // CUDA flash attention converts F32 keys and values to F16 at every call, so on CUDA they are stored as F16,
  // the same values, converted once.
  const auto type = direct_cuda_ ? GGML_TYPE_F16 : GGML_TYPE_F32;
  auto* m = memory.ctx.get();
  for (int layer = 0; layer < decoder_layers_; ++layer) {
    const auto cross = cross_keys_values(g, x, layer);
    auto& cache = memory.cross[layer];
    cache = {ggml_new_tensor(m, type, 4, cross[0]->ne), ggml_new_tensor(m, type, 4, cross[1]->ne)};
    build.add_output(ggml_cpy(g, cross[0], cache[0]));
    build.add_output(ggml_cpy(g, cross[1], cache[1]));
    for (auto& rows : memory.self[layer]) rows = ggml_new_tensor_3d(m, type, 128, kContext, 4);
  }
  if (queue_steps_) {
    for (auto& slot : memory.next) slot = ggml_new_tensor_1d(m, GGML_TYPE_I32, 1);
  }
  // The memory goes at the start of the slot's buffer, which grows first when this chunk needs more.
  auto* buffer_type = ggml_backend_get_default_buffer_type(accelerator_ ? accelerator_.get() : backend_.get());
  const auto alignment = ggml_backend_buft_get_alignment(buffer_type);
  size_t size = 0;
  for (auto* tensor = ggml_get_first_tensor(m); tensor; tensor = ggml_get_next_tensor(m, tensor)) {
    size += GGML_PAD(ggml_backend_buft_get_alloc_size(buffer_type, tensor), alignment);
  }
  while (memory_buffers_.size() <= slot) memory_buffers_.emplace_back(nullptr, ggml_backend_buffer_free);
  auto& memory_buffer = memory_buffers_[slot];
  if (!memory_buffer || ggml_backend_buffer_get_size(memory_buffer.get()) < size) {
    memory_buffer.reset();
    memory_buffer.reset(ggml_backend_buft_alloc_buffer(buffer_type, size));
    if (!memory_buffer) throw std::runtime_error("cannot allocate Cohere decoder memory");
  }
  auto placement = ggml_tallocr_new(memory_buffer.get());
  for (auto* tensor = ggml_get_first_tensor(m); tensor; tensor = ggml_get_next_tensor(m, tensor)) {
    if (ggml_tallocr_alloc(&placement, tensor) != GGML_STATUS_SUCCESS) {
      throw std::runtime_error("cannot place Cohere decoder memory");
    }
  }
  // Attention weights masked rows by zero, so unused cache rows must hold finite values.
  ggml_backend_buffer_clear(memory_buffer.get(), 0);
  encoder_run_.prepare(build.graph, accelerator_.get(), backend_.get(), direct_cuda_);
  std::vector<int32_t> indices(frames);
  std::iota(indices.begin(), indices.end(), 0);
  ggml_backend_tensor_set(positions, indices.data(), 0, indices.size() * sizeof(int32_t));
  ggml_backend_tensor_set(audio, features.data(), 0, features.size() * sizeof(float));
  encoder_run_.start(build.graph);
  return memory;
}

Tensor* Transcriber::Model::decoder(ggml_context* g, Tensor* input, Tensor* positions, Tensor* mask,
                                    const DecoderMemory& memory) {
  auto* embedding = weight(kEmbedding, {1024, 16384});
  auto* x = ggml_cast(g, embed_tokens(g, embedding, input), GGML_TYPE_F32);
  for (int layer = 0; layer < decoder_layers_; ++layer) {
    const auto name = std::string(kDecoder) + "layers." + std::to_string(layer);
    x = ggml_add(g, x, self_attention(g, norm(g, x, name + ".self_norm"), name + ".self_attention",
                                      positions, mask, memory.self[layer]));
    auto* y = attention(g, norm(g, x, name + ".cross_norm"), name + ".cross_attention",
                        8, nullptr, nullptr, false, memory.cross[layer]);
    x = ggml_add(g, x, y);
    x = ggml_add(g, x, mlp(g, norm(g, x, name + ".ffn_norm"), name + ".ffn", 3072, false));
  }
  x = norm(g, x, std::string(kDecoder) + "final_norm");
  const auto count = input->ne[0];
  x = ggml_view_2d(g, x, 1024, 1, x->nb[1], (count - 1) * x->nb[1]);
  return ggml_cast(g, project_logits(g, embedding, ggml_cast(g, x, GGML_TYPE_BF16),
                                     bf16_kernel_ ? bf16_matmul : ggml_mul_mat), GGML_TYPE_F32);
}

// The decoder for several chunks of one recording at once, for CPU-only graphs. input holds count tokens per chunk,
// chunk after chunk, and every chunk is at the same positions. The hidden states are [1024, count, chunks], so each
// matrix product reads its weights once for all chunks. The CPU backend computes each chunk's columns as it would
// for that chunk alone, and attention runs per chunk over that chunk's own memory, so each chunk's scores are the
// ones decoder() gives it.
Tensor* Transcriber::Model::decoder_batch(ggml_context* g, Tensor* input, Tensor* positions, Tensor* mask,
                                          std::span<const DecoderMemory* const> memories, int count) {
  constexpr int heads = 8;
  constexpr int kv_heads = 4;
  constexpr int head = 128;
  const auto chunks = static_cast<int64_t>(memories.size());
  const float scale = 1.f / std::sqrt(static_cast<float>(head));
  auto* embedding = weight(kEmbedding, {1024, 16384});
  auto* x = ggml_cast(g, embed_tokens(g, embedding, input), GGML_TYPE_F32);
  x = ggml_reshape_3d(g, x, 1024, count, chunks);
  // A projection [n * head, count, chunks] as heads [head, n, count, chunks], normalised and rotated when named,
  // as attention_projection does for one chunk.
  const auto split = [&](Tensor* projected, const std::string& norm_name, Tensor* rows) {
    auto* y = ggml_view_4d(g, projected, head, projected->ne[0] / head, count, chunks, head * projected->nb[0],
                           projected->nb[1], projected->nb[2], 0);
    if (norm_name.empty()) return y;
    y = norm(g, y, norm_name);
    if (!rows) return y;
    return ggml_rope_ext(g, y, rows, nullptr, head, GGML_ROPE_TYPE_NEOX, 0, 10000.f, 1.f, 0.f, 1.f, 0.f, 0.f);
  };
  // One chunk's heads as [head, count, n], the layout attention_projection returns.
  const auto chunk_heads = [&](Tensor* split_heads, int64_t chunk) {
    auto* one = ggml_view_3d(g, split_heads, head, split_heads->ne[1], count, split_heads->nb[1], split_heads->nb[2],
                             chunk * split_heads->nb[3]);
    auto* permuted = ggml_permute(g, one, 0, 2, 1, 3);
    return ggml_is_contiguous(permuted) ? permuted : ggml_cont(g, permuted);
  };
  // Each chunk's attention output [head, heads, count] joined into [1024, count, chunks].
  const auto join = [&](const std::vector<Tensor*>& parts) {
    auto* y = ggml_reshape_3d(g, parts[0], 1024, count, 1);
    for (size_t chunk = 1; chunk < parts.size(); ++chunk) {
      y = ggml_concat(g, y, ggml_reshape_3d(g, parts[chunk], 1024, count, 1), 2);
    }
    return y;
  };
  std::vector<Tensor*> parts;
  for (int layer = 0; layer < decoder_layers_; ++layer) {
    const auto name = std::string(kDecoder) + "layers." + std::to_string(layer);
    const auto self = name + ".self_attention";
    const auto rows = projections(g, norm(g, x, name + ".self_norm"),
                                  {{self + ".q_proj", heads * head}, {self + ".k_proj", kv_heads * head},
                                   {self + ".v_proj", kv_heads * head}});
    auto* q = split(rows[0], self + ".q_norm", positions);
    auto* k = split(rows[1], self + ".k_norm", positions);
    auto* v = split(rows[2], "", nullptr);
    parts.clear();
    for (int64_t chunk = 0; chunk < chunks; ++chunk) {
      const auto& cache = memories[chunk]->self[layer];
      auto* keys = ggml_set_rows(g, cache[0], chunk_heads(k, chunk), positions);
      auto* values = ggml_set_rows(g, cache[1], chunk_heads(v, chunk), positions);
      parts.push_back(ggml_flash_attn_ext(g, chunk_heads(q, chunk), keys, values, mask, scale, 0.f, 0.f));
    }
    x = ggml_add(g, x, linear(g, join(parts), self + ".o_proj", 1024));
    const auto cross = name + ".cross_attention";
    q = split(linear(g, norm(g, x, name + ".cross_norm"), cross + ".q_proj", 1024), cross + ".q_norm", nullptr);
    parts.clear();
    for (int64_t chunk = 0; chunk < chunks; ++chunk) {
      const auto& memory = memories[chunk]->cross[layer];
      parts.push_back(ggml_flash_attn_ext(g, chunk_heads(q, chunk), memory[0], memory[1], nullptr, scale, 0.f, 0.f));
    }
    x = ggml_add(g, x, linear(g, join(parts), cross + ".o_proj", 1024));
    x = ggml_add(g, x, mlp(g, norm(g, x, name + ".ffn_norm"), name + ".ffn", 3072, false));
  }
  x = norm(g, x, std::string(kDecoder) + "final_norm");
  x = ggml_view_3d(g, x, 1024, 1, chunks, x->nb[1], x->nb[2], (count - 1) * x->nb[1]);
  return ggml_cast(g, project_logits(g, embedding, ggml_cast(g, x, GGML_TYPE_BF16),
                                     bf16_kernel_ ? bf16_matmul : ggml_mul_mat), GGML_TYPE_F32);
}

// Builds both graphs from tensor metadata only, so a pack with a missing or misshapen tensor fails
// at load, before the weights are read.
void Transcriber::Model::check_tensors() {
  weight("preprocessor.featurizer.fb", {257, 128});
  // The full converter pack also carries tensors outside the buffered transcription graphs.
  weight("preprocessor.featurizer.window", {400});
  weight("aux_ctc.heads.8.net.1.bias", {14965});
  weight("aux_ctc.heads.8.net.1.weight", {1, encoder_width_, 14965});
  const std::string boundary = "aux_ctc.boundary_head.";
  for (int layer = 0; layer < 4; ++layer) {
    const auto block = boundary + "blocks." + std::to_string(layer);
    weight(block + ".conv.weight", {5, 256, 256});
    weight(block + ".norm.weight", {256});
    weight(block + ".pw.weight", {1, 256, 256});
    for (const char* suffix : {".conv.bias", ".norm.bias", ".pw.bias"}) {
      weight(block + suffix, {256});
    }
  }
  weight(boundary + "enc_proj.weight", {encoder_width_, 256}, true);
  weight(boundary + "enc_proj.bias", {256});
  weight(boundary + "mel_proj.weight", {5, 128, 256});
  weight(boundary + "mel_proj.bias", {256});
  weight(boundary + "out.weight", {1, 256, 2});
  weight(boundary + "out.bias", {2});
  weight(boundary + "sub", {256, 8});
  Graph encoder_graph;
  auto* e = encoder_graph.ctx.get();
  Tensor* positions = nullptr;
  auto* encoded = encoder(e, ggml_new_tensor_2d(e, GGML_TYPE_F32, kBins, 64), &positions);
  Graph decoder_graph;
  auto* g = decoder_graph.ctx.get();
  DecoderMemory memory;
  for (int layer = 0; layer < decoder_layers_; ++layer) {
    memory.cross[layer] = cross_keys_values(e, encoded, layer);
    for (auto& rows : memory.self[layer]) {
      rows = ggml_new_tensor_3d(g, direct_cuda_ ? GGML_TYPE_F16 : GGML_TYPE_F32, 128, kContext, 4);
    }
  }
  decoder(g, ggml_new_tensor_1d(g, GGML_TYPE_I32, 2), ggml_new_tensor_1d(g, GGML_TYPE_I32, 2),
          ggml_new_tensor_2d(g, GGML_TYPE_F16, kContext, 2), memory);
}

// A decoder pass reads its tokens from the host, or from the device slot input that the pass before it wrote. When
// next is set, the pass also writes its greedy token into that slot.
DecoderPass Transcriber::Model::decoder_pass(const DecoderMemory& memory, int count, Executor& run, Tensor* input,
                                             Tensor* next) {
  DecoderPass pass;
  pass.run = &run;
  pass.next = next;
  auto* g = pass.build.ctx.get();
  pass.tokens = input ? input : ggml_new_tensor_1d(g, GGML_TYPE_I32, count);
  pass.positions = ggml_new_tensor_1d(g, GGML_TYPE_I32, count);
  pass.mask = ggml_new_tensor_2d(g, GGML_TYPE_F16, kContext, count);
  for (auto* tensor : {pass.positions, pass.mask}) ggml_set_input(tensor);
  if (!input) ggml_set_input(pass.tokens);
  pass.logits = decoder(g, pass.tokens, pass.positions, pass.mask, memory);
  pass.build.add_output(pass.logits);
  if (next) pass.build.add_output(ggml_cpy(g, ggml_argmax(g, pass.logits), next));
  run.prepare(pass.build.graph, accelerator_.get(), backend_.get(), direct_cuda_);
  return pass;
}

// A pass of the batched decoder over the chunks whose memories are given, for count tokens per chunk.
DecoderPass Transcriber::Model::decoder_batch_pass(std::span<const DecoderMemory* const> memories, int count,
                                                   Executor& run) {
  DecoderPass pass;
  pass.run = &run;
  auto* g = pass.build.ctx.get();
  pass.tokens = ggml_new_tensor_1d(g, GGML_TYPE_I32, count * static_cast<int64_t>(memories.size()));
  pass.positions = ggml_new_tensor_1d(g, GGML_TYPE_I32, count);
  pass.mask = ggml_new_tensor_2d(g, GGML_TYPE_F16, kContext, count);
  for (auto* tensor : {pass.tokens, pass.positions, pass.mask}) ggml_set_input(tensor);
  pass.logits = decoder_batch(g, pass.tokens, pass.positions, pass.mask, memories, count);
  pass.build.add_output(pass.logits);
  run.prepare(pass.build.graph, accelerator_.get(), backend_.get(), direct_cuda_);
  return pass;
}

// Sets a pass's inputs for count tokens at positions position, position + 1, ...; tokens is empty when the pass
// reads them from the device. A batched pass takes count tokens per chunk, chunk after chunk.
void Transcriber::Model::set_inputs(DecoderPass& pass, std::span<const int32_t> tokens, int position, int count) {
  std::vector<int32_t> positions(count);
  std::iota(positions.begin(), positions.end(), position);
  std::vector<ggml_fp16_t> mask(static_cast<size_t>(kContext) * count, ggml_fp32_to_fp16(-INFINITY));
  for (int q = 0; q < count; ++q) {
    std::fill_n(mask.begin() + static_cast<size_t>(q) * kContext, position + q + 1, ggml_fp32_to_fp16(0.f));
  }
  if (!tokens.empty()) ggml_backend_tensor_set(pass.tokens, tokens.data(), 0, tokens.size_bytes());
  ggml_backend_tensor_set(pass.positions, positions.data(), 0, positions.size() * sizeof(int32_t));
  ggml_backend_tensor_set(pass.mask, mask.data(), 0, mask.size() * sizeof(ggml_fp16_t));
}

// Runs the decoder on tokens at positions position, position + 1, ... and returns the greedy next token.
int Transcriber::Model::predict(DecoderPass& pass, std::span<const int32_t> tokens, int position) {
  set_inputs(pass, tokens, position, static_cast<int>(tokens.size()));
  pass.run->compute(pass.build.graph);
  return greedy_token(pass);
}

// The greedy token of a finished pass, the first of the highest scores, read on the host. A batched pass holds one
// row of scores per chunk.
int Transcriber::Model::greedy_token(DecoderPass& pass, int64_t chunk) {
  std::vector<float> scores(tokens_.size());
  const auto bytes = scores.size() * sizeof(float);
  ggml_backend_tensor_get(pass.logits, scores.data(), chunk * bytes, bytes);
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

void check_audio(std::span<const float> pcm) {
  if (pcm.size() < 2 * kHop || pcm.size() > kMaxSamples ||
      !std::all_of(pcm.begin(), pcm.end(), [](float sample) { return std::isfinite(sample); })) {
    throw std::invalid_argument("Cohere requires finite 16 kHz audio lasting 0.02 to 35 seconds");
  }
}

// Lets the CPU backend stop a graph once cancelled returns true, until it goes out of scope.
class AbortWhenCancelled {
 public:
  AbortWhenCancelled(ggml_backend_t backend, SetAbortCallback set, const std::function<bool()>& cancelled)
      : backend_(backend), set_(set) {
    set_(
        backend_,
        [](void* data) {
          const auto& callback = *static_cast<const std::function<bool()>*>(data);
          return callback && callback();
        },
        const_cast<std::function<bool()>*>(&cancelled));
  }
  ~AbortWhenCancelled() { set_(backend_, nullptr, nullptr); }
  AbortWhenCancelled(const AbortWhenCancelled&) = delete;
  AbortWhenCancelled& operator=(const AbortWhenCancelled&) = delete;

 private:
  ggml_backend_t backend_;
  SetAbortCallback set_;
};

}  // namespace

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

std::string Transcriber::Model::run(std::span<const float> pcm, std::string_view language, std::string_view mode,
                                    const std::function<bool()>& cancelled,
                                    const std::function<void(std::string_view)>& progress) {
  check_audio(pcm);
  auto prompt = prompt_tokens(language, mode);
  const size_t start = prompt.size();
  const AbortWhenCancelled abort(backend_.get(), set_abort_callback_, cancelled);
  Graph encoder_graph;
  const auto memory = encode(pcm, encoder_graph);
  return generate(memory, prompt, start, cancelled, progress);
}

// Transcribes chunks of one recording together on the CPU. Each chunk is encoded into its own decoder memory, then
// every decoder step runs the unfinished chunks in one batched pass, so the step reads the decoder weights once for
// all of them. When a chunk reaches the end of its transcript, the step graph is rebuilt without it.
std::vector<std::string> Transcriber::Model::run_chunks(std::span<const std::span<const float>> chunks,
                                                        std::string_view language, std::string_view mode,
                                                        const std::function<bool()>& cancelled) {
  if (accelerator_) throw std::logic_error("Cohere decodes chunks together on the CPU only");
  for (const auto& pcm : chunks) check_audio(pcm);
  const auto prompt = prompt_tokens(language, mode);
  const AbortWhenCancelled abort(backend_.get(), set_abort_callback_, cancelled);
  const auto check_cancelled = [&] {
    if (cancelled && cancelled()) throw std::runtime_error("Cohere transcription cancelled");
  };
  std::vector<DecoderMemory> memories;
  memories.reserve(chunks.size());
  for (size_t chunk = 0; chunk < chunks.size(); ++chunk) {
    check_cancelled();
    Graph encoder_graph;
    auto memory = encode(chunks[chunk], encoder_graph, chunk);
    encoder_run_.finish();
    memories.push_back(std::move(memory));
  }
  // The open chunks, which have not reached the end of their transcripts: their memories and their indices.
  std::vector<const DecoderMemory*> open;
  std::vector<size_t> order;
  std::vector<int32_t> tokens;
  for (size_t chunk = 0; chunk < chunks.size(); ++chunk) {
    open.push_back(&memories[chunk]);
    order.push_back(chunk);
    tokens.insert(tokens.end(), prompt.begin(), prompt.end());
  }
  std::vector<std::vector<int32_t>> ids(chunks.size(), prompt);
  std::vector<int> next(chunks.size());
  check_cancelled();
  {
    auto prefill = decoder_batch_pass(open, kPromptTokens, prefill_run_);
    set_inputs(prefill, tokens, 0, kPromptTokens);
    prefill_run_.compute(prefill.build.graph);
    for (size_t i = 0; i < next.size(); ++i) next[i] = greedy_token(prefill, static_cast<int64_t>(i));
  }
  std::optional<DecoderPass> step;
  // Every open chunk holds the same number of tokens, so all of them feed their newest token at one position.
  for (size_t length = kPromptTokens;;) {
    size_t kept = 0;
    for (size_t i = 0; i < order.size(); ++i) {
      if (next[i] == kEndOfText) continue;
      ids[order[i]].push_back(next[i]);
      open[kept] = open[i];
      order[kept++] = order[i];
    }
    if (kept == 0) break;
    if (++length >= kContext) {
      throw std::runtime_error("Cohere transcription reached its token limit before end of transcript");
    }
    check_cancelled();
    if (!step || kept != order.size()) {
      open.resize(kept);
      order.resize(kept);
      step.reset();
      step.emplace(decoder_batch_pass(open, 1, step_run_));
    }
    tokens.clear();
    for (const auto chunk : order) tokens.push_back(ids[chunk].back());
    set_inputs(*step, tokens, static_cast<int>(length) - 1, 1);
    step_run_.compute(step->build.graph);
    next.resize(order.size());
    for (size_t i = 0; i < next.size(); ++i) next[i] = greedy_token(*step, static_cast<int64_t>(i));
  }
  std::vector<std::string> texts;
  for (const auto& sequence : ids) texts.push_back(decode(sequence, kPromptTokens));
  return texts;
}

// Greedy decoding of the transcript after the prompt. The prompt runs as one prefill pass. Each later step feeds
// only the newest token.
std::string Transcriber::Model::generate(const DecoderMemory& memory, std::vector<int32_t>& prompt, size_t start,
                                         const std::function<bool()>& cancelled,
                                         const std::function<void(std::string_view)>& progress) {
  const auto limit = [] {
    return std::runtime_error("Cohere transcription reached its token limit before end of transcript");
  };
  const auto check_cancelled = [&] {
    if (cancelled && cancelled()) throw std::runtime_error("Cohere transcription cancelled");
  };
  // The decoder graphs are built while the encoder runs.
  struct Finish {
    Executor& run;
    ~Finish() { run.finish(); }
  };
  std::optional<DecoderPass> prefill;
  std::array<std::optional<DecoderPass>, 2> steps;
  {
    Finish encoded{encoder_run_};
    if (queue_steps_) {
      prefill.emplace(decoder_pass(memory, kPromptTokens, prefill_run_, nullptr, memory.next[0]));
      steps[0].emplace(decoder_pass(memory, 1, step_run_, memory.next[0], memory.next[1]));
      steps[1].emplace(decoder_pass(memory, 1, queued_step_run_, memory.next[1], memory.next[0]));
    } else {
      prefill.emplace(decoder_pass(memory, kPromptTokens, prefill_run_));
      steps[0].emplace(decoder_pass(memory, 1, step_run_));
    }
  }
  if (!queue_steps_ || !prefill_run_.direct() || !step_run_.direct() || !queued_step_run_.direct()) {
    while (prompt.size() < kContext) {
      check_cancelled();
      const auto position = static_cast<int>(prompt.size()) - 1;
      const auto token = prompt.size() == start ? predict(*prefill, prompt, 0)
                                                : predict(*steps[0], std::span(prompt).last(1), position);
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
  set_inputs(*prefill, prompt, 0, static_cast<int>(prompt.size()));
  prefill->run->start(prefill->build.graph);
  ggml_backend_event_record(done[2].get(), backend);
  DecoderPass* pending = &*prefill;
  ggml_backend_event_t pending_done = done[2].get();
  for (int slot = 0;; slot ^= 1) {
    check_cancelled();
    // pending predicts the token at index prompt.size(); the queued step reads it at that position.
    const auto position = static_cast<int>(prompt.size());
    DecoderPass* queued = nullptr;
    if (position + 1 < kContext) {
      queued = &*steps[slot];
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

std::string Transcriber::run(std::span<const float> pcm, std::string_view language, std::string_view mode,
                             const std::function<bool()>& cancelled,
                             const std::function<void(std::string_view)>& progress) {
  validate_options(language, mode);
  return model_->run(pcm, language, mode, cancelled, progress);
}

std::vector<std::string> Transcriber::run_chunks(std::span<const std::span<const float>> chunks,
                                                 std::string_view language, std::string_view mode,
                                                 const std::function<bool()>& cancelled) {
  validate_options(language, mode);
  if (chunks.size() == 1) return {model_->run(chunks[0], language, mode, cancelled, {})};
  return model_->run_chunks(chunks, language, mode, cancelled);
}

size_t Transcriber::batch_size() const { return model_->batches_chunks() ? kBatchChunks : 1; }

}  // namespace mm_cohere_asr

#include "language.h"
#include "transcribe.h"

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

struct Graph {
  std::unique_ptr<ggml_context, decltype(&ggml_free)> ctx{
      ggml_init({ggml_tensor_overhead() * (kGraphSize + 128) +
                     ggml_graph_overhead_custom(kGraphSize, false), nullptr, true}), ggml_free};
  std::unique_ptr<ggml_gallocr, decltype(&ggml_gallocr_free)> alloc{nullptr, ggml_gallocr_free};
  std::unique_ptr<ggml_backend_sched, decltype(&ggml_backend_sched_free)> scheduler{
      nullptr, ggml_backend_sched_free};
  ggml_cgraph* graph = nullptr;

  Graph() {
    if (!ctx) throw std::runtime_error("Cohere graph context allocation failed");
    graph = ggml_new_graph_custom(ctx.get(), kGraphSize, false);
  }

  void add_output(Tensor* output) {
    ggml_set_output(output);
    ggml_build_forward_expand(graph, output);
  }

  void prepare(ggml_backend_t accelerator, ggml_backend_t cpu, bool direct_cuda) {
    if (!accelerator || direct_cuda) {
      auto* backend = direct_cuda ? accelerator : cpu;
      if (direct_cuda) {
        for (int i = 0; i < ggml_graph_n_nodes(graph); ++i) {
          const auto* node = ggml_graph_node(graph, i);
          if (!ggml_backend_supports_op(backend, node)) {
            throw std::runtime_error(std::string("Cohere CUDA does not support graph operation ") +
                                     ggml_op_name(node->op));
          }
        }
      }
      alloc.reset(ggml_gallocr_new(ggml_backend_get_default_buffer_type(backend)));
      if (!alloc || !ggml_gallocr_alloc_graph(alloc.get(), graph)) {
        throw std::runtime_error("Cohere graph allocation failed");
      }
      return;
    }
    ggml_backend_t backends[] = {accelerator, cpu};
    scheduler.reset(ggml_backend_sched_new(backends, nullptr, 2, kGraphSize, false, true));
    if (!scheduler || !ggml_backend_sched_alloc_graph(scheduler.get(), graph)) {
      throw std::runtime_error("Cohere accelerator graph allocation failed");
    }
    for (int i = 0; i < ggml_graph_n_nodes(graph); ++i) {
      auto* node = ggml_graph_node(graph, i);
      if (node->op == GGML_OP_MUL_MAT && ggml_backend_sched_get_tensor_backend(scheduler.get(), node) == accelerator) {
        return;
      }
    }
    throw std::runtime_error(std::string("No Cohere matrix products scheduled on ") + ggml_backend_name(accelerator));
  }

  // A prepared graph can run many times. Callers change only the contents of its input tensors between runs.
  void compute(ggml_backend_t backend) {
    const auto status = scheduler ? ggml_backend_sched_graph_compute(scheduler.get(), graph)
                                  : ggml_backend_graph_compute(backend, graph);
    if (status != GGML_STATUS_SUCCESS) {
      throw std::runtime_error("Cohere graph execution failed");
    }
  }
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
// Standard normal noise for sample index of a recording, from a counter-based hash instead of a sequential
// generator, so any thread can compute any sample's value. Two samples share one hash through Box-Muller.
float indexed_gaussian(uint64_t seed, size_t index) {
  uint64_t state = seed * 0x9E3779B97F4A7C15ull + (index / 2 + 1) * 0xD1B54A32D192ED03ull;
  state = (state ^ (state >> 30)) * 0xBF58476D1CE4E5B9ull;
  state = (state ^ (state >> 27)) * 0x94D049BB133111EBull;
  state ^= state >> 31;
  // Two 24-bit uniforms; the first is in (0, 1] so its logarithm is finite.
  const float first = static_cast<float>((state >> 40) + 1) * 0x1p-24f;
  const float second = static_cast<float>((state >> 16) & 0xFFFFFF) * 0x1p-24f;
  const float radius = std::sqrt(-2.f * std::log(first));
  const float angle = 2.f * std::numbers::pi_v<float> * second;
  return radius * (index % 2 == 0 ? std::cos(angle) : std::sin(angle));
}

constexpr int kWindow = 400;

// The dithered, pre-emphasized samples the spectrogram frames read. indexed_noise selects indexed_gaussian
// for the dither, which threads compute in parallel; otherwise the dither comes from the standard library
// generator, one sample after another.
std::vector<float> preemphasized(std::span<const float> pcm, int threads, bool indexed_noise) {
  // Match the publisher's noise magnitude and length-based seed.
  std::vector<float> samples(pcm.size());
  if (indexed_noise) {
    const auto seed = static_cast<uint64_t>(pcm.size());
    const auto dithered = [&](size_t i) { return pcm[i] + 1e-5f * indexed_gaussian(seed, i); };
    const auto filter = [&](size_t begin, size_t end) {
      float previous = begin == 0 ? 0.f : dithered(begin - 1);
      for (size_t i = begin; i < end; ++i) {
        const float sample = dithered(i);
        samples[i] = sample - 0.97f * previous;
        previous = sample;
      }
    };
    const auto parts = static_cast<size_t>(std::clamp<size_t>(threads, 1, std::max<size_t>(1, pcm.size() / 16384)));
    std::vector<std::thread> pool;
    for (size_t part = 1; part < parts; ++part) {
      pool.emplace_back(filter, pcm.size() * part / parts, pcm.size() * (part + 1) / parts);
    }
    filter(0, pcm.size() / parts);
    for (auto& thread : pool) thread.join();
  } else {
    std::mt19937 rng(static_cast<uint32_t>(pcm.size()));
    std::normal_distribution<float> gaussian;
    float previous = 0;
    for (size_t i = 0; i < pcm.size(); ++i) {
      const float sample = pcm[i] + 1e-5f * gaussian(rng);
      samples[i] = sample - 0.97f * previous;
      previous = sample;
    }
  }
  return samples;
}

// The symmetric Hann window of each spectrogram frame.
std::array<float, kWindow> hann_window() {
  std::array<float, kWindow> hann{};
  for (int i = 0; i < kWindow; ++i) {
    hann[i] = 0.5f - 0.5f * std::cos(2.f * std::numbers::pi_v<float> * i / (kWindow - 1));
  }
  return hann;
}

std::vector<float> log_mel(std::span<const float> pcm, std::span<const ggml_bf16_t> mel, int threads) {
  constexpr int window_size = kWindow;
  const int frames = static_cast<int>(pcm.size()) / kHop;
  const auto hann = hann_window();
  const auto samples = preemphasized(pcm, threads, false);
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
  std::vector<std::thread> pool;
  for (int worker = 1; worker < workers; ++worker) {
    pool.emplace_back(transform, frames * worker / workers, frames * (worker + 1) / workers);
  }
  transform(0, frames / workers);
  for (auto& thread : pool) thread.join();
  // Per-bin normalization, walking the frames in memory order; every bin still sums its frames in frame order.
  std::array<float, kBins> mean{}, variance{}, divisor{};
  for (int frame = 0; frame < frames; ++frame) {
    for (int bin = 0; bin < kBins; ++bin) mean[bin] += features[frame * kBins + bin];
  }
  for (auto& value : mean) value /= frames;
  for (int frame = 0; frame < frames; ++frame) {
    for (int bin = 0; bin < kBins; ++bin) {
      auto& value = features[frame * kBins + bin];
      value -= mean[bin];
      variance[bin] += value * value;
    }
  }
  for (int bin = 0; bin < kBins; ++bin) divisor[bin] = std::sqrt(variance[bin] / (frames - 1)) + 1e-5f;
  for (int frame = 0; frame < frames; ++frame) {
    for (int bin = 0; bin < kBins; ++bin) features[frame * kBins + bin] /= divisor[bin];
  }
  return features;
}

}  // namespace

// What the decoder reads besides its weights while it transcribes one chunk, kept on the weights' backend.
// cross holds each layer's keys and values of the encoded audio, computed once with the encoder,
// [head, capacity, heads]. The chunk's frames fill the first rows; cross_mask, [capacity, kPromptTokens],
// hides the rest from every query.
// self holds each layer's keys and values for every decoder position, [head, kContext, kv heads],
// so a step computes them only for its new tokens.
struct DecoderMemory {
  std::unique_ptr<ggml_context, decltype(&ggml_free)> ctx{nullptr, ggml_free};
  std::unique_ptr<ggml_backend_buffer, decltype(&ggml_backend_buffer_free)> buffer{
      nullptr, ggml_backend_buffer_free};
  int capacity = 0;
  Tensor* cross_mask = nullptr;
  std::array<std::array<Tensor*, 2>, kMaxDecoderLayers> cross{};
  std::array<std::array<Tensor*, 2>, kMaxDecoderLayers> self{};
};

// A decoder graph for a fixed number of new tokens. It is built and allocated once per chunk and run
// for every step, so only its inputs change: the token IDs, their positions, which are also the cache
// rows their keys and values go to, and the mask over the cache rows each token may attend to.
struct DecoderPass {
  Graph build;
  Tensor* tokens = nullptr;
  Tensor* positions = nullptr;
  Tensor* mask = nullptr;
  Tensor* logits = nullptr;
  // CUDA only: the greedy token and the sum of the logits, which a nonfinite logit makes nonfinite,
  // so a step reads back 8 bytes instead of the logits.
  Tensor* best = nullptr;
  Tensor* check = nullptr;
};

// The decoder memory and both decoder graphs for one chunk. On CUDA one state sized for the longest chunk
// serves every request, so the decoder's buffers keep their addresses and its captured CUDA graphs replay
// from request to request instead of being captured again for each chunk.
struct DecoderState {
  DecoderMemory memory;
  DecoderPass prefill;
  DecoderPass step;
};

// Encoder frames for a log-mel length: three stride-2 convolutions with kernel 3 and padding 1.
constexpr int encoded_frames(int mel_frames) {
  for (int i = 0; i < 3; ++i) mel_frames = (mel_frames - 1) / 2 + 1;
  return mel_frames;
}

// A prepared encoder graph for one log-mel length, writing cross-attention keys and values into one decoder memory.
struct EncoderPass {
  Graph build;
  Tensor* audio = nullptr;
  Tensor* positions = nullptr;
  const DecoderMemory* memory = nullptr;
  int64_t mel_frames = 0;
  int frames = 0;
};

class Transcriber::Model {
 public:
  Model(const std::filesystem::path& path, int threads, Backend accelerator, std::string_view checkpoint);
  std::string run(std::span<const float> pcm, std::string_view language,
                  std::string_view mode, const std::function<bool()>& cancelled);

 private:
  Tensor* weight(const std::string& name, std::initializer_list<int64_t> shape, bool matrix = false) const;
  Tensor* vector_weight(const std::string& name, int64_t size) const;
  Tensor* half_weight(const std::string& name, std::initializer_list<int64_t> shape);
  Tensor* linear(ggml_context* g, Tensor* x, const std::string& name, int width, bool bias = false);
  Tensor* norm(ggml_context* g, Tensor* x, const std::string& name);
  Tensor* mlp(ggml_context* g, Tensor* x, const std::string& name, int width, bool bias);
  Tensor* attention_projection(ggml_context* g, Tensor* input, int head, int count,
                               const std::string& name, const std::string& norm_name, Tensor* positions,
                               Tensor* projected = nullptr);
  void fuse(const std::string& key, const std::vector<std::string>& parts, bool bias);
  Tensor* fused_linear(ggml_context* g, Tensor* x, const std::string& key) const;
  std::array<Tensor*, 3> fused_heads(ggml_context* g, Tensor* x, const std::string& key, int head,
                                     std::array<int, 3> counts) const;
  Tensor* attention(ggml_context* g, Tensor* x, Tensor* source, const std::string& name,
                    int kv_heads, Tensor* positions, Tensor* mask, bool encoder,
                    const std::array<Tensor*, 2>& cached = {});
  Tensor* self_attention(ggml_context* g, Tensor* x, const std::string& name, Tensor* positions,
                         Tensor* mask, const std::array<Tensor*, 2>& cache);
  std::array<Tensor*, 2> cross_keys_values(ggml_context* g, Tensor* encoded, int layer);
  Tensor* convolution(ggml_context* g, Tensor* x, const std::string& name);
  Tensor* depthwise_conv(ggml_context* g, Tensor* kernel, Tensor* x, int stride, int pad_x, int pad_y);
  std::array<Tensor*, 2> folded_conv(const std::string& name);
  bool resident(std::string_view name) const;
  void fold_conv_norms(const std::unordered_map<std::string, std::vector<float>>& host);
  Tensor* subsample(ggml_context* g, Tensor* x);
  Tensor* spectrogram(ggml_context* g, Tensor* samples, int64_t frames);
  Tensor* encoder(ggml_context* g, Tensor* audio, Tensor** positions);
  Tensor* decoder(ggml_context* g, Tensor* input, Tensor* positions, Tensor* mask, const DecoderMemory& memory);
  void check_tensors();
  DecoderMemory decoder_memory(int capacity);
  void encode(std::span<const float> pcm, DecoderMemory& memory);
  DecoderPass decoder_pass(const DecoderMemory& memory, int count);
  int predict(DecoderPass& pass, std::span<const int32_t> tokens, int position);
  std::string decode(const std::vector<int32_t>& ids, size_t start) const;

  Backend backend_{init_cpu_backend(), ggml_backend_free};
  SetAbortCallback set_abort_callback_ = nullptr;
  Backend accelerator_;
  bool direct_cuda_ = false;
  int threads_ = 1;
  std::unique_ptr<ggml_context, decltype(&ggml_free)> weights_{nullptr, ggml_free};
  // Graph builds look up hundreds of weights by name; ggml_get_tensor scans the whole context for each.
  std::unordered_map<std::string_view, Tensor*> by_name_;
  // F32 copies of the BF16 vectors (norm weights, biases), converted once at load so graphs do not cast them.
  std::unordered_map<std::string_view, Tensor*> vectors_;
  // F16 copies of the BF16 convolution kernels, which im2col reads as F16. The graphs check_tensors builds
  // create them, so they exist before the weights are read.
  std::unordered_map<std::string_view, Tensor*> halves_;
  // On CUDA, each conformer convolution's batch norm folded into its depthwise kernel and bias at load:
  // the F32 kernel stored channel-fastest, [width, 9], and the F32 bias.
  std::unordered_map<std::string, std::array<Tensor*, 2>> folded_;
  std::unique_ptr<ggml_context, decltype(&ggml_free)> vector_ctx_{nullptr, ggml_free};
  // On CUDA, projections that read the same input run as one product. Their weight matrices are placed one
  // after another, so the fused weight is a tensor over the same bytes, [input, sum of outputs]; their F32
  // biases are concatenated into one vector. Keyed by the layer's name and ".qkv" or ".gate_up".
  struct Fused {
    std::vector<std::string> parts;
    Tensor* weight = nullptr;
    Tensor* bias = nullptr;
  };
  std::unordered_map<std::string, Fused> fused_;
  // On CUDA the encoder graph computes the log-mel features: stft_basis_, [kWindow, 2 * (kFft / 2 + 1)], holds the
  // windowed cosine and sine of every spectrum bin; mel_filters_, [kFft / 2 + 1, kBins], the F32 mel filters.
  Tensor* stft_basis_ = nullptr;
  Tensor* mel_filters_ = nullptr;
  // Bias name to its fused bias vector and byte offset, filled while the weights are read.
  std::unordered_map<std::string, std::pair<Tensor*, size_t>> fused_bias_parts_;
  std::unique_ptr<ggml_context, decltype(&ggml_free)> fused_ctx_{nullptr, ggml_free};
  std::unique_ptr<ggml_backend_buffer, decltype(&ggml_backend_buffer_free)> vector_buffer_{
      nullptr, ggml_backend_buffer_free};
  std::unique_ptr<ggml_backend_buffer, decltype(&ggml_backend_buffer_free)> buffer_{
      nullptr, ggml_backend_buffer_free};
  Json vocab_;
  std::vector<std::string> tokens_;
  std::vector<bool> special_;
  int encoder_width_ = 0;
  int encoder_layers_ = 0;
  int encoder_ffn_ = 0;
  int decoder_layers_ = 0;
  std::unique_ptr<DecoderState> cuda_decoder_;
  static constexpr size_t kCachedEncoders = 1;
  std::vector<std::unique_ptr<EncoderPass>> cuda_encoders_;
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
    if (tensor->type != GGML_TYPE_BF16 || ggml_n_dims(tensor) != 1 || !resident(name)) continue;
    auto* copy = ggml_new_tensor_1d(vector_ctx_.get(), GGML_TYPE_F32, tensor->ne[0]);
    ggml_set_name(copy, tensor->name);
    vectors_.emplace(name, copy);
  }
  if (direct_cuda_) {
    const size_t fused_tensors = 3 * encoder_layers_ + 2 * decoder_layers_ + 8;
    fused_ctx_.reset(ggml_init({ggml_tensor_overhead() * fused_tensors, nullptr, true}));
    stft_basis_ = ggml_new_tensor_2d(vector_ctx_.get(), GGML_TYPE_F32, kWindow, 2 * (kFft / 2 + 1));
    mel_filters_ = ggml_new_tensor_2d(vector_ctx_.get(), GGML_TYPE_F32, kFft / 2 + 1, kBins);
    if (!fused_ctx_) throw std::runtime_error("cannot allocate Cohere fused weight context");
    for (int layer = 0; layer < encoder_layers_; ++layer) {
      const auto name = "encoder.layers." + std::to_string(layer);
      fuse(name + ".self_attn.qkv", {name + ".self_attn.linear_q", name + ".self_attn.linear_k",
                                     name + ".self_attn.linear_v"}, false);
      for (const char* block : {".feed_forward1", ".feed_forward2"}) {
        fuse(name + block + ".gate_up", {name + block + ".gate_proj", name + block + ".up_proj"}, true);
      }
    }
    for (int layer = 0; layer < decoder_layers_; ++layer) {
      const auto name = std::string(kDecoder) + "layers." + std::to_string(layer);
      fuse(name + ".self_attention.qkv", {name + ".self_attention.q_proj", name + ".self_attention.k_proj",
                                          name + ".self_attention.v_proj"}, false);
      fuse(name + ".ffn.gate_up", {name + ".ffn.gate_proj", name + ".ffn.up_proj"}, false);
    }
  }
  check_tensors();
  auto* device = accelerator_ ? accelerator_.get() : backend_.get();
  if (direct_cuda_) {
    // Place only the tensors transcription reads. The rest keep their checked shapes and no data.
    auto* type = ggml_backend_get_default_buffer_type(device);
    const auto alignment = ggml_backend_buft_get_alignment(type);
    size_t bytes = 0;
    for (const auto& [name, tensor] : by_name_) {
      if (resident(name)) bytes += GGML_PAD(ggml_backend_buft_get_alloc_size(type, tensor), alignment);
    }
    buffer_.reset(ggml_backend_buft_alloc_buffer(type, bytes));
    if (buffer_) {
      auto placer = ggml_tallocr_new(buffer_.get());
      // Each fused group's matrices first, in order, then every other tensor.
      for (const auto& [key, group] : fused_) {
        for (const auto& part : group.parts) {
          if (ggml_tallocr_alloc(&placer, by_name_.at(part + ".weight")) != GGML_STATUS_SUCCESS) {
            throw std::runtime_error("cannot place Cohere weights");
          }
        }
      }
      for (const auto& [name, tensor] : by_name_) {
        if (resident(name) && !tensor->data && ggml_tallocr_alloc(&placer, tensor) != GGML_STATUS_SUCCESS) {
          throw std::runtime_error("cannot place Cohere weights");
        }
      }
      // A group whose matrices did not land back to back keeps its separate products.
      for (auto it = fused_.begin(); it != fused_.end();) {
        bool adjacent = true;
        for (size_t i = 1; i < it->second.parts.size(); ++i) {
          const auto* before = by_name_.at(it->second.parts[i - 1] + ".weight");
          const auto* after = by_name_.at(it->second.parts[i] + ".weight");
          adjacent = adjacent && static_cast<const char*>(before->data) + ggml_nbytes(before) == after->data;
        }
        if (adjacent) {
          void* first = by_name_.at(it->second.parts.front() + ".weight")->data;
          if (ggml_backend_tensor_alloc(buffer_.get(), it->second.weight, first) != GGML_STATUS_SUCCESS) {
            throw std::runtime_error("cannot place Cohere fused weights");
          }
          ++it;
        } else {
          it = fused_.erase(it);
        }
      }
    }
  } else {
    buffer_.reset(ggml_backend_alloc_ctx_tensors(weights_.get(), device));
  }
  vector_buffer_.reset(ggml_backend_alloc_ctx_tensors(vector_ctx_.get(), device));
  if (!buffer_ || !vector_buffer_) throw std::runtime_error("cannot allocate Cohere weights");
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
  std::vector<char> staging;
  std::vector<float> converted;
  std::unordered_map<std::string, std::vector<float>> fold_inputs;
  for (int64_t i = 0; i <= last; ++i) {
    auto* tensor = by_name_.at(gguf_get_tensor_name(pack.get(), i));
    if (!tensor->data) continue;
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
    if (mel_filters_ && std::string_view(tensor->name) == "preprocessor.featurizer.fb") {
      converted.resize(ggml_nelements(tensor));
      ggml_bf16_to_fp32_row(static_cast<const ggml_bf16_t*>(target), converted.data(), ggml_nelements(tensor));
      ggml_backend_tensor_set(mel_filters_, converted.data(), 0, ggml_nbytes(mel_filters_));
    }
    if (const std::string_view key = tensor->name; !folded_.empty() && tensor->type == GGML_TYPE_BF16 &&
        (key.ends_with(".depthwise_conv.weight") || key.ends_with(".depthwise_conv.bias") ||
         key.find(".conv.batch_norm.") != std::string_view::npos)) {
      auto& values = fold_inputs[tensor->name];
      values.resize(ggml_nelements(tensor));
      ggml_bf16_to_fp32_row(static_cast<const ggml_bf16_t*>(target), values.data(), ggml_nelements(tensor));
    }
    if (const auto copy = vectors_.find(tensor->name); copy != vectors_.end()) {
      converted.resize(tensor->ne[0]);
      ggml_bf16_to_fp32_row(static_cast<const ggml_bf16_t*>(target), converted.data(), tensor->ne[0]);
      ggml_backend_tensor_set(copy->second, converted.data(), 0, ggml_nbytes(copy->second));
      if (const auto part = fused_bias_parts_.find(tensor->name); part != fused_bias_parts_.end()) {
        ggml_backend_tensor_set(part->second.first, converted.data(), part->second.second, ggml_nbytes(copy->second));
      }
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
  fold_conv_norms(fold_inputs);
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

// The auxiliary CTC and boundary heads serve word timing, not transcription. On CUDA they stay off the
// device; elsewhere every tensor is loaded as before.
bool Transcriber::Model::resident(std::string_view name) const {
  return !direct_cuda_ || !name.starts_with("aux_ctc.");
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

Tensor* Transcriber::Model::linear(ggml_context* g, Tensor* x, const std::string& name, int width, bool bias) {
  auto* y = ggml_mul_mat(g, weight(name + ".weight", {x->ne[0], width}, true), x);
  return bias ? ggml_add(g, y, vector_weight(name + ".bias", width)) : y;
}

Tensor* Transcriber::Model::norm(ggml_context* g, Tensor* x, const std::string& name) {
  return ggml_mul(g, ggml_rms_norm(g, x, kNormEps), vector_weight(name + ".weight", x->ne[0]));
}

// Registers a fused projection: parts are layer names whose ".weight" matrices share their input width.
void Transcriber::Model::fuse(const std::string& key, const std::vector<std::string>& parts, bool bias) {
  Fused group{parts};
  int64_t width = 0;
  const auto* first = by_name_.at(parts.front() + ".weight");
  for (const auto& part : parts) {
    const auto* matrix = weight(part + ".weight", {first->ne[0], by_name_.at(part + ".weight")->ne[1]}, true);
    if (matrix->type != first->type || ggml_n_dims(matrix) != 2) return;
    width += matrix->ne[1];
  }
  group.weight = ggml_new_tensor_2d(fused_ctx_.get(), first->type, first->ne[0], width);
  ggml_set_name(group.weight, (key + ".weight").c_str());
  if (bias) {
    group.bias = ggml_new_tensor_1d(vector_ctx_.get(), GGML_TYPE_F32, width);
    ggml_set_name(group.bias, (key + ".bias").c_str());
    size_t offset = 0;
    for (const auto& part : parts) {
      const auto* vector = weight(part + ".bias", {by_name_.at(part + ".weight")->ne[1]});
      fused_bias_parts_.emplace(vector->name, std::pair{group.bias, offset});
      offset += vector->ne[0] * sizeof(float);
    }
  }
  fused_.emplace(key, std::move(group));
}

Tensor* Transcriber::Model::fused_linear(ggml_context* g, Tensor* x, const std::string& key) const {
  const auto& group = fused_.at(key);
  auto* y = ggml_mul_mat(g, group.weight, x);
  return group.bias ? ggml_add(g, y, group.bias) : y;
}

// The fused q, k and v projections of x, each a [head, count, tokens] view of one product.
std::array<Tensor*, 3> Transcriber::Model::fused_heads(ggml_context* g, Tensor* x, const std::string& key,
                                                       int head, std::array<int, 3> counts) const {
  auto* y = fused_linear(g, x, key);
  std::array<Tensor*, 3> views{};
  int64_t row = 0;
  for (int i = 0; i < 3; ++i) {
    views[i] = ggml_view_3d(g, y, head, counts[i], y->ne[1], head * y->nb[0], y->nb[1], row * y->nb[0]);
    row += static_cast<int64_t>(head) * counts[i];
  }
  return views;
}

Tensor* Transcriber::Model::mlp(ggml_context* g, Tensor* x, const std::string& name, int width, bool bias) {
  if (fused_.contains(name + ".gate_up")) {
    auto* gated = ggml_swiglu(g, fused_linear(g, x, name + ".gate_up"));
    return linear(g, gated, name + ".down_proj", static_cast<int>(x->ne[0]), bias);
  }
  auto* gate = ggml_silu(g, linear(g, x, name + ".gate_proj", width, bias));
  auto* up = linear(g, x, name + ".up_proj", width, bias);
  return linear(g, ggml_mul(g, gate, up), name + ".down_proj", static_cast<int>(x->ne[0]), bias);
}

Tensor* Transcriber::Model::attention_projection(ggml_context* g, Tensor* input, int head, int count,
                                                     const std::string& name, const std::string& norm_name,
                                                     Tensor* positions, Tensor* projected) {
  if (!projected) projected = ggml_reshape_3d(g, linear(g, input, name, count * head), head, count, input->ne[1]);
  if (!norm_name.empty()) {
    projected = norm(g, projected, norm_name);
    if (positions) {
      projected = ggml_rope_ext(g, projected, positions, nullptr, head, GGML_ROPE_TYPE_NEOX, 0,
                               10000.f, 1.f, 0.f, 1.f, 0.f, 0.f);
    }
  }
  return ggml_cont(g, ggml_permute(g, projected, 0, 2, 1, 3));
}

Tensor* Transcriber::Model::attention(ggml_context* g, Tensor* x, Tensor* source, const std::string& name,
                                     int kv_heads, Tensor* positions, Tensor* mask, bool encoder,
                                     const std::array<Tensor*, 2>& cached) {
  constexpr int heads = 8;
  const auto width = static_cast<int>(x->ne[0]);
  const int head = width / heads;
  std::array<Tensor*, 3> fused{};
  if (!source && !cached[0] && fused_.contains(name + ".qkv")) {
    fused = fused_heads(g, x, name + ".qkv", head, {heads, kv_heads, kv_heads});
  }
  if (!source) source = x;
  auto* q = attention_projection(g, x, head, heads, name + (encoder ? ".linear_q" : ".q_proj"),
                                 name + ".q_norm", positions, fused[0]);
  auto* k = cached[0] ? cached[0] : attention_projection(g, source, head, kv_heads,
      name + (encoder ? ".linear_k" : ".k_proj"), name + ".k_norm", positions, fused[1]);
  auto* v = cached[1] ? cached[1] : attention_projection(g, source, head, kv_heads,
      name + (encoder ? ".linear_v" : ".v_proj"), "", nullptr, fused[2]);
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
  std::array<Tensor*, 3> fused{};
  if (fused_.contains(name + ".qkv")) fused = fused_heads(g, x, name + ".qkv", head, {heads, kv_heads, kv_heads});
  auto* q = attention_projection(g, x, head, heads, name + ".q_proj", name + ".q_norm", positions, fused[0]);
  auto* k = attention_projection(g, x, head, kv_heads, name + ".k_proj", name + ".k_norm", positions, fused[1]);
  auto* v = attention_projection(g, x, head, kv_heads, name + ".v_proj", "", nullptr, fused[2]);
  // ggml_set_rows returns a view of the cache, so attention runs after the new rows are stored.
  auto* keys = ggml_set_rows(g, cache[0], k, positions);
  auto* values = ggml_set_rows(g, cache[1], v, positions);
  auto* y = ggml_flash_attn_ext(g, q, keys, values, mask, 1.f / std::sqrt(static_cast<float>(head)), 0.f, 0.f);
  y = ggml_reshape_2d(g, y, width, x->ne[1]);
  return linear(g, y, name + ".o_proj", width);
}

std::array<Tensor*, 2> Transcriber::Model::cross_keys_values(ggml_context* g, Tensor* encoded, int layer) {
  const auto name = std::string(kDecoder) + "layers." + std::to_string(layer) + ".cross_attention";
  return {attention_projection(g, encoded, 128, 8, name + ".k_proj", name + ".k_norm", nullptr),
          attention_projection(g, encoded, 128, 8, name + ".v_proj", "", nullptr)};
}

// Batch norm after a depthwise convolution is an affine map per channel, scale = gamma / sqrt(var + eps),
// so it folds into the convolution: kernel * scale and (bias - mean) * scale + beta. The graphs that
// check_tensors builds create the folded tensors, so they exist before the weights are read.
std::array<Tensor*, 2> Transcriber::Model::folded_conv(const std::string& name) {
  const int width = encoder_width_;
  weight(name + ".depthwise_conv.weight", {9, 1, width});
  for (const char* suffix : {".depthwise_conv.bias", ".batch_norm.running_mean", ".batch_norm.running_var",
                             ".batch_norm.weight", ".batch_norm.bias"}) {
    weight(name + suffix, {width});
  }
  if (const auto found = folded_.find(name); found != folded_.end()) return found->second;
  if (vector_buffer_) throw std::logic_error("Cohere folded convolution requested after load: " + name);
  auto* kernel = ggml_new_tensor_2d(vector_ctx_.get(), GGML_TYPE_F32, width, 9);
  auto* bias = ggml_new_tensor_1d(vector_ctx_.get(), GGML_TYPE_F32, width);
  return folded_.emplace(name, std::array<Tensor*, 2>{kernel, bias}).first->second;
}

void Transcriber::Model::fold_conv_norms(const std::unordered_map<std::string, std::vector<float>>& host) {
  const int width = encoder_width_;
  std::vector<float> kernel(static_cast<size_t>(width) * 9), bias(width);
  for (const auto& [name, tensors] : folded_) {
    const auto& w = host.at(name + ".depthwise_conv.weight");
    const auto& b = host.at(name + ".depthwise_conv.bias");
    const auto& mean = host.at(name + ".batch_norm.running_mean");
    const auto& var = host.at(name + ".batch_norm.running_var");
    const auto& gamma = host.at(name + ".batch_norm.weight");
    const auto& beta = host.at(name + ".batch_norm.bias");
    for (int c = 0; c < width; ++c) {
      const float scale = gamma[c] / std::sqrt(var[c] + 1e-5f);
      for (int tap = 0; tap < 9; ++tap) {
        kernel[static_cast<size_t>(tap) * width + c] = w[static_cast<size_t>(c) * 9 + tap] * scale;
      }
      bias[c] = (b[c] - mean[c]) * scale + beta[c];
    }
    ggml_backend_tensor_set(tensors[0], kernel.data(), 0, kernel.size() * sizeof(float));
    ggml_backend_tensor_set(tensors[1], bias.data(), 0, bias.size() * sizeof(float));
  }
}

// On CUDA, depthwise convolutions run as one direct kernel. The im2col form expands the input by the kernel
// area in F16 before a matrix product; for a 35-second chunk that expansion is the encoder's largest buffer.
Tensor* Transcriber::Model::depthwise_conv(ggml_context* g, Tensor* kernel, Tensor* x, int stride, int pad_x,
                                           int pad_y) {
  if (direct_cuda_) return ggml_conv_2d_dw_direct(g, kernel, x, stride, stride, pad_x, pad_y, 1, 1);
  return ggml_conv_2d_dw(g, kernel, x, stride, stride, pad_x, pad_y, 1, 1);
}

// The normalized log-mel features, [kBins, frames], of padded samples: frame f reads samples f * kHop to
// f * kHop + kWindow - 1. Each bin is normalized over the frames with its mean and sample standard deviation.
Tensor* Transcriber::Model::spectrogram(ggml_context* g, Tensor* samples, int64_t frames) {
  constexpr int bins = kFft / 2 + 1;
  auto* windows = ggml_cont(g, ggml_view_2d(g, samples, kWindow, frames, kHop * sizeof(float), 0));
  auto* parts = ggml_sqr(g, ggml_mul_mat(g, stft_basis_, windows));
  auto* power = ggml_add(g, ggml_view_2d(g, parts, bins, frames, parts->nb[1], 0),
                         ggml_view_2d(g, parts, bins, frames, parts->nb[1], bins * parts->nb[0]));
  auto* logs = ggml_log(g, ggml_scale_bias(g, ggml_mul_mat(g, mel_filters_, power), 1.f, 0x1p-24f));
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
    auto* y = depthwise ? depthwise_conv(g, w, input, stride, padding, padding)
                        : direct_cuda_ && input->ne[2] == 1
                              ? ggml_conv_2d_direct(g, w, input, stride, stride, padding, padding, 1, 1)
                              : ggml_conv_2d(g, w, input, stride, stride, padding, padding, 1, 1);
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
    auto* y = ggml_mul_mat(g, ggml_reshape_2d(g, w, input->ne[0], out), input);
    return ggml_add(g, y, vector_weight(prefix + ".bias", out));
  };
  x = pointwise(x, 1, 2 * width);
  auto* a = ggml_view_2d(g, x, width, frames, x->nb[1], 0);
  auto* b = ggml_view_2d(g, x, width, frames, x->nb[1], width * x->nb[0]);
  x = ggml_mul(g, a, ggml_sigmoid(g, b));
  if (direct_cuda_) {
    // Channel-last depthwise convolution on [width, frames] without transposes, then the folded norm's bias.
    const auto [kernel, bias] = folded_conv(name);
    auto* input = ggml_permute(g, ggml_reshape_4d(g, x, width, frames, 1, 1), 2, 0, 1, 3);
    x = ggml_conv_2d_dw_direct(g, ggml_permute(g, kernel, 3, 0, 1, 2), input, 1, 1, 4, 0, 1, 1);
    x = ggml_reshape_2d(g, ggml_permute(g, x, 1, 2, 0, 3), width, frames);
    return pointwise(ggml_silu(g, ggml_add(g, x, bias)), 2, width);
  }
  x = ggml_cont(g, ggml_transpose(g, x));
  auto* w = ggml_reshape_4d(g, half_weight(name + ".depthwise_conv.weight", {9, 1, width}), 9, 1, 1, width);
  x = depthwise_conv(g, w, ggml_reshape_4d(g, x, frames, 1, width, 1), 1, 4, 0);
  x = ggml_cont(g, ggml_transpose(g, ggml_reshape_2d(g, x, frames, width)));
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
    auto* y = attention(g, norm(g, x, name + ".norm_self_att"), nullptr, name + ".self_attn",
                        8, positions, nullptr, true);
    x = ggml_add(g, x, y);
    x = ggml_add(g, x, convolution(g, norm(g, x, name + ".norm_conv"), name + ".conv"));
    feed_forward("2");
  }
  x = norm(g, x, "encoder.final_norm");
  return linear(g, x, std::string(kDecoder) + "encoder_bridge", 1024);
}

DecoderMemory Transcriber::Model::decoder_memory(int capacity) {
  DecoderMemory memory;
  memory.capacity = capacity;
  memory.ctx.reset(ggml_init({(4 * decoder_layers_ + 1) * ggml_tensor_overhead(), nullptr, true}));
  if (!memory.ctx) throw std::runtime_error("cannot allocate Cohere decoder memory context");
  // CUDA flash attention converts F32 keys and values to F16 at every call, so on CUDA they are stored as F16,
  // the same values, converted once.
  const auto type = direct_cuda_ ? GGML_TYPE_F16 : GGML_TYPE_F32;
  auto* m = memory.ctx.get();
  memory.cross_mask = ggml_new_tensor_2d(m, GGML_TYPE_F16, capacity, kPromptTokens);
  for (int layer = 0; layer < decoder_layers_; ++layer) {
    for (auto& rows : memory.cross[layer]) rows = ggml_new_tensor_3d(m, type, 128, capacity, 8);
    for (auto& rows : memory.self[layer]) rows = ggml_new_tensor_3d(m, type, 128, kContext, 4);
  }
  auto* device = accelerator_ ? accelerator_.get() : backend_.get();
  memory.buffer.reset(ggml_backend_alloc_ctx_tensors(memory.ctx.get(), device));
  if (!memory.buffer) throw std::runtime_error("cannot allocate Cohere decoder memory");
  // Attention weights masked rows by zero, so unused cache rows must hold finite values.
  ggml_backend_buffer_clear(memory.buffer.get(), 0);
  return memory;
}

void Transcriber::Model::encode(std::span<const float> pcm, DecoderMemory& memory) {
  // On CUDA the input is the padded, pre-emphasized samples and the graph computes the features; elsewhere the
  // input is the features.
  std::vector<float> input;
  int64_t mel_frames = 0;
  if (stft_basis_) {
    mel_frames = static_cast<int64_t>(pcm.size()) / kHop;
    const auto samples = preemphasized(pcm, threads_, true);
    input.assign(static_cast<size_t>(mel_frames) * kHop + kWindow, 0.f);
    const auto count = std::min(samples.size(), input.size() - kWindow / 2);
    std::copy_n(samples.begin(), count, input.begin() + kWindow / 2);
  } else {
    const auto* filters = weight("preprocessor.featurizer.fb", {257, 128});
    std::vector<ggml_bf16_t> mel_filters(257 * 128);
    ggml_backend_tensor_get(filters, mel_filters.data(), 0, ggml_nbytes(filters));
    input = log_mel(pcm, mel_filters, threads_);
    mel_frames = static_cast<int64_t>(input.size() / kBins);
  }
  // On CUDA a prepared encoder graph is kept per log-mel length (a few of them, most recent first). Running the
  // same graph again lets the backend replay it as a captured CUDA graph instead of launching every kernel.
  std::unique_ptr<EncoderPass> local;
  EncoderPass* pass = nullptr;
  if (direct_cuda_) {
    auto found = std::find_if(cuda_encoders_.begin(), cuda_encoders_.end(),
                              [&](const auto& item) { return item->mel_frames == mel_frames; });
    if (found != cuda_encoders_.end()) std::rotate(cuda_encoders_.begin(), found, found + 1);
  }
  if (direct_cuda_ && !cuda_encoders_.empty() && cuda_encoders_.front()->mel_frames == mel_frames) {
    pass = cuda_encoders_.front().get();
  } else {
    // Free the oldest kept graph before allocating a new one, so at most kCachedEncoders compute buffers exist.
    if (direct_cuda_ && cuda_encoders_.size() >= kCachedEncoders) cuda_encoders_.pop_back();
    local = std::make_unique<EncoderPass>();
    local->mel_frames = mel_frames;
    auto* g = local->build.ctx.get();
    local->audio = stft_basis_ ? ggml_new_tensor_1d(g, GGML_TYPE_F32, static_cast<int64_t>(input.size()))
                               : ggml_new_tensor_2d(g, GGML_TYPE_F32, kBins, mel_frames);
    ggml_set_input(local->audio);
    auto* features = stft_basis_ ? spectrogram(g, local->audio, mel_frames) : local->audio;
    auto* x = encoder(g, features, &local->positions);
    local->frames = static_cast<int>(x->ne[1]);
    if (local->frames > memory.capacity) throw std::logic_error("Cohere chunk exceeds its decoder memory");
    for (int layer = 0; layer < decoder_layers_; ++layer) {
      const auto cross = cross_keys_values(g, x, layer);
      for (int i = 0; i < 2; ++i) {
        auto* rows = memory.cross[layer][i];
        local->build.add_output(ggml_cpy(g, cross[i], ggml_view_3d(g, rows, rows->ne[0], local->frames, rows->ne[2],
                                                                   rows->nb[1], rows->nb[2], 0)));
      }
    }
    local->build.prepare(accelerator_.get(), backend_.get(), direct_cuda_);
    local->memory = &memory;
    pass = local.get();
    if (direct_cuda_) {
      cuda_encoders_.insert(cuda_encoders_.begin(), std::move(local));
    }
  }
  if (pass->memory != &memory) throw std::logic_error("Cohere encoder graph bound to another decoder memory");
  const auto frames = pass->frames;
  std::vector<ggml_fp16_t> mask(static_cast<size_t>(memory.capacity) * kPromptTokens, ggml_fp32_to_fp16(-INFINITY));
  for (int q = 0; q < kPromptTokens; ++q) {
    std::fill_n(mask.begin() + static_cast<size_t>(q) * memory.capacity, frames, ggml_fp32_to_fp16(0.f));
  }
  ggml_backend_tensor_set(memory.cross_mask, mask.data(), 0, mask.size() * sizeof(ggml_fp16_t));
  // Input tensors are set on every run: the graph allocator may reuse their memory once they have been read.
  std::vector<int32_t> indices(frames);
  std::iota(indices.begin(), indices.end(), 0);
  ggml_backend_tensor_set(pass->positions, indices.data(), 0, indices.size() * sizeof(int32_t));
  ggml_backend_tensor_set(pass->audio, input.data(), 0, input.size() * sizeof(float));
  pass->build.compute(direct_cuda_ ? accelerator_.get() : backend_.get());
}

Tensor* Transcriber::Model::decoder(ggml_context* g, Tensor* input, Tensor* positions, Tensor* mask,
                                    const DecoderMemory& memory) {
  auto* embedding = weight(kEmbedding, {1024, 16384});
  auto* x = ggml_cast(g, embed_tokens(g, embedding, input), GGML_TYPE_F32);
  auto* cross_mask = ggml_view_2d(g, memory.cross_mask, memory.capacity, input->ne[0], memory.cross_mask->nb[1], 0);
  for (int layer = 0; layer < decoder_layers_; ++layer) {
    const auto name = std::string(kDecoder) + "layers." + std::to_string(layer);
    x = ggml_add(g, x, self_attention(g, norm(g, x, name + ".self_norm"), name + ".self_attention",
                                      positions, mask, memory.self[layer]));
    auto* y = attention(g, norm(g, x, name + ".cross_norm"), nullptr, name + ".cross_attention",
                        8, nullptr, cross_mask, false, memory.cross[layer]);
    x = ggml_add(g, x, y);
    x = ggml_add(g, x, mlp(g, norm(g, x, name + ".ffn_norm"), name + ".ffn", 3072, false));
  }
  x = norm(g, x, std::string(kDecoder) + "final_norm");
  const auto count = input->ne[0];
  x = ggml_view_2d(g, x, 1024, 1, x->nb[1], (count - 1) * x->nb[1]);
  return ggml_cast(g, project_logits(g, embedding, ggml_cast(g, x, GGML_TYPE_BF16)), GGML_TYPE_F32);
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
  memory.capacity = static_cast<int>(encoded->ne[1]);
  memory.cross_mask = ggml_new_tensor_2d(g, GGML_TYPE_F16, memory.capacity, kPromptTokens);
  for (int layer = 0; layer < decoder_layers_; ++layer) {
    memory.cross[layer] = cross_keys_values(e, encoded, layer);
    for (auto& rows : memory.self[layer]) {
      rows = ggml_new_tensor_3d(g, direct_cuda_ ? GGML_TYPE_F16 : GGML_TYPE_F32, 128, kContext, 4);
    }
  }
  decoder(g, ggml_new_tensor_1d(g, GGML_TYPE_I32, 2), ggml_new_tensor_1d(g, GGML_TYPE_I32, 2),
          ggml_new_tensor_2d(g, GGML_TYPE_F16, kContext, 2), memory);
}

DecoderPass Transcriber::Model::decoder_pass(const DecoderMemory& memory, int count) {
  DecoderPass pass;
  auto* g = pass.build.ctx.get();
  pass.tokens = ggml_new_tensor_1d(g, GGML_TYPE_I32, count);
  pass.positions = ggml_new_tensor_1d(g, GGML_TYPE_I32, count);
  pass.mask = ggml_new_tensor_2d(g, GGML_TYPE_F16, kContext, count);
  for (auto* tensor : {pass.tokens, pass.positions, pass.mask}) ggml_set_input(tensor);
  pass.logits = decoder(g, pass.tokens, pass.positions, pass.mask, memory);
  if (direct_cuda_) {
    pass.best = ggml_argmax(g, pass.logits);
    pass.check = ggml_sum(g, pass.logits);
    pass.build.add_output(pass.best);
    pass.build.add_output(pass.check);
  } else {
    pass.build.add_output(pass.logits);
  }
  pass.build.prepare(accelerator_.get(), backend_.get(), direct_cuda_);
  return pass;
}

// Runs the decoder on tokens at positions position, position + 1, ... and returns the greedy next token.
int Transcriber::Model::predict(DecoderPass& pass, std::span<const int32_t> tokens, int position) {
  const auto count = static_cast<int>(tokens.size());
  std::vector<int32_t> positions(count);
  std::iota(positions.begin(), positions.end(), position);
  std::vector<ggml_fp16_t> mask(static_cast<size_t>(kContext) * count, ggml_fp32_to_fp16(-INFINITY));
  for (int q = 0; q < count; ++q) {
    std::fill_n(mask.begin() + static_cast<size_t>(q) * kContext, position + q + 1, ggml_fp32_to_fp16(0.f));
  }
  if (pass.best) {
    // One synchronization per step: the uploads, the graph and the readback are queued on the CUDA stream.
    auto* cuda = accelerator_.get();
    ggml_backend_tensor_set_async(cuda, pass.tokens, tokens.data(), 0, tokens.size_bytes());
    ggml_backend_tensor_set_async(cuda, pass.positions, positions.data(), 0, positions.size() * sizeof(int32_t));
    ggml_backend_tensor_set_async(cuda, pass.mask, mask.data(), 0, mask.size() * sizeof(ggml_fp16_t));
    if (ggml_backend_graph_compute_async(cuda, pass.build.graph) != GGML_STATUS_SUCCESS) {
      throw std::runtime_error("Cohere graph execution failed");
    }
    int32_t best = 0;
    float sum = 0;
    ggml_backend_tensor_get_async(cuda, pass.best, &best, 0, sizeof(best));
    ggml_backend_tensor_get_async(cuda, pass.check, &sum, 0, sizeof(sum));
    ggml_backend_synchronize(cuda);
    if (!std::isfinite(sum)) throw std::runtime_error("nonfinite Cohere logits");
    return best;
  }
  ggml_backend_tensor_set(pass.tokens, tokens.data(), 0, tokens.size_bytes());
  ggml_backend_tensor_set(pass.positions, positions.data(), 0, positions.size() * sizeof(int32_t));
  ggml_backend_tensor_set(pass.mask, mask.data(), 0, mask.size() * sizeof(ggml_fp16_t));
  pass.build.compute(direct_cuda_ ? accelerator_.get() : backend_.get());
  std::vector<float> scores(tokens_.size());
  ggml_backend_tensor_get(pass.logits, scores.data(), 0, scores.size() * sizeof(float));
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

std::string Transcriber::Model::run(std::span<const float> pcm, std::string_view language,
                                    std::string_view mode, const std::function<bool()>& cancelled) {
  if (pcm.size() < 2 * kHop || pcm.size() > kMaxSamples ||
      !std::all_of(pcm.begin(), pcm.end(), [](float sample) { return std::isfinite(sample); })) {
    throw std::invalid_argument("Cohere requires finite 16 kHz audio lasting 0.02 to 35 seconds");
  }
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
  // The prompt runs as one prefill pass. Each later step feeds only the newest token.
  std::unique_ptr<DecoderState> chunk_state;
  if (direct_cuda_ && !cuda_decoder_) {
    cuda_decoder_ = std::make_unique<DecoderState>();
    // Rows are padded to a multiple of 256: CUDA's single-query flash attention kernel needs that cache length,
    // and the cross mask hides the padding rows like any other unused row.
    constexpr int kCudaRows = 256;
    const int rows = (encoded_frames(kMaxSamples / kHop) + kCudaRows - 1) / kCudaRows * kCudaRows;
    cuda_decoder_->memory = decoder_memory(rows);
    cuda_decoder_->prefill = decoder_pass(cuda_decoder_->memory, kPromptTokens);
    cuda_decoder_->step = decoder_pass(cuda_decoder_->memory, 1);
  }
  if (!direct_cuda_) {
    chunk_state = std::make_unique<DecoderState>();
    chunk_state->memory = decoder_memory(encoded_frames(static_cast<int>(pcm.size()) / kHop));
  }
  auto& state = direct_cuda_ ? *cuda_decoder_ : *chunk_state;
  encode(pcm, state.memory);
  if (!direct_cuda_) {
    state.prefill = decoder_pass(state.memory, kPromptTokens);
    state.step = decoder_pass(state.memory, 1);
  }
  auto& prefill = state.prefill;
  auto& step = state.step;
  while (prompt.size() < kContext) {
    if (cancelled && cancelled()) throw std::runtime_error("Cohere transcription cancelled");
    const auto position = static_cast<int>(prompt.size()) - 1;
    const auto token = prompt.size() == start ? predict(prefill, prompt, 0)
                                              : predict(step, std::span(prompt).last(1), position);
    if (token == kEndOfText) return decode(prompt, start);
    prompt.push_back(token);
  }
  throw std::runtime_error("Cohere transcription reached its token limit before end of transcript");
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

std::string Transcriber::run(std::span<const float> pcm, std::string_view language,
                             std::string_view mode, const std::function<bool()>& cancelled) {
  validate_options(language, mode);
  return model_->run(pcm, language, mode, cancelled);
}

}  // namespace mm_cohere_asr

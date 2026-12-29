#include "qwen_image_21_pipeline.h"

#include "cpu_core_binding.h"
#include "gpu_scratch.h"
#include "fast_f16_sums.h"
#include "minimax_h3_vision.h"
#include "minimax_h3_weights.h"
#include "phase_memory.h"
#include "qwen3_vl_text.h"
#include "qwen_image_21_checkpoint.h"
#include "qwen_image_21_noise.h"
#include "ggml_weight_stream.h"
#include "qwen_image_21_preprocess.h"
#include "qwen_image_21_text_copy.h"
#include "parallel_load.h"
#include "registered_memory.h"
#include "qwen_image_21_vae.h"
#include "qwen_image_tokenizer.h"
#include "vc/ggml_finish.h"
#include "weight_ring.h"

#include <ggml-alloc.h>
#include <ggml-backend.h>
#include "ggml_cpu_backend.h"
#include <nlohmann/json.hpp>

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <exception>
#include <fstream>
#include <limits>
#include <map>
#include <mutex>
#include <numeric>
#include <stdexcept>
#include <string>
#include <utility>
#include <thread>

#if defined(__APPLE__)
#include <TargetConditionals.h>
#endif

namespace vc::media {
namespace {

using Context = std::unique_ptr<ggml_context, decltype(&ggml_free)>;
using Backend = std::unique_ptr<ggml_backend, decltype(&ggml_backend_free)>;
using Buffer = std::unique_ptr<ggml_backend_buffer, decltype(&ggml_backend_buffer_free)>;
using Workspace = std::unique_ptr<ggml_gallocr, decltype(&ggml_gallocr_free)>;
using Event = std::unique_ptr<ggml_backend_event, decltype(&ggml_backend_event_free)>;

class CpuGraphCancellation {
 public:
  CpuGraphCancellation(ggml_backend_t backend, const std::function<void()>& check_cancel)
      : backend_(backend), check_cancel_(check_cancel) {
    if (backend_) {
      set_abort_ = cpu_abort_callback(backend_);
      set_abort_(backend_, abort, this);
    }
  }

  CpuGraphCancellation(const CpuGraphCancellation&) = delete;
  CpuGraphCancellation& operator=(const CpuGraphCancellation&) = delete;

  ~CpuGraphCancellation() {
    if (set_abort_) set_abort_(backend_, nullptr, nullptr);
  }

 private:
  static bool abort(void* data) noexcept {
    try {
      static_cast<const CpuGraphCancellation*>(data)->check_cancel_();
      return false;
    } catch (...) {
      return true;
    }
  }

  ggml_backend_t backend_;
  ggml_backend_set_abort_callback_t set_abort_ = nullptr;
  const std::function<void()>& check_cancel_;
};

Context tensor_context(size_t bytes) {
  Context context(ggml_init({bytes, nullptr, true}), &ggml_free);
  if (!context) throw std::runtime_error("Qwen Image tensor metadata allocation failed");
  return context;
}

Buffer allocate(ggml_context* context, ggml_backend_t backend) {
  Buffer buffer(ggml_backend_alloc_ctx_tensors(context, backend), &ggml_backend_buffer_free);
  if (!buffer) throw QwenImage21OutOfMemory("Qwen Image tensor allocation failed");
  return buffer;
}

// bf16_weight_gemm: products with a BF16 weight keep the default precision, so GGML CUDA/HIP rounds the activations to
// BF16 and runs the tensor-core GEMM with FP32 accumulation (cuBLAS/hipBLAS COMPUTE_32F) instead of widening the
// weights and running an FP32 GEMM. Activation-by-activation products (attention) keep the FP32 flags.
// float16_sums: products with an F16 weight and flash attention may add up products in F16 (fast_f16_sums.h).
// denoiser: on Metal, its matmuls get their activations at the weights' width, as z_image.cc does: with packed weights
// most of a matmul's time on a Mac is the read of FP32 activations.
ggml_cgraph* build_graph(ggml_backend_t backend, ggml_context* context, ggml_tensor* output, bool float_inputs,
                         bool cast_weights = false, std::span<ggml_tensor* const> extra_outputs = {}, bool bf16_weight_gemm = false,
                         size_t nodes = 8192, bool float16_sums = false, bool denoiser = false, bool extras_first = false) {
  const auto expand = [&] {
    auto* graph = ggml_new_graph_custom(context, nodes, false);
    const auto add = [&](ggml_tensor* node) {
      ggml_set_output(node);
      ggml_build_forward_expand(graph, node);
    };
    if (!extras_first) add(output);
    for (auto* extra : extra_outputs) add(extra);
    if (extras_first) add(output);
    return graph;
  };
  const bool rocm = std::string_view(ggml_backend_name(backend)).starts_with("ROCm");
#if defined(__APPLE__) && TARGET_OS_OSX
  const bool narrow = denoiser && std::string_view(ggml_backend_name(backend)).starts_with("MTL");
#else
  (void) denoiser;
  constexpr bool narrow = false;
#endif
  auto* graph = expand();
  for (int i = 0; i < ggml_graph_n_nodes(graph); ++i) {
    auto* node = ggml_graph_node(graph, i);
    if (node->op == GGML_OP_MUL_MAT) {
      if (bf16_weight_gemm && node->src[0]->type == GGML_TYPE_BF16) continue;
      if (cast_weights && node->src[0]->type == GGML_TYPE_BF16)
        node->src[0] = ggml_cast(context, node->src[0], GGML_TYPE_F32);
      qwen_image_21_matmul_precision(node, float_inputs, rocm,
                                     [&](const auto* matmul) { return ggml_backend_supports_op(backend, matmul); });
      const auto* weight = node->src[0]->view_src ? node->src[0]->view_src : node->src[0];
      auto* input = node->src[1];
      if (narrow && weight->op == GGML_OP_NONE && weight->type != GGML_TYPE_F32 && input->type == GGML_TYPE_F32 &&
          input->ne[1] > 1) {  // a single vector keeps FP32
        node->src[1] = ggml_cast(context, input, weight->type == GGML_TYPE_BF16 ? GGML_TYPE_BF16 : GGML_TYPE_F16);
        // Packed weights take F16 activations only on Metal's matrix path, so not the timesteps' two rows.
        if (!ggml_backend_supports_op(backend, node)) node->src[1] = input;
      }
    }
    if (float16_sums) allow_float16_sums(node), keep_group_input(node);
  }
  if (cast_weights || narrow) graph = expand();
  return graph;
}

Workspace allocate_graph(ggml_backend_t backend, ggml_cgraph* graph) {
  Workspace memory(ggml_gallocr_new(ggml_backend_get_default_buffer_type(backend)), &ggml_gallocr_free);
  if (!memory || !ggml_gallocr_alloc_graph(memory.get(), graph))
    throw QwenImage21OutOfMemory("Qwen Image graph workspace allocation failed");
  return memory;
}

// Full memory is an error the server can act on.
class RequestMemory : public PhaseMemory {
 public:
  using PhaseMemory::PhaseMemory;
  void prepare(ggml_context* context, std::span<ggml_cgraph* const> graphs) {
    if (const char* missing = PhaseMemory::prepare(context, graphs))
      throw QwenImage21OutOfMemory("Qwen Image " + std::string(missing) + " allocation failed");
  }
};

void compute(ggml_backend_t backend, ggml_cgraph* graph) {
  const CoreBinding binding(backend);
  if (ggml_backend_graph_compute(backend, graph) != GGML_STATUS_SUCCESS)
    throw std::runtime_error("Qwen Image graph compute failed");
}

void set(ggml_tensor* tensor, const void* data) {
  ggml_backend_tensor_set(tensor, data, 0, ggml_nbytes(tensor));
}

std::vector<float> read_floats(ggml_tensor* tensor) {
  if (tensor->type != GGML_TYPE_F32) throw std::runtime_error("Qwen Image expected an FP32 graph output");
  std::vector<float> result(ggml_nelements(tensor));
  ggml_backend_tensor_get(tensor, result.data(), 0, ggml_nbytes(tensor));
  return result;
}

Backend cpu_backend(int threads) {
  if (threads < 1 || threads > 128) throw std::invalid_argument("invalid Qwen Image CPU thread count");
  ggml_backend_load_all();
  Backend backend(ggml_backend_init_by_name("CPU", nullptr), &ggml_backend_free);
  if (!backend) throw std::runtime_error("Qwen Image GGML CPU backend is unavailable");
  set_cpu_threads(backend.get(), threads);
  return backend;
}

Backend accelerator_backend(std::string_view device) {
  Backend backend(device == "CPU" ? nullptr : ggml_backend_init_by_name(std::string(device).c_str(), nullptr), &ggml_backend_free);
  if (backend && !create_queue(backend.get())) throw std::runtime_error("the GPU has no memory left for Qwen Image");
  return backend;
}

Backend cpu_blas_backend(bool enabled, int threads, std::string_view device) {
  Backend blas(nullptr, &ggml_backend_free);
  if (!enabled) return blas;
  if (device != "CPU") throw std::invalid_argument("Qwen Image cpu_blas requires the CPU device");
  blas.reset(ggml_backend_init_by_name("BLAS", nullptr));
  if (!blas) throw std::runtime_error("Qwen Image cpu_blas requires a GGML BLAS backend");
  const auto reg = ggml_backend_dev_backend_reg(ggml_backend_get_device(blas.get()));
  const auto set_threads = reinterpret_cast<ggml_backend_set_n_threads_t>(
      ggml_backend_reg_get_proc_address(reg, "ggml_backend_set_n_threads"));
  if (!set_threads) throw std::runtime_error("Qwen Image GGML BLAS backend cannot set its thread count");
  set_threads(blas.get(), threads);
  return blas;
}

constexpr int kTextWidth = 4096;
constexpr int kStripPixels = 256 * 1024;  // decoded at once on an accelerator: 512x512, or a quarter of 1024x1024
constexpr int kVisionPatch = 16;
constexpr int kVisionTile = 2 * kVisionPatch;
constexpr std::array kTextWeights{
    &Qwen3VLTextWeights::input_norm, &Qwen3VLTextWeights::query, &Qwen3VLTextWeights::key,
    &Qwen3VLTextWeights::value, &Qwen3VLTextWeights::query_norm, &Qwen3VLTextWeights::key_norm,
    &Qwen3VLTextWeights::projection, &Qwen3VLTextWeights::output_norm, &Qwen3VLTextWeights::gate,
    &Qwen3VLTextWeights::up, &Qwen3VLTextWeights::down};
constexpr size_t kTextAttentionWeights = 7;  // input_norm to projection; the rest belong to the MLP
// The seven projection matrices among kTextWeights (the rest are norm scales).
constexpr std::array<bool, kTextWeights.size()> kTextProjection{false, true, true, true, false, false, true, false, true, true, true};

struct VisionEmbedding {
  int width;
  int height;
  std::vector<float> tokens;
  std::array<std::vector<float>, 3> deepstack;
};

struct DenoiseCondition {
  std::vector<float> embeddings;
  QwenImage21Sequence sequence;
};

struct DenoiseInput {
  ggml_tensor* prompt{};
  ggml_tensor* indices{};
  ggml_tensor* timestep_indices{};
  ggml_tensor* mask{};
  std::array<ggml_tensor*, 3> coordinates{};
};

// The rows before the target (text and reference images) of one prompt, with their keys and values in every block.
struct PrefixInput {
  ggml_tensor* prompt{};
  ggml_tensor* indices{};
  ggml_tensor* mask{};
  std::array<ggml_tensor*, 3> coordinates{};
  std::array<ggml_tensor*, 3> target_coordinates{};
  std::vector<QwenImage21PrefixKV> cache;
};

PrefixInput prefix_input(ggml_context* context, const DenoiseCondition& condition, size_t blocks) {
  const auto rows = static_cast<int64_t>(condition.sequence.joint_indices.size()) - condition.sequence.target_tokens;
  PrefixInput input;
  input.prompt = ggml_new_tensor_2d(context, GGML_TYPE_F32, kTextWidth, condition.embeddings.size() / kTextWidth);
  input.indices = ggml_new_tensor_1d(context, GGML_TYPE_I32, rows);
  input.mask = ggml_new_tensor_2d(context, GGML_TYPE_F16, rows, rows);
  for (auto*& coordinate : input.coordinates) coordinate = ggml_new_tensor_1d(context, GGML_TYPE_I32, rows);
  for (auto*& coordinate : input.target_coordinates)
    coordinate = ggml_new_tensor_1d(context, GGML_TYPE_I32, condition.sequence.target_tokens);
  for (size_t block = 0; block < blocks; ++block)
    input.cache.push_back({ggml_new_tensor_3d(context, GGML_TYPE_F16, 128, 32, rows),
                           ggml_new_tensor_3d(context, GGML_TYPE_F16, 128, 32, rows)});
  return input;
}

DenoiseInput denoise_input(ggml_context* context, const DenoiseCondition& condition) {
  const auto joint = static_cast<int64_t>(condition.sequence.joint_indices.size());
  DenoiseInput input;
  input.prompt = ggml_new_tensor_2d(context, GGML_TYPE_F32, kTextWidth, condition.embeddings.size() / kTextWidth);
  input.indices = ggml_new_tensor_1d(context, GGML_TYPE_I32, joint);
  input.timestep_indices = ggml_new_tensor_1d(context, GGML_TYPE_I32, joint);
  input.mask = ggml_new_tensor_2d(context, GGML_TYPE_F16, joint, joint);
  for (auto*& coordinate : input.coordinates) coordinate = ggml_new_tensor_1d(context, GGML_TYPE_I32, joint);
  return input;
}

// Causal text rows and fully connected images, for the first rows of the sequence.
std::vector<ggml_fp16_t> attention_mask(const QwenImage21Sequence& sequence, size_t rows) {
  std::vector<ggml_fp16_t> mask(rows * rows);
  const auto blocked = ggml_fp32_to_fp16(-std::numeric_limits<float>::infinity());
  for (size_t row = 0; row < rows; ++row) {
    for (size_t key = row + 1; key < rows; ++key) {
      if (sequence.image_ids[row] < 0 || sequence.image_ids[row] != sequence.image_ids[key]) mask[row * rows + key] = blocked;
    }
  }
  return mask;
}

void upload_denoise_input(const DenoiseInput& input, const DenoiseCondition& condition) {
  const auto& sequence = condition.sequence;
  set(input.prompt, condition.embeddings.data());
  set(input.indices, sequence.joint_indices.data());
  set(input.timestep_indices, sequence.timestep_indices.data());
  for (size_t i = 0; i < input.coordinates.size(); ++i) set(input.coordinates[i], sequence.positions[i].data());
  set(input.mask, attention_mask(sequence, sequence.joint_indices.size()).data());
}

void upload_prefix_input(const PrefixInput& input, const DenoiseCondition& condition) {
  const auto& sequence = condition.sequence;
  const size_t rows = input.indices->ne[0];
  set(input.prompt, condition.embeddings.data());
  set(input.indices, sequence.joint_indices.data());
  for (size_t i = 0; i < input.coordinates.size(); ++i) {
    set(input.coordinates[i], sequence.positions[i].data());
    set(input.target_coordinates[i], sequence.positions[i].data() + rows);
  }
  set(input.mask, attention_mask(sequence, rows).data());
}

struct VisionWeights {
  Context context = tensor_context(1 << 20);
  Buffer buffer{nullptr, &ggml_backend_buffer_free};
  std::map<std::string, ggml_tensor*> tensors;
};

class TextEncoder {
 public:
  TextEncoder(const std::filesystem::path& index, ggml_backend_t backend, bool discard_converted_pages,
              ggml_backend_t stream_device, ggml_backend_t vision_device, bool stream_weights, ggml_backend_t text_device,
              RequestMemory* memory, std::string_view text_weights)
      : weights_(index), embedding_(weights_.at("model.language_model.embed_tokens.weight")),
        constants_(tensor_context(1 << 20)), buffer_(nullptr, &ggml_backend_buffer_free), backend_(backend),
        discard_converted_pages_(discard_converted_pages), stream_device_(stream_device), vision_device_(vision_device),
        stream_weights_(stream_weights || text_device), text_device_(text_device), memory_(memory) {
    if (stream_device_ == backend_) throw std::invalid_argument("Qwen Image edit text streaming requires an accelerator");
    if (text_device_) {
      ring_ = std::make_unique<WeightRing>(ggml_backend_get_device(text_device_));
      ring_->open();
    }
    direct_ = stream_weights_ && !text_device_ && !stream_device_ && is_cpu_backend(backend_) && qwen_image_21_cpu_gemm_available();
    if (embedding_.type != GGML_TYPE_BF16 || embedding_.shape[0] != 4096)
      throw std::runtime_error("unexpected Qwen Image text embedding weights");
    constexpr std::array names{
        "input_layernorm.weight", "self_attn.q_proj.weight", "self_attn.k_proj.weight", "self_attn.v_proj.weight",
        "self_attn.q_norm.weight", "self_attn.k_norm.weight", "self_attn.o_proj.weight", "post_attention_layernorm.weight",
        "mlp.gate_proj.weight", "mlp.up_proj.weight", "mlp.down_proj.weight"};
    std::vector<std::pair<ggml_tensor*, const MiniMaxH3Weight*>> uploads;
    for (int layer = 0; layer < 36; ++layer) {
      const auto prefix = "model.language_model.layers." + std::to_string(layer) + '.';
      Qwen3VLTextWeights parameters{};
      std::array<const MiniMaxH3Weight*, kTextWeights.size()> sources{};
      static_assert(names.size() == kTextWeights.size());
      for (size_t i = 0; i < names.size(); ++i) {
        const auto name = prefix + names[i];
        auto* tensor = weights_.tensor(constants_.get(), name, GGML_TYPE_F32);
        parameters.*kTextWeights[i] = tensor;
        sources[i] = &weights_.at(name);
        if (!stream_weights_) uploads.emplace_back(tensor, sources[i]);
      }
      layers_.push_back(parameters);
      if (stream_weights_) sources_.push_back(sources);
      for (size_t i = 0; i < names.size(); ++i)
        if (kTextProjection[i] && sources[i]->type != GGML_TYPE_BF16) direct_ = false;
      if (text_device_ && std::any_of(sources.begin(), sources.end(), [](const auto* source) { return source->type != GGML_TYPE_BF16; }))
        throw std::invalid_argument("Qwen Image accelerator_text needs the BF16 text encoder");
    }
    if (text_device_ && !text_weights.empty()) {
      if (text_weights != "bf16" && text_weights != "q8_0") throw std::invalid_argument("Qwen Image text_weights must be bf16 or q8_0");
      q8_ = text_weights == "q8_0";
#if defined(__linux__)
      setenv("GGML_CUDA_REGISTER_HOST", "1", 0);  // for lock_file(): ggml registers host memory only with this set
#endif
      for (const auto& layer : sources_)
        for (const auto* source : layer) copy_bytes_ += device_bytes(*source, q8_);
    }
    if (!stream_weights_) {
      buffer_ = allocate(constants_.get(), backend_);
      ggml_backend_buffer_set_usage(buffer_.get(), GGML_BACKEND_BUFFER_USAGE_WEIGHTS);
      for (const auto& [tensor, source] : uploads) weights_.upload(tensor, *source, discard_converted_pages);
    }
  }

  // Makes the page-locked copy of the streamed layers on a thread of its own, once. Call it after a picture: neither the
  // server's start nor the first picture then waits for it. Until it is ready, prompts stream the layers from the file.
  void make_copy() {
    if (!copy_bytes_ || copier_.joinable()) return;
    copier_ = std::thread([this] {
      try {
        build_copy();
      } catch (const std::exception& error) {
        copy_buffers_.clear();  // nothing reads a copy that was never complete
        registered_.clear();
        std::fprintf(stderr, "qwen-image: text encoder stays in the file: %s\n", error.what());
      }
    });
  }

  // The ring copies from the file's mapping when that is faster than reading the file. Pages that are not mapped yet then
  // fault one by one, which took the second request 0.9 s longer. Call this once the model is loaded to map them in the
  // background; until they are, the ring reads the file.
  void map_pages() {
    if (!ring_) return;
    populate_ = std::thread([this] {
      const auto map = [this](size_t first) {
        for (size_t layer = first; layer < sources_.size(); layer += 4)
          for (const auto* source : sources_[layer])
            if (!stop_) weights_.populate(*source);
      };
      std::thread others[]{std::thread(map, 1), std::thread(map, 2), std::thread(map, 3)};
      map(0);
      for (auto& other : others) other.join();
      mapped_ = true;
    });
  }

  // Keeps the weights of the last layers on the accelerator, so a prompt streams only the others: at most `most`, and as
  // many as fit beside `reserve` bytes of free memory. When `most` allows every layer, it keeps none under half of them:
  // the time saved is small beside the memory it takes. The first three layers always stream: an edit adds its reference
  // features after them.
  void keep_resident(size_t reserve, size_t most) const {
    if (!ring_ || !most) return;
    const auto lock = turn_.own();
    if (shared_ || !resident_.empty()) return;
    const bool copied = copied_, q8 = q8_ && copied;
    size_t layer_bytes = 0, free = 0, total = 0;
    for (const auto* source : sources_.front()) layer_bytes += device_bytes(*source, q8);
    ggml_backend_dev_memory(ggml_backend_get_device(text_device_), &free, &total);
    const size_t count = free > reserve ? std::min({(free - reserve) / layer_bytes, layers_.size() - 3, most}) : 0;
    if (!count || (most >= layers_.size() && count < layers_.size() / 2)) return;
    const size_t first = layers_.size() - count;
    auto context = tensor_context(1 << 20);
    std::vector<Qwen3VLTextWeights> layers(count);
    for (size_t layer = 0; layer < count; ++layer)
      for (size_t i = 0; i < kTextWeights.size(); ++i) {
        const auto* like = layers_[first + layer].*kTextWeights[i];
        layers[layer].*kTextWeights[i] = ggml_new_tensor(context.get(), device_type(*sources_[first + layer][i], q8), ggml_n_dims(like), like->ne);
      }
    Buffer buffer(ggml_backend_alloc_ctx_tensors(context.get(), text_device_), &ggml_backend_buffer_free);
    if (!buffer) return;  // the device has less than it reports: every layer streams
    ggml_backend_buffer_set_usage(buffer.get(), GGML_BACKEND_BUFFER_USAGE_WEIGHTS);
    std::vector<std::vector<WeightRing::Copy>> groups(count);
    std::vector<const MiniMaxH3Weight*> sources;
    for (size_t layer = 0; layer < count; ++layer)
      for (size_t i = 0; i < kTextWeights.size(); ++i) {
        sources.push_back(sources_[first + layer][i]);
        groups[layer].push_back({layers[layer].*kTextWeights[i], sources.back()->data});
      }
    const auto nothing = [](size_t) {};  // through the ring, which also reads ahead from a file not yet in memory
    copy_weights(groups, sources, nothing, nothing, copied);
    ggml_backend_synchronize(ring_->queue());
    resident_q8_ = q8;
    resident_context_ = std::move(context);
    resident_buffer_ = std::move(buffer);
    resident_ = std::move(layers);
  }

  // Uploads the resident layers again, in the form of the copy. Under turn_.
  void rekeep() const {
    const size_t most = resident_.size();
    ggml_backend_synchronize(text_device_);
    resident_.clear();
    resident_buffer_.reset();
    resident_context_.reset();
    keep_resident(0, most);  // their memory was just freed, and the new form is smaller
  }

  // Frees the resident layers for a phase that finds too little memory; later prompts stream every layer. False when there
  // are none, or when this thread is encoding with them.
  bool release_resident() const {
    const auto lock = turn_.own();
    if (resident_.empty() || encoding_) return false;
    ggml_backend_synchronize(text_device_);
    resident_.clear();
    resident_buffer_.reset();
    resident_context_.reset();
    return true;
  }

  // Another model is on the device, or has gone. The resident layers go back, and none are kept while it is there.
  void share_device(bool shared) {
    if (!ring_) return;
    shared_ = shared;
    if (shared) release_resident();  // waits for a prompt that is being encoded
  }
  bool shared() const { return shared_; }

  ~TextEncoder() {
    stop_ = true;
    if (copier_.joinable()) copier_.join();  // within one layer
    if (populate_.joinable()) populate_.join();
    unlock_file();  // before weights_ unmaps
  }

  VisionEmbedding encode_vision(QwenImage21Extent extent, std::span<const uint8_t> rgba) const {
    auto* device = vision_device_ ? vision_device_ : backend_;
    constexpr int hidden = 1152;
    constexpr int patch_elements = 3 * 2 * kVisionPatch * kVisionPatch;
    constexpr int table_side = 48;
    constexpr int frequencies = 36;
    const auto width = extent.width / kVisionPatch, height = extent.height / kVisionPatch;
    const auto count = size_t(width) * height;
    auto data = tensor_context(1 << 20);
    auto operations = tensor_context(16 << 20);
    auto* patches = ggml_new_tensor_2d(data.get(), GGML_TYPE_F32, patch_elements, count);
    auto* positional = ggml_new_tensor_2d(data.get(), GGML_TYPE_F32, hidden, count);
    auto* cosine = ggml_new_tensor_3d(data.get(), GGML_TYPE_F32, frequencies, 1, count);
    auto* sine = ggml_new_tensor_3d(data.get(), GGML_TYPE_F32, frequencies, 1, count);
    auto loading = vision_ ? nullptr : std::make_unique<VisionWeights>();
    auto& weights = vision_ ? *vision_ : *loading;
    // CUDA and ROCm keep the published BF16 matrices: with FP32 sums their products widen one matrix at a time, which is
    // exact, for half the memory of FP32 weights. Vectors stay FP32, as the norms read them.
    const std::string_view registry = ggml_backend_reg_name(ggml_backend_dev_backend_reg(ggml_backend_get_device(device)));
    const bool stored_matrices = registry == "CUDA" || registry == "ROCm";
    const auto features = minimax_h3_vision(operations.get(), patches, positional, cosine, sine, [&](const std::string& key) {
      const auto found = weights.tensors.find(key);
      ggml_tensor* tensor = found != weights.tensors.end() ? found->second : nullptr;
      if (!tensor) {
        if (!loading) throw std::runtime_error("missing prepared Qwen Image vision weight " + key);
        const auto& stored = weights_.at(key);
        tensor = weights_.tensor(weights.context.get(), key, stored_matrices && stored.dimensions > 1 ? stored.type : GGML_TYPE_F32);
        weights.tensors.emplace(key, tensor);
      }
      return tensor;
    }, false, is_cpu_backend(device));
    if (loading) {
      weights.buffer.reset(ggml_backend_alloc_ctx_tensors(weights.context.get(), device));
      if (!weights.buffer && memory_ && vision_device_) memory_->release();  // kept from an earlier request
      if (!weights.buffer) weights.buffer = allocate(weights.context.get(), device);
      ggml_backend_buffer_set_usage(weights.buffer.get(), GGML_BACKEND_BUFFER_USAGE_WEIGHTS);
      for (const auto& [key, tensor] : weights.tensors)
        weights_.upload(tensor, weights_.at(key), discard_converted_pages_);
      vision_ = std::move(loading);
    }
    auto* graph = build_graph(device, operations.get(), features.embedded, false, false, features.deepstack);
    Buffer storage(nullptr, &ggml_backend_buffer_free);
    Workspace workspace(nullptr, &ggml_gallocr_free);
    if (memory_ && vision_device_) {
      memory_->prepare(data.get(), {&graph, 1});
    } else {
      storage = allocate(data.get(), device);
      workspace = allocate_graph(device, graph);
    }
    std::vector<float> pixels(count * patch_elements), positions(count * hidden);
    std::vector<float> cosines(count * frequencies), sines(count * frequencies);
    const auto& position_table = weights_.at("model.visual.pos_embed.weight");
    if (position_table.type != GGML_TYPE_BF16 || position_table.shape[0] != hidden ||
        position_table.shape[1] != table_side * table_side)
      throw std::runtime_error("unexpected Qwen Image vision position table");
    const auto* table = reinterpret_cast<const ggml_bf16_t*>(position_table.data);
    std::array<float, hidden> corner{};
    for (size_t row = 0; row < count; ++row) {
      const size_t group = row / 4;
      const int y = (group / (width / 2)) * 2 + (row % 4) / 2;
      const int x = (group % (width / 2)) * 2 + row % 2;
      for (int channel = 0; channel < 3; ++channel) {
        for (int py = 0; py < kVisionPatch; ++py) {
          for (int px = 0; px < kVisionPatch; ++px) {
            const auto pixel = 4 * (size_t(y * kVisionPatch + py) * extent.width + x * kVisionPatch + px);
            const int alpha = rgba[pixel + 3];
            const int rgb = (rgba[pixel + channel] * alpha + 255 * (255 - alpha) + 127) / 255;
            const auto normalized = (float(rgb) * (1.0f / 255) - 0.5f) * 2;
            const auto offset = row * patch_elements + channel * 2 * kVisionPatch * kVisionPatch + py * kVisionPatch + px;
            pixels[offset] = normalized;
            pixels[offset + kVisionPatch * kVisionPatch] = normalized;
          }
        }
      }
      const float grid_y = float(y) * float(table_side - 1) / float(height - 1);
      const float grid_x = float(x) * float(table_side - 1) / float(width - 1);
      const int lo_y = int(grid_y), lo_x = int(grid_x);
      const int hi_y = std::min(lo_y + 1, table_side - 1), hi_x = std::min(lo_x + 1, table_side - 1);
      const float fy = grid_y - lo_y, fx = grid_x - lo_x;
      const std::array corners{lo_y * table_side + lo_x, lo_y * table_side + hi_x,
                               hi_y * table_side + lo_x, hi_y * table_side + hi_x};
      const std::array coefficients{(1 - fy) * (1 - fx), (1 - fy) * fx, fy * (1 - fx), fy * fx};
      for (size_t i = 0; i < corners.size(); ++i) {
        ggml_bf16_to_fp32_row(table + size_t(corners[i]) * hidden, corner.data(), hidden);
        for (size_t j = 0; j < corner.size(); ++j) positions[row * hidden + j] += corner[j] * coefficients[i];
      }
      for (int i = 0; i < frequencies / 2; ++i) {
        const auto scale = std::pow(10000.0f, float(i) / (frequencies / 2));
        cosines[row * frequencies + i] = std::cos(float(y) / scale);
        sines[row * frequencies + i] = std::sin(float(y) / scale);
        cosines[row * frequencies + i + frequencies / 2] = std::cos(float(x) / scale);
        sines[row * frequencies + i + frequencies / 2] = std::sin(float(x) / scale);
      }
    }
    set(patches, pixels.data());
    set(positional, positions.data());
    set(cosine, cosines.data());
    set(sine, sines.data());
    compute(device, graph);
    if (memory_ && vision_device_) memory_->encoded({&graph, 1});
    return {width / 2, height / 2, read_floats(features.embedded),
            {read_floats(features.deepstack[0]), read_floats(features.deepstack[1]), read_floats(features.deepstack[2])}};
  }

  std::vector<float> encode(const QwenImageTokens& tokens, std::span<const VisionEmbedding> references,
                            const std::function<void()>& check_cancel) const {
    const auto count = static_cast<int64_t>(tokens.ids.size());
    constexpr int width = kTextWidth;
    if (count <= 0 || tokens.system_tokens >= tokens.ids.size() || tokens.reference_offsets.size() != references.size())
      throw std::invalid_argument("Qwen Image prompt has invalid reference offsets");
    auto data = tensor_context(1 << 20);
    auto operations = tensor_context(16 << 20);
    const auto inputs = text_input(data.get(), count);
    if (ring_) {
      const auto lock = turn_.own();
      RequestMemory request(text_device_);
      return encode_on_accelerator(std::move(data), inputs, tokens, references, check_cancel, text_device_, memory_ ? *memory_ : request);
    }
    const auto [input, cosine, sine, mask] = inputs;
    const bool streamed = stream_weights_ || (!references.empty() && stream_device_);
    const auto device = streamed && stream_device_ ? stream_device_ : backend_;
    // CPU streaming: the projection GEMM reads each layer's BF16 matrices straight from the mapped GGUF
    // (no per-request F32 copy; ~2 s of conversion and 2x the memory traffic per request before).
    const bool direct = streamed && direct_ && device == backend_;
    auto mapped = tensor_context(1 << 16);
    std::array<ggml_tensor*, 3> deepstack{};
    Qwen3VLTextWeights staged{};
    const auto point = [&](size_t layer) {
      for (size_t i = 0; i < kTextWeights.size(); ++i)
        if (kTextProjection[i]) (staged.*kTextWeights[i])->data = const_cast<uint8_t*>(sources_[layer][i]->data);
    };
    ggml_tensor* output;
    if (streamed) {
      for (size_t i = 0; i < kTextWeights.size(); ++i) {
        auto* like = layers_.front().*kTextWeights[i];
        staged.*kTextWeights[i] = direct && kTextProjection[i]
            ? ggml_new_tensor(mapped.get(), GGML_TYPE_BF16, ggml_n_dims(like), like->ne)
            : ggml_dup_tensor(data.get(), like);
      }
      if (direct) point(0);
      output = qwen3_vl_text_layer(operations.get(), input, cosine, sine, mask, staged, false, direct, direct);
      if (!references.empty()) {
        deepstack[0] = ggml_new_tensor_2d(data.get(), GGML_TYPE_F32, width, count);
        output = ggml_add(operations.get(), output, deepstack[0]);
        if (direct) output = qwen_image_21_bf16(operations.get(), output);
      }
    } else {
      if (!references.empty())
        for (auto*& feature : deepstack) feature = ggml_new_tensor_2d(data.get(), GGML_TYPE_F32, width, count);
      const auto features = references.empty() ? std::span<ggml_tensor* const>{} : std::span<ggml_tensor* const>(deepstack);
      output = qwen3_vl_text_prefill(operations.get(), input, cosine, sine, mask, layers_, features);
    }
    auto* graph = build_graph(device, operations.get(), output, false);
    auto storage = allocate(data.get(), device);
    auto workspace = allocate_graph(device, graph);
    std::vector<float> values;
    if (!references.empty()) values.resize(count * width);
    const auto upload_features = [&](ggml_tensor* tensor, size_t layer) {
      fill_features(values, tokens, references, layer);
      set(tensor, values.data());
    };
    fill(inputs, tokens, references, direct);
    if (streamed) {
      // Stage one FP32 layer. The state and rotary tensors stay resident
      // while all layers use the same graph and scratch space.
      for (size_t layer = 0; layer < layers_.size(); ++layer) {
        check_cancel();
        for (size_t i = 0; i < kTextWeights.size(); ++i) {
          const auto member = kTextWeights[i];
          if (direct && kTextProjection[i]) continue;
          if (stream_weights_) weights_.upload(staged.*member, *sources_[layer][i], discard_converted_pages_);
          else ggml_backend_tensor_copy(layers_[layer].*member, staged.*member);
        }
        if (direct) point(layer);
        if (deepstack[0] && layer <= deepstack.size()) upload_features(deepstack[0], layer);
        compute(device, graph);
        if (direct && discard_converted_pages_)
          for (size_t i = 0; i < kTextWeights.size(); ++i)
            if (kTextProjection[i]) weights_.discard(*sources_[layer][i]);
        if (layer + 1 < layers_.size()) ggml_backend_tensor_copy(output, input);
      }
    } else {
      if (!references.empty())
        for (size_t layer = 0; layer < deepstack.size(); ++layer) upload_features(deepstack[layer], layer);
      compute(device, graph);
    }
    return read_prompt(output, tokens);
  }

  // The same for the prompt of a later request, while another thread uses the accelerator for an earlier one. It has a queue
  // and one layer's memory of its own, and gives way when the earlier request needs the encoder. Empty when there is no room.
  std::vector<float> encode_ahead(const QwenImageTokens& tokens, const std::function<void()>& check_cancel) const {
    struct GivesWay {};
    while (ring_ && memory_) {
      const auto lock = turn_.ahead();
      const auto full = [&] { return (!ahead_ || !ahead_->memory.held()) && memory_->available() < size_t(1) << 30; };
      if (full()) return {};  // ask before taking anything: the running request may need what is left
      if (!ahead_) {
        auto ahead = std::make_unique<Ahead>(ggml_backend_get_device(text_device_));
        if (!create_compute_queue(ahead->queue.get())) return {};  // another request has the card full
        ahead_ = std::move(ahead);
        if (full()) return {};  // the queue and its library handle took some
      }
      try {
        auto data = tensor_context(1 << 20);
        const auto inputs = text_input(data.get(), int64_t(tokens.ids.size()));
        return encode_on_accelerator(std::move(data), inputs, tokens, {}, [&] {
          check_cancel();
          if (turn_.wanted()) throw GivesWay{};
        }, ahead_->queue.get(), ahead_->memory);
      } catch (const GivesWay&) {
      }
    }
    return {};
  }

  // Whether another thread is in encode_ahead.
  bool encodes_ahead() const { return turn_.busy(); }

  // Frees the memory of encode_ahead for a phase that finds too little. False when there is none.
  bool release_ahead() const {
    const auto lock = turn_.own();
    if (!ahead_ || !ahead_->memory.held()) return false;
    ahead_->memory.release();
    return true;
  }

  // The ring's queue, for other uploads between requests. Null without accelerator text.
  ggml_backend_t copy_queue() const { return ring_ ? ring_->queue() : nullptr; }
  // The ring itself, to load the transformer through it. Null without accelerator text.
  WeightRing* ring() const { return ring_.get(); }

 private:
  struct TextInput {
    ggml_tensor* hidden;
    ggml_tensor* cosine;
    ggml_tensor* sine;
    ggml_tensor* mask;
  };

  // The type and size the device holds of a streamed weight. q8: as the page-locked copy of a Q8_0 or Q4_K preset.
  static ggml_type device_type(const MiniMaxH3Weight& source, bool q8) {
    return q8 && source.type == GGML_TYPE_BF16 && source.dimensions == 2 && source.shape[0] % 32 == 0 ? GGML_TYPE_Q8_0 : source.type;
  }
  static size_t device_bytes(const MiniMaxH3Weight& source, bool q8) {
    const auto type = device_type(source, q8);
    return type == source.type ? source.bytes : ggml_row_size(type, source.shape[0]) * size_t(source.shape[1]);
  }

  // BF16 is as the file holds it. Where the driver can page-lock a mapped file (read-only, which is what ggml's call asks
  // for), lock the file's own pages: no second copy. False: this host cannot.
  bool lock_file() {
#if defined(__linux__)
    auto* device = ggml_backend_get_device(text_device_);
    if (!is_cuda(device)) return false;
    auto* registry = ggml_backend_dev_backend_reg(device);
    const auto lock = reinterpret_cast<bool (*)(void*, size_t)>(ggml_backend_reg_get_proc_address(registry, "ggml_backend_register_host_buffer"));
    unlock_ = reinterpret_cast<void (*)(void*)>(ggml_backend_reg_get_proc_address(registry, "ggml_backend_unregister_host_buffer"));
    if (!lock || !unlock_) return false;
    const auto page = uintptr_t(sysconf(_SC_PAGESIZE));
    std::map<uintptr_t, uintptr_t> pages;  // where the pages of each tensor start and end
    for (const auto& layer : sources_)
      for (const auto* source : layer) {
        auto& end = pages[uintptr_t(source->data) / page * page];
        end = std::max(end, (uintptr_t(source->data) + source->bytes + page - 1) / page * page);
      }
    for (auto next = pages.begin(); next != pages.end();) {
      auto [begin, end] = *next++;
      while (next != pages.end() && next->first <= end) end = std::max(end, (next++)->second);
      if (!lock(reinterpret_cast<void*>(begin), end - begin)) {
        unlock_file();
        return false;
      }
      locked_.push_back(reinterpret_cast<void*>(begin));
    }
    return true;
#else
    return false;
#endif
  }
  void unlock_file() {
    for (void* run : locked_) unlock_(run);
    locked_.clear();
  }

  // Copies the streamed layers into page-locked memory: the device then reads them at the speed of the bus, where the ring
  // copies from the file at the speed of one memcpy (16 GB/s), and with q8_0 half the bytes cross it. Requests run beside
  // this, so it goes one layer at a time, and the memory is filled before it is locked where the driver can do that: the
  // driver's own page-locked allocator clears 7 to 13 GB with every other GPU call waiting.
  void build_copy() {
    // The first picture's reply goes out first: locking memory holds up GPU calls, and BF16's one lock delayed the reply by
    // 0.4 s. shortcut: a fixed second; have the server say when the reply has gone if one ever takes longer to make.
    for (int i = 0; i < 100 && !stop_; ++i) std::this_thread::sleep_for(std::chrono::milliseconds(10));
    if (!qwen_image_copy_fits(copy_bytes_)) throw std::runtime_error("not enough free system memory for a page-locked copy");
    while (!mapped_) std::this_thread::sleep_for(std::chrono::milliseconds(10));  // map_pages() is done
    if (stop_) return;
    auto* type = ggml_backend_dev_host_buffer_type(ggml_backend_get_device(text_device_));
    if (!type) throw std::runtime_error("the device has no page-locked memory");
    const auto start = std::chrono::steady_clock::now();
    const auto ready = [&](const char* how) {
      copied_ = true;
      std::fprintf(stderr, "qwen-image: text encoder page-locked%s, %.1f GB in %.1f s\n", how, double(copy_bytes_) / 1e9,
                   std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count());
    };
    if (!q8_ && lock_file()) return ready(" in place");
    constexpr size_t kPiece = 34 << 17;  // 4 MiB of whole Q8_0 blocks
    struct Piece {
      const MiniMaxH3Weight* source;
      uint8_t* to;
      size_t begin, bytes;
    };
    for (const auto& layer : sources_) {
      if (stop_) return;
      size_t size = 0;
      for (const auto* source : layer) size += GGML_PAD(device_bytes(*source, q8_), 64);
      Context arena(ggml_init({ggml_tensor_overhead(), nullptr, true}), &ggml_free);
      auto* block = ggml_new_tensor_1d(arena.get(), GGML_TYPE_I8, int64_t(size));
      auto registered = RegisteredMemory::create(arena.get(), ggml_backend_get_device(text_device_));
#if defined(__linux__)
      // Not the huge pages it asks for: beside a memory full of file pages the kernel stalls to make room for them (29 s
      // instead of 5 for 7 GB, and slow requests all that time).
      if (registered) madvise(block->data, size, MADV_NOHUGEPAGE);
#endif
      Buffer buffer(nullptr, &ggml_backend_buffer_free);
      if (!registered) {
        buffer.reset(ggml_backend_buft_alloc_buffer(type, size));
        if (!buffer) throw std::runtime_error("could not allocate page-locked system memory");
      }
      auto* to = static_cast<uint8_t*>(registered ? block->data : ggml_backend_buffer_get_base(buffer.get()));
      std::vector<Piece> pieces;
      for (const auto* source : layer) {
        copy_[source->data] = to;
        const size_t bytes = device_bytes(*source, q8_);
        for (size_t begin = 0; begin < bytes; begin += kPiece)
          pieces.push_back({source, to + begin, begin, std::min(bytes - begin, kPiece)});
        to += GGML_PAD(bytes, 64);
      }
      parallel_load(pieces.size(), 4, [&] {  // four threads leave processor time for requests
        return [&](size_t i) {
          const auto& [source, at, begin, bytes] = pieces[i];
          if (device_type(*source, q8_) == source->type) std::memcpy(at, source->data + begin, bytes);
          else qwen_image_q8_0(at, source->data + begin / 34 * 64, bytes / 34);
        };
      });
      if (registered && !registered->lock()) throw std::runtime_error("could not page-lock system memory");
      arenas_.push_back(std::move(arena));
      registered_.push_back(std::move(registered));
      copy_buffers_.push_back(std::move(buffer));
    }
    ready("");
    for (const auto& layer : sources_)
      for (const auto* source : layer) weights_.discard(*source);  // the file's pages leave the process
  }

  // Queues the copies of streamed text weights on the ring's queue, group by group: before() and after() as in WeightRing::run.
  // A copy's source is the file's data of one of `sources`. copied: from the page-locked copy, which is ready then; its
  // targets hold device_type() of the weight for q8_. One value for a whole prompt, as the copy is made beside requests.
  template <class Before, class After>
  void copy_weights(std::vector<std::vector<WeightRing::Copy>>& groups, std::span<const MiniMaxH3Weight* const> sources,
                    const Before& before, const After& after, bool copied) const {
    if (!copied)
      return ring_->run(groups, before, after, [&](const uint8_t* data, size_t bytes) {
        if (discard_converted_pages_) MiniMaxH3Weights::discard_piece(data, bytes);
      }, weights_.reader(sources), mapped_ ? 1 : std::numeric_limits<double>::infinity());
    if (!copy_.empty())  // empty: the file's own pages are locked
      for (auto& group : groups)
        for (auto& copy : group) copy.source = copy_.at(copy.source);
    ring_->open();
    try {
      for (size_t group = 0; group < groups.size(); ++group) {
        before(group);
        for (const auto& copy : groups[group])
          ggml_backend_tensor_set_async(ring_->queue(), copy.target, copy.source, 0, ggml_nbytes(copy.target));
        after(group);
      }
    } catch (...) {  // a cancelled prompt: no copy may outlive its target
      ggml_backend_synchronize(ring_->queue());
      throw;
    }
  }

  static TextInput text_input(ggml_context* data, int64_t count) {
    return {ggml_new_tensor_2d(data, GGML_TYPE_F32, kTextWidth, count), ggml_new_tensor_3d(data, GGML_TYPE_F32, 64, 1, count),
            ggml_new_tensor_3d(data, GGML_TYPE_F32, 64, 1, count), ggml_new_tensor_2d(data, GGML_TYPE_F32, count, count)};
  }

  // Token and reference embeddings, their rotary positions and the causal mask.
  void fill(const TextInput& inputs, const QwenImageTokens& tokens, std::span<const VisionEmbedding> references,
            bool bf16_rotary = false) const {
    const auto count = static_cast<int64_t>(tokens.ids.size());
    constexpr int width = kTextWidth;
    std::vector<float> embeddings(count * width), cosines(count * 64), sines(count * 64), triangle(count * count);
    const auto* table = reinterpret_cast<const ggml_bf16_t*>(embedding_.data);
    for (int64_t row = 0; row < count; ++row) {
      const auto id = tokens.ids[row];
      if (id < 0 || id >= embedding_.shape[1]) throw std::invalid_argument("Qwen Image token ID outside the model vocabulary");
      ggml_bf16_to_fp32_row(table + size_t(id) * width, embeddings.data() + row * width, width);
      std::fill(triangle.begin() + row * count + row + 1, triangle.begin() + (row + 1) * count,
                -std::numeric_limits<float>::infinity());
    }
    size_t index = 0;
    size_t position = 0;
    const auto rotary = [&](size_t row, std::array<size_t, 3> coordinates) {
      for (int column = 0; column < 64; ++column) {
        const int axis = column < 60 ? column % 3 : 0;
        const float angle = float(coordinates[axis]) / std::pow(5000000.0f, float(column) / 64.0f);
        cosines[row * 64 + column] = std::cos(angle);
        sines[row * 64 + column] = std::sin(angle);
      }
    };
    const auto text_positions = [&](size_t end) {
      while (index < end) {
        rotary(index++, {position, position, position});
        ++position;
      }
    };
    for (size_t i = 0; i < references.size(); ++i) {
      const auto& ref = references[i];
      const auto offset = tokens.reference_offsets[i];
      text_positions(offset);
      for (int y = 0; y < ref.height; ++y)
        for (int x = 0; x < ref.width; ++x) rotary(index++, {position, position + y, position + x});
      position += std::max(ref.height, ref.width);
      std::copy(ref.tokens.begin(), ref.tokens.end(), embeddings.begin() + offset * width);
    }
    text_positions(tokens.ids.size());
    if (bf16_rotary)
      for (auto* values : {&cosines, &sines})
        for (auto& value : *values) value = ggml_bf16_to_fp32(ggml_fp32_to_bf16(value));
    set(inputs.hidden, embeddings.data());
    set(inputs.cosine, cosines.data());
    set(inputs.sine, sines.data());
    set(inputs.mask, triangle.data());
  }

  // One layer's DeepStack rows: zero outside the reference tokens and after the last DeepStack layer.
  static void fill_features(std::vector<float>& values, const QwenImageTokens& tokens,
                            std::span<const VisionEmbedding> references, size_t layer) {
    std::fill(values.begin(), values.end(), 0.0f);
    for (size_t i = 0; i < references.size() && layer < references[i].deepstack.size(); ++i) {
      const auto& source = references[i].deepstack[layer];
      std::copy(source.begin(), source.end(), values.begin() + tokens.reference_offsets[i] * kTextWidth);
    }
  }

  static std::vector<float> read_prompt(ggml_tensor* output, const QwenImageTokens& tokens) {
    std::vector<float> result((tokens.ids.size() - tokens.system_tokens) * kTextWidth);
    ggml_backend_tensor_get(output, result.data(), tokens.system_tokens * kTextWidth * sizeof(float), result.size() * sizeof(float));
    return result;
  }

  // The whole encoder on the accelerator in the checkpoint's BF16 arithmetic, with one layer of weights there at a time.
  // Each layer is two graphs, attention and MLP, with their own weights: while one half computes, the copy queue already
  // loads the next weights of the other half.
  std::vector<float> encode_on_accelerator(Context data, const TextInput& inputs, const QwenImageTokens& tokens,
                                           std::span<const VisionEmbedding> references,
                                           const std::function<void()>& check_cancel, ggml_backend_t queue,
                                           RequestMemory& memory) const {
    struct Half {
      ggml_cgraph* graph{};
      Event loaded{nullptr, &ggml_backend_event_free}, computed{nullptr, &ggml_backend_event_free};
    };
    const bool copied = copied_, q8 = q8_ && copied;  // one form for the whole prompt
    if (q8 && !resident_.empty() && !resident_q8_) rekeep();  // kept from the file, before the copy was ready
    auto operations = tensor_context(16 << 20);
    auto* ctx = operations.get();
    Qwen3VLTextWeights staged{};
    for (size_t i = 0; i < kTextWeights.size(); ++i) {
      const auto* like = layers_.front().*kTextWeights[i];
      staged.*kTextWeights[i] = ggml_new_tensor(data.get(), device_type(*sources_.front()[i], q8), ggml_n_dims(like), like->ne);
    }
    auto* residual = ggml_dup_tensor(data.get(), inputs.hidden);
    std::vector<ggml_tensor*> deepstack;
    std::vector<ggml_cgraph*> additions;
    const auto graph = [&](ggml_tensor* output) { return build_graph(text_device_, ctx, output, true, false, {}, true, 1024); };
    if (!references.empty()) {
      for (size_t i = 0; i < references.front().deepstack.size(); ++i) {
        deepstack.push_back(ggml_dup_tensor(data.get(), inputs.hidden));
        auto* sum = ggml_cast(ctx, ggml_add(ctx, inputs.hidden, deepstack.back()), GGML_TYPE_BF16);
        additions.push_back(graph(ggml_cpy(ctx, sum, inputs.hidden)));
      }
    }
    std::array<Half, 2> halves;
    halves[0].graph = graph(ggml_cpy(ctx, qwen3_vl_text_attention(ctx, inputs.hidden, inputs.cosine, inputs.sine, inputs.mask, staged), residual));
    halves[1].graph = graph(ggml_cpy(ctx, qwen3_vl_text_mlp(ctx, residual, staged), inputs.hidden));
    auto* device = ggml_backend_get_device(queue);
    for (auto& half : halves) {
      half.loaded.reset(ggml_backend_event_new(device));
      half.computed.reset(ggml_backend_event_new(device));
      if (!half.loaded || !half.computed) throw std::runtime_error("Qwen Image text events are unavailable");
    }
    std::vector<ggml_cgraph*> graphs{halves[0].graph, halves[1].graph};
    graphs.insert(graphs.end(), additions.begin(), additions.end());
    // The resident layers run after the streamed ones, as one graph on their own weights.
    struct Encoding {
      bool& flag;
      ~Encoding() { flag = false; }
    } const encoding{encoding_ = true};
    const size_t streamed = layers_.size() - resident_.size();
    ggml_cgraph* kept = nullptr;
    if (!resident_.empty()) {
      auto* hidden = inputs.hidden;
      for (const auto& weights : resident_) {
        auto* attended = qwen3_vl_text_attention(ctx, hidden, inputs.cosine, inputs.sine, inputs.mask, weights);
        if (attended->type != inputs.hidden->type) attended = ggml_cast(ctx, attended, inputs.hidden->type);
        hidden = qwen3_vl_text_mlp(ctx, attended, weights);
        if (hidden->type != inputs.hidden->type) hidden = ggml_cast(ctx, hidden, inputs.hidden->type);
      }
      kept = build_graph(text_device_, ctx, ggml_cpy(ctx, hidden, inputs.hidden), true, false, {}, true, 8192);
      graphs.push_back(kept);
    }
    memory.prepare(data.get(), graphs);
    fill(inputs, tokens, references);
    std::vector<float> values(deepstack.empty() ? 0 : ggml_nelements(inputs.hidden));
    for (size_t layer = 0; layer < deepstack.size(); ++layer) {
      fill_features(values, tokens, references, layer);
      set(deepstack[layer], values.data());
    }
    std::vector<std::vector<WeightRing::Copy>> groups(2 * streamed);
    std::vector<const MiniMaxH3Weight*> sources;
    for (size_t layer = 0; layer < streamed; ++layer)
      for (size_t i = 0; i < kTextWeights.size(); ++i) {
        sources.push_back(sources_[layer][i]);
        groups[2 * layer + (i >= kTextAttentionWeights)].push_back({staged.*kTextWeights[i], sources.back()->data});
      }
    const auto submit = [&](ggml_cgraph* work) {
      if (ggml_backend_graph_compute_async(queue, work) != GGML_STATUS_SUCCESS)
        throw std::runtime_error("Qwen Image graph compute failed");
    };
    struct Drain {  // queued work may not outlive the tensors above, also when the request is cancelled
      ggml_backend_t backend;
      ~Drain() { ggml_backend_synchronize(backend); }
    } const drain{queue};
    copy_weights(groups, sources, [&](size_t group) {
      check_cancel();
      if (group >= halves.size()) ggml_backend_event_wait(ring_->queue(), halves[group % 2].computed.get());
    }, [&](size_t group) {
      auto& half = halves[group % 2];
      ggml_backend_event_record(half.loaded.get(), ring_->queue());
      ggml_backend_event_wait(queue, half.loaded.get());
      submit(half.graph);
      ggml_backend_event_record(half.computed.get(), queue);
      const size_t layer = group / 2;
      if (group % 2 && layer < additions.size()) submit(additions[layer]);
    }, copied);
    if (kept) submit(kept);
    ggml_backend_synchronize(queue);
    memory.encoded(graphs);
    return read_prompt(inputs.hidden, tokens);
  }

  MiniMaxH3Weights weights_;
  const MiniMaxH3Weight& embedding_;
  Context constants_;
  Buffer buffer_;
  ggml_backend_t backend_;
  bool discard_converted_pages_;
  ggml_backend_t stream_device_;
  ggml_backend_t vision_device_;
  bool stream_weights_;
  ggml_backend_t text_device_;
  RequestMemory* memory_;  // of the accelerator; null when every request allocates its own
  struct Ahead {
    explicit Ahead(ggml_backend_dev_t device) : queue(ggml_backend_dev_init(device, nullptr), &ggml_backend_free), memory(queue.get()) {
      if (!queue) throw std::runtime_error("Qwen Image text queue is unavailable");
    }
    Backend queue;
    RequestMemory memory;
  };

  Turn turn_;  // for the ring, ahead_ and the resident layers
  // With keep_resident: the weights of the last layers, on the accelerator. Empty otherwise.
  mutable Context resident_context_{nullptr, &ggml_free};
  mutable Buffer resident_buffer_{nullptr, &ggml_backend_buffer_free};
  mutable std::vector<Qwen3VLTextWeights> resident_;
  mutable bool encoding_ = false;  // under turn_
  mutable bool resident_q8_ = false;  // under turn_: the form of resident_
  std::unique_ptr<WeightRing> ring_;  // with text_device_
  bool q8_ = false;                   // the device holds the BF16 matrices of the streamed layers in Q8_0
  size_t copy_bytes_ = 0;             // of their page-locked copy; 0: none is made
  std::map<const uint8_t*, const uint8_t*> copy_;  // a weight's data in the file -> in the copy; read once copied_
  std::vector<Context> arenas_;       // of the copy, one of each of these three for each layer: its memory's layout,
  std::vector<std::unique_ptr<RegisteredMemory>> registered_;  // then the memory, filled and then locked,
  std::vector<Buffer> copy_buffers_;                           // or from the driver's allocator
  std::vector<void*> locked_;         // or, without a copy, the runs of the file's pages that lock_file() locked
  void (*unlock_)(void*) = nullptr;
  std::atomic<bool> copied_{false};
  mutable std::unique_ptr<Ahead> ahead_;
  bool direct_ = false;
  std::vector<Qwen3VLTextWeights> layers_;
  std::vector<std::array<const MiniMaxH3Weight*, kTextWeights.size()>> sources_;
  mutable std::unique_ptr<VisionWeights> vision_;
  std::atomic<bool> stop_{false}, mapped_{false}, shared_{false};
  std::thread populate_, copier_;
};

}  // namespace

// The GGUF pack (tools/get_model.py) holds one GGUF per component; the publisher Safetensors layout still loads.
static std::filesystem::path weights_file(const std::filesystem::path& checkpoint, const char* gguf, const char* safetensors) {
  auto path = checkpoint / gguf;
  return std::filesystem::exists(path) ? path : checkpoint / safetensors;
}

struct QwenImage21Pipeline::Model {
  Model(const std::filesystem::path& checkpoint, const std::filesystem::path& shared_checkpoint,
        int threads, std::string_view device, bool float_denoise_inputs,
        bool cast_denoise_weights, bool discard_text_pages, bool stream_edit_text, bool accelerator_vision,
        bool stream_text_weights, bool cpu_blas, bool stream_denoise_blocks, bool cache_edit_prefix,
        bool transpose_attention_values, bool direct_vae_convolution, bool bf16_denoise_gemm, bool flash_attention,
        bool accelerator_text, bool fast_float16_sums, int spare_denoise_blocks, size_t resident_text_layers,
        std::string_view text_weights)
      : text_backend(cpu_backend(threads)),
        accelerator(accelerator_backend(device)),
        blas(cpu_blas_backend(cpu_blas, threads, device)),
        backend(device == "CPU" ? text_backend.get() : accelerator.get()),
        memory(flash_attention && accelerator ? std::make_unique<RequestMemory>(backend) : nullptr),
        tokenizer(shared_checkpoint / "processor/tokenizer.json"),
        text(weights_file(shared_checkpoint, "text_encoder.gguf", "text_encoder/model.safetensors.index.json"),
             text_backend.get(), discard_text_pages,
             stream_edit_text ? compute_device() : nullptr, accelerator_vision ? compute_device() : nullptr,
             stream_text_weights, accelerator_text ? compute_device() : nullptr, memory.get(), text_weights),
        float16_sums(fast_float16_sums && flash_attention && accelerator && has_fast_f16_sums(backend)),
        transformer(weights_file(checkpoint, "transformer.gguf", "transformer"), compute_device(),
                    device == "CPU" && !qwen_image_21_cpu_gemm_available(), stream_denoise_blocks, float16_sums, text.ring(),
                    spare_denoise_blocks),
        // With the AVX2 GEMM, im2col convolutions beat the direct ones (VAE decode 256x256 ~1.7 s vs ~2.6 s).
        // On accelerators ggml's direct convolution builds each patch inside the kernel, so no im2col buffer exists.
        vae(weights_file(shared_checkpoint, "vae.gguf", "vae/diffusion_pytorch_model.safetensors"), compute_device(),
            direct_vae_convolution && (device != "CPU" || !qwen_image_21_cpu_gemm_available()),
            (stream_denoise_blocks && !transformer.uses_mapped_blocks()) || transformer.first_spare() < kDenoiseBlocks),
        float_denoise_inputs(float_denoise_inputs), cast_denoise_weights(cast_denoise_weights && !bf16_denoise_gemm),
        cache_edit_prefix(cache_edit_prefix), transpose_attention_values(transpose_attention_values),
        bf16_denoise_gemm(bf16_denoise_gemm), flash_attention(flash_attention), text_layers(resident_text_layers) {
    limits = qwen_image_21_limits(device);
    if ((cache_edit_prefix || transpose_attention_values) && device != "CPU")
      throw std::invalid_argument("Qwen Image cache_edit_prefix and transpose_attention_values require the CPU device");
    if ((bf16_denoise_gemm || flash_attention) && device == "CPU")
      throw std::invalid_argument("Qwen Image bf16_denoise_gemm and flash_attention require an accelerator device");
    if (memory)
      memory->give_back = [this] {
        const bool ahead = text.release_ahead(), kept = text.release_resident();
        return ahead || kept;
      };
    std::ifstream config(shared_checkpoint / "vae/config.json");
    const auto values = nlohmann::json::parse(config);
    latent_mean = values.at("latents_mean").get<std::array<float, 64>>();
    latent_std = values.at("latents_std").get<std::array<float, 64>>();
    text.map_pages();
  }

  // Free memory left beside the model for a request's own work. A Q8_0 request at 1024x1024 needs about 1.6 GB, but
  // WSL2 pages before the card is full: at 4.5 GiB, the first 1024x1024 decode after an edit took 10.5 s instead of 1.1 s
  // on a 24 GB RX 7900 XTX (31 layers kept); at 24 layers or fewer it did not.
  static constexpr size_t kTextReserve = size_t(7) << 30;

  // The resident layers are for text-to-image: the first such request keeps them, so a server that only edits never holds
  // them. An edit needs their room, and WSL2 pages rather than refusing it, so an edit frees them first; the next
  // text-to-image request keeps them again. None are kept while another model is on the device.
  void place_text(bool edit) {
    if (!text_layers) return;
    if (edit) {
      if (text.release_resident()) text_dropped = true;
    } else if (!text.shared() && text_dropped.exchange(false)) {
      if (memory) memory->release();  // an edit's buffers are larger than this request needs
      text.keep_resident(kTextReserve, text_layers);
    }
  }

  // CPU graph workspaces live across requests: a fresh multi-GB workspace per request paid ~0.5-4 s of page faults
  // (VAE decode, first denoising step). Graphs run one at a time (generate holds the mutex); GPUs keep per-call ones.
  Workspace workspace_for(Workspace& slot, ggml_cgraph* graph) const {
    if (!is_cpu_backend(backend)) return allocate_graph(backend, graph);
    if (!slot) slot.reset(ggml_gallocr_new(ggml_backend_get_default_buffer_type(backend)));
    if (!slot || !ggml_gallocr_alloc_graph(slot.get(), graph)) {
      slot.reset();  // a failed allocator must not serve the next request
      throw QwenImage21OutOfMemory("Qwen Image graph workspace allocation failed");
    }
    return Workspace(nullptr, &ggml_gallocr_free);
  }

  struct Placement {
    Buffer storage{nullptr, &ggml_backend_buffer_free};
    Workspace workspace{nullptr, &ggml_gallocr_free};
  };

  // The VAE's weights when they are staged. What the denoiser leaves in memory makes room for them.
  std::shared_ptr<void> acquire_vae() const {
    if (held_vae) return held_vae;
    try {
      return vae.acquire([this] { if (memory) memory->release(); });
    } catch (const std::runtime_error& error) {
      throw QwenImage21OutOfMemory(error.what());  // the request can run again with every block streamed
    }
  }

  // Memory for the VAE's tensors and graphs. Hold the result while they run.
  Placement place_vae(ggml_context* data, std::span<ggml_cgraph* const> graphs) const {
    if (memory) {
      memory->prepare(data, graphs);
      return {};
    }
    return {allocate(data, backend), workspace_for(vae_workspace_, graphs.front())};
  }

  QwenImageTokens tokenize(std::string_view prompt, std::span<const size_t> reference_slots = {}) const {
    auto tokens = tokenizer.text_to_image(prompt.empty() ? std::string_view{" "} : prompt, reference_slots);
    // The text encoder's attention mask grows with the square of the total, the references' place holders included.
    const bool fits = limits.long_prompts
                          ? tokens.ids.size() - std::accumulate(reference_slots.begin(), reference_slots.end(), size_t{0}) <= 4096
                          : tokens.ids.size() <= (reference_slots.empty() ? 512 : 4096);
    if (!fits) throw QwenImage21PromptTooLong();
    return tokens;
  }

  ggml_backend_t compute_device() const {
    if (!backend) throw std::runtime_error("Qwen Image accelerator is unavailable");
    return backend;
  }

  std::vector<float> denoise(const DenoiseCondition& positive, const DenoiseCondition* negative,
                             float guidance_scale, std::span<const float> image_latents, std::span<const float> sigmas,
                             const std::function<void()>& check_cancel, const std::function<void(int)>& step_done) const {
    if (flash_attention && !transformer.uses_mapped_blocks())
      return denoise_split(positive, negative, guidance_scale, image_latents, sigmas, check_cancel, step_done);
    const auto spare_bytes = transformer.allocate_spare();  // the last decode took their memory
    transformer.copy_spare();
    bfloat16_to_float16_in_place(backend, spare_bytes);
    transformer.spare_converted();
    const int steps = int(sigmas.size()) - 1;
    const int64_t image_tokens = positive.sequence.image_tokens;
    const int64_t target_tokens = positive.sequence.target_tokens;
    if (image_latents.size() != size_t(image_tokens) * 64)
      throw std::invalid_argument("Qwen Image latent count does not match the reference and target grids");
    auto data = tensor_context(1 << 20);
    auto operations = tensor_context(16 << 20);
    auto* image = ggml_new_tensor_2d(data.get(), GGML_TYPE_F32, 64, image_tokens);
    auto* timesteps = ggml_new_tensor_2d(data.get(), GGML_TYPE_F32, 256, 2);
    auto* delta = ggml_new_tensor_1d(data.get(), GGML_TYPE_F32, 1);
    // Text and reference rows never attend to the target and keep the frozen t=0 timestep, so their keys and values
    // are identical at every step: compute them once, then run only the target rows. This holds for generation too
    // (text rows only). Not combined with guidance, whose second branch has different text rows.
    const auto joint = static_cast<int64_t>(positive.sequence.joint_indices.size());
    const auto prefix_tokens = joint - target_tokens;
    const bool cache_prefix = cache_edit_prefix && !negative && steps > 1 && prefix_tokens > 0;
    std::vector<QwenImage21PrefixKV> prefixes;
    std::vector<ggml_tensor*> captures;
    if (cache_prefix) {
      for (size_t i = 0; i < transformer.blocks().size(); ++i)
        prefixes.push_back({ggml_new_tensor_3d(data.get(), GGML_TYPE_F32, 128, prefix_tokens, 32),
                            ggml_new_tensor_3d(data.get(), GGML_TYPE_F32, prefix_tokens, 128, 32)});
      captures.resize(prefixes.size() * 2);
    }
    // BF16 and Q8_0 weights on the CPU GEMM run in the published pipeline's own arithmetic, so that the pictures follow its
    // pictures closely. Q4_K keeps GGML's integer products: they are faster, and 4-bit weights decide its pictures anyway.
    const bool bf16_arithmetic = transformer.bf16_arithmetic() && transpose_attention_values && !blas && !transformer.staged_block() &&
                                 qwen_image_21_cpu_gemm_available();
    const auto step_rounded = [&](ggml_context* ctx, ggml_tensor* value) {
      return bf16_arithmetic ? qwen_image_21_bf16(ctx, value) : value;
    };
    const auto predict = [&](const DenoiseInput& input) {
      if (bf16_arithmetic)
        return qwen_image_21_bf16_transformer(operations.get(), input.prompt, image, input.indices, timesteps, input.timestep_indices,
            input.coordinates, input.mask, target_tokens, transformer.projection(), transformer.blocks(), prefixes, captures);
      return qwen_image_21_transformer(operations.get(), input.prompt, image, input.indices, timesteps,
          input.timestep_indices, input.coordinates, input.mask, target_tokens, transformer.projection(),
          transformer.blocks(), prefixes, captures, transpose_attention_values);
    };
    const auto positive_input = denoise_input(data.get(), positive);
    DenoiseInput negative_input;
    if (negative) negative_input = denoise_input(data.get(), *negative);
    // Staged blocks: a prefix graph projects the inputs, one block graph runs every branch through the block
    // currently on the device, and the main graph projects the outputs. Each block is uploaded once per step.
    struct Branch {
      const DenoiseInput* input;
      ggml_tensor* projected;
      QwenImage21Conditioning conditioning;
      ggml_tensor* hidden;
      QwenImage21Conditioning staged;
      ggml_tensor* output;
    };
    std::vector<Branch> branches;
    ggml_cgraph* prefix_graph = nullptr;
    ggml_cgraph* block_graph = nullptr;
    const auto* staged_block = transformer.staged_block();
    if (staged_block) {
      const auto& projection = transformer.projection();
      std::vector<ggml_tensor*> prefix_outputs, block_outputs;
      for (const DenoiseInput* input : std::array<const DenoiseInput*, 2>{&positive_input, negative ? &negative_input : nullptr}) {
        if (!input) continue;
        Branch branch{input};
        branch.projected = qwen_image_21_project_input(operations.get(), input->prompt, image, input->indices, projection);
        branch.conditioning = qwen_image_21_condition(operations.get(), timesteps, input->timestep_indices, projection);
        branch.hidden = ggml_dup_tensor(data.get(), branch.projected);
        branch.staged.embedding = ggml_dup_tensor(data.get(), branch.conditioning.embedding);
        prefix_outputs.push_back(branch.projected);
        prefix_outputs.push_back(branch.conditioning.embedding);
        for (size_t i = 0; i < branch.staged.modulation.size(); ++i) {
          branch.staged.modulation[i] = ggml_dup_tensor(data.get(), branch.conditioning.modulation[i]);
          prefix_outputs.push_back(branch.conditioning.modulation[i]);
        }
        const auto& mod = branch.staged.modulation;
        // Metal streams its blocks from the mapped file. All scores at once do not fit a 16 GB Mac for an edit.
        auto* attended = qwen_image_21_attention(operations.get(), branch.hidden, mod[0], mod[1], input->coordinates,
                                                 input->mask, staged_block->attention, nullptr, {}, false, false, false,
                                                 nullptr, transformer.uses_mapped_blocks() ? size_t(1) << 30 : 0);
        branch.output = qwen_image_21_feed_forward(operations.get(), attended, mod[2], mod[3], staged_block->feed_forward);
        block_outputs.push_back(branch.output);
        branches.push_back(branch);
      }
      prefix_graph = build_graph(backend, operations.get(), prefix_outputs.front(), float_denoise_inputs,
                                 cast_denoise_weights, std::span(prefix_outputs).subspan(1), bf16_denoise_gemm, 8192, false, true);
      block_graph = build_graph(backend, operations.get(), block_outputs.front(), float_denoise_inputs,
                                cast_denoise_weights, std::span(block_outputs).subspan(1), bf16_denoise_gemm, 8192, false, true);
    }
    const auto predict_staged = [&](const Branch& branch) {
      return qwen_image_21_project_output(operations.get(), branch.hidden, branch.staged.embedding,
                                          branch.input->timestep_indices, target_tokens, transformer.projection());
    };
    auto* prediction = staged_block ? predict_staged(branches.front()) : predict(positive_input);
    if (negative) {
      auto* unconditional = staged_block ? predict_staged(branches.back()) : predict(negative_input);
      auto* difference = step_rounded(operations.get(), ggml_sub(operations.get(), prediction, unconditional));
      auto* guidance = step_rounded(operations.get(), ggml_scale(operations.get(), difference, guidance_scale));
      prediction = step_rounded(operations.get(), ggml_add(operations.get(), unconditional, guidance));
    }
    // Only the target's noise is updated. Reference latents stay frozen at t=0.
    auto* target = target_tokens == image_tokens ? image : ggml_view_2d(operations.get(), image, 64, target_tokens,
                                                                        image->nb[1], (image_tokens - target_tokens) * image->nb[1]);
    // The published scheduler rounds the step size, the update and the new latents to BF16.
    const auto advance = [&](ggml_context* ctx, ggml_tensor* latents, ggml_tensor* velocity) {
      return step_rounded(ctx, ggml_add(ctx, latents, step_rounded(ctx, ggml_mul(ctx, velocity, delta))));
    };
    auto* next = advance(operations.get(), target, prediction);
    // The captures copy each block's keys and values into the prefix cache. Ordered first, each copy runs right after its
    // block, which frees them; behind the output, every block's keys and values would stay until the end (4 GiB at 1024x1024).
    auto* graph = build_graph(backend, operations.get(), next, float_denoise_inputs, cast_denoise_weights, captures,
                              bf16_denoise_gemm, 8192, false, true, true);
    Context cached_operations(nullptr, &ggml_free);
    ggml_cgraph* cached = nullptr;  // the cached-prefix step
    ggml_tensor* cached_next = nullptr;
    if (cache_prefix) {
      cached_operations = tensor_context(16 << 20);
      auto* ctx = cached_operations.get();
      const auto target_rows = [&](ggml_tensor* source) {
        return ggml_view_1d(ctx, source, target_tokens, prefix_tokens * source->nb[0]);
      };
      std::array<ggml_tensor*, 3> target_coordinates{};
      for (size_t axis = 0; axis < target_coordinates.size(); ++axis)
        target_coordinates[axis] = target_rows(positive_input.coordinates[axis]);
      auto* target_latents = ggml_view_2d(ctx, image, 64, target_tokens, image->nb[1],
                                          (image_tokens - target_tokens) * image->nb[1]);
      auto* target_timesteps = target_rows(positive_input.timestep_indices);
      // No mask: target rows see every key.
      auto* target_prediction = bf16_arithmetic
          ? qwen_image_21_bf16_transformer(ctx, nullptr, target_latents, nullptr, timesteps, target_timesteps, target_coordinates,
                nullptr, target_tokens, transformer.projection(), transformer.blocks(), prefixes)
          : qwen_image_21_transformer(ctx, nullptr, target_latents, nullptr, timesteps, target_timesteps, target_coordinates,
                nullptr, target_tokens, transformer.projection(), transformer.blocks(), prefixes, {}, transpose_attention_values);
      cached_next = advance(ctx, target_latents, target_prediction);
      cached = build_graph(backend, ctx, cached_next, float_denoise_inputs, cast_denoise_weights, {}, false, 8192, false, true);
    }
    auto storage = allocate(data.get(), backend);
    Workspace workspace(nullptr, &ggml_gallocr_free);
    std::unique_ptr<ggml_backend_sched, decltype(&ggml_backend_sched_free)> scheduler(nullptr, &ggml_backend_sched_free);
    if (blas) {
      ggml_backend_t backends[] = {blas.get(), backend};
      scheduler.reset(ggml_backend_sched_new(backends, nullptr, 2, 8192, false, true));
      if (!scheduler) throw std::runtime_error("Qwen Image BLAS scheduler initialization failed");
      for (int i = 0; i < ggml_graph_n_nodes(graph); ++i) {
        auto* node = ggml_graph_node(graph, i);
        if (node->op == GGML_OP_MUL_MAT && ggml_backend_supports_op(blas.get(), node))
          ggml_backend_sched_set_tensor_backend(scheduler.get(), node, blas.get());
      }
      if (!ggml_backend_sched_alloc_graph(scheduler.get(), graph))
        throw std::runtime_error("Qwen Image BLAS graph workspace allocation failed");
    } else {
      workspace = workspace_for(main_workspace_, graph);
    }
    Workspace prefix_workspace(nullptr, &ggml_gallocr_free);
    Workspace block_workspace(nullptr, &ggml_gallocr_free);
    if (staged_block) {
      if (scheduler) throw std::invalid_argument("Qwen Image block staging does not combine with cpu_blas");
      prefix_workspace = allocate_graph(backend, prefix_graph);
      block_workspace = allocate_graph(backend, block_graph);
    }
    // Pinned host uploads overlap compute. Metal fills the slot directly from the mapping below.
    std::unique_ptr<vc::GgmlWeightStream> stream;
    if (staged_block && !transformer.uses_mapped_blocks()) {
      stream = std::make_unique<vc::GgmlWeightStream>(backend, transformer.staged_slot(), text.copy_queue());
      stream->prefetch(transformer.block_sources(0));
    }
    // shortcut: the cached-prefix graph always runs on the plain CPU backend (cpu_blas is not used for it).
    if (cached) workspace_for(cached_workspace_, cached);  // CPU only, so the slot keeps the memory
    upload_denoise_input(positive_input, positive);
    if (negative) upload_denoise_input(negative_input, *negative);
    const auto bf16 = [&](float value) { return bf16_arithmetic ? ggml_bf16_to_fp32(ggml_fp32_to_bf16(value)) : value; };
    std::vector<float> start(image_latents.begin(), image_latents.end());
    std::transform(start.begin(), start.end(), start.begin(), bf16);
    set(image, start.data());
    const auto frozen = qwen_image_21_timestep(0.0f);
    ggml_backend_tensor_set(timesteps, frozen.data(), sizeof(frozen), sizeof(frozen));
    for (int step = 0; step < steps; ++step) {
      check_cancel();
      // The published pipeline rounds the time (0 to 1000), then its thousandth, then the embedding.
      auto active = qwen_image_21_timestep(bf16_arithmetic ? bf16(bf16(sigmas[step] * 1000.0f) / 1000.0f) : sigmas[step]);
      std::transform(active.begin(), active.end(), active.begin(), bf16);
      ggml_backend_tensor_set(timesteps, active.data(), 0, sizeof(active));
      const float interval = bf16(sigmas[step + 1] - sigmas[step]);
      set(delta, &interval);
      if (step > 0 && cached) {
        compute(backend, cached);
        ggml_backend_tensor_copy(cached_next, target);
        if (step_done) step_done(step + 1);
        continue;
      }
      if (staged_block) {
        compute(backend, prefix_graph);
        for (auto& branch : branches) {
          ggml_backend_tensor_copy(branch.projected, branch.hidden);
          ggml_backend_tensor_copy(branch.conditioning.embedding, branch.staged.embedding);
          for (size_t i = 0; i < branch.staged.modulation.size(); ++i)
            ggml_backend_tensor_copy(branch.conditioning.modulation[i], branch.staged.modulation[i]);
        }
        for (size_t layer = 0; layer < transformer.blocks().size(); ++layer) {
          check_cancel();
          if (stream) {
            stream->take();
            if (layer + 1 < transformer.blocks().size()) stream->prefetch(transformer.block_sources(layer + 1));
            else if (step + 1 < steps && !cached) stream->prefetch(transformer.block_sources(0));
          } else {
            transformer.upload_mapped_block(layer);
          }
          compute(backend, block_graph);
          for (auto& branch : branches) ggml_backend_tensor_copy(branch.output, branch.hidden);
        }
      }
      if (scheduler) {
        if (ggml_backend_sched_graph_compute(scheduler.get(), graph) != GGML_STATUS_SUCCESS)
          throw std::runtime_error("Qwen Image BLAS graph compute failed");
      } else {
        compute(backend, graph);
      }
      ggml_backend_tensor_copy(next, target);
      if (step_done) step_done(step + 1);
    }
    return read_floats(target);
  }

  // Text and reference rows never attend to the target and keep the t = 0 timestep, so their keys and values are the same
  // at every step: the first step computes them, and every step runs only the target rows against them. Each block is its
  // own graph over a shared workspace, so its weights can be resident or arrive in the streaming slot just before it runs.
  std::vector<float> denoise_split(const DenoiseCondition& positive, const DenoiseCondition* negative,
                                   float guidance_scale, std::span<const float> image_latents, std::span<const float> sigmas,
                                   const std::function<void()>& check_cancel, const std::function<void(int)>& step_done) const {
    const int steps = int(sigmas.size()) - 1;
    const int64_t target_tokens = positive.sequence.target_tokens;
    const int64_t reference_tokens = positive.sequence.image_tokens - target_tokens;
    if (image_latents.size() != size_t(positive.sequence.image_tokens) * 64)
      throw std::invalid_argument("Qwen Image latent count does not match the reference and target grids");
    constexpr size_t kBlockNodes = 256;
    // Products that share an input then convert it once instead of each on its own, and GGML does it in the norm before them.
    const bool round_inputs = bf16_denoise_gemm && std::string_view(ggml_backend_name(backend)).starts_with("ROCm");
    const auto& projection = transformer.projection();
    const size_t blocks = transformer.blocks().size();
    std::vector<size_t> streamed;
    for (size_t block = 0; block < blocks; ++block)
      if (transformer.staged(block)) streamed.push_back(block);
    auto data = tensor_context(1 << 20);
    auto operations = tensor_context(32 << 20);
    auto* ctx = operations.get();
    auto* target = ggml_new_tensor_2d(data.get(), GGML_TYPE_F32, 64, target_tokens);
    auto* reference = reference_tokens ? ggml_new_tensor_2d(data.get(), GGML_TYPE_F32, 64, reference_tokens) : nullptr;
    auto* delta = ggml_new_tensor_1d(data.get(), GGML_TYPE_F32, 1);

    // The last decode took the spare blocks' memory. They are copied back while the blocks before them compute.
    using Event = std::unique_ptr<ggml_backend_event, decltype(&ggml_backend_event_free)>;
    const auto first_spare = size_t(transformer.first_spare());
    Event copied{nullptr, &ggml_backend_event_free};
    std::vector<ggml_tensor*> spare_bytes;
    if (first_spare < blocks) {
      copied.reset(ggml_backend_event_new(ggml_backend_get_device(backend)));
      if (!copied) throw std::runtime_error("Qwen Image transformer events are unavailable");
      spare_bytes = transformer.allocate_spare();
    }

    // One set of rows moving through the blocks. Its state tensors carry the rows and the modulation between graphs.
    struct Rows {
      ggml_tensor* timestep{};
      std::vector<ggml_tensor*> hidden;  // one per prompt
      QwenImage21Conditioning conditioning{};
      ggml_cgraph* begin{};
      std::vector<ggml_cgraph*> blocks;
    };
    const auto graph = [&](std::span<ggml_tensor* const> outputs, size_t nodes) {
      return build_graph(backend, ctx, outputs.front(), float_denoise_inputs, cast_denoise_weights, outputs.subspan(1),
                         bf16_denoise_gemm, nodes, float16_sums, true);
    };
    std::vector<PrefixInput> prompts{prefix_input(data.get(), positive, blocks)};
    if (negative) prompts.push_back(prefix_input(data.get(), *negative, blocks));
    const auto build = [&](Rows& rows, bool prefix) {
      rows.timestep = ggml_new_tensor_2d(data.get(), GGML_TYPE_F32, 256, 1);
      const auto conditioning = qwen_image_21_condition(ctx, rows.timestep, nullptr, projection);
      std::vector<ggml_tensor*> outputs;
      const auto keep = [&](ggml_tensor* value) {
        auto* state = ggml_dup_tensor(data.get(), value);
        outputs.push_back(ggml_cpy(ctx, value, state));
        return state;
      };
      rows.conditioning.embedding = keep(conditioning.embedding);
      for (size_t i = 0; i < conditioning.modulation.size(); ++i) rows.conditioning.modulation[i] = keep(conditioning.modulation[i]);
      for (const auto& prompt : prompts) {
        rows.hidden.push_back(keep(prefix ? qwen_image_21_project_input(ctx, prompt.prompt, reference, prompt.indices, projection)
                                          : qwen_image_21_linear(ctx, projection.image_in, target)));
      }
      rows.begin = graph(outputs, kBlockNodes);
      const auto& mod = rows.conditioning.modulation;
      for (size_t block = 0; block < blocks; ++block) {
        const auto& weights = transformer.device_block(block);
        outputs.clear();
        for (size_t i = 0; i < prompts.size(); ++i) {
          const auto& prompt = prompts[i];
          std::array<ggml_tensor*, 2> captured{};
          auto* attended = qwen_image_21_attention(ctx, rows.hidden[i], mod[0], mod[1],
                                                   prefix ? prompt.coordinates : prompt.target_coordinates,
                                                   prefix ? prompt.mask : nullptr, weights.attention, &prompt.cache[block],
                                                   prefix ? std::span<ggml_tensor*>(captured) : std::span<ggml_tensor*>{}, false, true,
                                                   round_inputs);
          auto* updated = qwen_image_21_feed_forward(ctx, attended, mod[2], mod[3], weights.feed_forward, round_inputs);
          outputs.push_back(ggml_cpy(ctx, updated, rows.hidden[i]));
        }
        rows.blocks.push_back(graph(outputs, kBlockNodes));
      }
    };
    Rows prefix, image;
    build(prefix, true);
    build(image, false);
    const auto predict = [&](ggml_tensor* hidden) {
      return qwen_image_21_project_output(ctx, hidden, image.conditioning.embedding, nullptr, target_tokens, projection);
    };
    auto* prediction = predict(image.hidden.front());
    if (negative) {
      auto* unconditional = predict(image.hidden.back());
      prediction = ggml_add(ctx, unconditional, ggml_scale(ctx, ggml_sub(ctx, prediction, unconditional), guidance_scale));
    }
    ggml_tensor* const next[] = {ggml_cpy(ctx, ggml_add(ctx, target, ggml_mul(ctx, prediction, delta)), target)};
    auto* end = graph(next, kBlockNodes);

    std::vector<ggml_cgraph*> graphs{prefix.begin, image.begin, end};
    graphs.insert(graphs.end(), prefix.blocks.begin(), prefix.blocks.end());
    graphs.insert(graphs.end(), image.blocks.begin(), image.blocks.end());
    // An upload fills a streamed or spare block with the host's BF16; this turns it into the F16 that resident blocks hold.
    const auto converter = [&](std::span<ggml_tensor* const> weights) -> ggml_cgraph* {
      std::vector<ggml_tensor*> converted;
      for (auto* weight : weights) {
        auto* bytes = ggml_new_tensor_1d(ctx, GGML_TYPE_BF16, ggml_nelements(weight));
        if (ggml_backend_tensor_alloc(weight->buffer, bytes, weight->data) != GGML_STATUS_SUCCESS)
          throw std::runtime_error("Qwen Image streamed weight conversion failed");
        converted.push_back(ggml_cpy(ctx, bytes, weight));
      }
      if (converted.empty()) return nullptr;
      graphs.push_back(graph(converted, kBlockNodes));
      return graphs.back();
    };
    auto* const convert = streamed.empty() ? nullptr : converter(transformer.staged_bfloat16());
    auto* const convert_spare = converter(spare_bytes);
    // The stream comes first, so the check for GGML's scratch counts its staging copy. On a nearly full card the blocks go
    // without that copy, which is only slower.
    std::unique_ptr<vc::GgmlWeightStream> stream;
    if (!streamed.empty()) stream = std::make_unique<vc::GgmlWeightStream>(backend, transformer.staged_slot(), text.copy_queue());
    try {
      memory->prepare(data.get(), graphs);
    } catch (const std::runtime_error&) {
      if (!stream || !stream->overlapped()) throw;
      stream->drop_staging();
      memory->prepare(data.get(), graphs);
    }
    if (stream) stream->prefetch(transformer.block_sources(streamed.front()));
    upload_prefix_input(prompts.front(), positive);
    if (negative) upload_prefix_input(prompts.back(), *negative);
    if (reference) set(reference, image_latents.data());
    set(target, image_latents.data() + reference_tokens * 64);
    const auto frozen = qwen_image_21_timestep(0.0f);
    set(prefix.timestep, frozen.data());
    const auto submit = [&](ggml_cgraph* work) {
      if (ggml_backend_graph_compute_async(backend, work) != GGML_STATUS_SUCCESS)
        throw std::runtime_error("Qwen Image graph compute failed");
    };
    std::array<Event, 2> queued{Event{nullptr, &ggml_backend_event_free}, Event{nullptr, &ggml_backend_event_free}};
    if (text.copy_queue())
      for (auto& event : queued) event.reset(ggml_backend_event_new(ggml_backend_get_device(backend)));
    struct Drain {  // an exception leaves no queued work, and takes its failure along: the next image does not report it
      ggml_backend_t backend;
      ~Drain() { vc::ggml_finish(backend); }
    } drain{backend};
    size_t taken = 0;
    for (int step = 0; step < steps; ++step) {
      check_cancel();
      const auto active = qwen_image_21_timestep(sigmas[step]);
      set(image.timestep, active.data());
      const float interval = sigmas[step + 1] - sigmas[step];
      set(delta, &interval);
      if (step == 0) submit(prefix.begin);
      submit(image.begin);
      // Only now: freeing device memory and ggml's uploads wait for every copy in flight.
      if (step == 0 && copied) transformer.copy_spare(copied.get());
      for (size_t block = 0; block < blocks; ++block) {
        if (transformer.staged(block)) {
          stream->take();
          if (convert) submit(convert);
          // the next one to stream loads while this block and the resident ones after it compute
          if (++taken < streamed.size() * steps) stream->prefetch(transformer.block_sources(streamed[taken % streamed.size()]));
        }
        if (step == 0 && block == first_spare && convert_spare) {
          ggml_backend_event_wait(backend, copied.get());
          submit(convert_spare);
          transformer.spare_converted();
        }
        if (step == 0) submit(prefix.blocks[block]);
        submit(image.blocks[block]);
        // The GPU takes work in the order it came, and a step is queued at once. While another prompt is encoded ahead only two
        // blocks are, or each layer of the encoder waits for a whole step.
        if (text.encodes_ahead()) {
          ggml_backend_event_record(queued[block % 2].get(), backend);
          ggml_backend_event_synchronize(queued[(block + 1) % 2].get());
        }
      }
      submit(end);
      if (!vc::ggml_finish(backend)) throw std::runtime_error("Qwen Image graph compute failed");
      if (step_done) step_done(step + 1);
    }
    memory->ran(graphs);
    return read_floats(target);
  }

  void encode_reference(QwenImage21Extent extent, std::span<const uint8_t> rgba, std::vector<float>& latents) const {
    auto data = tensor_context(1 << 20);
    auto operations = tensor_context(16 << 20);
    const auto staged_vae = acquire_vae();
    auto* input = ggml_new_tensor_3d(data.get(), GGML_TYPE_F32, extent.width, extent.height, 4);
    auto* output = vae.encode(operations.get(), input);
    auto* graph = build_graph(backend, operations.get(), output, true);
    const auto placement = place_vae(data.get(), {&graph, 1});
    const size_t pixels = size_t(extent.width) * extent.height;
    std::vector<float> planar(pixels * 4);
    for (size_t channel = 0; channel < 4; ++channel)
      for (size_t pixel = 0; pixel < pixels; ++pixel)
        planar[channel * pixels + pixel] = float(rgba[pixel * 4 + channel]) / 255.0f * 2.0f - 1.0f;
    set(input, planar.data());
    compute(backend, graph);
    if (memory) memory->ran({&graph, 1});
    const auto encoded = read_floats(output);
    const size_t tokens = pixels / (16 * 16);
    if (encoded.size() != tokens * 64) throw std::runtime_error("Qwen Image reference VAE returned an unexpected shape");
    for (size_t pixel = 0; pixel < tokens; ++pixel)
      for (size_t channel = 0; channel < 64; ++channel)
        latents.push_back((encoded[channel * tokens + pixel] - latent_mean[channel]) / latent_std[channel]);
  }

  std::vector<uint8_t> decode(std::span<const float> latents, int width, int height) const {
    // The decode is the request's largest phase: it takes the memory of the spare blocks and of the denoiser's buffers.
    const bool spare = transformer.first_spare() < kDenoiseBlocks;
    if (spare && memory) memory->release();
    transformer.release_spare();
    auto data = tensor_context(1 << 20);
    auto operations = tensor_context(16 << 20);
    const auto staged_vae = acquire_vae();
    if (hold_vae) held_vae = staged_vae;
    auto* input = ggml_new_tensor_3d(data.get(), GGML_TYPE_F32, width, height, 64);
    ggml_tensor* output;
    std::vector<ggml_cgraph*> graphs;
    // Large images: the last levels need 4 GB at 1024x1024, so an accelerator runs them in strips, with the same result.
    const int rows = height * QwenImage21Vae::kBaseScale;
    const int strip = std::max(1, kStripPixels / (width * 16) / QwenImage21Vae::kDetailScale);
    if (memory && strip < rows) {
      auto* ctx = operations.get();
      auto* base = vae.decode_base(ctx, input);
      auto* hidden = ggml_dup_tensor(data.get(), base);
      output = ggml_new_tensor_3d(data.get(), GGML_TYPE_F32, width * 16, height * 16, 4);
      graphs.push_back(build_graph(backend, ctx, ggml_cpy(ctx, base, hidden), true));
      const int window = std::min(rows, strip + 2 * QwenImage21Vae::kDetailHalo);
      for (int first = 0; first < rows; first += strip) {
        const int start = std::clamp(first - QwenImage21Vae::kDetailHalo, 0, rows - window);
        const int64_t count = std::min(strip, rows - first) * QwenImage21Vae::kDetailScale;
        auto* detail = vae.decode_detail(ctx, ggml_cont(ctx, ggml_view_3d(ctx, hidden, hidden->ne[0], window, hidden->ne[2],
                                                                          hidden->nb[1], hidden->nb[2], start * hidden->nb[1])));
        const auto part = [&](ggml_tensor* image, int64_t row) {
          return ggml_view_3d(ctx, image, image->ne[0], count, 4, image->nb[1], image->nb[2], row * image->nb[1]);
        };
        graphs.push_back(build_graph(backend, ctx, ggml_cpy(ctx, part(detail, (first - start) * QwenImage21Vae::kDetailScale),
                                                   part(output, first * QwenImage21Vae::kDetailScale)), true, false, {}, false, 1024));
      }
    } else {
      output = vae.decode(operations.get(), input);
      graphs.push_back(build_graph(backend, operations.get(), output, true));
    }
    const auto placement = place_vae(data.get(), graphs);
    const size_t plane = size_t(width) * height;
    std::vector<float> planar(latents.size());
    for (size_t channel = 0; channel < 64; ++channel)
      for (size_t pixel = 0; pixel < plane; ++pixel)
        planar[channel * plane + pixel] = latents[pixel * 64 + channel] * latent_std[channel] + latent_mean[channel];
    set(input, planar.data());
    for (auto* graph : graphs) compute(backend, graph);
    if (memory) memory->ran(graphs);
    const auto rgba = read_floats(output);
    if (spare && memory) memory->release();
    const size_t pixels = plane * 256;
    if (rgba.size() != pixels * 4) throw std::runtime_error("Qwen Image VAE returned an unexpected output shape");
    std::vector<uint8_t> packed(rgba.size());
    for (size_t index = 0; index < pixels; ++index) {
      for (size_t channel = 0; channel < 4; ++channel) {
        const float sample = rgba[channel * pixels + index];
        if (!std::isfinite(sample)) throw std::runtime_error("Qwen Image VAE returned nonfinite pixels");
        packed[4 * index + channel] = static_cast<uint8_t>(std::nearbyint((std::clamp(sample, -1.0f, 1.0f) + 1.0f) * 127.5f));
      }
    }
    return packed;
  }

  Backend text_backend;
  Backend accelerator;
  Backend blas;
  ggml_backend_t backend;
  std::unique_ptr<RequestMemory> memory;  // with flash_attention, whose denoiser runs in it
  QwenImageTokenizer tokenizer;
  TextEncoder text;
  bool float16_sums;
  QwenImage21Checkpoint transformer;
  QwenImage21Vae vae;
  // Set for requests up to 256x256: their staged VAE stays on the device after the decode (631 MiB, 50 ms to upload again).
  mutable std::shared_ptr<void> held_vae;
  // The next text-to-image request keeps the resident layers: none yet, or an edit or another model freed them.
  std::atomic<bool> text_dropped{true};
  size_t text_layers = 0;  // the most encoder layers to keep on the device
  mutable bool hold_vae = false;
  bool float_denoise_inputs;
  bool cast_denoise_weights;
  bool cache_edit_prefix;
  bool transpose_attention_values;
  bool bf16_denoise_gemm;
  bool flash_attention;
  QwenImage21Limits limits = kQwenImage21BaseLimits;
  std::array<float, 64> latent_mean{}, latent_std{};
  std::mutex mutex;
  // One per graph kind, so each stays at its own size after the first request (sharing one regrew it).
  mutable Workspace main_workspace_{nullptr, &ggml_gallocr_free}, cached_workspace_{nullptr, &ggml_gallocr_free},
      vae_workspace_{nullptr, &ggml_gallocr_free};
};

QwenImage21Pipeline::QwenImage21Pipeline(const std::filesystem::path& checkpoint,
                                         const std::filesystem::path& shared_checkpoint, int threads,
                                         std::string_view device, bool float_denoise_inputs, bool cast_denoise_weights,
                                         bool discard_text_pages, bool stream_edit_text, bool accelerator_vision,
                                         bool stream_text_weights, bool cpu_blas, bool stream_denoise_blocks,
                                         bool cache_edit_prefix, bool transpose_attention_values,
                                         bool direct_vae_convolution, bool bf16_denoise_gemm, bool flash_attention,
                                         bool accelerator_text, bool float16_sums, int spare_denoise_blocks,
                                         size_t resident_text_layers, std::string_view text_weights)
    : model_(std::make_unique<Model>(checkpoint, shared_checkpoint, threads, device,
                                    float_denoise_inputs, cast_denoise_weights,
                                    discard_text_pages, stream_edit_text, accelerator_vision, stream_text_weights,
                                    cpu_blas, stream_denoise_blocks, cache_edit_prefix, transpose_attention_values,
                                    direct_vae_convolution, bf16_denoise_gemm, flash_attention, accelerator_text,
                                    float16_sums, spare_denoise_blocks, resident_text_layers, text_weights)) {}

QwenImage21Pipeline::~QwenImage21Pipeline() = default;

int QwenImage21Pipeline::stream_denoise_blocks(int count) {
  static_assert(kDenoiseBlocks == QwenImage21Checkpoint::kBlocks);
  if (!model_->flash_attention) throw std::invalid_argument("Qwen Image streams a part of its denoising blocks only with flash_attention");
  std::lock_guard lock(model_->mutex);
  auto& transformer = model_->transformer;
  if (model_->memory) model_->memory->release();  // kept from the last request, and its graphs may still run in it
  model_->held_vae.reset();
  if (!transformer.stage_blocks(count))
    std::fprintf(stderr, "{\"event\":\"route_detail\",\"model\":\"qwen-image-2.1\",\"detail\":\"no room to keep more "
                         "transformer blocks on the device\"}\n");
  return transformer.staged_blocks();
}

void QwenImage21Pipeline::share_device(bool shared) {
  if (!model_->text_layers) return;  // no lock to wait for
  model_->text.share_device(shared);
  model_->text_dropped = true;
}

QwenImage21Prompt QwenImage21Pipeline::prepare(std::string_view prompt, std::optional<std::string_view> negative_prompt,
                                               float guidance_scale, const std::function<void()>& check_cancel) const {
  QwenImage21Prompt result;
  result.positive = model_->text.encode_ahead(model_->tokenize(prompt), check_cancel);
  if (guidance_scale > 1.0f && negative_prompt)
    result.negative = model_->text.encode_ahead(model_->tokenize(*negative_prompt), check_cancel);
  return result;
}

QwenImage21Output QwenImage21Pipeline::generate(std::string_view prompt, int width, int height, int steps, uint64_t seed,
                                                const std::function<void()>& check_cancel, std::span<const float> noise,
                                                std::span<const QwenImage21Reference> references, int output_resolution,
                                                std::optional<std::string_view> negative_prompt, float guidance_scale,
                                                std::span<const float> sigmas, const QwenImage21Prompt& prepared,
                                                const std::function<void(int)>& step_done) const {
  const auto& limits = model_->limits;
  if (prompt.empty() || width < 32 || height < 32 || width > limits.side || height > limits.side ||
      width % 32 || height % 32 || steps < 1 || steps > 100)
    throw std::invalid_argument("invalid Qwen Image generation prompt, dimensions, or step count");
  std::lock_guard lock(model_->mutex);
  model_->place_text(!references.empty());
  // Only the decode gives the phase memory back to the spare blocks. A request that fails before it must give it back
  // too, or the next request finds no room for those blocks.
  const struct ReleaseOnFailure {
    Model& model;
    const int exceptions = std::uncaught_exceptions();
    ~ReleaseOnFailure() {
      if (std::uncaught_exceptions() == exceptions) return;
      model.held_vae.reset();
      if (model.memory) model.memory->release();
    }
  } release_on_failure{*model_};
  const auto cpu = model_->accelerator ? nullptr : model_->text_backend.get();
  CpuGraphCancellation cancel_graph(cpu, check_cancel);
  const int grid_width = width / 16, grid_height = height / 16;
  const size_t samples = size_t(grid_width) * grid_height * 64;
  std::vector<float> generated_noise;
  if (noise.empty()) {
    generated_noise = qwen_image_21_noise(seed, references, samples);
    noise = generated_noise;
  }
  if (noise.size() != samples) throw std::invalid_argument("Qwen Image noise shape does not match the requested image");
  // Only beside spare blocks, which the decode frees anyway: the denoiser then peaks at 14.8 GB with the VAE held, under the
  // 15.0 GB that stable-diffusion.cpp takes for 256x256. Larger requests need that memory, so they upload the VAE each time.
  model_->hold_vae = references.empty() && width * height <= 256 * 256 &&
                     model_->transformer.first_spare() < kDenoiseBlocks && !model_->transformer.staged_block();
  if (!model_->hold_vae) model_->held_vae.reset();

  std::vector<QwenImage21ImageShape> shapes;
  std::vector<size_t> reference_slots;
  std::vector<QwenImage21Extent> extents;
  size_t image_tokens = size_t(grid_width) * grid_height;
  for (const auto& reference : references) {
    const auto extent = qwen_image_21_reference_extent(reference.extent, output_resolution);
    const auto slots = size_t(extent.width / kVisionTile) * (extent.height / kVisionTile);
    extents.push_back(extent);
    reference_slots.push_back(slots);
    shapes.push_back({extent.height / 16, extent.width / 16});
    image_tokens += slots * 4;
  }
  shapes.push_back({grid_height, grid_width});
  if (image_tokens > limits.latent_tokens)
    throw std::invalid_argument("Qwen Image edit exceeds the combined latent token limit");
  const auto prompt_tokens = model_->tokenize(prompt, reference_slots);
  std::optional<QwenImageTokens> negative_tokens;
  if (guidance_scale > 1.0f && negative_prompt) negative_tokens = model_->tokenize(*negative_prompt, reference_slots);

  // Phase timer: one stderr line per request (vision, reference VAE, text, denoise, decode) in milliseconds.
  auto mark = std::chrono::steady_clock::now();
  std::string phases;
  const auto phase = [&](const char* name) {
    const auto now = std::chrono::steady_clock::now();
    phases += std::string(" ") + name + '=' + std::to_string(std::chrono::duration_cast<std::chrono::milliseconds>(now - mark).count());
    mark = now;
  };
  std::vector<VisionEmbedding> vision;
  std::vector<float> all_latents;
  if (!references.empty()) all_latents.reserve(image_tokens * 64);
  for (size_t index = 0; index < references.size(); ++index) {
    check_cancel();
    const auto extent = extents[index];
    const auto rgba = qwen_image_21_resize_rgba(references[index], extent);
    vision.push_back(model_->text.encode_vision(extent, rgba));
    phase("vision");
    check_cancel();
    model_->encode_reference(extent, rgba, all_latents);
    phase("vae_encode");
  }
  if (!references.empty()) {
    all_latents.insert(all_latents.end(), noise.begin(), noise.end());
    noise = all_latents;
  }
  const auto condition = [&](const QwenImageTokens& tokens, const std::vector<float>& ready) {
    check_cancel();
    auto embeddings = ready.empty() ? model_->text.encode(tokens, vision, check_cancel) : ready;
    std::vector<uint8_t> slots(tokens.ids.size() - tokens.system_tokens);
    if (!references.empty()) {
      for (size_t i = 0; i < references.size(); ++i) {
        const auto start = tokens.reference_offsets[i] - tokens.system_tokens;
        std::fill_n(slots.begin() + start, reference_slots[i], uint8_t{1});
      }
      // The DiT inserts VAE latents at the image slots and only projects the remaining text rows.
      size_t text_rows = 0;
      for (size_t row = 0; row < slots.size(); ++row) {
        if (slots[row]) continue;
        if (row != text_rows)
          std::copy_n(embeddings.data() + row * kTextWidth, kTextWidth, embeddings.data() + text_rows * kTextWidth);
        ++text_rows;
      }
      embeddings.resize(text_rows * kTextWidth);
    }
    slots.insert(slots.end(), size_t(grid_width) * grid_height / 4, 1);
    return DenoiseCondition{std::move(embeddings), qwen_image_21_sequence(slots, shapes)};
  };
  const auto positive = condition(prompt_tokens, prepared.positive);
  std::optional<DenoiseCondition> negative;
  if (negative_tokens) negative = condition(*negative_tokens, prepared.negative);
  phase("text");
  if (model_->held_vae && model_->memory) model_->memory->release();  // the text encoder's buffers give their place to the VAE
  const auto schedule = qwen_image_21_sigmas(positive.sequence.target_tokens, steps, sigmas, shift_sigmas);
  auto latents = model_->denoise(positive, negative ? &*negative : nullptr, guidance_scale, noise, schedule, check_cancel, step_done);
  phase("denoise");
  check_cancel();
  auto rgba = model_->decode(latents, grid_width, grid_height);
  phase("vae_decode");
  std::fprintf(stderr, "qwen-image phases ms:%s\n", phases.c_str());
  model_->text.make_copy();
  return {std::move(rgba), std::move(latents)};
}

}  // namespace vc::media

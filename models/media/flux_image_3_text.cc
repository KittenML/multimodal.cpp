#include "flux_image_3_text.h"

#include "cpu_core_binding.h"
#include "dit_ops.h"
#include "flux_image_3.h"
#include "gpu_queue.h"
#include "gpu_scratch.h"
#include "minimax_h3_weights.h"
#include "parallel_load.h"
#include "qwen3_vl_text.h"
#include "qwen_image_tokenizer.h"
#include "registered_memory.h"
#include "weight_ring.h"

#if defined(MM_FLUX_APPLE_SME)
#include "flux_image_3_sme.h"
#include <mach/mach.h>
#include <mach/mach_vm.h>
#include <sys/mman.h>
#include <unistd.h>
#include <cstdint>
#endif

#include <ggml-alloc.h>
#include <ggml-backend.h>

#include <algorithm>
#include <vector>
#include <array>
#include <cmath>
#include <limits>
#include <stdexcept>
#include <string>

#if defined(__APPLE__)
#include <TargetConditionals.h>
#endif

namespace vc::media {
namespace {

#if defined(MM_FLUX_APPLE_SME)
// Fault the mapped weight through a temporary alias. Share the file pages without keeping
// the alias mapped after synchronous execution of this layer.
struct TextMatrixView {
  mach_vm_address_t base = 0;
  mach_vm_size_t bytes = 0;

  TextMatrixView() = default;
  TextMatrixView(const TextMatrixView&) = delete;
  TextMatrixView& operator=(const TextMatrixView&) = delete;
  ~TextMatrixView() {
    if (bytes) (void)mach_vm_deallocate(mach_task_self(), base, bytes);
  }

  void* prefetch(const ggml_tensor* weight, std::uintptr_t page, bool temporary) {
    const auto address = std::uintptr_t(weight->data);
    const auto first = address / page * page;
    const auto offset = address - first;
    const auto length = offset + ggml_nbytes(weight);
    auto start = first;
    const auto task = mach_task_self();
    vm_prot_t current{}, maximum{};
    if (temporary &&
        mach_vm_remap(task, &base, length, 0, VM_FLAGS_ANYWHERE, task, first, FALSE, &current, &maximum,
                      VM_INHERIT_NONE) == KERN_SUCCESS) {
      bytes = length;
      if (current & VM_PROT_READ) start = base;
    }
    madvise(reinterpret_cast<void*>(start), length, MADV_WILLNEED);
    return reinterpret_cast<void*>(start + offset);
  }
};
#endif

constexpr int kAllLayers = 36;
constexpr int kRopeHalf = 64;
constexpr int32_t kPad = 151643;
using Context = std::unique_ptr<ggml_context, decltype(&ggml_free)>;
using Buffer = std::unique_ptr<ggml_backend_buffer, decltype(&ggml_backend_buffer_free)>;

Context context(size_t bytes) {
  Context value(ggml_init({bytes, nullptr, true}), &ggml_free);
  if (!value) throw std::runtime_error("FLUX text tensor allocation failed");
  return value;
}

using Backend = std::unique_ptr<ggml_backend, decltype(&ggml_backend_free)>;
using Event = std::unique_ptr<ggml_backend_event, decltype(&ggml_backend_event_free)>;

// A second command queue on the device, so weight copies overlap graph work. Null when the device cannot do that, or has
// no memory for a queue: the layers are then copied between the graphs.
Backend new_copy_queue(ggml_backend* backend) {
  auto* device = ggml_backend_get_device(backend);
  ggml_backend_dev_props properties;
  ggml_backend_dev_get_props(device, &properties);
  const bool usable = properties.caps.async && properties.caps.events;
  Backend queue(usable ? ggml_backend_dev_init(device, nullptr) : nullptr, &ggml_backend_free);
  if (queue && !create_queue(queue.get())) queue.reset();
  return queue;
}

Buffer allocate(ggml_context* data, ggml_backend* backend) {
  Buffer value(ggml_backend_alloc_ctx_tensors(data, backend), &ggml_backend_buffer_free);
  if (!value) throw std::runtime_error("FLUX text buffer allocation failed");
  return value;
}

// The layer of qwen3_vl_text_layer on the fused kernels: hidden [D, tokens] stays BF16, as in the publisher's pipeline.
// rope [128, tokens] holds cos then sin; rows see earlier rows among the first `real`.
ggml_tensor* fused_text_layer(ggml_context* c, ggml_tensor* hidden, ggml_tensor* rope, int64_t real,
                              const Qwen3VLTextWeights& w) {
  constexpr float kEpsilon = 1e-6f;
  constexpr int64_t kHead = 128;
  const int64_t width = hidden->ne[0], tokens = hidden->ne[1];
  const auto as_float = [&](ggml_tensor* vector) { return ggml_cast(c, vector, GGML_TYPE_F32); };
  const auto norm = [&](ggml_tensor* x, ggml_tensor* weight) {
    return dit_op(c, "ggml_internal_dit_modnorm", GGML_TYPE_BF16, {width, tokens, 1}, {x, as_float(weight)},
                  {dit_bits(kEpsilon)});
  };
  auto* input = norm(hidden, w.input_norm);
  const auto heads = [&](ggml_tensor* weight) {
    auto* packed = mul_mat_16bit(c, weight, input);
    return ggml_view_3d(c, packed, kHead, packed->ne[0] / kHead, tokens, kHead * packed->nb[0], packed->nb[1], 0);
  };
  const auto rotated = [&](ggml_tensor* weight, ggml_tensor* scale) {
    auto* view = heads(weight);
    return dit_op(c, "ggml_internal_dit_qk", GGML_TYPE_F16, {kHead, tokens, view->ne[1]}, {view, as_float(scale), rope},
                  {dit_bits(kEpsilon), 0, 1, 1});
  };
  auto* query = rotated(w.query, w.query_norm);
  auto* attended = dit_op(c, "ggml_internal_dit_attn", GGML_TYPE_BF16, {kHead * query->ne[2], tokens, 1},
                          {query, rotated(w.key, w.key_norm), heads(w.value)},
                          {dit_bits(1.0f / std::sqrt(float(kHead))), int32_t(real)});
  const auto add = [&](ggml_tensor* x, ggml_tensor* y) {
    return dit_op(c, "ggml_internal_dit_residual", GGML_TYPE_BF16, {width, tokens, 1}, {x, y});
  };
  auto* residual = add(hidden, mul_mat_16bit(c, w.projection, attended));
  auto* normalized = norm(residual, w.output_norm);
  auto* gate = mul_mat_16bit(c, w.gate, normalized);
  auto* gated = dit_op(c, "ggml_internal_dit_swiglu", GGML_TYPE_BF16, {gate->ne[0], tokens, 1},
                       {gate, mul_mat_16bit(c, w.up, normalized)});
  return add(residual, mul_mat_16bit(c, w.down, gated));
}

// A GGUF pack file holds the weights and tokenizer; otherwise the publisher's safetensors directory.
bool gguf(const std::filesystem::path& checkpoint) { return checkpoint.extension() == ".gguf"; }

}  // namespace

struct FluxImage3Text::Model {
  Model(const std::filesystem::path& checkpoint, ggml_backend* device, bool float32, ggml_backend* stream_device,
        bool float32_compute, bool pin_weights, bool q8, bool upsampler, FluxImage3TextShape text_shape)
      : shape(std::move(text_shape)), tokenizer(shape.tokenizer ? shape.tokenizer : read_tokenizer(checkpoint)),
        // release_pages: after each layer is copied into its own buffer, drop the mapped file pages so they are
        // not counted twice in host memory (they re-fault from the file if read again).
        weights(gguf(checkpoint) ? checkpoint : checkpoint / "model.safetensors.index.json", true),
        embedding([&]() -> const MiniMaxH3Weight& {
          // Z-Image Turbo's pack, which FLUX.2 may load, has the same Qwen3-4B under names without "model.".
          if (shape.prefix == "model." && weights.contains("embed_tokens.weight")) shape.prefix.clear();
          return weights.at(shape.prefix + "embed_tokens.weight");
        }()),
        parameters(context(1 << 20)),
        buffer(nullptr, &ggml_backend_buffer_free), uploader(nullptr, &ggml_backend_free), backend(device), stream_device(stream_device),
        scratch(stream_device ? stream_device : device),
        float32_compute(float32_compute) {
    // Streamed text on a CPU reads each layer's BF16 weights in place from the mapped GGUF and drops its pages
    // after the layer runs, so the encoder never holds more than one layer (the weights are read once per prompt).
    // Prompt upsampling reads every layer per token, so it keeps the pages until the caption is done.
    mapped_layers = stream_device && ggml_backend_dev_type(ggml_backend_get_device(stream_device)) == GGML_BACKEND_DEVICE_TYPE_CPU;
#if defined(__APPLE__) && TARGET_OS_OSX
    // Metal can read a layer from the GGUF, or copy it straight from the file's pages. The prompt upsampler reads
    // the layers on `device`, which needs its own copy.
    if (stream_device && !pin_weights && !upsampler && gguf(checkpoint)) {
      auto* registry = ggml_backend_dev_backend_reg(ggml_backend_get_device(stream_device));
      file_layers = registry && std::string_view(ggml_backend_reg_name(registry)) == "MTL";
    }
#endif
    // A GGUF whose layer matrices are already block-quantized (Q4_K, Q4_0, Q8_0, ...; vc-gguf-quantize) runs them at
    // their stored type: no widening or requantizing at load, so a mapped CPU stream reads the 4-bit blocks in place.
    prequantized = gguf(checkpoint) && ggml_is_quantized(weights.at(shape.prefix + "layers.0.mlp.up_proj.weight").type);
    publisher_rounding = is_cpu_backend(stream_device ? stream_device : device) && !prequantized && !float32 && !q8 && !float32_compute;
    // FP32 compute (FLUX.3 on a GPU) copies each matmul's weights to FP32, which ggml's GPU backends cannot do for
    // K-quantized blocks (Q4_K): those matrices multiply at their stored type.
    if (prequantized && !is_cpu_backend(stream_device ? stream_device : device)) {
      const auto stored = weights.at(shape.prefix + "layers.0.mlp.up_proj.weight").type;
      if (stored == GGML_TYPE_Q2_K || stored == GGML_TYPE_Q3_K || stored == GGML_TYPE_Q4_K || stored == GGML_TYPE_Q5_K ||
          stored == GGML_TYPE_Q6_K)
        this->float32_compute = false;
    }
    if (prequantized && (float32 || q8))
      throw std::invalid_argument("FLUX text GGUF " + checkpoint.filename().string() + " is already quantized (" +
                                  ggml_type_name(weights.at(shape.prefix + "layers.0.mlp.up_proj.weight").type) +
                                  "); turn off text_float32 and text_q8");
    if (mapped_layers) {
      if (float32 || q8 || pin_weights || !gguf(checkpoint))
        throw std::invalid_argument("FLUX streamed text on a CPU needs the BF16 or pre-quantized GGUF text without "
                                    "text_float32, text_q8 or pin_text_weights");
      this->stream_device = nullptr;
    }
    if (shape.taps.empty() || shape.taps.front() < 1 || !std::is_sorted(shape.taps.begin(), shape.taps.end()) ||
        std::adjacent_find(shape.taps.begin(), shape.taps.end()) != shape.taps.end() || shape.taps.back() > kAllLayers ||
        (upsampler && shape.prefix != "model.language_model."))
      throw std::invalid_argument("FLUX text layers must increase from 1 to at most 36");
    layers.resize(size_t(shape.taps.back()));
    std::vector<std::pair<ggml_tensor*, const MiniMaxH3Weight*>> uploads;
    const auto place = [&](ggml_tensor* tensor, const std::string& name) {
      const auto& source = weights.at(name);
      if ((mapped_layers || file_layers) && source.type == tensor->type)
        tensor->data = const_cast<uint8_t*>(source.data);  // read-only mapping; ggml never writes weights
      else
        uploads.emplace_back(tensor, &source);
    };
    if (embedding.type != GGML_TYPE_BF16 || (width != 2560 && width != 4096))  // Qwen3(-VL) 4B or Qwen3-VL 8B
      throw std::runtime_error("unexpected FLUX text embedding dimensions or precision");
    constexpr std::array names{
        "input_layernorm.weight", "self_attn.q_proj.weight", "self_attn.k_proj.weight", "self_attn.v_proj.weight",
        "self_attn.q_norm.weight", "self_attn.k_norm.weight", "self_attn.o_proj.weight", "post_attention_layernorm.weight",
        "mlp.gate_proj.weight", "mlp.up_proj.weight", "mlp.down_proj.weight"};
    const auto weight = [&](const std::string& name, bool matrix) {
      const auto type = prequantized ? weights.at(name).type
                        : matrix && q8 ? GGML_TYPE_Q8_0 : !matrix || q8 || float32 ? GGML_TYPE_F32 : GGML_TYPE_BF16;
      auto* tensor = weights.tensor(parameters.get(), name, type);
      place(tensor, name);
      return tensor;
    };
    // The prompt upsampler runs the whole instruct model: 4 more layers, the final norm and the tied output head.
    const int depth = shape.taps.back();
    const int total_layers = upsampler ? kAllLayers : depth;
    // Streamed text builds one layer graph from layer 0 and swaps in each layer's data, so every streamed layer must
    // store each matrix at layer 0's type (a mixed pack would have its bytes read with the wrong block layout).
    std::array<ggml_type, names.size()> layer0_types{};
    for (int layer = 0; layer < total_layers; ++layer) {
      const auto prefix = shape.prefix + "layers." + std::to_string(layer) + '.';
      std::array<ggml_tensor*, names.size()> values{};
      for (size_t i = 0; i < names.size(); ++i) {
        const auto name = prefix + names[i];
        // Q8_0 text keeps the one-dimensional norm scales in FP32. Pre-quantized text keeps every stored type.
        const auto stored = weights.at(name).type;
        const auto type = prequantized ? stored
                          : q8 && weights.at(name).dimensions >= 2 ? GGML_TYPE_Q8_0 : q8 || float32 ? GGML_TYPE_F32 : GGML_TYPE_BF16;
        if (prequantized && weights.at(name).dimensions >= 2 && !ggml_is_quantized(stored) && stored != GGML_TYPE_BF16)
          throw std::runtime_error("FLUX pre-quantized text matrix is neither block-quantized nor BF16: " + name);
        if (prequantized && weights.at(name).dimensions < 2 && stored != GGML_TYPE_BF16 && stored != GGML_TYPE_F32)
          throw std::runtime_error("FLUX pre-quantized text norm scale must stay BF16 or F32: " + name);
        if (layer == 0) layer0_types[i] = stored;
        if (prequantized && stream_device && stored != layer0_types[i])
          throw std::runtime_error("FLUX streamed pre-quantized text needs the same type in every layer: " + name + " is " +
                                   ggml_type_name(stored) + ", layer 0 has " + ggml_type_name(layer0_types[i]));
        values[i] = weights.tensor(parameters.get(), name, type);
        if (mapped_layers && stored != type)
          throw std::runtime_error("FLUX streamed CPU text needs BF16 or pre-quantized weights: " + name);
        place(values[i], name);
      }
      const Qwen3VLTextWeights loaded{values[0], values[1], values[2], values[3], values[4], values[5],
                                      values[6], values[7], values[8], values[9], values[10]};
      (layer < depth ? layers[layer] : tail.emplace_back()) = loaded;
    }
    if (upsampler) {
      final_norm = weight("model.language_model.norm.weight", false);
      output_head = weight("model.language_model.embed_tokens.weight", true);
    }
    if (pin_weights) {
      // Page-locked host weights let each streamed layer copy run at full PCIe bandwidth.
      auto* pinned = stream_device ? ggml_backend_dev_host_buffer_type(ggml_backend_get_device(stream_device)) : nullptr;
      if (!pinned) throw std::invalid_argument("FLUX pinned text weights require streamed text on an accelerator");
      const auto read = [&] {
        parallel_load(uploads.size(), 8, [&] {
          return [&](size_t i) { weights.upload(uploads[i].first, *uploads[i].second, true); };
        });
      };
      registered = RegisteredMemory::create(parameters.get(), ggml_backend_get_device(stream_device),
                                            is_recent_radeon(ggml_backend_get_device(stream_device)));
      if (registered) {
        read();
        if (!registered->lock()) registered.reset();
      }
      if (!registered) {
        buffer.reset(ggml_backend_alloc_ctx_tensors_from_buft(parameters.get(), pinned));
        if (!buffer) throw std::runtime_error("FLUX pinned text buffer allocation failed");
        ggml_backend_buffer_set_usage(buffer.get(), GGML_BACKEND_BUFFER_USAGE_WEIGHTS);
        read();
      }
      uploader = new_copy_queue(stream_device);
      join_uploads = is_recent_radeon(ggml_backend_get_device(stream_device));
      return;
    }
    if (!uploads.empty()) buffer = allocate(parameters.get(), backend);
    else if (file_layers && float32_compute && !float32 && !q8 && !prequantized)
      // Only the base M6 has run this path.
      map_on_encode = std::string_view(ggml_backend_dev_description(ggml_backend_get_device(stream_device))) == "Apple M6";
    if (buffer) ggml_backend_buffer_set_usage(buffer.get(), GGML_BACKEND_BUFFER_USAGE_WEIGHTS);
    auto* gpu = ggml_backend_get_device(backend);
    if (shape.ring_upload && buffer && is_cuda(gpu) && WeightRing::available(gpu) &&
        std::all_of(uploads.begin(), uploads.end(), [](const auto& upload) { return upload.first->type == upload.second->type; })) {
      // Driver copies of pageable memory reach a few GB/s; the ring keeps the PCIe link busy.
      std::vector<std::vector<WeightRing::Copy>> groups(1);
      for (const auto& [tensor, from] : uploads) groups[0].push_back({tensor, from->data});
      WeightRing(gpu).run(groups, [](size_t) {}, [](size_t) {},
                             [&](const uint8_t* data, size_t bytes) { weights.discard_piece(data, bytes); });
      return;
    }
    // The CUDA driver reads a mapped file for one copy at a time and without reading ahead, so eight threads fetch the pages
    // themselves. Copies to CUDA are safe from several threads; other devices keep one.
    const bool cuda = is_cuda(gpu) || (shape.several_readers && is_rocm(gpu));
    parallel_load(uploads.size(), cuda || (shape.several_readers && is_cpu_backend(backend)) ? 8 : 1, [&] {
      return [&](size_t i) {
        const auto& [tensor, from] = uploads[i];
        for (size_t at = 0; cuda && at < from->bytes; at += 4096) (void)*static_cast<const volatile uint8_t*>(from->data + at);
        weights.upload(tensor, *from, true);
      };
    });
  }

  ggml_backend_buffer* wrap_file_layers(size_t first, size_t& next) const {
    auto* device = ggml_backend_get_device(stream_device);
    ggml_backend_dev_props props{};
    ggml_backend_dev_get_props(device, &props);
    if (!props.caps.buffer_from_host_ptr) return nullptr;

    // Metal counts the whole view against its working set. With the denoiser and graph scratch already
    // allocated, halve the group until it fits. Tensors from different layers can interleave in the GGUF.
    for (size_t count = layers.size() - first; count; count /= 2) {
      auto* low = static_cast<uint8_t*>(layers[first].query->data);
      auto* high = low;
      size_t largest = 0;
      for (size_t i = first; i < first + count; ++i)
        for (auto member : layer_fields) {
          auto* tensor = layers[i].*member;
          auto* at = static_cast<uint8_t*>(tensor->data);
          const auto bytes = ggml_nbytes(tensor);
          low = std::min(low, at);
          high = std::max(high, at + bytes);
          largest = std::max(largest, bytes);
        }
      if (size_t(high - low) > props.memory_free) continue;
      next = first + count;
      return ggml_backend_dev_buffer_from_host_ptr(device, low, size_t(high - low), largest);
    }
    return nullptr;
  }

  bool tapped(size_t layer) const { return std::binary_search(shape.taps.begin(), shape.taps.end(), int(layer) + 1); }

  FluxImage3Prompt encode(std::string_view prompt, const std::function<void()>& check_cancel, size_t max_tokens,
                          bool generation_prompt) const {
    std::string request = "<|im_start|>user\n";
    request.append(prompt);
    request.append("<|im_end|>\n");
    if (generation_prompt) request.append(shape.generation_prompt);
    auto ids = tokenizer->tokenize(request);
    const auto limit = max_tokens ? max_tokens : shape.max_tokens;
    const auto multiple = max_tokens ? max_tokens : shape.pad_multiple;
    const auto real = std::min(ids.size(), limit);
    ids.resize(std::min((real + multiple - 1) / multiple * multiple, limit), kPad);
    const auto count = ids.size();

    auto data = context(1 << 20);
    auto operations = context(16 << 20);
    auto* input = ggml_new_tensor_2d(data.get(), GGML_TYPE_F32, width, count);
    auto* cosines = ggml_new_tensor_3d(data.get(), GGML_TYPE_F32, kRopeHalf, 1, count);
    auto* sines = ggml_new_tensor_3d(data.get(), GGML_TYPE_F32, kRopeHalf, 1, count);
    auto* device = stream_device ? stream_device : backend;
    const bool fused = shape.fused && !stream_device && !mapped_layers && !float32_compute &&
        layers.front().query->type == GGML_TYPE_BF16;
    // The fused kernels mask by position and take the rotation as one table.
    auto* mask = fused ? nullptr : ggml_new_tensor_2d(data.get(), GGML_TYPE_F32, count, count);
    auto* rope = fused ? ggml_new_tensor_2d(data.get(), GGML_TYPE_F32, 2 * kRopeHalf, count) : nullptr;
    if (uploader) {
      auto storage = allocate(data.get(), device);
      fill_inputs(ids, real, input, cosines, sines, mask);
      auto output = stream_layers(input, cosines, sines, mask, check_cancel);
      return {std::move(ids), std::move(output)};
    }
    ggml_tensor* features = nullptr;
    Qwen3VLTextWeights working_weights{};
    if (stream_device || mapped_layers) {
      for (auto member : layer_fields) {
        auto* first = layers.front().*member;
        auto* working = ggml_dup_tensor(data.get(), first);
        working_weights.*member = working;
        // Keep the allocator from reserving a second copy of the weights we read from the file.
        if (mapped_layers || map_on_encode) working->data = first->data;
      }
      features = qwen3_vl_text_layer(operations.get(), input, cosines, sines, mask, working_weights, float32_compute, false, publisher_rounding);
    } else {
      ggml_tensor* hidden = fused ? ggml_cast(operations.get(), input, GGML_TYPE_BF16) : input;
      for (size_t i = 0; i < layers.size(); ++i) {
        hidden = fused ? fused_text_layer(operations.get(), hidden, rope, int64_t(real), layers[i])
                       : qwen3_vl_text_layer(operations.get(), hidden, cosines, sines, mask, layers[i], float32_compute, false, publisher_rounding);
        if (tapped(i)) features = features ? ggml_concat(operations.get(), features, hidden, 0) : hidden;
      }
      if (fused) features = ggml_cast(operations.get(), features, GGML_TYPE_F32);
    }
    ggml_set_output(features);
    auto* graph = ggml_new_graph_custom(operations.get(), 8192, false);
    auto* mapped_cpu = mapped_layers && !prequantized ? device : nullptr;
    if (float32_compute) flux_image_3_float32_weights(operations.get(), features, nullptr, graph, mapped_cpu);
    ggml_build_forward_expand(graph, features);
    if (map_on_encode) {
      // GGML_TENSOR_FLAG_METAL_ENCODER (tools/ggml_metal_fa_sg.patch) opts these casts in to tile-local widening.
      constexpr int kMetalEncoder = 1 << 30;
      for (int i = 0; i < ggml_graph_n_nodes(graph); ++i) {
        auto* node = ggml_graph_node(graph, i);
        if (node->op == GGML_OP_CPY && node->type == GGML_TYPE_F32 &&
            node->src[0]->op == GGML_OP_NONE && node->src[0]->type == GGML_TYPE_BF16 && node->src[0]->ne[1] > 1)
          node->flags |= kMetalEncoder;
      }
    }
    auto storage = allocate(data.get(), device);
    std::unique_ptr<ggml_gallocr, decltype(&ggml_gallocr_free)> workspace(
        ggml_gallocr_new(ggml_backend_get_default_buffer_type(device)), &ggml_gallocr_free);
    if (!workspace || !ggml_gallocr_alloc_graph(workspace.get(), graph))
      throw std::runtime_error("FLUX text graph allocation failed");
    if (!scratch.fits(graph)) throw std::runtime_error("FLUX text graph scratch allocation failed");

    fill_inputs(ids, real, input, cosines, sines, mask, rope);
    const auto run = [&] {
      const CoreBinding binding(device);
      if (ggml_backend_graph_compute(device, graph) != GGML_STATUS_SUCCESS) return false;
      scratch.ran(graph);
      return true;
    };
    const auto compute = [&] {
      if (!run()) throw std::runtime_error("FLUX text graph execution failed");
    };
    std::vector<float> output(count * width * shape.taps.size());
    if (stream_device || mapped_layers) {
#if defined(MM_FLUX_APPLE_SME)
      const bool prefetch = float32_compute && flux_sme::supported(mapped_cpu);
      const auto page = std::uintptr_t(getpagesize());
#endif
      std::vector<float> layer_output(count * width);
      Buffer view(nullptr, &ggml_backend_buffer_free);
      Buffer staging(nullptr, &ggml_backend_buffer_free);
      size_t next = 0;
      // Takes the working tensors off their view, so that they can be placed again.
      const auto unbind = [&] {
        for (auto member : layer_fields) {
          auto* working = working_weights.*member;
          working->buffer = nullptr;
          working->data = nullptr;
        }
        view.reset();
      };
      // Only the layer weights are unallocated. From here on each layer is copied from the file, one at a time.
      const auto copy_layers = [&] {
        unbind();
        staging = allocate(data.get(), device);
      };
      for (size_t i = 0, tap = 0; i < layers.size(); ++i) {
        if (check_cancel) check_cancel();
        if (map_on_encode && !staging && i == next) {
          // Each layer completes synchronously, so its view can be released before binding the next group.
          unbind();
          view.reset(wrap_file_layers(i, next));
          if (view) {
            ggml_backend_buffer_set_usage(view.get(), GGML_BACKEND_BUFFER_USAGE_WEIGHTS);
            for (auto member : layer_fields)
              if (ggml_backend_tensor_alloc(view.get(), working_weights.*member, (layers[i].*member)->data) != GGML_STATUS_SUCCESS)
                throw std::runtime_error("FLUX text weights are misaligned in the file");
          } else {
            copy_layers();
          }
        }
#if defined(MM_FLUX_APPLE_SME)
        std::array<TextMatrixView, layer_fields.size()> views;
        size_t next_view = 0;
#endif
        const auto load = [&] {
          for (auto member : layer_fields) {
            auto* weight = layers[i].*member;
            auto* source = weight->data;
#if defined(MM_FLUX_APPLE_SME)
            if (prefetch && ggml_nbytes(weight) >= (1u << 20)) {
              // Release the two feed-forward input matrices together after this layer.
              const bool temporary = member == &Qwen3VLTextWeights::gate || member == &Qwen3VLTextWeights::up;
              source = views[next_view++].prefetch(weight, page, temporary);
            }
#endif
            if (mapped_layers) (working_weights.*member)->data = source;
            else if (view) (working_weights.*member)->data = weight->data;
            else if (file_layers && !weight->buffer)
              ggml_backend_tensor_set(working_weights.*member, weight->data, 0, ggml_nbytes(weight));
            else ggml_backend_tensor_copy(weight, working_weights.*member);
          }
        };
        load();
        if (!run()) {
          // Only the Metal view path reaches the retry: a mapped CPU layer has no view and fails here.
          if (!view) throw std::runtime_error("FLUX text graph execution failed");
          // The GPU could not run this layer from the file's pages. Run it again, and the rest, from a copy.
          copy_layers();
          load();
          compute();
        }
        if (mapped_layers)
          for (auto member : layer_fields) weights.release(weights.at(ggml_get_name(layers[i].*member)));
        if (i + 1 < layers.size()) ggml_backend_tensor_copy(features, input);
        if (tapped(i)) {
          ggml_backend_tensor_get(features, layer_output.data(), 0, ggml_nbytes(features));
          for (size_t token = 0; token < count; ++token) {
            std::copy_n(layer_output.data() + token * width, width,
                        output.data() + (token * shape.taps.size() + tap) * width);
          }
          ++tap;
        }
      }
    } else {
      compute();
      ggml_backend_tensor_get(features, output.data(), 0, ggml_nbytes(features));
    }
    return {std::move(ids), std::move(output)};
  }

  void fill_inputs(std::span<const int32_t> ids, size_t real, ggml_tensor* input, ggml_tensor* cosines, ggml_tensor* sines,
                   ggml_tensor* mask, ggml_tensor* rope = nullptr) const {
    const auto count = ids.size();
    std::vector<float> input_rows(count * width), cos_rows(count * kRopeHalf), sin_rows(count * kRopeHalf), triangle(count * count);
    const auto* table = reinterpret_cast<const ggml_bf16_t*>(embedding.data);
    const auto rotary = [&](float value) { return publisher_rounding ? ggml_bf16_to_fp32(ggml_fp32_to_bf16(value)) : value; };
    for (size_t row = 0; row < count; ++row) {
      if (ids[row] < 0 || ids[row] >= embedding.shape[1]) throw std::invalid_argument("FLUX text token outside the model vocabulary");
      ggml_bf16_to_fp32_row(table + size_t(ids[row]) * width, input_rows.data() + row * width, width);
      const float position = row < real || !shape.pad_position_one ? float(row) : 1.0f;
      for (int col = 0; col < kRopeHalf; ++col) {
        const float angle = position / std::pow(shape.rope_theta, float(col) / kRopeHalf);
        cos_rows[row * kRopeHalf + col] = rotary(std::cos(angle));
        sin_rows[row * kRopeHalf + col] = rotary(std::sin(angle));
      }
      const auto begin = row * count + std::min(row + 1, real);
      if (mask)
        std::fill(triangle.begin() + begin, triangle.begin() + (row + 1) * count, -std::numeric_limits<float>::infinity());
    }
    ggml_backend_tensor_set(input, input_rows.data(), 0, ggml_nbytes(input));
    if (rope) {
      std::vector<float> table(count * 2 * kRopeHalf);
      for (size_t row = 0; row < count; ++row) {
        std::copy_n(cos_rows.data() + row * kRopeHalf, kRopeHalf, table.data() + row * 2 * kRopeHalf);
        std::copy_n(sin_rows.data() + row * kRopeHalf, kRopeHalf, table.data() + (row * 2 + 1) * kRopeHalf);
      }
      ggml_backend_tensor_set(rope, table.data(), 0, ggml_nbytes(rope));
      return;
    }
    ggml_backend_tensor_set(cosines, cos_rows.data(), 0, ggml_nbytes(cosines));
    ggml_backend_tensor_set(sines, sin_rows.data(), 0, ggml_nbytes(sines));
    ggml_backend_tensor_set(mask, triangle.data(), 0, ggml_nbytes(mask));
  }

  // Runs all layers with one layer of weights on the device. Each layer is two graphs, attention and MLP, with their
  // own weights: while one half computes, the copy queue already loads the other half's next weights.
  std::vector<float> stream_layers(ggml_tensor* input, ggml_tensor* cosines, ggml_tensor* sines, ggml_tensor* mask,
                                   const std::function<void()>& check_cancel) const {
    struct Half {
      std::vector<ggml_tensor* Qwen3VLTextWeights::*> fields;
      ggml_cgraph* graph;
      std::unique_ptr<ggml_gallocr, decltype(&ggml_gallocr_free)> workspace{nullptr, &ggml_gallocr_free};
      Event loaded{nullptr, &ggml_backend_event_free}, computed{nullptr, &ggml_backend_event_free};
    };
    std::array<Half, 2> halves;
    constexpr size_t kAttentionFields = 7;  // layer_fields up to projection
    halves[0].fields.assign(layer_fields.begin(), layer_fields.begin() + kAttentionFields);
    halves[1].fields.assign(layer_fields.begin() + kAttentionFields, layer_fields.end());
    auto data = context(1 << 20);
    auto operations = context(16 << 20);
    Qwen3VLTextWeights staged{};
    for (auto member : layer_fields) staged.*member = ggml_dup_tensor(data.get(), layers.front().*member);
    auto* residual = ggml_dup_tensor(data.get(), input);
    std::vector<ggml_tensor*> taps(shape.taps.size());
    for (auto*& tap : taps) tap = ggml_dup_tensor(data.get(), input);
    const auto storage = allocate(data.get(), stream_device);
    const std::array<ggml_tensor*, 2> results{
        ggml_cpy(operations.get(), qwen3_vl_text_attention(operations.get(), input, cosines, sines, mask, staged, float32_compute), residual),
        ggml_cpy(operations.get(), qwen3_vl_text_mlp(operations.get(), residual, staged, float32_compute), input)};
    auto* device = ggml_backend_get_device(stream_device);
    for (size_t part = 0; part < halves.size(); ++part) {
      auto& half = halves[part];
      half.graph = ggml_new_graph_custom(operations.get(), 4096, false);
      if (float32_compute) flux_image_3_float32_weights(operations.get(), results[part], nullptr, half.graph);
      ggml_build_forward_expand(half.graph, results[part]);
      half.workspace.reset(ggml_gallocr_new(ggml_backend_get_default_buffer_type(stream_device)));
      half.loaded.reset(ggml_backend_event_new(device));
      half.computed.reset(ggml_backend_event_new(device));
      if (!half.workspace || !half.loaded || !half.computed || !ggml_gallocr_alloc_graph(half.workspace.get(), half.graph))
        throw std::runtime_error("FLUX text graph allocation failed");
    }
    for (const auto& half : halves)
      if (!scratch.fits(half.graph)) throw std::runtime_error("FLUX text graph scratch allocation failed");
    struct Drain {  // nothing queued may outlive the buffers above, also when a request is cancelled
      ggml_backend* first;
      ggml_backend* second;
      ~Drain() {
        ggml_backend_synchronize(first);
        ggml_backend_synchronize(second);
      }
    } const drain{uploader.get(), stream_device};
    for (size_t i = 0, tap = 0; i < layers.size(); ++i) {
      // Queue a layer when its weights have room, not all layers at once: a cancelled request then stops at the next layer
      if (i > 0) ggml_backend_event_synchronize(halves[0].computed.get());
      if (check_cancel) check_cancel();
      for (auto& half : halves) {
        if (i > 0) ggml_backend_event_wait(uploader.get(), half.computed.get());
        std::vector<Upload> uploads;
        for (auto member : half.fields) uploads.push_back({(layers[i].*member)->data, staged.*member});
        upload_async(uploader.get(), uploads, join_uploads);
        ggml_backend_event_record(half.loaded.get(), uploader.get());
        ggml_backend_event_wait(stream_device, half.loaded.get());
        if (ggml_backend_graph_compute_async(stream_device, half.graph) != GGML_STATUS_SUCCESS)
          throw std::runtime_error("FLUX text graph execution failed");
        ggml_backend_event_record(half.computed.get(), stream_device);
      }
      if (tapped(i)) ggml_backend_tensor_copy_async(stream_device, stream_device, input, taps[tap++]);
    }
    ggml_backend_synchronize(stream_device);
    for (const auto& half : halves) scratch.ran(half.graph);
    const size_t count = input->ne[1];
    std::vector<float> output(count * width * taps.size()), rows(count * width);
    for (size_t tap = 0; tap < taps.size(); ++tap) {
      ggml_backend_tensor_get(taps[tap], rows.data(), 0, ggml_nbytes(taps[tap]));
      for (size_t token = 0; token < count; ++token)
        std::copy_n(rows.data() + token * width, width, output.data() + (token * taps.size() + tap) * width);
    }
    return output;
  }

  FluxImage3TextShape shape;
  std::shared_ptr<const QwenImageTokenizer> tokenizer;
  MiniMaxH3Weights weights;
  const MiniMaxH3Weight& embedding;
  const int64_t width = embedding.shape[0];
  Context parameters;
  Buffer buffer;
  std::unique_ptr<RegisteredMemory> registered;  // pinned weights, in place of buffer
  Backend uploader;  // copies streamed layers while stream_device computes
  bool join_uploads = false;
  ggml_backend* backend;
  ggml_backend* stream_device;
  mutable GpuScratch scratch;  // of the backend that runs the layers
  bool float32_compute;
  bool mapped_layers = false;
  bool file_layers = false;  // Metal: streamed layers stay in the mapped file
  bool map_on_encode = false;  // Metal: all layers have their original BF16 storage
  bool publisher_rounding = false;  // BF16 on a CPU: round RoPE and attention where the published encoder does
  bool prequantized = false;
  static constexpr std::array layer_fields{
      &Qwen3VLTextWeights::input_norm, &Qwen3VLTextWeights::query, &Qwen3VLTextWeights::key,
      &Qwen3VLTextWeights::value, &Qwen3VLTextWeights::query_norm, &Qwen3VLTextWeights::key_norm,
      &Qwen3VLTextWeights::projection, &Qwen3VLTextWeights::output_norm,
      &Qwen3VLTextWeights::gate, &Qwen3VLTextWeights::up, &Qwen3VLTextWeights::down};
  std::vector<Qwen3VLTextWeights> layers;
  std::vector<Qwen3VLTextWeights> tail;
  ggml_tensor* final_norm = nullptr;
  ggml_tensor* output_head = nullptr;

  // Greedy decoding of the instruct model with a KV cache, on the backend that holds the text weights.
  std::string generate(std::string_view system, std::string_view user, int max_new_tokens, float presence_penalty,
                       const std::function<void()>& check_cancel) const {
    if (!output_head) throw std::invalid_argument("FLUX prompt upsampling needs the prompt_upsampler server option");
    struct Release {  // drop the mapped pages the caption touched, also when it fails
      const Model& model;
      ~Release() {
        if (!model.mapped_layers) return;
        const auto drop = [&](const ggml_tensor* tensor) { model.weights.release(model.weights.at(ggml_get_name(tensor))); };
        for (const auto& layer : model.layers) for (auto member : layer_fields) drop(layer.*member);
        for (const auto& layer : model.tail) for (auto member : layer_fields) drop(layer.*member);
        drop(model.output_head);
      }
    } release{*this};
    std::string request = "<|im_start|>system\n";
    request.append(system).append("<|im_end|>\n<|im_start|>user\n").append(user).append("<|im_end|>\n<|im_start|>assistant\n");
    const auto prompt = tokenizer->tokenize(request);
    constexpr int32_t kEnd = 151645, kText = 151643;  // <|im_end|>, <|endoftext|>
    const int64_t capacity = int64_t(prompt.size()) + max_new_tokens, head = 128, kv_heads = 8, heads = 32;
    auto cache_meta = context(1 << 16);
    std::vector<std::pair<ggml_tensor*, ggml_tensor*>> cache;
    const auto all = [&](size_t i) -> const Qwen3VLTextWeights& { return i < layers.size() ? layers[i] : tail[i - layers.size()]; };
    const size_t depth = layers.size() + tail.size();
    for (size_t i = 0; i < depth; ++i)
      cache.emplace_back(ggml_new_tensor_3d(cache_meta.get(), GGML_TYPE_F32, head, kv_heads, capacity),
                         ggml_new_tensor_3d(cache_meta.get(), GGML_TYPE_F32, head, kv_heads, capacity));
    auto cache_buffer = allocate(cache_meta.get(), backend);
    std::vector<int32_t> generated;
    std::vector<float> logits(size_t(output_head->ne[1]));
    std::vector<bool> seen(logits.size());
    std::vector<int32_t> step = prompt;
    for (int64_t past = 0; int64_t(generated.size()) < max_new_tokens;) {
      if (check_cancel) check_cancel();
      const int64_t count = int64_t(step.size()), total = past + count;
      auto data = context(1 << 20);
      auto operations = context(64 << 20);
      auto* input = ggml_new_tensor_2d(data.get(), GGML_TYPE_F32, width, count);
      auto* cosines = ggml_new_tensor_3d(data.get(), GGML_TYPE_F32, kRopeHalf, 1, count);
      auto* sines = ggml_new_tensor_3d(data.get(), GGML_TYPE_F32, kRopeHalf, 1, count);
      auto* mask = count > 1 ? ggml_new_tensor_2d(data.get(), GGML_TYPE_F32, total, count) : nullptr;
      auto* x = input;
      auto* c = operations.get();
      const auto norm = [&](ggml_tensor* value, ggml_tensor* scale) {
        return ggml_mul(c, ggml_rms_norm(c, value, 1e-6f), scale->type == GGML_TYPE_F32 ? scale : ggml_cast(c, scale, GGML_TYPE_F32));
      };
      const auto rope = [&](ggml_tensor* value, int64_t n_heads) {  // rotate-half with explicit cos/sin, as the encoder
        const auto half = [&](size_t offset) {
          return ggml_view_3d(c, value, head / 2, n_heads, count, value->nb[1], value->nb[2], offset * value->nb[0]);
        };
        auto* low = half(0);
        auto* high = half(head / 2);
        auto* left = ggml_sub(c, ggml_mul(c, low, cosines), ggml_mul(c, high, sines));
        auto* right = ggml_add(c, ggml_mul(c, high, cosines), ggml_mul(c, low, sines));
        return ggml_concat(c, left, right, 0);
      };
      for (size_t i = 0; i < depth; ++i) {
        const auto& w = all(i);
        auto* h = norm(x, w.input_norm);
        auto* q = rope(norm(ggml_reshape_3d(c, ggml_mul_mat(c, w.query, h), head, heads, count), w.query_norm), heads);
        auto* k = rope(norm(ggml_reshape_3d(c, ggml_mul_mat(c, w.key, h), head, kv_heads, count), w.key_norm), kv_heads);
        auto* v = ggml_reshape_3d(c, ggml_mul_mat(c, w.value, h), head, kv_heads, count);
        auto [key_cache, value_cache] = cache[i];
        const auto slot = [&](ggml_tensor* cache_tensor, int64_t from, int64_t n) {
          return ggml_view_3d(c, cache_tensor, head, kv_heads, n, cache_tensor->nb[1], cache_tensor->nb[2], from * cache_tensor->nb[2]);
        };
        auto* stored_k = ggml_cpy(c, k, slot(key_cache, past, count));
        auto* stored_v = ggml_cpy(c, v, slot(value_cache, past, count));
        // Views of the whole cache that depend on this step's writes.
        auto* keys = ggml_view_3d(c, stored_k, head, kv_heads, total, key_cache->nb[1], key_cache->nb[2], -past * int64_t(key_cache->nb[2]));
        auto* values = ggml_view_3d(c, stored_v, head, kv_heads, total, value_cache->nb[1], value_cache->nb[2], -past * int64_t(value_cache->nb[2]));
        auto* key_heads = ggml_cont(c, ggml_permute(c, keys, 0, 2, 1, 3));          // [head, total, kv_heads]
        auto* value_heads = ggml_cont(c, ggml_permute(c, values, 1, 2, 0, 3));      // [total, head, kv_heads]
        auto* query_heads = ggml_cont(c, ggml_permute(c, q, 0, 2, 1, 3));          // [head, count, heads]
        auto* score = ggml_mul_mat(c, key_heads, query_heads);                      // [total, count, heads]
        auto* probability = ggml_soft_max_ext(c, score, mask, 1.0f / std::sqrt(float(head)), 0.0f);
        auto* attention = ggml_mul_mat(c, value_heads, probability);               // [head, count, heads]
        attention = ggml_reshape_2d(c, ggml_cont(c, ggml_permute(c, attention, 0, 2, 1, 3)), head * heads, count);
        x = ggml_add(c, x, ggml_mul_mat(c, w.projection, attention));
        auto* m = norm(x, w.output_norm);
        x = ggml_add(c, x, ggml_mul_mat(c, w.down, ggml_mul(c, ggml_silu(c, ggml_mul_mat(c, w.gate, m)), ggml_mul_mat(c, w.up, m))));
      }
      auto* last = ggml_view_2d(c, x, width, 1, x->nb[1], (count - 1) * x->nb[1]);
      auto* output = ggml_mul_mat(c, output_head, norm(ggml_cont(c, last), final_norm));
      ggml_set_output(output);
      auto* graph = ggml_new_graph_custom(c, 16384, false);
      ggml_build_forward_expand(graph, output);
      auto storage = allocate(data.get(), backend);
      std::unique_ptr<ggml_gallocr, decltype(&ggml_gallocr_free)> workspace(
          ggml_gallocr_new(ggml_backend_get_default_buffer_type(backend)), &ggml_gallocr_free);
      if (!workspace || !ggml_gallocr_alloc_graph(workspace.get(), graph)) throw std::runtime_error("FLUX upsampler graph allocation failed");
      std::vector<float> rows(size_t(count) * width), cos_rows(size_t(count) * kRopeHalf), sin_rows(size_t(count) * kRopeHalf);
      const auto* table = reinterpret_cast<const ggml_bf16_t*>(embedding.data);
      for (int64_t row = 0; row < count; ++row) {
        if (step[row] < 0 || step[row] >= embedding.shape[1]) throw std::invalid_argument("FLUX upsampler token outside the vocabulary");
        ggml_bf16_to_fp32_row(table + size_t(step[row]) * width, rows.data() + row * width, width);
        for (int col = 0; col < kRopeHalf; ++col) {
          const float angle = float(past + row) / std::pow(shape.rope_theta, float(col) / kRopeHalf);
          cos_rows[row * kRopeHalf + col] = std::cos(angle);
          sin_rows[row * kRopeHalf + col] = std::sin(angle);
        }
      }
      ggml_backend_tensor_set(input, rows.data(), 0, ggml_nbytes(input));
      ggml_backend_tensor_set(cosines, cos_rows.data(), 0, ggml_nbytes(cosines));
      ggml_backend_tensor_set(sines, sin_rows.data(), 0, ggml_nbytes(sines));
      if (mask) {
        std::vector<float> triangle(size_t(total) * count, 0.0f);
        for (int64_t row = 0; row < count; ++row)
          std::fill(triangle.begin() + row * total + past + row + 1, triangle.begin() + (row + 1) * total,
                    -std::numeric_limits<float>::infinity());
        ggml_backend_tensor_set(mask, triangle.data(), 0, ggml_nbytes(mask));
      }
      if (ggml_backend_graph_compute(backend, graph) != GGML_STATUS_SUCCESS) throw std::runtime_error("FLUX upsampler step failed");
      ggml_backend_tensor_get(output, logits.data(), 0, ggml_nbytes(output));
      for (size_t token = 0; token < seen.size(); ++token)
        if (seen[token]) logits[token] -= presence_penalty;  // vLLM presence penalty: once per token already generated
      const auto next = int32_t(std::max_element(logits.begin(), logits.end()) - logits.begin());
      past = total;
      if (next == kEnd || next == kText) break;
      seen[size_t(next)] = true;
      generated.push_back(next);
      step = {next};
    }
    return tokenizer->decode(generated);
  }
};

FluxImage3Text::FluxImage3Text(const std::filesystem::path& checkpoint, ggml_backend* backend, bool float32,
                                   ggml_backend* stream_device, bool float32_compute, bool pin_weights, bool q8, bool upsampler,
                                   FluxImage3TextShape shape)
    : model_(std::make_unique<Model>(checkpoint, backend, float32, stream_device, float32_compute, pin_weights, q8, upsampler,
                                     std::move(shape))) {}

FluxImage3Text::~FluxImage3Text() = default;

std::shared_ptr<const QwenImageTokenizer> FluxImage3Text::read_tokenizer(const std::filesystem::path& checkpoint) {
  return std::make_shared<QwenImageTokenizer>(gguf(checkpoint) ? checkpoint : checkpoint / "tokenizer.json");
}

std::string FluxImage3Text::upsample(std::string_view system, std::string_view user, int max_new_tokens,
                                     float presence_penalty, const std::function<void()>& check_cancel) const {
  return model_->generate(system, user, max_new_tokens, presence_penalty, check_cancel);
}

FluxImage3Prompt FluxImage3Text::encode(std::string_view prompt, const std::function<void()>& check_cancel,
                                        size_t max_tokens, bool generation_prompt) const {
  return model_->encode(prompt, check_cancel, max_tokens, generation_prompt);
}

ggml_backend* FluxImage3Text::copy_queue() const { return model_->uploader.get(); }

}  // namespace vc::media

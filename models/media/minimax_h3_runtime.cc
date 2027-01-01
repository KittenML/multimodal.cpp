#include "minimax_h3_runtime.h"

#include "../whisper/ggml/context_memory.h"
#include "fast_f16_sums.h"
#include "gpu_block.h"
#include "gpu_scratch.h"
#include "graph_cancellation.h"
#include "json_lite.h"
#include "minimax_h3_conditioner.h"
#include "minimax_h3_image.h"
#include "minimax_h3_vae.h"
#include "minimax_h3_vision.h"
#include "minimax_h3_weights.h"
#include "nvml_memory.h"
#include "registered_memory.h"
#include "weight_ring.h"

#include <ggml-alloc.h>
#include <ggml-backend.h>
#include "ggml_cpu_backend.h"
#include "vc/portable_random.h"

#include <algorithm>
#include <array>
#include <atomic>
#include <cmath>
#include <cstdio>
#include <fstream>
#include <iterator>
#include <list>
#include <memory>
#include <mutex>
#include <limits>
#include <random>
#include <set>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace vc::media {
namespace {

constexpr size_t kTextWidth = 5120;
constexpr size_t kHiddenWidth = 5376;
constexpr size_t kTimeWidth = 2688;
constexpr size_t kChannels = 24;
constexpr size_t kPatchSize = kChannels * 4;
constexpr size_t kCompression = 16;
constexpr size_t kTile = 256 / kCompression;
constexpr size_t kMinOverlap = 64 / kCompression;
constexpr size_t kLayerCount = 50;
constexpr size_t kSteps = 6;
constexpr size_t kVaeLayers = 24;

using Context = std::unique_ptr<ggml_context, decltype(&ggml_free)>;
using Buffer = std::unique_ptr<ggml_backend_buffer, decltype(&ggml_backend_buffer_free)>;
using Workspace = std::unique_ptr<ggml_gallocr, decltype(&ggml_gallocr_free)>;

void check_cancelled(const std::atomic_bool& cancelled) {
  if (cancelled.load(std::memory_order_relaxed)) throw std::runtime_error("MiniMax-H3 generation was cancelled");
}

Context make_context(size_t bytes) {
  Context context(ggml_init({bytes, nullptr, true}), ggml_free);
  if (!context) throw std::runtime_error("could not allocate MiniMax-H3 GGML context");
  return context;
}

// Host (CPU) graphs point weight tensors at a NUMA-local copy made once (MiniMaxH3Weights::local) instead of copying
// every layer on every step (~66 GB per denoising step). Device graphs still upload (stream) as before.
void place(const MiniMaxH3Weights& model, ggml_tensor* tensor, const MiniMaxH3Weight& source) {
  if (!tensor->buffer || !ggml_backend_buffer_is_host(tensor->buffer)) return model.upload(tensor, source);
  for (int dim = 0; dim < GGML_MAX_DIMS; ++dim) {
    if (source.shape[dim] != tensor->ne[dim]) throw std::runtime_error("MiniMax-H3 shape mismatch for " + std::string(tensor->name));
  }
  // A converted upload could land in a previously bound read-only mapping, so mixed dtypes per slot are refused.
  if (source.type != tensor->type) throw std::runtime_error("MiniMax-H3 CPU weights need one dtype per tensor slot: " + std::string(tensor->name));
  tensor->data = const_cast<uint8_t*>(model.local(source));
}

// A backend and what its graphs have made it allocate so far.
struct Device {
  explicit Device(ggml_backend_t handle) : backend(handle), scratch(handle) {}
  operator ggml_backend_t() const { return backend; }

  ggml_backend_t backend;
  mutable GpuScratch scratch;
};

class Graph {
 public:
  explicit Graph(const Device& backend)
      : backend_(backend), constants_(make_context(2 << 20)), operations_(make_context(8 << 20)),
        graph_(ggml_new_graph_custom(operations_.get(), 4096, false)), storage_(nullptr, ggml_backend_buffer_free),
        workspace_(ggml_gallocr_new(ggml_backend_get_default_buffer_type(backend)), ggml_gallocr_free) {
    if (!workspace_) throw std::runtime_error("could not create MiniMax-H3 graph allocator");
  }

  ggml_context* operations() const { return operations_.get(); }

  ggml_tensor* input(ggml_type type, int64_t width, int64_t rows = 1) {
    return ggml_new_tensor_2d(constants_.get(), type, width, rows);
  }

  ggml_tensor* rotary(int64_t width, int64_t rows) {
    return ggml_new_tensor_3d(constants_.get(), GGML_TYPE_F32, width, 1, rows);
  }

  ggml_tensor* image(ggml_type type, int64_t width, int64_t height, int64_t channels) {
    return ggml_new_tensor_3d(constants_.get(), type, width, height, channels);
  }

  ggml_tensor* weight(const MiniMaxH3Weights& model, const std::string& name) {
    const auto& source = model.at(name);
    auto* tensor = model.tensor(constants_.get(), name, source.type);
    initial_.push_back({tensor, &source, &model});
    return tensor;
  }

  void prepare(std::initializer_list<ggml_tensor*> outputs, bool load_weights = true) {
    for (auto* value : outputs) {
      ggml_set_output(value);
      ggml_build_forward_expand(graph_, value);
    }
    storage_.reset(ggml_backend_alloc_ctx_tensors(constants_.get(), backend_));
    if (!storage_ || !ggml_gallocr_alloc_graph(workspace_.get(), graph_))
      throw OutOfDeviceMemory("could not allocate MiniMax-H3 tensors on the requested device");
    require_scratch();
    if (load_weights) {
      for (const auto& spec : initial_) place(*spec.model, spec.tensor, *spec.source);
    }
  }

  // GGML ends the process when an operation finds no room for its scratch.
  void require_scratch() const {
    if (!backend_.scratch.fits(graph_)) throw OutOfDeviceMemory("no room for MiniMax-H3 scratch memory on the requested device");
  }

  void run() const {
    submit();
    ggml_backend_synchronize(backend_);
  }

  // Queues the graph on the device without waiting for it.
  void submit() const {
    // place() rebinds host weight tensors after allocation; views of them (reshape, permute, view) still hold the
    // address they got at allocation, so point every view at its source again (view_src is always the root tensor).
    if (is_cpu_backend(backend_)) {
      for (int i = 0; i < ggml_graph_n_nodes(graph_); ++i) {
        auto* node = ggml_graph_node(graph_, i);
        if (node->view_src) node->data = static_cast<char*>(node->view_src->data) + node->view_offs;
      }
    }
    if (ggml_backend_graph_compute_async(backend_, graph_) != GGML_STATUS_SUCCESS)
      throw std::runtime_error("MiniMax-H3 graph execution failed");
    if (!ran_) backend_.scratch.ran(graph_);
    ran_ = true;
  }

 private:
  struct InitialWeight {
    ggml_tensor* tensor;
    const MiniMaxH3Weight* source;
    const MiniMaxH3Weights* model;
  };

  const Device& backend_;
  Context constants_;
  Context operations_;
  ggml_cgraph* graph_;
  Buffer storage_;
  Workspace workspace_;
  std::vector<InitialWeight> initial_;
  mutable bool ran_ = false;
};

template<class T>
void set_tensor(ggml_tensor* tensor, std::span<const T> values) {
  if (ggml_nbytes(tensor) != values.size_bytes()) throw std::runtime_error("invalid MiniMax-H3 input tensor length");
  ggml_backend_tensor_set(tensor, values.data(), 0, values.size_bytes());
}

std::vector<float> read_tensor(ggml_tensor* tensor) {
  if (tensor->type != GGML_TYPE_F32) throw std::runtime_error("expected FP32 MiniMax-H3 output");
  std::vector<float> values(ggml_nelements(tensor));
  ggml_backend_tensor_get(tensor, values.data(), 0, ggml_nbytes(tensor));
  return values;
}

MiniMaxH3ImageLinearWeights linear(Graph& graph, const MiniMaxH3Weights& model, const std::string& name) {
  return {graph.weight(model, name + ".weight"), graph.weight(model, name + ".bias")};
}

constexpr std::array kConditionerKeys{
    "input_layernorm.weight", "self_attn.q_proj.weight", "self_attn.k_proj.weight", "self_attn.v_proj.weight",
    "self_attn.q_norm.weight", "self_attn.k_norm.weight", "self_attn.o_proj.weight", "post_attention_layernorm.weight",
    "mlp.gate_proj.weight", "mlp.up_proj.weight", "mlp.down_proj.weight"};
constexpr std::array kImageKeys{
    "norm1.weight", "attn.to_q.weight", "attn.to_k.weight", "attn.to_v.weight", "attn.norm_q.weight",
    "attn.norm_k.weight", "attn.to_out.0.weight", "norm2.weight", "ff.net.0.proj.weight", "ff.net.2.weight"};
const std::string kImagePrefix = "transformer_blocks.";
constexpr const char* kModulationKey = ".adaln_proj.linear";

template<size_t N>
std::array<ggml_tensor*, N> load_layout(Graph& graph, const MiniMaxH3Weights& model,
                                       const std::array<const char*, N>& names, const std::string& prefix) {
  std::array<ggml_tensor*, N> dest{};
  for (size_t part = 0; part < N; ++part) dest[part] = graph.weight(model, prefix + names[part]);
  return dest;
}

template<size_t N>
void load_layer(const MiniMaxH3Weights& model, const std::array<const char*, N>& names,
                const std::string& prefix, const std::array<ggml_tensor*, N>& dest) {
  for (size_t part = 0; part < N; ++part) place(model, dest[part], model.at(prefix + names[part]));
}

struct BackendFree { void operator()(ggml_backend_t backend) const { ggml_backend_free(backend); } };
struct EventFree { void operator()(ggml_backend_event_t event) const { ggml_backend_event_free(event); } };
using Event = std::unique_ptr<ggml_backend_event, EventFree>;

// Room on the device for the weights of one layer.
template<size_t N>
struct LayerPlace {
  Context context{nullptr, ggml_free};
  Buffer storage{nullptr, ggml_backend_buffer_free};
  std::array<ggml_tensor*, N> tensors{};

  bool allocate(ggml_backend_t backend, const MiniMaxH3Weights& model, const std::array<const char*, N>& names,
                const std::string& prefix, bool packed = false) {
    context = make_context(N * ggml_tensor_overhead());
    for (size_t part = 0; part < N; ++part) {
      const auto weight = packed ? MiniMaxH3Weights::packed(model.at(prefix + names[part])) : model.at(prefix + names[part]);
      tensors[part] = ggml_new_tensor(context.get(), weight.type, weight.dimensions, weight.shape.data());
      ggml_set_name(tensors[part], (prefix + names[part]).c_str());
    }
    storage.reset(ggml_backend_alloc_ctx_tensors(context.get(), backend));
    return storage != nullptr;
  }
};

// Weight tensors of a graph that computes every layer. Point them at the place of a layer before the graph runs.
template<size_t N>
struct LayerTensors {
  Context context{nullptr, ggml_free};
  std::array<ggml_tensor*, N> tensors{};

  void create(const LayerPlace<N>& like) {
    context = make_context(N * ggml_tensor_overhead());
    for (size_t part = 0; part < N; ++part) tensors[part] = ggml_dup_tensor(context.get(), like.tensors[part]);
    point_at(like);
  }
  void point_at(const LayerPlace<N>& place) const {
    for (size_t part = 0; part < N; ++part) {
      tensors[part]->data = place.tensors[part]->data;
      tensors[part]->buffer = place.tensors[part]->buffer;
    }
  }
};

using ImageLayer = std::array<ggml_tensor*, kImageKeys.size()>;

template<size_t N>
size_t layer_bytes(const MiniMaxH3Weights& model, const std::array<const char*, N>& names, const std::string& prefix, bool packed = false) {
  size_t bytes = 0;
  for (const auto* name : names) bytes += (packed ? MiniMaxH3Weights::packed(model.at(prefix + name)) : model.at(prefix + name)).bytes;
  return bytes;
}

// Free memory of the device with other programs counted, which under WSL only the driver's own library knows.
void device_memory(ggml_backend_t backend, size_t& free, size_t& total) {
  auto* device = ggml_backend_get_device(backend);
  ggml_backend_dev_props properties;
  ggml_backend_dev_get_props(device, &properties);
  ggml_backend_dev_memory(device, &free, &total);
  if (is_cuda(device)) free = std::min(free, nvml_free_memory(properties.device_id));
}

// The order in which layers become resident. Steps of the golden ratio spread any number of them evenly, and one more or
// one less leaves the others where they are.
size_t rank(size_t layer) {
  static const auto ranks = [] {
    const auto position = [](size_t index) { return std::fmod(double(index) * 0.6180339887498949, 1.0); };
    std::array<size_t, kLayerCount> result{};
    for (size_t index = 0; index < kLayerCount; ++index)
      for (size_t other = 0; other < kLayerCount; ++other) result[index] += position(other) < position(index);
    return result;
  }();
  return ranks[layer];
}

MiniMaxH3ImageBlockWeights image_block(const ImageLayer& w) {
  return {w[0], w[1], w[2], w[3], w[4], w[5], w[6], w[7], w[8], w[9]};
}

GpuBlock gpu_block(const ImageLayer& w) {
  return {w[0], w[1], w[2], w[3], w[4], w[5], w[6], w[7], w[8], w[9]};
}

// The modulation of every block at every sampling step, computed once. It depends on the fixed schedule and on whether
// there are reference rows (their timestep is a second one), not on the request.
class ModulationTable {
 public:
  ModulationTable(const Device& backend, const MiniMaxH3Weights& model, WeightRing* ring, bool bf16_activations) {
    Graph time(backend), modulation(backend);
    const auto input = linear(time, model, "time_embedder.linear_1");
    const auto output = linear(time, model, "time_embedder.linear_2");
    const std::string first = kImagePrefix + "0" + kModulationKey;
    const MiniMaxH3ImageLinearWeights weights{modulation.weight(model, first + ".weight"), modulation.weight(model, first + ".bias")};
    struct Case {
      ggml_tensor *timesteps, *embedding, *input, *output;
    };
    std::array<Case, 2> cases;
    for (size_t references = 0; references < cases.size(); ++references) {
      auto& entry = cases[references];
      const int64_t times = references ? 2 : 1;
      entry.timesteps = time.input(GGML_TYPE_F32, times);
      entry.embedding = minimax_h3_image_time(time.operations(), entry.timesteps, input, output);
      entry.input = modulation.input(GGML_TYPE_F32, kTimeWidth, times);
      entry.output = minimax_h3_image_modulation(modulation.operations(), entry.input, weights, bf16_activations);
    }
    time.prepare({cases[0].embedding, cases[1].embedding});
    modulation.prepare({cases[0].output, cases[1].output}, false);
    type_ = cases[0].output->type;

    std::array<std::array<std::vector<float>, 2>, kSteps> embeddings;
    for (size_t step = 0; step < kSteps; ++step) {
      for (size_t references = 0; references < cases.size(); ++references) {
        MiniMaxH3ImageLayout layout;
        layout.reference_rows = references;
        set_tensor<float>(cases[references].timesteps, minimax_h3_image_step(layout, step).timesteps);
      }
      time.run();
      for (size_t references = 0; references < cases.size(); ++references)
        embeddings[step][references] = read_tensor(cases[references].embedding);
    }
    const auto compute = [&](size_t layer) {
      for (size_t step = 0; step < kSteps; ++step) {
        for (size_t references = 0; references < cases.size(); ++references)
          set_tensor<float>(cases[references].input, embeddings[step][references]);
        modulation.run();
        for (size_t references = 0; references < cases.size(); ++references) {
          const size_t bytes = ggml_nbytes(cases[references].output);
          values_[references].resize(bytes * kSteps * kLayerCount);
          ggml_backend_tensor_get(cases[references].output, values_[references].data() + (step * kLayerCount + layer) * bytes, 0, bytes);
        }
      }
    };
    const auto sources = [&](size_t layer) {
      const auto name = kImagePrefix + std::to_string(layer) + kModulationKey;
      return std::array{std::pair{weights.weight, &model.at(name + ".weight")}, std::pair{weights.bias, &model.at(name + ".bias")}};
    };
    std::vector<std::vector<WeightRing::Copy>> copies(kLayerCount);
    for (size_t layer = 0; layer < kLayerCount; ++layer) {
      for (const auto& [tensor, source] : sources(layer)) {
        if (source->type != tensor->type || source->bytes != ggml_nbytes(tensor)) ring = nullptr;  // needs a conversion
        copies[layer].push_back({tensor, source->data});
      }
    }
    if (ring) {
      ring->run(copies, [](size_t) {}, [&](size_t layer) {
        ggml_backend_synchronize(ring->queue());
        compute(layer);
        for (const auto& [tensor, source] : sources(layer)) model.release(*source);  // not needed again
      });
      return;
    }
    for (size_t layer = 0; layer < kLayerCount; ++layer) {
      for (const auto& [tensor, source] : sources(layer)) {
        model.upload(tensor, *source);
        model.release(*source);
      }
      compute(layer);
    }
  }

  ggml_type type() const { return type_; }
  // Every step and layer of a request, without or with references.
  std::span<const uint8_t> values(bool references) const { return values_[references]; }

 private:
  ggml_type type_;
  std::array<std::vector<uint8_t>, 2> values_;
};

// The table of one request on the device. A small upload for each layer would wait behind the uploads of whole layers.
class RequestModulation {
 public:
  RequestModulation(ggml_backend_t backend, std::span<const uint8_t> values, ggml_type type, int64_t rows)
      : context_(make_context(2 * ggml_tensor_overhead())) {
    table_ = ggml_new_tensor_3d(context_.get(), type, 6 * kHiddenWidth, rows, kSteps * kLayerCount);
    entry_ = ggml_view_2d(context_.get(), table_, table_->ne[0], rows, table_->nb[1], 0);
    storage_.reset(ggml_backend_alloc_ctx_tensors(context_.get(), backend));
    if (!storage_ || values.size() != ggml_nbytes(table_))
      throw OutOfDeviceMemory("could not allocate the MiniMax-H3 modulation on the requested device");
    ggml_backend_tensor_set(table_, values.data(), 0, values.size());
  }

  ggml_tensor* select(size_t step, size_t layer) const {
    entry_->view_offs = (step * kLayerCount + layer) * table_->nb[2];
    entry_->data = static_cast<char*>(table_->data) + entry_->view_offs;
    return entry_;
  }

 private:
  Context context_;
  Buffer storage_{nullptr, ggml_backend_buffer_free};
  ggml_tensor* table_ = nullptr;
  ggml_tensor* entry_ = nullptr;
};

// The blocks' weights on a device with its own memory. Resident layers are uploaded while the first step runs and stay; the
// others take turns in two places, so that the next one crosses the bus while the block computes with the current one.
// Resident layers are spread over the model: each gives the bus one more block of time for the next upload.
class DenoisingLayers {
 public:
  // pack: BF16 matrices take 13 bits a value on the card, on the bus and in page-locked memory, where the kernels can read that.
  // A layer takes a fifth less room and time on the bus. Its block computes 6 to 9 % longer on an RTX 5090 and 4 % shorter on
  // an RTX 4090.
  DenoisingLayers(const Device& backend, const MiniMaxH3Weights& model, WeightRing* ring, bool fused, bool pack)
      : compute_(backend), model_(model), ring_(ring) {
    auto* device = ggml_backend_get_device(backend);
    const auto type = model.at(kImagePrefix + "0.attn.to_q.weight").type;
    if (fused && (type == GGML_TYPE_Q8_0 || type == GGML_TYPE_BF16 || type == GGML_TYPE_F16)) kernels_ = gpu_block_functions(backend);
    // Those uploads release mapped pages when they finish.
    if (const Event event(model.release_after_upload() ? nullptr : ggml_backend_event_new(device)); event)
      copy_.reset(ggml_backend_dev_init(device, nullptr));
    packable_ = kernels_ && type == GGML_TYPE_BF16 && ring_ && copy_;
    packed_ = pack && packable_;
    layer_bytes_ = media::layer_bytes(model, kImageKeys, kImagePrefix + "0.", packed_);
  }
  ~DenoisingLayers() {
    if (uploading_) ggml_backend_synchronize(copy_.get());  // no upload may outlive its place
  }
  DenoisingLayers(const DenoisingLayers&) = delete;
  DenoisingLayers& operator=(const DenoisingLayers&) = delete;

  // Starts a request: tensors for its graph, which use() points at a layer.
  const ImageLayer& start() {
    for (auto& place : streamed_) {
      while (!allocate(place)) {
        if (resident_.empty()) throw OutOfDeviceMemory("could not allocate MiniMax-H3 denoising layers on the requested device");
        resident_.pop_back();
      }
    }
    // The first upload creates the queue, and GGML ends the process when a full card has no memory for it.
    if (copy_ && !uploading_ && !(uploading_ = create_queue(copy_.get())))
      throw OutOfDeviceMemory("the GPU has no memory left to stream weights");
    graph_.create(streamed_[0]);
    return graph_.tensors;
  }

  // Ends a request. The kept layers stay on the device for the next one.
  void finish() {
    if (uploading_) ggml_backend_synchronize(copy_.get());  // no upload may outlive its place
    for (auto& place : streamed_) place = {};
  }

  // The kernels that compute a whole block, or null: then a graph does.
  const GpuBlockFunctions* kernels() const { return kernels_; }
  bool packable() const { return packable_; }
  bool packed() const { return packed_; }
  size_t layer_bytes() const { return layer_bytes_; }
  // What the number of kept layers is counted with. Without a budget it is the size in the file: as many layers stay as without
  // packing, and the memory that packing saves stays free.
  size_t counted_bytes(int64_t budget_mib) const { return budget_mib > 0 ? layer_bytes_ : media::layer_bytes(model_, kImageKeys, kImagePrefix + "0."); }
  size_t kept_bytes() const { return resident_.size() * layer_bytes_; }

  // Keeps `count` layers, or with `fewer` as many of them as the device has room for.
  void keep(size_t count, bool fewer) {
    count = std::min(count, kLayerCount - streamed_.size());  // the last two stay in the places of the streamed ones
    while (resident_.size() > count) resident_.pop_back();
    while (resident_.size() < count) {
      Place place;
      if (!allocate(place)) {
        if (fewer) break;
        resident_.clear();
        throw OutOfDeviceMemory("could not allocate resident MiniMax-H3 denoising layers");
      }
      resident_.push_back(std::move(place));
    }
  }

  // Gives up kept layers until the device has `bytes` free, within the budget if there is one. Not while a request uses them.
  void make_room(size_t bytes, int64_t budget_mib) {
    for (size_t free = 0, total = 0; !resident_.empty(); resident_.pop_back()) {
      device_memory(compute_, free, total);
      const size_t used = total - free;
      if (free >= bytes && (budget_mib <= 0 || used + bytes <= size_t(budget_mib) << 20)) return;
    }
  }

  // Makes `layer` the one the next graph run computes with. The previous graph run must have finished. The block kernels
  // need `scratch` to change new weights.
  void use(size_t layer, const ggml_tensor* scratch) {
    if (kernels_ && !launched_ && !(launched_ = compute_.scratch.fits_kernels()))
      throw OutOfDeviceMemory("no room for the MiniMax-H3 kernels on the requested device");
    auto& place = place_of(layer, kLayerCount);
    load(place, layer);
    if (copy_) ggml_backend_event_wait(compute_, place.uploaded.get());
    if (kernels_ && std::exchange(place.fresh, false))
      for (const auto* tensor : place.tensors)
        if (tensor->ne[1] > 1) kernels_->weights(compute_, tensor, scratch);
    graph_.point_at(place);
  }

  // Uploads the next of the `remaining` layers of the request while the device computes with `layer`.
  void upload_after(size_t layer, size_t remaining) {
    if (!copy_) return;  // nothing to gain from an upload that runs before the block instead of beside it
    size_t other = is_resident(layer) ? kLayerCount : layer;  // the streamed layer that must keep its place
    for (size_t ahead = 1, streamed = other == layer; ahead <= std::min(remaining, kLayerCount - 1) && streamed < streamed_.size(); ++ahead) {
      const size_t next = (layer + ahead) % kLayerCount;
      if (load(place_of(next, other), next)) return;
      if (!is_resident(next)) other = next, ++streamed;
    }
  }

 private:
  struct Place : LayerPlace<kImageKeys.size()> {
    Event uploaded;
    size_t layer = kLayerCount;  // none
    bool fresh = false;          // as in the file, not yet changed for the block kernels
  };

  bool allocate(Place& place) const {
    const bool allocated = place.LayerPlace::allocate(compute_, model_, kImageKeys, kImagePrefix + "0.", packed_);
    if (copy_) place.uploaded.reset(ggml_backend_event_new(ggml_backend_get_device(compute_)));
    return allocated && (!copy_ || place.uploaded);
  }

  bool is_resident(size_t layer) const { return rank(layer) < resident_.size(); }

  // Where `layer` is or, for a streamed one that is nowhere yet, the place that does not hold `other`.
  Place& place_of(size_t layer, size_t other) {
    if (is_resident(layer)) return resident_[rank(layer)];
    for (auto& place : streamed_)
      if (place.layer == layer) return place;
    return streamed_[streamed_[0].layer == other];
  }

  // True when this thread has copied the layer from the file. The other uploads have only been queued.
  bool load(Place& place, size_t layer) const {
    if (place.layer == layer) return false;
    place.layer = kLayerCount;  // until every part is there or on its way
    const std::string prefix = kImagePrefix + std::to_string(layer) + ".";
    const bool copies = copy_ && ring_ && model_.mapped(model_.at(prefix + kImageKeys[0]));
    if (copies) {
      std::vector<WeightRing::Copy> parts;
      std::vector<const MiniMaxH3Weight*> sources;
      for (size_t part = 0; part < place.tensors.size(); ++part) {
        sources.push_back(&model_.at(prefix + kImageKeys[part]));
        const auto form = packed_ ? MiniMaxH3Weights::packed(*sources.back()) : *sources.back();
        if (form.type != place.tensors[part]->type || form.bytes != ggml_nbytes(place.tensors[part]))
          throw std::runtime_error("MiniMax-H3 denoising layers differ in type or size: " + prefix + kImageKeys[part]);
        parts.push_back({place.tensors[part], sources.back()->data});
        model_.read_ahead(*sources.back());
      }
      std::atomic<Packing> packing{Packing::done};
      ring_->run(std::span(&parts, 1), [](size_t) {}, [](size_t) {}, {}, model_.reader(sources), 1,
                 packed_ ? model_.packer(sources, packing) : WeightRing::Read{});
      if (packing != Packing::done) {
        ggml_backend_synchronize(ring_->queue());  // no upload may outlive its place
        if (packing == Packing::unread) throw std::runtime_error("could not read MiniMax-H3 weights " + prefix + "*");
        throw CannotPack(prefix + "* has a value of 8192 or more");
      }
      ggml_backend_event_record(place.uploaded.get(), ring_->queue());
      place.layer = layer;
      place.fresh = true;
      return true;
    }
    for (size_t part = 0; part < place.tensors.size(); ++part) {
      const auto& source = model_.at(prefix + kImageKeys[part]);
      auto* tensor = place.tensors[part];
      if (copy_ && source.type == tensor->type && source.bytes == ggml_nbytes(tensor))
        ggml_backend_tensor_set_async(copy_.get(), tensor, source.data, 0, source.bytes);
      else
        model_.upload(tensor, source);  // converts
    }
    if (copy_) ggml_backend_event_record(place.uploaded.get(), copy_.get());
    place.layer = layer;
    place.fresh = true;
    return false;
  }

  const Device& compute_;
  const MiniMaxH3Weights& model_;
  WeightRing* ring_;  // for layers that are not in page-locked memory; or null
  size_t layer_bytes_;
  bool packable_ = false, packed_ = false;
  const GpuBlockFunctions* kernels_ = nullptr;
  bool launched_ = false;  // kernels_ have run before
  std::array<Place, 2> streamed_;
  std::vector<Place> resident_;
  LayerTensors<kImageKeys.size()> graph_;
  std::unique_ptr<ggml_backend, BackendFree> copy_;  // a second queue of the device; destroyed before the places
  bool uploading_ = false;                           // copy_'s queue exists
};

std::span<const float> embedding_row(const MiniMaxH3Weight& embedding, int32_t token, std::span<float> result) {
  if (embedding.type != GGML_TYPE_BF16 || embedding.shape[0] != int64_t(result.size()) ||
      token < 0 || token >= embedding.shape[1])
    throw std::invalid_argument("MiniMax-H3 token ID or embedding shape is invalid");
  const auto* rows = reinterpret_cast<const ggml_bf16_t*>(embedding.data);
  ggml_bf16_to_fp32_row(rows + size_t(token) * result.size(), result.data(), result.size());
  return result;
}

struct ReferenceEmbeddings {
  size_t height;
  size_t width;
  size_t offset;
  std::vector<float> vision;
  std::array<std::vector<float>, 3> deepstack;
};

ReferenceEmbeddings encode_vision(const Device& backend, const MiniMaxH3Weights& model,
                                  const MiniMaxH3ImageReference& reference) {
  constexpr size_t hidden = 1152;
  constexpr size_t patch_size = 3 * 2 * 16 * 16;
  constexpr size_t table_size = 48;
  const auto height = reference.vision_height;
  const auto width = reference.vision_width;
  if (height < 2 || width < 2 || height % 2 || width % 2 || height * width * patch_size != reference.vision_patches.size())
    throw std::invalid_argument("invalid MiniMax-H3 vision input grid");
  const size_t count = height * width;
  Graph graph(backend);
  auto* patches = graph.input(GGML_TYPE_F32, patch_size, count);
  auto* position = graph.input(GGML_TYPE_F32, hidden, count);
  auto* cosine = graph.rotary(36, count);
  auto* sine = graph.rotary(36, count);
  const auto result = minimax_h3_vision(graph.operations(), patches, position, cosine, sine,
      [&](const std::string& key) { return graph.weight(model, key); });
  graph.prepare({result.embedded, result.deepstack[0], result.deepstack[1], result.deepstack[2]});
  set_tensor<float>(patches, reference.vision_patches);

  std::vector<float> positional(hidden * count), cos_values(36 * count), sin_values(36 * count);
  const auto& table = model.at("model.visual.pos_embed.weight");
  std::array<float, hidden> tile_pos{};
  for (size_t row = 0; row < count; ++row) {
    const size_t group = row / 4;
    const size_t y = (group / (width / 2)) * 2 + (row % 4) / 2;
    const size_t x = (group % (width / 2)) * 2 + row % 2;
    const float interp_y = float(y) * float(table_size - 1) / float(height - 1);
    const float interp_x = float(x) * float(table_size - 1) / float(width - 1);
    const auto lo_y = size_t(interp_y);
    const auto lo_x = size_t(interp_x);
    const auto hi_y = std::min(lo_y + 1, table_size - 1);
    const auto hi_x = std::min(lo_x + 1, table_size - 1);
    const float fy = interp_y - float(lo_y);
    const float fx = interp_x - float(lo_x);
    const std::array source_rows{lo_y * table_size + lo_x, lo_y * table_size + hi_x,
                                 hi_y * table_size + lo_x, hi_y * table_size + hi_x};
    const std::array fractions{(1 - fy) * (1 - fx), (1 - fy) * fx, fy * (1 - fx), fy * fx};
    for (size_t corner = 0; corner < 4; ++corner) {
      embedding_row(table, source_rows[corner], tile_pos);
      for (size_t i = 0; i < hidden; ++i) positional[row * hidden + i] += tile_pos[i] * fractions[corner];
    }
    for (size_t d = 0; d < 18; ++d) {
      const float scale = std::pow(10000.0f, float(d) / 18.0f);
      cos_values[row * 36 + d] = std::cos(float(y) / scale);
      sin_values[row * 36 + d] = std::sin(float(y) / scale);
      cos_values[row * 36 + 18 + d] = std::cos(float(x) / scale);
      sin_values[row * 36 + 18 + d] = std::sin(float(x) / scale);
    }
  }
  set_tensor<float>(position, positional);
  set_tensor<float>(cosine, cos_values);
  set_tensor<float>(sine, sin_values);
  graph.run();
  return {height / 2, width / 2, reference.prompt_offset, read_tensor(result.embedded),
          {read_tensor(result.deepstack[0]), read_tensor(result.deepstack[1]), read_tensor(result.deepstack[2])}};
}

const std::string kTextPrefix = "model.language_model.layers.";

// Room for a text layer: one that stays on the device, or one of two that the others share.
struct TextPlace : LayerPlace<kConditionerKeys.size()> {
  Event loaded, computed;
  bool filled = false;

  bool allocate(ggml_backend_t backend, const MiniMaxH3Weights& model) {
    loaded.reset(ggml_backend_event_new(ggml_backend_get_device(backend)));
    computed.reset(ggml_backend_event_new(ggml_backend_get_device(backend)));
    return LayerPlace::allocate(backend, model, kConditionerKeys, kTextPrefix + "0.") && loaded && computed;
  }
};

// `kept`: the layers that stay on the device, in the order of their rank. Only with a ring.
std::vector<float> encode_text(const Device& backend, const MiniMaxH3Weights& model,
                               std::span<const int32_t> tokens, std::span<const ReferenceEmbeddings> references,
                               WeightRing* ring, std::span<TextPlace> kept, const std::atomic_bool& cancelled) {
  Graph graph(backend);
  const auto rows = tokens.size();
  auto* state = graph.input(GGML_TYPE_F32, kTextWidth, rows);
  auto* cosine = graph.rotary(64, rows);
  auto* sine = graph.rotary(64, rows);
  auto* mask = graph.input(GGML_TYPE_F32, rows, rows);
  const auto layer_prefix = [&](size_t layer) { return kTextPrefix + std::to_string(layer) + "."; };
  // With a ring, layers take turns in two places: one computes while the next is read from the mapped file and uploaded.
  std::array<TextPlace, 2> places;
  LayerTensors<kConditionerKeys.size()> streamed;
  if (ring) {
    for (auto& place : places)
      if (!place.allocate(backend, model)) throw OutOfDeviceMemory("could not allocate MiniMax-H3 text layers on the requested device");
    streamed.create(places[0]);
  }
  const auto w = ring ? streamed.tensors : load_layout(graph, model, kConditionerKeys, layer_prefix(0));
  auto* output = minimax_h3_conditioner_layer(graph.operations(), state, cosine, sine, mask,
      {w[0], w[1], w[2], w[3], w[4], w[5], w[6], w[7], w[8], w[9], w[10]});
  graph.prepare({output}, false);

  std::vector<float> embeddings(rows * kTextWidth);
  const auto& embedding = model.at("model.language_model.embed_tokens.weight");
  for (size_t row = 0; row < rows; ++row)
    embedding_row(embedding, tokens[row], std::span(embeddings).subspan(row * kTextWidth, kTextWidth));
  std::vector<std::array<size_t, 3>> positions(rows);
  size_t token_index = 0;
  size_t position_index = 0;
  const auto standard_positions = [&](size_t end) {
    while (token_index < end) {
      positions[token_index++] = {position_index, position_index, position_index};
      ++position_index;
    }
  };
  for (const auto& ref : references) {
    const size_t count = ref.height * ref.width;
    if (ref.offset < token_index || ref.offset > rows || count > rows - ref.offset)
      throw std::invalid_argument("invalid ordered MiniMax-H3 prompt offsets");
    standard_positions(ref.offset);
    for (size_t i = 0; i < count; ++i) {
      if (tokens[token_index] != 151655) throw std::invalid_argument("MiniMax-H3 prompt lacks a reference pad token");
      positions[token_index++] = {position_index, position_index + i / ref.width, position_index + i % ref.width};
    }
    position_index += std::max(ref.height, ref.width);
    std::copy(ref.vision.begin(), ref.vision.end(), embeddings.begin() + ref.offset * kTextWidth);
  }
  standard_positions(rows);
  set_tensor<float>(state, embeddings);
  std::vector<float> cos_values(rows * 64), sin_values(rows * 64), causal(rows * rows);
  for (size_t row = 0; row < rows; ++row) {
    for (size_t d = 0; d < 64; ++d) {
      const size_t axis = d < 60 ? d % 3 : 0;
      const float angle = float(positions[row][axis]) / std::pow(5000000.0f, float(d) / 64.0f);
      cos_values[row * 64 + d] = ggml_bf16_to_fp32(ggml_fp32_to_bf16(std::cos(angle)));
      sin_values[row * 64 + d] = ggml_bf16_to_fp32(ggml_fp32_to_bf16(std::sin(angle)));
    }
    std::fill_n(causal.data() + row * rows + row + 1, rows - row - 1, -std::numeric_limits<float>::infinity());
  }
  set_tensor<float>(cosine, cos_values);
  set_tensor<float>(sine, sin_values);
  set_tensor<float>(mask, causal);
  // Makes the output of `layer` the input of the next one, with the vision features of the first three layers.
  const auto advance = [&](size_t layer) {
    if (layer < 3 && !references.empty()) {
      ggml_backend_synchronize(backend);
      auto values = read_tensor(output);
      for (const auto& ref : references) {
        const auto& features = ref.deepstack[layer];
        for (size_t i = 0; i < features.size(); ++i) {
          float& value = values[ref.offset * kTextWidth + i];
          value = ggml_bf16_to_fp32(ggml_fp32_to_bf16(value + features[i]));
        }
      }
      set_tensor<float>(state, values);
    } else if (layer + 1 < kLayerCount) {
      ggml_backend_tensor_copy_async(backend, backend, output, state);
    }
  };
  if (!ring) {
    for (size_t layer = 0; layer < kLayerCount; ++layer) {
      check_cancelled(cancelled);
      load_layer(model, kConditionerKeys, layer_prefix(layer), w);
      graph.run();
      advance(layer);
    }
    ggml_backend_synchronize(backend);
    return read_tensor(output);
  }
  std::array<TextPlace*, kLayerCount> place_of;
  std::vector<size_t> uploads;  // layers
  std::vector<std::vector<WeightRing::Copy>> copies;
  std::vector<const MiniMaxH3Weight*> sources;
  for (size_t layer = 0, shared = 0; layer < kLayerCount; ++layer) {
    auto& place = rank(layer) < kept.size() ? kept[rank(layer)] : places[shared++ % 2];
    place_of[layer] = &place;
    if (place.filled) continue;
    uploads.push_back(layer);
    copies.emplace_back();
    for (size_t part = 0; part < kConditionerKeys.size(); ++part) {
      auto* target = place.tensors[part];
      const auto& source = model.at(layer_prefix(layer) + kConditionerKeys[part]);
      if (source.type != target->type || source.bytes != ggml_nbytes(target))
        throw std::runtime_error("MiniMax-H3 text layers differ in type or size: " + layer_prefix(layer) + kConditionerKeys[part]);
      copies.back().push_back({target, source.data});
      sources.push_back(&source);
    }
  }
  struct Drain {  // queued work must not outlive the tensors above, also when the request is cancelled
    ggml_backend_t backend;
    ~Drain() { ggml_backend_synchronize(backend); }
  } const drain{backend};
  // Computes `first` and the layers after it that are on the device already.
  const auto compute = [&](size_t first, size_t end) {
    for (size_t layer = first; layer < end; ++layer) {
      streamed.point_at(*place_of[layer]);
      graph.submit();
      advance(layer);
      ggml_backend_event_record(place_of[layer]->computed.get(), backend);
    }
  };
  const auto upload = [&](size_t index) { return index < uploads.size() ? uploads[index] : kLayerCount; };
  compute(0, upload(0));
  ring->run(copies, [&](size_t index) {
    check_cancelled(cancelled);
    for (size_t next = index ? index + 2 : 0; next < std::min(index + 3, uploads.size()); ++next)
      for (const auto* key : kConditionerKeys) model.read_ahead(model.at(layer_prefix(uploads[next]) + key));
    ggml_backend_event_wait(ring->queue(), place_of[uploads[index]]->computed.get());  // the layer before it in this place
  }, [&](size_t index) {
    auto& place = *place_of[uploads[index]];
    ggml_backend_event_record(place.loaded.get(), ring->queue());
    ggml_backend_event_wait(backend, place.loaded.get());
    place.filled = &place != &places[0] && &place != &places[1];
    compute(uploads[index], upload(index + 1));
    if (model.release_after_upload())
      for (const auto* key : kConditionerKeys) model.release(model.at(layer_prefix(uploads[index]) + key));
  }, {}, model.release_after_upload() ? WeightRing::Read{} : model.reader(sources), 1.3);
  ggml_backend_synchronize(backend);
  return read_tensor(output);
}

// Offload: how many layers fit on the device beside `other` bytes, those that `kept_bytes` holds already included. Room = free
// device memory minus a reserve for the driver and later buffers, capped by an explicit budget (counted against everything
// else on the device).
size_t layers_that_fit(ggml_backend_t backend, size_t layer_bytes, size_t kept_bytes, int64_t budget_mib, size_t other = 0) {
  size_t free = 0, total = 0;
  device_memory(backend, free, total);
  free += kept_bytes;
  constexpr size_t kReserve = size_t(1) << 30;
  size_t room = free > kReserve ? free - kReserve : 0;
  if (budget_mib > 0) {
    const size_t budget = size_t(budget_mib) << 20, used = total - free;
    room = std::min(room, budget > used ? budget - used : size_t{});
  }
  return room > other ? std::min(kLayerCount, (room - other) / layer_bytes) : 0;
}

const std::array<std::string, 2> kRefiners{"token_refiner.refiner_blocks.0.", "token_refiner.refiner_blocks.1."};

// The prompt for the denoising blocks. Its weights, as large as two blocks, leave the device again: they are needed only here.
std::vector<float> refine_text(const Device& backend, const MiniMaxH3Weights& model, std::span<const float> text, size_t rows, bool fused_attention) {
  Graph graph(backend);
  auto* input = graph.input(GGML_TYPE_F32, kTextWidth, rows);
  const std::array refiners{image_block(load_layout(graph, model, kImageKeys, kRefiners[0])),
                            image_block(load_layout(graph, model, kImageKeys, kRefiners[1]))};
  auto* output = minimax_h3_image_text(graph.operations(), input,
      {linear(graph, model, "context_embedder"), refiners, graph.weight(model, "token_refiner.final_norm.weight")}, fused_attention);
  graph.prepare({output});
  set_tensor<float>(input, text);
  graph.run();
  return read_tensor(output);
}

void diffusion(const Device& backend, const MiniMaxH3Weights& model, const ModulationTable& modulation,
               std::span<float> patches, std::span<const float> text, const MiniMaxH3ImageLayout& layout, bool resident_activations,
               bool fused_attention, DenoisingLayers* layers, size_t resident_denoising_layers, int64_t offload_budget_mib,
               const std::atomic_bool& cancelled, const std::function<void(int, int)>& step_done) {
  const auto refined = refine_text(backend, model, text, layout.text_rows, fused_attention);
  check_cancelled(cancelled);
  Graph embed(backend), block(backend), head(backend);
  const size_t tokens = layout.positions.size();
  const size_t image_tokens = tokens - layout.text_rows;
  const size_t times = layout.reference_rows ? 2 : 1;
  auto* images = embed.input(GGML_TYPE_F32, kPatchSize, image_tokens);
  auto* text_tensor = embed.input(GGML_TYPE_F32, kHiddenWidth, layout.text_rows);
  auto* time_tensor = embed.input(GGML_TYPE_F32, times);
  const MiniMaxH3ImageInputWeights initial{linear(embed, model, "proj_in"), linear(embed, model, "time_embedder.linear_1"),
      linear(embed, model, "time_embedder.linear_2")};
  const auto embedded = minimax_h3_image_embed(embed.operations(), images, text_tensor, time_tensor, initial,
                                               model.at("context_embedder.weight").type == GGML_TYPE_BF16);
  const auto activations = modulation.type();
  const auto converted = [](Graph& graph, ggml_tensor* tensor, ggml_type type) {
    return tensor->type == type ? tensor : ggml_cast(graph.operations(), tensor, type);
  };
  auto* packed_hidden = converted(embed, embedded.packed_hidden, activations);
  embed.prepare({packed_hidden, embedded.time_embedding});
  set_tensor<float>(text_tensor, refined);

  const auto* kernels = layers ? layers->kernels() : nullptr;
  auto* hidden = block.input(activations, kHiddenWidth, tokens);
  auto* block_modulation = kernels ? nullptr : block.input(activations, 6 * kHiddenWidth, 3 * times);
  auto* modulation_rows = block.input(GGML_TYPE_I32, tokens);
  auto* cosine = block.rotary(96, tokens);
  auto* sine = block.rotary(96, tokens);
  struct Finish {  // also when the request is cancelled while the device computes
    ggml_backend_t backend;
    DenoisingLayers* layers;
    ~Finish() {
      ggml_backend_synchronize(backend);
      if (layers) layers->finish();
    }
  } const finish{backend, layers};
  const auto w = layers ? layers->start() : load_layout(block, model, kImageKeys, kImagePrefix + "0.");
  auto* block_result = hidden;
  auto direct = gpu_block(w);
  if (kernels) {
    direct.hidden = hidden;
    direct.index = modulation_rows;
    direct.cosine = cosine;
    direct.sine = sine;
    direct.scratch = block.input(GGML_TYPE_I8, std::max(kernels->scratch(&direct, tokens), size_t(32) << 20));
    block.prepare({}, false);
  } else {
    block_result = minimax_h3_image_block(block.operations(), hidden, block_modulation, modulation_rows, cosine, sine,
                                          image_block(w), resident_activations, fused_attention);
    block.prepare({block_result}, false);
  }
  const RequestModulation layer_modulation(backend, modulation.values(layout.reference_rows != 0), activations, 3 * times);
  std::vector<float> cos_values(tokens * 96), sin_values(tokens * 96);
  for (size_t row = 0; row < tokens; ++row) {
    for (size_t axis = 0; axis < 3; ++axis) {
      for (size_t d = 0; d < 16; ++d) {
        const size_t column = row * 96 + axis * 16 + d;
        const float angle = float(layout.positions[row][axis]) / std::pow(10000.0f, float(d) / 16.0f);
        cos_values[column] = cos_values[column + 48] = std::cos(angle);
        sin_values[column + 48] = std::sin(angle);
        sin_values[column] = -sin_values[column + 48];
      }
    }
  }
  set_tensor<float>(cosine, cos_values);
  set_tensor<float>(sine, sin_values);

  auto* final_state = head.input(activations, kHiddenWidth, tokens);
  auto* final_time = head.input(GGML_TYPE_F32, kTimeWidth, times);
  auto* time_rows = head.input(GGML_TYPE_I32, tokens);
  const std::string pdd = "pdd_proj_out.";
  const auto projection = linear(head, model, pdd + "0");
  const MiniMaxH3ImageOutputWeights output{head.weight(model, "norm_out.norm.weight"),
                                           linear(head, model, "norm_out.linear"), projection};
  auto* velocity = minimax_h3_image_velocity(head.operations(), converted(head, final_state, GGML_TYPE_F32), final_time, time_rows,
                                             layout.text_rows, output);
  head.prepare({velocity});
  block.require_scratch();  // the memory of the third graph has come since it was checked
  if (layers) {
    const bool automatic = offload_budget_mib >= 0;
    if (automatic) {
      // Without a budget the memory of the refiner's weights stays free. Packed layers leave more than that free anyway.
      const size_t refiner = offload_budget_mib > 0 || layers->packed() ? 0 : layer_bytes(model, kImageKeys, kRefiners[0]) + layer_bytes(model, kImageKeys, kRefiners[1]);
      resident_denoising_layers = layers_that_fit(backend, layers->counted_bytes(offload_budget_mib), layers->kept_bytes(), offload_budget_mib, refiner);
    }
    layers->keep(resident_denoising_layers, automatic);
  }
  std::vector<int32_t> indices(tokens);
  if (step_done) step_done(0, int(kSteps));
  for (size_t step = 0; step < kSteps; ++step) {
    const auto sampling = minimax_h3_image_step(layout, step);
    set_tensor<float>(images, patches);
    set_tensor<float>(time_tensor, sampling.timesteps);
    set_tensor<int32_t>(modulation_rows, sampling.modulation_rows);
    std::transform(sampling.modulation_rows.begin(), sampling.modulation_rows.end(), indices.begin(),
                   [](int32_t index) { return index / 3; });
    set_tensor<int32_t>(time_rows, indices);
    embed.run();
    ggml_backend_tensor_copy(packed_hidden, hidden);
    for (size_t layer = 0; layer < kLayerCount; ++layer) {
      check_cancelled(cancelled);
      if (layers) layers->use(layer, direct.scratch);
      else load_layer(model, kImageKeys, kImagePrefix + std::to_string(layer) + ".", w);
      const auto* values = layer_modulation.select(step, layer);
      if (kernels) {
        direct.modulation = values;
        kernels->run(backend, &direct);
      } else {
        ggml_backend_tensor_copy(const_cast<ggml_tensor*>(values), block_modulation);
        block.submit();
      }
      if (layers) layers->upload_after(layer, (kSteps - step) * kLayerCount - layer - 1);
      ggml_backend_synchronize(backend);
      if (!kernels && layer + 1 < kLayerCount) ggml_backend_tensor_copy(block_result, hidden);
    }
    const std::string step_name = pdd + std::to_string(step);
    place(model, projection.weight, model.at(step_name + ".weight"));
    place(model, projection.bias, model.at(step_name + ".bias"));
    ggml_backend_tensor_copy(block_result, final_state);
    ggml_backend_tensor_copy(embedded.time_embedding, final_time);
    head.run();
    minimax_h3_image_update(patches, read_tensor(velocity), layout.reference_rows, sampling.velocity_scale);
    if (step_done) step_done(int(step) + 1, int(kSteps));
  }
}

struct Tiles {
  size_t length;
  std::vector<size_t> origin;
  std::vector<size_t> overlap;
};

Tiles tiled_axis(size_t latent_length) {
  if (latent_length <= kTile) return {latent_length, {0}, {}};
  const size_t extra = latent_length - kTile;
  const size_t stride = kTile - kMinOverlap;
  const size_t count = 1 + ((extra + stride - 1) / stride);
  size_t spare = kTile + (count - 1) * stride - latent_length;
  Tiles result{kTile, std::vector<size_t>(count), std::vector<size_t>(count - 1, kMinOverlap)};
  for (size_t i = 0; i < spare; ++i) ++result.overlap[i % (count - 1)];
  for (size_t i = 0; i < count - 1; ++i) result.origin[i + 1] = result.origin[i] + kTile - result.overlap[i];
  return result;
}

// Decodes a row of tiles at a time: more work for each of the many small kernels.
class VaeTiles {
 public:
  VaeTiles(const Device& backend, const MiniMaxH3Weights& model, size_t height, size_t width, size_t count, bool short_sums)
      : graph_(backend), backend_(backend), height_(height), width_(width) {
    const auto rows = height * width;
    latent_ = graph_.image(GGML_TYPE_F32, kChannels, rows, count);
    auto* zero = graph_.input(GGML_TYPE_F32, 1024);
    auto* cosine = graph_.rotary(32, rows + 5);
    auto* sine = graph_.rotary(32, rows + 5);
    std::array<MiniMaxH3VaeBlockWeights, kVaeLayers> layers;
    const auto weight = [&](const std::string& key) { return graph_.weight(model, key); };
    const auto add_linear = [&](const std::string& key) { return linear(graph_, model, key); };
    for (size_t index = 0; index < layers.size(); ++index) {
      const std::string name = "decoder.transformer_blocks." + std::to_string(index) + ".";
      layers[index] = {weight(name + "norm1.weight"), add_linear(name + "attn.to_q"), add_linear(name + "attn.to_k"),
                       add_linear(name + "attn.to_v"), add_linear(name + "attn.to_out.0"), weight(name + "scale1"),
                       weight(name + "norm2.weight"), add_linear(name + "ff.net.0.proj"), add_linear(name + "ff.net.2"),
                       weight(name + "scale2")};
    }
    auto* ctx = graph_.operations();
    auto quant = add_linear("post_quant_conv");
    quant.weight = ggml_reshape_2d(ctx, quant.weight, kChannels, kChannels);
    auto* register_tokens = ggml_reshape_2d(ctx, weight("decoder.register_tokens"), 1024, 4);
    const MiniMaxH3VaeDecoderWeights decoder{quant, add_linear("decoder.proj_in"), register_tokens, layers,
        weight("decoder.norm_out.weight"), weight("decoder.norm_out.bias"), add_linear("decoder.proj_out")};
    output_ = minimax_h3_vae_decode(ctx, latent_, zero, cosine, sine, decoder, short_sums);
    graph_.prepare({output_});
    std::array<float, 1024> zeros{};
    const auto rope = minimax_h3_vae_rotary(height, width);
    set_tensor<float>(zero, zeros);
    set_tensor<float>(cosine, rope.cosine);
    set_tensor<float>(sine, rope.sine);
  }

  ~VaeTiles() { ggml_backend_synchronize(backend_); }  // a cancelled request leaves while tiles are being decoded

  // Starts to decode; other work can run until pixels() is called.
  void decode(std::span<const float> latent) const {
    set_tensor<float>(latent_, latent);
    graph_.submit();
  }

  // Waits for the tiles: three planes for each.
  std::vector<float> pixels() const {
    ggml_backend_synchronize(backend_);
    const auto patches = read_tensor(output_);
    const size_t size = patches.size() / output_->ne[2];
    std::vector<float> pixels(patches.size());
    for (size_t first = 0; first < patches.size(); first += size)
      minimax_h3_vae_unpack(std::span(patches).subspan(first, size), height_, width_, std::span(pixels).subspan(first, size));
    return pixels;
  }

 private:
  Graph graph_;
  ggml_backend_t backend_;
  size_t height_;
  size_t width_;
  ggml_tensor* latent_ = nullptr;
  ggml_tensor* output_ = nullptr;
};

MiniMaxH3Image decode(const Device& backend, const MiniMaxH3Weights& model, size_t height, size_t width,
                      std::span<const float> latent, bool short_sums, const std::atomic_bool& cancelled) {
  const auto ys = tiled_axis(height);
  const auto xs = tiled_axis(width);
  const size_t tile_height = ys.length * kCompression;
  const size_t tile_width = xs.length * kCompression;
  const size_t tile_pixels = tile_height * tile_width;
  const size_t pixel_height = height * kCompression;
  const size_t pixel_width = width * kCompression;
  const size_t pixels = pixel_height * pixel_width;
  MiniMaxH3Image result{pixel_height, pixel_width, std::vector<float>(3 * pixels)};
  const size_t count = xs.origin.size();
  const VaeTiles decoder(backend, model, ys.length, xs.length, count, short_sums);
  const auto start = [&](size_t y) {
    std::vector<float> input(count * kChannels * ys.length * xs.length);
    auto* target = input.data();
    for (size_t x = 0; x < count; ++x)
      for (size_t row = 0; row < ys.length; ++row, target += xs.length * kChannels)
        std::copy_n(latent.data() + ((ys.origin[y] + row) * width + xs.origin[x]) * kChannels, xs.length * kChannels, target);
    decoder.decode(input);
  };
  // Writes a row of tiles, blended with the row above and with the tile to the left where they overlap.
  std::vector<float> above, tiles;
  const auto blend = [](float* line, const float* before, const float* after, size_t length, float share) {
    for (size_t i = 0; i < length; ++i) line[i] = before[i] * (1.0f - share) + after[i] * share;
  };
  const auto write = [&](size_t y) {
    const size_t top = y ? ys.overlap[y - 1] * kCompression : 0;
    const size_t rows = tile_height - (y < ys.overlap.size() ? ys.overlap[y] * kCompression : 0);
    for (size_t x = 0; x < count; ++x) {
      const size_t left = x ? xs.overlap[x - 1] * kCompression : 0;
      const size_t columns = tile_width - (x < xs.overlap.size() ? xs.overlap[x] * kCompression : 0);
      for (size_t channel = 0; channel < 3; ++channel) {
        const size_t plane = (x * 3 + channel) * tile_pixels;
        for (size_t row = 0; row < rows; ++row) {
          const float* tile = tiles.data() + plane + row * tile_width;
          float* line = result.rgb.data() + channel * pixels + (ys.origin[y] * kCompression + row) * pixel_width +
                        xs.origin[x] * kCompression;
          if (row < top)
            blend(line, above.data() + plane + (tile_height - top + row) * tile_width, tile, columns, float(row) / float(top));
          else
            std::copy_n(tile, columns, line);
          const float* neighbour = tile - 3 * tile_pixels + tile_width - left;
          for (size_t i = 0; i < left; ++i) {
            const float share = float(i) / float(left);
            line[i] = neighbour[i] * (1.0f - share) + line[i] * share;
          }
        }
      }
    }
  };
  start(0);
  for (size_t y = 0; y < ys.origin.size(); ++y) {
    check_cancelled(cancelled);
    above = std::exchange(tiles, decoder.pixels());
    if (y + 1 < ys.origin.size()) start(y + 1);  // the device decodes the next row while the host writes this one
    write(y);
  }
  return result;
}

std::vector<float> encode_reference(const Device& backend, const MiniMaxH3Weights& model,
                                    const MiniMaxH3ImageReference& reference, const std::atomic_bool& cancelled) {
  if (reference.height < 32 || reference.width < 32 || reference.normalized_pixels.size() != 3 * reference.height * reference.width)
    throw std::invalid_argument("invalid MiniMax-H3 reference pixels");
  const size_t height = reference.height / kCompression;
  const size_t width = reference.width / kCompression;
  const auto ys = tiled_axis(height);
  const auto xs = tiled_axis(width);
  const size_t panel_height = ys.length * kCompression;
  const size_t panel_width = xs.length * kCompression;
  const size_t original_area = reference.height * reference.width;
  const size_t panel_area = panel_height * panel_width;
  const size_t tile_area = ys.length * xs.length;
  const size_t total_area = height * width;
  Graph graph(backend);
  auto* pixels = graph.image(GGML_TYPE_F32, panel_width, panel_height, 3);
  const auto weights = minimax_h3_vae_encoder_weights([&](const std::string& key) { return graph.weight(model, key); });
  auto* parameters = minimax_h3_vae_encode(graph.operations(), pixels, weights);
  graph.prepare({parameters});
  std::vector<std::vector<float>> previous(xs.origin.size()), current(xs.origin.size());
  std::vector<float> result(2 * kChannels * total_area), input(3 * panel_area);
  for (size_t y = 0; y < ys.origin.size(); ++y) {
    for (size_t x = 0; x < xs.origin.size(); ++x) {
      check_cancelled(cancelled);
      for (size_t channel = 0; channel < 3; ++channel) {
        for (size_t row = 0; row < panel_height; ++row) {
          const auto begin = channel * original_area + (ys.origin[y] * kCompression + row) * reference.width +
                             xs.origin[x] * kCompression;
          std::copy_n(reference.normalized_pixels.data() + begin, panel_width,
                      input.data() + channel * panel_area + row * panel_width);
        }
      }
      set_tensor<float>(pixels, input);
      graph.run();
      current[x] = read_tensor(parameters);
      const size_t top = y ? ys.overlap[y - 1] : 0;
      const size_t left = x ? xs.overlap[x - 1] : 0;
      const size_t copy_height = ys.length - (y < ys.overlap.size() ? ys.overlap[y] : 0);
      const size_t copy_width = xs.length - (x < xs.overlap.size() ? xs.overlap[x] : 0);
      for (size_t ch = 0; ch < 2 * kChannels; ++ch) {
        const auto at = [&](size_t row, size_t col) { return ch * tile_area + row * xs.length + col; };
        for (size_t row = 0; row < copy_height; ++row) {
          for (size_t col = 0; col < copy_width; ++col) {
            float value = current[x][at(row, col)];
            if (row < top) {
              const float fraction = float(row) / float(top);
              value = previous[x][at(ys.length - top + row, col)] * (1.0f - fraction) + value * fraction;
            }
            if (col < left) {
              const float fraction = float(col) / float(left);
              value = current[x - 1][at(row, xs.length - left + col)] * (1.0f - fraction) + value * fraction;
            }
            result[ch * total_area + (ys.origin[y] + row) * width + xs.origin[x] + col] = value;
          }
        }
      }
    }
    std::swap(previous, current);
  }
  return result;
}

std::array<float, kChannels> channel_configuration(const json::Value& config, const std::string& key) {
  const auto* values = config.get(key);
  if (!values || !values->is_array() || values->arr.size() != kChannels)
    throw std::runtime_error("invalid MiniMax-H3 VAE channel configuration " + key);
  std::array<float, kChannels> output;
  for (size_t i = 0; i < output.size(); ++i) {
    if (!values->arr[i].is_number()) throw std::runtime_error("invalid MiniMax-H3 VAE channel value " + key);
    output[i] = float(values->arr[i].num);
  }
  return output;
}

// GGUF packs (tools/minimax-h3-gguf.py) take precedence over the publisher Safetensors.
std::filesystem::path weights(const std::filesystem::path& directory, const char* safetensors) {
  auto gguf = directory / "model.gguf";
  return std::filesystem::exists(gguf) ? gguf : directory / safetensors;
}

json::Value vae_config(const std::filesystem::path& model) {
  std::ifstream file(model / "vae_diffusers/config.json");
  std::string contents((std::istreambuf_iterator<char>(file)), {});
  json::Value result;
  std::string error;
  if (!json::parse(contents, &result, &error)) throw std::runtime_error("invalid MiniMax-H3 VAE configuration " + error);
  return result;
}

}  // namespace

class MiniMaxH3ImageRuntime::Impl {
 public:
  Impl(const std::filesystem::path& model, const std::string& backend, bool resident_activations,
       size_t resident_denoising_layers, bool release_weight_pages, bool pin_denoising_weights, int threads,
       size_t prompt_cache_entries, int64_t offload_budget_mib, bool fused_attention, std::optional<bool> pack)
      : backend_(open_backend(backend, threads)),
        device_(backend_.get()),
        text_(weights(model / "text_encoder", "model.safetensors.index.json"), release_weight_pages),
        transformer_(weights(model / "transformer_diffusers", "diffusion_pytorch_model.safetensors.index.json"),
                     release_weight_pages && !pin_denoising_weights),
        vae_(weights(model / "vae_diffusers", "diffusion_pytorch_model.safetensors"), release_weight_pages && !pin_denoising_weights,
             pinned_host(backend_.get(), pin_denoising_weights, false),
             [](std::string_view name) { return name.starts_with("decoder.") || name.starts_with("post_quant_conv."); }),
        resident_activations_(resident_activations),
        fused_attention_(fused_attention && minimax_h3_image_fused_supported(backend_.get())),
        short_sums_(fused_attention_ && has_fast_f16_sums(backend_.get())),
        resident_denoising_layers_(resident_denoising_layers),
        offload_budget_mib_(offload_budget_mib),
        pinned_host_(pinned_host(backend_.get(), pin_denoising_weights || (offload_budget_mib >= 0 && !release_weight_pages),
                                 offload_budget_mib >= 0)),
        prompt_cache_entries_(prompt_cache_entries) {
    if (resident_denoising_layers > kLayerCount) throw std::invalid_argument("MiniMax-H3 has fifty denoising layers");
    auto* device = ggml_backend_get_device(backend_.get());
    // Measured on NVIDIA and AMD GPUs; the other backends upload a layer and then compute with it.
    if ((is_cuda(device) || is_rocm(device)) && WeightRing::available(device)) ring_ = std::make_unique<WeightRing>(device);
    load_layers(pack.value_or(packs_by_default()));
    if (!layers_ || !layers_->packable()) can_pack_ = false;
    auto config = vae_config(model);
    try {
      prepare_modulation();
    } catch (const std::exception&) {  // a full card fails requests, not the start: the first one tries again
    }
    mean_ = channel_configuration(config, "latents_mean");
    std_ = channel_configuration(config, "latents_std");
  }

  MiniMaxH3Image generate(std::span<const int32_t> tokens, size_t height, size_t width, uint64_t seed,
                          std::span<const float> noise, std::span<const MiniMaxH3ImageReference> references = {}) {
    check_cancelled(cancelled_);
    const GraphCancellation cancel_graphs({backend_.get()}, [this] { check_cancelled(cancelled_); });
    constexpr size_t multiple = 2 * kCompression;
    if (tokens.empty() || (references.empty() && tokens.size() > 4096) || height == 0 || width == 0 ||
        height % multiple || width % multiple ||
        height > 4096 || width > 4096)
      throw std::invalid_argument("MiniMax-H3 needs prompt tokens and image sides of 32–4096 in multiples of 32");
    const MiniMaxH3ImageGrid grid{height / kCompression, width / kCompression};
    const size_t plane = grid.height * grid.width;
    const size_t count = kChannels * plane;
    const auto packed = [](MiniMaxH3ImageGrid size, size_t channel, size_t y, size_t x) {
      return ((y / 2) * (size.width / 2) + x / 2) * kPatchSize + channel * 4 + (y % 2) * 2 + x % 2;
    };

    std::mt19937_64 rng(seed);
    vc::NormalDistribution standard_normal;
    // Exact cache of everything computed from the prompt and references (text states, vision grid, VAE moments):
    // the key is the full input bytes, so a hit returns the same floats a recomputation would.
    std::string key;
    const auto append = [&key](const void* data, size_t bytes) { key.append(static_cast<const char*>(data), bytes); };
    append(tokens.data(), tokens.size_bytes());
    for (const auto& reference : references) {
      const std::array<size_t, 5> shape{reference.height, reference.width, reference.vision_height, reference.vision_width,
                                        reference.prompt_offset};
      append(shape.data(), sizeof(shape));
      append(reference.normalized_pixels.data(), reference.normalized_pixels.size() * sizeof(float));
      append(reference.vision_patches.data(), reference.vision_patches.size() * sizeof(float));
    }
    const Conditioning* cached = nullptr;
    for (auto it = conditioning_.begin(); it != conditioning_.end(); ++it) {
      if (it->key != key) continue;
      conditioning_.splice(conditioning_.begin(), conditioning_, it);
      cached = &conditioning_.front();
      break;
    }
    Conditioning computed;
    std::vector<ReferenceEmbeddings> vision;
    std::vector<MiniMaxH3ImageGrid> reference_grids;
    std::vector<float> reference_patches;
    std::vector<int32_t> text_modalities(tokens.size(), 1);
    // The kept layers give way to the stages before and after them.
    const size_t other_stages = references.empty() ? kOtherStages : kReferenceStages;
    keep_text(other_stages);
    if (layers_) layers_->make_room(other_stages, offload_budget_mib_);
    for (const auto& reference : references) {
      check_cancelled(cancelled_);
      const size_t index = vision.size();
      auto embedded = cached ? ReferenceEmbeddings{cached->grids[index][0], cached->grids[index][1], cached->grids[index][2], {}, {}}
                             : with_room([&] { return encode_vision(device_, text_, reference); });
      const size_t vision_rows = embedded.height * embedded.width;
      if (embedded.offset == 0 || embedded.offset >= tokens.size() || vision_rows >= tokens.size() - embedded.offset ||
          tokens[embedded.offset - 1] != 151652 || tokens[embedded.offset + vision_rows] != 151653)
        throw std::invalid_argument("invalid MiniMax-H3 reference delimiters");
      std::fill_n(text_modalities.begin() + embedded.offset - 1, vision_rows + 2, 0);
      vision.push_back(std::move(embedded));

      if (!cached) computed.moments.push_back(with_room([&] { return encode_reference(device_, vae_, reference, cancelled_); }));
      const auto& encoded = cached ? cached->moments[index] : computed.moments.back();
      const size_t reference_h = reference.height / kCompression;
      const size_t reference_w = reference.width / kCompression;
      const size_t reference_area = reference_h * reference_w;
      const MiniMaxH3ImageGrid cropped{reference_h / 2 * 2, reference_w / 2 * 2};
      reference_grids.push_back(cropped);
      const size_t offset = reference_patches.size();
      reference_patches.resize(offset + cropped.height * cropped.width * kChannels);
      for (size_t c = 0; c < kChannels; ++c) {
        for (size_t y = 0; y < reference_h; ++y) {
          for (size_t x = 0; x < reference_w; ++x) {
            const size_t index = c * reference_area + y * reference_w + x;
            const float deviation = std::exp(0.5f * std::clamp(encoded[index + kChannels * reference_area], -30.0f, 20.0f));
            const float sample = encoded[index] + deviation * standard_normal(rng);
            if (y < cropped.height && x < cropped.width) {
              const float half = ggml_fp16_to_fp32(ggml_fp32_to_fp16(sample));
              reference_patches[offset + packed(cropped, c, y, x)] = (half - mean_[c]) / std_[c];
            }
          }
        }
      }
    }
    std::vector<float> generated;
    if (noise.empty()) {
      generated.resize(count);
      for (float& value : generated) value = standard_normal(rng);
      noise = generated;
    }
    if (noise.size() != count) throw std::invalid_argument("MiniMax-H3 initial noise has the wrong shape");
    if (!cached) {
      computed.text = with_room([&] {
        const std::lock_guard lock(text_mutex_);
        return encode_text(device_, text_, tokens, vision, ring_.get(), kept_text_, cancelled_);
      });
      for (const auto& ref : vision) computed.grids.push_back({ref.height, ref.width, ref.offset});
    }
    const auto& text = cached ? cached->text : computed.text;
    auto layout = minimax_h3_image_layout(text_modalities, reference_grids, grid);
    const size_t offset = reference_patches.size();
    constexpr float reference_noise = 1.0f - 0.999f;
    for (float& value : reference_patches) value = (1.0f - reference_noise) * value + reference_noise * standard_normal(rng);
    auto patches = std::move(reference_patches);
    patches.resize(offset + count);
    std::vector<float> latent(count);
    for (size_t y = 0; y < grid.height; ++y)
      for (size_t x = 0; x < grid.width; ++x)
        for (size_t c = 0; c < kChannels; ++c)
          patches[offset + packed(grid, c, y, x)] = noise[c * plane + y * grid.width + x];
    const auto denoise = [&] {
      with_room([&] {
        prepare_modulation();
        diffusion(device_, transformer_, *modulation_, patches, text, layout, resident_activations_, fused_attention_, layers_.get(),
                  resident_denoising_layers_, offload_budget_mib_, cancelled_, step_done_);
      });
    };
    try {
      denoise();
    } catch (const CannotPack&) {  // from a layer that stays on the card: it comes from the file in the first step
      can_pack_ = false;
      load_layers(false);
      require_packable();
      denoise();
    }
    if (!cached && prompt_cache_entries_) {
      computed.key = std::move(key);
      conditioning_.push_front(std::move(computed));
      if (conditioning_.size() > prompt_cache_entries_) conditioning_.pop_back();
    }
    for (size_t y = 0; y < grid.height; ++y)
      for (size_t x = 0; x < grid.width; ++x)
        for (size_t c = 0; c < kChannels; ++c)
          latent[(y * grid.width + x) * kChannels + c] = patches[offset + packed(grid, c, y, x)] * std_[c] + mean_[c];
    if (layers_) layers_->make_room(kOtherStages, offload_budget_mib_);
    return with_room([&] { return decode(device_, vae_, grid.height, grid.width, latent, short_sums_, cancelled_); });
  }

  bool can_pack() const noexcept { return can_pack_; }

  // Between images. Another choice than that of the last image reads the layers from the file again.
  void pack_weights(std::optional<bool> choice) {
    asked_to_pack_ = choice.value_or(false);
    const bool pack = can_pack_ && choice.value_or(packs_by_default());
    if (!loaded_ || (layers_ && pack != layers_->packed())) load_layers(pack);
    require_packable();
  }

  void on_step(std::function<void(int, int)> report) { step_done_ = std::move(report); }
  void set_cancelled(bool value) noexcept { cancelled_.store(value, std::memory_order_relaxed); }

  // Another process loads a model on the device, or the last one has gone.
  void share_device(bool shared) {
    if (!ring_) return;  // no text layer is ever kept, and the lock would wait for the text encoder
    const std::lock_guard lock(text_mutex_);
    shared_ = shared;
    if (shared) kept_text_.clear();
  }

 private:
  using Backend = std::unique_ptr<ggml_backend, decltype(&ggml_backend_free)>;
  static constexpr size_t kOtherStages = size_t(3) << 30, kReferenceStages = size_t(8) << 30;
  static constexpr size_t kHostRoom = size_t(4) << 30;  // host memory left to the rest of a request beside locked layers

  // Cards with up to 24 GB whose blocks are no slower with packed layers. The others would lose time on large images, where the
  // bus is not what they wait for.
  bool packs_by_default() const {
    const auto* kernels = gpu_block_functions(backend_.get());
    size_t free = 0, total = 0;
    ggml_backend_dev_memory(ggml_backend_get_device(backend_.get()), &free, &total);
    return kernels && kernels->packed_fast && total < size_t(28) << 30;
  }

  // Weights that have no packed form are loaded as they are in the file. After an error nothing is loaded, and the next image
  // tries again.
  void load_layers(bool pack) {
    loaded_ = false;
    try {
      layers_.reset();
      transformer_.unpin();
      prepare_layers(pack);
      loaded_ = true;
    } catch (const CannotPack&) {
      can_pack_ = false;
      load_layers(false);
    } catch (...) {
      layers_.reset();
      transformer_.unpin();
      throw;
    }
  }

  void require_packable() const {
    if (asked_to_pack_ && !can_pack_) throw std::invalid_argument("these weights cannot be packed: use pack_weights auto or off");
  }

  void prepare_layers(bool pack) {
    // Host-visible memory (CPU, unified memory) holds the weights in place instead (place()).
    if (!ggml_backend_buft_is_host(ggml_backend_get_default_buffer_type(backend_.get())))
      layers_ = std::make_unique<DenoisingLayers>(device_, transformer_, ring_.get(), fused_attention_, pack);
    if (!pinned_host_) return;
    // Page-locked memory is for the layers that cross the bus at every step. Those that stay on the card, also beside the
    // graphs of the largest images, come from the file.
    std::set<std::string, std::less<>> stay;
    const size_t count = !ring_ || !layers_ ? 0 : offload_budget_mib_ < 0 ? resident_denoising_layers_ : std::min(kLayerCount - 2,
        layers_that_fit(backend_.get(), layers_->counted_bytes(offload_budget_mib_), 0, offload_budget_mib_, 2 * kOtherStages));
    for (size_t layer = 0; layer < kLayerCount; ++layer)
      for (const auto* key : kImageKeys)
        if (rank(layer) < count) stay.insert(kImagePrefix + std::to_string(layer) + "." + key);
    // The refiner's matrices are not packed: a graph multiplies with them, not the block kernels.
    // An offload on AMD locks no more than is free beside kHostRoom: asked for more than the computer can give, the driver
    // stalls it instead of refusing.
    const bool radeon_offload = offload_budget_mib_ >= 0 && is_rocm(ggml_backend_get_device(backend_.get()));
    size_t limit = SIZE_MAX;
    if (radeon_offload) {
      const std::string cgroup = "/sys/fs/cgroup/memory.";
      std::ifstream meminfo("/proc/meminfo"), most(cgroup + "max"), used(cgroup + "current"), cache(cgroup + "stat");
      const size_t free = vc::whisper::available_host_bytes(meminfo, most, used, cache);
      limit = free > kHostRoom ? free - kHostRoom : 0;
    }
    try {
      transformer_.pin(pinned_host_, [&](std::string_view name) { return !stay.contains(name) && name.find(kModulationKey) == std::string_view::npos; },
                       true, false, [&](std::string_view name) { return layers_ && layers_->packed() && name.starts_with(kImagePrefix); }, limit);
    } catch (const CannotPageLock& error) {
      // There the streamed layers then come from the file, more slowly.
      if (!radeon_offload) throw;
      transformer_.unpin();
      std::fprintf(stderr, "note: %s; the streamed layers are read from the file, which is slower\n", error.what());
    }
  }

  // With all denoising layers on the device (--offload none), text layers stay there too, in the memory that those and `other`
  // bytes leave free. Not otherwise: they would add to the peak.
  void keep_text(size_t other) {
    if (!ring_ || !layers_ || resident_denoising_layers_ < kLayerCount) return;
    const std::lock_guard lock(text_mutex_);
    const size_t text = layer_bytes(text_, kConditionerKeys, kTextPrefix + "0.");
    const size_t kept = kept_text_.size() * text + layers_->kept_bytes();
    const size_t count = shared_ ? 0 : layers_that_fit(backend_.get(), text, kept, offload_budget_mib_,
                                                       kLayerCount * layers_->layer_bytes() + other);
    while (kept_text_.size() > count) kept_text_.pop_back();
    while (kept_text_.size() < count) {
      TextPlace place;
      if (!place.allocate(backend_.get(), text_)) break;
      kept_text_.push_back(std::move(place));
    }
  }

  // Runs a stage, and again without the kept text layers and then without the other kept ones when it does not fit beside them.
  template<class Stage>
  auto with_room(Stage&& stage) -> decltype(stage()) {
    while (true) {
      try {
        return stage();
      } catch (const OutOfDeviceMemory&) {
        if (!give_way()) throw;
      }
    }
  }

  bool give_way() {
    {
      const std::lock_guard lock(text_mutex_);
      if (!kept_text_.empty()) return kept_text_.clear(), true;
    }
    if (!layers_ || !layers_->kept_bytes()) return false;
    layers_->make_room(std::numeric_limits<size_t>::max(), 0);
    return true;
  }

  void prepare_modulation() {
    if (modulation_) return;
    // The table has the type the blocks compute in, which follows their own weights: a Q4_K file keeps the modulation
    // matrices in BF16, because their rows of 2,688 values are not whole Q4_K blocks.
    // The block kernels compute in FP32.
    const bool bf16 = resident_activations_ && !(layers_ && layers_->kernels()) &&
                      transformer_.at(kImagePrefix + "0.attn.to_q.weight").type == GGML_TYPE_BF16;
    modulation_ = std::make_unique<ModulationTable>(device_, transformer_, ring_.get(), bf16);
  }

  static Backend open_backend(const std::string& name, int threads) {
    if (threads < 0 || threads > 256) throw std::invalid_argument("MiniMax-H3 threads must be between 0 and 256");
    load_backends();
    Backend result(ggml_backend_init_by_name(name.c_str(), nullptr), ggml_backend_free);
    if (!result) throw std::invalid_argument("MiniMax-H3 backend unavailable " + name);
    if (threads && is_cpu_backend(result.get())) set_cpu_threads(result.get(), threads);
    return result;
  }

  // optional: offload on a device without pinned host memory (CPU, unified memory) streams from the mapping instead.
  static ggml_backend_buffer_type_t pinned_host(ggml_backend_t backend, bool enabled, bool optional = false) {
    if (!enabled) return nullptr;
    auto type = ggml_backend_dev_host_buffer_type(ggml_backend_get_device(backend));
    if (!type && optional) return nullptr;
    if (!type) throw std::invalid_argument("MiniMax-H3 backend has no pinned host allocator");
    return type;
  }

  struct Conditioning {
    std::string key;
    std::vector<std::array<size_t, 3>> grids;  // vision height, width, prompt offset per reference
    std::vector<std::vector<float>> moments;   // VAE mean and log-variance per reference
    std::vector<float> text;
  };

  Backend backend_;
  Device device_;
  MiniMaxH3Weights text_;
  MiniMaxH3Weights transformer_;
  std::unique_ptr<ModulationTable> modulation_;
  std::unique_ptr<WeightRing> ring_;
  std::unique_ptr<DenoisingLayers> layers_;
  std::atomic_bool can_pack_{true};  // read by other threads than the one that makes the images
  bool asked_to_pack_ = false;       // by the image that is being made
  bool loaded_ = false;              // prepare_layers() has been through
  std::vector<TextPlace> kept_text_;  // by rank
  std::mutex text_mutex_;             // for it and shared_
  bool shared_ = false;               // another model is on the device
  MiniMaxH3Weights vae_;
  bool resident_activations_;
  bool fused_attention_;
  bool short_sums_;
  size_t resident_denoising_layers_;
  int64_t offload_budget_mib_;
  ggml_backend_buffer_type_t pinned_host_;
  size_t prompt_cache_entries_;
  std::list<Conditioning> conditioning_;
  std::atomic_bool cancelled_{false};
  std::function<void(int, int)> step_done_;
  std::array<float, kChannels> mean_;
  std::array<float, kChannels> std_;
};

MiniMaxH3ImageRuntime::MiniMaxH3ImageRuntime(const std::filesystem::path& model, std::string backend, bool resident_activations,
                                           size_t resident_denoising_layers, bool release_weight_pages, bool pin_denoising_weights,
                                           int threads, size_t prompt_cache_entries, int64_t offload_budget_mib,
                                           bool fused_attention, std::optional<bool> pack_weights)
    : impl_(std::make_unique<Impl>(model, backend, resident_activations, resident_denoising_layers,
                                  release_weight_pages, pin_denoising_weights, threads,
                                  prompt_cache_entries, offload_budget_mib, fused_attention, pack_weights)) {}
MiniMaxH3ImageRuntime::~MiniMaxH3ImageRuntime() = default;

bool MiniMaxH3ImageRuntime::can_pack() const noexcept { return impl_->can_pack(); }
void MiniMaxH3ImageRuntime::pack_weights(std::optional<bool> choice) { impl_->pack_weights(choice); }
void MiniMaxH3ImageRuntime::on_step(std::function<void(int, int)> report) { impl_->on_step(std::move(report)); }
void MiniMaxH3ImageRuntime::request_cancel() noexcept { impl_->set_cancelled(true); }
void MiniMaxH3ImageRuntime::clear_cancel() noexcept { impl_->set_cancelled(false); }
void MiniMaxH3ImageRuntime::share_device(bool shared) { impl_->share_device(shared); }

MiniMaxH3Image MiniMaxH3ImageRuntime::generate(std::span<const int32_t> tokens, size_t height, size_t width,
                                              uint64_t seed, std::span<const float> initial_noise) {
  return impl_->generate(tokens, height, width, seed, initial_noise);
}

MiniMaxH3Image MiniMaxH3ImageRuntime::edit(std::span<const int32_t> tokens, size_t height, size_t width, uint64_t seed,
                                         std::span<const MiniMaxH3ImageReference> references) {
  if (references.empty()) throw std::invalid_argument("MiniMax-H3 needs a reference image for editing");
  return impl_->generate(tokens, height, width, seed, {}, references);
}

}  // namespace vc::media

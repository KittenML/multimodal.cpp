// What the three parts of wan.h share: their weights and graph helpers.
#pragma once

#include "gpu_scratch.h"
#include "lent_blocks.h"
#include "ltx25_cuda/memory_left.h"
#include "minimax_h3_weights.h"
#include "parallel_load.h"

#include <ggml-alloc.h>
#include <ggml-backend.h>
#include <ggml.h>

#include <cstdint>
#include <filesystem>
#include <functional>
#include <limits>
#include <memory>
#include <new>
#include <stdexcept>
#include <string>
#include <vector>

namespace vc::media::wan {

using Context = std::unique_ptr<ggml_context, decltype(&ggml_free)>;
using Buffer = std::unique_ptr<ggml_backend_buffer, decltype(&ggml_backend_buffer_free)>;
using Allocator = std::unique_ptr<ggml_gallocr, decltype(&ggml_gallocr_free)>;

constexpr size_t kGraph = 16384;

inline Context new_context(size_t tensors = kGraph) {
  Context result(ggml_init({tensors * ggml_tensor_overhead() + ggml_graph_overhead_custom(kGraph, false), nullptr, true}),
                 &ggml_free);
  if (!result) throw std::runtime_error("Wan graph context allocation failed");
  return result;
}

inline ggml_tensor* input(ggml_context* c, ggml_type type, int64_t a, int64_t b = 1, int64_t d = 1, int64_t e = 1) {
  auto* result = ggml_new_tensor_4d(c, type, a, b, d, e);
  ggml_set_input(result);
  return result;
}

inline void set(ggml_tensor* tensor, const void* data) { ggml_backend_tensor_set(tensor, data, 0, ggml_nbytes(tensor)); }

inline std::vector<float> get(const ggml_tensor* tensor) {
  std::vector<float> result(size_t(ggml_nelements(tensor)));
  ggml_backend_tensor_get(tensor, result.data(), 0, ggml_nbytes(tensor));
  return result;
}

// The tensors of one GGUF file. They are declared once; load() puts them on the device and unload() frees it again.
// Those of a transformer block (declared between block(i) and block(-1)) have a buffer of their own, so that a card
// without room for all of them can keep some in system memory (lend_source(), lent_blocks.h).
class Weights {
 public:
  // in_place: a CPU reads the weights stored as they are from the file's mapping, pages the system can drop and read
  // again, instead of a copy in memory.
  Weights(const std::filesystem::path& file, ggml_backend* backend) : file_(file, true), backend_(backend) { block(-1); }

  const MiniMaxH3Weight& source(const std::string& name) const { return file_.at(name); }
  bool contains(const std::string& name) const { return file_.contains(name); }
  void block(int index) {
    current_ = size_t(index + 1);
    while (groups_.size() <= current_) groups_.push_back({new_context(64), {}, {nullptr, &ggml_backend_buffer_free}});
  }
  void read_in_place(bool in_place) { in_place_ = in_place; }

  // The file's tensor as it is, with `shape` in place of its own when given (same element count).
  ggml_tensor* at(const std::string& name, std::vector<int64_t> shape = {}) {
    const auto& from = file_.at(name);
    if (shape.empty()) shape.assign(from.shape.begin(), from.shape.begin() + from.dimensions);
    auto* tensor = declare(from.type, shape);
    if (ggml_nbytes(tensor) != from.bytes) throw std::runtime_error("Wan weight has the wrong size: " + name);
    groups_[current_].entries.push_back({tensor, &from, name, {}});
    return tensor;
  }

  // A tensor that `fill` writes from the file's bytes.
  ggml_tensor* made(const std::string& name, std::vector<int64_t> shape,
                    std::function<void(const MiniMaxH3Weight&, uint8_t*)> fill) {
    const auto& from = file_.at(name);
    auto* tensor = declare(from.type, shape);
    groups_[current_].entries.push_back({tensor, &from, name, std::move(fill)});
    return tensor;
  }

  // What load() puts on the device.
  size_t bytes() const {
    size_t total = 0;
    for (const auto& group : groups_)
      for (const auto& entry : group.entries) total += ggml_nbytes(entry.tensor);
    return total;
  }

  // False, with nothing on the device, when there is no room. blocks: false leaves those of the blocks to a LentBlocks.
  bool load(bool blocks = true) {
    for (size_t i = 0; i < (blocks ? groups_.size() : 1); ++i) {
      auto& group = groups_[i];
      if (group.buffer || group.entries.empty()) continue;
      group.buffer = upload(group);
      if (!group.buffer) {
        unload();
        return false;
      }
    }
    return true;
  }

  void unload() {
    for (auto& group : groups_) forget(group);
    mapped_.clear();
  }

  // The blocks for LentBlocks, spread over the graph (in bit-reversed order), so that each has time to be copied in.
  LentBlocks::Source lend_source() {
    LentBlocks::Source result;
    std::vector<size_t> order;
    for (size_t reversed = 0; reversed < 256; ++reversed) {
      size_t i = 0;
      for (int bit = 0; bit < 8; ++bit) i |= (reversed >> bit & 1) << (7 - bit);
      if (i + 1 < groups_.size()) order.push_back(i + 1);
    }
    for (const size_t g : order) {
      auto& tensors = result.tensors.emplace_back();
      for (const auto& entry : groups_[g].entries) tensors.push_back(entry.tensor);
    }
    result.release = [this, order] {
      for (const size_t g : order) forget(groups_[g]);
    };
    result.load = [this, order](size_t i) {
      forget(groups_[order[i]]);
      return upload(groups_[order[i]]);
    };
    return result;
  }

 private:
  struct Entry {
    ggml_tensor* tensor;
    const MiniMaxH3Weight* source;
    std::string name;
    std::function<void(const MiniMaxH3Weight&, uint8_t*)> fill;
  };
  struct Group {
    Context context;
    std::vector<Entry> entries;
    Buffer buffer;
  };

  ggml_tensor* declare(ggml_type type, const std::vector<int64_t>& shape) {
    return ggml_new_tensor(groups_[current_].context.get(), type, int(shape.size()), shape.data());
  }

  void forget(Group& group) {
    group.buffer.reset();
    for (auto& entry : group.entries) entry.tensor->data = nullptr, entry.tensor->buffer = nullptr;
  }

  Buffer upload(Group& group) {
    std::vector<Entry*> copied;
    std::vector<std::pair<std::string, ggml_tensor*>> stored;
    for (auto& entry : group.entries) {
      if (in_place_ && !entry.fill) stored.emplace_back(entry.name, entry.tensor);
      else copied.push_back(&entry);
    }
    Buffer buffer{nullptr, &ggml_backend_buffer_free};
    if (!stored.empty()) buffer.reset(file_.place(stored));
    if (copied.empty()) return buffer;
    if (buffer) mapped_.push_back(std::move(buffer));
    buffer.reset(ggml_backend_alloc_ctx_tensors(group.context.get(), backend_));  // the tensors that are not placed
    if (!buffer) return buffer;
    ggml_backend_buffer_set_usage(buffer.get(), GGML_BACKEND_BUFFER_USAGE_WEIGHTS);
    parallel_load(copied.size(), 8, [&] {
      return [this, &copied](size_t i) {
        const auto& [tensor, from, name, fill] = *copied[i];
        if (!fill) {
          ggml_backend_tensor_set(tensor, from->data, 0, from->bytes);
        } else {
          std::vector<uint8_t> bytes(ggml_nbytes(tensor));
          fill(*from, bytes.data());
          ggml_backend_tensor_set(tensor, bytes.data(), 0, bytes.size());
        }
        if (!in_place_) file_.release(*from);
      };
    });
    return buffer;
  }

  MiniMaxH3Weights file_;
  ggml_backend* backend_;
  std::vector<Group> groups_;
  std::vector<Buffer> mapped_;  // buffers over the file's mapping
  size_t current_ = 0;
  bool in_place_ = false;
};

// A graph with its own memory: allocate once, then set inputs and compute as often as needed.
struct Graph {
  explicit Graph(size_t capacity = kGraph) {
    if (capacity == kGraph) {
      context = new_context();
    } else {
      const size_t tensor_bytes = ggml_tensor_overhead();
      const size_t graph_bytes = ggml_graph_overhead_custom(capacity, false);
      if (capacity > (std::numeric_limits<size_t>::max() - graph_bytes) / tensor_bytes)
        throw std::overflow_error("Wan graph metadata is too large");
      const size_t bytes = capacity * tensor_bytes + graph_bytes;
      // GGML aborts if its internal arena allocation fails. Own the larger arena here so allocation can throw.
      arena.reset(::operator new(bytes, std::align_val_t{GGML_MEM_ALIGN}));
      context.reset(ggml_init({bytes, arena.get(), true}));
      if (!context) throw std::runtime_error("Wan graph context allocation failed");
    }
    graph = ggml_new_graph_custom(context.get(), capacity, false);
  }

 private:
  struct FreeArena {
    void operator()(void* ptr) const { ::operator delete(ptr, std::align_val_t{GGML_MEM_ALIGN}); }
  };
  std::unique_ptr<void, FreeArena> arena;

 public:
  Context context{nullptr, &ggml_free};
  ggml_cgraph* graph;
  Allocator memory{nullptr, &ggml_gallocr_free};

  // Frees the graph's memory. The tensors it held are unplaced, so that the next allocation places them again: ggml's
  // allocator takes a tensor that has an address for one that is already in memory.
  void release() {
    const auto unplace = [](ggml_tensor* t) {
      if (t->buffer && ggml_backend_buffer_get_usage(t->buffer) == GGML_BACKEND_BUFFER_USAGE_COMPUTE)
        t->data = nullptr, t->buffer = nullptr;
    };
    for (int i = 0; i < ggml_graph_n_nodes(graph); ++i) {
      auto* node = ggml_graph_node(graph, i);
      for (auto* source : node->src)
        if (source) unplace(source);
      unplace(node);
    }
    memory.reset();
  }

  // Null, or what there is no room for.
  const char* try_allocate(ggml_backend* backend, GpuScratch& scratch) {
    release();
    memory.reset(ggml_gallocr_new(ggml_backend_get_default_buffer_type(backend)));
    if (!ggml_gallocr_alloc_graph(memory.get(), graph)) return "Wan graph does not fit on the device";
    if (!scratch.fits(graph)) return "Wan scratch memory does not fit on the device";
    return nullptr;
  }

  void allocate(ggml_backend* backend, GpuScratch& scratch) {
    if (const char* missing = try_allocate(backend, scratch)) throw std::runtime_error(missing);
  }

  void compute(ggml_backend* backend, GpuScratch& scratch) {
    if (ggml_backend_graph_compute(backend, graph) != GGML_STATUS_SUCCESS)
      throw std::runtime_error("Wan graph execution failed");
    scratch.ran(graph);
  }
};

// How a part may keep blocks in system memory: never ("offload": "none"), when the card has no room, or also so that what
// it has on the card stays within `budget` bytes ("offload": {"device_budget_mib": N}).
struct Streaming {
  bool allowed = true;
  size_t budget = SIZE_MAX;
};

// A part of the pipeline: its weights and, when the card has no room for all of them, the blocks that wait in system
// memory and take turns on the card (lent_blocks.h). A part that fits runs as before.
class Part {
 public:
  Part(Weights& weights, ggml_backend* backend, Streaming streaming)
      : weights_(weights), backend_(backend), streaming_(streaming) {
    streaming_.allowed = streaming_.allowed && LentBlocks::can_compute_parts(backend);
    // Without streaming, a CPU that is short of memory reads from the file's mapping instead (Weights).
    auto* device = ggml_backend_get_device(backend);
    if (ggml_backend_dev_type(device) != GGML_BACKEND_DEVICE_TYPE_CPU) return;
    size_t free = 0, total = 0;
#ifdef _WIN32
    ggml_backend_dev_memory(device, &free, &total);
#else
    free = ltx25::memory_left("/proc/meminfo", "/proc/self/cgroup", "/sys/fs/cgroup", &total);
    if (!free) ggml_backend_dev_memory(device, &free, &total);  // no /proc: a Mac
#endif
    weights_.read_in_place(weights.bytes() + (size_t{4} << 30) > free);
  }

  // The weights alone, ahead of any graph.
  void load() {
    if (!lender_ && !(fits() && weights_.load()) && !streaming_.allowed)
      throw std::runtime_error("Wan weights do not fit on the device");
  }

  // The weights (all, or those that fit) and the memory of `graph`.
  void prepare(Graph& graph, GpuScratch& scratch) {
    const char* missing = "Wan weights do not fit on the device";
    if (!lender_ && fits() && weights_.load() && !(missing = graph.try_allocate(backend_, scratch))) {
      if (weights_.bytes() + size(graph) <= streaming_.budget) return;
      missing = "the Wan part is over the offload budget";
    }
    if (!streaming_.allowed) {
      if (missing == std::string_view("the Wan part is over the offload budget")) return;
      throw std::runtime_error(missing);
    }
    if (!lender_) {
      graph.release();
      weights_.unload();
      if (!weights_.load(false)) throw std::runtime_error("Wan weights do not fit on the device");
      lender_ = std::make_unique<LentBlocks>(backend_, weights_.lend_source());
      if (!lender_->lend()) throw std::runtime_error("Wan weights do not fit on the device");
    }
    while (!lender_->reserve_places() || (missing = graph.try_allocate(backend_, scratch))) {
      graph.release();
      lender_->free_places();
      if (!lender_->lend()) throw std::runtime_error(missing ? missing : "Wan weights do not fit on the device");
    }
    if (streaming_.budget != SIZE_MAX) lender_->hold(streaming_.budget - std::min(streaming_.budget, size(graph)), true);
  }

  void compute(Graph& graph, GpuScratch& scratch) {
    if (!lender_ || !lender_->lent()) return graph.compute(backend_, scratch);
    if (!lender_->compute(graph.graph)) throw std::runtime_error("Wan graph execution failed");
    scratch.ran(graph.graph);
  }

  void unload() {
    lender_.reset();
    weights_.unload();
  }

  size_t lent() const { return lender_ ? lender_->lent() : 0; }

 private:
  // False only to save the time of a load that would fail part way through.
  bool fits() const {
    if (!streaming_.allowed) return true;
    size_t free = 0, total = 0;
    ggml_backend_dev_memory(ggml_backend_get_device(backend_), &free, &total);
    return weights_.bytes() <= free;
  }
  static size_t size(Graph& graph) { return ggml_gallocr_get_buffer_size(graph.memory.get(), 0); }

  Weights& weights_;
  ggml_backend* backend_;
  Streaming streaming_;
  std::unique_ptr<LentBlocks> lender_;
};

}  // namespace vc::media::wan

namespace vc::media {

// umT5-XXL: the prompt's token states, [4096, tokens]. Up to 512 tokens, the publisher's limit.
class Umt5 {
 public:
  // tokenizer: a GGUF with the umT5 vocabulary (the llama.cpp-style encoder files carry it too).
  Umt5(const std::filesystem::path& file, const std::filesystem::path& tokenizer, ggml_backend* backend,
       wan::Streaming streaming = {});
  ~Umt5();
  std::vector<int> tokenize(const std::string& prompt) const;
  std::vector<float> encode(const std::vector<int>& ids, GpuScratch& scratch);
  void load();
  void unload();

 private:
  struct Impl;
  std::unique_ptr<Impl> impl_;
};

// The Wan 2.1 VAE decoder. It turns one latent frame after the other into pixels (1 frame, then 4 each) and keeps what
// the next frame's convolutions need.
class WanVae {
 public:
  WanVae(const std::filesystem::path& file, ggml_backend* backend);
  ~WanVae();
  // latent: [width, height, frames, 16], as the transformer makes it. Result: [8 width, 8 height, 3, 4 frames - 3].
  std::vector<float> decode(const std::vector<float>& latent, int64_t width, int64_t height, int64_t frames,
                            GpuScratch& scratch, const std::function<void()>& cancel);
  void load();
  void unload();

 private:
  struct Impl;
  std::unique_ptr<Impl> impl_;
};

}  // namespace vc::media

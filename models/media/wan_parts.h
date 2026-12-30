// What the three parts of wan.h share: their weights and graph helpers.
#pragma once

#include "gpu_scratch.h"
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
class Weights {
 public:
  Weights(const std::filesystem::path& file, ggml_backend* backend) : file_(file, true), tensors_(new_context(2048)), backend_(backend) {}

  const MiniMaxH3Weight& source(const std::string& name) const { return file_.at(name); }
  bool contains(const std::string& name) const { return file_.contains(name); }

  // The file's tensor as it is, with `shape` in place of its own when given (same element count).
  ggml_tensor* at(const std::string& name, std::vector<int64_t> shape = {}) {
    const auto& from = file_.at(name);
    if (shape.empty()) shape.assign(from.shape.begin(), from.shape.begin() + from.dimensions);
    auto* tensor = ggml_new_tensor(tensors_.get(), from.type, int(shape.size()), shape.data());
    if (ggml_nbytes(tensor) != from.bytes) throw std::runtime_error("Wan weight has the wrong size: " + name);
    pending_.push_back({tensor, &from, {}});
    return tensor;
  }

  // A tensor that `fill` writes from the file's bytes.
  ggml_tensor* made(const std::string& name, std::vector<int64_t> shape,
                    std::function<void(const MiniMaxH3Weight&, uint8_t*)> fill) {
    const auto& from = file_.at(name);
    auto* tensor = ggml_new_tensor(tensors_.get(), from.type, int(shape.size()), shape.data());
    pending_.push_back({tensor, &from, std::move(fill)});
    return tensor;
  }

  void load() {
    if (buffer_) return;
    for (auto& entry : pending_) entry.tensor->data = nullptr, entry.tensor->buffer = nullptr;
    buffer_.reset(ggml_backend_alloc_ctx_tensors(tensors_.get(), backend_));
    if (!buffer_) throw std::runtime_error("Wan weights do not fit on the device");
    ggml_backend_buffer_set_usage(buffer_.get(), GGML_BACKEND_BUFFER_USAGE_WEIGHTS);
    parallel_load(pending_.size(), 8, [&] {
      return [this](size_t i) {
        const auto& [tensor, from, fill] = pending_[i];
        if (!fill) {
          ggml_backend_tensor_set(tensor, from->data, 0, from->bytes);
        } else {
          std::vector<uint8_t> bytes(ggml_nbytes(tensor));
          fill(*from, bytes.data());
          ggml_backend_tensor_set(tensor, bytes.data(), 0, bytes.size());
        }
        file_.release(*from);
      };
    });
  }

  void unload() { buffer_.reset(); }

 private:
  struct Entry {
    ggml_tensor* tensor;
    const MiniMaxH3Weight* source;
    std::function<void(const MiniMaxH3Weight&, uint8_t*)> fill;
  };
  MiniMaxH3Weights file_;
  Context tensors_;
  Buffer buffer_{nullptr, &ggml_backend_buffer_free};
  ggml_backend* backend_;
  std::vector<Entry> pending_;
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

  void allocate(ggml_backend* backend, GpuScratch& scratch) {
    memory.reset(ggml_gallocr_new(ggml_backend_get_default_buffer_type(backend)));
    if (!ggml_gallocr_alloc_graph(memory.get(), graph)) throw std::runtime_error("Wan graph does not fit on the device");
    if (!scratch.fits(graph)) throw std::runtime_error("Wan scratch memory does not fit on the device");
  }

  void compute(ggml_backend* backend, GpuScratch& scratch) {
    if (ggml_backend_graph_compute(backend, graph) != GGML_STATUS_SUCCESS)
      throw std::runtime_error("Wan graph execution failed");
    scratch.ran(graph);
  }
};

}  // namespace vc::media::wan

namespace vc::media {

// umT5-XXL: the prompt's token states, [4096, tokens]. Up to 512 tokens, the publisher's limit.
class Umt5 {
 public:
  // tokenizer: a GGUF with the umT5 vocabulary (the llama.cpp-style encoder files carry it too).
  Umt5(const std::filesystem::path& file, const std::filesystem::path& tokenizer, ggml_backend* backend);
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

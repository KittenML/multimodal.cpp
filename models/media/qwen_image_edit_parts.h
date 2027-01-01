// What the three parts of qwen_image_edit.h share.
#pragma once

#include "gpu_scratch.h"
#include "lent_blocks.h"
#include "single_stream_dit.h"  // Weights, Context
#include "wan_parts.h"          // weights of any rank

#include <cstdint>
#include <filesystem>
#include <functional>
#include <memory>
#include <span>
#include <string>
#include <vector>

namespace vc::media::edit {

using dit::Buffer;
using dit::Context;
using dit::Weights;
using Allocator = std::unique_ptr<ggml_gallocr, decltype(&ggml_gallocr_free)>;

constexpr size_t kGraphNodes = 16384;

// A graph and its context. The graphs of one request run one after another, so they share `memory`.
struct Graph {
  Context context = dit::context(kGraphNodes);
  ggml_cgraph* graph = ggml_new_graph_custom(context.get(), kGraphNodes, false);
  std::vector<ggml_tensor*> computed;  // the tensors that live in graph memory, noted at the first allocation
  ggml_context* c() const { return context.get(); }

  ggml_tensor* input(ggml_type type, int64_t a, int64_t b = 1, int64_t d = 1) {
    auto* result = ggml_new_tensor_3d(c(), type, a, b, d);
    ggml_set_input(result);
    return result;
  }
  ggml_tensor* output(ggml_tensor* result) {
    ggml_set_output(result);
    ggml_build_forward_expand(graph, result);
    return result;
  }
};

inline void set(ggml_tensor* tensor, const void* data) { ggml_backend_tensor_set(tensor, data, 0, ggml_nbytes(tensor)); }
inline std::vector<float> get(const ggml_tensor* tensor) {
  std::vector<float> result(size_t(ggml_nelements(tensor)));
  ggml_backend_tensor_get(tensor, result.data(), 0, ggml_nbytes(tensor));
  return result;
}

// The device of one model, and the graph memory its parts take turns in.
struct Device {
  explicit Device(ggml_backend* device)
      : backend(device), memory(ggml_gallocr_new(ggml_backend_get_default_buffer_type(device)), &ggml_gallocr_free),
        scratch(device) {
    if (!memory) throw std::runtime_error("Qwen Image Edit graph allocator failed");
  }
  bool cpu() const { return ggml_backend_dev_type(ggml_backend_get_device(backend)) == GGML_BACKEND_DEVICE_TYPE_CPU; }
  size_t free() const {
    size_t free = 0, total = 0;
    ggml_backend_dev_memory(ggml_backend_get_device(backend), &free, &total);
    return free;
  }
  // False when the device has no room for the graph's tensors and scratch. A graph that runs again is given its memory
  // anew: what it had may be gone, grown for another graph or given back for weights.
  bool allocate(Graph& g) {
    if (g.computed.empty()) {
      const auto note = [&g](ggml_tensor* tensor) {
        if (tensor && !tensor->data) g.computed.push_back(tensor);
      };
      for (int i = 0; i < ggml_graph_n_nodes(g.graph); ++i) {
        auto* node = ggml_graph_node(g.graph, i);
        note(node);
        for (auto* source : node->src) note(source);
      }
    }
    for (auto* tensor : g.computed) tensor->data = nullptr, tensor->buffer = nullptr;
    if (!ggml_gallocr_alloc_graph(memory.get(), g.graph)) {
      release_memory();  // after a failed reservation the allocator takes it that it has the room
      return false;
    }
    return scratch.fits(g.graph);
  }
  void compute(ggml_cgraph* graph) {
    if (ggml_backend_graph_compute(backend, graph) != GGML_STATUS_SUCCESS)
      throw std::runtime_error("Qwen Image Edit graph execution failed");
    scratch.ran(graph);
  }
  // Gives the graph memory back, for weights that need its room.
  void release_memory() {
    memory.reset(ggml_gallocr_new(ggml_backend_get_default_buffer_type(backend)));
  }

  ggml_backend* backend;
  Allocator memory;
  GpuScratch scratch;
};

// The Qwen-Image VAE on one picture: its convolutions over time keep only the slice that sees the present frame (the
// converter drops the rest), so it is a 2D VAE. Pictures and latents are [width, height, channels].
class Vae {
 public:
  Vae(const std::filesystem::path& file, ggml_backend* backend);
  // The posterior mode of an RGB picture in [-1, 1]: [width / 8, height / 8, 16], not normalised.
  std::vector<float> encode(Device& device, const std::vector<float>& picture, int width, int height);
  // RGB in [-1, 1] from a latent that is not normalised.
  std::vector<float> decode(Device& device, const std::vector<float>& latent, int width, int height);

 private:
  wan::Weights weights_;  // the convolution kernels have four dimensions
  std::vector<std::pair<std::string, ggml_tensor*>> tensors_;
  ggml_tensor* at(const std::string& name) const;
  struct Builder;
};

// Qwen2.5-VL: its vision tower and its language model up to the last norm.
class Conditioner {
 public:
  Conditioner(const std::filesystem::path& file, ggml_backend* backend);
  ~Conditioner();
  size_t bytes() const;  // of its weights on the device
  bool loaded() const;
  bool load(size_t room);  // false: the device has no room
  void unload();

  // One picture's patches [1176, patches] (merge-block order), `rows` x `columns` patches: [3584, patches / 4].
  std::vector<float> see(Device& device, const std::vector<float>& patches, int rows, int columns);
  // The last layer's normalised states [3584, tokens] of `ids`. `pictures`: the states of each picture for its run of
  // image tokens, with the run's start and its merged rows and columns.
  struct Picture {
    size_t first;
    int rows, columns;
    const std::vector<float>* states;
  };
  std::vector<float> read(Device& device, std::span<const int32_t> ids, std::span<const Picture> pictures);

 private:
  struct Impl;
  std::unique_ptr<Impl> impl_;
};

// Patch grid of one latent of the sequence: the target, then each reference picture.
struct Grid {
  int rows, columns;
};

class Transformer {
 public:
  static constexpr int kBlocks = 60;

  Transformer(const std::filesystem::path& file, ggml_backend* backend);
  ~Transformer();

  // Makes the blocks ready: all on the device when they fit beside `spare`, else, on NVIDIA with `lend`, partly in
  // system memory. budget: what the model may take, 0 for what is free.
  void load(Device& device, size_t spare, bool lend, size_t budget);
  void unload();
  bool loaded() const;
  size_t bytes() const;  // of all blocks' weights

  // The modulations of the schedule (sigmas without the final 0): computed once per schedule and kept.
  void schedule(Device& device, std::span<const float> sigmas);

  struct Pass;  // one prompt's graph
  std::shared_ptr<Pass> build(Device& device, std::span<const Grid> grids, int text_tokens);
  // The velocity [64, target tokens] at step `step` of the schedule. latents [64, image tokens], text [3584, tokens].
  std::vector<float> run(Device& device, Pass& pass, int step, const std::vector<float>& latents,
                         const std::vector<float>& text, const std::function<void()>& check_cancel);

 private:
  struct Impl;
  std::unique_ptr<Impl> impl_;
};

}  // namespace vc::media::edit

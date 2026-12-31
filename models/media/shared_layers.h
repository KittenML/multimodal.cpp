#pragma once

#include "gpu_queue.h"
#include "radeon.h"

#include <ggml-alloc.h>
#include <ggml-backend.h>
#include <ggml.h>

#include <algorithm>
#include <memory>
#include <span>
#include <stdexcept>
#include <string>
#include <vector>

namespace vc::media {

// Transformer layers that take turns in one place on the card. Their weights wait in page-locked host memory, and while the
// layers between two of them compute, a second queue copies the next one in. Every layer has tensors of its own for the
// graph, all at the same address. The graph runs in parts (tools/image_ggml_hip_wmma.patch), on the cards of radeon.h only.
class SharedLayers {
 public:
  // The nodes [first, last) of a graph that belong to a layer.
  struct Nodes {
    int first, last;
  };

  static bool supported(ggml_backend* backend) {
    return is_recent_radeon(ggml_backend_get_device(backend)) && supports_sections(backend);
  }

  static bool supports_sections(ggml_backend* backend) { return part_of(backend) != nullptr; }

  // Evenly spread over `count` layers, away from both ends.
  static std::vector<int> positions(int shared, int count) {
    std::vector<int> result;
    for (int i = 0; i < shared; ++i) result.push_back((2 * i + 1) * count / (2 * shared));
    return result;
  }

  // layers[i] points to the fields that hold the host tensors of layer i, the same types and sizes in every layer. They get
  // the card's tensors instead. copies: a second backend of the same card to reuse, or null to make one.
  SharedLayers(ggml_backend* backend, std::vector<std::vector<ggml_tensor**>> layers, ggml_backend* copies = nullptr)
      : backend_(backend), part_(part_of(backend)), copies_(copies),
        join_(is_recent_radeon(ggml_backend_get_device(backend))) {
    auto* device = ggml_backend_get_device(backend);
    if (!copies) {
      own_copies_.reset(ggml_backend_dev_init(device, nullptr));
      copies_ = own_copies_.get();
    }
    copied_.reset(ggml_backend_event_new(device));
    used_.reset(ggml_backend_event_new(device));
    if (!part_ || !copies_ || !copied_ || !used_ || !create_queue(copies_))
      throw std::runtime_error("no memory on the device for a second queue");
    card_.reset(ggml_init({layers.size() * layers.front().size() * ggml_tensor_overhead(), nullptr, true}));
    if (!card_) throw std::runtime_error("shared layers: out of memory");
    // Registered Radeon weights share a host allocation and can be coalesced in address order.
    // CUDA host buffers can span separate allocations. Pair their tensors by field instead.
    if (join_)
      for (auto& layer : layers)
        std::sort(layer.begin(), layer.end(), [](auto** a, auto** b) { return (*a)->data < (*b)->data; });
    std::vector<ggml_tensor*> place;
    for (auto** field : layers.front()) place.push_back(ggml_dup_tensor(card_.get(), *field));
    buffer_.reset(ggml_backend_alloc_ctx_tensors(card_.get(), backend));
    if (!buffer_) throw std::runtime_error("shared layers do not fit on the device");
    ggml_backend_buffer_set_usage(buffer_.get(), GGML_BACKEND_BUFFER_USAGE_WEIGHTS);
    for (const auto& layer : layers) {
      if (layer.size() != place.size()) throw std::runtime_error("shared layer field count does not match the slot");
      auto& uploads = layers_.emplace_back();
      for (size_t i = 0; i < layer.size(); ++i) {
        auto*& field = *layer[i];
        if (!ggml_are_same_shape(field, place[i]) || field->type != place[i]->type)
          throw std::runtime_error("shared layers must have one type and size: " + std::string(field->name) +
                                   " is incompatible with slot field " + std::string(place[i]->name));
        auto* tensor = &layer == &layers.front() ? place[i] : ggml_dup_tensor(card_.get(), field);
        tensor->buffer = place[i]->buffer;
        tensor->data = place[i]->data;
        ggml_set_name(tensor, field->name);
        uploads.push_back({field->data, tensor});
        field = tensor;
      }
    }
  }

  ~SharedLayers() {
    ggml_backend_synchronize(copies_);
    ggml_backend_synchronize(backend_);
  }
  SharedLayers(const SharedLayers&) = delete;
  SharedLayers& operator=(const SharedLayers&) = delete;

  size_t size() const { return layers_.size(); }

  // Computes the graph; nodes[i] are those of layer i, in graph order.
  bool compute(ggml_cgraph* graph, std::span<const Nodes> nodes) {
    if (nodes.size() != layers_.size()) throw std::logic_error("shared layers: nodes missing");
    int at = 0;
    const auto run = [&](int last) {
      const bool ran = at == last || part_(backend_, graph, at, last) == GGML_STATUS_SUCCESS;
      at = last;
      return ran;
    };
    bool good = true;
    for (size_t i = 0; good && i < layers_.size(); ++i) {
      good = run(nodes[i].first);
      // The CPU waits for both queues here. With the wait left to the card, or the copy started behind work that is already
      // queued, the first step of every picture took 50 to 60 ms longer (RX 7900 XTX, WSL2).
      ggml_backend_synchronize(backend_);
      if (present_ != int(i)) copy(i);
      ggml_backend_event_synchronize(copied_.get());
      good = good && run(nodes[i].last);
      ggml_backend_event_record(used_.get(), backend_);
      ggml_backend_event_wait(copies_, used_.get());
      copy((i + 1) % layers_.size());
    }
    good = good && run(ggml_graph_n_nodes(graph));
    ggml_backend_synchronize(backend_);
    if (!good) present_ = -1;
    return good;
  }

 private:
  using Part = ggml_status (*)(ggml_backend_t, ggml_cgraph*, int, int);
  static Part part_of(ggml_backend* backend) {
    auto* device = ggml_backend_get_device(backend);
    auto* registry = device ? ggml_backend_dev_backend_reg(device) : nullptr;
    return registry ? reinterpret_cast<Part>(ggml_backend_reg_get_proc_address(registry, "ggml_backend_graph_compute_part")) : nullptr;
  }
  void copy(size_t layer) {
    upload_async(copies_, layers_[layer], join_);
    ggml_backend_event_record(copied_.get(), copies_);
    present_ = int(layer);
  }

  struct Free {
    void operator()(ggml_backend* backend) const { ggml_backend_free(backend); }
    void operator()(ggml_backend_event* event) const { ggml_backend_event_free(event); }
    void operator()(ggml_context* context) const { ggml_free(context); }
    void operator()(ggml_backend_buffer* buffer) const { ggml_backend_buffer_free(buffer); }
  };
  ggml_backend* backend_;
  Part part_;
  std::unique_ptr<ggml_backend, Free> own_copies_;
  ggml_backend* copies_;
  bool join_;
  std::unique_ptr<ggml_backend_event, Free> copied_, used_;
  std::unique_ptr<ggml_context, Free> card_;
  std::unique_ptr<ggml_backend_buffer, Free> buffer_;
  std::vector<std::vector<Upload>> layers_;
  int present_ = -1;  // the layer that is on the card, or on its way
};

}  // namespace vc::media

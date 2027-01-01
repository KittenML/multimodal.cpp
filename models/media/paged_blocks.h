#pragma once

#include "ltx25_cuda/memory_left.h"
#include "parallel_load.h"
#include "vc/ggml_finish.h"

#include <ggml-alloc.h>
#include <ggml-backend.h>
#include <ggml.h>

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <functional>
#include <memory>
#include <stdexcept>
#include <string_view>
#include <thread>
#include <unordered_map>
#include <utility>
#include <vector>

#if defined(__APPLE__)
#include <TargetConditionals.h>
#if TARGET_OS_IOS
#include <os/proc.h>
#endif
#endif

#if !defined(_WIN32)
#include <sys/mman.h>
#include <unistd.h>
#endif

namespace vc::media {

// Apple GPUs and CPUs use the computer's memory: moving a block from one place in it to another gains nothing.
inline bool shares_memory(ggml_backend* backend) {
  auto* device = ggml_backend_get_device(backend);
  return ggml_backend_dev_type(device) == GGML_BACKEND_DEVICE_TYPE_CPU ||
         std::string_view(ggml_backend_reg_name(ggml_backend_dev_backend_reg(device))) == "MTL";
}

// The memory left for weights and work on such a device. A CPU's is what the system can give without swapping (a
// container's limit counts). Use Metal's working-set budget on an Apple GPU and honor an iOS app's own budget too.
inline size_t free_shared_memory(ggml_backend* backend) {
  auto* device = ggml_backend_get_device(backend);
  size_t free = 0, total = 0;
#ifndef _WIN32
  if (ggml_backend_dev_type(device) == GGML_BACKEND_DEVICE_TYPE_CPU)
    if (const size_t left = ltx25::memory_left("/proc/meminfo", "/proc/self/cgroup", "/sys/fs/cgroup", &total)) return left;
#endif
  ggml_backend_dev_memory(device, &free, &total);
#if defined(__APPLE__) && TARGET_OS_IOS
  const size_t app_free = os_proc_available_memory();
  return free ? std::min(free, app_free) : app_free;
#else
  return free;
#endif
}

// One weight of a transformer block that stays in the model file.
struct PagedTensor {
  ggml_tensor* tensor;  // declared, without memory
  const uint8_t* file;  // its bytes in the mapped file
  size_t bytes;         // of the file
  // Set: the tensor is not the file's bytes but this rewrite of them, made each time the block runs.
  std::function<void(uint8_t* to)> fill;
};

// Transformer blocks whose weights are larger than the memory they would take, on a device that shares the computer's
// memory (an Apple GPU or a CPU). Nothing is copied: each tensor points at the model file's own mapped pages, which the
// system reads when they are used and drops, unwritten, when it needs the memory. The graph runs one block at a time
// (ggml_backend_graph_compute_part), so that a GPU holds only the block it computes, and the next block's pages are read
// ahead meanwhile. Rewritten tensors share one place, as large as the largest block's. The kernels and the numbers are
// those of the ordinary run.
class PagedBlocks {
 public:
  static bool supported(ggml_backend* backend) {
    return proc<Part>(backend, "ggml_backend_graph_compute_part") &&
           (is_cpu(backend) || proc<Pageable>(backend, "ggml_backend_buffer_pageable_from_ptr"));
  }

  // The file must stay mapped as long as this object.
  PagedBlocks(ggml_backend* backend, std::vector<std::vector<PagedTensor>> blocks)
      : backend_(backend), part_(proc<Part>(backend, "ggml_backend_graph_compute_part")) {
    if (!supported(backend)) throw std::runtime_error("this device cannot read weights from the model file while it runs");
    size_t largest = 0, made = 0;
    auto* type = ggml_backend_get_default_buffer_type(backend_);
    for (const auto& block : blocks) {
      size_t bytes = 0;
      for (const auto& weight : block) {
        largest = std::max(largest, ggml_nbytes(weight.tensor));
        if (weight.fill) bytes += GGML_PAD(ggml_backend_buft_get_alloc_size(type, weight.tensor), ggml_backend_buft_get_alignment(type));
      }
      made = std::max(made, bytes);
    }
    if (made) {
      place_.reset(ggml_backend_buft_alloc_buffer(type, made));
      if (!place_) throw std::runtime_error("no memory for a block's rewritten weights");
      ggml_backend_buffer_set_usage(place_.get(), GGML_BACKEND_BUFFER_USAGE_WEIGHTS);
    }
    blocks_.reserve(blocks.size());
    for (auto& weights : blocks) {
      auto& block = blocks_.emplace_back();
      for (auto& weight : weights) (weight.fill ? block.made : block.mapped).push_back(std::move(weight));
      map(block, largest);
      place_made(block);
    }
  }
  PagedBlocks(const PagedBlocks&) = delete;
  PagedBlocks& operator=(const PagedBlocks&) = delete;
  ~PagedBlocks() {
    ggml_backend_synchronize(backend_);
    for (auto& block : blocks_) {
      for (auto* weights : {&block.mapped, &block.made})
        for (auto& weight : *weights) weight.tensor->buffer = nullptr, weight.tensor->data = nullptr;
    }
  }

  // Computes an allocated graph that reads these blocks, and waits for it.
  void compute(ggml_cgraph* graph) {
    std::unordered_map<const ggml_tensor*, size_t> owner;
    for (size_t b = 0; b < blocks_.size(); ++b)
      for (const auto* weights : {&blocks_[b].mapped, &blocks_[b].made})
        for (const auto& weight : *weights) owner.emplace(weight.tensor, b);
    const int nodes = ggml_graph_n_nodes(graph);
    std::vector<int> first(blocks_.size(), -1), last(blocks_.size(), -1);
    for (int i = 0; i < nodes; ++i)
      for (const auto* source : ggml_graph_node(graph, i)->src) {
        for (const auto* read = source; read; read = read->view_src) {
          const auto found = owner.find(read);
          if (found == owner.end()) continue;
          if (first[found->second] < 0) first[found->second] = i;
          last[found->second] = i;
        }
      }
    std::vector<std::pair<int, size_t>> turns;  // first node, block
    for (size_t b = 0; b < blocks_.size(); ++b)
      if (first[b] >= 0) turns.emplace_back(first[b], b);
    std::sort(turns.begin(), turns.end());
    for (size_t j = 0; j + 1 < turns.size(); ++j)
      if (!blocks_[turns[j].second].made.empty() && last[turns[j].second] >= turns[j + 1].first)
        throw std::logic_error("blocks with rewritten weights overlap in the graph");
    std::vector<int> cuts{0};
    for (const auto& [node, block] : turns)
      if (node > cuts.back()) cuts.push_back(node);
    cuts.push_back(nodes);

    std::thread ahead;
    struct Join {
      std::thread& thread;
      ~Join() {
        if (thread.joinable()) thread.join();
      }
    } join{ahead};
    size_t turn = 0;
    for (size_t p = 0; p + 1 < cuts.size(); ++p) {
      const int begin = cuts[p], end = cuts[p + 1];
      if (ahead.joinable()) ahead.join();
      for (; turn < turns.size() && turns[turn].first < end; ++turn) fill(blocks_[turns[turn].second]);
      if (turn < turns.size()) ahead = std::thread(read_ahead, std::cref(blocks_[turns[turn].second].mapped));
      const bool good = part_(backend_, graph, begin, end) == GGML_STATUS_SUCCESS;
      if (!vc::ggml_finish(backend_) || !good) throw std::runtime_error("graph execution failed with the weights read from the file");
    }
  }

 private:
  using Part = ggml_status (*)(ggml_backend_t, ggml_cgraph*, int, int);
  using Pageable = ggml_backend_buffer_t (*)(ggml_backend_dev_t, void*, size_t, size_t);
  using Buffer = std::unique_ptr<ggml_backend_buffer, decltype(&ggml_backend_buffer_free)>;
  struct Block {
    std::vector<PagedTensor> mapped, made;
    std::vector<Buffer> maps;  // over the file's pages
  };

  template <class F>
  static F proc(ggml_backend* backend, const char* name) {
    auto* device = ggml_backend_get_device(backend);
    auto* registry = device ? ggml_backend_dev_backend_reg(device) : nullptr;
    return registry ? reinterpret_cast<F>(ggml_backend_reg_get_proc_address(registry, name)) : nullptr;
  }
  static bool is_cpu(ggml_backend* backend) {
    return ggml_backend_dev_type(ggml_backend_get_device(backend)) == GGML_BACKEND_DEVICE_TYPE_CPU;
  }
  static size_t page() {
#if defined(_WIN32)
    return 4096;
#else
    return size_t(sysconf(_SC_PAGESIZE));
#endif
  }

  static void attach(ggml_tensor* tensor, ggml_backend_buffer* buffer, const void* data) {
    ggml_backend_buffer_set_usage(buffer, GGML_BACKEND_BUFFER_USAGE_WEIGHTS);
    if (ggml_backend_tensor_alloc(buffer, tensor, const_cast<void*>(data)) != GGML_STATUS_SUCCESS)
      throw std::runtime_error("could not place a weight on the model file's pages");
  }

  // One buffer over each run of the block's tensors that lie together in the file.
  void map(Block& block, size_t largest) {
    auto weights = block.mapped;
    std::sort(weights.begin(), weights.end(), [](const auto& a, const auto& b) { return a.file < b.file; });
    constexpr size_t kGap = size_t(64) << 10;
    for (size_t first = 0, next; first < weights.size(); first = next) {
      const auto begin = reinterpret_cast<uintptr_t>(weights[first].file);
      auto end = begin + weights[first].bytes;
      for (next = first + 1; next < weights.size() && reinterpret_cast<uintptr_t>(weights[next].file) <= end + kGap; ++next)
        end = std::max(end, reinterpret_cast<uintptr_t>(weights[next].file) + weights[next].bytes);
      // to the end of its page, which the mapping has too: the last tensor's rounded size may pass its bytes
      end = (end + page() - 1) / page() * page();
      auto* data = reinterpret_cast<void*>(begin);
      Buffer buffer(is_cpu(backend_) ? ggml_backend_cpu_buffer_from_ptr(data, end - begin)
                                     : proc<Pageable>(backend_, "ggml_backend_buffer_pageable_from_ptr")(
                                           ggml_backend_get_device(backend_), data, end - begin, largest),
                    &ggml_backend_buffer_free);
      if (!buffer) throw std::runtime_error("could not address the weights in the model file");
      for (size_t i = first; i < next; ++i) attach(weights[i].tensor, buffer.get(), weights[i].file);
      block.maps.push_back(std::move(buffer));
    }
  }

  // Each block's rewritten tensors, laid out from the start of the shared place.
  void place_made(Block& block) {
    if (block.made.empty()) return;
    auto places = ggml_tallocr_new(place_.get());
    for (const auto& weight : block.made) {
      weight.tensor->buffer = nullptr, weight.tensor->data = nullptr;
      if (ggml_tallocr_alloc(&places, weight.tensor) != GGML_STATUS_SUCCESS) throw std::runtime_error("block layout failed");
    }
  }

  // Rewrites the block's tensors into the place, on several threads: 105 MB per Wan2.2 A14B Q8_0 block.
  void fill(Block& block) {
    if (block.made.empty()) return;
    const bool host = ggml_backend_buffer_is_host(place_.get());
    std::vector<std::vector<uint8_t>> bytes(host ? 0 : block.made.size());
    parallel_load(block.made.size(), 8, [&] {
      return [&](size_t i) {
        const auto& weight = block.made[i];
        if (host) return weight.fill(static_cast<uint8_t*>(weight.tensor->data));
        bytes[i].resize(ggml_nbytes(weight.tensor));
        weight.fill(bytes[i].data());
      };
    });
    for (size_t i = 0; i < bytes.size(); ++i) ggml_backend_tensor_set(block.made[i].tensor, bytes[i].data(), 0, bytes[i].size());
  }

  // Brings the block's pages in from the disk when they are not in memory. Faults one page at a time read a few pages
  // each, one after the other: an M1's SSD then gave 0.2 GB/s. So the system is first told the whole ranges
  // (MADV_WILLNEED), which it reads in large pieces, and several threads then wait for different weights at once.
  static void read_ahead(const std::vector<PagedTensor>& weights) {
#ifndef _WIN32
    const auto page = size_t(sysconf(_SC_PAGESIZE));
    for (const auto& weight : weights) {
      const auto begin = reinterpret_cast<uintptr_t>(weight.file) / page * page;
      madvise(reinterpret_cast<void*>(begin), reinterpret_cast<uintptr_t>(weight.file) + weight.bytes - begin,
              MADV_WILLNEED);  // advice only: a failure leaves the reads to the loop below
    }
#endif
    parallel_load(weights.size(), 8, [&weights] {
      return [&weights](size_t i) {
        const volatile uint8_t* bytes = weights[i].file;
        for (size_t at = 0; at < weights[i].bytes; at += 4096) (void)bytes[at];
      };
    });
  }

  ggml_backend* backend_;
  Part part_;
  std::vector<Block> blocks_;
  Buffer place_{nullptr, &ggml_backend_buffer_free};  // of the rewritten tensors
};

}  // namespace vc::media

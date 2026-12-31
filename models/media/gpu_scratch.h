#pragma once

#include "dit_ops.h"
#include "radeon.h"

#include <ggml-backend.h>

#include <algorithm>
#include <bitset>
#include <cstddef>
#include <memory>
#include <mutex>
#include <span>
#include <string_view>
#include <unordered_map>

namespace vc::media {

// GGML's CUDA and ROCm backends take scratch for some operations from a pool that grows while a graph runs, and load the
// kernels of an operation onto the card at its first use. They end the process when there is no memory for either. This
// checks for that memory before a graph runs, so a full card fails one request instead.
class GpuScratch {
 public:
  explicit GpuScratch(ggml_backend* backend) : backend_(backend) {
    const std::string_view name = ggml_backend_name(backend);
    rocm_ = name.starts_with("ROCm");
    pooled_ = rocm_ || name.starts_with("CUDA");
    recent_radeon_ = is_recent_radeon(ggml_backend_get_device(backend));
    const int capability = dit_compute_capability(backend);
    fp32_bf16_ = !rocm_ && capability > 0 && capability < 800;  // before Ampere
  }

  // Whether the card has room for the blocks and kernels still missing to run `graphs` one after another. Call it when the
  // graphs' own memory is allocated, and ran() after the graphs.
  bool fits(ggml_cgraph* graph) { return fits({&graph, 1}); }
  bool fits(std::span<ggml_cgraph* const> graphs) {
    notice_releases();
    const auto need = needed(graphs);
    // Nothing to do when a graph that asked for as much has run before: the pool has the blocks.
    size_t growth = 0;
    if (need.convolution > had_.convolution || need.input > had_.input) growth = need.convolution;
    if (need.other > had_.other || need.rest > had_.rest) growth = std::max({growth, need.other, need.rest});
    const size_t kernels = loaded(graphs) ? 0 : kKernels;
    if (growth == 0) return kernels == 0 || room(kernels);
    // The blocks before the largest one take less than that one. Where the driver's figure is in doubt, the check below takes
    // one block of the exact size instead: one of twice the size would raise the peak, by 1 GB for a FLUX.3 edit.
    if (recent_radeon_ ? reported(2 * growth + kernels) : room(2 * growth + kernels)) return true;
    // On a nearly full card the pool on AMD GPUs frees the blocks that are not in use, and the one on NVIDIA GPUs grows by the
    // difference. Count only on the padded input of a convolution: its size is exact, the others are upper bounds. An
    // operation's first block may occupy it, whatever its size, and the rest then needs new memory.
    const size_t most = std::max({need.convolution, need.other, need.rest});
    const size_t after_input = std::max(most > had_.input ? most - had_.input : 0, need.rest);
    const bool enough = room(most + kernels) || (had_.input > 0 && room(after_input + kernels));
    had_ = {};
    return enough;
  }

  // An upper bound of what the pool holds once `graph` has run, for a caller with a memory budget.
  size_t bytes(ggml_cgraph* graph) {
    notice_releases();
    const auto need = needed({&graph, 1});
    return std::max({need.convolution, need.other, need.rest, had_.convolution, had_.other, had_.rest});
  }

  // The same for kernels that are launched without a graph, before their first launch.
  bool fits_kernels() const { return !pooled_ || room(kKernels); }

  void ran(ggml_cgraph* graph) { ran({&graph, 1}); }
  void ran(std::span<ggml_cgraph* const> graphs) {
    notice_releases();
    const auto need = needed(graphs);
    had_ = {std::max(had_.convolution, need.convolution), std::max(had_.input, need.input), std::max(had_.other, need.other),
            std::max(had_.rest, need.rest)};
    launched(graphs);
  }
  // Gives the pool's blocks back to the card, before a graph that sets the request's peak memory and needs few of them. Other
  // objects for the same backend share the pool: they check for room again after this. Only on the cards of radeon.h. Time the
  // next request: under WSL2 the blocks can take up to 0.4 s to come back, as they did for Z-Image's text encoder on an
  // RX 9070 XT.
  void release() {
    auto* device = ggml_backend_get_device(backend_);
    if (!recent_radeon_) return;
    const auto release = reinterpret_cast<void (*)(ggml_backend*)>(
        ggml_backend_reg_get_proc_address(ggml_backend_dev_backend_reg(device), "ggml_backend_release_scratch"));
    if (release) release(backend_), releases(backend_, true);
  }

  // Only the kernels of `graphs` count as loaded, not their scratch: for graphs that take much less than the bound here.
  void launched(std::span<ggml_cgraph* const> graphs) {
    for (auto* graph : graphs) {
      for (int i = 0; i < ggml_graph_n_nodes(graph); ++i) loaded_.set(kernel(ggml_graph_node(graph, i)));
    }
  }

 private:
  // How often the pool of `backend` was given back.
  static size_t releases(const ggml_backend* backend, bool another = false) {
    static std::mutex mutex;
    static std::unordered_map<const ggml_backend*, size_t> counts;
    const std::lock_guard lock(mutex);
    return counts[backend] += another;
  }
  void notice_releases() {
    const auto now = releases(backend_);
    if (now != released_) had_ = {}, released_ = now;
  }

  static constexpr size_t kKernels = 96 << 20;  // the most that the kernels of a graph take on the card

  static size_t kernel(const ggml_tensor* node) {
    return size_t(node->op) * GGML_TYPE_COUNT + (node->src[0] ? node->src[0]->type : node->type);
  }
  bool loaded(std::span<ggml_cgraph* const> graphs) const {
    if (!pooled_) return true;
    for (auto* graph : graphs) {
      for (int i = 0; i < ggml_graph_n_nodes(graph); ++i) {
        if (!loaded_[kernel(ggml_graph_node(graph, i))]) return false;
      }
    }
    return true;
  }

  // The most that one operation takes: a convolution, its padded input alone, any other operation, and what any of them
  // takes after its first block.
  struct Need {
    size_t convolution = 0, input = 0, other = 0, rest = 0;
  };

  static constexpr size_t kDriver = 4 << 20;  // the driver rounds blocks up

  // Whether the free memory that the driver reports is clearly enough.
  bool reported(size_t bytes) const {
    size_t free = 0, total = 0;
    ggml_backend_dev_memory(ggml_backend_get_device(backend_), &free, &total);
    // A full Radeon card under WSL2 still reports free memory that it cannot give: 0.3 GB on an RX 7900 XTX and 1.8 GB on an
    // RX 9070 XT. There the last eighth of the card does not count; elsewhere half of the free memory does not.
    return free >= bytes + kDriver + (recent_radeon_ ? total / 8 : bytes + kDriver);
  }

  bool room(size_t bytes) const {
    // Taking the block to find out raises the process's peak memory on the card: by 1.2 GB for a 1024x1024 decode.
    if (reported(bytes)) return true;
    const std::unique_ptr<ggml_backend_buffer, decltype(&ggml_backend_buffer_free)> block(
        ggml_backend_buft_alloc_buffer(ggml_backend_get_default_buffer_type(backend_), bytes + kDriver), &ggml_backend_buffer_free);
    return block != nullptr;
  }

  Need needed(std::span<ggml_cgraph* const> graphs) const {
    Need most;
    if (!pooled_) return most;
    for (auto* graph : graphs) add(graph, most);
    if (!rocm_) most.rest = 0;  // the pool on NVIDIA GPUs is one block that grows
    return most;
  }

  void add(ggml_cgraph* graph, Need& most) const {
    constexpr size_t kPartialSums = 64 << 20;  // the most that attention, or a convolution over a small map, keeps
    constexpr int64_t kSmallMap = 8 << 20;     // values
    const auto rounded = [](size_t bytes) { return bytes + bytes / 20; };  // the pool on AMD GPUs adds 5% to every block
    for (int i = 0; i < ggml_graph_n_nodes(graph); ++i) {
      const auto* node = ggml_graph_node(graph, i);
      const auto *left = node->src[0], *right = node->src[1];
      size_t first = 0, rest = 0;
      if (node->op == GGML_OP_CONV_2D) {  // the padded input and an FP32 kernel, both in FP16
        const int64_t width = right->ne[0] + 2 * node->op_params[2], height = right->ne[1] + 2 * node->op_params[3];
        first = width * height * right->ne[2] * right->ne[3] * 2;
        if (left->type == GGML_TYPE_F32) rest = ggml_nelements(left) * 2;
        if (ggml_nelements(node) < kSmallMap) rest += kPartialSums;
      } else if (node->op == GGML_OP_FLASH_ATTN_EXT) {
        first = kPartialSums;
        if (rocm_) {  // the kernel for matrix units packs keys and values
          first = std::max<size_t>(first, ggml_nelements(right) * 2);
          rest = ggml_nelements(node->src[2]) * 2;
        }
      } else if (node->op != GGML_OP_MUL_MAT) {
        continue;
      } else if (fp32_bf16_ && left->type == GGML_TYPE_BF16) {  // ggml multiplies in FP32: weights 512 MiB at a time
        first = std::min<size_t>(ggml_nelements(left) * 4, size_t(512) << 20);
        rest = (right->type == GGML_TYPE_F32 ? 0 : ggml_nelements(right) * 4) +
               (node->type == GGML_TYPE_F32 ? 0 : ggml_nelements(node) * 4);
      } else if (ggml_prec_get_acc(node) == GGML_PREC_F32 && ggml_prec_get_src(node, 1) != GGML_PREC_F16) {
        if (left->type != GGML_TYPE_F32) first = ggml_nelements(left) * 4;
        if (right->type != GGML_TYPE_F32) (first ? rest : first) = ggml_nelements(right) * 4;
      } else if (left->type != GGML_TYPE_F32) {  // the converted input, and the result
        first = ggml_nelements(right) * 2;
        rest = ggml_nelements(node) * 2;
        if (rocm_ && ggml_is_quantized(left->type)) {  // unpacked weights (Q8_0 only on RDNA4), then the input
          rest = std::max(first, rest);
          first = ggml_nelements(left) * 2;
        }
      }
      first = rounded(first);
      rest = rounded(rest);
      auto& kind = node->op == GGML_OP_CONV_2D ? most.convolution : most.other;
      kind = std::max(kind, first + rest);
      if (node->op == GGML_OP_CONV_2D) most.input = std::max(most.input, first);
      most.rest = std::max(most.rest, rest);
    }
  }

  ggml_backend* backend_;
  bool rocm_, pooled_, recent_radeon_, fp32_bf16_;
  Need had_;  // of the graphs that have run
  size_t released_ = releases(backend_);  // when had_ was last right
  std::bitset<size_t(GGML_OP_COUNT) * GGML_TYPE_COUNT> loaded_;  // operations and weight types of the graphs that have run
};

}  // namespace vc::media

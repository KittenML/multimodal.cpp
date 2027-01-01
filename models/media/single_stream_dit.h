// The single-stream transformer pieces that Z-Image and Ideogram 4.6 share: both blocks have RMS norms, tanh gates,
// 1 + scale modulation and a half-split rotary embedding. The head's width and count come from the weights' shapes.
#pragma once

#include "cpu_gemm.h"
#include "minimax_h3_weights.h"
#include "paged_blocks.h"
#include "parallel_load.h"
#include "radeon.h"
#include "registered_memory.h"

#if defined(__APPLE__)
#include <sys/mman.h>
#include <unistd.h>
#endif

#include <ggml-alloc.h>
#include <ggml-backend.h>
#include <ggml.h>

#include <algorithm>
#include <array>
#include <atomic>
#include <cstring>
#include <functional>
#include <map>
#include <memory>
#include <span>
#include <stdexcept>
#include <string>
#include <vector>

namespace vc::media::dit {

constexpr size_t kStaging = size_t(32) << 20;
constexpr float kNormEpsilon = 1e-5f;
using Context = std::unique_ptr<ggml_context, decltype(&ggml_free)>;
using Buffer = std::unique_ptr<ggml_backend_buffer, decltype(&ggml_backend_buffer_free)>;
using Axes = std::array<ggml_tensor*, 3>;

inline Buffer allocate_weight_buffer(ggml_backend* backend, std::span<ggml_tensor* const> tensors) {
  auto* type = ggml_backend_get_default_buffer_type(backend);
  size_t bytes = 0;
  for (auto* tensor : tensors) {
    tensor->buffer = nullptr;
    tensor->data = nullptr;
    bytes += GGML_PAD(ggml_backend_buft_get_alloc_size(type, tensor), ggml_backend_buft_get_alignment(type));
  }
  Buffer buffer(ggml_backend_buft_alloc_buffer(type, bytes), &ggml_backend_buffer_free);
  if (!buffer) return buffer;
  ggml_backend_buffer_set_usage(buffer.get(), GGML_BACKEND_BUFFER_USAGE_WEIGHTS);
  auto places = ggml_tallocr_new(buffer.get());
  for (auto* tensor : tensors)
    if (ggml_tallocr_alloc(&places, tensor) != GGML_STATUS_SUCCESS) throw std::runtime_error("layer layout failed");
  return buffer;
}

inline Context context(size_t tensors) {
  Context result(ggml_init({tensors * ggml_tensor_overhead() + ggml_graph_overhead_custom(16384, false), nullptr, true}),
                 &ggml_free);
  if (!result) throw std::runtime_error("image graph context allocation failed");
  return result;
}

// The converter moved each head's rotary pairs (2i, 2i + 1) to (i, i + 64); this moves the items back.
inline std::vector<uint8_t> adjacent_pairs(const MiniMaxH3Weight& weight, size_t item) {
  constexpr size_t head = 128;  // Z-Image's, the only model that needs this
  std::vector<uint8_t> result(weight.bytes);
  for (size_t i = 0; i < weight.bytes / item; ++i) {
    const size_t in_head = i % head, from = i - in_head + in_head / 2 + (in_head % 2) * (head / 2);
    std::memcpy(&result[i * item], weight.data + from * item, item);
  }
  return result;
}

// The tensors of one GGUF component on the device.
class Weights {
  struct Upload {
    ggml_tensor* tensor;
    const MiniMaxH3Weight* source;
    size_t at;  // byte offset in the tensor
    size_t item;  // bytes of a row or value to reorder into adjacent rotary pairs, or 0
  };

 public:
  // true: drop the file pages once uploaded
  // shared: map the file shared, which paged() needs on an Apple GPU.
  Weights(const std::filesystem::path& file, ggml_backend* backend, bool shared = false)
      : file_(std::make_shared<MiniMaxH3Weights>(file, true, nullptr, std::function<bool(std::string_view)>{}, shared)),
        tensors_(context(2048)), backend_(backend) {}
  // A second set of tensors from a file that `other` already mapped: an iPhone app has no address space for two mappings.
  Weights(const Weights& other, ggml_backend* backend) : file_(other.file_), tensors_(context(2048)), backend_(backend) {}

  // Declare every tensor, then load() allocates one buffer and uploads them on several threads.
  // adjacent: put the rows (of a matrix) or values (of a vector) of each head back in adjacent rotary pairs.
  ggml_tensor* at(const std::string& name, bool adjacent = false) {
    const auto& source = file_->at(name);
    auto* tensor = source.dimensions == 1 ? ggml_new_tensor_1d(tensors_.get(), source.type, source.shape[0])
                                          : ggml_new_tensor_2d(tensors_.get(), source.type, source.shape[0], source.shape[1]);
    // ggml multiplies element-wise with FP32 only; norm scales and biases are stored as FP32 by the converter.
    ggml_set_name(tensor, name.c_str());
    const size_t item = !adjacent ? 0
                        : source.dimensions == 1 ? ggml_type_size(source.type) : ggml_row_size(source.type, source.shape[0]);
    pending_.push_back({tensor, &source, 0, item});
    return tensor;
  }

  // One matrix from two of the same width and type, the rows of `first` before those of `second`.
  ggml_tensor* joined(const std::string& first, const std::string& second) {
    const auto &a = file_->at(first), &b = file_->at(second);
    if (a.type != b.type || a.shape[0] != b.shape[0]) throw std::runtime_error("cannot join " + first + " and " + second);
    auto* tensor = ggml_new_tensor_2d(tensors_.get(), a.type, a.shape[0], a.shape[1] + b.shape[1]);
    ggml_set_name(tensor, first.c_str());
    pending_.push_back({tensor, &a, 0, 0});
    pending_.push_back({tensor, &b, a.bytes, 0});
    return tensor;
  }

  // A tensor of the file that stays on the host.
  const MiniMaxH3Weight& source(const std::string& name) const { return file_->at(name); }

  // host: keep the declared tensors in host memory of this type instead of on the device.
  void load(ggml_backend_buffer_type_t host = nullptr) {
    auto* device = ggml_backend_get_device(backend_);
    if (host && is_recent_radeon(device)) registered_ = RegisteredMemory::create(tensors_.get(), device, true);
    if (!registered_) {
      buffer_.reset(host ? ggml_backend_alloc_ctx_tensors_from_buft(tensors_.get(), host)
                         : ggml_backend_alloc_ctx_tensors(tensors_.get(), backend_));
      if (!buffer_) throw std::runtime_error("image transformer or text weights do not fit on the device");
      ggml_backend_buffer_set_usage(buffer_.get(), GGML_BACKEND_BUFFER_USAGE_WEIGHTS);
    }
    fill(pending_, !registered_);
    pending_.clear();
    unstage();
    if (registered_) registered_->lock();  // without the lock the copies to the card still work, only slower
  }

  // For weights that may wait outside the card (lent_blocks.h): they stay listed, so that they can be loaded again.
  // Loads them into one buffer when it and `spare` more bytes fit in `room`. False: none of them has a buffer.
  bool load_together(size_t room, size_t spare) {
    auto* type = ggml_backend_get_default_buffer_type(backend_);
    if (ggml_backend_alloc_ctx_tensors_from_buft_size(tensors_.get(), type) + spare > room) return false;
    buffer_.reset(ggml_backend_alloc_ctx_tensors(tensors_.get(), backend_));
    if (!buffer_) return false;
    ggml_backend_buffer_set_usage(buffer_.get(), GGML_BACKEND_BUFFER_USAGE_WEIGHTS);
    fill(pending_, true);
    unstage();
    return true;
  }

  // Frees that buffer. Its tensors must be forgotten before they get another one.
  void release() { buffer_.reset(); }
  bool loaded() const { return buffer_ != nullptr; }
  size_t bytes() const { return buffer_ ? ggml_backend_buffer_get_size(buffer_.get()) : 0; }

  // A buffer of their own for some of the listed tensors, filled from the file. Null when the card has no room. The
  // page-locked staging stays for the next call, until unstage(): allocating it for every layer is slow.
  Buffer load_own(std::span<ggml_tensor* const> some) {
    auto card = allocate_weight_buffer(backend_, some);
    if (!card) return card;
    std::vector<Upload> uploads;
    for (const auto& upload : pending_)
      if (std::find(some.begin(), some.end(), upload.tensor) != some.end()) uploads.push_back(upload);
    fill(uploads, true);
    return card;
  }

  void unstage() { staging_.clear(); }

  // Leaves every declared tensor on its bytes in the mapped file: no buffer and no copy. For weights that are only read
  // to be copied to the device later. They are file pages, which the OS drops and reads again as it needs memory.
  void map() {
    for (const auto& [tensor, source, at, item] : pending_) {
      if (at || item || ggml_nbytes(tensor) != source->bytes) throw std::logic_error("cannot map a changed tensor");
      tensor->data = const_cast<uint8_t*>(source->data);
    }
    pending_.clear();
  }

  // The declared tensors of transformer blocks, for PagedBlocks (paged_blocks.h), which owns their memory from here on:
  // block_of gives a tensor's block, or -1. load() then takes the others.
  std::vector<std::vector<PagedTensor>> paged(const std::function<int(const ggml_tensor*)>& block_of) {
    std::vector<std::vector<PagedTensor>> blocks;
    std::vector<Upload> others;
    for (const auto& upload : pending_) {
      const int block = block_of(upload.tensor);
      if (block < 0) {
        others.push_back(upload);
        continue;
      }
      if (upload.at || upload.item) throw std::logic_error("cannot read a changed tensor from the file");
      if (size_t(block) >= blocks.size()) blocks.resize(size_t(block) + 1);
      blocks[size_t(block)].push_back({upload.tensor, upload.source->data, upload.source->bytes, {}});
    }
    pending_ = std::move(others);
    return blocks;
  }

  // Declared tensors that stay out of the device: upload() copies one from the mapped file into a tensor there.
  void keep_in_file() {
    for (const auto& [tensor, source, at, item] : pending_) {
      if (item) throw std::logic_error("cannot stream a reordered tensor");
      kept_[tensor].push_back({source->data, at, source->bytes});
    }
    pending_.clear();
  }

  void upload(const ggml_tensor* declared, ggml_tensor* device) const {
    for (const auto& [data, at, bytes] : kept_.at(declared)) ggml_backend_tensor_set(device, data, at, bytes);
  }

  // Starts reading the tensor from the file. Without it the copy faults a page at a time, which reads 7x slower.
  void prefetch(const ggml_tensor* declared) const {
#if defined(__APPLE__)
    const auto page = uintptr_t(getpagesize());
    for (const auto& piece : kept_.at(declared)) {
      const auto first = uintptr_t(piece.data) / page * page;
      madvise(reinterpret_cast<void*>(first), uintptr_t(piece.data) + piece.bytes - first, MADV_WILLNEED);
    }
#else
    (void)declared;
#endif
  }

 private:
  // Several threads, each with page-locked staging when `lock`.
  void fill(std::span<const Upload> uploads, bool lock) {
    auto* device = ggml_backend_get_device(backend_);
    const bool gpu = ggml_backend_dev_type(device) != GGML_BACKEND_DEVICE_TYPE_CPU;
    auto* pinned = gpu && lock ? ggml_backend_dev_host_buffer_type(device) : nullptr;
    std::atomic<size_t> threads{0};
    while (pinned && staging_.size() < 8)
      staging_.emplace_back(ggml_backend_buft_alloc_buffer(pinned, kStaging), &ggml_backend_buffer_free);
    parallel_load(uploads.size(), 8, [&] {  // cold page faults, not the copy, take the time: on the CPU too
      auto* staging = pinned ? staging_[threads++].get() : nullptr;
      auto* data = staging ? static_cast<uint8_t*>(ggml_backend_buffer_get_base(staging)) : nullptr;
      return [this, uploads, data](size_t i) {
        const auto& [tensor, source, at, item] = uploads[i];
        file_->read_ahead(*source);
        std::vector<uint8_t> turned;
        if (item) turned = adjacent_pairs(*source, item);
        const uint8_t* bytes = item ? turned.data() : source->data;
        // Piece by piece, so that a thread holds no more of the mapped file than one piece: the embedding table alone
        // is 0.8 GB of host memory at the peak otherwise.
        for (size_t offset = 0; offset < source->bytes; offset += kStaging) {
          const size_t count = std::min(kStaging, source->bytes - offset);
          const uint8_t* piece = bytes + offset;
          if (data) std::memcpy(data, piece, count), piece = data;
          ggml_backend_tensor_set(tensor, piece, at + offset, count);
          if (!item) MiniMaxH3Weights::discard_piece(source->data + offset, count);
        }
        file_->release(*source);
      };
    });
  }

  std::shared_ptr<MiniMaxH3Weights> file_;
  std::vector<Buffer> staging_;  // one for each loading thread
  Context tensors_;
  Buffer buffer_{nullptr, &ggml_backend_buffer_free};
  std::unique_ptr<RegisteredMemory> registered_;  // in place of buffer_
  ggml_backend* backend_;
  std::vector<Upload> pending_;
  struct Piece {
    const uint8_t* data;
    size_t at, bytes;
  };
  std::map<const ggml_tensor*, std::vector<Piece>> kept_;
};

struct Block {
  ggml_tensor *norm1, *norm2, *ffn_norm1, *ffn_norm2, *q, *k, *v, *out, *norm_q, *norm_k, *w13, *w2;
  ggml_tensor *modulation = nullptr, *modulation_bias = nullptr;
};

// The block's tensors under `p`, in the publisher's diffusers names; modulation is null for an unmodulated block.
Block block(Weights& w, const std::string& p, const char* modulation, bool adjacent = false);

ggml_tensor* linear(ggml_context* c, ggml_tensor* weight, ggml_tensor* bias, ggml_tensor* input, ggml_tensor* rows = nullptr);
// range: the factor the values going into x were scaled by.
ggml_tensor* rms(ggml_context* c, ggml_tensor* x, ggml_tensor* scale, float range = 1.0f);
// The weight as BF16 (CUDA and HIP), its rows picked by `rows`.
ggml_tensor* bfloat16_rows(ggml_context* c, ggml_tensor* weight, ggml_tensor* rows);
// One transformer block on [width, tokens]; see the definition in z_image.cc. positions: rotate with ggml's interleaved
// multi-axis rope over these [4 x tokens] positions instead of cosine and sine, which CUDA fuses with the query and key norms.
ggml_tensor* run_block(ggml_context* c, CpuGemm kernel, const Block& b, ggml_tensor* x, ggml_tensor* cosine,
                       ggml_tensor* sine, ggml_tensor* time, bool hip, ggml_tensor* rows, const Axes& at = {},
                       bool halves = false, ggml_tensor* positions = nullptr, ggml_cgraph* cuda_graph = nullptr);

}  // namespace vc::media::dit

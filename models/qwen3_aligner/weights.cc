#include "weights.h"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstring>
#include <memory>
#include <new>
#include <thread>

namespace mm_qwen3_aligner {
namespace {
constexpr size_t kAhead = 64 << 20;  // bytes of the pack that are read before their upload
}

Weights::Weights(const Pack& pack, ggml_backend_t backend, bool widen)
    : pack_(pack), backend_(backend), widen_(widen), context_(ggml_init({ggml_tensor_overhead() * 1024, nullptr, true})) {
  if (!context_) throw std::bad_alloc();
}

Weights::~Weights() {
  if (stage_) ggml_backend_buffer_free(stage_);
  if (buffer_) ggml_backend_buffer_free(buffer_);
  ggml_free(context_);
}

ggml_tensor* Weights::kernel(const std::string& name, int64_t in, int64_t out) {
  ggml_tensor* from = pack_.find(name, true, 3, 3, in, out);
  if (from->type != GGML_TYPE_BF16 || on_cpu()) return add(from);
  std::unique_ptr<ggml_context, ContextDeleter> context(ggml_init({4 * ggml_tensor_overhead(), nullptr, true}));
  if (!context) throw std::bad_alloc();
  ggml_tensor* image = ggml_new_tensor_4d(context.get(), GGML_TYPE_F32, 16, 16, in, 1);
  return add(from, !ggml_backend_supports_op(backend_, ggml_conv_2d_direct(context.get(), from, image, 2, 2, 1, 1, 1, 1)));
}

ggml_tensor* Weights::add(ggml_tensor* from, bool widen) {
  ggml_tensor* to = ggml_new_tensor(context_, (widen_ || widen) && from->type == GGML_TYPE_BF16 ? GGML_TYPE_F32 : from->type, 4, from->ne);
  uploads_.push_back({to, from});
  return to;
}

// The device widens them itself if it can: half the bytes to upload, and no work for the host.
void Weights::widen(const Upload& upload, const uint8_t* bytes) {
  std::unique_ptr<ggml_context, ContextDeleter> context(ggml_init({4 * ggml_tensor_overhead() + ggml_graph_overhead_custom(4, false), nullptr, true}));
  if (!context) throw std::bad_alloc();
  ggml_tensor* from = ggml_new_tensor(context.get(), upload.from->type, 4, upload.from->ne);
  ggml_tensor* copy = ggml_cpy(context.get(), from, upload.to);
  if (on_cpu() || !ggml_backend_supports_op(backend_, copy)) {
    std::vector<float> wide(static_cast<size_t>(ggml_nelements(from)));
    ggml_bf16_to_fp32_row(reinterpret_cast<const ggml_bf16_t*>(bytes), wide.data(), ggml_nelements(from));
    ggml_backend_tensor_set(upload.to, wide.data(), 0, wide.size() * sizeof(float));
    return;
  }
  if (!stage_) {
    size_t largest = 0;
    for (const auto& u : uploads_) largest = std::max(largest, ggml_backend_buft_get_alloc_size(ggml_backend_buffer_get_type(buffer_), u.from));
    if (!(stage_ = ggml_backend_alloc_buffer(backend_, largest))) throw std::bad_alloc();
  }
  ggml_cgraph* graph = ggml_new_graph_custom(context.get(), 4, false);
  ggml_build_forward_expand(graph, copy);
  if (ggml_backend_tensor_alloc(stage_, from, ggml_backend_buffer_get_base(stage_)) != GGML_STATUS_SUCCESS ||
      ggml_backend_view_init(copy) != GGML_STATUS_SUCCESS) {
    Pack::fail("cannot place a tensor");
  }
  ggml_backend_tensor_set(from, bytes, 0, ggml_nbytes(from));
  if (ggml_backend_graph_compute(backend_, graph) != GGML_STATUS_SUCCESS) throw std::runtime_error("the device could not widen the weights");
}

void Weights::load() {
  auto* device = ggml_backend_get_device(backend_);
  if (on_cpu() && !widen_) {
    buffer_ = ggml_backend_dev_buffer_from_host_ptr(device, const_cast<uint8_t*>(pack_.data()), pack_.size(), pack_.largest());
    if (!buffer_) Pack::fail("cannot wrap the mapped weights");
    for (const auto& u : uploads_) {
      if (ggml_backend_tensor_alloc(buffer_, u.to, const_cast<uint8_t*>(pack_.bytes(u.from))) != GGML_STATUS_SUCCESS) {
        Pack::fail("misaligned tensor");
      }
    }
  } else {
    // The file's pages come in on a second thread, from while the device allocation waits on the driver on. They leave
    // again after their upload, and the thread stays close ahead of it, so that the process never holds the whole file.
    std::sort(uploads_.begin(), uploads_.end(), [&](const Upload& a, const Upload& b) { return pack_.bytes(a.from) < pack_.bytes(b.from); });
    const uint8_t* const begin = pack_.bytes(uploads_.front().from);
    const size_t size = static_cast<size_t>(pack_.bytes(uploads_.back().from) - begin) + ggml_nbytes(uploads_.back().from);
    std::atomic<size_t> uploaded{0};
    std::atomic<bool> stop{false};
    std::thread reader([&] {
      volatile uint8_t sink = 0;
      for (size_t at = 0; at < size && !stop; at = std::max(at, uploaded.load()) + 4096) {
        while (at > uploaded + kAhead && !stop) std::this_thread::sleep_for(std::chrono::microseconds(50));
        sink = begin[at];
      }
      (void)sink;
    });
    struct Join {
      std::atomic<bool>& stop;
      std::thread& reader;
      ~Join() {
        stop = true;
        reader.join();
      }
    } join{stop, reader};
    buffer_ = ggml_backend_alloc_ctx_tensors(context_, backend_);
    if (!buffer_) throw std::bad_alloc();
    // ROCm uploads a read-only file mapping at about 1 GB/s and plain memory at 4.5 GB/s: pass it through a buffer.
    const bool staged = !std::strcmp(ggml_backend_reg_name(ggml_backend_dev_backend_reg(device)), "ROCm");
    std::vector<uint8_t> plain;
    for (const auto& u : uploads_) {
      const uint8_t* from = pack_.bytes(u.from);
      const size_t bytes = ggml_nbytes(u.from);
      if (staged) plain.assign(from, from + bytes);
      const uint8_t* source = staged ? plain.data() : from;
      if (u.to->type == u.from->type) ggml_backend_tensor_set(u.to, source, 0, bytes);
      else widen(u, source);
      pack_.release(from, bytes);
      uploaded = static_cast<size_t>(from - begin) + bytes;
    }
    ggml_backend_synchronize(backend_);
    if (stage_) ggml_backend_buffer_free(stage_);
    stage_ = nullptr;
  }
  uploads_ = {};
  ggml_backend_buffer_set_usage(buffer_, GGML_BACKEND_BUFFER_USAGE_WEIGHTS);
}

}  // namespace mm_qwen3_aligner

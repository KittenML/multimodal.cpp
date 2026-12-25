#include "graphs.h"

#include "../nemotron_diar/attention.h"
#include "cpu_kernels.h"
#include "vc/ggml_finish.h"

#include <ggml-cpp.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstring>
#include <limits>
#include <mutex>
#include <new>
#include <string_view>

namespace mm_gigaam {
namespace {
constexpr int64_t kFusedHead = 64;  // the narrowest head ggml's fused GPU attention takes
constexpr size_t kAhead = 32 << 20;  // bytes of a pack that are read before their upload
}  // namespace

Weights::Weights(std::unique_ptr<Pack> pack, bool blas)
    : pack_(std::move(pack)), blas_(blas), context_(ggml_init({ggml_tensor_overhead() * 2048, nullptr, true})) {
  if (!context_) throw std::bad_alloc();
}

Weights::~Weights() {
  closing_ = true;  // the reader stops and is joined before the pages go away
  if (reader_.joinable()) reader_.join();
  if (buffer_) ggml_backend_buffer_free(buffer_);
  ggml_free(context_);
}

ggml_tensor* Weights::tensor(ggml_tensor* from, ggml_type type) {
  ggml_tensor* to = ggml_new_tensor(context_, type, 4, from->ne);
  uploads_.push_back({to, from});
  return to;
}

bool Weights::cuda() const { return std::string_view(ggml_backend_name(backend_)).starts_with("CUDA"); }

void Weights::convert(const Upload& u, int64_t row, int64_t rows, uint8_t* to) const {
  const int64_t width = u.to->ne[0];
  const uint8_t* from = Pack::bytes(u.from) + static_cast<size_t>(row) * u.from->nb[1];
  if (u.to->type == u.from->type) std::memcpy(to, from, static_cast<size_t>(rows) * u.from->nb[1]);
  else if (u.from->type == GGML_TYPE_F16) cpu_kernels()->widen(from, static_cast<size_t>(rows * width), reinterpret_cast<float*>(to));
  else ggml_quantize_chunk(u.to->type, reinterpret_cast<const float*>(from), to, 0, rows, width, nullptr);
}

// The drivers of CUDA and ROCm take a mapped file at 1 to 5 GB/s, through one thread. The bus is several times as fast with
// memory that the device can read itself, so threads pass the pack through some of that, each through 1 MiB. It crosses as
// whole pieces of the device's buffer: a call for each tensor would cost more than the copies.
void Weights::upload(int threads) {
  constexpr size_t kPiece = 1 << 20;
  struct Part {
    const Upload* of;
    int64_t row, rows;
    size_t at;  // in the buffer
  };
  auto* const base = static_cast<const uint8_t*>(ggml_backend_buffer_get_base(buffer_));
  std::sort(uploads_.begin(), uploads_.end(), [](const Upload& a, const Upload& b) { return a.to->data < b.to->data; });
  std::vector<std::vector<Part>> pieces;
  size_t end = 0;  // of the last piece
  for (const auto& u : uploads_) {
    const size_t at = static_cast<size_t>(static_cast<const uint8_t*>(u.to->data) - base), bytes = u.to->nb[1];
    if (bytes > kPiece) Pack::fail("a row that is too long");
    for (int64_t row = 0, all = ggml_nrows(u.to); row < all;) {
      const size_t from = at + static_cast<size_t>(row) * bytes;
      if (from + bytes > end) {
        pieces.emplace_back();
        end = from + kPiece;
      }
      const int64_t rows = std::min(all - row, static_cast<int64_t>((end - from) / bytes));
      pieces.back().push_back({&u, row, rows, from});
      row += rows;
    }
  }

  auto* const device = ggml_backend_get_device(backend_);
  const ggml_backend_buffer_ptr memory(
      ggml_backend_buft_alloc_buffer(ggml_backend_dev_host_buffer_type(device), static_cast<size_t>(threads) * kPiece));
  if (!memory) throw std::bad_alloc();
  ggml_tensor* const all = ggml_new_tensor_1d(context_, GGML_TYPE_I8, static_cast<int64_t>(ggml_backend_buffer_get_size(buffer_)));
  if (ggml_backend_tensor_alloc(buffer_, all, const_cast<uint8_t*>(base)) != GGML_STATUS_SUCCESS) throw std::bad_alloc();
  std::vector<ggml_backend_event_ptr> there;  // one of each thread: its piece has crossed
  for (int i = 0; i < threads; ++i) {
    there.emplace_back(ggml_backend_event_new(device));
    if (!there.back()) throw std::bad_alloc();
  }
  std::mutex mutex;
  std::atomic<size_t> next{0};
  const auto work = [&](int thread) {
    uint8_t* const to = static_cast<uint8_t*>(ggml_backend_buffer_get_base(memory.get())) + static_cast<size_t>(thread) * kPiece;
    for (size_t i; (i = next++) < pieces.size();) {
      const auto& parts = pieces[i];
      const size_t start = parts.front().at;
      size_t done = start;
      for (const Part& p : parts) {
        std::memset(to + done - start, 0, p.at - done);  // between tensors
        convert(*p.of, p.row, p.rows, to + p.at - start);
        done = p.at + static_cast<size_t>(p.rows) * p.of->to->nb[1];
      }
      {
        std::lock_guard lock(mutex);
        ggml_backend_tensor_set_async(backend_, all, to, start, done - start);
        ggml_backend_event_record(there[thread].get(), backend_);
      }
      for (const Part& p : parts) {
        const size_t bytes = p.of->from->nb[1];
        pack_->release(Pack::bytes(p.of->from) + static_cast<size_t>(p.row) * bytes, static_cast<size_t>(p.rows) * bytes);
      }
      ggml_backend_event_synchronize(there[thread].get());
    }
  };
  std::vector<std::thread> team;
  for (int i = 1; i < threads; ++i) team.emplace_back(work, i);
  work(0);
  for (auto& thread : team) thread.join();
}

void Weights::load(ggml_backend_t backend, int threads) {
  backend_ = backend;
  if (!blas_) {
    // The file's pages come in on a second thread, from while the device allocation waits on the driver on. They leave
    // again after their upload, and the thread stays close ahead of it, so that the process never holds the whole file.
    std::sort(uploads_.begin(), uploads_.end(), [](const Upload& a, const Upload& b) { return Pack::bytes(a.from) < Pack::bytes(b.from); });
    reader_ = std::thread([this] {
      volatile uint8_t sink = 0;
      for (size_t at = 0; at < pack_->size() && !closing_; at = std::max(at, uploaded_.load()) + 4096) {
        while (at > uploaded_ + kAhead && !closing_) std::this_thread::sleep_for(std::chrono::microseconds(50));
        sink = pack_->data()[at];
      }
      (void)sink;
    });
  }
  buffer_ = ggml_backend_alloc_ctx_tensors(context_, backend_);
  if (!buffer_) throw std::bad_alloc();
  if (blas_) {
    upload(std::min(threads, 8));
  } else {
    std::vector<uint8_t> plain;
    for (const auto& u : uploads_) {
      const uint8_t* from = Pack::bytes(u.from);
      if (u.to->type != u.from->type) {
        plain.resize(ggml_nbytes(u.to));
        convert(u, 0, ggml_nrows(u.to), plain.data());
      }
      ggml_backend_tensor_set(u.to, u.to->type != u.from->type ? plain.data() : from, 0, ggml_nbytes(u.to));
      pack_->release(from, ggml_nbytes(u.from));
      uploaded_ = static_cast<size_t>(from - pack_->data()) + ggml_nbytes(u.from);
    }
  }
  const bool written = vc::ggml_finish(backend_);
  closing_ = true;
  if (reader_.joinable()) reader_.join();
  if (!written) throw std::bad_alloc();  // what a GPU that takes work but cannot do it is short of
  pack_.reset();
  uploads_ = {};
  ggml_backend_buffer_set_usage(buffer_, GGML_BACKEND_BUFFER_USAGE_WEIGHTS);
}

namespace {
// F32 packs compute everything in F32. The others take ggml's fused attention, which holds keys and values in F16.
mm_diar::Attention kind(const Builder& b) {
  using mm_diar::Attention;
  return !b.f32 ? Attention::kFlash : mm_diar::kFusedF32 && b.cuda ? Attention::kFusedF32 : Attention::kMatmul;
}
}  // namespace

ggml_tensor* Builder::linear(const Linear& l, ggml_tensor* x) const {
  x = ggml_mul_mat(c, l.w, x);
  return l.b ? ggml_add_inplace(c, x, l.b) : x;
}

ggml_tensor* Builder::finish(const Head& head, const Linear& l, ggml_tensor* x) const {
  x = linear(l, x);
  if (head.kind == Head::Kind::kLabels) x = ggml_argmax(c, x);
  if (head.kind == Head::Kind::kSpeech) x = ggml_sigmoid_inplace(c, x);
  ggml_set_output(x);
  return x;
}

ggml_type Builder::mask_type() const { return kind(*this) == mm_diar::Attention::kMatmul ? GGML_TYPE_F32 : GGML_TYPE_F16; }

Builder::Mask Builder::mask(int64_t frames, int64_t batch) const {
  return {input(ggml_new_tensor_2d(c, GGML_TYPE_F32, 1, frames * batch)),
          input(ggml_new_tensor_4d(c, mask_type(), frames, 1, 1, batch)), frames};
}

void Builder::exact(ggml_cgraph* graph) const {
  for (int i = 0; f32 && !blas && i < ggml_graph_n_nodes(graph); ++i) {
    ggml_tensor* node = ggml_graph_node(graph, i);
    if (node->op == GGML_OP_MUL_MAT) ggml_prec_set_src(node, GGML_PREC_F32, 1);
  }
}

void Builder::set_scores_mask(ggml_tensor* mask, std::vector<float>& scores) {
  if (mask->type == GGML_TYPE_F32) {
    ggml_backend_tensor_set(mask, scores.data(), 0, scores.size() * sizeof(float));
    return;
  }
  std::vector<ggml_fp16_t> half(scores.size());
  ggml_fp32_to_fp16_row(scores.data(), half.data(), static_cast<int64_t>(scores.size()));
  ggml_backend_tensor_set(mask, half.data(), 0, half.size() * sizeof(ggml_fp16_t));
}

void Builder::set(const Mask& mask, std::span<const Features> batch, int stride) {
  std::vector<float> valid(static_cast<size_t>(mask.frames) * batch.size());
  for (size_t b = 0; b < batch.size(); ++b) {
    std::fill_n(valid.begin() + static_cast<std::ptrdiff_t>(b) * mask.frames, (batch[b].frames + stride - 1) / stride, 1.f);
  }
  // A graph without a convolution or without attention at this rate has no memory for the one or the other.
  if (mask.valid->buffer) ggml_backend_tensor_set(mask.valid, valid.data(), 0, valid.size() * sizeof(float));
  if (!mask.keys->buffer) return;
  for (auto& v : valid) v = v != 0 ? 0.f : -std::numeric_limits<float>::infinity();
  set_scores_mask(mask.keys, valid);
}

ggml_tensor* Builder::attend(ggml_tensor* q, ggml_tensor* k, ggml_tensor* v, ggml_tensor* scores_mask, int64_t head) const {
  const auto how = kind(*this);
  const auto by_head = [&](ggml_tensor* t) {
    t = ggml_permute(c, t, 0, 2, 1, 3);  // [head, frames, heads, batch]
    return how == mm_diar::Attention::kMatmul ? ggml_cont(c, t) : t;
  };
  const int64_t heads = q->ne[1], frames = q->ne[2], batch = q->ne[3];
  auto* y = mm_diar::attend(c, by_head(q), by_head(k), by_head(v), scores_mask, 1.f / std::sqrt(static_cast<float>(head)), how);
  if (y->ne[0] != head) y = ggml_cont(c, ggml_view_4d(c, y, head, heads, frames, batch, y->nb[1], y->nb[2], y->nb[3], 0));
  return ggml_reshape_2d(c, y, head * heads, frames * batch);
}

namespace {
// Zeros widen a head to what the fused kernels take, and change no score.
ggml_tensor* widen(ggml_context* c, ggml_tensor* t, mm_diar::Attention how) {
  return how == mm_diar::Attention::kMatmul || t->ne[0] >= kFusedHead ? t : ggml_pad(c, t, static_cast<int>(kFusedHead - t->ne[0]), 0, 0, 0);
}
}  // namespace

ggml_tensor* Builder::attention(ggml_tensor* qk, ggml_tensor* v, const Mask* mask, int64_t head, int64_t heads, int64_t frames,
                                int64_t batch) const {
  const auto how = kind(*this);
  qk = widen(c, ggml_reshape_4d(c, qk, head, 2 * heads, frames, batch), how);
  v = widen(c, ggml_reshape_4d(c, v, head, heads, frames, batch), how);
  const auto half = [&](int64_t at) {
    return ggml_view_4d(c, qk, qk->ne[0], heads, frames, batch, qk->nb[1], qk->nb[2], qk->nb[3], at * heads * qk->nb[1]);
  };
  return attend(half(0), half(1), v, mask ? ggml_repeat_4d(c, mask->keys, frames, frames, 1, batch) : nullptr, head);
}

ggml_tensor* Builder::attention(ggml_tensor* q, ggml_tensor* k, ggml_tensor* v, ggml_tensor* scores_mask) const {
  const auto how = kind(*this);
  return attend(widen(c, q, how), widen(c, k, how), widen(c, v, how), scores_mask, q->ne[0]);
}

}  // namespace mm_gigaam

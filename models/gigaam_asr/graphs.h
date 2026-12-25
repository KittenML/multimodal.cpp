// GigaAM's encoders as ggml graphs, for GPUs. A CPU runs those of cpu_encoder.h.
#pragma once

#include "encoder.h"
#include "pack.h"

#include <ggml-backend.h>
#include <ggml.h>

#include <atomic>
#include <memory>
#include <span>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

namespace mm_gigaam {

struct Linear {
  ggml_tensor *w, *b;  // b: the bias, or null
};

// The weights that the graphs read.
class Weights {
 public:
  Weights(std::unique_ptr<Pack> pack, bool blas);
  ~Weights();
  Weights(const Weights&) = delete;
  Weights& operator=(const Weights&) = delete;

  // Whether a BLAS library multiplies the matrices, CUDA's or ROCm's. At its first product of matrices of one type it loads
  // about 60 MiB of kernels in as many ms, so a graph there keeps to one type, and to none if ggml's own kernels take it.
  bool blas() const { return blas_; }
  ggml_backend_t backend() const { return backend_; }  // once loaded, as is
  bool cuda() const;  // which the packages' ggml has more F32 kernels for
  ggml_tensor* vector(const std::string& name, int n) { return tensor(pack_->find(name, false, n), GGML_TYPE_F32); }
  ggml_tensor* kernel(const std::string& name, int64_t n0, int64_t n1, int64_t n2 = 1, int64_t n3 = 1) {
    return tensor(pack_->find(name, false, n0, n1, n2, n3), GGML_TYPE_F32);
  }
  Linear linear(const std::string& name, int in, int out) { return {matrix(name + ".weight", in, out), vector(name + ".bias", out)}; }
  // The F32 matrices that the pack has in 16 bits are widened for a BLAS library, which has no product of those with F32
  // activations. ggml's own kernels take them as they are, see Builder::exact().
  ggml_tensor* matrix(const std::string& name, int in, int out) {
    ggml_tensor* from = pack_->find(name, true, in, out);
    return tensor(from, blas_ ? Pack::type(from) : from->type);
  }
  // The type that products with this matrix compute in.
  ggml_type type(const std::string& name, int in, int out) const { return Pack::type(pack_->find(name, true, in, out)); }
  // One of the few matrices that every pack has in F32. type: that of the graph's others
  Linear linear(const std::string& name, int in, int out, ggml_type type) {
    return {tensor(pack_->find(name + ".weight", true, in, out), blas_ ? type : GGML_TYPE_F32), vector(name + ".bias", out)};
  }
  std::vector<float> values(const std::string& name, int n) const {
    const float* from = pack_->floats(name, n);
    return {from, from + n};
  }
  // Copies what was asked for to the GPU, which has to outlive this, and closes the pack.
  void load(ggml_backend_t backend, int threads);

 private:
  struct Upload {
    ggml_tensor *to, *from;
  };
  ggml_tensor* tensor(ggml_tensor* from, ggml_type type);
  void convert(const Upload& upload, int64_t row, int64_t rows, uint8_t* to) const;  // rows of the pack, as the tensor has them
  void upload(int threads);
  std::unique_ptr<Pack> pack_;
  ggml_backend_t backend_ = nullptr;
  const bool blas_;
  ggml_context* context_ = nullptr;
  ggml_backend_buffer_t buffer_ = nullptr;
  std::vector<Upload> uploads_;
  std::thread reader_;  // not std::jthread: Xcode 16.4's libc++ has none
  std::atomic<bool> closing_{false};
  std::atomic<size_t> uploaded_{0};  // of the pack
};

// The batches that a graph is for.
struct Layout {
  int batch = 0, mel_frames = 0;  // of every recording, its padding included
  bool masked = false;            // some recordings are shorter
  int chunk = 0;                  // as in Features
  int places = 0;                 // for streams, if these are recordings that go on
  bool operator==(const Layout&) const = default;
};

// The graph of one encoder.
class Net {
 public:
  virtual ~Net() = default;
  // The mel frames that a batch is padded to when its longest recording has this many.
  virtual int padded(int mel_frames, int chunk) const = 0;
  // Adds the encoder to the graph. Returns what each head gives for the frames of all recordings.
  virtual std::vector<ggml_tensor*> build(ggml_context* c, ggml_cgraph* graph, const Layout& layout) = 0;
  // Sets the inputs of the graph built last.
  virtual void set(std::span<const Features> batch) = 0;

  // A place in the device's memory for what a stream keeps, until it is released.
  virtual int acquire() { throw std::logic_error("this encoder cannot listen live"); }
  virtual void release(int) {}
  virtual int places() const { return 0; }
};
std::unique_ptr<Net> conformer(Weights& weights, const std::string& prefix, const Shape& shape, std::vector<Head> heads);
std::unique_ptr<Net> zapformer(Weights& weights, const ZapformerShape& shape, std::vector<Head> heads);

// What both encoders' graphs consist of.
struct Builder {
  ggml_context* c;
  bool f32;  // F32 weights, with which every activation stays F32
  bool cuda;
  bool blas;

  static ggml_tensor* input(ggml_tensor* t) {
    ggml_set_input(t);
    return t;
  }
  // Activations are one matrix [width, frames * batch]: BLAS runs that as one product, a stack as one per recording.
  ggml_tensor* linear(const Linear& l, ggml_tensor* x) const;
  ggml_tensor* finish(const Head& head, const Linear& l, ggml_tensor* x) const;

  // 1 for every frame of a recording and 0 past its end: [1, frames * batch], and as the scores' mask of attention.
  struct Mask {
    ggml_tensor *valid = nullptr, *keys = nullptr;
    int64_t frames = 0;
  };
  Mask mask(int64_t frames, int64_t batch) const;
  // stride: mel frames of one of the mask's
  static void set(const Mask& mask, std::span<const Features> batch, int stride);

  // Scaled dot-product attention. qk: the heads' queries, then their keys, [2 * heads * head, frames * batch]; v: the values,
  // [heads * head, frames * batch], as the result is.
  ggml_tensor* attention(ggml_tensor* qk, ggml_tensor* v, const Mask* mask, int64_t head, int64_t heads, int64_t frames,
                         int64_t batch) const;
  // The same with other keys than the frames': q [head, heads, frames, batch], k and v [head, heads, keys, batch] and the
  // scores' mask [keys, frames, 1, batch].
  ggml_tensor* attention(ggml_tensor* q, ggml_tensor* k, ggml_tensor* v, ggml_tensor* scores_mask) const;
  ggml_type mask_type() const;  // of a scores' mask
  // Has the products of an F32 pack's graph take activations in F32: ggml's own kernels round them to F16 unless asked not to.
  void exact(ggml_cgraph* graph) const;
  static void set_scores_mask(ggml_tensor* mask, std::vector<float>& scores);

 private:
  ggml_tensor* attend(ggml_tensor* q, ggml_tensor* k, ggml_tensor* v, ggml_tensor* scores_mask, int64_t head) const;
};

}  // namespace mm_gigaam

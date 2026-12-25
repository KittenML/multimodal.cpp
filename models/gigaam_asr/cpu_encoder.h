// The encoders on the CPU. Every thread multiplies by its own part of each matrix, for all frames: so it reads a share of
// the weights from memory instead of all of them, and has each in its L1 cache for many rows. It carries its share through
// as many steps as it can before it needs the others'.
#pragma once

#include "cpu_kernels.h"
#include "encoder.h"
#include "pack.h"
#include "team.h"

#include <algorithm>
#include <memory>
#include <string>
#include <vector>

namespace mm_gigaam {

class CpuEncoder {
 public:
  virtual ~CpuEncoder() = default;
  // One recording. out: for each head where to put its values for every frame, or null. Those are `outputs` floats, of a
  // CTC layer the index of the largest one and of a detector its sigmoid.
  virtual void run(const Features& recording, void* const* out) = 0;

 protected:
  struct FeedForward {
    Matrix up, down;
  };
  struct FreeHuge {
    void operator()(uint8_t* p) const;
  };
  struct FreeLines {
    void operator()(float* p) const;
  };
  using Buffer = std::unique_ptr<float[], FreeLines>;  // starts at a cache line
  static Buffer buffer(size_t floats);

  CpuEncoder(std::vector<Head> heads, const Kernels& kernels, Team& team)
      : heads_(std::move(heads)), ends_(heads_.size()), kernels_(kernels), team_(team) {}

  // Takes tensors from a pack, whose matrices load() then rearranges for the kernels; the pack is not needed afterwards.
  class Loader {
   public:
    Loader(CpuEncoder& encoder, const Pack& pack) : encoder_(encoder), pack_(pack) {}
    void linear(const std::string& name, int in, int out, Matrix* to);  // with a bias
    void matrix(const std::string& name, int in, int out, Matrix* to);  // without
    // The kernel [out, in, 3, 3] of a convolution as a matrix whose rows are [3 frames][3 bands][in].
    void convolution(const std::string& name, int in, int out, Matrix* to);
    const float* vector(const std::string& name, int n);
    const float* keep(const float* from, size_t n);
    void load();

   private:
    struct Move {
      const uint8_t* from;
      size_t bytes;
      Matrix* matrix;
      size_t at;
      bool mapped, half;  // half: F16 for an F32 matrix
    };
    void move(const uint8_t* from, size_t bytes, Matrix* to, bool mapped, bool half);
    CpuEncoder& encoder_;
    const Pack& pack_;
    std::vector<Move> moves_;
    std::vector<std::vector<float>> own_;
    size_t total_ = 0;
  };

  struct Range {
    int first, count;
  };
  // Thread t's part of n items.
  Range share(int n, int t) const {
    const auto at = [&](int i) { return static_cast<int>(static_cast<int64_t>(n) * i / team_.size()); };
    return {at(t), at(t + 1) - at(t)};
  }
  int share_most(int n) const { return (n + team_.size() - 1) / team_.size(); }

  // Calls step(first row, rows) for at most kChunk rows at a time, as many as fill the kernels' tiles.
  template <typename Step>
  static void in_chunks(int rows, const Step& step) {
    constexpr int kTile = 12;
    const int chunks = (rows + kChunk - 1) / kChunk, each = chunks ? (rows + chunks * kTile - 1) / (chunks * kTile) * kTile : 0;
    for (int from = 0; from < rows; from += each) step(static_cast<size_t>(from), std::min(each, rows - from));
  }
  static constexpr int kBlock = kChunk;  // frames of a feed-forward module between two meetings, which bound its memory
  // What a product needs for kChunk rows of `depth` values, and a thread for its part of a feed-forward module, in floats.
  static size_t product_scratch(int depth) { return kExpanded / 4 + kChunk * (static_cast<size_t>(depth) + 32) / 2; }
  size_t feed_forward_scratch(int width, int hidden) const;

  // y = activation(x w^T + bias) for every row.
  void multiply(Team::Session& session, const Matrix& w, const float* x, size_t x_stride, int rows, float* y, size_t y_stride,
                Activation activation);
  // The same, added to y, whose rows are whole panels.
  void multiply_add(Team::Session& session, const Matrix& w, const float* x, size_t x_stride, int rows, float* y, size_t y_stride);
  size_t multiply_add_scratch(int depth, int outputs) const {
    return kChunk * static_cast<size_t>(share_most((outputs + 31) / 32)) * 32 + product_scratch(depth);
  }
  // y += scale * the feed-forward module's output for x, which can be y itself. Rows are as far apart as they are wide.
  void feed_forward(Team::Session& session, const FeedForward& ffn, const float* x, float* y, int rows, Activation activation,
                    float scale);
  // What the heads make of the frames; `room` is as large as x.
  void finish(Team::Session& session, const float* x, int width, int frames, float* room, void* const* out);

  const std::vector<Head> heads_;
  std::vector<Matrix> ends_;  // of the heads
  const Kernels& kernels_;
  Team& team_;
  std::vector<Buffer> parts_, scratch_;  // of each thread: kBlock rows of the widest layer, and what its jobs need

 private:
  std::unique_ptr<uint8_t, FreeHuge> weights_;
  std::vector<std::unique_ptr<float[]>> vectors_;
};

// Recordings have at most `longest` mel frames.
std::unique_ptr<CpuEncoder> cpu_conformer(const Pack& pack, const std::string& prefix, const Shape& shape, std::vector<Head> heads,
                                          int longest, const Kernels& kernels, Team& team);
std::unique_ptr<CpuEncoder> cpu_zapformer(const Pack& pack, const ZapformerShape& shape, std::vector<Head> heads, int longest,
                                          const Kernels& kernels, Team& team);

}  // namespace mm_gigaam

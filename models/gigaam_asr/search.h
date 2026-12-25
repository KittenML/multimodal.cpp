// GigaAM's transducer: greedy search with a one-layer LSTM predictor and a joint network, on the CPU for every device.
//
// Each step depends on the last token, so on a GPU every step would cost a round trip for a few microseconds of work.
// Here all recordings of a batch advance together, and every thread keeps its own rows of the weights in its own cache.
#pragma once

#include "cpu_kernels.h"
#include "team.h"

#include <cstdint>
#include <new>
#include <span>
#include <vector>

namespace mm_gigaam {

constexpr int kState = 320;  // predictor and joint width

// Floats that start at a cache line.
template <typename T>
struct LineAllocator {
  using value_type = T;
  LineAllocator() = default;
  template <typename U>
  LineAllocator(const LineAllocator<U>&) {}
  T* allocate(size_t n) { return static_cast<T*>(::operator new(n * sizeof(T), std::align_val_t{64})); }
  void deallocate(T* p, size_t) { ::operator delete(p, std::align_val_t{64}); }
  bool operator==(const LineAllocator&) const { return true; }
};
using LineVector = std::vector<float, LineAllocator<float>>;

struct Token {
  int id;
  int frame;
};

// A matrix in the order the kernels read.
class Panels {
 public:
  Panels(const float* rows, const float* bias, int outputs, int inputs);
  int count() const { return matrix_.panels(); }
  // y = x w^T + bias, or without a bias, for `rows` rows and the outputs of panels [first, last).
  void multiply(const Kernels& kernels, const float* x, int rows, int first, int last, float* y, size_t y_stride) const;

 private:
  Matrix matrix_;
  LineVector data_, bias_;
};

class Transducer {
 public:
  struct Weights {
    const float *embedding, *input, *hidden, *bias;  // [classes, 320], [1280, 320] twice, [1280]
    const float *predictor, *predictor_bias;         // [320, 320], [320]
    const float *out, *out_bias;                     // [classes, 320], [classes]
  };
  // Up to max_symbols tokens are written for one frame.
  Transducer(const Weights& weights, int classes, int max_symbols, const Kernels& kernels, Team& team);

  // Between two parts of a recording. The predictor's state is the one before the last token; the next one follows from it.
  struct State {
    int token = -1;      // the last one, or -1 before the first
    bool ready = false;  // the predictor has read it
    LineVector cell = LineVector(kState), hidden = cell, next_cell = cell, next_hidden = cell, guess = cell;
  };
  struct Clip {
    const float* frames;  // the encoder's frames after the joint's projection, kState floats each
    int count;
    std::vector<Token>* tokens;
    State* state = nullptr;  // of a recording that goes on; it is brought up to date
  };
  void search(Team& team, std::span<const Clip> clips) const;

 private:
  const Kernels& kernels_;
  const int classes_, blank_, max_symbols_;
  LineVector tokens_;  // what each token adds to the LSTM's gates, with their bias
  LineVector out_bias_;
  Panels gates_, predictor_, out_;
};

}  // namespace mm_gigaam

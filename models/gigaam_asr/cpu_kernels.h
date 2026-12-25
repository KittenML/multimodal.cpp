// The inner loops of the encoder on the CPU. Each instruction set has its own build of them in cpu_<set>.cc.
// All of them work on whole rows for one thread, and take rows of floats a stride apart whose length is padded to a
// multiple of kPanel. They write whole panels: rows of a result that are closer together than that spoil one another.
#pragma once

#include <cstddef>
#include <cstdint>

namespace mm_gigaam {

constexpr int kPanel = 16;
constexpr int kChunk = 72;        // rows that go through a product at once: they stay in a core's L2 cache
constexpr int kExpanded = 32768;  // bytes of weights that a product keeps in L1, expanded where the type needs it

constexpr int padded_width(int n) { return (n + kPanel - 1) / kPanel * kPanel; }

enum class WeightType { kF32, kF16, kBf16, kQ8 };

// outputs x depth weights in panels of 16 outputs, each stored in the order the products read it (F32 matrices of kernels
// that take them whole: one [depth][padded outputs] matrix instead):
//   F32, F16: [depth][16]
//   BF16:     [depth / 2][16][2], pairs of neighbouring depths
//   Q8:       [depth / 32]{F16 scale[16], int8 [32][16]}
struct Matrix {
  const uint8_t* data = nullptr;
  const float* bias = nullptr;  // padded to whole panels
  int outputs = 0, depth = 0;
  WeightType type = WeightType::kF32;
  bool whole = false;  // F32 kept as one [depth][padded_width(outputs)] matrix, for kernels that take it so
  size_t panel_bytes() const {
    const size_t values = static_cast<size_t>(depth) * kPanel;
    return type == WeightType::kF32 ? values * 4 : type == WeightType::kQ8 ? values / 32 * 34 : (values + kPanel) / 32 * 64;
  }
  int panels() const { return (outputs + kPanel - 1) / kPanel; }
};

enum class Activation { kNone, kRelu, kSilu, kSwish, kSwishFront };  // the last: GigaAM's other Swish, in its first layers

// The part of a matrix that one thread multiplies: panels [panel, panel + panels) at depths [depth, depth + depths).
struct Slice {
  int panel, panels, depth, depths;
};

struct Seen {
  int first, end;
};

struct Kernels {
  // y = activation(x w^T + bias) for a slice of w that reaches the last depth, or without either the bare products.
  // x and y point at the slice's first depth and output. scratch: kExpanded bytes and `rows` rows of the slice in 16 bits.
  void (*product)(const Matrix& w, const Slice& slice, const float* x, size_t x_stride, int rows, float* y, size_t y_stride,
                  bool bias, Activation activation, void* scratch);
  // y = activation(normalised(x) * gain + bias); x and y may be the same.
  void (*norm)(const float* x, size_t x_stride, int rows, int width, const float* gain, const float* bias, float* y,
               size_t y_stride, Activation activation);
  // y = x + share * (other - x), divided by the root of eps plus the mean of its squares, times gain, plus bias unless null.
  // other can be null with a share of 0, and y can be x or other.
  void (*rms)(const float* x, size_t x_stride, const float* other, size_t other_stride, float share, int rows, int width,
              float eps, const float* gain, const float* bias, float* y, size_t y_stride);
  // x += scale * (bias + the sum of the parts), whose rows are y_stride apart. bias can be null.
  void (*add)(float* x, size_t x_stride, int rows, int width, const float* const* parts, int count, size_t y_stride,
              const float* bias, float scale);
  // y = activation(a * sigmoid(b))
  void (*gate)(const float* a, size_t a_stride, const float* b, size_t b_stride, int rows, int width, float* y, size_t y_stride,
               Activation activation);
  // Rotates every head's pair (x[i], x[i + head / 2]) by the angle of its row; table: cosines, then sines, head / 2 each.
  void (*rotate)(const float* x, size_t x_stride, int rows, int heads, int head, const float* table, float* y, size_t y_stride);
  // y[t] = sum over k of x[t + k] * w[k] + bias, per channel; x starts kernel / 2 rows early.
  void (*depthwise)(const float* x, size_t x_stride, int rows, int width, int kernel, const float* w, size_t w_stride,
                    const float* bias, float* y, size_t y_stride);
  // Scaled dot-product attention, a head at a time. q, k and v are the head's columns of rows `stride` apart.
  // Lays out rows [first, first + rows) of all the `keys` keys, times scale, and values as attend reads them, in `laid`, which
  // has 2 * padded_width(keys) * head floats. Either can be null, to be laid out in another call.
  void (*lay_out)(const float* k, const float* v, size_t stride, int first, int rows, int keys, int head, float scale, float* laid);
  // Of `rows` queries. seen: null, or for each the first key it sees and the one after its last.
  // scratch: kPanel * padded_width(keys) floats.
  void (*attend)(const float* q, size_t stride, int rows, const float* laid, int keys, const Seen* seen, int head, float* y,
                 size_t y_stride, float* scratch);
  // One step of an LSTM. The gates in, forget, fresh and open of its cells are `width` apart in both a and b, which are summed.
  void (*lstm)(const float* a, const float* b, int width, const float* cell, float* next_cell, float* hidden);
  // y = max(x + shift, 0) for every row, and the index of the largest of x + shift.
  void (*shifted_relu)(const float* x, size_t x_stride, const float* shift, int rows, int width, float* y, size_t y_stride);
  int (*best)(const float* x, const float* shift, int width);
  void (*widen)(const uint8_t* half, size_t n, float* to);  // F16 values as F32
  bool whole_f32 = false;  // the products take F32 matrices whole, as [depth][padded_width(outputs)]
};

// The builds this CPU runs, the fastest first, and null after the last. There is always one.
const Kernels* cpu_kernels(int index = 0);

}  // namespace mm_gigaam

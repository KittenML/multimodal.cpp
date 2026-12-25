#include "cpu_kernels.h"

#ifdef MM_GIGAAM_ACCELERATE
#include <Accelerate/Accelerate.h>
#include <vector>
#endif

#include "cpu_neon.inl"
#include "cpu_kernels.inl"

extern const Kernels kNeon;
const Kernels kNeon = kKernels;

#ifdef MM_GIGAAM_ACCELERATE
namespace {

// Accelerate runs a product on the chip's matrix unit, several times faster than the cores' NEON, but only for a matrix
// that is whole. F32 weights are kept whole (whole_f32). F16, BF16 and Q8 weights stay in their panels, so that they take
// no more memory, and their slice is first widened into one [depth][outputs] matrix, as the NEON kernel widens them too.
void accelerate_product(const Matrix& w, const Slice& slice, const float* x, size_t x_stride, int rows, float* y,
                        size_t y_stride, bool bias, Activation activation, void* scratch) {
  const int outputs = slice.panels * kPanel;
  // F32 panels are a matrix built outside the encoder, as the transducer search builds its own, a few rows at a time, which
  // the NEON kernel does sooner than a matrix can be gathered.
  if (!w.whole && w.type == WeightType::kF32) return product(w, slice, x, x_stride, rows, y, y_stride, bias, activation, scratch);
  static thread_local std::vector<float> gathered;
  const float* matrix;
  int stride = outputs;
  if (w.whole) {
    stride = w.panels() * kPanel;
    matrix = reinterpret_cast<const float*>(w.data) + static_cast<size_t>(slice.depth) * stride + slice.panel * kPanel;
  } else {
    gathered.resize(static_cast<size_t>(slice.depths) * outputs);
    matrix = gathered.data();
    for (int p = 0; p < slice.panels; ++p) {
      const uint8_t* from = w.data + (slice.panel + p) * w.panel_bytes();
      float* to = gathered.data() + p * kPanel;
      const size_t k = static_cast<size_t>(slice.depth);
      if (w.type == WeightType::kF16) {
        for (int i = 0; i < slice.depths; ++i) store(to + static_cast<size_t>(i) * outputs, load_f16(from + (k + i) * 32));
      } else if (w.type == WeightType::kBf16) {
        for (int i = 0; i < slice.depths; i += 2) {
          load_bf16_pairs(from + (k + i) * 32, to + static_cast<size_t>(i) * outputs, to + static_cast<size_t>(i + 1) * outputs);
        }
      } else {
        for (int i = 0; i < slice.depths; i += 32) {
          const uint8_t* values = from + (k + i) / 32 * 544;
          const V scale = load_f16(values);
          for (int j = 0; j < 32; ++j) {
            store(to + static_cast<size_t>(i + j) * outputs, multiply(load_i8(values + 32 + j * 16), scale));
          }
        }
      }
    }
  }
  // A strided convolution is a product whose rows of x overlap (x_stride < depth), which the NEON kernel reads as it is and
  // BLAS refuses: those rows are laid out one after the other first.
  static thread_local std::vector<float> apart;
  if (x_stride < static_cast<size_t>(slice.depths)) {
    apart.resize(static_cast<size_t>(rows) * slice.depths);
    for (int r = 0; r < rows; ++r) memcpy(apart.data() + static_cast<size_t>(r) * slice.depths, x + r * x_stride, slice.depths * sizeof(float));
    x = apart.data();
    x_stride = static_cast<size_t>(slice.depths);
  }
  cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasNoTrans, rows, outputs, slice.depths, 1.f, x, static_cast<int>(x_stride),
              matrix, stride, 0.f, y, static_cast<int>(y_stride));
  if (!bias) return;
  const float* add = w.bias + static_cast<size_t>(slice.panel) * kPanel;
  for (int r = 0; r < rows; ++r) {
    for (int i = 0; i < outputs; i += kPanel) {
      float* at = y + r * y_stride + i;
      store(at, activate(plus(load(at), load(add + i)), activation));
    }
  }
}

}  // namespace

extern const Kernels kAccelerate;
const Kernels kAccelerate{accelerate_product, norm, rms, add, gate, rotate, depthwise, lay_out, attend, lstm, shifted_relu, best, widen, true};
#endif

}  // namespace mm_gigaam

// The CPU kernels (x86-64, and NEON on Android, macOS and Linux arm64): convolutions written straight from a blocked layout,
// with bias, shortcut and ReLU done on the accumulators before they reach memory, and the mean and deviation over time.
// Stride-1 3x3 convolutions use Winograd's F(2x2, 3x3): four outputs from 16 multiplications per pair of channels
// instead of 36.
#pragma once

#include <cstddef>

namespace mm_wespeaker {

constexpr int kBlock = 16;  // channels held side by side: one AVX-512, two AVX2 or four NEON registers

// A feature map of `blocks` x 16 channels over h x w positions, with zero positions round it, one before and two
// after in each direction, so a convolution never tests bounds (the second is read by Winograd's last patch when h
// or w is odd). Channel c of position (row, column) is at at(c / 16, row, column)[c % 16].
struct Map {
  float* data = nullptr;
  int blocks = 0, h = 0, w = 0;

  ptrdiff_t row_step() const { return static_cast<ptrdiff_t>(w + 3) * kBlock; }
  ptrdiff_t block_step() const { return (h + 3) * row_step(); }
  size_t floats() const { return static_cast<size_t>(blocks) * static_cast<size_t>(block_step()); }
  float* at(int block, int row, int column) const {
    return data + block * block_step() + (row + 1) * row_step() + (column + 1) * kBlock;
  }
};

struct Conv {
  int in = 0, out = 0, k = 0, stride = 1;
  // [out / 16][in][k * k][16]; for winograd() [out / 16][16][in][16], transformed, where BF16 kernels keep each two
  // input channels' values side by side in each output channel's 32 bits: [out / 16][16][(in + 1) / 2][16][2].
  const float* weights = nullptr;
  const float* bias = nullptr;     // [out]
};

constexpr int kMaxTiles = 24;  // the widest winograd() chunk, in 2x2 output patches
// Floats winograd() needs for one thread: 16 transformed values of each of 256 channels for one chunk.
constexpr size_t kScratch = size_t{16} * 256 * kMaxTiles;

struct Kernels {
  // Rows [first, last) of output block `block`: conv(x) + bias, plus residual if given, then ReLU if asked.
  void (*conv)(const Conv&, const Map& x, const Map& y, const Map* residual, bool relu, int block, int first, int last);
  // Stride 1, 3x3: output rows 2 * row and 2 * row + 1, output blocks [first_block, last_block), of the chunk of
  // `tiles` 2x2 patches number `chunk` (the last chunk is moved back to end on the last patch).
  void (*winograd)(const Conv&, const Map& x, const Map& y, const Map* residual, bool relu, int first_block,
                   int last_block, int row, int chunk, float* scratch);
  int tiles;
  // For each channel and row: the mean over columns, and the square root of the N - 1 variance plus 1e-7.
  // Both outputs hold blocks * 16 * h values, channel major.
  void (*statistics)(const Map& y, float* mean, float* deviation);
  int step;  // input channels per multiply-accumulate in winograd(): 1, or 2 in BF16
};

// nullptr unless this CPU has AVX-512 or AVX2 with FMA, or the build has the NEON form (MM_WESPEAKER_NEON). `bf16`
// asks for BF16 products, which this CPU may not have: the F32 kernels then compute, and Kernels::step says which were
// returned.
const Kernels* cpu_kernels(bool bf16 = false);

const Kernels& avx512_kernels();
const Kernels& avx512bf16_kernels();
const Kernels& avx2_kernels();
const Kernels& neon_kernels();

}  // namespace mm_wespeaker

#pragma once

#include <cstddef>
#include <cstdint>

// The inner loops of the CPU engine. cpu_kernels.cc alone is compiled for AVX2 on x86 (NEON is part of every
// 64-bit Arm), so this header holds plain types only and the engine asks for the table after checking the CPU.
namespace mm_pokka::cpu {

// A GGUF weight matrix in ggml's layout: `out` rows of `in` values, float32, float16 or Q8_0 blocks.
struct Matrix {
  enum Type { kF32, kF16, kQ8 };
  Type type = kF32;
  int in = 0;
  int out = 0;
  const uint8_t* data = nullptr;
  std::size_t stride = 0;  // bytes from one row to the next
};

struct Kernels {
  // Above zero: a float32 projection of at least this many frames is one call over all its rows, which threads itself.
  int blas_frames;
  // y[t * y_stride + o] = dot(row o of w, x[t * x_stride ...]) for t < frames and o in [first, last).
  // For a Q8_0 matrix `q` and `q_scale` hold the quantized x (one frame) and x is not read.
  void (*project)(const Matrix& w, const float* x, std::size_t x_stride, int frames, const int8_t* q,
                  const float* q_scale, float* y, std::size_t y_stride, int first, int last);
  void (*quantize)(const float* x, int n, int8_t* q, float* q_scale);  // n is a multiple of 32
  void (*norm)(const float* x, const float* scale, const float* bias, float* y, int n, bool centre);
  void (*silu)(float* x, int n);
  void (*gelu)(float* x, int n);
  void (*sigmoid)(float* x, int n);
  // Softmax attention of one head over `rows` cached rows of 64 keys and values, `stride` floats apart.
  void (*attend)(const float* query, const float* keys, const float* values, int rows, std::size_t stride,
                 float* out);
};

const Kernels* kernels();

}  // namespace mm_pokka::cpu

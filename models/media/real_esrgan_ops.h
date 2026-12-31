#pragma once

// The graph ops of the Real-ESRGAN engine. Each backend keeps its own layout for activations and weights, and the graph
// is the same on all of them: input -> convolutions -> emit.

#include <ggml-backend.h>
#include <ggml.h>

#include <atomic>
#include <cstdint>
#include <vector>

namespace vc::media::sr {

enum Activation : int32_t { kNone = 0, kLeaky = 1, kPrelu = 2 };

// One convolution: y = act(conv(x) + bias), then a * y + b * x0 + add when `residual`. x is the sources one after the
// other along the channels, x0 the first `outputs` channels of the first source.
struct Conv {
  int32_t activation = kNone;
  int32_t residual = 0;  // the a, b form
  float a = 1.0f, b = 0.0f;
  int32_t has_add = 0;
  int32_t upsample = 0;  // the sources are half the output's size: nearest-neighbour 2x first
  int32_t sources = 0;
};

// Where an emit writes: a window of the last layer, after the pixel shuffle.
struct Emit {
  int32_t shuffle = 1;  // 4: pixel shuffle of 48 channels, plus the nearest-neighbour upsampled input
  int32_t x = 0, y = 0;  // the window's origin in the output
};

struct CpuConv {
  Conv conv;
  std::atomic<int64_t> next{0};  // the next tile batch a thread takes; reset before every compute
};

struct CpuEmit {
  Emit emit;
};

// Activation tensors on the CPU: [16, width, height, channels / 16], FP32.
// Weights are kept as the network has them, [16 outputs, 9 taps, inputs, outputs / 16], FP16 or FP32. cpu_weights makes
// their Winograd F(4x4, 3x3) transform, [16, inputs, outputs / 16, 36] FP32, just before the convolution that reads it,
// so that only one convolution's (under 2 MB) is in memory and not every one's (268 MB for x4plus).
void cpu_weights(ggml_tensor* dst, int ith, int nth, void* userdata);  // src: the kept weights
void cpu_conv(ggml_tensor* dst, int ith, int nth, void* userdata);    // src: weight, bias, prelu?, add?, sources
void cpu_input(ggml_tensor* dst, int ith, int nth, void* userdata);   // src: FP32 [channels, width, height]
void cpu_emit(ggml_tensor* dst, int ith, int nth, void* userdata);    // src: last, input?  dst: [3, w, h] I8, I16 or F32
// The instruction set the CPU kernels run with: "avx512", "avx2", "neon" or "scalar".
const char* cpu_isa();
// Vectors the CPU kernels need: at least AVX2 and FMA on x86-64.
bool cpu_supported();

}  // namespace vc::media::sr

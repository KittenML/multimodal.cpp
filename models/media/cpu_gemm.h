#pragma once

#include <vector>

struct ggml_context;
struct ggml_tensor;

namespace vc::media {

// Cache-blocked x86 products y[n][m] = sum_k x[n][k] * w[m][k]: F32 activations, F32 or BF16 weights, FP32 accumulation.
//   avx2, avx512: one FMA per depth step in order, so both give the same bytes at any thread count.
//   amx:          BF16 tile products. Every F32 value is split into its BF16 rounding and the BF16 remainder, which
//                 keeps about 16 significant bits, close to FP32 results.
enum class CpuGemm { none, avx2, avx512, amx };

// Fastest kernel this CPU and OS can run, chosen once. MM_QWEN_IMAGE_CPU_GEMM=0|avx2|avx512 lowers it (0: none).
CpuGemm cpu_gemm_kernel();
// Every kernel this CPU can run, slowest first, whatever the variable says.
std::vector<CpuGemm> cpu_gemm_kernels();

// True for a tensor the kernels can read directly: a kernel is available and the data is in host memory.
bool cpu_gemm_reads(const ggml_tensor* weight);

// weight [depth, outputs, batch] x input [depth, tokens, batch] -> F32 [outputs, tokens, batch]. Both in host memory.
ggml_tensor* cpu_gemm(ggml_context* context, CpuGemm kernel, ggml_tensor* weight, ggml_tensor* input);

// True if the kernel has a faster mode that rounds the activations to BF16, the publisher's own BF16 arithmetic, with
// FP32 accumulation: one tile product instead of two with AMX, VDPBF16PS on AMD.
bool cpu_gemm_rounds(CpuGemm kernel);

// The input in the order the kernel reads it, for several products that share it (cpu_gemm packs a plain input itself).
// `rounded` asks for the BF16 activation mode, which only BF16 weights may use.
ggml_tensor* cpu_gemm_pack_input(ggml_context* context, CpuGemm kernel, ggml_tensor* input, bool rounded = false);
bool cpu_gemm_packed_input(const ggml_tensor* input);

// Rearranges a host BF16 weight in place into the order the kernel reads it, so products stream it from memory and
// skip their packing step. Afterwards only cpu_gemm with the same kernel can read it. Other types, and shapes that are
// not a whole number of panels, stay as they are.
void cpu_gemm_pack_weight(CpuGemm kernel, ggml_tensor* weight);
bool cpu_gemm_packed_weight(const ggml_tensor* weight);

// 2D convolution on the same kernels: F32 weight [kw, kh, channels, outputs] and bias [outputs], contiguous F32 input
// [width, height, channels] -> [width', height', outputs]. All in host memory.
ggml_tensor* cpu_conv_2d(ggml_context* context, CpuGemm kernel, ggml_tensor* weight, ggml_tensor* bias, ggml_tensor* input,
                         int stride, int padding);

}  // namespace vc::media

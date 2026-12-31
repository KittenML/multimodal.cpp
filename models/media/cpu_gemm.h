#pragma once

#include <array>
#include <cstdint>
#include <span>
#include <vector>

struct ggml_context;
struct ggml_tensor;

namespace vc::media {

// Cache-blocked x86 products y[n][m] = sum_k x[n][k] * w[m][k]: F32 activations, F32, F16, BF16 or quantised weights, FP32
// accumulation.
//   avx2, avx512: one FMA per depth step in order, so both give the same bytes at any thread count.
//   amx:          BF16 tile products. Every F32 value is split into its BF16 rounding and the BF16 remainder, which
//                 keeps about 16 significant bits, close to FP32 results.
// 64-bit Arm Linux and Android (cpu_gemm_neon.cc) have `neon`, for the operations of transformer models only.
enum class CpuGemm { none, avx2, avx512, amx, neon };

// Fastest kernel this CPU and OS can run, chosen once. MM_QWEN_IMAGE_CPU_GEMM=0|avx2|avx512 lowers it (0: none).
CpuGemm cpu_gemm_kernel();
// Every kernel this CPU can run, slowest first, whatever the variable says.
std::vector<CpuGemm> cpu_gemm_kernels();
// For a model that needs no image operation: cpu_gemm_kernel(), and on 64-bit Arm Linux and Android `neon`, which has
// cpu_gemm_pack_input, cpu_gemm_pack_patches, cpu_gemm, cpu_gemm_gated and cpu_attention. The variable's 0 turns it off.
CpuGemm cpu_transformer_kernel();

// True for a tensor the kernels can read directly: a kernel is available and the data is in host memory.
bool cpu_gemm_reads(const ggml_tensor* weight);

// weight [depth, outputs, batch] x input [depth, tokens, batch] -> F32 [outputs, tokens, batch]. Both in host memory.
ggml_tensor* cpu_gemm(ggml_context* context, CpuGemm kernel, ggml_tensor* weight, ggml_tensor* input);

// True if the kernel has a faster mode that rounds the activations to BF16, the publisher's own BF16 arithmetic, with
// FP32 accumulation: one tile product instead of two with AMX, VDPBF16PS on AMD.
bool cpu_gemm_rounds(CpuGemm kernel);

// The input in the order the kernel reads it, for several products that share it (cpu_gemm packs a plain input itself).
// `rounded` rounds the values to BF16, for BF16 weights and quantised ones (which are then rounded too); a kernel without
// a BF16 mode gives the same result with its FP32 products.
ggml_tensor* cpu_gemm_pack_input(ggml_context* context, CpuGemm kernel, ggml_tensor* input, bool rounded = false);
// A convolution as a product: the packed side x side patches of an image [channels, width, height], one token per output pixel.
// The weight is then [channels * side * side, outputs] with the channels innermost, and the result [outputs, width' * height'].
ggml_tensor* cpu_gemm_pack_patches(ggml_context* context, CpuGemm kernel, ggml_tensor* image, int side, int stride, int padding,
                                   bool rounded = false);
// Packed norm(hidden) * (1 + scale) + shift for hidden [width, tokens]. A row of `modulation` holds the shift, the scale and
// (optional here) the gate of one timestep, `width` values each; `rows` (I32) tells the row of every token, null: all 0.
ggml_tensor* cpu_gemm_pack_modulated(ggml_context* context, CpuGemm kernel, ggml_tensor* hidden, ggml_tensor* modulation,
                                     ggml_tensor* rows, bool rounded);
// silu(input x gate) * (input x up), packed as the input of the next product: both halves of a SwiGLU layer in one pass.
// gate and up have the same type and shape, with a multiple of 32 outputs.
ggml_tensor* cpu_gemm_gated(ggml_context* context, CpuGemm kernel, ggml_tensor* gate, ggml_tensor* up, ggml_tensor* input,
                            bool rounded);
// hidden + gate * (first + second), with the gates of `modulation` (see cpu_gemm_pack_modulated). `second` can be null.
ggml_tensor* cpu_gated_sum(ggml_context* context, ggml_tensor* hidden, ggml_tensor* first, ggml_tensor* second,
                           ggml_tensor* modulation, ggml_tensor* rows, bool rounded);
bool cpu_gemm_packed_input(const ggml_tensor* input);

// Rearranges a host BF16 weight in place into the order the kernel reads it, so products stream it from memory and
// skip their packing step. Afterwards only cpu_gemm with the same kernel can read it. Other types, and shapes that are
// not a whole number of panels, stay as they are.
void cpu_gemm_pack_weight(CpuGemm kernel, ggml_tensor* weight);
bool cpu_gemm_packed_weight(const ggml_tensor* weight);
// ggml_mul_mat, on these kernels in BF16 arithmetic when the weight is packed for them.
ggml_tensor* cpu_packed_mul_mat(ggml_context* context, ggml_tensor* weight, ggml_tensor* input);

// 2D convolution on the same kernels: F32, F16 or BF16 weight [kw, kh, channels, outputs] and bias [outputs], contiguous F32 input
// [width, height, channels] -> [width', height', outputs]. All in host memory.
ggml_tensor* cpu_conv_2d(ggml_context* context, CpuGemm kernel, ggml_tensor* weight, ggml_tensor* bias, ggml_tensor* input,
                         int stride, int padding);
// Root mean square norm (epsilon 1e-24) of every pixel of a contiguous F32 image [width, height, channels] over its channels,
// times the F32 scale of every channel, followed by silu if asked. For CPUs with any of the kernels.
ggml_tensor* cpu_pixel_norm(ggml_context* context, ggml_tensor* input, ggml_tensor* weight, bool silu);
// Group norm (epsilon 1e-6) of an F32 image [width, height, channels] with the F32 scale and shift of every channel, followed
// by silu if asked. For CPUs with any of the kernels.
ggml_tensor* cpu_group_norm(ggml_context* context, ggml_tensor* input, int groups, ggml_tensor* weight, ggml_tensor* bias, bool silu);

// How the elements of a 128-wide head are split over the position axes, and what the positions of an axis are multiplied by.
struct CpuRotaryAxes {
  std::array<int, 4> widths{};  // 0: no such axis
  std::array<float, 4> scales{1, 1, 1, 1};
};
// Rotary position embedding (base 10000). The table [128, tokens] holds the cosine and sine of every element pair and serves
// every block. `axes` must outlive the graph.
ggml_tensor* cpu_rotary_table(ggml_context* context, std::span<ggml_tensor* const> positions, const CpuRotaryAxes& axes);
// input [width * heads, tokens] -> [width, heads, tokens]: each head RMS-normalised, scaled by `scale` [width], rotated.
// BF16 arithmetic rounds the input and the result, and with `steps` also the normalised and the scaled values in between.
enum class CpuHeadRounding { none, ends, steps };
ggml_tensor* cpu_rotary_heads(ggml_context* context, ggml_tensor* input, ggml_tensor* scale, ggml_tensor* table,
                              CpuHeadRounding rounding = CpuHeadRounding::none);

// Scaled dot-product attention: query [width, heads, queries], key and value [width, heads, tokens], an optional cached
// prefix that comes before them (keys [width, prefix, heads] and values [prefix, width, heads]), and an optional mask
// [prefix + tokens, queries] added to the scores -> [width * heads, queries]. All F32 (mask F32 or F16), width a multiple
// of 32. `rounded` is for a query that is rounded to BF16 already: it rounds the keys and the values too, and the softmax
// where PyTorch does; scores and sums stay FP32.
// Keys and values with fewer heads are shared by neighbouring query heads. `visible` limits what a query sees without a mask.
struct CpuVisible {
  uint32_t window = 0;  // the tokens fall into windows of this length (the last can be shorter) that see only themselves; 0: one
  bool causal = false;  // nothing after the query itself
};
ggml_tensor* cpu_attention(ggml_context* context, CpuGemm kernel, ggml_tensor* query, ggml_tensor* key, ggml_tensor* value,
                           ggml_tensor* prefix_keys, ggml_tensor* prefix_values, ggml_tensor* mask, bool rounded = false,
                           CpuVisible visible = {});

}  // namespace vc::media

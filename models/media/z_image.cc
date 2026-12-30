// Z-Image as in the publisher's diffusers code (transformer_z_image.py, pipeline_z_image.py).
#include "z_image.h"

#include "cpu_gemm.h"
#include "dit_ops.h"
#include "fast_f16_sums.h"
#include "flux_image_3_vae.h"
#include "ggml_weight_stream.h"
#include "gpu_scratch.h"
#include "lent_blocks.h"
#include "minimax_h3_weights.h"
#include "parallel_load.h"
#include "qwen3_vl_text.h"
#include "qwen_image_tokenizer.h"
#include "registered_memory.h"
#include "shared_layers.h"
#include "single_stream_dit.h"

#if defined(__APPLE__)
#include <sys/mman.h>
#include <unistd.h>
#endif

#include <ggml-alloc.h>
#include <ggml.h>

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <map>
#include <mutex>
#include <new>
#include <numeric>
#include <random>
#include <stdexcept>
#include <unordered_map>

namespace vc::media {
namespace {

using dit::Axes, dit::Block, dit::Buffer, dit::Context, dit::Weights, dit::context, dit::kNormEpsilon, dit::kStaging;

constexpr int64_t kHeads = 30, kHead = 128, kWidth = kHeads * kHead, kLatent = 16, kPatch = 2 * 2 * kLatent;
constexpr int64_t kTextWidth = 2560, kTime = 256, kMultiple = 32;
constexpr int kLayers = 30, kRefiners = 2, kTextLayers = 35;  // the pipeline takes hidden_states[-2] of the 36 layers
constexpr std::array<int, 3> kAxes{32, 48, 48};
// What a 1024 picture needs on the card beside the weights: measured 1.75 GiB on NVIDIA and, with 16-bit maps in the decoder,
// 1.5 GiB on AMD. AMD cards without those kernels decode with FP32 activations: 3.9 GiB.
constexpr size_t kWorkspace = size_t(2) << 30, kWorkspaceHip = size_t(4) << 30;
// The same when layers take turns, without a margin: a size that the model fits in must not cost more turns than it needs.
constexpr size_t kWorkspaceTurns = size_t(1600) << 20;
// With offload, the last layers are on the card only while it denoises, which makes room for the decode, the peak of the
// request. Each is 0.36 GB and takes about 15 ms to copy in. ROCm's FP32 decode needs more room. On the AMD cards of radeon.h
// some layers take turns in one place instead (shared_layers.h): kSharedLayers, or more when the rest would not fit.
constexpr int kOffloadedLayers = 2, kOffloadedLayersHip = 8, kSharedLayers = 6;
constexpr double kRopeTheta = 256.0, kTextRopeTheta = 1e6;
constexpr float kFinalEpsilon = 1e-6f;
// Under --offload SIZE, beside the weights and a graph: what CUDA or HIP takes for its context and kernels, the BLAS
// library for its workspace, and what the text encoder needs while it streams.
constexpr size_t kCardRoom = size_t(768) << 20, kTextRoom = size_t(1) << 30;
// Activations of this model pass the F16 range inside the attention and the gated MLP (NaN pictures with F16 and Q4_K
// weights). Those results go straight into an RMS norm, so a smaller value going in changes nothing there, as long as the
// norm's epsilon takes the square of the factor.
constexpr float kRange = 1.0f / 64.0f;
constexpr int64_t kMaxRows = 32768;  // no matrix of the transformer has more rows

using Allocator = std::unique_ptr<ggml_gallocr, decltype(&ggml_gallocr_free)>;

bool is_metal(ggml_backend* backend) {
  auto* registry = ggml_backend_dev_backend_reg(ggml_backend_get_device(backend));
  return registry && std::string_view(ggml_backend_reg_name(registry)) == "MTL";
}

double now() { return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count(); }

std::array<ggml_tensor*, 11> tensors_of(const Qwen3VLTextWeights& w) {
  return {w.input_norm, w.query, w.key, w.value, w.query_norm, w.key_norm, w.projection, w.output_norm, w.gate, w.up, w.down};
}

std::array<ggml_tensor**, 14> fields(Block& b) {
  return {&b.norm1, &b.norm2, &b.ffn_norm1, &b.ffn_norm2, &b.q, &b.k, &b.v, &b.out,
          &b.norm_q, &b.norm_k, &b.w13, &b.w2, &b.modulation, &b.modulation_bias};
}

std::vector<ggml_tensor*> tensors_of(Block& b) {
  std::vector<ggml_tensor*> result;
  for (auto** field : fields(b))
    if (*field) result.push_back(*field);
  return result;
}

}  // namespace

namespace dit {
namespace {

// ggml's quantized matmuls round the activations to int8, which the publisher's code does not. rows is set for a request
// with publisher_precision: the indices 0, 1, 2, ... with which get_rows expands a quantized weight to FP32 (ggml's CUDA
// copy cannot read Q4_K).
ggml_tensor* dense(ggml_context* c, ggml_tensor* weight, ggml_tensor* rows) {
  if (!rows || !ggml_is_quantized(weight->type)) return weight;
  return ggml_get_rows(c, weight, ggml_view_1d(c, rows, weight->ne[1], 0));
}

// Which weights run the BF16 arithmetic: BF16 ones, and Q8_0 where BF16 pairs multiply as fast as FP32.
bool in_bfloat(CpuGemm kernel, const ggml_tensor* weight) {
  // shortcut: Q8_0 timed on Zen 4 and Zen 5 only; AMX keeps FP32 for it until timed on an Intel CPU.
  return weight->type == GGML_TYPE_BF16 ||
         (weight->type == GGML_TYPE_Q8_0 && kernel == CpuGemm::avx512 && cpu_gemm_rounds(kernel));
}

// The blocks' matmuls. On an x86 CPU the packed kernels of cpu_gemm.h run them: ggml's own BF16 product there is one dot
// product per output value. Q4_K stays with ggml, whose int8 product is faster than unpacking it on Zen 4, unless the
// request asks for the publisher's precision: then quantized weights multiply BF16 activations here too. FP32 results.
ggml_tensor* product(ggml_context* c, CpuGemm kernel, ggml_tensor* weight, ggml_tensor* input, bool exact) {
  if (kernel == CpuGemm::none || (weight->type == GGML_TYPE_Q4_K && !exact)) return ggml_mul_mat(c, weight, input);
  const bool bfloat = in_bfloat(kernel, weight) || (exact && ggml_is_quantized(weight->type));
  return cpu_gemm(c, kernel, weight, cpu_gemm_pack_input(c, kernel, input, bfloat));
}

}  // namespace

Block block(Weights& w, const std::string& p, const char* modulation, bool adjacent) {
  Block b{};
  b.norm1 = w.at(p + "attention_norm1.weight");
  b.norm2 = w.at(p + "attention_norm2.weight");
  b.ffn_norm1 = w.at(p + "ffn_norm1.weight");
  b.ffn_norm2 = w.at(p + "ffn_norm2.weight");
  b.q = w.at(p + "attention.to_q.weight", adjacent);
  b.k = w.at(p + "attention.to_k.weight", adjacent);
  b.v = w.at(p + "attention.to_v.weight");
  b.out = w.at(p + "attention.to_out.0.weight");
  b.norm_q = w.at(p + "attention.norm_q.weight", adjacent);
  b.norm_k = w.at(p + "attention.norm_k.weight", adjacent);
  b.w13 = w.joined(p + "feed_forward.w1.weight", p + "feed_forward.w3.weight");  // one matmul for both halves
  b.w2 = w.at(p + "feed_forward.w2.weight");
  if (modulation) {
    b.modulation = w.at(p + modulation + ".weight");
    b.modulation_bias = w.at(p + modulation + ".bias");
  }
  return b;
}

ggml_tensor* linear(ggml_context* c, ggml_tensor* weight, ggml_tensor* bias, ggml_tensor* input, ggml_tensor* rows) {
  auto* result = ggml_mul_mat(c, dense(c, weight, rows), input);
  return bias ? ggml_add(c, result, bias) : result;
}

// range: the factor the values going into x were scaled by.
ggml_tensor* rms(ggml_context* c, ggml_tensor* x, ggml_tensor* scale, float range) {
  return ggml_mul(c, ggml_rms_norm(c, x, kNormEpsilon * range * range), scale);
}

// One transformer block on [width, tokens]. cosine and sine are [head / 2, 1, tokens] in the half-split layout of the
// query and key weights. Null (Z-Image on ROCm): `at` holds the tokens' positions and the q and k weights were loaded
// with adjacent pairs. time is null for the unmodulated context refiner. halves (Metal): the matmuls
// read 16-bit activations, except for FP32 weights and publisher_precision.
ggml_tensor* run_block(ggml_context* c, CpuGemm kernel, const Block& b, ggml_tensor* x, ggml_tensor* cosine,
                       ggml_tensor* sine, ggml_tensor* time, bool hip, ggml_tensor* rows, const Axes& at, bool halves,
                       ggml_tensor* positions) {
  const bool exact = rows != nullptr;
  const int64_t head = b.norm_q->ne[0], count = b.q->ne[1] / head, width = b.out->ne[1];
  // Metal's matrix units then read half the bytes, and reading them is most of the wide products (w2 reads 10,240 values
  // a token). BF16 weights take BF16, as their kernels have no F16 form.
  const auto narrow = [&](ggml_tensor* value, const ggml_tensor* weight) {
    if (!halves || exact || weight->type == GGML_TYPE_F32) return value;
    return ggml_cast(c, value, weight->type == GGML_TYPE_BF16 ? GGML_TYPE_BF16 : GGML_TYPE_F16);
  };
  const auto mul_mat = [&](ggml_tensor* weight, ggml_tensor* input) {
    // ROCm's matmuls of quantized weights take F16 activations already, and the CPU kernels BF16 ones (product()).
    if (!hip && kernel == CpuGemm::none) weight = dense(c, weight, rows);
    auto* out = product(c, kernel, weight, input, exact);
    if (hip && weight->type != GGML_TYPE_F32) {  // ask for ggml-hip's WMMA matmul (fused with the step around it)
      if (weight->type == GGML_TYPE_BF16) ggml_prec_set_acc(out, GGML_PREC_BF16);
      else ggml_prec_set_src(out, GGML_PREC_F16, 1);
    }
    return out;
  };
  const int64_t tokens = x->ne[1];
  ggml_tensor *scale_msa = nullptr, *gate_msa = nullptr, *scale_mlp = nullptr, *gate_mlp = nullptr;
  if (time) {
    auto* m = linear(c, b.modulation, b.modulation_bias, time, rows);
    const auto part = [&](int i) { return ggml_view_1d(c, m, width, i * width * ggml_element_size(m)); };
    scale_msa = ggml_scale_bias(c, part(0), 1.0f, 1.0f);
    gate_msa = ggml_tanh(c, part(1));
    scale_mlp = ggml_scale_bias(c, part(2), 1.0f, 1.0f);
    gate_mlp = ggml_tanh(c, part(3));
  }
  // RMS norm then the modulation. On ROCm the two weights multiply first, so the activation is written once.
  const auto modulated = [&](ggml_tensor* value, ggml_tensor* weight, ggml_tensor* scale) {
    if (!scale) return rms(c, value, weight);
    return hip ? rms(c, value, ggml_mul(c, weight, scale)) : ggml_mul(c, rms(c, value, weight), scale);
  };
  auto* input = narrow(modulated(x, b.norm1, scale_msa), b.q);
  const auto heads = [&](ggml_tensor* weight) {
    return ggml_reshape_3d(c, mul_mat(weight, input), head, count, tokens);
  };
  const auto rotated = [&](ggml_tensor* weight, ggml_tensor* scale) {
    auto* h = rms(c, heads(weight), scale);
    if (positions) {  // Ideogram: frequencies i < 60 take height (i % 3 == 1) and width (2), the rest the first position
      int sections[] = {20, 20, 20, int(head / 2) - 60};
      return ggml_rope_multi(c, h, positions, nullptr, int(head), sections, GGML_ROPE_TYPE_IMROPE, 0, 5e6f, 1.0f, 0.0f,
                             1.0f, 0.0f, 0.0f);
    }
    if (!cosine) {  // ROCm Z-Image: one rope per axis on adjacent pairs: ggml-hip fuses this chain with the norm
      for (int axis = 0, first = 0; axis < int(kAxes.size()); first += kAxes[axis++])
        h = ggml_rope_set_offset(ggml_rope_ext(c, h, at[axis], nullptr, kAxes[axis], GGML_ROPE_TYPE_NORMAL, 0, float(kRopeTheta),
                                               1.0f, 0.0f, 1.0f, 0.0f, 0.0f), first);
      return h;
    }
    const auto half = [&](int i) {
      return ggml_view_3d(c, h, head / 2, count, tokens, h->nb[1], h->nb[2], i * head / 2 * h->nb[0]);
    };
    auto *low = half(0), *high = half(1);
    auto* left = ggml_sub(c, ggml_mul(c, low, cosine), ggml_mul(c, high, sine));
    auto* right = ggml_add(c, ggml_mul(c, high, cosine), ggml_mul(c, low, sine));
    return ggml_concat(c, left, right, 0);
  };
  ggml_tensor* attended = nullptr;
  if (kernel != CpuGemm::none) {  // FP32 [head, heads, tokens] as the CPU kernel reads it; BF16 products where it has them
    const bool bfloat = (in_bfloat(kernel, b.q) || (exact && ggml_is_quantized(b.q->type))) && cpu_gemm_rounds(kernel);
    auto* query = rotated(b.q, b.norm_q);
    if (bfloat) query = ggml_cast(c, ggml_cast(c, query, GGML_TYPE_BF16), GGML_TYPE_F32);
    attended = cpu_attention(c, kernel, query, rotated(b.k, b.norm_k), heads(b.v), nullptr, nullptr, nullptr, bfloat);
  } else if (hip) {  // views, not copies: the WMMA attention reads by strides
    const auto turned = [&](ggml_tensor* t) { return ggml_permute(c, t, 0, 2, 1, 3); };
    auto* query = turned(rotated(b.q, b.norm_q));
    auto* key = turned(ggml_cast(c, rotated(b.k, b.norm_k), GGML_TYPE_F16));
    auto* value = turned(ggml_cast(c, ggml_scale(c, heads(b.v), kRange), GGML_TYPE_F16));
    attended = ggml_flash_attn_ext(c, query, key, value, nullptr, 1.0f / std::sqrt(float(head)), 0.0f, 0.0f);
    ggml_prec_set_acc(attended, GGML_PREC_F32);
  } else {
    const auto by_head = [&](ggml_tensor* t) { return ggml_cont(c, ggml_permute(c, t, 0, 2, 1, 3)); };
    auto* query = by_head(rotated(b.q, b.norm_q));
    auto* key = ggml_cont(c, ggml_permute(c, ggml_cast(c, rotated(b.k, b.norm_k), GGML_TYPE_F16), 0, 2, 1, 3));
    auto* value = ggml_cont(c, ggml_permute(c, ggml_cast(c, ggml_scale(c, heads(b.v), kRange), GGML_TYPE_F16), 0, 2, 1, 3));
    attended = ggml_flash_attn_ext(c, query, key, value, nullptr, 1.0f / std::sqrt(float(head)), 0.0f, 0.0f);
    ggml_prec_set_acc(attended, GGML_PREC_F32);
  }
  attended = narrow(ggml_reshape_2d(c, attended, width, tokens), b.out);
  auto* added = rms(c, mul_mat(b.out, attended), b.norm2, kernel != CpuGemm::none ? 1.0f : kRange);  // the values were scaled
  if (time) added = ggml_mul(c, added, gate_msa);
  x = ggml_add(c, x, added);

  auto* both = mul_mat(b.w13, narrow(modulated(x, b.ffn_norm1, scale_mlp), b.w13));
  const auto half_of = [&](int i) {
    return ggml_view_2d(c, both, b.w2->ne[0], tokens, both->nb[1], i * b.w2->ne[0] * both->nb[0]);
  };
  auto* gated = ggml_scale(c, hip ? ggml_swiglu(c, both) : ggml_mul(c, ggml_silu(c, half_of(0)), half_of(1)), kRange);
  added = rms(c, mul_mat(b.w2, narrow(gated, b.w2)), b.ffn_norm2, kRange);
  if (time) added = ggml_mul(c, added, gate_mlp);
  return ggml_add(c, x, added);
}

// The same rows as BF16 without an FP32 copy of the weights: ggml's CUDA kernel writes the type of its result, though
// ggml_get_rows only declares FP32. CUDA only.
ggml_tensor* bfloat16_rows(ggml_context* c, ggml_tensor* weight, ggml_tensor* rows) {
  auto* result = ggml_new_tensor_2d(c, GGML_TYPE_BF16, weight->ne[0], weight->ne[1]);
  result->op = GGML_OP_GET_ROWS;
  result->src[0] = weight;
  result->src[1] = ggml_view_1d(c, rows, weight->ne[1], 0);
  return result;
}

}  // namespace dit

namespace {

using dit::bfloat16_rows, dit::linear, dit::rms, dit::run_block;

// The same block with the fused kernels (dit_ops.h, CUDA with BF16 weights): activations between the matmuls are BF16
// as in the publisher's run, and each element-wise step between two matmuls reads and writes its tensor once. table holds,
// per token, the kHead / 2 cosines and then the sines. sums16: F16 weights run with F16 tensor core sums, BF16 in and out.
ggml_tensor* run_fused(ggml_context* c, const Block& b, ggml_tensor* x, ggml_tensor* table, ggml_tensor* time, bool sums16,
                       ggml_tensor* rows) {
  const bool exact = rows != nullptr;
  const int64_t tokens = x->ne[1];
  ggml_tensor* gain[4] = {b.norm1, b.norm2, b.ffn_norm1, b.ffn_norm2};  // each norm's weight times its modulation
  if (time) {
    auto* m = linear(c, b.modulation, b.modulation_bias, time, rows);
    for (int i = 0; i < 4; ++i) {
      auto* part = ggml_view_1d(c, m, kWidth, i * kWidth * ggml_element_size(m));
      gain[i] = ggml_mul(c, gain[i], i % 2 ? ggml_tanh(c, part) : ggml_scale_bias(c, part, 1.0f, 1.0f));
    }
  }
  const auto modnorm = [&](ggml_tensor* value, ggml_tensor* weight, float range = 1.0f) {
    return dit_op(c, "ggml_internal_dit_modnorm", GGML_TYPE_BF16, {value->ne[0], value->ne[1], 1}, {value, weight},
                  {dit_bits(kNormEpsilon * range * range)});
  };
  const auto add = [&](ggml_tensor* value, ggml_tensor* term) {
    return dit_op(c, "ggml_internal_dit_residual", GGML_TYPE_BF16, {value->ne[0], value->ne[1], 1}, {value, term});
  };
  // Without sums16, F16 weights take FP32 rows, as quantized ones do: kRange keeps their F16 activations in range where an
  // RMS norm follows anyway. The F16-sum kernel scales every row itself. range_of: the factor product() applies.
  const auto range_of = [&](const ggml_tensor* weight) {
    const bool as_is = weight->type == GGML_TYPE_BF16 || (weight->type == GGML_TYPE_F16 && sums16) ||
                       (exact && ggml_is_quantized(weight->type));
    return as_is ? 1.0f : kRange;
  };
  const auto product = [&](ggml_tensor* weight, ggml_tensor* value, float range) {  // BF16 in and out
    if (weight->type == GGML_TYPE_BF16) return bfloat16_mul_mat(c, weight, value);
    if (weight->type == GGML_TYPE_F16 && sums16) {
      auto* out = bfloat16_mul_mat(c, weight, value);
      allow_float16_sums(out);
      return out;
    }
    if (exact && ggml_is_quantized(weight->type))  // dequantize to BF16 and multiply BF16 activations, as diffusers does
      return bfloat16_mul_mat(c, bfloat16_rows(c, weight, rows), value);
    auto* wide = ggml_cast(c, value, GGML_TYPE_F32);
    if (range != 1.0f) wide = ggml_scale(c, wide, range);
    return ggml_cast(c, ggml_mul_mat(c, weight, wide), GGML_TYPE_BF16);
  };
  auto* input = modnorm(x, gain[0]);
  const auto heads = [&](ggml_tensor* weight) {
    auto* out = product(weight, input, 1.0f);
    return ggml_view_3d(c, out, kHead, kHeads, tokens, kHead * out->nb[0], out->nb[1], 0);
  };
  const auto rotated = [&](ggml_tensor* weight, ggml_tensor* scale) {  // [kHead, tokens, kHeads]: norm and rotation
    return dit_op(c, "ggml_internal_dit_qk", GGML_TYPE_F16, {kHead, tokens, kHeads}, {heads(weight), scale, table},
                  {dit_bits(kNormEpsilon), 0, 1, 1});
  };
  auto* attended = dit_op(c, "ggml_internal_dit_attn", GGML_TYPE_BF16, {kWidth, tokens, 1},
                          {rotated(b.q, b.norm_q), rotated(b.k, b.norm_k), heads(b.v)},
                          {dit_bits(1.0f / std::sqrt(float(kHead)))});
  x = add(x, modnorm(product(b.out, attended, range_of(b.out)), gain[1], range_of(b.out)));
  auto* both = product(b.w13, modnorm(x, gain[2]), 1.0f);
  auto* gated = dit_op(c, "ggml_internal_dit_swiglu", GGML_TYPE_BF16, {both->ne[0] / 2, tokens, 1}, {both});
  return add(x, modnorm(product(b.w2, gated, range_of(b.w2)), gain[3], range_of(b.w2)));
}

struct Position {
  std::array<int, 3> at;
};

// cos and sin, [kHead / 2, 1, tokens] each, of the publisher's per-axis rotary angles.
std::pair<std::vector<float>, std::vector<float>> rope(const std::vector<Position>& positions) {
  constexpr int half = kHead / 2;
  std::vector<float> cosine(positions.size() * half), sine(cosine.size());
  for (size_t n = 0; n < positions.size(); ++n) {
    size_t i = n * half;
    for (int axis = 0; axis < 3; ++axis) {
      for (int k = 0; k < kAxes[axis]; k += 2, ++i) {
        const float angle = float(positions[n].at[axis] / std::pow(kRopeTheta, double(k) / kAxes[axis]));
        cosine[i] = std::cos(angle), sine[i] = std::sin(angle);
      }
    }
  }
  return {std::move(cosine), std::move(sine)};
}

// ggml's rope (ROCm) takes the positions of one axis per tensor. Separate inputs, not views of one: a view is a graph node,
// which would split the norm-and-rotations chain that ggml-hip fuses.
void set_axes(const Axes& tensors, const std::vector<Position>& positions) {  // the first positions, one per element
  for (size_t axis = 0; axis < tensors.size(); ++axis) {
    std::vector<int32_t> values(size_t(tensors[axis]->ne[0]));
    for (size_t n = 0; n < values.size(); ++n) values[n] = positions[n].at[axis];
    ggml_backend_tensor_set(tensors[axis], values.data(), 0, ggml_nbytes(tensors[axis]));
  }
}

ggml_tensor* input_tensor(ggml_context* c, ggml_type type, int64_t a, int64_t b = 1, int64_t d = 1) {
  auto* result = ggml_new_tensor_3d(c, type, a, b, d);
  ggml_set_input(result);
  return result;
}

void set(ggml_tensor* tensor, const void* data) { ggml_backend_tensor_set(tensor, data, 0, ggml_nbytes(tensor)); }

Axes axis_tensors(ggml_context* c, int64_t tokens) {
  Axes result;
  for (auto& tensor : result) tensor = input_tensor(c, GGML_TYPE_I32, tokens);
  return result;
}

std::vector<float> get(ggml_tensor* tensor) {
  std::vector<float> result(size_t(ggml_nelements(tensor)));
  ggml_backend_tensor_get(tensor, result.data(), 0, ggml_nbytes(tensor));
  return result;
}

}  // namespace

struct ZImage::Impl {
  Impl(const std::filesystem::path& transformer, const std::filesystem::path& text_encoder,
       const std::filesystem::path& tokenizer_path, const std::filesystem::path& vae_path, ggml_backend* device,
       const ZImageMemory& memory)
      : backend(device), denoiser(transformer, device), text(text_encoder, device), tail(denoiser, device),
        tokenizer(tokenizer_path),
        scratch(device), trace(std::getenv("MM_ZIMAGE_TRACE") != nullptr) {
    hip = std::string_view(ggml_backend_name(device)).starts_with("ROCm");
    metal = is_metal(device);
    const char* cache_option = std::getenv("MM_ZIMAGE_CAPTION_CACHE");
    cache_captions = hip && cache_option && std::string_view(cache_option) == "1";
    // Offload: the text encoder's layers stay in host memory and pass over the card one at a time when the three parts
    // and their working memory do not fit in the budget together. The embedding rows are always read on the host.
    // Transformer layers: on an NVIDIA or Radeon card they move to host memory as far as a request needs (lent_blocks.h).
    // Elsewhere the last layers are copied in for the denoising steps, or some take turns.
    // Metal has no host buffers, as its memory is the host's: there each text layer is copied straight from the mapped
    // file, and the transformer stays as it is, because moving its layers within one memory would free nothing.
    auto* host = ggml_backend_dev_host_buffer_type(ggml_backend_get_device(device));
    const bool streams = memory.lend && LentBlocks::supported(device);  // NVIDIA and recent Radeon, unless "none"
    // FP32 layers keep taking turns (shared_layers.h): on an RTX 3090 that started 6 s sooner than lending and drew no slower.
    lendable = streams && denoiser.source("layers.0.attention.to_q.weight").type != GGML_TYPE_F32;
    budget = memory.offload_budget_mib > 0 ? size_t(memory.offload_budget_mib) << 20 : 0;
    // The text encoder without the embedding table, which stays in its file, and without its last layer, which is not loaded.
    const size_t encoder = (std::filesystem::file_size(text_encoder) - text.source("embed_tokens.weight").bytes) *
                           kTextLayers / (kTextLayers + 1);
    int64_t offload_budget_mib = memory.offload_budget_mib;
    if (memory.automatic && offload_budget_mib < 0 && streams) {
      // Without the "offload" option: only when no request could run with every weight on the card.
      size_t free = 0, total = 0;
      ggml_backend_dev_memory(ggml_backend_get_device(device), &free, &total);
      if (std::filesystem::file_size(transformer) + encoder + std::filesystem::file_size(vae_path) + (size_t(512) << 20) > free) {
        offload_budget_mib = 0;
        told = true;
        std::fprintf(stderr, "note: Z-Image does not fit in the free GPU memory: part of it waits in system memory and is "
                             "copied in while it runs, which is slower\n");
      }
    }
    size_t cuda_room = 0;
    const size_t workspace = hip && !is_recent_radeon(ggml_backend_get_device(device)) ? kWorkspaceHip : kWorkspace;
    size_t room = 0;  // what the card may hold, with offload
    if (offload_budget_mib >= 0 && (host || metal) &&
        ggml_backend_dev_type(ggml_backend_get_device(device)) != GGML_BACKEND_DEVICE_TYPE_CPU) {
      size_t free = 0, total = 0;
      ggml_backend_dev_memory(ggml_backend_get_device(device), &free, &total);
      const size_t limit = offload_budget_mib ? size_t(offload_budget_mib) << 20 : free;
      cuda_room = std::min(limit, free);
      const size_t resident = std::filesystem::file_size(transformer) + encoder + std::filesystem::file_size(vae_path) +
                              workspace;
      room = limit;
      if (resident > limit) {
        streamed_text = true;
        // Metal: when the transformer does not fit beside the working memory either, its main layers stay in the mapped
        // file too and take turns on the device.
        mapped_blocks = metal && std::filesystem::file_size(transformer) + std::filesystem::file_size(vae_path) +
                                     kWorkspace > limit;
        uploads.reset(ggml_backend_dev_init(ggml_backend_get_device(device), nullptr));
        if (uploads && !create_queue(uploads.get())) uploads.reset();
      }
    }
    if (!streamed_text || metal) host = nullptr;
    mapped_text = streamed_text && metal;
    if (host && !lendable && SharedLayers::supported(device)) {
      int count = kSharedLayers;
      if (denoiser.source("layers.0.attention.to_q.weight").type == GGML_TYPE_F32) {
        // Each further layer that takes turns takes its bytes off the card. Every second layer at most: the next one is copied
        // in while the layer between them computes.
        size_t layer = 0;
        for (const char* part : {"attention.to_q", "attention.to_k", "attention.to_v", "attention.to_out.0", "feed_forward.w1",
                                 "feed_forward.w2", "feed_forward.w3", "adaLN_modulation.0"})
          layer += denoiser.source("layers.0." + std::string(part) + ".weight").bytes;
        // The free memory gets the margin: under WSL2 the driver reports more than it can give.
        const size_t whole = std::filesystem::file_size(transformer) + std::filesystem::file_size(vae_path) +
                             (offload_budget_mib > 0 ? kWorkspaceTurns : workspace);
        while (count < kLayers / 2 && whole > room + size_t(count - 1) * layer) ++count;
      }
      turns = SharedLayers::positions(count, kLayers);
    }
    // The CUDA tail path uploads all transformer weights together for denoising. F32 needs a shared slot
    // when offload is active, while the existing lower-precision CUDA and ROCm routes keep their placement.
    if (streamed_text && !lendable && std::string_view(ggml_backend_name(device)).starts_with("CUDA") &&
        denoiser.source("layers.0.attention.to_q.weight").type == GGML_TYPE_F32 &&
        SharedLayers::supports_sections(device)) {
      size_t layer_bytes = 0;
      for (const char* name : {"attention_norm1.weight", "attention_norm2.weight", "ffn_norm1.weight", "ffn_norm2.weight",
                               "attention.to_q.weight", "attention.to_k.weight", "attention.to_v.weight",
                               "attention.to_out.0.weight", "attention.norm_q.weight", "attention.norm_k.weight",
                               "feed_forward.w1.weight", "feed_forward.w2.weight", "feed_forward.w3.weight",
                               "adaLN_modulation.0.weight", "adaLN_modulation.0.bias"})
        layer_bytes += denoiser.source("layers.0." + std::string(name)).bytes;
      const size_t whole = std::filesystem::file_size(transformer) + std::filesystem::file_size(vae_path) + workspace;
      int count = kSharedLayers;
      while (count < kLayers / 2 && whole - size_t(count - 1) * layer_bytes > cuda_room) ++count;
      turns = SharedLayers::positions(count, kLayers);
      if (trace) std::fprintf(stderr, "z-image CUDA F32 offload: %d shared layers, budget %zu MiB\n", count, cuda_room >> 20);
    }
    offloaded = lendable || !host || !turns.empty() ? 0 : hip ? kOffloadedLayersHip : kOffloadedLayers;
    time_in = denoiser.at("t_embedder.mlp.0.weight");
    time_in_bias = denoiser.at("t_embedder.mlp.0.bias");
    time_out = denoiser.at("t_embedder.mlp.2.weight");
    time_out_bias = denoiser.at("t_embedder.mlp.2.bias");
    caption_norm = denoiser.at("cap_embedder.0.weight");
    caption_in = denoiser.at("cap_embedder.1.weight");
    caption_bias = denoiser.at("cap_embedder.1.bias");
    image_in = denoiser.at("all_x_embedder.2-1.weight");
    image_bias = denoiser.at("all_x_embedder.2-1.bias");
    image_pad = denoiser.at("x_pad_token");
    caption_pad = denoiser.at("cap_pad_token");
    final_modulation = denoiser.at("all_final_layer.2-1.adaLN_modulation.1.weight");
    final_modulation_bias = denoiser.at("all_final_layer.2-1.adaLN_modulation.1.bias");
    final_out = denoiser.at("all_final_layer.2-1.linear.weight");
    final_bias = denoiser.at("all_final_layer.2-1.linear.bias");
    for (int i = 0; i < kRefiners; ++i) {
      noise_refiner.push_back(dit::block(denoiser, "noise_refiner." + std::to_string(i) + '.', "adaLN_modulation.0", hip));
      context_refiner.push_back(dit::block(denoiser, "context_refiner." + std::to_string(i) + '.', nullptr, hip));
    }
    for (int i = 0; i < kLayers; ++i) {
      const bool in_tail = mapped_blocks || lendable || i >= kLayers - offloaded ||
                           std::find(turns.begin(), turns.end(), i) != turns.end();
      layers.push_back(dit::block(in_tail ? tail : denoiser, "layers." + std::to_string(i) + '.', "adaLN_modulation.0", hip));
      if (in_tail && !mapped_blocks && !lendable) host_layers.push_back(layers.back());
    }
    for (int i = 0; i < kTextLayers; ++i) {
      const auto p = "layers." + std::to_string(i) + '.';
      text_layers.push_back({text.at(p + "input_layernorm.weight"), text.at(p + "self_attn.q_proj.weight"),
                             text.at(p + "self_attn.k_proj.weight"), text.at(p + "self_attn.v_proj.weight"),
                             text.at(p + "self_attn.q_norm.weight"), text.at(p + "self_attn.k_norm.weight"),
                             text.at(p + "self_attn.o_proj.weight"), text.at(p + "post_attention_layernorm.weight"),
                             text.at(p + "mlp.gate_proj.weight"), text.at(p + "mlp.up_proj.weight"),
                             text.at(p + "mlp.down_proj.weight")});
    }
    if (streamed_text) {
      // One set of tensors on the card takes each text layer in turn.
      const auto first = tensors_of(text_layers.front());
      for (const auto& layer : text_layers) {
        const auto parts = tensors_of(layer);
        for (size_t i = 0; i < parts.size(); ++i)
          if (parts[i]->type != first[i]->type || ggml_nbytes(parts[i]) != ggml_nbytes(first[i]))
            throw std::runtime_error("Z-Image offload needs text encoder layers of one type and size");
      }
    }
    if (!host_layers.empty() && offload_budget_mib > 0) {
      // A size only decides whether to offload: say so when what stays on the card is more than it.
      size_t tail_bytes = 0;
      for (auto& layer : host_layers)
        for (auto** field : fields(layer))
          if (*field) tail_bytes += ggml_nbytes(*field);
      if (!turns.empty()) tail_bytes -= tail_bytes / turns.size();  // one place stays
      const size_t stays = std::filesystem::file_size(transformer) - tail_bytes + std::filesystem::file_size(vae_path) +
                           (hip && !turns.empty() ? kWorkspaceTurns : workspace);
      if (stays > size_t(offload_budget_mib) << 20)
        std::fprintf(stderr, "{\"event\":\"route_detail\",\"model\":\"z-image\",\"detail\":\"offload keeps most of the transformer on "
                             "the card: about %.1f GB stays there, more than the %.1f GB asked for\"}\n",
                     double(stays) / 1e9, double(offload_budget_mib) * (1 << 20) / 1e9);
    }
    // Fused kernels need the CUDA ops of tools/ggml_cuda_dit_ops.patch.
    auto probe = context(8);
    auto* row = ggml_new_tensor_1d(probe.get(), GGML_TYPE_BF16, kHead);
    auto* weight = ggml_new_tensor_1d(probe.get(), GGML_TYPE_F32, kHead);
    // FP32 weights keep FP32 activations. The CPU backend reports any custom op as supported, so ask for CUDA by name.
    fused = std::getenv("MM_ZIMAGE_PLAIN") == nullptr && layers.front().q->type != GGML_TYPE_F32 &&
            std::string_view(ggml_backend_name(device)).starts_with("CUDA") &&
            ggml_backend_supports_op(device, dit_op(probe.get(), "ggml_internal_dit_modnorm", GGML_TYPE_BF16,
                                                    {kHead, 1, 1}, {row, weight}));
    double start = now();
    if (mapped_text) text.map();
    else text.load(host);
    log("load text", start);
    start = now();
    denoiser.load();
    const auto load_vae = [&] {
      const double begin = now();
      vae = std::make_unique<FluxImage3Vae>(vae_path, device, true, true, fused);
      log("load vae", begin);
      vae_bytes = std::filesystem::file_size(vae_path);
    };
    if (lendable) load_vae();  // before the layers: they may take every byte that is left
    // --offload auto, or no option on a model that does not fit, on a Radeon: gives back the card memory of
    // kSharedLayers - 1 layers, as layers that take turns do, also when no request is short of it.
    if (lendable && streamed_text && offload_budget_mib == 0 && is_rocm(ggml_backend_get_device(device)))
      kept_out = kSharedLayers + 1;
    if (offloaded || !turns.empty()) tail.load(host);
    if (lendable && !kept_out) {
      size_t free = 0, total = 0;
      ggml_backend_dev_memory(ggml_backend_get_device(device), &free, &total);
      const size_t spare = is_rocm(ggml_backend_get_device(device)) ? size_t(1) << 30 : 0;  // lent_blocks.h
      free -= std::min(free, spare);
      tail.load_together(budget ? std::min(free, budget - std::min(budget, fixed())) : free, size_t(256) << 20);
    }
    if (mapped_blocks) {
      tail.keep_in_file();
      make_slot();
      std::fprintf(stderr, "{\"event\":\"route_detail\",\"model\":\"z-image\",\"detail\":\"Metal streams transformer "
                           "layers from mapped weights\"}\n");
    } else if (!turns.empty()) {
      std::vector<std::vector<ggml_tensor**>> places;
      for (const int i : turns) {
        const auto all = fields(layers[size_t(i)]);
        places.emplace_back(all.begin(), all.end());
      }
      shared = std::make_unique<SharedLayers>(device, places, uploads.get());
    }
    indices.resize(kMaxRows);
    std::iota(indices.begin(), indices.end(), 0);
    for (auto* blocks : {&noise_refiner, &layers}) {
      for (const auto& b : *blocks)
        for (auto* weight : {b.q, b.k, b.v, b.out, b.w13, b.w2})
          if (weight->type == GGML_TYPE_BF16 && !(blocks == &layers && (mapped_blocks || &b - blocks->data() >= kLayers - offloaded)))
            bf16_weights.push_back(weight);
      if (blocks == &noise_refiner) refiner_weights = bf16_weights.size();
    }
    set_sums16(true);
    if (lendable) make_lender();
    log("load transformer", start);
    if (ggml_backend_dev_type(ggml_backend_get_device(device)) == GGML_BACKEND_DEVICE_TYPE_CPU &&
        cpu_gemm_reads(layers.front().q)) {
      kernel = cpu_gemm_kernel();
      // BF16 weights go into the kernel's order in place (only product() reads them after this).
      for (auto* blocks : {&noise_refiner, &context_refiner, &layers})
        for (const auto& b : *blocks)
          for (auto* weight : {b.q, b.k, b.v, b.out, b.w13, b.w2}) cpu_gemm_pack_weight(kernel, weight);
    }
    if (!lendable) load_vae();
  }

  // What the card holds beside the transformer's main layers, and the runtime's own share.
  size_t fixed() const { return denoiser.bytes() + vae_bytes + (streamed_text ? 0 : text.bytes()) + kCardRoom; }

  // The main layers for LentBlocks, in bit-reversed order: those that leave first are spread over the graph, so that each
  // has time to be copied in while the layers before it compute.
  LentBlocks::Source lend_source() {
    std::vector<int> order;
    for (int reversed = 0; reversed < 32; ++reversed) {
      int i = 0;
      for (int bit = 0; bit < 5; ++bit) i |= (reversed >> bit & 1) << (4 - bit);
      if (i < kLayers) order.push_back(i);
    }
    LentBlocks::Source result;
    for (const int i : order) result.tensors.push_back(tensors_of(layers[size_t(i)]));
    result.release = [this] {  // the tensors leave their buffer, so that they can get another
      for (auto& layer : layers)
        for (auto* tensor : tensors_of(layer)) tensor->buffer = nullptr, tensor->data = nullptr;
      tail.release();
    };
    result.load = [this, order](size_t i) {
      auto& layer = layers[size_t(order[i])];
      const auto tensors = tensors_of(layer);
      auto card = tail.load_own(tensors);
      if (!card || !(fused && has_fast_f16_sums(backend))) return card;
      std::vector<ggml_tensor*> narrow;
      for (auto* weight : {layer.q, layer.k, layer.v, layer.out, layer.w13, layer.w2})
        if (std::find(bf16_weights.begin(), bf16_weights.end(), weight) != bf16_weights.end()) narrow.push_back(weight);
      const auto retype = [&](ggml_type type) {
        for (auto* weight : narrow) weight->type = type;
      };
      try {
        retype(GGML_TYPE_F16);
        bfloat16_to_float16_in_place(backend, narrow, false);
        if (!sums16) {  // and back, as set_sums16 leaves the weights that stay: then both give the same picture
          bfloat16_to_float16_in_place(backend, narrow, true);
          retype(GGML_TYPE_BF16);
        }
      } catch (const std::runtime_error&) {
        retype(sums16 ? GGML_TYPE_F16 : GGML_TYPE_BF16);
        card.reset();  // the conversion's kernel found no room beside the layer: the caller makes more
      }
      return card;
    };
    return result;
  }

  void make_lender() {
    auto source = lend_source();
    if (!tail.loaded()) source.release();  // after set_sums16, their memory went with the old lender
    lender = std::make_unique<LentBlocks>(backend, std::move(source), told);
    if (tail.loaded()) return;
    // The layers have no memory yet: load them one by one. Those the card or the budget has no room for wait outside.
    lender->hold(std::min(budget ? budget - std::min(budget, fixed()) : SIZE_MAX, lender->free_limit(0)), false);
    if (kept_out) lender->keep_out(kept_out);
    if (!lender->lent()) lender->lend();
    tail.unstage();
  }

  // Runs work that takes memory of its own. When it finds too little, layers leave the card. reads: the work computes
  // them, so their places stay.
  template <class Work>
  auto with_room(bool reads, const Work& work) {
    for (;;) {
      try {
        return work();
      } catch (const std::runtime_error& error) {
        if (!lender || std::string_view(error.what()).find("does not fit") == std::string_view::npos ||
            (!(!reads && lender->free_places()) && !lender->lend()))
          throw;
      }
    }
  }

  // --offload SIZE, and always on a Radeon (lent_blocks.h): moves layers off the card until these graphs, run one after
  // another, and `extra` bytes fit beside them.
  void hold(std::initializer_list<ggml_cgraph*> graphs, size_t extra, bool reads) {
    if (!lender || (!budget && !lender->radeon())) return;
    size_t workspace = 0;
    for (auto* graph : graphs) {
      auto sizer = allocator();
      size_t bytes = 0;
      ggml_gallocr_reserve_n_size(sizer.get(), graph, nullptr, nullptr, &bytes);
      workspace = std::max(workspace, bytes + scratch.bytes(graph));
    }
    const size_t need = fixed() + extra + workspace;
    lender->hold(std::min(!budget ? SIZE_MAX : budget > need ? budget - need : 0, lender->free_limit(extra + workspace)), reads);
    const size_t takes = need + lender->held(lender->on_card(), reads ? lender->lent() : 0);
    if (budget && takes > budget && !warned) {
      warned = true;
      std::fprintf(stderr, "note: --offload %zuMiB is less than this request needs: it takes about %zu MiB of GPU memory\n",
                   budget >> 20, takes >> 20);
    }
  }

  // GeForce tensor cores add up F16 sums twice as fast as the FP32 sums of a BF16 matmul: the fused blocks' BF16 matmul
  // weights go to F16, which holds the same values, and back when a request asks for FP32 sums.
  void set_sums16(bool wanted) {
    const bool on = wanted && fused && has_fast_f16_sums(backend);
    if (on == sums16) return;
    // Layers outside the one buffer (lent, or never in it) are not converted where they are: they load again in the new form.
    const bool apart = lendable && !tail.loaded();
    const bool rebuild = apart && lender != nullptr;
    if (rebuild) lender.reset();
    const std::vector<ggml_tensor*> here(bf16_weights.begin(), apart ? bf16_weights.begin() + refiner_weights : bf16_weights.end());
    const auto retype = [&](ggml_type type) {
      for (auto* weight : bf16_weights) weight->type = type;
    };
    retype(GGML_TYPE_F16);  // the conversion takes F16 tensors, in both directions
    try {
      bfloat16_to_float16_in_place(backend, here, !on);
    } catch (...) {
      retype(sums16 ? GGML_TYPE_F16 : GGML_TYPE_BF16);  // nothing was converted
      if (rebuild) make_lender();
      throw;
    }
    if (!on) retype(GGML_TYPE_BF16);
    sums16 = on;
    if (rebuild) make_lender();  // shortcut: reads the layers from the file again, rare (publisher_precision changed)
  }

  void log(const char* what, double start) const {
    if (!trace) return;
    size_t free = 0, total = 0;
    ggml_backend_dev_memory(ggml_backend_get_device(backend), &free, &total);
    std::fprintf(stderr, "z-image %s %.3f s, device used %zu MiB\n", what, now() - start, (total - free) >> 20);
  }

  void compute(ggml_cgraph* graph, Allocator& allocator) {
    if (!ggml_gallocr_alloc_graph(allocator.get(), graph)) throw std::runtime_error("Z-Image graph does not fit on the device");
    if (!scratch.fits(graph)) throw std::runtime_error("Z-Image scratch memory does not fit on the device");
  }

  void run(ggml_cgraph* graph) {
    const bool good = lender && lender->lent() ? lender->compute(graph)
                                               : ggml_backend_graph_compute(backend, graph) == GGML_STATUS_SUCCESS;
    if (!good) throw std::runtime_error("Z-Image graph execution failed");
    scratch.ran(graph);
  }

  void run(ggml_cgraph* graph, const std::vector<SharedLayers::Nodes>& nodes) {
    if (!shared) return run(graph);
    if (!shared->compute(graph, nodes)) throw std::runtime_error("Z-Image graph execution failed");
    scratch.ran(graph);
  }

  Allocator allocator() {
    return Allocator(ggml_gallocr_new(ggml_backend_get_default_buffer_type(backend)), &ggml_gallocr_free);
  }

  // Qwen3 chat template with the generation prompt, then the context refiner: [kWidth, padded tokens]. The result does
  // not depend on the timestep, so one request computes it once.
  std::vector<float> encode(const std::string& prompt, int max_length, bool exact, int64_t* padded) {
    auto ids = tokenizer.tokenize("<|im_start|>user\n" + prompt + "<|im_end|>\n<|im_start|>assistant\n");
    if (ids.size() > size_t(max_length)) ids.resize(size_t(max_length));
    const int64_t tokens = int64_t(ids.size());
    *padded = (tokens + kMultiple - 1) / kMultiple * kMultiple;
    if (cache_captions) {
      for (auto& entry : caption_cache) {
        if (entry.values.empty() || entry.exact != exact || entry.ids != ids) continue;
        if (&entry != &caption_cache.front()) std::swap(entry, caption_cache.front());
        if (trace) std::fputs("z-image caption cache hit\n", stderr);
        return caption_cache.front().values;
      }
    }
    constexpr int64_t half = kHead / 2;
    std::vector<float> cosine(size_t(half * tokens)), sine(cosine.size()), mask(size_t(tokens * tokens), 0.0f);
    for (int64_t n = 0; n < tokens; ++n) {
      for (int64_t i = 0; i < half; ++i) {
        const float angle = float(n * std::pow(kTextRopeTheta, -double(i) / half));
        cosine[n * half + i] = std::cos(angle), sine[n * half + i] = std::sin(angle);
      }
      for (int64_t later = n + 1; later < tokens; ++later) mask[n * tokens + later] = -INFINITY;
    }
    // The tokens' rows of the embedding table, read from the file: the table is not on the card.
    const auto& table = text.source("embed_tokens.weight");
    std::vector<float> states(size_t(kTextWidth * tokens));
    for (int64_t n = 0; n < tokens; ++n) {
      if (ids[n] < 0 || ids[n] >= table.shape[1] || table.shape[0] != kTextWidth)
        throw std::runtime_error("Z-Image embedding table does not fit the tokenizer");
      const auto* row = table.data + size_t(ids[n]) * ggml_row_size(table.type, kTextWidth);
      float* out = states.data() + n * kTextWidth;
      if (table.type == GGML_TYPE_F32) std::memcpy(out, row, kTextWidth * sizeof(float));
      else ggml_get_type_traits(table.type)->to_float(row, out, kTextWidth);
    }
    if (streamed_text) states = stream_text_layers(states, cosine, sine, mask, tokens);
    auto c = context(8192);
    auto* cos_t = streamed_text ? nullptr : input_tensor(c.get(), GGML_TYPE_F32, half, 1, tokens);
    auto* sin_t = streamed_text ? nullptr : input_tensor(c.get(), GGML_TYPE_F32, half, 1, tokens);
    auto* causal = streamed_text ? nullptr : input_tensor(c.get(), GGML_TYPE_F32, tokens, tokens);
    auto* input = input_tensor(c.get(), GGML_TYPE_F32, kTextWidth, tokens);
    auto* hidden = input;
    if (!streamed_text)
      for (const auto& layer : text_layers) hidden = qwen3_vl_text_layer(c.get(), hidden, cos_t, sin_t, causal, layer, true);

    // Caption tokens sit at (1 + i, 0, 0); padding tokens are the learned pad token.
    std::vector<Position> positions(static_cast<size_t>(*padded));
    for (int64_t i = 0; i < *padded; ++i) positions[i] = {{int(i) + 1, 0, 0}};
    const auto [rope_cos, rope_sin] = rope(positions);
    auto* cap_cos = hip ? nullptr : input_tensor(c.get(), GGML_TYPE_F32, half, 1, *padded);
    auto* cap_sin = hip ? nullptr : input_tensor(c.get(), GGML_TYPE_F32, half, 1, *padded);
    const Axes cap_at = hip ? axis_tensors(c.get(), *padded) : Axes{};
    auto* rows = exact ? input_tensor(c.get(), GGML_TYPE_I32, kMaxRows) : nullptr;
    auto* caption = linear(c.get(), caption_in, caption_bias, rms(c.get(), hidden, caption_norm), rows);
    if (*padded > tokens)
      caption = ggml_concat(c.get(), caption,
                            ggml_repeat_4d(c.get(), caption_pad, kWidth, *padded - tokens, 1, 1), 1);
    for (const auto& b : context_refiner)
      caption = run_block(c.get(), kernel, b, caption, cap_cos, cap_sin, nullptr, hip, rows, cap_at, metal);
    ggml_set_output(caption);
    auto* graph = ggml_new_graph_custom(c.get(), 16384, false);
    ggml_build_forward_expand(graph, caption);
    auto alloc = allocator();
    compute(graph, alloc);
    set(input, states.data());
    if (!streamed_text) set(cos_t, cosine.data()), set(sin_t, sine.data()), set(causal, mask.data());
    if (hip) set_axes(cap_at, positions);
    else set(cap_cos, rope_cos.data()), set(cap_sin, rope_sin.data());
    if (rows && rows->data) set(rows, indices.data());  // unused without quantized weights: not allocated
    run(graph);
    auto values = get(caption);
    constexpr size_t entry_limit = size_t(1) << 20;
    if (cache_captions && !values.empty() &&
        ids.size() * sizeof(ids.front()) + values.size() * sizeof(values.front()) <= entry_limit &&
        std::all_of(values.begin(), values.end(), [](float value) { return std::isfinite(value); })) {
      try {
        CaptionCacheEntry entry{ids, values, exact};
        caption_cache.back() = std::move(caption_cache.front());
        caption_cache.front() = std::move(entry);
      } catch (const std::bad_alloc&) {
        // Reuse is optional. The current caption is already available.
      }
    }
    return values;
  }

  // The text layers with one layer's weights on the card at a time: each layer's weights are copied into the same
  // tensors while the layer before them computes, and one graph runs for all of them.
  std::vector<float> stream_text_layers(const std::vector<float>& states, const std::vector<float>& cosine,
                                        const std::vector<float>& sine, const std::vector<float>& mask, int64_t tokens) {
    auto slots = context(16);
    std::array<ggml_tensor*, 11> slot{};
    const auto first = tensors_of(text_layers.front());
    for (size_t i = 0; i < slot.size(); ++i) slot[i] = ggml_dup_tensor(slots.get(), first[i]);
    Buffer buffer(ggml_backend_alloc_ctx_tensors(slots.get(), backend), &ggml_backend_buffer_free);
    if (!buffer) throw std::runtime_error("Z-Image text layer does not fit on the device");
    const Qwen3VLTextWeights weights{slot[0], slot[1], slot[2], slot[3], slot[4], slot[5],
                                     slot[6], slot[7], slot[8], slot[9], slot[10]};
    auto c = context(1024);
    auto* hidden = input_tensor(c.get(), GGML_TYPE_F32, kTextWidth, tokens);
    auto* cos_t = input_tensor(c.get(), GGML_TYPE_F32, kHead / 2, 1, tokens);
    auto* sin_t = input_tensor(c.get(), GGML_TYPE_F32, kHead / 2, 1, tokens);
    auto* causal = input_tensor(c.get(), GGML_TYPE_F32, tokens, tokens);
    for (auto* kept : {hidden, cos_t, sin_t, causal}) ggml_set_output(kept);  // the graph runs once per layer
    auto* graph = ggml_new_graph_custom(c.get(), 16384, false);
    ggml_build_forward_expand(graph, ggml_cpy(c.get(), qwen3_vl_text_layer(c.get(), hidden, cos_t, sin_t, causal, weights, true),
                                              hidden));
    auto alloc = allocator();
    compute(graph, alloc);
    set(hidden, states.data()), set(cos_t, cosine.data()), set(sin_t, sine.data()), set(causal, mask.data());
    const auto sources = [&](size_t layer) {
      std::vector<const void*> result;
      for (auto* tensor : tensors_of(text_layers[layer])) result.push_back(tensor->data);
      return result;
    };
    vc::GgmlWeightStream stream(backend, {slot.begin(), slot.end()}, uploads.get(),
                                is_recent_radeon(ggml_backend_get_device(backend)) || (hip && !turns.empty()));
    if (mapped_text) stream.drop_staging();  // one memory: a second copy of the layer would gain nothing
    stream.prefetch(sources(0));
    for (size_t layer = 0; layer < text_layers.size(); ++layer) {
      stream.take();
      if (layer + 1 < text_layers.size()) stream.prefetch(sources(layer + 1));
      if (ggml_backend_graph_compute_async(backend, graph) != GGML_STATUS_SUCCESS)
        throw std::runtime_error("Z-Image graph execution failed");
    }
    ggml_backend_synchronize(backend);
    scratch.ran(graph);
    return get(hidden);
  }

  // One set of tensors on the device takes each streamed transformer layer in turn.
  void make_slot() {
    slot_tensors = context(16);
    slot = layers.front();
    for (auto** field : fields(slot)) *field = ggml_dup_tensor(slot_tensors.get(), *field);
    for (auto& layer : layers) {
      const auto parts = fields(layer), card = fields(slot);
      for (size_t i = 0; i < parts.size(); ++i)
        if ((*parts[i])->type != (*card[i])->type || ggml_nbytes(*parts[i]) != ggml_nbytes(*card[i]))
          throw std::runtime_error("Z-Image streaming needs transformer layers of one type and size");
    }
    slot_buffer.reset(ggml_backend_alloc_ctx_tensors(slot_tensors.get(), backend));
    if (!slot_buffer) throw std::runtime_error("Z-Image transformer layer does not fit on the device");
    ggml_backend_buffer_set_usage(slot_buffer.get(), GGML_BACKEND_BUFFER_USAGE_WEIGHTS);
  }

  // The next layer is read while this one is copied and computed; after the last comes the next step's first.
  void upload_layer(int index) {
    const auto parts = fields(layers[size_t(index)]), card = fields(slot);
    for (auto** field : fields(layers[size_t((index + 1) % kLayers)])) tail.prefetch(*field);
    for (size_t i = 0; i < card.size(); ++i) tail.upload(*parts[i], *card[i]);
  }

  // Copies the offloaded layers onto the card, in the matmul type the other layers have now.
  void load_tail(Context& tensors, Buffer& buffer) {
    tensors = context(size_t(14 * offloaded));
    for (int i = 0; i < offloaded; ++i) {
      auto& layer = layers[size_t(kLayers - offloaded + i)];
      layer = host_layers[size_t(i)];
      for (auto** field : fields(layer)) *field = ggml_dup_tensor(tensors.get(), *field);
    }
    buffer.reset(ggml_backend_alloc_ctx_tensors(tensors.get(), backend));
    if (!buffer) throw std::runtime_error("Z-Image transformer does not fit on the device");
    std::vector<ggml_tensor*> narrow;
    for (int i = 0; i < offloaded; ++i) {
      auto& layer = layers[size_t(kLayers - offloaded + i)];
      auto host = fields(host_layers[size_t(i)]);
      auto card = fields(layer);
      for (size_t n = 0; n < card.size(); ++n)
        if (*card[n])
          ggml_backend_tensor_set(*card[n], (*host[n])->data, 0, ggml_nbytes(*card[n]));
      for (auto* weight : {layer.q, layer.k, layer.v, layer.out, layer.w13, layer.w2})
        if (sums16 && weight->type == GGML_TYPE_BF16) narrow.push_back(weight);
    }
    if (narrow.empty()) return;
    for (auto* weight : narrow) weight->type = GGML_TYPE_F16;
    bfloat16_to_float16_in_place(backend, narrow, false);
  }

  // Runs a VAE graph in memory of its own. With offload or lent layers it also has a backend of its own: ggml keeps a
  // backend's scratch blocks until it is freed, and the VAE's would otherwise sit on the card through the denoising that
  // follows.
  std::vector<float> run_vae(ggml_cgraph* graph, ggml_tensor* input, const std::vector<float>& values, ggml_tensor* output) {
    auto alloc = allocator();
    const bool apart = offloaded || (lender && lender->lent());
    std::unique_ptr<ggml_backend, decltype(&ggml_backend_free)> own{
        apart ? ggml_backend_dev_init(ggml_backend_get_device(backend), nullptr) : nullptr, &ggml_backend_free};
    // Its queue and matrix library are set up now, while there is room: ggml ends the process when a full card has none.
    if (apart && (!own || !media::create_compute_queue(own.get())))
      throw std::runtime_error("Z-Image VAE does not fit on the device");
    GpuScratch fresh(own ? own.get() : backend);
    std::vector<ggml_tensor*> unplaced;
    for (int i = 0; i < ggml_graph_n_nodes(graph); ++i) {
      auto* node = ggml_graph_node(graph, i);
      if (!node->data) unplaced.push_back(node);
      for (auto* source : node->src)
        if (source && !source->data) unplaced.push_back(source);
    }
    if (!ggml_gallocr_alloc_graph(alloc.get(), graph) || !(own ? fresh.fits(graph) : scratch.fits(graph))) {
      // Forget the places in this allocator, which goes now: the next attempt would compute in the freed memory.
      for (auto* tensor : unplaced) tensor->data = nullptr, tensor->buffer = nullptr;
      throw std::runtime_error("Z-Image VAE does not fit on the device");
    }
    set(input, values.data());
    if (ggml_backend_graph_compute(own ? own.get() : backend, graph) != GGML_STATUS_SUCCESS)
      throw std::runtime_error("Z-Image graph execution failed");
    if (!own) scratch.ran(graph);
    return get(output);
  }

  // The latent of the picture to repaint: the posterior's mean, shifted and scaled as the publisher's pipeline does.
  std::vector<float> encode_picture(const std::vector<uint8_t>& rgb, int width, int height) {
    const size_t plane = size_t(width) * height;
    std::vector<float> pixels(3 * plane);
    for (size_t i = 0; i < plane; ++i)
      for (size_t channel = 0; channel < 3; ++channel) pixels[channel * plane + i] = float(rgb[i * 3 + channel]) / 127.5f - 1.0f;
    auto c = context(2048);
    auto* input = input_tensor(c.get(), GGML_TYPE_F32, width, height, 3);
    auto* graph = ggml_new_graph_custom(c.get(), 16384, false);
    auto* moments = vae->encode(c.get(), input, graph);  // mean, then log variance
    ggml_set_output(moments);
    ggml_build_forward_expand(graph, moments);
    hold({graph}, 0, false);
    auto latent = with_room(false, [&] { return run_vae(graph, input, pixels, moments); });
    latent.resize(size_t(width / 8) * size_t(height / 8) * kLatent);
    for (auto& value : latent) value = (value - 0.1159f) * 0.3611f;
    return latent;
  }

  ZImageOutput generate(const ZImageRequest& r, const std::function<void()>& cancel, const std::function<void(int)>& progress) {
    if (r.width < 16 || r.height < 16 || r.width % 16 || r.height % 16)
      throw std::invalid_argument("Z-Image sides must be divisible by 16");
    const int64_t lw = r.width / 8, lh = r.height / 8, pw = lw / 2, ph = lh / 2, image_tokens = pw * ph;
    const int64_t image_padded = (image_tokens + kMultiple - 1) / kMultiple * kMultiple;
    std::vector<float> latent = r.noise;
    if (latent.empty()) {
      latent.resize(size_t(lw * lh * kLatent));
      std::mt19937_64 random(r.seed);
      std::normal_distribution<float> normal;
      for (auto& value : latent) value = normal(random);
    }
    if (latent.size() != size_t(lw * lh * kLatent)) throw std::invalid_argument("Z-Image noise has the wrong size");
    // FlowMatchEulerDiscreteScheduler with shift 3.
    std::vector<float> sigmas = r.sigmas;
    if (sigmas.empty())
      for (int i = 0; i < r.steps; ++i)
        sigmas.push_back(r.steps == 1 ? 1.0f : 1.0f + float(i) * (1.0f / r.steps - 1.0f) / (r.steps - 1));
    for (auto& s : sigmas) s = 3.0f * s / (1.0f + 2.0f * s);
    const int steps = int(sigmas.size());
    sigmas.push_back(0.0f);

    // A picture to repaint: the schedule starts part of the way in, from the picture's latent with that much noise.
    std::vector<float> picture, noise;
    std::vector<uint8_t> repaint;  // one per latent pixel; empty: every one
    int first = 0;
    if (!r.image.empty()) {
      if (r.image.size() != size_t(r.width) * r.height * 3 ||
          (!r.mask.empty() && r.mask.size() != size_t(r.width) * r.height))
        throw std::invalid_argument("Z-Image picture and mask must have the request's size");
      first = z_image_first_step(steps, r.strength);
      if (first >= steps) throw std::invalid_argument("Z-Image strength leaves no denoising step");
    }

    const bool guided = r.guidance_scale > 0, exact = r.publisher_precision;
    set_sums16(!exact);
    vae->float16_sums(!exact && has_fast_f16_sums(backend));
    double start = now();
    std::array<int64_t, 2> captions{};
    std::array<std::vector<float>, 2> encoded;
    // A text encoder that stays on a Radeon also needs its room made first (lent_blocks.h).
    if (streamed_text || (lender && lender->radeon())) hold({}, kTextRoom, false);
    encoded[0] = with_room(false, [&] { return encode(r.prompt, r.max_sequence_length, exact, &captions[0]); });
    if (guided)
      encoded[1] = with_room(false, [&] { return encode(r.negative_prompt, r.max_sequence_length, exact, &captions[1]); });
    if (cancel) cancel();
    log("text", start);

    if (!r.image.empty()) {
      start = now();
      picture = encode_picture(r.image, r.width, r.height);
      noise = latent;
      for (size_t i = 0; i < latent.size(); ++i) latent[i] = sigmas[first] * noise[i] + (1.0f - sigmas[first]) * picture[i];
      if (!r.mask.empty()) {  // nearest neighbour, as the publisher's interpolate
        repaint.resize(size_t(lw * lh));
        for (int64_t y = 0; y < lh; ++y)
          for (int64_t x = 0; x < lw; ++x) repaint[size_t(y * lw + x)] = r.mask[size_t(y * 8 * r.width + x * 8)];
      }
      if (cancel) cancel();
      log("picture", start);
    }

    // One denoiser graph per caption: noise refiner, then the 30 layers over [image, caption].
    struct Denoiser {
      Context c{nullptr, &ggml_free};
      Allocator alloc{nullptr, &ggml_gallocr_free};
      ggml_cgraph* graph;
      ggml_tensor *patches, *time, *caption, *cosine, *sine, *output, *table = nullptr, *rows = nullptr;
      std::vector<float> rope_cos, rope_sin, table_values;
      Axes at{}, image_at{};  // ROCm: positions of every token, and of the image tokens for the noise refiner
      std::vector<Position> positions;
      // Streamed layers (mapped_blocks): `head` runs what is before them, `block` each of them on the slot's weights, and
      // `graph` what is after. What one graph hands the next is in tensors of its own.
      Context carried{nullptr, &ggml_free};
      Buffer carried_buffer{nullptr, &ggml_backend_buffer_free};
      ggml_cgraph *head = nullptr, *block = nullptr;
      ggml_tensor *block_cosine = nullptr, *block_sine = nullptr, *block_rows = nullptr;
      std::vector<SharedLayers::Nodes> turns;  // the nodes of the layers that share a place
    };
    const auto build = [&](int64_t cap_tokens) {
      Denoiser d;
      d.c = context(8192);
      auto* c = d.c.get();
      d.graph = ggml_new_graph_custom(c, 16384, false);
      constexpr int64_t half = kHead / 2;
      const int64_t tokens = image_padded + cap_tokens;
      std::vector<Position> positions;
      for (int64_t y = 0; y < ph; ++y)
        for (int64_t x = 0; x < pw; ++x) positions.push_back({{int(cap_tokens) + 1, int(y), int(x)}});
      positions.resize(size_t(image_padded), Position{});
      for (int64_t i = 0; i < cap_tokens; ++i) positions.push_back({{int(i) + 1, 0, 0}});
      std::tie(d.rope_cos, d.rope_sin) = rope(positions);
      d.patches = input_tensor(c, GGML_TYPE_F32, kPatch, image_tokens);
      d.time = input_tensor(c, GGML_TYPE_F32, kTime);
      d.caption = input_tensor(c, GGML_TYPE_F32, kWidth, cap_tokens);
      if (hip) {
        d.at = axis_tensors(c, tokens), d.image_at = axis_tensors(c, image_padded), d.positions = positions;
        d.cosine = d.sine = nullptr;
      } else {
        d.cosine = input_tensor(c, GGML_TYPE_F32, half, 1, tokens);
        d.sine = input_tensor(c, GGML_TYPE_F32, half, 1, tokens);
      }
      if (exact) d.rows = input_tensor(c, GGML_TYPE_I32, kMaxRows);
      auto* time = linear(c, time_out, time_out_bias, ggml_silu(c, linear(c, time_in, time_in_bias, d.time, d.rows)), d.rows);
      auto* image = linear(c, image_in, image_bias, d.patches, d.rows);
      if (image_padded > image_tokens)
        image = ggml_concat(c, image, ggml_repeat_4d(c, image_pad, kWidth, image_padded - image_tokens, 1, 1), 1);
      const auto part = [&](ggml_tensor* table, int64_t first, int64_t count) -> ggml_tensor* {
        return table ? ggml_view_3d(c, table, half, 1, count, table->nb[1], table->nb[2], first * table->nb[2]) : nullptr;
      };
      auto* hidden = image;
      if (fused) {
        d.table = input_tensor(c, GGML_TYPE_F32, kHead, tokens);
        d.table_values.resize(size_t(kHead * tokens));
        for (int64_t n = 0; n < tokens; ++n) {
          std::copy_n(&d.rope_cos[n * half], half, &d.table_values[n * kHead]);
          std::copy_n(&d.rope_sin[n * half], half, &d.table_values[n * kHead + half]);
        }
        auto* image_table = ggml_view_2d(c, d.table, kHead, image_padded, d.table->nb[1], 0);
        hidden = ggml_cast(c, hidden, GGML_TYPE_BF16);
        for (const auto& b : noise_refiner) hidden = run_fused(c, b, hidden, image_table, time, sums16, d.rows);
        hidden = ggml_concat(c, hidden, ggml_cast(c, d.caption, GGML_TYPE_BF16), 1);
        for (const auto& b : layers) hidden = run_fused(c, b, hidden, d.table, time, sums16, d.rows);
      } else {
        auto *image_cos = part(d.cosine, 0, image_padded), *image_sin = part(d.sine, 0, image_padded);
        for (const auto& b : noise_refiner)
          hidden = run_block(c, kernel, b, hidden, image_cos, image_sin, time, hip, d.rows, d.image_at, metal);
        hidden = ggml_concat(c, hidden, d.caption, 1);
        if (!mapped_blocks) {
          const auto nodes_until = [&](ggml_tensor* tensor) {
            ggml_build_forward_expand(d.graph, tensor);
            return ggml_graph_n_nodes(d.graph);
          };
          for (int i = 0; i < kLayers; ++i) {
            const bool turn = std::find(turns.begin(), turns.end(), i) != turns.end();
            const int first = turn ? nodes_until(hidden) : 0;
            hidden = run_block(c, kernel, layers[size_t(i)], hidden, d.cosine, d.sine, time, hip, d.rows, d.at, metal);
            if (turn) d.turns.push_back({first, nodes_until(hidden)});
          }
        }
      }
      if (mapped_blocks) {
        d.carried = context(8);
        auto* t = d.carried.get();
        auto *held = ggml_dup_tensor(t, hidden), *held_time = ggml_dup_tensor(t, time);
        d.block_cosine = ggml_dup_tensor(t, d.cosine), d.block_sine = ggml_dup_tensor(t, d.sine);
        if (d.rows) d.block_rows = ggml_dup_tensor(t, d.rows);
        d.carried_buffer.reset(ggml_backend_alloc_ctx_tensors(t, backend));
        if (!d.carried_buffer) throw std::runtime_error("Z-Image graph does not fit on the device");
        d.head = ggml_new_graph_custom(c, 16384, false);
        ggml_build_forward_expand(d.head, ggml_cpy(c, hidden, held));
        ggml_build_forward_expand(d.head, ggml_cpy(c, time, held_time));
        d.block = ggml_new_graph_custom(c, 16384, false);
        ggml_build_forward_expand(d.block, ggml_cpy(c, run_block(c, kernel, slot, held, d.block_cosine, d.block_sine,
                                                                 held_time, hip, d.block_rows, d.at, metal), held));
        hidden = held, time = held_time;
      }
      auto* kept = ggml_view_2d(c, hidden, kWidth, image_tokens, hidden->nb[1], 0);
      if (fused) kept = ggml_cast(c, kept, GGML_TYPE_F32);
      // Graphs must not share an input of their allocator, so what is after the streamed layers takes the carried rows.
      auto* last_rows = mapped_blocks ? d.block_rows : d.rows;
      auto* scale = linear(c, final_modulation, final_modulation_bias, ggml_silu(c, time), last_rows);
      auto* normed = ggml_mul(c, ggml_norm(c, kept, kFinalEpsilon), ggml_scale_bias(c, scale, 1.0f, 1.0f));
      d.output = linear(c, final_out, final_bias, normed, last_rows);
      ggml_set_output(d.output);
      ggml_build_forward_expand(d.graph, d.output);
      return d;
    };
    Context tail_tensors{nullptr, &ggml_free};
    Buffer tail_buffer{nullptr, &ggml_backend_buffer_free};
    if (offloaded) load_tail(tail_tensors, tail_buffer);
    const int64_t size = image_padded + captions[0];
    if (lender && !budget && !lender->radeon() && lender->lent()) {  // bring back what a picture of this size did not need
      lender->free_places();
      auto& before = lent_for[size];
      const size_t room = lender->room();
      // Another program may have given memory back since: then start again with every layer on the card.
      if (before.room && room >= before.room + lender->block_bytes()) before.layers = 0;
      before.room = room;
      lender->restore(before.layers);
    }
    std::vector<Denoiser> denoisers;
    for (int i = 0; i < (guided ? 2 : 1); ++i) denoisers.push_back(build(captions[i]));
    auto shared = allocator();  // the graphs run one after another, so they share their memory
    // Sized for the largest graph before any is placed: growing the buffer later frees the one that the earlier graphs'
    // tensors are in (a guided request whose negative prompt is longer than its prompt).
    hold({denoisers.front().graph, denoisers.back().graph}, 0, true);  // on a Radeon this also brings layers back
    with_room(true, [&] {
      if (lender && !lender->reserve_places()) throw std::runtime_error("Z-Image graph does not fit on the device");
      shared = allocator();
      for (auto& d : denoisers)
        for (auto* graph : {d.head, d.block, d.graph})
          if (graph && !ggml_gallocr_reserve(shared.get(), graph))
            throw std::runtime_error("Z-Image graph does not fit on the device");
    });

    std::vector<float> patches(size_t(kPatch * image_tokens)), prediction;
    if (r.preview) prediction.resize(latent.size());
    const auto each_value = [&](const auto& visit) {  // patch vector order: (row in patch, column in patch, channel)
      for (int64_t y = 0; y < ph; ++y)
        for (int64_t x = 0; x < pw; ++x)
          for (int64_t dy = 0; dy < 2; ++dy)
            for (int64_t dx = 0; dx < 2; ++dx)
              for (int64_t ch = 0; ch < kLatent; ++ch)
                visit(size_t((y * pw + x) * kPatch + (dy * 2 + dx) * kLatent + ch),
                      size_t(ch * lw * lh + (y * 2 + dy) * lw + x * 2 + dx));
    };
    for (int step = first; step < steps; ++step) {
      if (cancel) cancel();
      start = now();
      each_value([&](size_t patch, size_t at) { patches[patch] = latent[at]; });
      const float timestep = (1.0f - sigmas[step]) * 1000.0f;
      std::array<float, kTime> embedding;
      for (int i = 0; i < kTime / 2; ++i) {
        const float angle = timestep * std::exp(-std::log(10000.0f) * float(i) / float(kTime / 2));
        embedding[i] = std::cos(angle), embedding[kTime / 2 + i] = std::sin(angle);
      }
      const bool apply = guided && 1.0f - sigmas[step] <= r.cfg_truncation;
      std::array<std::vector<float>, 2> output;
      for (int i = 0; i < (apply ? 2 : 1); ++i) {
        auto& d = denoisers[i];
        with_room(true, [&] {
          if (lender && !lender->reserve_places()) throw std::runtime_error("Z-Image graph does not fit on the device");
          compute(d.head ? d.head : d.graph, shared);
        });
        set(d.patches, patches.data()), set(d.time, embedding.data()), set(d.caption, encoded[i].data());
        if (d.rows && d.rows->data) set(d.rows, indices.data());
        if (d.table) set(d.table, d.table_values.data());
        else if (hip) set_axes(d.at, d.positions), set_axes(d.image_at, d.positions);
        else set(d.cosine, d.rope_cos.data()), set(d.sine, d.rope_sin.data());
        if (d.head) {
          set(d.block_cosine, d.rope_cos.data()), set(d.block_sine, d.rope_sin.data());
          if (d.block_rows) set(d.block_rows, indices.data());
          run(d.head);
          for (int layer = 0; layer < kLayers; ++layer) {
            if (cancel) cancel();
            upload_layer(layer);
            compute(d.block, shared);
            run(d.block);
          }
          compute(d.graph, shared);
        }
        run(d.graph, d.turns);
        output[i] = get(d.output);
      }
      if (apply) {
        double positive = 0, combined = 0;
        for (size_t i = 0; i < output[0].size(); ++i) {
          positive += double(output[0][i]) * output[0][i];
          output[0][i] += r.guidance_scale * (output[0][i] - output[1][i]);
          combined += double(output[0][i]) * output[0][i];
        }
        const double limit = std::sqrt(positive) * r.cfg_normalization;
        if (r.cfg_normalization > 0 && std::sqrt(combined) > limit)
          for (auto& value : output[0]) value *= float(limit / std::sqrt(combined));
      }
      if (r.preview) {
        // The model predicts negative velocity. Extrapolate to zero noise without changing the sampler.
        each_value([&](size_t patch, size_t at) { prediction[at] = latent[at] + sigmas[step] * output[0][patch]; });
        r.preview(prediction);
      }
      const float delta = sigmas[step + 1] - sigmas[step];
      each_value([&](size_t patch, size_t at) { latent[at] -= delta * output[0][patch]; });  // the model predicts -velocity
      // Inpainting: what is not repainted follows the picture, noised to the level of the next step.
      if (!repaint.empty()) {
        const float level = sigmas[step + 1];
        for (size_t i = 0; i < latent.size(); ++i)
          if (!repaint[i % repaint.size()]) latent[i] = level * noise[i] + (1.0f - level) * picture[i];
      }
      log("step", start);
      if (progress) progress(step - first + 1);
    }
    denoisers.clear();
    shared.reset();
    tail_buffer.reset();  // before the decode, which is the peak of the request
    if (cancel) cancel();

    start = now();
    auto c = context(2048);
    auto* input = input_tensor(c.get(), GGML_TYPE_F32, lw, lh, kLatent);
    auto* graph = ggml_new_graph_custom(c.get(), 16384, false);
    auto* decoded = vae->decode(c.get(), input, graph);
    ggml_set_output(decoded);
    ggml_build_forward_expand(graph, decoded);
    std::vector<float> scaled(latent.size());
    for (size_t i = 0; i < latent.size(); ++i) scaled[i] = latent[i] / 0.3611f + 0.1159f;
    if (lender) lent_for[size].layers = lender->lent();  // of the denoising, before the decode borrows more
    hold({graph}, 0, false);
    const auto pixels = with_room(false, [&] { return run_vae(graph, input, scaled, decoded); });  // [width, height, 3] in [-1, 1]
    ZImageOutput result{std::vector<uint8_t>(size_t(r.width) * r.height * 3), std::move(latent), r.width, r.height,
                        steps - first};
    const size_t plane = size_t(r.width) * r.height;
    for (size_t channel = 0; channel < 3; ++channel)
      for (size_t i = 0; i < plane; ++i) {
        const float value = std::clamp(pixels[channel * plane + i] * 0.5f + 0.5f, 0.0f, 1.0f);
        result.rgb[i * 3 + channel] = uint8_t(std::nearbyint(value * 255.0f));
      }
    log("vae", start);
    if (lender) lender->trim();
    return result;
  }

  ggml_backend* backend;
  Weights denoiser, text, tail;
  bool lendable = false;  // the main layers, all in `tail`, may wait in host memory
  bool told = false;      // the note that this run is slower has been printed
  bool warned = false;    // --offload SIZE is too small for a graph
  size_t budget = 0, vae_bytes = 0;
  size_t kept_out = 0;  // LentBlocks::keep_out()
  size_t refiner_weights = 0;  // of bf16_weights, those of the noise refiner, which stay on the card
  std::unique_ptr<LentBlocks> lender;
  struct Lent {
    size_t layers = 0, room = 0;  // what a picture of this size borrowed, and LentBlocks::room() then
  };
  std::unordered_map<int64_t, Lent> lent_for;  // by the tokens of the denoiser graph
  QwenImageTokenizer tokenizer;
  GpuScratch scratch;
  bool trace, fused, sums16 = false;
  bool cache_captions = false;
  struct CaptionCacheEntry {
    std::vector<int32_t> ids;
    std::vector<float> values;
    bool exact = false;
  };
  std::array<CaptionCacheEntry, 2> caption_cache;  // most recent first, owned by this serial runner
  bool hip = false;  // ROCm: build the chains ggml-hip's fused kernels match, and ask for its WMMA matmuls
  bool metal = false;
  CpuGemm kernel = CpuGemm::none;
  std::unique_ptr<FluxImage3Vae> vae;
  std::vector<Block> noise_refiner, context_refiner, layers;
  std::vector<Block> host_layers;          // the offloaded ones of `layers`, in a host buffer
  std::vector<ggml_tensor*> bf16_weights;  // the fused blocks' matmul weights of a BF16 checkpoint
  std::vector<int32_t> indices;            // 0, 1, 2, ..., kMaxRows - 1
  std::vector<Qwen3VLTextWeights> text_layers;
  bool streamed_text = false;
  bool mapped_text = false;  // Metal: the streamed layers are read from the mapped file
  bool mapped_blocks = false;  // Metal: so are the transformer's main layers, one in `slot` at a time
  Block slot{};
  Context slot_tensors{nullptr, &ggml_free};
  Buffer slot_buffer{nullptr, &ggml_backend_buffer_free};
  int offloaded = 0;  // the last layers that are copied in for each request
  std::unique_ptr<ggml_backend, decltype(&ggml_backend_free)> uploads{nullptr, &ggml_backend_free};  // copies weights
  std::vector<int> turns;  // the layers that share a place on the card, and what moves them
  std::unique_ptr<SharedLayers> shared;
  ggml_tensor *time_in, *time_in_bias, *time_out, *time_out_bias, *caption_norm, *caption_in, *caption_bias, *image_in,
      *image_bias, *image_pad, *caption_pad, *final_modulation, *final_modulation_bias, *final_out, *final_bias;
};

ZImage::ZImage(const std::filesystem::path& transformer, const std::filesystem::path& text_encoder,
               const std::filesystem::path& tokenizer, const std::filesystem::path& vae, ggml_backend* backend,
               const ZImageMemory& memory)
    : impl_(std::make_unique<Impl>(transformer, text_encoder, tokenizer, vae, backend, memory)) {}

ZImage::~ZImage() = default;

ZImageOutput ZImage::generate(const ZImageRequest& request, const std::function<void()>& cancel,
                              const std::function<void(int)>& progress) {
  return impl_->generate(request, cancel, progress);
}

}  // namespace vc::media

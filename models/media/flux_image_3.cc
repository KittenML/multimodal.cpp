#include "flux_image_3.h"

#include "cpu_gemm.h"
#include "dit_ops.h"
#include "fast_f16_sums.h"
#if defined(MM_FLUX_APPLE_SME)
#include "flux_image_3_sme.h"
#endif

#include <ggml-backend.h>
#include <ggml.h>

#include <algorithm>
#include <cmath>
#include <cstring>
#include <memory>
#include <stdexcept>
#include <unordered_map>
#include <vector>

#if defined(MM_FLUX_CBLAS)
extern "C" {  // OpenBLAS, the library the GGML BLAS backend links
void cblas_sgemm(int order, int transpose_a, int transpose_b, int m, int n, int k, float alpha, const float* a, int lda,
                 const float* b, int ldb, float beta, float* c, int ldc);
int openblas_get_num_threads(void);
void openblas_set_num_threads(int threads);
}
#endif

namespace vc::media {
namespace {

#if defined(MM_FLUX_CBLAS)
// FP32 matmul over a packed (Q8_0/BF16) weight without an FP32 copy of the whole weight: each GGML thread takes a
// slice of output features, expands a ~2 MB panel of weight rows with ggml's own to_float (the same FP32 values the
// FP32 pack holds) and runs a single-threaded SGEMM on it. Per-call blocking can round about 1 ulp differently from
// one whole-matrix SGEMM, like a thread-count change does.
void float32_panel_matmul(ggml_tensor* output, int thread, int threads, void*) {
  constexpr int kRowMajor = 101, kNoTranspose = 111, kTranspose = 112;
  constexpr int64_t kPanelBytes = 2 << 20;
  const auto* weight = output->src[0];
  const auto* input = output->src[1];
  const int64_t width = weight->ne[0], features = weight->ne[1], tokens = input->ne[1];
  const int64_t begin = features * thread / threads, end = features * (thread + 1) / threads;
  if (begin >= end) return;
  const int64_t panel = std::min(end - begin, std::max<int64_t>(16, kPanelBytes / (width * int64_t(sizeof(float))) / 16 * 16));
  thread_local std::vector<float> expanded;
  expanded.resize(size_t(panel * width));
  const auto to_float = ggml_get_type_traits(weight->type)->to_float;
  if (openblas_get_num_threads() != 1) openblas_set_num_threads(1);  // parallelism comes from the GGML threads
  for (int64_t row = begin; row < end; row += panel) {
    const auto rows = std::min(panel, end - row);
    for (int64_t r = 0; r < rows; ++r)
      to_float(static_cast<const char*>(weight->data) + (row + r) * weight->nb[1], expanded.data() + r * width, width);
    cblas_sgemm(kRowMajor, kNoTranspose, kTranspose, int(tokens), int(rows), int(width), 1.0f,
                static_cast<const float*>(input->data), int(width), expanded.data(), int(width), 0.0f,
                static_cast<float*>(output->data) + row, int(features));
  }
}
#endif

constexpr int kHeads = 24;
constexpr int kWidth = 128;
constexpr int kAxis = FluxImage3Positions::kAxisWidth;
constexpr float kEpsilon = 1e-6f;
constexpr float kRopeBase = 10000.0f;

ggml_tensor* rounded(ggml_context* context, ggml_tensor* value, bool bfloat_compute) {
  return bfloat_compute ? ggml_cast(context, ggml_cast(context, value, GGML_TYPE_BF16), GGML_TYPE_F32) : value;
}

ggml_tensor* project_time(ggml_context* context, ggml_tensor* input, ggml_tensor* first, ggml_tensor* second, bool bfloat_compute) {
  auto* projected = rounded(context, ggml_mul_mat(context, first, input), bfloat_compute);
  auto* activated = rounded(context, ggml_silu(context, projected), bfloat_compute);
  return rounded(context, ggml_mul_mat(context, second, activated), bfloat_compute);
}

ggml_tensor* modulation_slice(ggml_context* context, ggml_tensor* joined, int64_t width, size_t group) {
  auto* view = ggml_view_2d(context, joined, width, joined->ne[1], joined->nb[1], group * width * joined->nb[0]);
  return ggml_cont(context, view);
}

ggml_tensor* modulate(ggml_context* context, ggml_tensor* hidden, ggml_tensor* shift, ggml_tensor* scale, bool bfloat_compute) {
  auto* normalized = rounded(context, ggml_norm(context, hidden, kEpsilon), bfloat_compute);
  auto* gain = rounded(context, ggml_scale_bias(context, scale, 1.0f, 1.0f), bfloat_compute);
  auto* scaled = rounded(context, ggml_mul(context, normalized, gain), bfloat_compute);
  return rounded(context, ggml_add(context, scaled, shift), bfloat_compute);
}

// The same modulation with one shift and gain (1 + scale) vector per run of tokens, so that norm, scale and shift run as
// one kernel where the backend fuses them.
ggml_tensor* modulate(ggml_context* context, ggml_tensor* hidden, std::span<const FluxImage3Segment> segments) {
  ggml_tensor* result = nullptr;
  int64_t first = 0;
  for (const auto& segment : segments) {
    auto* part = segments.size() == 1 ? hidden : ggml_view_2d(context, hidden, hidden->ne[0], segment.tokens, hidden->nb[1],
                                                              first * hidden->nb[1]);
    part = ggml_add(context, ggml_mul(context, ggml_norm(context, part, kEpsilon), segment.gain), segment.shift);
    result = result ? ggml_concat(context, result, part, 1) : part;
    first += segment.tokens;
  }
  return result;
}

ggml_tensor* rotary(ggml_context* context,
                    ggml_tensor* heads,
                    const FluxImage3Positions& positions, float spatial_scale) {
  if (positions.factors) {
    // All four axes in one op. Section k rotates pairs [16k, 16k + 16) by the positions of axis k.
    int sections[4] = {kAxis / 2, kAxis / 2, kAxis / 2, kAxis / 2};
    return ggml_rope_multi(context, heads, positions.axes[0], positions.factors, kWidth, sections, GGML_ROPE_TYPE_MROPE,
                           0, kRopeBase, 1.0f, 0.0f, 1.0f, 0.0f, 0.0f);
  }
  if (positions.interleaved) {
    // Each axis is a contiguous row. Rotate all rows at once without slicing and joining the heads.
    auto* rows = ggml_reshape_3d(context, heads, kAxis, 1, ggml_nelements(heads) / kAxis);
    auto* rotated = ggml_rope_ext(context, rows, positions.interleaved, nullptr, kAxis, GGML_ROPE_TYPE_NORMAL,
                                  0, kRopeBase, spatial_scale, 0.0f, 1.0f, 0.0f, 0.0f);
    return ggml_reshape_3d(context, rotated, kWidth, kHeads, heads->ne[2]);
  }
  ggml_tensor* rotated = nullptr;
  for (size_t axis = 0; axis < positions.axes.size(); ++axis) {
    const auto offset = axis * kAxis * heads->nb[0];
    auto* subspace = ggml_view_3d(context, heads, kAxis, heads->ne[1], heads->ne[2], heads->nb[1], heads->nb[2], offset);
    auto* selected = ggml_rope_ext(context, ggml_cont(context, subspace), positions.axes[axis], nullptr, kAxis,
                                  GGML_ROPE_TYPE_NORMAL, 0, kRopeBase, axis == 1 || axis == 2 ? spatial_scale : 1.0f,
                                  0.0f, 1.0f, 0.0f, 0.0f);
    rotated = rotated ? ggml_concat(context, rotated, selected, 0) : selected;
  }
  return rotated;
}

}  // namespace

ggml_tensor* flux_image_3_block(ggml_context* context,
                              ggml_tensor* hidden,
                              ggml_tensor* shift,
                              ggml_tensor* scale,
                              ggml_tensor* gate,
                              const FluxImage3Positions& positions,
                              ggml_tensor* mask,
                              const FluxImage3BlockWeights& weights,
                              bool bfloat_compute, float spatial_rope_scale) {
  const auto tokens = hidden->ne[1];
  const auto round = [&](ggml_tensor* value) { return rounded(context, value, bfloat_compute); };
  const auto project = [&](ggml_tensor* weight, ggml_tensor* input) {
    auto* product = ggml_mul_mat(context, weight, input);
    // GGML_TENSOR_FLAG_METAL_HALF_TILE (tools/ggml_metal_half_tile.patch) lets a short projection use narrower tiles.
    if (positions.interleaved) product->flags |= 1 << 28;
    return round(product);
  };
  auto* features = modulate(context, hidden, shift, scale, bfloat_compute);
  const auto transform = [&](ggml_tensor* projection, ggml_tensor* norm) {
    auto* heads = ggml_reshape_3d(context, project(projection, features), kWidth, kHeads, tokens);
    auto* scaled = ggml_mul(context, ggml_rms_norm(context, heads, kEpsilon), norm);
    auto* view = ggml_permute(context, round(rotary(context, scaled, positions, spatial_rope_scale)), 0, 2, 1, 3);
    return positions.interleaved ? view : ggml_cont(context, view);
  };
  auto* query = transform(weights.query, weights.query_norm);
  auto* key = transform(weights.key, weights.key_norm);
  auto* values = ggml_reshape_3d(context, project(weights.value, features), kWidth, kHeads, tokens);
  auto* value_by_head = ggml_cont(context, ggml_permute(context, values, 1, 2, 0, 3));
  auto* scores = ggml_mul_mat(context, key, query);
  auto* distribution = ggml_soft_max_ext(context, scores, mask, 1.0f / std::sqrt(float(kWidth)), 0.0f);
  auto* attended = round(ggml_mul_mat(context, value_by_head, distribution));
  auto* contiguous_attention = ggml_cont(context, ggml_permute(context, attended, 0, 2, 1, 3));
  auto* attention = project(weights.attention_out, ggml_reshape_2d(context, contiguous_attention, kHeads * kWidth, tokens));
  auto* packed = project(weights.mlp_in, features);
  ggml_tensor* gated;
  if (positions.interleaved && !bfloat_compute) {
    gated = ggml_swiglu(context, packed);
  } else {
    const auto expanded = packed->ne[0] / 2;
    auto* drive = ggml_view_2d(context, packed, expanded, tokens, packed->nb[1], 0);
    auto* content = ggml_view_2d(context, packed, expanded, tokens, packed->nb[1], expanded * packed->nb[0]);
    drive = ggml_cont(context, drive);
    content = ggml_cont(context, content);
    gated = bfloat_compute ? round(ggml_mul(context, round(ggml_silu(context, drive)), content))
                           : ggml_swiglu_split(context, drive, content);
  }
  auto* mlp = project(weights.mlp_out, gated);
  auto* combined = round(ggml_add(context, attention, mlp));
  return round(ggml_add(context, hidden, round(ggml_mul(context, combined, gate))));
}

ggml_tensor* flux_image_3_fused_block(ggml_context* context, ggml_tensor* hidden, std::span<const FluxImage3Segment> segments,
                                    ggml_tensor* gate, const FluxImage3Positions& positions,
                                    const FluxImage3BlockWeights& weights, FluxImage3Product product, bool slice_projection) {
  if (!product) product = cpu_packed_mul_mat;
  constexpr int64_t width = kHeads * kWidth;
  const auto tokens = hidden->ne[1];
  auto* features = modulate(context, hidden, segments);
  // Each row holds query, key, value (one model width each) and the two MLP halves of a token.
  const auto mlp = [&](ggml_tensor* rows) {
    auto* halves = ggml_view_2d(context, rows, rows->ne[0] - 3 * width, rows->ne[1], rows->nb[1], 3 * width * rows->nb[0]);
    return product(context, weights.mlp_out, ggml_swiglu(context, halves));
  };
  ggml_tensor* packed = nullptr;
  const bool sliced = slice_projection && tokens > kFluxImage3ProjectionTokens;
  if (sliced) {
    // A lent weight changes address at each turn. Slice its input so every product still uses the weight itself.
    // Finish each slice's MLP before appending it to QKV, releasing the wide projection before the next slice.
    for (int64_t first = 0; first < tokens;) {
      const auto left = tokens - first;
      auto count = std::min(left, kFluxImage3ProjectionTokens);
      if (left > count && left - count < 128) count -= 128;  // avoid a tiny final matmul
      auto* input = ggml_view_2d(context, features, width, count, features->nb[1], first * features->nb[1]);
      auto* rows = product(context, weights.fused_in, input);
      auto* qkv = ggml_view_2d(context, rows, 3 * width, count, rows->nb[1], 0);
      auto* part = ggml_concat(context, qkv, mlp(rows), 0);
      packed = packed ? ggml_concat(context, packed, part, 1) : part;
      first += count;
    }
  } else {
    packed = product(context, weights.fused_in, features);
  }
  const auto heads = [&](int64_t part) {
    return ggml_view_3d(context, packed, kWidth, kHeads, tokens, kWidth * packed->nb[0], packed->nb[1],
                        part * width * packed->nb[0]);
  };
  const auto rotated = [&](int64_t part, ggml_tensor* norm) {
    return rotary(context, ggml_mul(context, ggml_rms_norm(context, heads(part), kEpsilon), norm), positions, 1.0f);
  };
  const auto by_head = [&](ggml_tensor* tensor) { return ggml_permute(context, tensor, 0, 2, 1, 3); };
  auto* query = rotated(0, weights.query_norm);
  auto* key = ggml_cast(context, rotated(1, weights.key_norm), GGML_TYPE_F16);
  auto* value = ggml_cast(context, heads(2), GGML_TYPE_F16);
  // One kernel instead of QK^T, softmax and PV with a [tokens, tokens, heads] score tensor in memory. K and V are
  // F16, scores and sums FP32. The result is [width, heads, tokens], so a token's heads are contiguous.
  auto* attended = ggml_flash_attn_ext(context, by_head(query), by_head(key), by_head(value), nullptr,
                                       1.0f / std::sqrt(float(kWidth)), 0.0f, 0.0f);
  ggml_prec_set_acc(attended, GGML_PREC_F32);
  auto* attention = product(context, weights.attention_out, ggml_reshape_2d(context, attended, width, tokens));
  auto* feed = sliced ? ggml_cont(context, ggml_view_2d(context, packed, width, tokens, packed->nb[1], 3 * width * packed->nb[0]))
                      : mlp(packed);
  auto* update = ggml_add(context, attention, feed);
  return ggml_add(context, hidden, ggml_mul(context, update, gate));
}

ggml_tensor* flux_image_3_denoiser(ggml_context* context,
                                 const std::array<FluxImage3Stream, 3>& streams,
                                 const FluxImage3Positions& joint_positions,
                                 ggml_tensor* reference_time,
                                 const FluxImage3DenoiserWeights& weights,
                                 bool bfloat_compute, float spatial_rope_scale, bool fused, bool bfloat_conditioning,
                                 std::vector<ggml_tensor*>* joint_states, bool slice_projection) {
  constexpr int64_t width = kHeads * kWidth;
  bfloat_conditioning |= bfloat_compute;
  ggml_tensor* reference_condition = nullptr;
  if (reference_time)
    reference_condition = project_time(context, reference_time, weights.reference_time_in, weights.reference_time_out, bfloat_conditioning);
  const auto round = [&](ggml_tensor* value) { return rounded(context, value, bfloat_compute); };
  // Time and modulation are one vector per stream, applied to every token: rounding them is a fixed gain error.
  const auto condition = [&](ggml_tensor* value) { return rounded(context, value, bfloat_conditioning); };
  const auto gain = [&](ggml_tensor* scale) { return condition(ggml_scale_bias(context, scale, 1.0f, 1.0f)); };
  // The plain block adds 1 to the scale itself: hand it the rounded gain minus 1, which FP32 holds exactly.
  const auto plain = [&](ggml_tensor* modulation) {
    if (!bfloat_conditioning) return modulation;
    auto* scale = ggml_scale_bias(context, gain(modulation_slice(context, modulation, width, 1)), 1.0f, -1.0f);
    auto* start = ggml_concat(context, modulation_slice(context, modulation, width, 0), scale, 0);
    return modulation->ne[0] == 2 * width ? start : ggml_concat(context, start, modulation_slice(context, modulation, width, 2), 0);
  };
  ggml_tensor* latent_condition = nullptr;
  ggml_tensor* hidden = nullptr;
  ggml_tensor* joined_modulation = nullptr;
  std::vector<FluxImage3Segment> joint_segments;
  const auto segment = [&](ggml_tensor* modulation, int64_t tokens) {
    return FluxImage3Segment{tokens, modulation_slice(context, modulation, width, 0),
                             gain(modulation_slice(context, modulation, width, 1))};
  };
  for (size_t mode = 0; mode < streams.size(); ++mode) {
    const auto& stream = streams[mode];
    if (!stream.tokens) continue;
    auto* time = project_time(context, stream.timesteps, weights.time_in, weights.time_out, bfloat_conditioning);
    if (reference_condition) time = condition(ggml_add(context, time, reference_condition));
    const auto* input = stream.tokens;
    // a null projection means the tokens are already projected (step-invariant text, done once per request)
    auto* projected = stream.projection ? round(ggml_mul_mat(context, stream.projection, round(stream.tokens))) : stream.tokens;
    auto* nonlinear_time = condition(ggml_silu(context, time));
    auto* early = condition(ggml_mul_mat(context, stream.early_modulation, nonlinear_time));
    auto* gate = modulation_slice(context, early, width, 2);
    auto* joint = condition(ggml_mul_mat(context, stream.joint_modulation, nonlinear_time));
    if (fused) {
      const auto early_segment = segment(early, input->ne[1]);
      for (const auto& block : stream.early_blocks)
        projected = flux_image_3_fused_block(context, projected, {&early_segment, 1}, gate, stream.positions, block, nullptr,
                                             slice_projection && mode == 1);
      joint_segments.push_back(segment(joint, input->ne[1]));
      joint = modulation_slice(context, joint, width, 2);  // only the gate is needed per token
      hidden = hidden ? ggml_concat(context, hidden, projected, 1) : projected;
      joint = ggml_repeat_4d(context, joint, width, input->ne[1], 1, 1);
      joined_modulation = joined_modulation ? ggml_concat(context, joined_modulation, joint, 1) : joint;
      if (mode == 0) latent_condition = nonlinear_time;
      continue;
    }
    early = plain(early);
    joint = plain(joint);
    auto* shift = modulation_slice(context, early, width, 0);
    auto* scale = modulation_slice(context, early, width, 1);
    for (const auto& block : stream.early_blocks)
      projected = flux_image_3_block(context, projected, shift, scale, gate, stream.positions, nullptr, block,
                                     bfloat_compute, spatial_rope_scale);
    if (joint->ne[1] != input->ne[1]) joint = ggml_repeat_4d(context, joint, 3 * width, input->ne[1], 1, 1);
    hidden = hidden ? ggml_concat(context, hidden, projected, 1) : projected;
    joined_modulation = joined_modulation ? ggml_concat(context, joined_modulation, joint, 1) : joint;
    if (mode == 0) latent_condition = nonlinear_time;
  }
  auto* target_modulation = condition(ggml_mul_mat(context, weights.final_modulation, latent_condition));
  const auto target_tokens = streams[0].tokens->ne[1];
  const auto target = [&] { return ggml_view_2d(context, hidden, width, target_tokens, hidden->nb[1], 0); };
  const auto state = [&] {
    if (joint_states) joint_states->push_back(hidden);
  };
  state();
  if (fused) {
    for (const auto& block : weights.joint_blocks) {
      hidden = flux_image_3_fused_block(context, hidden, joint_segments, joined_modulation, joint_positions, block, nullptr,
                                        slice_projection);
      state();
    }
    const auto last = segment(target_modulation, target_tokens);
    return ggml_mul_mat(context, weights.final_projection, modulate(context, target(), {&last, 1}));
  }
  target_modulation = plain(target_modulation);
  auto* shift = modulation_slice(context, joined_modulation, width, 0);
  auto* scale = modulation_slice(context, joined_modulation, width, 1);
  auto* gate = modulation_slice(context, joined_modulation, width, 2);
  for (const auto& block : weights.joint_blocks) {
    hidden = flux_image_3_block(context, hidden, shift, scale, gate, joint_positions, nullptr, block,
                               bfloat_compute, spatial_rope_scale);
    state();
  }
  auto* finished = modulate(context, target(), modulation_slice(context, target_modulation, width, 0),
                            modulation_slice(context, target_modulation, width, 1), bfloat_compute);
  return round(ggml_mul_mat(context, weights.final_projection, finished));
}

ggml_tensor* flux_image_3_cpu_projection(ggml_context* context, ggml_tensor* weight, ggml_tensor* input, bool bfloat) {
  const auto kernel = cpu_gemm_kernel();
  return rounded(context, cpu_gemm(context, kernel, weight, cpu_gemm_pack_input(context, kernel, input, bfloat)), bfloat);
}

ggml_tensor* flux_image_3_cpu_denoiser(ggml_context* context, const std::array<FluxImage3Stream, 3>& streams,
                                       const FluxImage3Positions& positions, ggml_tensor* rows, ggml_tensor* reference_time,
                                       const FluxImage3DenoiserWeights& weights, bool bfloat) {
  constexpr int64_t width = kHeads * kWidth;
  static constexpr CpuRotaryAxes axes{{kAxis, kAxis, kAxis, kAxis}, {1.0f, 0.5f, 0.5f, 1.0f}};
  const auto heads = bfloat ? CpuHeadRounding::ends : CpuHeadRounding::none;
  const auto kernel = cpu_gemm_kernel();
  const auto round = [&](ggml_tensor* value) { return rounded(context, value, bfloat); };
  const auto linear = [&](ggml_tensor* weight, ggml_tensor* input) {
    return flux_image_3_cpu_projection(context, weight, input, bfloat);
  };
  const auto embed = [&](ggml_tensor* time, ggml_tensor* first, ggml_tensor* second) {
    return linear(second, round(ggml_silu(context, linear(first, time))));
  };
  const auto block = [&](ggml_tensor* hidden, ggml_tensor* modulation, ggml_tensor* token_rows, ggml_tensor* rotary,
                         const FluxImage3BlockWeights& layer) {
    auto* features = cpu_gemm_pack_modulated(context, kernel, hidden, modulation, token_rows, bfloat);
    auto* query = cpu_rotary_heads(context, cpu_gemm(context, kernel, layer.query, features), layer.query_norm, rotary, heads);
    auto* key = cpu_rotary_heads(context, cpu_gemm(context, kernel, layer.key, features), layer.key_norm, rotary, heads);
    auto* value = ggml_reshape_3d(context, cpu_gemm(context, kernel, layer.value, features), kWidth, kHeads, hidden->ne[1]);
    auto* attended = cpu_attention(context, kernel, query, key, value, nullptr, nullptr, nullptr, bfloat);
    auto* attention = cpu_gemm(context, kernel, layer.attention_out, cpu_gemm_pack_input(context, kernel, attended, bfloat));
    const auto half = [&](int64_t part) {
      const int64_t outputs = layer.mlp_in->ne[1] / 2;
      return ggml_view_2d(context, layer.mlp_in, width, outputs, layer.mlp_in->nb[1], part * outputs * layer.mlp_in->nb[1]);
    };
    auto* mlp = cpu_gemm(context, kernel, layer.mlp_out, cpu_gemm_gated(context, kernel, half(0), half(1), features, bfloat));
    return cpu_gated_sum(context, hidden, attention, mlp, modulation, token_rows, bfloat);
  };
  auto* tables = cpu_rotary_table(context, positions.axes, axes);
  auto* reference = reference_time ? embed(reference_time, weights.reference_time_in, weights.reference_time_out) : nullptr;
  // Text comes first in the joint blocks, as in the published model: its BF16 attention rounds by slices of tokens.
  std::array<ggml_tensor*, 3> table_of{};
  for (int64_t mode = 0, first = 0; mode < 3; ++mode) {
    if (!streams[mode].tokens) continue;
    const int64_t tokens = streams[mode].tokens->ne[1];
    table_of[mode] = ggml_view_2d(context, tables, tables->ne[0], tokens, tables->nb[1], first * tables->nb[1]);
    first += tokens;
  }
  const auto append = [&](ggml_tensor*& joined, ggml_tensor* part) { joined = joined ? ggml_concat(context, joined, part, 1) : part; };
  ggml_tensor *hidden = nullptr, *modulations = nullptr, *rotary = nullptr, *target_condition = nullptr;
  int64_t target_start = 0;
  for (const size_t mode : {2, 0, 1}) {
    const auto& stream = streams[mode];
    if (!stream.tokens) continue;
    auto* time = embed(stream.timesteps, weights.time_in, weights.time_out);
    if (reference) time = round(ggml_add(context, time, reference));
    time = round(ggml_silu(context, time));
    if (mode == 0) target_condition = time, target_start = hidden ? hidden->ne[1] : 0;
    auto* projected = stream.projection ? linear(stream.projection, stream.tokens) : stream.tokens;
    auto* early = linear(stream.early_modulation, time);
    for (const auto& layer : stream.early_blocks) projected = block(projected, early, nullptr, table_of[mode], layer);
    append(hidden, projected);
    append(modulations, linear(stream.joint_modulation, time));
    append(rotary, table_of[mode]);
  }
  for (const auto& layer : weights.joint_blocks) hidden = block(hidden, modulations, rows, rotary, layer);
  auto* target = ggml_view_2d(context, hidden, width, streams[0].tokens->ne[1], hidden->nb[1], target_start * hidden->nb[1]);
  auto* last = cpu_gemm_pack_modulated(context, kernel, target, linear(weights.final_modulation, target_condition), nullptr, bfloat);
  return round(cpu_gemm(context, kernel, weights.final_projection, last));
}

bool flux_image_3_bfloat_conditioning_supported(ggml_backend* backend) {
  const std::unique_ptr<ggml_context, decltype(&ggml_free)> context(ggml_init({1 << 14, nullptr, true}), &ggml_free);
  if (!context) return false;
  auto* narrow = ggml_cast(context.get(), ggml_new_tensor_1d(context.get(), GGML_TYPE_F32, 256), GGML_TYPE_BF16);
  return ggml_backend_supports_op(backend, narrow) && ggml_backend_supports_op(backend, ggml_cast(context.get(), narrow, GGML_TYPE_F32));
}

bool flux_image_3_fused_supported(ggml_backend* backend) {
  const std::unique_ptr<ggml_context, decltype(&ggml_free)> context(ggml_init({1 << 16, nullptr, true}), &ggml_free);
  if (!context) return false;
  constexpr int64_t tokens = 256;
  FluxImage3Positions positions;
  positions.axes[0] = ggml_new_tensor_1d(context.get(), GGML_TYPE_I32, 4 * tokens);
  positions.factors = ggml_new_tensor_1d(context.get(), GGML_TYPE_F32, kWidth / 2);
  auto* rotated = rotary(context.get(), ggml_new_tensor_3d(context.get(), GGML_TYPE_F32, kWidth, kHeads, tokens), positions, 1.0f);
  auto* query = ggml_permute(context.get(), rotated, 0, 2, 1, 3);
  auto* key = ggml_permute(context.get(), ggml_cast(context.get(), rotated, GGML_TYPE_F16), 0, 2, 1, 3);
  auto* attended = ggml_flash_attn_ext(context.get(), query, key, key, nullptr, 1.0f, 0.0f, 0.0f);
  ggml_prec_set_acc(attended, GGML_PREC_F32);
  return ggml_backend_supports_op(backend, rotated) && ggml_backend_supports_op(backend, attended);
}

std::array<float, 64> flux_image_3_rope_factors(float spatial_scale) {
  // ggml's multi-axis RoPE turns pair p by position * base^(-p / 64) / factor[p]; each FLUX axis restarts its
  // frequencies at base^0 and runs base^(-k / 16) over its 16 pairs.
  std::array<float, kWidth / 2> factors;
  constexpr int pairs = kAxis / 2;
  for (int p = 0; p < kWidth / 2; ++p) {
    const int axis = p / pairs;
    const double scale = axis == 1 || axis == 2 ? spatial_scale : 1.0;
    factors[p] = float(std::pow(double(kRopeBase), double(p % pairs) / pairs - double(p) / (kWidth / 2)) / scale);
  }
  return factors;
}

void flux_image_3_activation_planes(ggml_context* context, ggml_tensor* output, int planes, ggml_backend* backend) {
  auto* graph = ggml_new_graph_custom(context, 16384, false);
  ggml_build_forward_expand(graph, output);
  std::unordered_map<ggml_tensor*, ggml_tensor*> stacks;  // query/key/value share one input: split it once
  for (int i = 0; i < ggml_graph_n_nodes(graph); ++i) {
    auto* node = ggml_graph_node(graph, i);
    auto* weight = node->src[0];
    auto* input = node->src[1];
    if (node->op != GGML_OP_MUL_MAT || weight->op != GGML_OP_NONE || weight->type != GGML_TYPE_Q8_0 ||
        input->type != GGML_TYPE_F32 || node->ne[2] * node->ne[3] != 1)
      continue;
    // A backend with a fused plane kernel (the CUDA SDK patch) takes the request as the src1 precision:
    // F32 = 3 planes, F16 = 2 planes. Stock backends refuse F32 src1 for Q8_0 and get the split graph below.
    ggml_prec_set_src(node, GGML_PREC_F32, 1);
    if (backend && ggml_backend_supports_op(backend, node)) {
      if (planes == 2) ggml_prec_set_src(node, GGML_PREC_F16, 1);
      continue;
    }
    auto*& stack = stacks[input];
    if (!stack) {
      auto* rest = ggml_is_contiguous(input) ? input : ggml_cont(context, input);
      for (int p = 0; p + 1 < planes; ++p) {
        // A Q8_0 round trip leaves values d * q that the backend's 8-bit activation quantization reproduces
        // exactly; the remainder goes to the next plane, so the last plane alone carries the rounding error.
        auto* piece = ggml_cast(context, ggml_cast(context, rest, GGML_TYPE_Q8_0), GGML_TYPE_F32);
        rest = ggml_sub(context, rest, piece);
        stack = stack ? ggml_concat(context, stack, piece, 1) : piece;
      }
      stack = ggml_concat(context, stack, rest, 1);
    }
    auto* products = ggml_mul_mat(context, weight, stack);
    const int64_t rows = node->ne[1];
    const auto plane = [&](int p) {
      return ggml_view_2d(context, products, products->ne[0], rows, products->nb[1], p * rows * products->nb[1]);
    };
    auto* tail = plane(planes - 1);
    for (int p = planes - 2; p > 0; --p) tail = ggml_add(context, plane(p), tail);
    // The node becomes the plane sum in place, so every consumer keeps reading it.
    node->op = GGML_OP_ADD;
    node->src[0] = plane(0);
    node->src[1] = tail;
    for (int j = 2; j < GGML_MAX_SRC; ++j) node->src[j] = nullptr;
    std::memset(node->op_params, 0, sizeof(node->op_params));
  }
}

void flux_image_3_float32_weights(ggml_context* context, ggml_tensor* output, ggml_backend* blas, ggml_cgraph* ordered,
                                  [[maybe_unused]] ggml_backend* device) {
#if defined(MM_FLUX_APPLE_SME)
#if defined(MM_FLUX_CBLAS)
  // The existing panel op uses OpenBLAS directly. Its accumulation order can differ from Accelerate.
  const bool sme = !blas && flux_sme::supported(device);
#else
  const bool sme = flux_sme::supported(device);
#endif
#endif
  auto* graph = ggml_new_graph_custom(context, 16384, false);
  ggml_build_forward_expand(graph, output);
  for (int i = 0; i < ggml_graph_n_nodes(graph); ++i) {
    auto* node = ggml_graph_node(graph, i);
    auto* weight = node->src[0];
    if (node->op != GGML_OP_MUL_MAT || weight->op != GGML_OP_NONE || weight->type == GGML_TYPE_F32) continue;
#if defined(MM_FLUX_APPLE_SME)
    if (sme && flux_sme::rewrite(context, node, blas)) {
      if (ordered) ggml_build_forward_expand(ordered, node);
      continue;
    }
#endif
    if (!blas || !ggml_backend_supports_op(blas, node)) {
      node->src[0] = ggml_cast(context, weight, GGML_TYPE_F32);
      if (ordered) {  // the cast right after the matmul's input, so one FP32 weight copy is alive at a time
        ggml_build_forward_expand(ordered, node->src[1]);
        ggml_build_forward_expand(ordered, node);
      }
      continue;
    }
#if defined(MM_FLUX_CBLAS)
    // Turn the matmul into the panel op in place, so every consumer and view of it stays wired.
    if (ggml_n_dims(weight) == 2 && ggml_n_dims(node->src[1]) <= 2 && ggml_is_contiguous(node)) {
      auto* custom = ggml_custom_4d(context, GGML_TYPE_F32, node->ne[0], node->ne[1], 1, 1, node->src, 2,
                                    float32_panel_matmul, GGML_N_TASKS_MAX, nullptr);
      node->op = GGML_OP_CUSTOM;
      std::memcpy(node->op_params, custom->op_params, sizeof(node->op_params));
    }
#endif
  }
  if (ordered) ggml_build_forward_expand(ordered, output);
}

void flux_image_3_float16_activations(ggml_context* context, ggml_tensor* output) {
  auto* graph = ggml_new_graph_custom(context, 16384, false);
  ggml_build_forward_expand(graph, output);
  for (int i = 0; i < ggml_graph_n_nodes(graph); ++i) {
    auto* node = ggml_graph_node(graph, i);
    if (node->op != GGML_OP_MUL_MAT || node->src[0]->op != GGML_OP_NONE) continue;
    if (const auto type = node->src[0]->type; type != GGML_TYPE_F16 && !ggml_is_quantized(type)) continue;
    if (!ggml_prec_set_src(node, GGML_PREC_F16, 1) || !ggml_prec_set_acc(node, GGML_PREC_F32))
      throw std::runtime_error("GGML refused the F16 activation precision for a FLUX matmul");
  }
}

void flux_image_3_bfloat16_matmuls(ggml_context* context, ggml_tensor* output) {
  auto* graph = ggml_new_graph_custom(context, 16384, false);
  ggml_build_forward_expand(graph, output);
  for (int i = 0; i < ggml_graph_n_nodes(graph); ++i) {
    auto* node = ggml_graph_node(graph, i);
    if (node->op != GGML_OP_MUL_MAT || node->src[0]->op != GGML_OP_NONE || node->src[0]->type != GGML_TYPE_BF16) continue;
    if (!ggml_prec_set_acc(node, GGML_PREC_BF16))
      throw std::runtime_error("GGML refused the BF16 matmul precision for a FLUX matmul");
  }
}

bool flux_image_3_wants_dense_matmuls(ggml_backend* backend) {
  const int capability = dit_compute_capability(backend);
  return capability == 800 || capability == 900;
}

void flux_image_3_dense_matmuls(ggml_context* context, ggml_tensor* output, ggml_backend* backend) {
  auto* graph = ggml_new_graph_custom(context, 16384, false);
  ggml_build_forward_expand(graph, output);
  for (int i = 0; i < ggml_graph_n_nodes(graph); ++i) {
    auto* node = ggml_graph_node(graph, i);
    auto* weight = node->src[0];
    if (node->op != GGML_OP_MUL_MAT || !ggml_is_quantized(weight->type) || !ggml_is_contiguous(weight) ||
        ggml_n_dims(weight) > 2 || node->src[1]->type != GGML_TYPE_F32)
      continue;
    auto* dense = dit_op(context, "ggml_internal_dit_dequant", GGML_TYPE_BF16, {weight->ne[0], weight->ne[1], 1}, {weight});
    if (!ggml_backend_supports_op(backend, dense)) continue;
    node->src[0] = dense;
    ggml_prec_set_acc(node, GGML_PREC_BF16);
  }
}

void flux_image_3_float16_sums(ggml_context* context, ggml_tensor* output) {
  auto* graph = ggml_new_graph_custom(context, 16384, false);
  ggml_build_forward_expand(graph, output);
  for (int i = 0; i < ggml_graph_n_nodes(graph); ++i) allow_float16_sums(ggml_graph_node(graph, i));
}

}  // namespace vc::media

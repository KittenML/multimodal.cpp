#include "flux2_klein.h"
#include "repaint_picture.h"

#include "cpu_gemm.h"
#include "dit_ops.h"
#include "fast_f16_sums.h"
#include "flux_image_3.h"
#include "flux_image_3_text.h"
#include "flux_image_3_vae.h"
#include "ggml_cpu_backend.h"
#include "gpu_scratch.h"
#include "graph_cancellation.h"
#include "lent_blocks.h"
#include "minimax_h3_weights.h"
#include "parallel_load.h"
#include "qwen_image_21.h"
#include "registered_memory.h"
#include "vc/portable_random.h"

#include <ggml-alloc.h>
#include <ggml-backend.h>
#include <ggml.h>

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <future>
#include <random>
#include <stdexcept>
#include <string>
#include <unordered_map>

namespace vc::media {
namespace {

constexpr int64_t kHeadWidth = 128, kHeads = 24, kWidth = kHeads * kHeadWidth, kMlp = 3 * kWidth;
constexpr int64_t kLatent = 32, kChannels = 4 * kLatent, kTextChannels = 3 * 2560, kTime = 256;
constexpr int kDouble = 5, kSingle = 20;
constexpr float kEpsilon = 1e-6f;
// Under --offload SIZE, beside the weights and a graph: what CUDA takes for its context and kernels, cuBLAS for its
// workspace, and what the text encoder needs while it streams.
constexpr size_t kCudaRoom = size_t(768) << 20, kTextRoom = size_t(1) << 30;
constexpr double kRopeTheta = 2000.0, kGgmlRopeBase = 10000.0;

size_t bytes_of(const std::filesystem::path& file) {  // 0: not a file, which its loader reports
  std::error_code error;
  const auto size = std::filesystem::file_size(file, error);
  return error ? 0 : size_t(size);
}

using Context = std::unique_ptr<ggml_context, decltype(&ggml_free)>;
using Buffer = std::unique_ptr<ggml_backend_buffer, decltype(&ggml_backend_buffer_free)>;

Context context(size_t bytes) {
  Context result(ggml_init({bytes, nullptr, true}), &ggml_free);
  if (!result) throw std::runtime_error("FLUX.2 graph context allocation failed");
  return result;
}

void set(ggml_tensor* tensor, const void* data) { ggml_backend_tensor_set(tensor, data, 0, ggml_nbytes(tensor)); }

std::vector<float> read(ggml_tensor* tensor, size_t count) {
  std::vector<float> result(count);
  ggml_backend_tensor_get(tensor, result.data(), 0, count * sizeof(float));
  return result;
}

float to_bfloat16(float value) { return ggml_bf16_to_fp32(ggml_fp32_to_bf16(value)); }

// ----- the fused kernels (dit_ops.h) -----

bool has_fp8_ops(ggml_backend* backend) {
  auto c = context(1 << 16);
  auto* weight = ggml_new_tensor_2d(c.get(), GGML_TYPE_F8_E4M3, 16, 16);
  auto* row = ggml_new_tensor_2d(c.get(), GGML_TYPE_BF16, 16, 1);
  auto* scales = ggml_new_tensor_1d(c.get(), GGML_TYPE_F32, 2);
  return ggml_backend_supports_op(
      backend, dit_op(c.get(), "ggml_internal_dit_fp8_mul_mat", GGML_TYPE_BF16, {16, 1, 1}, {weight, row, scales}));
}

bool is_metal(ggml_backend* backend) {
  auto* registry = ggml_backend_dev_backend_reg(ggml_backend_get_device(backend));
  return registry && std::string_view(ggml_backend_reg_name(registry)) == "MTL";
}

bool has_dit_ops(ggml_backend* backend) {
  auto c = context(1 << 16);
  auto* vector = ggml_new_tensor_1d(c.get(), GGML_TYPE_F32, 128);
  auto* row = ggml_new_tensor_1d(c.get(), GGML_TYPE_BF16, 128);
  return ggml_backend_supports_op(
      backend, dit_op(c.get(), "ggml_internal_dit_modnorm", GGML_TYPE_BF16, {128, 1, 1}, {row, vector, vector}));
}

// cos, then sin, of the publisher's rotary angles per token: what ggml_rope_multi computes from the factors below.
// Positions are small integers, so each (axis, position) is computed once.
std::vector<float> rope_table(const std::array<std::vector<int32_t>, 4>& positions) {
  constexpr int kAxis = kHeadWidth / 8, kHalf = kHeadWidth / 2;  // 16 pairs per axis, 64 per head
  const size_t tokens = positions[0].size();
  std::vector<float> table(tokens * kHeadWidth);
  for (int axis = 0; axis < 4; ++axis) {
    std::vector<std::array<float, 2 * kAxis>> known(size_t(*std::max_element(positions[axis].begin(), positions[axis].end())) + 1);
    std::vector<bool> filled(known.size());
    for (size_t n = 0; n < tokens; ++n) {
      const size_t at = size_t(positions[axis][n]);
      if (!filled[at]) {
        for (int k = 0; k < kAxis; ++k) {
          const float angle = float(at) * std::pow(float(kRopeTheta), -float(k) / kAxis);
          known[at][k] = std::cos(angle), known[at][kAxis + k] = std::sin(angle);
        }
        filled[at] = true;
      }
      float* row = table.data() + n * kHeadWidth + axis * kAxis;
      std::memcpy(row, known[at].data(), kAxis * sizeof(float));
      std::memcpy(row + kHalf, known[at].data() + kAxis, kAxis * sizeof(float));
    }
  }
  return table;
}

// ----- weights: the publisher's single-file checkpoint as GGUF, names unchanged -----

struct Stream {
  ggml_tensor *qkv, *query_norm, *key_norm, *out, *mlp_in, *mlp_out;
};

struct Double {
  Stream text, image;
};

// One tensor to fill from a stored one: columns [column, column + ne[0]) and, for query and key features, the
// first `rotary` rows (or norm-scale elements) moved to half-split order.
struct Slice {
  ggml_tensor* target;
  const MiniMaxH3Weight* source;
  int64_t column, rotary;
  float scale;  // not 0: an FP8 or NVFP4 matrix, decoded into the BF16 target and multiplied by this
};

// Each 128-wide head goes from adjacent rotary pairs (0 1)(2 3)... to half-split pairs (0 64)(1 65)..., the layout of
// ggml's four-axis RoPE. Query and key move alike, so their products stay the same.
int64_t half_split(int64_t i) { return i / kHeadWidth * kHeadWidth + i % kHeadWidth / 2 + i % 2 * (kHeadWidth / 2); }

constexpr size_t kStaging = size_t(32) << 20;  // rows are staged this many bytes at a time

void upload(const MiniMaxH3Weights& weights, const Slice& slice, std::span<uint8_t> staging) {
  const auto& source = *slice.source;
  weights.read_ahead(source);
  if (source.dimensions == 1) {  // norm scales: FP32, which ggml's elementwise multiply takes
    std::vector<float> values(size_t(source.shape[0])), placed(values.size());
    if (source.type == GGML_TYPE_F32) std::memcpy(values.data(), source.data, source.bytes);
    else ggml_get_type_traits(source.type)->to_float(source.data, values.data(), source.shape[0]);
    for (int64_t i = 0; i < source.shape[0]; ++i) placed[size_t(i < slice.rotary ? half_split(i) : i)] = values[size_t(i)];
    ggml_backend_tensor_set(slice.target, placed.data(), 0, ggml_nbytes(slice.target));
    return;
  }
  const size_t unit = ggml_row_size(slice.target->type, slice.target->ne[0]);
  const size_t stride = ggml_row_size(source.type, source.shape[0]);
  const size_t offset = ggml_row_size(source.type, slice.column);
  const int64_t count = slice.target->ne[1];
  // Whole heads at a time: half_split moves rows only within their head.
  const int64_t batch = std::max<int64_t>(kHeadWidth, int64_t(staging.size() / unit) / kHeadWidth * kHeadWidth);
  if (size_t(std::min(batch, count)) * unit > staging.size()) throw std::runtime_error("FLUX.2 staging buffer is too small");
  std::vector<float> values(slice.scale != 0 ? size_t(slice.target->ne[0]) : 0);
  for (int64_t first = 0; first < count; first += batch) {
    const int64_t rows = std::min(batch, count - first);
    for (int64_t i = first; i < first + rows; ++i) {
      auto* to = staging.data() + size_t((i < slice.rotary ? half_split(i) : i) - first) * unit;
      const auto* from = source.data + i * stride + offset;
      if (values.empty()) {
        std::memcpy(to, from, unit);
        continue;
      }
      ggml_get_type_traits(source.type)->to_float(from, values.data(), slice.target->ne[0]);
      for (auto& value : values) value *= slice.scale;
      ggml_fp32_to_bf16_row(values.data(), reinterpret_cast<ggml_bf16_t*>(to), slice.target->ne[0]);
    }
    ggml_backend_tensor_set(slice.target, staging.data(), size_t(first) * unit, size_t(rows) * unit);
    // Copied: drop the file's pages, or the whole GGUF counts in host memory until the load ends.
    MiniMaxH3Weights::discard_piece(source.data + first * stride, size_t(rows) * stride);
  }
}

// The quantized weights that tiled_product expands. ggml's own kernels are slow for both on the CPUs that take it.
bool tiled_type(ggml_type type) { return type == GGML_TYPE_Q8_0 || type == GGML_TYPE_Q5_1; }

// Expand Q8_0 or Q5_1 weights a tile at a time and multiply in BF16 with FP32 sums. The weights stay quantized.
ggml_tensor* tiled_product(ggml_context* c, ggml_tensor* weight, ggml_tensor* input) {
  if (!tiled_type(weight->type) || !cpu_gemm_reads(weight) || !ggml_is_contiguous(weight) ||
      input->type != GGML_TYPE_F32 || !ggml_is_contiguous(input))
    return cpu_packed_mul_mat(c, weight, input);
  const auto kernel = cpu_gemm_kernel();
  return cpu_gemm(c, kernel, weight, cpu_gemm_pack_input(c, kernel, input, true));
}

// lendable: each block's matrices get their own context and share a buffer apart from the other weights, which
// LentBlocks can divide up and borrow from. When that buffer is over `room`, or the card has no place for it beside
// `spare` bytes for what loads later, the blocks stay unloaded and lend_source() loads them one by one.
struct Checkpoint {
  struct Block {
    Context tensors = context(16 * ggml_tensor_overhead());
    std::vector<Slice> slices;
  };

  Checkpoint(const std::filesystem::path& file, ggml_backend* backend, bool lendable = false, size_t room = SIZE_MAX,
             size_t spare = 0) {
    if (file.extension() != ".gguf") throw std::invalid_argument("FLUX.2 Klein needs the GGUF transformer");
    file_ = std::make_unique<MiniMaxH3Weights>(file);
    const auto& weights = *file_;
    std::vector<Slice> slices;
    ggml_context* home = tensors.get();  // of the next matrix
    auto* into = &slices;                // where its slices go
    const auto next_block = [&](bool own) {
      auto* block = own && lendable ? &blocks.emplace_back() : nullptr;
      home = block ? block->tensors.get() : tensors.get();
      into = block ? &block->slices : &slices;
    };
    // The publisher's FP8 and NVFP4 files scale each block matrix. FP8: one scale for the weights and one, calibrated,
    // for the activations they multiply. NVFP4: one for the weights (its block scales are inside the ggml blocks).
    // Without the CUDA kernels (CPU, ROCm) such a matrix is decoded to BF16 as it loads: the same weights, with BF16's
    // memory and speed.
    const bool decode = !has_dit_ops(backend);
    std::vector<std::pair<ggml_tensor*, std::string>> scaled;
    const auto value = [&](const std::string& name, const std::string& suffix) {
      const auto& source = weights.at(name.substr(0, name.rfind('.')) + suffix);
      if (source.type != GGML_TYPE_F32 || source.bytes != sizeof(float))
        throw std::runtime_error("unexpected FLUX.2 matrix scale of " + name);
      float result;
      std::memcpy(&result, source.data, sizeof(result));
      return result;
    };
    const auto load = [&](const std::string& name, int64_t columns, int64_t rows, int64_t rotary = 0, int64_t column = 0,
                          int64_t stored_columns = 0) {
      const auto& source = weights.at(name);
      if (source.shape[0] != (stored_columns ? stored_columns : columns) || source.shape[1] != rows || source.shape[2] != 1)
        throw std::runtime_error("unexpected FLUX.2 weight shape " + name);
      const bool narrow = rows > 1 && (source.type == GGML_TYPE_F8_E4M3 || source.type == GGML_TYPE_NVFP4);
      auto* tensor = rows == 1 ? ggml_new_tensor_1d(tensors.get(), GGML_TYPE_F32, columns)
                               : ggml_new_tensor_2d(home, narrow && decode ? GGML_TYPE_BF16 : source.type, columns, rows);
      ggml_set_name(tensor, name.c_str());
      // ggml's 4-bit code table is twice E2M1 and its block-scale decode returns half, so NVFP4's tensor scale is the file's.
      (rows == 1 ? &slices : into)->push_back({tensor, &source, column, rotary,
                        narrow && decode ? value(name, source.type == GGML_TYPE_NVFP4 ? ".weight_scale_2" : ".weight_scale") : 0.f});
      if (tensor->type == GGML_TYPE_F8_E4M3 || tensor->type == GGML_TYPE_NVFP4) {
        auto* scales = ggml_new_tensor_1d(tensors.get(), GGML_TYPE_F32, tensor->type == GGML_TYPE_NVFP4 ? 1 : 2);
        matrix_scales.emplace(tensor, scales);
        scaled.emplace_back(scales, name);
      }
      return tensor;
    };
    for (int i = 0; i < kDouble; ++i) {
      const auto prefix = "double_blocks." + std::to_string(i) + '.';
      const auto stream = [&](const std::string& side) {
        return Stream{load(prefix + side + "_attn.qkv.weight", kWidth, 3 * kWidth, 2 * kWidth),
                      load(prefix + side + "_attn.norm.query_norm.scale", kHeadWidth, 1, kHeadWidth),
                      load(prefix + side + "_attn.norm.key_norm.scale", kHeadWidth, 1, kHeadWidth),
                      load(prefix + side + "_attn.proj.weight", kWidth, kWidth),
                      load(prefix + side + "_mlp.0.weight", kWidth, 2 * kMlp),
                      load(prefix + side + "_mlp.2.weight", kMlp, kWidth)};
      };
      next_block(true);
      doubles.push_back({stream("txt"), stream("img")});
    }
    for (int i = 0; i < kSingle; ++i) {
      const auto prefix = "single_blocks." + std::to_string(i) + '.';
      FluxImage3BlockWeights block{};
      next_block(i + 1 < kSingle);  // the fused kernels read the last one through views, so it is never lent
      // linear1 rows are query, key, value, then both MLP halves: the fused block's layout.
      block.fused_in = load(prefix + "linear1.weight", kWidth, 3 * kWidth + 2 * kMlp, 2 * kWidth);
      block.query_norm = load(prefix + "norm.query_norm.scale", kHeadWidth, 1, kHeadWidth);
      block.key_norm = load(prefix + "norm.key_norm.scale", kHeadWidth, 1, kHeadWidth);
      // linear2 takes [attention, MLP] side by side: the same sum as one matmul per part.
      block.attention_out = load(prefix + "linear2.weight", kWidth, kWidth, 0, 0, kWidth + kMlp);
      block.mlp_out = load(prefix + "linear2.weight", kMlp, kWidth, 0, kWidth, kWidth + kMlp);
      singles.push_back(block);
    }
    next_block(false);
    image_in = load("img_in.weight", kChannels, kWidth);
    text_in = load("txt_in.weight", kTextChannels, kWidth);
    time_in = load("time_in.in_layer.weight", kTime, kWidth);
    time_out = load("time_in.out_layer.weight", kWidth, kWidth);
    image_modulation = load("double_stream_modulation_img.lin.weight", kWidth, 6 * kWidth);
    text_modulation = load("double_stream_modulation_txt.lin.weight", kWidth, 6 * kWidth);
    single_modulation = load("single_stream_modulation.lin.weight", kWidth, 3 * kWidth);
    final_modulation = load("final_layer.adaLN_modulation.1.weight", kWidth, 2 * kWidth);
    final_projection = load("final_layer.linear.weight", kWidth, kChannels);
    buffer.reset(ggml_backend_alloc_ctx_tensors(tensors.get(), backend));
    if (!buffer) throw std::runtime_error("FLUX.2 weights do not fit on the selected backend");
    ggml_backend_buffer_set_usage(buffer.get(), GGML_BACKEND_BUFFER_USAGE_WEIGHTS);
    if (lendable) place_blocks(backend, room, spare);
    if (blocks_buffer)
      for (const auto& block : blocks) slices.insert(slices.end(), block.slices.begin(), block.slices.end());
    for (const auto& [scales, name] : scaled) {
      const std::array<float, 2> values = scales->ne[0] == 1
          ? std::array<float, 2>{value(name, ".weight_scale_2"), 0.f}
          : std::array<float, 2>{value(name, ".weight_scale"), value(name, ".input_scale")};
      set(scales, values.data());
    }
    fill(slices, backend, true);
    if (!lendable) file_.reset();  // only lend_source() reads it again: unmap it, as before, on CPU, Metal and AMD
    if (!is_cpu_backend(backend)) return;
    const auto kernel = cpu_gemm_kernel();
    if (kernel == CpuGemm::avx512 && cpu_gemm_rounds(kernel) && tiled_type(singles.front().fused_in->type))
      product = tiled_product;
    // x86 CPUs: BF16 block matrices in the order the kernels of cpu_gemm.h read them, so cpu_packed_mul_mat takes them.
    std::vector<ggml_tensor*> matrices;
    for (const auto& block : doubles)
      for (const auto* s : {&block.text, &block.image}) matrices.insert(matrices.end(), {s->qkv, s->out, s->mlp_in, s->mlp_out});
    for (const auto& block : singles) matrices.insert(matrices.end(), {block.fused_in, block.attention_out, block.mlp_out});
    parallel_load(matrices.size(), 8, [&] { return [&](size_t i) { cpu_gemm_pack_weight(kernel, matrices[i]); }; });
  }

  // One reader leaves an NVMe disk mostly idle. CUDA copies are safe from several threads, so it gets eight, each with
  // page-locked staging when `lock`: the driver's own staging of pageable memory reaches only a few GB/s.
  void fill(std::span<const Slice> slices, ggml_backend* backend, bool lock) const {
    auto* device = ggml_backend_get_device(backend);
    const bool gpu = is_cuda(device) || is_rocm(device);  // HIP too: 3.6 s less cold start on a Radeon
    auto* pinned = gpu && lock ? ggml_backend_dev_host_buffer_type(device) : nullptr;
    parallel_load(slices.size(), gpu || is_cpu_backend(backend) ? 8 : 1, [&] {
      Buffer locked(pinned ? ggml_backend_buft_alloc_buffer(pinned, kStaging) : nullptr, &ggml_backend_buffer_free);
      std::vector<uint8_t> plain(locked ? 0 : kStaging);
      auto* data = locked ? static_cast<uint8_t*>(ggml_backend_buffer_get_base(locked.get())) : plain.data();
      return [&, data, plain = std::move(plain), locked = std::move(locked)](size_t i) {
        upload(*file_, slices[i], {data, kStaging});
      };
    });
  }

  // One buffer for all lendable blocks, or none when they do not fit: then each is loaded into its own.
  void place_blocks(ggml_backend* backend, size_t room, size_t spare) {
    auto* type = ggml_backend_get_default_buffer_type(backend);
    size_t bytes = 0;
    for (const auto& block : blocks) bytes += ggml_backend_alloc_ctx_tensors_from_buft_size(block.tensors.get(), type);
    if (bytes + ggml_backend_buffer_get_size(buffer.get()) > room) return;
    const Buffer held_back(spare ? ggml_backend_buft_alloc_buffer(type, spare) : nullptr, &ggml_backend_buffer_free);
    if (spare && !held_back) return;
    blocks_buffer.reset(ggml_backend_buft_alloc_buffer(type, bytes));
    if (!blocks_buffer) return;
    ggml_backend_buffer_set_usage(blocks_buffer.get(), GGML_BACKEND_BUFFER_USAGE_WEIGHTS);
    auto places = ggml_tallocr_new(blocks_buffer.get());
    for (const auto& block : blocks)
      for (auto* t = ggml_get_first_tensor(block.tensors.get()); t; t = ggml_get_next_tensor(block.tensors.get(), t))
        if (ggml_tallocr_alloc(&places, t) != GGML_STATUS_SUCCESS)
          throw std::runtime_error("FLUX.2 weights do not fit on the selected backend");
  }

  // The blocks for LentBlocks, in the order in which to lend them: the single blocks spread over the graph (bit-reversed
  // order), so that each has time to be copied in, then the double ones. It may not outlive this checkpoint.
  LentBlocks::Source lend_source(ggml_backend* backend) {
    LentBlocks::Source result;
    std::vector<size_t> order;  // into `blocks`: the double ones first there, then all single ones but the last
    for (const auto [first, count] : {std::pair{size_t(kDouble), size_t(kSingle - 1)}, std::pair{size_t(0), size_t(kDouble)}})
      for (int reversed = 0; reversed < 32; ++reversed) {
        size_t i = 0;
        for (int bit = 0; bit < 5; ++bit) i |= size_t(reversed >> bit & 1) << (4 - bit);
        if (i < count) order.push_back(first + i);
      }
    for (const size_t index : order) {
      auto& tensors_of = result.tensors.emplace_back();
      for (const auto& slice : blocks[index].slices)
        if (std::find(tensors_of.begin(), tensors_of.end(), slice.target) == tensors_of.end()) tensors_of.push_back(slice.target);
    }
    const auto forget = [](const Block& block) {  // the tensors leave their buffer, so that they can get another
      for (auto* t = ggml_get_first_tensor(block.tensors.get()); t; t = ggml_get_next_tensor(block.tensors.get(), t))
        t->buffer = nullptr, t->data = nullptr;
    };
    result.release = [this, forget] {
      for (const auto& block : blocks) forget(block);
      blocks_buffer.reset();
    };
    result.load = [this, forget, order, backend](size_t i) {
      const auto& block = blocks[order[i]];
      forget(block);
      LentBlocks::Buffer card(ggml_backend_alloc_ctx_tensors(block.tensors.get(), backend), &ggml_backend_buffer_free);
      if (!card) return card;
      ggml_backend_buffer_set_usage(card.get(), GGML_BACKEND_BUFFER_USAGE_WEIGHTS);
      fill(block.slices, backend, false);  // one block at a time: page-locking staging for each would cost more
      return card;
    };
    return result;
  }

  Context tensors = context(512 * ggml_tensor_overhead());
  Buffer buffer{nullptr, &ggml_backend_buffer_free};
  std::vector<Block> blocks;  // lendable only; their weights are in `blocks_buffer` until LentBlocks takes them
  Buffer blocks_buffer{nullptr, &ggml_backend_buffer_free};
  std::unique_ptr<MiniMaxH3Weights> file_;
  std::vector<Double> doubles;
  std::vector<FluxImage3BlockWeights> singles;
  FluxImage3Product product = cpu_packed_mul_mat;
  std::unordered_map<const ggml_tensor*, ggml_tensor*> matrix_scales;  // empty unless the file is FP8 or NVFP4
  ggml_tensor *image_in, *text_in, *time_in, *time_out, *image_modulation, *text_modulation, *single_modulation,
      *final_modulation, *final_projection;
};

// ----- denoiser graph -----

struct Inputs {
  ggml_tensor *noise, *references, *text, *time, *delta;  // references may be null; text is already projected
  FluxImage3Positions positions;                         // text, noise, reference tokens
  ggml_tensor* rope;                                     // their rope_table for the fused kernels, else null
};

ggml_tensor* modulate(ggml_context* c, ggml_tensor* hidden, ggml_tensor* shift, ggml_tensor* gain) {
  return ggml_add(c, ggml_mul(c, ggml_norm(c, hidden, kEpsilon), gain), shift);
}

// One Euler step: returns noise + delta * velocity(noise, references, text).
// `ends`: the outputs of the two streams of each double block. Expanding the graph through them, in order, finishes one
// block before the next starts, which LentBlocks needs.
ggml_tensor* denoise_step(ggml_context* c, const Checkpoint& w, const Inputs& in, bool bfloat16_conditioning,
                          std::vector<ggml_tensor*>& ends, ggml_tensor*& velocity) {
  // The publisher's BF16 run rounds the time and modulation vectors; they are one vector each, so it is nearly free.
  const auto rounded = [&](ggml_tensor* value) {
    return bfloat16_conditioning ? ggml_cast(c, ggml_cast(c, value, GGML_TYPE_BF16), GGML_TYPE_F32) : value;
  };
  auto* time = rounded(ggml_mul_mat(c, w.time_out, rounded(ggml_silu(c, rounded(ggml_mul_mat(c, w.time_in, in.time))))));
  auto* condition = rounded(ggml_silu(c, time));
  auto* image_mod = rounded(ggml_mul_mat(c, w.image_modulation, condition));
  auto* text_mod = rounded(ggml_mul_mat(c, w.text_modulation, condition));
  auto* single_mod = rounded(ggml_mul_mat(c, w.single_modulation, condition));
  auto* final_mod = rounded(ggml_mul_mat(c, w.final_modulation, condition));
  const auto part = [&](ggml_tensor* joined, int64_t i) {
    return ggml_view_1d(c, joined, kWidth, i * kWidth * ggml_element_size(joined));
  };
  const auto gain = [&](ggml_tensor* scale) { return rounded(ggml_scale_bias(c, scale, 1.0f, 1.0f)); };
  struct Modulation {
    ggml_tensor *shift, *gain, *gate, *mlp_shift, *mlp_gain, *mlp_gate;
  };
  const auto six = [&](ggml_tensor* m) {
    return Modulation{part(m, 0), gain(part(m, 1)), part(m, 2), part(m, 3), gain(part(m, 4)), part(m, 5)};
  };
  const Modulation image_six = six(image_mod), text_six = six(text_mod);

  auto* image = ggml_mul_mat(c, w.image_in, in.references ? ggml_concat(c, in.noise, in.references, 1) : in.noise);
  auto* text = in.text;
  const int64_t text_tokens = text->ne[1], image_tokens = image->ne[1], tokens = text_tokens + image_tokens;
  const int64_t noise_tokens = in.noise->ne[1];  // the image tokens being denoised; the velocity is read from these alone
  // Rows [first, first + count) of a matrix or of a [width, tokens] map.
  const auto rows = [&](ggml_tensor* t, int64_t first, int64_t count) {
    return ggml_view_2d(c, t, t->ne[0], count, t->nb[1], first * t->nb[1]);
  };
  int sections[4] = {16, 16, 16, 16};  // T, H, W, L: 32 channels each
  const auto rotate = [&](ggml_tensor* heads) {
    return ggml_rope_multi(c, heads, in.positions.axes[0], in.positions.factors, kHeadWidth, sections, GGML_ROPE_TYPE_MROPE,
                           0, float(kGgmlRopeBase), 1.0f, 0.0f, 1.0f, 0.0f, 0.0f);
  };
  const auto by_head = [&](ggml_tensor* heads) { return ggml_permute(c, heads, 0, 2, 1, 3); };

  struct Heads {
    ggml_tensor *query, *key, *value;
  };
  const auto project = [&](const Stream& s, ggml_tensor* hidden, const Modulation& m) {
    auto* packed = w.product(c, s.qkv, modulate(c, hidden, m.shift, m.gain));
    const auto heads = [&](int64_t i) {
      return ggml_view_3d(c, packed, kHeadWidth, kHeads, hidden->ne[1], kHeadWidth * packed->nb[0], packed->nb[1],
                          i * kWidth * packed->nb[0]);
    };
    return Heads{ggml_mul(c, ggml_rms_norm(c, heads(0), kEpsilon), s.query_norm),
                 ggml_mul(c, ggml_rms_norm(c, heads(1), kEpsilon), s.key_norm), ggml_cast(c, heads(2), GGML_TYPE_F16)};
  };
  const auto update = [&](const Stream& s, ggml_tensor* hidden, ggml_tensor* attended, const Modulation& m) {
    hidden = ggml_add(c, hidden, ggml_mul(c, w.product(c, s.out, attended), m.gate));
    auto* mlp = ggml_swiglu(c, w.product(c, s.mlp_in, modulate(c, hidden, m.mlp_shift, m.mlp_gain)));
    return ggml_add(c, hidden, ggml_mul(c, w.product(c, s.mlp_out, mlp), m.mlp_gate));
  };
  // The same blocks with fused kernels: activations between the matmuls are BF16, as in the publisher's pipeline, or
  // F16 for F16 weights, and each element-wise step between two matmuls reads and writes its tensor once.
  const ggml_type activation = w.singles.front().fused_in->type == GGML_TYPE_F16 ? GGML_TYPE_F16 : GGML_TYPE_BF16;
  const auto modnorm = [&](ggml_tensor* x, ggml_tensor* shift, ggml_tensor* scale) {
    return dit_op(c, "ggml_internal_dit_modnorm", activation, {x->ne[0], x->ne[1], 1}, {x, shift, scale}, {dit_bits(kEpsilon)});
  };
  // Part i (query, key, value) of each token's row in a packed matmul output, [128, heads, tokens].
  const auto part_view = [&](ggml_tensor* packed, int i) {
    return ggml_view_3d(c, packed, kHeadWidth, kHeads, packed->ne[1], kHeadWidth * packed->nb[0], packed->nb[1],
                        i * kWidth * packed->nb[0]);
  };
  // Query or key of one or two streams as [128, tokens of both, heads]: RMS norm, its weight and the rotation of the
  // tokens from `first` on.
  const auto rotated = [&](std::vector<ggml_tensor*> views, std::vector<ggml_tensor*> norms, int64_t first = 0) {
    const int64_t count = views.front()->ne[2] + (views.size() > 1 ? views.back()->ne[2] : 0);
    const int streams = int(views.size());
    views.insert(views.end(), norms.begin(), norms.end());
    views.push_back(in.rope);
    return dit_op(c, "ggml_internal_dit_qk", GGML_TYPE_F16, {kHeadWidth, count, kHeads}, views,
                  {dit_bits(kEpsilon), int32_t(first), streams, 1});
  };
  const auto swiglu = [&](ggml_tensor* x) {
    return dit_op(c, "ggml_internal_dit_swiglu", activation, {x->ne[0] / 2, x->ne[1], 1}, {x});
  };
  const auto residual = [&](ggml_tensor* x, ggml_tensor* gate, ggml_tensor* a, ggml_tensor* b = nullptr) {
    std::vector<ggml_tensor*> inputs{x, gate, a};
    if (b) inputs.push_back(b);
    return dit_op(c, "ggml_internal_dit_residual", activation, {x->ne[0], x->ne[1], 1}, inputs);
  };
  // A BF16 or F16 block matrix multiplies on tensor cores of its type, one from the publisher's FP8 file on FP8 ones.
  // A quantised one, NVFP4 included, is rebuilt as BF16 on the GPU first, as the publisher's loaders do: ggml's
  // quantised matmul computes on 8-bit activations and writes FP32, which cost a cast after every matrix.
  const auto matmul = [&](ggml_tensor* weight, ggml_tensor* x) {
    // FP8 and NVFP4 scales belong to the stored matrix; a row view of it shares them.
    const auto* stored = weight->view_src ? weight->view_src : weight;
    if (weight->type == GGML_TYPE_F8_E4M3)
      return dit_op(c, "ggml_internal_dit_fp8_mul_mat", GGML_TYPE_BF16, {weight->ne[1], x->ne[1], 1},
                    {weight, x, w.matrix_scales.at(stored)});
    if (!ggml_is_quantized(weight->type)) return mul_mat_16bit(c, weight, x);
    std::vector<ggml_tensor*> packed{weight};
    if (weight->type == GGML_TYPE_NVFP4) packed.push_back(w.matrix_scales.at(stored));
    auto* dense = dit_op(c, "ggml_internal_dit_dequant", GGML_TYPE_BF16, {weight->ne[0], weight->ne[1], 1}, packed);
    auto* product = mul_mat_16bit(c, dense, x);
    ggml_prec_set_acc(product, GGML_PREC_BF16);  // the graph keeps a BF16 matmul asked for by a computed weight
    return product;
  };
  // The values stay where the matmul left them; a second stream's follow the first's.
  const auto attend = [&](ggml_tensor* query, ggml_tensor* key, std::vector<ggml_tensor*> values) {
    values.insert(values.begin(), {query, key});
    return dit_op(c, "ggml_internal_dit_attn", activation, {kWidth, query->ne[1], 1}, values,
                  // {scale, causal, lazy}: lazy moves the softmax's running maximum only past 2^8 (faster, rounds differently)
                  {dit_bits(1.0f / std::sqrt(float(kHeadWidth))), 0, 1});
  };
  const auto fused_blocks = [&] {
    auto* txt = ggml_cast(c, text, activation);
    auto* img = ggml_cast(c, image, activation);
    for (const auto& block : w.doubles) {
      const auto packed = [&](const Stream& s, ggml_tensor* hidden, const Modulation& m) {
        return matmul(s.qkv, modnorm(hidden, m.shift, m.gain));
      };
      auto *t = packed(block.text, txt, text_six), *i = packed(block.image, img, image_six);
      auto* attended = attend(
          rotated({part_view(t, 0), part_view(i, 0)}, {block.text.query_norm, block.image.query_norm}),
          rotated({part_view(t, 1), part_view(i, 1)}, {block.text.key_norm, block.image.key_norm}),
          {part_view(t, 2), part_view(i, 2)});
      const auto finish = [&](const Stream& s, ggml_tensor* hidden, int64_t count, int64_t first, const Modulation& m) {
        auto* part = ggml_view_2d(c, attended, kWidth, count, attended->nb[1], first * attended->nb[1]);
        hidden = residual(hidden, m.gate, matmul(s.out, part));
        auto* mlp = swiglu(matmul(s.mlp_in, modnorm(hidden, m.mlp_shift, m.mlp_gain)));
        return residual(hidden, m.mlp_gate, matmul(s.mlp_out, mlp));
      };
      txt = finish(block.text, txt, text_tokens, 0, text_six);
      img = finish(block.image, img, image_tokens, text_tokens, image_six);
      ends.insert(ends.end(), {txt, img});
    }
    auto* hidden = ggml_concat(c, txt, img, 1);
    auto *shift = part(single_mod, 0), *scale = gain(part(single_mod, 1)), *gate = part(single_mod, 2);
    for (const auto& block : w.singles) {
      auto* normed = modnorm(hidden, shift, scale);
      ggml_tensor *query, *key, *value, *mlp;
      // Nothing reads the last block's text and reference rows: only the noise rows get a query and an MLP there, over
      // keys and values of every token.
      const bool last = &block == &w.singles.back();
      if (!last) {
        auto* packed = matmul(block.fused_in, normed);
        query = part_view(packed, 0), key = part_view(packed, 1), value = part_view(packed, 2);
        mlp = ggml_view_2d(c, packed, 2 * kMlp, tokens, packed->nb[1], 3 * kWidth * packed->nb[0]);
      } else {
        auto* keys_values = matmul(rows(block.fused_in, kWidth, 2 * kWidth), normed);
        auto* noise = rows(normed, text_tokens, noise_tokens);
        query = part_view(matmul(rows(block.fused_in, 0, kWidth), noise), 0);
        key = part_view(keys_values, 0), value = part_view(keys_values, 1);
        mlp = matmul(rows(block.fused_in, 3 * kWidth, 2 * kMlp), noise);
        hidden = rows(hidden, text_tokens, noise_tokens);
      }
      auto* attended = attend(rotated({query}, {block.query_norm}, last ? text_tokens : 0), rotated({key}, {block.key_norm}),
                              {value});
      hidden = residual(hidden, gate, matmul(block.attention_out, attended),
                        matmul(block.mlp_out, swiglu(mlp)));
    }
    return ggml_cast(c, hidden, GGML_TYPE_F32);  // the noise rows; the final layer is plain ggml ops
  };

  const auto plain_blocks = [&] {
    for (const auto& block : w.doubles) {
      const auto t = project(block.text, text, text_six), i = project(block.image, image, image_six);
      auto* query = rotate(ggml_concat(c, t.query, i.query, 2));
      auto* key = ggml_cast(c, rotate(ggml_concat(c, t.key, i.key, 2)), GGML_TYPE_F16);
      auto* value = ggml_concat(c, t.value, i.value, 2);
      // Flash attention as in the FLUX.3 fused block: K and V in F16, scores and sums in FP32.
      auto* attended = ggml_flash_attn_ext(c, by_head(query), by_head(key), by_head(value), nullptr,
                                           1.0f / std::sqrt(float(kHeadWidth)), 0.0f, 0.0f);
      ggml_prec_set_acc(attended, GGML_PREC_F32);
      attended = ggml_reshape_2d(c, attended, kWidth, tokens);
      text = update(block.text, text, ggml_view_2d(c, attended, kWidth, text_tokens, attended->nb[1], 0), text_six);
      image = update(block.image, image,
                     ggml_view_2d(c, attended, kWidth, image_tokens, attended->nb[1], text_tokens * attended->nb[1]), image_six);
      ends.insert(ends.end(), {text, image});
    }

    auto* hidden = ggml_concat(c, text, image, 1);
    const FluxImage3Segment segment{tokens, part(single_mod, 0), gain(part(single_mod, 1))};
    for (const auto& block : w.singles)
      hidden = flux_image_3_fused_block(c, hidden, {&segment, 1}, part(single_mod, 2), in.positions, block, w.product);

    return rows(hidden, text_tokens, noise_tokens);
  };
  auto* output = in.rope ? fused_blocks() : plain_blocks();
  velocity = ggml_mul_mat(c, w.final_projection, modulate(c, output, part(final_mod, 0), gain(part(final_mod, 1))));
  return ggml_add(c, in.noise, ggml_mul(c, velocity, in.delta));
}

// Metal reads a matmul's activations at the width they have, and with packed weights most of a matmul's time is that
// read, so it gets them at the weights' width, as z_image.cc does. A single vector (the timestep's) keeps FP32, as
// does a product Metal has no kernel for at that width (packed weights take F16 activations for many rows only).
void narrow_matmul_inputs(ggml_backend_t backend, ggml_context* c, ggml_tensor* output) {
  auto* graph = ggml_new_graph_custom(c, 16384, false);
  ggml_build_forward_expand(graph, output);
  for (int i = 0; i < ggml_graph_n_nodes(graph); ++i) {
    auto* node = ggml_graph_node(graph, i);
    if (node->op != GGML_OP_MUL_MAT) continue;
    const auto* weight = node->src[0]->view_src ? node->src[0]->view_src : node->src[0];
    auto* input = node->src[1];
    if (weight->op != GGML_OP_NONE || weight->type == GGML_TYPE_F32 || input->type != GGML_TYPE_F32 || input->ne[1] == 1)
      continue;
    node->src[1] = ggml_cast(c, input, weight->type == GGML_TYPE_BF16 ? GGML_TYPE_BF16 : GGML_TYPE_F16);
    if (!ggml_backend_supports_op(backend, node)) node->src[1] = input;
  }
}

// What a graph may do when the card is short: move denoiser blocks to system memory (lent_blocks.h).
struct Room {
  LentBlocks* lent = nullptr;  // none: never
  size_t budget = 0;           // --offload SIZE in bytes: what this model may take on the card; 0: whatever it finds
  size_t fixed = 0;            // under a budget: the weights that stay on the card, and what CUDA takes for itself
  bool warned = false;         // the budget is too small for a graph

  // Runs `work`, which takes memory of its own and fails with "allocation failed", lending until it has it.
  template <class Work>
  auto with(const Work& work) const {
    for (;;) {
      try {
        return work();
      } catch (const std::runtime_error& error) {
        if (!lent || std::string_view(error.what()).find("allocation failed") == std::string_view::npos ||
            (!lent->free_places() && !lent->lend()))
          throw;
      }
    }
  }
};

// Allocates and runs one graph whose inputs live in `data`. blocks: it reads the weights of the denoiser's blocks.
class Graph {
 public:
  Graph(ggml_context* operations, ggml_context* data, ggml_tensor* output, ggml_backend* backend, GpuScratch& scratch,
        Room& room, ggml_cgraph* graph = nullptr, bool float16_sums = false, bool blocks = false)
      : backend_(backend), scratch_(scratch), room_(room), blocks_(blocks),
        graph_(graph ? graph : ggml_new_graph_custom(operations, 8192, false)),
        inputs_(nullptr, &ggml_backend_buffer_free),
        workspace_(nullptr, &ggml_gallocr_free) {
    ggml_set_output(output);
    ggml_build_forward_expand(graph_, output);
    const bool gpu = !is_cpu_backend(backend);
    const bool radeon = is_rocm(ggml_backend_get_device(backend));
    for (int i = 0; i < ggml_graph_n_nodes(graph_); ++i) {
      auto* node = ggml_graph_node(graph_, i);
      if (node->op == GGML_OP_MUL_MAT) {
        // BF16 and F16 weights run on 16-bit tensor cores like the publisher's 16-bit pipelines (ggml's default for
        // F16); everything else computes in FP32.
        const auto* weight = node->src[0];
        const bool stored = gpu && (weight->view_src ? weight->view_src : weight)->op == GGML_OP_NONE;  // or rows of one
        // The VAE's attention asks for BF16 products of its activations itself.
        const bool asked = !stored && ggml_prec_get_acc(node) == GGML_PREC_BF16 && node->src[1]->type == GGML_TYPE_BF16;
        if (!asked && !(stored && weight->type == GGML_TYPE_F16))
          ggml_prec_set_acc(node, stored && weight->type == GGML_TYPE_BF16 ? GGML_PREC_BF16 : GGML_PREC_F32);
        // ggml-hip runs an F16 matrix on RDNA3's matrix units only when the graph asks for F16 activations, which CUDA
        // gives them by default (tools/image_ggml_hip_wmma.patch). Without the request rocBLAS multiplies them, also in F16:
        // slower there, and with F16 results, where the matrix units sum in FP32. On RDNA4 the request still ends in rocBLAS,
        // with FP32 sums either way, through another call; not measured there.
        if (radeon && stored && weight->type == GGML_TYPE_F16) ggml_prec_set_src(node, GGML_PREC_F16, 1);
      }
      // Attention only: on an L4 the F16-sum matmul kernel was slower than cuBLAS, with FP32 rows and with BF16 rows
      // (48 against 63 TFLOPS on the block matrices, 1024 px 3.66 s against 3.20 s).
      if (float16_sums && node->op == GGML_OP_FLASH_ATTN_EXT) allow_float16_sums(node);
    }
    if (room_.lent && room_.budget) hold_budget(data);
    for (;;) {
      const char* failed = allocate(data);
      if (!failed) return;
      // the places of the lent blocks may be all that a graph without them needs
      if (!room_.lent || (!(!blocks_ && room_.lent->free_places()) && !room_.lent->lend())) throw std::runtime_error(failed);
    }
  }

  void compute() const {
    const bool ok = blocks_ && room_.lent && room_.lent->lent() ? room_.lent->compute(graph_)
                                                                : ggml_backend_graph_compute(backend_, graph_) == GGML_STATUS_SUCCESS;
    if (!ok) throw std::runtime_error("FLUX.2 graph execution failed");
    scratch_.ran(graph_);
  }

 private:
  // Moves blocks until this graph fits in the budget beside them.
  void hold_budget(ggml_context* data) {
    const std::unique_ptr<ggml_gallocr, decltype(&ggml_gallocr_free)> sizer(
        ggml_gallocr_new(ggml_backend_get_default_buffer_type(backend_)), &ggml_gallocr_free);
    size_t workspace = 0;
    ggml_gallocr_reserve_n_size(sizer.get(), graph_, nullptr, nullptr, &workspace);
    const size_t need = room_.fixed + workspace + scratch_.bytes(graph_) +
                        ggml_backend_alloc_ctx_tensors_from_buft_size(data, ggml_backend_get_default_buffer_type(backend_));
    room_.lent->hold(room_.budget > need ? room_.budget - need : 0, blocks_);
    const size_t takes = need + room_.lent->held(room_.lent->on_card(), blocks_ ? room_.lent->lent() : 0);
    if (takes > room_.budget && !room_.warned) {
      room_.warned = true;
      std::fprintf(stderr, "note: --offload %zuMiB is less than this request needs: it takes about %zu MiB of GPU memory\n",
                   room_.budget >> 20, takes >> 20);
    }
  }

  // Null, or the error of what the card has no memory for. A later call goes on from there.
  const char* allocate(ggml_context* data) {
    const char* buffers = "FLUX.2 graph buffer allocation failed (the image or the references are too large for this device)";
    if (blocks_ && room_.lent && !room_.lent->reserve_places()) return buffers;
    if (!inputs_) inputs_.reset(ggml_backend_alloc_ctx_tensors(data, backend_));
    if (!inputs_) return buffers;
    if (!workspace_) {
      workspace_.reset(ggml_gallocr_new(ggml_backend_get_default_buffer_type(backend_)));
      if (!workspace_ || !ggml_gallocr_alloc_graph(workspace_.get(), graph_)) {
        workspace_.reset();
        return buffers;
      }
    }
    return scratch_.fits(graph_) ? nullptr : "FLUX.2 graph scratch allocation failed";
  }

  ggml_backend* backend_;
  GpuScratch& scratch_;
  Room& room_;
  bool blocks_;
  ggml_cgraph* graph_;
  Buffer inputs_;
  std::unique_ptr<ggml_gallocr, decltype(&ggml_gallocr_free)> workspace_;
};

FluxImage3TextShape text_shape(const std::vector<int>& layers, bool fused,
                               const decltype(Flux2KleinOptions::tokenizer)& tokenizer) {
  if (layers.size() != 3) throw std::invalid_argument("FLUX.2 Klein conditions on exactly three text layers");
  return {layers, 1000000.0f, false, 512, 512, "model.", "<|im_start|>assistant\n<think>\n\n</think>\n\n", true, fused, true,
          tokenizer.valid() ? tokenizer.get() : nullptr};
}

// VAE statistics of the 128 patched channels (publisher: the VAE's bn layer).
std::array<float, kChannels> channel_stats(const MiniMaxH3Weights& weights, const std::string& name) {
  const auto& source = weights.at(name);
  std::array<float, kChannels> values{};
  if (source.type == GGML_TYPE_F32 && source.bytes == sizeof(values)) {
    std::memcpy(values.data(), source.data, sizeof(values));
  } else if (source.type == GGML_TYPE_BF16 && source.bytes == kChannels * sizeof(ggml_bf16_t)) {
    std::array<ggml_bf16_t, kChannels> encoded;
    std::memcpy(encoded.data(), source.data, sizeof(encoded));
    ggml_bf16_to_fp32_row(encoded.data(), values.data(), values.size());
  } else {
    throw std::runtime_error("unexpected FLUX.2 VAE normalisation weights");
  }
  return values;
}

// MM_FLUX_PHASES=1 prints each request's phase times to stderr.
class Phases {
 public:
  void lap(const char* phase) {
    static const bool enabled = std::getenv("MM_FLUX_PHASES") != nullptr;
    const auto now = std::chrono::steady_clock::now();
    if (enabled) std::fprintf(stderr, "flux2 phase %s %.1f ms\n", phase, std::chrono::duration<double, std::milli>(now - mark_).count());
    mark_ = now;
  }

 private:
  std::chrono::steady_clock::time_point mark_ = std::chrono::steady_clock::now();
};

}  // namespace

std::vector<float> flux2_klein_sigmas(std::span<const float> custom, int steps, int64_t image_tokens) {
  std::vector<float> sigmas(custom.begin(), custom.end());
  if (!custom.empty()) steps = int(custom.size());
  if (steps < 1) throw std::invalid_argument("FLUX.2 needs at least one step");
  // np.linspace(1.0, 1 / steps, steps)
  for (int i = 0; custom.empty() && i < steps; ++i)
    sigmas.push_back(float(steps == 1 ? 1.0 : 1.0 + i * ((1.0 / steps - 1.0) / (steps - 1))));
  // Publisher compute_empirical_mu, then the exponential time shift.
  const double high = 0.00016927 * image_tokens + 0.45666666, low = 8.73809524e-05 * image_tokens + 1.89833333;
  const double slope = (high - low) / 190.0;
  const float shift = float(std::exp(image_tokens > 4300 ? high : slope * steps + (high - 200.0 * slope)));
  for (auto& sigma : sigmas) sigma = shift / (shift + (1.0f / sigma - 1.0f));
  sigmas.push_back(0.0f);
  return sigmas;
}

bool flux2_klein_reference_size_ok(int width, int height) {
  return width >= 64 && height >= 64 && std::max(width, height) <= 8 * std::min(width, height);
}

QwenImage21Extent flux2_klein_default_size(QwenImage21Extent reference) {
  const int longer = std::max(reference.width, reference.height);
  if (longer <= 2048) return reference;
  const auto fit = [&](int side) { return int(int64_t(side) * 2048 / longer) / 16 * 16; };
  return {fit(reference.width), fit(reference.height)};
}

QwenImage21Reference flux2_klein_reference(const QwenImage21Reference& image, bool stretch) {
  auto [width, height] = image.extent;
  if (!flux2_klein_reference_size_ok(width, height) || image.rgba.size() != size_t(width) * height * 4)
    throw std::invalid_argument(kFlux2KleinReferenceRule);
  QwenImage21Reference resized = image;
  constexpr int64_t kArea = 1024 * 1024;
  if (int64_t(width) * height > kArea) {
    const double scale = std::sqrt(double(kArea) / (double(width) * height));
    const QwenImage21Extent target{int(width * scale), int(height * scale)};
    resized = {target, qwen_image_21_resize_rgba(image, target)};
    width = target.width, height = target.height;
  }
  const int cropped_width = width / 16 * 16, cropped_height = height / 16 * 16;
  if (cropped_width == width && cropped_height == height) return resized;
  if (stretch) return {{cropped_width, cropped_height}, qwen_image_21_resize_rgba(resized, {cropped_width, cropped_height})};
  const int left = (width - cropped_width) / 2, top = (height - cropped_height) / 2;
  QwenImage21Reference result{{cropped_width, cropped_height}, {}};
  result.rgba.reserve(size_t(cropped_width) * cropped_height * 4);
  for (int y = 0; y < cropped_height; ++y) {
    const auto row = resized.rgba.begin() + (size_t(top + y) * width + left) * 4;
    result.rgba.insert(result.rgba.end(), row, row + size_t(cropped_width) * 4);
  }
  return result;
}

Flux2KleinRepaint flux2_klein_repaint(const QwenImage21Reference& picture, QwenImage21Extent reference,
                                      const QwenImage21Reference& mask, int width, int height) {
  if (mask.extent.width != picture.extent.width || mask.extent.height != picture.extent.height ||
      mask.rgba.size() != size_t(mask.extent.width) * mask.extent.height * 4)
    throw std::invalid_argument("FLUX.2 inpainting needs a mask of the picture's size");
  Flux2KleinRepaint result;
  if (reference.width == width && reference.height == height) {
    const auto whole = qwen_image_21_resize_rgba(mask, reference);
    result.mask.resize(size_t(width) * height);
    for (size_t i = 0; i < result.mask.size(); ++i) result.mask[i] = whole[i * 4] >= 128 ? 255 : 0;
  } else {
    const auto rgb = repaint_fitted(picture, width, height);
    result.picture = {{width, height}, std::vector<uint8_t>(size_t(width) * height * 4, 255)};
    for (size_t i = 0; i < size_t(width) * height; ++i) std::copy_n(&rgb[i * 3], 3, &result.picture.rgba[i * 4]);
    result.mask = repaint_fitted_mask(mask, width, height);
  }
  return result;
}

struct Flux2Klein::Model {
  Model(const std::filesystem::path& diffusion, const std::filesystem::path& text_path, const std::filesystem::path& vae_path,
        ggml_backend* device, ggml_backend* text_device, const Flux2KleinOptions& options)
      : backend(device),
        text_backend(text_device),
        lendable(options.lend_blocks && LentBlocks::supported(device)),
        loading(std::async(std::launch::async, [&] {
          const size_t after = bytes_of(vae_path);  // loads once this has its memory
          const size_t budget = options.budget_bytes, other = after + kCudaRoom;
          return Checkpoint(diffusion, device, lendable, budget ? budget - std::min(budget, other) : SIZE_MAX,
                            after + (size_t(256) << 20));
        })),
        text(text_path, text_device, options.text_float32, options.stream_text ? device : nullptr, false,
             options.pin_text_weights, false, false,
             text_shape(options.text_layers, options.fused_kernels && has_dit_ops(text_device), options.tokenizer)),
        denoiser(loading.get()), vae(vae_path, device, options.direct_vae_decode, options.direct_vae_encode, options.fused_kernels && has_dit_ops(device)),
        scratch(device),
        float16_sums(options.float16_sums && has_fast_f16_sums(device)),
        bfloat16_conditioning(denoiser.time_in->type == GGML_TYPE_BF16 && flux_image_3_bfloat_conditioning_supported(device)),
        // FP32 weights keep FP32 activations, on the plain ops.
        fused_kernels(options.fused_kernels && denoiser.singles.front().fused_in->type != GGML_TYPE_F32 &&
                      has_dit_ops(device)) {
    const ggml_type matrices = denoiser.singles.front().fused_in->type;
    if (matrices == GGML_TYPE_F8_E4M3 && !(fused_kernels && has_fp8_ops(device)))
      throw std::runtime_error("FLUX.2 FP8 weights need fused_kernels on an NVIDIA GPU with FP8 tensor cores (Ada or newer)");
    if (matrices == GGML_TYPE_NVFP4 && !fused_kernels)
      throw std::runtime_error("FLUX.2 NVFP4 weights need fused_kernels on an NVIDIA GPU");
    const MiniMaxH3Weights stats(vae_path);
    mean = channel_stats(stats, "bn.running_mean");
    deviation = channel_stats(stats, "bn.running_var");
    for (auto& value : deviation) value = std::sqrt(value + 1e-4f);
    if (!lendable) return;
    lender = std::make_unique<LentBlocks>(backend, denoiser.lend_source(backend), options.told);
    room = {lender.get(), options.budget_bytes,
            ggml_backend_buffer_get_size(denoiser.buffer.get()) + bytes_of(vae_path) + kCudaRoom};
    if (denoiser.blocks_buffer) return;
    // The blocks have no memory yet. Load them one by one: those the card or the budget has no room for wait outside.
    lender->hold(room.budget ? room.budget - std::min(room.budget, room.fixed) : SIZE_MAX, false);
    if (!lender->lent()) lender->lend();
  }

  FluxImage3Prompt encode_text(std::string_view prompt, const std::function<void()>& check_cancel, size_t max_tokens) {
    if (room.lent && room.budget)
      room.lent->hold(room.budget - std::min(room.budget, room.fixed + kTextRoom), false);
    return room.with([&] { return text.encode(prompt, check_cancel, max_tokens); });
  }

  // The VAE's planar [2w, 2h, channels] latent <-> normalised 128-channel tokens (2x2 patches).
  std::vector<float> layout(std::span<const float> source, size_t width, size_t height, bool pack) const {
    std::vector<float> output(width * height * kChannels);
    const auto stride = 2 * width;
    for (size_t y = 0; y < height; ++y)
      for (size_t x = 0; x < width; ++x)
        for (size_t c = 0; c < kChannels; ++c) {
          const size_t packed = (y * width + x) * kChannels + c;
          const size_t planar = (c / 4 * 2 * height + 2 * y + c / 2 % 2) * stride + 2 * x + c % 2;
          if (pack) output[packed] = (source[planar] - mean[c]) / deviation[c];
          else output[planar] = source[packed] * deviation[c] + mean[c];
        }
    return output;
  }

  std::vector<float> encode_reference(const QwenImage21Reference& image) const {
    const auto [width, height] = image.extent;
    const size_t pixels = size_t(width) * height;
    auto data = context(1 << 20);
    auto operations = context(16 << 20);
    auto* source = ggml_new_tensor_3d(data.get(), GGML_TYPE_F32, width, height, 3);
    auto* graph = ggml_new_graph_custom(operations.get(), 8192, false);
    auto* posterior = vae.encode(operations.get(), source, graph);
    Graph execution(operations.get(), data.get(), posterior, backend, scratch, room, graph);
    std::vector<float> input(pixels * 3);
    for (size_t i = 0; i < pixels; ++i)
      for (size_t c = 0; c < 3; ++c) input[c * pixels + i] = image.rgba[4 * i + c] / 127.5f - 1.0f;
    set(source, input.data());
    execution.compute();
    // The first 32 of the 64 posterior channels are its mean.
    return layout(read(posterior, pixels / 64 * kLatent), width / 16, height / 16, true);
  }

  std::vector<float> project_text(std::span<const float> hidden_states) const {
    auto data = context(1 << 20);
    auto operations = context(1 << 20);
    const int64_t tokens = int64_t(hidden_states.size()) / kTextChannels;
    auto* input = ggml_new_tensor_2d(data.get(), GGML_TYPE_F32, kTextChannels, tokens);
    auto* output = ggml_mul_mat(operations.get(), denoiser.text_in, input);
    Graph execution(operations.get(), data.get(), output, backend, scratch, room);
    set(input, hidden_states.data());
    execution.compute();
    return read(output, size_t(tokens * kWidth));
  }

  // With a `picture` (tokens like the noise) it is repainted where `weights`, one per token, say: the steps start from
  // the picture with the noise of step `first`, and after each step the rest follows the picture at that noise level.
  std::vector<float> sample(std::span<const float> text, std::span<const float> noise, std::span<const float> references,
                            const std::array<std::vector<int32_t>, 4>& positions, std::span<const float> sigmas, size_t first,
                            std::span<const float> picture, std::span<const float> weights, QwenImage21Extent extent,
                            const Flux2KleinRequest& request, const std::function<void()>& check_cancel) const {
    auto data = context(1 << 20);
    auto operations = context(8 << 20);
    const int64_t noise_tokens = int64_t(noise.size()) / kChannels, reference_tokens = int64_t(references.size()) / kChannels;
    const int64_t tokens = int64_t(positions[0].size());
    Inputs in{};
    in.noise = ggml_new_tensor_2d(data.get(), GGML_TYPE_F32, kChannels, noise_tokens);
    if (reference_tokens) in.references = ggml_new_tensor_2d(data.get(), GGML_TYPE_F32, kChannels, reference_tokens);
    in.text = ggml_new_tensor_2d(data.get(), GGML_TYPE_F32, kWidth, int64_t(text.size()) / kWidth);
    in.time = ggml_new_tensor_2d(data.get(), GGML_TYPE_F32, kTime, 1);
    in.delta = ggml_new_tensor_1d(data.get(), GGML_TYPE_F32, 1);
    in.positions.axes[0] = ggml_new_tensor_1d(data.get(), GGML_TYPE_I32, 4 * tokens);
    in.positions.factors = ggml_new_tensor_1d(data.get(), GGML_TYPE_F32, kHeadWidth / 2);
    if (fused_kernels) in.rope = ggml_new_tensor_2d(data.get(), GGML_TYPE_F32, kHeadWidth, tokens);
    std::vector<ggml_tensor*> ends;
    ggml_tensor* velocity = nullptr;
    auto* next = denoise_step(operations.get(), denoiser, in, bfloat16_conditioning, ends, velocity);
    if (request.preview) ggml_set_output(velocity);
    if (is_metal(backend)) narrow_matmul_inputs(backend, operations.get(), next);
    if (lender && !room.budget && lender->lent()) {  // bring back what a graph of this size did not need
      lender->free_places();
      auto& before = lent_for[tokens];
      const size_t card = lender->room();
      // Another program may have given memory back since: then start again with every block on the card.
      if (before.card && card >= before.card + lender->block_bytes()) before.blocks = 0;
      before.card = card;
      lender->restore(before.blocks);
    }
    auto* graph = ggml_new_graph_custom(operations.get(), 8192, false);
    if (lender)
      for (auto* end : ends) ggml_build_forward_expand(graph, end);
    Graph execution(operations.get(), data.get(), next, backend, scratch, room, graph, float16_sums, true);
    if (lender) lent_for[tokens].blocks = lender->lent();
    const auto rounded = [&](float value) { return bfloat16_conditioning ? to_bfloat16(value) : value; };
    const auto picture_at = [&](size_t i, float sigma) { return rounded(sigma * noise[i] + (1.0f - sigma) * picture[i]); };
    std::vector<float> current(noise.begin(), noise.end());
    if (!picture.empty())
      for (size_t i = 0; i < current.size(); ++i) current[i] = picture_at(i, sigmas[first]);
    set(in.noise, current.data());
    if (in.references) set(in.references, references.data());
    set(in.text, text.data());
    for (size_t axis = 0; axis < 4; ++axis)
      ggml_backend_tensor_set(in.positions.axes[0], positions[axis].data(), axis * tokens * sizeof(int32_t),
                              tokens * sizeof(int32_t));
    // ggml turns pair p by position * 10000^(-p / 64) / factor[p]; each axis runs 2000^(-k / 16) over its 16 pairs.
    std::array<float, kHeadWidth / 2> factors;
    for (int p = 0; p < int(factors.size()); ++p)
      factors[p] = float(std::pow(kGgmlRopeBase, -p / 64.0) / std::pow(kRopeTheta, -(p % 16) / 16.0));
    set(in.positions.factors, factors.data());
    if (in.rope) set(in.rope, rope_table(positions).data());
    if (request.step_done) request.step_done(0, int(sigmas.size() - 1 - first));
    for (size_t step = first; step + 1 < sigmas.size(); ++step) {
      if (check_cancel) check_cancel();
      const auto embedding = time_embedding(sigmas[step]);
      const float size = sigmas[step + 1] - sigmas[step];
      set(in.time, embedding.data());
      set(in.delta, &size);
      execution.compute();
      if (request.preview) {
        if (check_cancel) check_cancel();
        // Project this step to zero noise, leaving the next step's input on the device untouched.
        auto clean = read(next, noise.size());
        const auto toward = read(velocity, noise.size());
        for (size_t i = 0; i < clean.size(); ++i) clean[i] -= sigmas[step + 1] * toward[i];
        request.preview(layout(clean, extent.width / 2, extent.height / 2, false), extent);
      }
      if (request.step_done) request.step_done(int(step + 1 - first), int(sigmas.size() - 1 - first));
      const bool last = step + 2 == sigmas.size();
      if (picture.empty()) {
        if (!last) ggml_backend_tensor_copy(next, in.noise);
        continue;
      }
      current = read(next, noise.size());
      for (size_t i = 0; i < current.size(); ++i) {
        const float weight = weights[i / kChannels];
        current[i] = rounded((1.0f - weight) * picture_at(i, sigmas[step + 1]) + weight * current[i]);
      }
      if (!last) set(in.noise, current.data());
    }
    return picture.empty() ? read(next, noise.size()) : current;
  }

  // The publisher's BF16 run rounds the time before and after scaling it, then its embedding.
  std::array<float, kTime> time_embedding(float sigma) const {
    if (!bfloat16_conditioning) return qwen_image_21_timestep(sigma);
    const float time = to_bfloat16(to_bfloat16(to_bfloat16(sigma * 1000.0f) / 1000.0f) * 1000.0f);
    auto values = qwen_image_21_timestep(time / 1000.0f);
    std::transform(values.begin(), values.end(), values.begin(), to_bfloat16);
    return values;
  }

  std::vector<uint8_t> decode(std::span<const float> tokens, int width, int height) const {
    auto data = context(1 << 20);
    auto operations = context(16 << 20);
    auto* input = ggml_new_tensor_3d(data.get(), GGML_TYPE_F32, width / 8, height / 8, kLatent);
    auto* graph = ggml_new_graph_custom(operations.get(), 8192, false);
    auto* image = vae.decode(operations.get(), input, graph);
    Graph execution(operations.get(), data.get(), image, backend, scratch, room, graph);
    const auto unpacked = layout(tokens, width / 16, height / 16, false);
    set(input, unpacked.data());
    execution.compute();
    const size_t pixels = size_t(width) * height;
    const auto planar = read(image, pixels * 3);
    std::vector<uint8_t> rgb(pixels * 3);
    for (size_t i = 0; i < pixels; ++i)
      for (size_t c = 0; c < 3; ++c)
        rgb[3 * i + c] = uint8_t(std::nearbyint(std::clamp(planar[c * pixels + i] * 0.5f + 0.5f, 0.0f, 1.0f) * 255.0f));
    return rgb;
  }

  ggml_backend* backend;
  ggml_backend* text_backend;
  bool lendable;  // the denoiser's blocks may wait in system memory
  std::future<Checkpoint> loading;  // the denoiser loads beside the text encoder: both mostly wait for disk and PCIe
  FluxImage3Text text;
  Checkpoint denoiser;
  FluxImage3Vae vae;
  mutable GpuScratch scratch;  // one request runs at a time
  std::unique_ptr<LentBlocks> lender;
  mutable Room room;
  struct Lent {
    size_t blocks = 0, card = 0;  // what a denoiser graph of this size borrowed, and LentBlocks::room() then
  };
  mutable std::unordered_map<int64_t, Lent> lent_for;  // by the tokens of the graph
  bool float16_sums;
  bool bfloat16_conditioning;
  bool fused_kernels;
  std::array<float, kChannels> mean, deviation;
};

Flux2Klein::Flux2Klein(const std::filesystem::path& diffusion, const std::filesystem::path& text,
                       const std::filesystem::path& vae, ggml_backend* backend, ggml_backend* text_backend,
                       Flux2KleinOptions options)
    : model_(std::make_unique<Model>(diffusion, text, vae, backend, text_backend, options)) {}

Flux2Klein::~Flux2Klein() = default;

Flux2KleinOutput Flux2Klein::generate(const Flux2KleinRequest& request, const std::function<void()>& check_cancel) const {
  if (request.preview && (request.mask || !request.references.empty()))
    throw std::invalid_argument("FLUX.2 previews require text to image without reference pictures");
  const int steps = request.sigmas.empty() ? request.steps : int(request.sigmas.size());
  if (steps < 1 || steps > 100 || request.references.size() > 10 || request.max_sequence_length < 1 ||
      request.max_sequence_length > 4096 ||
      !std::all_of(request.sigmas.begin(), request.sigmas.end(), [](float s) { return s > 0.0f && s <= 1.0f; }))
    throw std::invalid_argument("invalid FLUX.2 steps, sigmas, sequence length or reference count");
  std::vector<QwenImage21Reference> references;
  for (const auto& image : request.references)  // an inpainting's picture, the first, is stretched as the publisher does
    references.push_back(flux2_klein_reference(image, request.mask && references.empty()));
  const auto derived = references.empty() ? QwenImage21Extent{1024, 1024} : flux2_klein_default_size(references[0].extent);
  const int width = request.width ? request.width : derived.width;
  const int height = request.height ? request.height : derived.height;
  const auto valid = [](int side) { return side >= 64 && side <= 2048 && side % 16 == 0; };
  if (!valid(width) || !valid(height))
    throw std::invalid_argument("FLUX.2 image sides must be from 64 to 2048 and divisible by 16");
  if (request.mask && (references.empty() || request.mask->extent.width != request.references[0].extent.width ||
                       request.mask->extent.height != request.references[0].extent.height ||
                       !(request.strength >= 0.0f && request.strength <= 1.0f)))
    throw std::invalid_argument("FLUX.2 inpainting needs a picture, a mask of its size and a strength from 0 to 1");
  const size_t first = request.mask ? size_t(repaint_first_step(steps, request.strength)) : 0;
  if (first >= size_t(steps)) throw std::invalid_argument("FLUX.2 strength leaves no denoising step");

  const size_t noise_count = size_t(width / 16) * (height / 16) * kChannels;
  if (!request.noise.empty() && request.noise.size() != noise_count)
    throw std::invalid_argument("wrong FLUX.2 noise dimensions");
  // Drawn beside the text and reference encoders: about 11 ms at 1024 that the GPU would wait for.
  auto noise = std::async(std::launch::async, [&] {
    if (!request.noise.empty()) return std::vector<float>(request.noise.begin(), request.noise.end());
    std::mt19937_64 random(request.seed);
    vc::NormalDistribution normal;
    std::vector<float> drawn(noise_count);
    for (auto& value : drawn) value = to_bfloat16(normal(random));
    return drawn;
  });

  const GraphCancellation cancel_graphs({model_->backend, model_->text_backend}, check_cancel);
  Phases phases;
  std::array<std::vector<int32_t>, 4> positions;  // T, H, W, L of the text, then the noise, then each reference
  const auto push = [&](int t, int y, int x, int index) {
    positions[0].push_back(t);
    positions[1].push_back(y);
    positions[2].push_back(x);
    positions[3].push_back(index);
  };
  const auto prompt = model_->encode_text(request.prompt, check_cancel, size_t(request.max_sequence_length));
  for (size_t i = 0; i < prompt.token_ids.size(); ++i) push(0, 0, 0, int(i));
  phases.lap("text");
  for (int y = 0; y < height / 16; ++y)
    for (int x = 0; x < width / 16; ++x) push(0, y, x, 0);
  std::vector<float> conditioning;
  for (size_t i = 0; i < references.size(); ++i) {
    if (check_cancel) check_cancel();
    const auto tokens = model_->encode_reference(references[i]);
    conditioning.insert(conditioning.end(), tokens.begin(), tokens.end());
    for (int y = 0; y < references[i].extent.height / 16; ++y)
      for (int x = 0; x < references[i].extent.width / 16; ++x) push(10 + 10 * int(i), y, x, 0);
  }
  phases.lap("references");
  // Inpainting: the latent of the picture and a weight per token, the mask sampled at each 16 x 16 block's centre as the
  // publisher's bilinear interpolation does.
  std::vector<float> picture, weights;
  if (request.mask) {
    const auto repaint = flux2_klein_repaint(request.references[0], references[0].extent, *request.mask, width, height);
    if (repaint.picture.rgba.empty())
      picture.assign(conditioning.begin(), conditioning.begin() + std::ptrdiff_t(noise_count));
    else
      picture = model_->encode_reference(repaint.picture);
    const auto& pixels = repaint.mask;
    for (int y = 0; y < height / 16; ++y)
      for (int x = 0; x < width / 16; ++x) {
        const size_t at = size_t(y * 16 + 7) * width + x * 16 + 7;
        weights.push_back(float(pixels[at] + pixels[at + 1] + pixels[at + width] + pixels[at + width + 1]) / (4 * 255.0f));
      }
  }
  const auto sigmas = flux2_klein_sigmas(request.sigmas, steps, int64_t(noise_count) / kChannels);
  auto latents = model_->sample(model_->project_text(prompt.hidden_states), noise.get(), conditioning, positions, sigmas, first,
                                picture, weights, {width / 8, height / 8}, request, check_cancel);
  phases.lap("denoise");
  if (check_cancel) check_cancel();
  auto rgb = model_->decode(latents, width, height);
  phases.lap("vae");
  if (model_->lender) model_->lender->trim();
  return {width, height, steps - int(first), std::move(latents), std::move(rgb)};
}

}  // namespace vc::media

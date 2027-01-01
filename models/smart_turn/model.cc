#include "model.h"

#include <array>
#include <cmath>
#include <fstream>
#include <mutex>
#include <stdexcept>
#include <string>
#include <vector>

#include "frontend.h"
#include "ggml-alloc.h"
#include "gguf.h"

namespace mm::smart_turn {
namespace {

constexpr int kDim = 384;
constexpr int kTokens = kFrames / 2;
constexpr int kHidden = 1536;
constexpr int kHeads = 6;
constexpr int kHead = kDim / kHeads;
constexpr int kLayers = 4;
constexpr int kGraphSize = 1024;
constexpr float kEpsilon = 1e-5f;

using Tensor = ggml_tensor;

struct Pair {
  Tensor* weight;
  Tensor* bias;
};

struct Layer {
  Pair attn_norm, ffn_norm;
  Pair q, k, v, out;
  Pair up, down;
};

[[noreturn]] void fail(const std::string& detail) {
  throw std::runtime_error("Smart Turn: " + detail);
}

} // namespace

struct Model::Impl {
  std::unique_ptr<ggml_context, decltype(&ggml_free)> weights{nullptr, ggml_free};
  std::unique_ptr<ggml_backend_buffer, decltype(&ggml_backend_buffer_free)> buffer{nullptr, ggml_backend_buffer_free};
  std::unique_ptr<ggml_context, decltype(&ggml_free)> context{nullptr, ggml_free};
  std::unique_ptr<ggml_backend_sched, decltype(&ggml_backend_sched_free)> scheduler{nullptr, ggml_backend_sched_free};
  ggml_cgraph* graph = nullptr;
  Tensor* input = nullptr;
  Tensor* output = nullptr;
  std::mutex mutex;

  Impl(const std::filesystem::path& path, ggml_backend_t cpu, ggml_backend_t accelerator, bool cpu_matmul) {
    if (!cpu) fail("no CPU backend");
    ggml_context* raw_weights = nullptr;
    const auto filename = path.u8string();
    const std::unique_ptr<gguf_context, decltype(&gguf_free)> pack(
        gguf_init_from_file(reinterpret_cast<const char*>(filename.c_str()), {true, &raw_weights}), gguf_free);
    weights.reset(raw_weights);
    if (!pack || !weights) fail("cannot read GGUF weights");
    const auto arch = gguf_find_key(pack.get(), "general.architecture");
    if (arch < 0 || gguf_get_kv_type(pack.get(), arch) != GGUF_TYPE_STRING
        || std::string_view(gguf_get_val_str(pack.get(), arch)) != "smart_turn") {
      fail("unexpected GGUF architecture");
    }
    const auto tensor = [&](const std::string& name, int d0, int d1 = 1, int d2 = 1) {
      Tensor* value = ggml_get_tensor(weights.get(), name.c_str());
      if (!value || value->type != GGML_TYPE_F32 || value->ne[0] != d0 || value->ne[1] != d1
          || value->ne[2] != d2 || value->ne[3] != 1) {
        fail("invalid tensor " + name);
      }
      return value;
    };
    const auto pair = [&](const std::string& stem, int din, int dout, bool has_bias = true) {
      return Pair{tensor(stem + ".weight", din, dout), has_bias ? tensor(stem + ".bias", dout) : nullptr};
    };
    const auto norm_pair = [&](const std::string& stem, int dim) {
      return Pair{tensor(stem + ".weight", dim), tensor(stem + ".bias", dim)};
    };
    std::array<Layer, kLayers> layers;
    for (int i = 0; i < kLayers; ++i) {
      const std::string prefix = "blk." + std::to_string(i) + ".";
      layers[i] = {
          norm_pair(prefix + "attn_norm", kDim), norm_pair(prefix + "ffn_norm", kDim),
          pair(prefix + "attn_q", kDim, kDim), pair(prefix + "attn_k", kDim, kDim, false),
          pair(prefix + "attn_v", kDim, kDim), pair(prefix + "attn_out", kDim, kDim),
          pair(prefix + "ffn_up", kDim, kHidden), pair(prefix + "ffn_down", kHidden, kDim),
      };
    }

    context.reset(ggml_init({kGraphSize * ggml_tensor_overhead() + ggml_graph_overhead_custom(kGraphSize, false),
                             nullptr, true}));
    if (!context) fail("cannot allocate graph metadata");
    ggml_context* ctx = context.get();
    graph = ggml_new_graph_custom(ctx, kGraphSize, false);
    input = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, kMels, kFrames);
    ggml_set_input(input);
    const auto affine = [&](Tensor* x, const Pair& weights) {
      Tensor* value = ggml_mul_mat(ctx, weights.weight, x);
      return weights.bias ? ggml_add(ctx, value, weights.bias) : value;
    };
    const auto norm = [&](Tensor* x, const Pair& weights) {
      return ggml_add(ctx, ggml_mul(ctx, ggml_norm(ctx, x, kEpsilon), weights.weight), weights.bias);
    };
    const auto conv = [&](Tensor* x, const std::string& stem, int channels, int stride) {
      Tensor* kernel = tensor(stem + ".weight", 3, channels, kDim);
      Tensor* samples = ggml_cont(ctx, ggml_transpose(ctx, x));
      Tensor* columns = ggml_im2col(ctx, kernel, samples, stride, 0, 1, 0, 1, 0, false, GGML_TYPE_F32);
      auto* matrix = ggml_reshape_2d(ctx, kernel, 3 * channels, kDim);
      return affine(columns, {matrix, tensor(stem + ".bias", kDim)});
    };

    Tensor* x = ggml_gelu_erf(ctx, conv(input, "conv1", kMels, 1));
    x = ggml_gelu_erf(ctx, conv(x, "conv2", kDim, 2));
    x = ggml_add(ctx, x, tensor("position.weight", kDim, kTokens));

    for (const auto& layer : layers) {
      Tensor* y = norm(x, layer.attn_norm);
      const auto head = [&](const Pair& weights, bool values) {
        auto* split = ggml_reshape_3d(ctx, affine(y, weights), kHead, kHeads, kTokens);
        return ggml_cont(ctx, values ? ggml_permute(ctx, split, 1, 2, 0, 3)
                                     : ggml_permute(ctx, split, 0, 2, 1, 3));
      };
      auto* q = head(layer.q, false);
      auto* k = head(layer.k, false);
      auto* v = head(layer.v, true);
      auto* scores = ggml_mul_mat(ctx, k, q);
      scores = ggml_soft_max(ctx, ggml_scale(ctx, scores, 1.0f / std::sqrt(static_cast<float>(kHead))));
      auto* attended = ggml_mul_mat(ctx, v, scores);
      attended = ggml_cont(ctx, ggml_permute(ctx, attended, 0, 2, 1, 3));
      x = ggml_add(ctx, x, affine(ggml_reshape_2d(ctx, attended, kDim, kTokens), layer.out));

      y = ggml_gelu_erf(ctx, affine(norm(x, layer.ffn_norm), layer.up));
      x = ggml_add(ctx, x, affine(y, layer.down));
    }
    x = norm(x, norm_pair("encoder_norm", kDim));
    auto* pool = ggml_tanh(ctx, affine(x, pair("pool_up", kDim, 256)));
    pool = affine(pool, pair("pool_score", 256, 1));
    // Pool over the time axis, then use the resulting weights for all channels.
    pool = ggml_soft_max(ctx, ggml_cont(ctx, ggml_transpose(ctx, pool)));
    x = ggml_mul_mat(ctx, ggml_cont(ctx, ggml_transpose(ctx, x)), pool);
    x = affine(x, pair("head_up", kDim, 256));
    x = ggml_gelu_erf(ctx, norm(x, norm_pair("head_norm", 256)));
    x = ggml_gelu_erf(ctx, affine(x, pair("head_mid", 256, 64)));
    output = ggml_sigmoid(ctx, affine(x, pair("head_out", 64, 1)));
    ggml_set_output(output);
    ggml_build_forward_expand(graph, output);

    buffer.reset(ggml_backend_alloc_ctx_tensors(weights.get(), accelerator ? accelerator : cpu));
    if (!buffer) fail("cannot allocate weight buffers");
    ggml_backend_buffer_set_usage(buffer.get(), GGML_BACKEND_BUFFER_USAGE_WEIGHTS);
    std::ifstream file(path, std::ios::binary | std::ios::ate);
    const auto length = file.tellg();
    if (length < 0) fail("cannot read GGUF tensor data");
    const auto size = static_cast<uint64_t>(length);
    const auto data_offset = gguf_get_data_offset(pack.get());
    if (data_offset > size) fail("GGUF data offset is outside the file");
    std::vector<char> bytes;
    for (int64_t i = 0; i < gguf_get_n_tensors(pack.get()); ++i) {
      Tensor* value = ggml_get_tensor(weights.get(), gguf_get_tensor_name(pack.get(), i));
      const auto at = gguf_get_tensor_offset(pack.get(), i);
      const auto n = ggml_nbytes(value);
      if (at > size - data_offset || n > size - data_offset - at) fail("GGUF tensor is outside the file");
      bytes.resize(n);
      file.seekg(data_offset + at);
      if (!file.read(bytes.data(), n)) fail("cannot read GGUF tensor data");
      ggml_backend_tensor_set(value, bytes.data(), 0, n);
    }

    ggml_backend_t backends[] = {accelerator ? accelerator : cpu, cpu};
    scheduler.reset(ggml_backend_sched_new(backends, nullptr, accelerator ? 2 : 1, kGraphSize, false, true));
    if (!scheduler) fail("cannot create classifier scheduler");
    if (accelerator && cpu_matmul) {
      auto** nodes = ggml_graph_nodes(graph);
      for (int i = 0; i < ggml_graph_n_nodes(graph); ++i) {
        if (nodes[i]->op == GGML_OP_MUL_MAT) ggml_backend_sched_set_tensor_backend(scheduler.get(), nodes[i], cpu);
      }
    }
    if (!ggml_backend_sched_alloc_graph(scheduler.get(), graph)) fail("cannot allocate classifier graph");
  }

  Result compute(const std::vector<float>& features) {
    const std::lock_guard lock(mutex);
    ggml_backend_tensor_set(input, features.data(), 0, features.size() * sizeof(float));
    if (ggml_backend_sched_graph_compute(scheduler.get(), graph) != GGML_STATUS_SUCCESS) fail("inference failed");
    float probability = 0.0f;
    ggml_backend_tensor_get(output, &probability, 0, sizeof(probability));
    if (!std::isfinite(probability)) fail("nonfinite probability");
    return {probability, probability > 0.5f};
  }
};

Model::Model(const std::filesystem::path& path, ggml_backend_t cpu, ggml_backend_t accelerator, bool cpu_matmul)
    : impl_(std::make_unique<Impl>(path, cpu, accelerator, cpu_matmul)) {}

Model::~Model() = default;

Result Model::predict(std::span<const float> mono_pcm16k) {
  return impl_->compute(log_mel(mono_pcm16k));
}

} // namespace mm::smart_turn

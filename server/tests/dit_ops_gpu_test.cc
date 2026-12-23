// The fused denoiser and text-encoder kernels of tools/ggml_cuda_dit_ops.patch against the same formulas in FP32 on the
// host. Sizes leave partly filled blocks and tiles. The VAE kernels are covered by the end-to-end checks only.
#include "dit_ops.h"

#include <ggml-alloc.h>
#include <ggml-backend.h>

#include <cmath>
#include <cstdio>
#include <random>

namespace {

using vc::media::dit_bits;
using vc::media::dit_op;
using Values = std::vector<float>;

constexpr int64_t kHead = 128, kRows = 5, kWide = 3072, kHeads = 4, kKvHeads = 2, kTokens = 201;
constexpr float kEps = 1e-6f;

struct Graph {
  ggml_context* ctx = ggml_init({size_t(1) << 20, nullptr, true});
  std::vector<std::pair<ggml_tensor*, Values>> inputs;

  // An input tensor of `type` and the FP32 values the kernel reads from it (BF16 and F16 rounding applied).
  ggml_tensor* input(ggml_type type, std::array<int64_t, 3> shape, Values& values) {
    for (float& v : values) {
      if (type == GGML_TYPE_BF16) v = ggml_bf16_to_fp32(ggml_fp32_to_bf16(v));
      if (type == GGML_TYPE_F16) v = ggml_fp16_to_fp32(ggml_fp32_to_fp16(v));
    }
    auto* tensor = ggml_new_tensor_3d(ctx, type, shape[0], shape[1], shape[2]);
    inputs.emplace_back(tensor, values);
    return tensor;
  }

  Values run(ggml_backend_t backend, ggml_tensor* output) {
    auto* graph = ggml_new_graph(ctx);
    ggml_build_forward_expand(graph, output);
    auto* buffer = ggml_backend_alloc_ctx_tensors(ctx, backend);
    for (const auto& [tensor, values] : inputs) {
      std::vector<char> packed(ggml_nbytes(tensor));
      if (tensor->type == GGML_TYPE_F32) std::memcpy(packed.data(), values.data(), packed.size());
      else ggml_quantize_chunk(tensor->type, values.data(), packed.data(), 0, 1, int64_t(values.size()), nullptr);
      ggml_backend_tensor_set(tensor, packed.data(), 0, packed.size());
    }
    auto* allocator = ggml_gallocr_new(ggml_backend_get_default_buffer_type(backend));
    Values result;
    if (ggml_gallocr_alloc_graph(allocator, graph) && ggml_backend_graph_compute(backend, graph) == GGML_STATUS_SUCCESS) {
      std::vector<char> raw(ggml_nbytes(output));
      ggml_backend_tensor_get(output, raw.data(), 0, raw.size());
      result.resize(ggml_nelements(output));
      ggml_get_type_traits(output->type)->to_float
          ? ggml_get_type_traits(output->type)->to_float(raw.data(), result.data(), int64_t(result.size()))
          : void(std::memcpy(result.data(), raw.data(), raw.size()));
    }
    ggml_gallocr_free(allocator);
    ggml_backend_buffer_free(buffer);
    ggml_free(ctx);
    return result;
  }
};

bool check(const char* name, const Values& got, const Values& want, double limit) {
  double error = 0, norm = 0;
  for (size_t i = 0; i < std::min(got.size(), want.size()); ++i) {
    error += std::pow(double(got[i]) - want[i], 2);
    norm += std::pow(double(want[i]), 2);
  }
  const double relative = std::sqrt(error / norm);
  const bool pass = got.size() == want.size() && relative <= limit;
  std::printf("%s %s: relative error %.2e\n", pass ? "PASS" : "FAIL", name, relative);
  return pass;
}

}  // namespace

int main() {
  ggml_backend_t gpu = ggml_backend_init_by_type(GGML_BACKEND_DEVICE_TYPE_GPU, nullptr);
  if (gpu) {
    Graph probe;
    Values v(kHead, 1.f);
    auto* x = probe.input(GGML_TYPE_BF16, {kHead, 1, 1}, v);
    auto* vector = probe.input(GGML_TYPE_F32, {kHead, 1, 1}, v);
    const bool supported = ggml_backend_supports_op(
        gpu, dit_op(probe.ctx, "ggml_internal_dit_modnorm", GGML_TYPE_BF16, {kHead, 1, 1}, {x, vector, vector}));
    ggml_free(probe.ctx);
    if (!supported) gpu = (ggml_backend_free(gpu), nullptr);
  }
  if (!gpu) {
    std::puts("SKIP no GPU with the fused ops");
    return 77;
  }
  std::mt19937 rng(7);
  std::normal_distribution<float> normal(0.f, 1.f);
  const auto random = [&](int64_t count) {
    Values values(count);
    for (auto& value : values) value = normal(rng);
    return values;
  };
  bool ok = true;

  for (const bool rms : {false, true}) {  // LayerNorm and modulation, or RMSNorm with a weight
    Graph g;
    Values x = random(kWide * kRows), shift = random(kWide), gain = random(kWide), want(x.size());
    std::vector<ggml_tensor*> in{g.input(GGML_TYPE_BF16, {kWide, kRows, 1}, x)};
    if (!rms) in.push_back(g.input(GGML_TYPE_F32, {kWide, 1, 1}, shift));
    in.push_back(g.input(GGML_TYPE_F32, {kWide, 1, 1}, gain));
    auto* out = dit_op(g.ctx, "ggml_internal_dit_modnorm", GGML_TYPE_BF16, {kWide, kRows, 1}, in, {dit_bits(kEps)});
    for (int64_t r = 0; r < kRows; ++r) {
      double mean = 0, square = 0;
      for (int64_t i = 0; i < kWide; ++i) mean += x[r * kWide + i], square += double(x[r * kWide + i]) * x[r * kWide + i];
      mean = rms ? 0 : mean / kWide;
      const double scale = 1 / std::sqrt(square / kWide - mean * mean + kEps);
      for (int64_t i = 0; i < kWide; ++i)
        want[r * kWide + i] = float((x[r * kWide + i] - mean) * scale * gain[i] + (rms ? 0 : shift[i]));
    }
    ok &= check(rms ? "rms norm" : "modulated norm", g.run(gpu, out), want, 5e-3);
  }

  {  // silu(first half) * second half
    Graph g;
    Values x = random(2 * kWide * kRows), want(kWide * kRows);
    auto* out = dit_op(g.ctx, "ggml_internal_dit_swiglu", GGML_TYPE_BF16, {kWide, kRows, 1},
                       {g.input(GGML_TYPE_BF16, {2 * kWide, kRows, 1}, x)});
    for (size_t i = 0; i < want.size(); ++i) {
      const float a = x[i / kWide * 2 * kWide + i % kWide], b = x[i / kWide * 2 * kWide + kWide + i % kWide];
      want[i] = a / (1 + std::exp(-a)) * b;
    }
    ok &= check("swiglu", g.run(gpu, out), want, 5e-3);
  }

  {  // x + gate * (a + b)
    Graph g;
    Values x = random(kWide * kRows), a = random(x.size()), b = random(x.size()), gate = random(kWide), want(x.size());
    const auto rows = [&](Values& v) { return g.input(GGML_TYPE_BF16, {kWide, kRows, 1}, v); };
    auto* in = rows(x);
    auto* scale = g.input(GGML_TYPE_F32, {kWide, 1, 1}, gate);
    auto* first = rows(a);
    auto* out = dit_op(g.ctx, "ggml_internal_dit_residual", GGML_TYPE_BF16, {kWide, kRows, 1}, {in, scale, first, rows(b)});
    for (size_t i = 0; i < want.size(); ++i) want[i] = x[i] + gate[i % kWide] * (a[i] + b[i]);
    ok &= check("gated residual", g.run(gpu, out), want, 5e-3);
  }

  {  // RMS norm with its weight, then the rotation by the table
    Graph g;
    Values x = random(kHead * kHeads * kTokens), weight = random(kHead), table = random(kHead * kTokens),
           want(x.size());
    auto* in = g.input(GGML_TYPE_BF16, {kHead, kHeads, kTokens}, x);
    auto* norm = g.input(GGML_TYPE_F32, {kHead, 1, 1}, weight);
    auto* out = dit_op(g.ctx, "ggml_internal_dit_qk", GGML_TYPE_F16, {kHead, kTokens, kHeads},
                       {in, norm, g.input(GGML_TYPE_F32, {kHead, kTokens, 1}, table)}, {dit_bits(kEps), 0, 1, 1});
    for (int64_t h = 0; h < kHeads; ++h)
      for (int64_t t = 0; t < kTokens; ++t) {
        const float* row = x.data() + (t * kHeads + h) * kHead;
        double square = 0;
        for (int i = 0; i < kHead; ++i) square += double(row[i]) * row[i];
        const double scale = 1 / std::sqrt(square / kHead + kEps);
        const float* angle = table.data() + t * kHead;
        float* to = want.data() + (h * kTokens + t) * kHead;
        for (int i = 0; i < kHead / 2; ++i) {
          const double a = row[i] * scale * weight[i], b = row[i + 64] * scale * weight[i + 64];
          to[i] = float(a * angle[i] - b * angle[i + 64]);
          to[i + 64] = float(b * angle[i] + a * angle[i + 64]);
        }
      }
    ok &= check("norm and rotation", g.run(gpu, out), want, 2e-3);
  }

  // grouped key heads; with causal, row r sees keys [0, min(causal, r + 1)); V in one stream or split in two
  for (const auto [causal, split] : {std::pair<int, int64_t>{0, 0}, {0, 67}, {150, 0}}) {
    Graph g;
    Values q = random(kHead * kTokens * kHeads), k = random(kHead * kTokens * kKvHeads), v = random(k.size()),
           want(q.size());
    for (auto& value : q) value *= 0.3f;  // keeps the softmax from being one-hot
    auto* query = g.input(GGML_TYPE_F16, {kHead, kTokens, kHeads}, q);
    auto* key = g.input(GGML_TYPE_F16, {kHead, kTokens, kKvHeads}, k);
    std::vector<ggml_tensor*> in{query, key};
    for (const auto [first, count] : {std::pair<int64_t, int64_t>{0, split ? split : kTokens}, {split, split ? kTokens - split : 0}}) {
      if (!count) continue;
      Values part(v.begin() + first * kKvHeads * kHead, v.begin() + (first + count) * kKvHeads * kHead);
      in.push_back(g.input(GGML_TYPE_BF16, {kHead, kKvHeads, count}, part));
      std::copy(part.begin(), part.end(), v.begin() + first * kKvHeads * kHead);
    }
    const float scale = 1 / std::sqrt(float(kHead));
    auto* out = dit_op(g.ctx, "ggml_internal_dit_attn", GGML_TYPE_BF16, {kHead * kHeads, kTokens, 1}, in, {dit_bits(scale), causal});
    for (int64_t h = 0; h < kHeads; ++h)
      for (int64_t r = 0; r < kTokens; ++r) {
        const int64_t kv = h / (kHeads / kKvHeads), keys = causal ? std::min<int64_t>(causal, r + 1) : kTokens;
        std::vector<double> logit(keys);
        double peak = -INFINITY, total = 0;
        for (int64_t t = 0; t < keys; ++t) {
          double dot = 0;
          for (int i = 0; i < kHead; ++i) dot += double(q[(h * kTokens + r) * kHead + i]) * k[(kv * kTokens + t) * kHead + i];
          peak = std::max(peak, logit[t] = dot * scale);
        }
        for (double& l : logit) total += l = std::exp(l - peak);
        for (int i = 0; i < kHead; ++i) {
          double sum = 0;
          for (int64_t t = 0; t < keys; ++t) sum += logit[t] * v[(t * kKvHeads + kv) * kHead + i];
          want[(r * kHeads + h) * kHead + i] = float(sum / total);
        }
      }
    // probabilities are BF16 in the kernel
    ok &= check(causal ? "causal attention" : split ? "two-stream attention" : "attention", g.run(gpu, out), want, 1e-2);
  }
  ggml_backend_free(gpu);
  return ok ? 0 : 1;
}

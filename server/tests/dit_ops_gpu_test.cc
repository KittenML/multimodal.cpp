// The fused denoiser and text-encoder kernels of tools/ggml_cuda_dit_ops.patch against the same formulas in FP32 on the
// host. Sizes leave partly filled blocks and tiles. Of the VAE kernels, only the upsampling convolution is checked here.
#include "dit_ops.h"

#include <ggml-alloc.h>
#include <ggml-backend.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <random>
#include <tuple>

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
      else if (tensor->type == GGML_TYPE_F8_E4M3 || tensor->type == GGML_TYPE_NVFP4) std::transform(values.begin(), values.end(), packed.begin(), [](float v) { return char(int(v)); });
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

// E4M3: the nearest of the 8-bit floats with 3 mantissa bits, saturating at 448; and its byte.
float fp8_round(float v) {
  v = std::clamp(v, -448.f, 448.f);
  if (v == 0) return v;
  const float step = std::ldexp(1.f, std::max(std::ilogb(v), -6) - 3);
  return std::nearbyint(v / step) * step;
}

int fp8_byte(float v) {
  const float a = std::fabs(v);
  const int e = a < std::ldexp(1.f, -6) ? -7 : std::ilogb(a);
  const int code = e < -6 ? int(std::ldexp(a, 9)) : (e + 7) << 3 | (int(std::ldexp(a, 3 - e)) - 8);
  return (std::signbit(v) ? 128 : 0) | code;
}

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
  ggml_backend_load_all();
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

  for (const ggml_type type : {GGML_TYPE_BF16, GGML_TYPE_F16}) {  // the two types of the publisher's activations
  std::printf("-- %s\n", ggml_type_name(type));
  // LayerNorm and modulation, RMSNorm with a weight, or RMSNorm with a weight and a shift
  for (const auto& [rms, shifted] : {std::pair{false, true}, {true, false}, {true, true}}) {
    Graph g;
    Values x = random(kWide * kRows), shift = random(kWide), gain = random(kWide), want(x.size());
    std::vector<ggml_tensor*> in{g.input(type, {kWide, kRows, 1}, x)};
    if (shifted) in.push_back(g.input(GGML_TYPE_F32, {kWide, 1, 1}, shift));
    in.push_back(g.input(GGML_TYPE_F32, {kWide, 1, 1}, gain));
    auto* out = dit_op(g.ctx, "ggml_internal_dit_modnorm", type, {kWide, kRows, 1}, in, {dit_bits(kEps), rms && shifted});
    for (int64_t r = 0; r < kRows; ++r) {
      double mean = 0, square = 0;
      for (int64_t i = 0; i < kWide; ++i) mean += x[r * kWide + i], square += double(x[r * kWide + i]) * x[r * kWide + i];
      mean = rms ? 0 : mean / kWide;
      const double scale = 1 / std::sqrt(square / kWide - mean * mean + kEps);
      for (int64_t i = 0; i < kWide; ++i)
        want[r * kWide + i] = float((x[r * kWide + i] - mean) * scale * gain[i] + (shifted ? shift[i] : 0));
    }
    ok &= check(!rms ? "modulated norm" : shifted ? "rms norm and shift" : "rms norm", g.run(gpu, out), want, 5e-3);
  }

  {  // silu(first half) * second half
    Graph g;
    Values x = random(2 * kWide * kRows), want(kWide * kRows);
    auto* out = dit_op(g.ctx, "ggml_internal_dit_swiglu", type, {kWide, kRows, 1},
                       {g.input(type, {2 * kWide, kRows, 1}, x)});
    for (size_t i = 0; i < want.size(); ++i) {
      const float a = x[i / kWide * 2 * kWide + i % kWide], b = x[i / kWide * 2 * kWide + kWide + i % kWide];
      want[i] = a / (1 + std::exp(-a)) * b;
    }
    ok &= check("swiglu", g.run(gpu, out), want, 5e-3);
  }

  {  // MOSS-Image's SiTU-GLU of the two halves
    Graph g;
    Values x = random(2 * kWide * kRows), want(kWide * kRows);
    for (auto& value : x) value *= 5;  // past the knee of both tanh limits
    auto* out = dit_op(g.ctx, "ggml_internal_dit_swiglu", type, {kWide, kRows, 1},
                       {g.input(type, {2 * kWide, kRows, 1}, x)}, {1});
    for (size_t i = 0; i < want.size(); ++i) {
      const float h = x[i / kWide * 2 * kWide + i % kWide], gate = x[i / kWide * 2 * kWide + kWide + i % kWide];
      want[i] = 4 * std::tanh(gate / 4) / (1 + std::exp(-gate)) * (25 * std::tanh(h / 25));
    }
    ok &= check("situ glu", g.run(gpu, out), want, 5e-3);
  }

  {  // x + gate * (a + b)
    Graph g;
    Values x = random(kWide * kRows), a = random(x.size()), b = random(x.size()), gate = random(kWide), want(x.size());
    const auto rows = [&](Values& v) { return g.input(type, {kWide, kRows, 1}, v); };
    auto* in = rows(x);
    auto* scale = g.input(GGML_TYPE_F32, {kWide, 1, 1}, gate);
    auto* first = rows(a);
    auto* out = dit_op(g.ctx, "ggml_internal_dit_residual", type, {kWide, kRows, 1}, {in, scale, first, rows(b)});
    for (size_t i = 0; i < want.size(); ++i) want[i] = x[i] + gate[i % kWide] * (a[i] + b[i]);
    ok &= check("gated residual", g.run(gpu, out), want, 5e-3);
  }

  {  // RMS norm with its weight, then the rotation by the table
    Graph g;
    Values x = random(kHead * kHeads * kTokens), weight = random(kHead), table = random(kHead * kTokens),
           want(x.size());
    auto* in = g.input(type, {kHead, kHeads, kTokens}, x);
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
  for (const auto& [causal, split, lazy] :
       {std::tuple<int, int64_t, int>{0, 0, 0}, {0, 67, 0}, {150, 0, 0}, {0, 0, 1}, {0, 67, 1}}) {
    if (causal && type != GGML_TYPE_BF16) continue;  // the text encoder is BF16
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
      in.push_back(g.input(type, {kHead, kKvHeads, count}, part));
      std::copy(part.begin(), part.end(), v.begin() + first * kKvHeads * kHead);
    }
    const float scale = 1 / std::sqrt(float(kHead));
    auto* out = dit_op(g.ctx, "ggml_internal_dit_attn", type, {kHead * kHeads, kTokens, 1}, in, {dit_bits(scale), causal, lazy});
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
    // probabilities are in V's 16-bit type in the kernel
    ok &= check(causal ? "causal attention" : split ? "two-stream attention" : "attention", g.run(gpu, out), want, 1e-2);
  }

  {  // a matmul that writes its weights' 16-bit type
    constexpr int64_t kIn = 480, kOut = 48, kRowsGemm = 201;
    Graph g;
    Values w = random(kIn * kOut), x = random(kIn * kRowsGemm), want(kOut * kRowsGemm);
    auto* weight = g.input(type, {kIn, kOut, 1}, w);
    auto* out = vc::media::mul_mat_16bit(g.ctx, weight, g.input(type, {kIn, kRowsGemm, 1}, x));
    for (int64_t r = 0; r < kRowsGemm; ++r)
      for (int64_t n = 0; n < kOut; ++n) {
        double sum = 0;
        for (int64_t k = 0; k < kIn; ++k) sum += double(w[n * kIn + k]) * x[r * kIn + k];
        want[r * kOut + n] = float(sum);
      }
    ok &= check("matmul", g.run(gpu, out), want, 5e-3);
  }
  }

  {  // F16 activations are held at F16's largest value instead of becoming infinite
    Graph g;
    Values x(64, 60000.f), a(64, 10000.f), gate(64, 1.f), want(64, 65504.f);
    auto* in = g.input(GGML_TYPE_F16, {64, 1, 1}, x);
    auto* scale = g.input(GGML_TYPE_F32, {64, 1, 1}, gate);
    auto* out = dit_op(g.ctx, "ggml_internal_dit_residual", GGML_TYPE_F16, {64, 1, 1}, {in, scale, g.input(GGML_TYPE_F16, {64, 1, 1}, a)});
    ok &= check("F16 saturation", g.run(gpu, out), want, 1e-6);
  }

  {  // FP8 weight and activation: scales * sum of the E4M3 products (FP8 tensor cores start with Ada)
    constexpr int64_t kIn = 480, kOut = 48, kRowsFp8 = 201;
    constexpr float kWeightScale = 0.013f, kInputScale = 0.021f;
    Graph g;
    Values w = random(kIn * kOut), x = random(kIn * kRowsFp8), bytes(w.size()), scales{kWeightScale, kInputScale},
           want(kOut * kRowsFp8);
    for (size_t i = 0; i < w.size(); ++i) {
      w[i] = fp8_round(w[i] * 90);  // some past 448 would saturate; most cover several binades
      bytes[i] = float(fp8_byte(w[i]));
    }
    auto* weight = g.input(GGML_TYPE_F8_E4M3, {kIn, kOut, 1}, bytes);
    auto* activation = g.input(GGML_TYPE_BF16, {kIn, kRowsFp8, 1}, x);
    auto* out = dit_op(g.ctx, "ggml_internal_dit_fp8_mul_mat", GGML_TYPE_BF16, {kOut, kRowsFp8, 1},
                       {weight, activation, g.input(GGML_TYPE_F32, {2, 1, 1}, scales)});
    for (int64_t r = 0; r < kRowsFp8; ++r)
      for (int64_t n = 0; n < kOut; ++n) {
        double sum = 0;
        for (int64_t k = 0; k < kIn; ++k) sum += double(w[n * kIn + k]) * fp8_round(x[r * kIn + k] / kInputScale);
        want[r * kOut + n] = float(sum * kWeightScale * kInputScale);
      }
    if (ggml_backend_supports_op(gpu, out)) ok &= check("fp8 matmul", g.run(gpu, out), want, 5e-3);
    else std::puts("SKIP fp8 matmul: no FP8 tensor cores"), ggml_free(g.ctx);
  }
  for (const int64_t rows : {1, 300}) {  // ggml's NVFP4 matmul as the denoiser calls it: the vector and matrix paths
    constexpr int64_t kIn = 192, kOut = 70, kBlock = 36;  // 64 values: four UE4M3 scales, then 32 bytes of codes
    Graph g;
    Values bytes(kIn / 64 * kBlock * kOut), x = random(kIn * rows), scale{0.0131f}, want(kOut * rows);
    for (size_t i = 0; i < bytes.size(); ++i) bytes[i] = float(i % kBlock < 4 ? 32 + rng() % 40 : rng() % 256);
    std::vector<uint8_t> packed(bytes.begin(), bytes.end());
    Values w(kIn * kOut);
    ggml_get_type_traits(GGML_TYPE_NVFP4)->to_float(packed.data(), w.data(), int64_t(w.size()));
    auto* weight = g.input(GGML_TYPE_NVFP4, {kIn, kOut, 1}, bytes);
    auto* activation = g.input(GGML_TYPE_BF16, {kIn, rows, 1}, x);
    auto* out = ggml_mul_mat_ext(g.ctx, weight, activation, g.input(GGML_TYPE_F32, {1, 1, 1}, scale), nullptr);
    for (int64_t r = 0; r < rows; ++r)
      for (int64_t n = 0; n < kOut; ++n) {
        double sum = 0;
        for (int64_t k = 0; k < kIn; ++k) sum += double(w[n * kIn + k]) * x[r * kIn + k];
        want[r * kOut + n] = float(sum * scale[0]);
      }
    ok &= check("nvfp4 matmul", g.run(gpu, out), want, 3e-2);  // ggml quantises the activations to 8 bits
  }

  // Every quantised type the denoiser can load, rebuilt as BF16 on the GPU, against ggml's CPU dequantiser.
  for (const ggml_type quant : {GGML_TYPE_Q4_0, GGML_TYPE_Q4_1, GGML_TYPE_Q5_0, GGML_TYPE_Q5_1, GGML_TYPE_Q8_0, GGML_TYPE_Q2_K,
                                GGML_TYPE_Q3_K, GGML_TYPE_Q4_K, GGML_TYPE_Q5_K, GGML_TYPE_Q6_K, GGML_TYPE_NVFP4}) {
    constexpr int64_t kIn = 768, kOut = 70;  // whole blocks of every type
    const bool nvfp4 = quant == GGML_TYPE_NVFP4;
    Graph g;
    Values stored = random(kIn * kOut), want(kIn * kOut), scale{nvfp4 ? 0.0131f : 1.f};
    std::vector<uint8_t> packed(ggml_row_size(quant, kIn) * kOut);
    if (nvfp4) {  // any bytes are a valid block: UE4M3 scales (kept small), then codes
      stored.assign(packed.size(), 0.f);
      for (size_t i = 0; i < stored.size(); ++i) stored[i] = float(packed[i] = uint8_t(i % 36 < 4 ? 32 + rng() % 40 : rng() % 256));
    } else {
      ggml_quantize_chunk(quant, stored.data(), packed.data(), 0, 1, kIn * kOut, nullptr);  // as Graph::input does
    }
    ggml_get_type_traits(quant)->to_float(packed.data(), want.data(), int64_t(want.size()));
    for (float& v : want) v = ggml_bf16_to_fp32(ggml_fp32_to_bf16(v * scale[0]));
    std::vector<ggml_tensor*> inputs{g.input(quant, {kIn, kOut, 1}, stored)};
    if (nvfp4) inputs.push_back(g.input(GGML_TYPE_F32, {1, 1, 1}, scale));
    auto* out = dit_op(g.ctx, "ggml_internal_dit_dequant", GGML_TYPE_BF16, {kIn, kOut, 1}, inputs);
    ok &= check(ggml_type_name(quant), g.run(gpu, out), want, 1e-2);
  }

  // FP8 matrices with one scale a row, rebuilt as BF16 and F16: the very bits of the codes times the scales.
  for (const ggml_type type : {GGML_TYPE_BF16, GGML_TYPE_F16}) {
    constexpr int64_t kIn = 768, kOut = 70;
    Graph g;
    Values w = random(kIn * kOut), bytes(w.size()), scales = random(kOut), want(w.size());
    for (float& v : scales) v *= 0.01f;
    for (size_t i = 0; i < w.size(); ++i) {
      w[i] = fp8_round(w[i] * 90);
      bytes[i] = float(fp8_byte(w[i]));
      const float product = w[i] * scales[i / kIn];
      want[i] = type == GGML_TYPE_F16 ? ggml_fp16_to_fp32(ggml_fp32_to_fp16(product)) : ggml_bf16_to_fp32(ggml_fp32_to_bf16(product));
    }
    auto* weight = g.input(GGML_TYPE_F8_E4M3, {kIn, kOut, 1}, bytes);
    auto* out = dit_op(g.ctx, "ggml_internal_dit_dequant", type, {kIn, kOut, 1}, {weight, g.input(GGML_TYPE_F32, {kOut, 1, 1}, scales)});
    ok &= check(type == GGML_TYPE_F16 ? "fp8 rows to f16" : "fp8 rows to bf16", g.run(gpu, out), want, 0);
  }

  {  // the four 2x2 convolutions of a map against the 3x3 convolution of the map upsampled 2x, both with a zero border
    Graph g;
    constexpr int64_t kIn = 16, kOut = 64, kW = 11, kH = 7;
    Values w = random(9 * kIn * kOut), x = random(kIn * (kW + 2) * (kH + 2)), bias = random(kOut),
           want(kOut * 4 * kW * kH);
    for (int64_t i = 0; i < int64_t(x.size()); ++i) {  // the zero border of the staged map
      const int64_t col = i / kIn % (kW + 2), row = i / kIn / (kW + 2);
      if (col == 0 || row == 0 || col == kW + 1 || row == kH + 1) x[i] = 0;
    }
    auto* weight = g.input(GGML_TYPE_BF16, {9 * kIn, kOut, 1}, w);
    auto* shaped = ggml_reshape_4d(g.ctx, weight, 3, 3, kIn, kOut);
    auto* map = g.input(GGML_TYPE_F16, {kIn, kW + 2, kH + 2}, x);
    auto* places = dit_op(g.ctx, "ggml_internal_dit_conv_weights", GGML_TYPE_F16, {4 * kIn, 4 * kOut, 1}, {shaped}, {1});
    auto* out = dit_op(g.ctx, "ggml_internal_dit_conv", GGML_TYPE_BF16, {kOut, 2 * kW, 2 * kH},
                       {places, map, g.input(GGML_TYPE_F32, {kOut, 1, 1}, bias)}, {2, 1, 0, 1});
    for (int64_t y = 0; y < 2 * kH; ++y)
      for (int64_t col = 0; col < 2 * kW; ++col)
        for (int64_t o = 0; o < kOut; ++o) {
          double sum = bias[o];
          for (int64_t dy = 0; dy < 3; ++dy)
            for (int64_t dx = 0; dx < 3; ++dx) {
              const int64_t v = y + dy - 1, u = col + dx - 1;  // in the upsampled map, zero outside it
              if (v < 0 || u < 0 || v >= 2 * kH || u >= 2 * kW) continue;
              for (int64_t c = 0; c < kIn; ++c)
                sum += double(w[((o * kIn + c) * 3 + dy) * 3 + dx]) * x[((v / 2 + 1) * (kW + 2) + u / 2 + 1) * kIn + c];
            }
          want[(y * 2 * kW + col) * kOut + o] = float(sum);
        }
    ok &= check("upsampling convolution", g.run(gpu, out), want, 5e-3);
  }
  // Marking an intermediate as an output keeps its kernel separate for the FP32 reference.
  for (const int64_t width : {4608, 4609}) {  // vector path and unaligned fallback
    Values packed = random(2 * width * kRows);
    const auto swiglu = [&](bool separate) {
      Graph g;
      auto* x = g.input(GGML_TYPE_F32, {2 * width, kRows, 1}, packed);
      auto* hidden = ggml_swiglu(g.ctx, x);
      if (separate) ggml_set_output(hidden);
      return g.run(gpu, ggml_scale_bias(g.ctx, hidden, 1.f / 64, 0.125f));
    };
    ok &= check("scaled SwiGLU", swiglu(false), swiglu(true), 0);

    Values x = random(width * kRows), w = random(width), gate = random(width), residual = random(width * kRows);
    for (const bool add : {false, true}) {
      const auto modulated = [&](bool separate) {
        Graph g;
        auto* input = g.input(GGML_TYPE_F32, {width, kRows, 1}, x);
        auto* weight = g.input(GGML_TYPE_F32, {width, 1, 1}, w);
        auto* scale = g.input(GGML_TYPE_F32, {width, 1, 1}, gate);
        auto* norm = ggml_mul(g.ctx, ggml_rms_norm(g.ctx, input, kEps), weight);
        auto* result = ggml_mul(g.ctx, norm, scale);
        if (separate) ggml_set_output(norm);
        if (add) result = ggml_add(g.ctx, g.input(GGML_TYPE_F32, {width, kRows, 1}, residual), result);
        return g.run(gpu, result);
      };
      ok &= check(add ? "modulated RMS + residual" : "modulated RMS", modulated(false), modulated(true), 0);
    }
  }
  ggml_backend_free(gpu);
  return ok ? 0 : 1;
}

// Attention over a long clip stays right, against a double-precision reference: 12 heads, values that share an offset,
// as a DiT's do.
// - 16-bit keys and values, Ampere or newer NVIDIA: GGML's own kernel adds them up in FP16 and is 0.4% off at 8,192
//   tokens, 13% at 32,760.
// - FP32 mode, NVIDIA and AMD: float32_attention keeps keys and values FP32 (GGML's kernels there round them to FP16).
//   The first head's values are all 4.001, which FP16 rounds to 4.
// Skips without such a card.
#include "dit_ops.h"
#include "fast_f16_sums.h"

#include <ggml-alloc.h>
#include <ggml-backend.h>
#include <ggml.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <random>
#include <string_view>
#include <vector>

namespace {

// The largest relative error of a head, over its first 64 queries. -1: the card cannot hold the test.
double error_of(ggml_backend* backend, int64_t d, int64_t tokens, bool fp32) {
  const int64_t heads = 12, checked = 64;
  std::mt19937 random(1);
  std::normal_distribution<float> normal(0.0f, 1.0f);
  std::vector<float> q(d * tokens * heads), k(q.size()), v(q.size());
  for (auto& x : q) x = normal(random);
  for (auto& x : k) x = normal(random);
  for (auto& x : v) x = 4.0f + normal(random);
  if (fp32) std::fill(v.begin(), v.begin() + d * tokens, 4.001f);
  std::vector<ggml_fp16_t> k16(k.size()), v16(v.size());
  if (!fp32) {
    ggml_fp32_to_fp16_row(k.data(), k16.data(), k.size());
    ggml_fp32_to_fp16_row(v.data(), v16.data(), v.size());
  }

  const auto type = fp32 ? GGML_TYPE_F32 : GGML_TYPE_F16;
  ggml_context* c = ggml_init({ggml_tensor_overhead() * 32 + ggml_graph_overhead(), nullptr, true});
  auto* query = ggml_new_tensor_3d(c, GGML_TYPE_F32, d, tokens, heads);
  auto* key = ggml_new_tensor_3d(c, type, d, tokens, heads);
  auto* value = ggml_new_tensor_3d(c, type, d, tokens, heads);
  ggml_tensor* out;  // [d, heads, tokens]
  if (fp32) {
    auto* by_key = ggml_cont(c, ggml_permute(c, value, 1, 0, 2, 3));  // [tokens, d, heads]
    out = ggml_cont(c, ggml_permute(c, vc::media::float32_attention(c, query, key, by_key), 0, 2, 1, 3));
  } else {
    out = ggml_flash_attn_ext(c, query, key, value, nullptr, 1.0f / std::sqrt(float(d)), 0.0f, 0.0f);
    vc::media::sum_attention_in_float32(backend, out);
  }
  auto* graph = ggml_new_graph(c);
  ggml_build_forward_expand(graph, out);
  auto* buffer = ggml_backend_alloc_ctx_tensors(c, backend);
  if (!buffer) return ggml_free(c), -1.0;
  ggml_backend_tensor_set(query, q.data(), 0, ggml_nbytes(query));
  ggml_backend_tensor_set(key, fp32 ? static_cast<const void*>(k.data()) : k16.data(), 0, ggml_nbytes(key));
  ggml_backend_tensor_set(value, fp32 ? static_cast<const void*>(v.data()) : v16.data(), 0, ggml_nbytes(value));
  const bool computed = ggml_backend_graph_compute(backend, graph) == GGML_STATUS_SUCCESS;
  std::vector<float> got(ggml_nelements(out));  // [d, heads, tokens]
  if (computed) ggml_backend_tensor_get(out, got.data(), 0, ggml_nbytes(out));
  ggml_backend_buffer_free(buffer);
  ggml_free(c);
  if (!computed) return 1.0;

  if (!fp32) {  // the reference reads the same rounded keys and values
    ggml_fp16_to_fp32_row(k16.data(), k.data(), k.size());
    ggml_fp16_to_fp32_row(v16.data(), v.data(), v.size());
  }
  double worst = 0;
  std::vector<double> score(tokens), sum(d);
  for (int64_t h = 0; h < heads; ++h) {
    double difference = 0, norm = 0;
    for (int64_t i = 0; i < checked; ++i) {
      double top = -1e30, total = 0;
      for (int64_t j = 0; j < tokens; ++j) {
        double s = 0;
        for (int64_t n = 0; n < d; ++n) s += double(q[(h * tokens + i) * d + n]) * k[(h * tokens + j) * d + n];
        score[j] = s / std::sqrt(double(d));
        top = std::max(top, score[j]);
      }
      std::fill(sum.begin(), sum.end(), 0.0);
      for (int64_t j = 0; j < tokens; ++j) {
        const double p = std::exp(score[j] - top);
        total += p;
        for (int64_t n = 0; n < d; ++n) sum[n] += p * v[(h * tokens + j) * d + n];
      }
      for (int64_t n = 0; n < d; ++n) {
        const double want = sum[n] / total, off = got[(i * heads + h) * d + n] - want;
        difference += off * off, norm += want * want;
      }
    }
    worst = std::max(worst, std::sqrt(difference / norm));
  }
  return worst;
}

}  // namespace

int main() {
  ggml_backend_load_all();
  auto* backend = ggml_backend_init_by_type(GGML_BACKEND_DEVICE_TYPE_GPU, nullptr);
  if (!backend) return 77;
  const std::string_view name = ggml_backend_reg_name(ggml_backend_dev_backend_reg(ggml_backend_get_device(backend)));
  struct Case {
    int64_t d, tokens;
    bool fp32;
  };
  std::vector<Case> cases;
  // 8,229 tokens are two parts of queries for float32_attention.
  if (name == "CUDA" && vc::media::dit_compute_capability(backend) >= 800)
    cases = {{128, 8192, false}, {128, 8229, true}};
  else if (name == "ROCm")
    cases = {{128, 8229, true}};
  else
    return 77;
  bool failed = false;
  for (const auto& [d, tokens, fp32] : cases) {
    const double error = error_of(backend, d, tokens, fp32);
    if (error < 0) return 77;  // a card too full for 100 MB
    const bool ok = error < (fp32 ? 5e-5 : 0.001);
    failed |= !ok;
    std::printf("%s %s keys and values, %lld-wide heads: relative error %.7f\n", ok ? "ok" : "FAIL",
                fp32 ? "FP32" : "FP16", static_cast<long long>(d), error);
  }
  ggml_backend_free(backend);
  return failed;
}

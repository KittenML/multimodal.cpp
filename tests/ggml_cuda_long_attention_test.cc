// Attention over a long clip stays right: 12 heads of 128 over 8,192 tokens against a double-precision reference, with
// values that share an offset, as a DiT's do. GGML's own CUDA kernel, which adds them up in FP16, is 0.4% off here and
// 13% at 32,760 tokens. Skips without an Ampere or newer NVIDIA card.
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

int main() {
  ggml_backend_load_all();
  auto* backend = ggml_backend_init_by_name("CUDA0", nullptr);
  if (!backend || vc::media::dit_compute_capability(backend) < 800 ||
      std::string_view(ggml_backend_reg_name(ggml_backend_dev_backend_reg(ggml_backend_get_device(backend)))) != "CUDA")
    return 77;
  const int64_t d = 128, heads = 12, tokens = 8192, checked = 64;
  std::mt19937 random(1);
  std::normal_distribution<float> normal(0.0f, 1.0f);
  std::vector<float> q(d * tokens * heads), k(q.size()), v(q.size());
  for (auto& x : q) x = normal(random);
  for (auto& x : k) x = normal(random);
  for (auto& x : v) x = 4.0f + normal(random);
  std::vector<ggml_fp16_t> k16(k.size()), v16(v.size());
  ggml_fp32_to_fp16_row(k.data(), k16.data(), k.size());
  ggml_fp32_to_fp16_row(v.data(), v16.data(), v.size());

  ggml_context* c = ggml_init({ggml_tensor_overhead() * 8 + ggml_graph_overhead(), nullptr, true});
  auto* query = ggml_new_tensor_3d(c, GGML_TYPE_F32, d, tokens, heads);
  auto* key = ggml_new_tensor_3d(c, GGML_TYPE_F16, d, tokens, heads);
  auto* value = ggml_new_tensor_3d(c, GGML_TYPE_F16, d, tokens, heads);
  auto* out = ggml_flash_attn_ext(c, query, key, value, nullptr, 1.0f / std::sqrt(float(d)), 0.0f, 0.0f);
  vc::media::sum_attention_in_float32(backend, out);
  auto* graph = ggml_new_graph(c);
  ggml_build_forward_expand(graph, out);
  auto* buffer = ggml_backend_alloc_ctx_tensors(c, backend);
  if (!buffer) return 77;  // a card too full for 100 MB
  ggml_backend_tensor_set(query, q.data(), 0, ggml_nbytes(query));
  ggml_backend_tensor_set(key, k16.data(), 0, ggml_nbytes(key));
  ggml_backend_tensor_set(value, v16.data(), 0, ggml_nbytes(value));
  if (ggml_backend_graph_compute(backend, graph) != GGML_STATUS_SUCCESS) return std::puts("FAIL compute"), 1;
  std::vector<float> got(ggml_nelements(out));  // [d, heads, tokens]
  ggml_backend_tensor_get(out, got.data(), 0, ggml_nbytes(out));

  ggml_fp16_to_fp32_row(k16.data(), k.data(), k.size());  // the reference reads the same rounded keys and values
  ggml_fp16_to_fp32_row(v16.data(), v.data(), v.size());
  double difference = 0, norm = 0;
  std::vector<double> score(tokens), sum(d);
  for (int64_t h = 0; h < heads; ++h)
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
  const double error = std::sqrt(difference / norm);
  std::printf("%s relative error %.6f\n", error < 0.001 ? "ok" : "FAIL", error);
  return error < 0.001 ? 0 : 1;
}

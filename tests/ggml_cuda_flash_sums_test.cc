// Long flash attention stays right: 12 heads of 128 over 12,288 tokens against a double-precision reference, with values
// that share an offset, as a DiT's do. GGML's CUDA kernel without tools/ggml_cuda_flash_f32_sums.patch, which adds them
// up in FP16, is 0.24% off here on a T4, and 13% at 32,768 tokens on an RTX 4090. Then the same with grouped queries:
// 4 query heads to a key head, and a mask (all zero), which is the kernel that takes several query heads per tile.
// Skips without an NVIDIA card.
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

constexpr int64_t d = 128, heads = 12, tokens = 12288, checked = 64;

// Relative L2 error of `checked` queries per head; -1 if the graph failed, -2 if the card is too full.
double error_of(ggml_backend_t backend, int64_t group, int64_t queries) {
  const int64_t kv_heads = heads / group;
  std::mt19937 random(1);
  std::normal_distribution<float> normal(0.0f, 1.0f);
  std::vector<float> q(d * queries * heads), k(d * tokens * kv_heads), v(k.size());
  for (auto& x : q) x = normal(random);
  for (auto& x : k) x = normal(random);
  for (auto& x : v) x = 4.0f + normal(random);
  std::vector<ggml_fp16_t> k16(k.size()), v16(v.size());
  ggml_fp32_to_fp16_row(k.data(), k16.data(), k.size());
  ggml_fp32_to_fp16_row(v.data(), v16.data(), v.size());

  ggml_context* c = ggml_init({ggml_tensor_overhead() * 8 + ggml_graph_overhead(), nullptr, true});
  auto* query = ggml_new_tensor_3d(c, GGML_TYPE_F32, d, queries, heads);
  auto* key = ggml_new_tensor_3d(c, GGML_TYPE_F16, d, tokens, kv_heads);
  auto* value = ggml_new_tensor_3d(c, GGML_TYPE_F16, d, tokens, kv_heads);
  auto* mask = group > 1 ? ggml_new_tensor_2d(c, GGML_TYPE_F16, tokens, queries) : nullptr;
  auto* out = ggml_flash_attn_ext(c, query, key, value, mask, 1.0f / std::sqrt(float(d)), 0.0f, 0.0f);
  auto* graph = ggml_new_graph(c);
  ggml_build_forward_expand(graph, out);
  auto* buffer = ggml_backend_alloc_ctx_tensors(c, backend);
  if (!buffer) return ggml_free(c), -2;
  ggml_backend_tensor_set(query, q.data(), 0, ggml_nbytes(query));
  ggml_backend_tensor_set(key, k16.data(), 0, ggml_nbytes(key));
  ggml_backend_tensor_set(value, v16.data(), 0, ggml_nbytes(value));
  if (mask) {
    const std::vector<ggml_fp16_t> zero(ggml_nelements(mask), ggml_fp32_to_fp16(0.0f));
    ggml_backend_tensor_set(mask, zero.data(), 0, ggml_nbytes(mask));
  }
  const auto status = ggml_backend_graph_compute(backend, graph);
  std::vector<float> got(ggml_nelements(out));  // [d, heads, queries]
  ggml_backend_tensor_get(out, got.data(), 0, ggml_nbytes(out));
  ggml_backend_buffer_free(buffer);
  ggml_free(c);
  if (status != GGML_STATUS_SUCCESS) return -1;

  ggml_fp16_to_fp32_row(k16.data(), k.data(), k.size());  // the reference reads the same rounded keys and values
  ggml_fp16_to_fp32_row(v16.data(), v.data(), v.size());
  double difference = 0, norm = 0;
  std::vector<double> score(tokens), sum(d);
  for (int64_t h = 0; h < heads; ++h)
    for (int64_t i = 0; i < checked; ++i) {
      const float* key_head = &k[h / group * tokens * d];
      const float* value_head = &v[h / group * tokens * d];
      double top = -1e30, total = 0;
      for (int64_t j = 0; j < tokens; ++j) {
        double s = 0;
        for (int64_t n = 0; n < d; ++n) s += double(q[(h * queries + i) * d + n]) * key_head[j * d + n];
        score[j] = s / std::sqrt(double(d));
        top = std::max(top, score[j]);
      }
      std::fill(sum.begin(), sum.end(), 0.0);
      for (int64_t j = 0; j < tokens; ++j) {
        const double p = std::exp(score[j] - top);
        total += p;
        for (int64_t n = 0; n < d; ++n) sum[n] += p * value_head[j * d + n];
      }
      for (int64_t n = 0; n < d; ++n) {
        const double want = sum[n] / total, off = got[(i * heads + h) * d + n] - want;
        difference += off * off, norm += want * want;
      }
    }
  return std::sqrt(difference / norm);
}

}  // namespace

int main() {
  ggml_backend_load_all();
  auto* backend = ggml_backend_init_by_name("CUDA0", nullptr);
  if (!backend ||
      std::string_view(ggml_backend_reg_name(ggml_backend_dev_backend_reg(ggml_backend_get_device(backend)))) != "CUDA")
    return 77;
  int failed = 0;
  for (const int64_t group : {1, 4}) {
    const double error = error_of(backend, group, group > 1 ? 512 : tokens);
    if (error == -2) return 77;  // a card too full for 200 MB
    const bool ok = error >= 0 && error < 0.001;
    std::printf("%s %d query head(s) per key head: relative error %.6f\n", ok ? "ok" : "FAIL", int(group), error);
    failed += !ok;
  }
  return failed != 0;
}

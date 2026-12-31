// Attention of the shared ggml's CPU backend with tools/ggml_cpu_attention_tiles.patch and
// ggml_cpu_attention_avx512.patch, against the same sums written out: numbers of queries below, at and above a tile of 64,
// several heads and batches, with and without a mask; F32 and F16 keys and values; head widths that are and are not whole
// numbers of 16; fewer threads than tiles, and more.
#include <ggml-backend.h>
#include <ggml.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <random>
#include <vector>

#include "../models/kitten_tts/kt2n/src/ggml/device.h"

using namespace kt2n::gg;

int main() {
  constexpr int64_t kHeads = 3, kBatches = 2;
  const Device few("cpu", 5), many("cpu", 16);
  const struct { const Device& device; const char* threads; ggml_type stored; } setups[] = {
      {few, "5 threads", GGML_TYPE_F32}, {few, "5 threads", GGML_TYPE_F16}, {many, "16 threads", GGML_TYPE_F16}};
  std::mt19937 random(7);
  std::normal_distribution<float> normal(0.0f, 1.0f);
  int failures = 0;
  for (const auto& setup : setups)
  for (const int64_t kWidth : {32, 40})
    for (const int64_t queries : {1, 16, 63, 64, 65, 130, 200})
      for (const int64_t keys : {40, 150})
        for (const bool masked : {false, true}) {
          const float scale = 1.0f / std::sqrt(float(kWidth));
          GraphRunner runner(setup.device, 16);
          ggml_context* c = runner.begin();
          ggml_tensor* q = ggml_new_tensor_4d(c, GGML_TYPE_F32, kWidth, queries, kHeads, kBatches);
          ggml_tensor* k = ggml_new_tensor_4d(c, setup.stored, kWidth, keys, kHeads, kBatches);
          ggml_tensor* v = ggml_new_tensor_4d(c, setup.stored, kWidth, keys, kHeads, kBatches);
          ggml_tensor* mask = masked ? ggml_new_tensor_2d(c, GGML_TYPE_F16, keys, queries) : nullptr;
          for (ggml_tensor* t : {q, k, v, mask})
            if (t) ggml_set_input(t);
          ggml_tensor* y = ggml_flash_attn_ext(c, q, k, v, mask, scale, 0, 0);  // [width, heads, queries, batches]
          ggml_set_output(y);
          ggml_build_forward_expand(runner.graph(), y);
          runner.allocate();
          std::vector<float> data[3];
          for (int i = 0; i < 3; ++i) {
            ggml_tensor* t = i == 0 ? q : i == 1 ? k : v;
            data[i].resize(size_t(ggml_nelements(t)));
            for (float& x : data[i]) x = normal(random);
            if (t->type == GGML_TYPE_F16) {
              std::vector<ggml_fp16_t> half(data[i].size());
              ggml_fp32_to_fp16_row(data[i].data(), half.data(), ggml_nelements(t));
              ggml_fp16_to_fp32_row(half.data(), data[i].data(), ggml_nelements(t));  // the sums below use the rounded values
              ggml_backend_tensor_set(t, half.data(), 0, ggml_nbytes(t));
            } else {
              ggml_backend_tensor_set(t, data[i].data(), 0, ggml_nbytes(t));
            }
          }
          // Query i sees the keys up to 2 i + 5.
          const auto seen = [&](int64_t i) { return masked ? std::min(keys, 2 * i + 6) : keys; };
          if (mask) {
            std::vector<ggml_fp16_t> values(size_t(keys * queries), ggml_fp32_to_fp16(-INFINITY));
            for (int64_t i = 0; i < queries; ++i) std::fill_n(values.begin() + i * keys, seen(i), ggml_fp32_to_fp16(0.0f));
            ggml_backend_tensor_set(mask, values.data(), 0, ggml_nbytes(mask));
          }
          runner.compute();
          std::vector<float> got(size_t(ggml_nelements(y)));
          ggml_backend_tensor_get(y, got.data(), 0, ggml_nbytes(y));
          double error = 0;
          for (int64_t b = 0; b < kBatches; ++b)
            for (int64_t h = 0; h < kHeads; ++h)
              for (int64_t i = 0; i < queries; ++i) {
                const float* one = &data[0][size_t((((b * kHeads) + h) * queries + i) * kWidth)];
                std::vector<double> share(size_t(seen(i))), sum(size_t(kWidth), 0.0);
                double total = 0;
                for (size_t j = 0; j < share.size(); ++j) {
                  const float* key = &data[1][size_t((((b * kHeads) + h) * keys + int64_t(j)) * kWidth)];
                  double dot = 0;
                  for (int64_t w = 0; w < kWidth; ++w) dot += double(one[w]) * double(key[w]);
                  total += share[j] = std::exp(dot * double(scale));
                }
                for (size_t j = 0; j < share.size(); ++j)
                  for (int64_t w = 0; w < kWidth; ++w)
                    sum[size_t(w)] += share[j] / total * double(data[2][size_t((((b * kHeads) + h) * keys + int64_t(j)) * kWidth + w)]);
                for (int64_t w = 0; w < kWidth; ++w)
                  error = std::max(error, std::fabs(sum[size_t(w)] - double(got[size_t(((b * queries + i) * kHeads + h) * kWidth + w)])));
              }
          const bool ok = error < 2e-3;
          if (!ok) ++failures;
          std::printf("%s %s, %s, width %lld, %lld queries, %lld keys%s: largest difference %.2e\n", ok ? "ok  " : "FAIL", setup.threads,
                      ggml_type_name(setup.stored), (long long)kWidth, (long long)queries, (long long)keys, masked ? ", masked" : "", error);
        }
  return failures != 0;
}

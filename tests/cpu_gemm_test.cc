// The kernels of media/cpu_gemm.h that Qwen3-ForcedAligner uses (attention with windows, a causal limit and shared key heads;
// convolutions as products with patches), and its GELU, against plain loops.
#include "../models/cohere_asr/cpu_backend.h"
#include "../models/media/cpu_gemm.h"
#include "../models/qwen3_aligner/gelu.h"

#include "mm_test.h"

#include <ggml-backend.h>
#include <ggml.h>

#include <algorithm>
#include <cmath>
#include <memory>
#include <vector>

namespace {

using namespace vc::media;

struct Random {
  uint32_t state = 7;
  float operator()() {  // uniform in [-1, 1]
    state = state * 1103515245u + 12345u;
    return static_cast<float>((state >> 16) % 2001) / 1000.f - 1.f;
  }
};

struct Shape {
  int64_t width, heads, share, tokens, window;
  bool causal;
};

void attention(ggml_backend_t cpu, CpuGemm kernel, const Shape& s, bool rounded) {
  std::unique_ptr<ggml_context, decltype(&ggml_free)> context(ggml_init({size_t{64} << 20, nullptr, false}), ggml_free);
  ggml_context* c = context.get();
  Random random;
  const auto values = [&](int64_t heads) {
    ggml_tensor* t = ggml_new_tensor_3d(c, GGML_TYPE_F32, s.width, heads, s.tokens);
    std::generate_n(static_cast<float*>(t->data), ggml_nelements(t), random);
    return t;
  };
  ggml_tensor *q = values(s.heads), *k = values(s.heads / s.share), *v = values(s.heads / s.share);
  ggml_tensor* y = cpu_attention(c, kernel, q, k, v, nullptr, nullptr, nullptr, rounded, {static_cast<uint32_t>(s.window), s.causal});
  ggml_cgraph* graph = ggml_new_graph(c);
  ggml_build_forward_expand(graph, y);
  CHECK(ggml_backend_graph_compute(cpu, graph) == GGML_STATUS_SUCCESS);

  const auto at = [&](const ggml_tensor* t, int64_t head, int64_t token) {
    return static_cast<const float*>(t->data) + (token * t->ne[1] + head) * s.width;
  };
  double worst = 0;
  for (int64_t head = 0; head < s.heads; ++head) {
    for (int64_t n = 0; n < s.tokens; ++n) {
      const int64_t first = s.window ? n / s.window * s.window : 0;
      const int64_t last = s.causal ? n + 1 : s.window ? std::min(s.tokens, first + s.window) : s.tokens;
      std::vector<double> weight(last - first), sum(s.width);
      double total = 0;
      for (int64_t j = first; j < last; ++j) {
        double score = 0;
        for (int64_t i = 0; i < s.width; ++i) score += double(at(q, head, n)[i]) * at(k, head / s.share, j)[i];
        total += weight[j - first] = std::exp(score / std::sqrt(double(s.width)));
      }
      for (int64_t j = first; j < last; ++j)
        for (int64_t i = 0; i < s.width; ++i) sum[i] += weight[j - first] / total * at(v, head / s.share, j)[i];
      const float* got = static_cast<const float*>(y->data) + (n * s.heads + head) * s.width;
      for (int64_t i = 0; i < s.width; ++i) worst = std::max(worst, std::abs(got[i] - sum[i]));
    }
  }
  if (!(worst < (rounded ? 2e-2 : 1e-5)))
    std::printf("  kernel %d, rounded %d, %lld tokens, window %lld, causal %d: off by %g\n", int(kernel), rounded,
                static_cast<long long>(s.tokens), static_cast<long long>(s.window), s.causal, worst);
  CHECK(worst < (rounded ? 2e-2 : 1e-5));
}

void convolution(ggml_backend_t cpu, CpuGemm kernel, int channels, int width, int height, int stride, int padding, bool rounded) {
  constexpr int kSide = 3, kOutputs = 40;
  std::unique_ptr<ggml_context, decltype(&ggml_free)> context(ggml_init({size_t{64} << 20, nullptr, false}), ggml_free);
  ggml_context* c = context.get();
  Random random;
  ggml_tensor* image = ggml_new_tensor_3d(c, GGML_TYPE_F32, channels, width, height);
  ggml_tensor* weight = ggml_new_tensor_2d(c, GGML_TYPE_F32, channels * kSide * kSide, kOutputs);
  for (ggml_tensor* t : {image, weight}) std::generate_n(static_cast<float*>(t->data), ggml_nelements(t), random);
  ggml_tensor* y = cpu_gemm(c, kernel, weight, cpu_gemm_pack_patches(c, kernel, image, kSide, stride, padding, rounded));
  ggml_cgraph* graph = ggml_new_graph(c);
  ggml_build_forward_expand(graph, y);
  CHECK(ggml_backend_graph_compute(cpu, graph) == GGML_STATUS_SUCCESS);
  const int columns = (width + 2 * padding - kSide) / stride + 1, rows = (height + 2 * padding - kSide) / stride + 1;
  CHECK(y->ne[0] == kOutputs && y->ne[1] == columns * rows);
  double worst = 0, size = 0;
  for (int n = 0; n < columns * rows; ++n) {
    for (int m = 0; m < kOutputs; ++m) {
      double sum = 0;
      for (int at = 0; at < kSide * kSide; ++at) {
        const int x = n % columns * stride - padding + at % kSide, row = n / columns * stride - padding + at / kSide;
        if (x < 0 || x >= width || row < 0 || row >= height) continue;
        for (int i = 0; i < channels; ++i)
          sum += double(static_cast<const float*>(image->data)[(row * width + x) * channels + i]) *
                 static_cast<const float*>(weight->data)[(m * kSide * kSide + at) * channels + i];
      }
      worst = std::max(worst, std::abs(static_cast<const float*>(y->data)[n * kOutputs + m] - sum));
      size = std::max(size, std::abs(sum));
    }
  }
  CHECK(worst < size * (rounded ? 1e-2 : 2e-5));
}

}  // namespace

TEST(convolution_matches_plain_loops) {
  ggml_backend_t cpu = mm_cohere_asr::init_cpu_backend();
  CHECK(cpu != nullptr);
  if (!cpu) return;
  for (const CpuGemm kernel : cpu_gemm_kernels()) {
    for (const bool rounded : {false, true}) {
      convolution(cpu, kernel, 1, 100, 128, 2, 1, rounded);
      convolution(cpu, kernel, 480, 25, 32, 2, 1, rounded);
      convolution(cpu, kernel, 70, 9, 7, 1, 0, rounded);
    }
  }
  ggml_backend_free(cpu);
}

TEST(attention_matches_plain_loops) {
  ggml_backend_t cpu = mm_cohere_asr::init_cpu_backend();
  CHECK(cpu != nullptr);
  if (!cpu) return;
  for (const CpuGemm kernel : cpu_gemm_kernels()) {
    for (const bool rounded : {false, true}) {
      for (const Shape& s : {Shape{64, 4, 1, 230, 104, false}, Shape{64, 4, 1, 208, 104, false}, Shape{64, 4, 1, 17, 104, false},
                             Shape{128, 4, 2, 131, 0, true}, Shape{128, 4, 2, 700, 0, true}, Shape{128, 2, 2, 1, 0, true},
                             Shape{64, 3, 1, 333, 0, false}}) {
        attention(cpu, kernel, s, rounded);
      }
    }
  }
  ggml_backend_free(cpu);
}

TEST(gelu_matches_erf) {
  std::vector<float> x;
  for (float v = -14; v < 14; v += 0.0007f) x.push_back(v);
  auto y = x;
  mm_qwen3_aligner::gelu(y.data(), y.size());
  double worst = 0;
  for (size_t i = 0; i < x.size(); ++i) worst = std::max(worst, std::abs(y[i] - 0.5 * x[i] * std::erfc(-x[i] / std::sqrt(2.0))));
  CHECK(worst < 2e-6);
}

int main() { return vctest::run_all(); }

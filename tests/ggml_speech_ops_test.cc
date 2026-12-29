// The speech engines' CUDA kernels against the operations they stand for, on the CPU and the GPU.
// ggml_round_bf16 and the fusions that run it inside the producing kernel (tools/ggml_round_bf16.patch) must give the
// values of the operations run one after another: alone, after an add, around a SiLU-gated multiply, and after an RMS
// norm times its weight. The intermediate nodes are not outputs, so the GPU may fuse them.
// The transposed 1D convolution (tools/ggml_cuda_conv_transpose_1d_taps.patch) must give the sum over the taps, for
// kernels longer and shorter than the stride.
#include <ggml-alloc.h>
#include <ggml-backend.h>
#include <ggml.h>

#include <cmath>
#include <cstdio>
#include <memory>
#include <utility>
#include <vector>

constexpr int64_t kCols = 64, kRows = 5;

static float rounded(float x) {
  ggml_bf16_t half;
  ggml_fp32_to_bf16_row(&x, &half, 1);
  ggml_bf16_to_fp32_row(&half, &x, 1);
  return x;
}

// out[j, o] = sum of kernel[k, o, i] * input[(j - k) / stride, i] over the i and the k that divide evenly
static int conv_transpose_wrong(ggml_backend* backend, int64_t taps, int stride) {
  constexpr int64_t kTime = 11, kIn = 4, kOut = 3;
  const int64_t steps = (kTime - 1) * stride + taps;
  std::vector<float> kernel(taps * kOut * kIn), input(kTime * kIn), got(steps * kOut);
  for (size_t i = 0; i < kernel.size(); ++i) kernel[i] = std::sin(0.23f * i);
  for (size_t i = 0; i < input.size(); ++i) input[i] = std::cos(0.41f * i);

  const std::unique_ptr<ggml_context, decltype(&ggml_free)> context{
      ggml_init({ggml_tensor_overhead() * 8 + ggml_graph_overhead(), nullptr, true}), &ggml_free};
  ggml_context* c = context.get();
  ggml_tensor* k = ggml_new_tensor_3d(c, GGML_TYPE_F32, taps, kOut, kIn);
  ggml_tensor* x = ggml_new_tensor_2d(c, GGML_TYPE_F32, kTime, kIn);
  ggml_tensor* out = ggml_conv_transpose_1d(c, k, x, stride, 0, 1);
  ggml_cgraph* graph = ggml_new_graph(c);
  ggml_build_forward_expand(graph, out);
  const std::unique_ptr<ggml_backend_buffer, decltype(&ggml_backend_buffer_free)> memory{
      ggml_backend_alloc_ctx_tensors(c, backend), &ggml_backend_buffer_free};
  if (!memory || ggml_nelements(out) != steps * kOut) return 1;
  ggml_backend_tensor_set(k, kernel.data(), 0, ggml_nbytes(k));
  ggml_backend_tensor_set(x, input.data(), 0, ggml_nbytes(x));
  if (ggml_backend_graph_compute(backend, graph) != GGML_STATUS_SUCCESS) return 1;
  ggml_backend_tensor_get(out, got.data(), 0, ggml_nbytes(out));

  int wrong = 0;
  for (int64_t o = 0; o < kOut; ++o) {
    for (int64_t j = 0; j < steps; ++j) {
      float want = 0;
      for (int64_t i = 0; i < kIn; ++i)
        for (int64_t tap = 0; tap < taps && tap <= j; ++tap)
          if ((j - tap) % stride == 0 && (j - tap) / stride < kTime)
            want += kernel[tap + taps * (o + kOut * i)] * input[(j - tap) / stride + kTime * i];
      wrong += !(std::fabs(got[j + steps * o] - want) <= 1e-5f);
    }
  }
  return wrong;
}

int main() {
  ggml_backend_load_all();
  std::vector<float> a(2 * kCols * kRows), b(kCols * kRows), weight(kCols);
  for (size_t i = 0; i < a.size(); ++i) a[i] = std::sin(0.37f * i) * 3.0f;
  for (size_t i = 0; i < b.size(); ++i) b[i] = std::cos(0.11f * i) * 2.0f;
  for (size_t i = 0; i < weight.size(); ++i) weight[i] = 0.5f + 0.01f * i;

  // the values one operation after another gives
  std::vector<float> want[4];
  for (int64_t r = 0; r < kRows; ++r) {
    float mean = 0;
    for (int64_t c = 0; c < kCols; ++c) mean += b[r * kCols + c] * b[r * kCols + c] / kCols;
    for (int64_t c = 0; c < kCols; ++c) {
      const int64_t i = r * kCols + c;
      const float gate = rounded(a[2 * r * kCols + c]), up = rounded(a[(2 * r + 1) * kCols + c]);
      want[0].push_back(rounded(a[i]));
      want[1].push_back(rounded(a[i] + b[i]));
      want[2].push_back(rounded(rounded(gate / (1.0f + std::exp(-gate))) * up));
      want[3].push_back(rounded(b[i] / std::sqrt(mean + 1e-6f) * weight[c]));
    }
  }

  int failed = 0;
  for (const auto type : {GGML_BACKEND_DEVICE_TYPE_CPU, GGML_BACKEND_DEVICE_TYPE_GPU}) {
    const std::unique_ptr<ggml_backend, decltype(&ggml_backend_free)> backend{
        ggml_backend_init_by_type(type, nullptr), &ggml_backend_free};
    if (!backend) {
      failed += type == GGML_BACKEND_DEVICE_TYPE_CPU;
      continue;
    }
    const std::unique_ptr<ggml_context, decltype(&ggml_free)> context{
        ggml_init({ggml_tensor_overhead() * 64 + ggml_graph_overhead(), nullptr, true}), &ggml_free};
    ggml_context* c = context.get();
    ggml_tensor* x = ggml_new_tensor_2d(c, GGML_TYPE_F32, 2 * kCols, kRows);  // gate and up halves of one projection
    ggml_tensor* y = ggml_new_tensor_2d(c, GGML_TYPE_F32, kCols, kRows);
    ggml_tensor* w = ggml_new_tensor_1d(c, GGML_TYPE_F32, kCols);
    ggml_tensor* flat = ggml_view_2d(c, x, kCols, kRows, kCols * sizeof(float), 0);
    ggml_tensor* gate = ggml_view_2d(c, x, kCols, kRows, x->nb[1], 0);
    ggml_tensor* up = ggml_view_2d(c, x, kCols, kRows, x->nb[1], kCols * sizeof(float));
    for (ggml_tensor* input : {x, y, w}) ggml_set_input(input);

    ggml_tensor* out[4];
    out[0] = ggml_round_bf16(c, flat);
    out[1] = ggml_round_bf16(c, ggml_add(c, flat, y));
    ggml_tensor* silu = ggml_round_bf16(c, ggml_silu(c, ggml_round_bf16(c, gate)));
    ggml_tensor* other = ggml_round_bf16(c, up);
    out[2] = ggml_round_bf16(c, ggml_mul(c, silu, other));
    out[3] = ggml_round_bf16(c, ggml_mul(c, ggml_rms_norm(c, y, 1e-6f), w));
    ggml_cgraph* graph = ggml_new_graph(c);
    for (ggml_tensor* node : out) {
      ggml_set_output(node);
      ggml_build_forward_expand(graph, node);
    }
    const std::unique_ptr<ggml_backend_buffer, decltype(&ggml_backend_buffer_free)> memory{
        ggml_backend_alloc_ctx_tensors(c, backend.get()), &ggml_backend_buffer_free};
    if (!memory) return 1;
    ggml_backend_tensor_set(x, a.data(), 0, ggml_nbytes(x));
    ggml_backend_tensor_set(y, b.data(), 0, ggml_nbytes(y));
    ggml_backend_tensor_set(w, weight.data(), 0, ggml_nbytes(w));
    if (ggml_backend_graph_compute(backend.get(), graph) != GGML_STATUS_SUCCESS) return 1;

    for (int chain = 0; chain < 4; ++chain) {
      std::vector<float> got(kCols * kRows);
      ggml_backend_tensor_get(out[chain], got.data(), 0, ggml_nbytes(out[chain]));
      // a last-bit difference before the last rounding may move a value to the next BF16 step (2^-7 of it at most)
      const float allowed = chain < 2 ? 0.0f : 0.008f;
      int wrong = 0;
      for (int64_t i = 0; i < kCols * kRows; ++i)
        wrong += !(std::fabs(got[i] - want[chain][i]) <= allowed * std::fabs(want[chain][i])) || got[i] != rounded(got[i]);
      std::printf("%s chain %d: %d wrong%s\n", ggml_backend_name(backend.get()), chain, wrong, wrong ? " FAIL" : "");
      failed += wrong;
    }
    for (const auto& [taps, stride] : {std::pair{16, 8}, std::pair{7, 3}, std::pair{4, 6}}) {
      const int wrong = conv_transpose_wrong(backend.get(), taps, stride);
      std::printf("%s conv_transpose_1d %d taps, stride %d: %d wrong%s\n", ggml_backend_name(backend.get()), taps, stride,
                  wrong, wrong ? " FAIL" : "");
      failed += wrong;
    }
  }
  return failed != 0;
}

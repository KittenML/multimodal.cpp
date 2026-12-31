// The speech engines' CUDA kernels against the operations they stand for, on the CPU and the GPU.
// ggml_round_bf16 and the fusions that run it inside the producing kernel (tools/ggml_round_bf16.patch) must give the
// values of the operations run one after another: alone, after an add, around a SiLU-gated multiply, and after an RMS
// norm times its weight. The intermediate nodes are not outputs, so the GPU may fuse them.
// The transposed 1D convolution (tools/ggml_cuda_conv_transpose_1d_taps.patch) must give the sum over the taps, for
// kernels longer and shorter than the stride.
// The convolutions audio.cpp builds (models/ggml_tts/shared_ggml) must lay their columns out in the kernel's type:
// in F16 an F32 kernel loses precision and a value past 65504 overflows.
// Without a GPU the CPU is checked and the test reports a skip (77).
#include <ggml-alloc.h>
#include <ggml-backend.h>
#include <ggml.h>

#include "../models/ggml_tts/shared_ggml/compat.h"  // as audio.cpp sees the shared ggml

#include <algorithm>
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

// A wide RMS norm can still be writing its result when CUDA launches the rounding kernel.
// Change the sign on every replay so reading a previous result also fails the check.
static int round_after_norm_wrong(ggml_backend* backend) {
  constexpr int64_t width = 16384, rows = 8;
  const std::unique_ptr<ggml_context, decltype(&ggml_free)> context{
      ggml_init({ggml_tensor_overhead() * 16 + ggml_graph_overhead(), nullptr, true}), &ggml_free};
  ggml_context* c = context.get();
  ggml_tensor* x = ggml_new_tensor_2d(c, GGML_TYPE_F32, width, rows);
  ggml_tensor* out = ggml_round_bf16(c, ggml_rms_norm(c, x, 1e-6f));
  ggml_cgraph* graph = ggml_new_graph(c);
  ggml_build_forward_expand(graph, out);
  const std::unique_ptr<ggml_backend_buffer, decltype(&ggml_backend_buffer_free)> memory{
      ggml_backend_alloc_ctx_tensors(c, backend), &ggml_backend_buffer_free};
  if (!memory) return 1;
  std::vector<float> input(width * rows), got(width * rows);
  int wrong = 0;
  for (int pass = 0; pass < 8; ++pass) {
    const float sign = pass % 2 ? -1.0f : 1.0f;
    std::fill(input.begin(), input.end(), 2.0f * sign);
    ggml_backend_tensor_set(x, input.data(), 0, ggml_nbytes(x));
    if (ggml_backend_graph_compute(backend, graph) != GGML_STATUS_SUCCESS) return 1;
    ggml_backend_tensor_get(out, got.data(), 0, ggml_nbytes(out));
    for (float value : got) wrong += value != sign;
  }
  return wrong;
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

// conv_1d (kind 0), conv_1d_dw (1) and conv_2d (2) with a kernel of `type` against sums taken in double. The CPU has no
// BF16 columns, so there only the type of the columns is checked for a BF16 kernel. Returns the number of wrong values.
static int conv_wrong(ggml_backend* backend, int kind, ggml_type type, bool compute) {
  constexpr int64_t kw = 3, kh = 2, ic = 2, oc = 3, w = 9, h = 7;
  const bool dw = kind == 1, flat = kind != 2;
  const int64_t khn = flat ? 1 : kh, hn = flat ? 1 : h, icn = dw ? 1 : ic, channels = dw ? oc : ic;
  const int64_t ow = w - kw + 1, oh = hn - khn + 1;
  // F32: inputs past F16's range and kernel values below its smallest, so any F16 step shows.
  const float in_scale = type == GGML_TYPE_F32 ? 1e5f : 1.0f, kernel_scale = type == GGML_TYPE_F32 ? 1e-8f : 0.1f;
  std::vector<float> kernel(kw * khn * icn * oc), input(w * hn * channels);
  for (size_t i = 0; i < kernel.size(); ++i) kernel[i] = kernel_scale * (1.0f + 0.01f * (i % 7));
  for (size_t i = 0; i < input.size(); ++i) input[i] = in_scale * (1.0f + 0.001f * (i % 11));

  const std::unique_ptr<ggml_context, decltype(&ggml_free)> context{
      ggml_init({ggml_tensor_overhead() * 16 + ggml_graph_overhead(), nullptr, true}), &ggml_free};
  ggml_context* c = context.get();
  ggml_tensor* k = flat ? ggml_new_tensor_3d(c, type, kw, icn, oc) : ggml_new_tensor_4d(c, type, kw, kh, ic, oc);
  ggml_tensor* x = flat ? ggml_new_tensor_2d(c, GGML_TYPE_F32, w, channels) : ggml_new_tensor_3d(c, GGML_TYPE_F32, w, h, ic);
  ggml_tensor* out = kind == 0 ? ggml_conv_1d(c, k, x, 1, 0, 1)
                     : dw      ? ggml_conv_1d_dw(c, k, x, 1, 0, 1)
                               : ggml_conv_2d(c, k, x, 1, 1, 0, 0, 1, 1);
  ggml_cgraph* graph = ggml_new_graph(c);
  ggml_build_forward_expand(graph, out);
  if (ggml_nelements(out) != ow * oh * oc) return 1;
  int wrong = 0;
  for (int n = 0; n < ggml_graph_n_nodes(graph); ++n) {
    const ggml_tensor* node = ggml_graph_node(graph, n);
    wrong += node->op == GGML_OP_IM2COL && node->type != type;
  }
  if (!compute) return wrong;
  const std::unique_ptr<ggml_backend_buffer, decltype(&ggml_backend_buffer_free)> memory{
      ggml_backend_alloc_ctx_tensors(c, backend), &ggml_backend_buffer_free};
  if (!memory) return 1;
  if (type == GGML_TYPE_F32) {
    ggml_backend_tensor_set(k, kernel.data(), 0, ggml_nbytes(k));
  } else {
    std::vector<uint16_t> half(kernel.size());
    if (type == GGML_TYPE_F16) ggml_fp32_to_fp16_row(kernel.data(), half.data(), half.size());
    else ggml_fp32_to_bf16_row(kernel.data(), reinterpret_cast<ggml_bf16_t*>(half.data()), half.size());
    ggml_backend_tensor_set(k, half.data(), 0, ggml_nbytes(k));
  }
  ggml_backend_tensor_set(x, input.data(), 0, ggml_nbytes(x));
  if (ggml_backend_graph_compute(backend, graph) != GGML_STATUS_SUCCESS) return 1;
  std::vector<float> got(ow * oh * oc);
  ggml_backend_tensor_get(out, got.data(), 0, ggml_nbytes(out));

  // TF32 (the GPU's F32 product) and 16-bit kernels round each factor; the terms are all positive.
  const double allowed = type == GGML_TYPE_BF16 ? 2e-2 : 5e-3;
  for (int64_t o = 0; o < oc; ++o)
    for (int64_t y = 0; y < oh; ++y)
      for (int64_t j = 0; j < ow; ++j) {
        double want = 0;
        for (int64_t i = 0; i < icn; ++i)
          for (int64_t ty = 0; ty < khn; ++ty)
            for (int64_t tx = 0; tx < kw; ++tx)
              want += double(kernel[tx + kw * (ty + khn * (i + icn * o))]) *
                      double(input[(j + tx) + w * ((y + ty) + hn * (dw ? o : i))]);
        wrong += !(std::fabs(got[j + ow * (y + oh * o)] - want) <= allowed * want);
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
  bool gpu = false;
  for (const auto type : {GGML_BACKEND_DEVICE_TYPE_CPU, GGML_BACKEND_DEVICE_TYPE_GPU}) {
    const std::unique_ptr<ggml_backend, decltype(&ggml_backend_free)> backend{
        ggml_backend_init_by_type(type, nullptr), &ggml_backend_free};
    if (!backend) {
      failed += type == GGML_BACKEND_DEVICE_TYPE_CPU;
      continue;
    }
    gpu |= type == GGML_BACKEND_DEVICE_TYPE_GPU;
    const int stale = round_after_norm_wrong(backend.get());
    std::printf("%s round after RMS norm: %d wrong%s\n", ggml_backend_name(backend.get()), stale, stale ? " FAIL" : "");
    failed += stale;
    for (const int kind : {0, 1, 2}) {
      for (const ggml_type kernel : {GGML_TYPE_F32, GGML_TYPE_F16, GGML_TYPE_BF16}) {
        const int wrong = conv_wrong(backend.get(), kind, kernel,
                                     kernel != GGML_TYPE_BF16 || type == GGML_BACKEND_DEVICE_TYPE_GPU);
        std::printf("%s %s %s kernel: %d wrong%s\n", ggml_backend_name(backend.get()),
                    kind == 0 ? "conv_1d" : kind == 1 ? "conv_1d_dw" : "conv_2d", ggml_type_name(kernel), wrong,
                    wrong ? " FAIL" : "");
        failed += wrong;
      }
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
  if (!gpu) std::printf("SKIP: no GPU, only the CPU was checked\n");
  return failed != 0 ? 1 : gpu ? 0 : 77;
}

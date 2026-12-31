// Matrix products of the shared ggml's CPU backend with interleaved weights (tools/ggml_cpu_repack.patch) against the
// plain ones: Q2_0, Q4_0 (tools/ggml_cpu_q4_0_vnni.patch) and F32 weights, for full and partial groups of rows, and for overlapping activation windows. Then a
// convolution as KittenTTS 2 computes it, with every weight type.
#include <ggml-alloc.h>
#include <ggml-backend.h>
#include <ggml.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <memory>
#include <random>
#include <utility>
#include <vector>

#include "../models/kitten_tts/kt2n/src/ggml/device.h"
#include "vc/platform/cpu_features.h"

using namespace kt2n::gg;

struct Shape {
  ggml_type type;
  int64_t columns, rows, count;
  int64_t stride;  // floats from one activation row to the next: below `columns` the rows overlap
};

static std::vector<float> product(const Device& device, ggml_backend_buffer_type* type, const std::vector<uint8_t>& weights,
                                  const std::vector<float>& activations, const Shape& s, bool convolution = false) {
  const Context held(ggml_init({ggml_tensor_overhead(), nullptr, true}));
  ggml_tensor* w = ggml_new_tensor_2d(held.get(), s.type, s.columns, s.rows);
  const Buffer buffer = device.allocate(held.get(), type);
  ggml_backend_tensor_set(w, weights.data(), 0, weights.size());
  GraphRunner runner(device, 16);
  ggml_context* c = runner.begin();
  ggml_tensor* x = ggml_new_tensor_1d(c, GGML_TYPE_F32, int64_t(activations.size()));
  ggml_set_input(x);
  ggml_tensor* windows = ggml_view_2d(c, x, s.columns, s.count, size_t(s.stride) * sizeof(float), 0);
  if (convolution && !device.windows_in_place(w)) windows = ggml_cont(c, windows);
  ggml_tensor* y = ggml_mul_mat(c, w, windows);
  ggml_set_output(y);
  ggml_build_forward_expand(runner.graph(), y);
  runner.allocate();
  ggml_backend_tensor_set(x, activations.data(), 0, ggml_nbytes(x));
  runner.compute();
  std::vector<float> out(size_t(ggml_nelements(y)));
  ggml_backend_tensor_get(y, out.data(), 0, ggml_nbytes(y));
  return out;
}

// The largest difference and the largest value of the plain product.
static std::pair<double, double> compare(const std::vector<float>& want, const std::vector<float>& got) {
  double error = 0, size = 0;
  for (size_t i = 0; i < want.size(); ++i) {
    error = std::max(error, double(std::fabs(want[i] - got[i])));
    size = std::max(size, double(std::fabs(want[i])));
  }
  return {error, size};
}

int main() {
  const Device device("cpu", 3);
  std::mt19937 random(7);
  std::normal_distribution<float> normal(0.0f, 1.0f);
  std::vector<Shape> shapes;
  // Widths below, at and above what a kernel takes in one pass.
  for (const int64_t columns : {64, 2048, 4096, 6144})
    for (const int64_t count : {1, 3, 4, 11}) shapes.push_back({GGML_TYPE_Q2_0, columns, 96, count, columns});
  // Q4_0 groups of 16 rows, with and without 8 left over, and more blocks than the VNNI kernel takes in one pass.
  for (const int64_t columns : {64, 2048, 4096})
    for (const int64_t rows : {16, 24, 96})
      for (const int64_t count : {1, 3, 4, 11}) shapes.push_back({GGML_TYPE_Q4_0, columns, rows, count, columns});
  for (const int64_t columns : {1, 100, 102, 512, 1408})
    for (const int64_t rows : {32, 80, 307})
      for (const int64_t count : {1, 13, 150}) shapes.push_back({GGML_TYPE_F32, columns, rows, count, columns});
  shapes.push_back({GGML_TYPE_F32, 7 * 64, 64, 200, 64});
  int failures = 0;
  for (const Shape& s : shapes) {
    std::vector<uint8_t> weights(ggml_row_size(s.type, s.columns) * size_t(s.rows));
    if (s.type == GGML_TYPE_F32) {
      auto* w = reinterpret_cast<float*>(weights.data());
      for (int64_t i = 0; i < s.columns * s.rows; ++i) w[i] = normal(random);
    } else {
      for (size_t block = 0; block < weights.size(); block += 18) {
        const ggml_fp16_t scale = ggml_fp32_to_fp16(0.01f + 0.001f * float(random() % 100));
        std::copy_n(reinterpret_cast<const uint8_t*>(&scale), 2, &weights[block]);
        for (int i = 0; i < 16; ++i) {
          if (s.type == GGML_TYPE_Q4_0) weights[block + 2 + size_t(i)] = uint8_t(random());
          else
            for (int k = 0; k < 4; ++k) weights[block + 2 + size_t(i)] |= uint8_t(random() % 3) << (2 * k);
        }
      }
    }
    std::vector<float> activations(size_t(s.stride * (s.count - 1) + s.columns));
    for (float& a : activations) a = normal(random);
    activations[activations.size() / 2] = 60.0f;  // one outlier: a quantised block's other values become near zero
    const auto want = product(device, ggml_backend_get_default_buffer_type(device.backend()), weights, activations, s);
    const auto got = product(device, device.weight_buffer_type(s.type, s.columns, s.rows), weights, activations, s);
    const auto [error, size] = compare(want, got);
    const bool ok = size > 0 && error <= 2e-5 * size;
    if (!ok) ++failures;
    std::printf("%s %s %lld x %lld by %lld, stride %lld: largest difference %.2e of %.3g\n", ok ? "ok  " : "FAIL",
                ggml_type_name(s.type), (long long)s.rows, (long long)s.columns, (long long)s.count, (long long)s.stride, error, size);
  }
  // Three taps of 64 channels: the windows overlap, and a layout that cannot read them in place has to get a copy.
  const Shape taps{GGML_TYPE_F32, 3 * 64, 256, 50, 64};
  std::vector<float> dense(size_t(taps.columns * taps.rows)), activations(size_t(taps.stride * (taps.count - 1) + taps.columns));
  for (auto* values : {&dense, &activations})
    for (float& v : *values) v = normal(random);
  for (const ggml_type type : {GGML_TYPE_F32, GGML_TYPE_BF16, GGML_TYPE_F16, GGML_TYPE_Q8_0, GGML_TYPE_Q4_0}) {
    Shape s = taps;
    s.type = type;
    std::vector<uint8_t> weights(ggml_row_size(type, s.columns) * size_t(s.rows));
    ggml_quantize_chunk(type, dense.data(), weights.data(), 0, s.rows, s.columns, nullptr);
    const auto want = product(device, ggml_backend_get_default_buffer_type(device.backend()), weights, activations, s, true);
    auto* layout = device.weight_buffer_type(type, s.columns, s.rows);
    const auto [error, size] = compare(want, product(device, layout, weights, activations, s, true));
    const bool ok = size > 0 && error <= 1e-2 * size;
    if (!ok) ++failures;
    std::printf("%s convolution with %s weights in %s: largest difference %.2e of %.3g\n", ok ? "ok  " : "FAIL", ggml_type_name(type),
                ggml_backend_buft_name(layout), error, size);
  }
  // The products above must have gone through the patch's kernels on every CPU that has them. The CPU is asked, not ggml:
  // a build whose compiler flags dropped a kernel would also leave the feature out of ggml's own list.
  const auto& has = vc::platform::cpu_features();
  auto* cpu = ggml_backend_get_device(device.backend());
  auto* reg = ggml_backend_dev_backend_reg(cpu);
  const auto expect = [&](ggml_type type, const char* want) {
    const char* name = ggml_backend_buft_name(device.weight_buffer_type(type));
    std::printf("%s %s weights go to %s\n", std::strcmp(name, want) ? "FAIL" : "ok  ", ggml_type_name(type), name);
    if (std::strcmp(name, want)) ++failures;
  };
  if (has.avx2 || has.asimddp) expect(GGML_TYPE_Q2_0, "CPU_REPACK");
  if ((has.avx2 && has.fma) || (has.neon && !has.sve)) expect(GGML_TYPE_F32, "CPU_F32_PANELS");
  // Other engines put F32 weights in every listed type, so no listed type may take them.
  const auto listed = reinterpret_cast<ggml_backend_dev_get_extra_bufts_t>(ggml_backend_reg_get_proc_address(reg, "ggml_backend_dev_get_extra_bufts"));
  for (auto* t = listed ? listed(cpu) : nullptr; t && *t; ++t)
    if (!std::strcmp(ggml_backend_buft_name(*t), "CPU_F32_PANELS")) std::printf("FAIL the F32 panels are listed\n"), ++failures;
  return failures != 0;
}

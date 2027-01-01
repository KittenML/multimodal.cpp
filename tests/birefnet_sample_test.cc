// The graph builders of models/media/birefnet.cc on random data: the sampling op (convolution gather, deformable,
// resize) and the direct convolution with the model's weight layout against plain loops, and the striped form against
// the whole map. The CPU part always runs. The GPU part runs when there is one (CUDA or Metal); its sampling op also
// needs a ggml with tools/ggml_cuda_birefnet.patch or ggml_metal_birefnet.patch, and is reported as not run without it.
#include "../models/media/birefnet.h"

#include <ggml-alloc.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <memory>
#include <random>
#include <string>
#include <vector>

using vc::media::kConv;
using vc::media::kDeform;
using vc::media::kResize;
using vc::media::SampleParams;

namespace {

int failures = 0;
std::mt19937 rng(7);

std::vector<float> noise(int64_t n, float low, float high) {
  std::uniform_real_distribution<float> u(low, high);
  std::vector<float> v(static_cast<size_t>(n));
  for (float& x : v) x = u(rng);
  return v;
}

struct Input {
  ggml_type type;
  std::vector<int64_t> ne;
  std::vector<float> values;
};

// One graph over the given inputs; its output as floats, or nothing when the backend does not have an op of it.
template <class Make>
std::vector<float> run(ggml_backend_t backend, const std::vector<Input>& inputs, const Make& make) {
  std::unique_ptr<ggml_context, void (*)(ggml_context*)> context(
      ggml_init({ggml_tensor_overhead() * 256 + ggml_graph_overhead(), nullptr, true}), ggml_free);
  ggml_context* c = context.get();
  std::vector<ggml_tensor*> in;
  for (const Input& i : inputs) {
    in.push_back(ggml_new_tensor(c, i.type, int(i.ne.size()), i.ne.data()));
    ggml_set_input(in.back());
  }
  ggml_tensor* out = make(c, in);
  ggml_set_output(out);
  ggml_cgraph* graph = ggml_new_graph(c);
  ggml_build_forward_expand(graph, out);
  for (int i = 0; i < ggml_graph_n_nodes(graph); ++i)
    if (!ggml_backend_supports_op(backend, ggml_graph_node(graph, i))) return {};
  std::unique_ptr<ggml_gallocr, void (*)(ggml_gallocr_t)> allocator(
      ggml_gallocr_new(ggml_backend_get_default_buffer_type(backend)), ggml_gallocr_free);
  if (!ggml_gallocr_alloc_graph(allocator.get(), graph)) return {};
  for (size_t i = 0; i < inputs.size(); ++i) {
    if (inputs[i].type == GGML_TYPE_F32) {
      ggml_backend_tensor_set(in[i], inputs[i].values.data(), 0, ggml_nbytes(in[i]));
    } else {
      std::vector<ggml_fp16_t> half(inputs[i].values.size());
      ggml_fp32_to_fp16_row(inputs[i].values.data(), half.data(), int64_t(half.size()));
      ggml_backend_tensor_set(in[i], half.data(), 0, ggml_nbytes(in[i]));
    }
  }
  if (ggml_backend_graph_compute(backend, graph) != GGML_STATUS_SUCCESS) return {};
  std::vector<float> result(size_t(ggml_nelements(out)));
  if (out->type == GGML_TYPE_F32) {
    ggml_backend_tensor_get(out, result.data(), 0, ggml_nbytes(out));
  } else {
    std::vector<ggml_fp16_t> half(result.size());
    ggml_backend_tensor_get(out, half.data(), 0, ggml_nbytes(out));
    ggml_fp16_to_fp32_row(half.data(), result.data(), int64_t(half.size()));
  }
  return result;
}

void check(const char* what, const char* where, const std::vector<float>& got, const std::vector<float>& want,
           float tolerance) {
  float worst = INFINITY, scale = 0;
  if (got.size() == want.size()) {
    worst = 0;
    for (size_t i = 0; i < want.size(); ++i) {
      scale = std::max(scale, std::abs(want[i]));
      if (!(std::abs(got[i] - want[i]) <= worst)) worst = std::abs(got[i] - want[i]);  // a NaN stays
    }
  }
  const bool ok = worst <= tolerance * scale;
  std::printf("%s %-34s %-8s max |d| %.2e of %.2e\n", ok ? "ok  " : "FAIL", what, where, worst, scale);
  failures += !ok;
}

struct Sample {
  const char* name;
  int mode, C, W, H, k, pad, stride, out_w, out_h, first, count;
};

std::vector<float> sample_reference(const Sample& s, const std::vector<float>& x, const std::vector<float>& offsets,
                                    const std::vector<float>& modulation) {
  const auto texel = [&](int y, int u, int c) {
    return y >= 0 && y < s.H && u >= 0 && u < s.W ? x[size_t((y * s.W + u) * s.C + c)] : 0.0f;
  };
  const int taps = s.k * s.k;
  std::vector<float> out;
  for (int i = 0; i < s.count; ++i) {
    const int index = s.first + i, Y = index / s.out_w, X = index % s.out_w;
    for (int tap = 0; tap < taps; ++tap)
      for (int c = 0; c < s.C; ++c) {
        if (s.mode == kConv) {
          out.push_back(texel(Y * s.stride - s.pad + tap / s.k, X * s.stride - s.pad + tap % s.k, c));
          continue;
        }
        float y, u, m = 1;
        if (s.mode == kDeform) {
          y = float(Y - s.pad + tap / s.k) + offsets[size_t(i * 2 * taps + 2 * tap)];
          u = float(X - s.pad + tap % s.k) + offsets[size_t(i * 2 * taps + 2 * tap + 1)];
          m = modulation[size_t(i * taps + tap)];
        } else {
          y = float(Y) * (float(s.H - 1) / float(s.out_h - 1));
          u = float(X) * (float(s.W - 1) / float(s.out_w - 1));
        }
        const int y0 = int(std::floor(y)), u0 = int(std::floor(u));
        const float wy = y - float(y0), wu = u - float(u0);
        out.push_back(m * ((1 - wy) * ((1 - wu) * texel(y0, u0, c) + wu * texel(y0, u0 + 1, c)) +
                           wy * ((1 - wu) * texel(y0 + 1, u0, c) + wu * texel(y0 + 1, u0 + 1, c))));
      }
  }
  return out;
}

void test_sample(ggml_backend_t backend, bool gpu, const Sample& s) {
  const int taps = s.k * s.k;
  const auto x = noise(int64_t(s.C) * s.W * s.H, -1, 1);
  // Offsets reach past every border.
  const auto offsets = noise(int64_t(2) * taps * s.count, -4, 4);
  const auto modulation = noise(int64_t(taps) * s.count, 0, 2);
  const auto want = sample_reference(s, x, offsets, modulation);
  std::vector<Input> inputs{{GGML_TYPE_F32, {s.C, s.W, s.H}, x}};
  if (s.mode == kDeform) {
    inputs.push_back({GGML_TYPE_F32, {2 * taps, s.count}, offsets});
    inputs.push_back({GGML_TYPE_F32, {taps, s.count}, modulation});
  }
  const SampleParams params{s.mode, s.k, s.pad, s.stride, s.first, s.out_w, s.out_h};
  for (const ggml_type type : {GGML_TYPE_F32, GGML_TYPE_F16}) {
    if (type == GGML_TYPE_F16 && (!gpu || s.mode == kResize)) continue;  // F16 output is a GPU gather's only
    const auto got = run(backend, inputs, [&](ggml_context* c, const std::vector<ggml_tensor*>& in) {
      return vc::media::birefnet_sample(c, gpu, params, in[0], s.count, type, s.mode == kDeform ? in[1] : nullptr,
                                        s.mode == kDeform ? in[2] : nullptr);
    });
    const char* where = !gpu ? "cpu" : type == GGML_TYPE_F16 ? "gpu f16" : "gpu";
    if (gpu && got.empty()) {
      std::printf("NOT RUN %s on %s: this ggml has no BiRefNet sampling kernel\n", s.name, where);
      continue;
    }
    check(s.name, where, got, want, type == GGML_TYPE_F16 ? 1e-3f : 1e-5f);
  }
}

struct Conv {
  const char* name;
  int C, W, H, k, out_channels;
  bool bias;
};

void test_conv(ggml_backend_t backend, bool gpu, const Conv& s) {
  const int column = s.C * s.k * s.k, pad = s.k / 2;
  const auto w = noise(int64_t(column) * s.out_channels, -1, 1);
  const auto bias = noise(s.out_channels, -1, 1);
  const auto x = noise(int64_t(s.W) * s.H * s.C, -1, 1);  // [W, H, C]: x fastest
  std::vector<float> want;
  for (int o = 0; o < s.out_channels; ++o)
    for (int Y = 0; Y < s.H; ++Y)
      for (int X = 0; X < s.W; ++X) {
        float sum = s.bias ? bias[size_t(o)] : 0.0f;
        for (int ky = 0; ky < s.k; ++ky)
          for (int kx = 0; kx < s.k; ++kx) {
            const int y = Y - pad + ky, u = X - pad + kx;
            if (y < 0 || y >= s.H || u < 0 || u >= s.W) continue;
            for (int c = 0; c < s.C; ++c)
              sum += w[size_t(o * column + (ky * s.k + kx) * s.C + c)] * x[size_t((c * s.H + y) * s.W + u)];
          }
        want.push_back(sum);
      }
  for (const ggml_type type : {GGML_TYPE_F32, GGML_TYPE_F16}) {
    std::vector<Input> inputs{{type, {column, s.out_channels}, w}, {GGML_TYPE_F32, {s.W, s.H, s.C}, x}};
    if (s.bias) inputs.push_back({GGML_TYPE_F32, {s.out_channels}, bias});
    const auto got = run(backend, inputs, [&](ggml_context* c, const std::vector<ggml_tensor*>& in) {
      return vc::media::birefnet_direct_conv(c, in[0], s.bias ? in[2] : nullptr, in[1], s.k);
    });
    const char* where = !gpu ? (type == GGML_TYPE_F16 ? "cpu f16" : "cpu") : type == GGML_TYPE_F16 ? "gpu f16" : "gpu";
    // Metal's convolution multiplies in F16 whatever the types.
    const bool half_maths =
        type == GGML_TYPE_F16 || std::string(ggml_backend_name(backend)).rfind("MTL", 0) == 0;
    check(s.name, where, got, want, half_maths ? 3e-3f : 1e-5f);
  }
}

// The full-resolution path's two 3 x 3 layers and 1 x 1 in stripes, against the same layers over the whole map.
void test_stripes(ggml_backend_t backend, bool gpu) {
  const int W = 17, H = 24;
  const std::vector<Input> inputs{{GGML_TYPE_F32, {W, H, 3}, noise(int64_t(W) * H * 3, -1, 1)},
                                  {GGML_TYPE_F32, {27, 5}, noise(27 * 5, -1, 1)},
                                  {GGML_TYPE_F32, {45, 4}, noise(45 * 4, -1, 1)},
                                  {GGML_TYPE_F32, {4, 1}, noise(4, -1, 1)}};
  const auto layers = [](ggml_context* c, const std::vector<ggml_tensor*>& in, ggml_tensor* x) {
    x = vc::media::birefnet_direct_conv(c, in[1], nullptr, x, 3);
    x = vc::media::birefnet_direct_conv(c, in[2], nullptr, x, 3);
    return vc::media::birefnet_direct_conv(c, in[3], nullptr, x, 1);
  };
  const auto whole =
      run(backend, inputs, [&](ggml_context* c, const std::vector<ggml_tensor*>& in) { return layers(c, in, in[0]); });
  const auto striped = run(backend, inputs, [&](ggml_context* c, const std::vector<ggml_tensor*>& in) {
    return vc::media::birefnet_in_stripes(c, in[0], 4, 2, [&](ggml_tensor* x) { return layers(c, in, x); });
  });
  check("four stripes, two rows of halo", gpu ? "gpu" : "cpu", striped, whole, 1e-5f);
}

}  // namespace

int main() {
  if (const char* dir = std::getenv("BIREFNET_GGML_DIR"))
    ggml_backend_load_all_from_path(dir);
  else
    ggml_backend_load_all();
  // name, mode, C, W, H, k, pad, stride, out_w, out_h, first, count
  const Sample samples[] = {
      {"gather 3x3, part of the map", kConv, 5, 7, 4, 3, 1, 1, 7, 4, 3, 20},
      {"gather 4x4 stride 4", kConv, 3, 16, 8, 4, 0, 4, 4, 2, 0, 8},
      {"gather 7x7, columns over 256", kConv, 64, 9, 11, 7, 3, 1, 9, 11, 0, 99},
      {"deformable 1x1", kDeform, 64, 6, 5, 1, 0, 1, 6, 5, 0, 30},
      {"deformable 7x7", kDeform, 8, 9, 11, 7, 3, 1, 9, 11, 5, 90},
      {"resize up", kResize, 3, 4, 5, 1, 0, 1, 11, 7, 0, 77},
      {"resize down", kResize, 2, 13, 9, 1, 0, 1, 5, 3, 0, 15},
  };
  const Conv convs[] = {
      {"direct 3x3, 3 -> 64", 3, 37, 21, 3, 64, true},
      {"direct 3x3, 64 -> 24", 64, 19, 40, 3, 24, true},
      {"direct 1x1, 24 -> 1, no bias", 24, 33, 17, 1, 1, false},
  };
  for (const bool gpu : {false, true}) {
    std::unique_ptr<ggml_backend, void (*)(ggml_backend_t)> backend(
        ggml_backend_init_by_type(gpu ? GGML_BACKEND_DEVICE_TYPE_GPU : GGML_BACKEND_DEVICE_TYPE_CPU, nullptr),
        ggml_backend_free);
    if (!backend) {
      std::puts(gpu ? "NOT RUN the GPU part: no GPU" : "FAIL no CPU backend");
      failures += !gpu;
      continue;
    }
    for (const Sample& s : samples) test_sample(backend.get(), gpu, s);
    for (const Conv& s : convs) test_conv(backend.get(), gpu, s);
    test_stripes(backend.get(), gpu);
  }
  return failures != 0;
}

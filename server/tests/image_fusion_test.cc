// The chains that ggml runs in one pass for the image transformers must give the same bits as one operation after the other on
// AMD GPUs, and the same values but for the last bits on NVIDIA GPUs. An intermediate result that is also an output cannot be
// left out, so every chain runs with and without those.
#include <ggml-alloc.h>
#include <ggml-backend.h>
#include <ggml.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <functional>
#include <initializer_list>
#include <random>
#include <utility>
#include <vector>

namespace {

constexpr int64_t kTokens = 512;

class Chain {
 public:
  explicit Chain(ggml_context* context) : context(context) {}
  ggml_tensor* input(ggml_type type, int64_t a, int64_t b = 1, int64_t c = 1, int64_t d = 1) {
    inputs.push_back(ggml_new_tensor_4d(context, type, a, b, c, d));
    return inputs.back();
  }
  ggml_tensor* step(ggml_tensor* tensor) {
    steps.push_back(tensor);
    return tensor;
  }
  ggml_context* context;
  std::vector<ggml_tensor*> inputs, steps;
};

void fill(ggml_tensor* tensor, std::mt19937& random) {
  std::normal_distribution<float> normal;
  std::vector<float> values(size_t(ggml_nelements(tensor)));
  for (auto& value : values) value = normal(random);
  std::vector<char> bytes(ggml_nbytes(tensor));
  if (tensor->type == GGML_TYPE_I32) {
    for (size_t i = 0; i < values.size(); ++i) reinterpret_cast<int32_t*>(bytes.data())[i] = int32_t(40 * values[i]);
  } else if (tensor->type == GGML_TYPE_F32) {
    std::copy_n(reinterpret_cast<const char*>(values.data()), bytes.size(), bytes.data());
  } else {
    ggml_quantize_chunk(tensor->type, values.data(), bytes.data(), 0, ggml_nrows(tensor), tensor->ne[0], nullptr);
  }
  ggml_backend_tensor_set(tensor, bytes.data(), 0, bytes.size());
}

int failures = 0;

// allowed: the largest difference, relative to the largest value
void check(ggml_backend_t backend, const char* name, float allowed, const std::function<ggml_tensor*(Chain&)>& build) {
  std::vector<float> results[2];
  for (const bool separate : {false, true}) {
    auto* context = ggml_init({size_t(1) << 20, nullptr, true});
    Chain chain(context);
    auto* result = ggml_cast(context, build(chain), GGML_TYPE_F32);
    if (separate)
      for (auto* step : chain.steps) ggml_set_output(step);
    auto* graph = ggml_new_graph(context);
    ggml_build_forward_expand(graph, result);
    auto* buffer = ggml_backend_alloc_ctx_tensors(context, backend);
    std::mt19937 random(1);
    for (auto* input : chain.inputs) fill(input, random);
    if (!buffer || ggml_backend_graph_compute(backend, graph) != GGML_STATUS_SUCCESS) {
      std::printf("FAIL %s: did not run\n", name);
      ++failures;
    } else {
      auto& values = results[separate];
      values.resize(size_t(ggml_nelements(result)));
      ggml_backend_tensor_get(result, values.data(), 0, ggml_nbytes(result));
    }
    ggml_backend_buffer_free(buffer);
    ggml_free(context);
  }
  float largest = 0, difference = 0;
  for (size_t i = 0; i < std::min(results[0].size(), results[1].size()); ++i) {
    largest = std::max(largest, std::fabs(results[1][i]));
    const float apart = std::fabs(results[0][i] - results[1][i]);
    difference = std::isnan(apart) ? INFINITY : std::max(difference, apart);
  }
  if (!(largest > 0 && difference <= allowed * largest)) {
    std::printf("FAIL %s: differs by %g of %g\n", name, difference, largest);
    ++failures;
  }
}

ggml_tensor* product(Chain& chain, ggml_tensor* input, int64_t outputs, ggml_type type) {
  auto* result = ggml_mul_mat(chain.context, chain.input(type, input->ne[0], outputs), input);
  if (type == GGML_TYPE_BF16) {
    ggml_prec_set_acc(result, GGML_PREC_BF16);
  } else {
    ggml_prec_set_src(result, GGML_PREC_F16, 1);
  }
  return chain.step(result);
}

// RMS norm, scale and rotations of attention heads: three rotations of separate channels, or one with four axes. ggml always
// runs the norm, the scale and the first rotation together, so those are not steps.
ggml_tensor* rotated(Chain& chain, ggml_tensor* heads) {
  auto* result = ggml_mul(chain.context, ggml_rms_norm(chain.context, heads, 1e-6f), chain.input(GGML_TYPE_F32, heads->ne[0]));
  int offset = 0;
  for (const int channels : {16, 56, 56}) {
    if (offset) chain.step(result);
    result = ggml_rope_ext(chain.context, result, chain.input(GGML_TYPE_I32, kTokens), nullptr, channels, GGML_ROPE_TYPE_NORMAL, 0,
                           10000.0f, 1.0f, 0.0f, 1.0f, 0.0f, 0.0f);
    ggml_rope_set_offset(result, offset);
    offset += channels;
  }
  return result;
}

ggml_tensor* rotated(Chain& chain, bool axes_at_once, int64_t heads = 24) {
  constexpr int64_t width = 128;
  if (!axes_at_once) return rotated(chain, chain.input(GGML_TYPE_F32, width, heads, kTokens));
  auto* context = chain.context;
  auto* rows = chain.input(GGML_TYPE_F32, 3 * width * heads, kTokens);  // a third of every row
  auto* result = ggml_view_3d(context, rows, width, heads, kTokens, width * rows->nb[0], rows->nb[1], 0);
  result = ggml_mul(context, ggml_rms_norm(context, result, 1e-6f), chain.input(GGML_TYPE_F32, width));
  int sections[4] = {16, 16, 16, 16};
  auto* factors = ggml_exp(context, chain.input(GGML_TYPE_F32, width / 2));
  return ggml_rope_multi(context, result, chain.input(GGML_TYPE_I32, 4 * kTokens), factors, width, sections, GGML_ROPE_TYPE_MROPE,
                         0, 2000.0f, 1.0f, 0.0f, 1.0f, 0.0f, 0.0f);
}

void transformer(ggml_backend_t backend) {
  for (const bool axes : {false, true}) {
    check(backend, "rotated heads", 0, [&](Chain& chain) { return rotated(chain, axes); });
    check(backend, "rotated heads, not a multiple of 8", 0, [&](Chain& chain) { return rotated(chain, axes, 30); });
    check(backend, "rotated heads in F16", 0,
          [&](Chain& chain) { return ggml_cast(chain.context, chain.step(rotated(chain, axes)), GGML_TYPE_F16); });
    check(backend, "rotated heads behind a prefix", 0, [&](Chain& chain) {
      auto* prefix = chain.input(GGML_TYPE_F16, 128, 24, 40);
      auto* heads = chain.step(ggml_cast(chain.context, chain.step(rotated(chain, axes)), GGML_TYPE_F16));
      return ggml_concat(chain.context, prefix, heads, 2);
    });
  }
  check(backend, "heads behind a prefix", 0, [](Chain& chain) {
    auto* prefix = chain.input(GGML_TYPE_F16, 128, 24, 40);
    auto* heads = chain.step(ggml_cast(chain.context, chain.input(GGML_TYPE_F32, 128, 24, kTokens), GGML_TYPE_F16));
    return ggml_concat(chain.context, prefix, heads, 2);
  });
  check(backend, "layer norm in BF16", 0, [](Chain& chain) {
    auto* normalized = chain.step(ggml_norm(chain.context, chain.input(GGML_TYPE_F32, 4096, kTokens), 1e-6f));
    return ggml_cast(chain.context, chain.step(ggml_mul(chain.context, normalized, chain.input(GGML_TYPE_F32, 4096))), GGML_TYPE_BF16);
  });
  check(backend, "SwiGLU in BF16", 0, [](Chain& chain) {
    auto* gate = chain.input(GGML_TYPE_F32, 12288, kTokens);
    auto* up = chain.input(GGML_TYPE_F32, 12288, kTokens);
    return ggml_cast(chain.context, chain.step(ggml_swiglu_split(chain.context, gate, up)), GGML_TYPE_BF16);
  });
  check(backend, "gated residual", 0, [](Chain& chain) {
    auto* residual = chain.input(GGML_TYPE_F32, 4096, kTokens);
    auto* state = chain.input(GGML_TYPE_F32, 4096, kTokens);
    auto* gated = chain.step(ggml_mul(chain.context, chain.input(GGML_TYPE_F32, 4096, kTokens), chain.input(GGML_TYPE_F32, 4096)));
    return ggml_cpy(chain.context, chain.step(ggml_add(chain.context, residual, gated)), state);
  });
  for (const auto type : {GGML_TYPE_BF16, GGML_TYPE_F16, GGML_TYPE_Q8_0, GGML_TYPE_Q4_0}) {
    check(backend, "product and gated residual", 0, [&](Chain& chain) {
      auto* residual = chain.input(GGML_TYPE_F32, 3072, kTokens);
      auto* update = product(chain, chain.input(GGML_TYPE_F32, 3072, kTokens), 3072, type);
      return ggml_add(chain.context, residual, chain.step(ggml_mul(chain.context, update, chain.input(GGML_TYPE_F32, 3072))));
    });
    // the activation may differ in the last bit of FP32, which can round it to the next value in F16
    check(backend, "SwiGLU, product, sum and gated residual", 1e-4f, [&](Chain& chain) {
      auto* residual = chain.input(GGML_TYPE_F32, 3072, kTokens);
      auto* attention = chain.input(GGML_TYPE_F32, 3072, kTokens);
      auto* activated = chain.step(ggml_swiglu(chain.context, chain.input(GGML_TYPE_F32, 18432, kTokens)));
      auto* update = chain.step(ggml_add(chain.context, attention, product(chain, activated, 3072, type)));
      return ggml_add(chain.context, residual, chain.step(ggml_mul(chain.context, update, chain.input(GGML_TYPE_F32, 3072))));
    });
  }
}

// The same for the products with F16 sums of NVIDIA GPUs, which read F16 activations.
void f16_sums(ggml_backend_t backend) {
  const auto product = [](Chain& chain, ggml_tensor* input, int64_t outputs) {
    auto* result = ggml_mul_mat(chain.context, chain.input(GGML_TYPE_F16, input->ne[0], outputs), input);
    ggml_prec_set_acc(result, GGML_PREC_F16);
    return chain.step(result);
  };
  const auto scaled_norm = [](Chain& chain) {
    auto* normalized = chain.step(ggml_norm(chain.context, chain.input(GGML_TYPE_F32, 4096, kTokens), 1e-6f));
    return chain.step(ggml_mul(chain.context, normalized, chain.input(GGML_TYPE_F32, 4096)));
  };
  check(backend, "norm, two products and their SwiGLU", 1e-3f, [&](Chain& chain) {
    auto* features = scaled_norm(chain);
    auto* gate = product(chain, features, 12288);
    auto* result = ggml_swiglu_split(chain.context, gate, product(chain, features, 12288));
    result->src[2] = features;  // nothing else may be placed there before the last node
    return result;
  });
  check(backend, "norm, products and heads behind a prefix", 1e-3f, [&](Chain& chain) {
    auto* context = chain.context;
    auto* features = scaled_norm(chain);
    const auto heads = [&](ggml_tensor* rows) { return ggml_reshape_3d(context, rows, 128, 32, kTokens); };
    const auto behind = [&](ggml_tensor* rows, ggml_tensor* input) {
      auto* result = ggml_concat(context, chain.input(GGML_TYPE_F16, 128, 32, 40), chain.step(ggml_cast(context, rows, GGML_TYPE_F16)), 2);
      result->src[2] = input;
      return result;
    };
    auto* projected = product(chain, features, 4096);
    auto* keys = behind(chain.step(rotated(chain, heads(projected))), projected);
    auto* values = behind(heads(product(chain, features, 4096)), features);
    return ggml_concat(context, chain.step(keys), chain.step(values), 2);
  });
  check(backend, "product, gated residual and copy", 1e-3f, [&](Chain& chain) {
    auto* context = chain.context;
    auto* state = chain.input(GGML_TYPE_F32, 4096, kTokens);
    auto* update = product(chain, chain.input(GGML_TYPE_F32, 4096, kTokens), 4096);
    auto* sum = chain.step(ggml_add(context, state, chain.step(ggml_mul(context, update, chain.input(GGML_TYPE_F32, 4096)))));
    return ggml_cpy(context, sum, state);
  });
  check(backend, "SwiGLU and product", 1e-3f, [&](Chain& chain) {
    auto* gate = chain.input(GGML_TYPE_F32, 12288, kTokens);
    return product(chain, chain.step(ggml_swiglu_split(chain.context, gate, chain.input(GGML_TYPE_F32, 12288, kTokens))), 4096);
  });
  for (const auto type : {GGML_TYPE_F32, GGML_TYPE_F16}) {
    for (const int64_t size : {1, 3}) {
      for (const int stride : {1, 2}) {
        for (const int64_t filters : {144, 192, 200, 576}) {
          check(backend, "convolution, factor and bias", 2e-3f, [&](Chain& chain) {
            auto* context = chain.context;
            auto* image = chain.input(GGML_TYPE_F32, 60, 43, 72);
            auto* mapped = ggml_conv_2d_direct(context, chain.input(type, size, size, 72, filters), image, stride, stride, int(size / 2), int(size / 2), 1, 1);
            ggml_prec_set_acc(mapped, GGML_PREC_F16);
            chain.step(mapped);
            if (stride == 1) mapped = chain.step(ggml_scale(context, mapped, 1024.0f));
            return ggml_add(context, mapped, ggml_reshape_3d(context, chain.input(GGML_TYPE_F32, filters), 1, 1, filters));
          });
        }
      }
    }
  }
}

// F16 weights with BF16 in and out (tools/ggml_cuda_dit_ops.patch) against the same products in FP32. One row of the input
// is far above the F16 range: the kernel scales every row, so nothing overflows.
void bfloat16_products(ggml_backend_t backend) {
  auto* device = ggml_backend_get_device(backend);
  const auto fast = reinterpret_cast<bool (*)(ggml_backend_dev_t)>(
      ggml_backend_reg_get_proc_address(ggml_backend_dev_backend_reg(device), "ggml_backend_dev_fast_f16_sums"));
  if (!fast || !fast(device)) return;  // the graph is only built for these GPUs
  constexpr int64_t rows = 301;
  for (const auto [values, outputs] : {std::pair<int64_t, int64_t>{3840, 4096}, {10240, 512}}) {
    auto* context = ggml_init({size_t(1) << 20, nullptr, true});
    auto* weight = ggml_new_tensor_2d(context, GGML_TYPE_F16, values, outputs);
    auto* input = ggml_new_tensor_2d(context, GGML_TYPE_BF16, values, rows);
    auto* weight32 = ggml_new_tensor_2d(context, GGML_TYPE_F32, values, outputs);
    auto* input32 = ggml_new_tensor_2d(context, GGML_TYPE_F32, values, rows);
    auto* narrow = ggml_mul_mat(context, weight, input);
    narrow->type = GGML_TYPE_BF16;
    narrow->nb[0] = ggml_type_size(narrow->type);
    for (int d = 1; d < GGML_MAX_DIMS; ++d) narrow->nb[d] = narrow->nb[d - 1] * narrow->ne[d - 1];
    ggml_prec_set_acc(narrow, GGML_PREC_F16);
    auto* result = ggml_cast(context, narrow, GGML_TYPE_F32);
    auto* reference = ggml_mul_mat(context, weight32, input32);
    ggml_set_output(result);
    ggml_set_output(reference);
    auto* graph = ggml_new_graph(context);
    ggml_build_forward_expand(graph, result);
    ggml_build_forward_expand(graph, reference);
    auto* buffer = ggml_backend_alloc_ctx_tensors(context, backend);
    std::mt19937 random(1);
    std::normal_distribution<float> normal;
    const auto fill_both = [&](ggml_tensor* small, ggml_tensor* wide, float last_row) {
      std::vector<float> data(size_t(ggml_nelements(wide)));
      std::vector<ggml_bf16_t> bfloats(data.size());
      for (size_t i = 0; i < data.size(); ++i)
        data[i] = normal(random) * (int64_t(i) / values == ggml_nrows(wide) - 1 ? last_row : 1.0f);
      ggml_fp32_to_bf16_row(data.data(), bfloats.data(), int64_t(data.size()));
      ggml_bf16_to_fp32_row(bfloats.data(), data.data(), int64_t(data.size()));  // both hold the BF16 values
      ggml_backend_tensor_set(wide, data.data(), 0, ggml_nbytes(wide));
      if (small->type == GGML_TYPE_BF16) {
        ggml_backend_tensor_set(small, bfloats.data(), 0, ggml_nbytes(small));
      } else {
        std::vector<ggml_fp16_t> halves(data.size());
        ggml_fp32_to_fp16_row(data.data(), halves.data(), int64_t(data.size()));
        ggml_backend_tensor_set(small, halves.data(), 0, ggml_nbytes(small));
      }
    };
    fill_both(weight, weight32, 1.0f);
    fill_both(input, input32, 1e5f);
    double error = INFINITY;
    if (buffer && ggml_backend_graph_compute(backend, graph) == GGML_STATUS_SUCCESS) {
      std::vector<float> got(size_t(ggml_nelements(result))), want(got.size());
      ggml_backend_tensor_get(result, got.data(), 0, ggml_nbytes(result));
      ggml_backend_tensor_get(reference, want.data(), 0, ggml_nbytes(reference));
      error = 0;
      for (int64_t row = 0; row < rows; ++row) {  // each row against its own size
        double difference = 0, size = 0;
        for (int64_t i = row * outputs; i < (row + 1) * outputs; ++i)
          difference += std::pow(double(got[i]) - want[i], 2), size += std::pow(double(want[i]), 2);
        const double relative = std::sqrt(difference / size);
        error = std::isnan(relative) ? INFINITY : std::max(error, relative);
      }
    }
    std::printf("BF16 product %lld x %lld: largest relative error of a row %.2g\n", (long long) values, (long long) outputs, error);
    if (!(error < 0.01)) ++failures;
    ggml_backend_buffer_free(buffer);
    ggml_free(context);
  }
}

// The passes of the decoder round in another order, so their results may differ in the last bits.
void decoder(ggml_backend_t backend) {
  for (const int64_t channels : {144, 1152}) {
    check(backend, "channel norm and SiLU", 1e-6f, [&](Chain& chain) {
      auto* context = chain.context;
      auto* image = chain.input(GGML_TYPE_F32, 64, 48, channels);
      auto* rows = chain.step(ggml_cont(context, ggml_permute(context, image, 1, 2, 0, 3)));
      rows = chain.step(ggml_mul(context, chain.step(ggml_rms_norm(context, rows, 1e-24f)), chain.input(GGML_TYPE_F32, channels)));
      return ggml_silu(context, chain.step(ggml_cont(context, ggml_permute(context, rows, 2, 0, 1, 3))));
    });
  }
  for (const int64_t size : {1, 3}) {
    for (const int stride : {1, 2}) {
      check(backend, "convolution and bias", 1e-5f, [&](Chain& chain) {
        auto* context = chain.context;
        auto* kernel = chain.input(GGML_TYPE_F32, size, size, 144, 288);
        auto* image = chain.input(GGML_TYPE_F32, 128, 96, 144);
        auto* mapped = chain.step(ggml_conv_2d_direct(context, kernel, image, stride, stride, int(size / 2), int(size / 2), 1, 1));
        if (stride == 1) mapped = chain.step(ggml_scale(context, mapped, 1024.0f));
        return ggml_add(context, mapped, chain.input(GGML_TYPE_F32, 1, 1, 288));
      });
    }
  }
}

// ----- the maps of a VAE (tools/image_ggml_hip_wmma.patch) against the plain operations on FP32 planes -----

ggml_tensor* map_op(ggml_context* context, const char* id, ggml_type type, std::vector<int64_t> shape, std::vector<ggml_tensor*> inputs,
                    std::vector<int32_t> parameters = {}) {
  auto* node = ggml_custom_4d(context, type, shape[0], shape[1], shape[2], 1, inputs.data(), int(inputs.size()), nullptr, 1, const_cast<char*>(id));
  std::copy(parameters.begin(), parameters.end(), node->op_params + GGML_INTERNAL_OP_PARAMS);
  return node;
}

// [channels, width, height] -> FP32 [width, height, channels]
ggml_tensor* planes(ggml_context* context, ggml_tensor* map) {
  return ggml_cont(context, ggml_permute(context, ggml_cast(context, map, GGML_TYPE_F32), 2, 0, 1, 3));
}

// build returns the result of the maps and that of the plain operations, both in planes. It gets the input as a BF16 map and
// the same values in planes. allowed: the largest root mean square error, relative to the result.
void same(ggml_backend_t backend, const char* name, float allowed, std::vector<int64_t> shape,
          const std::function<std::pair<ggml_tensor*, ggml_tensor*>(Chain&, ggml_tensor*, ggml_tensor*)>& build) {
  auto* context = ggml_init({size_t(1) << 20, nullptr, true});
  Chain chain(context);
  auto* map = ggml_scale(context, ggml_cast(context, chain.input(GGML_TYPE_BF16, shape[0], shape[1], shape[2]), GGML_TYPE_F32), 1.0f);
  map = ggml_cast(context, map, GGML_TYPE_BF16);
  auto [ours, plain] = build(chain, map, planes(context, map));
  ggml_set_output(ours);
  ggml_set_output(plain);
  auto* graph = ggml_new_graph(context);
  ggml_build_forward_expand(graph, plain);  // first: ours may write over the map
  ggml_build_forward_expand(graph, ours);
  auto* buffer = ggml_backend_alloc_ctx_tensors(context, backend);
  std::mt19937 random(1);
  for (auto* input : chain.inputs) fill(input, random);
  double error = INFINITY;
  if (buffer && ggml_are_same_shape(ours, plain) && ggml_backend_graph_compute(backend, graph) == GGML_STATUS_SUCCESS) {
    std::vector<float> got(size_t(ggml_nelements(ours))), want(got.size());
    ggml_backend_tensor_get(ours, got.data(), 0, ggml_nbytes(ours));
    ggml_backend_tensor_get(plain, want.data(), 0, ggml_nbytes(plain));
    double difference = 0, size = 0;
    for (size_t i = 0; i < got.size(); ++i) difference += std::pow(double(got[i]) - want[i], 2), size += std::pow(double(want[i]), 2);
    error = size > 0 ? std::sqrt(difference / size) : INFINITY;
  }
  if (!(error < allowed)) {
    std::printf("FAIL %s, %lld channels, %lld x %lld: relative error %g\n", name, (long long) shape[0], (long long) shape[1], (long long) shape[2], error);
    ++failures;
  }
  ggml_backend_buffer_free(buffer);
  ggml_free(context);
}

void maps(ggml_backend_t backend) {
  const float epsilon = 1e-6f;
  int32_t epsilon_bits;
  std::memcpy(&epsilon_bits, &epsilon, sizeof(epsilon_bits));
  const auto statistics = [&](ggml_context* context, ggml_tensor* map) {
    return map_op(context, "ggml_internal_map_stats", GGML_TYPE_F32, {2, (map->ne[1] * map->ne[2] + 511) / 512 + 1, 32}, {map}, {epsilon_bits});
  };
  {
    auto* context = ggml_init({8 * ggml_tensor_overhead(), nullptr, true});
    const bool supported = ggml_backend_supports_op(backend, statistics(context, ggml_new_tensor_3d(context, GGML_TYPE_BF16, 128, 64, 64)));
    ggml_free(context);
    if (!supported) return void(std::puts("no map operations on this GPU"));
  }
  const auto one_each = [](ggml_context* context, ggml_tensor* values) { return ggml_reshape_3d(context, values, 1, 1, values->ne[0]); };
  for (const auto& shape : {std::vector<int64_t>{128, 61, 47}, {256, 128, 96}, {512, 9, 7}}) {
    for (const bool silu : {false, true}) {
      for (const bool in_place : {false, true}) {
        if (in_place && !silu) continue;
        same(backend, silu ? in_place ? "group norm and SiLU in place" : "group norm and SiLU" : "group norm", silu ? 1e-3f : 1e-5f, shape,
             [&](Chain& chain, ggml_tensor* map, ggml_tensor* image) {
               auto* context = chain.context;
               auto* scale = chain.input(GGML_TYPE_F32, shape[0]);
               auto* shift = chain.input(GGML_TYPE_F32, shape[0]);
               auto* norm = map_op(context, "ggml_internal_map_norm", silu ? GGML_TYPE_F16 : GGML_TYPE_F32, shape,
                                   {map, scale, shift, statistics(context, map)}, {silu});
               if (in_place) norm->view_src = map;
               auto* plain = ggml_mul(context, ggml_group_norm(context, image, 32, epsilon), one_each(context, scale));
               plain = ggml_add(context, plain, one_each(context, shift));
               return std::pair{planes(context, norm), silu ? ggml_silu(context, plain) : plain};
             });
      }
    }
    for (const auto type : {GGML_TYPE_BF16, GGML_TYPE_F16, GGML_TYPE_F32}) {
      for (const auto [size, stride, outputs] : {std::array<int64_t, 3>{1, 1, 128}, {3, 1, 128}, {3, 1, 256}, {3, 2, 128}, {3, 1, 512}}) {
        for (const bool sum : {false, true}) {
          if (stride == 2 && (shape[1] % 2 || shape[2] % 2)) continue;
          same(backend, sum ? "map convolution over its shortcut" : "map convolution", 5e-3f, shape,
               [&](Chain& chain, ggml_tensor* map, ggml_tensor* image) {
                 auto* context = chain.context;
                 auto* kernel = chain.input(type, size, size, shape[0], outputs);
                 auto* bias = chain.input(GGML_TYPE_F32, outputs);
                 auto* weights = map_op(context, "ggml_internal_map_weights", GGML_TYPE_F16, {size * size * shape[0], outputs, 1}, {kernel});
                 std::vector<ggml_tensor*> inputs{weights, map, bias};
                 const int64_t width = shape[1] / stride, height = shape[2] / stride;
                 auto* shortcut = sum ? ggml_cast(context, ggml_scale(context, ggml_cast(context, chain.input(GGML_TYPE_BF16, outputs, width, height), GGML_TYPE_F32), 32.0f), GGML_TYPE_BF16) : nullptr;
                 auto* added = sum ? planes(context, shortcut) : nullptr;
                 if (sum) inputs.push_back(shortcut);
                 auto* mapped = map_op(context, "ggml_internal_map_conv", GGML_TYPE_BF16, {outputs, width, height}, inputs,
                                       {int(size), int(stride), stride == 1 ? int(size / 2) : 0});
                 if (sum) mapped->view_src = shortcut;
                 auto* wide = type == GGML_TYPE_F32 ? kernel : ggml_cast(context, kernel, GGML_TYPE_F32);
                 auto* padded = stride == 2 ? ggml_pad(context, image, 1, 1, 0, 0) : image;
                 const int border = stride == 1 ? int(size / 2) : 0;
                 auto* plain = ggml_conv_2d_direct(context, wide, padded, int(stride), int(stride), border, border, 1, 1);
                 plain = ggml_add(context, plain, one_each(context, bias));
                 if (sum) plain = ggml_add(context, plain, added);
                 return std::pair{planes(context, mapped), plain};
               });
        }
      }
      for (const int64_t outputs : {3, 64})
        same(backend, "map convolution to planes", 5e-3f, shape, [&](Chain& chain, ggml_tensor* map, ggml_tensor* image) {
          auto* context = chain.context;
          auto* kernel = chain.input(type, 3, 3, shape[0], outputs);
          auto* bias = chain.input(GGML_TYPE_F32, outputs);
          auto* weights = map_op(context, "ggml_internal_map_weights", GGML_TYPE_F16, {9 * shape[0], outputs, 1}, {kernel});
          auto* mapped = map_op(context, "ggml_internal_map_conv", GGML_TYPE_F32, {shape[1], shape[2], outputs}, {weights, map, bias}, {3, 1, 1, 1});
          auto* wide = type == GGML_TYPE_F32 ? kernel : ggml_cast(context, kernel, GGML_TYPE_F32);
          auto* plain = ggml_conv_2d_direct(context, wide, image, 1, 1, 1, 1, 1, 1);
          return std::pair{mapped, ggml_add(context, plain, one_each(context, bias))};
        });
      same(backend, "map convolution to twice the size", 5e-3f, shape, [&](Chain& chain, ggml_tensor* map, ggml_tensor* image) {
        auto* context = chain.context;
        auto* kernel = chain.input(type, 3, 3, shape[0], shape[0]);
        auto* bias = chain.input(GGML_TYPE_F32, shape[0]);
        auto* weights = map_op(context, "ggml_internal_map_weights", GGML_TYPE_F16, {4 * shape[0], 4 * shape[0], 1}, {kernel}, {1});
        auto* mapped = map_op(context, "ggml_internal_map_conv", GGML_TYPE_BF16, {shape[0], 2 * shape[1], 2 * shape[2]}, {weights, map, bias}, {2, 1, 1, 0, 1});
        auto* wide = type == GGML_TYPE_F32 ? kernel : ggml_cast(context, kernel, GGML_TYPE_F32);
        auto* plain = ggml_conv_2d_direct(context, wide, ggml_upscale(context, image, 2, GGML_SCALE_MODE_NEAREST), 1, 1, 1, 1, 1, 1);
        return std::pair{planes(context, mapped), ggml_add(context, plain, one_each(context, bias))};
      });
    }
  }
}

// The graph allocator frees an input after its last use, so a later node's memory can be its memory. The F16 cast that runs
// inside the fused rotation must then stay a step of its own, or it writes over positions the kernel still reads.
void positions_stay_whole(ggml_backend_t backend) {
  constexpr int64_t width = 128, heads = 24;
  std::vector<ggml_fp16_t> results[2];
  for (const bool kept : {false, true}) {
    auto* context = ggml_init({size_t(1) << 20, nullptr, true});
    auto* rows = ggml_new_tensor_3d(context, GGML_TYPE_F32, width, heads, kTokens);
    auto* scale = ggml_new_tensor_1d(context, GGML_TYPE_F32, width);
    auto* positions = ggml_new_tensor_1d(context, GGML_TYPE_I32, 4 * kTokens);
    for (auto* input : {rows, scale, positions}) ggml_set_input(input);
    if (kept) ggml_set_output(positions);  // never freed: the reference
    int sections[4] = {20, 20, 20, int(width / 2) - 60};
    auto* turned = ggml_rope_multi(context, ggml_mul(context, ggml_rms_norm(context, rows, 1e-6f), scale), positions, nullptr,
                                   int(width), sections, GGML_ROPE_TYPE_IMROPE, 0, 5e6f, 1.0f, 0.0f, 1.0f, 0.0f, 0.0f);
    auto* result = ggml_cast(context, turned, GGML_TYPE_F16);
    ggml_set_output(result);
    auto* graph = ggml_new_graph(context);
    ggml_build_forward_expand(graph, result);
    auto* allocator = ggml_gallocr_new(ggml_backend_get_default_buffer_type(backend));
    std::mt19937 random(1);
    bool ran = ggml_gallocr_alloc_graph(allocator, graph);
    if (ran) {
      for (auto* input : {rows, scale, positions}) fill(input, random);
      ran = ggml_backend_graph_compute(backend, graph) == GGML_STATUS_SUCCESS;
    }
    if (ran) {
      results[kept].resize(size_t(ggml_nelements(result)));
      ggml_backend_tensor_get(result, results[kept].data(), 0, ggml_nbytes(result));
    }
    ggml_gallocr_free(allocator);
    ggml_free(context);
  }
  if (results[0].empty() || results[0] != results[1]) {
    std::printf("FAIL rotated heads in F16: the positions were written over\n");
    ++failures;
  }
}

}  // namespace

int main() {
  ggml_backend_load_all();
  ggml_backend_t backend = ggml_backend_init_by_name("ROCm0", nullptr);
  if (backend) transformer(backend), maps(backend);
  else if ((backend = ggml_backend_init_by_name("CUDA0", nullptr)))
    f16_sums(backend), bfloat16_products(backend), positions_stay_whole(backend);
  else return std::puts("SKIP no AMD or NVIDIA GPU"), 77;
  decoder(backend);
  ggml_backend_free(backend);
  if (!failures) std::puts("PASS");
  return failures != 0;
}

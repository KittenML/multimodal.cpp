// Compare the packed operation with the CPU graph it replaces, including a partial tile and an activation chunk boundary.
#include "flux_image_3.h"
#include "flux_image_3_sme.h"

#include <ggml-alloc.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <limits>
#include <random>
#include <vector>

namespace {

bool check(ggml_backend* cpu, ggml_backend* blas, ggml_type type, int tokens, bool text = false, int width = 3072) {
  constexpr int features = 128;
  auto* context = ggml_init({size_t(8) << 20, nullptr, true});
  auto* weight = ggml_new_tensor_2d(context, type, width, features);
  auto* input = ggml_new_tensor_2d(context, GGML_TYPE_F32, width, tokens);
  auto* expected = ggml_mul_mat(context, weight, input);
  auto* actual = ggml_mul_mat(context, weight, input);
  const bool accelerated = blas && ggml_backend_supports_op(blas, expected);
  if (!accelerated) expected->src[0] = ggml_cast(context, weight, GGML_TYPE_F32);
  auto* reference = ggml_new_graph(context);
  auto* graph = ggml_new_graph(context);
  ggml_build_forward_expand(reference, expected);
  const bool use_packed = text || ggml_is_quantized(type);
  vc::media::flux_image_3_float32_weights(context, actual, blas, text ? graph : nullptr, use_packed ? cpu : nullptr);
  ggml_build_forward_expand(graph, actual);
  auto* buffer = ggml_backend_alloc_ctx_tensors(context, cpu);
  if (!buffer) {
    ggml_free(context);
    return false;
  }
  std::mt19937 rng(97);
  std::normal_distribution<float> sample(0.f, 0.1f);
  std::vector<float> values(width * features), x(width * tokens);
  for (auto& value : values) value = sample(rng);
  for (auto& value : x) value = sample(rng);
  std::vector<uint8_t> packed(ggml_nbytes(weight));
  ggml_quantize_chunk(type, values.data(), packed.data(), 0, features, width, nullptr);
  ggml_backend_tensor_set(weight, packed.data(), 0, packed.size());
  ggml_backend_tensor_set(input, x.data(), 0, ggml_nbytes(input));
  auto* result = static_cast<float*>(actual->data);
  std::fill_n(result, features * tokens, std::numeric_limits<float>::quiet_NaN());
  const auto reference_status = ggml_backend_graph_compute(accelerated ? blas : cpu, reference);
  const int q8_limit = width == 3072 ? 384 : width == 9216 ? 176 : 0;
  const bool custom = tokens >= 32 && use_packed && (!blas || (accelerated && tokens <= q8_limit));
  const auto status = ggml_backend_graph_compute(accelerated && !custom ? blas : cpu, graph);
  const bool ok = (actual->op == GGML_OP_CUSTOM) == custom && reference_status == GGML_STATUS_SUCCESS &&
                  status == GGML_STATUS_SUCCESS && !std::memcmp(expected->data, result, ggml_nbytes(expected)) &&
                  std::all_of(result, result + features * tokens, [](float x) { return std::isfinite(x); });
  std::printf("%s %s width=%d tokens=%d text=%d\n", ok ? "PASS" : "FAIL", ggml_type_name(type), width, tokens, int(text));
  ggml_backend_buffer_free(buffer);
  ggml_free(context);
  return ok;
}

}  // namespace

int main() {
  ggml_backend_load_all();
  auto* cpu = ggml_backend_init_by_type(GGML_BACKEND_DEVICE_TYPE_CPU, nullptr);
  if (!cpu) return 1;
  if (!vc::media::flux_sme::supported(cpu)) {
    ggml_backend_free(cpu);
    return 77;
  }
  vc::media::set_cpu_threads(cpu, 6);
  ggml_backend* blas = nullptr;
#if !defined(MM_FLUX_CBLAS)
  blas = ggml_backend_init_by_name("BLAS", nullptr);
#endif
  const bool accelerate = blas && std::string_view(ggml_backend_dev_description(ggml_backend_get_device(blas))) == "Accelerate";
  int failures = 0;
  for (int tokens : {1, 79, 689}) {
    for (auto type : {GGML_TYPE_Q4_K, GGML_TYPE_Q6_K, GGML_TYPE_BF16}) failures += !check(cpu, nullptr, type, tokens);
    failures += !check(cpu, nullptr, GGML_TYPE_BF16, tokens, true);
    if (accelerate) failures += !check(cpu, blas, GGML_TYPE_Q8_0, tokens);
  }
  if (accelerate) {
    for (int tokens : {384, 385, 672, 673}) failures += !check(cpu, blas, GGML_TYPE_Q8_0, tokens);
    for (int tokens : {176, 177, 224, 225}) failures += !check(cpu, blas, GGML_TYPE_Q8_0, tokens, false, 9216);
    failures += !check(cpu, blas, GGML_TYPE_Q8_0, 144, false, 4096);
  }
  if (blas) ggml_backend_free(blas);
  ggml_backend_free(cpu);
  return failures != 0;
}

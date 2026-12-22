// Check byte-exact weight uploads with a compute graph reading the slot between layers.
// Use the synchronous CPU path when no GPU is available.
#include "ggml_weight_stream.h"

#include <ggml-alloc.h>
#include <ggml-backend.h>

#include <cstdio>
#include <cstring>
#include <vector>

int main() {
  ggml_backend_load_all();
  ggml_backend_dev_t device = nullptr;
  for (size_t i = 0; i < ggml_backend_dev_count(); ++i) {
    auto* candidate = ggml_backend_dev_get(i);
    const auto type = ggml_backend_dev_type(candidate);
    if (type == GGML_BACKEND_DEVICE_TYPE_GPU || type == GGML_BACKEND_DEVICE_TYPE_IGPU) {
      device = candidate;
      break;
    }
  }
  if (!device) device = ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_CPU);
  if (!device) return std::puts("FAIL: no compute device"), 1;
  ggml_backend_t backend = ggml_backend_dev_init(device, nullptr);
  if (!backend) return std::puts("FAIL: device initialization"), 1;
  constexpr int64_t n = 1 << 20;
  constexpr int kLayers = 6;
  constexpr int kRepeats = 64;  // long enough on a GPU that an upload which does not wait overtakes the layer before it
  ggml_context* context = ggml_init({(kRepeats + 4) * kLayers * ggml_tensor_overhead() + kLayers * ggml_graph_overhead(), nullptr, true});
  ggml_tensor* a = ggml_new_tensor_1d(context, GGML_TYPE_F32, n);
  ggml_tensor* b = ggml_new_tensor_1d(context, GGML_TYPE_F32, n);
  std::vector<ggml_tensor*> results;
  std::vector<ggml_cgraph*> graphs;
  for (int l = 0; l < kLayers; ++l) {
    results.push_back(ggml_new_tensor_1d(context, GGML_TYPE_F32, n));
    ggml_tensor* sum = ggml_cpy(context, a, results.back());
    for (int i = 0; i < kRepeats; ++i) sum = ggml_add_inplace(context, sum, b);
    graphs.push_back(ggml_new_graph(context));
    ggml_build_forward_expand(graphs.back(), sum);
  }
  ggml_backend_buffer_t weights = ggml_backend_alloc_ctx_tensors(context, backend);
  if (!weights) return std::puts("FAIL: allocation"), 1;
  std::vector<std::vector<float>> layers(2 * kLayers, std::vector<float>(n));
  for (size_t l = 0; l < layers.size(); ++l)
    for (int64_t i = 0; i < n; ++i) layers[l][i] = float(l * 1000 + i % 977);
  std::vector<float> out(n);
  for (const bool staging : {true, false}) {  // the stream must end before the backend it streams to
    vc::GgmlWeightStream stream(backend, {b, a});  // b first: every addition reads it
    if (!staging) stream.drop_staging();
    std::printf("device %s overlapped %d\n", ggml_backend_dev_name(device), int(stream.overlapped()));
    stream.prefetch({layers[0].data(), layers[1].data()});
    for (int l = 0; l < kLayers; ++l) {  // submitted without waiting, as the denoiser does
      stream.take();
      if (l + 1 < kLayers) stream.prefetch({layers[2 * l + 2].data(), layers[2 * l + 3].data()});
      if (ggml_backend_graph_compute_async(backend, graphs[l]) != GGML_STATUS_SUCCESS) return std::puts("FAIL: compute"), 1;
    }
    ggml_backend_synchronize(backend);
    for (int l = 0; l < kLayers; ++l) {
      ggml_backend_tensor_get(results[l], out.data(), 0, n * sizeof(float));
      for (int64_t i = 0; i < n; ++i)
        if (out[i] != kRepeats * layers[2 * l][i] + layers[2 * l + 1][i])
          return std::printf("FAIL: staging %d layer %d element %lld\n", int(staging), l, (long long)i), 1;
    }
  }
  ggml_backend_buffer_free(weights);
  ggml_free(context);
  ggml_backend_free(backend);
  return std::puts("PASS"), 0;
}

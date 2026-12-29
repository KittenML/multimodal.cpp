// The model's own attention kernels against the same attention as separate matrix multiplies and a softmax (on the CPU,
// so nothing is rounded to TF32), on random heads: windows and key counts around the fused kernel's blocks of 64 query
// rows and 32 keys, several streams with their own key counts (masked), and padded windows. The kernels: the Accelerate
// one of Mac CPUs, and the fused F32 one of tools/ggml_cuda_attention_fp32.patch on a GPU. Skipped (exit 77) where
// neither can run.
#include "../models/nemotron_diar/attention.h"

#include <ggml-alloc.h>
#include <ggml-backend.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <limits>
#include <memory>
#include <random>
#include <vector>

namespace {

using mm_diar::Attention;

constexpr int kDim = 64, kHeads = 8;
int failures = 0;

struct Case {
  int window;
  std::vector<int> keys;  // one per stream: keys[s] <= window, the rest of the window is padding or another stream's
};

// One forward pass, built as the model builds it: heads stored [dim, heads, window, streams] and permuted to
// [dim, window, heads, streams], keys as a view of the widest stream's count, a mask for streams with fewer.
std::vector<float> run(ggml_backend_t backend, const Case& k, Attention kind, const std::vector<float> (&heads)[3]) {
  const int streams = static_cast<int>(k.keys.size()), window = k.window;
  const int keys = *std::max_element(k.keys.begin(), k.keys.end());
  const bool matmul = kind == Attention::kMatmul || kind == Attention::kAccelerate;  // contiguous rows, F32 mask
  std::vector<uint8_t> arena(ggml_tensor_overhead() * 64 + ggml_graph_overhead());
  std::unique_ptr<ggml_context, void (*)(ggml_context*)> context(ggml_init({arena.size(), arena.data(), true}),
                                                                 ggml_free);
  ggml_context* c = context.get();
  ggml_tensor* in[3];
  ggml_tensor* q_k_v[3];
  for (int i = 0; i < 3; ++i) {
    in[i] = ggml_new_tensor_4d(c, GGML_TYPE_F32, kDim, kHeads, window, streams);
    ggml_set_input(in[i]);
    q_k_v[i] = ggml_permute(c, in[i], 0, 2, 1, 3);
    if (matmul) q_k_v[i] = ggml_cont(c, q_k_v[i]);
    if (i && keys < window) {
      ggml_tensor* t = q_k_v[i];
      q_k_v[i] = ggml_view_4d(c, t, kDim, keys, kHeads, streams, t->nb[1], t->nb[2], t->nb[3], 0);
      if (matmul) q_k_v[i] = ggml_cont(c, q_k_v[i]);
    }
  }
  ggml_tensor* bias = nullptr;
  ggml_tensor* mask = nullptr;
  if (std::any_of(k.keys.begin(), k.keys.end(), [&](int n) { return n < keys; })) {
    bias = ggml_new_tensor_4d(c, matmul ? GGML_TYPE_F32 : GGML_TYPE_F16, keys, 1, 1, streams);
    ggml_set_input(bias);
    mask = ggml_repeat_4d(c, bias, keys, window, 1, streams);
  }
  ggml_tensor* out = mm_diar::attend(c, q_k_v[0], q_k_v[1], q_k_v[2], mask, 1.f / 8.f, kind);
  ggml_set_output(out);
  ggml_cgraph* graph = ggml_new_graph(c);
  ggml_build_forward_expand(graph, out);
  std::unique_ptr<ggml_gallocr, void (*)(ggml_gallocr_t)> allocator(
      ggml_gallocr_new(ggml_backend_get_default_buffer_type(backend)), ggml_gallocr_free);
  if (!ggml_gallocr_alloc_graph(allocator.get(), graph)) return {};
  for (int i = 0; i < 3; ++i) ggml_backend_tensor_set(in[i], heads[i].data(), 0, ggml_nbytes(in[i]));
  if (bias) {
    for (int s = 0; s < streams; ++s) {
      std::vector<float> f32(keys, 0.f);
      std::fill(f32.begin() + k.keys[s], f32.end(), -std::numeric_limits<float>::infinity());
      if (matmul) {
        ggml_backend_tensor_set(bias, f32.data(), s * bias->nb[3], keys * sizeof(float));
      } else {
        std::vector<ggml_fp16_t> f16(keys);
        ggml_fp32_to_fp16_row(f32.data(), f16.data(), keys);
        ggml_backend_tensor_set(bias, f16.data(), s * bias->nb[3], keys * sizeof(ggml_fp16_t));
      }
    }
  }
  if (ggml_backend_graph_compute(backend, graph) != GGML_STATUS_SUCCESS) return {};
  std::vector<float> result(ggml_nelements(out));
  ggml_backend_tensor_get(out, result.data(), 0, ggml_nbytes(out));
  return result;
}

// Every case with `kind` on `backend` against kMatmul on the CPU.
[[maybe_unused]] void compare(ggml_backend_t cpu, ggml_backend_t backend, Attention kind) {
  const std::vector<Case> cases = {
      {1, {1}},     {17, {17}},   {17, {13}},          {31, {31}},           {32, {32}},          {33, {33}},
      {63, {63}},   {64, {64}},   {65, {65}},          {129, {129}},         {200, {33}},         {65, {64}},
      {33, {33, 1}}, {129, {129, 40, 1}}, {130, {64, 65, 97}}, {684, {684, 13}},    {541, {528, 320, 1, 188}},
  };
  std::mt19937 rng(3);
  std::normal_distribution<float> normal;
  for (const Case& c : cases) {
    std::vector<float> heads[3];
    for (auto& h : heads) {
      h.resize(size_t(kDim) * kHeads * c.window * c.keys.size());
      for (float& x : h) x = 2.f * normal(rng);  // scores of a few units: a peaked softmax, as in the model
    }
    const auto want = run(cpu, c, Attention::kMatmul, heads);
    const auto got = run(backend, c, kind, heads);
    float worst = std::numeric_limits<float>::infinity(), scale = 0.f;
    if (!want.empty() && got.size() == want.size()) {
      worst = 0.f;
      for (size_t i = 0; i < want.size(); ++i) {
        scale = std::max(scale, std::abs(want[i]));
        const float d = std::abs(got[i] - want[i]);
        if (std::isnan(d) || d > worst) worst = d;  // a NaN stays
      }
    }
    // F16 keys and values, which the fused kernel must not use, are off by about 1e-3 here.
    const bool ok = worst <= 3e-5f * scale;
    std::printf("%s window %d streams %zu first keys %d: max |d| %.2e of %.2e\n", ok ? "ok  " : "FAIL", c.window,
                c.keys.size(), c.keys[0], worst, scale);
    failures += !ok;
  }
}

}  // namespace

int main() {
  ggml_backend_load_all();
  const std::unique_ptr<ggml_backend, void (*)(ggml_backend_t)> cpu(
      ggml_backend_init_by_type(GGML_BACKEND_DEVICE_TYPE_CPU, nullptr), ggml_backend_free);
  bool ran = false;
#ifdef MM_DIAR_ACCELERATE
  compare(cpu.get(), cpu.get(), Attention::kAccelerate);
  ran = true;
#endif
#ifdef GGML_FLASH_ATTN_EXT_FP32_KV
  const std::unique_ptr<ggml_backend, void (*)(ggml_backend_t)> gpu(
      ggml_backend_init_by_type(GGML_BACKEND_DEVICE_TYPE_GPU, nullptr), ggml_backend_free);
  if (gpu) {
    compare(cpu.get(), gpu.get(), Attention::kFusedF32);
    ran = true;
  }
#endif
  if (!ran) {
    std::puts("skipped: not a Mac, and no GPU with a fused F32 attention");
    return 77;
  }
  return failures != 0;
}

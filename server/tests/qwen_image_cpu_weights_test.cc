#include "ggml_cpu_backend.h"
#include "minimax_h3_weights.h"
#include "qwen_image_21_checkpoint.h"

#include <ggml-alloc.h>
#include <gguf.h>

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <filesystem>
#include <limits>
#include <memory>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

constexpr int64_t kDepth = 512;
constexpr int64_t kRows = 128;
constexpr int64_t kTokens = 32;
constexpr std::array kTypes{GGML_TYPE_Q4_K, GGML_TYPE_Q8_0, GGML_TYPE_BF16, GGML_TYPE_F16};
using Context = std::unique_ptr<ggml_context, decltype(&ggml_free)>;
using Buffer = std::unique_ptr<ggml_backend_buffer, decltype(&ggml_backend_buffer_free)>;

void write_fixture(const char* path, const std::vector<float>& values) {
  Context context(ggml_init({1 << 20, nullptr, false}), &ggml_free);
  std::unique_ptr<gguf_context, decltype(&gguf_free)> gguf(gguf_init_empty(), &gguf_free);
  for (auto type : kTypes) {
    auto* tensor = ggml_new_tensor_2d(context.get(), type, kDepth, kRows);
    ggml_set_name(tensor, ggml_type_name(type));
    if (type == GGML_TYPE_BF16) {
      ggml_fp32_to_bf16_row(values.data(), static_cast<ggml_bf16_t*>(tensor->data), kDepth * kRows);
    } else if (type == GGML_TYPE_F16) {
      ggml_fp32_to_fp16_row(values.data(), static_cast<ggml_fp16_t*>(tensor->data), kDepth * kRows);
    } else {
      ggml_quantize_chunk(type, values.data(), tensor->data, 0, kRows, kDepth, nullptr);
    }
    gguf_add_tensor(gguf.get(), tensor);
  }
  if (!gguf_write_to_file(gguf.get(), path, false)) throw std::runtime_error("could not write the synthetic GGUF");
}

struct Run {
  size_t bytes;
  double median_us;
  std::vector<float> values;
};

Run project(ggml_backend_t cpu, const vc::media::MiniMaxH3Weights& weights, const char* name, ggml_type type,
            const std::vector<float>& activations) {
  Context weight_context(ggml_init({2 * ggml_tensor_overhead(), nullptr, true}), &ggml_free);
  auto* weight = weights.tensor(weight_context.get(), name, type);
  Buffer weight_buffer(ggml_backend_alloc_ctx_tensors(weight_context.get(), cpu), &ggml_backend_buffer_free);
  if (!weight_buffer) throw std::runtime_error("could not allocate projection weight");
  weights.upload(weight, weights.at(name), true);

  Context graph_context(ggml_init({1 << 20, nullptr, true}), &ggml_free);
  auto* input = ggml_new_tensor_2d(graph_context.get(), GGML_TYPE_F32, kDepth, kTokens);
  auto* output = vc::media::qwen_image_21_linear(graph_context.get(), weight, input);
  if (output->op != GGML_OP_MUL_MAT) throw std::runtime_error("expected ggml CPU matmul");
  ggml_prec_set_acc(output, GGML_PREC_F32);
  ggml_prec_set_src(output, GGML_PREC_F32, 1);
  auto* graph = ggml_new_graph(graph_context.get());
  ggml_build_forward_expand(graph, output);
  std::unique_ptr<ggml_gallocr, decltype(&ggml_gallocr_free)> workspace(
      ggml_gallocr_new(ggml_backend_get_default_buffer_type(cpu)), &ggml_gallocr_free);
  if (!ggml_gallocr_alloc_graph(workspace.get(), graph)) throw std::runtime_error("could not allocate projection graph");
  ggml_backend_tensor_set(input, activations.data(), 0, ggml_nbytes(input));

  std::array<double, 51> timings{};
  for (int i = -5; i < int(timings.size()); ++i) {
    const auto start = std::chrono::steady_clock::now();
    if (ggml_backend_graph_compute(cpu, graph) != GGML_STATUS_SUCCESS) throw std::runtime_error("projection compute failed");
    if (i >= 0) timings[i] = std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - start).count();
  }
  std::ranges::sort(timings);
  Run run{ggml_backend_buffer_get_size(weight_buffer.get()), timings[timings.size() / 2], std::vector<float>(kRows * kTokens)};
  ggml_backend_tensor_get(output, run.values.data(), 0, ggml_nbytes(output));
  return run;
}

#ifndef _WIN32
// An all-F32 transformer on a CPU without the GEMM: every weight is read from the file's mapping, so ggml has nothing to
// allocate, and the loader must not take that for a full device. The file is its header followed by a hole.
void load_all_f32(const std::string& path, ggml_backend_t cpu) {
  Context context(ggml_init({1 << 20, nullptr, true}), &ggml_free);
  std::unique_ptr<gguf_context, decltype(&gguf_free)> gguf(gguf_init_empty(), &gguf_free);
  size_t data = 0;
  const auto add = [&](const std::string& name, int64_t width, int64_t rows) {
    auto* tensor = rows == 1 ? ggml_new_tensor_1d(context.get(), GGML_TYPE_F32, width)
                             : ggml_new_tensor_2d(context.get(), GGML_TYPE_F32, width, rows);
    ggml_set_name(tensor, name.c_str());
    gguf_add_tensor(gguf.get(), tensor);
    data += GGML_PAD(ggml_nbytes(tensor), GGUF_DEFAULT_ALIGNMENT);
  };
  constexpr int64_t channels = 4096, intermediate = 3 * channels;
  add("txt_in.text_norm.weight", channels, 1);
  add("txt_in.in_layer.weight", channels, channels);
  add("txt_in.out_layer.weight", channels, channels);
  add("img_in.weight", 64, channels);
  add("time_text_embed.timestep_embedder.linear_1.weight", 256, channels);
  add("time_text_embed.timestep_embedder.linear_2.weight", channels, channels);
  add("modulation.1.weight", channels, 4 * channels);
  add("norm_out.linear.weight", channels, channels);
  add("proj_out.weight", channels, 64);
  for (int block = 0; block < vc::media::QwenImage21Checkpoint::kBlocks; ++block) {
    const auto prefix = "transformer_blocks." + std::to_string(block) + '.';
    for (const char* name : {"attn.to_q", "attn.to_k", "attn.to_v", "attn.to_out.0"}) add(prefix + name + ".weight", channels, channels);
    add(prefix + "attn.norm_q.weight", 128, 1);
    add(prefix + "attn.norm_k.weight", 128, 1);
    add(prefix + "img_mlp.proj.weight", channels, intermediate);
    add(prefix + "img_mlp.gate_layer.weight", channels, intermediate);
    add(prefix + "img_mlp.out.weight", intermediate, channels);
  }
  if (!gguf_write_to_file(gguf.get(), path.c_str(), true)) throw std::runtime_error("could not write the synthetic GGUF");
  std::filesystem::resize_file(path, gguf_get_meta_size(gguf.get()) + data);
  {
    const vc::media::QwenImage21Checkpoint checkpoint(path, cpu, true);
    if (checkpoint.blocks().size() != vc::media::QwenImage21Checkpoint::kBlocks)
      throw std::runtime_error("the all-F32 checkpoint did not load");
  }
  std::filesystem::remove(path);
  std::puts("PASS all-F32 checkpoint loads from the file's mapping");
  std::fflush(stdout);
}
#endif

}  // namespace

int main(int argc, char** argv) {
  if (argc != 2 || vc::media::qwen_image_21_cpu_gemm_available()) {
    std::fputs("Run with MM_QWEN_IMAGE_CPU_GEMM=0 and a fixture output path\n", stderr);
    return 1;
  }
  std::mt19937 rng(21);
  std::uniform_real_distribution<float> uniform(-0.25f, 0.25f);
  std::vector<float> values(kDepth * kRows), activations(kDepth * kTokens);
  for (auto& value : values) value = uniform(rng);
  for (auto& value : activations) value = uniform(rng);
  write_fixture(argv[1], values);

  ggml_backend_load_all();
  std::unique_ptr<ggml_backend, decltype(&ggml_backend_free)> cpu(
      ggml_backend_init_by_type(GGML_BACKEND_DEVICE_TYPE_CPU, nullptr), &ggml_backend_free);
  if (!cpu) return std::puts("FAIL: no CPU backend"), 1;
  vc::media::set_cpu_threads(cpu.get(), 1);
#ifndef _WIN32
  load_all_f32(std::string(argv[1]) + ".f32.gguf", cpu.get());
#endif
  int failures = 0;
  {
    const vc::media::MiniMaxH3Weights weights(argv[1], true);
    for (auto stored : kTypes) {
      const auto* name = ggml_type_name(stored);
      const bool sixteen = stored == GGML_TYPE_BF16 || stored == GGML_TYPE_F16;
      const auto selected = vc::media::qwen_image_21_cpu_weight_type(weights.at(name).type);
      // A 16-bit weight is kept as stored and widened inside the graph: the same products as a widened copy.
      const auto reference = project(cpu.get(), weights, name, GGML_TYPE_F32, activations);
      const auto actual = project(cpu.get(), weights, name, selected, activations);
      float error = 0, peak = 0;
      for (size_t i = 0; i < actual.values.size(); ++i) {
        const float difference = std::abs(actual.values[i] - reference.values[i]);
        error = std::isfinite(difference) ? std::max(error, difference) : std::numeric_limits<float>::infinity();
        peak = std::max(peak, std::abs(reference.values[i]));
      }
      const double tolerance = sixteen ? 1e-6 : 0.01 * peak;
      const bool ok = selected == stored && actual.bytes == ggml_row_size(stored, kDepth) * kRows &&
                      reference.bytes == ggml_row_size(GGML_TYPE_F32, kDepth) * kRows && error <= tolerance;
      failures += !ok;
      std::printf("%s %s -> %s: %zu B vs %zu B in F32; max abs error %.9g (limit %.9g); "
                  "median %.3f us vs %.3f us with F32 weights\n", ok ? "PASS" : "FAIL", name, ggml_type_name(selected),
                  actual.bytes, reference.bytes, error, tolerance, actual.median_us, reference.median_us);
    }
  }
  std::filesystem::remove(argv[1]);
  return failures != 0;
}

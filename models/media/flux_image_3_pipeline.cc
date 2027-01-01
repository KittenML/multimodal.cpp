#include "flux_image_3_pipeline.h"

#include "cpu_core_binding.h"
#include "cpu_gemm.h"
#include "dit_ops.h"
#include "fast_f16_sums.h"
#include "flux_image_3_text.h"
#include "flux_image_3_vae.h"
#include "graph_cancellation.h"
#include "lent_blocks.h"
#include "minimax_h3_weights.h"
#include "phase_memory.h"
#include "qwen_image_21.h"

#include <ggml-alloc.h>
#include <ggml-backend.h>
#include "ggml_cpu_backend.h"
#include "vc/portable_random.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdlib>
#include <cstdio>
#include <chrono>
#include <cstring>
#include <random>
#include <unordered_map>
#include <memory>
#include <mutex>
#include <list>
#include <stdexcept>
#include <string>
#include <string_view>

#if defined(__APPLE__)
#include <TargetConditionals.h>
#endif

namespace vc::media {
namespace {

constexpr size_t kLatentChannels = 32;
constexpr size_t kPackedChannels = 4 * kLatentChannels;
constexpr size_t kTextChannels = 20480;
constexpr float kSpatialRopeScale = 0.5f;
using Context = std::unique_ptr<ggml_context, decltype(&ggml_free)>;
using Buffer = std::unique_ptr<ggml_backend_buffer, decltype(&ggml_backend_buffer_free)>;

Context context(size_t bytes) {
  Context result(ggml_init({bytes, nullptr, true}), &ggml_free);
  if (!result) throw std::runtime_error("FLUX Image graph context allocation failed");
  return result;
}

void set(ggml_tensor* tensor, const void* data) { ggml_backend_tensor_set(tensor, data, 0, ggml_nbytes(tensor)); }

// Per-graph GEMM route on ROCm. rocBLAS reads ROCBLAS_USE_HIPBLASLT once per handle, inside rocblas_create_handle,
// and GGML's HIP backend creates one hipBLAS (rocBLAS) handle per backend context on that context's first GEMM.
// FLUX opens the text encoder and the image graphs (denoiser, txt_in projection, VAE) on separate backend contexts,
// so setting the variable only while image graphs run gives the image context a hipBLASLt handle and leaves the text
// context (whose handle is created during text encoding, outside this scope) on rocBLAS.
// Opt-in: MM_FLUX_DENOISER_HIPBLASLT=1. Leave ROCBLAS_USE_HIPBLASLT unset in the process environment.
class ImageGemmRoute {
 public:
  ImageGemmRoute() : active_(enabled()) {
#ifndef _WIN32  // ROCm on Linux only; POSIX setenv
    if (!active_) return;
    if (const char* old = std::getenv(kName)) previous_ = old, had_previous_ = true;
    setenv(kName, "1", 1);
#endif
  }
  ~ImageGemmRoute() {
#ifndef _WIN32
    if (!active_) return;
    if (had_previous_) setenv(kName, previous_.c_str(), 1);
    else unsetenv(kName);
#endif
  }
  ImageGemmRoute(const ImageGemmRoute&) = delete;
  ImageGemmRoute& operator=(const ImageGemmRoute&) = delete;

 private:
  static constexpr const char* kName = "ROCBLAS_USE_HIPBLASLT";
  static bool enabled() {
    static const bool on = [] { const char* v = std::getenv("MM_FLUX_DENOISER_HIPBLASLT"); return v && v[0] == '1'; }();
    return on;
  }
  bool active_;
  bool had_previous_ = false;
  std::string previous_;
};

// Where a graph of the image backend runs: in memory that stays for the next graph, or in its own.
struct GraphMemory {
  GpuScratch scratch;
  std::unique_ptr<PhaseMemory> kept;
  LentBlocks* lent = nullptr;  // denoiser blocks whose room on the card a graph may borrow when it finds too little
};

// Raised only before the first denoising step, after the normal reservations and block lending were exhausted.
struct DenoiserWorkspaceError : std::runtime_error {
  using std::runtime_error::runtime_error;
};

class Graph {
 public:
  // blocks: the graph reads the weights of the denoiser's blocks.
  Graph(ggml_context* operations, ggml_context* data, ggml_tensor* output, ggml_backend* backend, GraphMemory& memory,
        ggml_backend* blas = nullptr, ggml_cgraph* graph = nullptr, bool blocks = false)
      : backend_(backend), memory_(memory), blocks_(blocks),
        graph_(graph ? graph : ggml_new_graph_custom(operations, 16384, false)),
        inputs_(memory.kept ? nullptr : ggml_backend_alloc_ctx_tensors(data, backend), &ggml_backend_buffer_free),
        workspace_(nullptr, &ggml_gallocr_free),
        scheduler_(nullptr, &ggml_backend_sched_free) {
    ggml_set_output(output);
    ggml_build_forward_expand(graph_, output);
    for (int i = 0; i < ggml_graph_n_nodes(graph_); ++i) {
      auto* node = ggml_graph_node(graph_, i);
      // FP32 unless a pass already chose for this matmul (flux_image_3_bfloat16_matmuls, flux_image_3_float16_sums)
      const auto sums = ggml_prec_get_acc(node);
      if (node->op == GGML_OP_MUL_MAT && sums != GGML_PREC_BF16 && sums != GGML_PREC_F16) ggml_prec_set_acc(node, GGML_PREC_F32);
    }
    if (memory.kept) {
      if (const char* missing = prepare(data)) {
        const auto message = "FLUX Image " + std::string(missing) + " allocation failed";
        const std::string_view kind(missing);
        if (blocks_ && memory_.lent && (kind == "graph workspace" || kind == "graph scratch"))
          throw DenoiserWorkspaceError(message);
        throw std::runtime_error(message);
      }
      return;
    }
    if (!inputs_) throw std::runtime_error("FLUX Image graph input allocation failed");
    if (blas) {
      ggml_backend_t backends[] = {blas, backend};
      scheduler_.reset(ggml_backend_sched_new(backends, nullptr, 2, 8192, false, true));
      if (!scheduler_) throw std::runtime_error("FLUX Image BLAS scheduler initialization failed");
      for (int i = 0; i < ggml_graph_n_nodes(graph_); ++i) {
        auto* node = ggml_graph_node(graph_, i);
        if (node->op == GGML_OP_MUL_MAT && ggml_backend_supports_op(blas, node)) {
          ggml_backend_sched_set_tensor_backend(scheduler_.get(), node, blas);
        }
      }
      if (!ggml_backend_sched_alloc_graph(scheduler_.get(), graph_))
        throw std::runtime_error("FLUX Image BLAS workspace allocation failed");
      return;
    }
    workspace_.reset(ggml_gallocr_new(ggml_backend_get_default_buffer_type(backend)));
    if (!workspace_ || !ggml_gallocr_alloc_graph(workspace_.get(), graph_))
      throw std::runtime_error("FLUX Image graph buffer allocation failed");
    if (!memory_.scratch.fits(graph_)) throw std::runtime_error("FLUX Image graph scratch allocation failed");
  }

  // shared: the layers that take turns on the card, and their nodes in this graph
  void compute(SharedLayers* shared = nullptr, std::span<const SharedLayers::Nodes> nodes = {}) const {
    const ImageGemmRoute route;  // the image backend's GEMM handle is created inside its first compute()
    const CoreBinding binding(backend_);
    bool ok;
    if (shared) ok = shared->compute(graph_, nodes);
    else if (scheduler_) ok = ggml_backend_sched_graph_compute(scheduler_.get(), graph_) == GGML_STATUS_SUCCESS;
    else if (blocks_ && memory_.lent && memory_.lent->lent()) ok = memory_.lent->compute(graph_);
    else ok = ggml_backend_graph_compute(backend_, graph_) == GGML_STATUS_SUCCESS;
    if (!ok) throw std::runtime_error("FLUX Image graph execution failed");
    if (memory_.kept) memory_.kept->ran({&graph_, 1});
    else memory_.scratch.ran(graph_);
  }

 private:
  // Memory for the graph in what the pipeline keeps. When the card has too little, denoiser blocks are moved to system
  // memory until it is enough (LentBlocks).
  const char* prepare(ggml_context* data) {
    bool released = false;
    for (;;) {
      auto* lent = memory_.lent;
      const bool places = !blocks_ || !lent || lent->reserve_places();
      const char* missing = places ? memory_.kept->prepare(data, {&graph_, 1}, blocks_ && lent) : "weights";
      if (!missing || !lent) return missing;
      if (!places && !released) {  // the memory kept for the last phase may hold the room
        memory_.kept->release();
        released = true;
        continue;
      }
      if (!blocks_ && lent->free_places()) continue;  // the places may be all it takes
      if (!lent->lend()) return missing;
    }
  }

  ggml_backend* backend_;
  GraphMemory& memory_;
  bool blocks_;
  ggml_cgraph* graph_;
  Buffer inputs_;
  std::unique_ptr<ggml_gallocr, decltype(&ggml_gallocr_free)> workspace_;
  std::unique_ptr<ggml_backend_sched, decltype(&ggml_backend_sched_free)> scheduler_;
};

std::vector<float> read(ggml_tensor* tensor, size_t count) {
  std::vector<float> result(count);
  ggml_backend_tensor_get(tensor, result.data(), 0, result.size() * sizeof(float));
  return result;
}

float schedule(int step, int steps, float shift) {
  const float time = float(steps - step) / steps;
  return shift * time / (1.0f + (shift - 1.0f) * time);
}

// The time as the denoiser sees it. The published pipeline runs in BF16: it rounds the time before and after scaling it
// to 0..1000 (984 where the schedule says 985.78), then the embedding. The step sizes stay exact.
std::array<float, 256> time_embedding(float time, bool bfloat) {
  if (!bfloat) return qwen_image_21_timestep(time);
  const auto rounded = [](float value) { return ggml_bf16_to_fp32(ggml_fp32_to_bf16(value)); };
  auto values = qwen_image_21_timestep(rounded(rounded(time) * 1000.0f) / 1000.0f);
  std::transform(values.begin(), values.end(), values.begin(), rounded);
  return values;
}

std::array<float, kPackedChannels> channel_stats(const MiniMaxH3Weights& weights, const std::string& name) {
  const auto& source = weights.at(name);
  std::array<float, kPackedChannels> values{};
  if (source.type == GGML_TYPE_F32 && source.bytes == sizeof(values)) {
    std::memcpy(values.data(), source.data, sizeof(values));
  } else if (source.type == GGML_TYPE_BF16 && source.bytes == kPackedChannels * sizeof(ggml_bf16_t)) {
    std::array<ggml_bf16_t, kPackedChannels> encoded;
    std::memcpy(encoded.data(), source.data, sizeof(encoded));
    ggml_bf16_to_fp32_row(encoded.data(), values.data(), values.size());
  } else {
    throw std::runtime_error("unexpected FLUX Image VAE normalization weights");
  }
  return values;
}

}  // namespace

struct FluxImage3Pipeline::Model {
  Model(const std::filesystem::path& diffusion, const std::filesystem::path& text_path,
        const std::filesystem::path& vae_path, ggml_backend* device, ggml_backend* text_device,
        FluxImage3WeightStorage storage, bool float_text, bool stream_text, bool direct_vae_decode,
        ggml_backend* denoiser_blas, FluxImage3Tuning tuning)
      : backend(device), text_backend(text_device),
        text(text_path, text_device, float_text, stream_text ? (tuning.map_cpu_text ? text_device : device) : nullptr,
             tuning.text_float32_compute, tuning.pin_text_weights, tuning.text_q8, tuning.prompt_upsampler),
        float16_sums(tuning.float16_sums && !tuning.float32_compute && has_fast_f16_sums(device)),
        dense_quantized(flux_image_3_wants_dense_matmuls(device) && !tuning.float32_compute && !tuning.float16_activations &&
                        tuning.activation_planes <= 1),
        cpu_kernels(tuning.fused_attention && !tuning.cpu_repack && !denoiser_blas && is_cpu_backend(device) &&
                    cpu_gemm_kernel() != CpuGemm::none),
        denoiser(diffusion, device, storage, tuning.cpu_repack,
                 tuning.fused_attention && !is_cpu_backend(device) && !tuning.cpu_repack && !denoiser_blas &&
                     flux_image_3_fused_supported(device),
                 float16_sums, cpu_kernels, LentBlocks::supported(device),
                 denoiser_blas ? 0 : tuning.streamed_layers, text.copy_queue()),
        fused_attention(denoiser.fused()), memory{GpuScratch(device), nullptr}, vae(vae_path, device, direct_vae_decode, tuning.direct_vae_encode), blas(denoiser_blas),
        float32_compute(tuning.float32_compute), activation_planes(tuning.activation_planes),
        float16_activations(tuning.float16_activations), bfloat16_matmuls(tuning.bfloat16_matmuls),
        bfloat16_conditioning((tuning.bfloat16_conditioning || (cpu_kernels && tuning.bfloat16_matmuls)) &&
                              flux_image_3_bfloat_conditioning_supported(device)),
        prompt_cache_bytes(tuning.prompt_cache_bytes) {
    // Under WSL the first allocation after a large one was freed can take a second.
    if (fused_attention && std::string_view(ggml_backend_name(device)).starts_with("CUDA")) memory.kept = std::make_unique<PhaseMemory>(device);
    if (auto blocks = memory.kept ? denoiser.lend_source() : LentBlocks::Source{}; !blocks.tensors.empty()) {
      lender = std::make_unique<LentBlocks>(device, std::move(blocks));
      memory.lent = lender.get();
    }
    const MiniMaxH3Weights stats(vae_path);
    mean = channel_stats(stats, "bn.running_mean");
    deviation = channel_stats(stats, "bn.running_var");
    for (auto& scale : deviation) scale = std::sqrt(scale + 1e-4f);
    if (!denoiser.denoiser().reference_time_in) throw std::invalid_argument("FLUX Image requires the distilled Klein checkpoint");
  }

  std::vector<float> reference(const FluxImage3Reference& image) const {
    const size_t pixels = size_t(image.width) * image.height;
    auto data = context(1 << 20);
    auto operations = context(16 << 20);
    auto* source = ggml_new_tensor_3d(data.get(), GGML_TYPE_F32, image.width, image.height, 3);
    auto* graph = ggml_new_graph_custom(operations.get(), 8192, false);
    auto* posterior = vae.encode(operations.get(), source, graph);
    Graph execution(operations.get(), data.get(), posterior, backend, memory, nullptr, graph);
    std::vector<float> input(pixels * 3);
    for (size_t i = 0; i < pixels; ++i)
      for (size_t c = 0; c < 3; ++c) input[c * pixels + i] = image.rgb[3 * i + c] / 127.5f - 1.0f;
    set(source, input.data());
    execution.compute();
    const auto latent = read(posterior, pixels / 64 * kLatentChannels);
    return layout(latent, image.width / 16, image.height / 16, true);
  }

  std::vector<float> layout(std::span<const float> source, size_t width, size_t height, bool pack) const {
    std::vector<float> output(source.size());
    const auto stride = 2 * width;
    for (size_t y = 0; y < height; ++y) {
      for (size_t x = 0; x < width; ++x) {
        for (size_t c = 0; c < kPackedChannels; ++c) {
          const size_t packed = (y * width + x) * kPackedChannels + c;
          const size_t planar = (c / 4 * 2 * height + 2 * y + c / 2 % 2) * stride + 2 * x + c % 2;
          if (pack) output[packed] = (source[planar] - mean[c]) / deviation[c];
          else output[planar] = source[packed] * deviation[c] + mean[c];
        }
      }
    }
    return output;
  }

  bool can_slice_projection(int64_t reference_tokens, int64_t total) const {
    // Only the packed BF16 route that stores the reference and joint blocks as F16 on Ampere.
    if (!reference_tokens || total <= kFluxImage3ProjectionTokens || !fused_attention || !memory.lent ||
        !float16_sums || !bfloat16_matmuls || float32_compute || float16_activations || activation_planes > 1 ||
        dit_compute_capability(backend) != 860) return false;
    const auto halves = [](std::span<const FluxImage3BlockWeights> blocks) {
      return !blocks.empty() && std::all_of(blocks.begin(), blocks.end(), [](const FluxImage3BlockWeights& block) {
        return block.fused_in && block.fused_in->type == GGML_TYPE_F16 && block.mlp_out && block.mlp_out->type == GGML_TYPE_F16;
      });
    };
    return halves(denoiser.streams()[1].early_blocks) && halves(denoiser.denoiser().joint_blocks);
  }

  std::vector<float> sample(std::span<const float> text_tokens, std::span<const float> noise,
                            std::span<const float> reference_tokens, int width, int height, int steps, float flow_shift,
                            std::array<std::vector<int32_t>, 4>& position, const std::function<void()>& check_cancel,
                            const std::function<void(int)>& step_done,
                            const std::function<void(std::span<const float>)>& preview, bool slice_projection) const {
    auto data = context(1 << 20);
    auto operations = context(24 << 20);
    auto* packed_cpu = denoiser.packed_cpu_matmuls() ? backend : nullptr;
    auto streams = denoiser.streams();
    const std::array<int64_t, 3> counts{int64_t(width) * height, int64_t(reference_tokens.size() / kPackedChannels),
                                      int64_t(text_tokens.size() / kTextChannels)};
    // txt_in does not depend on the step: project the text once per request instead of in every step's graph
    // (FP32 weights in this short graph, so no FP32 copy of txt_in stays allocated during denoising)
    const int64_t model_width = streams[2].projection->ne[1];
    std::vector<float> text_hidden;
    if (counts[2] > 0) {
      auto text_data = context(1 << 20);
      auto text_operations = context(8 << 20);  // metadata only: room for the rewrite passes' 16384-node graphs
      auto* tokens = ggml_new_tensor_2d(text_data.get(), GGML_TYPE_F32, kTextChannels, counts[2]);
      auto* hidden = cpu_kernels ? flux_image_3_cpu_projection(text_operations.get(), streams[2].projection, tokens, bfloat16_matmuls)
                                 : ggml_mul_mat(text_operations.get(), streams[2].projection, tokens);
      // same matmul route as the denoiser graph this projection came from
      if (activation_planes > 1) flux_image_3_activation_planes(text_operations.get(), hidden, activation_planes, backend);
      if (float32_compute && !cpu_kernels) {  // the CPU kernels have no ggml matmul here
        if (is_cpu_backend(backend)) flux_image_3_cpu_q8_matmuls(text_operations.get(), hidden);
        flux_image_3_float32_weights(text_operations.get(), hidden, blas, nullptr, packed_cpu);
      } else if (float16_activations) {
        flux_image_3_float32_weights(text_operations.get(), hidden);
      }
      Graph projection(text_operations.get(), text_data.get(), hidden, backend, memory, blas);
      set(tokens, text_tokens.data());
      projection.compute();
      text_hidden = read(hidden, size_t(counts[2] * model_width));
    }
    streams[2].projection = nullptr;
    const std::array<int64_t, 3> channels{kPackedChannels, kPackedChannels, model_width};
    const std::array<std::span<const float>, 3> input_values{noise, reference_tokens, text_hidden};
    FluxImage3Positions positions;
    const int64_t total = counts[0] + counts[1] + counts[2];
    const int64_t positions_per_token = model_width / FluxImage3Positions::kAxisWidth;
#if defined(__APPLE__) && TARGET_OS_OSX
    // Only the base M6 has run the interleaved layout.
    auto* gpu = ggml_backend_get_device(backend);
    auto* registry = ggml_backend_dev_backend_reg(gpu);
    if (!fused_attention && kSpatialRopeScale == 0.5f && registry && std::string_view(ggml_backend_reg_name(registry)) == "MTL" &&
        std::string_view(ggml_backend_dev_description(gpu)) == "Apple M6")
      positions.interleaved = ggml_new_tensor_1d(data.get(), GGML_TYPE_I32, total * positions_per_token);
#endif
    // Fused: one table per stream and one for the joint blocks, each with its four axes back to back.
    const auto position_table = [&](int64_t tokens) {
      return FluxImage3Positions{{ggml_new_tensor_1d(data.get(), GGML_TYPE_I32, 4 * tokens)}, positions.factors};
    };
    if (fused_attention) {
      positions.factors = ggml_new_tensor_1d(data.get(), GGML_TYPE_F32, 64);
      positions = position_table(total);
    } else if (!positions.interleaved) {
      for (auto*& value : positions.axes) value = ggml_new_tensor_1d(data.get(), GGML_TYPE_I32, total);
    }
    int64_t offset = 0;
    for (size_t i = 0; i < streams.size(); ++i) {
      if (counts[i] == 0) continue;
      streams[i].tokens = ggml_new_tensor_2d(data.get(), GGML_TYPE_F32, channels[i], counts[i]);
      streams[i].timesteps = ggml_new_tensor_2d(data.get(), GGML_TYPE_F32, 256, 1);
      if (fused_attention) {
        streams[i].positions = position_table(counts[i]);
      } else if (positions.interleaved) {
        streams[i].positions.interleaved = ggml_view_1d(data.get(), positions.interleaved, counts[i] * positions_per_token,
                                                        offset * positions_per_token * sizeof(int32_t));
      } else {
        for (size_t axis = 0; axis < 4; ++axis)
          streams[i].positions.axes[axis] = ggml_view_1d(data.get(), positions.axes[axis], counts[i], offset * sizeof(int32_t));
      }
      offset += counts[i];
    }
    auto* next_time = ggml_new_tensor_2d(data.get(), GGML_TYPE_F32, 256, 1);
    auto* delta = ggml_new_tensor_1d(data.get(), GGML_TYPE_F32, 1);
    auto* stream_rows = cpu_kernels ? ggml_new_tensor_1d(data.get(), GGML_TYPE_I32, total) : nullptr;
    std::vector<ggml_tensor*> joint_states;
    auto* velocity = cpu_kernels ? flux_image_3_cpu_denoiser(operations.get(), streams, positions, stream_rows, next_time,
                                                             denoiser.denoiser(), bfloat16_matmuls)
                                 : flux_image_3_denoiser(operations.get(), streams, positions, next_time, denoiser.denoiser(), false,
                                                         kSpatialRopeScale, fused_attention, bfloat16_conditioning,
                                                         denoiser.shared() ? &joint_states : nullptr, slice_projection);
    // The published scheduler takes its step in BF16: it rounds the step size, the update and the new latents.
    const bool bfloat16_steps = cpu_kernels && bfloat16_matmuls;
    const auto step_rounded = [&](ggml_tensor* value) {
      return bfloat16_steps ? ggml_cast(operations.get(), ggml_cast(operations.get(), value, GGML_TYPE_BF16), GGML_TYPE_F32) : value;
    };
    auto* next = step_rounded(ggml_add(operations.get(), streams[0].tokens, step_rounded(ggml_mul(operations.get(), velocity, delta))));
    if (activation_planes > 1) flux_image_3_activation_planes(operations.get(), next, activation_planes, backend);
    if (float32_compute && !cpu_kernels) {
      if (is_cpu_backend(backend)) flux_image_3_cpu_q8_matmuls(operations.get(), next);
      flux_image_3_float32_weights(operations.get(), next, blas, nullptr, packed_cpu);
    }
    if (dense_quantized) flux_image_3_dense_matmuls(operations.get(), next, backend);
    if (float16_activations) flux_image_3_float16_activations(operations.get(), next);
    if (bfloat16_matmuls && !float32_compute && !cpu_kernels) flux_image_3_bfloat16_matmuls(operations.get(), next);
    if (float16_sums) flux_image_3_float16_sums(operations.get(), next);
    if (!slice_projection && memory.lent && memory.lent->lent()) {  // bring back what a graph of this size did not need
      memory.kept->release();
      memory.lent->free_places();
      auto& before = lent_for[total];
      // Another program may have given memory back since: then start again with every block on the card.
      if (before.room && memory.lent->room() >= before.room + memory.lent->block_bytes()) before = {};
      memory.lent->restore(before.blocks);
    }
    if (preview) ggml_set_output(velocity);  // keep the step velocity alive for the optional readback
    ggml_cgraph* graph = nullptr;
    std::vector<SharedLayers::Nodes> turns;
    if (denoiser.shared()) {
      graph = ggml_new_graph_custom(operations.get(), 16384, false);
      const auto nodes_until = [&](ggml_tensor* tensor) {
        ggml_build_forward_expand(graph, tensor);
        return ggml_graph_n_nodes(graph);
      };
      for (const int i : denoiser.turns()) {
        const int first = nodes_until(joint_states.at(size_t(i)));
        turns.push_back({first, nodes_until(joint_states.at(size_t(i) + 1))});
      }
    }
    Graph execution(operations.get(), data.get(), next, backend, memory, blas, graph, true);
    if (memory.lent) lent_for[total].blocks = memory.lent->lent();
    if (stream_rows) {
      std::vector<int32_t> rows;
      int32_t row = 0;
      for (const size_t mode : {2, 0, 1})
        if (counts[mode]) rows.insert(rows.end(), size_t(counts[mode]), row++);
      set(stream_rows, rows.data());
    }
    const auto zero = qwen_image_21_timestep(0.0f);
    for (size_t i = 0; i < streams.size(); ++i) {
      if (!streams[i].tokens) continue;
      set(streams[i].tokens, input_values[i].data());
      if (i) set(streams[i].timesteps, zero.data());
    }
    if (fused_attention) {
      const auto fill = [&](const FluxImage3Positions& table, int64_t first, int64_t tokens) {
        for (size_t axis = 0; axis < 4; ++axis)
          ggml_backend_tensor_set(table.axes[0], position[axis].data() + first, axis * tokens * sizeof(int32_t),
                                  tokens * sizeof(int32_t));
      };
      const auto factors = flux_image_3_rope_factors(kSpatialRopeScale);
      set(positions.factors, factors.data());
      fill(positions, 0, total);
      offset = 0;
      for (size_t i = 0; i < streams.size(); offset += counts[i++])
        if (streams[i].tokens) fill(streams[i].positions, offset, counts[i]);
    } else if (positions.interleaved) {
      // One RoPE call at scale 1/2. Double the two non-spatial coordinates to preserve their unit scale.
      std::vector<int32_t> table;
      table.reserve(size_t(total * positions_per_token));
      for (int64_t token = 0; token < total; ++token) {
        for (int64_t head = 0; head < positions_per_token / 4; ++head) {
          table.push_back(2 * position[0][token]);
          table.push_back(position[1][token]);
          table.push_back(position[2][token]);
          table.push_back(2 * position[3][token]);
        }
      }
      set(positions.interleaved, table.data());
    } else {
      for (size_t axis = 0; axis < 4; ++axis) set(positions.axes[axis], position[axis].data());
    }
    if (step_done) step_done(0);
    for (int step = 0; step < steps; ++step) {
      check_cancel();
      const auto current = schedule(step, steps, flow_shift);
      const auto following = schedule(step + 1, steps, flow_shift);
      const auto current_embedding = time_embedding(current, bfloat16_conditioning);
      const auto next_embedding = time_embedding(following, bfloat16_conditioning);
      const float exact = following - current, size = bfloat16_steps ? ggml_bf16_to_fp32(ggml_fp32_to_bf16(exact)) : exact;
      set(streams[0].timesteps, current_embedding.data());
      set(next_time, next_embedding.data());
      set(delta, &size);
      execution.compute(denoiser.shared(), turns);
      if (preview) {
        check_cancel();
        auto clean = read(next, noise.size());
        const auto toward = read(velocity, noise.size());
        for (size_t i = 0; i < clean.size(); ++i) clean[i] -= following * toward[i];
        preview(layout(clean, width, height, false));
      }
      if (step + 1 < steps) ggml_backend_tensor_copy(next, streams[0].tokens);
      if (step_done) step_done(step + 1);
    }
    auto latent = read(next, noise.size());
    if (memory.lent && memory.lent->lent()) {  // what there is room for now, with nothing kept, for the check above
      memory.kept->release();
      memory.lent->free_places();
      lent_for[total].room = memory.lent->room();
    }
    return latent;
  }

  std::vector<uint8_t> decode(std::span<const float> tokens, int width, int height) const {
    auto data = context(1 << 20);
    auto operations = context(16 << 20);
    auto* input = ggml_new_tensor_3d(data.get(), GGML_TYPE_F32, 2 * width, 2 * height, kLatentChannels);
    auto* graph = ggml_new_graph_custom(operations.get(), 8192, false);
    auto* image = vae.decode(operations.get(), input, graph);
    memory.scratch.release();
    Graph execution(operations.get(), data.get(), image, backend, memory, nullptr, graph);
    const auto unpacked = layout(tokens, width, height, false);
    set(input, unpacked.data());
    execution.compute();
    size_t pixels = size_t(width) * height * 256;
    auto planar = read(image, pixels * 3);
    std::vector<uint8_t> rgb(pixels * 3);
    for (size_t i = 0; i < pixels; ++i)
      for (size_t c = 0; c < 3; ++c) rgb[3 * i + c] = uint8_t((std::clamp(planar[c * pixels + i], -1.0f, 1.0f) + 1.0f) * 127.5f);
    return rgb;
  }

  ggml_backend* backend;
  ggml_backend* text_backend;
  FluxImage3Text text;
  bool float16_sums;
  bool dense_quantized;  // quantized weights are rebuilt as BF16 on the GPU for their matmuls
  bool cpu_kernels;  // the denoiser runs on the CPU GEMM and its fused operations
  FluxImage3Checkpoint denoiser;
  bool fused_attention;
  mutable GraphMemory memory;  // of the image backend; one request runs at a time
  std::unique_ptr<LentBlocks> lender;
  struct Lent {
    size_t blocks = 0, room = 0;  // what a denoiser graph borrowed, and LentBlocks::room() after it
  };
  mutable std::unordered_map<int64_t, Lent> lent_for;  // by the tokens of the graph
  FluxImage3Vae vae;

  // Runs work that takes its memory outside of the graphs above. When it finds too little, denoiser blocks leave the card.
  template <class Work>
  auto with_room(const Work& work) const {
    for (;;) {
      try {
        return work();
      } catch (const std::runtime_error& error) {
        if (!memory.lent || std::string_view(error.what()).find("allocation failed") == std::string_view::npos) throw;
        memory.kept->release();
        if (!memory.lent->free_places() && !memory.lent->lend()) throw;
      }
    }
  }

  // Same prompt -> same encoding, so a hit returns the identical tensor the encoder would compute.
  std::shared_ptr<const FluxImage3Prompt> encode(std::string_view prompt, const std::function<void()>& check_cancel) const {
    const auto size = [](const FluxImage3Prompt& value) {
      return value.hidden_states.size() * sizeof(float) + value.token_ids.size() * sizeof(int32_t);
    };
    {
      std::lock_guard lock(cache_mutex);
      for (auto entry = cache.begin(); entry != cache.end(); ++entry) {
        if (entry->first != prompt) continue;
        cache.splice(cache.begin(), cache, entry);
        return cache.front().second;
      }
    }
    // The encoder takes its own memory: a layer of weights and, for the longest prompts, over 3 GB of attention scores.
    if (memory.kept) memory.kept->make_room(size_t(4) << 30);
    auto encoded = std::make_shared<const FluxImage3Prompt>(with_room([&] { return text.encode(prompt, check_cancel); }));
    if (size(*encoded) > prompt_cache_bytes) return encoded;
    std::lock_guard lock(cache_mutex);
    cache.emplace_front(std::string(prompt), encoded);
    size_t total = 0;
    for (auto entry = cache.begin(); entry != cache.end();) {
      total += size(*entry->second);
      entry = total > prompt_cache_bytes ? cache.erase(entry) : std::next(entry);
    }
    return encoded;
  }

  ggml_backend* blas;
  bool float32_compute;
  int activation_planes;
  bool float16_activations;
  bool bfloat16_matmuls;
  bool bfloat16_conditioning;
  size_t prompt_cache_bytes;
  mutable std::mutex cache_mutex;
  mutable std::list<std::pair<std::string, std::shared_ptr<const FluxImage3Prompt>>> cache;
  std::array<float, kPackedChannels> mean;
  std::array<float, kPackedChannels> deviation;
};

FluxImage3Pipeline::FluxImage3Pipeline(const std::filesystem::path& diffusion, const std::filesystem::path& text,
                                       const std::filesystem::path& vae, ggml_backend* image_backend, ggml_backend* text_backend,
                                       FluxImage3WeightStorage storage, bool float_text, bool stream_text,
                                       bool direct_vae_decode, ggml_backend* denoiser_blas, FluxImage3Tuning tuning) {
  // FP32 casts read ordinary Q4 blocks, not the interleaved rows used by GGML's CPU matmul.
  // Keep the original layout and kernel selection for this path.
  if (tuning.cpu_repack && tuning.float32_compute && storage == FluxImage3WeightStorage::packed &&
      is_cpu_backend(image_backend))
    tuning.cpu_repack = false;
  model_ = std::make_unique<Model>(diffusion, text, vae, image_backend, text_backend, storage, float_text,
                                   stream_text, direct_vae_decode, denoiser_blas, tuning);
}

FluxImage3Pipeline::~FluxImage3Pipeline() = default;

std::string FluxImage3Pipeline::upsample(std::string_view system, std::string_view user, int max_new_tokens,
                                         float presence_penalty, const std::function<void()>& check_cancel) const {
  const GraphCancellation cancel_graphs({model_->text_backend}, check_cancel);
  if (model_->memory.kept) model_->memory.kept->release();  // its KV cache takes about 1.5 GB
  return model_->with_room([&] { return model_->text.upsample(system, user, max_new_tokens, presence_penalty, check_cancel); });
}

FluxImage3Output FluxImage3Pipeline::generate(std::string_view prompt, int width, int height, int steps, uint64_t seed,
                                              std::span<const FluxImage3Reference> references,
                                              const std::function<void()>& check_cancel, std::span<const float> fixed_noise,
                                              float flow_shift, const std::function<void(int)>& step_done,
                                              const std::function<void(std::span<const float>)>& preview) const {
  const auto valid_size = [](int value) { return value >= 64 && value <= 1024 && value % 16 == 0; };
  if (!valid_size(width) || !valid_size(height) || steps < 1 || steps > 100 || !(flow_shift > 0) || references.size() > 10)
    throw std::invalid_argument("invalid distilled FLUX Image request dimensions, steps, flow shift or reference count");
  width /= 16;
  height /= 16;
  const size_t noise_count = size_t(width) * height * kPackedChannels;
  std::vector<float> generated_noise;
  if (fixed_noise.empty()) {
    std::mt19937_64 random(seed);
    vc::NormalDistribution normal;
    generated_noise.resize(noise_count);
    for (auto& value : generated_noise) value = ggml_bf16_to_fp32(ggml_fp32_to_bf16(normal(random)));
    fixed_noise = generated_noise;
  } else if (fixed_noise.size() != noise_count) {
    throw std::invalid_argument("wrong FLUX Image noise dimensions");
  }
  check_cancel();
  const GraphCancellation cancel_graphs({model_->backend, model_->text_backend}, check_cancel);
  std::array<std::vector<int32_t>, 4> positions;
  const auto push = [&](int t, int y, int x, int index) {
    positions[0].push_back(t);
    positions[1].push_back(y);
    positions[2].push_back(x);
    positions[3].push_back(index);
  };
  for (int y = 0; y < height; ++y)
    for (int x = 0; x < width; ++x) push(0, y, x, 0);
  std::vector<float> conditioning;
  for (size_t i = 0; i < references.size(); ++i) {
    const auto& image = references[i];
    if (!valid_size(image.width) || !valid_size(image.height) || image.rgb.size() != size_t(image.width) * image.height * 3)
      throw std::invalid_argument("invalid FLUX Image reference dimensions");
    check_cancel();
    auto tokens = model_->reference(image);
    conditioning.insert(conditioning.end(), tokens.begin(), tokens.end());
    for (int y = 0; y < image.height / 16; ++y)
      for (int x = 0; x < image.width / 16; ++x) push(0, y, x, -int(i + 1));
  }
  check_cancel();
  // MM_FLUX_PHASES=1 prints per-request phase times to stderr (profiling only).
  static const bool phases = std::getenv("MM_FLUX_PHASES") != nullptr;
  using clock = std::chrono::steady_clock;
  auto mark = clock::now();
  const auto lap = [&](const char* phase) {
    if (!phases) return;
    const auto now = clock::now();
    std::fprintf(stderr, "flux phase %s %.1f ms\n", phase, std::chrono::duration<double, std::milli>(now - mark).count());
    mark = now;
  };
  lap("references");
  const auto prompt_tokens = model_->encode(prompt, check_cancel);
  lap("text");
  for (size_t i = 0; i < prompt_tokens->token_ids.size(); ++i) push(0, 0, 0, int(i));
  const auto sample = [&](bool slice_projection) {
    return model_->sample(prompt_tokens->hidden_states, fixed_noise, conditioning, width, height, steps, flow_shift, positions,
                          check_cancel, step_done, preview, slice_projection);
  };
  std::vector<float> tokens;
  try {
    tokens = sample(false);
  } catch (const DenoiserWorkspaceError&) {
    if (!model_->can_slice_projection(conditioning.size() / kPackedChannels, positions[0].size())) throw;
    // Discard the failed graph's reservation. The references, text, initial noise and positions are still unchanged.
    model_->memory.kept->release();
    check_cancel();
    tokens = sample(true);
  }
  lap("denoise");
  check_cancel();
  auto rgb = model_->decode(tokens, width, height);
  if (model_->memory.lent) model_->memory.lent->trim();
  lap("vae");
  if (references.size() > 2 && model_->memory.kept) model_->memory.kept->release();  // several references take GBs
  return {std::move(tokens), std::move(rgb)};
}

}  // namespace vc::media

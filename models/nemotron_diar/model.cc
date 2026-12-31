#include "model.h"

#include "attention.h"

#include "../cohere_asr/pack_file.h"
#include "gelu.h"
#include "gemm_bf16.h"
#include "gemm_narrow.h"

#include "vc/cpu/kernels.h"

#include <gguf.h>

#include <algorithm>
#include <array>
#include <atomic>
#include <cmath>
#include <cstring>
#include <deque>
#include <limits>
#include <new>
#include <numeric>
#include <stdexcept>
#include <string>
#include <string_view>
#include <system_error>
#include <thread>
#include <vector>
#if defined(__APPLE__)
#include <TargetConditionals.h>
#endif

namespace mm_diar {
namespace {

constexpr int kHeads = 8, kHeadDim = kDim / kHeads, kHidden = 2048, kLayers = 31;
constexpr int kHead = 192;  // width of the speaker head
constexpr float kEps = 1e-5f;

[[noreturn]] void fail(const std::string& what) { throw std::runtime_error("Nemotron diarization pack: " + what); }

// Arm CPUs other than an iPhone's or iPad's hold the BF16 weights as F16. ggml has a NEON kernel for F16 x F32 products
// but no Arm kernel for BF16 at any chip level, so those matmuls ran on a scalar loop: about 12 times slower on Android,
// and 14 times slower on a Mac's CPU (Apple M6: 11.2 s as BF16, 0.80 s as F16). F16 holds every BF16 value of magnitude
// from 6.1e-5 to 65504 exactly. iOS is left as it was: this has not been measured on an iPhone.
#if (defined(__aarch64__) || defined(_M_ARM64)) && !(defined(__APPLE__) && !TARGET_OS_OSX)
constexpr bool kBf16AsF16 = true;
#else
constexpr bool kBf16AsF16 = false;
#endif

struct Norm { ggml_tensor *w, *b; };
// A weight matrix repacked for the repo's CPU GEMM.
struct Packed {
  vc::cpu::PackedB b;
  const float* bias;
  const float* plain = nullptr;  // SME2 Macs: the file's [N][K] weight, for Accelerate; b then holds only K and N
};
struct Linear {
  ggml_tensor *w, *b;  // b is null for the biasless projections
  const Packed* cpu = nullptr;
  const mm_diar::Bf16B* cpu16 = nullptr;
  const mm_diar::NarrowB* narrow = nullptr;
};
struct Layer {
  Norm attn_norm, ffn_norm;
  Linear q, k, v, o, up, down;
};

// One thread's share of a CPU matmul node: out = x . W^T + bias, plus the second input when there is one.
void linear_task(ggml_tensor* dst, int ith, int nth, void* data) {
  const Packed& packed = *static_cast<const Packed*>(data);
  const ggml_tensor *x = dst->src[0], *residual = dst->src[1];
#ifdef MM_DIAR_ACCELERATE
  if (packed.plain) {
    // Two callers: with one the matrix units wait for it, with more they wait for each other (M6).
    const int callers = std::min(nth, 2), M = static_cast<int>(x->ne[1]), K = packed.b.K, N = packed.b.N;
    const int m0 = ith * M / callers, m1 = (ith + 1) * M / callers;
    if (ith >= callers || m0 == m1) return;
    float* y = static_cast<float*>(dst->data);
    cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasTrans, m1 - m0, N, K, 1.f,
                static_cast<const float*>(x->data) + int64_t(m0) * K, K, packed.plain, K, 0.f, y + int64_t(m0) * N, N);
    for (int m = m0; m < m1; ++m) {
      float* row = y + int64_t(m) * N;
      if (packed.bias) vDSP_vadd(row, 1, packed.bias, 1, row, 1, N);
      if (residual) vDSP_vadd(row, 1, static_cast<const float*>(residual->data) + int64_t(m) * N, 1, row, 1, N);
    }
    return;
  }
#endif
  vc::cpu::Epilogue epilogue;
  epilogue.bias = packed.bias;
  if (residual) {
    epilogue.residual = static_cast<const float*>(residual->data);
    epilogue.ld_residual = dst->ne[0];
  }
  // Two shares a thread: with one, the kernel's task grid can leave half the threads only the few rows past its 288
  // row block (300 rows x 512 x 512 then took twice as long).
  for (int share = ith; share < 2 * nth; share += nth) {
    vc::cpu::gemm_rank(static_cast<const float*>(x->data), x->ne[0], packed.b, static_cast<float*>(dst->data),
                       dst->ne[0], static_cast<int>(x->ne[1]), epilogue, share, 2 * nth);
  }
}

// One thread's share of a BF16 matmul node on the CPU.
void bf16_task(ggml_tensor* dst, int ith, int nth, void* data) {
#ifdef MM_BF16_TARGET
  const ggml_tensor *x = dst->src[0], *residual = dst->src[1];
  mm_diar::gemm_bf16(static_cast<const float*>(x->data), *static_cast<const mm_diar::Bf16B*>(data),
                     static_cast<float*>(dst->data), static_cast<int>(x->ne[1]),
                     residual ? static_cast<const float*>(residual->data) : nullptr, ith, nth);
#endif
}

// One thread's share of an F16, BF16 or Q8_0 matmul node on an AVX2 CPU.
void narrow_task(ggml_tensor* dst, int ith, int nth, void* data) {
#ifdef MM_AVX2_TARGET
  const ggml_tensor *x = dst->src[0], *residual = dst->src[1];
  mm_diar::gemm_narrow(static_cast<const float*>(x->data), *static_cast<const mm_diar::NarrowB*>(data),
                       static_cast<float*>(dst->data), static_cast<int>(x->ne[1]),
                       residual ? static_cast<const float*>(residual->data) : nullptr, ith, nth);
#endif
}

// One thread's share of a CPU GELU node.
void gelu_task(ggml_tensor* dst, const ggml_tensor* src, int ith, int nth, void*) {
  const int64_t n = ggml_nelements(src), begin = n * ith / nth, end = n * (ith + 1) / nth;
  gelu_erf(static_cast<const float*>(src->data) + begin, static_cast<float*>(dst->data) + begin, end - begin);
}

}  // namespace

struct Model::Weights {
  Linear proj_in, head_proj, upsample, dense, out;
  Norm input_norm, norm;
  std::array<Layer, kLayers> layers;
  std::deque<Packed> packed;  // a deque: Linear::cpu points into it
  std::deque<mm_diar::Bf16B> packed16;
  std::deque<mm_diar::NarrowB> narrow;
};

Model::Model(const std::filesystem::path& path, int threads, ggml_backend_t backend)
    : backend_(backend), w_(std::make_unique<Weights>()) {
  struct Gguf {
    gguf_context* p = nullptr;
    ~Gguf() { if (p) gguf_free(p); }
  } gguf;
  try {
    // The shared loader's own messages name the Cohere pack it was written for.
    if (!std::filesystem::is_regular_file(path)) fail("cannot open " + path.string());
    pack_ = std::make_unique<mm_cohere_asr::PackFile>(path);
    const auto read = [](void* source, void* output, uint64_t offset, size_t length) {
      return static_cast<const mm_cohere_asr::PackFile*>(source)->read(offset, output, length);
    };
    gguf.p = gguf_init_from_callback(read, pack_.get(), 1 << 20, pack_->size(), {true, &weights_context_});
    if (!gguf.p) fail("not a GGUF file");
    if (gguf_get_alignment(gguf.p) != 32) fail("bad alignment");
    const auto architecture = gguf_find_key(gguf.p, "general.architecture");
    if (architecture < 0 || gguf_get_kv_type(gguf.p, architecture) != GGUF_TYPE_STRING ||
        std::strcmp(gguf_get_val_str(gguf.p, architecture), "nemotron_diar")) {
      fail("not a Nemotron diarization pack");
    }

    // Matmul matrices may be at any precision ggml multiplies; everything else is F32.
    const auto tensor = [&](const std::string& name, bool matrix, int64_t n0, int64_t n1 = 1, int64_t n2 = 1) {
      ggml_tensor* t = ggml_get_tensor(weights_context_, name.c_str());
      const bool type = t && (t->type == GGML_TYPE_F32 ||
                              (matrix && (t->type == GGML_TYPE_BF16 || t->type == GGML_TYPE_F16 ||
                                          ggml_is_quantized(t->type))));
      if (!type || t->ne[0] != n0 || t->ne[1] != n1 || t->ne[2] != n2 || t->ne[3] != 1) {
        fail("tensor " + name + " is missing or has the wrong type or shape");
      }
      return t;
    };
    const auto linear = [&](const std::string& name, int64_t in, int64_t out) {
      return Linear{tensor(name + ".weight", true, in, out), tensor(name + ".bias", false, out)};
    };
    const auto unbiased = [&](const std::string& name, int64_t in, int64_t out) {
      return Linear{tensor(name + ".weight", true, in, out), nullptr};
    };
    const auto norm = [&](const std::string& name) {
      return Norm{tensor(name + ".weight", false, kDim), tensor(name + ".bias", false, kDim)};
    };
    w_->proj_in = unbiased("proj_in", kStacked, kDim);
    w_->input_norm = norm("input_norm");
    w_->norm = norm("norm");
    w_->head_proj = linear("head_proj", kDim, kHead);
    w_->upsample = {tensor("upsample.weight", false, 3, kHead, kStack * kHead),
                    tensor("upsample.bias", false, kStack * kHead)};
    w_->dense = linear("classifier.dense", kHead, kHead);
    w_->out = linear("classifier.out", kHead, kSpeakers);
    for (int i = 0; i < kLayers; ++i) {
      const std::string p = "blk." + std::to_string(i) + ".";
      w_->layers[i] = {norm(p + "attn_norm"),           norm(p + "ffn_norm"),
                       unbiased(p + "attn_q", kDim, kDim), unbiased(p + "attn_k", kDim, kDim),
                       unbiased(p + "attn_v", kDim, kDim), linear(p + "attn_o", kDim, kDim),
                       linear(p + "ffn_up", kDim, kHidden), linear(p + "ffn_down", kHidden, kDim)};
    }
    ggml_tensor* silence = tensor("silence_embeds", false, kDim);

    std::vector<mm_cohere_asr::PackTensor> placed;
    const uint64_t data = gguf_get_data_offset(gguf.p);
    for (int64_t i = 0; i < gguf_get_n_tensors(gguf.p); ++i) {
      placed.push_back({ggml_get_tensor(weights_context_, gguf_get_tensor_name(gguf.p, i)),
                        data + gguf_get_tensor_offset(gguf.p, i)});
    }
    std::sort(placed.begin(), placed.end(), [](const auto& a, const auto& b) { return a.offset < b.offset; });
    const bool f16 = kBf16AsF16 &&
                     ggml_backend_dev_type(ggml_backend_get_device(backend_)) == GGML_BACKEND_DEVICE_TYPE_CPU;
    weights_buffer_ =
        f16 ? mm_cohere_asr::place_weights_bf16_as_f16(*pack_, placed, weights_context_, backend_, half_buffer_)
            : mm_cohere_asr::place_weights(*pack_, placed, weights_context_, backend_);
    ggml_backend_buffer_set_usage(weights_buffer_, GGML_BACKEND_BUFFER_USAGE_WEIGHTS);

    auto* device = ggml_backend_get_device(backend_);
    if (ggml_backend_dev_type(device) == GGML_BACKEND_DEVICE_TYPE_CPU) {
      // Looked up at run time: release CPU builds load the backend as a module (GGML_BACKEND_DL).
      const auto set_threads = reinterpret_cast<ggml_backend_set_n_threads_t>(
          ggml_backend_reg_get_proc_address(ggml_backend_dev_backend_reg(device), "ggml_backend_set_n_threads"));
      if (!set_threads) throw std::runtime_error("incompatible ggml CPU backend");
      set_threads(backend_, threads);
      // The repo's F32 GEMM is about a quarter faster than ggml's on these shapes; it needs its own copy of the
      // weights, as do the BF16 one for CPUs with AVX-512 BF16 and the F16, BF16 and Q8_0 one for CPUs with AVX2 and
      // no AVX-512. Elsewhere those precisions stay on ggml.
      if (vc::platform::best_isa() != vc::platform::Isa::kScalar) {
        struct Repack {
          Linear* l;
          int in, out;
        };
        std::vector<Repack> repack;  // F16, BF16 and Q8_0 weights, done below
        const bool avx2_only = !vc::platform::cpu_features().avx512f && mm_diar::narrow_gemm_runs();
        const auto pack = [&](Linear& l, int in, int out) {
          const bool half = l.w->type == GGML_TYPE_F16 || l.w->type == GGML_TYPE_BF16;
          if ((l.w->type == GGML_TYPE_BF16 && mm_diar::bf16_gemm_runs()) ||
              (avx2_only && (half || l.w->type == GGML_TYPE_Q8_0))) {
            repack.push_back({&l, in, out});
            return;
          }
          if (l.w->type != GGML_TYPE_F32) return;
          if (mm_diar::apple_sme2()) {
            vc::cpu::PackedB shape;
            shape.K = in, shape.N = out;
            l.cpu = &w_->packed.emplace_back(Packed{std::move(shape), l.b ? static_cast<const float*>(l.b->data) : nullptr,
                                                    static_cast<const float*>(l.w->data)});
            return;
          }
          l.cpu = &w_->packed.emplace_back(
              Packed{vc::cpu::pack_b_nr(static_cast<const float*>(l.w->data), in, out, in, true, 16),
                     l.b ? static_cast<const float*>(l.b->data) : nullptr});
          pack_->release(l.w->data, ggml_nbytes(l.w));  // the packed copy replaces the file's
        };
        pack(w_->proj_in, kStacked, kDim);
        pack(w_->head_proj, kDim, kHead);
        pack(w_->upsample, 3 * kHead, kStack * kHead);
        pack(w_->dense, kHead, kHead);
        pack(w_->out, kHead, kSpeakers);
        for (Layer& layer : w_->layers) {
          for (Linear* l : {&layer.q, &layer.k, &layer.v, &layer.o}) pack(*l, kDim, kDim);
          pack(layer.up, kDim, kHidden);
          pack(layer.down, kHidden, kDim);
        }
#ifdef MM_BF16_TARGET
        // On all the threads: with one, a warm start was about 50 ms slower than with F32 weights.
        const bool wide = mm_diar::bf16_gemm_runs();  // then the list holds BF16 weights only
        if (wide) w_->packed16.resize(repack.size());
        if (!wide) w_->narrow.resize(repack.size());
        std::atomic<size_t> next{0};
        std::atomic<bool> full{false};
        const auto work = [&] {
          for (size_t i; (i = next++) < repack.size();) {
            const Linear& l = *repack[i].l;
            try {
              const float* bias = l.b ? static_cast<const float*>(l.b->data) : nullptr;
              if (wide) {
                w_->packed16[i] = mm_diar::pack_bf16(static_cast<const uint16_t*>(l.w->data), repack[i].in,
                                                     repack[i].out, bias);
              } else {
                const mm_diar::Narrow type = l.w->type == GGML_TYPE_F16    ? mm_diar::Narrow::kF16
                                             : l.w->type == GGML_TYPE_BF16 ? mm_diar::Narrow::kBf16
                                                                           : mm_diar::Narrow::kQ8;
                w_->narrow[i] = mm_diar::pack_narrow(type, l.w->data, repack[i].in, repack[i].out, bias);
              }
              pack_->release(l.w->data, ggml_nbytes(l.w));  // at once: the file's pages and the copy add up
            } catch (const std::bad_alloc&) {
              full = true;
            }
          }
        };
        std::vector<std::thread> helpers;
        helpers.reserve(static_cast<size_t>(std::max(threads - 1, 0)));  // no reallocation once a thread runs
        try {
          for (int t = 1; t < threads; ++t) helpers.emplace_back(work);
        } catch (const std::system_error&) {
          // No more threads can start (a process limit): those that did, and this one, repack the rest.
        }
        work();
        for (std::thread& helper : helpers) helper.join();
        if (full) throw std::bad_alloc();
        for (size_t i = 0; i < repack.size(); ++i) {
          if (wide) {
            repack[i].l->cpu16 = &w_->packed16[i];
          } else {
            repack[i].l->narrow = &w_->narrow[i];
          }
        }
#endif
      }
    }
    silence_.resize(kDim);
    ggml_backend_tensor_get(silence, silence_.data(), 0, ggml_nbytes(silence));
    allocator_ = ggml_gallocr_new(ggml_backend_get_default_buffer_type(backend_));
  } catch (...) {
    if (weights_buffer_) ggml_backend_buffer_free(weights_buffer_);
    if (half_buffer_) ggml_backend_buffer_free(half_buffer_);
    if (weights_context_) ggml_free(weights_context_);
    ggml_backend_free(backend_);
    throw;
  }
}

Model::~Model() {
  if (allocator_) ggml_gallocr_free(allocator_);
  if (weights_buffer_) ggml_backend_buffer_free(weights_buffer_);
  if (half_buffer_) ggml_backend_buffer_free(half_buffer_);
  if (weights_context_) ggml_free(weights_context_);
  ggml_backend_free(backend_);
}

// shortcut: the graph is built at every pass because the frame counts move as the FIFOs fill and drain. Reuse it once a
// profile shows that building is a cost.
void Model::run(std::span<Pass> passes, bool exact_attention) {
  const int streams = static_cast<int>(passes.size());
  // ggml's CUDA kernel for F32 multiplies by 4 to 16 columns rounds to TF32, whatever NVIDIA_TF32_OVERRIDE says. A
  // streaming chunk is that small, and so is a stream's first window: on a GPU every multiply gets at least 17 columns.
  const bool cpu = ggml_backend_dev_type(ggml_backend_get_device(backend_)) == GGML_BACKEND_DEVICE_TYPE_CPU;
  const int64_t least = cpu ? 0 : 17;
  // Every stream gets a window of the same size: its cached frames, then its new ones, then rows nobody reads.
  std::vector<int64_t> old(streams), fresh(streams);
  int64_t old_all = 0, fresh_all = 0, window = least, keys = 0;
  for (int b = 0; b < streams; ++b) {
    old[b] = static_cast<int64_t>(passes[b].cached.size() / kDim);
    fresh[b] = static_cast<int64_t>(passes[b].mel.size() / kStacked);
    old_all += old[b];
    fresh_all += fresh[b];
    window = std::max(window, old[b] + fresh[b]);
    keys = std::max(keys, old[b] + fresh[b] - passes[b].pad);
  }
  bool masked = false, short_of_window = false;
  for (int b = 0; b < streams; ++b) {
    masked |= old[b] + fresh[b] - passes[b].pad < keys;
    short_of_window |= old[b] + fresh[b] < window;
  }
  constexpr size_t kNodes = 4096;
  static thread_local std::vector<uint8_t> arena(ggml_tensor_overhead() * kNodes +
                                                 ggml_graph_overhead_custom(kNodes, false));
  std::unique_ptr<ggml_context, void (*)(ggml_context*)> context(
      ggml_init({arena.size(), arena.data(), true}), ggml_free);
  ggml_context* c = context.get();
  const std::string_view reg = ggml_backend_reg_name(ggml_backend_dev_backend_reg(ggml_backend_get_device(backend_)));
  const bool cuda = reg == "CUDA", rocm = reg == "ROCm";

  const auto linear = [&](const Linear& l, ggml_tensor* x, ggml_tensor* residual = nullptr) {
    if (l.cpu16) {
      ggml_tensor* args[] = {x, residual};
      return ggml_custom_4d(c, GGML_TYPE_F32, l.cpu16->N, x->ne[1], 1, 1, args, residual ? 2 : 1, bf16_task,
                            GGML_N_TASKS_MAX, const_cast<mm_diar::Bf16B*>(l.cpu16));
    }
    if (l.narrow) {
      ggml_tensor* args[] = {x, residual};
      return ggml_custom_4d(c, GGML_TYPE_F32, l.narrow->N, x->ne[1], 1, 1, args, residual ? 2 : 1, narrow_task,
                            GGML_N_TASKS_MAX, const_cast<mm_diar::NarrowB*>(l.narrow));
    }
    if (l.cpu) {
      ggml_tensor* args[] = {x, residual};
      return ggml_custom_4d(c, GGML_TYPE_F32, l.cpu->b.N, x->ne[1], 1, 1, args, residual ? 2 : 1, linear_task,
                            GGML_N_TASKS_MAX, const_cast<Packed*>(l.cpu));
    }
    ggml_tensor* y = ggml_mul_mat(c, l.w, x);
    // On RDNA3, rocBLAS rounds the sums of an F16 or BF16 matmul by amounts that depend on how many streams share the
    // pass, enough to move speaker turns. This flag, in the unused weights' precision slot, sends it to the WMMA kernel
    // of tools/image_ggml_hip_wmma.patch, which sums in F32.
    if (rocm && (l.w->type == GGML_TYPE_F16 || l.w->type == GGML_TYPE_BF16)) y->op_params[2] = GGML_PREC_F16;
    if (l.b) y = ggml_add(c, y, l.b);
    return residual ? ggml_add(c, residual, y) : y;
  };
  const auto norm = [&](const Norm& m, ggml_tensor* x) {
    return ggml_add(c, ggml_mul(c, ggml_norm(c, x, kEps), m.w), m.b);
  };
  const auto input = [&](ggml_tensor* t) {
    ggml_set_input(t);
    return t;
  };

  // The new frames of all streams are pre-encoded together; get_rows then lays out every window from the cached and
  // the new frames.
  ggml_tensor* frames = input(ggml_new_tensor_2d(c, GGML_TYPE_F32, kStacked, std::max(fresh_all, least)));
  ggml_tensor* embed = linear(w_->proj_in, frames);
  ggml_set_output(embed);
  ggml_tensor* state = old_all ? input(ggml_new_tensor_2d(c, GGML_TYPE_F32, kDim, old_all)) : nullptr;
  ggml_tensor* order = input(ggml_new_tensor_1d(c, GGML_TYPE_I32, window * streams));
  ggml_tensor* positions = input(ggml_new_tensor_1d(c, GGML_TYPE_I32, window));  // restart at 0 every step
  ggml_tensor* rows = state ? ggml_concat(c, state, embed, 1) : embed;
  ggml_tensor* x = norm(w_->input_norm, ggml_get_rows(c, rows, order));  // [dim, window * streams]

  // Exact attention is the fused F32 kernel where ggml has one, separate matrix multiplies otherwise. The kernel is
  // CUDA only: another GPU backend would read its flag as plain flash attention, with keys and values in F16. An SME2
  // Mac's CPU has its own F32 kernel, for both settings.
  const Attention attention = cpu && apple_sme2() ? Attention::kAccelerate
                              : !exact_attention  ? Attention::kFlash
                              : kFusedF32 && cuda ? Attention::kFusedF32
                                                  : Attention::kMatmul;
  const bool matmul = attention == Attention::kMatmul;

  // A stream with fewer keys than the widest one gets -inf attention bias on the rest.
  ggml_tensor* bias = nullptr;
  ggml_tensor* mask = nullptr;  // [keys, window, 1, streams]: every attention path wants a row per query
  if (masked) {
    const ggml_type type = matmul || attention == Attention::kAccelerate ? GGML_TYPE_F32 : GGML_TYPE_F16;
    bias = input(ggml_new_tensor_4d(c, type, keys, 1, 1, streams));
    mask = ggml_repeat_4d(c, bias, keys, window, 1, streams);
  }

  const float scale = 1.f / std::sqrt(static_cast<float>(kHeadDim));
  for (const Layer& layer : w_->layers) {
    ggml_tensor* normed = norm(layer.attn_norm, x);
    // The fused kernels can read strided rows. On CUDA the copies are a tenth of the step; on the CPU reading
    // contiguous rows is slightly faster than not copying.
    const auto solid = [&](ggml_tensor* t) { return cpu || matmul ? ggml_cont(c, t) : t; };
    // [dim, window * streams] -> [head dim, heads, window, streams], rotated for q and k (split halves, over the whole
    // head) -> [head dim, window, heads, streams]
    const auto heads = [&](const Linear& l, bool rotate) {
      ggml_tensor* t = ggml_reshape_4d(c, linear(l, normed), kHeadDim, kHeads, window, streams);
      if (rotate) {
        t = ggml_rope_ext(c, t, positions, nullptr, kHeadDim, GGML_ROPE_TYPE_NEOX, 0, 10000.f, 1.f, 0.f, 1.f, 0.f, 0.f);
      }
      return solid(ggml_permute(c, t, 0, 2, 1, 3));
    };
    ggml_tensor* q = heads(layer.q, true);
    // Padding sits at the end, so attending to the first keys frames leaves it out.
    const auto kept = [&](ggml_tensor* t) {
      return keys < window ? solid(ggml_view_4d(c, t, kHeadDim, keys, kHeads, streams, t->nb[1], t->nb[2], t->nb[3], 0))
                           : t;
    };
    ggml_tensor* k = kept(heads(layer.k, true));
    ggml_tensor* v = kept(heads(layer.v, false));
    ggml_tensor* a = attend(c, q, k, v, mask, scale, attention);  // [head dim, heads, window, streams]
    x = linear(layer.o, ggml_reshape_2d(c, a, kDim, window * streams), x);
    ggml_tensor* f = linear(layer.up, norm(layer.ffn_norm, x));
    f = cpu ? ggml_map_custom1(c, f, gelu_task, GGML_N_TASKS_MAX, nullptr) : ggml_gelu_erf(c, f);
    x = linear(layer.down, f, x);
  }

  // The head: a 3-tap convolution (zero padded) makes 8 sub-frames of each 80 ms frame, then a two-layer classifier.
  ggml_tensor* h = linear(w_->head_proj, norm(w_->norm, x));  // [head, window * streams]
  // The convolution must see zeros after a stream's last frame.
  ggml_tensor* real = nullptr;
  if (short_of_window) {
    real = input(ggml_new_tensor_2d(c, GGML_TYPE_F32, 1, window * streams));
    h = ggml_mul(c, h, real);
  }
  h = ggml_reshape_3d(c, h, kHead, window, streams);
  h = ggml_cont(c, ggml_permute(c, h, 1, 0, 2, 3));  // [window, head, streams]
  // An F32 im2col: ggml_conv_1d would round the activations to F16.
  ggml_tensor* columns = ggml_im2col(c, w_->upsample.w, h, 1, 0, 1, 0, 1, 0, false, GGML_TYPE_F32);
  const Linear upsample{ggml_reshape_2d(c, w_->upsample.w, 3 * kHead, kStack * kHead), w_->upsample.b,
                        w_->upsample.cpu};
  ggml_tensor* up = linear(upsample, ggml_reshape_2d(c, columns, 3 * kHead, window * streams));
  up = ggml_reshape_2d(c, up, kHead, kStack * window * streams);
  ggml_tensor* out = linear(w_->out, ggml_relu(c, linear(w_->dense, ggml_relu(c, up))));
  ggml_set_output(out);

  ggml_cgraph* graph = ggml_new_graph_custom(c, kNodes, false);
  ggml_build_forward_expand(graph, out);
  if (!ggml_gallocr_alloc_graph(allocator_, graph)) {
    // A failed reserve keeps the graph's shape without a buffer, and the next run would use it: start over.
    ggml_gallocr_free(allocator_);
    allocator_ = ggml_gallocr_new(ggml_backend_get_default_buffer_type(backend_));
    throw std::runtime_error("cannot allocate the diarization graph");
  }
  std::vector<int32_t> index(static_cast<size_t>(window) * streams, 0), at(static_cast<size_t>(window));
  std::iota(at.begin(), at.end(), 0);
  ggml_backend_tensor_set(positions, at.data(), 0, ggml_nbytes(positions));
  for (int64_t b = 0, o = 0, f = 0; b < streams; o += old[b], f += fresh[b], ++b) {
    const Pass& pass = passes[b];
    int32_t* row = index.data() + b * window;
    std::iota(row, row + old[b], static_cast<int32_t>(o));
    std::iota(row + old[b], row + old[b] + fresh[b], static_cast<int32_t>(old_all + f));
    ggml_backend_tensor_set(frames, pass.mel.data(), f * kStacked * sizeof(float), pass.mel.size_bytes());
    if (old[b]) ggml_backend_tensor_set(state, pass.cached.data(), o * kDim * sizeof(float), pass.cached.size_bytes());
  }
  ggml_backend_tensor_set(order, index.data(), 0, ggml_nbytes(order));
  if (bias) {
    std::vector<float> values(static_cast<size_t>(keys) * streams, 0.f);
    for (int b = 0; b < streams; ++b) {
      std::fill(values.begin() + b * keys + (old[b] + fresh[b] - passes[b].pad), values.begin() + (b + 1) * keys,
                -std::numeric_limits<float>::infinity());
    }
    if (bias->type == GGML_TYPE_F32) {
      ggml_backend_tensor_set(bias, values.data(), 0, ggml_nbytes(bias));
    } else {
      std::vector<ggml_fp16_t> half(values.size());
      ggml_fp32_to_fp16_row(values.data(), half.data(), static_cast<int64_t>(values.size()));
      ggml_backend_tensor_set(bias, half.data(), 0, ggml_nbytes(bias));
    }
  }
  if (real) {
    std::vector<float> ones(static_cast<size_t>(window) * streams, 0.f);
    for (int b = 0; b < streams; ++b) std::fill_n(ones.begin() + b * window, old[b] + fresh[b], 1.f);
    ggml_backend_tensor_set(real, ones.data(), 0, ggml_nbytes(real));
  }
  if (ggml_backend_graph_compute(backend_, graph) != GGML_STATUS_SUCCESS) {
    throw std::runtime_error("diarization graph compute failed");
  }
  for (int64_t b = 0, f = 0; b < streams; f += fresh[b], ++b) {
    Pass& pass = passes[b];
    pass.embeds.resize(static_cast<size_t>(fresh[b]) * kDim);
    ggml_backend_tensor_get(embed, pass.embeds.data(), f * kDim * sizeof(float), pass.embeds.size() * sizeof(float));
    pass.logits.resize(static_cast<size_t>(kStack * (old[b] + fresh[b])) * kSpeakers);
    ggml_backend_tensor_get(out, pass.logits.data(), b * kStack * window * kSpeakers * sizeof(float),
                            pass.logits.size() * sizeof(float));
  }
}

}  // namespace mm_diar

#include "ast.h"

#include "frontend.h"
#include "gelu.h"

#include <gguf.h>

#include "../apple_sgemm.h"

#include <algorithm>
#include <array>
#include <cassert>
#include <cmath>
#include <cstring>
#include <new>
#include <stdexcept>
#include <thread>

#ifdef _WIN32
#define NOMINMAX
#include <windows.h>
#else
#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>
#endif

namespace mm_ast {
namespace {

constexpr int kDim = 768, kHeads = 12, kHeadDim = kDim / kHeads, kHidden = 3072, kLayers = 12;
constexpr int kTokens = kPatches + 2;  // [CLS], distillation, patches
constexpr int kPadded = (kTokens + 63) / 64 * 64;  // keys for Metal's flash attention kernels
constexpr float kEps = 1e-12f;
#if defined(__APPLE__) && defined(__aarch64__) && TARGET_OS_OSX
constexpr int kAppleF16SgemmTile = 64;
constexpr size_t kAppleF16SgemmScratchValues = (1u << 20) / sizeof(float);

struct AppleF16SgemmScratch {
  float* data;
  size_t capacity;
};

void apple_f16_sgemm_task(ggml_tensor* out, int thread, int, void* user_data) {
  if (thread != 0) return;  // Accelerate owns its threading.
  const auto* scratch = static_cast<const AppleF16SgemmScratch*>(user_data);
  const ggml_tensor* w = out->src[0];
  const ggml_tensor* x = out->src[1];
  const int k = static_cast<int>(w->ne[0]);
  const int m = static_cast<int>(w->ne[1]);
  const int n = static_cast<int>(x->ne[1]);
  const int64_t batches = x->ne[2] * x->ne[3];
  const auto* weights = static_cast<const ggml_fp16_t*>(w->data);
  const auto* input = static_cast<const float*>(x->data);
  auto* output = static_cast<float*>(out->data);
  for (int64_t batch = 0; batch < batches; ++batch) {
    const int64_t weight_batch = w->ne[2] == 1 ? 0 : batch % x->ne[2];
    const ggml_fp16_t* batch_weights = weights + weight_batch * k * m;
    for (int m0 = 0; m0 < m; m0 += kAppleF16SgemmTile) {
      const int tile_m = std::min(kAppleF16SgemmTile, m - m0);
      const size_t tile_values = static_cast<size_t>(k) * tile_m;
      // The caller checks this bound before creating the node; keep the callback allocation-free and non-throwing.
      assert(tile_values <= scratch->capacity);
      ggml_fp16_to_fp32_row(batch_weights + static_cast<size_t>(m0) * k, scratch->data,
                            static_cast<int64_t>(tile_values));
      // C is row-major [n,m]. A tile begins at column m0 in every row, so ldc remains the full output width m.
      cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasTrans, n, tile_m, k, 1.0f,
                  input + batch * k * n, k, scratch->data, k, 0.0f, output + batch * m * n + m0, m);
    }
  }
}
#endif

[[noreturn]] void fail(const std::string& what) { throw std::runtime_error("AST pack: " + what); }

struct Norm { ggml_tensor *w, *b; };
struct Linear { ggml_tensor *w, *b; };

bool on_metal(ggml_backend_dev_t device) {
  return !std::strcmp(ggml_backend_reg_name(ggml_backend_dev_backend_reg(device)), "MTL");
}

// One thread's share of a CPU GELU node.
void gelu_task(ggml_tensor* dst, const ggml_tensor* src, int ith, int nth, void*) {
  const int64_t n = ggml_nelements(src), begin = n * ith / nth, end = n * (ith + 1) / nth;
  gelu_erf(static_cast<const float*>(src->data) + begin, static_cast<float*>(dst->data) + begin, end - begin);
}

}  // namespace

struct Model::Layer {
  Norm attn_norm, ffn_norm;
  Linear q, k, v, o, up, down;
};

struct Model::Weights {
  Linear patch, head;
  ggml_tensor *cls, *dist, *pos;
  Norm norm, head_norm;
  std::array<Layer, kLayers> layers;
};

// The pack mapped read-only.
struct Model::Mapping {
  const uint8_t* data = nullptr;
  size_t size = 0;

  explicit Mapping(const std::filesystem::path& path) {
#ifdef _WIN32
    HANDLE file = CreateFileW(path.c_str(), GENERIC_READ, FILE_SHARE_READ, nullptr, OPEN_EXISTING,
                              FILE_ATTRIBUTE_NORMAL, nullptr);
    if (file == INVALID_HANDLE_VALUE) fail("cannot open " + path.string());
    LARGE_INTEGER bytes{};
    GetFileSizeEx(file, &bytes);
    size = static_cast<size_t>(bytes.QuadPart);
    HANDLE map = CreateFileMappingW(file, nullptr, PAGE_READONLY, 0, 0, nullptr);
    if (map) data = static_cast<const uint8_t*>(MapViewOfFile(map, FILE_MAP_READ, 0, 0, 0));
    if (map) CloseHandle(map);
    CloseHandle(file);
    if (!data) fail("cannot map " + path.string());
#else
    const int file = ::open(path.c_str(), O_RDONLY);
    if (file < 0) fail("cannot open " + path.string());
    struct stat st{};
    void* at = MAP_FAILED;
    if (::fstat(file, &st) == 0 && st.st_size > 0) {
      size = static_cast<size_t>(st.st_size);
      at = ::mmap(nullptr, size, PROT_READ, MAP_PRIVATE, file, 0);
    }
    ::close(file);
    if (at == MAP_FAILED) fail("cannot map " + path.string());
    ::madvise(at, size, MADV_WILLNEED);  // read ahead instead of faulting page by page on a cold start
    data = static_cast<const uint8_t*>(at);
#endif
  }
  ~Mapping() {
    if (!data) return;
#ifdef _WIN32
    UnmapViewOfFile(data);
#else
    ::munmap(const_cast<uint8_t*>(data), size);
#endif
  }
};

Model::Model(const std::filesystem::path& pack, int threads, ggml_backend_t backend)
    : backend_(backend), w_(std::make_unique<Weights>()) {
  struct Gguf {
    gguf_context* p = nullptr;
    ~Gguf() { if (p) gguf_free(p); }
  } gguf;
  try {
    mapping_ = std::make_unique<Mapping>(pack);
    const auto utf8 = pack.u8string();
    gguf.p = gguf_init_from_file(reinterpret_cast<const char*>(utf8.c_str()), {true, &weights_context_});
    if (!gguf.p) fail("not a GGUF file");
    // Tensors are used in place on the CPU, where ggml aborts on data that is not 32-byte aligned.
    if (gguf_get_alignment(gguf.p) != 32) fail("bad alignment");

    const auto key = [&](const char* name, gguf_type type) {
      const auto id = gguf_find_key(gguf.p, name);
      if (id < 0 || gguf_get_kv_type(gguf.p, id) != type) fail(std::string("missing ") + name);
      return id;
    };
    if (std::strcmp(gguf_get_val_str(gguf.p, key("general.architecture", GGUF_TYPE_STRING)), "ast_audioset")) {
      fail("not an AST AudioSet pack");
    }
    mean_ = gguf_get_val_f32(gguf.p, key("ast_audioset.feature_mean", GGUF_TYPE_FLOAT32));
    std_ = gguf_get_val_f32(gguf.p, key("ast_audioset.feature_std", GGUF_TYPE_FLOAT32));
    const auto labels = key("ast_audioset.labels", GGUF_TYPE_ARRAY);
    if (gguf_get_arr_type(gguf.p, labels) != GGUF_TYPE_STRING || gguf_get_arr_n(gguf.p, labels) != 527 ||
        !(std_ > 0)) {
      fail("bad metadata");
    }
    for (size_t i = 0; i < gguf_get_arr_n(gguf.p, labels); ++i) labels_.emplace_back(gguf_get_arr_str(gguf.p, labels, i));
    const auto classes = static_cast<int64_t>(labels_.size());

    // Matrices used by mul_mat may be stored in any of these types; everything else is F32.
    const auto matrix_type = [](ggml_type type) {
      return type == GGML_TYPE_F32 || type == GGML_TYPE_F16 || type == GGML_TYPE_BF16 || type == GGML_TYPE_Q8_0 ||
             type == GGML_TYPE_Q4_0 || type == GGML_TYPE_Q4_K;
    };
    const auto tensor = [&](const std::string& name, int64_t n0, int64_t n1 = 1, bool matrix = false) {
      ggml_tensor* t = ggml_get_tensor(weights_context_, name.c_str());
      if (!t || !(t->type == GGML_TYPE_F32 || (matrix && matrix_type(t->type))) || t->ne[0] != n0 || t->ne[1] != n1 ||
          ggml_nelements(t) != n0 * n1) {
        fail("tensor " + name + " is missing or has the wrong type or shape");
      }
      return t;
    };
    // Decide from every loaded linear weight, not the pack name or metadata. Mixed packs stay on ggml.
    [[maybe_unused]] bool all_linear_f16 = true;
    const auto linear = [&](const std::string& name, int64_t in, int64_t out) {
      Linear result{tensor(name + ".weight", in, out, true), tensor(name + ".bias", out)};
      all_linear_f16 = all_linear_f16 && result.w->type == GGML_TYPE_F16;
      return result;
    };
    const auto norm = [&](const std::string& name) {
      return Norm{tensor(name + ".weight", kDim), tensor(name + ".bias", kDim)};
    };
    w_->patch = linear("patch", kPatch * kPatch, kDim);
    w_->cls = tensor("cls_token", kDim);
    w_->dist = tensor("dist_token", kDim);
    w_->pos = tensor("pos_embed", kDim, kTokens);
    w_->norm = norm("norm");
    w_->head_norm = norm("head_norm");
    w_->head = linear("head", kDim, classes);
    for (int i = 0; i < kLayers; ++i) {
      const std::string p = "blk." + std::to_string(i) + ".";
      w_->layers[i] = {norm(p + "attn_norm"), norm(p + "ffn_norm"),
                       linear(p + "attn_q", kDim, kDim), linear(p + "attn_k", kDim, kDim),
                       linear(p + "attn_v", kDim, kDim), linear(p + "attn_o", kDim, kDim),
                       linear(p + "ffn_up", kDim, kHidden), linear(p + "ffn_down", kHidden, kDim)};
    }

    const size_t data = gguf_get_data_offset(gguf.p);
    std::vector<std::pair<ggml_tensor*, size_t>> placed;
    size_t largest = 0;
    for (int64_t i = 0; i < gguf_get_n_tensors(gguf.p); ++i) {
      ggml_tensor* t = ggml_get_tensor(weights_context_, gguf_get_tensor_name(gguf.p, i));
      const size_t at = data + gguf_get_tensor_offset(gguf.p, i);
      if (at > mapping_->size || ggml_nbytes(t) > mapping_->size - at) fail("tensor data lies outside the file");
      largest = std::max(largest, ggml_nbytes(t));
      placed.emplace_back(t, at);
    }
    auto* device = ggml_backend_get_device(backend_);
    const bool on_cpu = ggml_backend_dev_type(device) == GGML_BACKEND_DEVICE_TYPE_CPU;
    // The CPU, and Metal, read the weights where the file is mapped. On Apple devices clean file pages do not count in the
    // process footprint, so the weights are not in memory twice, or at all for the limit iOS applies.
    ggml_backend_dev_props props{};
    ggml_backend_dev_get_props(device, &props);
    auto* base = const_cast<uint8_t*>(mapping_->data);
    if (on_cpu || (on_metal(device) && props.caps.buffer_from_host_ptr)) {
      weights_buffer_ = ggml_backend_dev_buffer_from_host_ptr(device, base + data, mapping_->size - data, largest);
      // A Metal device that cannot wrap the mapping takes a copy, as other GPUs do.
      if (!weights_buffer_ && on_cpu) fail("cannot wrap the mapped weights");
    }
    if (weights_buffer_) {
      for (const auto& [t, at] : placed) {
        if (ggml_backend_tensor_alloc(weights_buffer_, t, base + at) != GGML_STATUS_SUCCESS) fail("misaligned tensor");
      }
      if (on_cpu) {
        // Looked up at run time: release CPU builds load the backend as a module (GGML_BACKEND_DL).
        const auto set_threads = reinterpret_cast<ggml_backend_set_n_threads_t>(
            ggml_backend_reg_get_proc_address(ggml_backend_dev_backend_reg(device), "ggml_backend_set_n_threads"));
        if (!set_threads) throw std::runtime_error("incompatible ggml CPU backend");
        set_threads(backend_, threads);
      }
    } else {
      // The device copy reads the mapped file page by page. Fault the pages in on a second thread while the device
      // allocation, which mostly waits on the driver, runs.
      std::thread prefault([this] {
        volatile uint8_t sink = 0;
        for (size_t at = 0; at < mapping_->size; at += 4096) sink = mapping_->data[at];
        (void)sink;
      });
      weights_buffer_ = ggml_backend_alloc_ctx_tensors(weights_context_, backend_);
      prefault.join();
      if (!weights_buffer_) throw std::bad_alloc();
      // ROCm uploads a read-only file mapping at about 1 GB/s and plain memory at 4.5 GB/s: pass it through a buffer.
      std::vector<uint8_t> plain;
      if (!std::strcmp(ggml_backend_reg_name(ggml_backend_dev_backend_reg(device)), "ROCm")) {
        plain.resize(std::min<size_t>(largest, 16u << 20));
      }
      for (const auto& [t, at] : placed) {
        const size_t bytes = ggml_nbytes(t), step = plain.empty() ? bytes : plain.size();
        for (size_t done = 0; done < bytes; done += step) {
          const size_t n = std::min(step, bytes - done);
          const uint8_t* from = mapping_->data + at + done;
          if (!plain.empty()) from = static_cast<const uint8_t*>(std::memcpy(plain.data(), from, n));
          ggml_backend_tensor_set(t, from, done, n);
        }
      }
      ggml_backend_synchronize(backend_);
      mapping_.reset();
    }
    ggml_backend_buffer_set_usage(weights_buffer_, GGML_BACKEND_BUFFER_USAGE_WEIGHTS);
    // Only a ggml built with the FP32 attention kernel says so; any other rounds the keys and values to F16.
    fp32_attention_ = ggml_backend_reg_get_proc_address(ggml_backend_dev_backend_reg(device),
                                                        "ggml_cuda_flash_attn_ext_f32") != nullptr;
#if defined(__APPLE__) && defined(__aarch64__) && TARGET_OS_OSX
    if (ggml_backend_dev_type(device) == GGML_BACKEND_DEVICE_TYPE_CPU && all_linear_f16) {
      apple_f16_sgemm_scratch_.reset(new (std::nothrow) float[kAppleF16SgemmScratchValues]);
    }
#endif
    allocator_ = ggml_gallocr_new(ggml_backend_get_default_buffer_type(backend_));
  } catch (...) {
    if (weights_buffer_) ggml_backend_buffer_free(weights_buffer_);
    if (weights_context_) ggml_free(weights_context_);
    ggml_backend_free(backend_);
    throw;
  }
}

Model::~Model() {
  if (allocator_) ggml_gallocr_free(allocator_);
  if (weights_buffer_) ggml_backend_buffer_free(weights_buffer_);
  if (weights_context_) ggml_free(weights_context_);
  ggml_backend_free(backend_);
}

std::vector<float> Model::run(const std::vector<float>& patches, bool exact_attention,
                              [[maybe_unused]] bool apple_cpu_sgemm) {
  if (patches.size() != static_cast<size_t>(kPatches) * kPatch * kPatch) {
    throw std::invalid_argument("AST patch buffer has the wrong size");
  }
  constexpr size_t kNodes = 2048;
  static thread_local std::vector<uint8_t> arena(ggml_tensor_overhead() * kNodes +
                                                 ggml_graph_overhead_custom(kNodes, false));
  std::unique_ptr<ggml_context, void (*)(ggml_context*)> context(
      ggml_init({arena.size(), arena.data(), true}), ggml_free);
  ggml_context* c = context.get();

  const bool cpu = ggml_backend_dev_type(ggml_backend_get_device(backend_)) == GGML_BACKEND_DEVICE_TYPE_CPU;
  bool apple_cpu = false;
#ifdef __APPLE__
  apple_cpu = cpu;
#endif
  // There two Accelerate products and a softmax are much faster than ggml's NEON flash attention; both are F32.
  exact_attention = exact_attention || apple_cpu;
#if defined(__APPLE__) && defined(__aarch64__) && TARGET_OS_OSX
  AppleF16SgemmScratch f16_sgemm_scratch{apple_f16_sgemm_scratch_.get(), kAppleF16SgemmScratchValues};
#endif
  const auto ast_mul_mat = [&](ggml_tensor* w, ggml_tensor* x) {
#if defined(__APPLE__) && defined(__aarch64__) && TARGET_OS_OSX
    if (apple_cpu_sgemm && f16_sgemm_scratch.data && w->type == GGML_TYPE_F16 && x->type == GGML_TYPE_F32 &&
        ggml_is_contiguous(w) && ggml_is_contiguous(x) && w->ne[0] == x->ne[0] &&
        w->ne[0] >= 64 && w->ne[1] >= 64 && x->ne[1] >= 16 &&
        w->ne[3] == 1 && (w->ne[2] == 1 || w->ne[2] == x->ne[2]) &&
        static_cast<size_t>(w->ne[0]) * std::min<int64_t>(w->ne[1], kAppleF16SgemmTile) <= f16_sgemm_scratch.capacity) {
      ggml_tensor* operands[] = {w, x};
      return ggml_custom_4d(c, GGML_TYPE_F32, w->ne[1], x->ne[1], x->ne[2], x->ne[3], operands, 2,
                            apple_f16_sgemm_task, 1, &f16_sgemm_scratch);
    }
#endif
    return mm::mul_mat(c, w, x, cpu);
  };
  const auto linear = [&](const Linear& l, ggml_tensor* x) { return ggml_add(c, ast_mul_mat(l.w, x), l.b); };
  const auto norm = [&](const Norm& n, ggml_tensor* x) {
    return ggml_add(c, ggml_mul(c, ggml_norm(c, x, kEps), n.w), n.b);
  };

  ggml_tensor* input = ggml_new_tensor_2d(c, GGML_TYPE_F32, kPatch * kPatch, kPatches);
  ggml_set_input(input);
  ggml_tensor* x = linear(w_->patch, input);  // [dim, patches]
  ggml_tensor* cls = ggml_reshape_2d(c, w_->cls, kDim, 1);
  ggml_tensor* dist = ggml_reshape_2d(c, w_->dist, kDim, 1);
  x = ggml_concat(c, ggml_concat(c, cls, dist, 1), x, 1);
  x = ggml_add(c, x, ggml_reshape_2d(c, w_->pos, kDim, kTokens));

  // Metal on the chips that have the encoder kernels (tools/ggml_metal_fa_sg.patch, ggml_metal_mul_mat_tail.patch and
  // ggml_metal_encoder_a19.patch). Their flash attention, and ggml's tensor kernel that an older OS takes instead, want
  // F16 keys and values and a multiple of 64 of them, so the sequence is padded to 1216 and the two extra tokens are
  // masked; the matmuls write their own bias, residual, GELU and most F16 copies. No real token sees the padding, so the
  // results differ only by 16-bit rounding (keys, values and the FFN's hidden values).
  bool enc = false;
  if (on_metal(ggml_backend_get_device(backend_)) && !exact_attention) {  // not Vulkan on the same chip (MoltenVK)
    const std::string chip = ggml_backend_dev_description(ggml_backend_get_device(backend_));
    enc = chip == "Apple M5" || chip == "Apple M6" || chip == "Apple A19 Pro GPU";
  }
  const int64_t tokens = enc ? kPadded : kTokens;
  // The Metal encoder kernels add a residual as they store the matmul before it, so there the matmul's output is the
  // first operand (same sums). Every other graph keeps its order.
  const auto residual = [&](ggml_tensor* sum, ggml_tensor* out) {
    return enc ? ggml_add(c, out, sum) : ggml_add(c, sum, out);
  };
  ggml_tensor* mask = nullptr;  // [keys, queries]: -inf on the padding keys
  if (enc) {
    x = ggml_pad(c, x, 0, kPadded - kTokens, 0, 0);
    mask = ggml_new_tensor_2d(c, GGML_TYPE_F16, tokens, tokens);
    ggml_set_input(mask);
  }
  const float scale = 1.0f / std::sqrt(static_cast<float>(kHeadDim));
  const bool fused = exact_attention && fp32_attention_;  // tools/ggml_cuda_attention_f32.patch
  for (int i = 0; i < kLayers; ++i) {
    const Layer& layer = w_->layers[i];
    // Only the two leading tokens reach the classifier, so the last layer computes just those (same result).
    const int64_t queries = i + 1 == kLayers ? 2 : tokens;
    const auto leading = [&](ggml_tensor* t) {
      return queries == tokens ? t : ggml_cont(c, ggml_view_2d(c, t, kDim, queries, t->nb[1], 0));
    };
    ggml_tensor* normed = norm(layer.attn_norm, x);
    // [dim, tokens] -> [head dim, tokens, heads]
    const auto heads = [&](const Linear& l, ggml_tensor* from, int64_t tokens) {
      ggml_tensor* t = ggml_reshape_3d(c, linear(l, from), kHeadDim, kHeads, tokens);
      t = ggml_permute(c, t, 0, 2, 1, 3);
      return fused || enc ? t : ggml_cont(c, t);  // the FP32 and Metal encoder kernels read the permuted view
    };
    // The matmul stores the F16 values itself for K. V is the last reader of `normed`, so its output may sit on the
    // matmul's input: the Metal fusion refuses that, and V takes a copy pass.
    const auto f16_heads = [&](const Linear& l) {
      ggml_tensor* t = ggml_cast(c, linear(l, normed), GGML_TYPE_F16);
      return ggml_permute(c, ggml_reshape_3d(c, t, kHeadDim, kHeads, tokens), 0, 2, 1, 3);
    };
    ggml_tensor* q = heads(layer.q, leading(normed), queries);
    ggml_tensor* k = enc ? f16_heads(layer.k) : heads(layer.k, normed, kTokens);
    ggml_tensor* v = enc ? f16_heads(layer.v) : heads(layer.v, normed, kTokens);
    ggml_tensor* a;
    if (exact_attention && !fused) {
      ggml_tensor* vt = ggml_cont(c, ggml_permute(c, v, 1, 0, 2, 3));
      // Half of the queries at a time, so only that part of the [tokens, tokens, heads] weights exists at once. A
      // quarter on an Apple CPU: as fast there, and 13 MiB less at the peak.
      const int64_t parts = apple_cpu ? 4 : 2;
      const int64_t step = std::max<int64_t>((queries + parts - 1) / parts, 64);
      a = nullptr;
      for (int64_t at = 0; at < queries; at += step) {
        ggml_tensor* some = ggml_cont(
            c, ggml_view_3d(c, q, kHeadDim, std::min(step, queries - at), kHeads, q->nb[1], q->nb[2], at * q->nb[1]));
        // Scale the queries, not the much larger weights: 1/8 is a power of two, so the result is bit for bit the same.
        ggml_tensor* weights = ggml_soft_max_inplace(c, mm::mul_mat(c, k, ggml_scale_inplace(c, some, scale), cpu));
        ggml_tensor* part = mm::mul_mat(c, vt, weights, cpu);
        a = a ? ggml_concat(c, a, part, 1) : part;
      }
      a = ggml_cont(c, ggml_permute(c, a, 0, 2, 1, 3));
    } else {
      ggml_tensor* keys_mask = !enc ? nullptr : queries == tokens ? mask : ggml_view_2d(c, mask, tokens, queries, mask->nb[1], 0);
      a = ggml_flash_attn_ext(c, q, k, v, keys_mask, scale, 0.0f, 0.0f);
      // F32 keys and values with GGML_PREC_F32 stay F32 in that kernel: exact attention, without the weights in memory.
      if (fused) ggml_prec_set_acc(a, GGML_PREC_F32);
    }
    x = residual(leading(x), linear(layer.o, ggml_reshape_2d(c, a, kDim, queries)));
    ggml_tensor* f = linear(layer.up, norm(layer.ffn_norm, x));
    f = cpu ? ggml_map_custom1(c, f, gelu_task, GGML_N_TASKS_MAX, nullptr) : ggml_gelu_erf(c, f);
    // Also stored as F16 by the matmul before it, for a faster matmul after it: with F16 and F32 weights only, as BF16
    // weights take no F16 inputs and quantized ones were slower with them. The last layer's two rows use Metal's
    // matrix-vector kernels, which read F32 there.
    const ggml_type down_type = layer.down.w->type;
    if (enc && queries == tokens && (down_type == GGML_TYPE_F16 || down_type == GGML_TYPE_F32)) f = ggml_cast(c, f, GGML_TYPE_F16);
    x = residual(x, linear(layer.down, f));
  }
  x = norm(w_->norm, x);
  const auto token = [&](int i) { return ggml_cont(c, ggml_view_2d(c, x, kDim, 1, x->nb[1], i * x->nb[1])); };
  ggml_tensor* pooled = ggml_scale(c, ggml_add(c, token(0), token(1)), 0.5f);
  ggml_tensor* logits = linear(w_->head, norm(w_->head_norm, pooled));
  ggml_set_output(logits);

  ggml_cgraph* graph = ggml_new_graph_custom(c, kNodes, false);
  ggml_build_forward_expand(graph, logits);
  if (enc) {
    // GGML_TENSOR_FLAG_METAL_ENCODER (tools/ggml_metal_fa_sg.patch) and _METAL_TAIL_WIDE (ggml_metal_encoder_a19.patch)
    constexpr int kMetalEncoder = 1 << 30 | 1 << 29;
    for (int i = 0; i < ggml_graph_n_nodes(graph); ++i) {
      ggml_tensor* node = ggml_graph_node(graph, i);
      if (node->op == GGML_OP_MUL_MAT || node->op == GGML_OP_FLASH_ATTN_EXT) node->flags |= kMetalEncoder;
    }
  }
  if (!ggml_gallocr_alloc_graph(allocator_, graph)) {
    // A failed reserve keeps the graph's shape without a buffer, and the next run would use it: start over.
    ggml_gallocr_free(allocator_);
    allocator_ = ggml_gallocr_new(ggml_backend_get_default_buffer_type(backend_));
    throw std::runtime_error("cannot allocate the AST graph");
  }
  ggml_backend_tensor_set(input, patches.data(), 0, ggml_nbytes(input));
  if (mask) {  // zeros, then -inf on the padding keys of every query
    ggml_backend_tensor_memset(mask, 0, 0, ggml_nbytes(mask));
    std::array<ggml_fp16_t, kPadded - kTokens> padding;
    padding.fill(ggml_fp32_to_fp16(-INFINITY));
    for (int64_t row = 0; row < kPadded; ++row) {
      ggml_backend_tensor_set(mask, padding.data(), (row * kPadded + kTokens) * sizeof(ggml_fp16_t), sizeof(padding));
    }
  }
  if (ggml_backend_graph_compute(backend_, graph) != GGML_STATUS_SUCCESS) {
    throw std::runtime_error("AST graph compute failed");
  }
  std::vector<float> out(labels_.size());
  ggml_backend_tensor_get(logits, out.data(), 0, out.size() * sizeof(float));
  return out;
}

}  // namespace mm_ast

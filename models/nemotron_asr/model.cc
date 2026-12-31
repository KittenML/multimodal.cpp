#include "model.h"

#include "frontend.h"

#include <gguf.h>

#include "../apple_sgemm.h"
#include "../media/fast_f16_sums.h"

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <limits>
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

namespace mm_nemotron {
namespace {

constexpr int kDim = 1024, kHeads = 8, kHeadDim = kDim / kHeads, kHidden = 4096, kLayers = 24;
constexpr int kKernel = 9, kConvCache = kKernel - 1;
constexpr int kChannels = 256, kPromptHidden = 2048, kPrompts = 128, kVocab = 13088;
constexpr float kEps = 1e-5f;

[[noreturn]] void fail(const std::string& what) { throw std::runtime_error("Nemotron pack: " + what); }

struct Norm { ggml_tensor *w, *b; };
struct Linear { ggml_tensor *w, *b; };

// weight x [columns of x]. With exact, a column gets the same bits whatever batch and length it is computed with: the int8
// activations of Q8_0 turn a different last bit into another word, and ggml-cuda's usual kernels add a column up in an
// order that depends on the shape. For int8 and F32 left operands, asking for Q8 activations and F32 sums selects an
// order-fixed path (tools/ggml_cuda_exact_q.patch: whole-tile MMQ, and cuBLAS in FP32 instead of TF32). F16 and BF16
// weights go 16 columns at a time, zeros filling the last group, to ggml's own tensor-core kernel: cuBLAS adds in an
// order that depends on the column count, and writes F16 products in 16 bits.
//
// With sums16, for the encoder of an F16 pack on a GeForce GPU (a BF16 pack is held as F16 there): the kernel of
// tools/ggml_cuda_f16_sums.patch also adds a column up in one order at every width, and is faster there. Asking for Q8
// activations keeps ggml from running such a product together with its neighbours, which it decides by where their
// memory lies. It takes rows of whole 64s.
//
// With sums32, for F16 and BF16 packs on ROCm: rocBLAS adds such a product in 16 bits, and which of its kernels runs
// depends on the column count, so a request could hear other words in a batch than alone. The flag, in the unused
// weights' precision slot, sends the product to the kernel of tools/image_ggml_hip_wmma.patch, which adds in F32 and
// takes 16 columns or more: fewer are padded.
//
// F16 and BF16 packs take any of this only with exact_batches, which the catalog sets where a batch was measured to give
// each request its own words: compute capability 8.9 (on an RTX 4090) and gfx1100 (an RX 7900 XTX). Other cards keep
// ggml's usual kernels and one request at a time. Not every one has these: RDNA4 ignores the flag, other ROCm cards have
// no such kernel, and below compute capability 8.0 BF16 goes to cuBLAS.
ggml_tensor* product(ggml_context* c, bool exact, bool sums16, bool sums32, ggml_tensor* weight, ggml_tensor* x) {
  if (sums32) {
    const int64_t n = x->ne[1];
    if (n < 16) x = ggml_pad(c, x, 0, static_cast<int>(16 - n), 0, 0);
    auto* y = ggml_mul_mat(c, weight, x);
    y->op_params[2] = GGML_PREC_F32;  // and in one order, whatever the columns
    return n < 16 ? ggml_view_2d(c, y, y->ne[0], n, y->nb[1], 0) : y;
  }
  if (!exact) return ggml_mul_mat(c, weight, x);
  if (sums16 && weight->type == GGML_TYPE_F16 && weight->ne[0] % 64 == 0) {
    auto* y = ggml_mul_mat(c, weight, x);
    ggml_prec_set_acc(y, GGML_PREC_F16);
    ggml_prec_set_src(y, GGML_PREC_Q8, 1);
    return y;
  }
  if (weight->type != GGML_TYPE_F16 && weight->type != GGML_TYPE_BF16) {
    auto* y = ggml_mul_mat(c, weight, x);
    ggml_prec_set_acc(y, GGML_PREC_F32);
    ggml_prec_set_src(y, GGML_PREC_Q8, 1);
    return y;
  }
  constexpr int kGroup = 16;
  const int64_t n = x->ne[1], groups = (n + kGroup - 1) / kGroup, padded = groups * kGroup;
  if (padded != n) x = ggml_pad(c, x, 0, static_cast<int>(padded - n), 0, 0);
  auto* y = ggml_mul_mat(c, weight, ggml_reshape_3d(c, x, x->ne[0], kGroup, groups));
  y = ggml_reshape_2d(c, y, y->ne[0], padded);
  return padded == n ? y : ggml_view_2d(c, y, y->ne[0], n, y->nb[1], 0);
}

// Allows a CPU backend to multiply F16 weights by activations rounded to F16 (tools/ggml_cpu_f16_activations.patch: on
// Android, twice the multiply-adds per instruction). A backend that does not read the hint computes as before.
void allow_f16_activations(ggml_cgraph* graph) {
  for (int i = 0; i < ggml_graph_n_nodes(graph); ++i) {
    auto* node = ggml_graph_node(graph, i);
    if (node->op == GGML_OP_MUL_MAT && node->src[0]->type == GGML_TYPE_F16) ggml_prec_set_src(node, GGML_PREC_F16, 1);
  }
}

ggml_context* new_context(size_t tensors) {
  auto* context = ggml_init({ggml_tensor_overhead() * tensors + ggml_graph_overhead_custom(tensors, false), nullptr,
                             true});
  if (!context) throw std::bad_alloc();
  return context;
}

}  // namespace

struct Model::Layer {
  Norm ffn1_norm, att_norm, conv_norm, ffn2_norm, out_norm, depth_norm;
  ggml_tensor *ffn1_up, *ffn1_down, *ffn2_up, *ffn2_down;
  ggml_tensor *q, *k, *v, *o, *relative, *bias_u, *bias_v;
  ggml_tensor *point1, *depth, *point2;
};

struct Model::Weights {
  Linear conv_in, linear;
  std::array<Linear, 2> depth, point;
  std::array<Layer, kLayers> layers;
  Linear prompt2, projector, head, output;
  ggml_tensor* prompt1 = nullptr;          // only the columns that multiply encoder states, without the prompt ones
  ggml_tensor* embedding = nullptr;
  std::array<ggml_tensor*, 2> input, hidden, input_bias, hidden_bias;
};

// The pack mapped read-only.
struct Model::Mapping {
  const uint8_t* data = nullptr;
  size_t size = 0;
  std::thread reader;  // not std::jthread: Xcode 16.4's libc++ has none
  std::atomic<bool> closing{false};

  // Faults every page in, in file order.
  void touch() const {
    volatile uint8_t sink = 0;
    for (size_t at = 0; at < size && !closing.load(std::memory_order_relaxed); at += 4096) sink = data[at];
    (void)sink;
  }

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
    closing = true;  // the reader stops and is joined before the pages go away
    if (reader.joinable()) reader.join();
    if (!data) return;
#ifdef _WIN32
    UnmapViewOfFile(data);
#else
    ::munmap(const_cast<uint8_t*>(data), size);
#endif
  }
};

// A built encoder step, reused while the next one has the same shape.
struct Model::Encoder {
  int streams = 0, chunk = 0, chunks = 0;
  Buffer constants;
  std::unique_ptr<ggml_context, void (*)(ggml_context*)> context{nullptr, ggml_free};
  ggml_cgraph* graph = nullptr;
  ggml_tensor *mel, *mask1, *mask2, *mask, *slots, *fresh, *prompt, *out, *windows;
};

struct Model::Decoder {
  int streams = 0, window = 0;
  std::unique_ptr<ggml_context, void (*)(ggml_context*)> context{nullptr, ggml_free};
  ggml_cgraph* graph = nullptr;
  ggml_tensor *tokens, *update, *state, *g, *frames, *ids, *next_state, *next_g;
};

Model::Buffer::~Buffer() {
  if (buffer) ggml_backend_buffer_free(buffer);
  if (context) ggml_free(context);
}

Model::Model(const std::filesystem::path& pack, int threads, ggml_backend_t backend, bool exact_batches)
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
    if (std::strcmp(gguf_get_val_str(gguf.p, key("general.architecture", GGUF_TYPE_STRING)), "nemotron_asr")) {
      fail("not a Nemotron ASR pack");
    }
    const auto array = [&](const char* name, gguf_type type) {
      const auto id = key(name, GGUF_TYPE_ARRAY);
      if (gguf_get_arr_type(gguf.p, id) != type) fail(std::string("wrong type for ") + name);
      return id;
    };
    const auto tokens = array("nemotron_asr.tokens", GGUF_TYPE_STRING);
    if (gguf_get_arr_n(gguf.p, tokens) != kBlank) fail("unexpected vocabulary size");
    for (size_t i = 0; i < kBlank; ++i) pieces_.emplace_back(gguf_get_arr_str(gguf.p, tokens, i));
    special_.assign(kBlank, false);
    const auto special = array("nemotron_asr.special_tokens", GGUF_TYPE_INT32);
    const auto* special_ids = static_cast<const int32_t*>(gguf_get_arr_data(gguf.p, special));
    for (size_t i = 0; i < gguf_get_arr_n(gguf.p, special); ++i) {
      if (special_ids[i] < 0 || special_ids[i] >= kBlank) fail("bad special token");
      special_[special_ids[i]] = true;
    }
    const auto names = array("nemotron_asr.languages", GGUF_TYPE_STRING);
    const auto prompts = array("nemotron_asr.language_prompts", GGUF_TYPE_INT32);
    const auto* prompt_ids = static_cast<const int32_t*>(gguf_get_arr_data(gguf.p, prompts));
    if (gguf_get_arr_n(gguf.p, names) != gguf_get_arr_n(gguf.p, prompts)) fail("bad language table");
    for (size_t i = 0; i < gguf_get_arr_n(gguf.p, names); ++i) {
      if (prompt_ids[i] < 0 || prompt_ids[i] >= kPrompts) fail("bad language table");
      languages_[gguf_get_arr_str(gguf.p, names, i)] = prompt_ids[i];
    }

    // What a pack may store a tensor as: norms and biases F32, convolution kernels and the embedding also F16 (ggml
    // has no other kernel for them), matrices multiplied with mul_mat also BF16 or Q8_0.
    enum Kind { kPlain, kKernelWeight, kPointwise, kMatrix };
    const auto tensor = [&](const std::string& name, Kind kind, int64_t n0, int64_t n1 = 1, int64_t n2 = 1,
                            int64_t n3 = 1) {
      ggml_tensor* t = ggml_get_tensor(weights_context_, name.c_str());
      if (!t || t->ne[0] != n0 || t->ne[1] != n1 || t->ne[2] != n2 || t->ne[3] != n3 ||
          !(t->type == GGML_TYPE_F32 || (kind != kPlain && t->type == GGML_TYPE_F16) ||
            (kind >= kPointwise && t->type == GGML_TYPE_BF16) || (kind == kMatrix && t->type == GGML_TYPE_Q8_0))) {
        fail("tensor " + name + " is missing or has the wrong type or shape");
      }
      return t;
    };
    const auto linear = [&](const std::string& name, int64_t in, int64_t out) {
      return Linear{tensor(name + ".weight", kMatrix, in, out), tensor(name + ".bias", kPlain, out)};
    };
    const std::string sub = "encoder.subsampling.";
    w_->conv_in = {tensor(sub + "conv_in.weight", kKernelWeight, 3, 3, 1, kChannels),
                   tensor(sub + "conv_in.bias", kPlain, kChannels)};
    for (int i = 0; i < 2; ++i) {
      const std::string p = sub + "layers." + std::to_string(i) + ".";
      w_->depth[i] = {tensor(p + "depthwise_conv.weight", kKernelWeight, 3, 3, 1, kChannels),
                      tensor(p + "depthwise_conv.bias", kPlain, kChannels)};
      w_->point[i] = {tensor(p + "pointwise_conv.weight", kKernelWeight, 1, 1, kChannels, kChannels),
                      tensor(p + "pointwise_conv.bias", kPlain, kChannels)};
    }
    w_->linear = linear(sub + "linear", 17 * kChannels, kDim);
    for (int i = 0; i < kLayers; ++i) {
      const std::string p = "encoder.layers." + std::to_string(i) + ".";
      const auto norm = [&](const char* name) {
        return Norm{tensor(p + name + ".weight", kPlain, kDim), tensor(p + name + ".bias", kPlain, kDim)};
      };
      auto& l = w_->layers[i];
      l.ffn1_norm = norm("norm_feed_forward1");
      l.att_norm = norm("norm_self_att");
      l.conv_norm = norm("norm_conv");
      l.ffn2_norm = norm("norm_feed_forward2");
      l.out_norm = norm("norm_out");
      l.depth_norm = norm("conv.norm");
      l.ffn1_up = tensor(p + "feed_forward1.linear1.weight", kMatrix, kDim, kHidden);
      l.ffn1_down = tensor(p + "feed_forward1.linear2.weight", kMatrix, kHidden, kDim);
      l.ffn2_up = tensor(p + "feed_forward2.linear1.weight", kMatrix, kDim, kHidden);
      l.ffn2_down = tensor(p + "feed_forward2.linear2.weight", kMatrix, kHidden, kDim);
      l.q = tensor(p + "self_attn.q_proj.weight", kMatrix, kDim, kDim);
      l.k = tensor(p + "self_attn.k_proj.weight", kMatrix, kDim, kDim);
      l.v = tensor(p + "self_attn.v_proj.weight", kMatrix, kDim, kDim);
      l.o = tensor(p + "self_attn.o_proj.weight", kMatrix, kDim, kDim);
      l.relative = tensor(p + "self_attn.relative_k_proj.weight", kMatrix, kDim, kDim);
      l.bias_u = tensor(p + "self_attn.bias_u", kPlain, kHeadDim, kHeads);
      l.bias_v = tensor(p + "self_attn.bias_v", kPlain, kHeadDim, kHeads);
      l.point1 = tensor(p + "conv.pointwise_conv1.weight", kPointwise, 1, kDim, 2 * kDim);
      l.depth = tensor(p + "conv.depthwise_conv.weight", kKernelWeight, kKernel, 1, kDim);
      l.point2 = tensor(p + "conv.pointwise_conv2.weight", kPointwise, 1, kDim, kDim);
    }
    const auto* prompt1 = tensor("prompt_projector.linear_1.weight", kMatrix, kDim + kPrompts, kPromptHidden);
    const auto* bias1 = tensor("prompt_projector.linear_1.bias", kPlain, kPromptHidden);
    w_->prompt2 = linear("prompt_projector.linear_2", kPromptHidden, kDim);
    w_->projector = linear("encoder_projector", kDim, kState);
    w_->embedding = tensor("decoder.embedding.weight", kKernelWeight, kState, kVocab);
    for (int i = 0; i < 2; ++i) {
      const std::string n = std::to_string(i);
      w_->input[i] = tensor("decoder.lstm.weight_ih_l" + n, kMatrix, kState, 4 * kState);
      w_->hidden[i] = tensor("decoder.lstm.weight_hh_l" + n, kMatrix, kState, 4 * kState);
      w_->input_bias[i] = tensor("decoder.lstm.bias_ih_l" + n, kPlain, 4 * kState);
      w_->hidden_bias[i] = tensor("decoder.lstm.bias_hh_l" + n, kPlain, 4 * kState);
    }
    w_->output = linear("decoder.decoder_projector", kState, kState);
    w_->head = linear("joint.head", kState, kVocab);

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

    // The prompt is a one-hot vector appended to every encoder state, so its part of the first projection is one
    // constant vector per language.
    const auto offset_of = [&](const ggml_tensor* t) {
      for (const auto& [other, at] : placed) {
        if (other == t) return at;
      }
      fail("tensor data is missing");
    };
    std::vector<float> matrix(static_cast<size_t>(ggml_nelements(prompt1)));
    if (prompt1->type == GGML_TYPE_F32) {
      std::memcpy(matrix.data(), mapping_->data + offset_of(prompt1), ggml_nbytes(prompt1));
    } else {
      ggml_get_type_traits(prompt1->type)
          ->to_float(mapping_->data + offset_of(prompt1), matrix.data(), ggml_nelements(prompt1));
    }
    const auto* constant = reinterpret_cast<const float*>(mapping_->data + offset_of(bias1));
    prompt_bias_.resize(static_cast<size_t>(kPrompts) * kPromptHidden);
    std::vector<float> states(static_cast<size_t>(kDim) * kPromptHidden);
    for (int o = 0; o < kPromptHidden; ++o) {
      const float* row = matrix.data() + static_cast<size_t>(o) * (kDim + kPrompts);
      std::copy_n(row, kDim, states.data() + static_cast<size_t>(o) * kDim);
      for (int p = 0; p < kPrompts; ++p) {
        prompt_bias_[static_cast<size_t>(p) * kPromptHidden + o] = row[kDim + p] + constant[o];
      }
    }

    auto* device = ggml_backend_get_device(backend_);
    gpu_ = ggml_backend_dev_type(device) != GGML_BACKEND_DEVICE_TYPE_CPU;
    // Only a pack stored in F16: the F16 convolution kernels of a Q8_0 pack gain nothing from it and would change words.
    f16_activations_ = !gpu_ && w_->layers[0].q->type == GGML_TYPE_F16;
    if (!gpu_) {
      auto* base = const_cast<uint8_t*>(mapping_->data);
      weights_buffer_ = ggml_backend_dev_buffer_from_host_ptr(device, base + data, mapping_->size - data, largest);
      if (!weights_buffer_) fail("cannot wrap the mapped weights");
      for (const auto& [t, at] : placed) {
        if (ggml_backend_tensor_alloc(weights_buffer_, t, base + at) != GGML_STATUS_SUCCESS) fail("misaligned tensor");
      }
      // Looked up at run time: release CPU builds load the backend as a module (GGML_BACKEND_DL).
      const auto set_threads = reinterpret_cast<ggml_backend_set_n_threads_t>(
          ggml_backend_reg_get_proc_address(ggml_backend_dev_backend_reg(device), "ggml_backend_set_n_threads"));
      if (!set_threads) throw std::runtime_error("incompatible ggml CPU backend");
      set_threads(backend_, threads);
      // Read the whole file in order while the first request is still on its way. Left to the compute threads' page
      // faults, a cold start at 8 threads reads it in scattered pieces and takes 1.2 s longer.
      mapping_->reader = std::thread([m = mapping_.get()] { m->touch(); });
    } else {
      // The device copy reads the mapped file page by page. Fault the pages in on a second thread while the device
      // allocation, which mostly waits on the driver, runs.
      std::thread prefault([this] { mapping_->touch(); });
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
      // GeForce GPUs have a faster exact kernel for F16 weights (see product()): hold a BF16 pack's values as F16, which
      // has every one of them down to 6e-5 and fewer bits below.
      if (exact_batches && vc::media::has_fast_f16_sums(backend_)) {
        std::vector<ggml_tensor*> bf16;
        for (const auto& [t, at] : placed) {
          if (t->type != GGML_TYPE_BF16) continue;
          t->type = GGML_TYPE_F16;
          bf16.push_back(t);
        }
        vc::media::bfloat16_to_float16_in_place(backend_, bf16);
      }
    }
    ggml_backend_buffer_set_usage(weights_buffer_, GGML_BACKEND_BUFFER_USAGE_WEIGHTS);

    const char* backend_name = ggml_backend_reg_name(ggml_backend_dev_backend_reg(device));
    const bool cuda = std::strcmp(backend_name, "CUDA") == 0;
    // CUDA only: the kernels that give reproducible products are in a CUDA patch.
    const bool rocm = std::strcmp(backend_name, "ROCm") == 0;
    const bool bits16 = exact_batches && (w_->linear.w->type == GGML_TYPE_F16 || w_->linear.w->type == GGML_TYPE_BF16);
    exact_ = (ggml_is_quantized(w_->linear.w->type) || bits16) && cuda;
    sums32_ = bits16 && rocm;
    sums16_ = bits16 && cuda && w_->linear.w->type == GGML_TYPE_F16 && vc::media::has_fast_f16_sums(backend_);
    in_place_ = cuda || rocm;

    derived_.context = new_context(1);
    w_->prompt1 = ggml_new_tensor_2d(derived_.context, prompt1->type, kDim, kPromptHidden);
    derived_.buffer = ggml_backend_alloc_ctx_tensors(derived_.context, backend_);
    if (!derived_.buffer) throw std::bad_alloc();
    std::vector<uint8_t> typed(ggml_nbytes(w_->prompt1));  // the pack's type, as the other matrices
    if (prompt1->type == GGML_TYPE_F32) {
      std::memcpy(typed.data(), states.data(), typed.size());
    } else {
      ggml_quantize_chunk(prompt1->type, states.data(), typed.data(), 0, kPromptHidden, kDim, nullptr);
    }
    ggml_backend_tensor_set(w_->prompt1, typed.data(), 0, typed.size());

    encoder_alloc_ = ggml_gallocr_new(ggml_backend_get_default_buffer_type(backend_));
    decoder_alloc_ = ggml_gallocr_new(ggml_backend_get_default_buffer_type(backend_));
  } catch (...) {
    if (weights_buffer_) ggml_backend_buffer_free(weights_buffer_);
    if (weights_context_) ggml_free(weights_context_);
    ggml_backend_free(backend_);
    throw;
  }
}

Model::~Model() {
  encoder_.reset();
  decoder_.reset();
  if (encoder_alloc_) ggml_gallocr_free(encoder_alloc_);
  if (decoder_alloc_) ggml_gallocr_free(decoder_alloc_);
  caches_.reset();
  tables_.clear();
  if (derived_.buffer) ggml_backend_buffer_free(derived_.buffer);
  if (derived_.context) ggml_free(derived_.context);
  derived_.buffer = nullptr;
  derived_.context = nullptr;
  if (weights_buffer_) ggml_backend_buffer_free(weights_buffer_);
  if (weights_context_) ggml_free(weights_context_);
  ggml_backend_free(backend_);
}

// The relative position keys for one chunk size: relative_k_proj applied to the sinusoids of every distance a query
// can be from a key in its window, from 55 + chunk down to 1 - chunk.
void Model::load_tables(int chunk) {
  if (positions_.count(chunk)) return;
  const int distances = kLeft + 2 * chunk - 1;
  std::vector<float> sinusoids(static_cast<size_t>(distances) * kDim);
  for (int r = 0; r < distances; ++r) {
    const float position = static_cast<float>(kLeft - 1 + chunk - r);
    for (int i = 0; i < kDim / 2; ++i) {
      const float angle = position * std::pow(10000.f, -2.f * static_cast<float>(i) / kDim);
      sinusoids[static_cast<size_t>(r) * kDim + 2 * i] = std::sin(angle);
      sinusoids[static_cast<size_t>(r) * kDim + 2 * i + 1] = std::cos(angle);
    }
  }
  auto table = std::make_unique<Buffer>();
  table->context = new_context(kLayers);
  std::vector<ggml_tensor*> layers;
  for (int i = 0; i < kLayers; ++i) {
    layers.push_back(ggml_new_tensor_3d(table->context, GGML_TYPE_F32, kHeadDim, distances, kHeads));
  }
  table->buffer = ggml_backend_alloc_ctx_tensors(table->context, backend_);
  if (!table->buffer) throw std::bad_alloc();

  std::unique_ptr<ggml_context, void (*)(ggml_context*)> context(new_context(256), ggml_free);
  ggml_context* c = context.get();
  auto* input = ggml_new_tensor_2d(c, GGML_TYPE_F32, kDim, distances);
  ggml_set_input(input);
  auto* graph = ggml_new_graph_custom(c, 256, false);
  for (int i = 0; i < kLayers; ++i) {
    auto* keys = ggml_reshape_3d(c, ggml_mul_mat(c, w_->layers[i].relative, input), kHeadDim, kHeads, distances);
    ggml_build_forward_expand(graph, ggml_cpy(c, ggml_cont(c, ggml_permute(c, keys, 0, 2, 1, 3)), layers[i]));
  }
  std::unique_ptr<ggml_gallocr, void (*)(ggml_gallocr_t)> allocator(
      ggml_gallocr_new(ggml_backend_get_default_buffer_type(backend_)), ggml_gallocr_free);
  if (f16_activations_) allow_f16_activations(graph);
  if (!ggml_gallocr_alloc_graph(allocator.get(), graph)) throw std::bad_alloc();
  ggml_backend_tensor_set(input, sinusoids.data(), 0, ggml_nbytes(input));
  if (ggml_backend_graph_compute(backend_, graph) != GGML_STATUS_SUCCESS) {
    throw std::runtime_error("Nemotron position tables failed");
  }
  tables_[chunk] = std::move(table);
  positions_[chunk] = std::move(layers);
}

void Model::grow_slots(int capacity) {
  auto next = std::make_unique<Buffer>();
  next->context = new_context(3 * kLayers);
  std::vector<std::array<ggml_tensor*, 3>> tables(kLayers);
  for (auto& layer : tables) {
    layer[0] = ggml_new_tensor_2d(next->context, GGML_TYPE_F32, static_cast<int64_t>(kDim) * kLeft, capacity);
    layer[1] = ggml_new_tensor_2d(next->context, GGML_TYPE_F32, static_cast<int64_t>(kDim) * kLeft, capacity);
    layer[2] = ggml_new_tensor_2d(next->context, GGML_TYPE_F32, static_cast<int64_t>(kDim) * kConvCache, capacity);
  }
  next->buffer = ggml_backend_alloc_ctx_tensors(next->context, backend_);
  if (!next->buffer) throw std::bad_alloc();
  ggml_backend_buffer_clear(next->buffer, 0);
  std::vector<uint8_t> copy;
  for (size_t i = 0; i < cache_.size(); ++i) {
    for (int j = 0; j < 3; ++j) {
      copy.resize(ggml_nbytes(cache_[i][j]));
      ggml_backend_tensor_get(cache_[i][j], copy.data(), 0, copy.size());
      ggml_backend_tensor_set(tables[i][j], copy.data(), 0, copy.size());
    }
  }
  encoder_.reset();  // its graph points at the old tables
  caches_ = std::move(next);
  cache_ = std::move(tables);
  capacity_ = capacity;
}

bool Model::has_room(size_t mib) const {
  if (!gpu_) return true;
  size_t free = 0, total = 0;
  ggml_backend_dev_memory(ggml_backend_get_device(backend_), &free, &total);
  return free >= mib << 20;  // full batches took up to 2,058 MiB more than one request on an RTX 4090
}

int Model::acquire_slot() {
  if (!free_slots_.empty()) {
    const int slot = free_slots_.back();
    free_slots_.pop_back();
    return slot;
  }
  if (slots_ == capacity_ && capacity_ > 0 && !has_room(256)) throw std::bad_alloc();
  if (slots_ == capacity_) grow_slots(std::max(1, 2 * capacity_));
  return slots_++;
}

// After a failed reserve ggml keeps the allocator as if it were sized for the graph, with no buffer: start a new one.
void Model::allocate(ggml_gallocr_t& alloc, ggml_cgraph* graph) {
  if (ggml_gallocr_alloc_graph(alloc, graph)) return;
  ggml_gallocr_free(alloc);
  alloc = ggml_gallocr_new(ggml_backend_get_default_buffer_type(backend_));
  throw std::bad_alloc();
}

void Model::build_encoder(int streams, int chunk, int chunks) {
  encoder_.reset();  // its graph lives in the buffers the next allocation may replace
  constexpr size_t kNodes = 8192;
  auto e = std::make_unique<Encoder>();
  e->streams = streams;
  e->chunk = chunk;
  e->chunks = chunks;
  // ggml-cuda keeps a captured graph for each first-node address for 10 s. Building at the same address every time
  // leaves one capture, updated in place, instead of one for each block length seen lately.
  encoder_memory_.resize(ggml_tensor_overhead() * kNodes + ggml_graph_overhead_custom(kNodes, false));
  e->context.reset(ggml_init({encoder_memory_.size(), encoder_memory_.data(), true}));
  if (!e->context) throw std::bad_alloc();
  ggml_context* c = e->context.get();
  const int64_t frames = static_cast<int64_t>(chunk) * chunks, total = frames * streams;
  const int64_t window = kLeft + chunk, distances = kLeft + 2 * chunk - 1, rows = static_cast<int64_t>(kHeads) * streams;

  const auto input = [&](ggml_tensor* t) {
    ggml_set_input(t);
    return t;
  };
  e->mel = input(ggml_new_tensor_4d(c, GGML_TYPE_F32, kMels, 8 * frames + 7, 1, streams));
  e->mask1 = input(ggml_new_tensor_4d(c, GGML_TYPE_F32, 1, 4 * frames + 3, 1, streams));
  e->mask2 = input(ggml_new_tensor_4d(c, GGML_TYPE_F32, 1, 2 * frames + 1, 1, streams));
  e->mask = input(ggml_new_tensor_3d(c, GGML_TYPE_F32, window * chunks, 1, streams));
  e->slots = input(ggml_new_tensor_1d(c, GGML_TYPE_I32, streams));
  e->fresh = input(ggml_new_tensor_2d(c, GGML_TYPE_F32, 1, streams));
  e->prompt = input(ggml_new_tensor_3d(c, GGML_TYPE_F32, kPromptHidden, 1, streams));

  // On CUDA and ROCm the attention windows are read in place. Elsewhere they are copied out, row by row: this is which
  // row of the [history, block] sequence each window position reads, for every chunk, head and stream.
  if (!in_place_) {
    e->constants.context = new_context(1);
    e->windows = ggml_new_tensor_1d(e->constants.context, GGML_TYPE_I32, window * chunks * rows);
    e->constants.buffer = ggml_backend_alloc_ctx_tensors(e->constants.context, backend_);
    if (!e->constants.buffer) throw std::bad_alloc();
    std::vector<int32_t> index;
    index.reserve(static_cast<size_t>(window * chunks * rows));
    for (int64_t row = 0; row < rows; ++row) {
      for (int64_t k = 0; k < chunks; ++k) {
        for (int64_t j = 0; j < window; ++j) index.push_back(static_cast<int32_t>(row * (kLeft + frames) + k * chunk + j));
      }
    }
    ggml_backend_tensor_set(e->windows, index.data(), 0, index.size() * sizeof(int32_t));
  }

  ggml_cgraph* graph = ggml_new_graph_custom(c, kNodes, false);
  e->graph = graph;
  const auto times = [&](ggml_tensor* weight, ggml_tensor* x) {
    // conv_in's product is of two F32 tensors.
    const bool sums32 = sums32_ && weight->type != GGML_TYPE_F32;
    return exact_ || sums32 ? product(c, exact_, sums16_, sums32, weight, x) : mm::mul_mat(c, weight, x, !gpu_);
  };
  const auto linear = [&](const Linear& l, ggml_tensor* x) { return ggml_add(c, times(l.w, x), l.b); };
  const auto norm = [&](const Norm& n, ggml_tensor* x) {
    return ggml_add(c, ggml_mul(c, ggml_norm(c, x, kEps), n.w), n.b);
  };
  const auto flat = [&](ggml_tensor* t, int64_t n0) { return ggml_reshape_2d(c, t, n0, ggml_nelements(t) / n0); };
  // [n0, n1, chunks, rows] windows of t = [.., .., heads, streams], one every step bytes along a row. Neighbours overlap,
  // and ggml_view refuses that (it sizes a view as if packed), so the last two sizes are set afterwards. ggml's CUDA
  // and ROCm matmul kernels (batched BLAS GEMM, or the matrix-vector one) take each window with its own pointer and
  // stride.
  const auto overlapping = [&](ggml_tensor* t, int64_t n0, int64_t n1, size_t step) {
    auto* view = ggml_view_4d(c, t, n0, n1, 1, 1, t->nb[1], step, t->nb[2], 0);
    view->ne[2] = chunks;
    view->ne[3] = rows;
    return view;
  };

  // Subsampling: [mel, time, 1, streams] -> [width, time, channels, streams] after each stride-two convolution.
  const auto bias = [&](ggml_tensor* t, ggml_tensor* b) { return ggml_add(c, t, ggml_reshape_3d(c, b, 1, 1, kChannels)); };
  auto* columns = ggml_im2col(c, w_->conv_in.w, e->mel, 2, 2, 2, 0, 1, 1, true, GGML_TYPE_F32);
  // The columns go on the left of the multiply, which gives [frequency, time, channels, streams] directly. These are
  // the encoder's largest tensors, so reordering the other product would hold two of them at once.
  // mul_mat takes an F32 right operand, so an F16 kernel is widened here.
  auto* weights = w_->conv_in.w->type == GGML_TYPE_F32 ? w_->conv_in.w : ggml_cast(c, w_->conv_in.w, GGML_TYPE_F32);
  auto* kernel = ggml_reshape_3d(c, weights, 9, kChannels, 1);
  auto* y = times(ggml_reshape_3d(c, columns, 9, columns->ne[1] * columns->ne[2], streams),
                  ggml_repeat_4d(c, kernel, 9, kChannels, streams, 1));
  y = ggml_reshape_4d(c, y, columns->ne[1], columns->ne[2], kChannels, streams);
  // In place: ggml does not reuse memory through the reshape on its own.
  y = ggml_add_inplace(c, y, ggml_reshape_3d(c, w_->conv_in.b, 1, 1, kChannels));
  y = ggml_relu_inplace(c, ggml_mul_inplace(c, y, e->mask1));
  for (int i = 0; i < 2; ++i) {
    const int64_t keep = i == 0 ? 33 : 17;
    // Depthwise 3x3, stride two, on [frequency, time, channels, streams].
    auto* conv = ggml_conv_2d_dw_direct(c, w_->depth[i].w, y, 2, 2, 2, 0, 1, 1);
    // Padding both sides by two adds one column on the right that the publisher's one-sided pad does not have.
    conv = ggml_cont(c, ggml_view_4d(c, conv, keep, conv->ne[1], conv->ne[2], conv->ne[3], conv->nb[1], conv->nb[2],
                                     conv->nb[3], 0));
    y = ggml_cont(c, ggml_permute(c, bias(conv, w_->depth[i].b), 1, 2, 0, 3));  // [channels, frequency, time, streams]
    const int64_t time = y->ne[2];
    y = ggml_add(c, times(ggml_reshape_2d(c, w_->point[i].w, kChannels, kChannels), flat(y, kChannels)),
                 w_->point[i].b);
    y = ggml_cont(c, ggml_permute(c, ggml_reshape_4d(c, y, kChannels, keep, time, streams), 2, 0, 1, 3));
    if (i == 0) y = ggml_mul(c, y, e->mask2);
    y = ggml_relu(c, y);
  }
  // [frequency, time, channels] -> channels * 17 + frequency per frame, as the publisher flattens them.
  y = ggml_cont(c, ggml_permute(c, y, 0, 2, 1, 3));
  ggml_tensor* x = linear(w_->linear, ggml_reshape_2d(c, y, 17 * kChannels, total));  // [dim, frames * streams]

  auto* mask = ggml_repeat_4d(c, e->mask, window * chunks, kHeads, streams, 1);  // the same for every head
  mask = ggml_reshape_4d(c, mask, window, 1, chunks, rows);
  const float scale = 1.f / std::sqrt(static_cast<float>(kHeadDim));
  const auto& positions = positions_.at(chunk);
  for (int i = 0; i < kLayers; ++i) {
    const Layer& l = w_->layers[i];
    const auto feed_forward = [&](const Norm& n, ggml_tensor* up, ggml_tensor* down) {
      return ggml_add(c, x, ggml_scale(c, times(down, ggml_silu(c, times(up, norm(n, x)))), 0.5f));
    };
    x = feed_forward(l.ffn1_norm, l.ffn1_up, l.ffn1_down);

    // Attention. Each chunk attends to the 56 frames before it and itself.
    auto* normed = norm(l.att_norm, x);
    // [dim, history + frames, streams] -> [head dim, history + frames, heads * streams], and the new history.
    const auto history = [&](ggml_tensor* weight, ggml_tensor* table) {
      auto* old = ggml_reshape_3d(c, ggml_get_rows(c, table, e->slots), kDim, kLeft, streams);
      auto* all = ggml_concat(c, old, ggml_reshape_3d(c, times(weight, normed), kDim, frames, streams), 1);
      auto* tail = ggml_cont(c, ggml_view_3d(c, all, kDim, kLeft, streams, all->nb[1], all->nb[2], frames * all->nb[1]));
      ggml_build_forward_expand(graph, ggml_set_rows(c, table, flat(tail, static_cast<int64_t>(kDim) * kLeft),
                                                     e->slots));
      auto* heads = ggml_reshape_4d(c, all, kHeadDim, kHeads, kLeft + frames, streams);
      heads = ggml_cont(c, ggml_permute(c, heads, 0, 2, 1, 3));
      return heads;
    };
    // Every chunk's window of keys [head dim, window] and of values, transposed [window, head dim].
    const auto windows = [&](ggml_tensor* heads) {
      return ggml_reshape_4d(c, ggml_get_rows(c, flat(heads, kHeadDim), e->windows), kHeadDim, window, chunks, rows);
    };
    ggml_tensor *k = history(l.k, cache_[i][0]), *vt = history(l.v, cache_[i][1]);
    if (in_place_) {
      k = overlapping(k, kHeadDim, window, chunk * k->nb[1]);
      vt = ggml_cont(c, ggml_permute(c, vt, 1, 0, 2, 3));
      vt = overlapping(vt, window, kHeadDim, chunk * vt->nb[0]);
    } else {
      k = windows(k);
      vt = ggml_cont(c, ggml_permute(c, windows(vt), 1, 0, 2, 3));
    }
    auto* q = ggml_reshape_4d(c, times(l.q, normed), kHeadDim, kHeads, frames, streams);
    q = ggml_reshape_4d(c, ggml_cont(c, ggml_permute(c, q, 0, 2, 1, 3)), kHeadDim, chunk, chunks, rows);
    auto* content = ggml_mul_mat(c, k, ggml_add(c, q, ggml_reshape_4d(c, l.bias_u, kHeadDim, 1, 1, kHeads)));
    auto* qv = ggml_add(c, q, ggml_reshape_4d(c, l.bias_v, kHeadDim, 1, 1, kHeads));
    // [head dim, frames, heads, streams]: heads stay their own dimension so that each one is multiplied by its own
    // position keys (mul_mat repeats a smaller left operand in runs, not cyclically).
    ggml_tensor* relative = ggml_reshape_4d(c, qv, kHeadDim, frames, kHeads, streams);
    if (!exact_ && !sums32_) {
      relative = ggml_mul_mat(c, positions[i], relative);
    } else {
      // cuBLAS and rocBLAS in FP32 also add in an order that depends on the column count, so this is one product per chunk
      // and head. Heads go last, where mul_mat can share their keys. Fewer than four columns still changed with the batch
      // count.
      const int64_t each = static_cast<int64_t>(chunks) * streams, columns = std::max(chunk, 4);
      relative = ggml_cont(c, ggml_permute(c, relative, 0, 1, 3, 2));
      relative = ggml_reshape_4d(c, relative, kHeadDim, chunk, each, kHeads);
      if (columns != chunk) relative = ggml_pad(c, relative, 0, static_cast<int>(columns - chunk), 0, 0);
      relative = times(ggml_reshape_4d(c, positions[i], kHeadDim, distances, 1, kHeads), relative);
      if (columns != chunk) {
        relative = ggml_cont(c, ggml_view_4d(c, relative, distances, chunk, each, kHeads, relative->nb[1],
                                             relative->nb[2], relative->nb[3], 0));
      }
      relative = ggml_reshape_4d(c, relative, distances * chunk, chunks, streams, kHeads);
      relative = ggml_cont(c, ggml_permute(c, relative, 0, 1, 3, 2));
    }
    relative = ggml_reshape_4d(c, relative, distances, chunk, chunks, rows);
    // Query i of a chunk reads distances starting at column chunk - 1 - i: one column less per row, so a view with
    // a shorter row stride lines them all up.
    relative = ggml_cont(c, ggml_view_4d(c, relative, window, chunk, chunks, rows, (distances - 1) * sizeof(float),
                                         relative->nb[2], relative->nb[3], (chunk - 1) * sizeof(float)));
    auto* scores = ggml_add(c, ggml_scale(c, ggml_add(c, content, relative), scale), mask);
    auto* out = ggml_mul_mat(c, vt, ggml_soft_max(c, scores));
    out = ggml_reshape_4d(c, out, kHeadDim, frames, kHeads, streams);
    out = ggml_cont(c, ggml_permute(c, out, 0, 2, 1, 3));
    x = ggml_add(c, x, times(l.o, ggml_reshape_2d(c, out, kDim, total)));

    // Convolution: gated pointwise, causal depthwise over the last 8 frames and this block, pointwise.
    auto* gated = times(ggml_reshape_2d(c, l.point1, kDim, 2 * kDim), norm(l.conv_norm, x));
    const auto half = [&](int64_t offset) {
      return ggml_cont(c, ggml_view_2d(c, gated, kDim, total, gated->nb[1], offset * sizeof(float)));
    };
    gated = ggml_mul(c, half(0), ggml_sigmoid(c, half(kDim)));
    auto* old = ggml_mul(c, ggml_get_rows(c, cache_[i][2], e->slots), e->fresh);
    auto* all = ggml_concat(c, ggml_reshape_3d(c, old, kDim, kConvCache, streams),
                            ggml_reshape_3d(c, gated, kDim, frames, streams), 1);
    auto* tail = ggml_cont(c, ggml_view_3d(c, all, kDim, kConvCache, streams, all->nb[1], all->nb[2],
                                           frames * all->nb[1]));
    ggml_build_forward_expand(graph, ggml_set_rows(c, cache_[i][2],
                                                   flat(tail, static_cast<int64_t>(kDim) * kConvCache), e->slots));
    auto* series = ggml_cont(c, ggml_permute(c, all, 1, 0, 2, 3));  // [time, dim, streams]
    series = ggml_reshape_4d(c, series, kConvCache + frames, 1, kDim, streams);
    auto* depth = ggml_conv_2d_dw_direct(c, ggml_reshape_4d(c, l.depth, kKernel, 1, 1, kDim), series, 1, 1, 0, 0, 1, 1);
    depth = ggml_reshape_3d(c, depth, frames, kDim, streams);
    depth = ggml_reshape_2d(c, ggml_cont(c, ggml_permute(c, depth, 1, 0, 2, 3)), kDim, total);
    x = ggml_add(c, x, times(ggml_reshape_2d(c, l.point2, kDim, kDim), ggml_silu(c, norm(l.depth_norm, depth))));

    x = feed_forward(l.ffn2_norm, l.ffn2_up, l.ffn2_down);
    x = norm(l.out_norm, x);
  }

  auto* projected = ggml_add(c, ggml_reshape_3d(c, times(w_->prompt1, x), kPromptHidden, frames, streams), e->prompt);
  x = linear(w_->prompt2, ggml_relu(c, ggml_reshape_2d(c, projected, kPromptHidden, total)));
  x = linear(w_->projector, x);
  e->out = x;
  ggml_set_output(x);
  ggml_build_forward_expand(graph, x);
  if (f16_activations_) allow_f16_activations(graph);
  allocate(encoder_alloc_, graph);
  // CUDA takes more memory when it launches a captured graph, and ggml ends the process if there is none. So several
  // requests in one step must leave some; without it they count as too many.
  if (streams > 1 && !has_room(256)) {
    ggml_gallocr_free(encoder_alloc_);
    encoder_alloc_ = ggml_gallocr_new(ggml_backend_get_default_buffer_type(backend_));
    throw std::bad_alloc();
  }
  encoder_ = std::move(e);
}

void Model::encode(std::span<const EncoderInput> inputs, int chunk, int chunks, float* out) {
  const int streams = static_cast<int>(inputs.size());
  load_tables(chunk);
  if (!encoder_ || encoder_->streams != streams || encoder_->chunk != chunk || encoder_->chunks != chunks) {
    build_encoder(streams, chunk, chunks);
  }
  Encoder& e = *encoder_;
  const int64_t frames = static_cast<int64_t>(chunk) * chunks, window = kLeft + chunk;
  std::vector<float> mask1(static_cast<size_t>(4 * frames + 3) * streams),
      mask2(static_cast<size_t>(2 * frames + 1) * streams);
  std::vector<float> mask(static_cast<size_t>(window * chunks) * streams), fresh(streams);
  std::vector<float> prompts(static_cast<size_t>(kPromptHidden) * streams);
  std::vector<int32_t> slots(streams);
  for (int b = 0; b < streams; ++b) {
    const EncoderInput& s = inputs[b];
    const bool ended = s.mel_frames >= 0;
    const int64_t total = ended ? encoder_frames(s.mel_frames) : std::numeric_limits<int64_t>::max();
    const int64_t valid = std::min(frames, total - s.past);  // frames of this block the stream has
    // Output frames past the end of the audio, or before its start, are zero after each convolution.
    const int64_t n1 = ended ? s.mel_frames / 2 + 1 : std::numeric_limits<int64_t>::max();
    const int64_t n2 = ended ? n1 / 2 + 1 : std::numeric_limits<int64_t>::max();
    for (int64_t i = 0; i < 4 * frames + 3; ++i) {
      const int64_t at = 4 * s.past - 6 + i;
      mask1[static_cast<size_t>(b * (4 * frames + 3) + i)] = at >= 0 && at < n1;
    }
    for (int64_t i = 0; i < 2 * frames + 1; ++i) {
      const int64_t at = 2 * s.past - 2 + i;
      mask2[static_cast<size_t>(b * (2 * frames + 1) + i)] = at >= 0 && at < n2;
    }
    const int64_t cached = std::min<int64_t>(s.past, kLeft);
    for (int64_t k = 0; k < chunks; ++k) {
      for (int64_t j = 0; j < window; ++j) {
        const int64_t at = k * chunk + j;  // in [history, block]
        const bool real = at >= kLeft - cached && at < kLeft + valid;
        // A chunk with no audio at all attends to anything: its output is not used and it must stay finite.
        mask[static_cast<size_t>((b * chunks + k) * window + j)] =
            real || k * chunk >= valid ? 0.f : -std::numeric_limits<float>::infinity();
      }
    }
    fresh[b] = s.past > 0;
    slots[b] = s.slot;
    std::copy_n(prompt_bias_.data() + static_cast<size_t>(s.prompt) * kPromptHidden, kPromptHidden,
                prompts.data() + static_cast<size_t>(b) * kPromptHidden);
    ggml_backend_tensor_set(e.mel, s.mel, b * e.mel->nb[3], e.mel->nb[3]);
  }
  const auto set = [](ggml_tensor* t, const auto& data) {
    ggml_backend_tensor_set(t, data.data(), 0, data.size() * sizeof(data[0]));
  };
  set(e.mask1, mask1);
  set(e.mask2, mask2);
  set(e.mask, mask);
  set(e.slots, slots);
  set(e.fresh, fresh);
  set(e.prompt, prompts);
  if (ggml_backend_graph_compute(backend_, e.graph) != GGML_STATUS_SUCCESS) {
    throw std::runtime_error("Nemotron encoder failed");
  }
  ggml_backend_tensor_get(e.out, out, 0, ggml_nbytes(e.out));
}

void Model::build_decoder(int streams, int window) {
  decoder_.reset();  // its graph lives in the buffers the next allocation may replace
  constexpr size_t kNodes = 256;
  auto d = std::make_unique<Decoder>();
  d->streams = streams;
  d->window = window;
  d->context.reset(new_context(kNodes));
  ggml_context* c = d->context.get();
  const auto input = [&](ggml_tensor* t) {
    ggml_set_input(t);
    return t;
  };
  d->tokens = input(ggml_new_tensor_1d(c, GGML_TYPE_I32, streams));
  d->update = input(ggml_new_tensor_2d(c, GGML_TYPE_F32, 1, streams));
  d->state = input(ggml_new_tensor_2d(c, GGML_TYPE_F32, 4 * kState, streams));
  d->g = input(ggml_new_tensor_2d(c, GGML_TYPE_F32, kState, streams));
  d->frames = input(ggml_new_tensor_3d(c, GGML_TYPE_F32, kState, window, streams));

  const auto part = [&](ggml_tensor* t, int i) {
    return ggml_cont(c, ggml_view_2d(c, t, kState, streams, t->nb[1], static_cast<size_t>(i) * kState * sizeof(float)));
  };
  // The new value where a token was fed, the old one elsewhere.
  const auto keep = [&](ggml_tensor* old, ggml_tensor* next) {
    return ggml_add(c, old, ggml_mul(c, ggml_sub(c, next, old), d->update));
  };
  // A token's products have one column a request, where the F16-sum kernel is slower than the 16-column one.
  const auto times = [&](ggml_tensor* weight, ggml_tensor* x) { return product(c, exact_, false, sums32_, weight, x); };
  ggml_tensor* x = ggml_get_rows(c, w_->embedding, d->tokens);
  ggml_tensor* state = nullptr;
  for (int i = 0; i < 2; ++i) {
    auto* h = part(d->state, 2 * i);
    auto* cell = part(d->state, 2 * i + 1);
    auto* gates = ggml_add(c, ggml_add(c, times(w_->input[i], x), w_->input_bias[i]),
                           ggml_add(c, times(w_->hidden[i], h), w_->hidden_bias[i]));
    // PyTorch order: input, forget, cell, output.
    auto* next_cell = ggml_add(c, ggml_mul(c, ggml_sigmoid(c, part(gates, 1)), cell),
                               ggml_mul(c, ggml_sigmoid(c, part(gates, 0)), ggml_tanh(c, part(gates, 2))));
    x = ggml_mul(c, ggml_sigmoid(c, part(gates, 3)), ggml_tanh(c, next_cell));
    auto* both = ggml_concat(c, keep(h, x), keep(cell, next_cell), 0);
    state = state ? ggml_concat(c, state, both, 0) : both;
  }
  d->next_state = state;
  d->next_g = keep(d->g, ggml_add(c, times(w_->output.w, x), w_->output.b));
  auto* joint = ggml_relu(c, ggml_add(c, d->frames, ggml_reshape_3d(c, d->next_g, kState, 1, streams)));
  joint = ggml_reshape_2d(c, joint, kState, static_cast<int64_t>(window) * streams);
  d->ids = ggml_argmax(c, ggml_add(c, times(w_->head.w, joint), w_->head.b));

  d->graph = ggml_new_graph_custom(c, kNodes, false);
  for (auto* t : {d->next_state, d->next_g, d->ids}) {
    ggml_set_output(t);
    ggml_build_forward_expand(d->graph, t);
  }
  if (f16_activations_) allow_f16_activations(d->graph);
  allocate(decoder_alloc_, d->graph);
  decoder_ = std::move(d);
}

void Model::decode(std::span<DecoderState* const> states, const float* frames, int window, int32_t* ids) {
  const int streams = static_cast<int>(states.size());
  // The predictor multiplies one column per request. ggml's own CUDA kernel takes 4 to 16 columns and works in TF32
  // even with NVIDIA_TF32_OVERRIDE=0, so with TF32 turned off such a step is padded to 17, which goes to cuBLAS. With
  // TF32 allowed the padding changes no precision and costs about 8 % of the throughput of 8 to 32 requests.
  static const bool tf32_off = [] {
    const char* value = std::getenv("NVIDIA_TF32_OVERRIDE");
    return value && std::strcmp(value, "0") == 0;
  }();
  const int columns = tf32_off && gpu() && streams > 3 && streams <= 16 ? 17 : streams;
  if (!decoder_ || decoder_->streams != columns || decoder_->window != window) build_decoder(columns, window);
  Decoder& d = *decoder_;
  std::vector<int32_t> tokens(columns);
  std::vector<float> update(columns), lstm(static_cast<size_t>(4 * kState) * columns),
      g(static_cast<size_t>(kState) * columns);
  for (int b = 0; b < streams; ++b) {
    tokens[b] = states[b]->token;
    update[b] = states[b]->update;
    std::copy(states[b]->lstm.begin(), states[b]->lstm.end(), lstm.begin() + static_cast<size_t>(b) * 4 * kState);
    std::copy(states[b]->g.begin(), states[b]->g.end(), g.begin() + static_cast<size_t>(b) * kState);
  }
  const auto set = [](ggml_tensor* t, const void* data) { ggml_backend_tensor_set(t, data, 0, ggml_nbytes(t)); };
  set(d.tokens, tokens.data());
  set(d.update, update.data());
  set(d.state, lstm.data());
  set(d.g, g.data());
  // The padding columns' frames stay unset: nothing reads their results.
  ggml_backend_tensor_set(d.frames, frames, 0, static_cast<size_t>(kState) * window * streams * sizeof(float));
  if (ggml_backend_graph_compute(backend_, d.graph) != GGML_STATUS_SUCCESS) {
    throw std::runtime_error("Nemotron decoder failed");
  }
  ggml_backend_tensor_get(d.ids, ids, 0, static_cast<size_t>(window) * streams * sizeof(int32_t));
  ggml_backend_tensor_get(d.next_state, lstm.data(), 0, ggml_nbytes(d.next_state));
  ggml_backend_tensor_get(d.next_g, g.data(), 0, ggml_nbytes(d.next_g));
  for (int b = 0; b < streams; ++b) {
    std::copy_n(lstm.begin() + static_cast<size_t>(b) * 4 * kState, 4 * kState, states[b]->lstm.begin());
    std::copy_n(g.begin() + static_cast<size_t>(b) * kState, kState, states[b]->g.begin());
    states[b]->update = false;
  }
}

}  // namespace mm_nemotron

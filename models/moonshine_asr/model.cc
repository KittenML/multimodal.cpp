#include "model.h"

#include "../apple_sgemm.h"
#include "../ast_audioset/gelu.h"  // vectorised CPU GELU (MPL-2.0 Eigen polynomial)
#include "../nemotron_diar/attention.h"  // apple_sme2

#include <ggml-alloc.h>
#include <gguf.h>

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstring>
#include <functional>
#include <iterator>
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

namespace mm_moonshine {
namespace {

constexpr int kMels = kFrame;  // the input of the embedder's linear layer is one raw frame
constexpr float kEps = 1e-5f;
constexpr size_t kStaging = size_t{32} << 20;  // pinned memory the weights pass through on AMD

[[noreturn]] void fail(const std::string& what) { throw std::runtime_error("Moonshine pack: " + what); }

using Context = std::unique_ptr<ggml_context, void (*)(ggml_context*)>;

// The pack mapped read-only.
struct Mapping {
  const uint8_t* data = nullptr;
  size_t size = 0;
  std::thread reader;  // not std::jthread: Apple's and the NDK's libc++ lack it
  std::atomic<bool> stop{false};
  // [first, last) byte offsets of the pages given back after their weights were converted, ascending. touch leaves
  // them out: reading one would bring the file's copy back into memory beside the converted one.
  std::vector<std::pair<size_t, size_t>> released;

  // Faults every page in, roughly in file order: the threads take 8 MiB blocks in turn.
  // shortcut: a spinning disk would rather have one reader; add a setting if anyone keeps models on one.
  void touch(int threads) const {
    constexpr size_t kBlock = size_t{8} << 20;
    const auto fault = [this, threads](size_t first) {
      volatile uint8_t sink = 0;
      for (size_t block = first; block < size; block += threads * kBlock) {
        for (size_t at = block; at < std::min(size, block + kBlock) && !stop.load(std::memory_order_relaxed); at += 4096) {
          const auto after = std::upper_bound(released.begin(), released.end(), at,
                                              [](size_t offset, const auto& range) { return offset < range.first; });
          if (after == released.begin() || at >= std::prev(after)->second) sink = data[at];
        }
      }
      (void)sink;
    };
    std::vector<std::thread> others;
    for (int t = 1; t < threads; ++t) others.emplace_back(fault, t * kBlock);
    fault(0);
    for (auto& other : others) other.join();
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
    ::madvise(at, size, MADV_WILLNEED);
    data = static_cast<const uint8_t*>(at);
#endif
  }
  Mapping(const Mapping&) = delete;
  ~Mapping() {
    stop = true;  // the reader must be gone before the pages
    if (reader.joinable()) reader.join();
    if (!data) return;
#ifdef _WIN32
    UnmapViewOfFile(data);
#else
    ::munmap(const_cast<uint8_t*>(data), size);
#endif
  }
};

// Tensors of one context in one backend buffer.
struct Buffer {
  ggml_context* context = nullptr;
  ggml_backend_buffer_t buffer = nullptr;
  explicit Buffer(size_t tensors) {
    context = ggml_init({ggml_tensor_overhead() * tensors, nullptr, true});
    if (!context) throw std::bad_alloc();
  }
  Buffer(const Buffer&) = delete;
  void allocate(ggml_backend_t backend) {
    buffer = ggml_backend_alloc_ctx_tensors(context, backend);
    if (!buffer) throw std::bad_alloc();
  }
  ~Buffer() {
    if (buffer) ggml_backend_buffer_free(buffer);
    ggml_free(context);
  }
};

// A built graph and its inputs, reused while the shape stays the same.
struct Graph {
  static constexpr size_t kNodes = 4096;
  std::vector<uint8_t> memory;  // same address each build, so that ggml-cuda keeps one captured graph
  Context context{nullptr, ggml_free};
  ggml_cgraph* graph = nullptr;
  ggml_gallocr_t allocator = nullptr;
  int shape[3] = {0, 0, 0};
  ggml_tensor* in[5] = {};
  ggml_tensor* out = nullptr;

  ggml_context* reset(ggml_backend_t backend) {
    shape[0] = 0;
    context.reset();
    memory.resize(ggml_tensor_overhead() * kNodes + ggml_graph_overhead_custom(kNodes, false));
    context.reset(ggml_init({memory.size(), memory.data(), true}));
    if (!context) throw std::bad_alloc();
    graph = ggml_new_graph_custom(context.get(), kNodes, false);
    if (!allocator) allocator = ggml_gallocr_new(ggml_backend_get_default_buffer_type(backend));
    return context.get();
  }
  void allocate(ggml_backend_t backend) {
    if (ggml_gallocr_alloc_graph(allocator, graph)) return;
    // A failed reserve leaves the allocator sized for the graph without a buffer: start a new one.
    ggml_gallocr_free(allocator);
    allocator = ggml_gallocr_new(ggml_backend_get_default_buffer_type(backend));
    throw std::bad_alloc();
  }
  void drop() {
    shape[0] = 0;
    context.reset();
    if (allocator) ggml_gallocr_free(allocator);
    allocator = nullptr;
  }
  ~Graph() { drop(); }
};

void gelu_task(ggml_tensor* dst, const ggml_tensor* src, int ith, int nth, void*) {
  const int64_t n = ggml_nelements(src), begin = n * ith / nth, end = n * (ith + 1) / nth;
  mm_ast::gelu_erf(static_cast<const float*>(src->data) + begin, static_cast<float*>(dst->data) + begin, end - begin);
}

struct Stack {  // the sizes of the encoder or the decoder
  int width, layers, heads, head, hidden;
};
struct EncoderLayer {
  ggml_tensor *norm1, *norm2, *q, *k, *v, *o, *up, *up_bias, *down, *down_bias;
  int window;  // which of the attention masks it uses
};
struct DecoderLayer {
  ggml_tensor *norm1, *norm2, *norm3, *q, *k, *v, *o, *cq, *ck, *cv, *co, *up, *up_bias, *down, *down_bias;
};
struct Slot {
  int pos = 0, token = 0, states = 0;  // states: encoder states of its recording; 0 = free
};

int round_up(int value, int step) { return (value + step - 1) / step * step; }
int power_of_two(int value) {
  int p = 1;
  while (p < value) p *= 2;
  return p;
}

// What load() reads from the pack and no computation changes: every lane has the same.
struct Weights {
  bool gpu = false;
  std::shared_ptr<ggml_context> weights_context;
  std::shared_ptr<ggml_backend_buffer> weights;
  std::shared_ptr<ggml_backend_buffer> halved;  // Arm CPU: the BF16 weights, held as F16
  std::shared_ptr<Buffer> derived;
  std::shared_ptr<Mapping> mapping;  // after the buffers that point into it, so that clearing frees them first
  ggml_backend_set_n_threads_t set_threads = nullptr;  // CPU only

  Stack enc{}, dec{};
  int rope_dims = 0, max_positions = 0, bos = 0, eos = 0;
  float rope_base = 10000.f, log_k = 0.f;
  std::vector<std::string> pieces;
  std::vector<bool> special;
  std::vector<std::pair<int, int>> windows;  // distinct (past, future) attention windows
  ggml_tensor *embedder, *conv1, *conv1_bias, *conv2, *conv2_bias, *final_norm;
  // The token embeddings stay in host memory: a step needs one row a slot, so the table is not copied to the device.
  const uint8_t* embed = nullptr;
  ggml_type embed_type = GGML_TYPE_F32;
  size_t embed_row = 0;
  ggml_tensor *position, *project = nullptr, *decoder_norm, *head;
  std::vector<EncoderLayer> encoder;
  std::vector<DecoderLayer> decoder;
};

}  // namespace

struct Model::Impl : Weights {
  ggml_backend_t backend;

  // Decoding state: self- and cross-attention keys and values of every slot, [head, length, heads * slots].
  int slot_limit = 1;
  std::vector<Slot> slots;
  std::unique_ptr<Buffer> caches;
  std::vector<ggml_tensor*> self_k, self_v, cross_k, cross_v;
  int length_cap = 0, states_cap = 0, slot_cap = 0;
  Graph encode_graph, step_graph;

  ~Impl() {
    encode_graph.drop();
    step_graph.drop();
    caches.reset();
    static_cast<Weights&>(*this) = {};  // the last lane frees them
    ggml_backend_free(backend);
  }

  void load(const std::filesystem::path& path, int threads, const std::function<void()>& warm_up);
  void grow(int length, int states, int count);
  void build_encoder(int batch, int states);
  void build_step(int batch, int length, int states);
  void compute(Graph& g) {
    if (ggml_backend_graph_compute(backend, g.graph) != GGML_STATUS_SUCCESS) {
      throw std::runtime_error("Moonshine graph failed");
    }
  }
};

void Model::Impl::load(const std::filesystem::path& path, int threads, const std::function<void()>& warm_up) {
  mapping = std::make_shared<Mapping>(path);
  struct Gguf {
    gguf_context* p = nullptr;
    ~Gguf() { if (p) gguf_free(p); }
  } gguf;
  ggml_context* meta = nullptr;
  const auto utf8 = path.u8string();
  gguf.p = gguf_init_from_file(reinterpret_cast<const char*>(utf8.c_str()), {true, &meta});
  weights_context.reset(meta, ggml_free);
  if (!gguf.p) fail("not a GGUF file");
  if (gguf_get_alignment(gguf.p) != 32) fail("bad alignment");

  const auto key = [&](const std::string& name, gguf_type type) {
    const auto id = gguf_find_key(gguf.p, name.c_str());
    if (id < 0 || gguf_get_kv_type(gguf.p, id) != type) fail("missing " + name);
    return id;
  };
  if (std::strcmp(gguf_get_val_str(gguf.p, key("general.architecture", GGUF_TYPE_STRING)), "moonshine_streaming")) {
    fail("not a Moonshine Streaming pack");
  }
  const auto number = [&](const std::string& name, uint32_t low, uint32_t high) {
    const uint32_t v = gguf_get_val_u32(gguf.p, key(name, GGUF_TYPE_UINT32));
    if (v < low || v > high) fail("bad " + name);
    return static_cast<int>(v);
  };
  const auto stack = [&](const std::string& prefix) {
    return Stack{number(prefix + "embedding_length", 16, 8192), number(prefix + "block_count", 1, 128),
                 number(prefix + "attention.head_count", 1, 128), number(prefix + "attention.head_dim", 8, 512),
                 number(prefix + "feed_forward_length", 16, 65536)};
  };
  enc = stack("moonshine.encoder.");
  dec = stack("moonshine.decoder.");
  rope_dims = number("moonshine.decoder.rope.dimension_count", 2, static_cast<uint32_t>(dec.head));
  rope_base = gguf_get_val_f32(gguf.p, key("moonshine.decoder.rope.freq_base", GGUF_TYPE_FLOAT32));
  max_positions = number("moonshine.max_positions", 16, 65536);

  const auto array = [&](const std::string& name, gguf_type type) {
    const auto id = key(name, GGUF_TYPE_ARRAY);
    if (gguf_get_arr_type(gguf.p, id) != type) fail("wrong type for " + name);
    return id;
  };
  const auto tokens = array("tokenizer.ggml.tokens", GGUF_TYPE_STRING);
  const int vocab = static_cast<int>(gguf_get_arr_n(gguf.p, tokens));
  for (int i = 0; i < vocab; ++i) pieces.emplace_back(gguf_get_arr_str(gguf.p, tokens, i));
  bos = number("moonshine.bos_token_id", 0, static_cast<uint32_t>(vocab - 1));
  eos = number("moonshine.eos_token_id", 0, static_cast<uint32_t>(vocab - 1));
  special.assign(vocab, false);
  {
    const auto id = array("moonshine.special_tokens", GGUF_TYPE_INT32);
    const auto* data = static_cast<const int32_t*>(gguf_get_arr_data(gguf.p, id));
    for (size_t i = 0; i < gguf_get_arr_n(gguf.p, id); ++i) {
      if (data[i] < 0 || data[i] >= vocab) fail("bad special token");
      special[data[i]] = true;
    }
  }

  const auto tensor = [&](const std::string& name, int64_t n0, int64_t n1 = 1, int64_t n2 = 1) {
    ggml_tensor* t = ggml_get_tensor(meta, name.c_str());
    if (!t || t->ne[0] != n0 || t->ne[1] != n1 || t->ne[2] != n2 || t->ne[3] != 1) {
      fail("tensor " + name + " is missing or has the wrong shape");
    }
    return t;
  };
  const auto vector = [&](const std::string& name, int64_t n) {
    ggml_tensor* t = tensor(name, n);
    if (t->type != GGML_TYPE_F32) fail("tensor " + name + " must be F32");
    return t;
  };
  const int E = enc.width, D = dec.width;
  embedder = tensor("encoder.embedder.linear.weight", kMels, E);
  conv1 = tensor("encoder.embedder.conv1.weight", E, 2 * E, 5);  // [in, out, taps]
  conv1_bias = vector("encoder.embedder.conv1.bias", 2 * E);
  conv2 = tensor("encoder.embedder.conv2.weight", 2 * E, E, 5);
  conv2_bias = vector("encoder.embedder.conv2.bias", E);
  const auto past = array("moonshine.encoder.window_past", GGUF_TYPE_INT32);
  const auto future = array("moonshine.encoder.window_future", GGUF_TYPE_INT32);
  if (gguf_get_arr_n(gguf.p, past) != static_cast<size_t>(enc.layers) ||
      gguf_get_arr_n(gguf.p, future) != static_cast<size_t>(enc.layers)) {
    fail("bad attention windows");
  }
  for (int i = 0; i < enc.layers; ++i) {
    const std::string p = "encoder.layers." + std::to_string(i) + ".";
    EncoderLayer l{};
    l.norm1 = vector(p + "input_layernorm.gamma", E);
    l.norm2 = vector(p + "post_attention_layernorm.gamma", E);
    l.q = tensor(p + "self_attn.q_proj.weight", E, enc.heads * enc.head);
    l.k = tensor(p + "self_attn.k_proj.weight", E, enc.heads * enc.head);
    l.v = tensor(p + "self_attn.v_proj.weight", E, enc.heads * enc.head);
    l.o = tensor(p + "self_attn.o_proj.weight", enc.heads * enc.head, E);
    l.up = tensor(p + "mlp.fc1.weight", E, enc.hidden);
    l.up_bias = vector(p + "mlp.fc1.bias", enc.hidden);
    l.down = tensor(p + "mlp.fc2.weight", enc.hidden, E);
    l.down_bias = vector(p + "mlp.fc2.bias", E);
    const std::pair<int, int> window(static_cast<const int32_t*>(gguf_get_arr_data(gguf.p, past))[i],
                                     static_cast<const int32_t*>(gguf_get_arr_data(gguf.p, future))[i]);
    if (window.first < 1 || window.second < 0) fail("bad attention windows");
    const auto at = std::find(windows.begin(), windows.end(), window);
    l.window = static_cast<int>(at - windows.begin());
    if (at == windows.end()) windows.push_back(window);
    if (windows.size() > 3) fail("too many distinct attention windows");
    encoder.push_back(l);
  }
  final_norm = vector("encoder.final_norm.gamma", E);
  ggml_tensor* table = tensor("decoder.embed_tokens.weight", D, vocab);
  position = tensor("decoder.pos_emb.weight", E, max_positions);
  if (E != D) project = tensor("decoder.proj.weight", E, D);
  for (int i = 0; i < dec.layers; ++i) {
    const std::string p = "decoder.layers." + std::to_string(i) + ".";
    const int inner = dec.heads * dec.head;
    DecoderLayer l{};
    l.norm1 = vector(p + "input_layernorm.weight", D);
    l.norm2 = vector(p + "post_attention_layernorm.weight", D);
    l.norm3 = vector(p + "final_layernorm.weight", D);
    l.q = tensor(p + "self_attn.q_proj.weight", D, inner);
    l.k = tensor(p + "self_attn.k_proj.weight", D, inner);
    l.v = tensor(p + "self_attn.v_proj.weight", D, inner);
    l.o = tensor(p + "self_attn.o_proj.weight", inner, D);
    l.cq = tensor(p + "encoder_attn.q_proj.weight", D, inner);
    l.ck = tensor(p + "encoder_attn.k_proj.weight", D, inner);
    l.cv = tensor(p + "encoder_attn.v_proj.weight", D, inner);
    l.co = tensor(p + "encoder_attn.o_proj.weight", inner, D);
    l.up = tensor(p + "mlp.fc1.weight", D, 2 * dec.hidden);
    l.up_bias = vector(p + "mlp.fc1.bias", 2 * dec.hidden);
    l.down = tensor(p + "mlp.fc2.weight", dec.hidden, D);
    l.down_bias = vector(p + "mlp.fc2.bias", D);
    decoder.push_back(l);
  }
  decoder_norm = vector("decoder.norm.weight", D);
  head = tensor("proj_out.weight", D, vocab);
  ggml_tensor* compression = vector("encoder.embedder.comp.log_k", 1);

  // Where each tensor's bytes lie in the file.
  const size_t data = gguf_get_data_offset(gguf.p);
  std::vector<std::pair<ggml_tensor*, size_t>> placed;
  size_t largest = 0;
  for (int64_t i = 0; i < gguf_get_n_tensors(gguf.p); ++i) {
    ggml_tensor* t = ggml_get_tensor(meta, gguf_get_tensor_name(gguf.p, i));
    const size_t at = data + gguf_get_tensor_offset(gguf.p, i);
    if (at > mapping->size || ggml_nbytes(t) > mapping->size - at) fail("tensor data lies outside the file");
    largest = std::max(largest, ggml_nbytes(t));
    placed.emplace_back(t, at);
  }
  const auto values = [&](const ggml_tensor* t) {
    for (const auto& [other, at] : placed) {
      if (other == t) return reinterpret_cast<const float*>(mapping->data + at);
    }
    fail("tensor data is missing");
  };
  log_k = values(compression)[0];
  embed_type = table->type;
  if (embed_type != GGML_TYPE_F32 && !ggml_get_type_traits(embed_type)->to_float) fail("unsupported embedding type");
  embed_row = ggml_row_size(embed_type, D);
  for (const auto& [t, at] : placed) {
    if (t == table) embed = mapping->data + at;
  }
  table->data = const_cast<uint8_t*>(embed);  // ggml leaves a tensor that has data out of the device buffer
  // The encoder's LayerNorms scale by gamma + 1.
  std::vector<std::vector<float>> gains;
  std::vector<ggml_tensor**> gain_of;
  for (auto& l : encoder) gain_of.insert(gain_of.end(), {&l.norm1, &l.norm2});
  gain_of.push_back(&final_norm);
  for (ggml_tensor** t : gain_of) {
    std::vector<float> gain(values(*t), values(*t) + E);
    for (float& g : gain) g += 1.f;
    gains.push_back(std::move(gain));
  }

  const auto derive = [&] {
    derived = std::make_shared<Buffer>(gain_of.size());
    std::vector<ggml_tensor*> made;
    for (size_t i = 0; i < gain_of.size(); ++i) made.push_back(ggml_new_tensor_1d(derived->context, GGML_TYPE_F32, E));
    derived->allocate(backend);
    for (size_t i = 0; i < gain_of.size(); ++i) {
      ggml_backend_tensor_set(made[i], gains[i].data(), 0, ggml_nbytes(made[i]));
      *gain_of[i] = made[i];
    }
  };

  auto* device = ggml_backend_get_device(backend);
  gpu = ggml_backend_dev_type(device) != GGML_BACKEND_DEVICE_TYPE_CPU;
  if (!gpu) {
    auto* base = const_cast<uint8_t*>(mapping->data);
    weights.reset(ggml_backend_dev_buffer_from_host_ptr(device, base + data, mapping->size - data, largest),
                  ggml_backend_buffer_free);
    if (!weights) fail("cannot wrap the mapped weights");
    std::vector<std::pair<ggml_tensor*, size_t>> bf16;
    for (const auto& [t, at] : placed) {
      if (t == table) continue;
#if defined(__aarch64__) || defined(_M_ARM64)
      // ggml has a NEON kernel for F16 x F32 products but no Arm kernel for BF16 at any chip level: those matmuls ran
      // on a scalar loop, 7 to 10 times slower. F16 holds every BF16 value of magnitude from 6.1e-5 to 65504 exactly.
      // This covers every Arm CPU, an iPhone's included, where it has not been measured.
      if (t->type == GGML_TYPE_BF16) {
        t->type = GGML_TYPE_F16;
        bf16.emplace_back(t, at);
        continue;
      }
#endif
      if (ggml_backend_tensor_alloc(weights.get(), t, base + at) != GGML_STATUS_SUCCESS) fail("misaligned tensor");
    }
    if (!bf16.empty()) {
      // the tensors left without data: these
      halved.reset(ggml_backend_alloc_ctx_tensors(meta, backend), ggml_backend_buffer_free);
      if (!halved) throw std::bad_alloc();
      ggml_backend_buffer_set_usage(halved.get(), GGML_BACKEND_BUFFER_USAGE_WEIGHTS);
      std::vector<float> wide;
      for (const auto& [t, at] : bf16) {
        const auto n = ggml_nelements(t);
        wide.resize(n);
        ggml_bf16_to_fp32_row(reinterpret_cast<const ggml_bf16_t*>(base + at), wide.data(), n);
        ggml_fp32_to_fp16_row(wide.data(), static_cast<ggml_fp16_t*>(t->data), n);
#ifndef _WIN32
        // Give the file's pages back: the F16 copy replaces them.
        const auto page = static_cast<uintptr_t>(::sysconf(_SC_PAGESIZE));
        const auto from = (reinterpret_cast<uintptr_t>(base + at) + page - 1) / page * page;
        const auto to = reinterpret_cast<uintptr_t>(base + at + ggml_nbytes(t)) / page * page;
        if (to > from) {
          ::madvise(reinterpret_cast<void*>(from), to - from, MADV_DONTNEED);
          const auto start = reinterpret_cast<uintptr_t>(base);
          mapping->released.emplace_back(from - start, to - start);
        }
#endif
      }
      std::sort(mapping->released.begin(), mapping->released.end());
    }
    set_threads = reinterpret_cast<ggml_backend_set_n_threads_t>(
        ggml_backend_reg_get_proc_address(ggml_backend_dev_backend_reg(device), "ggml_backend_set_n_threads"));
    if (!set_threads) throw std::runtime_error("incompatible ggml CPU backend");
    set_threads(backend, threads);
    derive();
  } else {
    // Four threads read the file while the driver allocates and the tensors are copied, so the start waits for the
    // disk once, not for the disk and then the copy.
    std::atomic<bool> file_read{false};
    struct Reader {
      std::thread thread;
      ~Reader() { thread.join(); }  // also when the warm-up throws
    } reader{std::thread([this, &file_read] {
      mapping->touch(4);
      file_read = true;
    })};
    weights.reset(ggml_backend_alloc_ctx_tensors(meta, backend), ggml_backend_buffer_free);
    if (!weights) throw std::bad_alloc();
    derive();
    // The first kernel launches load their code, 0.1 s on NVIDIA and 0.4 s on AMD. While the disk is still being read
    // that time is free, so run the model once on the weights-to-be; with the file already read, the first request pays.
    if (!file_read) warm_up();
    // ROCm copies from a mapped file at about 1 GB/s (measured under WSL2), and four times that from pinned memory.
    ggml_backend_buffer_t host = nullptr;
    if (std::strcmp(ggml_backend_reg_name(ggml_backend_dev_backend_reg(device)), "ROCm") == 0) {
      host = ggml_backend_buft_alloc_buffer(ggml_backend_dev_host_buffer_type(device), kStaging);
    }
    auto* pinned = host ? static_cast<uint8_t*>(ggml_backend_buffer_get_base(host)) : nullptr;
    size_t used = 0;
    for (const auto& [t, at] : placed) {
      if (t == table) continue;
      if (!pinned) {
        ggml_backend_tensor_set(t, mapping->data + at, 0, ggml_nbytes(t));
        continue;
      }
      for (size_t done = 0; done < ggml_nbytes(t);) {
        if (used == kStaging) {
          ggml_backend_synchronize(backend);
          used = 0;
        }
        const size_t n = std::min(kStaging - used, ggml_nbytes(t) - done);
        std::memcpy(pinned + used, mapping->data + at + done, n);
        ggml_backend_tensor_set_async(backend, t, pinned + used, done, n);
        used += n;
        done += n;
      }
    }
    if (host) {
      ggml_backend_synchronize(backend);
      ggml_backend_buffer_free(host);
    }
  }
  ggml_backend_buffer_set_usage(weights.get(), GGML_BACKEND_BUFFER_USAGE_WEIGHTS);

  if (gpu) {
    ggml_backend_synchronize(backend);  // the mapping stays, for the embedding rows
  } else {
    // Read the rest of the file in order while the first request is on its way.
    mapping->reader = std::thread([m = mapping.get()] { m->touch(1); });  // one: the rest are for the request
  }
}

// Grows the caches to hold `count` slots of `length` tokens and `states` encoder states, keeping what is there.
void Model::Impl::grow(int length, int states, int count) {
  if (length <= length_cap && states <= states_cap && count <= slot_cap) return;
  const int new_length = std::max(length_cap, std::min(round_up(length, 64), max_positions));
  const int new_states = std::max(states_cap, std::min(round_up(states, 256), max_positions));
  const int new_slots = std::max(slot_cap, std::min(power_of_two(count), slot_limit));
  const int layers = dec.layers;
  auto next = std::make_unique<Buffer>(4 * layers);
  std::vector<ggml_tensor*> tables[4];
  for (int j = 0; j < 4; ++j) {
    for (int i = 0; i < layers; ++i) {
      tables[j].push_back(ggml_new_tensor_3d(next->context, GGML_TYPE_F32, dec.head, j < 2 ? new_length : new_states,
                                             static_cast<int64_t>(dec.heads) * new_slots));
    }
  }
  next->allocate(backend);
  ggml_backend_buffer_clear(next->buffer, 0);
  std::vector<ggml_tensor*>* old[4] = {&self_k, &self_v, &cross_k, &cross_v};
  std::vector<uint8_t> copy;
  for (int j = 0; j < 4 && caches; ++j) {
    for (int i = 0; i < layers; ++i) {
      const ggml_tensor* from = (*old[j])[i];
      const ggml_tensor* to = tables[j][i];
      for (int64_t row = 0; row < from->ne[2]; ++row) {
        copy.resize(from->nb[2]);
        ggml_backend_tensor_get(from, copy.data(), row * from->nb[2], copy.size());
        ggml_backend_tensor_set(const_cast<ggml_tensor*>(to), copy.data(), row * to->nb[2], copy.size());
      }
    }
  }
  encode_graph.shape[0] = step_graph.shape[0] = 0;  // they point at the old tables
  caches = std::move(next);
  for (int j = 0; j < 4; ++j) *old[j] = std::move(tables[j]);
  length_cap = new_length;
  states_cap = new_states;
  slot_cap = new_slots;
}

void Model::Impl::build_encoder(int batch, int states) {
  Graph& g = encode_graph;
  ggml_context* c = g.reset(backend);
  const int64_t T = states, total = T * batch, E = enc.width, D = dec.width;
  const auto input = [](ggml_tensor* t) {
    ggml_set_input(t);
    return t;
  };
  g.in[0] = input(ggml_new_tensor_3d(c, GGML_TYPE_F32, kFrame, 4 * T, batch));  // audio, one frame a row
  g.in[1] = input(ggml_new_tensor_1d(c, GGML_TYPE_I32, T * dec.heads * batch));  // cross cache rows
  std::vector<ggml_tensor*> masks;
  for (size_t i = 0; i < windows.size(); ++i) {
    masks.push_back(input(ggml_new_tensor_4d(c, GGML_TYPE_F16, T, T, 1, batch)));
  }
  for (size_t i = 0; i < windows.size(); ++i) g.in[2 + i] = masks[i];  // load() allows at most three

  // Macs with SME2: the large F32 products on the matrix unit, the conv taps' strided inputs included.
  const bool matrix_unit = !gpu && mm_diar::apple_sme2();
  const auto times = [&](ggml_tensor* w, ggml_tensor* x) { return mm::mul_mat(c, w, x, matrix_unit, true); };
  const auto flat = [&](ggml_tensor* t) { return ggml_reshape_2d(c, t, t->ne[0], ggml_nelements(t) / t->ne[0]); };
  // [channels, time, batch] -> the causal stride-two convolution of 5 taps -> [out channels, time / 2, batch].
  // A matrix product a tap over views of the padded input: im2col would first copy every window (2.5 times the input).
  const auto convolve = [&](ggml_tensor* weight, ggml_tensor* bias, ggml_tensor* x) {
    const int64_t in = weight->ne[0], out = weight->ne[1], length = x->ne[1] / 2;
    auto* padded = ggml_pad_ext(c, x, 0, 0, 4, 0, 0, 0, 0, 0);
    ggml_tensor* sum = nullptr;
    for (int k = 0; k < 5; ++k) {
      auto* tap = ggml_view_2d(c, weight, in, out, weight->nb[1], k * weight->nb[2]);
      auto* at = ggml_view_3d(c, padded, in, length, batch, 2 * padded->nb[1], padded->nb[2], k * padded->nb[1]);
      sum = sum ? ggml_add(c, sum, times(tap, at)) : times(tap, at);
    }
    return ggml_add(c, sum, bias);
  };

  // Every frame is normalised on its own, then compressed with asinh(exp(log_k) * x). ggml has no asinh, so it is
  // sign(y) * log(|y| + sqrt(y * y + 1)). A frame of zeros (padding) stays zero.
  auto* y = ggml_scale(c, ggml_norm(c, flat(g.in[0]), 1e-6f), std::exp(log_k));
  auto* root = ggml_sqrt(c, ggml_scale_bias(c, ggml_sqr(c, y), 1.f, 1.f));
  y = ggml_mul(c, ggml_sgn(c, y), ggml_log(c, ggml_add(c, ggml_abs(c, y), root)));
  ggml_tensor* x = ggml_silu(c, times(embedder, y));
  x = ggml_reshape_3d(c, x, E, 4 * T, batch);
  x = ggml_silu(c, convolve(conv1, conv1_bias, x));
  x = flat(convolve(conv2, conv2_bias, x));  // [width, states * batch]

  const float scale = 1.f / std::sqrt(static_cast<float>(enc.head));
  const auto norm = [&](ggml_tensor* gain, ggml_tensor* t) { return ggml_mul(c, ggml_norm(c, t, kEps), gain); };
  // [heads * head, states * batch] -> [head, states, heads, batch]
  const auto split = [&](ggml_tensor* t, int head, int heads) {
    return ggml_cont(c, ggml_permute(c, ggml_reshape_4d(c, t, head, heads, T, batch), 0, 2, 1, 3));
  };
  for (const EncoderLayer& l : encoder) {
    auto* y = norm(l.norm1, x);
    auto* a = ggml_flash_attn_ext(c, split(times(l.q, y), enc.head, enc.heads), split(times(l.k, y), enc.head, enc.heads),
                                  split(times(l.v, y), enc.head, enc.heads), masks[l.window], scale, 0.f, 0.f);
    x = ggml_add(c, x, times(l.o, ggml_reshape_2d(c, a, static_cast<int64_t>(enc.head) * enc.heads, total)));
    auto* f = ggml_add(c, times(l.up, norm(l.norm2, x)), l.up_bias);
    f = gpu ? ggml_gelu_erf(c, f) : ggml_map_custom1(c, f, gelu_task, GGML_N_TASKS_MAX, nullptr);
    x = ggml_add(c, x, ggml_add(c, times(l.down, f), l.down_bias));
  }
  x = norm(final_norm, x);
  auto* at = ggml_view_2d(c, position, E, T, position->nb[1], 0);
  x = flat(ggml_add(c, ggml_reshape_3d(c, x, E, T, batch), at));
  if (project) x = times(project, x);
  GGML_ASSERT(x->ne[0] == D);

  // The cross-attention keys and values, written into the slots' rows of the caches.
  for (int i = 0; i < dec.layers; ++i) {
    const auto store = [&](ggml_tensor* weight, ggml_tensor* table) {
      auto* value = split(times(weight, x), dec.head, dec.heads);
      auto* rows = ggml_reshape_2d(c, table, table->ne[0], table->ne[1] * table->ne[2]);
      g.out = ggml_set_rows(c, rows, ggml_reshape_2d(c, value, dec.head, total * dec.heads), g.in[1]);
      ggml_build_forward_expand(g.graph, g.out);
    };
    store(decoder[i].ck, cross_k[i]);
    store(decoder[i].cv, cross_v[i]);
  }
  g.allocate(backend);
  g.shape[0] = batch;
  g.shape[1] = states;
}

void Model::Impl::build_step(int batch, int length, int states) {
  Graph& g = step_graph;
  ggml_context* c = g.reset(backend);
  const int64_t D = dec.width, H = dec.head, N = dec.heads, B = batch;
  const auto input = [](ggml_tensor* t) {
    ggml_set_input(t);
    return t;
  };
  g.in[0] = input(ggml_new_tensor_2d(c, GGML_TYPE_F32, D, B));             // the last token's embedding
  g.in[1] = input(ggml_new_tensor_1d(c, GGML_TYPE_I32, B));                // positions
  g.in[2] = input(ggml_new_tensor_1d(c, GGML_TYPE_I32, N * B));            // self cache rows
  g.in[3] = input(ggml_new_tensor_4d(c, GGML_TYPE_F16, length, 1, 1, B));  // self mask
  g.in[4] = input(ggml_new_tensor_4d(c, GGML_TYPE_F16, states, 1, 1, B));  // cross mask

  // ggml's CPU backend computes a lone row with other code than several rows, and the two round differently: llamafile
  // takes matmuls of two or more rows only, and flash attention splits one query's keys across threads (from 512 keys:
  // recordings over about 9 s). With quantised or BF16 weights that flipped near-tied tokens, so a recording's words
  // depended on what else was being decoded. With these weights on a CPU, therefore,
  //  - every row is a matmul of its own, [width, 1, rows], which runs the same kernel at every batch size;
  //  - a lone row asks for its attention as `heads` one-head batches, which are not split.
  // F32 and F16 weights have the same two differences, but no words changed there (0 of 328 clips), so they keep
  // main's graph. (An earlier form of this guard, which computed two rows for a lone one, took tiny's p50 from 44.0
  // to 52.1 ms on Arm with F32.)
  const auto weights = decoder.front().q->type;
  const bool odd = !gpu && (ggml_is_quantized(weights) || weights == GGML_TYPE_BF16);
  const bool heads_apart = odd && B == 1;
  const auto times = [&](ggml_tensor* w, ggml_tensor* x) {
    if (!odd) return ggml_mul_mat(c, w, x);
    auto* y = ggml_mul_mat(c, w, ggml_reshape_3d(c, x, x->ne[0], 1, x->ne[1]));
    return ggml_reshape_2d(c, y, y->ne[0], y->ne[2]);
  };
  const auto norm = [&](ggml_tensor* gain, ggml_tensor* t) { return ggml_mul(c, ggml_norm(c, t, kEps), gain); };
  const float scale = 1.f / std::sqrt(static_cast<float>(H));
  // [heads * head, batch]: one query of every slot, rotated to its position -> [head, heads, batch]
  const auto rotate = [&](ggml_tensor* t) {
    return ggml_rope_ext(c, ggml_reshape_3d(c, t, H, N, B), g.in[1], nullptr, rope_dims, GGML_ROPE_TYPE_NORMAL, 0,
                         rope_base, 1.f, 0.f, 1.f, 0.f, 0.f);
  };
  // The part of a cache the step reads, [head, length, heads, batch]; a lone row's heads as the batch when apart.
  const auto part = [&](ggml_tensor* rows, ggml_tensor* table, int64_t count) {
    if (heads_apart) return ggml_view_4d(c, rows, H, count, 1, N, table->nb[1], table->nb[2], table->nb[2], 0);
    return ggml_view_4d(c, rows, H, count, N, B, table->nb[1], table->nb[2], table->nb[2] * N, 0);
  };
  const auto attend = [&](ggml_tensor* q, ggml_tensor* k, ggml_tensor* v, ggml_tensor* mask) {
    auto* queries = ggml_reshape_4d(c, q, H, 1, heads_apart ? 1 : N, heads_apart ? N : B);
    auto* a = ggml_flash_attn_ext(c, queries, k, v, mask, scale, 0.f, 0.f);
    return ggml_reshape_2d(c, a, H * N, B);
  };

  ggml_tensor* x = g.in[0];
  for (int i = 0; i < dec.layers; ++i) {
    const DecoderLayer& l = decoder[i];
    auto* y = norm(l.norm1, x);
    const auto keep = [&](ggml_tensor* value, ggml_tensor* table) {
      auto* rows = ggml_reshape_2d(c, table, H, table->ne[1] * table->ne[2]);
      return part(ggml_set_rows(c, rows, value, g.in[2]), table, length);
    };
    auto* k = keep(ggml_reshape_2d(c, rotate(times(l.k, y)), H, N * B), self_k[i]);
    auto* v = keep(ggml_reshape_2d(c, times(l.v, y), H, N * B), self_v[i]);
    x = ggml_add(c, x, times(l.o, attend(rotate(times(l.q, y)), k, v, g.in[3])));
    y = norm(l.norm2, x);
    auto* a = attend(times(l.cq, y), part(cross_k[i], cross_k[i], states), part(cross_v[i], cross_v[i], states), g.in[4]);
    x = ggml_add(c, x, times(l.co, a));
    auto* f = ggml_add(c, times(l.up, norm(l.norm3, x)), l.up_bias);  // [2 * hidden, batch]
    // silu of the second half times the first
    x = ggml_add(c, x, ggml_add(c, times(l.down, ggml_swiglu_swapped(c, f)), l.down_bias));
  }
  g.out = ggml_argmax(c, times(head, norm(decoder_norm, x)));
  ggml_set_output(g.out);
  ggml_build_forward_expand(g.graph, g.out);
  g.allocate(backend);
  g.shape[0] = batch;
  g.shape[1] = length;
  g.shape[2] = states;
}

Model::Model(const std::filesystem::path& pack, int threads, int slots, ggml_backend_t backend)
    : p_(std::make_unique<Impl>()) {
  p_->backend = backend;  // freed by ~Impl, also when loading fails
  p_->slot_limit = std::max(1, slots);
  p_->slots.resize(p_->slot_limit);
  p_->load(pack, threads, [this] {
    // A second of silence through the encoder and two decoder steps launches every kernel once.
    const std::vector<float> silence(kSampleRate, 0.f);
    const Audio one{0, silence.data(), static_cast<int64_t>(silence.size())};
    encode({&one, 1});
    const int slot = 0;
    int32_t token = 0;
    for (int i = 0; i < 2; ++i) step({&slot, 1}, &token);
    release(0);
    p_->caches.reset();  // the first recording sizes its own, without copying these
    p_->length_cap = p_->states_cap = p_->slot_cap = 0;
  });
}

Model::Model(const Model& other, ggml_backend_t backend) : p_(std::make_unique<Impl>()) {
  p_->backend = backend;
  static_cast<Weights&>(*p_) = *other.p_;
  p_->slot_limit = other.p_->slot_limit;
  p_->slots.resize(p_->slot_limit);
}

Model::~Model() = default;

void Model::trim() {
  Impl& p = *p_;
  p.encode_graph.drop();
  p.step_graph.drop();
  p.caches.reset();  // encode() makes new ones, of the size its recordings need
  p.length_cap = p.states_cap = p.slot_cap = 0;
}

void Model::drop_encoder() { p_->encode_graph.drop(); }

void Model::set_threads(int threads) {
  if (p_->set_threads) p_->set_threads(p_->backend, threads);
}

int Model::max_positions() const { return p_->max_positions; }
int Model::eos() const { return p_->eos; }

std::string Model::piece(int token) const {
  if (token < 0 || static_cast<size_t>(token) >= p_->pieces.size() || p_->special[token]) return {};
  const std::string& raw = p_->pieces[token];
  // <0xNN> is one byte of a character the vocabulary does not have.
  if (raw.size() == 6 && raw.compare(0, 3, "<0x") == 0 && raw.back() == '>') {
    return std::string(1, static_cast<char>(std::stoi(raw.substr(3, 2), nullptr, 16)));
  }
  static const std::string mark = "\xe2\x96\x81";  // U+2581, the space
  std::string out;
  for (size_t i = 0; i < raw.size();) {
    if (raw.compare(i, mark.size(), mark) == 0) {
      out += ' ';
      i += mark.size();
    } else {
      out += raw[i++];
    }
  }
  return out;
}

void Model::encode(std::span<const Audio> audio) {
  Impl& p = *p_;
  // On a CPU ggml's attention runs other code, which rounds differently, below 64 states than from 64 on. So a
  // recording under 0.965 s is encoded only beside recordings that are padded as it is alone (16, 32 or 48 states);
  // padding it to 64 instead doubled the time of a 0.3 s recording and changed some words of single requests.
  if (!p.gpu && audio.size() > 1) {
    const auto padding = [](const Audio& a) { return std::min(round_up(static_cast<int>((a.count / kFrame + 3) / 4), 16), 64); };
    std::vector<Audio> alike, others;
    for (const Audio& a : audio) (padding(a) == padding(audio.front()) ? alike : others).push_back(a);
    if (!others.empty()) {
      encode(alike);
      encode(others);
      return;
    }
  }
  const int batch = static_cast<int>(audio.size());
  std::vector<int> states(batch);
  int longest = 1, highest = 0;
  for (int b = 0; b < batch; ++b) {
    const int64_t frames = audio[b].count / kFrame;
    states[b] = static_cast<int>((frames + 3) / 4);
    if (frames < 1 || states[b] > p.max_positions) throw std::runtime_error("Moonshine audio length out of range");
    longest = std::max(longest, states[b]);
    highest = std::max(highest, audio[b].slot);
  }
  // A longer pad costs little and keeps the graph the same for similar lengths.
  const int T = std::min(round_up(longest, 16), p.max_positions);
  int tokens = 1;
  for (int b = 0; b < batch; ++b) {
    tokens = std::max(tokens, static_cast<int>(audio[b].count * kTokensPerSecondX10 / (10 * kSampleRate)) + 1);
  }
  p.grow(std::min(tokens, p.max_positions), T, highest + 1);
  Graph& g = p.encode_graph;
  if (g.shape[0] != batch || g.shape[1] != T) p.build_encoder(batch, T);

  std::vector<float> frames(static_cast<size_t>(kFrame) * 4 * T * batch, 0.f);
  for (int b = 0; b < batch; ++b) {
    std::copy_n(audio[b].samples, audio[b].count / kFrame * kFrame, frames.data() + static_cast<size_t>(kFrame) * 4 * T * b);
  }
  ggml_backend_tensor_set(g.in[0], frames.data(), 0, frames.size() * sizeof(float));
  std::vector<int32_t> rows(static_cast<size_t>(T) * p.dec.heads * batch);
  for (int b = 0; b < batch; ++b) {
    for (int h = 0; h < p.dec.heads; ++h) {
      for (int t = 0; t < T; ++t) {
        rows[(static_cast<size_t>(b) * p.dec.heads + h) * T + t] =
            t + p.states_cap * (h + p.dec.heads * audio[b].slot);
      }
    }
  }
  ggml_backend_tensor_set(g.in[1], rows.data(), 0, rows.size() * sizeof(int32_t));
  // -inf as an IEEE half; 0 is 0.
  std::vector<uint16_t> mask(static_cast<size_t>(T) * T * batch);
  for (size_t w = 0; w < p.windows.size(); ++w) {
    const auto [past, future] = p.windows[w];
    std::fill(mask.begin(), mask.end(), uint16_t{0xfc00});
    for (int b = 0; b < batch; ++b) {
      for (int q = 0; q < T; ++q) {
        uint16_t* row = mask.data() + (static_cast<size_t>(b) * T + q) * T;
        const int from = std::max(0, q - past + 1), to = std::min(states[b], q + std::max(future, 1));
        if (q < states[b]) std::fill(row + from, row + std::max(to, q + 1), uint16_t{0});
        else row[0] = 0;  // padding: anything, so that it stays finite
      }
    }
    ggml_backend_tensor_set(g.in[2 + w], mask.data(), 0, mask.size() * sizeof(uint16_t));
  }
  p.compute(g);
  for (int b = 0; b < batch; ++b) p.slots[audio[b].slot] = {0, p.bos, states[b]};
}

void Model::step(std::span<const int> active, int32_t* tokens) {
  Impl& p = *p_;
  int highest = 0, position = 0, states = 1;
  for (int s : active) {
    highest = std::max(highest, s);
    position = std::max(position, p.slots[s].pos);
    states = std::max(states, p.slots[s].states);
  }
  if (position >= p.max_positions) throw std::runtime_error("Moonshine transcript is too long");
  p.grow(position + 1, states, highest + 1);
  const int B = std::min(power_of_two(highest + 1), p.slot_cap);
  const int length = std::min(round_up(position + 1, 32), p.length_cap);
  const int T = std::min(round_up(states, 64), p.states_cap);
  Graph& g = p.step_graph;
  if (g.shape[0] != B || g.shape[1] != length || g.shape[2] != T) p.build_step(B, length, T);

  std::vector<int32_t> pos(B, 0), rows(static_cast<size_t>(p.dec.heads) * B), out(B);
  std::vector<float> embedded(static_cast<size_t>(p.dec.width) * B, 0.f);
  std::vector<uint16_t> self(static_cast<size_t>(length) * B, 0xfc00), cross(static_cast<size_t>(T) * B, 0xfc00);
  for (int b = 0; b < B; ++b) self[static_cast<size_t>(b) * length] = cross[static_cast<size_t>(b) * T] = 0;
  for (int s : active) {
    const uint8_t* row = p.embed + p.embed_row * p.slots[s].token;
    float* into = embedded.data() + static_cast<size_t>(p.dec.width) * s;
    if (p.embed_type == GGML_TYPE_F32) std::memcpy(into, row, p.embed_row);
    else ggml_get_type_traits(p.embed_type)->to_float(row, into, p.dec.width);
    pos[s] = p.slots[s].pos;
    std::fill_n(self.begin() + static_cast<size_t>(s) * length, pos[s] + 1, uint16_t{0});
    std::fill_n(cross.begin() + static_cast<size_t>(s) * T, p.slots[s].states, uint16_t{0});
  }
  for (int b = 0; b < B; ++b) {
    for (int h = 0; h < p.dec.heads; ++h) rows[b * p.dec.heads + h] = pos[b] + p.length_cap * (h + p.dec.heads * b);
  }
  const auto set = [](ggml_tensor* t, const auto& data) {
    ggml_backend_tensor_set(t, data.data(), 0, data.size() * sizeof(data[0]));
  };
  set(g.in[0], embedded);
  set(g.in[1], pos);
  set(g.in[2], rows);
  set(g.in[3], self);
  set(g.in[4], cross);
  p.compute(g);
  ggml_backend_tensor_get(g.out, out.data(), 0, out.size() * sizeof(int32_t));
  for (size_t i = 0; i < active.size(); ++i) {
    Slot& slot = p.slots[active[i]];
    // The GPU argmax of a row of NaNs is -1, which must not index the token table on the next step.
    const int32_t token = out[active[i]];
    tokens[i] = token >= 0 && static_cast<size_t>(token) < p.pieces.size() ? token : -1;
    slot.token = std::max(tokens[i], 0);
    ++slot.pos;
  }
}

void Model::release(int slot) { p_->slots[slot] = {}; }

}  // namespace mm_moonshine

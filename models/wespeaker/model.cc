#include "model.h"

#include "cpu.h"
#include "fbank.h"

#include "vc/cpu/kernels.h"
#include "vc/file_range.h"
#include "vc/platform/cpu_features.h"
#include "vc/platform/thread_pool.h"

#include <gguf.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdio>
#include <condition_variable>
#include <cstring>
#include <map>
#include <mutex>
#include <new>
#include <stdexcept>
#include <string>
#ifndef _WIN32
#include <sys/mman.h>
#endif

namespace mm_wespeaker {

const Kernels* cpu_kernels(bool bf16) {
#if defined(__x86_64__) || defined(_M_X64)
  // best_isa() reports at most AVX2 (the shared kernels have no AVX-512 form), so ask for AVX-512 here.
  if (vc::platform::best_isa() == vc::platform::Isa::kAvx2Fma) {
    const auto& cpu = vc::platform::cpu_features();
    if (!cpu.avx512f) return &avx2_kernels();
    return bf16 && cpu.avx512bw && cpu.avx512_bf16 ? &avx512bf16_kernels() : &avx512_kernels();
  }
#elif defined(MM_WESPEAKER_NEON)
  (void)bf16;
  return &neon_kernels();
#endif
  return nullptr;
}

namespace {

constexpr int kStageBlocks[] = {3, 4, 6, 3};
constexpr int kStatistics = 2 * 256 * (kMels / 8);

[[noreturn]] void fail(const std::string& what) { throw std::runtime_error("WeSpeaker pack: " + what); }

// One convolution with its batch normalisation folded in: conv(x) + bias.
struct Layer {
  std::string conv_name, norm_name;  // in the pack
  int in = 0, out = 0, k = 3, stride = 1;
  std::vector<float> weights, bias;  // weights [out][in][k][k], as the publisher stores them
  vc::cpu::FloatBuf packed;          // for the CPU kernels, as Conv::weights describes

  bool winograd() const { return k == 3 && stride == 1; }
  ggml_tensor *w = nullptr, *b = nullptr;  // for a ggml backend
};

struct Block {
  Layer first, second;
  std::unique_ptr<Layer> shortcut;
};

// The GGUF file. Tensors are read one at a time, so that a load never holds the model twice.
class Pack {
 public:
  // What the pack stores the convolution and head weights as. Loading widens them to F32; a ggml backend takes them back
  // to this type and multiplies in it. The CPU kernels compute in F32, except BF16 packs' Winograd products where the
  // CPU has VDPBF16PS.
  ggml_type type = GGML_TYPE_F32;

  Pack(const std::filesystem::path& path, const char* architecture) : file_(path) {
    const auto utf8 = path.u8string();
    ggml_context* data = nullptr;
    gguf_.reset(gguf_init_from_file(reinterpret_cast<const char*>(utf8.c_str()), {true, &data}));
    data_.reset(data);
    if (!gguf_) fail("not a GGUF file");
    const auto arch = gguf_find_key(gguf_.get(), "general.architecture");
    if (arch < 0 || gguf_get_kv_type(gguf_.get(), arch) != GGUF_TYPE_STRING ||
        std::strcmp(gguf_get_val_str(gguf_.get(), arch), architecture)) {
      fail("not a WeSpeaker ResNet pack");
    }
    if (const ggml_tensor* t = ggml_get_tensor(data, "conv1.weight")) type = t->type;
    if (type != GGML_TYPE_F32 && type != GGML_TYPE_F16 && type != GGML_TYPE_BF16) fail("weights must be F32, F16 or BF16");
  }

  std::vector<float> tensor(const std::string& name, std::array<int64_t, 4> shape, ggml_type want = GGML_TYPE_F32) {
    const ggml_tensor* t = ggml_get_tensor(data_.get(), name.c_str());
    if (!t || t->type != want || t->ne[0] != shape[0] || t->ne[1] != shape[1] || t->ne[2] != shape[2] ||
        t->ne[3] != shape[3]) {
      fail("tensor " + name + " is missing or has the wrong type or shape");
    }
    const int64_t n = ggml_nelements(t);
    std::vector<float> values(static_cast<size_t>(n));
    std::vector<uint16_t> half(want == GGML_TYPE_F32 ? 0 : static_cast<size_t>(n));
    const auto offset = gguf_get_data_offset(gguf_.get()) +
                        gguf_get_tensor_offset(gguf_.get(), gguf_find_tensor(gguf_.get(), name.c_str()));
    void* to = half.empty() ? static_cast<void*>(values.data()) : half.data();
    if (file_.read(offset, to, ggml_nbytes(t)) != ggml_nbytes(t)) fail("the file ends inside tensor " + name);
    if (want == GGML_TYPE_F16) ggml_fp16_to_fp32_row(reinterpret_cast<const ggml_fp16_t*>(half.data()), values.data(), n);
    if (want == GGML_TYPE_BF16) ggml_bf16_to_fp32_row(reinterpret_cast<const ggml_bf16_t*>(half.data()), values.data(), n);
    return values;
  }

  // Fills a layer's weights and bias, the batch normalisation folded in.
  void load(Layer& l) {
    l.weights = tensor(l.conv_name + ".weight", {l.k, l.k, l.in, l.out}, type);
    const auto gamma = tensor(l.norm_name + ".weight", {l.out, 1, 1, 1});
    const auto beta = tensor(l.norm_name + ".bias", {l.out, 1, 1, 1});
    const auto mean = tensor(l.norm_name + ".running_mean", {l.out, 1, 1, 1});
    const auto variance = tensor(l.norm_name + ".running_var", {l.out, 1, 1, 1});
    l.bias.resize(l.out);
    const size_t each = l.weights.size() / l.out;
    for (int c = 0; c < l.out; ++c) {
      const float scale = gamma[c] / std::sqrt(variance[c] + 1e-5f);
      for (size_t i = 0; i < each; ++i) l.weights[c * each + i] *= scale;
      l.bias[c] = beta[c] - mean[c] * scale;
    }
  }

  std::vector<float> head() { return tensor("seg_1.weight", {kStatistics, kEmbedding, 1, 1}, type); }
  std::vector<float> head_bias() { return tensor("seg_1.bias", {kEmbedding, 1, 1, 1}); }

 private:
  struct Free {
    void operator()(gguf_context* p) const { gguf_free(p); }
    void operator()(ggml_context* p) const { ggml_free(p); }
  };
  vc::FileRange file_;
  std::unique_ptr<gguf_context, Free> gguf_;
  std::unique_ptr<ggml_context, Free> data_;
};

// Under load the activations are what a process holds, so long recordings queue for them: together, the recordings
// being computed have at most this many frames (about 300 MB of activations), except that one always runs. Half of
// this saved 120 MB at 265 users and more than doubled their p95.
constexpr int kFramesAtOnce = 8000;
constexpr size_t kKeptFloats = size_t{32} << 20;  // activation buffers kept for reuse, all callers together

// Activation buffers are pages of their own (on Windows, its allocator's), so freeing one returns it to the system:
// glibc keeps freed blocks of up to 32 MB in per-thread arenas, which doubled the memory held under load.
struct Release {
  size_t bytes = 0;
  void operator()(float* p) const {
#ifdef _WIN32
    ::operator delete(p, std::align_val_t{64});
#else
    munmap(p, bytes);
#endif
  }
};

std::unique_ptr<float, Release> pages(size_t floats) {
  const size_t bytes = floats * sizeof(float);
#ifdef _WIN32
  return {static_cast<float*>(::operator new(bytes, std::align_val_t{64})), Release{bytes}};
#else
  void* p = mmap(nullptr, bytes, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
  if (p == MAP_FAILED) throw std::bad_alloc();
  return {static_cast<float*>(p), Release{bytes}};
#endif
}

// The activation buffers of one request, in one allocation: two feature maps that alternate, the first
// convolution's output, and the shortcut's (which the input shares, being read before any shortcut runs).
struct Scratch {
  std::unique_ptr<float, Release> data;
  size_t size = 0, main = 0;
  vc::cpu::FloatBuf patches;  // kScratch floats per pool thread

  void reserve(int frames) {
    size_t side = Map{nullptr, 1, kMels, frames}.floats();
    main = 0;
    for (int stage = 0, w = frames; stage < 4; ++stage, w = (w - 1) / 2 + 1) {
      const size_t floats = Map{nullptr, 2 << stage, kMels >> stage, w}.floats();
      main = std::max(main, floats);
      if (stage > 0) side = std::max(side, floats);
    }
    if (size < 3 * main + side) {
      data.reset();
      size = 0;
      data = pages(3 * main + side);
      size = 3 * main + side;
    }
  }

  // A map in slot i (0 and 1 alternate, 2 the middle, 3 the shortcut) with its zero border in place. The inside is
  // left as it was: every convolution writes all of it.
  Map map(int i, int blocks, int h, int w) {
    const Map m{data.get() + static_cast<size_t>(i) * main, blocks, h, w};
    for (int block = 0; block < blocks; ++block) {
      std::fill_n(m.at(block, -1, -1), m.row_step(), 0.f);
      std::fill_n(m.at(block, h, -1), 2 * m.row_step(), 0.f);
      for (int r = 0; r < h; ++r) {
        std::fill_n(m.at(block, r, -1), kBlock, 0.f);
        std::fill_n(m.at(block, r, w), 2 * kBlock, 0.f);
      }
    }
    return m;
  }
};

// Holds a request's share of kFramesAtOnce, taken in arrival order so that a long recording is not starved.
class Admission {
 public:
  struct Queue {
    std::mutex mutex;
    std::condition_variable turn;
    uint64_t next = 0, serving = 0;
    int frames = 0;
  };
  Admission(Queue& q, int frames) : q_(q), frames_(frames) {
    std::unique_lock lock(q_.mutex);
    const uint64_t ticket = q_.next++;
    q_.turn.wait(lock, [&] {
      return q_.serving == ticket && (q_.frames == 0 || q_.frames + frames_ <= kFramesAtOnce);
    });
    ++q_.serving;
    q_.frames += frames_;
    q_.turn.notify_all();
  }
  ~Admission() {
    std::lock_guard lock(q_.mutex);
    q_.frames -= frames_;
    q_.turn.notify_all();
  }
  Admission(const Admission&) = delete;
  Admission& operator=(const Admission&) = delete;

 private:
  Queue& q_;
  int frames_;
};

}  // namespace

struct Model::Net {
  Layer stem;
  std::vector<Block> blocks;
  std::vector<float> head_bias;

  // CPU kernels
  const Kernels* kernels = nullptr;
  std::unique_ptr<vc::platform::ThreadPool> pool;
  int lanes = 1;  // the most threads one request uses
  vc::cpu::PackedB head_packed;
  std::mutex scratch_mutex;
  std::vector<std::unique_ptr<Scratch>> scratch;  // the last returned is reused first, so one user touches one set
  size_t kept_floats = 0;
  Admission::Queue admission;

  // ggml backend
  std::mutex graph_mutex;  // one graph at a time: they share the backend and the allocator
  ggml_backend_t backend = nullptr;
  ggml_context* weights_context = nullptr;
  ggml_backend_buffer_t weights_buffer = nullptr;
  ggml_gallocr_t allocator = nullptr;
  ggml_tensor *head_w = nullptr, *head_b = nullptr;
  std::unique_ptr<vc::platform::ThreadPool> front;  // ROCm only: threads for the front end of a long recording

  ~Net() {
    if (allocator) ggml_gallocr_free(allocator);
    if (weights_buffer) ggml_backend_buffer_free(weights_buffer);
    if (weights_context) ggml_free(weights_context);
    if (backend) ggml_backend_free(backend);
  }

  template <class F>
  void each_layer(F&& f) {
    f(stem);
    for (auto& block : blocks) {
      f(block.first);
      f(block.second);
      if (block.shortcut) f(*block.shortcut);
    }
  }

  // The network's shape; the weights follow layer by layer, from a Pack.
  void shape() {
    const auto layer = [](std::string conv, std::string norm, int in, int out, int k, int stride) {
      Layer l;
      l.conv_name = std::move(conv), l.norm_name = std::move(norm);
      l.in = in, l.out = out, l.k = k, l.stride = stride;
      return l;
    };
    stem = layer("conv1", "bn1", 1, 32, 3, 1);
    int in = 32;
    for (int stage = 0; stage < 4; ++stage) {
      const int out = 32 << stage;
      for (int i = 0; i < kStageBlocks[stage]; ++i) {
        const std::string p = "layer" + std::to_string(stage + 1) + "." + std::to_string(i) + ".";
        const int stride = stage > 0 && i == 0 ? 2 : 1;
        Block block{layer(p + "conv1", p + "bn1", in, out, 3, stride), layer(p + "conv2", p + "bn2", out, out, 3, 1), nullptr};
        if (in != out) {
          block.shortcut = std::make_unique<Layer>(layer(p + "shortcut.0", p + "shortcut.1", in, out, 1, stride));
        }
        blocks.push_back(std::move(block));
        in = out;
      }
    }
  }

  // [out / 16][in][k * k][16]
  static void pack_direct(Layer& l) {
    const int tap = l.k * l.k;
    l.packed = vc::cpu::alloc_floats(l.weights.size());
    float* to = l.packed.get();
    for (int block = 0; block < l.out / kBlock; ++block) {
      for (int ic = 0; ic < l.in; ++ic) {
        for (int t = 0; t < tap; ++t) {
          for (int lane = 0; lane < kBlock; ++lane) {
            *to++ = l.weights[(static_cast<size_t>(block * kBlock + lane) * l.in + ic) * tap + t];
          }
        }
      }
    }
  }

  // G of F(2, 3) applied to three values, written `step` apart.
  static void transform(float a, float b, float c, float* to, int step) {
    to[0] = a;
    to[step] = .5f * (a + b + c);
    to[2 * step] = .5f * (a - b + c);
    to[3 * step] = c;
  }

  // Each 3x3 kernel w as F(2x2, 3x3) wants it, G w G^T (4x4), laid out as Conv::weights describes. Columns first,
  // then rows: a quarter of the work of the two matrix products, which was most of the model's load time.
  static void pack_winograd(Layer& l, int step) {
    const size_t groups = static_cast<size_t>((l.in + step - 1) / step);
    l.packed = vc::cpu::alloc_floats(static_cast<size_t>(l.out) * groups * 16);
    std::fill_n(l.packed.get(), static_cast<size_t>(l.out) * groups * 16, 0.f);  // an odd channel's partner is zero
    const float* w = l.weights.data();
    for (int out = 0; out < l.out; ++out) {
      const size_t block = static_cast<size_t>(out / kBlock) * 16 * groups * kBlock;
      float* to = l.packed.get() + block + out % kBlock;
      auto* half = reinterpret_cast<uint8_t*>(l.packed.get() + block);
      for (int ic = 0; ic < l.in; ++ic, w += 9) {
        float columns[12], both[16];  // G w (4x3), then (G w) G^T
        for (int j = 0; j < 3; ++j) transform(w[j], w[3 + j], w[6 + j], &columns[j], 3);
        for (int i = 0; i < 4; ++i) transform(columns[3 * i], columns[3 * i + 1], columns[3 * i + 2], &both[4 * i], 1);
        if (step == 1) {
          for (int v = 0; v < 16; ++v) to[(static_cast<size_t>(v) * l.in + ic) * kBlock] = both[v];
          continue;
        }
        ggml_bf16_t rounded[16];
        ggml_fp32_to_bf16_row(both, rounded, 16);
        for (int v = 0; v < 16; ++v) {
          const size_t at = (static_cast<size_t>(v) * groups + ic / 2) * kBlock * 2 + (out % kBlock) * 2 + ic % 2;
          std::memcpy(half + at * sizeof(ggml_bf16_t), &rounded[v], sizeof(ggml_bf16_t));
        }
      }
    }
  }

  void prepare_cpu(Pack& pack, int threads) {
    each_layer([&](Layer& l) {
      pack.load(l);
      if (l.winograd()) pack_winograd(l, kernels->step);
      else pack_direct(l);
      std::vector<float>().swap(l.weights);  // `= {}` would keep the memory
    });
    head_packed = vc::cpu::pack_b(pack.head().data(), kStatistics, kEmbedding, kStatistics, true);
    head_bias = pack.head_bias();
    vc::platform::PoolOptions options;
    options.n_threads = threads;
    // One request's kernels leave a core to the HTTP threads: when one wakes on a core a kernel thread holds, that
    // layer waits out a time slice (p95 for 2 s of audio was 30-50 ms on 8 of 8 cores, 14 ms on 7). Several
    // requests share all the cores.
    lanes = threads > 4 ? threads - 1 : threads;
    options.pin_caller = false;
    pool = std::make_unique<vc::platform::ThreadPool>(options);
  }

  void prepare_ggml(Pack& pack, int threads) {
    const ggml_type type = pack.type;
    // Neither ggml's HIP backend nor Metal has a BF16 convolution, so a BF16 pack is held in F16 there, whose mantissa
    // is wider.
    const char* registry = ggml_backend_reg_name(ggml_backend_dev_backend_reg(ggml_backend_get_device(backend)));
    const bool hip = !std::strcmp(registry, "ROCm"), metal = !std::strcmp(registry, "MTL");
    const ggml_type held = (hip || metal) && type == GGML_TYPE_BF16 ? GGML_TYPE_F16 : type;
    if (hip) {
      // On one core the front end of 30 s of audio is as long as a sixth of the graph on a Radeon; four share it.
      vc::platform::PoolOptions options;
      options.n_threads = std::min(threads, 4);
      options.pin_caller = false;
      front = std::make_unique<vc::platform::ThreadPool>(options);
    }
    weights_context = ggml_init({ggml_tensor_overhead() * 128, nullptr, true});
    each_layer([&](Layer& l) {
      l.w = ggml_new_tensor_4d(weights_context, held, l.k, l.k, l.in, l.out);
      l.b = ggml_new_tensor_4d(weights_context, GGML_TYPE_F32, 1, 1, l.out, 1);
    });
    head_w = ggml_new_tensor_2d(weights_context, held, kStatistics, kEmbedding);
    head_b = ggml_new_tensor_1d(weights_context, GGML_TYPE_F32, kEmbedding);
    weights_buffer = ggml_backend_alloc_ctx_tensors(weights_context, backend);
    if (!weights_buffer) throw std::bad_alloc();
    ggml_backend_buffer_set_usage(weights_buffer, GGML_BACKEND_BUFFER_USAGE_WEIGHTS);
    if (held == GGML_TYPE_BF16) {  // a ggml without the package patch, or a GPU older than Ampere, aborts otherwise
      ggml_tensor* map = ggml_new_tensor_4d(weights_context, GGML_TYPE_F32, 8, 8, 1, 1);
      if (!ggml_backend_supports_op(backend, ggml_conv_2d_direct(weights_context, stem.w, map, 1, 1, 1, 1, 1, 1))) {
        fail("this ggml backend has no BF16 convolution");
      }
    }
    const auto upload = [&](ggml_tensor* t, const std::vector<float>& data) {
      const int64_t n = ggml_nelements(t);
      std::vector<uint16_t> half(t->type == GGML_TYPE_F32 ? 0 : n);
      if (t->type == GGML_TYPE_F16) ggml_fp32_to_fp16_row(data.data(), reinterpret_cast<ggml_fp16_t*>(half.data()), n);
      if (t->type == GGML_TYPE_BF16) ggml_fp32_to_bf16_row(data.data(), reinterpret_cast<ggml_bf16_t*>(half.data()), n);
      ggml_backend_tensor_set(t, half.empty() ? static_cast<const void*>(data.data()) : half.data(), 0, ggml_nbytes(t));
    };
    each_layer([&](Layer& l) {
      pack.load(l);
      upload(l.w, l.weights);
      upload(l.b, l.bias);
      std::vector<float>().swap(l.weights);  // it is on the device now; `= {}` would keep the memory
    });
    const std::vector<float> head_values = pack.head();
    head_bias = pack.head_bias();
    head_packed = vc::cpu::pack_b(head_values.data(), kStatistics, kEmbedding, kStatistics, true);
    upload(head_w, head_values);
    upload(head_b, head_bias);
    ggml_backend_synchronize(backend);
    allocator = ggml_gallocr_new(ggml_backend_get_default_buffer_type(backend));
  }

  void conv(const Layer& l, const Map& x, const Map& y, const Map* residual, bool relu, float* patches) {
    const Conv c{l.in, l.out, l.k, l.stride, l.packed.get(), l.bias.data()};
    if (!l.winograd()) {
      pool->parallel_for(static_cast<int64_t>(y.blocks) * y.h, [&](int64_t task, int) {
        const int row = static_cast<int>(task % y.h);
        kernels->conv(c, x, y, residual, relu, static_cast<int>(task / y.h), row, row + 1);
      }, lanes);
      return;
    }
    const int rows = (y.h + 1) / 2, chunks = ((y.w + 1) / 2 + kernels->tiles - 1) / kernels->tiles;
    // A short recording has few rows and chunks: split the output blocks too (each part transforms its input again).
    const int groups = std::clamp((2 * lanes + rows * chunks - 1) / (rows * chunks), 1, y.blocks);
    pool->parallel_for(static_cast<int64_t>(rows) * chunks * groups, [&](int64_t task, int lane) {
      const int group = static_cast<int>(task % groups);
      kernels->winograd(c, x, y, residual, relu, group * y.blocks / groups, (group + 1) * y.blocks / groups,
                        static_cast<int>(task / groups / chunks), static_cast<int>(task / groups % chunks),
                        patches + static_cast<size_t>(lane) * kScratch);
    }, lanes);
  }

  // Runs the convolutions on one recording and hands `use` the last feature map, which lives until it returns.
  template <class F>
  void with_frames(const float* feats, int frames, F&& use) {
    const Admission admitted(admission, frames);
    std::unique_ptr<Scratch> s;
    {
      std::lock_guard lock(scratch_mutex);
      if (!scratch.empty()) {
        s = std::move(scratch.back());
        scratch.pop_back();
        kept_floats -= s->size;
      }
    }
    if (!s) s = std::make_unique<Scratch>();
    s->reserve(frames);
    if (!s->patches) s->patches = vc::cpu::alloc_floats(static_cast<size_t>(lanes) * kScratch);
    float* patches = s->patches.get();
    const vc::platform::ThreadPool::RequestScope scope(*pool);

    const Map input = s->map(3, 1, kMels, frames);  // one channel: lane 0 of each position
    std::fill_n(input.data, input.floats(), 0.f);
    for (int m = 0; m < kMels; ++m) {
      float* row = input.at(0, m, 0);
      for (int t = 0; t < frames; ++t) row[t * kBlock] = feats[static_cast<size_t>(t) * kMels + m];
    }
    int x_at = 0, y_at = 1;
    Map x = s->map(x_at, stem.out / kBlock, kMels, frames);
    conv(stem, input, x, nullptr, true, patches);
    for (const auto& block : blocks) {
      const int h = (x.h - 1) / block.first.stride + 1, w = (x.w - 1) / block.first.stride + 1;
      const Map middle = s->map(2, block.first.out / kBlock, h, w);
      conv(block.first, x, middle, nullptr, true, patches);
      Map residual = x;
      if (block.shortcut) {
        residual = s->map(3, block.shortcut->out / kBlock, h, w);
        conv(*block.shortcut, x, residual, nullptr, false, patches);
      }
      const Map y = s->map(y_at, block.second.out / kBlock, h, w);
      conv(block.second, middle, y, &residual, true, patches);
      x = y;
      std::swap(x_at, y_at);
    }

    use(x);

    std::lock_guard lock(scratch_mutex);
    if (kept_floats + s->size <= kKeptFloats) {
      kept_floats += s->size;
      scratch.push_back(std::move(s));
    }
  }

  // With a ggml backend the frames come back to the host, and so does this one small layer: in F32, as the pack's
  // F16 and BF16 head weights widened.
  std::vector<float> project_host(const float* statistics, int count) const { return project_cpu(statistics, count); }

  std::vector<float> project_cpu(const float* statistics, int count) const {
    std::vector<float> out(static_cast<size_t>(kEmbedding) * count);
    vc::cpu::Epilogue epilogue;
    epilogue.bias = head_bias.data();
    vc::cpu::gemm(statistics, kStatistics, head_packed, out.data(), kEmbedding, count, epilogue, nullptr);
    return out;
  }

  std::vector<float> embed_cpu(const std::vector<float>& feats, int frames) {
    std::vector<float> statistics(kStatistics);
    with_frames(feats.data(), frames, [&](const Map& x) {
      kernels->statistics(x, statistics.data(), statistics.data() + kStatistics / 2);
    });
    return project_cpu(statistics.data(), 1);
  }

  std::vector<float> frames_cpu(const std::vector<float>& feats, int frames, int count, int* length) {
    std::vector<float> out;
    for (int w = 0; w < count; ++w) {
      with_frames(feats.data() + static_cast<size_t>(w) * frames * kMels, frames, [&](const Map& x) {
        *length = x.w;
        out.resize(static_cast<size_t>(count) * kChannels * x.w);
        float* to = out.data() + static_cast<size_t>(w) * kChannels * x.w;
        for (int c = 0; c < x.blocks * kBlock; ++c) {
          for (int h = 0; h < x.h; ++h) {
            for (int t = 0; t < x.w; ++t) *to++ = x.at(c / kBlock, h, t)[c % kBlock];
          }
        }
      });
    }
    return out;
  }

  // count recordings as one graph. With `length` the result is the frames before pooling, else the embeddings.
  std::vector<float> embed_ggml(const std::vector<float>& feats, int frames, int count, int* length = nullptr) {
    const std::lock_guard lock(graph_mutex);
    constexpr size_t kNodes = 512;
    static thread_local std::vector<uint8_t> arena(ggml_tensor_overhead() * kNodes +
                                                   ggml_graph_overhead_custom(kNodes, false));
    std::unique_ptr<ggml_context, void (*)(ggml_context*)> context(ggml_init({arena.size(), arena.data(), true}),
                                                                   ggml_free);
    ggml_context* c = context.get();

    ggml_tensor* input = ggml_new_tensor_4d(c, GGML_TYPE_F32, frames, kMels, 1, count);
    ggml_set_input(input);
    const auto apply = [&](const Layer& l, ggml_tensor* x) {
      const int pad = l.k / 2;
      ggml_tensor* y = ggml_conv_2d_direct(c, l.w, x, l.stride, l.stride, pad, pad, 1, 1);
      // F32 packs multiply in F32, as the publisher computes: CUDA otherwise multiplies in FP16. Read by
      // tools/ggml_cuda_conv2d_f32.patch, which the CUDA packages apply; it also adds the convolution for BF16 packs.
      // shortcut: a ggml built without the patch, and the ROCm backend, ignore this and run FP16 (same EER, cosine
      // 0.999998).
      y->op_params[7] = GGML_PREC_F32;
      return ggml_add(c, y, l.b);
    };
    ggml_tensor* x = ggml_relu(c, apply(stem, input));
    for (const auto& block : blocks) {
      ggml_tensor* middle = ggml_relu(c, apply(block.first, x));
      ggml_tensor* residual = block.shortcut ? apply(*block.shortcut, x) : x;
      x = ggml_relu(c, ggml_add(c, apply(block.second, middle), residual));
    }
    const int64_t time = x->ne[0], values = x->ne[1] * x->ne[2];
    ggml_tensor* rows = ggml_reshape_3d(c, x, time, values, count);  // channel major, as the publisher flattens
    ggml_tensor* out = rows;
    if (length) {
      *length = static_cast<int>(time);
    } else {
      ggml_tensor* mean = ggml_mean(c, rows);
      ggml_tensor* spread = ggml_sum_rows(c, ggml_sqr(c, ggml_sub(c, rows, mean)));
      spread = ggml_sqrt(c, ggml_scale_bias(c, spread, 1.0f / static_cast<float>(time - 1), 1e-7f));
      ggml_tensor* statistics = ggml_reshape_2d(c, ggml_concat(c, mean, spread, 1), kStatistics, count);
      out = ggml_add(c, ggml_mul_mat(c, head_w, statistics), head_b);
    }
    ggml_set_output(out);

    ggml_cgraph* graph = ggml_new_graph_custom(c, kNodes, false);
    ggml_build_forward_expand(graph, out);
    if (!ggml_gallocr_alloc_graph(allocator, graph)) {
      // A failed reserve keeps the graph's shape without a buffer, and the next run would use it: start over.
      ggml_gallocr_free(allocator);
      allocator = ggml_gallocr_new(ggml_backend_get_default_buffer_type(backend));
      throw std::runtime_error("cannot allocate the WeSpeaker graph");
    }
    std::vector<float> mels(static_cast<size_t>(frames) * kMels * count);
    for (int w = 0; w < count; ++w) {
      const size_t first = static_cast<size_t>(w) * frames * kMels;
      for (int m = 0; m < kMels; ++m) {
        for (int t = 0; t < frames; ++t) {
          mels[first + static_cast<size_t>(m) * frames + t] = feats[first + static_cast<size_t>(t) * kMels + m];
        }
      }
    }
    ggml_backend_tensor_set(input, mels.data(), 0, ggml_nbytes(input));
    if (ggml_backend_graph_compute(backend, graph) != GGML_STATUS_SUCCESS) {
      throw std::runtime_error("WeSpeaker graph compute failed");
    }
    std::vector<float> result(static_cast<size_t>(ggml_nelements(out)));
    ggml_backend_tensor_get(out, result.data(), 0, result.size() * sizeof(float));
    return result;
  }
};

bool supports(ggml_backend_t backend) {
  std::unique_ptr<ggml_context, void (*)(ggml_context*)> c(ggml_init({ggml_tensor_overhead() * 2, nullptr, true}),
                                                           ggml_free);
  return ggml_backend_supports_op(backend, ggml_mean(c.get(), ggml_new_tensor_2d(c.get(), GGML_TYPE_F32, 8, 8)));
}

Model::Model(const std::filesystem::path& pack, ggml_backend_t backend, int threads, const char* architecture)
    : net_(std::make_unique<Net>()) {
  net_->backend = backend;  // owned from here on
  if (backend && !supports(backend) && cpu_kernels()) {
    std::fprintf(stderr, "WeSpeaker: this GPU cannot average rows (a virtual machine's Metal device); using the CPU\n");
    ggml_backend_free(backend);
    net_->backend = nullptr;
  }
  net_->shape();
  Pack file(pack, architecture);
  if (net_->backend) {
    net_->prepare_ggml(file, threads);
  } else {
    net_->kernels = cpu_kernels(file.type == GGML_TYPE_BF16);
    if (!net_->kernels) throw std::runtime_error("WeSpeaker has no CPU kernel for this processor");
    net_->prepare_cpu(file, threads);
  }
}

Model::~Model() = default;

std::vector<float> Model::features(const std::vector<float>& pcm, bool subtract_mean) {
  if (!net_->front) return fbank(pcm, nullptr, subtract_mean);
  const vc::platform::ThreadPool::RequestScope scope(*net_->front);
  return fbank(pcm, net_->front.get(), subtract_mean);
}

// Batched graphs were measured on CUDA alone: on ROCm, which has a front-end pool, recordings go one at a time.
bool Model::batches() const { return net_->backend != nullptr && !net_->front; }

std::vector<float> Model::embed(const std::vector<float>& feats, int count) {
  if (count < 1 || (count > 1 && !net_->backend)) throw std::invalid_argument("WeSpeaker batches need a ggml backend");
  const int frames = static_cast<int>(feats.size() / kMels / count);
  if (frames < kMinFrames || feats.size() % (static_cast<size_t>(kMels) * count)) {
    throw std::invalid_argument("WeSpeaker needs at least 9 frames");
  }
  return net_->backend ? net_->embed_ggml(feats, frames, count) : net_->embed_cpu(feats, frames);
}

std::vector<float> Model::frames(const std::vector<float>& feats, int count, int* length) {
  if (count < 1) throw std::invalid_argument("WeSpeaker needs a recording");
  const int frames = static_cast<int>(feats.size() / kMels / count);
  if (frames < kMinFrames || feats.size() % (static_cast<size_t>(kMels) * count)) {
    throw std::invalid_argument("WeSpeaker needs at least 9 frames");
  }
  return net_->backend ? net_->embed_ggml(feats, frames, count, length) : net_->frames_cpu(feats, frames, count, length);
}

std::vector<float> Model::project(const std::vector<float>& statistics, int count) {
  if (count < 0 || statistics.size() != static_cast<size_t>(kStatistics) * count) {
    throw std::invalid_argument("WeSpeaker statistics have the wrong size");
  }
  if (!count) return {};
  return net_->backend ? net_->project_host(statistics.data(), count) : net_->project_cpu(statistics.data(), count);
}

}  // namespace mm_wespeaker

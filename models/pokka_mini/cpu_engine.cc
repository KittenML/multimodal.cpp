#include "cpu_engine.h"

#include "cpu_kernels.h"
#include "graph_weights.h"

#include <ggml-backend.h>
#include <ggml.h>
#include <vc/platform/cpu_features.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <cstring>
#include <mutex>
#include <string>
#include <thread>

#if defined(_MSC_VER)
#include <intrin.h>
#endif

namespace mm_pokka {
namespace {

constexpr int kLayers = LmCache::kLayers;
constexpr int kWidth = 640;
constexpr int kVocabulary = 12160;
constexpr int kHead = 64;
constexpr int kHeads = 10;
constexpr int kKvWidth = 128;
constexpr int kFfn = 1920;
constexpr int kFlow = 768;
constexpr int kFlowLayers = 6;
constexpr int kBlocks = 10;
constexpr int kSpectrum = 962;
constexpr std::array kRight{1, 1, 1, 1, 1, 1, 0, 0, 0, 0};

bool supported_cpu() {
#if defined(__x86_64__) || defined(_M_X64)
  // Not __builtin_cpu_supports: on Windows it needs a runtime that lld-link is not given.
  const auto& cpu = vc::platform::cpu_features();
  return cpu.avx2 && cpu.fma;
#else
  return true;
#endif
}

inline void relax() {
#if defined(__x86_64__)
  __builtin_ia32_pause();
#elif defined(_M_X64)
  _mm_pause();
#elif defined(__aarch64__)
  __asm__ __volatile__("yield");
#endif
}

// Threads that share the chunks of one loop. A worker spins for the next loop for a short while and then sleeps;
// the caller takes chunks too and waits only for chunks that a worker holds, never for a sleeping worker.
class Pool {
 public:
  explicit Pool(int threads) {
    for (int i = 1; i < threads; ++i) workers_.emplace_back([this] { work(); });
  }

  ~Pool() {
    {
      std::lock_guard lock(mutex_);
      stop_ = true;
    }
    wake_.notify_all();
    for (auto& worker : workers_) worker.join();
  }

  int size() const { return static_cast<int>(workers_.size()) + 1; }

  // body(first, last) over [0, count) in pieces of `grain`.
  template <class F>
  void run(int count, int grain, const F& body) {
    const int chunks = (count + grain - 1) / grain;
    if (chunks <= 1 || workers_.empty()) {
      body(0, count);
      return;
    }
    call_ = [](const void* context, int first, int last) { (*static_cast<const F*>(context))(first, last); };
    context_ = &body;
    count_ = count;
    grain_ = grain;
    done_.store(0, std::memory_order_relaxed);
    const uint64_t epoch = (ticket_.load(std::memory_order_relaxed) >> 32) + 1;
    {
      std::lock_guard lock(mutex_);  // pairs with the check a worker makes before it sleeps
      ticket_.store(epoch << 32 | static_cast<uint64_t>(chunks) << 16, std::memory_order_release);
    }
    if (sleeping_.load(std::memory_order_acquire)) wake_.notify_all();
    take(epoch);
    for (int spins = 0; done_.load(std::memory_order_acquire) != chunks; ++spins) {
      if (spins < 20000) relax();
      else std::this_thread::yield();
    }
  }

 private:
  // The ticket holds the epoch, the chunk count and the next chunk, so a late worker cannot take a newer loop's
  // chunk with an older loop's body: the exchange fails once the epoch moves.
  void take(uint64_t epoch) {
    for (uint64_t ticket = ticket_.load(std::memory_order_acquire);;) {
      const int next = static_cast<int>(ticket & 0xffff), chunks = static_cast<int>(ticket >> 16 & 0xffff);
      if (ticket >> 32 != epoch || next >= chunks) return;
      if (!ticket_.compare_exchange_weak(ticket, ticket + 1, std::memory_order_acq_rel, std::memory_order_acquire))
        continue;
      call_(context_, next * grain_, std::min(count_, (next + 1) * grain_));
      done_.fetch_add(1, std::memory_order_release);
      ticket = ticket_.load(std::memory_order_acquire);
    }
  }

  void work() {
    uint64_t seen = 0;
    for (;;) {
      const auto start = std::chrono::steady_clock::now();
      int spins = 0;
      while ((ticket_.load(std::memory_order_acquire) >> 32) == seen && !stop_.load(std::memory_order_relaxed)) {
        relax();
        if (++spins % 256 == 0 && std::chrono::steady_clock::now() - start > std::chrono::microseconds(200)) {
          std::unique_lock lock(mutex_);
          sleeping_.fetch_add(1, std::memory_order_release);
          wake_.wait(lock, [&] { return stop_ || (ticket_.load(std::memory_order_acquire) >> 32) != seen; });
          sleeping_.fetch_sub(1, std::memory_order_release);
        }
      }
      if (stop_) return;
      seen = ticket_.load(std::memory_order_acquire) >> 32;
      take(seen);
    }
  }

  std::vector<std::thread> workers_;
  std::mutex mutex_;
  std::condition_variable wake_;
  std::atomic<uint64_t> ticket_{0};
  std::atomic<int> done_{0};
  std::atomic<int> sleeping_{0};
  std::atomic<bool> stop_{false};
  void (*call_)(const void*, int, int) = nullptr;
  const void* context_ = nullptr;
  int count_ = 0;
  int grain_ = 1;
};

struct Linear {
  cpu::Matrix w;
  const float* bias = nullptr;
};

struct Norm {
  const float* scale = nullptr;
  const float* bias = nullptr;
};

}  // namespace

struct CpuEngine::Data {
  Data(ggml_context* context, int threads) : weights(context), k(*cpu::kernels()), pool(threads) {}

  ggml_context* weights;
  const cpu::Kernels& k;
  Pool pool;

  struct Block {
    Linear qgkv, out, up, down;
    const float *norm1, *norm1_post, *norm2, *norm2_post, *q_norm, *k_norm;
    std::array<float, 2> mix{};
  };
  struct Flow {
    Linear mods, in, out;
    Norm norm;
  };
  struct ConvNext {
    const float *kernel, *bias, *gamma;
    Norm norm;
    Linear up, down;
  };
  const float* start = nullptr;
  cpu::Matrix speaker;
  const ggml_tensor* embedding = nullptr;
  std::array<Block, kLayers> blocks;
  std::array<Flow, kFlowLayers> flow;
  std::array<ConvNext, kBlocks> convnext;
  Linear input, eos, flow_input, flow_cond, final_mods, final_linear, pre, up_proj, head;
  Norm pre_norm, up_norm, final_norm;
  const float* out_norm = nullptr;
  std::vector<float> time;

  // Cache rows of [kv head 0, kv head 1] per layer.
  std::array<std::vector<float>, kLayers> keys, values;

  // The rope angle of component pair i at position p is p * 10000^(-2i / 64).
  std::array<float, kHead / 2> inverse_period{};

  const float* floats(const std::string& name, int64_t n0, int64_t n1 = 1, int64_t n2 = 1) {
    return static_cast<const float*>(detail::tensor(weights, name, n0, n1, n2)->data);
  }

  Linear matrix(const std::string& name, int in, int out, const char* bias = nullptr) {
    const auto* w = detail::projection_weights(weights, name, in, out);
    Linear result;
    result.w = {w->type == GGML_TYPE_F32 ? cpu::Matrix::kF32 : w->type == GGML_TYPE_F16 ? cpu::Matrix::kF16 : cpu::Matrix::kQ8,
                in, out, static_cast<const uint8_t*>(w->data), w->nb[1]};
    if (bias) result.bias = floats(bias, out);
    return result;
  }

  Linear biased(const std::string& name, int in, int out) {
    return matrix(name + ".weight", in, out, (name + ".bias").c_str());
  }

  Norm affine(const std::string& name, int width) {
    return {floats(name + ".weight", width), floats(name + ".bias", width)};
  }

  void bind() {
    input = matrix("lm.input_linear.weight", CpuEngine::kLatent, kWidth);
    eos = matrix("lm.out_eos.weight", kWidth, 1, "lm.out_eos.bias");
    out_norm = floats("lm.out_norm.weight", kWidth);
    start = floats("lm.bos_before_voice", kWidth);
    speaker = {cpu::Matrix::kF32, CpuEngine::kLatent, kWidth,
               reinterpret_cast<const uint8_t*>(floats("lm.speaker_proj_weight", CpuEngine::kLatent, kWidth)),
               CpuEngine::kLatent * sizeof(float)};
    embedding = detail::projection_weights(weights, "lm.conditioner.embed.weight", kWidth, kVocabulary + 1);
    for (int i = 0; i < kLayers; ++i) {
      const auto name = "lm.block." + std::to_string(i);
      const auto attention = name + ".self_attn";
      auto& b = blocks[i];
      b.qgkv = matrix(attention + ".in_proj.weight", kWidth, 2 * (kWidth + kKvWidth));
      b.out = matrix(attention + ".out_proj.weight", kWidth, kWidth);
      b.up = matrix(name + ".linear1.weight", kWidth, 2 * kFfn);
      b.down = matrix(name + ".linear2.weight", kFfn, kWidth);
      b.norm1 = floats(name + ".norm1.weight", kWidth);
      b.norm1_post = floats(name + ".norm1_post.weight", kWidth);
      b.norm2 = floats(name + ".norm2.weight", kWidth);
      b.norm2_post = floats(name + ".norm2_post.weight", kWidth);
      b.q_norm = floats(attention + ".q_norm.weight", kHead);
      b.k_norm = floats(attention + ".k_norm.weight", kHead);
      if (i) {
        const float* logit = floats(attention + ".v_res_logit", 1, 2);
        for (int h = 0; h < 2; ++h) b.mix[h] = 1.0f / (1.0f + std::exp(-logit[h]));
      }
    }
    flow_input = biased("flow.input_proj", CpuEngine::kLatent, kFlow);
    flow_cond = biased("flow.cond_embed", kWidth, kFlow);
    for (int i = 0; i < kFlowLayers; ++i) {
      const auto name = "flow.res_blocks." + std::to_string(i);
      flow[i] = {biased(name + ".adaLN_modulation.1", kFlow, 3 * kFlow), biased(name + ".mlp.0", kFlow, kFlow),
                 biased(name + ".mlp.2", kFlow, kFlow), affine(name + ".in_ln", kFlow)};
    }
    final_mods = biased("flow.final_layer.adaLN_modulation.1", kFlow, 2 * kFlow);
    final_linear = biased("flow.final_layer.linear", kFlow, CpuEngine::kLatent);

    // The pre convolution is a matrix over [3 taps x 32 channels], channel major.
    const auto* kernel = detail::tensor(weights, "vocos.pre_conv.conv.weight", 3, CpuEngine::kLatent, kWidth);
    pre.w = {cpu::Matrix::kF32, 3 * CpuEngine::kLatent, kWidth, static_cast<const uint8_t*>(kernel->data),
             3 * CpuEngine::kLatent * sizeof(float)};
    pre.bias = floats("vocos.pre_conv.conv.bias", kWidth);
    pre_norm = affine("vocos.pre_norm", kWidth);
    up_proj = biased("vocos.up_proj", kWidth, kWidth * 8);
    up_norm = affine("vocos.up_norm", kWidth);
    for (int i = 0; i < kBlocks; ++i) {
      const auto name = "vocos.blocks." + std::to_string(i);
      convnext[i] = {floats(name + ".dwconv.conv.weight", 7, 1, kWidth), floats(name + ".dwconv.conv.bias", kWidth),
                     floats(name + ".gamma", kWidth), affine(name + ".norm", kWidth),
                     biased(name + ".pwconv1", kWidth, 3 * kWidth), biased(name + ".pwconv2", 3 * kWidth, kWidth)};
    }
    final_norm = affine("vocos.final_norm", kWidth);
    head = biased("vocos.head", kWidth, kSpectrum);
    for (int i = 0; i < kHead / 2; ++i) inverse_period[i] = 1.0f / std::pow(10000.0f, 2.0f * i / kHead);
  }

  // y = W x + bias for one vector, split over the pool.
  void apply(const Linear& linear, const float* x, float* y) {
    alignas(32) int8_t q[kFfn];
    float scales[kFfn / 32];
    const auto& w = linear.w;
    if (w.type == cpu::Matrix::kQ8) k.quantize(x, w.in, q, scales);
    const auto piece = [&](int first, int last) {
      k.project(w, x, 0, 1, q, scales, y, 0, first, last);
      if (linear.bias)
        for (int i = first; i < last; ++i) y[i] += linear.bias[i];
    };
    if (static_cast<int64_t>(w.in) * w.out < 60000) piece(0, w.out);
    else pool.run(w.out, std::max(8, w.out / (pool.size() * 4) / 8 * 8), piece);
  }

  // The same over `frames` rows of x; `then(frame, first, last)` finishes each piece of the output.
  template <class F>
  void apply_rows(const Linear& linear, const float* x, int frames, float* y, const F& then) {
    const auto& w = linear.w;
    std::vector<int8_t> q;
    std::vector<float> scales;
    if (w.type == cpu::Matrix::kQ8) {
      q.resize(static_cast<std::size_t>(frames) * w.in);
      scales.resize(static_cast<std::size_t>(frames) * w.in / 32);
      for (int t = 0; t < frames; ++t) k.quantize(x + t * w.in, w.in, q.data() + t * w.in, scales.data() + t * w.in / 32);
    }
    const bool whole = k.blas_frames && frames >= k.blas_frames && w.type == cpu::Matrix::kF32;
    pool.run(w.out, whole ? w.out : std::max(8, w.out / (pool.size() * 4) / 8 * 8), [&](int first, int last) {
      if (w.type == cpu::Matrix::kQ8) {
        for (int t = 0; t < frames; ++t)
          k.project(w, nullptr, 0, 1, q.data() + t * w.in, scales.data() + t * w.in / 32, y + t * w.out, 0, first, last);
      } else {
        k.project(w, x, w.in, frames, nullptr, nullptr, y, w.out, first, last);
      }
      for (int t = 0; t < frames; ++t) {
        float* row = y + t * w.out;
        if (linear.bias)
          for (int i = first; i < last; ++i) row[i] += linear.bias[i];
        then(t, first, last);
      }
    });
  }

  // Pokka rotates adjacent components, over the full head width.
  static void rotate(float* head, const float* cosine, const float* sine) {
    for (int i = 0; i < kHead / 2; ++i) {
      const float a = head[2 * i], b = head[2 * i + 1];
      head[2 * i] = a * cosine[i] - b * sine[i];
      head[2 * i + 1] = a * sine[i] + b * cosine[i];
    }
  }

  void transformer(int position, float* x) {
    float cosine[kHead / 2], sine[kHead / 2];
    angles(position, cosine, sine);
    float h[kWidth], qgkv[2 * (kWidth + kKvWidth)], q[kWidth], attended[kWidth], gate[kWidth], out[kWidth];
    float first[kKvWidth];
    std::vector<float>& expanded = scratch;
    expanded.resize(3 * kFfn);
    float* up = expanded.data();
    float* active = up + 2 * kFfn;
    for (int layer = 0; layer < kLayers; ++layer) {
      const auto& b = blocks[layer];
      k.norm(x, b.norm1, nullptr, h, kWidth, false);
      apply(b.qgkv, h, qgkv);

      float* key = keys[layer].data() + static_cast<std::size_t>(position) * kKvWidth;
      float* value = values[layer].data() + static_cast<std::size_t>(position) * kKvWidth;
      for (int head = 0; head < 2; ++head) {
        k.norm(qgkv + 2 * kWidth + head * kHead, b.k_norm, nullptr, key + head * kHead, kHead, false);
        rotate(key + head * kHead, cosine, sine);
      }
      const float* v = qgkv + 2 * kWidth + kKvWidth;
      if (layer == 0) {
        std::memcpy(first, v, sizeof(first));
        std::memcpy(value, v, sizeof(first));
      } else {
        for (int i = 0; i < kKvWidth; ++i) value[i] = v[i] * (1.0f - b.mix[i / kHead]) + first[i] * b.mix[i / kHead];
      }

      // Heads 0-4 read key-value head 0 and heads 5-9 head 1.
      const auto head_piece = [&](int from, int to) {
        for (int head = from; head < to; ++head) {
          float* query = q + head * kHead;
          k.norm(qgkv + head * kHead, b.q_norm, nullptr, query, kHead, false);
          rotate(query, cosine, sine);
          const int kv = head / (kHeads / 2);
          k.attend(query, keys[layer].data() + kv * kHead, values[layer].data() + kv * kHead, position + 1, kKvWidth,
                   attended + head * kHead);
        }
      };
      if (position < 192) head_piece(0, kHeads);
      else pool.run(kHeads, 2, head_piece);

      std::memcpy(gate, qgkv + kWidth, sizeof(gate));
      k.sigmoid(gate, kWidth);
      for (int i = 0; i < kWidth; ++i) attended[i] *= gate[i];
      apply(b.out, attended, out);
      k.norm(out, b.norm1_post, nullptr, out, kWidth, false);
      for (int i = 0; i < kWidth; ++i) x[i] += out[i];

      k.norm(x, b.norm2, nullptr, h, kWidth, false);
      apply(b.up, h, up);
      std::memcpy(active, up, kFfn * sizeof(float));
      k.silu(active, kFfn);
      for (int i = 0; i < kFfn; ++i) active[i] *= up[kFfn + i];
      apply(b.down, active, out);
      k.norm(out, b.norm2_post, nullptr, out, kWidth, false);
      for (int i = 0; i < kWidth; ++i) x[i] += out[i];
    }
  }

  // One row of the embedding table. The publisher's loader rounds a float32 table to float16.
  void embed(int32_t token, float* out) const {
    const auto* row = static_cast<const uint8_t*>(embedding->data) + static_cast<std::size_t>(token) * embedding->nb[1];
    if (embedding->type == GGML_TYPE_F16) {
      ggml_fp16_to_fp32_row(reinterpret_cast<const ggml_fp16_t*>(row), out, kWidth);
    } else {
      ggml_fp16_t rounded[kWidth];
      ggml_fp32_to_fp16_row(reinterpret_cast<const float*>(row), rounded, kWidth);
      ggml_fp16_to_fp32_row(rounded, out, kWidth);
    }
  }

  // The prefill: every prefix row attends to all of them. The last layer only fills its cache.
  void prefix(int frames, std::vector<float>& x) {
    constexpr int kIn = 2 * (kWidth + kKvWidth);
    const auto rows = static_cast<std::size_t>(frames);
    std::vector<float> h(rows * kWidth), qgkv(rows * kIn), attended(rows * kWidth), out(rows * kWidth),
        up(rows * 2 * kFfn), active(rows * kFfn), q(rows * kWidth), first(rows * kKvWidth);
    const auto none = [](int, int, int) {};
    for (int layer = 0; layer < kLayers; ++layer) {
      const auto& b = blocks[layer];
      for (int t = 0; t < frames; ++t) k.norm(&x[t * kWidth], b.norm1, nullptr, &h[t * kWidth], kWidth, false);
      apply_rows(b.qgkv, h.data(), frames, qgkv.data(), none);
      const bool last = layer + 1 == kLayers;
      for (int t = 0; t < frames; ++t) {
        float cosine[kHead / 2], sine[kHead / 2];
        angles(t, cosine, sine);
        const float* row = &qgkv[t * kIn];
        float* key = &keys[layer][static_cast<std::size_t>(t) * kKvWidth];
        float* value = &values[layer][static_cast<std::size_t>(t) * kKvWidth];
        for (int head = 0; head < 2; ++head) {
          k.norm(row + 2 * kWidth + head * kHead, b.k_norm, nullptr, key + head * kHead, kHead, false);
          rotate(key + head * kHead, cosine, sine);
        }
        const float* v = row + 2 * kWidth + kKvWidth;
        if (layer == 0) {
          std::memcpy(&first[t * kKvWidth], v, kKvWidth * sizeof(float));
          std::memcpy(value, v, kKvWidth * sizeof(float));
        } else {
          for (int i = 0; i < kKvWidth; ++i)
            value[i] = v[i] * (1.0f - b.mix[i / kHead]) + first[t * kKvWidth + i] * b.mix[i / kHead];
        }
        if (last) continue;
        for (int head = 0; head < kHeads; ++head) {
          float* query = &q[t * kWidth + head * kHead];
          k.norm(row + head * kHead, b.q_norm, nullptr, query, kHead, false);
          rotate(query, cosine, sine);
        }
      }
      if (last) break;
      pool.run(frames, 2, [&](int from, int to) {
        for (int t = from; t < to; ++t) {
          for (int head = 0; head < kHeads; ++head) {
            const int kv = head / (kHeads / 2);
            k.attend(&q[t * kWidth + head * kHead], keys[layer].data() + kv * kHead, values[layer].data() + kv * kHead,
                     frames, kKvWidth, &attended[t * kWidth + head * kHead]);
          }
          float gate[kWidth];
          std::memcpy(gate, &qgkv[t * kIn + kWidth], sizeof(gate));
          k.sigmoid(gate, kWidth);
          for (int i = 0; i < kWidth; ++i) attended[t * kWidth + i] *= gate[i];
        }
      });
      apply_rows(b.out, attended.data(), frames, out.data(), none);
      for (int t = 0; t < frames; ++t) {
        float* row = &out[t * kWidth];
        k.norm(row, b.norm1_post, nullptr, row, kWidth, false);
        for (int i = 0; i < kWidth; ++i) x[t * kWidth + i] += row[i];
        k.norm(&x[t * kWidth], b.norm2, nullptr, &h[t * kWidth], kWidth, false);
      }
      apply_rows(b.up, h.data(), frames, up.data(), none);
      for (int t = 0; t < frames; ++t) {
        float* a = &active[t * kFfn];
        std::memcpy(a, &up[t * 2 * kFfn], kFfn * sizeof(float));
        k.silu(a, kFfn);
        for (int i = 0; i < kFfn; ++i) a[i] *= up[t * 2 * kFfn + kFfn + i];
      }
      apply_rows(b.down, active.data(), frames, out.data(), none);
      for (int t = 0; t < frames; ++t) {
        float* row = &out[t * kWidth];
        k.norm(row, b.norm2_post, nullptr, row, kWidth, false);
        for (int i = 0; i < kWidth; ++i) x[t * kWidth + i] += row[i];
      }
    }
  }

  void angles(int position, float* cosine, float* sine) const {
    for (int i = 0; i < kHead / 2; ++i) {
      const float angle = static_cast<float>(position) * inverse_period[i];
      cosine[i] = std::cos(angle);
      sine[i] = std::sin(angle);
    }
  }

  // x * (scale + 1) + shift
  static void modulate(float* x, const float* shift, const float* scale) {
    for (int i = 0; i < kFlow; ++i) x[i] = x[i] * (scale[i] + 1.0f) + shift[i];
  }

  void flow_step(const float* conditioning, const float* noise, float* latent) {
    float h[kFlow], c[kFlow], n[kFlow], hidden[kFlow], result[kFlow], velocity[CpuEngine::kLatent];
    std::vector<float>& mods = scratch;
    mods.resize(3 * kFlow);
    apply(flow_input, noise, h);
    apply(flow_cond, conditioning, c);
    for (int i = 0; i < kFlow; ++i) c[i] += time[i];
    k.silu(c, kFlow);
    for (const auto& block : flow) {
      apply(block.mods, c, mods.data());
      k.norm(h, block.norm.scale, block.norm.bias, n, kFlow, true);
      modulate(n, mods.data(), mods.data() + kFlow);
      apply(block.in, n, hidden);
      k.silu(hidden, kFlow);
      apply(block.out, hidden, result);
      for (int i = 0; i < kFlow; ++i) h[i] += result[i] * mods[2 * kFlow + i];
    }
    apply(final_mods, c, mods.data());
    k.norm(h, ones.data(), nullptr, n, kFlow, true);
    modulate(n, mods.data(), mods.data() + kFlow);
    apply(final_linear, n, velocity);
    for (int i = 0; i < CpuEngine::kLatent; ++i) latent[i] = noise[i] + velocity[i];
  }

  // The stage's window: its history, the new rows and, when flushing, `right` rows of zeros. Keeps the last rows as
  // history; returns nothing while the window is too short to give an output row.
  static std::vector<float> window(std::vector<float>& history, const std::vector<float>& input, int width, int keep,
                                   int right, bool flush) {
    std::vector<float> result;
    if (input.empty() && !flush) return result;
    result.reserve(history.size() + input.size() + static_cast<std::size_t>(right) * width);
    result.insert(result.end(), history.begin(), history.end());
    result.insert(result.end(), input.begin(), input.end());
    if (flush) {
      result.resize(result.size() + static_cast<std::size_t>(right) * width, 0.0f);
    } else {
      const auto rows = std::min<std::size_t>(keep, result.size() / width);
      history.assign(result.end() - rows * width, result.end());
    }
    if (result.size() <= static_cast<std::size_t>(keep) * width) result.clear();
    return result;
  }

  std::vector<float> features(const std::vector<float>& padded) {
    const int frames = static_cast<int>(padded.size() / CpuEngine::kLatent) - 2;
    std::vector<float> columns(static_cast<std::size_t>(frames) * 96), convolved(static_cast<std::size_t>(frames) * kWidth);
    for (int t = 0; t < frames; ++t)
      for (int c = 0; c < CpuEngine::kLatent; ++c)
        for (int tap = 0; tap < 3; ++tap) columns[t * 96 + 3 * c + tap] = padded[(t + tap) * CpuEngine::kLatent + c];
    apply_rows(pre, columns.data(), frames, convolved.data(), [](int, int, int) {});
    for (int t = 0; t < frames; ++t)
      k.norm(&convolved[t * kWidth], pre_norm.scale, pre_norm.bias, &convolved[t * kWidth], kWidth, true);
    std::vector<float> up(static_cast<std::size_t>(frames) * kWidth * 8);
    apply_rows(up_proj, convolved.data(), frames, up.data(), [](int, int, int) {});
    for (int t = 0; t < frames * 8; ++t) k.norm(&up[t * kWidth], up_norm.scale, up_norm.bias, &up[t * kWidth], kWidth, true);
    return up;
  }

  std::vector<float> block(const ConvNext& b, const std::vector<float>& padded, int right) {
    const int frames = static_cast<int>(padded.size() / kWidth) - 6;
    std::vector<float> normed(static_cast<std::size_t>(frames) * kWidth);
    pool.run(frames, 4, [&](int first, int last) {
      for (int t = first; t < last; ++t) {
        float* out = &normed[t * kWidth];
        for (int c = 0; c < kWidth; ++c) out[c] = b.bias[c];
        for (int tap = 0; tap < 7; ++tap) {
          const float* in = &padded[(t + tap) * kWidth];
          for (int c = 0; c < kWidth; ++c) out[c] += in[c] * b.kernel[tap + 7 * c];
        }
        k.norm(out, b.norm.scale, b.norm.bias, out, kWidth, true);
      }
    });
    std::vector<float> wide(static_cast<std::size_t>(frames) * 3 * kWidth), out(static_cast<std::size_t>(frames) * kWidth);
    apply_rows(b.up, normed.data(), frames, wide.data(),
               [&](int t, int first, int last) { k.gelu(&wide[t * 3 * kWidth + first], last - first); });
    const float* residual = &padded[(6 - right) * kWidth];
    apply_rows(b.down, wide.data(), frames, out.data(), [&](int t, int first, int last) {
      for (int i = t * kWidth + first; i < t * kWidth + last; ++i) out[i] = residual[i] + out[i] * b.gamma[i % kWidth];
    });
    return out;
  }

  std::vector<float> scratch;
  std::array<float, kFlow> ones{};
};

std::unique_ptr<CpuEngine> CpuEngine::create(ggml_context* weights, int threads) {
  if (!supported_cpu() || !cpu::kernels()) return nullptr;
  const auto* first = ggml_get_first_tensor(weights);
  if (!first || !first->buffer || !ggml_backend_buffer_is_host(first->buffer)) return nullptr;
  auto data = std::make_unique<Data>(weights, std::max(1, threads));
  data->bind();
  data->ones.fill(1.0f);
  return std::unique_ptr<CpuEngine>(new CpuEngine(std::move(data)));
}

CpuEngine::CpuEngine(std::unique_ptr<Data> data) : data_(std::move(data)) {}
CpuEngine::~CpuEngine() = default;

void CpuEngine::set_time(std::span<const float> time) { data_->time.assign(time.begin(), time.end()); }

void CpuEngine::reserve(int64_t capacity) {
  const auto size = static_cast<std::size_t>(capacity) * kKvWidth;
  for (int layer = 0; layer < kLayers; ++layer)
    for (auto* rows : {&data_->keys[layer], &data_->values[layer]})
      if (rows->size() != size) std::vector<float>(size).swap(*rows);  // and give a longer text's rows back
}

float* CpuEngine::keys(int layer) { return data_->keys[layer].data(); }
float* CpuEngine::values(int layer) { return data_->values[layer].data(); }

bool CpuEngine::runs_prefill() const {
#if defined(_WIN32)
  // ggml's threads (libomp) and this engine's are two sets, and on Windows the change from one to the other after the
  // prefill costs more than ggml's faster matrix kernels save.
  return true;
#else
  // Elsewhere ggml's matrix kernels are at least as fast, and on Apple float32 goes to the BLAS.
  return data_->k.blas_frames && data_->blocks[0].qgkv.w.type == cpu::Matrix::kF32;
#endif
}

void CpuEngine::prefill(std::span<const int32_t> tokens, std::span<const float> voice) {
  auto& d = *data_;
  const int latents = static_cast<int>(voice.size() / kLatent);
  const int frames = 1 + latents + static_cast<int>(tokens.size());
  std::vector<float> x(static_cast<std::size_t>(frames) * kWidth);
  std::memcpy(x.data(), d.start, kWidth * sizeof(float));
  for (int t = 0; t < latents; ++t)
    d.k.project(d.speaker, voice.data() + t * kLatent, 0, 1, nullptr, nullptr, &x[(1 + t) * kWidth], 0, 0, kWidth);
  float* text = &x[(1 + latents) * kWidth];
  for (std::size_t i = 0; i < tokens.size(); ++i, text += kWidth) d.embed(tokens[i], text);
  d.prefix(frames, x);
}

float CpuEngine::step(int position, const float* previous, const float* noise, float* latent) {
  auto& d = *data_;
  float x[kWidth];
  d.apply(d.input, previous, x);
  d.transformer(position, x);
  d.k.norm(x, d.out_norm, nullptr, x, kWidth, false);
  float eos = 0.0f;
  d.k.project(d.eos.w, x, 0, 1, nullptr, nullptr, &eos, 0, 0, 1);
  d.flow_step(x, noise, latent);
  return eos + d.eos.bias[0];
}

void CpuEngine::reset(VocoderState& state) const {
  // Zero rows that stand before the first input: the convolution's width less one, less its look-ahead.
  state.history[0].assign((2 - 1) * kLatent, 0.0f);
  for (int i = 0; i < kBlocks; ++i) state.history[i + 1].assign(static_cast<std::size_t>(6 - kRight[i]) * kWidth, 0.0f);
}

std::vector<float> CpuEngine::vocode(VocoderState& state, std::span<const float> latents, bool flush) {
  auto& d = *data_;
  std::vector<float> input(latents.begin(), latents.end());
  auto padded = Data::window(state.history[0], input, kLatent, 2, 1, flush);
  std::vector<float> h = padded.empty() ? padded : d.features(padded);
  for (int i = 0; i < kBlocks; ++i) {
    padded = Data::window(state.history[i + 1], h, kWidth, 6, kRight[i], flush);
    if (padded.empty()) {
      h.clear();
      if (!flush) break;
      continue;
    }
    h = d.block(d.convnext[i], padded, kRight[i]);
  }
  if (h.empty()) return h;
  const int frames = static_cast<int>(h.size() / kWidth);
  for (int t = 0; t < frames; ++t)
    d.k.norm(&h[t * kWidth], d.final_norm.scale, d.final_norm.bias, &h[t * kWidth], kWidth, true);
  std::vector<float> spectrum(static_cast<std::size_t>(frames) * kSpectrum);
  d.apply_rows(d.head, h.data(), frames, spectrum.data(), [](int, int, int) {});
  return spectrum;
}

}  // namespace mm_pokka

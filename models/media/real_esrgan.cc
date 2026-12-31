#include "real_esrgan.h"

#include "ggml_cpu_backend.h"
#include "real_esrgan_ops.h"

#include <ggml-alloc.h>
#include <ggml-backend.h>
#include <ggml.h>
#include <gguf.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstring>
#include <deque>
#include <mutex>
#include <stdexcept>

namespace vc::media {
namespace {

using Context = std::unique_ptr<ggml_context, decltype(&ggml_free)>;

[[noreturn]] void broken(const std::string& path, const std::string& why) {
  throw std::runtime_error("not a Real-ESRGAN pack (" + why + "): " + path);
}

// One convolution of the network in FP32: weights [outputs][inputs][3][3] as PyTorch orders them.
struct Layer {
  int inputs = 0, outputs = 0;
  std::vector<float> weight, bias, slope;  // slope: the PReLU after it
};

struct Network {
  bool dense = true;  // RRDBNet, else SRVGGNetCompact
  int scale = 4, blocks = 23, convs = 32;
  ggml_type type = GGML_TYPE_F32;
  // RRDBNet: conv_first, blocks x 3 x 5, conv_body, conv_up1, conv_up2, conv_hr, conv_last. SRVGGNetCompact: in order.
  std::vector<Layer> layers;
};

int64_t number(const gguf_context* pack, const char* key, const std::string& path) {
  const auto at = gguf_find_key(pack, key);
  if (at < 0 || gguf_get_kv_type(pack, at) != GGUF_TYPE_UINT32) broken(path, std::string("no ") + key);
  return gguf_get_val_u32(pack, at);
}

Network load(const std::string& path) {
  ggml_context* raw = nullptr;
  const std::unique_ptr<gguf_context, decltype(&gguf_free)> pack(gguf_init_from_file(path.c_str(), {false, &raw}), &gguf_free);
  const Context tensors(raw, &ggml_free);
  if (!pack) throw std::runtime_error("cannot read " + path);
  const auto architecture = gguf_find_key(pack.get(), "general.architecture");
  if (architecture < 0 || std::string(gguf_get_val_str(pack.get(), architecture)) != "realesrgan") broken(path, "architecture");
  const auto kind = gguf_find_key(pack.get(), "realesrgan.network");
  if (kind < 0) broken(path, "no realesrgan.network");
  Network net;
  net.dense = std::string(gguf_get_val_str(pack.get(), kind)) == "rrdbnet";
  net.scale = int(number(pack.get(), "realesrgan.scale", path));
  if (net.scale != 4 && !(net.dense && net.scale == 2)) broken(path, "unsupported scale");
  if (net.dense) net.blocks = int(number(pack.get(), "realesrgan.blocks", path));
  else net.convs = int(number(pack.get(), "realesrgan.convs", path));
  if (net.blocks < 1 || net.blocks > 64 || net.convs < 1 || net.convs > 64) broken(path, "size");

  bool typed = false;
  const auto values = [&](const std::string& name, std::initializer_list<int64_t> shape) {  // shape in ggml's order
    ggml_tensor* t = ggml_get_tensor(tensors.get(), name.c_str());
    if (!t) broken(path, "no tensor " + name);
    size_t d = 0;
    for (const int64_t side : shape)
      if (t->ne[d++] != side) broken(path, "shape of " + name);
    std::vector<float> out(size_t(ggml_nelements(t)));
    if (t->type == GGML_TYPE_F32) std::memcpy(out.data(), t->data, out.size() * 4);
    else if (t->type == GGML_TYPE_F16) ggml_fp16_to_fp32_row(static_cast<const ggml_fp16_t*>(t->data), out.data(), int64_t(out.size()));
    else broken(path, "type of " + name);
    return out;
  };
  const auto layer = [&](const std::string& name, int inputs, int outputs) {
    Layer l;
    l.inputs = inputs;
    l.outputs = outputs;
    if (!typed) {
      const ggml_tensor* t = ggml_get_tensor(tensors.get(), (name + ".weight").c_str());
      if (!t) broken(path, "no tensor " + name + ".weight");
      net.type = t->type;
      typed = true;
    }
    l.weight = values(name + ".weight", {3, 3, inputs, outputs});
    l.bias = values(name + ".bias", {outputs});
    net.layers.push_back(std::move(l));
  };
  if (net.dense) {
    const int in = net.scale == 2 ? 12 : 3;
    layer("conv_first", in, 64);
    for (int b = 0; b < net.blocks; ++b)
      for (int r = 1; r <= 3; ++r)
        for (int k = 1; k <= 5; ++k)
          layer("body." + std::to_string(b) + ".rdb" + std::to_string(r) + ".conv" + std::to_string(k), 64 + 32 * (k - 1),
                k == 5 ? 64 : 32);
    layer("conv_body", 64, 64);
    layer("conv_up1", 64, 64);
    layer("conv_up2", 64, 64);
    layer("conv_hr", 64, 64);
    layer("conv_last", 64, 3);
  } else {
    for (int i = 0; i <= net.convs + 1; ++i) {
      layer("body." + std::to_string(2 * i), i == 0 ? 3 : 64, i == net.convs + 1 ? 48 : 64);
      if (i <= net.convs) net.layers.back().slope = values("body." + std::to_string(2 * i + 1) + ".weight", {64});
    }
  }
  return net;
}

int pad_to(int value, int step) { return (value + step - 1) / step * step; }

// On a CPU a run's memory grows with the pixels the network takes at once, about 1.7 KB each for x4plus: with tile 0, a
// picture of more than this many is upscaled in tiles of this side.
constexpr int64_t kWholeCpuPixels = 1 << 20;
constexpr int kCpuTile = 512;

// ------------------------------------------------------------------------------------------------- packed weights

// The weights of a network in the order one backend's kernels read them, in that backend's memory.
struct Packed {
  struct Conv {
    ggml_tensor *weight = nullptr, *bias = nullptr, *slope = nullptr;
  };
  std::vector<Conv> convs;
  Context context{nullptr, &ggml_free};
  ggml_backend_buffer_t buffer = nullptr;
  ~Packed() {
    if (buffer) ggml_backend_buffer_free(buffer);
  }
};

// `exact`: the values are the pack's own, not a blend, so an FP16 pack's fit in FP16.
std::unique_ptr<Packed> pack(const Network& net, ggml_backend_t backend, bool cpu, bool metal, bool exact) {
  auto out = std::make_unique<Packed>();
  const bool half = net.type == GGML_TYPE_F16 && (!cpu || exact);
  const int step = cpu ? 16 : 32;
  out->context.reset(ggml_init({ggml_tensor_overhead() * (net.layers.size() * 3 + 1), nullptr, true}));
  ggml_context* c = out->context.get();
  for (const auto& l : net.layers) {
    const int ic = pad_to(l.inputs, step), oc = pad_to(l.outputs, step);
    Packed::Conv conv;
    if (cpu) conv.weight = ggml_new_tensor_4d(c, half ? GGML_TYPE_F16 : GGML_TYPE_F32, 16, 9, ic, oc / 16);
    else if (metal) conv.weight = ggml_new_tensor_3d(c, half ? GGML_TYPE_F16 : GGML_TYPE_F32, oc, ic, 9);
    else conv.weight = ggml_new_tensor_3d(c, half ? GGML_TYPE_F16 : GGML_TYPE_F32, 96, ic / 32 * 3, oc);
    conv.bias = ggml_new_tensor_1d(c, GGML_TYPE_F32, oc);
    if (!l.slope.empty()) conv.slope = ggml_new_tensor_1d(c, GGML_TYPE_F32, oc);
    out->convs.push_back(conv);
  }
  out->buffer = ggml_backend_alloc_ctx_tensors(c, backend);
  if (!out->buffer) throw std::runtime_error("not enough memory for the Real-ESRGAN weights");
  ggml_backend_buffer_set_usage(out->buffer, GGML_BACKEND_BUFFER_USAGE_WEIGHTS);
  for (size_t n = 0; n < net.layers.size(); ++n) {
    const Layer& l = net.layers[n];
    const Packed::Conv& conv = out->convs[n];
    const int ic = pad_to(l.inputs, step), oc = pad_to(l.outputs, step);
    const auto w = [&](int o, int i, int tap) { return l.weight[(size_t(o) * l.inputs + i) * 9 + tap]; };
    std::vector<float> packed(size_t(ggml_nelements(conv.weight)), 0.0f);
    for (int o = 0; o < l.outputs; ++o) {
      for (int i = 0; i < l.inputs; ++i) {
        if (cpu) {
          for (int tap = 0; tap < 9; ++tap) packed[((size_t(o / 16) * ic + i) * 9 + tap) * 16 + o % 16] = w(o, i, tap);
        } else if (metal) {  // [tap][input][output]: matrix_multiply reads a chunk's K by N in place
          for (int tap = 0; tap < 9; ++tap) packed[(size_t(tap) * ic + i) * oc + o] = w(o, i, tap);
        } else {  // [output][chunk of 32 inputs][row of 3 taps][tap][32 inputs]
          for (int tap = 0; tap < 9; ++tap)
            packed[(size_t(o) * (ic / 32 * 3) + i / 32 * 3 + tap / 3) * 96 + (tap % 3) * 32 + i % 32] = w(o, i, tap);
        }
      }
    }
    if (half) {
      std::vector<ggml_fp16_t> narrow(packed.size());
      ggml_fp32_to_fp16_row(packed.data(), narrow.data(), int64_t(packed.size()));
      ggml_backend_tensor_set(conv.weight, narrow.data(), 0, narrow.size() * 2);
    } else {
      ggml_backend_tensor_set(conv.weight, packed.data(), 0, packed.size() * 4);
    }
    std::vector<float> bias = l.bias;
    bias.resize(size_t(oc), 0.0f);
    ggml_backend_tensor_set(conv.bias, bias.data(), 0, bias.size() * 4);
    if (conv.slope) {
      std::vector<float> slope = l.slope;
      slope.resize(size_t(oc), 0.0f);
      ggml_backend_tensor_set(conv.slope, slope.data(), 0, slope.size() * 4);
    }
  }
  return out;
}

// --------------------------------------------------------------------------------------------------------- graph

// Builds one graph of the ops in real_esrgan_ops.h for one backend.
struct Graph {
  bool cpu;
  ggml_type type;  // of the activations
  Context context;
  ggml_cgraph* graph;
  std::deque<sr::CpuConv> convs;
  std::deque<sr::CpuEmit> emits;

  // The graph is built in `memory`, so that its nodes have the same addresses from one graph to the next. ggml-cuda keeps a
  // captured CUDA graph for each first node it has seen in the last 10 s: graphs at changing addresses, as tiles gave, held
  // hundreds of MB of them on the card and in the host.
  Graph(bool cpu, ggml_type type, size_t nodes, std::vector<uint8_t>& memory)
      : cpu(cpu), type(type), context(nullptr, &ggml_free), graph(nullptr) {
    memory.resize(std::max(memory.size(), ggml_tensor_overhead() * nodes * 2 + ggml_graph_overhead_custom(nodes, false)));
    context.reset(ggml_init({memory.size(), memory.data(), true}));
    graph = ggml_new_graph_custom(context.get(), nodes, false);
  }

  int width(const ggml_tensor* t) const { return int(t->ne[1]); }
  int height(const ggml_tensor* t) const { return int(t->ne[2]); }

  ggml_tensor* node(ggml_type element, std::array<int64_t, 4> shape, std::vector<ggml_tensor*>& args, ggml_custom_op_t function,
                    void* userdata, const char* id, std::initializer_list<int32_t> parameters) {
    ggml_tensor* t = ggml_custom_4d(context.get(), element, shape[0], shape[1], shape[2], shape[3], args.data(),
                                    int(args.size()), cpu ? function : nullptr, cpu ? GGML_N_TASKS_MAX : 1,
                                    cpu ? userdata : const_cast<char*>(id));
    if (!cpu) std::copy(parameters.begin(), parameters.end(), t->op_params + GGML_INTERNAL_OP_PARAMS);
    // Run nodes in the order they are made. The order from the outputs would put every convolution's weight transform
    // first, as its source 0, and keep them all in memory.
    if (cpu) ggml_build_forward_expand(graph, t);
    return t;
  }
  std::array<int64_t, 4> activation_shape(int channels, int width, int height) const {
    if (cpu) return {16, width, height, pad_to(channels, 16) / 16};
    return {pad_to(channels, 32), width, height, 1};
  }

  // An FP32 [channels, width, height] tensor the caller fills, and its conversion to the activation layout.
  std::pair<ggml_tensor*, ggml_tensor*> input(int count, int width, int height) {
    ggml_tensor* host = ggml_new_tensor_3d(context.get(), GGML_TYPE_F32, count, width, height);
    ggml_set_input(host);
    std::vector<ggml_tensor*> args{host};
    return {host, node(type, activation_shape(count, width, height), args, sr::cpu_input, nullptr, "ggml_internal_sr_input", {})};
  }

  ggml_tensor* conv(const Packed::Conv& w, int outputs, const std::vector<ggml_tensor*>& sources, sr::Conv op,
                    ggml_tensor* add = nullptr) {
    op.has_add = add != nullptr;
    op.sources = int(sources.size());
    if (w.slope) op.activation = sr::kPrelu;
    ggml_tensor* weight = w.weight;
    if (cpu) {
      std::vector<ggml_tensor*> kept{weight};
      weight = node(GGML_TYPE_F32, {16, weight->ne[2], weight->ne[3], 36}, kept, sr::cpu_weights, nullptr, "", {});
    }
    std::vector<ggml_tensor*> args{weight, w.bias};
    if (w.slope) args.push_back(w.slope);
    if (add) args.push_back(add);
    args.insert(args.end(), sources.begin(), sources.end());
    const int scale = op.upsample ? 2 : 1;
    const auto shape = activation_shape(outputs, width(sources[0]) * scale, height(sources[0]) * scale);
    sr::CpuConv& slot = convs.emplace_back();
    slot.conv = op;
    int32_t a, b;
    std::memcpy(&a, &op.a, 4);
    std::memcpy(&b, &op.b, 4);
    const int32_t flags = op.activation | op.residual << 2 | op.has_add << 3 | op.upsample << 4 | op.sources << 8;
    return node(type, shape, args, sr::cpu_conv, &slot, "ggml_internal_sr_conv", {flags, a, b});
  }

  // Rows [from, from + rows) of a tensor, without copying.
  ggml_tensor* rows(ggml_tensor* t, int from, int count) {
    if (cpu)
      return ggml_view_4d(context.get(), t, t->ne[0], t->ne[1], count, t->ne[3], t->nb[1], t->nb[2], t->nb[3],
                          size_t(from) * t->nb[2]);
    return ggml_view_3d(context.get(), t, t->ne[0], t->ne[1], count, t->nb[1], t->nb[2], size_t(from) * t->nb[2]);
  }

  // [3, width, height] of the window at (x, y) of the output; `image` is added after a pixel shuffle.
  ggml_tensor* emit(ggml_tensor* last, ggml_tensor* image, ggml_type element, int width, int height, int x, int y) {
    sr::CpuEmit& slot = emits.emplace_back();
    slot.emit = {image ? 4 : 1, x, y};
    std::vector<ggml_tensor*> args{last};
    if (image) args.push_back(image);
    return node(element, {3, width, height, 1}, args, sr::cpu_emit, &slot, "ggml_internal_sr_emit", {slot.emit.shuffle, x, y});
  }
};

struct Window {  // of the network's output
  int x, y, width, height;
};

// Where a network output goes: packed RGB of a larger image, in the emit's element type.
struct Target {
  uint8_t* data;
  size_t stride;  // bytes a row
  size_t pixel;   // bytes a pixel
  int x, y;       // where the window's origin lands
};

}  // namespace

struct RealEsrgan::Impl {
  Network net, denoise;
  bool has_denoise = false;
  std::unique_ptr<ggml_backend, decltype(&ggml_backend_free)> backend{nullptr, &ggml_backend_free};
  std::unique_ptr<ggml_gallocr, decltype(&ggml_gallocr_free)> allocator{nullptr, &ggml_gallocr_free};
  bool cpu = false, metal = false;
  std::unique_ptr<Packed> weights;
  float packed_strength = 1.0f;
  std::string device;
  std::mutex mutex;
  const std::function<bool()>* cancelled = nullptr;

  void check_cancelled() const {
    if (cancelled && *cancelled && (*cancelled)()) throw std::runtime_error("Real-ESRGAN upscaling cancelled");
  }

  // The publisher's "deep network interpolation" of realesr-general-x4v3 and its denoising twin.
  void set_strength(float strength) {
    if (!has_denoise || strength == packed_strength) return;
    Network blend = net;
    for (size_t n = 0; n < blend.layers.size(); ++n) {
      const auto mix = [&](std::vector<float>& to, const std::vector<float>& other) {
        for (size_t i = 0; i < to.size(); ++i) to[i] = float(double(strength) * to[i] + double(1.0f - strength) * other[i]);
      };
      mix(blend.layers[n].weight, denoise.layers[n].weight);
      mix(blend.layers[n].bias, denoise.layers[n].bias);
      mix(blend.layers[n].slope, denoise.layers[n].slope);
    }
    weights.reset();
    weights = pack(blend, backend.get(), cpu, metal, false);
    packed_strength = strength;
  }

  void compute(Graph& g, const std::vector<ggml_tensor*>& outputs) {
    for (auto* t : outputs) ggml_set_output(t);
    for (auto* t : outputs) ggml_build_forward_expand(g.graph, t);
    if (!ggml_gallocr_alloc_graph(allocator.get(), g.graph)) throw std::runtime_error("not enough memory to upscale this image");
  }

  void run(Graph& g) {
    for (auto& c : g.convs) c.next.store(0, std::memory_order_relaxed);
    if (ggml_backend_graph_compute(backend.get(), g.graph) != GGML_STATUS_SUCCESS)
      throw std::runtime_error("Real-ESRGAN graph failed");
  }

  std::vector<uint8_t> staging;  // for outputs that are part of a row of the target
  std::vector<uint8_t> graph_memory;  // where each graph is built (see Graph)

  // An output that fills whole rows goes straight into the target: a buffer of its own for each output costs more, in
  // page faults and a second copy, than the small model's whole read-back from the GPU.
  void download(ggml_tensor* t, const Target& target, int x, int y) {
    const int width = int(t->ne[1]), height = int(t->ne[2]);
    uint8_t* const at = target.data + size_t(target.y + y) * target.stride + size_t(target.x + x) * target.pixel;
    if (size_t(width) * target.pixel == target.stride && t->nb[2] == target.stride)
      return ggml_backend_tensor_get(t, at, 0, ggml_nbytes(t));
    if (staging.size() < ggml_nbytes(t)) staging.resize(ggml_nbytes(t));
    ggml_backend_tensor_get(t, staging.data(), 0, ggml_nbytes(t));
    for (int row = 0; row < height; ++row)
      std::memcpy(at + size_t(row) * target.stride, staging.data() + size_t(row) * t->nb[2], size_t(width) * target.pixel);
  }

  // The network over `image` ([height][width][channels] FP32, as it takes them: unshuffled for a 2x model), keeping
  // `window` of its 4x output.
  void forward(const std::vector<float>& image, int width, int height, int channels, const Window& window, ggml_type element,
               const Target& target) {
    const size_t nodes = 4096 + size_t(height) / kStrip * 16;
    Graph g(cpu, net.type == GGML_TYPE_F16 && !cpu ? GGML_TYPE_F16 : GGML_TYPE_F32, nodes, graph_memory);
    const auto& w = weights->convs;
    auto [host, x] = g.input(channels, width, height);
    std::vector<std::pair<ggml_tensor*, std::pair<int, int>>> results;  // emit node, its place in the window

    if (!net.dense) {
      ggml_tensor* source = x;
      sr::Conv op;
      for (size_t i = 0; i + 1 < net.layers.size(); ++i) x = g.conv(w[i], 64, {x}, op);
      x = g.conv(w[net.layers.size() - 1], 48, {x}, op);
      results.push_back({g.emit(x, source, element, window.width, window.height, window.x, window.y), {0, 0}});
    } else {
      size_t n = 0;
      sr::Conv plain, leaky;
      leaky.activation = sr::kLeaky;
      x = g.conv(w[n++], 64, {x}, plain);
      ggml_tensor* const features = x;
      for (int block = 0; block < net.blocks; ++block) {
        ggml_tensor* const entry = x;
        for (int r = 0; r < 3; ++r) {
          std::vector<ggml_tensor*> dense{x};
          for (int k = 0; k < 4; ++k) dense.push_back(g.conv(w[n++], 32, dense, leaky));
          sr::Conv out;
          out.residual = 1;
          out.a = r == 2 ? 0.2f * 0.2f : 0.2f;
          out.b = r == 2 ? 0.2f : 1.0f;
          x = g.conv(w[n++], 64, dense, out, r == 2 ? entry : nullptr);
        }
      }
      sr::Conv trunk;
      trunk.residual = 1;
      trunk.a = 1.0f;
      x = g.conv(w[n++], 64, {x}, trunk, features);

      // The layers after the body work at 2x and 4x the input: a strip of rows at a time, so that their activations take
      // the memory of a strip. Each output row depends on two input rows around its own, which a strip brings along.
      const int first = window.y / 4, last = (window.y + window.height + 3) / 4;
      for (int from = first; from < last; from += kStrip) {
        const int to = std::min(from + kStrip, last);
        const int top = std::max(from - kHalo, 0), bottom = std::min(to + kHalo, height);
        sr::Conv up = leaky;
        up.upsample = 1;
        ggml_tensor* y = g.rows(x, top, bottom - top);
        y = g.conv(w[n], 64, {y}, up);
        y = g.conv(w[n + 1], 64, {y}, up);
        y = g.conv(w[n + 2], 64, {y}, leaky);
        y = g.conv(w[n + 3], 3, {y}, plain);
        const int out_from = std::max(window.y, from * 4), out_to = std::min(window.y + window.height, to * 4);
        results.push_back({g.emit(y, nullptr, element, window.width, out_to - out_from, window.x, out_from - top * 4),
                           {0, out_from - window.y}});
      }
    }
    std::vector<ggml_tensor*> outputs;
    for (auto& r : results) outputs.push_back(r.first);
    compute(g, outputs);
    ggml_backend_tensor_set(host, image.data(), 0, image.size() * sizeof(float));
    check_cancelled();
    run(g);
    for (auto& [t, at] : results) download(t, target, at.first, at.second);
  }

  static constexpr int kStrip = 32, kHalo = 2;
};

RealEsrgan::RealEsrgan(const std::string& model, const std::string& denoise_model, const std::string& device, int threads)
    : impl_(std::make_unique<Impl>()) {
  if (threads < 1 || threads > 256) throw std::invalid_argument("invalid Real-ESRGAN thread count");
  impl_->net = load(model);
  if (!denoise_model.empty()) {
    impl_->denoise = load(denoise_model);
    if (impl_->net.dense || impl_->denoise.dense || impl_->denoise.layers.size() != impl_->net.layers.size())
      throw std::runtime_error("the denoising weights do not match " + model);
    impl_->has_denoise = true;
  }
  static std::once_flag backends;  // each load registers the backends again
  std::call_once(backends, ggml_backend_load_all);
  impl_->backend.reset(ggml_backend_init_by_name(device.c_str(), nullptr));
  if (!impl_->backend) throw std::runtime_error("Real-ESRGAN device is unavailable: " + device);
  impl_->device = device;
  impl_->cpu = is_cpu_backend(impl_->backend.get());
  const auto registry = ggml_backend_dev_backend_reg(ggml_backend_get_device(impl_->backend.get()));
  impl_->metal = std::string(ggml_backend_reg_name(registry)) == "MTL";
  if (impl_->cpu) {
    if (!sr::cpu_supported()) throw std::runtime_error("Real-ESRGAN needs a CPU with AVX2 and FMA");
    set_cpu_threads(impl_->backend.get(), threads);
  }
  impl_->allocator.reset(ggml_gallocr_new(ggml_backend_get_default_buffer_type(impl_->backend.get())));
  impl_->weights = pack(impl_->net, impl_->backend.get(), impl_->cpu, impl_->metal, !impl_->has_denoise);
  if (!impl_->has_denoise)  // only a new denoise strength reads the FP32 copy again (67 MB for x4plus)
    for (auto& layer : impl_->net.layers) layer.weight = {}, layer.bias = {}, layer.slope = {};
}

RealEsrgan::~RealEsrgan() = default;

int RealEsrgan::scale() const { return impl_->net.scale; }
bool RealEsrgan::denoises() const { return impl_->has_denoise; }
std::string RealEsrgan::description() const {
  const auto& net = impl_->net;
  return std::string(net.dense ? "RRDBNet " + std::to_string(net.blocks) + " blocks" : "SRVGGNetCompact " + std::to_string(net.convs) + " convolutions") +
         ", " + std::to_string(net.scale) + "x, " + (net.type == GGML_TYPE_F16 ? "F16" : "F32") + ", " + impl_->device +
         (impl_->cpu ? std::string(" ") + sr::cpu_isa() : std::string());
}

namespace {

// torch.nn.functional.pad(..., 'reflect') on the right and bottom of [height][width][channels].
std::vector<float> reflect_pad(std::vector<float> in, int& width, int& height, int channels, int right, int bottom) {
  if (right == 0 && bottom == 0) return in;
  if (right >= width || bottom >= height)
    throw std::invalid_argument("the image is too small for this padding: each side needs more pixels than the padding");
  const int w = width + right, h = height + bottom;
  std::vector<float> out(size_t(w) * h * channels);
  for (int y = 0; y < h; ++y) {
    const int sy = y < height ? y : 2 * (height - 1) - y;
    for (int x = 0; x < w; ++x) {
      const int sx = x < width ? x : 2 * (width - 1) - x;
      std::memcpy(&out[(size_t(y) * w + x) * channels], &in[(size_t(sy) * width + sx) * channels], size_t(channels) * 4);
    }
  }
  width = w;
  height = h;
  return out;
}

// The window [x, x + width) x [y, y + height) of the image, after torch.pixel_unshuffle by `factor`.
std::vector<float> take(const std::vector<float>& in, int stride, int x, int y, int width, int height, int factor) {
  const int w = width / factor, h = height / factor, channels = 3 * factor * factor;
  std::vector<float> out(size_t(w) * h * channels);
  for (int j = 0; j < h; ++j)
    for (int i = 0; i < w; ++i)
      for (int c = 0; c < 3; ++c)
        for (int dy = 0; dy < factor; ++dy)
          for (int dx = 0; dx < factor; ++dx)
            out[(size_t(j) * w + i) * channels + (c * factor + dy) * factor + dx] =
                in[(size_t(y + j * factor + dy) * stride + x + i * factor + dx) * 3 + c];
  return out;
}

}  // namespace

SrImage RealEsrgan::upscale(const SrImage& input, const SrOptions& options, const std::function<bool()>& cancelled) {
  if (options.repeats < 1 || options.repeats > 4) throw std::invalid_argument("repeats must be from 1 to 4");
  SrOptions each = options;
  each.outscale = 0;
  SrImage between;
  const SrImage* from = &input;
  for (int i = 1; i < options.repeats; ++i) {
    between = pass(*from, each, cancelled);
    from = &between;
  }
  // outscale is the size of the final result against the first input; a scale of 2 or 4 divides it exactly
  if (options.outscale > 0) each.outscale = options.outscale / std::pow(impl_->net.scale, options.repeats - 1);
  return pass(*from, each, cancelled);
}

SrImage RealEsrgan::pass(const SrImage& input, const SrOptions& options, const std::function<bool()>& cancelled) {
  const int scale = impl_->net.scale;
  const int width = input.width, height = input.height, channels = input.channels;
  const size_t pixels = size_t(width) * height;
  if (width < 1 || height < 1 || (channels != 1 && channels != 3 && channels != 4) ||
      input.bytes.size() != pixels * channels * (input.deep ? 2 : 1))
    throw std::invalid_argument("invalid image");
  if (options.tile < 0 || options.tile_pad < 0 || options.pre_pad < 0)
    throw std::invalid_argument("tile, tile_pad and pre_pad must not be negative");
  if (scale == 2 && options.tile > 0 && (options.tile % 2 || options.tile_pad % 2))
    throw std::invalid_argument("a 2x model takes even tile and tile_pad sizes");
  const double outscale = options.outscale > 0 ? options.outscale : scale;
  const int out_width = int(width * outscale), out_height = int(height * outscale);
  if (out_width < 1 || out_height < 1) throw std::invalid_argument("outscale gives an empty image");
  if (int64_t(width) * scale * height * scale > int64_t(1) << 30 || int64_t(out_width) * out_height > int64_t(1) << 30)
    throw std::invalid_argument("the output would be over a gigapixel");

  const std::lock_guard<std::mutex> lock(impl_->mutex);
  impl_->cancelled = &cancelled;
  impl_->set_strength(options.denoise_strength);

  // values in [0, 1]; the publisher takes an image for 16-bit when a value is over 256
  std::vector<float> values(pixels * channels);
  float range = 255.0f;
  if (input.deep) {
    const auto* from = reinterpret_cast<const uint16_t*>(input.bytes.data());
    if (std::any_of(from, from + values.size(), [](uint16_t v) { return v > 256; })) range = 65535.0f;
    for (size_t i = 0; i < values.size(); ++i) values[i] = float(from[i]) / range;
  } else {
    for (size_t i = 0; i < values.size(); ++i) values[i] = float(input.bytes[i]) / range;
  }
  const bool deep = range == 65535.0f;

  // One pass of the publisher's pre_process, (tile_)process and post_process over RGB: output [height x scale]
  // [width x scale][3] as `element` (I8 and I16 rounded as numpy does, F32 as the network gives it).
  const auto pass = [&](const std::vector<float>& rgb, ggml_type element) {
    int w = width, h = height;
    std::vector<float> image = reflect_pad(rgb, w, h, 3, options.pre_pad, options.pre_pad);
    const int multiple = scale == 2 ? 2 : 1;
    const int extra_w = (multiple - w % multiple) % multiple, extra_h = (multiple - h % multiple) % multiple;
    image = reflect_pad(std::move(image), w, h, 3, extra_w, extra_h);
    const int factor = scale == 2 ? 2 : 1;  // the pixel unshuffle of a 2x RRDBNet, whose layers then work at 4x
    const size_t pixel = 3 * ggml_type_size(element);
    const int kept_w = width * scale, kept_h = height * scale;
    std::vector<uint8_t> out(size_t(kept_w) * kept_h * pixel);
    Target target{out.data(), size_t(kept_w) * pixel, pixel, 0, 0};
    int tile = options.tile, tile_pad = options.tile_pad;
    if (tile == 0 && impl_->cpu && int64_t(w / factor) * (h / factor) > kWholeCpuPixels) {
      tile = kCpuTile * factor;
      tile_pad += tile_pad % factor;  // a 2x model's tiles have even sides
    }
    if (tile == 0) {
      if (factor != 1) image = take(image, w, 0, 0, w, h, factor);
      impl_->forward(image, w / factor, h / factor, 3 * factor * factor, {0, 0, kept_w, kept_h}, element, target);
      return out;
    }
    for (int y = 0; y < h; y += tile) {
      for (int x = 0; x < w; x += tile) {
        const int x1 = std::min(x + tile, w), y1 = std::min(y + tile, h);
        const int left = std::max(x - tile_pad, 0), right = std::min(x1 + tile_pad, w);
        const int top = std::max(y - tile_pad, 0), bottom = std::min(y1 + tile_pad, h);
        // the part of this tile inside the output that is kept
        const int window_w = std::min(x1 * scale, kept_w) - x * scale, window_h = std::min(y1 * scale, kept_h) - y * scale;
        if (window_w <= 0 || window_h <= 0) continue;
        target.x = x * scale;
        target.y = y * scale;
        impl_->forward(take(image, w, left, top, right - left, bottom - top, factor), (right - left) / factor,
                       (bottom - top) / factor, 3 * factor * factor,
                       {(x - left) * scale, (y - top) * scale, window_w, window_h}, element, target);
      }
    }
    return out;
  };

  SrImage out;
  out.width = width * scale;
  out.height = height * scale;
  out.channels = channels;
  out.deep = deep;
  const size_t big = size_t(out.width) * out.height;
  const ggml_type integer = deep ? GGML_TYPE_I16 : GGML_TYPE_I8;
  const auto quantise = [&](size_t i, float v) {
    const float unit = std::min(std::max(v, 0.0f), 1.0f);
    if (deep) reinterpret_cast<uint16_t*>(out.bytes.data())[i] = uint16_t(std::nearbyintf(unit * range));
    else out.bytes[i] = uint8_t(std::nearbyintf(unit * range));
  };
  const auto clamp = [](float v) { return std::min(std::max(v, 0.0f), 1.0f); };
  // OpenCV's RGB to grey on FP32
  const auto grey = [&](const float* rgb) { return 0.299f * clamp(rgb[0]) + 0.587f * clamp(rgb[1]) + 0.114f * clamp(rgb[2]); };

  if (channels == 3) {
    out.bytes = pass(values, integer);
  } else if (channels == 1) {
    std::vector<float> rgb(pixels * 3);
    for (size_t i = 0; i < pixels; ++i) rgb[i * 3] = rgb[i * 3 + 1] = rgb[i * 3 + 2] = values[i];
    const auto result = pass(rgb, GGML_TYPE_F32);
    const auto* wide = reinterpret_cast<const float*>(result.data());
    out.bytes.resize(big * (deep ? 2 : 1));
    for (size_t i = 0; i < big; ++i) quantise(i, grey(wide + i * 3));
  } else {
    std::vector<float> rgb(pixels * 3), alpha(pixels);
    for (size_t i = 0; i < pixels; ++i) {
      std::memcpy(&rgb[i * 3], &values[i * 4], 12);
      alpha[i] = values[i * 4 + 3];
    }
    const auto colour = pass(rgb, integer);
    std::vector<float> up;
    if (options.alpha_network) {
      for (size_t i = 0; i < pixels; ++i) rgb[i * 3] = rgb[i * 3 + 1] = rgb[i * 3 + 2] = alpha[i];
      const auto result = pass(rgb, GGML_TYPE_F32);
      const auto* wide = reinterpret_cast<const float*>(result.data());
      up.resize(big);
      for (size_t i = 0; i < big; ++i) up[i] = grey(wide + i * 3);
    } else {
      up = sr_resize_linear(alpha, width, height, out.width, out.height);
    }
    const size_t value = deep ? 2 : 1;
    out.bytes.resize(big * 4 * value);
    for (size_t i = 0; i < big; ++i) {
      std::memcpy(&out.bytes[i * 4 * value], &colour[i * 3 * value], 3 * value);
      quantise(i * 4 + 3, up[i]);
    }
  }
  impl_->cancelled = nullptr;
  if (out_width != out.width || out_height != out.height) return sr_resize(out, out_width, out_height);
  return out;
}

}  // namespace vc::media

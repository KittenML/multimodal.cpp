// The Wan 2.1 VAE decoder. A video is decoded one latent frame at a time: every convolution over time is causal, so it
// only needs the last two frames of its own input from before, which this keeps (the publisher's feature cache).
// Feature maps are [width, height, channels, frames].
#include "wan_parts.h"

#include "cpu_gemm.h"
#include "ggml_cpu_backend.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstring>
#include <map>

namespace vc::media {
namespace {

constexpr std::array<float, 16> kMean{-0.7571f, -0.7089f, -0.9113f, 0.1075f,  -0.1745f, 0.9653f,  -0.1517f, 1.5508f,
                                      0.4134f,  -0.0715f, 0.5517f,  -0.3632f, -0.1922f, -0.9497f, 0.2503f,  -0.2921f};
constexpr std::array<float, 16> kDeviation{2.8184f, 1.4541f, 2.3275f, 2.6558f, 1.2196f, 1.7708f, 2.6052f, 2.0743f,
                                           3.2687f, 2.1526f, 2.8652f, 1.5579f, 1.6382f, 1.1253f, 2.8251f, 1.9160f};
const std::string kRoot = "first_stage_model.";

struct Convolution {
  std::vector<ggml_tensor*> kernels;  // one 2D kernel per step in time
  ggml_tensor* bias = nullptr;
};

// Device tensors that live across the graphs: each causal convolution's history, created at its first use, zeroed once.
struct Caches {
  wan::Context context = wan::new_context(256);
  std::map<std::string, ggml_tensor*> tensors;

  ggml_tensor* get(const std::string& name, ggml_type type, int64_t a, int64_t b, int64_t c, int64_t d) {
    auto& result = tensors[name];
    if (!result) result = ggml_new_tensor_4d(context.get(), type, a, b, c, d);
    return result;
  }
};

// The decoder's weights, as its graphs read them.
struct Model {
  ggml_backend* backend;
  wan::Weights weights;
  std::map<std::string, Convolution> convolutions;
  std::map<std::string, ggml_tensor*> norms;
  bool direct = false;  // ggml_conv_2d_direct; else im2col and a matmul (Metal has no direct convolution)
  CpuGemm cpu = CpuGemm::none;

  Model(const std::filesystem::path& file, ggml_backend* device) : backend(device), weights(file, device) {
    auto* dev = ggml_backend_get_device(device);
    direct = std::string_view(ggml_backend_reg_name(ggml_backend_dev_backend_reg(dev))) != "MTL";
    if (is_cpu_backend(device)) cpu = cpu_gemm_kernel();
    for (const auto* name : {"conv2", "decoder.conv1", "decoder.head.2", "decoder.middle.1.to_qkv", "decoder.middle.1.proj"})
      convolution(name);
    norm("decoder.middle.1.norm.gamma");
    norm("decoder.head.0.gamma");
    residual("decoder.middle.0");
    residual("decoder.middle.2");
    for (int layer = 0; layer < 15; ++layer) {
      const auto name = "decoder.upsamples." + std::to_string(layer);
      if (layer % 4 != 3) residual(name);
      else convolution(name + ".resample.1");
      if (layer == 3 || layer == 7) convolution(name + ".time_conv");
    }
  }

  void residual(const std::string& name) {
    norm(name + ".residual.0.gamma");
    convolution(name + ".residual.2");
    norm(name + ".residual.3.gamma");
    convolution(name + ".residual.6");
    if (weights.contains(kRoot + name + ".shortcut.weight")) convolution(name + ".shortcut");
  }

  // The file keeps a 2D kernel as [width, height, in, out] and a 3D one as [width, height, time, in * out].
  void convolution(const std::string& name) {
    Convolution result;
    const auto& bias = weights.source(kRoot + name + ".bias");
    const auto& kernel = weights.source(kRoot + name + ".weight");
    const int64_t width = kernel.shape[0], height = kernel.shape[1], out = bias.shape[0];
    result.bias = weights.at(kRoot + name + ".bias");
    if (kernel.shape[3] == out) {
      result.kernels.push_back(weights.at(kRoot + name + ".weight"));
    } else {
      const int64_t steps = kernel.shape[2], in = kernel.shape[3] / out;
      const size_t plane = ggml_type_size(kernel.type) * size_t(width * height);
      for (int64_t step = 0; step < steps; ++step)
        result.kernels.push_back(weights.made(kRoot + name + ".weight", {width, height, in, out},
                                              [=](const MiniMaxH3Weight& source, uint8_t* to) {
                                                for (int64_t i = 0; i < in * out; ++i)
                                                  std::memcpy(to + i * plane, source.data + (i * steps + step) * plane, plane);
                                              }));
    }
    convolutions.emplace(name, std::move(result));
  }

  void norm(const std::string& name) {
    const auto& source = weights.source(kRoot + name);
    norms.emplace(name, weights.at(kRoot + name, {int64_t(source.bytes / ggml_type_size(source.type))}));
  }
};

// The graph of one latent frame: `first` is the first one, which the temporal upsamplers pass through.
class Decoder {
 public:
  Decoder(const Model& vae, wan::Graph& g, Caches& caches, bool first)
      : vae_(vae), c_(g.context.get()), g_(g.graph), caches_(caches), first_(first) {}

  ggml_tensor* run(ggml_tensor* latent) {
    auto* h = conv(latent, "conv2");
    h = causal(h, "decoder.conv1");
    h = residual(h, "decoder.middle.0");
    h = attention(h, "decoder.middle.1");
    h = residual(h, "decoder.middle.2");
    int layer = 0;
    for (int level = 0; level < 4; ++level) {
      for (int block = 0; block < 3; ++block) h = residual(h, "decoder.upsamples." + std::to_string(layer++));
      if (level == 3) break;
      const auto name = "decoder.upsamples." + std::to_string(layer++);
      if (level < 2) h = temporal(h, name + ".time_conv");
      h = ggml_upscale(c_, h, 2, GGML_SCALE_MODE_NEAREST);
      h = conv(h, name + ".resample.1");
    }
    h = causal(ggml_silu(c_, normalize(h, "decoder.head.0.gamma")), "decoder.head.2");
    return ggml_clamp(c_, h, -1.0f, 1.0f);
  }

 private:
  // One 2D convolution over every frame.
  ggml_tensor* plain(ggml_tensor* x, ggml_tensor* kernel) {
    const int padding = int(kernel->ne[0] / 2);
    if (vae_.cpu != CpuGemm::none) {
      auto* zero = caches_.get("zero" + std::to_string(kernel->ne[3]), GGML_TYPE_F32, kernel->ne[3], 1, 1, 1);
      ggml_tensor* result = nullptr;
      for (int64_t f = 0; f < x->ne[3]; ++f) {
        auto* frame = ggml_view_3d(c_, x, x->ne[0], x->ne[1], x->ne[2], x->nb[1], x->nb[2], f * x->nb[3]);
        auto* out = cpu_conv_2d(c_, vae_.cpu, kernel, zero, frame, 1, padding);
        out = ggml_reshape_4d(c_, out, out->ne[0], out->ne[1], out->ne[2], 1);
        result = result ? ggml_concat(c_, result, out, 3) : out;
      }
      return result;
    }
    if (vae_.direct) {
      auto* out = ggml_conv_2d_direct(c_, kernel, x, 1, 1, padding, padding, 1, 1);
      // Without this, CUDA multiplies FP32 kernels as FP16 (tools/ggml_cuda_conv2d_f32.patch).
      if (kernel->type == GGML_TYPE_F32) out->op_params[7] = GGML_PREC_F32;
      return out;
    }
    auto* columns = ggml_im2col(c_, kernel, x, 1, 1, padding, padding, 1, 1, true, GGML_TYPE_F32);
    auto* flat = ggml_reshape_2d(c_, kernel, kernel->ne[0] * kernel->ne[1] * kernel->ne[2], kernel->ne[3]);
    auto* out = ggml_mul_mat(c_, flat, ggml_reshape_2d(c_, columns, columns->ne[0], columns->ne[1] * columns->ne[2] * columns->ne[3]));
    out = ggml_reshape_4d(c_, out, kernel->ne[3], columns->ne[1], columns->ne[2], x->ne[3]);
    return ggml_cont(c_, ggml_permute(c_, out, 2, 0, 1, 3));
  }

  ggml_tensor* biased(ggml_tensor* x, ggml_tensor* bias) {
    return ggml_add(c_, x, ggml_reshape_4d(c_, bias, 1, 1, bias->ne[0], 1));
  }

  // A convolution that looks at one frame only.
  ggml_tensor* conv(ggml_tensor* x, const std::string& name) {
    const auto& w = vae_.convolutions.at(name);
    return biased(plain(x, w.kernels[0]), w.bias);
  }

  // A convolution over three frames: the current one and the two before (zeros before the video starts).
  ggml_tensor* causal(ggml_tensor* x, const std::string& name) {
    const auto& w = vae_.convolutions.at(name);
    auto* state = caches_.get(name, x->type, x->ne[0], x->ne[1], x->ne[2], 2);
    auto* sequence = ggml_concat(c_, state, x, 3);
    ggml_tensor* sum = nullptr;
    for (int step = 0; step < 3; ++step) {
      auto* window = ggml_view_4d(c_, sequence, x->ne[0], x->ne[1], x->ne[2], x->ne[3], sequence->nb[1], sequence->nb[2],
                                  sequence->nb[3], step * sequence->nb[3]);
      auto* part = plain(window, w.kernels[step]);
      sum = sum ? ggml_add(c_, sum, part) : part;
    }
    auto* tail = ggml_view_4d(c_, sequence, x->ne[0], x->ne[1], x->ne[2], 2, sequence->nb[1], sequence->nb[2],
                              sequence->nb[3], x->ne[3] * sequence->nb[3]);
    ggml_build_forward_expand(g_, ggml_cpy(c_, tail, state));  // the next chunk's history
    return biased(sum, w.bias);
  }

  // Doubles the frames: the two halves of the convolution's channels are two frames. The first latent frame stays one.
  ggml_tensor* temporal(ggml_tensor* x, const std::string& name) {
    if (first_) return x;
    auto* out = causal(x, name);  // [width, height, 2 channels, frames]
    return ggml_reshape_4d(c_, out, x->ne[0], x->ne[1], x->ne[2], 2 * x->ne[3]);
  }

  ggml_tensor* normalize(ggml_tensor* x, const std::string& name) {
    auto* first = ggml_cont(c_, ggml_permute(c_, x, 1, 2, 0, 3));  // [channels, width, height, frames]
    auto* scaled = ggml_mul(c_, ggml_rms_norm(c_, first, 1e-24f), vae_.norms.at(name));
    return ggml_cont(c_, ggml_permute(c_, scaled, 2, 0, 1, 3));
  }

  ggml_tensor* residual(ggml_tensor* x, const std::string& name) {
    auto* h = causal(ggml_silu(c_, normalize(x, name + ".residual.0.gamma")), name + ".residual.2");
    h = causal(ggml_silu(c_, normalize(h, name + ".residual.3.gamma")), name + ".residual.6");
    auto* skip = vae_.convolutions.count(name + ".shortcut") ? conv(x, name + ".shortcut") : x;
    return ggml_add(c_, h, skip);
  }

  // Single-head attention over the pixels of each frame.
  ggml_tensor* attention(ggml_tensor* x, const std::string& name) {
    const int64_t width = x->ne[0], height = x->ne[1], channels = x->ne[2], frames = x->ne[3], pixels = width * height;
    auto* qkv = conv(normalize(x, name + ".norm.gamma"), name + ".to_qkv");
    qkv = ggml_cont(c_, ggml_permute(c_, qkv, 1, 2, 0, 3));  // [3c, width, height, frames]
    qkv = ggml_reshape_3d(c_, qkv, 3 * channels, pixels, frames);
    const auto part = [&](int i) {
      return ggml_cont(c_, ggml_view_3d(c_, qkv, channels, pixels, frames, qkv->nb[1], qkv->nb[2], i * channels * qkv->nb[0]));
    };
    auto* scores = ggml_mul_mat(c_, part(1), part(0));  // [keys, queries, frames]
    auto* weights = ggml_soft_max(c_, ggml_scale(c_, scores, 1.0f / std::sqrt(float(channels))));
    auto* values = ggml_cont(c_, ggml_permute(c_, part(2), 1, 0, 2, 3));
    auto* out = ggml_mul_mat(c_, values, weights);  // [c, queries, frames]
    out = ggml_reshape_4d(c_, out, channels, width, height, frames);
    out = ggml_cont(c_, ggml_permute(c_, out, 2, 0, 1, 3));
    return ggml_add(c_, x, conv(out, name + ".proj"));
  }

  const Model& vae_;
  ggml_context* c_;
  ggml_cgraph* g_;
  Caches& caches_;
  bool first_;
};

}  // namespace

struct WanVae::Impl : Model {
  using Model::Model;
};

WanVae::WanVae(const std::filesystem::path& file, ggml_backend* backend) : impl_(std::make_unique<Impl>(file, backend)) {}
WanVae::~WanVae() = default;
void WanVae::load() { impl_->weights.load(); }
void WanVae::unload() { impl_->weights.unload(); }

std::vector<float> WanVae::decode(const std::vector<float>& latent, int64_t width, int64_t height, int64_t frames,
                                  GpuScratch& scratch, const std::function<void()>& cancel) {
  const int64_t cells = width * height;
  if (latent.size() != size_t(cells * frames * 16)) throw std::runtime_error("Wan latent has the wrong size");
  Caches caches;
  wan::Graph graphs[2];  // the first latent frame's, and every other's
  ggml_tensor *inputs[2], *outputs[2];
  for (int i = 0; i < (frames > 1 ? 2 : 1); ++i) {
    auto& g = graphs[i];
    inputs[i] = wan::input(g.context.get(), GGML_TYPE_F32, width, height, 16, 1);
    outputs[i] = Decoder(*impl_, g, caches, i == 0).run(inputs[i]);
    ggml_set_output(outputs[i]);
    ggml_build_forward_expand(g.graph, outputs[i]);
  }
  wan::Buffer history(ggml_backend_alloc_ctx_tensors(caches.context.get(), impl_->backend), &ggml_backend_buffer_free);
  if (!history) throw std::runtime_error("Wan decoder history does not fit on the device");
  ggml_backend_buffer_clear(history.get(), 0);

  const int64_t total = 4 * frames - 3, plane = 64 * cells;
  std::vector<float> pixels(size_t(plane * 3 * total)), chunk(size_t(cells * 16));
  for (int64_t frame = 0, done = 0; frame < frames; ++frame) {
    if (cancel) cancel();
    const int i = frame > 0;
    if (frame < 2) graphs[i].allocate(impl_->backend, scratch);
    for (int channel = 0; channel < 16; ++channel)
      for (int64_t p = 0; p < cells; ++p)  // the transformer's latents are normalised per channel
        chunk[size_t(channel * cells + p)] =
            latent[size_t((channel * frames + frame) * cells + p)] * kDeviation[channel] + kMean[channel];
    wan::set(inputs[i], chunk.data());
    graphs[i].compute(impl_->backend, scratch);
    const auto decoded = wan::get(outputs[i]);
    std::memcpy(&pixels[size_t(done * 3 * plane)], decoded.data(), decoded.size() * sizeof(float));
    done += outputs[i]->ne[3];
    if (frame == 0) graphs[0].memory.reset();
  }
  return pixels;
}

}  // namespace vc::media

#pragma once

// BiRefNet Lite (ZhengPeng7/BiRefNet_lite): background removal at 1024x1024 on the shared ggml.
// Weights come from tools/convert_birefnet_gguf.py.

#include <ggml-backend.h>
#include <ggml.h>

#include <algorithm>
#include <cstdint>
#include <map>
#include <memory>
#include <string>
#include <vector>

namespace vc::media {

// The graph runs at this fixed size, as the publisher's example does.
inline constexpr int kBirefnetSide = 1024;

struct BirefnetOptions {
  bool gpu = false;             // a CUDA or Metal backend: the graph is built for it
  bool f32_math = false;        // Metal multiplies F32 matrices in F16 unless asked not to
  int tile = 4096;              // output pixels of one gather-and-multiply step
  int threads = 1;              // for the CPU work around the network (resizing and normalising)
  ggml_type quant = GGML_TYPE_COUNT;  // Q8_0 or Q4_0: matrices whose row length divides are quantised on load
};

// Weights, shared by every session.
class BirefnetModel {
 public:
  BirefnetModel(const std::string& path, ggml_backend_t backend, const BirefnetOptions& options);
  ~BirefnetModel();
  BirefnetModel(const BirefnetModel&) = delete;
  BirefnetModel& operator=(const BirefnetModel&) = delete;

  ggml_tensor* get(const std::string& name) const;
  ggml_tensor* find(const std::string& name) const;
  const BirefnetOptions& options() const { return options_; }
  size_t weight_bytes() const;

 private:
  BirefnetOptions options_;
  std::map<std::string, ggml_tensor*> tensors_;
  ggml_context* context_ = nullptr;
  ggml_backend_buffer_t buffer_ = nullptr;
};

// One request at a time: its own graph and working memory, built once.
class BirefnetSession {
 public:
  BirefnetSession(const BirefnetModel& model, ggml_backend_t backend);
  ~BirefnetSession();
  BirefnetSession(const BirefnetSession&) = delete;
  BirefnetSession& operator=(const BirefnetSession&) = delete;

  // 8-bit RGB in, 8-bit alpha of the same size out, with the publisher's pre- and post-processing.
  std::vector<uint8_t> mask(const uint8_t* rgb, int width, int height);
  // The network alone: [3, 1024, 1024] channel-last normalised pixels in, 1024x1024 foreground probabilities out.
  std::vector<float> forward(const std::vector<float>& pixels);
  // Where the time goes: forward() one node at a time, milliseconds by kind of node.
  std::map<std::string, double> profile(const std::vector<float>& pixels);
  size_t working_bytes() const;

 private:
  struct Graph;
  std::unique_ptr<Graph> graph_;
  ggml_backend_t backend_;
  int threads_;
};

// The publisher's preprocessing: Pillow bilinear resize to 1024x1024, then ImageNet normalisation; [3, x, y] order.
std::vector<float> birefnet_pixels(const uint8_t* rgb, int width, int height, int threads = 1);
// Pillow resize of an 8-bit image with `channels` interleaved values per pixel (bilinear, else bicubic).
std::vector<uint8_t> pillow_resize(const uint8_t* pixels, int width, int height, int channels, int new_width,
                                   int new_height, bool bilinear, int threads = 1);

// --- The two graph builders the network is made of, tested on their own by tests/birefnet_sample_test.cc -----------

// The one custom op: a tile of output pixels sampled from a channel-last map.
// src0 [C, W, H] F32 activations. Output [C*k*k, count]: for output pixels first..first+count-1 of an out_w-wide grid, the
// k x k neighbourhood of src0, taps along the column as (ky*k+kx)*C + c, so that "convolution" is one matmul after it.
//   kConv:   the neighbourhood itself (zero outside)
//   kDeform: src1 [2*k*k, count] offsets (dy, dx per tap) and src2 [k*k, count] modulation; bilinear, zero outside
//   kResize: k = 1, bilinear with aligned corners onto the out_w x out_h grid
// On a GPU a conv or deformable gather that feeds an F16-weight matmul is written in F16, which is what that matmul
// reads; on CPU the output is always F32.
// Parameters live in op_params from GGML_INTERNAL_OP_PARAMS; tools/ggml_cuda_birefnet.patch and
// tools/ggml_metal_birefnet.patch read the same seven.
enum SampleMode : int32_t { kConv = 0, kDeform = 1, kResize = 2 };
struct SampleParams {
  int32_t mode, k, pad, stride, first, out_w, out_h;
};
ggml_tensor* birefnet_sample(ggml_context* context, bool gpu, const SampleParams& params, ggml_tensor* x, int count,
                             ggml_type type, ggml_tensor* offsets = nullptr, ggml_tensor* modulation = nullptr);
// ggml's direct convolution, stride 1 and padding k / 2, of a [W, H, C] map by a [C * k * k, OC] matrix (input channel
// fastest, then x, then y), plus an optional [OC] bias. It never writes the k x k patches out; F32 or F16 weights only.
ggml_tensor* birefnet_direct_conv(ggml_context* context, ggml_tensor* weights, ggml_tensor* bias, ggml_tensor* x, int k);
// f over a [W, H, C] map in `stripes` horizontal pieces, so that what f holds in between is that much smaller. Each piece
// carries `halo` rows of its neighbours (f's receptive radius; none beyond the map's edge), cropped from f's output.
// f returns one channel, [W, rows, 1]; the result is [W, H].
template <class F>
ggml_tensor* birefnet_in_stripes(ggml_context* c, ggml_tensor* x, int64_t stripes, int64_t halo, F f) {
  const int64_t w = x->ne[0], h = x->ne[1], rows = h / stripes;
  GGML_ASSERT(h % stripes == 0);
  ggml_tensor* joined = nullptr;
  for (int64_t first = 0; first < h; first += rows) {
    const int64_t above = std::min(halo, first), below = std::min(halo, h - first - rows);
    ggml_tensor* part = f(ggml_cont(c, ggml_view_3d(c, x, w, above + rows + below, x->ne[2], x->nb[1], x->nb[2],
                                                    size_t(first - above) * x->nb[1])));
    part = ggml_cont(c, ggml_view_2d(c, part, w, rows, part->nb[1], size_t(above) * part->nb[1]));
    joined = joined ? ggml_concat(c, joined, part, 1) : part;
  }
  return joined;
}

}  // namespace vc::media

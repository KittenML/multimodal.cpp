#include "birefnet.h"

#include <ggml-alloc.h>
#include <gguf.h>

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <stdexcept>
#include <thread>

namespace vc::media {
namespace {

constexpr const char* kSampleId = "ggml_internal_birefnet_sample";

#if defined(__x86_64__) && defined(__GNUC__) && !defined(__clang__)
#define BIREFNET_CLONES __attribute__((target_clones("avx512f", "avx2,fma", "default")))
#else
#define BIREFNET_CLONES
#endif

#if defined(_MSC_VER) && !defined(__clang__)
#define BIREFNET_INLINE __forceinline
#else
#define BIREFNET_INLINE inline __attribute__((always_inline))
#endif

// out += weight * in, for the valid corner; restrict lets the compiler vectorise the channel loop.
BIREFNET_INLINE void axpy(float* __restrict out, const float* __restrict in, float weight, int n) {
  for (int c = 0; c < n; ++c) out[c] += weight * in[c];
}

BIREFNET_CLONES void sample_rows(const ggml_tensor* dst, int64_t begin, int64_t end) {
  const ggml_tensor* x = dst->src[0];
  SampleParams p;
  std::memcpy(&p, dst->op_params + GGML_INTERNAL_OP_PARAMS, sizeof(p));
  const int C = int(x->ne[0]), W = int(x->ne[1]), H = int(x->ne[2]), k = p.k, taps = k * k;
  const auto* base = static_cast<const float*>(x->data);
  const auto pixel = [&](int y, int u) { return base + (int64_t(y) * W + u) * C; };
  const float scale_y = p.out_h > 1 ? float(H - 1) / float(p.out_h - 1) : 0.0f;
  const float scale_x = p.out_w > 1 ? float(W - 1) / float(p.out_w - 1) : 0.0f;
  for (int64_t i = begin; i < end; ++i) {
    const int index = p.first + int(i), Y = index / p.out_w, X = index % p.out_w;
    auto* out = reinterpret_cast<float*>(static_cast<char*>(dst->data) + i * dst->nb[1]);
    if (p.mode == kConv) {
      for (int ky = 0; ky < k; ++ky)
        for (int kx = 0; kx < k; ++kx, out += C) {
          const int y = Y * p.stride - p.pad + ky, u = X * p.stride - p.pad + kx;
          if (y >= 0 && y < H && u >= 0 && u < W)
            std::memcpy(out, pixel(y, u), size_t(C) * sizeof(float));
          else
            std::memset(out, 0, size_t(C) * sizeof(float));
        }
      continue;
    }
    std::memset(out, 0, size_t(C) * taps * sizeof(float));
    const float* offsets = nullptr;
    const float* modulation = nullptr;
    if (p.mode == kDeform) {
      offsets = reinterpret_cast<const float*>(static_cast<const char*>(dst->src[1]->data) + i * dst->src[1]->nb[1]);
      modulation = reinterpret_cast<const float*>(static_cast<const char*>(dst->src[2]->data) + i * dst->src[2]->nb[1]);
    }
    for (int tap = 0; tap < taps; ++tap, out += C) {
      float y, u, m = 1.0f;
      if (p.mode == kDeform) {
        y = float(Y - p.pad + tap / k) + offsets[2 * tap];
        u = float(X - p.pad + tap % k) + offsets[2 * tap + 1];
        m = modulation[tap];
      } else {
        y = float(Y) * scale_y;
        u = float(X) * scale_x;
      }
      if (!(y > -1.0f && y < float(H) && u > -1.0f && u < float(W))) continue;  // every corner is outside, or NaN
      const float fy = std::floor(y), fu = std::floor(u);
      const int y0 = int(fy), u0 = int(fu);
      const float wy = y - fy, wu = u - fu;
      if (y0 >= 0 && u0 >= 0) axpy(out, pixel(y0, u0), m * (1 - wy) * (1 - wu), C);
      if (y0 >= 0 && u0 + 1 < W) axpy(out, pixel(y0, u0 + 1), m * (1 - wy) * wu, C);
      if (y0 + 1 < H && u0 >= 0) axpy(out, pixel(y0 + 1, u0), m * wy * (1 - wu), C);
      if (y0 + 1 < H && u0 + 1 < W) axpy(out, pixel(y0 + 1, u0 + 1), m * wy * wu, C);
    }
  }
}

// GELU with the exact erf, as torch.nn.GELU. ggml's CPU kernel calls libm's erff once per value (11% of a request here);
// this is Eigen's rational approximation of erf (within 3e-7 of erff), which the compiler vectorises.
BIREFNET_CLONES void gelu_values(float* __restrict out, const float* __restrict in, int64_t n) {
  for (int64_t i = 0; i < n; ++i) {
    float x = in[i] * 0.70710678118654752f;
    x = x > 4.0f ? 4.0f : x < -4.0f ? -4.0f : x;
    const float x2 = x * x;
    float p = -2.72614225801306e-10f;
    p = p * x2 + 2.77068142495902e-08f;
    p = p * x2 - 2.10102402082508e-06f;
    p = p * x2 - 5.69250639462346e-05f;
    p = p * x2 - 7.34990630326855e-04f;
    p = p * x2 - 2.95459980854025e-03f;
    p = p * x2 - 1.60960333262415e-02f;
    float q = -1.45660718464996e-05f;
    q = q * x2 - 2.13374055278905e-04f;
    q = q * x2 - 1.68282697438203e-03f;
    q = q * x2 - 7.37332916720468e-03f;
    q = q * x2 - 1.42647390514189e-02f;
    out[i] = 0.5f * in[i] * (1.0f + x * p / q);
  }
}

void gelu_cpu(ggml_tensor* dst, int ith, int nth, void*) {
  const int64_t n = ggml_nelements(dst), begin = n * ith / nth, end = n * (ith + 1) / nth;
  gelu_values(static_cast<float*>(dst->data) + begin, static_cast<const float*>(dst->src[0]->data) + begin, end - begin);
}

void sample_cpu(ggml_tensor* dst, int ith, int nth, void*) {
  const int64_t count = dst->ne[1];
  sample_rows(dst, count * ith / nth, count * (ith + 1) / nth);
}

}  // namespace

ggml_tensor* birefnet_sample(ggml_context* context, bool gpu, const SampleParams& params, ggml_tensor* x, int count,
                             ggml_type type, ggml_tensor* offsets, ggml_tensor* modulation) {
  ggml_tensor* args[3] = {x, offsets, modulation};
  ggml_tensor* node = ggml_custom_4d(context, type, x->ne[0] * params.k * params.k, count, 1, 1, args, offsets ? 3 : 1,
                                     gpu ? nullptr : sample_cpu, gpu ? 1 : GGML_N_TASKS_MAX,
                                     gpu ? const_cast<char*>(kSampleId) : nullptr);
  std::memcpy(node->op_params + GGML_INTERNAL_OP_PARAMS, &params, sizeof(params));
  return node;
}

ggml_tensor* birefnet_direct_conv(ggml_context* context, ggml_tensor* weights, ggml_tensor* bias, ggml_tensor* x, int k) {
  const int64_t ic = x->ne[2], oc = weights->ne[1];
  ggml_tensor* w = ggml_reshape_4d(context, weights, ic, k, k, oc);
  w = ggml_cont(context, ggml_permute(context, w, 2, 0, 1, 3));  // ggml's kernel layout, [KW, KH, IC, OC]
  ggml_tensor* y = ggml_conv_2d_direct(context, w, x, 1, 1, k / 2, k / 2, 1, 1);
  y->op_params[7] = GGML_PREC_F32;  // else the patched CUDA kernel multiplies F32 in F16 (ggml_cuda_conv2d_f32.patch)
  if (bias) y = ggml_add(context, y, ggml_reshape_4d(context, bias, 1, 1, oc, 1));
  return y;
}

namespace {

// --- Graph ----------------------------------------------------------------------------------------------------------

struct Build {
  ggml_context* c;
  const BirefnetModel& m;
  bool gpu;
  int tile;
  bool direct;  // ggml's direct convolution where the weights allow it
  // Metal multiplies F32 matrices in F16. In the Swin backbone that moves single mask pixels by up to 212 levels of 255
  // (worst-picture IoU 0.9972 against the publisher); with the backbone's matmuls in F32 it is 18 levels and 0.9993.
  bool f32_backbone;
  // Metal's decoder matmuls multiply in F16, so F16 gathers there cost no mask quality and, with F32 weights, save 90 of
  // 319 MiB of working memory and 3% of the time.
  bool half_gathers;

  ggml_tensor* backbone_mul_mat(ggml_tensor* a, ggml_tensor* b) {
    ggml_tensor* y = ggml_mul_mat(c, a, b);
    if (f32_backbone) ggml_prec_set_src(y, GGML_PREC_F32, 1);
    return y;
  }

  // The type to gather in for the matmul with weights `name`: F16 weights on a GPU take F16 inputs as they are, where
  // an F32 gather would be written, read and converted first.
  ggml_type gathered(const std::string& name) const {
    const bool half = m.get(name + ".w")->type == GGML_TYPE_F16 || (half_gathers && name.rfind("bb.", 0) != 0);
    return gpu && half ? GGML_TYPE_F16 : GGML_TYPE_F32;
  }

  ggml_tensor* sample(const SampleParams& p, ggml_tensor* x, int count, ggml_type type, ggml_tensor* offsets = nullptr,
                      ggml_tensor* modulation = nullptr) {
    return birefnet_sample(c, gpu, p, x, count, type, offsets, modulation);
  }

  // Consecutive pieces along dimension 1, joined as a balanced tree (a chain would copy quadratically).
  ggml_tensor* joined(std::vector<ggml_tensor*> parts) {
    while (parts.size() > 1) {
      std::vector<ggml_tensor*> next;
      for (size_t i = 0; i + 1 < parts.size(); i += 2) next.push_back(ggml_concat(c, parts[i], parts[i + 1], 1));
      if (parts.size() % 2) next.push_back(parts.back());
      parts.swap(next);
    }
    return parts[0];
  }

  // f(first, count) -> [O, count] for consecutive tiles.
  // `column` is the values gathered per output pixel. A gather holds at most kGatherValues of them: the widest ones (the
  // 7 x 7 deformable branches) are what a request's peak memory is made of.
  template <class F>
  ggml_tensor* tiled(int64_t total, int64_t column, F f) {
    constexpr int64_t kGatherValues = int64_t(1) << 25;
    const int64_t step = std::min<int64_t>(tile, kGatherValues / column);
    std::vector<ggml_tensor*> parts;
    for (int64_t first = 0; first < total; first += step)
      parts.push_back(f(int(first), int(std::min<int64_t>(step, total - first))));
    return joined(std::move(parts));
  }

  ggml_tensor* gelu(ggml_tensor* x) {
    if (gpu) return ggml_gelu_erf(c, x);
    return ggml_custom_4d(c, GGML_TYPE_F32, x->ne[0], x->ne[1], x->ne[2], x->ne[3], &x, 1, gelu_cpu, GGML_N_TASKS_MAX,
                          nullptr);
  }

  // W @ x + b over the first dimension. W is [inputs, outputs].
  ggml_tensor* linear(const std::string& name, ggml_tensor* x) {
    ggml_tensor* w = m.get(name + ".w");
    ggml_tensor* y = name.rfind("bb.", 0) == 0 ? backbone_mul_mat(w, x) : ggml_mul_mat(c, w, x);
    if (ggml_tensor* bias = m.find(name + ".b")) y = ggml_add(c, y, bias);
    return y;
  }
  ggml_tensor* norm(const std::string& name, ggml_tensor* x) {
    return ggml_add(c, ggml_mul(c, ggml_norm(c, x, 1e-5f), m.get(name + ".w")), m.get(name + ".b"));
  }
  ggml_tensor* flat(ggml_tensor* x) { return ggml_reshape_2d(c, x, x->ne[0], x->ne[1] * x->ne[2]); }
  ggml_tensor* map(ggml_tensor* x, int64_t w, int64_t h) { return ggml_reshape_3d(c, x, x->ne[0], w, h); }

  // Convolution of a [C, W, H] map with an odd k and padding k/2.
  ggml_tensor* conv(const std::string& name, ggml_tensor* x, int k) {
    const int64_t w = x->ne[1], h = x->ne[2];
    if (k == 1) return map(linear(name, flat(x)), w, h);
    if (direct && unquantised(name)) {
      // A copy of the map into [W, H, C] and one back cost far less than writing k * k of its values per pixel.
      ggml_tensor* planar = ggml_cont(c, ggml_permute(c, x, 2, 0, 1, 3));
      return ggml_cont(c, ggml_permute(c, direct_conv(name, planar, k), 1, 2, 0, 3));
    }
    return map(tiled(w * h, x->ne[0] * k * k,
                     [&](int first, int n) {
                       return linear(name, sample({kConv, k, k / 2, 1, first, int(w), int(h)}, x, n, gathered(name)));
                     }),
               w, h);
  }

  bool unquantised(const std::string& name) const { return !ggml_is_quantized(m.get(name + ".w")->type); }
  ggml_tensor* direct_conv(const std::string& name, ggml_tensor* x, int k) {
    return birefnet_direct_conv(c, m.get(name + ".w"), m.find(name + ".b"), x, k);
  }

  ggml_tensor* resize(ggml_tensor* x, int64_t w, int64_t h) {
    if (x->ne[1] == w && x->ne[2] == h) return x;
    return map(tiled(w * h, x->ne[0],
                     [&](int first, int n) {
                       return sample({kResize, 1, 0, 1, first, int(w), int(h)}, x, n, GGML_TYPE_F32);
                     }),
               w, h);
  }

  // ASPPDeformable on 64 channels: four modulated deformable branches (1, 1, 3, 7) and a global average branch,
  // merged by a 1x1 convolution that is applied per branch and summed, so the 1280-channel concatenation never exists.
  ggml_tensor* aspp(const std::string& name, ggml_tensor* x) {
    const int w = int(x->ne[1]), h = int(x->ne[2]);
    ggml_tensor* pixels = flat(x);
    ggml_tensor* sum = nullptr;
    const std::array<int, 4> kernels{1, 1, 3, 7};
    for (int branch = 0; branch < 4; ++branch) {
      const std::string prefix = name + ".a" + std::to_string(branch);
      const int k = kernels[size_t(branch)];
      ggml_tensor* out = tiled(w * h, x->ne[0] * k * k, [&](int first, int n) {
        ggml_tensor* around = k == 1 ? ggml_view_2d(c, pixels, pixels->ne[0], n, pixels->nb[1], size_t(first) * pixels->nb[1])
                                     : sample({kConv, k, k / 2, 1, first, w, h}, x, n, gathered(prefix + ".om"));
        ggml_tensor* om = linear(prefix + ".om", around);  // [3*k*k, n]: offsets, then modulation logits
        const auto rows = [&](int from, int count) {
          return ggml_cont(c, ggml_view_2d(c, om, count, n, om->nb[1], size_t(from) * ggml_type_size(om->type)));
        };
        ggml_tensor* offsets = rows(0, 2 * k * k);
        ggml_tensor* modulation = ggml_scale(c, ggml_sigmoid(c, rows(2 * k * k, k * k)), 2.0f);
        ggml_tensor* sampled =
            sample({kDeform, k, k / 2, 1, first, w, h}, x, n, gathered(prefix + ".reg"), offsets, modulation);
        ggml_tensor* y = ggml_relu(c, linear(prefix + ".reg", sampled));
        return ggml_mul_mat(c, m.get(name + ".merge" + std::to_string(branch) + ".w"), y);
      });
      sum = sum ? ggml_add(c, sum, out) : out;
    }
    ggml_tensor* mean = ggml_mean(c, ggml_cont(c, ggml_transpose(c, pixels)));  // [1, 64]
    ggml_tensor* pooled = ggml_relu(c, linear(name + ".pool", ggml_reshape_2d(c, mean, mean->ne[1], 1)));
    pooled = ggml_add(c, ggml_mul_mat(c, m.get(name + ".merge4.w"), pooled), m.get(name + ".merge.b"));
    return map(ggml_relu(c, ggml_add(c, sum, pooled)), w, h);
  }

  ggml_tensor* block(const std::string& name, ggml_tensor* x) {
    x = ggml_relu(c, conv(name + ".in", x, 3));
    x = aspp(name, x);
    return conv(name + ".out", x, 3);
  }

  // --- Swin-T ---

  ggml_tensor* attention(const std::string& name, ggml_tensor* x, int heads, ggml_tensor* shift_mask) {
    const int64_t channels = x->ne[0], tokens = x->ne[1], windows = x->ne[2], d = channels / heads;
    ggml_tensor* qkv = linear(name + ".qkv", x);  // [3C, 49, windows]
    // q, k or v as a strided view of qkv, [d, heads, 49, windows], so that one copy puts it in the matmul's layout.
    const auto part = [&](int index) {
      return ggml_view_4d(c, qkv, d, heads, tokens, windows, size_t(d) * qkv->nb[0], qkv->nb[1], qkv->nb[2],
                          size_t(index * channels) * qkv->nb[0]);
    };
    const auto by_head = [&](ggml_tensor* v) {  // [d, 49, heads * windows]
      return ggml_reshape_3d(c, ggml_cont(c, ggml_permute(c, v, 0, 2, 1, 3)), d, tokens, heads * windows);
    };
    ggml_tensor* q = by_head(part(0));
    ggml_tensor* k = by_head(part(1));
    ggml_tensor* v = ggml_reshape_3d(c, ggml_cont(c, ggml_permute(c, part(2), 1, 2, 0, 3)), tokens, d, heads * windows);
    ggml_tensor* weights = ggml_scale(c, backbone_mul_mat(k, q), 1.0f / std::sqrt(float(d)));  // [keys, queries, ...]
    weights = ggml_reshape_4d(c, weights, tokens, tokens, heads, windows);
    weights = ggml_add(c, weights, ggml_reshape_4d(c, m.get(name + ".rpb"), tokens, tokens, heads, 1));
    if (shift_mask) weights = ggml_add(c, weights, shift_mask);
    weights = ggml_soft_max_inplace(c, ggml_reshape_3d(c, weights, tokens, tokens, heads * windows));
    ggml_tensor* out = backbone_mul_mat(v, weights);  // [d, queries, heads * windows]
    out = ggml_reshape_4d(c, out, d, tokens, heads, windows);
    out = ggml_reshape_3d(c, ggml_cont(c, ggml_permute(c, out, 0, 2, 1, 3)), channels, tokens, windows);
    return linear(name + ".proj", out);
  }

  // [C, W, H] -> same, one Swin block with 7x7 windows, shifted by 3 on odd blocks.
  ggml_tensor* swin_block(const std::string& name, ggml_tensor* x, int heads, bool shifted) {
    constexpr int window = 7;
    const int64_t channels = x->ne[0], w = x->ne[1], h = x->ne[2];
    const int64_t pw = (w + window - 1) / window * window, ph = (h + window - 1) / window * window;
    const int64_t nx = pw / window, ny = ph / window;
    ggml_tensor* y = norm(name + ".n1", x);
    if (pw != w || ph != h) y = ggml_pad(c, y, 0, int(pw - w), int(ph - h), 0);
    if (shifted) y = ggml_roll(c, y, 0, -window / 2, -window / 2, 0);
    // [C*7 (ix), nx, 7 (iy), ny] -> [C, iy*7+ix, ny*nx]
    y = ggml_reshape_4d(c, y, channels * window, nx, window, ny);
    y = ggml_reshape_3d(c, ggml_cont(c, ggml_permute(c, y, 0, 2, 1, 3)), channels, window * window, nx * ny);
    y = attention(name, y, heads, shifted ? m.get("mask." + std::to_string(w)) : nullptr);
    y = ggml_reshape_4d(c, y, channels * window, window, nx, ny);
    y = ggml_reshape_3d(c, ggml_cont(c, ggml_permute(c, y, 0, 2, 1, 3)), channels, pw, ph);
    if (shifted) y = ggml_roll(c, y, 0, window / 2, window / 2, 0);
    if (pw != w || ph != h) y = ggml_cont(c, ggml_view_3d(c, y, channels, w, h, y->nb[1], y->nb[2], 0));
    x = ggml_add(c, x, y);
    ggml_tensor* z = gelu(linear(name + ".fc1", norm(name + ".n2", x)));
    return ggml_add(c, x, linear(name + ".fc2", z));
  }

  // [3, S, S] -> four feature maps [96 << i, S >> (2 + i), ...]
  std::array<ggml_tensor*, 4> backbone(ggml_tensor* image) {
    const int64_t side = image->ne[1] / 4;
    ggml_tensor* x = tiled(side * side, image->ne[0] * 16, [&](int first, int n) {
      return linear("bb.patch",
                    sample({kConv, 4, 0, 4, first, int(side), int(side)}, image, n, gathered("bb.patch")));
    });
    x = norm("bb.patch.norm", map(x, side, side));
    std::array<ggml_tensor*, 4> features{};
    constexpr std::array<int, 4> depths{2, 2, 6, 2}, heads{3, 6, 12, 24};
    for (int stage = 0; stage < 4; ++stage) {
      const std::string name = "bb." + std::to_string(stage);
      for (int i = 0; i < depths[size_t(stage)]; ++i)
        x = swin_block(name + "." + std::to_string(i), x, heads[size_t(stage)], i % 2 != 0);
      features[size_t(stage)] = norm(name + ".outnorm", x);
      if (stage == 3) break;
      // Patch merging: [C*2 (px), W/2, 2 (py), H/2] -> [4C, W/2, H/2]
      const int64_t channels = x->ne[0], w = x->ne[1] / 2, h = x->ne[2] / 2;
      x = ggml_reshape_4d(c, x, channels * 2, w, 2, h);
      x = ggml_reshape_3d(c, ggml_cont(c, ggml_permute(c, x, 0, 2, 1, 3)), channels * 4, w, h);
      x = linear(name + ".down", norm(name + ".down.norm", x));
    }
    return features;
  }

  // The publisher's image2patches: [3, 1024, 1024] -> [3*G*G, 1024/G, 1024/G], channel c + 3*(wg + G*hg).
  ggml_tensor* patches(ggml_tensor* image, int64_t g) {
    if (g == 1) return image;
    const int64_t r = image->ne[1] / g;
    ggml_tensor* x = ggml_reshape_4d(c, image, 3 * r, g, r, g);                            // [3*w, wg, h, hg]
    x = ggml_cont(c, ggml_permute(c, x, 0, 2, 1, 3));                                      // [3*w, h, wg, hg]
    x = ggml_reshape_3d(c, x, 3, r * r, g * g);                                            // [3, w*h, grid]
    x = ggml_cont(c, ggml_permute(c, x, 0, 2, 1, 3));                                      // [3, grid, w*h]
    return ggml_reshape_3d(c, x, 3 * g * g, r, r);
  }

  // SimpleConvs of the decoder's image input.
  ggml_tensor* image_input(int n, ggml_tensor* image, int64_t g) {
    return conv("ipt" + std::to_string(n) + ".out", conv("ipt" + std::to_string(n) + ".in", patches(image, g), 3), 3);
  }

  ggml_tensor* gradient_attention(int n, ggml_tensor* p) {
    const std::string name = "gdt" + std::to_string(n);
    ggml_tensor* g = ggml_relu(c, conv(name + ".conv", p, 3));
    return ggml_mul(c, p, ggml_sigmoid(c, conv(name + ".attn", g, 1)));
  }

  ggml_tensor* network(ggml_tensor* image) {
    const int64_t side = image->ne[1];
    auto full = backbone(image);
    auto half = backbone(resize(image, side / 2, side / 2));
    std::array<ggml_tensor*, 4> x{};
    for (size_t i = 0; i < 4; ++i) x[i] = ggml_concat(c, full[i], resize(half[i], full[i]->ne[1], full[i]->ne[2]), 0);
    const int64_t s = x[3]->ne[1];
    ggml_tensor* top = ggml_concat(c, ggml_concat(c, resize(x[0], s, s), resize(x[1], s, s), 0),
                                   ggml_concat(c, resize(x[2], s, s), x[3], 0), 0);
    top = block("sq", top);

    ggml_tensor* p = block("d4", ggml_concat(c, top, image_input(5, image, 32), 0));
    int level = 4;
    for (int stage = 2; stage >= 0; --stage, --level) {  // decoder blocks 3, 2, 1
      p = gradient_attention(level, p);
      ggml_tensor* lateral = conv("lat" + std::to_string(level), x[size_t(stage)], 1);
      ggml_tensor* up = ggml_add(c, resize(p, lateral->ne[1], lateral->ne[2]), lateral);
      const int64_t grid = side / lateral->ne[1];
      p = block("d" + std::to_string(level - 1), ggml_concat(c, up, image_input(level, image, grid), 0));
    }
    // conv_out1 is linear and bilinear upsampling works channel by channel, so its half that reads the upsampled
    // decoder output is applied before upsampling: 1 channel is resized instead of 96, and ipt1 is never kept whole.
    ggml_tensor* coarse = map(ggml_mul_mat(c, m.get("final.up.w"), flat(p)), p->ne[1], p->ne[2]);
    ggml_tensor* logits = resize(coarse, side, side);
    ggml_tensor* fine = nullptr;
    if (direct && unquantised("ipt1.in") && unquantised("ipt1.out") && unquantised("final.ipt")) {
      // The full-resolution path stays [W, H, C] from the image to its one-channel output: no gathered patches, and no
      // 1024 x 1024 x 64 map joined from tiles. It runs in four horizontal stripes, so that the 64-channel map and the
      // convolution's own scratch are a quarter of the size; two 3 x 3 layers need two rows of the neighbouring stripe.
      ggml_tensor* planar = ggml_cont(c, ggml_permute(c, image, 2, 0, 1, 3));
      fine = birefnet_in_stripes(c, planar, 4, 2, [&](ggml_tensor* x) {
        return direct_conv("final.ipt", direct_conv("ipt1.out", direct_conv("ipt1.in", x, 3), 3), 1);
      });
    } else {
      ggml_tensor* hidden = conv("ipt1.in", image, 3);
      fine = tiled(side * side, hidden->ne[0] * 9, [&](int first, int n) {
        ggml_tensor* y = linear(
            "ipt1.out", sample({kConv, 3, 1, 1, first, int(side), int(side)}, hidden, n, gathered("ipt1.out")));
        return ggml_mul_mat(c, m.get("final.ipt.w"), y);
      });
    }
    logits = ggml_add(c, logits, ggml_reshape_3d(c, fine, 1, side, side));  // one channel: both layouts are alike
    return ggml_sigmoid(c, ggml_add(c, logits, m.get("final.b")));
  }
};

std::vector<float> window_mask(int side) {
  constexpr int window = 7, shift = 3;
  const int padded = (side + window - 1) / window * window, n = padded / window;
  const auto region = [&](int i) { return i < padded - window ? 0 : i < padded - shift ? 1 : 2; };
  std::vector<float> mask(size_t(n) * n * 49 * 49);
  float* out = mask.data();
  for (int wy = 0; wy < n; ++wy)
    for (int wx = 0; wx < n; ++wx) {
      std::array<int, 49> label{};
      for (int i = 0; i < 49; ++i) label[size_t(i)] = 3 * region(wy * window + i / window) + region(wx * window + i % window);
      for (int q = 0; q < 49; ++q)
        for (int k = 0; k < 49; ++k) *out++ = label[size_t(q)] == label[size_t(k)] ? 0.0f : -100.0f;
    }
  return mask;
}

}  // namespace

// --- Weights --------------------------------------------------------------------------------------------------------

BirefnetModel::BirefnetModel(const std::string& path, ggml_backend_t backend, const BirefnetOptions& options)
    : options_(options) {
  ggml_context* meta = nullptr;
  gguf_init_params params{true, &meta};
  std::unique_ptr<gguf_context, void (*)(gguf_context*)> gguf(gguf_init_from_file(path.c_str(), params), gguf_free);
  if (!gguf) throw std::runtime_error("cannot read " + path);
  std::unique_ptr<ggml_context, void (*)(ggml_context*)> meta_owner(meta, ggml_free);
  std::unique_ptr<std::FILE, int (*)(std::FILE*)> file(std::fopen(path.c_str(), "rb"), std::fclose);
  const int64_t count = gguf_get_n_tensors(gguf.get());
  const std::array<int, 5> sides{256, 128, 64, 32, 16};
  context_ = ggml_init({ggml_tensor_overhead() * size_t(count + int64_t(sides.size())), nullptr, true});

  std::vector<std::pair<ggml_tensor*, ggml_tensor*>> pending;  // destination, source description
  for (int64_t i = 0; i < count; ++i) {
    const char* name = gguf_get_tensor_name(gguf.get(), i);
    ggml_tensor* source = ggml_get_tensor(meta, name);
    ggml_type type = source->type;
    const std::string n = name;
    if (options_.quant != GGML_TYPE_COUNT && n.size() > 2 && n.compare(n.size() - 2, 2, ".w") == 0 &&
        ggml_n_dims(source) == 2 && source->ne[0] % ggml_blck_size(options_.quant) == 0)
      type = options_.quant;
    ggml_tensor* tensor = ggml_new_tensor(context_, type, ggml_n_dims(source), source->ne);
    tensors_[n] = tensor;
    pending.emplace_back(tensor, source);
  }
  std::vector<std::pair<ggml_tensor*, int>> masks;
  for (int side : sides) {
    const int64_t n = (side + 6) / 7;
    ggml_tensor* tensor = ggml_new_tensor_4d(context_, GGML_TYPE_F32, 49, 49, 1, n * n);
    tensors_["mask." + std::to_string(side)] = tensor;
    masks.emplace_back(tensor, side);
  }
  buffer_ = ggml_backend_alloc_ctx_tensors(context_, backend);
  if (!buffer_) throw std::runtime_error("cannot allocate the weights");
  ggml_backend_buffer_set_usage(buffer_, GGML_BACKEND_BUFFER_USAGE_WEIGHTS);

  std::vector<char> raw, quantised;
  for (auto& [tensor, source] : pending) {
    const int64_t index = gguf_find_tensor(gguf.get(), ggml_get_name(source));
    raw.resize(ggml_nbytes(source));
    std::fseek(file.get(), long(gguf_get_data_offset(gguf.get()) + gguf_get_tensor_offset(gguf.get(), index)), SEEK_SET);
    if (std::fread(raw.data(), 1, raw.size(), file.get()) != raw.size()) throw std::runtime_error("short read: " + path);
    if (tensor->type == source->type) {
      ggml_backend_tensor_set(tensor, raw.data(), 0, raw.size());
      continue;
    }
    if (source->type != GGML_TYPE_F32) throw std::runtime_error("quantise from an F32 file");
    quantised.resize(ggml_nbytes(tensor));
    ggml_quantize_chunk(tensor->type, reinterpret_cast<const float*>(raw.data()), quantised.data(), 0, tensor->ne[1],
                        tensor->ne[0], nullptr);
    ggml_backend_tensor_set(tensor, quantised.data(), 0, quantised.size());
  }
  for (auto& [tensor, side] : masks) {
    const auto mask = window_mask(side);
    ggml_backend_tensor_set(tensor, mask.data(), 0, mask.size() * sizeof(float));
  }
}

BirefnetModel::~BirefnetModel() {
  ggml_backend_buffer_free(buffer_);
  ggml_free(context_);
}

ggml_tensor* BirefnetModel::find(const std::string& name) const {
  const auto it = tensors_.find(name);
  return it == tensors_.end() ? nullptr : it->second;
}
ggml_tensor* BirefnetModel::get(const std::string& name) const {
  if (ggml_tensor* tensor = find(name)) return tensor;
  throw std::runtime_error("the model file has no tensor " + name);
}
size_t BirefnetModel::weight_bytes() const { return ggml_backend_buffer_get_size(buffer_); }

// --- Session --------------------------------------------------------------------------------------------------------

struct BirefnetSession::Graph {
  ggml_context* context = nullptr;
  ggml_cgraph* graph = nullptr;
  ggml_gallocr_t alloc = nullptr;
  ggml_tensor* input = nullptr;
  ggml_tensor* output = nullptr;
  ~Graph() {
    if (alloc) ggml_gallocr_free(alloc);
    if (context) ggml_free(context);
  }
};

BirefnetSession::BirefnetSession(const BirefnetModel& model, ggml_backend_t backend)
    : graph_(std::make_unique<Graph>()), backend_(backend), threads_(model.options().threads) {
  constexpr size_t kNodes = 32768;
  Graph& g = *graph_;
  g.context = ggml_init({2 * kNodes * ggml_tensor_overhead() + ggml_graph_overhead_custom(kNodes, false), nullptr, true});
  g.input = ggml_new_tensor_3d(g.context, GGML_TYPE_F32, 3, kBirefnetSide, kBirefnetSide);
  ggml_set_input(g.input);
  // Metal's convolution multiplies in F16 whatever it is asked, so F32 maths means gathers and matmuls.
  const bool metal = std::strncmp(ggml_backend_name(backend), "MTL", 3) == 0;
  // Only Metal reads f32_math: the CUDA backend refuses a matmul that asks for F32 sources.
  const bool f32_math = metal && model.options().f32_math;
  Build build{g.context, model, model.options().gpu, model.options().tile, model.options().gpu && !f32_math,
              metal && model.get("bb.patch.w")->type == GGML_TYPE_F32, metal && !f32_math};
  g.output = build.network(g.input);
  ggml_set_output(g.output);
  g.graph = ggml_new_graph_custom(g.context, kNodes, false);
  ggml_build_forward_expand(g.graph, g.output);
  if (f32_math)
    for (int i = 0; i < ggml_graph_n_nodes(g.graph); ++i)
      if (ggml_tensor* node = ggml_graph_node(g.graph, i); node->op == GGML_OP_MUL_MAT)
        ggml_prec_set_src(node, GGML_PREC_F32, 1);
  for (int i = 0; i < ggml_graph_n_nodes(g.graph); ++i)
    if (!ggml_backend_supports_op(backend, ggml_graph_node(g.graph, i)))
      throw std::runtime_error(std::string("the backend cannot run ") + ggml_op_desc(ggml_graph_node(g.graph, i)));
  g.alloc = ggml_gallocr_new(ggml_backend_get_default_buffer_type(backend));
  if (!ggml_gallocr_alloc_graph(g.alloc, g.graph)) throw std::runtime_error("cannot allocate the graph's memory");
}

BirefnetSession::~BirefnetSession() = default;

size_t BirefnetSession::working_bytes() const { return ggml_gallocr_get_buffer_size(graph_->alloc, 0); }

std::vector<float> BirefnetSession::forward(const std::vector<float>& pixels) {
  Graph& g = *graph_;
  if (pixels.size() != size_t(ggml_nelements(g.input))) throw std::invalid_argument("BiRefNet input size differs");
  ggml_backend_tensor_set(g.input, pixels.data(), 0, pixels.size() * sizeof(float));
  if (ggml_backend_graph_compute(backend_, g.graph) != GGML_STATUS_SUCCESS)
    throw std::runtime_error("BiRefNet graph failed");
  std::vector<float> out(size_t(ggml_nelements(g.output)));
  ggml_backend_tensor_get(g.output, out.data(), 0, out.size() * sizeof(float));
  return out;
}

namespace {

struct Timing {
  std::map<std::string, double> total;
  std::chrono::steady_clock::time_point start;
};

std::string kind_of(const ggml_tensor* node) {
  if (node->op == GGML_OP_MUL_MAT)
    return "mul_mat " + std::to_string(node->src[0]->ne[0]) + "x" + std::to_string(node->src[0]->ne[1]) +
           (node->src[0]->ne[2] > 1 ? " batched" : "");
  if (node->op != GGML_OP_CUSTOM) return ggml_op_desc(node);
  SampleParams p;
  std::memcpy(&p, node->op_params + GGML_INTERNAL_OP_PARAMS, sizeof(p));
  if (p.k == 0) return "gelu (custom)";
  return std::string("sample ") + (p.mode == kConv ? "conv" : p.mode == kDeform ? "deform" : "resize") + " k" +
         std::to_string(p.k);
}

}  // namespace

std::map<std::string, double> BirefnetSession::profile(const std::vector<float>& pixels) {
  // The allocator reuses the input's memory once the graph has read it, so it has to be written again.
  ggml_backend_tensor_set(graph_->input, pixels.data(), 0, pixels.size() * sizeof(float));
  // A scheduler wants the CPU as its last backend; every node stays where the graph was allocated.
  std::vector<ggml_backend_t> backends{backend_};
  std::unique_ptr<ggml_backend, void (*)(ggml_backend_t)> cpu(nullptr, ggml_backend_free);
  if (ggml_backend_dev_type(ggml_backend_get_device(backend_)) != GGML_BACKEND_DEVICE_TYPE_CPU) {
    cpu.reset(ggml_backend_init_by_type(GGML_BACKEND_DEVICE_TYPE_CPU, nullptr));
    backends.push_back(cpu.get());
  }
  std::unique_ptr<ggml_backend_sched, void (*)(ggml_backend_sched_t)> sched(
      ggml_backend_sched_new(backends.data(), nullptr, int(backends.size()), 32768, false, false),
      ggml_backend_sched_free);
  Timing timing;
  ggml_backend_sched_set_eval_callback(
      sched.get(),
      [](ggml_tensor* node, bool ask, void* user) {
        auto& t = *static_cast<Timing*>(user);
        if (ask)
          t.start = std::chrono::steady_clock::now();
        else
          t.total[kind_of(node)] +=
              std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t.start).count();
        return true;
      },
      &timing);
  if (ggml_backend_sched_graph_compute(sched.get(), graph_->graph) != GGML_STATUS_SUCCESS)
    throw std::runtime_error("BiRefNet graph failed");
  return timing.total;
}

std::vector<uint8_t> BirefnetSession::mask(const uint8_t* rgb, int width, int height) {
  const auto probability = forward(birefnet_pixels(rgb, width, height, threads_));
  // torchvision's ToPILImage truncates x * 255, then the publisher's PIL resize is bicubic.
  std::vector<uint8_t> square(probability.size());
  for (size_t i = 0; i < square.size(); ++i)
    square[i] = uint8_t(std::clamp(probability[i] * 255.0f, 0.0f, 255.0f));
  return pillow_resize(square.data(), kBirefnetSide, kBirefnetSide, 1, width, height, false, threads_);
}

// --- Pre- and post-processing ---------------------------------------------------------------------------------------

namespace {

constexpr int kFilterBits = 22;  // Pillow's fixed point

// work(begin, end) over [0, count), on up to `threads` threads.
template <class Work>
void in_parallel(int threads, int count, const Work& work) {
  const int n = std::max(1, std::min(threads, count));
  std::vector<std::thread> others;
  for (int t = 1; t < n; ++t)
    others.emplace_back([&work, count, n, t] { work(int(int64_t(count) * t / n), int(int64_t(count) * (t + 1) / n)); });
  work(0, count / n);
  for (auto& thread : others) thread.join();
}

// One pass of Pillow's resample along one axis: `count` samples -> `target`, `lines` independent lines.
void resample(const uint8_t* in, uint8_t* out, int count, int target, int lines, int channels, ptrdiff_t in_step,
              ptrdiff_t in_line, ptrdiff_t out_step, ptrdiff_t out_line, bool bilinear, int threads) {
  const double scale = double(count) / target, filter_scale = std::max(scale, 1.0);
  const double support = (bilinear ? 1.0 : 2.0) * filter_scale;
  const auto kernel = [&](double x) {
    x = std::abs(x);
    if (bilinear) return x < 1 ? 1 - x : 0.0;
    if (x < 1) return (1.5 * x - 2.5) * x * x + 1;
    return x < 2 ? (((x - 5) * x + 8) * x - 4) * -0.5 : 0.0;
  };
  struct Taps {
    int first;
    std::vector<int> weight;
  };
  std::vector<Taps> taps(static_cast<size_t>(target));
  for (int i = 0; i < target; ++i) {
    const double center = (i + 0.5) * scale;
    const int first = std::max(0, int(center - support + 0.5)), last = std::min(count, int(center + support + 0.5));
    std::vector<double> weight(size_t(last - first));
    double sum = 0;
    for (int j = first; j < last; ++j) sum += weight[size_t(j - first)] = kernel((j - center + 0.5) / filter_scale);
    std::vector<int>& fixed = taps[size_t(i)].weight;
    taps[size_t(i)].first = first;
    fixed.resize(weight.size());
    for (size_t j = 0; j < weight.size(); ++j) {
      const double v = weight[j] / sum * (1 << kFilterBits);
      fixed[j] = int(v < 0 ? v - 0.5 : v + 0.5);
    }
  }
  const auto one = [&](int i, int line) {
    const Taps& t = taps[size_t(i)];
    for (int c = 0; c < channels; ++c) {
      int value = 1 << (kFilterBits - 1);
      const uint8_t* source = in + line * in_line + t.first * in_step + c;
      for (size_t j = 0; j < t.weight.size(); ++j) value += source[ptrdiff_t(j) * in_step] * t.weight[j];
      out[line * out_line + i * out_step + c] = uint8_t(std::clamp(value >> kFilterBits, 0, 255));
    }
  };
  in_parallel(threads, lines, [&](int begin, int end) {
    if (in_step < in_line) {  // horizontal: one row at a time
      for (int line = begin; line < end; ++line)
        for (int i = 0; i < target; ++i) one(i, line);
    } else {  // vertical: one output row at a time across the columns
      for (int i = 0; i < target; ++i)
        for (int line = begin; line < end; ++line) one(i, line);
    }
  });
}

}  // namespace

std::vector<uint8_t> pillow_resize(const uint8_t* pixels, int width, int height, int channels, int new_width,
                                   int new_height, bool bilinear, int threads) {
  std::vector<uint8_t> image(pixels, pixels + size_t(width) * height * channels);
  int w = width, h = height;
  const auto horizontal = [&] {
    if (w == new_width) return;
    std::vector<uint8_t> out(size_t(new_width) * h * channels);
    resample(image.data(), out.data(), w, new_width, h, channels, channels, ptrdiff_t(w) * channels, channels,
             ptrdiff_t(new_width) * channels, bilinear, threads);
    image.swap(out);
    w = new_width;
  };
  const auto vertical = [&] {
    if (h == new_height) return;
    std::vector<uint8_t> out(size_t(w) * new_height * channels);
    resample(image.data(), out.data(), h, new_height, w, channels, ptrdiff_t(w) * channels, channels,
             ptrdiff_t(w) * channels, channels, bilinear, threads);
    image.swap(out);
    h = new_height;
  };
  // Pillow 13 runs the vertical pass first when it shrinks while the horizontal pass enlarges (8-bit rounding between
  // the passes makes the order visible).
  if (new_width > width && new_height < height) {
    vertical();
    horizontal();
  } else {
    horizontal();
    vertical();
  }
  return image;
}

std::vector<float> birefnet_pixels(const uint8_t* rgb, int width, int height, int threads) {
  const auto square = pillow_resize(rgb, width, height, 3, kBirefnetSide, kBirefnetSide, true, threads);
  constexpr std::array<float, 3> mean{0.485f, 0.456f, 0.406f}, deviation{0.229f, 0.224f, 0.225f};
  float table[3][256];
  for (int c = 0; c < 3; ++c)
    for (int v = 0; v < 256; ++v) table[c][v] = (float(v) / 255.0f - mean[size_t(c)]) / deviation[size_t(c)];
  std::vector<float> out(square.size());
  in_parallel(threads, int(square.size() / 3), [&](int begin, int end) {
    for (size_t i = size_t(begin) * 3; i < size_t(end) * 3; i += 3)
      for (int c = 0; c < 3; ++c) out[i + c] = table[c][square[i + c]];
  });
  return out;
}

}  // namespace vc::media

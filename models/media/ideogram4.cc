// Ideogram 4.6 dev, as in the publisher's src/ideogram4/{pipeline,modeling}_ideogram4_6.py, scheduler.py and snapback.py.
// The packed sequence is [text][reference tokens][image tokens], one sample, everything attends to everything.
#include "ideogram4.h"

#include "cpu_gemm.h"
#include "dit_ops.h"
#include "fast_f16_sums.h"
#include "flux_image_3_text.h"
#include "flux_image_3_vae.h"
#include "ggml_cpu_backend.h"
#include "gpu_scratch.h"
#include "graph_cancellation.h"
#include "minimax_h3_weights.h"
#include "qwen_image_21_preprocess.h"
#include "single_stream_dit.h"
#include "vc/portable_random.h"

#include <ggml-alloc.h>
#include <ggml.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <limits>
#include <map>
#include <numbers>
#include <numeric>
#include <random>
#include <stdexcept>

namespace vc::media {
namespace {

using dit::Block, dit::Buffer, dit::Context, dit::Weights, dit::context, dit::linear, dit::run_block;
using Allocator = std::unique_ptr<ggml_gallocr, decltype(&ggml_gallocr_free)>;
using Backend = std::unique_ptr<ggml_backend, decltype(&ggml_backend_free)>;

constexpr int64_t kWidth = 4608, kHead = 256, kLatent = 32, kToken = 4 * kLatent, kReferenceToken = 16 * kLatent;
constexpr int64_t kTextWidth = 4096, kTaps = 13;
constexpr int kLayers = 34;
constexpr size_t kMaxTextTokens = 2048;
constexpr int64_t kMaxReferenceTokens = 20480, kImagePosition = 65536;
constexpr int64_t kRows = 24576;  // of the widest matrix, the two feed-forward inputs joined
constexpr size_t kWorkspace = size_t(3) << 30;  // beside the weights while a 1024 picture is made

double now() { return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count(); }

float bfloat16(float value) { return ggml_bf16_to_fp32(ggml_fp32_to_bf16(value)); }

ggml_tensor* input_tensor(ggml_context* c, int64_t a, int64_t b = 1, int64_t d = 1) {
  auto* result = ggml_new_tensor_3d(c, GGML_TYPE_F32, a, b, d);
  ggml_set_input(result);
  return result;
}

void set(ggml_tensor* tensor, const std::vector<float>& values) {
  if (values.size() * sizeof(float) != ggml_nbytes(tensor)) throw std::logic_error("Ideogram input size");
  ggml_backend_tensor_set(tensor, values.data(), 0, ggml_nbytes(tensor));
}

std::vector<float> get(ggml_tensor* tensor) {
  std::vector<float> result(size_t(ggml_nelements(tensor)));
  ggml_backend_tensor_get(tensor, result.data(), 0, ggml_nbytes(tensor));
  return result;
}

// Inverse of the standard normal CDF (torch.special.ndtri): Acklam's rational fit and one Halley step.
double normal_quantile(double p) {
  if (p <= 0) return -std::numeric_limits<double>::infinity();
  if (p >= 1) return std::numeric_limits<double>::infinity();
  static constexpr double a[] = {-3.969683028665376e+01, 2.209460984245205e+02, -2.759285104469687e+02,
                                 1.383577518672690e+02,  -3.066479806614716e+01, 2.506628277459239e+00};
  static constexpr double b[] = {-5.447609879822406e+01, 1.615858368580409e+02, -1.556989798598866e+02,
                                 6.680131188771972e+01, -1.328068155288572e+01};
  static constexpr double c[] = {-7.784894002430293e-03, -3.223964580411365e-01, -2.400758277161838e+00,
                                 -2.549732539343734e+00, 4.374664141464968e+00,  2.938163982698783e+00};
  static constexpr double d[] = {7.784695709041462e-03, 3.224671290700398e-01, 2.445134137142996e+00,
                                 3.754408661907416e+00};
  const auto tail = [&](double q) {
    return (((((c[0] * q + c[1]) * q + c[2]) * q + c[3]) * q + c[4]) * q + c[5]) /
           ((((d[0] * q + d[1]) * q + d[2]) * q + d[3]) * q + 1);
  };
  double x;
  if (p < 0.02425) x = tail(std::sqrt(-2 * std::log(p)));
  else if (p > 1 - 0.02425) x = -tail(std::sqrt(-2 * std::log(1 - p)));
  else {
    const double q = p - 0.5, r = q * q;
    x = (((((a[0] * r + a[1]) * r + a[2]) * r + a[3]) * r + a[4]) * r + a[5]) * q /
        (((((b[0] * r + b[1]) * r + b[2]) * r + b[3]) * r + b[4]) * r + 1);
  }
  const double error = 0.5 * std::erfc(-x / std::numbers::sqrt2) - p;
  const double u = error * std::sqrt(2 * std::numbers::pi) * std::exp(x * x / 2);
  return x - u / (1 + x * u / 2);
}

// The input of the publisher's Ideogram4_6EmbedScalar: t rounded to BF16, then sines and cosines of 10000 t.
std::vector<float> time_embedding(float t) {
  constexpr int half = kWidth / 2;
  const float scaled = 1e4f * bfloat16(t), step = float(std::log(1e4) / (half - 1));
  std::vector<float> result(kWidth);
  for (int i = 0; i < half; ++i) {
    const float angle = scaled * std::exp(float(i) * -step);
    result[i] = std::sin(angle), result[half + i] = std::cos(angle);
  }
  return result;
}

using Position = std::array<int32_t, 3>;  // temporal, height, width

// cos and sin, [kHead / 2, 1, tokens] each, of the publisher's Ideogram4_6MRoPE: the temporal position, except that below
// 60 the interleaved pattern takes the height (1 mod 3) and the width (2 mod 3).
std::pair<std::vector<float>, std::vector<float>> rope(const std::vector<Position>& positions) {
  constexpr int half = kHead / 2;
  std::array<float, half> inverse;
  for (int i = 0; i < half; ++i) inverse[i] = 1.0f / std::pow(5e6f, float(2 * i) / float(kHead));
  std::vector<float> cosine(positions.size() * half), sine(cosine.size());
  for (size_t n = 0; n < positions.size(); ++n)
    for (int i = 0; i < half; ++i) {
      const float angle = inverse[i] * float(positions[n][i < 60 ? i % 3 : 0]);
      // The publisher casts both tables to the transformer's BF16.
      cosine[n * half + i] = bfloat16(std::cos(angle)), sine[n * half + i] = bfloat16(std::sin(angle));
    }
  return {std::move(cosine), std::move(sine)};
}

// The publisher's supported sizes: every reference keeps its 8192 a side; the output stops at 4096, as the server does.
void check_size(const std::string& name, int width, int height, int side) {
  if (std::min(width, height) < 256 || std::max(width, height) > side || int64_t(width) * height > 4096 * 4096 ||
      std::max(width, height) > 6 * std::min(width, height))
    throw std::invalid_argument(name + " is " + std::to_string(width) + "x" + std::to_string(height) + ": sides from 256 to " +
                                std::to_string(side) + ", at most 4096x4096 pixels, aspect at most 6:1");
}

// A reference's size on the token grid: multiples of 32, scaled down when above 4096x4096 pixels.
QwenImage21Extent snapped(QwenImage21Extent size) {
  const double scale = std::min(1.0, std::sqrt(4096.0 * 4096.0 / (double(size.width) * size.height)));
  const auto side = [&](int length) { return std::max(32, int(length * scale) / 32 * 32); };
  return {side(size.width), side(size.height)};
}

std::vector<uint8_t> rgb_of(const std::vector<uint8_t>& rgba) {
  std::vector<uint8_t> result(rgba.size() / 4 * 3);
  for (size_t i = 0; i < rgba.size() / 4; ++i) std::copy_n(&rgba[i * 4], 3, &result[i * 3]);
  return result;
}

// ---- snapback: the parts of OpenCV that the publisher's diff_snapback uses ----

// cv2.GaussianBlur of a float image with ksize (0, 0): 8 sigma + 1 taps, reflected borders that skip the edge pixel.
void gaussian_blur(std::vector<float>& image, int width, int height, double sigma) {
  const int radius = (int(std::lround(sigma * 8 + 1)) | 1) / 2;
  std::vector<float> kernel(size_t(2 * radius + 1));
  double sum = 0;
  for (int i = -radius; i <= radius; ++i) sum += kernel[i + radius] = float(std::exp(-i * i / (2 * sigma * sigma)));
  for (auto& k : kernel) k = float(k / sum);
  const auto reflect = [](int i, int size) {
    if (size == 1) return 0;
    while (i < 0 || i >= size) i = i < 0 ? -i : 2 * size - 2 - i;
    return i;
  };
  std::vector<float> rows(image.size());
  for (int y = 0; y < height; ++y)
    for (int x = 0; x < width; ++x) {
      float value = 0;
      for (int i = -radius; i <= radius; ++i) value += kernel[i + radius] * image[size_t(y) * width + reflect(x + i, width)];
      rows[size_t(y) * width + x] = value;
    }
  for (int y = 0; y < height; ++y)
    for (int x = 0; x < width; ++x) {
      float value = 0;
      for (int i = -radius; i <= radius; ++i) value += kernel[i + radius] * rows[size_t(reflect(y + i, height)) * width + x];
      image[size_t(y) * width + x] = value;
    }
}

// cv2.distanceTransform(DIST_L2, 5): the two-pass 5x5 chamfer distance to the nearest pixel of `core`.
std::vector<float> distance_to(const std::vector<uint8_t>& core, int width, int height) {
  std::vector<float> d(core.size());
  for (size_t i = 0; i < d.size(); ++i) d[i] = core[i] ? 0.0f : 1e9f;
  struct Step { int x, y; float cost; };
  constexpr float a = 1.0f, b = 1.4f, c = 2.1969f;
  constexpr Step before[] = {{-1, -2, c}, {1, -2, c}, {-2, -1, c}, {-1, -1, b}, {0, -1, a}, {1, -1, b}, {2, -1, c}, {-1, 0, a}};
  for (const int direction : {1, -1})
    for (int row = 0; row < height; ++row)
      for (int column = 0; column < width; ++column) {
        const int y = direction > 0 ? row : height - 1 - row, x = direction > 0 ? column : width - 1 - column;
        float& value = d[size_t(y) * width + x];
        for (const auto& step : before) {
          const int nx = x + direction * step.x, ny = y + direction * step.y;
          if (nx >= 0 && nx < width && ny >= 0 && ny < height) value = std::min(value, d[size_t(ny) * width + nx] + step.cost);
        }
      }
  return d;
}

// cv2.dilate with an elliptical element of 2 radius + 1: every row of the element is a span, tested with prefix sums.
std::vector<uint8_t> dilate(const std::vector<uint8_t>& core, int width, int height, int radius) {
  std::vector<int> sums(size_t(width + 1) * height);
  for (int y = 0; y < height; ++y)
    for (int x = 0; x < width; ++x)
      sums[size_t(y) * (width + 1) + x + 1] = sums[size_t(y) * (width + 1) + x] + core[size_t(y) * width + x];
  std::vector<uint8_t> result(core.size());
  for (int dy = -radius; dy <= radius; ++dy) {
    const int span = int(std::nearbyint(radius * std::sqrt((double(radius) * radius - double(dy) * dy) / (double(radius) * radius))));
    for (int y = std::max(0, -dy); y < std::min(height, height - dy); ++y) {
      const int* row = &sums[size_t(y + dy) * (width + 1)];
      for (int x = 0; x < width; ++x)
        if (row[std::min(width, x + span + 1)] > row[std::max(0, x - span)]) result[size_t(y) * width + x] = 1;
    }
  }
  return result;
}

// cv2.cvtColor(RGB2LAB / LAB2RGB) for float images: sRGB, D65.
std::array<float, 3> to_lab(const float* rgb) {
  const auto linear_light = [](double v) { return v <= 0.04045 ? v / 12.92 : std::pow((v + 0.055) / 1.055, 2.4); };
  const double r = linear_light(rgb[0] / 255.0), g = linear_light(rgb[1] / 255.0), b = linear_light(rgb[2] / 255.0);
  const double x = (0.412453 * r + 0.357580 * g + 0.180423 * b) / 0.950456, y = 0.212671 * r + 0.715160 * g + 0.072169 * b,
               z = (0.019334 * r + 0.119193 * g + 0.950227 * b) / 1.088754;
  const auto f = [](double t) { return t > 0.008856 ? std::cbrt(t) : 7.787 * t + 16.0 / 116.0; };
  return {float(y > 0.008856 ? 116 * std::cbrt(y) - 16 : 903.3 * y), float(500 * (f(x) - f(y))), float(200 * (f(y) - f(z)))};
}

std::array<float, 3> from_lab(const std::array<float, 3>& lab) {
  const double fy = lab[0] <= 903.3 * 0.008856 ? 7.787 * (lab[0] / 903.3) + 16.0 / 116.0 : (lab[0] + 16.0) / 116.0;
  const double y = lab[0] <= 903.3 * 0.008856 ? lab[0] / 903.3 : fy * fy * fy;
  const auto inverse = [](double f) { return f > 6.0 / 29.0 ? f * f * f : (f - 16.0 / 116.0) / 7.787; };
  const double x = inverse(fy + lab[1] / 500.0) * 0.950456, z = inverse(fy - lab[2] / 200.0) * 1.088754;
  const std::array<double, 3> light{3.240479 * x - 1.53715 * y - 0.498535 * z, -0.969256 * x + 1.875991 * y + 0.041556 * z,
                                    0.055648 * x - 0.204043 * y + 1.057311 * z};
  std::array<float, 3> result;
  for (int i = 0; i < 3; ++i) {
    const double v = std::clamp(light[i], 0.0, 1.0);
    const double encoded = v <= 0.0031308 ? 12.92 * v : 1.055 * std::pow(v, 1 / 2.4) - 0.055;
    result[i] = float(std::nearbyint(std::clamp(encoded, 0.0, 1.0) * 255.0));
  }
  return result;
}

}  // namespace

QwenImage21Extent ideogram4_edit_size(QwenImage21Extent picture) {
  const double fit = std::min(1.0, 4096.0 / std::max(picture.width, picture.height));
  return {int(std::lround(picture.width * fit)), int(std::lround(picture.height * fit))};
}

std::vector<uint8_t> ideogram4_snapback(std::span<const uint8_t> output, std::span<const uint8_t> reference, int width,
                                        int height) {
  const size_t pixels = size_t(width) * height;
  if (output.size() != pixels * 3 || reference.size() != pixels * 3) throw std::invalid_argument("snapback picture sizes");
  constexpr float kChange = 15.0f, kFeather = 60.0f;
  std::vector<float> difference(pixels);
  for (size_t i = 0; i < pixels; ++i) {
    float sum = 0;
    for (size_t c = 0; c < 3; ++c) sum += std::abs(float(output[i * 3 + c]) - float(reference[i * 3 + c]));
    difference[i] = sum / 3;
  }
  gaussian_blur(difference, width, height, 8.0);
  std::vector<uint8_t> core(pixels);
  bool changed = false;
  for (size_t i = 0; i < pixels; ++i) changed |= core[i] = difference[i] >= kChange;

  std::vector<float> edited(output.begin(), output.end());
  if (changed) {
    // Match the edit's shade to the reference's in a ring around the changed region.
    const auto near = dilate(core, width, height, int(kFeather));
    std::array<double, 3> shift{};
    size_t ring = 0;
    for (size_t i = 0; i < pixels; ++i) {
      if (!near[i] || core[i]) continue;
      const float theirs[3] = {float(reference[i * 3]), float(reference[i * 3 + 1]), float(reference[i * 3 + 2])};
      const auto from = to_lab(&edited[i * 3]), to = to_lab(theirs);
      for (int c = 0; c < 3; ++c) shift[c] += double(to[c]) - from[c];
      ++ring;
    }
    if (ring > 50)
      for (size_t i = 0; i < pixels; ++i) {
        auto lab = to_lab(&edited[i * 3]);
        for (int c = 0; c < 3; ++c) lab[c] += float(shift[c] / double(ring));
        const auto rgb = from_lab(lab);
        std::copy_n(rgb.data(), 3, &edited[i * 3]);
      }
  }
  const auto distance = distance_to(core, width, height);
  std::vector<uint8_t> result(pixels * 3);
  for (size_t i = 0; i < pixels; ++i) {
    float a = std::clamp(1.0f - distance[i] / kFeather, 0.0f, 1.0f);
    a = a * a * (3 - 2 * a);
    for (size_t c = 0; c < 3; ++c)
      result[i * 3 + c] = uint8_t(std::clamp(float(reference[i * 3 + c]) * (1 - a) + edited[i * 3 + c] * a, 0.0f, 255.0f));
  }
  return result;
}

float ideogram4_time(double t, double mean, double std) {
  const double noise = 1 / (1 + std::exp(-(mean + std * normal_quantile(t))));
  return float(std::clamp(1 - noise, 1 / (1 + std::exp(9.0)), 1 / (1 + std::exp(-7.5))));
}

struct Ideogram4::Impl {
  Impl(const std::filesystem::path& transformer, const std::filesystem::path& text_path, const std::filesystem::path& vae_path,
       ggml_backend* device, int64_t offload_budget_mib)
      : backend(device), weights(transformer, device), scratch(device), trace(std::getenv("MM_IDEOGRAM_TRACE") != nullptr) {
    auto* dev = ggml_backend_get_device(device);
    const std::string_view name = ggml_backend_name(device);
    const bool cpu = is_cpu_backend(device);
    cuda = name.starts_with("CUDA"), hip = name.starts_with("ROCm");
    metal = std::string_view(ggml_backend_reg_name(ggml_backend_dev_backend_reg(dev))) == "MTL";
    {
      // The latent statistics are the VAE's batch norm, used index by index on the (2 x 2 rows and columns, 32) slots.
      const MiniMaxH3Weights file(vae_path);
      const auto read = [&](const char* key) {
        const auto& source = file.at(key);
        if (source.type != GGML_TYPE_F32 || source.bytes != kToken * sizeof(float))
          throw std::runtime_error("unexpected Ideogram VAE statistics");
        std::vector<float> values(kToken);
        std::memcpy(values.data(), source.data, source.bytes);
        return values;
      };
      shift = read("bn.running_mean");
      scale = read("bn.running_var");
      for (auto& value : scale) value = std::sqrt(value + 1e-4f);
    }

    bool streamed = false;
    if (offload_budget_mib >= 0) {
      size_t free = 0, total = 0;
      ggml_backend_dev_memory(dev, &free, &total);
      const size_t budget = offload_budget_mib ? size_t(offload_budget_mib) << 20 : free;
      streamed = std::filesystem::file_size(transformer) + std::filesystem::file_size(text_path) +
                     std::filesystem::file_size(vae_path) + kWorkspace > budget;
    }
    FluxImage3TextShape shape;
    shape.taps = {1, 4, 7, 10, 13, 16, 19, 22, 25, 28, 31, 34, 36};
    shape.pad_position_one = false;
    shape.pad_multiple = 1;
    shape.max_tokens = kMaxTextTokens + 1;  // one more, to reject a longer prompt instead of cutting it
    shape.prefix = "language_model.";
    if (streamed && !cpu) {
      host.reset(ggml_backend_init_by_name("CPU", nullptr));
      if (!host) throw std::runtime_error("Ideogram needs the CPU backend to stream its text encoder");
      const bool pin = ggml_backend_dev_host_buffer_type(dev) != nullptr;
      text = std::make_unique<FluxImage3Text>(text_path, host.get(), false, device, false, pin, false, false, shape);
    } else {
      // On a CPU, "streamed" reads each layer in place from the mapped file and drops its pages afterwards.
      text = std::make_unique<FluxImage3Text>(text_path, device, false, streamed ? device : nullptr, false, false, false,
                                              false, shape);
    }

    // The publisher's FP8 file carries one scale a row of each matrix, in "<name>.weight_scale".
    const auto scaled = [&](ggml_tensor* weight, const std::string& first, const std::string& second = {}) {
      if (weight->type == GGML_TYPE_F8_E4M3)
        scales[weight] = {weights.at(first + ".weight_scale"),
                          second.empty() ? nullptr : weights.at(second + ".weight_scale")};
      return weight;
    };
    const auto matrix = [&](const char* key) { return scaled(weights.at(std::string(key) + ".weight"), key); };
    const auto bias = [&](const char* key) { return weights.at(std::string(key) + ".bias"); };
    input = matrix("input_proj"), input_bias = bias("input_proj");
    reference_in = matrix("ref_latent_proj"), reference_bias = bias("ref_latent_proj");
    llm_norm = matrix("llm_cond_norm"), llm = matrix("llm_cond_proj"), llm_bias = bias("llm_cond_proj");
    time_in = matrix("t_embedding.mlp_in"), time_in_bias = bias("t_embedding.mlp_in");
    time_out = matrix("t_embedding.mlp_out"), time_out_bias = bias("t_embedding.mlp_out");
    adaln = matrix("adaln_proj"), adaln_bias = bias("adaln_proj");
    image_indicator = matrix("embed_image_indicator"), reference_indicator = matrix("reference_latent_indicator");
    final_modulation = matrix("final_layer.adaln_modulation"), final_modulation_bias = bias("final_layer.adaln_modulation");
    final_out = matrix("final_layer.linear"), final_bias = bias("final_layer.linear");
    for (int i = 0; i < kLayers; ++i) {
      const auto prefix = "layers." + std::to_string(i) + '.';
      const auto& b = layers.emplace_back(dit::block(weights, prefix, "adaln_modulation"));
      scaled(b.q, prefix + "attention.to_q"), scaled(b.k, prefix + "attention.to_k");
      scaled(b.v, prefix + "attention.to_v"), scaled(b.out, prefix + "attention.to_out.0");
      scaled(b.w13, prefix + "feed_forward.w1", prefix + "feed_forward.w3"), scaled(b.w2, prefix + "feed_forward.w2");
      scaled(b.modulation, prefix + "adaln_modulation");
    }
    for (auto* vector : {input_bias, reference_bias, llm_norm, llm_bias, image_indicator, reference_indicator})
      if (vector->type != GGML_TYPE_F32)
        throw std::runtime_error("Ideogram transformer vectors must be F32: convert with tools/convert_ideogram46_gguf.py");
    if (llm_norm->ne[0] != kTextWidth * kTaps || layers.front().norm_q->ne[0] != kHead || layers.front().out->ne[1] != kWidth)
      throw std::runtime_error("unexpected Ideogram transformer shapes");
    weights.load();
    // GeForce tensor cores add up F16 sums twice as fast as the FP32 sums of a BF16 matmul, and the kernel of
    // tools/ggml_cuda_f16_sums.patch keeps FP32 precision: the BF16 matmul weights go to F16, which holds the same values.
    sums16 = cuda && has_fast_f16_sums(device);
    if (sums16) {
      std::vector<ggml_tensor*> converted;
      for (const auto& b : layers)
        for (auto* weight : {b.q, b.k, b.v, b.out, b.w13, b.w2})
          if (weight->type == GGML_TYPE_BF16) weight->type = GGML_TYPE_F16, converted.push_back(weight);
      bfloat16_to_float16_in_place(device, converted);
    }
    if (cpu && cpu_gemm_reads(layers.front().q)) {
      kernel = cpu_gemm_kernel();
      for (const auto& b : layers)
        for (auto* weight : {b.q, b.k, b.v, b.out, b.w13, b.w2}) cpu_gemm_pack_weight(kernel, weight);
    }

    // The fused kernels of tools/ggml_cuda_dit_ops.patch have 128-wide heads, so only the VAE can use them.
    bool fused = false;
    if (cuda) {
      auto probe = context(8);
      auto* row = ggml_new_tensor_1d(probe.get(), GGML_TYPE_BF16, 128);
      auto* scales = ggml_new_tensor_1d(probe.get(), GGML_TYPE_F32, 128);
      fused = ggml_backend_supports_op(device, dit_op(probe.get(), "ggml_internal_dit_modnorm", GGML_TYPE_BF16,
                                                      {128, 1, 1}, {row, scales}));
      auto* codes = ggml_new_tensor_2d(probe.get(), GGML_TYPE_F8_E4M3, 8, 128);  // tools/ggml_cuda_dit_ops.patch
      one_kernel = ggml_backend_supports_op(device, dit_op(probe.get(), "ggml_internal_dit_dequant", GGML_TYPE_BF16,
                                                           {8, 128, 1}, {codes, scales}));
    }
    vae = std::make_unique<FluxImage3Vae>(vae_path, device, true, true, fused);
    vae->float16_sums(has_fast_f16_sums(device));
  }

  // An FP8 matrix as the publisher rebuilds it for every product: BF16(codes) x BF16(row scale). Others pass through.
  ggml_tensor* dense(ggml_context* c, ggml_tensor* weight, ggml_tensor* rows) const {
    if (weight->type != GGML_TYPE_F8_E4M3) return weight;
    const auto& [first, second] = scales.at(weight);
    auto* scale = second ? ggml_concat(c, first, second, 0) : first;
    if (one_kernel)  // the two steps below in one: 3 bytes a weight cross GPU memory instead of 7
      return dit_op(c, "ggml_internal_dit_dequant", sums16 ? GGML_TYPE_F16 : GGML_TYPE_BF16, {weight->ne[0], weight->ne[1], 1},
                    {weight, scale});
    auto* codes = hip || cuda ? dit::bfloat16_rows(c, weight, rows)
                              : ggml_get_rows(c, weight, ggml_view_1d(c, rows, weight->ne[1], 0));
    if (sums16) codes->type = GGML_TYPE_F16;  // for the F16-sum matmul; the CUDA kernels write the result's type
    return ggml_mul(c, codes, ggml_reshape_2d(c, scale, 1, weight->ne[1]));
  }

  // The row numbers that dense() reads, or null when it reads none.
  ggml_tensor* row_input(ggml_context* c) const {
    if (scales.empty() || one_kernel) return nullptr;
    auto* rows = ggml_new_tensor_1d(c, GGML_TYPE_I32, kRows);
    ggml_set_input(rows);
    return rows;
  }

  static void set_rows(ggml_tensor* rows) {
    if (!rows) return;
    std::vector<int32_t> values(kRows);
    std::iota(values.begin(), values.end(), 0);
    ggml_backend_tensor_set(rows, values.data(), 0, ggml_nbytes(rows));
  }

  void log(const char* what, double start) const {
    if (trace) std::fprintf(stderr, "ideogram %s %.3f s\n", what, now() - start);
  }

  template <class Fill>
  void run(ggml_cgraph* graph, ggml_gallocr_t allocator, const Fill& fill) {
    if (!ggml_gallocr_alloc_graph(allocator, graph) || !scratch.fits(graph))
      throw std::runtime_error("Ideogram: not enough device memory for this: use a smaller size or a smaller picture to edit");
    fill();
    if (ggml_backend_graph_compute(backend, graph) != GGML_STATUS_SUCCESS)
      throw std::runtime_error("Ideogram graph execution failed");
    scratch.ran(graph);
  }

  Allocator allocator() {
    return Allocator(ggml_gallocr_new(ggml_backend_get_default_buffer_type(backend)), &ggml_gallocr_free);
  }

  // One picture as reference tokens [512 x grid]: the VAE's posterior mean, normalised slot by slot, 4 x 4 latents a token.
  std::vector<float> encode_reference(const std::vector<uint8_t>& rgb, int width, int height) {
    const size_t plane = size_t(width) * height;
    std::vector<float> pixels(3 * plane);
    for (size_t i = 0; i < plane; ++i)
      for (size_t c = 0; c < 3; ++c) pixels[c * plane + i] = float(rgb[i * 3 + c]) / 127.5f - 1.0f;
    auto c = context(2048);
    auto* picture = input_tensor(c.get(), width, height, 3);
    auto* graph = ggml_new_graph_custom(c.get(), 16384, false);
    auto* moments = vae->encode(c.get(), picture, graph);  // mean, then log variance
    ggml_set_output(moments);
    ggml_build_forward_expand(graph, moments);
    auto alloc = allocator();
    run(graph, alloc.get(), [&] { set(picture, pixels); });
    const auto mean = get(moments);
    const int lw = width / 8, lh = height / 8, gw = lw / 4, gh = lh / 4;
    std::vector<float> tokens(size_t(gw) * gh * kReferenceToken);
    for (int gy = 0; gy < gh; ++gy)
      for (int gx = 0; gx < gw; ++gx)
        for (int y = 0; y < 4; ++y)
          for (int x = 0; x < 4; ++x)
            for (int channel = 0; channel < kLatent; ++channel) {
              const int slot = ((y % 2) * 2 + x % 2) * kLatent + channel;
              const float value = mean[(size_t(channel) * lh + gy * 4 + y) * lw + gx * 4 + x];
              tokens[(size_t(gy) * gw + gx) * kReferenceToken + (y * 4 + x) * kLatent + channel] =
                  (value - shift[slot]) / scale[slot];
            }
    return tokens;
  }

  std::vector<uint8_t> decode(const std::vector<float>& latent, int width, int height) {
    const int lw = width / 8, lh = height / 8, gw = lw / 2, gh = lh / 2;
    std::vector<float> planar(size_t(lw) * lh * kLatent);
    for (int gy = 0; gy < gh; ++gy)
      for (int gx = 0; gx < gw; ++gx)
        for (int y = 0; y < 2; ++y)
          for (int x = 0; x < 2; ++x)
            for (int channel = 0; channel < kLatent; ++channel) {
              const int slot = (y * 2 + x) * kLatent + channel;
              planar[(size_t(channel) * lh + gy * 2 + y) * lw + gx * 2 + x] =
                  latent[(size_t(gy) * gw + gx) * kToken + slot] * scale[slot] + shift[slot];
            }
    auto c = context(2048);
    auto* input_latent = input_tensor(c.get(), lw, lh, kLatent);
    auto* graph = ggml_new_graph_custom(c.get(), 16384, false);
    auto* decoded = vae->decode(c.get(), input_latent, graph);
    ggml_set_output(decoded);
    ggml_build_forward_expand(graph, decoded);
    auto alloc = allocator();
    run(graph, alloc.get(), [&] { set(input_latent, planar); });
    const auto pixels = get(decoded);  // [width, height, 3] in [-1, 1]
    const size_t plane = size_t(width) * height;
    std::vector<uint8_t> rgb(plane * 3);
    for (size_t channel = 0; channel < 3; ++channel)
      for (size_t i = 0; i < plane; ++i)
        rgb[i * 3 + channel] = uint8_t(std::nearbyint((std::clamp(pixels[channel * plane + i], -1.0f, 1.0f) + 1.0f) * 127.5f));
    return rgb;
  }

  Ideogram4Output generate(const Ideogram4Request& r, const std::function<void()>& cancel,
                           const std::function<void(int)>& progress) {
    if (r.steps < 1 || r.steps > 100) throw std::invalid_argument("Ideogram takes 1 to 100 steps");
    const GraphCancellation cancel_graphs({backend}, cancel);
    int width = r.width, height = r.height;
    QwenImage21Extent resize_to{0, 0};
    if (width == 0 && height == 0) {
      if (r.references.empty()) throw std::invalid_argument("width and height are required without a picture to edit");
      resize_to = ideogram4_edit_size(r.references.front().extent);
      const auto size = snapped(resize_to);
      width = size.width, height = size.height;
    }
    check_size("the output image", width, height, 4096);
    if (width % 16 || height % 16) throw std::invalid_argument("width and height must be multiples of 16");
    int64_t reference_tokens = 0;
    std::vector<QwenImage21Extent> sizes;
    for (size_t i = 0; i < r.references.size(); ++i) {
      sizes.push_back(snapped(r.references[i].extent));
      check_size("reference image " + std::to_string(i + 1), sizes.back().width, sizes.back().height, 8192);
      reference_tokens += int64_t(sizes.back().width / 32) * (sizes.back().height / 32);
    }
    if (reference_tokens > kMaxReferenceTokens)
      throw std::invalid_argument("the reference images need " + std::to_string(reference_tokens) + " tokens, more than 20480");
    const int gw = width / 16, gh = height / 16;
    const int64_t image_tokens = int64_t(gw) * gh;
    std::vector<float> latent = r.noise;
    if (latent.empty()) {
      latent.resize(size_t(image_tokens * kToken));
      std::mt19937_64 random(r.seed);
      vc::NormalDistribution normal;
      for (auto& value : latent) value = normal(random);
    }
    if (latent.size() != size_t(image_tokens * kToken)) throw std::invalid_argument("Ideogram noise has the wrong size");

    double start = now();
    const auto prompt = text->encode(r.prompt, cancel, 0, r.references.empty());
    const int64_t text_tokens = int64_t(prompt.token_ids.size());
    if (text_tokens > int64_t(kMaxTextTokens)) throw std::invalid_argument("the prompt has more than 2048 tokens");
    if (cancel) cancel();
    log("text", start);

    // Positions: text (i, i, i); each reference grid one position past the previous one's, the first at the text's end;
    // image tokens far away at 65536.
    std::vector<Position> positions;
    for (int i = 0; i < text_tokens; ++i) positions.push_back({i, i, i});
    std::vector<float> reference_values;
    start = now();
    for (size_t i = 0, next = 0; i < r.references.size(); ++i) {
      const auto size = sizes[i];
      auto picture = r.references[i];
      if (size.width != picture.extent.width || size.height != picture.extent.height)
        picture = {size, qwen_image_21_resize_rgba(picture, size, true)};
      const auto tokens = encode_reference(rgb_of(picture.rgba), size.width, size.height);
      reference_values.insert(reference_values.end(), tokens.begin(), tokens.end());
      const int w = size.width / 32, h = size.height / 32, offset = int(next) + 1;
      const int first = int(text_tokens) - 1;  // shifts the first grid's offset of 1 onto the text's end
      for (int y = 0; y < h; ++y)
        for (int x = 0; x < w; ++x) positions.push_back({first + offset, first + offset + y, first + offset + x});
      next = size_t(offset + std::max(w, h));
      if (cancel) cancel();
    }
    if (!r.references.empty()) log("references", start);
    for (int y = 0; y < gh; ++y)
      for (int x = 0; x < gw; ++x)
        positions.push_back({int32_t(kImagePosition), int32_t(kImagePosition) + y, int32_t(kImagePosition) + x});
    const int64_t conditioning = text_tokens + reference_tokens, total = conditioning + image_tokens;

    // The text and reference projections do not depend on the step: once per request, kept on the device.
    auto kept_context = context(8);
    auto* condition = ggml_new_tensor_2d(kept_context.get(), GGML_TYPE_F32, kWidth, conditioning);
    Buffer kept(ggml_backend_alloc_ctx_tensors(kept_context.get(), backend), &ggml_backend_buffer_free);
    if (!kept) throw std::runtime_error("Ideogram: not enough device memory for the conditioning");
    const auto indicator = [](ggml_context* c, ggml_tensor* table, int row) {
      return ggml_view_1d(c, table, kWidth, size_t(row) * table->nb[1]);
    };
    start = now();
    {
      auto c = context(2048);
      auto* features = input_tensor(c.get(), kTextWidth, kTaps, text_tokens);  // as the encoder returns them
      // The publisher's feature order: hidden unit, then layer, fastest.
      auto* ordered = ggml_reshape_2d(c.get(), ggml_cont(c.get(), ggml_permute(c.get(), features, 1, 0, 2, 3)),
                                      kTextWidth * kTaps, text_tokens);
      auto* normed = ggml_mul(c.get(), ggml_rms_norm(c.get(), ordered, 1e-6f), llm_norm);
      auto* rows = row_input(c.get());
      auto* joined = linear(c.get(), dense(c.get(), llm, rows), llm_bias, normed);
      joined = ggml_add(c.get(), joined, indicator(c.get(), image_indicator, 0));
      joined = ggml_add(c.get(), joined, indicator(c.get(), reference_indicator, 0));
      ggml_tensor* references = nullptr;
      if (reference_tokens) {
        references = input_tensor(c.get(), kReferenceToken, reference_tokens);
        auto* projected = linear(c.get(), dense(c.get(), reference_in, rows), reference_bias, references);
        projected = ggml_add(c.get(), projected, indicator(c.get(), image_indicator, 0));
        projected = ggml_add(c.get(), projected, indicator(c.get(), reference_indicator, 1));
        joined = ggml_concat(c.get(), joined, projected, 1);
      }
      auto* graph = ggml_new_graph_custom(c.get(), 16384, false);
      ggml_build_forward_expand(graph, ggml_cpy(c.get(), joined, condition));
      auto alloc = allocator();
      run(graph, alloc.get(), [&] {
        set(features, prompt.hidden_states), set_rows(rows);
        if (references) set(references, reference_values);
      });
    }
    log("conditioning", start);

    {
      const auto [cosine_values, sine_values] = rope(positions);
      std::vector<int32_t> place_values;  // the four position rows ggml's rope reads: t, h, w and t again
      for (const size_t axis : {0, 1, 2, 0})
        for (const auto& position : positions) place_values.push_back(position[axis]);
      // CUDA caches captures by the first node's address. Rebuild in the same metadata arena so each
      // request updates one denoising graph. Its device buffer still belongs to the local allocator.
      // Keep the active graph local even if a callback issues another request on this object.
      auto c = std::move(cuda_step_context);
      if (c)
        ggml_reset(c.get());
      else
        c = context(8192);
      auto* noisy = input_tensor(c.get(), kToken, image_tokens);
      auto* time = input_tensor(c.get(), kWidth);
      // On CUDA ggml's rope computes the same angles from the positions, and fuses with the query and key norms.
      auto* cosine = cuda ? nullptr : input_tensor(c.get(), kHead / 2, 1, total);
      auto* sine = cuda ? nullptr : input_tensor(c.get(), kHead / 2, 1, total);
      auto* places = cuda ? ggml_new_tensor_1d(c.get(), GGML_TYPE_I32, 4 * total) : nullptr;
      if (places) ggml_set_input(places);
      auto* rows = row_input(c.get());
      const auto product = [&](ggml_tensor* weight, ggml_tensor* bias, ggml_tensor* x) {
        return linear(c.get(), dense(c.get(), weight, rows), bias, x);
      };
      auto* embedded = product(time_out, time_out_bias, ggml_silu(c.get(), product(time_in, time_in_bias, time)));
      auto* modulation = ggml_silu(c.get(), product(adaln, adaln_bias, embedded));
      auto* image = product(input, input_bias, noisy);
      image = ggml_add(c.get(), image, indicator(c.get(), image_indicator, 1));
      image = ggml_add(c.get(), image, indicator(c.get(), reference_indicator, 0));
      auto* graph = ggml_new_graph_custom(c.get(), 16384, false);
      auto* hidden = ggml_concat(c.get(), condition, image, 1);
      for (auto b : layers) {
        for (auto member : {&Block::q, &Block::k, &Block::v, &Block::out, &Block::w13, &Block::w2, &Block::modulation})
          b.*member = dense(c.get(), b.*member, rows);
        hidden = run_block(c.get(), kernel, b, hidden, cosine, sine, modulation, hip, nullptr, {}, metal, places,
                           cuda ? graph : nullptr);
      }
      auto* last = ggml_view_2d(c.get(), hidden, kWidth, image_tokens, hidden->nb[1], conditioning * hidden->nb[1]);
      auto* final_scale = product(final_modulation, final_modulation_bias, ggml_silu(c.get(), modulation));
      auto* normed = ggml_mul(c.get(), ggml_norm(c.get(), last, 1e-6f), ggml_scale_bias(c.get(), final_scale, 1.0f, 1.0f));
      auto* velocity = product(final_out, final_bias, normed);
      ggml_set_output(velocity);
      ggml_build_forward_expand(graph, velocity);
      // Ask for F16 sums on the products of F16 weights: the converted BF16 ones and, with FP8, the expanded rows.
      for (int i = 0; sums16 && i < ggml_graph_n_nodes(graph); ++i)
        if (auto* node = ggml_graph_node(graph, i);
            node->op == GGML_OP_MUL_MAT && node->src[0]->type == GGML_TYPE_F16 && node->src[1]->ne[1] > 1 &&
            !ggml_prec_set_acc(node, GGML_PREC_F16))
          throw std::runtime_error("GGML refused F16 sums");
      auto alloc = allocator();

      // The publisher's logit-normal schedule, shifted by the picture's size, over linspace(0, 1, steps + 1).
      const double mean = r.mu + r.alpha * std::log(double(width) * height / (512.0 * 512.0));
      const auto interval = [&](int i) {
        const float step = 1.0f / float(r.steps);
        return i < (r.steps + 1) / 2 ? step * float(i) : 1.0f - step * float(r.steps - i);
      };
      if (progress) progress(0);
      for (int i = r.steps - 1; i >= 0; --i) {
        if (cancel) cancel();
        start = now();
        const float t = ideogram4_time(interval(i + 1), mean, r.std), s = ideogram4_time(interval(i), mean, r.std);
        const auto embedding = time_embedding(t);
        run(graph, alloc.get(), [&] {
          set(noisy, latent), set(time, embedding), set_rows(rows);
          if (places)
            ggml_backend_tensor_set(places, place_values.data(), 0, ggml_nbytes(places));
          else
            set(cosine, cosine_values), set(sine, sine_values);
        });
        const auto step = get(velocity);
        for (size_t n = 0; n < latent.size(); ++n) latent[n] += step[n] * (s - t);
        log("step", start);
        if (progress) progress(r.steps - i);
      }
      if (cuda) cuda_step_context = std::move(c);
    }
    if (cancel) cancel();

    start = now();
    Ideogram4Output result{decode(latent, width, height), std::move(latent), width, height, r.steps};
    log("vae", start);
    if (resize_to.width && (resize_to.width != width || resize_to.height != height)) {
      std::vector<uint8_t> rgba(size_t(width) * height * 4, 255);
      for (size_t i = 0; i < size_t(width) * height; ++i) std::copy_n(&result.rgb[i * 3], 3, &rgba[i * 4]);
      result.rgb = rgb_of(qwen_image_21_resize_rgba({{width, height}, std::move(rgba)}, resize_to, true));
      result.width = resize_to.width, result.height = resize_to.height;
    }
    // Snapback needs the first picture at the result's size. Without a size in the request the result is that picture,
    // capped at 4096 a side, so a larger one is compared after the same resize.
    const auto* first = r.references.empty() ? nullptr : &r.references.front();
    const bool same = first && first->extent.width == result.width && first->extent.height == result.height;
    if (r.snapback && first && (same || resize_to.width)) {
      start = now();
      const auto before = same ? first->rgba : qwen_image_21_resize_rgba(*first, {result.width, result.height}, true);
      result.rgb = ideogram4_snapback(result.rgb, rgb_of(before), result.width, result.height);
      log("snapback", start);
    }
    return result;
  }

  ggml_backend* backend;
  Backend host{nullptr, &ggml_backend_free};  // holds the streamed text encoder's weights
  Weights weights;
  GpuScratch scratch;
  Context cuda_step_context{nullptr, &ggml_free};
  bool trace, cuda = false, hip = false, metal = false, sums16 = false, one_kernel = false;
  CpuGemm kernel = CpuGemm::none;
  std::unique_ptr<FluxImage3Text> text;
  std::unique_ptr<FluxImage3Vae> vae;
  std::vector<float> shift, scale;
  std::vector<Block> layers;
  std::map<const ggml_tensor*, std::array<ggml_tensor*, 2>> scales;  // FP8 matrices' row scales
  ggml_tensor *input, *input_bias, *reference_in, *reference_bias, *llm_norm, *llm, *llm_bias, *time_in, *time_in_bias,
      *time_out, *time_out_bias, *adaln, *adaln_bias, *image_indicator, *reference_indicator, *final_modulation,
      *final_modulation_bias, *final_out, *final_bias;
};

Ideogram4::Ideogram4(const std::filesystem::path& transformer, const std::filesystem::path& text_encoder,
                     const std::filesystem::path& vae, ggml_backend* backend, int64_t offload_budget_mib)
    : impl_(std::make_unique<Impl>(transformer, text_encoder, vae, backend, offload_budget_mib)) {}

Ideogram4::~Ideogram4() = default;

Ideogram4Output Ideogram4::generate(const Ideogram4Request& request, const std::function<void()>& cancel,
                                    const std::function<void(int)>& progress) {
  return impl_->generate(request, cancel, progress);
}

}  // namespace vc::media

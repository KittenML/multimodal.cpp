// GigaAM's CPU encoders and its transducer with every set of kernels this machine runs, files and live audio, against the
// same networks in plain loops that share no code with the kernels; and where long recordings are cut.
#include "../models/gigaam_asr/cpu_encoder.h"
#include "../models/gigaam_asr/frontend.h"
#include "../models/gigaam_asr/search.h"
#include "../models/gigaam_asr/segments.h"

#include "mm_test.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <filesystem>
#include <map>

namespace {

using namespace mm_gigaam;

constexpr Shape kSmall{2, 96, 3, 2, 5, 3, 5000.f};
const Head kOut{Head::Kind::kJoint, "out", 48};

struct Random {
  uint32_t state = 1;
  float operator()() {  // uniform in [-1, 1]
    state = state * 1103515245u + 12345u;
    return static_cast<float>((state >> 16) % 2001) / 1000.f - 1.f;
  }
};

using Values = std::vector<float>;
using Weights = std::map<std::string, Values>;  // as the pack's precision gives them back

struct Precision {
  const char* name;
  ggml_type type;      // of the pack's matrices
  double tolerance;
  bool f32 = type == GGML_TYPE_F32;  // to compute in, whatever the pack has them in
};
constexpr Precision kPrecisions[] = {{"f32", GGML_TYPE_F32, 2e-5}, {"f32 in 16 bits", GGML_TYPE_F16, 2e-5, true},
                                     {"f16", GGML_TYPE_F16, 2e-2}, {"bf16", GGML_TYPE_BF16, 2e-2}, {"q8_0", GGML_TYPE_Q8_0, 2e-2}};

// A pack of random weights.
struct Writer {
  explicit Writer(const Precision& precision) : type(precision.type), half(precision.f32 && type != GGML_TYPE_F32) {}
  ~Writer() {
    gguf_free(gguf);
    ggml_free(context);
  }
  void add(const std::string& name, int columns, int rows, bool matrix, float base, float spread) {
    Values& values = weights[name];
    values.resize(static_cast<size_t>(columns) * rows);
    for (float& x : values) x = base + spread * random();
    ggml_tensor* t = ggml_new_tensor_2d(context, matrix ? type : GGML_TYPE_F32, columns, rows);
    ggml_set_name(t, (matrix && half ? name + ".f16" : name).c_str());
    ggml_quantize_chunk(t->type, values.data(), t->data, 0, rows, columns, nullptr);
    if (t->type != GGML_TYPE_F32) ggml_get_type_traits(t->type)->to_float(t->data, values.data(), static_cast<int64_t>(values.size()));
    gguf_add_tensor(gguf, t);
  }
  // 3 x 3 taps for every pair of channels.
  void taps(const std::string& name, int in, int out, float spread) {
    Values& values = weights[name];
    values.resize(static_cast<size_t>(9) * in * out);
    for (float& x : values) x = spread * random();
    ggml_tensor* t = ggml_new_tensor_4d(context, GGML_TYPE_F32, 3, 3, in, out);
    ggml_set_name(t, name.c_str());
    std::copy(values.begin(), values.end(), static_cast<float*>(t->data));
    gguf_add_tensor(gguf, t);
  }
  void linear(const std::string& name, int in, int out) {
    add(name + ".weight", in, out, true, 0, 1.7f / std::sqrt(static_cast<float>(in)));
    add(name + ".bias", out, 1, false, 0, 0.2f);
  }
  void save(const std::filesystem::path& path) const { gguf_write_to_file(gguf, path.string().c_str(), false); }

  const ggml_type type;
  const bool half;
  Random random;
  Weights weights;
  gguf_context* gguf = gguf_init_empty();
  ggml_context* context = ggml_init({size_t{64} << 20, nullptr, false});
};

// The Conformer's of the small shape.
Weights write_pack(const std::filesystem::path& path, const Precision& precision) {
  Writer to(precision);
  const auto add = [&](const auto&... a) { to.add(a...); };
  const auto linear = [&](const auto&... a) { to.linear(a...); };
  const int width = kSmall.width;
  const auto norm = [&](const std::string& name) {
    add(name + ".weight", width, 1, false, 1, 0.2f);
    add(name + ".bias", width, 1, false, 0, 0.2f);
  };
  linear("subsample.0", kMels * kSmall.subsample_kernel, width);
  linear("subsample.1", width * kSmall.subsample_kernel, width);
  for (int i = 0; i < kSmall.layers; ++i) {
    const std::string p = "layers." + std::to_string(i) + ".";
    for (const char* f : {"ffn1.", "ffn2."}) {
      norm(p + f + "norm");
      linear(p + f + "up", width, kSmall.expansion * width);
      linear(p + f + "down", kSmall.expansion * width, width);
    }
    norm(p + "attn.norm");
    linear(p + "attn.qk", width, 2 * width);
    linear(p + "attn.v", width, width);
    linear(p + "attn.out", width, width);
    norm(p + "conv.norm");
    linear(p + "conv.gate", width, 2 * width);
    add(p + "conv.depth.weight", width, kSmall.kernel, false, 0, 0.6f);
    add(p + "conv.depth.bias", width, 1, false, 0, 0.2f);
    norm(p + "conv.depth_norm");
    linear(p + "conv.out", width, width);
    norm(p + "norm");
  }
  linear("out", width, kOut.outputs);
  to.save(path);
  return to.weights;
}

const ZapformerShape kStacks{{4, 8, 32}, {{1, 64, 2, 2, 32, 2, 5}, {2, 96, 2, 3, 32, 2, 3}, {1, 64, 1, 2, 32, 2, 0}}, false, 2};

Weights write_zapformer(const std::filesystem::path& path, const Precision& precision) {
  Writer to(precision);
  const auto [c1, c2, c3] = kStacks.channels;
  const int width = kStacks.width();
  const std::pair<int, int> sizes[] = {{1, c1}, {c1, c2}, {c2, c3}};
  for (int i = 0; i < 3; ++i) {
    const std::string name = "embed.conv" + std::to_string(i + 1);
    const auto [in, out] = sizes[i];
    to.taps(name + ".weight", in, out, 0.5f / std::sqrt(static_cast<float>(in)));
    to.add(name + ".bias", out, 1, false, 0, 0.2f);
  }
  to.taps("embed.depth.weight", 1, c3, 0.4f);
  to.add("embed.depth.bias", c3, 1, false, 0, 0.2f);
  to.linear("embed.up", c3, 3 * c3);
  to.linear("embed.down", 3 * c3, c3);
  to.linear("embed.out", 15 * c3, width);
  int index = 0;
  for (size_t i = 0; i < kStacks.stacks.size(); ++i) {
    const auto& s = kStacks.stacks[i];
    const std::string a = "stacks." + std::to_string(i) + ".";
    to.add(a + "in.weight", width * s.factor, s.width, true, 0, 0.2f);
    to.add(a + "out.weight", s.width, width * s.factor, true, 0, 0.2f);
    to.add(a + "scale", 1, 1, false, 0.7f, 0.2f);
    to.add(a + "mix", s.layers + 1, 1, false, 0.4f, 0.2f);
    for (int j = 0; j < s.layers; ++j) {
      const std::string b = a + "layers." + std::to_string(j) + ".";
      const int inner = s.heads * s.head;
      for (int k = 1; k <= (s.kernel ? 2 : 1); ++k) {
        to.linear(b + "ffn" + std::to_string(k) + ".up", s.width, s.expansion * s.width);
        to.linear(b + "ffn" + std::to_string(k) + ".down", s.expansion * s.width, s.width);
      }
      to.add(b + "attn.norm", s.width, 1, false, 1, 0.2f);
      to.linear(b + "attn.qk", s.width, 2 * inner);
      to.linear(b + "attn.vg", s.width, 3 * inner);
      to.linear(b + "attn.out", inner, s.width);
      if (s.kernel) {
        to.linear(b + "conv.gate", s.width, 2 * s.width);
        to.add(b + "conv.depth.weight", s.width, s.kernel, false, 0, 0.6f);
        to.add(b + "conv.depth.bias", s.width, 1, false, 0, 0.2f);
        to.add(b + "conv.mean", s.width, 1, false, 0, 0.5f);
        to.linear(b + "conv.out", s.width, s.width);
      }
      to.add(b + "norm", s.width, 1, false, 1, 0.2f);
      if (++index % kStacks.film == 0) to.linear(b + "film", kLanguage, 2 * s.width);
    }
  }
  to.add("norm.scale", 1, 1, false, 1, 0);
  to.add("norm.eps", 1, 1, false, 0.1f, 0);
  to.linear("language.up", width + kLanguage, kLanguageHidden);
  to.linear("language.down", kLanguageHidden, width);
  to.linear("out", width, kOut.outputs);
  to.save(path);
  return to.weights;
}

double distance(const Values& a, const Values& b) {
  double error = 0, size = 0;
  for (size_t i = 0; i < b.size(); ++i) {
    error += (a[i] - b[i]) * static_cast<double>(a[i] - b[i]);
    size += static_cast<double>(b[i]) * b[i];
  }
  return a.size() == b.size() ? std::sqrt(error / size) : 1;
}

// The network in plain loops. Matrices are [frames][width].
struct Plain {
  const Weights& w;

  Values linear(const std::string& name, const Values& x, int in) const {
    const Values &weight = w.at(name + ".weight"), &bias = w.at(name + ".bias");
    const size_t out = bias.size(), rows = x.size() / in;
    Values y(rows * out);
    for (size_t t = 0; t < rows; ++t) {
      for (size_t o = 0; o < out; ++o) {
        double sum = bias[o];
        for (int i = 0; i < in; ++i) sum += static_cast<double>(x[t * in + i]) * weight[o * in + i];
        y[t * out + o] = static_cast<float>(sum);
      }
    }
    return y;
  }
  Values norm(const std::string& name, Values x) const {
    const Values &gain = w.at(name + ".weight"), &bias = w.at(name + ".bias");
    const size_t width = gain.size();
    for (float* row = x.data(); row < x.data() + x.size(); row += width) {
      double mean = 0, square = 0;
      for (size_t i = 0; i < width; ++i) mean += row[i];
      mean /= static_cast<double>(width);
      for (size_t i = 0; i < width; ++i) square += (row[i] - mean) * (row[i] - mean);
      const double scale = 1 / std::sqrt(square / static_cast<double>(width) + 1e-5);
      for (size_t i = 0; i < width; ++i) row[i] = static_cast<float>((row[i] - mean) * scale * gain[i] + bias[i]);
    }
    return x;
  }
  static void silu(Values& x) {
    for (float& v : x) v = v / (1 + std::exp(-v));
  }
  static void add(Values& x, const Values& y, float scale) {
    for (size_t i = 0; i < x.size(); ++i) x[i] += scale * y[i];
  }
  // A strided convolution over time as a product with the frames in its window.
  Values halve(const std::string& name, const Values& x, int width) const {
    const int kernel = kSmall.subsample_kernel, rows = static_cast<int>(x.size()) / width, half = (rows + 1) / 2;
    Values window(static_cast<size_t>(half) * kernel * width);
    for (int t = 0; t < half; ++t) {
      for (int k = 0; k < kernel; ++k) {
        const int from = 2 * t + k - kernel / 2;
        if (from >= 0 && from < rows) std::copy_n(&x[from * width], width, &window[(t * kernel + k) * width]);
      }
    }
    Values y = linear(name, window, kernel * width);
    for (float& v : y) v = std::max(v, 0.f);
    return y;
  }
  Values attention(const std::string& p, const Values& x) const {
    const int width = kSmall.width, head = kSmall.head(), half = head / 2, frames = static_cast<int>(x.size()) / width;
    Values turned = x;
    for (int t = 0; t < frames; ++t) {
      for (int i = 0; i < width; ++i) {
        const int pair = i % head % half;
        const double angle = t * std::pow(static_cast<double>(kSmall.rope_base), -2.0 * pair / head);
        const float *a = &x[t * width + i / head * head + pair], *b = a + half;
        turned[t * width + i] = static_cast<float>(i % head < half ? *a * std::cos(angle) - *b * std::sin(angle)
                                                                   : *b * std::cos(angle) + *a * std::sin(angle));
      }
    }
    const Values qk = linear(p + "qk", turned, width), v = linear(p + "v", x, width);
    Values y(x.size(), 0.f);
    for (int h = 0; h < kSmall.heads; ++h) {
      for (int t = 0; t < frames; ++t) {
        std::vector<double> share(frames);
        double sum = 0;
        for (int s = 0; s < frames; ++s) {
          double score = 0;
          for (int i = h * head; i < (h + 1) * head; ++i) score += qk[t * 2 * width + i] * qk[(s * 2 + 1) * width + i];
          sum += share[s] = std::exp(score / std::sqrt(static_cast<double>(head)));
        }
        for (int s = 0; s < frames; ++s) {
          for (int i = h * head; i < (h + 1) * head; ++i) y[t * width + i] += static_cast<float>(share[s] / sum) * v[s * width + i];
        }
      }
    }
    return linear(p + "out", y, width);
  }
  Values convolution(const std::string& p, const Values& x) const {
    const int width = kSmall.width, kernel = kSmall.kernel, frames = static_cast<int>(x.size()) / width;
    const Values gates = linear(p + "gate", x, width), &weight = w.at(p + "depth.weight"), &bias = w.at(p + "depth.bias");
    Values y(x.size());
    for (int t = 0; t < frames; ++t) {
      for (int i = 0; i < width; ++i) {
        float sum = bias[i];
        for (int k = 0; k < kernel; ++k) {
          const int from = t + k - kernel / 2;
          if (from < 0 || from >= frames) continue;
          sum += weight[k * width + i] * gates[from * 2 * width + i] / (1 + std::exp(-gates[(from * 2 + 1) * width + i]));
        }
        y[t * width + i] = sum;
      }
    }
    y = norm(p + "depth_norm", y);
    silu(y);
    return linear(p + "out", y, width);
  }
  Values feed_forward(const std::string& p, const Values& x) const {
    Values hidden = linear(p + "up", norm(p + "norm", x), kSmall.width);
    silu(hidden);
    return linear(p + "down", hidden, kSmall.expansion * kSmall.width);
  }
  Values run(const Values& mel) const {
    Values x = halve("subsample.1", halve("subsample.0", mel, kMels), kSmall.width);
    for (int i = 0; i < kSmall.layers; ++i) {
      const std::string p = "layers." + std::to_string(i) + ".";
      add(x, feed_forward(p + "ffn1.", x), 0.5f);
      add(x, attention(p + "attn.", norm(p + "attn.norm", x)), 1);
      add(x, convolution(p + "conv.", norm(p + "conv.norm", x)), 1);
      add(x, feed_forward(p + "ffn2.", x), 0.5f);
      x = norm(p + "norm", x);
    }
    return linear("out", x, kSmall.width);
  }
};

float sigmoid(float x) { return 1 / (1 + std::exp(-x)); }

// The Zapformer in plain loops. Arrays are [frames][width], and those of the convolutions [frames][bands][channels].
struct PlainZapformer {
  const Weights& w;
  const Plain plain{w};

  static float swish(float x) {
    const float inner = 0.683202862739563f * x - 0.31602001190185547f;
    return inner * sigmoid(inner) - 0.012898006476461887f * x + 0.133248575988922f;
  }
  static float front_swish(float x) {
    const float inner = 0.639521598815918f * x - 2.087040662765503f;
    return inner * sigmoid(inner) - 0.021007252857089043f * x + 0.2303316444158554f;
  }
  // Divided by the root of the mean of its squares, times gain, plus bias if there is one.
  static Values rms(Values x, const Values& gain, const float* bias, double eps) {
    const size_t width = gain.size();
    for (float* row = x.data(); row < x.data() + x.size(); row += width) {
      double square = 0;
      for (size_t i = 0; i < width; ++i) square += static_cast<double>(row[i]) * row[i];
      const double scale = 1 / std::sqrt(square / static_cast<double>(width) + eps);
      for (size_t i = 0; i < width; ++i) row[i] = static_cast<float>(row[i] * scale * gain[i] + (bias ? bias[i] : 0));
    }
    return x;
  }
  Values weights_only(const std::string& name, const Values& x, int in) const {
    const Values& weight = w.at(name);
    const size_t out = weight.size() / in, rows = x.size() / in;
    Values y(rows * out);
    for (size_t t = 0; t < rows; ++t) {
      for (size_t o = 0; o < out; ++o) {
        double sum = 0;
        for (int i = 0; i < in; ++i) sum += static_cast<double>(x[t * in + i]) * weight[o * in + i];
        y[t * out + o] = static_cast<float>(sum);
      }
    }
    return y;
  }
  // 3 x 3 over time and bands. It never reads a later frame, except the second of two where it halves the frames.
  Values convolution(const std::string& name, const Values& x, int bands, int in, int out, bool halve) const {
    const Values &weight = w.at(name + ".weight"), &bias = w.at(name + ".bias");
    const int frames = static_cast<int>(x.size()) / (bands * in), rows = halve ? (frames + 1) / 2 : frames, columns = halve ? (bands - 1) / 2 : bands;
    Values y(static_cast<size_t>(rows) * columns * out);
    for (int t = 0; t < rows; ++t) {
      for (int f = 0; f < columns; ++f) {
        for (int o = 0; o < out; ++o) {
          double sum = bias[o];
          for (int k = 0; k < 9; ++k) {
            const int at = halve ? 2 * t + k / 3 - 1 : t + k / 3 - 2, band = halve ? 2 * f + k % 3 : f + k % 3 - 1;
            if (at < 0 || at >= frames || band < 0 || band >= bands) continue;
            for (int i = 0; i < in; ++i) sum += static_cast<double>(x[(at * bands + band) * in + i]) * weight[(o * in + i) * 9 + k];
          }
          y[(t * columns + f) * out + o] = swish(static_cast<float>(sum));
        }
      }
    }
    return y;
  }
  Values front(const Values& mel) const {
    const auto [c1, c2, c3] = kStacks.channels;
    const Values x = convolution("embed.conv3", convolution("embed.conv2", convolution("embed.conv1", mel, kMels, 1, c1, false), kMels, c1, c2, true),
                                 31, c2, c3, true);
    constexpr int kColumns = 15;
    const int frames = static_cast<int>(x.size()) / (kColumns * c3);
    const Values &weight = w.at("embed.depth.weight"), &bias = w.at("embed.depth.bias");
    Values y(x.size());
    for (int t = 0; t < frames; ++t) {
      for (int f = 0; f < kColumns; ++f) {
        for (int c = 0; c < c3; ++c) {
          float sum = bias[c];
          for (int k = 0; k < 9; ++k) {
            const int at = t + k / 3 - 2, band = f + k % 3 - 1;
            if (at >= 0 && band >= 0 && band < kColumns) sum += x[(at * kColumns + band) * c3 + c] * weight[c * 9 + k];
          }
          y[(t * kColumns + f) * c3 + c] = sum;
        }
      }
    }
    y = plain.linear("embed.up", y, c3);
    for (float& v : y) v = front_swish(v);
    y = plain.linear("embed.down", y, 3 * c3);
    Values flat(x.size());  // by channel, then band
    for (int t = 0; t < frames; ++t) {
      for (int f = 0; f < kColumns; ++f) {
        for (int c = 0; c < c3; ++c) {
          const size_t from = (static_cast<size_t>(t) * kColumns + f) * c3 + c;
          flat[(static_cast<size_t>(t) * c3 + c) * kColumns + f] = x[from] + y[from];
        }
      }
    }
    return plain.linear("embed.out", flat, kColumns * c3);
  }
  Values feed_forward(const std::string& p, const Values& x, int width) const {
    Values hidden = plain.linear(p + ".up", x, width);
    for (float& v : hidden) v = swish(v);
    return plain.linear(p + ".down", hidden, static_cast<int>(hidden.size() * width / x.size()));
  }
  // The frames that frame t sees: all, or those of its chunk and `left` before itself.
  struct Sight {
    int frames, chunk, left;
    int first(int t) const { return chunk ? std::max(0, t - left) : 0; }
    int end(int t) const { return chunk ? std::min((t / chunk + 1) * chunk, frames) : frames; }
  };
  Values attention(const std::string& p, const Values& normed, const Values& value, const ZapformerShape::Stack& s, const Sight& sight) const {
    const int inner = s.heads * s.head, half = s.head / 2;
    Values qk = plain.linear(p + "qk", normed, s.width);
    const Values vg = plain.linear(p + "vg", value, s.width);
    for (int t = 0; t < sight.frames; ++t) {
      for (int h = 0; h < 2 * s.heads; ++h) {
        for (int i = 0; i < half; ++i) {
          const double angle = t * std::pow(static_cast<double>(kZapformerRope), -2.0 * i / s.head);
          float &a = qk[t * 2 * inner + h * s.head + i], &b = (&a)[half];
          const double x = a * std::cos(angle) - b * std::sin(angle), y = b * std::cos(angle) + a * std::sin(angle);
          a = static_cast<float>(x);
          b = static_cast<float>(y);
        }
      }
    }
    Values y(static_cast<size_t>(sight.frames) * inner);
    for (int t = 0; t < sight.frames; ++t) {
      for (int h = 0; h < s.heads; ++h) {
        std::vector<double> share(sight.frames);
        double sum = 0;
        for (int u = sight.first(t); u < sight.end(t); ++u) {
          double score = 0;
          for (int i = h * s.head; i < (h + 1) * s.head; ++i) score += static_cast<double>(qk[t * 2 * inner + i]) * qk[(u * 2 + 1) * inner + i];
          sum += share[u] = std::exp(score / std::sqrt(static_cast<double>(s.head)));
        }
        for (int i = h * s.head; i < (h + 1) * s.head; ++i) {
          double mixed = 0;
          for (int u = sight.first(t); u < sight.end(t); ++u) mixed += share[u] / sum * vg[u * 3 * inner + i] * sigmoid(vg[(u * 3 + 1) * inner + i]);
          y[t * inner + i] = static_cast<float>(mixed) * sigmoid(vg[(t * 3 + 2) * inner + i]);
        }
      }
    }
    return plain.linear(p + "out", y, inner);
  }
  Values mix_in_time(const std::string& p, const Values& value, const ZapformerShape::Stack& s, const Sight& sight) const {
    const Values gated = plain.linear(p + "gate", value, s.width), &weight = w.at(p + "depth.weight"), &bias = w.at(p + "depth.bias"), &mean = w.at(p + "mean");
    Values y(value.size());
    for (int t = 0; t < sight.frames; ++t) {
      for (int i = 0; i < s.width; ++i) {
        const auto x = [&](int u) { return static_cast<double>(gated[u * 2 * s.width + i]); };
        double seen = 0, sum = bias[i];
        for (int u = sight.first(t); u < sight.end(t); ++u) seen += x(u);
        sum += seen / (sight.end(t) - sight.first(t)) * mean[i];
        for (int k = 0; k < s.kernel; ++k) {
          const int u = t + k - s.kernel / 2;
          if (u >= 0 && u < sight.end(t)) sum += x(u) * weight[k * s.width + i];
        }
        y[t * s.width + i] = swish(static_cast<float>(sum) * sigmoid(gated[(t * 2 + 1) * s.width + i]));
      }
    }
    return plain.linear(p + "out", y, s.width);
  }
  Values run(const Values& mel, const Values& language, int chunk) const {
    const int width = kStacks.width();
    Values state = front(mel);
    const size_t frames = state.size() / width;
    int index = 0;
    for (size_t i = 0; i < kStacks.stacks.size(); ++i) {
      const auto& s = kStacks.stacks[i];
      const std::string a = "stacks." + std::to_string(i) + ".";
      const Sight sight{static_cast<int>(frames + s.factor - 1) / s.factor, chunk / s.factor, kLeft / s.factor};
      state.resize(static_cast<size_t>(sight.frames) * s.factor * width);  // zeros after the end
      Values x = weights_only(a + "in.weight", state, width * s.factor), mix(x.size());
      const Values& shares = w.at(a + "mix");
      Plain::add(mix, x, shares[0]);
      for (float& v : x) v *= w.at(a + "scale")[0];
      for (int j = 0; j < s.layers; ++j) {
        const std::string b = a + "layers." + std::to_string(j) + ".";
        Values value = x;
        Plain::add(value, feed_forward(b + "ffn1", value, s.width), 1);
        Plain::add(value, attention(b + "attn.", rms(x, w.at(b + "attn.norm"), nullptr, 1e-6), value, s, sight), 1);
        if (s.kernel) {
          Plain::add(value, mix_in_time(b + "conv.", value, s, sight), 1);
          Plain::add(value, feed_forward(b + "ffn2", value, s.width), 1);
        }
        for (size_t k = 0; k < x.size(); ++k) x[k] += 0.25f * (value[k] - x[k]);
        Values gain = w.at(b + "norm"), film;
        if (++index % kStacks.film == 0) {
          film = plain.linear(b + "film", language, kLanguage);
          for (int k = 0; k < s.width; ++k) gain[k] *= 1 + film[k];
        }
        x = rms(x, gain, film.empty() ? nullptr : &film[s.width], 1e-6);
        Plain::add(mix, x, shares[j + 1]);
      }
      Plain::add(state, weights_only(a + "out.weight", mix, s.width), 1);
      state.resize(frames * width);
    }
    const double eps = w.at("norm.eps")[0];
    state = rms(state, Values(width, w.at("norm.scale")[0]), nullptr, eps * eps);
    Values both;
    for (size_t t = 0; t < frames; ++t) {
      both.insert(both.end(), &state[t * width], &state[t * width] + width);
      both.insert(both.end(), language.begin(), language.end());
    }
    Values hidden = plain.linear("language.up", both, width + kLanguage);
    for (float& v : hidden) v = std::max(v, 0.f);
    Plain::add(state, plain.linear("language.down", hidden, kLanguageHidden), 1);
    return plain.linear("out", state, width);
  }
};

// An F32 pack that has its matrices in 16 bits never runs as an F16 one: it is computed with in F32 or refused.
TEST(a_pack_loads_only_as_its_own_model) {
  const auto path = std::filesystem::temp_directory_path() / "mm_gigaam_name.gguf";
  const auto refused = [&](const char* name, const char* converter, const std::string& model) {
    Writer to(kPrecisions[0]);
    gguf_set_val_str(to.gguf, "general.architecture", "gigaam");
    gguf_set_val_str(to.gguf, "general.name", name);
    gguf_set_val_str(to.gguf, "gigaam.converter_version", converter);
    to.add("norm.weight", 8, 1, false, 1, 0);
    to.save(path);
    try {
      Pack(path).check(model);
      return false;
    } catch (const std::runtime_error&) {
      return true;
    }
  };
  CHECK(!refused("GigaAM v3 e2e_rnnt", "1", "gigaam-v3-e2e-rnnt"));
  CHECK(!refused("GigaAM Multilingual v2 rnnt", "1", "gigaam-multilingual-v2-rnnt"));
  CHECK(refused("GigaAM Multilingual v2 rnnt", "1", "gigaam-v4-rnnt"));
  CHECK(refused("GigaAM v3 ctc", "1", "gigaam-v3-e2e-rnnt"));
  CHECK(refused("GigaAM v4 rnnt", "2", "gigaam-v4-rnnt"));
  std::filesystem::remove(path);
}

TEST(f32_packs_in_16_bits_are_f32) {
  const auto path = std::filesystem::temp_directory_path() / "mm_gigaam_test_types.gguf";
  const auto type = [&](const Precision& precision) {
    write_pack(path, precision);
    return Pack::type(Pack(path).find("subsample.0.weight", true, kMels * kSmall.subsample_kernel, kSmall.width));
  };
  CHECK(type({"", GGML_TYPE_F32, 0}) == GGML_TYPE_F32);
  CHECK(type({"", GGML_TYPE_F16, 0, true}) == GGML_TYPE_F32);
  CHECK(type({"", GGML_TYPE_F16, 0}) == GGML_TYPE_F16);
  bool refused = false;
  try {
    type({"", GGML_TYPE_BF16, 0, true});
  } catch (const std::runtime_error&) {
    refused = true;
  }
  CHECK(refused);
  std::filesystem::remove(path);
}

TEST(encoder_matches_plain_loops) {
  Random random;
  for (const Precision& precision : kPrecisions) {
    const auto path = std::filesystem::temp_directory_path() / "mm_gigaam_test.gguf";
    const Weights weights = write_pack(path, precision);
    for (const int mel : {1, 7, 64, 333, 700}) {
      Values input(static_cast<size_t>(mel) * kMels);
      for (float& x : input) x = 2 * random();
      const Values want = Plain{weights}.run(input);
      for (int slower = 0; const Kernels* kernels = cpu_kernels(slower); ++slower) {
        for (const int threads : {1, 3, 8}) {
          Team team(threads);
          const Pack pack(path);
          const auto encoder = cpu_conformer(pack, "", kSmall, {kOut}, 1000, *kernels, team);
          Values got(want.size());
          void* out = got.data();
          encoder->run({input.data(), mel}, &out);
          const double error = distance(got, want);
          if (!(error < precision.tolerance)) std::printf("%s, %d mel frames, kernels %d, %d threads: %g\n", precision.name, mel, slower, threads, error);
          CHECK(error < precision.tolerance);
        }
      }
    }
    std::filesystem::remove(path);
  }
}

TEST(zapformer_matches_plain_loops_live_and_at_once) {
  Random random;
  Values language(kLanguage);
  for (float& x : language) x = random();
  for (const Precision& precision : kPrecisions) {
    const auto path = std::filesystem::temp_directory_path() / "mm_gigaam_test_z.gguf";
    const Weights weights = write_zapformer(path, precision);
    const Pack pack(path);
    for (const int mel : {1, 63, 64, 370, 1001}) {
      Values input(static_cast<size_t>(mel) * kMels);
      for (float& x : input) x = 2 * random();
      for (const int chunk : {0, 4, 16}) {
        const auto whole = [&](const Kernels& kernels, int threads) {
          Team team(threads);
          Values out(static_cast<size_t>(encoder_frames(mel)) * kOut.outputs);
          void* to = out.data();
          cpu_zapformer(pack, kStacks, {kOut}, 1100, kernels, team)->run({input.data(), mel, language.data(), chunk}, &to);
          return out;
        };
        const Values want = PlainZapformer{weights}.run(input, language, chunk);
        for (int slower = 0; const Kernels* kernels = cpu_kernels(slower); ++slower) {
          for (const int threads : {1, 3, 8}) {
            const double error = distance(whole(*kernels, threads), want);
            if (!(error < precision.tolerance)) std::printf("%s, %d mel frames, chunk %d, kernels %d, %d threads: %g\n", precision.name, mel, chunk, slower, threads, error);
            CHECK(error < precision.tolerance);
          }
          for (const int chunks : {1, 3}) {  // as many of them arrive at a time
            if (!chunk) continue;
            Team team(3);
            const auto encoder = cpu_zapformer(pack, kStacks, {kOut}, 1100, *kernels, team);
            Stream stream;
            Values live(want.size());
            for (int at = 0; at < mel; at += 4 * chunk * chunks) {
              const int frames = std::min(4 * chunk * chunks, mel - at);
              void* to = live.data() + static_cast<size_t>(encoder_frames(at)) * kOut.outputs;
              encoder->run({input.data() + static_cast<size_t>(at) * kMels, frames, language.data(), chunk, &stream}, &to);
            }
            const double error = distance(live, want);
            if (!(error < precision.tolerance)) std::printf("%s, %d mel frames live, chunk %d x %d, kernels %d: %g\n", precision.name, mel, chunk, chunks, slower, error);
            CHECK(error < precision.tolerance);
          }
        }
      }
    }
    std::filesystem::remove(path);
  }
}

// The publisher's greedy search for one recording, in plain loops.
std::vector<Token> plain_search(const Transducer::Weights& w, int classes, int max_symbols, const Values& frames) {
  const auto product = [](const float* m, const Values& x, const float* bias, int outputs) {
    Values y(outputs);
    for (int i = 0; i < outputs; ++i) {
      double sum = bias ? bias[i] : 0;
      for (int k = 0; k < kState; ++k) sum += static_cast<double>(m[i * kState + k]) * x[k];
      y[i] = static_cast<float>(sum);
    }
    return y;
  };
  std::vector<Token> tokens;
  Values hidden(kState), cell(kState);
  int token = -1;
  for (int t = 0; t < static_cast<int>(frames.size()) / kState; ++t) {
    for (int symbols = 0; symbols < max_symbols; ++symbols) {
      Values embedding(kState), next_cell(kState), next_hidden(kState);
      if (token >= 0) std::copy_n(w.embedding + token * kState, kState, embedding.data());
      const Values a = product(w.input, embedding, w.bias, 4 * kState), b = product(w.hidden, hidden, nullptr, 4 * kState);
      const auto gate = [&](int g, int i) { return a[g * kState + i] + b[g * kState + i]; };
      for (int i = 0; i < kState; ++i) {
        next_cell[i] = sigmoid(gate(1, i)) * cell[i] + sigmoid(gate(0, i)) * std::tanh(gate(2, i));
        next_hidden[i] = sigmoid(gate(3, i)) * std::tanh(next_cell[i]);
      }
      Values joint = product(w.predictor, next_hidden, w.predictor_bias, kState);
      for (int i = 0; i < kState; ++i) joint[i] = std::max(joint[i] + frames[t * kState + i], 0.f);
      const Values scores = product(w.out, joint, w.out_bias, classes);
      const int best = static_cast<int>(std::max_element(scores.begin(), scores.end()) - scores.begin());
      if (best == classes - 1) break;
      tokens.push_back({token = best, t});
      hidden = next_hidden;
      cell = next_cell;
    }
  }
  return tokens;
}

TEST(transducer_matches_plain_loops) {
  Random random;
  constexpr int kClasses = 37, kMost = 3;
  const auto values = [&](size_t n, float scale) {
    Values v(n);
    for (float& x : v) x = scale * random();
    return v;
  };
  const Values embedding = values(kClasses * kState, 1), input = values(4 * kState * kState, 0.1f), hidden = values(4 * kState * kState, 0.1f);
  const Values bias = values(4 * kState, 0.5f), predictor = values(kState * kState, 0.1f), predictor_bias = values(kState, 0.5f);
  const Values out = values(kClasses * kState, 0.1f);
  Values out_bias = values(kClasses, 0.1f);
  out_bias.back() += 1.1f;
  const Transducer::Weights w{embedding.data(), input.data(), hidden.data(), bias.data(),
                              predictor.data(), predictor_bias.data(), out.data(), out_bias.data()};
  std::vector<Values> recordings;
  for (const int frames : {1, 2, 5, 40, 41, 90, 3, 17, 64, 10}) recordings.push_back(values(static_cast<size_t>(frames) * kState, 0.6f));
  std::vector<std::vector<Token>> want;
  size_t blanks = 0, written = 0;
  for (const Values& frames : recordings) {
    want.push_back(plain_search(w, kClasses, kMost, frames));
    written += want.back().size();
    for (int t = 0; t < static_cast<int>(frames.size()) / kState; ++t) {
      blanks += std::none_of(want.back().begin(), want.back().end(), [&](const Token& token) { return token.frame == t; });
    }
  }
  CHECK(blanks > 20 && written > 20);
  const auto same = [](const std::vector<Token>& a, const std::vector<Token>& b) {
    return std::equal(a.begin(), a.end(), b.begin(), b.end(), [](Token x, Token y) { return x.id == y.id && x.frame == y.frame; });
  };
  for (int slower = 0; const Kernels* kernels = cpu_kernels(slower); ++slower) {
    for (const int threads : {1, 3, 8}) {
      Team team(threads);
      const Transducer search(w, kClasses, kMost, *kernels, team);
      std::vector<std::vector<Token>> together(recordings.size());
      std::vector<Transducer::Clip> clips;
      for (size_t i = 0; i < recordings.size(); ++i) {
        clips.push_back({recordings[i].data(), static_cast<int>(recordings[i].size()) / kState, &together[i]});
      }
      search.search(team, clips);
      for (size_t i = 0; i < recordings.size(); ++i) {
        CHECK(same(together[i], want[i]));
        std::vector<Token> parts;  // the same recording in parts of 7 frames
        Transducer::State state;
        for (int at = 0; at < clips[i].count; at += 7) {
          std::vector<Token> part;
          const Transducer::Clip clip{clips[i].frames + at * kState, std::min(7, clips[i].count - at), &part, &state};
          search.search(team, {&clip, 1});
          for (const Token& token : part) parts.push_back({token.id, token.frame + at});
        }
        CHECK(same(parts, want[i]));
      }
    }
  }
}

TEST(long_recordings_are_cut_at_pauses) {
  // 100 s of speech with pauses of 0.2 s every 10 s, then 5 s of silence and 2 s of speech.
  std::vector<float> speech(2675, 0.9f);
  for (int s = 1; s < 10; ++s) std::fill_n(speech.begin() + s * 250, 5, 0.f);
  std::fill_n(speech.begin() + 2500, 125, 0.f);
  const auto parts = segments(speech, 107, {});
  CHECK(!parts.empty());
  double last = 0;
  for (const auto& [start, end] : parts) {
    CHECK(start >= last - 0.5 && end > start);
    CHECK(end - start <= 30.001);
    last = end;
  }
  CHECK(std::abs(parts.back().first - 104.8) < 0.05 && std::abs(parts.back().second - 107) < 0.05);
  CHECK(segments(std::vector<float>(2675, 0.f), 107, {}).empty());
}

}  // namespace

int main() { return vctest::run_all(); }

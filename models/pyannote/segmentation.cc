// Every layer works time major (frames x channels), so that a convolution over k frames is one matrix product whose
// rows are windows of the input read where they lie: row t starts t * stride * channels values in.
#include "segmentation.h"

#include "vc/cpu/kernels.h"
#include "vc/cpu/lstm.h"

#include <gguf.h>

#include <ggml.h>

#include <algorithm>
#include <cmath>
#include <cstring>
#include <stdexcept>
#include <string>
#include <vector>

namespace mm_pyannote {
namespace {

constexpr int kFilters = 80, kTaps = 251, kStride = 10, kChannels = 60, kKernel = 5, kPool = 3;
constexpr int kHidden = 128, kLayers = 4, kLinear = 128, kClasses = 7;
constexpr float kSlope = 0.01f;  // LeakyReLU

// The GGUF's F32 tensors by name, all read at once: they are 6 MB.
class Weights {
 public:
  explicit Weights(const std::filesystem::path& path) {
    const auto utf8 = path.u8string();
    ggml_context* data = nullptr;
    gguf_.reset(gguf_init_from_file(reinterpret_cast<const char*>(utf8.c_str()), {false, &data}));
    data_.reset(data);
    if (!gguf_) throw std::runtime_error("pyannote pack: not a GGUF file");
  }

  const float* get(const std::string& name, size_t values) const {
    const ggml_tensor* t = ggml_get_tensor(data_.get(), name.c_str());
    if (!t || t->type != GGML_TYPE_F32 || static_cast<size_t>(ggml_nelements(t)) != values) {
      throw std::runtime_error("pyannote pack: tensor " + name + " is missing or has the wrong type or size");
    }
    return static_cast<const float*>(t->data);
  }

 private:
  struct Free {
    void operator()(gguf_context* p) const { gguf_free(p); }
    void operator()(ggml_context* p) const { ggml_free(p); }
  };
  std::unique_ptr<gguf_context, Free> gguf_;
  std::unique_ptr<ggml_context, Free> data_;
};

struct Norm {  // the affine of an instance normalisation
  std::vector<float> weight, bias;
};

struct Linear {
  vc::cpu::PackedB weight;
  std::vector<float> bias;
  int in = 0, out = 0;
};

// Instance normalisation of each of `channels` columns over `frames` rows (biased variance, as PyTorch), its affine,
// and a LeakyReLU where asked.
void normalise(float* x, int frames, int channels, const Norm& norm, bool leaky) {
  std::vector<double> mean(channels, 0), spread(channels, 0);
  for (int t = 0; t < frames; ++t) {
    for (int c = 0; c < channels; ++c) mean[c] += x[static_cast<size_t>(t) * channels + c];
  }
  for (double& m : mean) m /= frames;
  for (int t = 0; t < frames; ++t) {
    for (int c = 0; c < channels; ++c) {
      const double d = x[static_cast<size_t>(t) * channels + c] - mean[c];
      spread[c] += d * d;
    }
  }
  std::vector<float> scale(channels), shift(channels);
  for (int c = 0; c < channels; ++c) {
    const float gain = norm.weight[c] / std::sqrt(static_cast<float>(spread[c] / frames) + 1e-5f);
    scale[c] = gain;
    shift[c] = norm.bias[c] - static_cast<float>(mean[c]) * gain;
  }
  for (int t = 0; t < frames; ++t) {
    float* row = x + static_cast<size_t>(t) * channels;
    for (int c = 0; c < channels; ++c) {
      const float v = row[c] * scale[c] + shift[c];
      row[c] = leaky && v < 0 ? kSlope * v : v;
    }
  }
}

// The largest of each kPool frames, or of their magnitudes. Returns the frames left.
int pool(float* x, int frames, int channels, bool magnitude) {
  const int left = frames / kPool;
  for (int t = 0; t < left; ++t) {
    for (int c = 0; c < channels; ++c) {
      float best = -INFINITY;
      for (int k = 0; k < kPool; ++k) {
        const float v = x[static_cast<size_t>(t * kPool + k) * channels + c];
        best = std::max(best, magnitude ? std::fabs(v) : v);
      }
      x[static_cast<size_t>(t) * channels + c] = best;
    }
  }
  return left;
}

void apply(const Linear& l, const float* x, int64_t ldx, float* y, int rows) {
  vc::cpu::Epilogue epilogue;
  epilogue.bias = l.bias.empty() ? nullptr : l.bias.data();
  vc::cpu::gemm(x, ldx, l.weight, y, l.out, rows, epilogue, nullptr);
}

}  // namespace

struct Segmentation::Net {
  float wave_weight = 1, wave_bias = 0;
  Linear sinc, conv[2], linear[2], classifier;
  Norm norm[3];
  vc::cpu::PackedLstm lstm[kLayers][2];
};

Segmentation::Segmentation(const std::filesystem::path& pack) : net_(std::make_unique<Net>()) {
  const Weights w(pack);
  Net& n = *net_;
  const auto vec = [&](const std::string& name, size_t values) {
    const float* p = w.get("segmentation." + name, values);
    return std::vector<float>(p, p + values);
  };
  n.wave_weight = vec("wav_norm.weight", 1)[0];
  n.wave_bias = vec("wav_norm.bias", 1)[0];
  n.sinc = {vc::cpu::pack_b(w.get("segmentation.filters", size_t{kFilters} * kTaps), kTaps, kFilters, kTaps, true),
            {}, kTaps, kFilters};
  const int channels[] = {kFilters, kChannels, kChannels};
  for (int i = 0; i < 3; ++i) {
    const std::string p = "norm" + std::to_string(i);
    n.norm[i] = {vec(p + ".weight", channels[i]), vec(p + ".bias", channels[i])};
  }
  for (int i = 0; i < 2; ++i) {
    // [out][in][taps] as the publisher stores it, into the matrix a window of taps rows of `in` multiplies.
    const std::string p = "conv" + std::to_string(i + 1);
    const int in = channels[i], out = channels[i + 1];
    const std::vector<float> stored = vec(p + ".weight", static_cast<size_t>(out) * in * kKernel);
    std::vector<float> matrix(stored.size());
    for (int o = 0; o < out; ++o) {
      for (int c = 0; c < in; ++c) {
        for (int k = 0; k < kKernel; ++k) {
          matrix[static_cast<size_t>(k * in + c) * out + o] = stored[static_cast<size_t>(o * in + c) * kKernel + k];
        }
      }
    }
    n.conv[i] = {vc::cpu::pack_b(matrix.data(), in * kKernel, out, out, false), vec(p + ".bias", out), in * kKernel, out};
  }
  for (int l = 0; l < kLayers; ++l) {
    for (int d = 0; d < 2; ++d) {
      const std::string p = "segmentation.lstm." + std::to_string(l) + (d ? ".bwd." : ".fwd.");
      const int in = l ? 2 * kHidden : kChannels;
      vc::cpu::LstmWeights weights;
      weights.input = in;
      weights.hidden = kHidden;
      weights.w_ih = w.get(p + "w_ih", size_t{4} * kHidden * in);
      weights.w_hh = w.get(p + "w_hh", size_t{4} * kHidden * kHidden);
      weights.b_ih = w.get(p + "b_ih", size_t{4} * kHidden);
      weights.b_hh = w.get(p + "b_hh", size_t{4} * kHidden);
      n.lstm[l][d] = vc::cpu::pack_lstm(weights);
    }
  }
  const auto linear = [&](const std::string& name, int in, int out) {
    return Linear{vc::cpu::pack_b(w.get("segmentation." + name + ".weight", static_cast<size_t>(in) * out), in, out, in, true),
                  vec(name + ".bias", out), in, out};
  };
  n.linear[0] = linear("linear.0", 2 * kHidden, kLinear);
  n.linear[1] = linear("linear.1", kLinear, kLinear);
  n.classifier = linear("classifier", kLinear, kClasses);
}

Segmentation::~Segmentation() = default;

void Segmentation::run(const float* chunk, uint8_t* out) const {
  const Net& n = *net_;
  std::vector<float> wave(chunk, chunk + kChunk);
  normalise(wave.data(), kChunk, 1, {{n.wave_weight}, {n.wave_bias}}, false);

  int frames = (kChunk - kTaps) / kStride + 1;
  std::vector<float> x(static_cast<size_t>(frames) * kFilters), y;
  apply(n.sinc, wave.data(), kStride, x.data(), frames);
  frames = pool(x.data(), frames, kFilters, true);  // the publisher takes |x| before this first pooling
  normalise(x.data(), frames, kFilters, n.norm[0], true);
  int channels = kFilters;
  for (int i = 0; i < 2; ++i) {
    frames -= kKernel - 1;
    y.resize(static_cast<size_t>(frames) * kChannels);
    apply(n.conv[i], x.data(), channels, y.data(), frames);
    frames = pool(y.data(), frames, kChannels, false);
    normalise(y.data(), frames, kChannels, n.norm[i + 1], true);
    x.swap(y);
    channels = kChannels;
  }
  if (frames != kFrames) throw std::logic_error("pyannote segmentation: unexpected frame count");

  std::vector<float> hidden(static_cast<size_t>(frames) * 2 * kHidden), next(hidden.size());
  vc::cpu::bilstm(n.lstm[0][0], n.lstm[0][1], x.data(), kChannels, frames, hidden.data(), nullptr);
  for (int l = 1; l < kLayers; ++l) {
    vc::cpu::bilstm(n.lstm[l][0], n.lstm[l][1], hidden.data(), 2 * kHidden, frames, next.data(), nullptr);
    hidden.swap(next);
  }

  std::vector<float> a(static_cast<size_t>(frames) * kLinear), b(a.size()), scores(static_cast<size_t>(frames) * kClasses);
  const auto leaky = [](std::vector<float>& v) {
    for (float& f : v) f = f < 0 ? kSlope * f : f;
  };
  apply(n.linear[0], hidden.data(), 2 * kHidden, a.data(), frames);
  leaky(a);
  apply(n.linear[1], a.data(), kLinear, b.data(), frames);
  leaky(b);
  apply(n.classifier, b.data(), kLinear, scores.data(), frames);

  // The classes are the sets of at most two of three speakers, smallest first, as bit masks. The publisher takes the
  // most probable one; the softmax before that changes no order.
  constexpr uint8_t kSets[kClasses] = {0, 1, 2, 4, 3, 5, 6};
  for (int t = 0; t < frames; ++t) {
    const float* row = scores.data() + static_cast<size_t>(t) * kClasses;
    out[t] = kSets[std::max_element(row, row + kClasses) - row];
  }
}

}  // namespace mm_pyannote

// SPDX-License-Identifier: Apache-2.0
// Ported from tinyasr (src/lid/mod.rs).
#include "lid.h"

#include "host.h"

#include <ggml-alloc.h>
#include <gguf.h>

#include <algorithm>
#include <cmath>
#include <cstring>
#include <fstream>
#include <memory>
#include <stdexcept>

namespace tinyasr {
namespace {

constexpr int kRate = 16000, kFft = 400, kHop = 160, kBinsFft = kFft / 2 + 1;
constexpr size_t kMaxSamples = 30 * kRate;
// Silero's own speech timestamps: a stretch begins above kOn and ends after kMinSilence at or below kOff; shorter than
// kMinSpeech it is dropped; each is kept with kPad around it.
constexpr float kOn = 0.5f, kOff = 0.35f;
constexpr size_t kMinSpeech = kRate / 4, kMinSilence = kRate / 10, kPad = kRate / 5;

using Gguf = std::unique_ptr<gguf_context, void (*)(gguf_context*)>;
using Graph = std::unique_ptr<ggml_context, void (*)(ggml_context*)>;

std::string_view base(std::string_view code) { return code.substr(0, code.find_first_of("-_")); }

bool same(std::string_view a, std::string_view b) {
  return a.size() == b.size() && std::equal(a.begin(), a.end(), b.begin(), [](char x, char y) {
    return std::tolower(static_cast<unsigned char>(x)) == std::tolower(static_cast<unsigned char>(y));
  });
}

// `allowed` names the model language `lang`: the same code, its base ("ku" allows "ku-Sorani"), or a variant of it.
bool allows(std::string_view allowed, std::string_view lang) {
  return same(allowed, lang) || same(base(allowed), lang) || (base(allowed).size() == allowed.size() && same(allowed, base(lang)));
}

// Rows of [channel][tap] for a 3-wide convolution with one frame of padding, over frames x channels input.
std::vector<float> im2col(const std::vector<float>& x, size_t frames, size_t channels, size_t out_frames, size_t stride) {
  std::vector<float> col(out_frames * channels * 3, 0.f);
  for (size_t t = 0; t < out_frames; ++t) {
    for (size_t j = 0; j < 3; ++j) {
      const ptrdiff_t src = static_cast<ptrdiff_t>(t * stride + j) - 1;
      if (src < 0 || static_cast<size_t>(src) >= frames) continue;
      for (size_t i = 0; i < channels; ++i) col[t * channels * 3 + i * 3 + j] = x[static_cast<size_t>(src) * channels + i];
    }
  }
  return col;
}

// Builds a graph with `build`, which returns its output, runs it on `backend` and reads the output.
template <typename Build>
std::vector<float> compute(ggml_backend_t backend, const Build& build) {
  constexpr size_t kNodes = 2048;
  const size_t size = ggml_tensor_overhead() * kNodes + ggml_graph_overhead_custom(kNodes, false);
  const Graph ctx(ggml_init({size, nullptr, true}), ggml_free);
  ggml_cgraph* graph = ggml_new_graph_custom(ctx.get(), kNodes, false);
  std::vector<std::pair<ggml_tensor*, const float*>> inputs;
  const auto input = [&](const std::vector<float>& data, int64_t width) {
    ggml_tensor* t = ggml_new_tensor_2d(ctx.get(), GGML_TYPE_F32, width, static_cast<int64_t>(data.size()) / width);
    ggml_set_input(t);
    inputs.emplace_back(t, data.data());
    return t;
  };
  ggml_tensor* out = build(ctx.get(), input);
  ggml_set_output(out);
  ggml_build_forward_expand(graph, out);
  const std::unique_ptr<ggml_gallocr, void (*)(ggml_gallocr_t)> alloc(ggml_gallocr_new(ggml_backend_get_default_buffer_type(backend)),
                                                                       ggml_gallocr_free);
  if (!ggml_gallocr_alloc_graph(alloc.get(), graph)) throw std::runtime_error("language identification: out of memory");
  for (const auto& [t, data] : inputs) ggml_backend_tensor_set(t, data, 0, ggml_nbytes(t));
  if (ggml_backend_graph_compute(backend, graph) != GGML_STATUS_SUCCESS) throw std::runtime_error("language identification failed");
  std::vector<float> result(static_cast<size_t>(ggml_nelements(out)));
  ggml_backend_tensor_get(out, result.data(), 0, ggml_nbytes(out));
  return result;
}

}  // namespace

Lid::Lid(const std::string& path, ggml_backend_t backend) {
  ggml_context* meta = nullptr;
  const Gguf file(gguf_init_from_file(path.c_str(), {true, &meta}), gguf_free);
  const Graph meta_guard(meta, ggml_free);
  if (!file) throw std::runtime_error("cannot read the language identification file " + path);
  const auto key = [&](const char* name) {
    const int64_t at = gguf_find_key(file.get(), name);
    if (at < 0) throw std::runtime_error(path + " is not a TinyASR language identification file");
    return at;
  };
  const auto number = [&](const char* name) { return static_cast<int>(gguf_get_val_u32(file.get(), key(name))); };
  mels_ = number("tinyasr_lid.n_mels");
  dim_ = number("tinyasr_lid.dim");
  heads_ = number("tinyasr_lid.heads");
  layers_ = number("tinyasr_lid.layers");
  for (const auto& [name, out] : {std::pair{"tinyasr_lid.languages", &codes_}, std::pair{"tinyasr_lid.sisters", &sisters_}}) {
    const int64_t at = key(name);
    for (size_t i = 0; i < gguf_get_arr_n(file.get(), at); ++i) out->push_back(gguf_get_arr_str(file.get(), at, i));
  }

  const int64_t count = gguf_get_n_tensors(file.get());
  ctx_ = ggml_init({ggml_tensor_overhead() * static_cast<size_t>(count), nullptr, true});
  for (ggml_tensor* t = ggml_get_first_tensor(meta); t; t = ggml_get_next_tensor(meta, t)) {
    ggml_set_name(ggml_dup_tensor(ctx_, t), t->name);
  }
  buffer_ = ggml_backend_alloc_ctx_tensors(ctx_, backend);
  if (!buffer_) throw std::bad_alloc();
  ggml_backend_buffer_set_usage(buffer_, GGML_BACKEND_BUFFER_USAGE_WEIGHTS);
  std::ifstream in(path, std::ios::binary);
  std::vector<char> data;
  for (ggml_tensor* t = ggml_get_first_tensor(ctx_); t; t = ggml_get_next_tensor(ctx_, t)) {
    const int64_t at = gguf_find_tensor(file.get(), t->name);
    data.resize(ggml_nbytes(t));
    in.seekg(static_cast<std::streamoff>(gguf_get_data_offset(file.get()) + gguf_get_tensor_offset(file.get(), at)));
    if (!in.read(data.data(), static_cast<std::streamsize>(data.size()))) throw std::runtime_error("truncated file " + path);
    ggml_backend_tensor_set(t, data.data(), 0, data.size());
  }
  const auto host = [&](const char* name) {
    ggml_tensor* t = tensor(name);
    std::vector<float> x(static_cast<size_t>(ggml_nelements(t)));
    ggml_backend_tensor_get(t, x.data(), 0, x.size() * sizeof(float));
    return x;
  };
  mel_filters_ = host("mel_filters");
  pool_ = host("pool.weight");
  pool_bias_ = host("pool.bias")[0];

  constexpr double kPi = 3.14159265358979323846;
  for (int n = 0; n < kFft; ++n) {
    window_.push_back(static_cast<float>(0.5 - 0.5 * std::cos(2 * kPi * n / kFft)));
  }
  for (int k = 0; k < kBinsFft; ++k) {
    for (int n = 0; n < kFft; ++n) {
      const double a = 2 * kPi * ((k * n) % kFft) / kFft;
      cos_.push_back(static_cast<float>(std::cos(a)));
      sin_.push_back(static_cast<float>(std::sin(a)));
    }
  }
  const size_t len = kMaxSamples / kHop / 2, half = static_cast<size_t>(dim_) / 2;
  const double inc = std::log(10000.0) / static_cast<double>(half - 1);
  positions_.resize(len * static_cast<size_t>(dim_));
  for (size_t t = 0; t < len; ++t) {
    for (size_t i = 0; i < half; ++i) {
      const double a = static_cast<double>(t) * std::exp(-inc * static_cast<double>(i));
      positions_[t * static_cast<size_t>(dim_) + i] = static_cast<float>(std::sin(a));
      positions_[t * static_cast<size_t>(dim_) + half + i] = static_cast<float>(std::cos(a));
    }
  }
}

Lid::~Lid() {
  if (buffer_) ggml_backend_buffer_free(buffer_);
  if (ctx_) ggml_free(ctx_);
}

ggml_tensor* Lid::tensor(const std::string& name) const {
  ggml_tensor* t = ggml_get_tensor(ctx_, name.c_str());
  if (!t) throw std::runtime_error("the language identification file has no tensor " + name);
  return t;
}

std::vector<float> Lid::predict(const float* audio, size_t n, ggml_backend_t backend) const {
  n = std::min(n, kMaxSamples);
  // whole encoder frames of 20 ms, at least one
  const size_t padded = std::max<size_t>((n + 2 * kHop - 1) / (2 * kHop), 1) * 2 * kHop;
  std::vector<float> x(padded, 0.f);
  std::copy(audio, audio + n, x.begin());

  // Whisper's log-mel: periodic Hann window, reflected edges, log10, clipped 8 below the loudest value
  const size_t frames = padded / kHop, mels = static_cast<size_t>(mels_);
  std::vector<float> mel(frames * mels), win(kFft), power(kBinsFft);
  const ptrdiff_t last = static_cast<ptrdiff_t>(padded) - 1;
  float top = -1e30f;
  for (size_t t = 0; t < frames; ++t) {
    const ptrdiff_t start = static_cast<ptrdiff_t>(t * kHop) - kFft / 2;
    for (int k = 0; k < kFft; ++k) {
      ptrdiff_t i = start + k;
      if (i < 0) i = -i;
      if (i > last) i = 2 * last - i;
      win[static_cast<size_t>(k)] = x[static_cast<size_t>(std::clamp<ptrdiff_t>(i, 0, last))] * window_[static_cast<size_t>(k)];
    }
    for (size_t k = 0; k < kBinsFft; ++k) {
      const float re = dot(cos_.data() + k * kFft, win.data(), kFft), im = dot(sin_.data() + k * kFft, win.data(), kFft);
      power[k] = re * re + im * im;
    }
    for (size_t m = 0; m < mels; ++m) {
      const float v = std::log10(std::max(dot(mel_filters_.data() + m * kBinsFft, power.data(), kBinsFft), 1e-10f));
      mel[t * mels + m] = v;
      top = std::max(top, v);
    }
  }
  for (float& v : mel) v = (std::max(v, top - 8.f) + 4.f) / 4.f;

  const int64_t d = dim_, t = static_cast<int64_t>(frames) / 2;
  const auto linear = [this](ggml_context* ctx, ggml_tensor* in, const std::string& name) {
    return ggml_add(ctx, ggml_mul_mat(ctx, tensor(name + ".weight"), in), tensor(name + ".bias"));
  };
  const std::vector<float> first = im2col(mel, frames, mels, frames, 1);
  const std::vector<float> hidden = compute(backend, [&](ggml_context* ctx, const auto& input) {
    return ggml_gelu_erf(ctx, linear(ctx, input(first, static_cast<int64_t>(mels) * 3), "conv1"));
  });
  const std::vector<float> second = im2col(hidden, frames, static_cast<size_t>(d), static_cast<size_t>(t), 2);
  const std::vector<float> positions(positions_.begin(), positions_.begin() + t * d);
  const std::vector<float> encoded = compute(backend, [&](ggml_context* ctx, const auto& input) {
    const auto norm = [&](ggml_tensor* in, const std::string& name) {
      return ggml_add(ctx, ggml_mul(ctx, ggml_norm(ctx, in, 1e-5f), tensor(name + ".weight")), tensor(name + ".bias"));
    };
    const int64_t dh = d / heads_;
    ggml_tensor* h = ggml_gelu_erf(ctx, linear(ctx, input(second, d * 3), "conv2"));
    h = ggml_add(ctx, h, input(positions, d));
    for (int i = 0; i < layers_; ++i) {
      const std::string p = "blk." + std::to_string(i) + ".";
      // q, k and v side by side: split into dh x frames x (3 heads)
      ggml_tensor* qkv = linear(ctx, norm(h, p + "ln1"), p + "qkv");
      qkv = ggml_cont(ctx, ggml_permute(ctx, ggml_reshape_3d(ctx, qkv, dh, 3 * heads_, t), 0, 2, 1, 3));
      const auto part = [&](int at) {
        return ggml_view_3d(ctx, qkv, dh, t, heads_, qkv->nb[1], qkv->nb[2],
                            static_cast<size_t>(at * heads_) * qkv->nb[2]);
      };
      ggml_tensor* att = ggml_mul_mat(ctx, part(1), part(0));  // keys x queries x heads
      att = ggml_soft_max(ctx, ggml_scale(ctx, att, 1.f / std::sqrt(static_cast<float>(dh))));
      ggml_tensor* v = ggml_cont(ctx, ggml_permute(ctx, part(2), 1, 0, 2, 3));  // keys x dh x heads
      ggml_tensor* mixed = ggml_mul_mat(ctx, v, att);                            // dh x queries x heads
      mixed = ggml_cont(ctx, ggml_permute(ctx, mixed, 0, 2, 1, 3));              // dh x heads x queries
      h = ggml_add(ctx, h, linear(ctx, ggml_reshape_2d(ctx, mixed, d, t), p + "o"));
      ggml_tensor* f = ggml_gelu_erf(ctx, linear(ctx, norm(h, p + "ln2"), p + "fc1"));
      h = ggml_add(ctx, h, linear(ctx, f, p + "fc2"));
    }
    return norm(h, "ln_out");
  });

  // attention pooling over the frames that saw real audio
  const size_t valid = std::clamp<size_t>(n / (2 * kHop), 1, static_cast<size_t>(t));
  std::vector<float> score(valid);
  for (size_t r = 0; r < valid; ++r) score[r] = dot(encoded.data() + r * static_cast<size_t>(d), pool_.data(), static_cast<size_t>(d)) + pool_bias_;
  softmax(score.data(), valid);
  std::vector<float> pooled(static_cast<size_t>(d), 0.f);
  for (size_t r = 0; r < valid; ++r) {
    for (size_t c = 0; c < pooled.size(); ++c) pooled[c] += score[r] * encoded[r * pooled.size() + c];
  }
  std::vector<float> probs = compute(backend, [&](ggml_context* ctx, const auto& input) {
    ggml_tensor* h = input(pooled, d);
    h = ggml_add(ctx, ggml_mul(ctx, ggml_norm(ctx, h, 1e-5f), tensor("norm.weight")), tensor("norm.bias"));
    return linear(ctx, h, "head");
  });
  softmax(probs.data(), probs.size());
  return probs;
}

std::vector<float> speech_only(const float* audio, size_t n, const VadWeights& vad, size_t limit) {
  VadState state;
  std::vector<std::pair<size_t, size_t>> ranges, padded;
  bool speaking = false, quieted = false;
  size_t start = 0, quiet = 0, end = 0, kept = 0;
  for (size_t at = 0; at + kVadChunk <= n && kept < limit; at += kVadChunk) {
    const float p = vad_chunk(vad, state, audio + at);
    end = at + kVadChunk;
    if (!speaking) {
      if (p > kOn) speaking = true, quieted = false, start = at;
    } else if (p > kOff) {
      quieted = false;
    } else {
      if (!quieted) quieted = true, quiet = at;
      if (at + kVadChunk - quiet >= kMinSilence) {
        if (quiet - start >= kMinSpeech) ranges.emplace_back(start, quiet), kept += quiet - start;
        speaking = false;
      }
    }
  }
  if (speaking) {
    const size_t stop = quieted ? quiet : end;
    if (stop - start >= kMinSpeech) ranges.emplace_back(start, stop);
  }
  for (const auto& [s, e] : ranges) {
    const size_t a = s > kPad ? s - kPad : 0, b = std::min(e + kPad, n);
    if (!padded.empty() && a <= padded.back().second) padded.back().second = std::max(padded.back().second, b);
    else padded.emplace_back(a, b);
  }
  std::vector<float> out;
  for (const auto& [a, b] : padded) out.insert(out.end(), audio + a, audio + b);
  return out;
}

std::optional<std::pair<std::string, float>> pick_language(const std::vector<std::string>& codes,
                                                           const std::vector<std::string>& sisters,
                                                           const std::vector<float>& probs,
                                                           const std::vector<std::string>& candidates) {
  const size_t n = std::min(probs.size(), codes.size());
  const auto listed = [&](const std::string& lang) -> const std::string* {
    for (const std::string& c : candidates) {
      if (allows(c, lang)) return &c;
    }
    return nullptr;
  };
  std::vector<char> ok(n);
  for (size_t i = 0; i < n; ++i) ok[i] = listed(codes[i]) != nullptr;
  if (std::find(ok.begin(), ok.end(), 1) == ok.end()) return std::nullopt;
  const size_t other = static_cast<size_t>(std::find(codes.begin(), codes.end(), "other") - codes.begin());

  // a language outside the candidates gives its probability to its likeliest allowed close language, else to "other"
  std::vector<float> out(n, 0.f);
  for (size_t i = 0; i < n; ++i) {
    if (ok[i] || i == other) {
      out[i] += probs[i];
      continue;
    }
    size_t to = n;
    const std::string& close = i < sisters.size() ? sisters[i] : std::string();
    for (size_t at = 0; at < close.size();) {
      const size_t comma = std::min(close.find(',', at), close.size());
      const size_t j = static_cast<size_t>(std::find(codes.begin(), codes.end(), close.substr(at, comma - at)) - codes.begin());
      if (j < n && ok[j] && (to == n || probs[j] >= probs[to])) to = j;
      at = comma + 1;
    }
    if (to == n) to = other;
    if (to < n) out[to] += probs[i];
  }
  float sum = 0;
  for (const float v : out) sum += v;
  size_t best = n;
  for (size_t i = 0; i < n; ++i) {
    if (ok[i] && (best == n || out[i] >= out[best])) best = i;
  }
  const std::string& heard = codes[best];
  const std::string* name = listed(heard);
  // the more exact of the two codes: "uz-Cyrl" listed for "uz", "ku-Sorani" heard for "ku"
  return std::pair{name && name->size() >= heard.size() ? *name : heard, sum > 0 ? out[best] / sum : 0.f};
}

std::optional<std::pair<std::string, float>> Lid::detect(const float* audio, size_t n, const std::vector<std::string>& candidates,
                                                         const VadWeights& vad, ggml_backend_t backend) const {
  const std::vector<float> speech = speech_only(audio, n, vad, kMaxSamples);
  if (speech.empty()) return std::nullopt;
  return pick_language(codes_, sisters_, predict(speech.data(), speech.size(), backend), candidates);
}

}  // namespace tinyasr

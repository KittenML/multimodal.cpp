// The KEEP-2 decoder of ZONOS3's codec, causal and incremental: RVQ lookup and semantic head, five windowed RoPE
// transformer stages (15 -> 240 frames a second), a ConvNeXt head predicting two STFTs (736 and 2208 points, hop 184),
// inverse STFT, a 127-tap two-input FIR mixer and the 44160 -> 44100 Hz sinc resampler. The network runs on the
// backend, which also turns the heads' magnitude and phase into real and imaginary parts; the last three steps run on
// the host in single precision, like the publisher. Mirrors zonos3.codec.istft_head_a_20261002.
#include <algorithm>
#include <cmath>
#include <cstring>
#include <limits>
#include <stdexcept>

#include "irfft.h"
#include "model.h"

namespace mm_zonos3 {
namespace {

constexpr int kStages = 5;
constexpr int kContext[kStages] = {150, 300, 480, 480, 480};
constexpr int kHeadCount[kStages] = {20, 12, 12, 12, 12};
constexpr int kStageLayers = 2;
constexpr int kSemBlocks = 4, kHeadBlocks = 8;
constexpr int kSemWidth = 768, kHistory = 6;  // ConvNeXt kernel 7
constexpr int kHop = 184, kFramesPerCode = 16;
constexpr int kFfts[2] = {736, 2208};
constexpr int kFirTaps = 127, kFirHalf = (kFirTaps - 1) / 2;
constexpr int kOrig = 736, kNew = 735, kTaps = 770, kWidth = (kTaps - kOrig) / 2;
constexpr int kChunk = 15;  // code frames a graph at most

// FIR dot product. The eight partial sums let the compiler vectorise without reassociating floats.
float dot(const float* w, const float* x, int n) {
  float part[8] = {};
  int k = 0;
  for (; k + 8 <= n; k += 8)
    for (int i = 0; i < 8; ++i) part[i] += w[k + i] * x[k + i];
  float sum = 0;
  for (; k < n; ++k) sum += w[k] * x[k];
  for (const float v : part) sum += v;
  return sum;
}

}  // namespace

struct CodecStream {
  explicit CodecStream(ggml_backend_t backend) : state(backend) {}
  State state;
  std::array<ggml_tensor*, kSemBlocks> sem_history{};
  std::array<ggml_tensor*, kHeadBlocks> head_history{};
  std::array<std::array<ggml_tensor*, 2>, kStages * kStageLayers> cache{};  // keys, values [dim, context - 1, heads]
  int64_t codes = 0;                                                        // code frames decoded
  // overlap-add per STFT branch, the mixer's input tail and the resampler's
  std::array<std::vector<float>, 2> ola, envelope, mix_in;
  std::array<int64_t, 2> ola_base{0, 0};
  int64_t mix_base = 0, columns = 0;
  std::vector<float> buffer;
  int64_t buffer_base = 0, samples_in = 0, next_block = 0;
  std::array<std::vector<float>, 2> re, im;  // spectra analyzed and not yet rendered
  int64_t pending = 0;                       // their columns
};

struct Codec::Impl {
  Impl(const Pack& p, ggml_backend_t b) : pack(p), backend(b), graph(b) {}
  const Pack& pack;
  ggml_backend_t backend;
  Graph graph;
  std::array<std::vector<float>, 2> window;
  std::array<InverseRfft, 2> fft;
  std::vector<float> mixer;     // [2][127]
  std::vector<float> resample;  // [735][770]
  std::array<std::pair<int, int>, kNew> span;  // each phase's nonzero taps [first, last): at most 33 of the 770

  ggml_tensor* at(const std::string& name) const { return pack.at(name); }
  ggml_tensor* linear(ggml_context* c, ggml_tensor* x, const std::string& name) const {
    ggml_tensor* y = ggml_mul_mat(c, at(name + ".weight"), x);
    ggml_tensor* bias = pack.find(name + ".bias");
    return bias ? ggml_add(c, y, bias) : y;
  }
  ggml_tensor* norm(ggml_context* c, ggml_tensor* x, const std::string& name, float eps) const {
    return ggml_add(c, ggml_mul(c, ggml_norm(c, x, eps), at(name)), at(name + "_bias"));
  }

  // x [d, t]; a causal depthwise convolution over the history and x, then the pointwise MLP, added to x.
  ggml_tensor* convnext(ggml_context* c, ggml_tensor* x, const std::string& name, ggml_tensor* history) {
    const int64_t d = x->ne[0], t = x->ne[1];
    ggml_tensor* sequence = ggml_concat(c, history, x, 1);
    ggml_tensor* weights = at(name + ".dw");
    ggml_tensor* sum = nullptr;
    for (int j = 0; j <= kHistory; ++j) {
      ggml_tensor* window_j = ggml_view_2d(c, sequence, d, t, sequence->nb[1], static_cast<size_t>(j) * sequence->nb[1]);
      ggml_tensor* term = ggml_mul(c, ggml_cont(c, window_j),
                                   ggml_view_1d(c, weights, d, static_cast<size_t>(j) * weights->nb[1]));
      sum = sum ? ggml_add(c, sum, term) : term;
    }
    graph.keep(ggml_cpy(c, ggml_cont(c, ggml_view_2d(c, sequence, d, kHistory, sequence->nb[1],
                                                     static_cast<size_t>(t) * sequence->nb[1])), history));
    ggml_tensor* h = norm(c, ggml_add(c, sum, at(name + ".dw_bias")), name + ".norm", 1e-6f);
    h = linear(c, ggml_gelu_erf(c, linear(c, h, name + ".pw1")), name + ".pw2");
    return ggml_add(c, x, h);
  }

  // One windowed causal attention layer with RoPE, its cache holding the previous context - 1 keys and values.
  ggml_tensor* layer(ggml_context* c, ggml_tensor* x, const std::string& name, int heads, int context,
                     std::array<ggml_tensor*, 2>& cache, ggml_tensor* positions, ggml_tensor* mask) {
    const int64_t d = x->ne[0], t = x->ne[1], dim = d / heads;
    ggml_tensor* qkv = ggml_mul_mat(c, at(name + "qkv.weight"), norm(c, x, name + "norm1", 1e-5f));
    const auto part = [&](int i) {
      ggml_tensor* view = ggml_view_2d(c, qkv, d, t, qkv->nb[1], static_cast<size_t>(i * d) * qkv->nb[0]);
      return ggml_reshape_3d(c, ggml_cont(c, view), dim, heads, t);
    };
    const auto by_head = [&](ggml_tensor* z) { return ggml_cont(c, ggml_permute(c, z, 0, 2, 1, 3)); };  // [dim, t, heads]
    ggml_tensor* q = by_head(ggml_rope(c, part(0), positions, static_cast<int>(dim), 0));
    ggml_tensor* kv[2] = {by_head(ggml_rope(c, part(1), positions, static_cast<int>(dim), 0)), by_head(part(2))};
    const int64_t keys = context - 1 + t;
    for (int i = 0; i < 2; ++i) {
      ggml_tensor* all = ggml_concat(c, cache[i], kv[i], 1);  // [dim, keys, heads]
      graph.keep(ggml_cpy(c, ggml_cont(c, ggml_view_3d(c, all, dim, context - 1, heads, all->nb[1], all->nb[2],
                                                       static_cast<size_t>(t) * all->nb[1])), cache[i]));
      kv[i] = all;
    }
    ggml_tensor* scores = ggml_scale(c, ggml_mul_mat(c, kv[0], q), 1.0f / std::sqrt(static_cast<float>(dim)));
    ggml_tensor* weights = ggml_soft_max(c, ggml_add(c, scores, mask));  // [keys, t, heads]
    ggml_tensor* values = ggml_cont(c, ggml_permute(c, kv[1], 1, 0, 2, 3));
    ggml_tensor* out = ggml_mul_mat(c, values, weights);  // [dim, t, heads]
    out = ggml_reshape_2d(c, ggml_cont(c, ggml_permute(c, out, 0, 2, 1, 3)), d, t);
    GGML_ASSERT(keys == scores->ne[0]);
    x = ggml_add(c, x, ggml_mul(c, ggml_mul_mat(c, at(name + "out.weight"), out), at(name + "attn_scale")));
    ggml_tensor* h = ggml_gelu_erf(c, ggml_mul_mat(c, at(name + "ffn1.weight"), norm(c, x, name + "norm2", 1e-5f)));
    return ggml_add(c, x, ggml_mul(c, ggml_mul_mat(c, at(name + "ffn2.weight"), h), at(name + "ffn_scale")));
  }

  // Code frames -> the two heads' spectra, real and imaginary parts [n_fft / 2 + 1, 16 * frames] each.
  void network(CodecStream& s, std::span<const std::array<int32_t, kCodebooks>> frames,
               std::array<std::vector<float>, 2>& re, std::array<std::vector<float>, 2>& im) {
    const int64_t f = static_cast<int64_t>(frames.size());
    ggml_context* c = graph.begin();
    std::vector<int32_t> ids(static_cast<size_t>(kCodebooks * f));
    std::vector<float> present(static_cast<size_t>(kCodebooks * f));
    for (int64_t t = 0; t < f; ++t)
      for (int cb = 0; cb < kCodebooks; ++cb) {
        const int32_t code = frames[static_cast<size_t>(t)][static_cast<size_t>(cb)];
        const bool have = code >= 0 && code < kCodes;
        ids[static_cast<size_t>(cb * f + t)] = have ? code : 0;
        present[static_cast<size_t>(cb * f + t)] = have ? 1.0f : 0.0f;
      }
    const auto lookup = [&](int cb) {
      const std::string p = "vq." + std::to_string(cb) + ".";
      ggml_tensor* id = graph.input(GGML_TYPE_I32, {f}, ids.data() + cb * f);
      ggml_tensor* row = ggml_get_rows(c, at(p + "codebook"), id);
      ggml_tensor* z = ggml_add(c, ggml_mul_mat(c, at(p + "proj"), row), at(p + "bias"));
      ggml_tensor* keep = graph.input(GGML_TYPE_F32, {1, f}, present.data() + cb * f);
      return ggml_mul(c, z, keep);
    };
    ggml_tensor* x = lookup(0);
    for (int i = 0; i < kSemBlocks; ++i) x = convnext(c, x, "sem." + std::to_string(i), s.sem_history[static_cast<size_t>(i)]);
    x = linear(c, x, "sem.out");
    for (int cb = 1; cb < kCodebooks; ++cb) x = ggml_add(c, x, lookup(cb));

    std::array<std::vector<int32_t>, kStages> positions;
    std::array<std::vector<float>, kStages> masks;
    int64_t factor = 1;
    for (int stage = 0; stage < kStages; ++stage, factor *= 2) {
      const int context = kContext[stage], heads = kHeadCount[stage];
      const int64_t t = f * factor, start = s.codes * factor, keys = context - 1 + t;
      auto& pos = positions[static_cast<size_t>(stage)];
      pos.resize(static_cast<size_t>(t));
      auto& mask = masks[static_cast<size_t>(stage)];
      mask.assign(static_cast<size_t>(keys * t), -std::numeric_limits<float>::infinity());
      for (int64_t i = 0; i < t; ++i) {
        pos[static_cast<size_t>(i)] = static_cast<int32_t>(start + i);
        // key j sits at position start - (context - 1) + j; visible: j in [i, i + context - 1] and not before 0
        const int64_t first = std::max<int64_t>(i, context - 1 - start);
        for (int64_t j = first; j <= i + context - 1; ++j) mask[static_cast<size_t>(i * keys + j)] = 0.0f;
      }
      ggml_tensor* at_positions = graph.input(GGML_TYPE_I32, {t}, pos.data());
      ggml_tensor* at_mask = graph.input(GGML_TYPE_F32, {keys, t}, mask.data());
      const std::string p = "stage." + std::to_string(stage) + ".";
      x = ggml_mul_mat(c, at(p + "in.weight"), x);
      for (int l = 0; l < kStageLayers; ++l) {
        x = layer(c, x, p + std::to_string(l) + ".", heads, context,
                  s.cache[static_cast<size_t>(stage * kStageLayers + l)], at_positions, at_mask);
      }
      if (stage + 1 < kStages) {  // project, then patch up: [c, t] -> [c / 2, 2 t]
        x = ggml_mul_mat(c, at(p + "out.weight"), x);
        const int64_t half = x->ne[0] / 2;
        ggml_tensor* split = ggml_reshape_3d(c, x, 2, half, t);
        x = ggml_reshape_2d(c, ggml_cont(c, ggml_permute(c, split, 1, 0, 2, 3)), half, 2 * t);
      }
    }
    for (int i = 0; i < kHeadBlocks; ++i) x = convnext(c, x, "head." + std::to_string(i), s.head_history[static_cast<size_t>(i)]);
    x = norm(c, x, "head.norm", 1e-6f);
    for (int i = 0; i < 2; ++i) {  // a head's output is [log magnitude, phase] for every bin
      ggml_tensor* y = linear(c, x, "head.out." + std::to_string(i));
      const int64_t bins = kFfts[i] / 2 + 1, t = y->ne[1];
      ggml_tensor* log_magnitude = ggml_cont(c, ggml_view_2d(c, y, bins, t, y->nb[1], 0));
      ggml_tensor* phase = ggml_cont(c, ggml_view_2d(c, y, bins, t, y->nb[1], static_cast<size_t>(bins) * y->nb[0]));
      ggml_tensor* magnitude = ggml_exp(c, ggml_clamp(c, log_magnitude, -1e30f, std::log(100.0f)));
      graph.output(ggml_mul(c, magnitude, ggml_cos(c, phase)), &re[static_cast<size_t>(i)]);
      graph.output(ggml_mul(c, magnitude, ggml_sin(c, phase)), &im[static_cast<size_t>(i)]);
    }
    graph.run();
    s.codes += f;
  }

  // Samples of branch i before overlap-add position `end` are final: normalise and pass them to the mixer.
  static void finalize(CodecStream& s, int i, int64_t end) {
    const int64_t n = end - s.ola_base[i];
    if (n <= 0) return;
    const int64_t skip = std::min(n, std::max<int64_t>(0, kFfts[i] / 2 - s.ola_base[i]));  // centred frames
    for (int64_t k = skip; k < n; ++k) s.mix_in[i].push_back(s.ola[i][static_cast<size_t>(k)] / s.envelope[i][static_cast<size_t>(k)]);
    s.ola[i].erase(s.ola[i].begin(), s.ola[i].begin() + static_cast<ptrdiff_t>(n));
    s.envelope[i].erase(s.envelope[i].begin(), s.envelope[i].begin() + static_cast<ptrdiff_t>(n));
    s.ola_base[i] = end;
  }

  // The FIR mixer over the two branches, then the resampler.
  void mix(CodecStream& s, std::vector<float>& out, bool last) {
    const int64_t ready = std::min(s.mix_in[0].size(), s.mix_in[1].size());
    const int64_t count = std::max<int64_t>(ready - (kFirTaps - 1), 0);
    for (int64_t t = 0; t < count; ++t)
      s.buffer.push_back(dot(mixer.data(), s.mix_in[0].data() + t, kFirTaps) +
                         dot(mixer.data() + kFirTaps, s.mix_in[1].data() + t, kFirTaps));
    for (auto& m : s.mix_in) m.erase(m.begin(), m.begin() + static_cast<ptrdiff_t>(count));
    s.mix_base += count;
    s.samples_in += count;

    int64_t end = 0, total = 0;
    if (last) {
      total = (kNew * s.samples_in + kOrig - 1) / kOrig;
      end = (total + kNew - 1) / kNew;
    } else {
      const int64_t reach = s.samples_in + kWidth - kTaps;
      end = reach >= 0 ? reach / kOrig + 1 : 0;
    }
    for (int64_t block = s.next_block; block < end; ++block) {
      const int64_t first = block * kOrig - kWidth;
      for (int phase = 0; phase < kNew; ++phase) {
        if (last && block * kNew + phase >= total) break;
        const auto [low, high] = span[static_cast<size_t>(phase)];
        const int64_t a = std::max<int64_t>(low, -first), b = std::min<int64_t>(high, s.samples_in - first);
        out.push_back(a < b ? dot(resample.data() + static_cast<size_t>(phase) * kTaps + a,
                                  s.buffer.data() + (first + a - s.buffer_base), static_cast<int>(b - a))
                            : 0.0f);
      }
    }
    s.next_block = std::max(s.next_block, end);
    const int64_t keep = std::min(s.samples_in, std::max<int64_t>(0, s.next_block * kOrig - kWidth));
    if (keep > s.buffer_base) {
      s.buffer.erase(s.buffer.begin(), s.buffer.begin() + static_cast<ptrdiff_t>(keep - s.buffer_base));
      s.buffer_base = keep;
    }
  }

  // Inverse STFT of `columns` spectra (a multiple of 16, the lanes of one transform) and overlap-add.
  void synthesize(CodecStream& s, const std::array<std::vector<float>, 2>& re,
                  const std::array<std::vector<float>, 2>& im, int64_t columns) {
    constexpr int L = InverseRfft::kLanes;
    static_assert(kFramesPerCode % L == 0);
    thread_local std::vector<float> work;  // streams are rendered on several threads
    for (int i = 0; i < 2; ++i) {
      const int n = kFfts[i], bins = n / 2 + 1;
      const int64_t offset = s.columns * kHop - s.ola_base[i];
      const size_t need = static_cast<size_t>(offset + (columns - 1) * kHop + n);
      if (s.ola[i].size() < need) {
        s.ola[i].resize(need, 0.0f);
        s.envelope[i].resize(need, 0.0f);
      }
      const float* w = window[i].data();
      for (int64_t col = 0; col < columns; col += L) {
        const auto z = fft[i].run(re[i].data() + col * bins, im[i].data() + col * bins, work);
        for (int lane = 0; lane < L; ++lane) {
          float* ola = s.ola[i].data() + offset + (col + lane) * kHop;
          float* envelope = s.envelope[i].data() + offset + (col + lane) * kHop;
          for (int j = 0; j < n / 2; ++j) {
            ola[2 * j] += z.even[j * L + lane] * w[2 * j];
            ola[2 * j + 1] += z.odd[j * L + lane] * w[2 * j + 1];
          }
          for (int k = 0; k < n; ++k) envelope[k] += w[k] * w[k];
        }
      }
    }
    s.columns += columns;
    for (int i = 0; i < 2; ++i) finalize(s, i, s.columns * kHop);
  }
};

Codec::Codec(const Pack& pack, ggml_backend_t backend) : impl_(std::make_unique<Impl>(pack, backend)) {
  const double pi = std::acos(-1.0);
  for (int i = 0; i < 2; ++i) {
    const int n = kFfts[i];
    impl_->window[i].resize(static_cast<size_t>(n));
    for (int k = 0; k < n; ++k) impl_->window[i][static_cast<size_t>(k)] = static_cast<float>(0.5 - 0.5 * std::cos(2 * pi * k / n));
    impl_->fft[i].init(n);
  }
  impl_->mixer = pack.f32("mixer");
  impl_->resample = pack.f32("resample");
  if (impl_->mixer.size() != 2 * kFirTaps || impl_->resample.size() != static_cast<size_t>(kNew) * kTaps)
    throw std::runtime_error("ZONOS3: unexpected codec filter shapes");
  for (int phase = 0; phase < kNew; ++phase) {
    const float* w = impl_->resample.data() + static_cast<size_t>(phase) * kTaps;
    int low = 0, high = kTaps;
    while (low < high && std::fabs(w[low]) < 1e-12f) ++low;
    while (high > low && std::fabs(w[high - 1]) < 1e-12f) --high;
    impl_->span[static_cast<size_t>(phase)] = {low, high};
  }
}

Codec::~Codec() = default;

std::shared_ptr<CodecStream> Codec::open() {
  auto s = std::make_shared<CodecStream>(impl_->backend);
  for (auto& h : s->sem_history) h = s->state.add(kSemWidth, kHistory);
  for (auto& h : s->head_history) h = s->state.add(kSemWidth, kHistory);
  for (int stage = 0; stage < kStages; ++stage) {
    const int64_t d = impl_->at("stage." + std::to_string(stage) + ".0.norm1")->ne[0];
    for (int l = 0; l < kStageLayers; ++l)
      for (auto& t : s->cache[static_cast<size_t>(stage * kStageLayers + l)])
        t = s->state.add(d / kHeadCount[stage], kContext[stage] - 1, kHeadCount[stage]);
  }
  s->state.allocate();
  for (auto& m : s->mix_in) m.assign(kFirHalf, 0.0f);  // the mixer's left zero padding
  return s;
}

void Codec::analyze(CodecStream& s, std::span<const std::array<int32_t, kCodebooks>> frames) {
  std::array<std::vector<float>, 2> re, im;
  for (size_t done = 0; done < frames.size(); done += kChunk) {
    const auto chunk = frames.subspan(done, std::min<size_t>(kChunk, frames.size() - done));
    impl_->network(s, chunk, re, im);
    for (size_t i = 0; i < 2; ++i) {
      s.re[i].insert(s.re[i].end(), re[i].begin(), re[i].end());
      s.im[i].insert(s.im[i].end(), im[i].begin(), im[i].end());
    }
    s.pending += static_cast<int64_t>(chunk.size()) * kFramesPerCode;
  }
}

void Codec::render(CodecStream& s, std::vector<float>& out) {
  if (!s.pending) return;
  impl_->synthesize(s, s.re, s.im, s.pending);
  for (size_t i = 0; i < 2; ++i) {
    s.re[i].clear();
    s.im[i].clear();
  }
  s.pending = 0;
  impl_->mix(s, out, false);
}

void Codec::decode(CodecStream& s, std::span<const std::array<int32_t, kCodebooks>> frames, std::vector<float>& out) {
  analyze(s, frames);
  render(s, out);
}

void Codec::flush(CodecStream& s, std::vector<float>& out) {
  if (s.columns == 0) return;
  const int64_t length = s.columns * kHop;
  for (int i = 0; i < 2; ++i) {
    Impl::finalize(s, i, s.ola_base[i] + static_cast<int64_t>(s.ola[i].size()));
    // cut or pad to the signal's length and add the mixer's right padding
    s.mix_in[i].resize(static_cast<size_t>(kFirHalf + length - s.mix_base), 0.0f);
    s.mix_in[i].resize(s.mix_in[i].size() + kFirHalf, 0.0f);
  }
  impl_->mix(s, out, true);
}

}  // namespace mm_zonos3

// Perth implicit watermark on the GPU. See perth.h. Reference: perth/perth_net/perth_net_implicit/
// perth_watermarker.py (apply_watermark), audio_processor.py (torchaudio Spectrogram / InverseSpectrogram),
// utils.py (cx_to_magphase, magphase_to_cx, normalize), model/encoder.py, model/__init__.py (magmask, Conv).
#include "perth.h"

#include <cufft.h>
#include <soxr.h>

#include <cmath>
#include <nlohmann/json.hpp>

#include "ops.h"
#include "pack.h"

namespace turbo {

namespace {

#define TB_CUFFT(x)                                                                              \
  do {                                                                                           \
    cufftResult r__ = (x);                                                                       \
    if (r__ != CUFFT_SUCCESS)                                                                    \
      throw ::turbo::Error(std::string(__FILE__) + ":" + std::to_string(__LINE__) + " cufft " +  \
                           std::to_string((int)r__));                                            \
  } while (0)

inline int nb(size_t n) {
  size_t b = (n + 255) / 256;
  return (int)(b > 65535u * 8u ? 65535u * 8u : (b ? b : 1));
}

// frames[m][n] = xpad[m*hop + n] * w[n], reflect padding of nfft/2 on both sides (torch.stft center=True)
__global__ void k_frames(const float* __restrict__ x, float* __restrict__ fr, int L, int F, int nfft, int hop) {
  const size_t total = (size_t)F * nfft;
  const int half = nfft / 2;
  for (size_t i = blockIdx.x * (size_t)blockDim.x + threadIdx.x; i < total; i += (size_t)gridDim.x * blockDim.x) {
    const int m = (int)(i / nfft), n = (int)(i % nfft);
    int j = m * hop + n - half;
    if (j < 0) j = -j;
    if (j >= L) j = 2 * (L - 1) - j;
    const float w = 0.5f - 0.5f * cospif(2.0f * (float)n / (float)nfft);
    fr[i] = x[j] * w;
  }
}
// spec [F][NB] complex -> mag [NB][F] (normalised dB), phase [F][NB]
__global__ void k_magphase(const cufftComplex* __restrict__ spec, float* __restrict__ mag, float* __restrict__ ph,
                           int F, int NB, float min_mag, float min_db, float range) {
  const size_t total = (size_t)F * NB;
  for (size_t i = blockIdx.x * (size_t)blockDim.x + threadIdx.x; i < total; i += (size_t)gridDim.x * blockDim.x) {
    const int m = (int)(i / NB), f = (int)(i % NB);
    const cufftComplex c = spec[i];
    ph[i] = atan2f(c.y, c.x);
    const float a = fmaxf(hypotf(c.x, c.y), min_mag);
    const float db = 20.0f * log10f(a);
    mag[(size_t)f * F + m] = (db - min_db) / range;
  }
}
// mask[t] = (sum_f mag[f,t]) > 0.05 * max_t(sum)   one block
__global__ void k_magmask(const float* __restrict__ mag, float* __restrict__ mask, float* __restrict__ colsum, int F,
                          int NB) {
  __shared__ float red[32];
  float mx = -INFINITY;
  for (int t = threadIdx.x; t < F; t += blockDim.x) {
    float s = 0.f;
    for (int f = 0; f < NB; ++f) s += mag[(size_t)f * F + t];
    colsum[t] = s;
    mx = fmaxf(mx, s);
  }
  for (int o = 16; o; o >>= 1) mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, o));
  if ((threadIdx.x & 31) == 0) red[threadIdx.x >> 5] = mx;
  __syncthreads();
  if (threadIdx.x == 0) {
    float m = red[0];
    for (int w = 1; w < (int)(blockDim.x >> 5); ++w) m = fmaxf(m, red[w]);
    red[0] = m;
  }
  __syncthreads();
  const float thresh = red[0] * 0.05f;
  for (int t = threadIdx.x; t < F; t += blockDim.x) mask[t] = colsum[t] > thresh ? 1.f : 0.f;
}
// mag[f, t] += res[f, t] * mask[t] for f < SB, then rebuild spec [F][NB] = 10^(min(denorm/20, 10)) e^{i phase}
__global__ void k_rebuild(const float* __restrict__ mag, const float* __restrict__ res, const float* __restrict__ mask,
                          const float* __restrict__ ph, cufftComplex* __restrict__ spec, int F, int NB, int SB,
                          float min_db, float range) {
  const size_t total = (size_t)F * NB;
  for (size_t i = blockIdx.x * (size_t)blockDim.x + threadIdx.x; i < total; i += (size_t)gridDim.x * blockDim.x) {
    const int m = (int)(i / NB), f = (int)(i % NB);
    float v = mag[(size_t)f * F + m];
    if (f < SB) v = v + res[(size_t)f * F + m] * mask[m];
    const float db = v * range + min_db;
    const float a = powf(10.0f, fminf(db / 20.0f, 10.0f));
    const float p = ph[i];
    spec[i] = make_cuFloatComplex(a * cosf(p), a * sinf(p));
  }
}
// overlap-add of the inverse frames (unnormalised C2R output) with window and envelope; center trim
__global__ void k_ola(const float* __restrict__ fr, float* __restrict__ y, int F, int nfft, int hop) {
  const int N = hop * (F - 1);
  const int half = nfft / 2;
  for (int t = blockIdx.x * blockDim.x + threadIdx.x; t < N; t += gridDim.x * blockDim.x) {
    const int p = t + half;
    int m0 = p - (nfft - 1) <= 0 ? 0 : (p - (nfft - 1) + hop - 1) / hop;
    const int m1 = min(p / hop, F - 1);
    float acc = 0.f, env = 0.f;
    for (int m = m0; m <= m1; ++m) {
      const int n = p - m * hop;
      if (n < 0 || n >= nfft) continue;
      const float w = 0.5f - 0.5f * cospif(2.0f * (float)n / (float)nfft);
      acc = fmaf(fr[(size_t)m * nfft + n] * (1.0f / (float)nfft), w, acc);
      env = fmaf(w, w, env);
    }
    y[t] = env > 1e-11f ? acc / env : 0.f;
  }
}

struct PConv {
  const float* w;
  const float* b;
  ConvSpec s;
  bool act;
};

}  // namespace

std::vector<float> soxr_resample(const std::vector<float>& x, double in_rate, double out_rate) {
  const size_t want = (size_t)std::ceil((double)x.size() * out_rate / in_rate);
  std::vector<float> y(want + 64, 0.f);
  size_t odone = 0;
  soxr_io_spec_t io = soxr_io_spec(SOXR_FLOAT32_I, SOXR_FLOAT32_I);
  soxr_quality_spec_t q = soxr_quality_spec(SOXR_HQ, 0);
  soxr_error_t err = soxr_oneshot(in_rate, out_rate, 1, x.data(), x.size(), nullptr, y.data(), y.size(), &odone, &io,
                                  &q, nullptr);
  TB_CHECK(!err, std::string("soxr: ") + (err ? err : ""));
  // librosa.resample(fix=True): fix_length to ceil(n * ratio): pad with zeros or trim
  y.resize(odone);
  y.resize(want, 0.f);
  return y;
}

void fft_plans(int nfft, cudaStream_t st, int* forward, int* inverse) {
  int n[1] = {nfft};
  const int bins = nfft / 2 + 1;
  TB_CUFFT(cufftPlanMany(forward, 1, n, nullptr, 1, nfft, nullptr, 1, bins, CUFFT_R2C, kFftFrames));
  TB_CUFFT(cufftPlanMany(inverse, 1, n, nullptr, 1, bins, nullptr, 1, nfft, CUFFT_C2R, kFftFrames));
  TB_CUFFT(cufftSetStream(*forward, st));
  TB_CUFFT(cufftSetStream(*inverse, st));
  // A plan writes the address of its sine table to the card on the default stream and does not wait, nor does st. A
  // transform that ran first followed an address that was not there yet, and the illegal access ended the whole engine.
  TB_CUDA(cudaStreamSynchronize(nullptr));
}

struct Perth::Impl {
  const Pack& pk;
  Gpu g;
  Conv conv;
  int sr = 32000, nfft = 2048, hop = 320, NB = 1025, SB = 128, hidden = 256;
  float min_mag = 1e-9f, min_db = -180.f, range = 195.f;
  std::vector<PConv> layers;
  cufftHandle fwd = 0, inv = 0;  // kFftFrames transforms each; a sound runs them block by block
  DBuf dx, dfr, dmag, dph, dmask, dcol, dres, dta, dtb, dy;
  DBuf dspec;  // complex as float pairs

  explicit Impl(const Pack& p) : pk(p) {}

  int prio = 0;
  void load() {
    g.init(16u << 20, prio);
    // hyper-parameters from the pack meta (exported from the installed perth package's PerthConfig)
    if (!pk.meta_json().empty()) {
      auto j = nlohmann::json::parse(pk.meta_json());
      if (j.contains("perth")) {
        auto& h = j["perth"];
        if (h.contains("sample_rate")) sr = h["sample_rate"].get<int>();
        if (h.contains("n_fft")) nfft = h["n_fft"].get<int>();
        if (h.contains("hop_size")) hop = h["hop_size"].get<int>();
        if (h.contains("window_size")) TB_CHECK(h["window_size"].get<int>() == nfft, "perth window_size != n_fft");
        if (h.contains("window_fn")) TB_CHECK(h["window_fn"].get<std::string>() == "hann", "perth window is not hann");
        if (h.contains("stft_magnitude_min")) min_mag = (float)h["stft_magnitude_min"].get<double>();
        if (h.contains("hidden_size")) hidden = h["hidden_size"].get<int>();
        if (h.contains("subband")) SB = h["subband"].get<int>();
      }
    }
    NB = nfft / 2 + 1;
    min_db = (float)(20.0 * std::log10((double)min_mag));
    range = -min_db + 15.0f;
    // encoder layers: layers.{0..6}.conv
    for (int i = 0; i < 7; ++i) {
      const std::string n = "perth.encoder.layers." + std::to_string(i) + ".conv";
      const HostTensor& t = pk.f32(n + ".weight");
      TB_CHECK(t.shape.size() == 3, n + " is not a conv");
      PConv c;
      c.s.cout = (int)t.shape[0];
      c.s.cin = (int)t.shape[1];
      c.s.k = (int)t.shape[2];
      c.s.pad = (c.s.k - 1) / 2;
      c.w = conv.load(c.s, reinterpret_cast<const float*>(t.data));
      pk.drop_host(n + ".weight");
      c.b = pk.dev(n + ".bias");
      c.act = i < 6;
      layers.push_back(c);
    }
    TB_CHECK(layers.front().s.cin == SB && layers.back().s.cout == SB, "perth encoder sub-band width mismatch");
    fft_plans(nfft, g.st, &fwd, &inv);
  }

  void apply(std::vector<float>& wav, int in_sr) {
    const double t0 = now_s();
    std::vector<float> x = in_sr == sr ? wav : soxr_resample(wav, in_sr, sr);
    const int L = (int)x.size();
    TB_CHECK(L > nfft, "perth: signal too short");
    const int F = 1 + L / hop;
    const int Fb = (F + kFftFrames - 1) / kFftFrames * kFftFrames;  // whole blocks (zeros at the end, never read)
    cudaStream_t st = g.st;
    float* d_x = dx.get(L);
    TB_CUDA(cudaMemcpyAsync(d_x, x.data(), (size_t)L * 4, cudaMemcpyHostToDevice, st));
    float* fr = dfr.get((size_t)Fb * nfft);
    TB_CUDA(cudaMemsetAsync(fr + (size_t)F * nfft, 0, (size_t)(Fb - F) * nfft * 4, st));
    k_frames<<<nb((size_t)F * nfft), 256, 0, st>>>(d_x, fr, L, F, nfft, hop);
    cufftComplex* spec = reinterpret_cast<cufftComplex*>(dspec.get((size_t)Fb * NB * 2));
    for (int f = 0; f < Fb; f += kFftFrames)
      TB_CUFFT(cufftExecR2C(fwd, fr + (size_t)f * nfft, spec + (size_t)f * NB));
    float* mag = dmag.get((size_t)NB * F);
    float* ph = dph.get((size_t)F * NB);
    k_magphase<<<nb((size_t)F * NB), 256, 0, st>>>(spec, mag, ph, F, NB, min_mag, min_db, range);
    float* mask = dmask.get(F);
    float* col = dcol.get(F);
    k_magmask<<<1, 1024, 0, st>>>(mag, mask, col, F, NB);
    // encoder on mag[0:SB, :] (contiguous rows of the [NB][F] layout)
    float* a = dta.get((size_t)hidden * F);
    float* b = dtb.get((size_t)hidden * F);
    const float* in = mag;
    for (size_t i = 0; i < layers.size(); ++i) {
      const PConv& c = layers[i];
      float* out = (i % 2 == 0) ? a : b;
      conv.run(g, c.s, c.w, c.b, in, 1, F, out);
      if (c.act) act_inplace(st, out, (size_t)c.s.cout * F, ACT_LEAKY, 0.01f);
      in = out;
    }
    const float* res = in;  // [SB, F]
    k_rebuild<<<nb((size_t)F * NB), 256, 0, st>>>(mag, res, mask, ph, spec, F, NB, SB, min_db, range);
    for (int f = 0; f < Fb; f += kFftFrames)
      TB_CUFFT(cufftExecC2R(inv, spec + (size_t)f * NB, fr + (size_t)f * nfft));
    const int N = hop * (F - 1);
    float* y = dy.get(N);
    k_ola<<<nb(N), 256, 0, st>>>(fr, y, F, nfft, hop);
    std::vector<float> out(N);
    TB_CUDA(cudaMemcpyAsync(out.data(), y, (size_t)N * 4, cudaMemcpyDeviceToHost, st));
    g.sync();
    wav = in_sr == sr ? out : soxr_resample(out, sr, in_sr);
    last_ms = (now_s() - t0) * 1e3;
  }
  double last_ms = 0;
};

Perth::Perth(const Pack& pack, int stream_priority) : p_(new Impl(pack)) {
  p_->prio = stream_priority;
  p_->load();
}
Perth::~Perth() {
  if (p_) {
    if (p_->fwd) cufftDestroy(p_->fwd);
    if (p_->inv) cufftDestroy(p_->inv);
  }
}
void Perth::apply(std::vector<float>& wav, int sample_rate) {
  p_->apply(wav, sample_rate);
  last_ms = p_->last_ms;
}

}  // namespace turbo

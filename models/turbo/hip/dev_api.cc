// libturbo_hip_dev.so: a small C API over the HIP backend's parts for the lane's parity and bench tools
// (models/turbo/hip/tools/*.py, ctypes). Not the serving path (that is multimodal.h + multimodal-server).
#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstring>
#include <map>
#include <memory>
#include <string>
#include <vector>

#include "gpu_compat.h"
#include "pack.h"
#include "perth.h"
#include "s3gen.h"
#include "t3_pack.h"
#include "text.h"
#include "turbo_t3.h"

namespace {
struct Dev {
  tth::Pack pack;
  tth::BpeTokenizer tok;
  tth::T3Device t3;
  tth::S3GenModel s3;
  std::vector<std::unique_ptr<tth::Renderer>> r;
  tth::PerthModel perth;
  std::unique_ptr<tth::PerthMarker> marker;
  int max_slots = 64;
};
std::string g_err;
void seterr(char* err, int cap, const std::string& e) {
  g_err = e;
  if (err && cap > 0) std::snprintf(err, (size_t)cap, "%s", e.c_str());
}
}  // namespace

extern "C" {

__attribute__((visibility("default"))) const char* tthd_last_error() { return g_err.c_str(); }

// renderers: number of independent renderers (streams); max_slots: T3 batch slots; kv_mb: T3 KV pool.
__attribute__((visibility("default"))) void* tthd_open(const char* pack, int renderers, int max_slots, double kv_mb,
                                                       int graphs, char* err, int cap) {
  auto d = std::make_unique<Dev>();
  std::string e;
  if (!d->pack.open(pack, &e)) { seterr(err, cap, e); return nullptr; }
  if (!d->tok.load(d->pack.str("tok.vocab"), d->pack.str("tok.merges"), d->pack.str("tok.added"), &e)) {
    seterr(err, cap, "tokenizer: " + e);
    return nullptr;
  }
  d->max_slots = max_slots;
  if (max_slots > 0 && !tth::t3_from_pack(d->pack, max_slots, 1152, 256, kv_mb, graphs != 0, &d->t3, &e)) {
    seterr(err, cap, e);
    return nullptr;
  }
  if (renderers > 0) {
    if (!d->s3.load(d->pack, &e)) { seterr(err, cap, "s3gen: " + e); return nullptr; }
    for (int i = 0; i < renderers; ++i) {
      auto r = std::make_unique<tth::Renderer>();
      if (!r->init(&d->s3, 1001, &e)) { seterr(err, cap, "renderer: " + e); return nullptr; }
      d->r.push_back(std::move(r));
    }
  }
  if (renderers > 0 && d->pack.find("perth.c0.w")) {
    d->marker = std::make_unique<tth::PerthMarker>();
    if (!d->perth.load(d->pack, &e) || !d->marker->init(&d->perth, 24000LL * 60, &e)) {
      seterr(err, cap, "perth: " + e);
      return nullptr;
    }
  }
  return d.release();
}

// Perth watermark on 24 kHz float PCM. Returns the output length (or -needed / -1).
__attribute__((visibility("default"))) int tthd_perth(void* h, const float* wav, int n, float* out, int cap) {
  Dev& d = *static_cast<Dev*>(h);
  if (!d.marker) { g_err = "no perth"; return -1; }
  std::vector<float> w(wav, wav + n);
  std::string e;
  if (!d.marker->apply(&w, &e)) { g_err = e; return -1; }
  if ((int)w.size() > cap) return -(int)w.size();
  std::memcpy(out, w.data(), w.size() * 4);
  return (int)w.size();
}

__attribute__((visibility("default"))) void tthd_close(void* h) { delete static_cast<Dev*>(h); }

__attribute__((visibility("default"))) int tthd_punc_norm(const char* text, char* out, int cap) {
  const std::string s = tth::punc_norm(text ? text : "");
  if ((int)s.size() + 1 > cap) return -(int)s.size() - 1;
  std::memcpy(out, s.c_str(), s.size() + 1);
  return (int)s.size();
}

// Encodes already-normalised text. Returns the token count (or -needed when cap is too small).
__attribute__((visibility("default"))) int tthd_encode(void* h, const char* text, int* out, int cap) {
  const std::vector<int> ids = static_cast<Dev*>(h)->tok.encode(text ? text : "");
  if ((int)ids.size() > cap) return -(int)ids.size();
  std::memcpy(out, ids.data(), ids.size() * 4);
  return (int)ids.size();
}

// Runs nreq requests through T3 together (continuous batching: all admitted at once while slots allow).
// texts: concatenated text token ids, lens[i] tokens each. Outputs concatenated speech tokens (cap per request),
// out_lens[i]. Returns 0 or -1.
__attribute__((visibility("default"))) int tthd_t3_generate(void* h, int nreq, const int* texts, const int* lens,
                                                            const uint64_t* seeds, float temperature, int top_k,
                                                            float top_p, float rep, int max_new, int* out,
                                                            int* out_lens, int cap, double* ms) {
  Dev& d = *static_cast<Dev*>(h);
  void* e = d.t3.eng;
  if (!e) { g_err = "no T3"; return -1; }
  std::vector<int> off(nreq + 1, 0);
  for (int i = 0; i < nreq; ++i) off[i + 1] = off[i] + lens[i];
  std::vector<std::vector<int>> toks(nreq);
  std::vector<int> slot_of(d.max_slots, -1);
  int next = 0, done_n = 0;
  std::vector<int> trip(3 * d.max_slots);
  std::vector<int> free_slots;
  for (int s = d.max_slots - 1; s >= 0; --s) free_slots.push_back(s);
  std::vector<int> retry;
  const auto t0 = std::chrono::steady_clock::now();
  while (done_n < nreq) {
    while (!free_slots.empty() && (next < nreq || !retry.empty())) {
      const int i = !retry.empty() ? retry.back() : next;
      const int s = free_slots.back();
      const int rc = t3_admit(e, s, texts + off[i], lens[i], temperature, top_k, top_p, rep, seeds[i], max_new);
      if (rc == 1) break;
      if (rc < 0) { g_err = t3_last_error(); return -1; }
      if (!retry.empty()) retry.pop_back(); else ++next;
      free_slots.pop_back();
      slot_of[s] = i;
      toks[i].clear();
    }
    const int n = t3_step(e, trip.data(), d.max_slots);
    if (n < 0) { g_err = t3_last_error(); return -1; }
    for (int k = 0; k < n; ++k) {
      const int s = trip[3 * k], tok = trip[3 * k + 1], dn = trip[3 * k + 2];
      const int i = slot_of[s];
      if (i < 0) continue;
      if (tok == -2) {
        slot_of[s] = -1;
        free_slots.push_back(s);
        retry.push_back(i);
        continue;
      }
      if (tok >= 0) toks[i].push_back(tok);
      if (dn) {
        t3_release(e, s);
        slot_of[s] = -1;
        free_slots.push_back(s);
        ++done_n;
      }
    }
  }
  if (ms) *ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
  for (int i = 0; i < nreq; ++i) {
    const int n = std::min<int>((int)toks[i].size(), cap);
    std::memcpy(out + (size_t)i * cap, toks[i].data(), (size_t)n * 4);
    out_lens[i] = (int)toks[i].size();
  }
  return 0;
}

// Renders speech tokens (< 6561; the 3 SIL tokens are appended inside) with renderer `ri`. Optional injected draws
// (z [Tm][80], phase [9], sine_noise [9][L], source [L]) for parity. Returns the sample count or -1.
// times (optional, 4 floats): encoder, estimator, hift, total ms. mel_out (optional): [Tg][80].
__attribute__((visibility("default"))) int tthd_render(void* h, int ri, const int* toks, int n, uint64_t seed,
                                                       const float* z, const float* phase, const float* sine_noise,
                                                       const float* source, float* wav, int cap, float* mel_out,
                                                       float* mu_out, float* f0_out, float* times) {
  Dev& d = *static_cast<Dev*>(h);
  if (ri < 0 || ri >= (int)d.r.size()) { g_err = "bad renderer"; return -1; }
  tth::Renderer& R = *d.r[ri];
  R.keep_debug = mel_out || mu_out || f0_out;
  tth::RenderInject inj;
  inj.z = z;
  inj.phase = phase;
  inj.sine_noise = sine_noise;
  inj.source = source;
  std::vector<float> w;
  std::string e;
  tth::RenderTimes t;
  if (!R.render(toks, n, seed, &w, &e, times ? &t : nullptr, &inj)) { g_err = e; return -1; }
  if ((int)w.size() > cap) { g_err = "wav buffer too small"; return -(int)w.size(); }
  std::memcpy(wav, w.data(), w.size() * 4);
  if (mel_out) std::memcpy(mel_out, R.last_mel.data(), R.last_mel.size() * 4);
  if (mu_out) std::memcpy(mu_out, R.last_mu.data(), R.last_mu.size() * 4);
  if (f0_out) std::memcpy(f0_out, R.last_f0.data(), R.last_f0.size() * 4);
  if (times) {
    times[0] = t.encoder_ms;
    times[1] = t.estimator_ms;
    times[2] = t.hift_ms;
    times[3] = t.total_ms;
  }
  return (int)w.size();
}

__attribute__((visibility("default"))) int tthd_prompt_tokens(void* h) {
  return static_cast<Dev*>(h)->s3.prompt_tokens();
}

}  // extern "C"

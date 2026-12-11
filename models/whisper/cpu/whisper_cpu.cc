// Multimodal.cpp Whisper CPU engine. See whisper_cpu.h for the decoding contract.
// Reference: openai/whisper @ 86098128 (audio.py log_mel_spectrogram, model.py, decoding.py BeamSearchDecoder,
// MaximumLikelihoodRanker, SuppressBlank, SuppressTokens; transcribe.py seek loop without timestamps).
#include "whisper_cpu.h"

#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <ctime>
#include <deque>
#include <future>
#include <map>
#include <memory>
#include <mutex>
#include <sstream>
#include <string>
#include <thread>
#include <vector>

#include "mm_kernels.h"
#include "../gguf_pack.h"

namespace vcw_cpu {

static double now_ms() {
  return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now().time_since_epoch()).count();
}

struct Prof {
  bool on = false;
  std::mutex mu;
  std::map<std::string, double> ms;
  std::map<std::string, long> n;
  std::string json;
  void add(const char* k, double v) {
    if (!on) return;
    std::lock_guard<std::mutex> g(mu);
    ms[k] += v;
    n[k] += 1;
  }
};

struct Timer {
  Prof& p;
  const char* k;
  double t0;
  Timer(Prof& pp, const char* kk) : p(pp), k(kk), t0(p.on ? now_ms() : 0) {}
  ~Timer() { if (p.on) p.add(k, now_ms() - t0); }
};

struct TRef {
  std::string dtype;
  std::vector<long> shape;
  const uint8_t* p = nullptr;
  size_t nbytes = 0;
};

struct EncLayer {
  std::vector<float> ln1g, ln1b, ln2g, ln2b;
  PackedW qkv, out, fc1, fc2;
};
struct DecLayer {
  std::vector<float> ln1g, ln1b, ln2g, ln2b, ln3g, ln3b;
  PackedW qkv, out, cq, cout, fc1, fc2;
};

struct Model {
  std::map<std::string, long> dim;
  std::map<std::string, int> tok;
  std::map<std::string, std::vector<int>> lists;
  int n_mels = 128, n_audio_ctx = 1500, D = 1280, H = 20, n_enc = 32, n_vocab = 51866, n_text_ctx = 448, n_dec = 4;
  PackedW conv1, conv2;
  std::vector<float> enc_pos, lnpg, lnpb, lndg, lndb, dec_pos, mel_filters;
  std::vector<EncLayer> enc;
  std::vector<DecLayer> dec;
  PackedW cross_kv, logits;
  std::vector<uint16_t> tok_emb;  // fp16 [n_vocab][D] for embedding lookup
  std::vector<std::string> vocab;
};

static std::vector<float> widen_vec(const TRef& t) {
  size_t n = t.nbytes / (t.dtype == "f16" ? 2 : 4);
  std::vector<float> v(n);
  if (t.dtype == "f16")
    widen_f16((const uint16_t*)t.p, v.data(), n);
  else
    std::memcpy(v.data(), t.p, n * 4);
  return v;
}

// Flat JSON written by tools/convert.py (meta.json, stored in the GGUF as whisper.native.meta_json).
static long meta_int(const std::string& s, const char* key) {
  const size_t k = s.find(std::string("\"") + key + "\"");
  if (k == std::string::npos) throw std::runtime_error(std::string("meta lacks ") + key);
  return std::strtol(s.c_str() + s.find(':', k) + 1, nullptr, 10);
}
static std::vector<int> meta_list(const std::string& s, const char* key) {
  const size_t k = s.find(std::string("\"") + key + "\"");
  if (k == std::string::npos) throw std::runtime_error(std::string("meta lacks ") + key);
  const size_t a = s.find('[', k), e = s.find(']', a);
  std::vector<int> v;
  for (const char* c = s.c_str() + a + 1; c < s.c_str() + e;) {
    char* end;
    const long x = std::strtol(c, &end, 10);
    if (end == c) { ++c; continue; }
    v.push_back((int)x);
    c = end;
  }
  return v;
}

static bool load_model(Model& m, const char* path, std::string& err) {
  std::map<std::string, TRef> T;
  std::unique_ptr<vc::whisper::gguf::Pack> pack;
  std::deque<std::vector<uint16_t>> halves;  // FP16 copies of the GGUF's FP32 1-D tensors (exact: FP16 checkpoint)
  void* map = nullptr;
  size_t sz = 0;
  const uint8_t* vp = nullptr;
  if (const std::string gguf = vc::whisper::gguf::find_pack(path); !gguf.empty()) {
    try {
      pack.reset(new vc::whisper::gguf::Pack(gguf));
      for (const char* k : {"n_vocab", "n_audio_ctx", "n_audio_state", "n_audio_head", "n_audio_layer", "n_text_ctx",
                            "n_text_state", "n_text_head", "n_text_layer", "n_mels"})
        m.dim[k] = pack->integer(std::string("whisper.") + k);
      const std::string& meta = pack->string("whisper.native.meta_json");
      for (const char* k : {"eot", "sot", "sot_prev", "no_speech", "no_timestamps", "timestamp_begin", "transcribe", "translate"})
        m.tok[k] = (int)meta_int(meta, k);
      m.lists["suppress"] = meta_list(meta, "suppress_tokens");
      m.lists["blank"] = meta_list(meta, "suppress_blank_tokens");
      m.lists["initial_en_transcribe_notimestamps"] = meta_list(meta, "initial_tokens");
      for (const auto& name : pack->order()) {
        if (name.rfind("whisper.", 0) == 0 && name != "whisper.mel_filters") continue;
        const auto& src = pack->tensor(name);
        TRef t;
        t.dtype = src.type == vc::whisper::gguf::kF16 ? "f16" : "f32";
        for (auto it = src.ne.rbegin(); it != src.ne.rend(); ++it) t.shape.push_back((long)*it);
        t.p = src.data;
        t.nbytes = src.nbytes;
        T[name == "whisper.mel_filters" ? std::string("mel_filters") : name] = t;
      }
      vp = pack->tensor("whisper.native.vocab_bin").data;
    } catch (const std::exception& e) {
      err = e.what();
      return false;
    }
  } else {
  int fd = open(path, O_RDONLY);
  if (fd < 0) { err = "open failed"; return false; }
  struct stat st;
  fstat(fd, &st);
  sz = st.st_size;
  map = mmap(nullptr, sz, PROT_READ, MAP_PRIVATE, fd, 0);
  close(fd);
  if (map == MAP_FAILED) { err = "mmap failed"; return false; }
  const uint8_t* base = (const uint8_t*)map;
  if (sz < 16 || std::memcmp(base, "VCWHSP01", 8) != 0) { err = "bad magic"; munmap(map, sz); return false; }
  uint64_t hlen;
  std::memcpy(&hlen, base + 8, 8);
  std::string header((const char*)base + 16, hlen);
  size_t data_off = 16 + hlen;
  data_off += (64 - data_off % 64) % 64;
  const uint8_t* data = base + data_off;
  std::istringstream is(header);
  std::string line;
  size_t voff = 0;
  while (std::getline(is, line)) {
    std::istringstream ls(line);
    std::string kind;
    ls >> kind;
    if (kind == "dim") { std::string k; long v; ls >> k >> v; m.dim[k] = v; }
    else if (kind == "tok") { std::string k; int v; ls >> k >> v; m.tok[k] = v; }
    else if (kind == "list") {
      std::string k; int n; ls >> k >> n;
      std::vector<int> v(n);
      for (int i = 0; i < n; ++i) ls >> v[i];
      m.lists[k] = v;
    } else if (kind == "tensor") {
      TRef t; std::string name; int nd; ls >> name >> t.dtype >> nd;
      t.shape.resize(nd);
      for (int i = 0; i < nd; ++i) ls >> t.shape[i];
      size_t off; ls >> off >> t.nbytes;
      t.p = data + off;
      T[name] = t;
    } else if (kind == "vocab") { size_t vlen; ls >> voff >> vlen; }
  }
  vp = data + voff;
  }
  m.n_mels = m.dim["n_mels"]; m.n_audio_ctx = m.dim["n_audio_ctx"]; m.D = m.dim["n_audio_state"];
  m.H = m.dim["n_audio_head"]; m.n_enc = m.dim["n_audio_layer"]; m.n_vocab = m.dim["n_vocab"];
  m.n_text_ctx = m.dim["n_text_ctx"]; m.n_dec = m.dim["n_text_layer"];
  const int D = m.D;
  auto need = [&](const std::string& n) -> const TRef& {
    auto it = T.find(n);
    if (it == T.end()) { fprintf(stderr, "vcw: missing tensor %s\n", n.c_str()); abort(); }
    return it->second;
  };
  auto f16 = [&](const std::string& n) {
    const TRef& t = need(n);
    if (t.dtype == "f32" && pack) {  // GGUF 1-D tensors are FP32 upcasts of FP16 values
      vc::whisper::gguf::Tensor src;
      src.type = vc::whisper::gguf::kF32;
      src.data = t.p;
      auto& h = halves.emplace_back(t.nbytes / 4);
      for (size_t i = 0; i < h.size(); ++i) h[i] = vc::whisper::gguf::Pack::half_at(src, (int64_t)i);
      return (const uint16_t*)h.data();
    }
    if (t.dtype != "f16") { fprintf(stderr, "vcw: %s not f16\n", n.c_str()); abort(); }
    return (const uint16_t*)t.p;
  };
  // GGUF: drop the file pages of tensors already packed (bounds peak RSS while loading; see gguf_pack.h)
  auto drop = [&](const std::string& prefix) {
    if (!pack) return;
    for (auto it = T.lower_bound(prefix); it != T.end() && it->first.compare(0, prefix.size(), prefix) == 0; ++it)
      pack->release(it->second.p, it->second.nbytes);
  };
  pack_conv_weight(m.conv1, f16("encoder.conv1.weight"), D, m.n_mels, f16("encoder.conv1.bias"));
  pack_conv_weight(m.conv2, f16("encoder.conv2.weight"), D, D, f16("encoder.conv2.bias"));
  m.enc_pos = widen_vec(need("encoder.positional_embedding"));
  drop("encoder.conv"); drop("encoder.positional_embedding");
  std::vector<uint16_t> tmpw((size_t)10240 * D), tmpb(10240);
  auto fuse_qkv = [&](const std::string& pre, PackedW& out) {
    const uint16_t* q = f16(pre + ".query.weight"); const uint16_t* k = f16(pre + ".key.weight"); const uint16_t* v = f16(pre + ".value.weight");
    std::memcpy(tmpw.data(), q, (size_t)D * D * 2);
    std::memcpy(tmpw.data() + (size_t)D * D, k, (size_t)D * D * 2);
    std::memcpy(tmpw.data() + (size_t)2 * D * D, v, (size_t)D * D * 2);
    std::memcpy(tmpb.data(), f16(pre + ".query.bias"), D * 2);
    std::fill(tmpb.begin() + D, tmpb.begin() + 2 * D, 0);  // key has no bias (+0.0 is exact)
    std::memcpy(tmpb.data() + 2 * D, f16(pre + ".value.bias"), D * 2);
    pack_weight(out, tmpw.data(), 3 * D, D, tmpb.data());
  };
  m.enc.resize(m.n_enc);
  for (int l = 0; l < m.n_enc; ++l) {
    std::string p = "encoder.blocks." + std::to_string(l);
    EncLayer& L = m.enc[l];
    L.ln1g = widen_vec(need(p + ".attn_ln.weight")); L.ln1b = widen_vec(need(p + ".attn_ln.bias"));
    L.ln2g = widen_vec(need(p + ".mlp_ln.weight")); L.ln2b = widen_vec(need(p + ".mlp_ln.bias"));
    fuse_qkv(p + ".attn", L.qkv);
    pack_weight(L.out, f16(p + ".attn.out.weight"), D, D, f16(p + ".attn.out.bias"));
    pack_weight(L.fc1, f16(p + ".mlp.0.weight"), 4 * D, D, f16(p + ".mlp.0.bias"));
    pack_weight(L.fc2, f16(p + ".mlp.2.weight"), D, 4 * D, f16(p + ".mlp.2.bias"));
    drop(p + ".");
  }
  m.lnpg = widen_vec(need("encoder.ln_post.weight")); m.lnpb = widen_vec(need("encoder.ln_post.bias"));
  m.dec.resize(m.n_dec);
  // cross K/V of all decoder layers fused: rows [l*2D, l*2D+D) = K_l (no bias), [l*2D+D, (l+1)*2D) = V_l
  std::vector<uint16_t> ckw((size_t)m.n_dec * 2 * D * D), ckb((size_t)m.n_dec * 2 * D, 0);
  for (int l = 0; l < m.n_dec; ++l) {
    std::string p = "decoder.blocks." + std::to_string(l);
    DecLayer& L = m.dec[l];
    L.ln1g = widen_vec(need(p + ".attn_ln.weight")); L.ln1b = widen_vec(need(p + ".attn_ln.bias"));
    L.ln2g = widen_vec(need(p + ".cross_attn_ln.weight")); L.ln2b = widen_vec(need(p + ".cross_attn_ln.bias"));
    L.ln3g = widen_vec(need(p + ".mlp_ln.weight")); L.ln3b = widen_vec(need(p + ".mlp_ln.bias"));
    fuse_qkv(p + ".attn", L.qkv);
    pack_weight(L.out, f16(p + ".attn.out.weight"), D, D, f16(p + ".attn.out.bias"));
    pack_weight(L.cq, f16(p + ".cross_attn.query.weight"), D, D, f16(p + ".cross_attn.query.bias"));
    pack_weight(L.cout, f16(p + ".cross_attn.out.weight"), D, D, f16(p + ".cross_attn.out.bias"));
    pack_weight(L.fc1, f16(p + ".mlp.0.weight"), 4 * D, D, f16(p + ".mlp.0.bias"));
    pack_weight(L.fc2, f16(p + ".mlp.2.weight"), D, 4 * D, f16(p + ".mlp.2.bias"));
    std::memcpy(ckw.data() + (size_t)(l * 2) * D * D, f16(p + ".cross_attn.key.weight"), (size_t)D * D * 2);
    std::memcpy(ckw.data() + (size_t)(l * 2 + 1) * D * D, f16(p + ".cross_attn.value.weight"), (size_t)D * D * 2);
    std::memcpy(ckb.data() + (size_t)(l * 2 + 1) * D, f16(p + ".cross_attn.value.bias"), D * 2);
    drop(p + ".");
  }
  pack_weight(m.cross_kv, ckw.data(), m.n_dec * 2 * D, D, ckb.data());
  m.lndg = widen_vec(need("decoder.ln.weight")); m.lndb = widen_vec(need("decoder.ln.bias"));
  m.dec_pos = widen_vec(need("decoder.positional_embedding"));
  const TRef& te = need("decoder.token_embedding.weight");
  m.tok_emb.assign((const uint16_t*)te.p, (const uint16_t*)te.p + (size_t)m.n_vocab * D);
  pack_weight(m.logits, m.tok_emb.data(), m.n_vocab, D, nullptr);
  drop("decoder.token_embedding");
  m.mel_filters = widen_vec(need("mel_filters"));
  // vocab bytes
  uint32_t nv;
  std::memcpy(&nv, vp, 4);
  vp += 4;
  m.vocab.resize(nv);
  for (uint32_t i = 0; i < nv; ++i) {
    uint32_t len;
    std::memcpy(&len, vp, 4);
    vp += 4;
    m.vocab[i].assign((const char*)vp, len);
    vp += len;
  }
  if (map) munmap(map, sz);
  return true;
}

// ---------------------------------------------------------------- engine, jobs and per-window decoder state
static int64_t mono_ns() {
  timespec ts;
  clock_gettime(CLOCK_MONOTONIC, &ts);
  return (int64_t)ts.tv_sec * 1000000000LL + ts.tv_nsec;
}

struct Cand {
  int src;
  int token;
  float score;
};

struct Job;

// Decoder working buffers. One per thread that runs decoder forwards (the decoder conductor; the encoder conductor
// for language ID).
struct DecCtx {
  GemmScratch gs;
  ABuf<float> dx, dh, dqkv, datt, dff, dlog, dlp;
  std::vector<ABuf<float>> attn_tmp;
};

// One 30-s window being decoded (OpenAI DecodingTask state for one audio window).
struct Seg {
  Job* job = nullptr;
  int index = 0;      // window index within the job
  int seek = 0;       // first mel frame of the window
  int seg_frames = 0; // segment_size (frames of content in the window)
  int nb = 5;         // beams (1 = greedy)
  int maxlen = 0;
  int len = 0;    // tokens per beam
  int steps = 0;  // decoder.update calls so far
  std::vector<int> init;  // sot sequence (sample_begin = init.size())
  bool timestamps = false;
  std::vector<std::vector<int>> tokens;
  std::vector<float> sumlp;
  std::vector<std::pair<std::vector<int>, float>> finished;  // insertion ordered
  std::vector<char> greedy_done;
  float no_speech_prob = 0.f;
  ABuf<float> kv, kv2;  // self K/V [beam][layer][2][maxlen][D]
  ABuf<float> ckt, cv;  // packed cross K^T / V per (layer, head)
  int T = 0;            // encoder positions of this window (0 = n_audio_ctx, set by cross_kv; or the short context)
  double t_ready = 0;
};

struct OutSeg {
  double start = 0, end = 0;
  std::vector<int> tokens;  // incl. timestamp tokens
  std::string text;
  double avg_logprob = 0, no_speech_prob = 0;
  int window = 0;
};

struct Job {
  uint64_t id = 0;
  std::vector<float> pcm;
  int n = 0;
  // options
  int lang_tok = -1;  // -1 = detect
  int task_tok = 0;
  bool timestamps = false;
  int beam = 5;
  int64_t deadline_ns = 0;
  vcw_done_cb cb = nullptr;
  void* user = nullptr;
  // state
  std::atomic<bool> cancel{false};
  std::atomic<int> stop_status{VCW_OK};  // CANCELLED / DEADLINE once stopping
  bool mel_done = false;
  struct MelInfo* mel = nullptr;
  int content_frames = 0;
  int seek = 0;  // timestamp mode: next window start
  int windows_issued = 0;
  std::vector<std::vector<int>> win_tokens;  // no-timestamp mode: tokens per window
  std::vector<double> win_lp, win_nsp;
  std::vector<OutSeg> segs;
  std::vector<int> all_tokens;
  std::atomic<int> remaining{0};
  vcw_stats st;
  double t_submit = 0, t_start = 0;
  std::string error;
};

struct Engine {
  Model m;
  std::vector<int> cpus, dcpus;
  ThreadPool* etp = nullptr;  // encoder pool (physical cores)
  ThreadPool* dtp = nullptr;  // decoder pool (SMT siblings) or == etp
  bool pipeline = false;
  int max_active = 8;
  int short_ctx = 0;  // > 0: no-timestamp requests up to 12 s encode this many positions (opt-in approximation)
  GemmScratch gs;
  AttnScratch as;
  DecCtx dctx;      // decoder conductor
  DecCtx lid_ctx;   // encoder conductor (language ID)
  Prof prof;
  // encoder buffers (encoder thread only)
  ABuf<float> x0, y1, x, h, qkv, att, ff, ckv, xa;
  std::vector<double> dcos, dsin, hann;
  std::thread enc_thr, dec_thr;
  std::mutex mu;  // q, jobs
  std::condition_variable cv;
  std::deque<Job*> q;
  std::map<uint64_t, Job*> jobs;
  uint64_t next_id = 0;
  std::mutex dmu;
  std::condition_variable dcv;
  std::deque<Seg*> dq;
  std::atomic<bool> stop{false};  // written under mu and dmu by vcw_destroy, read by both conductors (TSan)
  // tokens
  int sot = 0, eot = 0, tsb = 0, no_ts = 0, no_speech = 0, tok_transcribe = 0, tok_translate = 0;
  std::map<std::string, int> lang_tok;
  std::vector<int> lang_tokens;
  std::string lang_list;
};

static bool job_stopping(Job* j) {
  if (j->stop_status.load(std::memory_order_relaxed) != VCW_OK) return true;
  if (j->cancel.load(std::memory_order_relaxed)) {
    int expect = VCW_OK;
    j->stop_status.compare_exchange_strong(expect, VCW_CANCELLED);
    return true;
  }
  if (j->deadline_ns > 0 && mono_ns() > j->deadline_ns) {
    int expect = VCW_OK;
    j->stop_status.compare_exchange_strong(expect, VCW_DEADLINE);
    return true;
  }
  return false;
}
static const int SAMPLE_RATE = 16000, N_FFT = 400, HOP = 160, N_FRAMES = 3000, N_SAMPLES = 480000;

static void init_dft(Engine& E) {
  const int NB = N_FFT / 2 + 1;
  E.dcos.resize((size_t)N_FFT * NB);
  E.dsin.resize((size_t)N_FFT * NB);
  E.hann.resize(N_FFT);
  for (int j = 0; j < N_FFT; ++j) {
    E.hann[j] = 0.5 - 0.5 * std::cos(2.0 * M_PI * j / N_FFT);
    for (int f = 0; f < NB; ++f) {
      double a = 2.0 * M_PI * (double)((long)f * j % N_FFT) / N_FFT;
      E.dcos[(size_t)j * NB + f] = std::cos(a);
      E.dsin[(size_t)j * NB + f] = std::sin(a);
    }
  }
}

// log10 mel power for frames [0, nfr) of the reflect-padded (audio + 30 s zeros) signal.
static void mel_frames(Engine& E, const float* pcm, int n, int nfr, float* out /*[nfr][n_mels]*/) {
  const int NB = N_FFT / 2 + 1, NM = E.m.n_mels;
  const long Lp = (long)n + N_SAMPLES;
  E.etp->run([&](int t, int nt) {
    int b, e;
    ThreadPool::split(nfr, t, nt, b, e);
    std::vector<double> re(NB), im(NB), pw(NB);
    for (int fr = b; fr < e; ++fr) {
      std::fill(re.begin(), re.end(), 0.0);
      std::fill(im.begin(), im.end(), 0.0);
      for (int j = 0; j < N_FFT; ++j) {
        long idx = (long)fr * HOP - N_FFT / 2 + j;
        if (idx < 0) idx = -idx;
        if (idx >= Lp) idx = 2 * (Lp - 1) - idx;
        const double xv = (idx < n ? (double)pcm[idx] : 0.0) * E.hann[j];
        if (xv == 0.0) continue;
        const double* c = E.dcos.data() + (size_t)j * NB;
        const double* s = E.dsin.data() + (size_t)j * NB;
        for (int f = 0; f < NB; ++f) {
          re[f] += xv * c[f];
          im[f] -= xv * s[f];
        }
      }
      for (int f = 0; f < NB; ++f) pw[f] = re[f] * re[f] + im[f] * im[f];
      const float* fl = E.m.mel_filters.data();
      for (int mm = 0; mm < NM; ++mm) {
        double acc = 0.0;
        const float* fr_ = fl + (size_t)mm * NB;
        for (int f = 0; f < NB; ++f) acc += (double)fr_[f] * pw[f];
        float melv = (float)acc;
        out[(size_t)fr * NM + mm] = std::log10(std::max(melv, 1e-10f));
      }
    }
  });
}

struct MelInfo {
  int content_frames = 0;
  float gmax = -10.f;
  std::vector<float> logmel;  // [nnz][n_mels] raw log10 for the non-zero frames
  int nnz = 0;
};

static void compute_mel(Engine& E, const float* pcm, int n, MelInfo& mi) {
  const long Lp = (long)n + N_SAMPLES;
  const int n_frames = (int)(Lp / HOP);
  mi.content_frames = n_frames - N_FRAMES;
  // frames whose window can touch audio: t*160 - 200 < n  => t < (n + 200) / 160; plus one for safety
  int nnz = std::min(n_frames, (n + N_FFT / 2) / HOP + 2);
  mi.nnz = nnz;
  mi.logmel.assign((size_t)nnz * E.m.n_mels, 0.f);
  mel_frames(E, pcm, n, nnz, mi.logmel.data());
  float gm = std::log10(1e-10f);  // all-zero frames give log10(1e-10) and always exist (30 s padding)
  for (float v : mi.logmel) gm = std::max(gm, v);
  mi.gmax = gm;
}

// encoder input [n_mels][3000] for segment [seek, seek+seg): normalized frames, zero beyond seg (pad_or_trim)
static void segment_input(Engine& E, const MelInfo& mi, int seek, int seg, float* mel) {
  const int NM = E.m.n_mels;
  const float floor_v = mi.gmax - 8.0f;
  for (int c = 0; c < NM; ++c)
    for (int t = 0; t < N_FRAMES; ++t) {
      float v = 0.f;
      if (t < seg) {
        const int fr = seek + t;
        float lv = fr < mi.nnz ? mi.logmel[(size_t)fr * NM + c] : std::log10(1e-10f);
        lv = std::max(lv, floor_v);
        v = (lv + 4.0f) / 4.0f;
      }
      mel[(size_t)c * N_FRAMES + t] = v;
    }
}

// ---------------------------------------------------------------- encoder
// T < n_audio_ctx = whisper.cpp audio_ctx: only the first 2T mel frames are encoded (zero right pad), positions [0, T).
static bool encode(Engine& E, const float* mel, float* xa, Job* job = nullptr, int T = 0) {
  Model& m = E.m;
  ThreadPool& tp = *E.etp;
  const int D = m.D, NM = m.n_mels;
  if (T <= 0) T = m.n_audio_ctx;
  E.x0.resize((size_t)(N_FRAMES + 2) * NM);
  E.y1.resize((size_t)(N_FRAMES + 2) * D);
  E.x.resize((size_t)T * D);
  E.h.resize((size_t)T * D);
  E.qkv.resize((size_t)T * 3 * D);
  E.att.resize((size_t)T * D);
  E.ff.resize((size_t)T * 4 * D);
  {
    Timer tm(E.prof, "enc.conv");
    float* x0 = E.x0.data();
    std::memset(x0, 0, sizeof(float) * NM);
    std::memset(x0 + (size_t)(2 * T + 1) * NM, 0, sizeof(float) * NM);
    for (int t = 0; t < 2 * T; ++t)
      for (int c = 0; c < NM; ++c) x0[(size_t)(t + 1) * NM + c] = mel[(size_t)c * N_FRAMES + t];
    float* y1 = E.y1.data();
    std::memset(y1, 0, sizeof(float) * D);
    std::memset(y1 + (size_t)(N_FRAMES + 1) * D, 0, sizeof(float) * D);
    gemm(tp, E.gs, x0, NM, 2 * T, m.conv1, y1 + D, D, EPI_GELU);
    gemm(tp, E.gs, y1, 2 * D, T, m.conv2, E.x.data(), D, EPI_GELU);
    float* x = E.x.data();
    const float* pos = m.enc_pos.data();
    for (size_t i = 0; i < (size_t)T * D; ++i) x[i] += pos[i];
  }
  for (int l = 0; l < m.n_enc; ++l) {
    if (job && job_stopping(job)) return false;  // cancel / deadline: stop within one layer (~0.15 s)
    EncLayer& L = m.enc[l];
    { Timer tm(E.prof, "enc.ln"); layer_norm(tp, E.x.data(), E.h.data(), T, D, L.ln1g.data(), L.ln1b.data()); }
    { Timer tm(E.prof, "enc.qkv"); gemm(tp, E.gs, E.h.data(), D, T, L.qkv, E.qkv.data(), 3 * D, EPI_NONE); }
    { Timer tm(E.prof, "enc.attn"); encoder_attention(tp, E.as, E.qkv.data(), T, D, m.H, E.att.data()); }
    { Timer tm(E.prof, "enc.out"); gemm(tp, E.gs, E.att.data(), D, T, L.out, E.x.data(), D, EPI_RESID); }
    { Timer tm(E.prof, "enc.ln"); layer_norm(tp, E.x.data(), E.h.data(), T, D, L.ln2g.data(), L.ln2b.data()); }
    { Timer tm(E.prof, "enc.fc1"); gemm(tp, E.gs, E.h.data(), D, T, L.fc1, E.ff.data(), 4 * D, EPI_GELU); }
    { Timer tm(E.prof, "enc.fc2"); gemm(tp, E.gs, E.ff.data(), 4 * D, T, L.fc2, E.x.data(), D, EPI_RESID); }
  }
  { Timer tm(E.prof, "enc.ln"); layer_norm(tp, E.x.data(), xa, T, D, m.lnpg.data(), m.lnpb.data()); }
  return true;
}

// cross K/V for all decoder layers (encoder pool), packed per head for attn_qblock
static void cross_kv(Engine& E, const float* xa, Seg& sg) {
  Model& m = E.m;
  ThreadPool& tp = *E.etp;
  if (sg.T <= 0) sg.T = m.n_audio_ctx;  // LID / debug segments and every window not shortened
  const int D = m.D, T = sg.T, H = m.H, hd = D / H, L = m.n_dec;
  const int ldc = L * 2 * D;
  E.ckv.resize((size_t)T * ldc);
  { Timer tm(E.prof, "enc.cross_kv_gemm"); gemm(tp, E.gs, xa, D, T, m.cross_kv, E.ckv.data(), ldc, EPI_NONE); }
  Timer tm(E.prof, "enc.cross_kv_pack");
  const int TP = (T + 15) / 16;
  const size_t kt_head = (size_t)TP * hd * 16, v_head = (size_t)(hd / 16) * T * 16;
  sg.ckt.resize(kt_head * H * L);
  sg.cv.resize(v_head * H * L);
  const float* ckv = E.ckv.data();
  tp.run([&](int t, int n) {
    int b, e;
    ThreadPool::split(L * H * 2, t, n, b, e);
    for (int job = b; job < e; ++job) {
      const int lh = job >> 1, l = lh / H, h = lh % H;
      if ((job & 1) == 0)
        pack_head_kv(ckv + (size_t)l * 2 * D + h * hd, ldc, nullptr, 0, T, hd, sg.ckt.data() + kt_head * lh, nullptr);
      else
        pack_head_kv(nullptr, 0, ckv + (size_t)l * 2 * D + D + h * hd, ldc, T, hd, nullptr, sg.cv.data() + v_head * lh);
    }
  });
}

static inline float* kv_ptr(Engine& E, Seg& s, ABuf<float>& kv, int beam, int layer, int which) {
  const int D = E.m.D, L = E.m.n_dec;
  return kv.data() + ((((size_t)beam * L + layer) * 2 + which) * s.maxlen) * D;
}

struct DRow {
  Seg* s;
  int beam, pos, tok;
};

// Decoder forward for rows of possibly many segments (rows of one segment contiguous). Logits -> C.dlog [R][V].
static void dec_forward(Engine& E, DecCtx& C, ThreadPool& tp, const std::vector<DRow>& rows) {
  Model& m = E.m;
  const int D = m.D, H = m.H, hd = D / H, V = m.n_vocab;
  const int R = (int)rows.size();
  C.dx.resize((size_t)R * D); C.dh.resize((size_t)R * D); C.dqkv.resize((size_t)R * 3 * D);
  C.datt.resize((size_t)R * D); C.dff.resize((size_t)R * 4 * D); C.dlog.resize((size_t)R * V);
  float* x = C.dx.data();
  for (int r = 0; r < R; ++r) {
    widen_f16(m.tok_emb.data() + (size_t)rows[r].tok * D, x + (size_t)r * D, D);
    const float* pe = m.dec_pos.data() + (size_t)rows[r].pos * D;
    for (int i = 0; i < D; ++i) x[(size_t)r * D + i] += pe[i];
  }
  // segment groups for cross attention
  std::vector<std::pair<int, int>> groups;  // (row0, count)
  for (int r = 0; r < R; ++r) {
    if (r == 0 || rows[r].s != rows[r - 1].s) groups.push_back({r, 0});
    groups.back().second++;
  }
  if ((int)C.attn_tmp.size() < tp.size()) C.attn_tmp.resize(tp.size());
  int maxg = 0;
  for (auto& g : groups) maxg = std::max(maxg, g.second);
  for (int l = 0; l < m.n_dec; ++l) {
    DecLayer& L = m.dec[l];
    {
      Timer tm(E.prof, "dec.self");
      layer_norm_rows(x, C.dh.data(), R, D, L.ln1g.data(), L.ln1b.data());
      gemm(tp, C.gs, C.dh.data(), D, R, L.qkv, C.dqkv.data(), 3 * D, EPI_NONE);
      for (int r = 0; r < R; ++r) {
        Seg& s = *rows[r].s;
        std::memcpy(kv_ptr(E, s, s.kv, rows[r].beam, l, 0) + (size_t)rows[r].pos * D, C.dqkv.data() + (size_t)r * 3 * D + D, D * 4);
        std::memcpy(kv_ptr(E, s, s.kv, rows[r].beam, l, 1) + (size_t)rows[r].pos * D, C.dqkv.data() + (size_t)r * 3 * D + 2 * D, D * 4);
      }
      tp.run([&](int t, int n) {
        int hb, he;
        ThreadPool::split(H, t, n, hb, he);
        std::vector<float> sc(512);
        for (int h = hb; h < he; ++h)
          for (int r = 0; r < R; ++r) {
            Seg& s = *rows[r].s;
            const float* q = C.dqkv.data() + (size_t)r * 3 * D + h * hd;
            const float* K = kv_ptr(E, s, s.kv, rows[r].beam, l, 0) + h * hd;
            const float* Vv = kv_ptr(E, s, s.kv, rows[r].beam, l, 1) + h * hd;
            const int nk = rows[r].pos + 1;
            if ((int)sc.size() < nk) sc.resize(nk);
            float mx = -INFINITY;
            for (int j = 0; j < nk; ++j) {
              const float* kr = K + (size_t)j * D;
              __m256 acc = _mm256_setzero_ps();
              for (int d = 0; d < hd; d += 8)
                acc = _mm256_fmadd_ps(_mm256_mul_ps(_mm256_loadu_ps(q + d), _mm256_set1_ps(0.125f)), _mm256_loadu_ps(kr + d), acc);
              alignas(32) float tt[8];
              _mm256_store_ps(tt, acc);
              float sv = ((tt[0] + tt[1]) + (tt[2] + tt[3])) + ((tt[4] + tt[5]) + (tt[6] + tt[7]));
              sc[j] = sv;
              mx = std::max(mx, sv);
            }
            for (int j = 0; j < nk; ++j) sc[j] -= mx;
            exp_inplace(sc.data(), nk);
            float sum = 0.f;
            for (int j = 0; j < nk; ++j) sum += sc[j];
            const float inv = 1.0f / sum;
            float* o = C.datt.data() + (size_t)r * D + h * hd;
            __m256 o8[8];
            for (int d = 0; d < 8; ++d) o8[d] = _mm256_setzero_ps();
            for (int j = 0; j < nk; ++j) {
              const __m256 p = _mm256_set1_ps(sc[j] * inv);
              const float* vr = Vv + (size_t)j * D;
              for (int d = 0; d < 8; ++d) o8[d] = _mm256_fmadd_ps(p, _mm256_loadu_ps(vr + d * 8), o8[d]);
            }
            for (int d = 0; d < 8; ++d) _mm256_storeu_ps(o + d * 8, o8[d]);
          }
      });
      gemm(tp, C.gs, C.datt.data(), D, R, L.out, x, D, EPI_RESID);
    }
    {
      Timer tm(E.prof, "dec.cross");
      layer_norm_rows(x, C.dh.data(), R, D, L.ln2g.data(), L.ln2b.data());
      gemm(tp, C.gs, C.dh.data(), D, R, L.cq, C.dqkv.data(), D, EPI_NONE);  // q in dqkv [R][D]
      const int items = (int)groups.size() * H;
      tp.run([&](int t, int n) {
        int ib, ie;
        ThreadPool::split(items, t, n, ib, ie);
        ABuf<float>& tmp = C.attn_tmp[t];
        tmp.resize(attn_qblock_scratch(maxg, m.n_audio_ctx, hd));  // the longest window any segment has
        for (int it = ib; it < ie; ++it) {
          const int gi = it / H, h = it % H;
          const int r0 = groups[gi].first, cnt = groups[gi].second;
          Seg& s = *rows[r0].s;
          const int lh = l * H + h, T = s.T;
          const size_t kt_head = (size_t)((T + 15) / 16) * hd * 16, v_head = (size_t)(hd / 16) * T * 16;
          attn_qblock(C.dqkv.data() + (size_t)r0 * D + h * hd, D, cnt, 0.125f, s.ckt.data() + kt_head * lh, s.cv.data() + v_head * lh,
                      T, hd, C.datt.data() + (size_t)r0 * D + h * hd, D, tmp.data());
        }
      });
      gemm(tp, C.gs, C.datt.data(), D, R, L.cout, x, D, EPI_RESID);
    }
    {
      Timer tm(E.prof, "dec.mlp");
      layer_norm_rows(x, C.dh.data(), R, D, L.ln3g.data(), L.ln3b.data());
      gemm(tp, C.gs, C.dh.data(), D, R, L.fc1, C.dff.data(), 4 * D, EPI_GELU);
      gemm(tp, C.gs, C.dff.data(), 4 * D, R, L.fc2, x, D, EPI_RESID);
    }
  }
  Timer tm(E.prof, "dec.logits");
  layer_norm_rows(x, C.dh.data(), R, D, m.lndg.data(), m.lndb.data());
  gemm(tp, C.gs, C.dh.data(), D, R, m.logits, C.dlog.data(), V, EPI_NONE);
}

static void log_softmax_row(const float* x, float* y, int n) {
  float mx = -INFINITY;
  for (int i = 0; i < n; ++i) mx = std::max(mx, x[i]);
  for (int i = 0; i < n; ++i) y[i] = x[i] - mx;
  // sum exp(x - max) in fp32 over 8 lanes; y temporarily holds x - max, then the exps
  std::vector<float> t(y, y + n);
  exp_inplace(t.data(), n);
  __m256 acc = _mm256_setzero_ps();
  int i = 0;
  for (; i + 8 <= n; i += 8) acc = _mm256_add_ps(acc, _mm256_loadu_ps(t.data() + i));
  alignas(32) float tt[8];
  _mm256_store_ps(tt, acc);
  float s = 0.f;
  for (int k = 0; k < 8; ++k) s += tt[k];
  for (; i < n; ++i) s += t[i];
  const float ls = std::log(s);
  for (int k = 0; k < n; ++k) y[k] = x[k] - mx - ls;
}

static void topk6(const float* v, int n, int k, float* val, int* idx) {
  int cnt = 0;
  for (int i = 0; i < n; ++i) {
    const float x = v[i];
    if (cnt == k && !(x > val[k - 1])) continue;
    int pos = cnt < k ? cnt : k - 1;
    while (pos > 0 && x > val[pos - 1]) {
      if (pos < k) { val[pos] = val[pos - 1]; idx[pos] = idx[pos - 1]; }
      --pos;
    }
    val[pos] = x;
    idx[pos] = i;
    if (cnt < k) ++cnt;
  }
}


static void seg_init(Engine& E, Seg& s) {
  Model& m = E.m;
  const int sample_begin = (int)s.init.size(), sample_len = m.n_text_ctx / 2;
  s.maxlen = sample_begin + sample_len + 1;
  s.kv.resize((size_t)s.nb * m.n_dec * 2 * s.maxlen * m.D);
  s.kv2.resize((size_t)s.nb * m.n_dec * 2 * s.maxlen * m.D);
  s.tokens.assign(s.nb, s.init);
  s.sumlp.assign(s.nb, 0.f);
  s.greedy_done.assign(s.nb, 0);
  s.len = sample_begin;
  s.steps = 0;
}

// ApplyTimestampRules.apply for one row (whisper/decoding.py @ 86098128), max_initial_timestamp = 1.0 s (index 50).
// `seq` is the beam's full token sequence (sot sequence included); `lg` its logits after SuppressBlank/SuppressTokens.
static void apply_timestamp_rules(Engine& E, const std::vector<int>& seq, int sample_begin, float* lg, float* tmp) {
  const int V = E.m.n_vocab, tsb = E.tsb, eot = E.eot;
  lg[E.no_ts] = -INFINITY;
  const int n = (int)seq.size() - sample_begin;
  const bool last_was_ts = n >= 1 && seq.back() >= tsb;
  const bool penultimate_was_ts = n < 2 || seq[seq.size() - 2] >= tsb;
  if (last_was_ts) {
    if (penultimate_was_ts)
      for (int t = tsb; t < V; ++t) lg[t] = -INFINITY;
    else
      for (int t = 0; t < eot; ++t) lg[t] = -INFINITY;
  }
  int last_ts = -1;
  for (int k = sample_begin; k < (int)seq.size(); ++k)
    if (seq[k] >= tsb) last_ts = seq[k];
  if (last_ts >= 0) {
    const int ts_last = (last_was_ts && !penultimate_was_ts) ? last_ts : last_ts + 1;
    for (int t = tsb; t < ts_last && t < V; ++t) lg[t] = -INFINITY;
  }
  if (n == 0) {
    for (int t = 0; t < tsb; ++t) lg[t] = -INFINITY;
    const int last_allowed = tsb + 50;  // round(1.0 / 0.02)
    for (int t = last_allowed + 1; t < V; ++t) lg[t] = -INFINITY;
  }
  // if the summed probability over timestamps beats every text token, sample a timestamp
  log_softmax_row(lg, tmp, V);
  float mx = -INFINITY;
  for (int t = tsb; t < V; ++t) mx = std::max(mx, tmp[t]);
  float lse = -INFINITY;
  if (mx > -INFINITY) {
    float s = 0.f;
    for (int t = tsb; t < V; ++t) s += std::exp(tmp[t] - mx);
    lse = mx + std::log(s);
  }
  float mtext = -INFINITY;
  for (int t = 0; t < tsb; ++t) mtext = std::max(mtext, tmp[t]);
  if (lse > mtext)
    for (int t = 0; t < tsb; ++t) lg[t] = -INFINITY;
}

// One decoder.update (BeamSearchDecoder or GreedyDecoder at temperature 0) after the logit filters
// (SuppressBlank, SuppressTokens, ApplyTimestampRules when timestamps). Returns true when the window is done.
static bool seg_update(Engine& E, DecCtx& C, Seg& s, float* const* logit_rows) {
  Model& m = E.m;
  const int V = m.n_vocab, nb = s.nb;
  const int sample_begin = (int)s.init.size(), sample_len = m.n_text_ctx / 2;
  const int eot = E.eot;
  const std::vector<int>& suppress = m.lists["suppress"];
  const std::vector<int>& blank = m.lists["blank"];
  C.dlp.resize((size_t)(nb + 1) * V);
  float* tmp = C.dlp.data() + (size_t)nb * V;
  for (int b = 0; b < nb; ++b) {
    float* lg = logit_rows[b];
    float* lp = C.dlp.data() + (size_t)b * V;
    if (b > 0 && logit_rows[b] == logit_rows[b - 1]) {  // first step: all beams share the prompt row
      std::memcpy(lp, lp - V, (size_t)V * 4);
      continue;
    }
    if (s.len == sample_begin)
      for (int t : blank) lg[t] = -INFINITY;
    for (int t : suppress) lg[t] = -INFINITY;
    if (s.timestamps) apply_timestamp_rules(E, s.tokens[b], sample_begin, lg, tmp);
    log_softmax_row(lg, lp, V);
  }
  if (nb == 1) {  // GreedyDecoder, temperature 0: argmax (first index on ties, as torch.argmax)
    const float* lp = C.dlp.data();
    const float* lg = logit_rows[0];
    int best = 0;
    for (int t = 1; t < V; ++t)
      if (lg[t] > lg[best]) best = t;
    const bool ended = s.tokens[0].back() == eot;
    if (!ended) s.sumlp[0] += lp[best];
    s.tokens[0].push_back(ended ? eot : best);
    ++s.len;
    ++s.steps;
    const bool completed = s.tokens[0].back() == eot;
    return completed || s.len > m.n_text_ctx || s.steps >= sample_len;
  }
  std::vector<std::pair<std::vector<int>, Cand>> cands;  // insertion-ordered dict
  for (int j = 0; j < nb; ++j) {
    float val[16];
    int idx[16];
    topk6(C.dlp.data() + (size_t)j * V, V, nb + 1, val, idx);
    for (int k = 0; k < nb + 1; ++k) {
      const float score = s.sumlp[j] + val[k];
      std::vector<int> seq = s.tokens[j];
      seq.push_back(idx[k]);
      bool found = false;
      for (auto& c : cands)
        if (c.first == seq) { c.second.score = score; c.second.src = j; found = true; break; }
      if (!found) cands.push_back({std::move(seq), Cand{j, idx[k], score}});
    }
  }
  std::vector<int> order(cands.size());
  for (size_t k = 0; k < order.size(); ++k) order[k] = (int)k;
  std::stable_sort(order.begin(), order.end(), [&](int a, int b) { return cands[a].second.score > cands[b].second.score; });
  std::vector<std::vector<int>> next_tokens;
  std::vector<int> src;
  std::vector<float> next_sum;
  std::vector<std::pair<std::vector<int>, float>> newly;
  for (int k : order) {
    auto& c = cands[k];
    if (c.first.back() == eot) {
      newly.push_back({c.first, c.second.score});
    } else {
      next_sum.push_back(c.second.score);
      next_tokens.push_back(c.first);
      src.push_back(c.second.src);
      if ((int)next_tokens.size() == nb) break;
    }
  }
  bool ident = true;
  for (int b = 0; b < nb; ++b) ident &= src[b] == b;
  if (!ident) {
    Timer tm(E.prof, "dec.kv_gather");
    for (int b = 0; b < nb; ++b)
      for (int l = 0; l < m.n_dec; ++l)
        for (int w = 0; w < 2; ++w)
          std::memcpy(kv_ptr(E, s, s.kv2, b, l, w), kv_ptr(E, s, s.kv, src[b], l, w), (size_t)s.len * m.D * 4);
    std::swap(s.kv, s.kv2);
  }
  s.tokens = next_tokens;
  s.sumlp = next_sum;
  for (auto& f : newly) {
    if ((int)s.finished.size() >= nb) break;
    s.finished.push_back(f);
  }
  const bool completed = (int)s.finished.size() >= nb;
  ++s.len;
  ++s.steps;
  return completed || s.len > m.n_text_ctx || s.steps >= sample_len;
}

// finalize + MaximumLikelihoodRanker(length_penalty=None). Returns the selected tokens after the sot sequence and
// before eot (timestamp tokens included) and its summed logprob.
static std::vector<int> seg_finalize(Engine& E, Seg& s, float* sum_lp) {
  const int nb = s.nb, eot = E.eot;
  const int sample_begin = (int)s.init.size();
  if (nb == 1) {
    std::vector<int> t;
    for (size_t k = sample_begin; k < s.tokens[0].size() && s.tokens[0][k] != eot; ++k) t.push_back(s.tokens[0][k]);
    *sum_lp = s.sumlp[0];
    return t;
  }
  if ((int)s.finished.size() < nb) {
    std::vector<int> ord(nb);
    for (int b = 0; b < nb; ++b) ord[b] = b;
    std::stable_sort(ord.begin(), ord.end(), [&](int a, int b) { return s.sumlp[a] < s.sumlp[b]; });
    std::reverse(ord.begin(), ord.end());
    for (int j : ord) {
      std::vector<int> seq = s.tokens[j];
      seq.push_back(eot);
      s.finished.push_back({seq, s.sumlp[j]});
      if ((int)s.finished.size() >= nb) break;
    }
  }
  int best = -1;
  double best_score = -INFINITY;
  std::vector<std::vector<int>> texts;
  std::vector<float> lps;
  for (auto& f : s.finished) {
    std::vector<int> t;
    for (size_t k = sample_begin; k < f.first.size() && f.first[k] != eot; ++k) t.push_back(f.first[k]);
    double sc = t.empty() ? -INFINITY : (double)f.second / (double)t.size();
    if (best < 0 || sc > best_score) { best = (int)texts.size(); best_score = sc; }
    texts.push_back(std::move(t));
    lps.push_back(f.second);
  }
  *sum_lp = best >= 0 ? lps[best] : 0.f;
  return best >= 0 ? texts[best] : std::vector<int>();
}

static std::string detok(Engine& E, const std::vector<int>& toks) {
  std::string text;
  for (int t : toks)
    if (t < E.eot && t < (int)E.m.vocab.size()) text += E.m.vocab[t];
  return text;
}

static void job_free(Engine& E, Job* j);

// Deliver the result (exactly once per job) and free it.
static void job_finish(Engine& E, Job* j) {
  {
    std::lock_guard<std::mutex> g(E.mu);
    E.jobs.erase(j->id);
  }
  int status = j->stop_status.load();
  std::string text;
  std::vector<vcw_segment> segs;
  if (status == VCW_OK && j->error.empty()) {
    if (!j->timestamps) {
      // without_timestamps: one segment per window, text = decode(all window tokens)
      std::vector<int> all;
      for (size_t w = 0; w < j->win_tokens.size(); ++w) all.insert(all.end(), j->win_tokens[w].begin(), j->win_tokens[w].end());
      text = detok(E, all);
      j->segs.clear();
      int seek = 0;
      for (size_t w = 0; w < j->win_tokens.size(); ++w) {
        const int size = std::min(N_FRAMES, j->content_frames - seek);
        OutSeg o;
        o.start = (double)seek * HOP / SAMPLE_RATE;
        o.end = o.start + (double)size * HOP / SAMPLE_RATE;
        o.tokens = j->win_tokens[w];
        o.text = detok(E, o.tokens);
        o.avg_logprob = j->win_lp[w];
        o.no_speech_prob = j->win_nsp[w];
        o.window = (int)w;
        j->segs.push_back(std::move(o));
        seek += size;
      }
    } else {
      text = detok(E, j->all_tokens);
    }
    for (auto& o : j->segs) {
      vcw_segment v{};
      v.start = o.start; v.end = o.end;
      v.text = o.text.data(); v.text_len = (int)o.text.size();
      v.n_tokens = (int)o.tokens.size();
      v.avg_logprob = o.avg_logprob; v.no_speech_prob = o.no_speech_prob;
      v.window = o.window;
      segs.push_back(v);
    }
  } else if (status == VCW_OK) {
    status = VCW_ERROR;
  }
  j->st.total_ms = j->t_start > 0 ? now_ms() - j->t_start : 0;
  std::string lang;
  for (auto& kv : E.lang_tok)
    if (kv.second == j->lang_tok) lang = kv.first;
  vcw_result r{};
  r.status = status;
  r.text = text.data();
  r.text_len = (int)text.size();
  r.language = lang.c_str();
  r.n_segments = (int)segs.size();
  r.segments = segs.data();
  r.stats = j->st;
  r.error = j->error.empty() ? nullptr : j->error.c_str();
  if (j->cb) j->cb(j->user, j->id, &r);
  job_free(E, j);
}

static void enc_requeue_front(Engine& E, Job* j) {
  {
    std::lock_guard<std::mutex> g(E.mu);
    E.q.push_front(j);
  }
  E.cv.notify_one();
}

// transcribe() bookkeeping for one finished window in timestamp mode: split at consecutive timestamps, advance seek.
static void ts_window_done(Engine& E, Job* j, Seg* s, const std::vector<int>& tokens, float sum_lp) {
  const int tsb = E.tsb;
  const double time_offset = (double)s->seek * HOP / SAMPLE_RATE;
  const double segment_duration = (double)s->seg_frames * HOP / SAMPLE_RATE;
  const double prec = 0.02;
  const int input_stride = 2;  // N_FRAMES / n_audio_ctx
  const double avg_lp = (double)sum_lp / (double)(tokens.size() + 1);
  std::vector<OutSeg> cur;
  auto is_ts = [&](size_t i) { return tokens[i] >= tsb; };
  const size_t n = tokens.size();
  const bool single_ts_ending = n >= 2 ? (!is_ts(n - 2) && is_ts(n - 1)) : false;
  std::vector<size_t> consecutive;
  for (size_t i = 0; i + 1 < n; ++i)
    if (is_ts(i) && is_ts(i + 1)) consecutive.push_back(i + 1);
  auto mk = [&](double st, double en, std::vector<int> toks) {
    OutSeg o;
    o.start = st;
    o.end = en;
    o.tokens = std::move(toks);
    o.text = detok(E, o.tokens);
    o.avg_logprob = avg_lp;
    o.no_speech_prob = s->no_speech_prob;
    o.window = s->index;
    cur.push_back(std::move(o));
  };
  if (!consecutive.empty()) {
    std::vector<size_t> slices = consecutive;
    if (single_ts_ending) slices.push_back(n);
    size_t last = 0;
    for (size_t sl : slices) {
      std::vector<int> part(tokens.begin() + last, tokens.begin() + sl);
      const int a = part.front() - tsb, b = part.back() - tsb;
      mk(time_offset + a * prec, time_offset + b * prec, std::move(part));
      last = sl;
    }
    if (single_ts_ending)
      j->seek += s->seg_frames;
    else
      j->seek += (tokens[last - 1] - tsb) * input_stride;
  } else {
    double duration = segment_duration;
    int last_ts = -1;
    for (size_t i = 0; i < n; ++i)
      if (is_ts(i)) last_ts = tokens[i];
    if (last_ts >= 0 && last_ts != tsb) duration = (last_ts - tsb) * prec;
    mk(time_offset, time_offset + duration, tokens);
    j->seek += s->seg_frames;
  }
  for (auto& o : cur) {
    bool blank = true;
    for (char c : o.text)
      if (!(c == ' ' || c == '\t' || c == '\n' || c == '\r' || c == '\v' || c == '\f')) { blank = false; break; }
    if (o.start == o.end || blank) {
      o.text.clear();
      o.tokens.clear();
    }
    j->all_tokens.insert(j->all_tokens.end(), o.tokens.begin(), o.tokens.end());
    j->segs.push_back(std::move(o));
  }
}

static void seg_done(Engine& E, Seg* s) {
  Job* j = s->job;
  const bool stopping = job_stopping(j);
  if (!stopping) {
    float sum_lp = 0.f;
    std::vector<int> toks = seg_finalize(E, *s, &sum_lp);
    j->st.tokens += (int)toks.size();
    j->st.decode_steps += s->steps;
    j->st.decode_ms += now_ms() - s->t_ready;
    if (!j->timestamps) {
      j->win_lp[s->index] = (double)sum_lp / (double)(toks.size() + 1);
      j->win_nsp[s->index] = s->no_speech_prob;
      j->win_tokens[s->index] = std::move(toks);
    } else {
      ts_window_done(E, j, s, toks, sum_lp);
    }
  }
  delete s;
  if (j->timestamps) {
    if (!job_stopping(j) && j->seek < j->content_frames)
      enc_requeue_front(E, j);
    else
      job_finish(E, j);
    return;
  }
  if (j->remaining.fetch_sub(1) == 1) job_finish(E, j);
}

// One decoder iteration: prompt forward for newcomers, one step for active windows, batched in one forward.
static void dec_iteration(Engine& E, DecCtx& C, ThreadPool& tp, std::vector<Seg*>& active, std::vector<Seg*>& fresh) {
  Model& m = E.m;
  const int V = m.n_vocab, D = m.D;
  // windows of stopped jobs leave now (cancel / deadline at a decoder step boundary)
  {
    std::vector<Seg*> keepa, keepf;
    for (Seg* s : active) (job_stopping(s->job) ? (void)seg_done(E, s) : keepa.push_back(s));
    for (Seg* s : fresh) (job_stopping(s->job) ? (void)seg_done(E, s) : keepf.push_back(s));
    active.swap(keepa);
    fresh.swap(keepf);
  }
  std::vector<DRow> rows;
  for (Seg* s : fresh) {
    seg_init(E, *s);
    for (int i = 0; i < (int)s->init.size(); ++i) rows.push_back({s, 0, i, s->init[i]});
  }
  for (Seg* s : active)
    for (int b = 0; b < s->nb; ++b) rows.push_back({s, b, s->len - 1, s->tokens[b].back()});
  if (rows.empty()) return;
  dec_forward(E, C, tp, rows);
  int peak = (int)(active.size() + fresh.size());
  int r = 0;
  std::vector<Seg*> keep;
  for (Seg* s : fresh) {
    const int sb = (int)s->init.size();
    for (int b = 1; b < s->nb; ++b)
      for (int l = 0; l < m.n_dec; ++l)
        for (int w = 0; w < 2; ++w)
          std::memcpy(kv_ptr(E, *s, s->kv, b, l, w), kv_ptr(E, *s, s->kv, 0, l, w), (size_t)sb * D * 4);
    {  // no_speech_prob: softmax of the raw logits at the sot position (DecodingTask._main_loop, i == 0)
      const float* lg = C.dlog.data() + (size_t)r * V;
      float mx = -INFINITY;
      for (int t = 0; t < V; ++t) mx = std::max(mx, lg[t]);
      double sum = 0.0;
      for (int t = 0; t < V; ++t) sum += std::exp((double)lg[t] - mx);
      s->no_speech_prob = (float)(std::exp((double)lg[E.no_speech] - mx) / sum);
    }
    float* lr[16];
    for (int b = 0; b < s->nb; ++b) lr[b] = C.dlog.data() + (size_t)(r + sb - 1) * V;
    r += sb;
    s->job->st.batch_peak = std::max(s->job->st.batch_peak, peak);
    if (seg_update(E, C, *s, lr)) seg_done(E, s);
    else keep.push_back(s);
  }
  for (Seg* s : active) {
    float* lr[16];
    for (int b = 0; b < s->nb; ++b) lr[b] = C.dlog.data() + (size_t)(r + b) * V;
    r += s->nb;
    s->job->st.batch_peak = std::max(s->job->st.batch_peak, peak);
    if (seg_update(E, C, *s, lr)) seg_done(E, s);
    else keep.push_back(s);
  }
  active.swap(keep);
  fresh.clear();
}

// detect_language(): encoder pass on the first 30 s of the padded mel, one decoder row with <|startoftranscript|>,
// argmax over the language tokens. Runs on the encoder conductor with its own decoder buffers.
static int detect_language(Engine& E, Job* j, std::vector<float>& mel) {
  segment_input(E, *j->mel, 0, N_FRAMES, mel.data());
  if (!encode(E, mel.data(), E.xa.data(), j)) return -1;
  Seg s;
  s.job = j;
  s.nb = 1;
  s.init = {E.sot};
  cross_kv(E, E.xa.data(), s);
  seg_init(E, s);
  std::vector<DRow> rows{{&s, 0, 0, E.sot}};
  dec_forward(E, E.lid_ctx, *E.etp, rows);
  const float* lg = E.lid_ctx.dlog.data();
  int best = -1;
  for (int t : E.lang_tokens)
    if (best < 0 || lg[t] > lg[best]) best = t;
  return best;
}

static Seg* make_seg(Engine& E, Job* j, int index, int seek, int frames) {
  Seg* s = new Seg();
  s->job = j;
  s->index = index;
  s->seek = seek;
  s->seg_frames = frames;
  s->nb = j->beam;
  s->timestamps = j->timestamps;
  s->init = {E.sot, j->lang_tok, j->task_tok};
  if (!j->timestamps) s->init.push_back(E.no_ts);
  return s;
}

static void hand_to_decoder(Engine& E, Seg* s) {
  if (E.pipeline) {
    {
      std::lock_guard<std::mutex> g(E.dmu);
      E.dq.push_back(s);
    }
    E.dcv.notify_one();
  } else {
    std::vector<Seg*> active, fresh{s};
    while (!fresh.empty() || !active.empty()) dec_iteration(E, E.dctx, *E.etp, active, fresh);
  }
}

static void enc_loop(Engine* Ep) {
  Engine& E = *Ep;
  E.etp->pin_caller();
  Model& m = E.m;
  std::vector<float> mel((size_t)m.n_mels * N_FRAMES);
  E.xa.resize((size_t)m.n_audio_ctx * m.D);
  bool lid_xa_reusable = false;  // E.xa = encoder output of the current job's first 30-s window (set by LID)
  for (;;) {
    Job* j;
    {
      std::unique_lock<std::mutex> lk(E.mu);
      E.cv.wait(lk, [&] { return E.stop || !E.q.empty(); });
      if (E.stop && E.q.empty()) return;
      j = E.q.front();
      E.q.pop_front();
    }
    lid_xa_reusable = false;  // only valid inside the iteration that ran LID for this job
    if (!j->mel_done) {
      j->t_start = now_ms();
      j->st.queue_ms = j->t_start - j->t_submit;
      if (job_stopping(j)) { job_finish(E, j); continue; }
      j->mel = new MelInfo();
      {
        Timer tm(E.prof, "mel");
        compute_mel(E, j->pcm.data(), j->n, *j->mel);
      }
      j->mel_done = true;
      j->content_frames = j->mel->content_frames;
      j->st.mel_ms = now_ms() - j->t_start;
      if (j->lang_tok < 0 && j->content_frames > 0) {
        const double a = now_ms();
        Timer tm(E.prof, "lid");
        j->lang_tok = detect_language(E, j, mel);
        j->st.encode_ms += now_ms() - a;
        if (j->lang_tok < 0) { job_finish(E, j); continue; }
        // detect_language encodes mel[:, :3000] of the padded mel; the first transcription window is mel[:, 0:3000]
        // too when the audio has >= 30 s of content (pad_or_trim is then a no-op), so E.xa already holds that
        // window's encoder output: reuse it (exact, saves one 30-s encoder pass per long request).
        lid_xa_reusable = j->content_frames >= N_FRAMES;
      }
      if (j->lang_tok < 0) j->lang_tok = E.lang_tok.count("en") ? E.lang_tok["en"] : E.lang_tokens.front();
    }
    if (!j->timestamps) {
      // without timestamps the seek loop advances by whole windows, so every window is independent
      std::vector<std::pair<int, int>> wins;
      for (int seek = 0; seek < j->content_frames;) {
        const int seg = std::min(N_FRAMES, j->content_frames - seek);
        wins.push_back({seek, seg});
        seek += seg;
      }
      const int nw = (int)wins.size();
      j->win_tokens.assign(nw, {});
      j->win_lp.assign(nw, 0.0);
      j->win_nsp.assign(nw, 0.0);
      j->remaining.store(nw);
      j->st.segments = nw;
      if (nw == 0) { job_finish(E, j); continue; }
      // opt-in short context (same rule as the Metal GGML route): one window, no timestamps, audio up to 12 s
      const int T = E.short_ctx > 0 && nw == 1 && j->n <= 12 * SAMPLE_RATE ? std::min(E.short_ctx, m.n_audio_ctx) : m.n_audio_ctx;
      for (int si = 0; si < nw; ++si) {
        if (job_stopping(j)) {
          const int left = nw - si;
          if (j->remaining.fetch_sub(left) == left) job_finish(E, j);
          break;
        }
        const double a = now_ms();
        const bool reuse = lid_xa_reusable && wins[si].first == 0 && wins[si].second == N_FRAMES;
        lid_xa_reusable = false;
        if (!reuse) segment_input(E, *j->mel, wins[si].first, wins[si].second, mel.data());
        if (!reuse && !encode(E, mel.data(), E.xa.data(), j, T)) {
          const int left = nw - si;
          if (j->remaining.fetch_sub(left) == left) job_finish(E, j);
          break;
        }
        Seg* s = make_seg(E, j, si, wins[si].first, wins[si].second);
        if (!reuse) s->T = T;
        cross_kv(E, E.xa.data(), *s);
        j->st.encode_ms += now_ms() - a;
        s->t_ready = now_ms();
        const bool last = si == nw - 1;
        hand_to_decoder(E, s);  // may finish (and free) the job when this is its last window
        if (last) break;
      }
    } else {
      // timestamp mode: one window per pass; the decoder requeues the job at the next seek
      if (job_stopping(j) || j->seek >= j->content_frames) { job_finish(E, j); continue; }
      const int seg = std::min(N_FRAMES, j->content_frames - j->seek);
      const double a = now_ms();
      const bool reuse = lid_xa_reusable && j->seek == 0 && seg == N_FRAMES;
      lid_xa_reusable = false;
      if (!reuse) segment_input(E, *j->mel, j->seek, seg, mel.data());
      if (!reuse && !encode(E, mel.data(), E.xa.data(), j)) { job_finish(E, j); continue; }
      Seg* s = make_seg(E, j, j->windows_issued++, j->seek, seg);
      j->st.segments = j->windows_issued;
      cross_kv(E, E.xa.data(), *s);
      j->st.encode_ms += now_ms() - a;
      s->t_ready = now_ms();
      hand_to_decoder(E, s);
    }
  }
}

static void dec_loop(Engine* Ep) {
  Engine& E = *Ep;
  E.dtp->pin_caller();
  std::vector<Seg*> active, fresh;
  for (;;) {
    {
      std::unique_lock<std::mutex> lk(E.dmu);
      E.dcv.wait(lk, [&] { return E.stop || !E.dq.empty() || !active.empty(); });
      if (E.stop && E.dq.empty() && active.empty()) return;
      while (!E.dq.empty() && (int)(active.size() + fresh.size()) < E.max_active) {
        fresh.push_back(E.dq.front());
        E.dq.pop_front();
      }
    }
    dec_iteration(E, E.dctx, *E.dtp, active, fresh);
  }
}

static void job_free(Engine& E, Job* j) {
  (void)E;
  delete j->mel;
  delete j;
}

}  // namespace vcw_cpu

using namespace vcw_cpu;

struct vcw_engine {
  Engine* e;
};

static std::vector<int> parse_cpus(const char* s) {
  std::vector<int> v;
  if (!s || !*s) return v;
  std::stringstream ss(s);
  std::string tok;
  while (std::getline(ss, tok, ',')) v.push_back(std::stoi(tok));
  return v;
}

extern "C" vcw_engine* vcw_create(const char* model_path, const char* cpus) {
  Engine* E = new Engine();
  std::string err;
  if (!load_model(E->m, model_path, err)) {
    fprintf(stderr, "vcw: load failed: %s\n", err.c_str());
    delete E;
    return nullptr;
  }
  Model& m = E->m;
  E->sot = m.tok["sot"]; E->eot = m.tok["eot"]; E->tsb = m.tok["timestamp_begin"]; E->no_ts = m.tok["no_timestamps"];
  E->no_speech = m.tok["no_speech"]; E->tok_transcribe = m.tok["transcribe"]; E->tok_translate = m.tok["translate"];
  // language tokens sit between <|startoftranscript|> and <|translate|>; their bytes are "<|xx|>"
  for (int t = E->sot + 1; t < E->tok_translate && t < (int)m.vocab.size(); ++t) {
    const std::string& b = m.vocab[t];
    if (b.size() > 4 && b.compare(0, 2, "<|") == 0 && b.compare(b.size() - 2, 2, "|>") == 0) {
      const std::string code = b.substr(2, b.size() - 4);
      E->lang_tok[code] = t;
      E->lang_tokens.push_back(t);
      if (!E->lang_list.empty()) E->lang_list += ",";
      E->lang_list += code;
    }
  }
  {  // the pack's board sot sequence must be {sot, en, transcribe, notimestamps}
    const std::vector<int>& init = m.lists["initial_en_transcribe_notimestamps"];
    if (E->lang_tok.empty() && init.size() == 4) {
      E->lang_tok["en"] = init[1];
      E->lang_tokens.push_back(init[1]);
      E->lang_list = "en";
    }
    const std::vector<int> want = {E->sot, E->lang_tok.count("en") ? E->lang_tok["en"] : -1, E->tok_transcribe, E->no_ts};
    if (init != want) {
      fprintf(stderr, "vcw: pack sot sequence does not match the tokenizer layout\n");
      delete E;
      return nullptr;
    }
  }
  // cpus: "0,1,2,3,4" (one pool) or "0,1,2,3,4;6,7,8,9,10" (encoder pool ; decoder pool)
  std::string spec = cpus ? cpus : "";
  if (const char* v = getenv("VCW_DEC_CPUS")) spec += std::string(";") + v;
  auto semi = spec.find(';');
  E->cpus = parse_cpus(spec.substr(0, semi).c_str());
  if (semi != std::string::npos) E->dcpus = parse_cpus(spec.substr(semi + 1).c_str());
  if (E->cpus.empty()) E->cpus.push_back(-1);
  if (const char* v = getenv("VCW_KC")) gemm_tune().kc = atoi(v);
  if (const char* v = getenv("VCW_MC")) gemm_tune().mc = atoi(v);
  if (const char* v = getenv("VCW_SMALL_M")) gemm_tune().small_m = atoi(v);
  if (const char* v = getenv("VCW_GEMM_NOPACK")) gemm_tune().nopack = atoi(v);
  if (const char* v = getenv("VCW_ATTN_QB")) attn_qb() = atoi(v);
  if (const char* v = getenv("VCW_ATTN_IMPL")) attn_impl() = atoi(v);
  if (const char* v = getenv("VCW_MAX_ACTIVE")) E->max_active = std::max(1, atoi(v));
  if (const char* v = getenv("VCW_SHORT_CTX")) E->short_ctx = std::max(0, atoi(v));
  E->prof.on = getenv("VCW_PROFILE") && atoi(getenv("VCW_PROFILE")) != 0;
  int spin = getenv("VCW_SPIN_US") ? atoi(getenv("VCW_SPIN_US")) : 300;
  E->etp = new ThreadPool(E->cpus, spin);
  E->pipeline = !E->dcpus.empty();
  E->dtp = E->pipeline ? new ThreadPool(E->dcpus, spin) : E->etp;
  init_dft(*E);
  E->enc_thr = std::thread(enc_loop, E);
  if (E->pipeline) E->dec_thr = std::thread(dec_loop, E);
  return new vcw_engine{E};
}

static void set_err(char* err, int cap, const std::string& m) {
  if (!err || cap <= 0) return;
  const int n = std::min<int>(cap - 1, (int)m.size());
  std::memcpy(err, m.data(), n);
  err[n] = 0;
}

extern "C" uint64_t vcw_submit(vcw_engine* h, const vcw_request* rq, vcw_done_cb cb, void* user, char* err, int errcap) {
  if (!h || !rq || rq->n_samples < 0 || (rq->n_samples > 0 && !rq->pcm)) { set_err(err, errcap, "invalid request"); return 0; }
  Engine* E = h->e;
  Job* j = new Job();
  if (rq->language && *rq->language) {
    auto it = E->lang_tok.find(rq->language);
    if (it == E->lang_tok.end()) { delete j; set_err(err, errcap, std::string("unsupported language: ") + rq->language); return 0; }
    j->lang_tok = it->second;
  }
  if (rq->task != 0 && rq->task != 1) { delete j; set_err(err, errcap, "task must be transcribe or translate"); return 0; }
  j->task_tok = rq->task == 1 ? E->tok_translate : E->tok_transcribe;
  const int beam = rq->beam_size == 0 ? 5 : rq->beam_size;
  if (beam < 1 || beam > 8) { delete j; set_err(err, errcap, "beam_size must be 1..8 (0 = 5)"); return 0; }
  j->beam = beam;
  j->timestamps = rq->timestamps != 0;
  j->deadline_ns = rq->deadline_ns;
  j->pcm.assign(rq->pcm, rq->pcm + rq->n_samples);
  j->n = rq->n_samples;
  j->cb = cb;
  j->user = user;
  std::memset(&j->st, 0, sizeof(j->st));
  j->t_submit = now_ms();
  uint64_t id;
  {
    std::lock_guard<std::mutex> g(E->mu);
    id = j->id = ++E->next_id;
    E->jobs[id] = j;
    E->q.push_back(j);
  }
  E->cv.notify_one();
  return id;
}

extern "C" int vcw_cancel(vcw_engine* h, uint64_t id) {
  if (!h) return -1;
  Engine* E = h->e;
  Job* queued = nullptr;
  {
    std::lock_guard<std::mutex> g(E->mu);
    auto it = E->jobs.find(id);
    if (it == E->jobs.end()) return -1;
    Job* j = it->second;
    j->cancel.store(true);
    auto qi = std::find(E->q.begin(), E->q.end(), j);  // waiting in the encoder queue: nobody else holds it
    if (qi != E->q.end()) {
      E->q.erase(qi);
      queued = j;
    }
  }
  if (queued) {
    queued->stop_status.store(VCW_CANCELLED);
    job_finish(*E, queued);
  }
  return 0;
}

extern "C" const char* vcw_languages(vcw_engine* h) { return h ? h->e->lang_list.c_str() : ""; }

extern "C" void vcw_set_max_active(vcw_engine* h, int n) {
  if (h && n >= 1) h->e->max_active = n;
}

extern "C" void vcw_set_short_audio_context(vcw_engine* h, int n_ctx) {
  if (h && n_ctx >= 0) h->e->short_ctx = n_ctx;
}

extern "C" int vcw_inflight(vcw_engine* h) {
  if (!h) return 0;
  std::lock_guard<std::mutex> g(h->e->mu);
  return (int)h->e->jobs.size();
}

namespace {
struct SyncWait {
  std::mutex mu;
  std::condition_variable cv;
  bool done = false;
  int status = 0;
  std::string text;
  vcw_stats st{};
};
void sync_cb(void* user, uint64_t, const vcw_result* r) {
  SyncWait* w = (SyncWait*)user;
  std::lock_guard<std::mutex> g(w->mu);
  w->status = r->status;
  w->text.assign(r->text, r->text_len);
  w->st = r->stats;
  w->done = true;
  w->cv.notify_all();
}
}  // namespace

extern "C" int vcw_transcribe(vcw_engine* h, const float* pcm, int n, char* out, int cap, vcw_stats* stats) {
  if (!h || !pcm || n < 0) return -1;
  vcw_request rq{};
  rq.pcm = pcm;
  rq.n_samples = n;
  rq.language = "en";
  SyncWait w;
  char err[256];
  if (!vcw_submit(h, &rq, sync_cb, &w, err, sizeof err)) return -1;
  std::unique_lock<std::mutex> lk(w.mu);
  w.cv.wait(lk, [&] { return w.done; });
  if (w.status != VCW_OK) return -1;
  if (stats) *stats = w.st;
  int len = (int)w.text.size();
  if (len <= cap) std::memcpy(out, w.text.data(), len);
  return len;
}

// Debug hooks run on the caller thread while no transcription is in flight.
extern "C" int vcw_debug_mel(vcw_engine* h, const float* pcm, int n, float* out) {
  Engine& E = *h->e;
  MelInfo mi;
  compute_mel(E, pcm, n, mi);
  segment_input(E, mi, 0, std::min(N_FRAMES, mi.content_frames), out);
  return 0;
}

extern "C" int vcw_debug_encode(vcw_engine* h, const float* mel, float* out) {
  encode(*h->e, mel, out);
  return 0;
}

extern "C" int vcw_debug_first_logits(vcw_engine* h, const float* mel, float* out) {
  Engine& E = *h->e;
  Model& m = E.m;
  std::vector<float> xa((size_t)m.n_audio_ctx * m.D);
  encode(E, mel, xa.data());
  Seg s;
  s.nb = 5;
  s.init = m.lists["initial_en_transcribe_notimestamps"];
  cross_kv(E, xa.data(), s);
  seg_init(E, s);
  std::vector<DRow> rows;
  for (size_t i = 0; i < s.init.size(); ++i) rows.push_back({&s, 0, (int)i, s.init[i]});
  dec_forward(E, E.lid_ctx, *E.etp, rows);
  std::memcpy(out, E.lid_ctx.dlog.data() + (size_t)(s.init.size() - 1) * m.n_vocab, (size_t)m.n_vocab * 4);
  return 0;
}

extern "C" const char* vcw_profile_json(vcw_engine* h) {
  Prof& p = h->e->prof;
  std::lock_guard<std::mutex> g(p.mu);
  std::ostringstream os;
  os << "{";
  bool first = true;
  for (auto& kv : p.ms) {
    if (!first) os << ",";
    first = false;
    os << "\"" << kv.first << "\":{\"ms\":" << kv.second << ",\"n\":" << p.n[kv.first] << "}";
  }
  os << "}";
  p.json = os.str();
  return p.json.c_str();
}

extern "C" void vcw_destroy(vcw_engine* h) {
  if (!h) return;
  Engine* E = h->e;
  // cancel everything still live so every callback is delivered before the threads stop
  std::vector<uint64_t> ids;
  {
    std::lock_guard<std::mutex> g(E->mu);
    for (auto& kv : E->jobs) ids.push_back(kv.first);
  }
  for (uint64_t id : ids) vcw_cancel(h, id);
  for (;;) {
    {
      std::lock_guard<std::mutex> g(E->mu);
      if (E->jobs.empty()) break;
    }
    std::this_thread::sleep_for(std::chrono::milliseconds(2));
  }
  {
    std::lock_guard<std::mutex> g(E->mu);
    E->stop = true;
  }
  {
    std::lock_guard<std::mutex> g(E->dmu);
    E->stop = true;
  }
  E->cv.notify_all();
  E->dcv.notify_all();
  if (E->enc_thr.joinable()) E->enc_thr.join();
  if (E->dec_thr.joinable()) E->dec_thr.join();
  if (E->pipeline) delete E->dtp;
  delete E->etp;
  delete E;
  delete h;
}

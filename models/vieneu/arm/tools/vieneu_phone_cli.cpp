// vieneu-phone-cli: single-stream VieNeu-TTS v3 Turbo on a phone CPU, two arms in one binary.
//
//   --arm vendor : the vendor's own on-device path (onnx_runtime_lite.py @ 22dd2ef, OnnxV3LiteEngine.infer_stream)
//                  ported line by line to C++: ORT sessions vieneu_prefill / vieneu_decode_step /
//                  vieneu_acoustic_cached (onnx_update, fp32 + dyn-int8 acoustic), numpy heads -> fp32 GEMV
//                  (threaded like OpenBLAS sgemv), numpy sampler -> the same vendor_offline rule, streaming MOSS
//                  codec decode_step with the vendor lead-in/adaptive `_target()`.
//   --arm vc     : Multimodal.cpp VieNeu engine (vieneu_cpu.cpp, NEON kernels) on its own scheduler thread; the main
//                  thread runs the same MOSS decode_step ORT session on the frames as they arrive (LM and codec
//                  overlap), fixed block partition (lead-in L, then B frames).
// Both arms read identical precomputed inputs (prompt embeddings + speaker anchor from the vendor frontend on x86),
// no watermark, PCM kept in memory during the timed span. One JSON line per request on stdout.
#include <onnxruntime_cxx_api.h>
#include <sched.h>
#include <sys/resource.h>
#include <unistd.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <functional>
#include <map>
#include <random>
#include <memory>
#include <sstream>
#include <string>
#include <thread>
#include <vector>

#include "../../cpu/vieneu_cpu.h"
#if defined(__aarch64__)
#include "../../../../kernels/cpu/vieneu/vn_kernels_neon.h"
#else
#include "../../../../kernels/cpu/vieneu/vn_kernels.h"
#endif

// vn::Pool::pin_self is defined in vieneu_cpu.cpp (linked into this binary).

using clk = std::chrono::steady_clock;
static double ms_since(clk::time_point t0) { return std::chrono::duration<double, std::milli>(clk::now() - t0).count(); }

static constexpr int H = 768, NVQ = 16, AV = 1024, TV = 419, SGS = 5, EOS_SPEECH = 6, LBB = 12, SR = 48000;
static constexpr int LEADIN_VENDOR = 4;  // _STREAM_LEADIN_FRAMES

// ---------------- small utils ----------------
static std::vector<float> read_f32(const std::string& p, size_t expect = 0) {
  std::ifstream f(p, std::ios::binary | std::ios::ate);
  if (!f) { fprintf(stderr, "cannot open %s\n", p.c_str()); exit(2); }
  size_t n = (size_t)f.tellg() / 4;
  if (expect && n != expect) { fprintf(stderr, "%s: %zu floats, expected %zu\n", p.c_str(), n, expect); exit(2); }
  std::vector<float> v(n);
  f.seekg(0);
  f.read((char*)v.data(), (std::streamsize)n * 4);
  return v;
}
static std::vector<int> parse_list(const std::string& s) {
  std::vector<int> out;
  std::stringstream ss(s);
  std::string part;
  while (std::getline(ss, part, ',')) {
    if (part.empty()) continue;
    auto d = part.find('-');
    if (d != std::string::npos) {
      int a = atoi(part.substr(0, d).c_str()), b = atoi(part.substr(d + 1).c_str());
      for (int i = a; i <= b; ++i) out.push_back(i);
    } else out.push_back(atoi(part.c_str()));
  }
  return out;
}
static void pin_thread(const std::vector<int>& cpus) {
  if (cpus.empty()) return;
  cpu_set_t s;
  CPU_ZERO(&s);
  for (int c : cpus) CPU_SET(c, &s);
  sched_setaffinity(0, sizeof(s), &s);
}
static long status_kb(const char* key) {
  FILE* f = fopen("/proc/self/status", "r");
  if (!f) return -1;
  char line[256];
  long v = -1;
  size_t kl = strlen(key);
  while (fgets(line, sizeof line, f))
    if (!strncmp(line, key, kl)) { v = atol(line + kl); break; }
  fclose(f);
  return v;
}
static uint64_t fnv1a(const int32_t* p, size_t n, uint64_t h = 1469598103934665603ULL) {
  const unsigned char* b = (const unsigned char*)p;
  for (size_t i = 0; i < n * 4; ++i) { h ^= b[i]; h *= 1099511628211ULL; }
  return h;
}
static void write_wav(const std::string& path, const std::vector<float>& x) {
  FILE* f = fopen(path.c_str(), "wb");
  if (!f) return;
  uint32_t n = (uint32_t)x.size(), bytes = n * 2;
  auto w32 = [&](uint32_t v) { fwrite(&v, 4, 1, f); };
  auto w16 = [&](uint16_t v) { fwrite(&v, 2, 1, f); };
  fwrite("RIFF", 1, 4, f); w32(36 + bytes); fwrite("WAVEfmt ", 1, 8, f); w32(16); w16(1); w16(1); w32(SR);
  w32(SR * 2); w16(2); w16(16); fwrite("data", 1, 4, f); w32(bytes);
  std::vector<int16_t> s(n);
  for (uint32_t i = 0; i < n; ++i) {  // vendor/server pcm16: clip(x*32767) then astype(int16)
    float v = x[i] * 32767.0f;
    v = std::min(32767.0f, std::max(-32768.0f, v));
    s[i] = (int16_t)v;
  }
  fwrite(s.data(), 2, n, f);
  fclose(f);
}

// ---------------- sampler (vendor_offline rule = onnx_runtime_lite.py _sample + RepetitionHistory window 64) ----
static inline uint64_t rotl(uint64_t x, int k) { return (x << k) | (x >> (64 - k)); }
struct Rng {
  uint64_t s[4];
  explicit Rng(uint64_t seed) {
    for (int i = 0; i < 4; ++i) {
      seed += 0x9e3779b97f4a7c15ULL;
      uint64_t z = seed;
      z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
      z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
      s[i] = z ^ (z >> 31);
    }
  }
  uint64_t next() {
    uint64_t r = rotl(s[1] * 5, 7) * 9, t = s[1] << 17;
    s[2] ^= s[0]; s[3] ^= s[1]; s[1] ^= s[2]; s[0] ^= s[3]; s[2] ^= t; s[3] = rotl(s[3], 45);
    return r;
  }
  double uniform() { return (double)(next() >> 11) * (1.0 / 9007199254740992.0); }
};
struct RepHist {  // per codebook: last W codes; penalty applies to the set of codes present in the window
  int W;
  std::vector<int32_t> ring;
  std::vector<uint16_t> cnt;
  std::vector<int> pos, len;
  explicit RepHist(int w) : W(w), ring(NVQ * w), cnt(NVQ * AV), pos(NVQ), len(NVQ) {}
  void add(int ch, int code) {
    cnt[(size_t)ch * AV + code]++;
    if (len[ch] == W) cnt[(size_t)ch * AV + ring[(size_t)ch * W + pos[ch]]]--;
    else len[ch]++;
    ring[(size_t)ch * W + pos[ch]] = code;
    pos[ch] = (pos[ch] + 1) % W;
  }
};
static int sample_vendor(float* lg, const uint16_t* cnt, bool has_prev, float temperature, int top_k, float top_p,
                         float rep_pen, Rng& rng) {
  if (rep_pen != 1.0f && has_prev)
    for (int i = 0; i < AV; ++i)
      if (cnt[i]) lg[i] = lg[i] < 0 ? lg[i] * rep_pen : lg[i] / rep_pen;
  if (!(temperature > 0)) return (int)(std::max_element(lg, lg + AV) - lg);
  for (int i = 0; i < AV; ++i) lg[i] = lg[i] / temperature;
  int k = (top_k > 0 && top_k < AV) ? top_k : AV;
  int idx[AV];
  for (int i = 0; i < AV; ++i) idx[i] = i;
  std::partial_sort(idx, idx + k, idx + AV, [&](int a, int b) { return lg[a] > lg[b] || (lg[a] == lg[b] && a < b); });
  float mx = lg[idx[0]], p[AV], sum = 0;
  for (int i = 0; i < k; ++i) { p[i] = std::exp(lg[idx[i]] - mx); sum += p[i]; }
  for (int i = 0; i < k; ++i) p[i] = p[i] / sum;
  if (top_p < 1.0f) {
    float cum = 0, s2 = 0;
    for (int i = 0; i < k; ++i) {
      float c = cum + p[i];
      bool keep = (c - p[i]) < top_p;
      cum = c;
      p[i] = keep ? p[i] : 0.0f;
      s2 += p[i];
    }
    for (int i = 0; i < k; ++i) p[i] = p[i] / s2;
  }
  double cdf[AV], c = 0;
  for (int i = 0; i < k; ++i) { c += (double)p[i]; cdf[i] = c; }
  double u = rng.uniform() * cdf[k - 1];
  int j = 0;
  while (j < k - 1 && cdf[j] <= u) ++j;
  return idx[j];
}

// ---------------- options ----------------
struct Opt {
  std::string arm = "vc", assets = ".", fixtures = ".", out, label = "run";
  int n = 10, warmup = 1, threads = 4, spin = 0, codec_threads = 2, leadin = 4, block = 8, block2 = 0, profile = 0;
  int kbench = 0, greedy = 0, wav = 0, vendor_heads_threads = -1, bench = 0, max_frames = 0, seed_salt = 0, codec_dyn = 0;
  std::vector<int> cpus, codec_cpus;
};

// ---------------- fixtures ----------------
struct Fixture {
  std::string id;
  int T = 0, maxf = 0;
  uint64_t seed = 0;
  std::vector<float> prompt;  // [T][H]
};
static std::vector<Fixture> load_fixtures(const Opt& o, std::vector<float>& anchor) {
  anchor = read_f32(o.fixtures + "/anchor.f32", H);
  std::ifstream f(o.fixtures + "/fixtures.txt");
  if (!f) { fprintf(stderr, "no fixtures.txt\n"); exit(2); }
  std::vector<Fixture> v;
  std::string id;
  int T, maxf;
  unsigned long long seed;
  while (f >> id >> T >> maxf >> seed) {
    Fixture x;
    x.id = id; x.T = T; x.maxf = maxf; x.seed = seed;
    x.prompt = read_f32(o.fixtures + "/prompt_" + id + ".f32", (size_t)T * H);
    v.push_back(std::move(x));
  }
  return v;
}

// ---------------- ORT helpers ----------------
static Ort::Env& ort_env() {
  static Ort::Env env(ORT_LOGGING_LEVEL_WARNING, "vieneu-phone");
  return env;
}
static Ort::SessionOptions vendor_so(int threads, int spin) {
  Ort::SessionOptions so;  // OnnxV3LiteEngine.__init__ session options
  so.SetGraphOptimizationLevel(GraphOptimizationLevel::ORT_ENABLE_ALL);
  so.SetInterOpNumThreads(1);
  so.AddConfigEntry("session.intra_op.allow_spinning", spin ? "1" : "0");
  so.SetIntraOpNumThreads(threads);
  return so;
}
static Ort::MemoryInfo& cpu_mem() {
  static Ort::MemoryInfo mi = Ort::MemoryInfo::CreateCpu(OrtArenaAllocator, OrtMemTypeDefault);
  return mi;
}
template <class T>
static Ort::Value tensor(T* p, size_t n, std::vector<int64_t> shape) {
  return Ort::Value::CreateTensor<T>(cpu_mem(), p, n, shape.data(), shape.size());
}
struct NamedSession {
  std::unique_ptr<Ort::Session> s;
  std::vector<std::string> in, out;
  std::vector<const char*> inp, outp;
  void open(const std::string& path, Ort::SessionOptions& so) {
    s.reset(new Ort::Session(ort_env(), path.c_str(), so));
    Ort::AllocatorWithDefaultOptions al;
    for (size_t i = 0; i < s->GetInputCount(); ++i) in.push_back(s->GetInputNameAllocated(i, al).get());
    for (size_t i = 0; i < s->GetOutputCount(); ++i) out.push_back(s->GetOutputNameAllocated(i, al).get());
    for (auto& x : in) inp.push_back(x.c_str());
    for (auto& x : out) outp.push_back(x.c_str());
  }
  int in_idx(const std::string& n) const {
    for (size_t i = 0; i < in.size(); ++i)
      if (in[i] == n) return (int)i;
    fprintf(stderr, "no input %s\n", n.c_str()); exit(2);
  }
  int out_idx(const std::string& n) const {
    for (size_t i = 0; i < out.size(); ++i)
      if (out[i] == n) return (int)i;
    fprintf(stderr, "no output %s\n", n.c_str()); exit(2);
  }
  std::vector<Ort::Value> run(std::vector<Ort::Value>& inputs) {
    return s->Run(Ort::RunOptions{nullptr}, inp.data(), inputs.data(), inputs.size(), outp.data(), outp.size());
  }
};

// ---------------- MOSS-Nano streaming codec (vendor _stream_new_state / _stream_decode) ----------------
struct CodecSpec {
  struct E { std::string in, out; int is_f32; int init; std::vector<int64_t> shape; };
  std::vector<E> e;  // state tensors
};
static CodecSpec load_codec_spec(const std::string& p) {
  CodecSpec cs;
  std::ifstream f(p);
  std::string line;
  while (std::getline(f, line)) {
    std::stringstream ss(line);
    CodecSpec::E e;
    std::string dt;
    if (!(ss >> e.in >> e.out >> dt >> e.init)) continue;
    e.is_f32 = dt == "f32";
    int64_t d;
    while (ss >> d) e.shape.push_back(d);
    cs.e.push_back(e);
  }
  return cs;
}
struct Codec {
  NamedSession ns;
  CodecSpec spec;
  std::vector<int> st_in, st_out;  // per spec entry: input index / output index
  int in_codes, in_lens, out_audio, out_lens;
  double t_ms = 0;
  int calls = 0;
  bool dyn = false;  // growing attention caches (codec_dyn.py graph): start empty, no work on empty slots
  void open(const Opt& o, int threads, int spin, bool dyn_caches = false) {
    Ort::SessionOptions so = vendor_so(threads, spin);
    dyn = dyn_caches;
    ns.open(o.assets + (dyn ? "/codec/moss_audio_tokenizer_decode_step_dyn.onnx"
                            : "/codec/moss_audio_tokenizer_decode_step.onnx"), so);
    spec = load_codec_spec(o.assets + "/codec_spec.txt");
    for (auto& e : spec.e) { st_in.push_back(ns.in_idx(e.in)); st_out.push_back(ns.out_idx(e.out)); }
    in_codes = ns.in_idx("audio_codes"); in_lens = ns.in_idx("audio_code_lengths");
    out_audio = ns.out_idx("audio"); out_lens = ns.out_idx("audio_lengths");
  }
  struct State {
    std::vector<Ort::Value> v;              // current state values (owned)
    std::vector<std::vector<int32_t>> i32;  // initial buffers
    std::vector<std::vector<float>> f32;
  };
  void new_state(State& s) {
    s.v.clear(); s.i32.assign(spec.e.size(), {}); s.f32.assign(spec.e.size(), {});
    for (size_t i = 0; i < spec.e.size(); ++i) {
      auto e = spec.e[i];
      if (dyn) {  // keys/values [1,H,ctx,D] and positions [1,ctx] start with 0 slots
        if (e.is_f32 && e.shape.size() == 4) e.shape[2] = 0;
        else if (!e.is_f32 && e.init == -1 && e.shape.size() == 2) e.shape[1] = 0;
      }
      size_t n = 1;
      for (auto d : e.shape) n *= (size_t)d;
      if (e.is_f32) { s.f32[i].assign(std::max<size_t>(n, 1), (float)e.init); s.v.push_back(tensor<float>(s.f32[i].data(), n, e.shape)); }
      else { s.i32[i].assign(std::max<size_t>(n, 1), e.init); s.v.push_back(tensor<int32_t>(s.i32[i].data(), n, e.shape)); }
    }
  }
  // decode K frames (K x 16 codes) -> appends mono float audio (mean of 2 channels, cut to audio_lengths)
  void decode(const int32_t* codes, int K, State& s, std::vector<float>& audio) {
    auto t0 = clk::now();
    std::vector<int32_t> c(codes, codes + (size_t)K * NVQ);
    int32_t len = K;
    std::vector<Ort::Value> in(ns.in.size());
    in[in_codes] = tensor<int32_t>(c.data(), c.size(), {1, K, NVQ});
    in[in_lens] = tensor<int32_t>(&len, 1, {1});
    for (size_t i = 0; i < spec.e.size(); ++i) in[st_in[i]] = std::move(s.v[i]);
    auto out = ns.run(in);
    for (size_t i = 0; i < spec.e.size(); ++i) s.v[i] = std::move(out[st_out[i]]);
    auto info = out[out_audio].GetTensorTypeAndShapeInfo();
    auto shp = info.GetShape();  // [1, 2, N]
    const float* a = out[out_audio].GetTensorData<float>();
    int64_t N = shp[2];
    auto lt = out[out_lens].GetTensorTypeAndShapeInfo().GetElementType();
    int64_t L = lt == ONNX_TENSOR_ELEMENT_DATA_TYPE_INT64 ? out[out_lens].GetTensorData<int64_t>()[0]
                                                          : (int64_t)out[out_lens].GetTensorData<int32_t>()[0];
    int64_t n = std::min<int64_t>(N, L);
    size_t base = audio.size();
    audio.resize(base + (size_t)n);
    for (int64_t i = 0; i < n; ++i) audio[base + i] = (a[i] + a[N + i]) / 2.0f;
    t_ms += ms_since(t0);
    calls++;
  }
};

// Samples every core's scaling_cur_freq while timed requests run (attribution: real clocks under load).
struct FreqSampler {
  int ncpu = 0;
  std::vector<double> sum;
  std::vector<long> maxcfg;
  long n = 0;
  std::atomic<bool> on{false}, stop{false};
  std::thread th;
  static long rd(const char* fmt, int c) {
    char p[128];
    snprintf(p, sizeof p, fmt, c);
    FILE* f = fopen(p, "r");
    if (!f) return -1;
    long v = -1;
    if (fscanf(f, "%ld", &v) != 1) v = -1;
    fclose(f);
    return v;
  }
  void start() {
    while (ncpu < 64 && rd("/sys/devices/system/cpu/cpu%d/cpufreq/scaling_cur_freq", ncpu) >= 0) ncpu++;
    sum.assign(ncpu, 0);
    for (int c = 0; c < ncpu; ++c) maxcfg.push_back(rd("/sys/devices/system/cpu/cpu%d/cpufreq/scaling_max_freq", c));
    th = std::thread([this] {
      while (!stop) {
        if (on) {
          for (int c = 0; c < ncpu; ++c) sum[c] += rd("/sys/devices/system/cpu/cpu%d/cpufreq/scaling_cur_freq", c);
          n++;
        }
        std::this_thread::sleep_for(std::chrono::milliseconds(20));
      }
    });
  }
  void finish() { stop = true; if (th.joinable()) th.join(); }
};

struct Result {
  double prefill_ms = 0, ttfa_ms = -1, total_ms = 0, audio_s = 0;
  int frames = 0, chunks = 0;
  uint64_t codes_hash = 0;
  std::map<std::string, double> prof;
  std::vector<float> audio;
  std::vector<int32_t> codes;
  std::vector<std::pair<double, size_t>> tl;  // (ms since request start, cumulative samples) per emitted chunk
};
// Playback simulation, prebuffer 0 (as the board's audio_load): playback starts at the first chunk; a chunk that
// arrives after the buffered audio ran out is an underrun, and its gap is stall time.
static void underruns(const Result& r, int& n_under, double& stall_ms) {
  n_under = 0; stall_ms = 0;
  if (r.tl.empty()) return;
  double play_end = r.tl[0].first + r.tl[0].second * 1000.0 / SR;
  for (size_t i = 1; i < r.tl.size(); ++i) {
    double add = (double)(r.tl[i].second - r.tl[i - 1].second) * 1000.0 / SR;
    if (r.tl[i].first > play_end) { n_under++; stall_ms += r.tl[i].first - play_end; play_end = r.tl[i].first + add; }
    else play_end += add;
  }
}

// ======================= vendor arm =======================
struct VendorArm {
  NamedSession pre, dec, ac;
  std::vector<float> text_emb, audio_emb;  // [419][768], [16][1024][768] fp32 (vieneu_v3_heads.npz)
  Codec codec;
  std::unique_ptr<vn::Pool> heads_pool;
  std::map<std::string, double> prof;
  const Opt& o;
  explicit VendorArm(const Opt& opt) : o(opt) {}
  void load() {
    Ort::SessionOptions so = vendor_so(o.threads, o.spin);
    std::string d = o.assets + "/onnx_update/";
    pre.open(d + "vieneu_prefill.onnx", so);
    dec.open(d + "vieneu_decode_step.onnx", so);
    ac.open(d + "vieneu_acoustic_cached.onnx", so);
    codec.open(o, o.threads, o.spin);  // vendor: every session shares the same options
    text_emb = read_f32(o.assets + "/heads_text.f32", (size_t)TV * H);
    audio_emb = read_f32(o.assets + "/heads_audio.f32", (size_t)NVQ * AV * H);
    int ht = o.vendor_heads_threads >= 0 ? o.vendor_heads_threads : o.threads;
    heads_pool.reset(new vn::Pool(std::vector<int>(std::max(1, ht), -1)));
  }
  // numpy `vec @ E.T` (E: [N][768] row-major) -> out[N]; threaded over rows like OpenBLAS sgemv.
  void gemv_rows(const float* E, int N, const float* vec, float* out) {
    heads_pool->run([&](int t, int nt) {
      int a, b;
      vn::split(N, nt, t, a, b);
      for (int n = a; n < b; ++n) {
        const float* e = E + (size_t)n * H;
        float s0 = 0, s1 = 0, s2 = 0, s3 = 0, s4 = 0, s5 = 0, s6 = 0, s7 = 0;
        for (int k = 0; k < H; k += 8) {
          s0 += vec[k] * e[k]; s1 += vec[k + 1] * e[k + 1]; s2 += vec[k + 2] * e[k + 2]; s3 += vec[k + 3] * e[k + 3];
          s4 += vec[k + 4] * e[k + 4]; s5 += vec[k + 5] * e[k + 5]; s6 += vec[k + 6] * e[k + 6]; s7 += vec[k + 7] * e[k + 7];
        }
        out[n] = ((s0 + s1) + (s2 + s3)) + ((s4 + s5) + (s6 + s7));
      }
    });
  }
  void slot_embed(const int32_t* codes, const float* anchor, float* x) {  // _embed_rows of one generated slot
    const float* te = text_emb.data() + (size_t)SGS * H;
    for (int c = 0; c < H; ++c) x[c] = te[c];
    for (int ch = 0; ch < NVQ; ++ch) {
      const float* e = audio_emb.data() + ((size_t)ch * AV + codes[ch]) * H;
      for (int c = 0; c < H; ++c) x[c] = x[c] + e[c];
    }
    if (anchor)
      for (int c = 0; c < H; ++c) x[c] = x[c] + anchor[c];
  }
  void P(const char* k, clk::time_point t0) {
    if (o.profile) prof[k] += ms_since(t0);
  }
  // _acoustic_frame
  bool acoustic_frame(const float* h, RepHist& hist, Rng& rng, int32_t* codes) {
    float tok[2 * H];
    memcpy(tok, h, H * 4);
    memcpy(tok + H, text_emb.data() + (size_t)SGS * H, H * 4);
    int64_t pos2[2] = {0, 1};
    std::vector<float> empty;
    std::vector<Ort::Value> in(ac.in.size());
    in[ac.in_idx("token_emb")] = tensor<float>(tok, 2 * H, {1, 2, H});
    in[ac.in_idx("position_ids")] = tensor<int64_t>(pos2, 2, {1, 2});
    float dummy = 0;
    in[ac.in_idx("past_k_0")] = tensor<float>(&dummy, 0, {1, 8, 0, 96});
    in[ac.in_idx("past_v_0")] = tensor<float>(&dummy, 0, {1, 8, 0, 96});
    auto t0 = clk::now();
    auto out = ac.run(in);
    P("ort_ac", t0);
    const float* hid = out[0].GetTensorData<float>();
    float slot0[H];
    memcpy(slot0, hid, H * 4);
    float lg[AV];
    auto samp = [&](int ch, const float* vec) {
      auto t1 = clk::now();
      gemv_rows(audio_emb.data() + (size_t)ch * AV * H, AV, vec, lg);
      P("heads", t1);
      t1 = clk::now();
      // greedy = the vendor's temperature 0 path: repetition penalty, then argmax (history still updated)
      int code = sample_vendor(lg, hist.cnt.data() + (size_t)ch * AV, hist.len[ch] > 0, o.greedy ? 0.0f : 0.8f, 25,
                               0.95f, 1.2f, rng);
      hist.add(ch, code);
      P("sample", t1);
      return code;
    };
    codes[0] = samp(0, hid + H);
    Ort::Value pk = std::move(out[1]), pv = std::move(out[2]);
    float emb[H];
    for (int ch = 1; ch < NVQ; ++ch) {
      memcpy(emb, audio_emb.data() + ((size_t)(ch - 1) * AV + codes[ch - 1]) * H, H * 4);
      int64_t p1 = ch + 1;
      std::vector<Ort::Value> in2(ac.in.size());
      in2[ac.in_idx("token_emb")] = tensor<float>(emb, H, {1, 1, H});
      in2[ac.in_idx("position_ids")] = tensor<int64_t>(&p1, 1, {1, 1});
      in2[ac.in_idx("past_k_0")] = std::move(pk);
      in2[ac.in_idx("past_v_0")] = std::move(pv);
      auto t2 = clk::now();
      auto o2 = ac.run(in2);
      P("ort_ac", t2);
      codes[ch] = samp(ch, o2[0].GetTensorData<float>());
      pk = std::move(o2[1]);
      pv = std::move(o2[2]);
    }
    auto t3 = clk::now();
    float tl[TV];
    gemv_rows(text_emb.data(), TV, slot0, tl);
    P("heads", t3);
    return (int)(std::max_element(tl, tl + TV) - tl) == EOS_SPEECH;
  }
  // infer_stream
  Result run(const Fixture& fx, const float* anchor) {
    Result r;
    prof.clear();
    codec.t_ms = 0; codec.calls = 0;
    Rng rng(fx.seed ^ (uint64_t)o.seed_salt);
    RepHist hist(64);
    int maxf = o.max_frames > 0 ? std::min(o.max_frames, fx.maxf) : fx.maxf;
    auto t0 = clk::now();
    std::vector<float> pe(fx.prompt);  // (1,T,H)
    std::vector<Ort::Value> in(pre.in.size());
    in[0] = tensor<float>(pe.data(), pe.size(), {1, fx.T, H});
    auto out = pre.run(in);
    std::vector<Ort::Value> past(2 * LBB);
    for (int i = 0; i < 2 * LBB; ++i) past[i] = std::move(out[1 + i]);
    float h[H];
    memcpy(h, out[0].GetTensorData<float>() + (size_t)(fx.T - 1) * H, H * 4);
    r.prefill_ms = ms_since(t0);
    Codec::State st;
    codec.new_state(st);
    std::vector<int32_t> buffer, all;
    double t_first = -1;
    size_t emitted = 0;
    auto target = [&]() -> int {
      const int cap = 25;  // chunk_frames default
      if (t_first < 0) return std::min(cap, LEADIN_VENDOR);
      double lead = (double)emitted / SR - (ms_since(t0) - t_first) / 1000.0;
      if (lead < 0.20) return std::min(cap, LEADIN_VENDOR);
      if (lead < 0.55) return std::min(cap, 6);
      if (lead < 1.10) return std::min(cap, 8);
      return cap;
    };
    int32_t codes[NVQ];
    float se[H];
    int pos_ix = dec.in_idx("position_ids"), emb_ix = dec.in_idx("inputs_embeds");
    std::vector<int> pk_ix(LBB), pv_ix(LBB);
    for (int i = 0; i < LBB; ++i) {
      pk_ix[i] = dec.in_idx("past_k_" + std::to_string(i));
      pv_ix[i] = dec.in_idx("past_v_" + std::to_string(i));
    }
    for (int t = 0; t < maxf; ++t) {
      bool eos = acoustic_frame(h, hist, rng, codes);
      buffer.insert(buffer.end(), codes, codes + NVQ);
      all.insert(all.end(), codes, codes + NVQ);
      r.frames++;
      if (!eos) {
        slot_embed(codes, anchor, se);
        int64_t p = fx.T + t;
        std::vector<Ort::Value> din(dec.in.size());
        din[emb_ix] = tensor<float>(se, H, {1, 1, H});
        din[pos_ix] = tensor<int64_t>(&p, 1, {1, 1});
        for (int i = 0; i < LBB; ++i) { din[pk_ix[i]] = std::move(past[i]); din[pv_ix[i]] = std::move(past[LBB + i]); }
        auto t1 = clk::now();
        auto dout = dec.run(din);
        P("ort_dec", t1);
        memcpy(h, dout[0].GetTensorData<float>(), H * 4);
        for (int i = 0; i < 2 * LBB; ++i) past[i] = std::move(dout[1 + i]);
      }
      if ((int)(buffer.size() / NVQ) >= target() || eos) {
        size_t before = r.audio.size();
        codec.decode(buffer.data(), (int)(buffer.size() / NVQ), st, r.audio);
        buffer.clear();
        if (r.audio.size() > before) {
          r.tl.push_back({ms_since(t0), r.audio.size()});
          if (t_first < 0) { t_first = r.tl.back().first; r.ttfa_ms = t_first; }
          emitted = r.audio.size();
          r.chunks++;
        }
      }
      if (eos) break;
    }
    if (!buffer.empty()) {
      codec.decode(buffer.data(), (int)(buffer.size() / NVQ), st, r.audio);
      r.tl.push_back({ms_since(t0), r.audio.size()});
      r.chunks++;
      if (r.ttfa_ms < 0) r.ttfa_ms = ms_since(t0);
    }
    r.total_ms = ms_since(t0);
    r.audio_s = (double)r.audio.size() / SR;
    r.codes_hash = fnv1a(all.data(), all.size());
    r.codes = all;
    r.prof = prof;
    r.prof["codec"] = codec.t_ms;
    r.prof["codec_calls"] = codec.calls;
    return r;
  }
};

// ======================= Multimodal.cpp arm =======================
struct VcArm {
  vcvn_engine* eng = nullptr;
  Codec codec;
  const Opt& o;
  explicit VcArm(const Opt& opt) : o(opt) {}
  void load() {
    pin_thread(o.codec_cpus);  // codec ORT pool threads inherit this mask (created below on this thread)
    codec.open(o, o.codec_threads, o.spin, o.codec_dyn != 0);
    std::vector<int> cpus = o.cpus;
    if (cpus.empty()) cpus.assign(std::max(1, o.threads), -1);
    eng = vcvn_create((o.assets + "/vieneu.vcpk").c_str(), cpus.data(), (int)cpus.size(), 1, 1024);
    if (!eng) { fprintf(stderr, "vcvn_create: %s\n", vcvn_last_error()); exit(3); }
  }
  Result run(const Fixture& fx, const float* anchor) {
    Result r;
    codec.t_ms = 0; codec.calls = 0;
    double st0[8], st1[8], ph0[64], ph1[64];
    vcvn_stats(eng, st0);
    vcvn_phase_stats(eng, ph0);
    int maxf = o.max_frames > 0 ? std::min(o.max_frames, fx.maxf) : fx.maxf;
    auto t0 = clk::now();
    int64_t id = vcvn_submit(eng, fx.prompt.data(), fx.T, anchor, o.greedy ? 0.0f : 0.8f, 25, 0.95f, 1.2f, 64, maxf,
                             fx.seed ^ (uint64_t)o.seed_salt);
    if (id <= 0) { fprintf(stderr, "submit failed %lld\n", (long long)id); exit(4); }
    Codec::State st;
    codec.new_state(st);
    std::vector<int32_t> buf, all, tmp(300 * NVQ);
    // fixed partition (a function of the frame index only): lead-in L, then block2 (ramp), then B-frame blocks
    int target = o.leadin, done = 0, nchunk = 0;
    double wait_ms = 0;
    while (true) {
      auto tw = clk::now();
      int n = vcvn_poll(eng, id, tmp.data(), 300, &done, 1000);
      wait_ms += ms_since(tw);
      if (n < 0) { fprintf(stderr, "poll failed\n"); exit(4); }
      buf.insert(buf.end(), tmp.begin(), tmp.begin() + (size_t)n * NVQ);
      all.insert(all.end(), tmp.begin(), tmp.begin() + (size_t)n * NVQ);
      while ((int)(buf.size() / NVQ) >= target || (done && !buf.empty())) {
        int K = std::min<int>(target, (int)(buf.size() / NVQ));
        codec.decode(buf.data(), K, st, r.audio);
        buf.erase(buf.begin(), buf.begin() + (size_t)K * NVQ);
        r.chunks++;
        r.tl.push_back({ms_since(t0), r.audio.size()});
        if (r.ttfa_ms < 0) r.ttfa_ms = r.tl.back().first;
        target = (++nchunk == 1 && o.block2 > 0) ? o.block2 : o.block;
      }
      if (done) break;
    }
    r.total_ms = ms_since(t0);
    vcvn_release(eng, id);
    vcvn_stats(eng, st1);
    r.prefill_ms = (st1[0] - st0[0]) * 1000.0;
    r.frames = (int)(all.size() / NVQ);
    r.audio_s = (double)r.audio.size() / SR;
    r.codes_hash = fnv1a(all.data(), all.size());
    r.codes = all;
    r.prof["codec"] = codec.t_ms;
    r.prof["codec_calls"] = codec.calls;
    r.prof["main_wait"] = wait_ms;
    r.prof["lm_backbone"] = (st1[1] - st0[1]) * 1000.0;
    r.prof["lm_acoustic"] = (st1[2] - st0[2]) * 1000.0;
    if (o.profile) {
      vcvn_phase_stats(eng, ph1);
      static const char* names[32] = {"bb_norm1", "bb_qkv", "bb_rope", "bb_attn", "bb_o", "bb_norm2", "bb_gu", "bb_down",
                                      "p8", "p9", "ac_norm_q", "ac_qkv", "ac_attn", "ac_q_o", "ac_o", "ac_norm2_q",
                                      "ac_gu", "ac_q_down", "ac_down", "heads", "text_head", "sample"};
      for (int i = 0; i < 22; ++i)
        if (ph1[i] - ph0[i] > 0) r.prof[std::string("ph_") + names[i]] = (ph1[i] - ph0[i]) * 1000.0;
    }
    return r;
  }
};

static void emit(const Opt& o, const Fixture& fx, const Result& r, bool timed) {
  int nu; double stall;
  underruns(r, nu, stall);
  printf("{\"kind\":\"request\",\"arm\":\"%s\",\"label\":\"%s\",\"fixture\":\"%s\",\"timed\":%d,\"T\":%d,"
         "\"prefill_ms\":%.3f,\"ttfa_ms\":%.3f,\"total_ms\":%.3f,\"audio_s\":%.5f,\"rtf\":%.5f,\"frames\":%d,"
         "\"chunks\":%d,\"codes_fnv\":\"%016llx\",\"underruns\":%d,\"stall_ms\":%.2f",
         o.arm.c_str(), o.label.c_str(), fx.id.c_str(), timed ? 1 : 0, fx.T, r.prefill_ms, r.ttfa_ms, r.total_ms,
         r.audio_s, r.audio_s > 0 ? r.total_ms / 1000.0 / r.audio_s : -1.0, r.frames, r.chunks,
         (unsigned long long)r.codes_hash, nu, stall);
  printf(",\"chunk_ms\":[");
  for (size_t i = 0; i < r.tl.size(); ++i) printf("%s%.1f", i ? "," : "", r.tl[i].first);
  printf("]");
  if (!r.prof.empty()) {
    printf(",\"prof\":{");
    bool first = true;
    for (auto& kv : r.prof) { printf("%s\"%s\":%.3f", first ? "" : ",", kv.first.c_str(), kv.second); first = false; }
    printf("}");
  }
  printf("}\n");
  fflush(stdout);
}

int main(int argc, char** argv) {
  Opt o;
  for (int i = 1; i < argc; ++i) {
    std::string a = argv[i];
    auto nx = [&]() -> std::string { if (i + 1 >= argc) { fprintf(stderr, "missing value for %s\n", a.c_str()); exit(2); } return argv[++i]; };
    if (a == "--arm") o.arm = nx();
    else if (a == "--assets") o.assets = nx();
    else if (a == "--fixtures") o.fixtures = nx();
    else if (a == "--out") o.out = nx();
    else if (a == "--label") o.label = nx();
    else if (a == "--n") o.n = atoi(nx().c_str());
    else if (a == "--warmup") o.warmup = atoi(nx().c_str());
    else if (a == "--threads") o.threads = atoi(nx().c_str());
    else if (a == "--spin") o.spin = atoi(nx().c_str());
    else if (a == "--codec-threads") o.codec_threads = atoi(nx().c_str());
    else if (a == "--leadin") o.leadin = atoi(nx().c_str());
    else if (a == "--block") o.block = atoi(nx().c_str());
    else if (a == "--block2") o.block2 = atoi(nx().c_str());
    else if (a == "--profile") o.profile = atoi(nx().c_str());
    else if (a == "--greedy") o.greedy = atoi(nx().c_str());
    else if (a == "--wav") o.wav = atoi(nx().c_str());
    else if (a == "--cpus") o.cpus = parse_list(nx());
    else if (a == "--codec-cpus") o.codec_cpus = parse_list(nx());
    else if (a == "--heads-threads") o.vendor_heads_threads = atoi(nx().c_str());
    else if (a == "--bench") o.bench = atoi(nx().c_str());
    else if (a == "--max-frames") o.max_frames = atoi(nx().c_str());
    else if (a == "--seed-salt") o.seed_salt = atoi(nx().c_str());
    else if (a == "--dec-threads") setenv("VCVN_DEC_THREADS", nx().c_str(), 1);
    else if (a == "--codec-dyn") o.codec_dyn = atoi(nx().c_str());
    else if (a == "--kbench") o.kbench = atoi(nx().c_str());
    else if (a == "--pf-pack") setenv("VCVN_PF_PACK", nx().c_str(), 1);
    else if (a == "--pf-dyn") setenv("VCVN_PF_DYN", nx().c_str(), 1);
    else if (a == "--pf-widen") setenv("VCVN_PF_WIDEN", nx().c_str(), 1);
    else if (a == "--spin-us") setenv("VCVN_SPIN_US", nx().c_str(), 1);
    else { fprintf(stderr, "unknown arg %s\n", a.c_str()); return 2; }
  }
  if (o.profile && o.arm == "vc") setenv("VCVN_PROFILE", "1", 1);
  if (o.kbench) {  // single-thread GEMM/GEMV kernel bench on the first --cpus core (attribution only)
    if (!o.cpus.empty()) pin_thread({o.cpus[0]});
    struct Shp { int M, K, N; const char* name; };
    const Shp shp[] = {{180, 768, 1280, "qkv"}, {180, 768, 6144, "gate_up"}, {180, 3072, 768, "down"}, {1, 768, 6144, "gemv_gu"}};
    std::mt19937 rng(7);
    for (const auto& sh : shp) {
      const int P = sh.N / 16;
      std::vector<uint16_t> W((size_t)P * sh.K * 16);
      for (auto& w : W) w = (uint16_t)(0x3c00 + (rng() & 0x3ff));  // bf16 values around 0.008..0.016
      std::vector<float> Wf(W.size()), A((size_t)sh.M * sh.K), C((size_t)sh.M * sh.N), Ap((size_t)((sh.M + 5) / 6) * sh.K * 8);
      for (size_t i = 0; i < W.size(); ++i) { uint32_t u = (uint32_t)W[i] << 16; memcpy(&Wf[i], &u, 4); }
      for (auto& a : A) a = (float)(rng() % 1000) / 1000.0f;
      std::vector<float> wsc((size_t)sh.K * 16);
      for (int var = 0; var < 4; ++var) {
        double best = 1e30;
        for (int it = 0; it < 5; ++it) {
          auto t0 = clk::now();
          if (var == 0) vn::gemm_bf16_panels(A.data(), sh.K, sh.M, W.data(), sh.K, 0, P, C.data(), sh.N);
          else if (var == 1) vn::gemm_f32_panels(A.data(), sh.K, sh.M, Wf.data(), sh.K, 0, P, C.data(), sh.N);
#if defined(__aarch64__)
          else if (var == 2) vn::gemm_bf16_panels_pk(A.data(), sh.K, sh.M, W.data(), sh.K, 0, P, C.data(), sh.N, Ap.data());
          else {
            const int nb = (sh.M + 5) / 6;
            for (int b = 0; b < nb; ++b)
              vn::pack_a6(A.data() + (size_t)b * 6 * sh.K, sh.K, std::min(6, sh.M - 6 * b), sh.K, Ap.data() + (size_t)b * sh.K * 8);
            vn::gemm_f32w_prepacked(Ap.data(), sh.M, W.data(), sh.K, 0, P, C.data(), sh.N, wsc.data());
          }
#else
          else continue;
#endif
          best = std::min(best, ms_since(t0));
        }
        double gf = 2.0 * sh.M * sh.K * sh.N / (best * 1e6);
        double gbs = (double)sh.K * sh.N * (var == 1 ? 4 : 2) / (best * 1e6);
        printf("{\"kind\":\"kbench\",\"label\":\"%s\",\"cpu\":%d,\"shape\":\"%s\",\"M\":%d,\"K\":%d,\"N\":%d,"
               "\"variant\":\"%s\",\"ms\":%.3f,\"gflops\":%.1f,\"weight_GBps\":%.1f}\n",
               o.label.c_str(), o.cpus.empty() ? -1 : o.cpus[0], sh.name, sh.M, sh.K, sh.N,
               var == 0 ? "bf16_bcast" : var == 1 ? "f32_bcast" : var == 2 ? "bf16_packedA" : "f32w_packedA", best, gf, gbs);
        fflush(stdout);
      }
    }
    return 0;
  }
  auto t_load = clk::now();
  std::vector<float> anchor;
  auto fx = load_fixtures(o, anchor);
  if (fx.empty()) { fprintf(stderr, "no fixtures\n"); return 2; }
  std::unique_ptr<VendorArm> va;
  std::unique_ptr<VcArm> vc;
  if (o.arm == "vendor") { va.reset(new VendorArm(o)); va->load(); }
  else if (o.arm == "vc") { vc.reset(new VcArm(o)); vc->load(); }
  else { fprintf(stderr, "bad arm\n"); return 2; }
  double load_ms = ms_since(t_load);
  printf("{\"kind\":\"load\",\"arm\":\"%s\",\"label\":\"%s\",\"load_ms\":%.1f,\"threads\":%d,\"codec_threads\":%d,"
         "\"spin\":%d,\"leadin\":%d,\"block2\":%d,\"block\":%d,\"codec_dyn\":%d,\"VmHWM_kB\":%ld,\"VmRSS_kB\":%ld}\n",
         o.arm.c_str(), o.label.c_str(), load_ms, o.threads, o.codec_threads, o.spin, o.leadin, o.block2, o.block, o.codec_dyn,
         status_kb("VmHWM:"), status_kb("VmRSS:"));
  fflush(stdout);
  if (o.bench && vc) {  // synthetic LM timing: backbone step, acoustic tick (16 steps + heads), prefill of `bench` tokens
    double b3[3];
    for (int rep = 0; rep < 3; ++rep) {
      vcvn_bench(vc->eng, 1, o.bench, 20, b3);
      printf("{\"kind\":\"bench\",\"label\":\"%s\",\"threads\":%d,\"pos\":%d,\"backbone_ms\":%.3f,\"acoustic_ms\":%.3f,"
             "\"prefill_ms\":%.3f}\n", o.label.c_str(), o.threads, o.bench, b3[0], b3[1], b3[2]);
      fflush(stdout);
    }
  }
  auto run1 = [&](const Fixture& f) { return va ? va->run(f, anchor.data()) : vc->run(f, anchor.data()); };
  for (int w = 0; w < o.warmup; ++w) {  // warmup fixtures come from the END of the list (timed ones from the start)
    const Fixture& f = fx[fx.size() - 1 - (w % fx.size())];
    Result r = run1(f);
    emit(o, f, r, false);
  }
  int n = std::min<int>(o.n, (int)fx.size());
  double sum_total = 0, sum_audio = 0;
  FreqSampler fs;
  fs.start();
  fs.on = true;
  for (int i = 0; i < n; ++i) {
    Result r = run1(fx[i]);
    emit(o, fx[i], r, true);
    sum_total += r.total_ms / 1000.0;
    sum_audio += r.audio_s;
    if (o.wav && !o.out.empty()) {
      write_wav(o.out + "/" + o.label + "_" + fx[i].id + ".wav", r.audio);
      if (FILE* cf = fopen((o.out + "/" + o.label + "_" + fx[i].id + ".codes").c_str(), "wb")) {
        fwrite(r.codes.data(), 4, r.codes.size(), cf);
        fclose(cf);
      }
      if (o.wav > 1)
        if (FILE* pf = fopen((o.out + "/" + o.label + "_" + fx[i].id + ".f32").c_str(), "wb")) {
          fwrite(r.audio.data(), 4, r.audio.size(), pf);
          fclose(pf);
        }
    }
  }
  fs.on = false;
  fs.finish();
  std::string mhz = "[", mx = "[";
  for (int c = 0; c < fs.ncpu; ++c) {
    char b[32];
    snprintf(b, sizeof b, "%s%.0f", c ? "," : "", fs.n ? fs.sum[c] / fs.n / 1000.0 : -1.0);
    mhz += b;
    snprintf(b, sizeof b, "%s%ld", c ? "," : "", fs.maxcfg[c] / 1000);
    mx += b;
  }
  mhz += "]"; mx += "]";
  struct rusage ru;
  getrusage(RUSAGE_SELF, &ru);
  printf("{\"kind\":\"summary\",\"arm\":\"%s\",\"label\":\"%s\",\"n\":%d,\"sum_total_s\":%.4f,\"sum_audio_s\":%.4f,"
         "\"rtf_pooled\":%.5f,\"VmHWM_kB\":%ld,\"maxrss_kB\":%ld,\"utime_s\":%.3f,\"stime_s\":%.3f,"
         "\"mhz_mean\":%s,\"mhz_maxcfg\":%s,\"freq_samples\":%ld}\n",
         o.arm.c_str(), o.label.c_str(), n, sum_total, sum_audio, sum_audio > 0 ? sum_total / sum_audio : -1.0,
         status_kb("VmHWM:"), ru.ru_maxrss, ru.ru_utime.tv_sec + ru.ru_utime.tv_usec / 1e6,
         ru.ru_stime.tv_sec + ru.ru_stime.tv_usec / 1e6, mhz.c_str(), mx.c_str(), fs.n);
  fflush(stdout);
  if (vc) vcvn_destroy(vc->eng);
  return 0;
}

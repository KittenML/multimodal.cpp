// models/vieneu/arm/vieneu_arm.cc: the arm64 backend of the "vieneu-v3-turbo" plugin, lanes.json
// backend "vcn-arm64", loader vc::vieneu::load_arm. Single-stream latency mode for phones (Android) and aarch64 Linux.
//
// Per request: prompt assembly in C++ (vn_prompt: phoneme tokenizer, vendor _build_rows/_embed_rows with the voice's
// reference codes and speaker anchor, vendor frame cap) -> the VieNeu LM engine (models/vieneu/cpu/vieneu_cpu.cpp,
// NEON kernels: bf16-exact backbone, exact SDOT dyn-int8 acoustic, vendor_offline sampler) on its own scheduler
// thread and pinned pool -> this instance's worker thread runs the MOSS codec on the frames AS THEY ARRIVE (LM and
// codec overlap on different cores) and publishes AUDIO events. The codec block partition is a function of the frame
// index only (options "partition", default per device class), so output bytes never depend on timing.
//
// Inputs: mm_tts_params.text (UTF-8). Until the native frontend (SEA-G2P) lands in this backend, the caller passes
// the vendor frontend's phonemes for that text in control_json {"phonemes": "..."}; the text still seeds the
// sampler, so outputs are reproducible per (text, seed). Without phonemes the request fails with MM_ERR_UNSUPPORTED.
//
// Pack (mm_model_desc.pack, a directory; tools/make_pack.py): vieneu.vcpk, tokenizer.json, config.json,
// voices/index.json + voices/<id>.anchor.f32 [768] + voices/<id>.codes.i32 [n][16], codec_spec.txt,
// codec/moss_audio_tokenizer_decode_step_dyn.onnx + codec/moss_audio_tokenizer_decode_shared.data.
#include <fcntl.h>
#include <sched.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>
#if defined(__aarch64__) && (defined(__linux__) || defined(__ANDROID__))
#include <asm/hwcap.h>
#include <sys/auxv.h>
#endif

#include <algorithm>
#include <atomic>
#include <cmath>
#include <chrono>
#include <condition_variable>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <fstream>
#include <map>
#include <mutex>
#include <sstream>
#include <string>
#include <thread>
#include <vector>

#include "../../../core/src/registry/json_lite.h"
#include "../backend.h"
#include "../cpu/vieneu_cpu.h"
#include "vc/registry.h"
#include "../cpu/codec/moss_codec.h"
#include "../../../kernels/cpu/vieneu/vn_kernels_neon.h"
#if defined(MM_VIENEU_HAS_ORT)
#include "vn_codec_ort.h"
#endif
#include "vn_frontend.h"
#include "vn_prompt.h"

namespace vc::vieneu {
namespace {

using clk = std::chrono::steady_clock;
constexpr int kH = 768, kNvq = 16, kAudioVocab = 1024, kRate = 48000, kMaxFrames = 300;

double ms_since(clk::time_point t0) { return std::chrono::duration<double, std::milli>(clk::now() - t0).count(); }

std::string read_file(const std::string& p, bool* ok) {
  std::ifstream f(p, std::ios::binary);
  *ok = (bool)f;
  std::stringstream ss;
  ss << f.rdbuf();
  return ss.str();
}

uint32_t crc32_ieee(const std::string& s) {  // zlib.crc32
  static uint32_t table[256];
  static std::once_flag once;
  std::call_once(once, [] {
    for (uint32_t i = 0; i < 256; ++i) {
      uint32_t c = i;
      for (int k = 0; k < 8; ++k) c = c & 1 ? 0xEDB88320u ^ (c >> 1) : c >> 1;
      table[i] = c;
    }
  });
  uint32_t c = 0xFFFFFFFFu;
  for (unsigned char b : s) c = table[(c ^ b) & 0xFF] ^ (c >> 8);
  return c ^ 0xFFFFFFFFu;
}

uint64_t fnv1a(const int32_t* p, size_t n, uint64_t h = 1469598103934665603ULL) {
  const unsigned char* b = (const unsigned char*)p;
  for (size_t i = 0; i < n * 4; ++i) { h ^= b[i]; h *= 1099511628211ULL; }
  return h;
}

// --------------------------------------------------------------- VCPK reader (embeddings for the prompt)
struct PackView {
  void* base = nullptr;
  size_t size = 0;
  std::map<std::string, std::pair<uint64_t, uint64_t>> idx;  // name -> (offset, nbytes)
  ~PackView() { if (base) munmap(base, size); }
  bool open(const std::string& path, std::string* err) {
    int fd = ::open(path.c_str(), O_RDONLY);
    if (fd < 0) { *err = "cannot open " + path; return false; }
    struct stat st;
    fstat(fd, &st);
    size = (size_t)st.st_size;
    base = mmap(nullptr, size, PROT_READ, MAP_PRIVATE, fd, 0);
    ::close(fd);
    if (base == MAP_FAILED) { base = nullptr; *err = "mmap failed"; return false; }
    const char* p = (const char*)base;
    if (size < 16 || memcmp(p, "VCPKv001", 8) != 0) { *err = "bad pack magic"; return false; }
    uint64_t n;
    memcpy(&n, p + 8, 8);
    for (uint64_t i = 0; i < n; ++i) {
      const char* e = p + 16 + i * 120;  // <64sII4QQQ
      std::string name(e, strnlen(e, 64));
      uint64_t off, nb;
      memcpy(&off, e + 104, 8);
      memcpy(&nb, e + 112, 8);
      if (off + nb > size) { *err = "pack entry out of range"; return false; }
      idx[name] = {off, nb};
    }
    return true;
  }
  const uint16_t* bf16(const std::string& name, size_t expect_bytes, std::string* err) const {
    auto it = idx.find(name);
    if (it == idx.end() || it->second.second != expect_bytes) { *err = "pack tensor " + name; return nullptr; }
    return (const uint16_t*)((const char*)base + it->second.first);
  }
};

// --------------------------------------------------------------- placement
std::vector<int> parse_cpus(const std::string& s) {
  std::vector<int> out;
  std::stringstream ss(s);
  std::string part;
  while (std::getline(ss, part, ',')) {
    if (part.empty()) continue;
    auto d = part.find('-');
    if (d != std::string::npos) {
      int a = atoi(part.substr(0, d).c_str()), b = atoi(part.substr(d + 1).c_str());
      for (int i = a; i <= b; ++i) out.push_back(i);
    } else {
      out.push_back(atoi(part.c_str()));
    }
  }
  return out;
}

long read_long(const char* fmt, int c) {
  char p[128];
  snprintf(p, sizeof p, fmt, c);
  FILE* f = fopen(p, "r");
  if (!f) return -1;
  long v = -1;
  if (fscanf(f, "%ld", &v) != 1) v = -1;
  fclose(f);
  return v;
}

struct Placement {
  std::vector<int> lm_cpus;     // LM pool, fastest first (thread 0 = scheduler)
  int dec_threads = 2;          // LM threads for the single-row decode phases
  std::vector<int> codec_cpus;  // codec worker + ORT intra-op threads
  int codec_threads = 2;
  std::vector<int> partition;   // codec blocks in frames; the last entry repeats
  std::string device_class;
  std::string to_json() const {
    auto list = [](const std::vector<int>& v) {
      std::string s = "[";
      for (size_t i = 0; i < v.size(); ++i) s += (i ? "," : "") + std::to_string(v[i]);
      return s + "]";
    };
    return "{\"device_class\":\"" + device_class + "\",\"lm_cpus\":" + list(lm_cpus) + ",\"dec_threads\":" +
           std::to_string(dec_threads) + ",\"codec_cpus\":" + list(codec_cpus) + ",\"codec_threads\":" +
           std::to_string(codec_threads) + ",\"partition\":" + list(partition) + "}";
  }
};

// Ranks cores by cpu_capacity (fallback: max frequency), then id, fastest first; "big" cores have at least 60% of
// the top capacity (excludes in-order little cores: S24 A520 = 369/1024, A36 A55 = 405/1024; S25 keeps all 8).
// Defaults from the initial device screens (DECISIONS 14) and the updated screens (DECISIONS-updated):
//   LM pool = big cores; decode threads = 4 with >= 8 big cores, else 2; codec = the next big cores (<= 4).
Placement auto_placement() {
  Placement p;
  std::vector<std::pair<long, int>> caps;
  for (int c = 0; c < 64; ++c) {
    long cap = read_long("/sys/devices/system/cpu/cpu%d/cpu_capacity", c);
    if (cap < 0) {
      long f = read_long("/sys/devices/system/cpu/cpu%d/cpufreq/cpuinfo_max_freq", c);
      if (f < 0) {
        if (read_long("/sys/devices/system/cpu/cpu%d/online", c) < 0 && c >= (int)std::thread::hardware_concurrency()) break;
        cap = 1;
      } else {
        cap = f / 1000;
      }
    }
    caps.push_back({cap, c});
  }
  if (caps.empty()) caps.push_back({1, 0});
  std::sort(caps.begin(), caps.end(), [](const auto& a, const auto& b) {
    return a.first != b.first ? a.first > b.first : a.second > b.second;
  });
  const long top = caps[0].first;
  std::vector<int> big;
  for (auto& c : caps)
    if (c.first * 10 >= top * 6) big.push_back(c.second);
  const int nb = (int)big.size();
  p.lm_cpus = big;
  p.dec_threads = nb >= 8 ? 4 : std::min(2, nb);
  for (int i = p.dec_threads; i < nb && (int)p.codec_cpus.size() < 4; ++i) p.codec_cpus.push_back(big[i]);
  if (p.codec_cpus.empty()) p.codec_cpus.push_back(big.back());
  p.codec_threads = (int)p.codec_cpus.size();
  p.partition = nb >= 6 ? std::vector<int>{1, 3, 8} : std::vector<int>{2, 4, 8};
  p.device_class = "big" + std::to_string(nb) + "-of-" + std::to_string(caps.size());
  return p;
}

void pin_self(const std::vector<int>& cpus) {
#if defined(__linux__)
  if (cpus.empty()) return;
  cpu_set_t s;
  CPU_ZERO(&s);
  for (int c : cpus) CPU_SET(c, &s);
  sched_setaffinity(0, sizeof(s), &s);
#else
  (void)cpus;
#endif
}

// --------------------------------------------------------------- codec
// One request's codec stream. "native" = vieneu-cpu's MOSS-Nano decoder (models/vieneu/cpu/codec, NEON through
// kernels/cpu/vieneu/vn_avx2_neon.h): every output sample depends only on the codes (streaming == full decode bit for
// bit), so the block partition never changes the bytes. "ort" = the vendor decode_step graph with growing caches.
struct CodecRun {
  virtual ~CodecRun() = default;
  virtual bool decode(const int32_t* codes, int n, std::vector<float>* mono, std::string* err) = 0;
};
struct CodecEngine {
  virtual ~CodecEngine() = default;
  virtual std::unique_ptr<CodecRun> stream() = 0;
  virtual const char* kind() const = 0;
};

// Par on a vn::Pool (the codec cores) with dynamic task claiming; the calling worker thread is thread 0.
struct PoolPar final : vcmc::Par {
  vn::Pool* pool;
  explicit PoolPar(vn::Pool* p) : pool(p) {}
  int threads() const override { return pool->size(); }
  void run(int n, const std::function<void(int)>& f) override {
    if (n <= 1 || pool->size() == 1) {
      for (int i = 0; i < n; ++i) f(i);
      return;
    }
    std::atomic<int> next{0};
    pool->run([&](int, int) {
      for (int i; (i = next.fetch_add(1, std::memory_order_relaxed)) < n;) f(i);
    });
  }
};

struct NativeCodec final : CodecEngine {
  std::unique_ptr<vcmc::Codec> codec;
  std::unique_ptr<vn::Pool> pool;
  struct Run final : CodecRun {
    NativeCodec* c;
    vcmc::StreamPtr s;
    bool decode(const int32_t* codes, int n, std::vector<float>* mono, std::string*) override {
      const size_t base = mono->size();
      mono->resize(base + (size_t)n * vcmc::kSamplesPerFrame);
      PoolPar par(c->pool.get());
      c->codec->decode(*s, codes, n, mono->data() + base, nullptr, par);
      return true;
    }
  };
  std::unique_ptr<CodecRun> stream() override {
    auto r = std::make_unique<Run>();
    r->c = this;
    r->s = codec->new_stream();
    return r;
  }
  const char* kind() const override { return "native"; }
};

#if defined(MM_VIENEU_HAS_ORT)
struct OrtCodecEngine final : CodecEngine {
  std::unique_ptr<OrtCodec> codec;
  struct Run final : CodecRun {
    OrtCodec* c;
    OrtCodec::StreamPtr s;
    bool decode(const int32_t* codes, int n, std::vector<float>* mono, std::string* err) override {
      return c->decode(*s, codes, n, mono, err);
    }
  };
  std::unique_ptr<CodecRun> stream() override {
    auto r = std::make_unique<Run>();
    r->c = codec.get();
    r->s = codec->new_stream();
    return r;
  }
  const char* kind() const override { return "ort"; }
};
#endif

// --------------------------------------------------------------- voices
struct Voice {
  std::string id, name, language = "vi";
  std::vector<float> anchor;     // [768]
  std::vector<int32_t> codes;    // [n][16]
};

// --------------------------------------------------------------- jobs
struct Job {
  uint64_t id = 0;
  std::string text, phonemes;
  int voice = 0;
  uint64_t seed = 0;
  int32_t format = MM_FORMAT_PCM;
  int32_t output = MM_OUTPUT_STREAM;
  uint32_t flags = 0;
  float temperature = 0.8f, top_p = 0.95f, rep_pen = 1.2f;
  int top_k = 25, max_frames = 0;
  std::atomic<bool> cancelled{false};
  clk::time_point t_submit;
};

EventRecord done_event(int32_t status, const std::string& msg) {
  EventRecord ev;
  ev.kind = MM_EVENT_DONE;
  ev.status = status;
  if (status != MM_OK) {
    fill_error(Status::Error(status, msg), &ev.error);
    ev.has_error = true;
  }
  return ev;
}

class ArmTts final : public ModelInstance {
 public:
  ~ArmTts() override { shutdown(); }

  Status init(const LoadContext& ctx) {
    sink_ = ctx.sink;
#if defined(__aarch64__) && (defined(__linux__) || defined(__ANDROID__))
    if (!(getauxval(AT_HWCAP) & HWCAP_ASIMDDP))
      return Status::Error(MM_ERR_NO_BACKEND, "vieneu arm64 backend needs the dot-product extension (asimddp)");
#endif
    const std::string dir = ctx.desc && ctx.desc->pack ? ctx.desc->pack : "";
    if (dir.empty()) return Status::Error(MM_ERR_INVALID_ARGUMENT, "vieneu: pack directory required", "pack");
    json::Value opt;
    std::string err;
    if (!json::parse(ctx.options_json.empty() ? "{}" : ctx.options_json, &opt, &err))
      return Status::Error(MM_ERR_INVALID_ARGUMENT, err, "options_json");
    for (const auto& m : opt.obj) {
      static const char* const kKeys[] = {"lm_cpus", "dec_threads", "codec_cpus", "codec_threads", "partition",
                                          "pf_widen", "codec"};
      if (std::none_of(std::begin(kKeys), std::end(kKeys), [&](const char* k) { return m.first == k; }))
        return Status::Error(MM_ERR_UNSUPPORTED, "vieneu: unknown option '" + m.first + "'", "options_json");
    }
    place_ = auto_placement();
    if (auto* v = opt.get("lm_cpus")) place_.lm_cpus = parse_cpus(v->str);
    if (auto* v = opt.get("dec_threads")) place_.dec_threads = (int)v->num;
    if (auto* v = opt.get("codec_cpus")) place_.codec_cpus = parse_cpus(v->str);
    if (auto* v = opt.get("codec_threads")) place_.codec_threads = (int)v->num;
    if (auto* v = opt.get("codec")) codec_kind_ = v->str;  // "native" | "ort"; default native when the pack has it
    if (auto* v = opt.get("partition"); v && v->is_array() && !v->arr.empty()) {
      place_.partition.clear();
      for (auto& x : v->arr) place_.partition.push_back(std::max(1, (int)x.num));
    }
    if (place_.lm_cpus.empty()) return Status::Error(MM_ERR_INVALID_ARGUMENT, "vieneu: empty lm_cpus", "options_json");

    // prompt pieces
    bool ok;
    std::string tj = read_file(dir + "/tokenizer.json", &ok);
    if (!ok || !tok_.load_json(tj, &err)) return Status::Error(MM_ERR_INVALID_ARGUMENT, "vieneu: " + err, "pack");
    if (!pack_.open(dir + "/vieneu.vcpk", &err)) return Status::Error(MM_ERR_INVALID_ARGUMENT, "vieneu: " + err, "pack");
    etext_ = pack_.bf16("emb.text", (size_t)419 * kH * 2, &err);
    eaudio_ = pack_.bf16("emb.audio", (size_t)kNvq * kAudioVocab * kH * 2, &err);
    if (!etext_ || !eaudio_) return Status::Error(MM_ERR_INVALID_ARGUMENT, "vieneu: " + err, "pack");
    Status s = load_voices(dir);
    if (!s.ok()) return s;
#if defined(MM_VIENEU_HAS_FRONTEND)
    if (access((dir + "/sea_g2p.bin").c_str(), R_OK) == 0) {
      fe_ = TextFrontend::open(dir + "/sea_g2p.bin", &err);
      if (!fe_) return Status::Error(MM_ERR_INVALID_ARGUMENT, "vieneu: " + err, "pack");
    }
#endif

    // LM engine (thread 0 of the pool = its scheduler thread); the decode-thread cap is read at create time
    setenv("VCVN_DEC_THREADS", std::to_string(place_.dec_threads).c_str(), 1);
    if (auto* v = opt.get("pf_widen")) setenv("VCVN_PF_WIDEN", v->num != 0 ? "1" : "0", 1);
    eng_ = vcvn_create((dir + "/vieneu.vcpk").c_str(), place_.lm_cpus.data(), (int)place_.lm_cpus.size(), 1, 1024);
    if (!eng_) return Status::Error(MM_ERR_INTERNAL, std::string("vieneu: LM engine: ") + vcvn_last_error());

    // worker thread: pinned to the codec cores; the ORT pool created on it inherits that affinity
    std::mutex m;
    std::condition_variable cv;
    bool ready = false;
    std::string werr;
    worker_ = std::thread([&, dir] {
      std::string e;
      std::unique_ptr<CodecEngine> c;
      const bool have_native = access((dir + "/moss-codec.vcpk").c_str(), R_OK) == 0;
      const std::string want = codec_kind_.empty() ? (have_native ? "native" : "ort") : codec_kind_;
      if (want == "native") {
        std::vector<int> cc(place_.codec_cpus.begin(),
                            place_.codec_cpus.begin() + std::min<size_t>(place_.codec_cpus.size(), (size_t)std::max(1, place_.codec_threads)));
        pin_self({cc[0]});
        auto n = std::make_unique<NativeCodec>();
        n->codec = vcmc::Codec::load(dir + "/moss-codec.vcpk", &e);
        if (n->codec) {
          n->pool = std::make_unique<vn::Pool>(cc);
          c = std::move(n);
        }
      } else {
#if defined(MM_VIENEU_HAS_ORT)
        pin_self(place_.codec_cpus);  // the ORT intra-op pool created on this thread inherits the mask
        auto o = std::make_unique<OrtCodecEngine>();
        o->codec = OrtCodec::open(dir, place_.codec_threads, &e);
        if (o->codec) c = std::move(o);
#else
        e = "codec 'ort' is not in this build";
#endif
      }
      {
        std::lock_guard<std::mutex> lk(m);
        codec_ = std::move(c);
        werr = e;
        ready = true;
      }
      cv.notify_one();
      if (codec_) loop();
    });
    std::unique_lock<std::mutex> lk(m);
    cv.wait(lk, [&] { return ready; });
    if (!codec_) {
      lk.unlock();
      worker_.join();
      return Status::Error(MM_ERR_INTERNAL, "vieneu: " + werr);
    }
    return Status::Ok();
  }

  void info(mm_model_info* out) const override {
    out->task = MM_TASK_TTS;
    out->caps = MM_CAP_TTS | MM_CAP_STREAM_AUDIO_OUT | MM_CAP_SEEDED_DETERMINISM;
    out->sample_rate = kRate;
    out->precision_tier = MM_TIER_X;
    out->host_bytes = pack_.size;
  }
  std::string stats_json() const override {
    std::lock_guard<std::mutex> lk(stats_mu_);
    return "{\"placement\":" + place_.to_json() + ",\"codec\":\"" + (codec_ ? codec_->kind() : "none") +
           "\",\"last\":" + (last_stats_.empty() ? "null" : last_stats_) + "}";
  }

  Status tts_submit(const RequestHandle& h, const mm_tts_params& p) override {
    if (p.format != MM_FORMAT_PCM && p.format != MM_FORMAT_F32)
      return Status::Error(MM_ERR_INVALID_RESPONSE_FORMAT, "vieneu emits pcm (s16le 48 kHz) or f32", "response_format");
    if (!p.text || p.text_len == 0) return Status::Error(MM_ERR_INVALID_INPUT, "input must not be blank", "input");
    if (p.speed != 0 && p.speed != 1)
      return Status::Error(MM_ERR_UNSUPPORTED, "VieNeu supports speed 1.0 only", "speed");
    auto job = std::make_shared<Job>();
    job->id = h.id;
    job->text.assign(p.text, p.text_len);
    job->format = p.format;
    job->output = p.output;
    job->flags = p.flags;
    job->seed = (p.flags & MM_REQ_SEED) ? p.seed : 0;
    job->voice = p.voice == MM_INVALID_ID ? 0 : (int)p.voice - 1;
    if (job->voice < 0 || job->voice >= (int)voices_.size()) return Status::Error(MM_ERR_INVALID_VOICE, "unknown voice", "voice");
    const mm_sampler& sp = p.sampler;
    if (sp.present & MM_SAMPLER_HAS_TEMPERATURE) job->temperature = (float)sp.temperature;
    if (sp.present & MM_SAMPLER_HAS_TOP_P) job->top_p = (float)sp.top_p;
    if (sp.present & MM_SAMPLER_HAS_TOP_K) job->top_k = (int)sp.top_k;
    if (sp.present & MM_SAMPLER_HAS_REPETITION_PENALTY) job->rep_pen = (float)sp.repetition_penalty;
    if (sp.present & MM_SAMPLER_HAS_MAX_NEW_TOKENS) job->max_frames = (int)std::clamp<int64_t>(sp.max_new_tokens, 1, kMaxFrames);
    if (job->temperature < 0 || job->top_p <= 0 || job->top_p > 1 || job->top_k < 0 || job->rep_pen <= 0)
      return Status::Error(MM_ERR_INVALID_ARGUMENT, "sampler value out of range", "sampler");
    if (p.control_json && *p.control_json) {
      json::Value cj;
      std::string err;
      if (!json::parse(p.control_json, &cj, &err) || !cj.is_object())
        return Status::Error(MM_ERR_INVALID_ARGUMENT, "control_json: " + err, "control_json");
      for (const auto& m : cj.obj) {
        if (m.first == "phonemes" && m.second.is_string()) job->phonemes = m.second.str;
        else return Status::Error(MM_ERR_UNSUPPORTED, "control_json key '" + m.first + "' is not supported", "control_json");
      }
    }
    if (job->phonemes.empty() && !fe_)
      return Status::Error(MM_ERR_UNSUPPORTED,
                           "vieneu arm64: no text frontend in this build/pack; pass control_json {\"phonemes\": ...}", "input");
    job->t_submit = clk::now();
    {
      std::lock_guard<std::mutex> lk(mu_);
      if (stop_) return Status::Error(MM_ERR_SERVICE_UNAVAILABLE, "model is shutting down");
      q_.push_back(job);
      jobs_[job->id] = job;
    }
    cv_.notify_one();
    return Status::Ok();
  }

  Status voice_lookup(const char* name, uint64_t* out) override {
    for (size_t i = 0; i < voices_.size(); ++i)
      if (voices_[i].id == name || voices_[i].name == name) { *out = i + 1; return Status::Ok(); }
    return Status::Error(MM_ERR_INVALID_VOICE, std::string("unknown voice '") + name + "'", "voice");
  }
  Status voice_info(uint64_t v, mm_voice_info* out) override {
    if (v < 1 || v > voices_.size()) return Status::Error(MM_ERR_INVALID_HANDLE, "unknown voice");
    snprintf(out->name, sizeof out->name, "%s", voices_[v - 1].id.c_str());
    snprintf(out->language, sizeof out->language, "%s", voices_[v - 1].language.c_str());
    return Status::Ok();
  }
  Status voices_json(std::string* out) override {
    std::string s = "[";
    for (size_t i = 0; i < voices_.size(); ++i)
      s += (i ? "," : "") + std::string("{\"name\":") + json::quote(voices_[i].id) + ",\"display\":" +
           json::quote(voices_[i].name) + ",\"language\":" + json::quote(voices_[i].language) + ",\"kind\":0}";
    *out = s + "]";
    return Status::Ok();
  }

  Status cancel(uint64_t id, int32_t) override {
    std::lock_guard<std::mutex> lk(mu_);
    auto it = jobs_.find(id);
    if (it != jobs_.end()) it->second->cancelled = true;
    return Status::Ok();
  }

  void shutdown() override {
    {
      std::lock_guard<std::mutex> lk(mu_);
      if (stop_ && !worker_.joinable()) return;
      stop_ = true;
      for (auto& kv : jobs_) kv.second->cancelled = true;
    }
    cv_.notify_all();
    if (worker_.joinable()) worker_.join();
    codec_.reset();
    if (eng_) { vcvn_destroy(eng_); eng_ = nullptr; }
  }

 private:
  Status load_voices(const std::string& dir) {
    bool ok;
    std::string idx = read_file(dir + "/voices/index.json", &ok);
    json::Value v;
    std::string err;
    if (!ok || !json::parse(idx, &v, &err) || !v.is_array() || v.arr.empty())
      return Status::Error(MM_ERR_INVALID_ARGUMENT, "vieneu: voices/index.json " + err, "pack");
    for (const auto& e : v.arr) {
      Voice vo;
      vo.id = e.string_or("id", "");
      vo.name = e.string_or("name", vo.id);
      vo.language = e.string_or("language", "vi");
      std::string a = read_file(dir + "/voices/" + vo.id + ".anchor.f32", &ok);
      if (!ok || a.size() != (size_t)kH * 4) return Status::Error(MM_ERR_INVALID_ARGUMENT, "vieneu: voice anchor " + vo.id, "pack");
      vo.anchor.resize(kH);
      memcpy(vo.anchor.data(), a.data(), a.size());
      std::string c = read_file(dir + "/voices/" + vo.id + ".codes.i32", &ok);
      if (!ok || c.size() % (kNvq * 4) != 0) return Status::Error(MM_ERR_INVALID_ARGUMENT, "vieneu: voice codes " + vo.id, "pack");
      vo.codes.resize(c.size() / 4);
      memcpy(vo.codes.data(), c.data(), c.size());
      voices_.push_back(std::move(vo));
    }
    return Status::Ok();
  }

  void loop() {
    while (true) {
      std::shared_ptr<Job> job;
      {
        std::unique_lock<std::mutex> lk(mu_);
        cv_.wait(lk, [&] { return stop_ || !q_.empty(); });
        if (q_.empty()) return;
        job = q_.front();
        q_.pop_front();
      }
      run(*job);
      std::lock_guard<std::mutex> lk(mu_);
      jobs_.erase(job->id);
    }
  }

  void publish_audio(Job& j, const float* x, size_t n, int64_t sample_begin, int32_t chunk_index, bool is_final) {
    EventRecord ev;
    ev.kind = MM_EVENT_AUDIO;
    ev.sample_rate = kRate;
    ev.sample_begin = sample_begin;
    ev.samples = (int32_t)n;
    ev.chunk_index = chunk_index;
    ev.is_final = is_final ? 1 : 0;
    if (j.format == MM_FORMAT_F32) {
      ev.data.resize(n * 4);
      if (n) memcpy(ev.data.data(), x, n * 4);
    } else {  // vendor/server pcm16: clip(x * 32767) then astype(int16) (truncation)
      ev.data.resize(n * 2);
      int16_t* d = (int16_t*)ev.data.data();
      for (size_t i = 0; i < n; ++i) {
        float v = x[i] * 32767.0f;
        v = std::min(32767.0f, std::max(-32768.0f, v));
        d[i] = (int16_t)v;
      }
    }
    sink_->publish(j.id, std::move(ev));
  }

  // core_utils.edge_silence: (lead, tail) silent samples by the 10 ms mean|x| envelope below -45 dB
  static std::pair<size_t, size_t> edge_silence(const float* x, size_t n) {
    const size_t win = kRate / 100, n_win = n / win;
    if (n_win == 0) return {n, 0};
    const float thr = std::pow(10.0f, -45.0f / 20.0f);
    long first = -1, last = -1;
    for (size_t w = 0; w < n_win; ++w) {
      float acc = 0;
      for (size_t i = 0; i < win; ++i) acc += std::fabs(x[w * win + i]);
      if (acc / (float)win > thr) { if (first < 0) first = (long)w; last = (long)w; }
    }
    if (first < 0) return {n, 0};
    return {(size_t)first * win, n - ((size_t)last + 1) * win};
  }

  static double gap_seconds(const std::string& g) {  // core_utils.V3_GAP_SILENCE (unknown -> "sentence")
    return g == "para" ? 0.70 : g == "minor" ? 0.30 : 0.50;
  }
  struct ChunkPlan {
    std::string text, phonemes, gap_after;
  };

  void run(Job& j) {
    if (j.cancelled) { sink_->publish(j.id, done_event(MM_ERR_CANCELLED, "cancelled")); return; }
    const auto t0 = clk::now();
    const Voice& vo = voices_[j.voice];
    // text -> chunks (+ the gap after each) -> phonemes: the native frontend, or the caller's phonemes (one chunk)
    std::vector<ChunkPlan> plan;
    if (!j.phonemes.empty()) {
      plan.push_back({j.text, j.phonemes, ""});
    } else {
#if defined(MM_VIENEU_HAS_FRONTEND)
      const auto c = fe_->chunk_text(j.text);
      for (size_t i = 0; i < c.chunks.size(); ++i)
        plan.push_back({c.chunks[i], fe_->phonemize_chunk(c.chunks[i]), i < c.gaps.size() ? c.gaps[i] : ""});
#endif
      if (plan.empty()) { sink_->publish(j.id, done_event(MM_ERR_INVALID_INPUT, "nothing to speak after normalisation")); return; }
    }
    const double frontend_ms = ms_since(t0);
    double prompt_ms = 0, codec_ms = 0, ttfa = -1, st0[8], st1[8];
    vcvn_stats(eng_, st0);
    std::vector<int32_t> all, tmp((size_t)kMaxFrames * kNvq);
    std::vector<float> pcm, complete, prev_chunk_audio, cur_chunk_audio;
    int64_t emitted = 0;
    int events = 0, T0 = 0, maxf0 = 0;
    std::string err;
    bool failed = false;
    auto emit = [&](const float* x, size_t n, bool last) {
      if (j.output == MM_OUTPUT_STREAM) publish_audio(j, x, n, emitted, events, last);
      else complete.insert(complete.end(), x, x + n);
      if (ttfa < 0 && n) ttfa = ms_since(t0);
      emitted += (int64_t)n;
      events++;
    };
    for (size_t ci = 0; ci < plan.size() && !failed && !j.cancelled; ++ci) {
      const ChunkPlan& cp = plan[ci];
      const bool last_chunk = ci + 1 == plan.size();
      const auto tp = clk::now();
      const std::vector<int32_t> ids = tok_.encode(cp.phonemes);
      const std::vector<int32_t> rows = build_rows(pcfg_, ids, vo.codes.data(), (int)(vo.codes.size() / kNvq));
      const int T = (int)(rows.size() / (kNvq + 1));
      std::vector<float> emb((size_t)T * kH);
      embed_rows(pcfg_, rows, etext_, eaudio_, kAudioVocab, vo.anchor.data(), emb.data());
      int maxf = std::min(kMaxFrames, max_expected_frames(cp.phonemes));
      if (j.max_frames > 0) maxf = std::min(maxf, j.max_frames);
      if (ci == 0) { T0 = T; maxf0 = maxf; }
      // per-chunk seed: the chunk text and index (a function of the input only), salted by the request seed
      const uint64_t seed = (((uint64_t)crc32_ieee(cp.text) << 8) | (uint64_t)(ci & 0xFF)) ^ j.seed;
      prompt_ms += ms_since(tp);
      const int64_t rid = vcvn_submit(eng_, emb.data(), T, vo.anchor.data(), j.temperature, j.top_k, j.top_p, j.rep_pen,
                                      64, maxf, seed);
      if (rid <= 0) { err = std::string("LM submit: ") + vcvn_last_error(); failed = true; break; }
      auto stream = codec_->stream();
      std::vector<int32_t> buf;
      size_t part_i = 0;
      int target = place_.partition[0], done = 0, blocks = 0;
      cur_chunk_audio.clear();
      while (!failed) {
        int n = vcvn_poll(eng_, rid, tmp.data(), kMaxFrames, &done, 20);
        if (n < 0) { err = "LM poll failed"; failed = true; break; }
        if (j.cancelled) break;
        buf.insert(buf.end(), tmp.begin(), tmp.begin() + (size_t)n * kNvq);
        all.insert(all.end(), tmp.begin(), tmp.begin() + (size_t)n * kNvq);
        while ((int)(buf.size() / kNvq) >= target || (done && !buf.empty())) {
          const int K = std::min<int>(target, (int)(buf.size() / kNvq));
          pcm.clear();
          const auto tc = clk::now();
          if (!stream->decode(buf.data(), K, &pcm, &err)) { failed = true; break; }
          codec_ms += ms_since(tc);
          buf.erase(buf.begin(), buf.begin() + (size_t)K * kNvq);
          const bool last = last_chunk && done && buf.empty();
          if (ci > 0 && blocks == 0) {
            // pause between chunks: core_utils.pause_pad_samples(prev chunk, this chunk's first block, gap seconds)
            auto pe = edge_silence(prev_chunk_audio.data(), prev_chunk_audio.size());
            size_t tail = pe.first == prev_chunk_audio.size() ? prev_chunk_audio.size() : pe.second;
            size_t lead = edge_silence(pcm.data(), pcm.size()).first;
            const long want = (long)(gap_seconds(plan[ci - 1].gap_after) * kRate);
            const long pad = std::max(0L, want - (long)tail - (long)lead);
            if (pad > 0) {
              std::vector<float> z((size_t)pad, 0.0f);
              emit(z.data(), z.size(), false);
            }
          }
          cur_chunk_audio.insert(cur_chunk_audio.end(), pcm.begin(), pcm.end());
          emit(pcm.data(), pcm.size(), last);
          blocks++;
          part_i = std::min(part_i + 1, place_.partition.size() - 1);
          target = place_.partition[part_i];
          if (done && buf.empty()) break;
        }
        if (done) break;
      }
      vcvn_release(eng_, rid);
      prev_chunk_audio.swap(cur_chunk_audio);
    }
    vcvn_stats(eng_, st1);
    if (failed) { sink_->publish(j.id, done_event(MM_ERR_INTERNAL, err)); return; }
    if (j.cancelled) { sink_->publish(j.id, done_event(MM_ERR_CANCELLED, "cancelled")); return; }
    if (j.output != MM_OUTPUT_STREAM) publish_audio(j, complete.data(), complete.size(), 0, 0, true);
    else if (events == 0) publish_audio(j, nullptr, 0, emitted, events, true);
    const double total = ms_since(t0);
    char m[640];
    snprintf(m, sizeof m,
             "{\"frontend_ms\":%.3f,\"prompt_ms\":%.3f,\"prefill_ms\":%.3f,\"lm_backbone_ms\":%.3f,\"lm_acoustic_ms\":%.3f,"
             "\"codec_ms\":%.3f,\"ttfa_ms\":%.3f,\"total_ms\":%.3f,\"frames\":%zu,\"chunks\":%d,\"text_chunks\":%zu,"
             "\"T\":%d,\"max_frames\":%d,\"codes_fnv\":\"%016llx\",\"samples\":%lld}",
             frontend_ms, prompt_ms, (st1[0] - st0[0]) * 1000.0, (st1[1] - st0[1]) * 1000.0, (st1[2] - st0[2]) * 1000.0,
             codec_ms, ttfa, total, all.size() / kNvq, events, plan.size(), T0, maxf0,
             (unsigned long long)fnv1a(all.data(), all.size()), (long long)emitted);
    {
      std::lock_guard<std::mutex> lk(stats_mu_);
      last_stats_ = m;
    }
    if (j.flags & MM_REQ_METRICS) {
      EventRecord ev;
      ev.kind = MM_EVENT_METRICS;
      ev.name = "vieneu";
      ev.fields_json = m;
      sink_->publish(j.id, std::move(ev));
    }
    sink_->publish(j.id, done_event(MM_OK, ""));
  }

  EventSink* sink_ = nullptr;
#if defined(MM_VIENEU_HAS_FRONTEND)
  std::unique_ptr<TextFrontend> fe_;  // null when the pack has no sea_g2p.bin
#else
  std::unique_ptr<int> fe_;           // no text frontend in this build: phonemes required
#endif
  Placement place_;
  PromptConfig pcfg_;
  PhonemeTokenizer tok_;
  PackView pack_;
  const uint16_t* etext_ = nullptr;
  const uint16_t* eaudio_ = nullptr;
  std::vector<Voice> voices_;
  vcvn_engine* eng_ = nullptr;
  std::unique_ptr<CodecEngine> codec_;
  std::string codec_kind_;
  std::thread worker_;
  std::mutex mu_;
  std::condition_variable cv_;
  std::deque<std::shared_ptr<Job>> q_;
  std::map<uint64_t, std::shared_ptr<Job>> jobs_;
  bool stop_ = false;
  mutable std::mutex stats_mu_;
  std::string last_stats_;
};

}  // namespace

Status load_arm(const LoadContext& ctx, std::unique_ptr<ModelInstance>* out) {
  auto inst = std::make_unique<ArmTts>();
  Status s = inst->init(ctx);
  if (!s.ok()) return s;
  *out = std::move(inst);
  return Status::Ok();
}

}  // namespace vc::vieneu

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
// Inputs: mm_tts_params.text (UTF-8), which the native frontend (SEA-G2P) splits into chunks and phonemizes; a
// caller may instead pass the vendor frontend's phonemes for one chunk in control_json {"phonemes": "..."}. The text
// seeds the sampler either way, so outputs are reproducible per (text, seed).
//
// Pack (mm_model_desc.pack, a directory): the published CPU pack, as the x86 backend reads it: vieneu-cpu, moss-codec,
// voices and perth (each .gguf or .vcpk), voices.tsv, model.json, tokenizer.json, sea_g2p.bin.
// Options (all optional): sea_g2p_bin and perth (paths to a shared copy outside the pack), watermark (true), lm_cpus,
// dec_threads, codec_cpus, codec_threads, partition, pf_widen, codec. Every block of audio carries the publisher's
// Perth watermark, as on x86 (perth.h).
#include <sched.h>
#include <unistd.h>
#if defined(__aarch64__) && (defined(__linux__) || defined(__ANDROID__))
#include <asm/hwcap.h>
#include <sys/auxv.h>
#endif

#include <algorithm>
#include <atomic>
#include <cmath>
#include <chrono>
#include <climits>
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

#include "../../../core/platform/include/vc/platform/usable_cpus.h"
#include "../../../core/src/registry/json_lite.h"
#include "../backend.h"
#include "../cpu/vieneu_cpu.h"
#include "../cpu/perth.h"
#include "../cpu/vcpk.h"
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

// Apple has no /sys, so every core looks alike below. The cores outside the efficiency level (the last perflevel).
int apple_fast_cores() {
#if defined(__APPLE__)
  auto get = [](const char* name) {
    int v = 0;
    size_t n = sizeof v;
    return sysctlbyname(name, &v, &n, nullptr, 0) == 0 ? v : 0;
  };
  const int levels = get("hw.nperflevels");
  if (levels < 2) return 0;
  const std::string eff = "hw.perflevel" + std::to_string(levels - 1) + ".physicalcpu";
  return get("hw.physicalcpu") - get(eff.c_str());
#else
  return 0;
#endif
}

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
  if (const size_t allowed = vc::platform::within_cpu_limit(int(big.size())); big.size() > allowed) big.resize(allowed);
  const int nb = (int)big.size();
  p.lm_cpus = big;
  p.dec_threads = nb >= 8 ? 4 : std::min(2, nb);
  // SME2 Macs: decode on every fast core, up to 6 (measured on an M6, 2 Super + 4 Performance).
  if (vn::apple_sme2()) p.dec_threads = std::max(p.dec_threads, std::min(6, apple_fast_cores()));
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
  virtual vcmc::Par* par() { return nullptr; }  // the codec's threads, free between decode calls
  // Frames worth a decode call while their block is still open. The default (never) is for a codec whose bytes depend
  // on how frames are split into calls.
  virtual int eager_frames() const { return INT_MAX; }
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
  std::unique_ptr<PoolPar> shared;
  vcmc::Par* par() override { return shared.get(); }
  // SME2 Apple only (measured there). 2: one frame per call costs more codec time than it saves.
  int eager_frames() const override { return vn::apple_sme2() ? 2 : INT_MAX; }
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
  std::string name;
  std::vector<std::string> aliases;
  std::vector<float> anchor;     // [768], empty for a voice without a speaker anchor
  std::vector<int32_t> codes;    // [n][16]
  const float* anchor_or_null() const { return anchor.empty() ? nullptr : anchor.data(); }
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
  int top_k = 25, max_frames = 0, max_chars = 256;
  bool watermark = true;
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
                                          "pf_widen", "codec", "sea_g2p_bin", "perth", "watermark", "acoustic_pack"};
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
    Status s = load_model_config(dir);
    if (!s.ok()) return s;
    const std::string lm_pack = vcvn::vcpk_file(dir, "vieneu-cpu");
    if (!pack_.open(lm_pack, &err)) return Status::Error(MM_ERR_INVALID_ARGUMENT, "vieneu: " + err, "pack");
    etext_ = pack_.data<uint16_t>("emb.text", (size_t)419 * kH, &err);
    eaudio_ = pack_.data<uint16_t>("emb.audio", (size_t)kNvq * kAudioVocab * kH, &err);
    if (!etext_ || !eaudio_) return Status::Error(MM_ERR_INVALID_ARGUMENT, "vieneu: " + err, "pack");
    s = load_voices(dir);
    if (!s.ok()) return s;
#if defined(MM_VIENEU_HAS_FRONTEND)
    const std::string g2p = opt.string_or("sea_g2p_bin", dir + "/sea_g2p.bin");
    if (access(g2p.c_str(), R_OK) == 0) {
      fe_ = TextFrontend::open(g2p, &err);
      if (!fe_) return Status::Error(MM_ERR_INVALID_ARGUMENT, "vieneu: " + err, "pack");
    }
#endif
    watermark_ = opt.bool_or("watermark", true);
    if (watermark_) {
      perth_ = vcvn::Perth::load(opt.string_or("perth", vcvn::vcpk_file(dir, "perth")), &err);
      if (!perth_) return Status::Error(MM_ERR_INVALID_ARGUMENT, "perth: " + err, "pack");
    }

    // LM engine (thread 0 of the pool = its scheduler thread); the decode-thread cap is read at create time
    setenv("VCVN_DEC_THREADS", std::to_string(place_.dec_threads).c_str(), 1);
    if (auto* v = opt.get("pf_widen")) setenv("VCVN_PF_WIDEN", v->num != 0 ? "1" : "0", 1);
    eng_ = vcvn_create(lm_pack.c_str(), place_.lm_cpus.data(), (int)place_.lm_cpus.size(), 1, 1024);
    if (!eng_) return Status::Error(MM_ERR_INTERNAL, std::string("vieneu: LM engine: ") + vcvn_last_error());
    // acoustic_pack "<cuda pack>/vieneu-cuda.gguf": run the acoustic decoder in BF16 with its weights (the bf16 precision).
    const std::string acoustic = opt.string_or("acoustic_pack", "");
    if (!acoustic.empty() && vcvn_load_acoustic(eng_, acoustic.c_str()) != 0)
      return Status::Error(MM_ERR_INVALID_ARGUMENT, std::string("acoustic_pack: ") + vcvn_last_error(), "acoustic_pack");

    // worker thread: pinned to the codec cores; the ORT pool created on it inherits that affinity
    std::mutex m;
    std::condition_variable cv;
    bool ready = false;
    std::string werr;
    worker_ = std::thread([&, dir] {
      std::string e;
      std::unique_ptr<CodecEngine> c;
      const std::string codec_pack = vcvn::vcpk_file(dir, "moss-codec");
      const bool have_native = access(codec_pack.c_str(), R_OK) == 0;
      const std::string want = codec_kind_.empty() ? (have_native ? "native" : "ort") : codec_kind_;
      if (want == "native") {
        std::vector<int> cc(place_.codec_cpus.begin(),
                            place_.codec_cpus.begin() + std::min<size_t>(place_.codec_cpus.size(), (size_t)std::max(1, place_.codec_threads)));
        pin_self({cc[0]});
        auto n = std::make_unique<NativeCodec>();
        n->codec = vcmc::Codec::load(codec_pack, &e);
        if (n->codec) {
          n->pool = std::make_unique<vn::Pool>(cc);
          n->shared = std::make_unique<PoolPar>(n->pool.get());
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
    out->caps = MM_CAP_TTS | MM_CAP_STREAM_AUDIO_OUT | MM_CAP_SEEDED_DETERMINISM | (watermark_ ? MM_CAP_MARKING : 0u);
    out->sample_rate = kRate;
    out->precision_tier = MM_TIER_X;
    out->host_bytes = pack_.bytes();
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
    if (p.marking == MM_MARKING_METADATA)
      return Status::Error(MM_ERR_UNSUPPORTED, "vieneu-v3-turbo marks with the upstream Perth watermark", "marking");
    auto job = std::make_shared<Job>();
    job->id = h.id;
    job->text.assign(p.text, p.text_len);
    job->format = p.format;
    job->output = p.output;
    job->flags = p.flags;
    job->seed = (p.flags & MM_REQ_SEED) ? p.seed : 0;
    job->voice = p.voice == MM_INVALID_ID ? default_voice_ : (int)p.voice - 1;
    job->watermark = watermark_ && p.marking != MM_MARKING_NONE;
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
        else if (m.first == "max_chars" && m.second.is_number() && m.second.num >= 64 && m.second.num <= 512)
          job->max_chars = (int)m.second.num;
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
    const std::string n = name ? name : "";
    for (size_t i = 0; i < voices_.size(); ++i) {
      const auto& aliases = voices_[i].aliases;
      if (voices_[i].name == n || std::find(aliases.begin(), aliases.end(), n) != aliases.end())
        return *out = i + 1, Status::Ok();
    }
    return Status::Error(MM_ERR_VOICE_NOT_FOUND, "unknown voice '" + n + "'", "voice");
  }
  Status voice_info(uint64_t v, mm_voice_info* out) override {
    if (v < 1 || v > voices_.size()) return Status::Error(MM_ERR_INVALID_VOICE, "unknown voice", "voice");
    out->kind = 0;
    snprintf(out->name, sizeof out->name, "%s", voices_[v - 1].name.c_str());
    snprintf(out->language, sizeof out->language, "%s", "vi");
    return Status::Ok();
  }
  Status voices_json(std::string* out) override {
    std::string s = "[";
    for (size_t i = 0; i < voices_.size(); ++i) {
      s += std::string(i ? "," : "") + "{\"name\":" + json::quote(voices_[i].name);
      s += ",\"language\":\"vi\",\"aliases\":[";
      for (size_t a = 0; a < voices_[i].aliases.size(); ++a) s += (a ? "," : "") + json::quote(voices_[i].aliases[a]);
      s += std::string("],\"default\":") + (int(i) == default_voice_ ? "true" : "false") + "}";
    }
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
  Status load_model_config(const std::string& dir) {
    bool ok;
    const std::string text = read_file(dir + "/model.json", &ok);
    json::Value c;
    std::string err;
    if (!ok || !json::parse(text, &c, &err))
      return Status::Error(MM_ERR_INVALID_ARGUMENT, "vieneu: model.json " + err, "pack");
    pcfg_.audio_pad = (int)c.number_or("audio_pad_token_id", -1);
    pcfg_.text_prompt_start = (int)c.number_or("text_prompt_start_token_id", -1);
    pcfg_.text_prompt_end = (int)c.number_or("text_prompt_end_token_id", -1);
    pcfg_.ref_slot = (int)c.number_or("audio_ref_slot_token_id", -1);
    pcfg_.style = (int)c.number_or("default_style_token_id", 16);
    if (pcfg_.audio_pad < 0 || pcfg_.text_prompt_start < 0 || pcfg_.text_prompt_end < 0 || pcfg_.ref_slot < 0 ||
        (int)c.number_or("n_vq", 0) != kNvq || (int)c.number_or("hidden_size", 0) != kH)
      return Status::Error(MM_ERR_INVALID_ARGUMENT, "vieneu: unexpected model.json", "pack");
    return Status::Ok();
  }

  Status load_voices(const std::string& dir) {
    std::string err;
    vcvn::Vcpk pack;
    if (!pack.open(vcvn::vcpk_file(dir, "voices"), &err))
      return Status::Error(MM_ERR_INVALID_ARGUMENT, "vieneu: " + err, "pack");
    std::ifstream f(dir + "/voices.tsv");
    for (std::string line; std::getline(f, line);) {
      if (line.empty()) continue;
      std::vector<std::string> col;
      std::stringstream ls(line);
      for (std::string c; std::getline(ls, c, '\t');) col.push_back(c);
      if (col.size() < 4) return Status::Error(MM_ERR_INVALID_ARGUMENT, "vieneu: voices.tsv: bad line", "pack");
      Voice v;
      v.name = col[1];
      std::stringstream as(col[2]);
      for (std::string a; std::getline(as, a, '|');)
        if (!a.empty()) v.aliases.push_back(a);
      const std::string pre = "v." + std::to_string(std::atoi(col[0].c_str())) + ".";
      const int32_t* has_anchor = pack.data<int32_t>(pre + "has_anchor", 1, &err);
      const float* anchor = pack.data<float>(pre + "anchor", kH, &err);
      const auto* codes = pack.find(pre + "codes");
      if (!has_anchor || !anchor || !codes || codes->ndim != 2 || codes->shape[1] != kNvq)
        return Status::Error(MM_ERR_INVALID_ARGUMENT, "vieneu: voices pack: " + err, "pack");
      if (has_anchor[0]) v.anchor.assign(anchor, anchor + kH);
      const size_t n = (size_t)codes->shape[0] * kNvq;
      const int32_t* data = pack.data<int32_t>(pre + "codes", n, &err);
      if (n && !data) return Status::Error(MM_ERR_INVALID_ARGUMENT, "vieneu: voices pack: " + err, "pack");
      if (n) v.codes.assign(data, data + n);
      if (col[3] == "1") default_voice_ = (int)voices_.size();
      voices_.push_back(std::move(v));
    }
    if (voices_.empty()) return Status::Error(MM_ERR_INVALID_ARGUMENT, "vieneu: voices.tsv: no voices", "pack");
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
      const auto c = fe_->chunk_text(j.text, j.max_chars);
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
      embed_rows(pcfg_, rows, etext_, eaudio_, kAudioVocab, vo.anchor_or_null(), emb.data());
      int maxf = std::min(kMaxFrames, max_expected_frames(cp.phonemes));
      if (j.max_frames > 0) maxf = std::min(maxf, j.max_frames);
      if (ci == 0) { T0 = T; maxf0 = maxf; }
      // per-chunk seed: the chunk text and index (a function of the input only), salted by the request seed
      const uint64_t seed = (((uint64_t)crc32_ieee(cp.text) << 8) | (uint64_t)(ci & 0xFF)) ^ j.seed;
      prompt_ms += ms_since(tp);
      const int64_t rid = vcvn_submit(eng_, emb.data(), T, vo.anchor_or_null(), j.temperature, j.top_k, j.top_p,
                                      j.rep_pen, 64, maxf, seed);
      if (rid <= 0) { err = std::string("LM submit: ") + vcvn_last_error(); failed = true; break; }
      auto stream = codec_->stream();
      std::vector<int32_t> buf;
      size_t part_i = 0;
      int target = place_.partition[0], done = 0, blocks = 0, have = 0;  // have: frames of the open block in pcm
      pcm.clear();
      cur_chunk_audio.clear();
      while (!failed) {
        int n = vcvn_poll(eng_, rid, tmp.data(), kMaxFrames, &done, 20);
        if (n < 0) { err = "LM poll failed"; failed = true; break; }
        if (j.cancelled) break;
        buf.insert(buf.end(), tmp.begin(), tmp.begin() + (size_t)n * kNvq);
        all.insert(all.end(), tmp.begin(), tmp.begin() + (size_t)n * kNvq);
        while (!buf.empty() || (done && have > 0)) {
          // A block (what the watermark and the client see) closes at `target` frames. Its frames are decoded as they
          // arrive, so little is left to do when the LM finishes.
          const int K = std::min<int>(target - have, (int)(buf.size() / kNvq));
          if (!done && K < std::min(target - have, codec_->eager_frames())) break;
          if (K > 0) {
            const auto tc = clk::now();
            if (!stream->decode(buf.data(), K, &pcm, &err)) { failed = true; break; }
            codec_ms += ms_since(tc);
            buf.erase(buf.begin(), buf.begin() + (size_t)K * kNvq);
            have += K;
          }
          if (have < target && !(done && buf.empty())) break;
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
          if (j.watermark && !perth_->apply48k(pcm, &err, codec_->par())) { err = "watermark: " + err; failed = true; break; }
          emit(pcm.data(), pcm.size(), last);
          pcm.clear();
          have = 0;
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
  vcvn::Vcpk pack_;
  std::unique_ptr<vcvn::Perth> perth_;
  bool watermark_ = true;
  int default_voice_ = 0;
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

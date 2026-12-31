// models/vieneu/cpu/plugin_cpu.cc: the vieneu-cpu backend ("vcn-x86") of the "vieneu-v3-turbo" plugin.
//
// One request = the vendor serving pipeline (VieNeu-TTS @22dd2ef apps/openai_speech.py streaming path), all native:
//   frontend (Rust, frontend/vnfe.h): normalize_to_chunks_v3_with_gaps -> phonemize_text_with_emotions -> token ids
//   per chunk: prompt rows + embeddings (onnx_runtime_lite._build_rows/_embed_rows, fp32, same add order)
//              -> LM (vieneu_cpu.h: continuous batching across requests, X tier)
//              -> codec blocks (4-frame lead-in, then 8-frame blocks, then the remainder: a function of the frame
//                 count only, so bytes never depend on timing) through the native MOSS-Nano decoder (codec/)
//              -> pause padding before a chunk's first block (core_utils.pause_pad_samples)
//              -> Perth watermark per block (perth.h) -> PCM16 (x * 32767, clip, truncate) or F32
// Output bytes depend only on (text, voice, sampler, seed): MM_CAP_SEEDED_DETERMINISM and MM_CAP_BATCH_INVARIANT.
//
// Pack directory (mm_model_desc.pack): vieneu-cpu (LM), moss-codec, perth, voices (each .gguf or .vcpk), voices.tsv,
// model.json, sea_g2p.bin, tokenizer.json (tools/build_pack.sh writes it with manifest.json).
// Options (options_json, all optional): lm_cpus "0-4", worker_cpus "6-10", max_rows 16, max_pos 1024, leadin 4,
// block 8, frame_cap 300, workers 64, solo_codec_threads 4, max_chars 256, min_chunk_chars 20, watermark true,
// warmup false (true synthesizes a short phrase before the model is ready),
// sea_g2p_bin "<pack>/sea_g2p.bin" and perth "<pack>/perth.vcpk" (paths to a shared copy outside the pack; the
// manifest check hashes the named copy).
// acoustic_pack "<cuda pack>/vieneu-cuda.gguf": run the acoustic decoder in BF16 with its weights (the bf16 precision).
#if defined(_WIN32)
#include "vc/windows_process.h"
#else
#include <pthread.h>
#include <sched.h>
#endif

#include <atomic>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <cstring>
#include <deque>
#include <fstream>
#include <functional>
#include <map>
#include <memory>
#include <mutex>
#include <sstream>
#include <string>
#include <thread>
#include <unordered_map>
#include <vector>

#include "../../../core/platform/include/vc/platform/usable_cpus.h"
#include "../../../core/src/registry/json_lite.h"
#include "backend.h"
#include "codec/moss_codec.h"
#include "frontend/vnfe.h"
#include "perth.h"
#include "sha256.h"
#include "vc/model.h"
#include "vcpk.h"
#include "vieneu_cpu.h"

namespace vc::vieneu {
namespace {

using vcvn::Perth;
using vcvn::Sha256;
using vcvn::Vcpk;
using vcvn::vcpk_file;

constexpr int kRate = 48000;
constexpr int kHidden = 768;
constexpr int kNvq = 16;

std::vector<int> parse_cpus(const std::string& s) {
  std::vector<int> out;
  std::stringstream ss(s);
  std::string part;
  while (std::getline(ss, part, ',')) {
    if (part.empty()) continue;
    const size_t d = part.find('-');
    if (d == std::string::npos) {
      out.push_back(std::stoi(part));
    } else {
      for (int c = std::stoi(part.substr(0, d)); c <= std::stoi(part.substr(d + 1)); ++c) out.push_back(c);
    }
  }
  return out;
}

void pin_to(const std::vector<int>& cpus) {
  if (cpus.empty()) return;
#if defined(_WIN32)
  DWORD_PTR mask = 0;
  for (int c : cpus) {
    if (c >= 0 && c < static_cast<int>(sizeof(mask)) * 8) mask |= DWORD_PTR{1} << c;
  }
  if (mask) SetThreadAffinityMask(GetCurrentThread(), mask);
#else
  cpu_set_t set;
  CPU_ZERO(&set);
  for (int c : cpus) CPU_SET(c, &set);
  pthread_setaffinity_np(pthread_self(), sizeof(set), &set);
#endif
}

uint32_t crc32_bytes(const std::string& s) {  // zlib.crc32
  static const auto table = [] {
    std::vector<uint32_t> t(256);
    for (uint32_t i = 0; i < 256; ++i) {
      uint32_t c = i;
      for (int k = 0; k < 8; ++k) c = (c & 1) ? 0xEDB88320u ^ (c >> 1) : c >> 1;
      t[i] = c;
    }
    return t;
  }();
  uint32_t c = 0xFFFFFFFFu;
  for (unsigned char b : s) c = table[(c ^ b) & 0xFF] ^ (c >> 8);
  return c ^ 0xFFFFFFFFu;
}

// numpy float32 pairwise summation (numpy/core/src/umath/loops_utils.h pairwise_sum, PW_BLOCKSIZE 128).
float np_pairwise_sum(const float* a, long n) {
  if (n < 8) {
    float r = -0.0f;  // numpy starts its plain loop at -0.0 (it keeps -0.0 sums intact)
    for (long i = 0; i < n; ++i) r += a[i];
    return r;
  }
  if (n <= 128) {
    float r[8];
    for (int j = 0; j < 8; ++j) r[j] = a[j];
    long i = 8;
    for (; i < n - (n % 8); i += 8)
      for (int j = 0; j < 8; ++j) r[j] += a[i + j];
    float res = ((r[0] + r[1]) + (r[2] + r[3])) + ((r[4] + r[5]) + (r[6] + r[7]));
    for (; i < n; ++i) res += a[i];
    return res;
  }
  long n2 = n / 2;
  n2 -= n2 % 8;
  return np_pairwise_sum(a, n2) + np_pairwise_sum(a + n2, n - n2);
}

// core_utils.edge_silence(wav, 48000, -45 dB, 10 ms windows) -> (lead, tail) samples
std::pair<long, long> edge_silence(const std::vector<float>& wav) {
  const long n = long(wav.size());
  const long win = 480;
  const long n_win = n / win;
  if (n_win == 0) return {n, 0};
  const double thresh = std::pow(10.0, -45.0 / 20.0);
  std::vector<float> absw(win);
  long first = -1, last = -1;
  for (long k = 0; k < n_win; ++k) {
    for (long i = 0; i < win; ++i) absw[i] = std::fabs(wav[k * win + i]);
    const float env = np_pairwise_sum(absw.data(), win) / float(win);
    if (double(env) > thresh) {
      if (first < 0) first = k;
      last = k;
    }
  }
  if (first < 0) return {n, 0};
  return {first * win, n - (last + 1) * win};
}

// core_utils.pause_pad_samples
long pause_pad_samples(const std::vector<float>& prev, const std::vector<float>& next, float pause_s) {
  auto [lead_prev, tail] = edge_silence(prev);
  if (lead_prev == long(prev.size())) tail = long(prev.size());
  const long lead = edge_silence(next).first;
  const double pd = std::round(double(pause_s) * 100.0) / 100.0;  // the Python float 0.7 / 0.5 / 0.3
  const long want = long(pd * double(kRate));                        // int(pause_s * sr)
  return std::max(0L, want - tail - lead);
}

// A small fork-join pool for the codec when one request is in flight (initial "solo codec threads").
class PoolPar final : public vcmc::Par {
 public:
  PoolPar(int n, std::vector<int> cpus) : n_(n) {
    for (int i = 1; i < n_; ++i)
      th_.emplace_back([this, cpus] {
        pin_to(cpus);
        loop();
      });
  }
  ~PoolPar() override {
    {
      std::lock_guard<std::mutex> lk(mu_);
      stop_ = true;
      ++gen_;
    }
    cv_.notify_all();
    for (auto& t : th_) t.join();
  }
  int threads() const override { return n_; }
  void run(int ntasks, const std::function<void(int)>& f) override {
    std::lock_guard<std::mutex> one(run_mu_);  // one decode at a time uses the pool
    {
      std::lock_guard<std::mutex> lk(mu_);
      f_ = &f;
      ntasks_ = ntasks;
      next_.store(0);
      pending_ = n_ - 1;
      ++gen_;
    }
    cv_.notify_all();
    work();
    std::unique_lock<std::mutex> lk(mu_);
    done_cv_.wait(lk, [&] { return pending_ == 0; });
    f_ = nullptr;
  }

 private:
  void work() {
    for (;;) {
      const int i = next_.fetch_add(1);
      if (i >= ntasks_) break;
      (*f_)(i);
    }
  }
  void loop() {
    uint64_t seen = 0;
    for (;;) {
      {
        std::unique_lock<std::mutex> lk(mu_);
        cv_.wait(lk, [&] { return gen_ != seen; });
        seen = gen_;
        if (stop_) return;
      }
      work();
      std::lock_guard<std::mutex> lk(mu_);
      if (--pending_ == 0) done_cv_.notify_one();
    }
  }
  int n_;
  std::vector<std::thread> th_;
  std::mutex mu_, run_mu_;
  std::condition_variable cv_, done_cv_;
  const std::function<void(int)>* f_ = nullptr;
  int ntasks_ = 0;
  std::atomic<int> next_{0};
  int pending_ = 0;
  uint64_t gen_ = 0;
  bool stop_ = false;
};

struct Voice {
  std::string name;
  std::vector<std::string> aliases;
  bool has_anchor = false;
  std::vector<float> anchor;      // [768]
  std::vector<int32_t> codes;     // [T][16]
  int ref_frames = 0;
};

struct ModelCfg {
  int audio_pad = 0, tps = 0, tpe = 0, ref_slot = 0, style_id = 16;
};

struct Options {
  std::string lm_cpus = "0-4", worker_cpus = "6-10";
  int max_rows = 16, max_pos = 1024, leadin = 4, block = 8, frame_cap = 300, workers = 64, solo_codec_threads = 4;
  int max_chars = 256, min_chunk_chars = 20;
  bool watermark = true;
};

struct Req {
  uint64_t id = 0;
  std::string text;
  int voice = 0;
  bool has_seed = false;
  uint64_t seed = 0;
  float temperature = 0.8f, top_p = 0.95f, rep_pen = 1.2f;
  int top_k = 25;
  int max_chars = 256;
  bool f32 = false;
  bool watermark = true;
  std::atomic<bool> cancelled{false};
  int64_t samples_out = 0;
  int32_t chunk_index = 0;
};

class VieneuCpu final : public vc::ModelInstance {
 public:
  ~VieneuCpu() override { shutdown(); }

  static Status create(const LoadContext& ctx, std::unique_ptr<ModelInstance>* out) {
    std::unique_ptr<VieneuCpu> m(new VieneuCpu());
    m->sink_ = ctx.sink;
    Status st = m->init(ctx);
    if (!st.ok()) return st;
    *out = std::move(m);
    return Status::Ok();
  }

  void info(mm_model_info* out) const override {
    out->task = MM_TASK_TTS;
    out->caps = MM_CAP_TTS | MM_CAP_STREAM_AUDIO_OUT | MM_CAP_CROSS_REQUEST_BATCHING | MM_CAP_BATCH_INVARIANT |
                MM_CAP_SEEDED_DETERMINISM | (opt_.watermark ? MM_CAP_MARKING : 0u);
    out->sample_rate = kRate;
    out->precision_tier = MM_TIER_X;
    std::snprintf(out->name, sizeof out->name, "%s", "vieneu-v3-turbo");
    std::snprintf(out->revision, sizeof out->revision, "%s", "61b85e3d937fbbacb387714180e8182823512523");
    std::snprintf(out->backend, sizeof out->backend, "%s", "vcn-x86");
    out->host_bytes = host_bytes_;
  }

  std::string stats_json() const override {
    double s[8] = {0};
    if (lm_) vcvn_stats(lm_, s);
    char buf[512];
    std::snprintf(buf, sizeof buf,
                  "{\"active_requests\":%d,\"queued_requests\":%zu,\"lm_prefill_s\":%.3f,\"lm_backbone_s\":%.3f,"
                  "\"lm_acoustic_s\":%.3f,\"lm_ticks\":%.0f,\"lm_row_frames\":%.0f,\"lm_prefills\":%.0f,"
                  "\"completed\":%llu,\"cancelled\":%llu,\"failed\":%llu}",
                  active_.load(), queue_size(), s[0], s[1], s[2], s[5], s[6], s[7],
                  (unsigned long long)completed_.load(), (unsigned long long)cancelled_n_.load(),
                  (unsigned long long)failed_.load());
    return buf;
  }

  Status tts_submit(const RequestHandle& h, const mm_tts_params& p) override {
    if (stopping_) return Status::Error(MM_ERR_NOT_READY, "model is unloading");
    if (p.format != MM_FORMAT_PCM && p.format != MM_FORMAT_F32)
      return Status::Error(MM_ERR_UNSUPPORTED, "vieneu-v3-turbo emits pcm (s16le) or f32 at 48 kHz", "response_format");
    if (!p.text || p.text_len == 0) return Status::Error(MM_ERR_INVALID_REQUEST, "input is empty", "input");
    if (p.speed != 0.0 && p.speed != 1.0)
      return Status::Error(MM_ERR_UNSUPPORTED, "vieneu-v3-turbo has no speed control", "speed");
    if (p.marking == MM_MARKING_METADATA)
      return Status::Error(MM_ERR_UNSUPPORTED, "vieneu-v3-turbo marks with the upstream Perth watermark", "marking");
    if (p.sampler.present & (MM_SAMPLER_HAS_MIN_P | MM_SAMPLER_HAS_CFG_SCALE | MM_SAMPLER_HAS_PRESET))
      return Status::Error(MM_ERR_UNSUPPORTED, "vieneu-v3-turbo samples with temperature/top_k/top_p/repetition_penalty",
                           "sampler");
    auto r = std::make_unique<Req>();
    r->id = h.id;
    r->text.assign(p.text, p.text_len);
    if (p.voice == 0) {
      r->voice = default_voice_;
    } else if (p.voice >= 1 && p.voice <= voices_.size()) {
      r->voice = int(p.voice) - 1;
    } else {
      return Status::Error(MM_ERR_INVALID_VOICE, "unknown voice", "voice");
    }
    if (p.flags & MM_REQ_SEED) {
      r->has_seed = true;
      r->seed = p.seed;
    }
    const mm_sampler& s = p.sampler;
    if (s.present & MM_SAMPLER_HAS_TEMPERATURE) r->temperature = float(s.temperature);
    if (s.present & MM_SAMPLER_HAS_TOP_P) r->top_p = float(s.top_p);
    if (s.present & MM_SAMPLER_HAS_TOP_K) r->top_k = int(s.top_k);
    if (s.present & MM_SAMPLER_HAS_REPETITION_PENALTY) r->rep_pen = float(s.repetition_penalty);
    if (!(r->temperature >= 0.f && r->temperature <= 2.f))
      return Status::Error(MM_ERR_INVALID_REQUEST, "temperature must be in [0, 2]", "temperature");
    if (!(r->top_p > 0.f && r->top_p <= 1.f)) return Status::Error(MM_ERR_INVALID_REQUEST, "top_p must be in (0, 1]", "top_p");
    if (r->top_k < 1 || r->top_k > 1024) return Status::Error(MM_ERR_INVALID_REQUEST, "top_k must be in [1, 1024]", "top_k");
    if (!(r->rep_pen >= 1.f && r->rep_pen <= 2.f))
      return Status::Error(MM_ERR_INVALID_REQUEST, "repetition_penalty must be in [1, 2]", "repetition_penalty");
    r->max_chars = opt_.max_chars;
    if (p.control_json && *p.control_json) {
      vc::json::Value c;
      std::string perr;
      if (!vc::json::parse(p.control_json, &c, &perr) || !c.is_object())
        return Status::Error(MM_ERR_INVALID_REQUEST, "control must be a JSON object", "control");
      for (const auto& m : c.obj) {
        if (m.first == "max_chars" && m.second.is_number() && m.second.num >= 64 && m.second.num <= 512) {
          r->max_chars = int(m.second.num);
        } else {
          return Status::Error(MM_ERR_UNSUPPORTED, "unknown or invalid control '" + m.first + "' (supported: max_chars 64..512)",
                               "control");
        }
      }
    }
    r->f32 = p.format == MM_FORMAT_F32;
    r->watermark = opt_.watermark && p.marking != MM_MARKING_NONE;
    {
      std::lock_guard<std::mutex> lk(mu_);
      if (live_.size() >= size_t(max_admitted_))
        return Status::Error(MM_ERR_OVERLOADED, "vieneu-v3-turbo: too many requests in flight");
      Req* raw = r.get();
      live_[h.id] = raw;
      queue_.push_back(std::move(r));
    }
    cv_.notify_one();
    return Status::Ok();
  }

  Status cancel(uint64_t id, int32_t) override {
    std::lock_guard<std::mutex> lk(mu_);
    auto it = live_.find(id);
    if (it != live_.end()) it->second->cancelled = true;
    return Status::Ok();
  }

  Status voice_lookup(const char* name, uint64_t* out) override {
    const std::string n = name ? name : "";
    for (size_t i = 0; i < voices_.size(); ++i) {
      if (voices_[i].name == n) return *out = i + 1, Status::Ok();
      for (const auto& a : voices_[i].aliases)
        if (a == n) return *out = i + 1, Status::Ok();
    }
    return Status::Error(MM_ERR_VOICE_NOT_FOUND, "unknown voice '" + n + "'", "voice");
  }
  Status voice_info(uint64_t v, mm_voice_info* out) override {
    if (v < 1 || v > voices_.size()) return Status::Error(MM_ERR_INVALID_VOICE, "unknown voice", "voice");
    out->kind = 0;
    std::snprintf(out->name, sizeof out->name, "%s", voices_[v - 1].name.c_str());
    std::snprintf(out->language, sizeof out->language, "%s", "vi");
    return Status::Ok();
  }
  Status voices_json(std::string* out) override {
    std::string o = "[";
    for (size_t i = 0; i < voices_.size(); ++i) {
      o += std::string(i ? "," : "") + "{\"name\":" + vc::json::quote(voices_[i].name) + ",\"language\":\"vi\",\"aliases\":[";
      for (size_t a = 0; a < voices_[i].aliases.size(); ++a) o += (a ? "," : "") + vc::json::quote(voices_[i].aliases[a]);
      o += std::string("],\"default\":") + (int(i) == default_voice_ ? "true" : "false") + "}";
    }
    *out = o + "]";
    return Status::Ok();
  }

  void shutdown() override {
    {
      std::lock_guard<std::mutex> lk(mu_);
      if (stopping_ && workers_.empty()) return;
      stopping_ = true;
      for (auto& kv : live_) kv.second->cancelled = true;
    }
    cv_.notify_all();
    for (auto& t : workers_) t.join();
    workers_.clear();
    // requests still queued: terminal DONE (cancelled)
    std::deque<std::unique_ptr<Req>> left;
    {
      std::lock_guard<std::mutex> lk(mu_);
      left.swap(queue_);
    }
    for (auto& r : left) finish(*r, Status::Error(MM_ERR_CANCELLED, "model unloaded"));
    solo_.reset();
    if (lm_) vcvn_destroy(lm_), lm_ = nullptr;
    if (fe_) vnfe_destroy(fe_), fe_ = nullptr;
  }

  // Synthesis of one request without publishing (warm-up and tools): returns the PCM float samples.
  Status synth_collect(const std::string& text, std::vector<float>* pcm) {
    Req r;
    r.text = text;
    r.voice = default_voice_;
    r.max_chars = opt_.max_chars;
    r.watermark = opt_.watermark;
    return run(r, [&](const float* x, size_t n) { pcm->insert(pcm->end(), x, x + n); });
  }

 private:
  VieneuCpu() = default;

  size_t queue_size() const {
    std::lock_guard<std::mutex> lk(mu_);
    return queue_.size();
  }

  Status init(const LoadContext& ctx) {
    if (!ctx.desc || !ctx.desc->pack) return Status::Error(MM_ERR_INVALID_ARGUMENT, "vieneu-cpu needs a pack directory", "pack");
    const std::string dir = ctx.desc->pack;
    vc::json::Value o;
    std::string perr;
    if (!vc::json::parse(ctx.options_json.empty() ? "{}" : ctx.options_json, &o, &perr))
      return Status::Error(MM_ERR_INVALID_ARGUMENT, "options_json: " + perr, "options_json");
    // A shared copy named by an option replaces the pack's own file, for loading and for the manifest check.
    const auto pack_file = [&](const std::string& name) {
      if (name == "sea_g2p.bin") return o.string_or("sea_g2p_bin", dir + "/" + name);
      if (name == "perth.vcpk" || name == "perth.gguf") return o.string_or("perth", dir + "/" + name);
      return dir + "/" + name;
    };
    // Pack integrity: with mm_model_desc.sha256 (the sha256 of manifest.json), check it and every file it lists.
    if (ctx.desc->sha256 && *ctx.desc->sha256) {
      bool ok = false;
      const std::string got = Sha256::file(dir + "/manifest.json", &ok);
      if (!ok || got != ctx.desc->sha256)
        return Status::Error(MM_ERR_INVALID_ARGUMENT, "pack manifest sha256 mismatch (" + got + ")", "sha256");
      std::ifstream mf(dir + "/manifest.json");
      std::stringstream ms;
      ms << mf.rdbuf();
      vc::json::Value m;
      std::string merr;
      const vc::json::Value* files = nullptr;
      if (!vc::json::parse(ms.str(), &m, &merr) || !(files = m.get("files")) || !files->is_object())
        return Status::Error(MM_ERR_INVALID_ARGUMENT, "pack manifest.json: no files map", "pack");
      for (const auto& f : files->obj) {
        const std::string h = Sha256::file(pack_file(f.first), &ok);
        if (!ok || !f.second.is_string() || h != f.second.str)
          return Status::Error(MM_ERR_INVALID_ARGUMENT, "pack file sha256 mismatch: " + f.first, "pack");
      }
    }
    opt_.lm_cpus = o.string_or("lm_cpus", opt_.lm_cpus);
    opt_.worker_cpus = o.string_or("worker_cpus", opt_.worker_cpus);
    opt_.max_rows = int(o.number_or("max_rows", opt_.max_rows));
    opt_.max_pos = int(o.number_or("max_pos", opt_.max_pos));
    opt_.leadin = int(o.number_or("leadin", opt_.leadin));
    opt_.block = int(o.number_or("block", opt_.block));
    opt_.frame_cap = int(o.number_or("frame_cap", opt_.frame_cap));
    opt_.workers = int(o.number_or("workers", opt_.workers));
    opt_.solo_codec_threads = int(o.number_or("solo_codec_threads", vc::platform::within_cpu_limit(opt_.solo_codec_threads)));
    opt_.max_chars = int(o.number_or("max_chars", opt_.max_chars));
    opt_.min_chunk_chars = int(o.number_or("min_chunk_chars", opt_.min_chunk_chars));
    opt_.watermark = o.bool_or("watermark", opt_.watermark);
    max_admitted_ = int(o.number_or("max_admitted", 1024));
    if (opt_.leadin < 1 || opt_.block < 1 || opt_.workers < 1 || opt_.max_rows < 1 || opt_.frame_cap < 1)
      return Status::Error(MM_ERR_INVALID_ARGUMENT, "options: leadin, block, workers, max_rows, frame_cap must be >= 1",
                           "options_json");
    worker_cpus_ = parse_cpus(opt_.worker_cpus);
    // model config
    {
      std::ifstream f(dir + "/model.json");
      std::stringstream ss;
      ss << f.rdbuf();
      vc::json::Value c;
      if (!f || !vc::json::parse(ss.str(), &c, &perr))
        return Status::Error(MM_ERR_INVALID_ARGUMENT, "pack model.json: " + perr, "pack");
      cfg_.audio_pad = int(c.number_or("audio_pad_token_id", -1));
      cfg_.tps = int(c.number_or("text_prompt_start_token_id", -1));
      cfg_.tpe = int(c.number_or("text_prompt_end_token_id", -1));
      cfg_.ref_slot = int(c.number_or("audio_ref_slot_token_id", -1));
      cfg_.style_id = int(c.number_or("default_style_token_id", 16));
      if (cfg_.audio_pad < 0 || cfg_.tps < 0 || cfg_.tpe < 0 || cfg_.ref_slot < 0 ||
          int(c.number_or("n_vq", 0)) != kNvq || int(c.number_or("hidden_size", 0)) != kHidden)
        return Status::Error(MM_ERR_INVALID_ARGUMENT, "pack model.json: unexpected config", "pack");
    }
    // embeddings for the prompt rows (bf16-exact tables of the LM pack, widened exactly)
    {
      std::string err;
      if (!lmpack_.open(vcpk_file(dir, "vieneu-cpu"), &err)) return Status::Error(MM_ERR_INVALID_ARGUMENT, err, "pack");
      emb_text_ = lmpack_.data<uint16_t>("emb.text", size_t(419) * kHidden, &err);
      emb_audio_ = lmpack_.data<uint16_t>("emb.audio", size_t(kNvq) * 1024 * kHidden, &err);
      if (!emb_text_ || !emb_audio_) return Status::Error(MM_ERR_INVALID_ARGUMENT, "LM pack: " + err, "pack");
    }
    // voices
    {
      std::string err;
      Vcpk vp;
      if (!vp.open(vcpk_file(dir, "voices"), &err)) return Status::Error(MM_ERR_INVALID_ARGUMENT, err, "pack");
      std::ifstream f(dir + "/voices.tsv");
      std::string line;
      default_voice_ = 0;
      while (std::getline(f, line)) {
        if (line.empty()) continue;
        std::vector<std::string> col;
        std::stringstream ls(line);
        std::string c;
        while (std::getline(ls, c, '\t')) col.push_back(c);
        if (col.size() < 4) return Status::Error(MM_ERR_INVALID_ARGUMENT, "voices.tsv: bad line", "pack");
        Voice v;
        const int idx = std::stoi(col[0]);
        v.name = col[1];
        std::stringstream as(col[2]);
        while (std::getline(as, c, '|'))
          if (!c.empty()) v.aliases.push_back(c);
        const std::string pre = "v." + std::to_string(idx) + ".";
        const int32_t* ha = vp.data<int32_t>(pre + "has_anchor", 1, &err);
        const float* an = vp.data<float>(pre + "anchor", kHidden, &err);
        const auto* ce = vp.find(pre + "codes");
        if (!ha || !an || !ce || ce->ndim != 2 || ce->shape[1] != kNvq)
          return Status::Error(MM_ERR_INVALID_ARGUMENT, "voices pack: " + err, "pack");
        v.has_anchor = ha[0] != 0;
        v.anchor.assign(an, an + kHidden);
        v.ref_frames = int(ce->shape[0]);
        const int32_t* cd = vp.data<int32_t>(pre + "codes", size_t(v.ref_frames) * kNvq, &err);
        if (!cd && v.ref_frames) return Status::Error(MM_ERR_INVALID_ARGUMENT, "voices pack: " + err, "pack");
        if (cd) v.codes.assign(cd, cd + size_t(v.ref_frames) * kNvq);
        if (col[3] == "1") default_voice_ = int(voices_.size());
        voices_.push_back(std::move(v));
      }
      if (voices_.empty()) return Status::Error(MM_ERR_INVALID_ARGUMENT, "voices.tsv: no voices", "pack");
    }
    // frontend, codec, Perth
    fe_ = vnfe_create(pack_file("sea_g2p.bin").c_str(), (dir + "/tokenizer.json").c_str());
    if (!fe_) return Status::Error(MM_ERR_INVALID_ARGUMENT, std::string("frontend: ") + vnfe_last_error(), "pack");
    std::string err;
    codec_ = vcmc::Codec::load(vcpk_file(dir, "moss-codec"), &err);
    if (!codec_) return Status::Error(MM_ERR_INVALID_ARGUMENT, "codec: " + err, "pack");
    perth_ = Perth::load(o.string_or("perth", vcpk_file(dir, "perth")), &err);
    if (!perth_) return Status::Error(MM_ERR_INVALID_ARGUMENT, "perth: " + err, "pack");
    // LM (its scheduler + pool pin themselves to lm_cpus)
    std::vector<int> lm = parse_cpus(opt_.lm_cpus);
    if (const size_t allowed = vc::platform::within_cpu_limit(int(lm.size())); lm.size() > allowed) lm.resize(allowed);
    lm_ = vcvn_create(vcpk_file(dir, "vieneu-cpu").c_str(), lm.data(), int(lm.size()), opt_.max_rows, opt_.max_pos);
    if (!lm_) return Status::Error(MM_ERR_INVALID_ARGUMENT, std::string("LM: ") + vcvn_last_error(), "pack");
    const std::string acoustic = o.string_or("acoustic_pack", "");  // BF16 precision: the CUDA pack
    if (!acoustic.empty() && vcvn_load_acoustic(lm_, acoustic.c_str()) != 0)
      return Status::Error(MM_ERR_INVALID_ARGUMENT, std::string("acoustic_pack: ") + vcvn_last_error(), "acoustic_pack");
    if (opt_.solo_codec_threads > 1) solo_ = std::make_unique<PoolPar>(opt_.solo_codec_threads, worker_cpus_);
    host_bytes_ = lmpack_.bytes() + codec_->weight_bytes();
    // Off by default: synthesizing at load costs seconds, and the first request is as fast without it.
    if (o.bool_or("warmup", false)) {
      std::vector<float> pcm;
      Status st = synth_collect("Xin chào.", &pcm);
      if (!st.ok()) return Status::Error(MM_ERR_INTERNAL, "warm-up failed: " + st.message);
    }
    for (int i = 0; i < opt_.workers; ++i)
      workers_.emplace_back([this] {
        pin_to(worker_cpus_);
        worker();
      });
    return Status::Ok();
  }

  void worker() {
    for (;;) {
      std::unique_ptr<Req> r;
      {
        std::unique_lock<std::mutex> lk(mu_);
        cv_.wait(lk, [&] { return stopping_ || !queue_.empty(); });
        if (queue_.empty()) return;  // stopping
        r = std::move(queue_.front());
        queue_.pop_front();
      }
      active_.fetch_add(1);
      Status st = run(*r, [&](const float* x, size_t n) { publish_audio(*r, x, n); });
      active_.fetch_sub(1);
      finish(*r, st);
    }
  }

  void finish(Req& r, const Status& st) {
    {
      std::lock_guard<std::mutex> lk(mu_);
      live_.erase(r.id);
    }
    EventRecord ev;
    ev.kind = MM_EVENT_DONE;
    ev.status = st.code;
    if (!st.ok()) {
      ev.has_error = true;
      vc::fill_error(st, &ev.error);
      (st.code == MM_ERR_CANCELLED ? cancelled_n_ : failed_).fetch_add(1);
    } else {
      completed_.fetch_add(1);
    }
    if (r.id) sink_->publish(r.id, std::move(ev));
  }

  void publish_audio(Req& r, const float* x, size_t n) {
    if (n == 0) return;
    EventRecord ev;
    ev.kind = MM_EVENT_AUDIO;
    ev.sample_rate = kRate;
    ev.samples = int32_t(n);
    ev.sample_begin = r.samples_out;
    ev.chunk_index = r.chunk_index++;
    if (r.f32) {
      ev.data.resize(n * 4);
      std::memcpy(ev.data.data(), x, n * 4);
    } else {
      ev.data.resize(n * 2);
      int16_t* o = reinterpret_cast<int16_t*>(ev.data.data());
      for (size_t i = 0; i < n; ++i) {  // numpy: (x * 32767).clip(-32768, 32767).astype('<i2') (truncation)
        float v = x[i] * 32767.0f;
        v = v < -32768.0f ? -32768.0f : (v > 32767.0f ? 32767.0f : v);
        o[i] = int16_t(v);
      }
    }
    r.samples_out += int64_t(n);
    sink_->publish(r.id, std::move(ev));
  }

  // Prompt embeddings: onnx_runtime_lite._build_rows + _embed_rows (fp32, the same add order:
  // text row, then codebooks 0..15 each multiplied by its valid flag, then the anchor).
  void embed_rows(const int32_t* ids, int n_ids, const Voice& v, std::vector<float>& emb, int* T_out) const {
    std::vector<int32_t> text;
    text.reserve(n_ids + 3);
    text.push_back(cfg_.style_id);
    text.push_back(cfg_.tps);
    text.insert(text.end(), ids, ids + n_ids);
    text.push_back(cfg_.tpe);
    const int Tt = int(text.size()), T = Tt + v.ref_frames;
    emb.assign(size_t(T) * kHidden, 0.f);
    auto bf = [](uint16_t h) {
      uint32_t u = uint32_t(h) << 16;
      float f;
      std::memcpy(&f, &u, 4);
      return f;
    };
    for (int t = 0; t < T; ++t) {
      float* e = emb.data() + size_t(t) * kHidden;
      const int tok = t < Tt ? text[t] : cfg_.ref_slot;
      const uint16_t* te = emb_text_ + size_t(tok) * kHidden;
      for (int d = 0; d < kHidden; ++d) e[d] = bf(te[d]);
      for (int ch = 0; ch < kNvq; ++ch) {
        const int code = t < Tt ? cfg_.audio_pad : v.codes[size_t(t - Tt) * kNvq + ch];
        const bool valid = code != cfg_.audio_pad;
        const uint16_t* ae = emb_audio_ + (size_t(ch) * 1024 + size_t(valid ? code : 0)) * kHidden;
        const float m = valid ? 1.0f : 0.0f;
        for (int d = 0; d < kHidden; ++d) e[d] = e[d] + bf(ae[d]) * m;
      }
      if (v.has_anchor)
        for (int d = 0; d < kHidden; ++d) e[d] = e[d] + v.anchor[d];
    }
    *T_out = T;
  }

  Status run(Req& r, const std::function<void(const float*, size_t)>& emit) {
    const Voice& v = voices_[r.voice];
    vnfe_result* fr = vnfe_prepare(fe_, r.text.c_str(), r.max_chars, opt_.min_chunk_chars);
    if (!fr) return Status::Error(MM_ERR_INVALID_REQUEST, std::string("frontend: ") + vnfe_last_error(), "input");
    std::unique_ptr<vnfe_result, void (*)(vnfe_result*)> frg(fr, vnfe_result_free);
    const int nchunks = vnfe_result_count(fr);
    std::vector<float> emb, last_out, sub, stereo_unused;
    std::vector<int32_t> frames(size_t(opt_.frame_cap) * kNvq), buf;
    bool have_last = false;
    for (int ci = 0; ci < nchunks; ++ci) {
      if (r.cancelled) return Status::Error(MM_ERR_CANCELLED, "cancelled");
      vnfe_chunk ch{};
      vnfe_result_chunk(fr, ci, &ch);
      int T = 0;
      embed_rows(ch.ids, ch.n_ids, v, emb, &T);
      if (T + opt_.frame_cap + 8 > opt_.max_pos)
        return Status::Error(MM_ERR_INVALID_REQUEST, "chunk too long for max_pos", "input");
      const uint64_t seed = r.has_seed ? r.seed * 1000003ull + uint64_t(ci)
                                       : (uint64_t(crc32_bytes(ch.text)) << 8 | uint64_t(ci));
      const int maxf = std::min(opt_.frame_cap, ch.max_frames);
      const int64_t rid = vcvn_submit(lm_, emb.data(), T, v.has_anchor ? v.anchor.data() : nullptr, r.temperature,
                                      r.top_k, r.top_p, r.rep_pen, 64, maxf, seed);
      if (rid <= 0) return Status::Error(MM_ERR_INTERNAL, std::string("LM submit failed: ") + vcvn_last_error());
      vcmc::StreamPtr cs = codec_->new_stream();
      buf.clear();
      int target = opt_.leadin;
      bool first = true;
      int done = 0;
      Status st = Status::Ok();
      for (;;) {
        if (r.cancelled) {
          st = Status::Error(MM_ERR_CANCELLED, "cancelled");
          break;
        }
        // 20 ms poll slices: a cancel is seen within one slice (plus at most one codec block)
        const int n = vcvn_poll(lm_, rid, frames.data(), opt_.frame_cap, &done, 20);
        if (n < 0) {
          st = Status::Error(MM_ERR_INTERNAL, "LM poll failed");
          break;
        }
        buf.insert(buf.end(), frames.begin(), frames.begin() + size_t(n) * kNvq);
        while (int(buf.size() / kNvq) >= target || (done && !buf.empty())) {
          if (r.cancelled) {
            st = Status::Error(MM_ERR_CANCELLED, "cancelled");
            break;
          }
          const int take = std::min(target, int(buf.size() / kNvq));
          sub.assign(size_t(take) * vcmc::kSamplesPerFrame, 0.f);
          vcmc::SerialPar serial;
          vcmc::Par& par = (solo_ && active_.load() <= 1) ? static_cast<vcmc::Par&>(*solo_) : serial;
          codec_->decode(*cs, buf.data(), take, sub.data(), nullptr, par);
          buf.erase(buf.begin(), buf.begin() + size_t(take) * kNvq);
          target = opt_.block;
          if (first && have_last) {
            const long pad = pause_pad_samples(last_out, sub, ch.pause_before_s);
            if (pad > 0) {
              std::vector<float> z(size_t(pad), 0.f);
              emit(z.data(), z.size());
            }
          }
          first = false;
          last_out = sub;
          have_last = true;
          if (r.watermark) {
            std::string err;
            if (!perth_->apply48k(sub, &err)) {
              st = Status::Error(MM_ERR_INTERNAL, "watermark: " + err);
              break;
            }
          }
          emit(sub.data(), sub.size());
        }
        if (!st.ok() || done) break;
      }
      vcvn_release(lm_, rid);
      if (!st.ok()) return st;
    }
    return Status::Ok();
  }

  EventSink* sink_ = nullptr;
  Options opt_;
  ModelCfg cfg_;
  std::vector<int> worker_cpus_;
  Vcpk lmpack_;
  const uint16_t* emb_text_ = nullptr;
  const uint16_t* emb_audio_ = nullptr;
  std::vector<Voice> voices_;
  int default_voice_ = 0;
  vnfe* fe_ = nullptr;
  std::unique_ptr<vcmc::Codec> codec_;
  std::unique_ptr<Perth> perth_;
  vcvn_engine* lm_ = nullptr;
  std::unique_ptr<PoolPar> solo_;
  uint64_t host_bytes_ = 0;
  int max_admitted_ = 1024;

  mutable std::mutex mu_;
  std::condition_variable cv_;
  std::deque<std::unique_ptr<Req>> queue_;
  std::unordered_map<uint64_t, Req*> live_;
  std::vector<std::thread> workers_;
  bool stopping_ = false;
  std::atomic<int> active_{0};
  std::atomic<uint64_t> completed_{0}, cancelled_n_{0}, failed_{0};
};

}  // namespace

Status load_cpu(const LoadContext& ctx, std::unique_ptr<ModelInstance>* out) { return VieneuCpu::create(ctx, out); }

}  // namespace vc::vieneu

// "chatterbox-turbo" CPU backend (lanes.json backend cpu-avx2, lane cpu-zen2-6c; owner turbo-cpu): Chatterbox Turbo
// on x86-64 AVX2 CPUs, FP32 X tier, no Python in the serving path. Self-driven (own T3 scheduler and render threads,
// src/engine.h). Loaded through the shared models/turbo/plugin.cc (vc::turbo::load_cpu) or, in builds that use
// cpu/CMakeLists.txt, through plugin_cpu.cc.
//
// load options (options_json, all optional):
//   {"t3_cpus": [8,9,10,11], "render_cpus": [0,...], "render_cpus_busy": [...], "slots": 16, "cap": 1600,
//    "t3_gguf": "/path/chatterbox-turbo-q8_0.gguf",   (T3 from the GGUF, matrices kept in Q8_0)
//    "render_bf16": false, (approximation, aarch64 + BF16: render linears + estimator attention on BFMMLA, FP32 accumulation)
//    "t3_int8": false,   (approximation, aarch64 + dotprod: T3 GEMVs with int8 activations like ggml's q8_0 x q8_0)
//    "thp_off": true}   (default true on Android: disable transparent huge pages for this process before loading;
//                        kernels with THP=always, e.g. the Galaxy S25, otherwise back sparse heap ranges with whole
//                        2 MiB pages: peak RSS 1,041 -> 802 MiB on the S25; false keeps the process setting)
// render_cpus_busy: render team used while T3 is decoding other requests (CPUs disjoint from t3_cpus).
// Defaults: render team = one logical CPU per physical core; T3 team = the SMT siblings of the first min(4, cores)
// cores. Without SMT siblings (or unreadable topology): render team = every allowed CPU, T3 team = the first 4.
// Model pack: desc->pack = the .vcpack file (tools/make_pack.py) or a directory holding turbo-cpu.vcpack.
#include <sched.h>
#include <sys/stat.h>
#if defined(__APPLE__)
#include <sys/sysctl.h>
#endif
#include <unistd.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <limits>
#include <map>
#include <memory>
#include <mutex>
#include <random>
#include <string>

#include "../../../core/platform/include/vc/platform/usable_cpus.h"
#include "../backend.h"
#include "src/engine.h"
#include "src/platform.h"
#include "vc/model.h"
#include "vc/registry.h"

namespace {

using vc::EventRecord;
using vc::Status;
using vc::turbo_cpu::Engine;
using vc::turbo_cpu::EngineOptions;
using vc::turbo_cpu::Job;
using vc::turbo_cpu::Json;

constexpr int kRate = 24000;
#if defined(__aarch64__)
constexpr const char* kBackend = "turbo-arm64";  // lanes.json backend (Android and Apple arm64)
#else
constexpr const char* kBackend = "cpu-avx2";
#endif
constexpr const char* kVoice = "default";

EventRecord done_event(int32_t status, const std::string& message) {
  EventRecord ev;
  ev.kind = MM_EVENT_DONE;
  ev.status = status;
  if (status != MM_OK) {
    vc::fill_error(Status::Error(status, message.empty() ? "failed" : message), &ev.error);
    ev.has_error = true;
  }
  return ev;
}

#if defined(__ANDROID__)
// Android default placement: fastest cores first (sysfs cpu_capacity, then the higher CPU id; Android SoCs number the
// big cores last). Ascending ids put the T3 decode team on the Galaxy S25's cluster 0, whose per-core peak is
// 0.39-0.40x the prime core's (opt-chatterbox-1 isa_peak). On the S25 this gives T3 [7,6,5,4,3,2] and render [7..0],
// the placement every published S25 row was measured with.
std::vector<int> fastest_first(const std::vector<int>& cpus) {
  std::vector<std::pair<long, int>> v;  // (capacity, cpu); capacity 0 when unreadable
  for (int c : cpus) {
    long cap = 0;
    if (FILE* f = std::fopen(("/sys/devices/system/cpu/cpu" + std::to_string(c) + "/cpu_capacity").c_str(), "r")) {
      if (std::fscanf(f, "%ld", &cap) != 1) cap = 0;
      std::fclose(f);
    }
    v.emplace_back(cap, c);
  }
  std::sort(v.rbegin(), v.rend());
  std::vector<int> out;
  for (const auto& p : v) out.push_back(p.second);
  return out;
}
#endif

std::vector<int> allowed_cpus() {
  std::vector<int> v;
#if defined(__linux__)
  cpu_set_t set;
  CPU_ZERO(&set);
  if (sched_getaffinity(0, sizeof(set), &set) == 0)
    for (int i = 0; i < CPU_SETSIZE; ++i)
      if (CPU_ISSET(i, &set)) v.push_back(i);
#else  // macOS: no affinity API; the ids only size the teams (mm_pin_thread ignores them)
  long n = 0;
#if defined(__APPLE__)  // leave the efficiency tier out: 6 of 12 cores on M6 (2 Super + 4 Performance) measured best
  int levels = 0;
  size_t sz = sizeof(levels);
  if (sysctlbyname("hw.nperflevels", &levels, &sz, nullptr, 0) == 0)
    for (int i = 0; i + 1 < levels; ++i) {
      char name[40];
      int c = 0;
      sz = sizeof(c);
      std::snprintf(name, sizeof(name), "hw.perflevel%d.logicalcpu", i);
      if (sysctlbyname(name, &c, &sz, nullptr, 0) == 0) n += c;
    }
#endif
  if (n <= 0) n = sysconf(_SC_NPROCESSORS_ONLN);
  for (long i = 0; i < n; ++i) v.push_back(static_cast<int>(i));
#endif
  return v;
}

// Default placement: a render that overlaps a decode must not share a logical CPU with it. With render threads on
// every logical CPU the OS time-sliced them against the T3 threads at 2 users (Ryzen 5 3600, 2 x 300 s: p95 arrival
// RTF 1.037 vs 0.970 with T3 on the SMT siblings). T3 is memory-bound, so an SMT sibling costs it nothing measurable.
void default_cpus(const std::vector<int>& all, std::vector<int>* render, std::vector<int>* t3) {
  std::map<std::pair<int, int>, std::vector<int>> by_core;  // (package, core) -> logical CPUs, ascending
  bool ok = true;
  for (int c : all) {
    auto topo = [c, &ok](const char* f) {
      std::ifstream s("/sys/devices/system/cpu/cpu" + std::to_string(c) + "/topology/" + f);
      int v = -1;
      if (!(s >> v)) ok = false;
      return v;
    };
    const int pkg = topo("physical_package_id");
    by_core[{pkg, topo("core_id")}].push_back(c);
  }
  std::vector<std::vector<int>> cores;
  for (auto& kv : by_core) cores.push_back(kv.second);
  std::sort(cores.begin(), cores.end());  // by first logical CPU
  const size_t want = std::min<size_t>(4, cores.size());
  std::vector<int> r, t;
  for (const auto& v : cores) {
    r.push_back(v[0]);
    if (v.size() > 1 && t.size() < want) t.push_back(v[1]);
  }
  if (ok && want > 0 && t.size() == want) {
    *render = r;
    *t3 = t;
    return;
  }
  *render = all;
  t3->assign(all.begin(), all.begin() + std::min<size_t>(4, all.size()));
}

class TurboInstance final : public vc::ModelInstance {
 public:
  TurboInstance(vc::EventSink* sink, uint32_t engine_flags, std::unique_ptr<Engine> e, std::string sha, int slots)
      : sink_(sink), flags_(engine_flags), eng_(std::move(e)), sha_(std::move(sha)), slots_(slots) {}
  ~TurboInstance() override { shutdown(); }

  void info(mm_model_info* out) const override {
    out->task = MM_TASK_TTS;
    out->caps = MM_CAP_TTS | MM_CAP_CROSS_REQUEST_BATCHING | MM_CAP_BATCH_INVARIANT | MM_CAP_SEEDED_DETERMINISM |
                (eng_->marks() ? MM_CAP_MARKING : 0);
    out->sample_rate = kRate;
    out->precision_tier = MM_TIER_X;
    std::snprintf(out->backend, sizeof out->backend, "%s", kBackend);
    std::snprintf(out->sha256, sizeof out->sha256, "%s", sha_.c_str());
  }
  std::string stats_json() const override { return eng_->stats_json(); }

  Status tts_submit(const vc::RequestHandle& h, const mm_tts_params& p) override {
    if (p.format != MM_FORMAT_PCM && p.format != MM_FORMAT_F32)
      return Status::Error(MM_ERR_INVALID_RESPONSE_FORMAT, "chatterbox-turbo emits pcm or f32", "response_format");
    if (!p.text || p.text_len == 0) return Status::Error(MM_ERR_INVALID_INPUT, "input must not be blank", "input");
    if (p.voice != MM_INVALID_ID && p.voice != 1) return Status::Error(MM_ERR_INVALID_VOICE, "unknown voice", "voice");
    if (p.speed != 0.0 && p.speed != 1.0)
      return Status::Error(MM_ERR_UNSUPPORTED, "speed is not supported by chatterbox-turbo", "speed");
    if (p.control_json && p.control_json[0] && std::strcmp(p.control_json, "{}") != 0)
      return Status::Error(MM_ERR_UNSUPPORTED, "this model takes no controls: leave control out", "control_json");
    bool watermark = eng_->marks();
    if (p.marking == MM_MARKING_NONE) {
      if (!(flags_ & MM_CFG_LAB)) return Status::Error(MM_ERR_UNSUPPORTED, "marking none needs a lab engine", "marking");
      watermark = false;
    } else if (p.marking == MM_MARKING_METADATA) {
      watermark = false;
    }
    auto job = std::make_shared<Job>();
    job->id = h.id;
    std::string err;
    if (!eng_->prepare(std::string(p.text, p.text_len), &job->text_tokens, &err))
      return Status::Error(err.find("too long") != std::string::npos ? MM_ERR_REQUEST_TOO_LARGE : MM_ERR_INVALID_INPUT,
                           err, "input");
    job->seed = (p.flags & MM_REQ_SEED) ? p.seed : seed_source();
    const mm_sampler& requested = p.sampler;
    if (requested.present) {
      if (requested.present & (MM_SAMPLER_HAS_CFG_SCALE | MM_SAMPLER_HAS_PRESET))
        return Status::Error(MM_ERR_UNSUPPORTED, "Chatterbox Turbo has no sampler preset or CFG scale", "sampler");
      if ((requested.present & MM_SAMPLER_HAS_MIN_P) && requested.min_p != 0.0)
        return Status::Error(MM_ERR_UNSUPPORTED, "Chatterbox Turbo does not use min_p", "min_p");
      auto sampling = eng_->sampling(job->seed);
      if ((requested.present & MM_SAMPLER_HAS_MAX_NEW_TOKENS) &&
          requested.max_new_tokens != int64_t(sampling.max_new_tokens) + 1)
        return Status::Error(MM_ERR_UNSUPPORTED, "Chatterbox Turbo uses the publisher's fixed generation limit", "max_tokens");
      if (requested.present & MM_SAMPLER_HAS_TEMPERATURE) sampling.temperature = float(requested.temperature);
      if (requested.present & MM_SAMPLER_HAS_TOP_P) sampling.top_p = float(requested.top_p);
      if (requested.present & MM_SAMPLER_HAS_TOP_K) {
        if (requested.top_k < 0 || requested.top_k > std::numeric_limits<int>::max())
          return Status::Error(MM_ERR_INVALID_REQUEST, "top_k must be a nonnegative integer", "top_k");
        sampling.top_k = int(requested.top_k);
      }
      if (requested.present & MM_SAMPLER_HAS_REPETITION_PENALTY)
        sampling.repetition_penalty = float(requested.repetition_penalty);
      if (!std::isfinite(sampling.temperature) || sampling.temperature <= 0)
        return Status::Error(MM_ERR_INVALID_REQUEST, "temperature must be positive and finite", "temperature");
      if (!std::isfinite(sampling.repetition_penalty) || sampling.repetition_penalty <= 0)
        return Status::Error(MM_ERR_INVALID_REQUEST, "repetition_penalty must be positive and finite", "repetition_penalty");
      if (!(sampling.top_p > 0 && sampling.top_p <= 1))
        return Status::Error(MM_ERR_INVALID_REQUEST, "top_p must be in (0, 1]", "top_p");
      job->sampling_override = sampling;
    }
    job->watermark = watermark;
    const int32_t fmt = p.format, out_mode = p.output;
    const uint64_t id = h.id;
    job->on_audio = [this, id, fmt, out_mode](std::vector<float>&& wav) { publish_audio(id, fmt, out_mode, wav); };
    job->on_done = [this, id](int32_t status, const std::string& msg) {
      {
        std::lock_guard<std::mutex> g(mu_);
        live_.erase(id);
      }
      sink_->publish(id, done_event(status, msg));
    };
    {
      std::lock_guard<std::mutex> g(mu_);
      live_[id] = job;
    }
    eng_->submit(job);
    return Status::Ok();
  }

  Status voice_lookup(const char* name, uint64_t* out) override {
    if (!name || !name[0] || std::strcmp(name, kVoice) == 0) { *out = 1; return Status::Ok(); }
    return Status::Error(MM_ERR_INVALID_VOICE, std::string("unknown voice '") + name + "'", "voice");
  }
  Status voice_info(uint64_t v, mm_voice_info* out) override {
    if (v != 1) return Status::Error(MM_ERR_INVALID_HANDLE, "unknown voice");
    std::snprintf(out->name, sizeof out->name, "%s", kVoice);
    std::snprintf(out->language, sizeof out->language, "en");
    return Status::Ok();
  }
  Status voices_json(std::string* out) override {
    *out = R"([{"name":"default","language":"en","kind":0}])";
    return Status::Ok();
  }

  Status cancel(uint64_t id, int32_t) override {
    eng_->cancel(id);
    return Status::Ok();
  }

  Status batch_policy_get(mm_batch_policy* out) const override {
    out->max_rows = slots_;
    out->n_buckets = 0;
    out->run_ahead = 1;
    out->admission_run_ahead = 1;
    out->priority_class = MM_PRIORITY_INTERACTIVE;
    return Status::Ok();
  }

  void shutdown() override {
    if (eng_) eng_->shutdown();
  }

 private:
  uint64_t seed_source() {
    std::lock_guard<std::mutex> g(mu_);
    return rng_();
  }
  void publish_audio(uint64_t id, int32_t fmt, int32_t out_mode, const std::vector<float>& wav) {
    const int64_t n = static_cast<int64_t>(wav.size());
    const int64_t step = out_mode == MM_OUTPUT_STREAM ? kRate / 2 : std::max<int64_t>(n, 1);
    int32_t chunk = 0;
    for (int64_t b = 0; b < n || (n == 0 && b == 0); b += step) {
      const int64_t e = std::min(n, b + step);
      EventRecord ev;
      ev.kind = MM_EVENT_AUDIO;
      ev.sample_rate = kRate;
      ev.sample_begin = b;
      ev.samples = static_cast<int32_t>(e - b);
      ev.chunk_index = chunk++;
      ev.is_final = e >= n;
      if (fmt == MM_FORMAT_F32) {
        ev.data.resize(static_cast<size_t>(e - b) * 4);
        if (e > b) std::memcpy(ev.data.data(), wav.data() + b, ev.data.size());
      } else {
        // the reference transport conversion: clip(round(float64(x) * 32768), -32768, 32767) -> s16le
        ev.data.resize(static_cast<size_t>(e - b) * 2);
        for (int64_t i = b; i < e; ++i) {
          double v = std::nearbyint(static_cast<double>(wav[i]) * 32768.0);
          v = std::min(32767.0, std::max(-32768.0, v));
          const int16_t s = static_cast<int16_t>(v);
          std::memcpy(ev.data.data() + static_cast<size_t>(i - b) * 2, &s, 2);
        }
      }
      sink_->publish(id, std::move(ev));
      if (n == 0) break;
    }
  }

  vc::EventSink* sink_;
  uint32_t flags_;
  std::unique_ptr<Engine> eng_;
  std::string sha_;
  int slots_;
  std::mutex mu_;
  std::map<uint64_t, std::shared_ptr<Job>> live_;
  std::mt19937_64 rng_{std::random_device{}()};
};

Status load_cpu_impl(const vc::LoadContext& ctx, std::unique_ptr<vc::ModelInstance>* out) {
  constexpr const char* backend = kBackend;
  if (ctx.device_kind != MM_DEVICE_CPU)
    return Status::Error(MM_ERR_NO_BACKEND, "chatterbox-turbo CPU backend needs a CPU engine");
  if (ctx.lane_entry && !ctx.lane_entry->backend.empty() && ctx.lane_entry->backend != backend)
    return Status::Error(MM_ERR_NO_BACKEND, "lanes.json backend " + ctx.lane_entry->backend + " is not " + backend);
  if (!ctx.desc || !ctx.desc->pack) return Status::Error(MM_ERR_INVALID_ARGUMENT, "pack path is required", "pack");
  EngineOptions o;
  o.pack = ctx.desc->pack;
  struct stat st{};
  if (stat(o.pack.c_str(), &st) == 0 && S_ISDIR(st.st_mode)) o.pack += "/turbo-cpu.vcpack";
  Json opt;
  std::string perr;
  if (!Json::parse(ctx.options_json.data(), ctx.options_json.size(), &opt, &perr) || opt.kind != Json::Obj)
    return Status::Error(MM_ERR_INVALID_ARGUMENT, "options_json: " + perr, "options");
  auto ints = [&](const char* k, std::vector<int>* v) {
    if (const Json* a = opt.get(k))
      for (auto& x : a->a) v->push_back(static_cast<int>(x.n));
  };
  ints("t3_cpus", &o.t3_cpus);
  ints("render_cpus", &o.render_cpus);
  ints("render_cpus_busy", &o.render_cpus_busy);
  o.slots = opt.i("slots", 16);
  o.cap = opt.i("cap", 1600);
  if (const Json* g = opt.get("t3_gguf"); g && g->kind == Json::Str) o.t3_gguf = g->s;
  if (const Json* t = opt.get("thp_off"); t && t->kind == Json::Bool) o.thp_off = t->b;
  if (const Json* t = opt.get("t3_int8"); t && t->kind == Json::Bool) o.t3_int8 = t->b;
  if (const Json* t = opt.get("render_bf16"); t && t->kind == Json::Bool) o.render_bf16 = t->b;
#if defined(__ANDROID__)
  if (o.render_cpus.empty() || o.t3_cpus.empty()) {
    const std::vector<int> fast = fastest_first(allowed_cpus());
    if (o.render_cpus.empty()) o.render_cpus = fast;
    if (o.t3_cpus.empty()) o.t3_cpus.assign(fast.begin(), fast.begin() + std::min<size_t>(6, fast.size()));
  }
#endif

  const std::vector<int> all = allowed_cpus();
#if defined(__APPLE__)  // no affinity on macOS, only team sizes: T3 and render teams of the same size measured best
  if (o.render_cpus.empty()) o.render_cpus = all;
  if (o.t3_cpus.empty()) o.t3_cpus = all;
#else
  std::vector<int> def_render, def_t3;
  default_cpus(all, &def_render, &def_t3);
  if (o.render_cpus.empty()) o.render_cpus = def_render;
  if (o.t3_cpus.empty()) o.t3_cpus = def_t3;
#endif
  // Under a CPU quota the teams take no more threads than it pays for (--threads says how many) and are not held. A CPU
  // set alone is no limit here: it names the CPUs, so the teams stay held inside it (not holding them was slower).
  const int seen = static_cast<int>(all.size());
  const int asked = opt.i("threads", 0), allowed = vc::platform::within_cpu_limit(seen);
  const bool limited = allowed < seen;
  if (limited) {
    const size_t team = std::max(1, asked > 0 ? std::min(asked, seen) : allowed);
    for (auto* cpus : {&o.render_cpus, &o.render_cpus_busy, &o.t3_cpus})
      if (cpus->size() > team) cpus->resize(team);
  }
  mm_pin_teams = !limited;
  auto eng = std::make_unique<Engine>();
  try {
    eng->load(o);
  } catch (const std::exception& e) {
    return Status::Error(MM_ERR_INTEGRITY, std::string("chatterbox-turbo load failed: ") + e.what(), "pack");
  }
  const std::string sha = eng->pack_sha256();
  if (ctx.desc->sha256 && ctx.desc->sha256[0] && sha != ctx.desc->sha256)
    return Status::Error(MM_ERR_INTEGRITY, "pack sha256 does not match the request", "sha256");
  *out = std::make_unique<TurboInstance>(ctx.sink, ctx.engine_flags, std::move(eng), sha, o.slots);
  return Status::Ok();
}

}  // namespace

namespace vc::turbo {
Status load_cpu(const LoadContext& ctx, std::unique_ptr<ModelInstance>* out) { return load_cpu_impl(ctx, out); }
}  // namespace vc::turbo

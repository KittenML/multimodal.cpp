// models/vieneu/cuda/plugin_cuda.cc: the "vck-cuda" backend of the vieneu-v3-turbo plugin.
// vc::ModelInstance over the CUDA engine (vn_engine), the conductor (vn_conductor) and the native front end
// (vn_frontend). No Python anywhere on this path.
//
// Load: mm_model_desc.pack = the weight pack (published `.gguf`, or `*.bin` from tools/convert_pack.py). Options (options_json):
//   "bmax": 64          decode slots (largest row bucket)          "maxlen": 1024   backbone KV positions per slot
//   "max_admit": 8      admissions per tick while rows generate     "graphs": true
//   "g2p_library": "libsea_g2p_rs.so" or "sea_g2p_rs.dll" (sea-g2p C ABI)   "g2p_dict": "sea_g2p.bin"   "perth_dir": ""
//   "frontends": 4      concurrent front-end workers (sea-g2p handles are per thread)
//   "output_threads": 4 Perth + PCM workers (requests sharded by id; in order within a request)
//   "codec_align": 4    steady codec blocks of all rows are decoded together every this many ticks
//   "perth_dir": dir with perth.gguf or perth.bin (tools/convert_perth.py) + libsoxr.so.0 (python-soxr's bundled libsoxr)
// Request controls: vendor sampler (temperature, top_k, top_p, repetition_penalty; defaults = vendor pins
// 0.8 / 25 / 0.95 / 1.2), max_new_tokens = frame budget per chunk (default 300), seed (MM_REQ_SEED).
#ifndef _WIN32
#include <execinfo.h>
#include <fcntl.h>
#include <signal.h>
#include <sys/syscall.h>
#include <unistd.h>
#endif

#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <mutex>
#include <random>
#include <string>
#include <unordered_map>
#include <vector>

#include "../../../core/src/registry/json_lite.h"
#include "../backend.h"
#include "vc/registry.h"
#include "vn_conductor.h"
#include "vn_dl.h"
#include "vn_engine.h"
#include "vn_frontend.h"
#include "vn_perth.h"

namespace vc::vieneu {
namespace {

constexpr int kRate = 48000;

#ifndef _WIN32
// Diagnostics only (env VN_CRASH_TRACE=1): on SIGSEGV/SIGBUS/SIGABRT print the faulting thread's backtrace, the fault
// address and the process map to stderr, then re-raise with the default action. Off by default: a plugin must not own
// the process's signal handlers in production.
void crash_trace(int sig, siginfo_t* si, void*) {
  char buf[160];
  const int n = std::snprintf(buf, sizeof buf, "\n[vn-crash] signal %d addr %p tid %ld\n", sig, si ? si->si_addr : nullptr,
                              (long)syscall(SYS_gettid));
  if (n > 0) (void)!write(2, buf, (size_t)n);
  void* fr[64];
  const int k = backtrace(fr, 64);
  backtrace_symbols_fd(fr, k, 2);
  const int fd = ::open("/proc/self/maps", O_RDONLY);
  if (fd >= 0) {
    (void)!write(2, "[vn-crash] maps\n", 16);
    ssize_t r;
    while ((r = ::read(fd, buf, sizeof buf)) > 0) (void)!write(2, buf, (size_t)r);
    ::close(fd);
  }
  signal(sig, SIG_DFL);
  raise(sig);
}
void install_crash_trace() {
  static std::once_flag once;
  std::call_once(once, [] {
    const char* v = std::getenv("VN_CRASH_TRACE");
    if (!v || std::strcmp(v, "1") != 0) return;
    void* warm[2];
    backtrace(warm, 2);  // loads libgcc_s outside the handler
    static char alt[1 << 16];
    stack_t ss{};
    ss.ss_sp = alt;
    ss.ss_size = sizeof alt;
    sigaltstack(&ss, nullptr);
    struct sigaction sa {};
    sa.sa_sigaction = crash_trace;
    sa.sa_flags = SA_SIGINFO | SA_ONSTACK;
    sigaction(SIGSEGV, &sa, nullptr);
    sigaction(SIGBUS, &sa, nullptr);
    sigaction(SIGABRT, &sa, nullptr);
  });
}
#endif

std::string env_or(const char* k, const std::string& d) {
  const char* v = std::getenv(k);
  return v && *v ? std::string(v) : d;
}

class VieneuCuda final : public vc::ModelInstance, public vn::OutputSink {
 public:
  VieneuCuda(vc::EventSink* sink) : sink_(sink) {}
  ~VieneuCuda() override { shutdown(); }

  Status init(const LoadContext& ctx) {
#ifndef _WIN32
    install_crash_trace();
#endif
    vc::json::Value opt;
    std::string err;
    if (!vc::json::parse(ctx.options_json.empty() ? "{}" : ctx.options_json, &opt, &err))
      return Status::Error(MM_ERR_INVALID_REQUEST, "options_json: " + err, "options_json");
    if (!ctx.desc || !ctx.desc->pack) return Status::Error(MM_ERR_INVALID_REQUEST, "vieneu needs a pack path", "pack");
    vn::EngineOptions eo;
    eo.bmax = (int)opt.number_or("bmax", 64);
    eo.maxlen = (int)opt.number_or("maxlen", 1024);
    eo.graphs = opt.bool_or("graphs", true);
    eo.fuse_norm = opt.bool_or("fuse_norm", true);
    eo.lm_priority = opt.bool_or("lm_priority", false);
    const auto t0 = std::chrono::steady_clock::now();
    err = engine_.load(ctx.desc->pack, eo, ctx.device);
    if (!err.empty()) return Status::Error(MM_ERR_INVALID_REQUEST, "vieneu-cuda load: " + err, "pack");
    const auto* cfg = engine_.header().get("config");
    const std::string lib = opt.string_or("g2p_library", env_or("VN_G2P_LIBRARY", vn::kSeaG2pLibrary));
    const std::string dict = opt.string_or("g2p_dict", env_or("VN_G2P_DICT", "sea_g2p.bin"));
    const int nfe = std::max(1, (int)opt.number_or("frontends", 4));
    for (int i = 0; i < nfe; ++i) {
      auto fe = std::make_unique<vn::Frontend>();
      err = fe->load(lib, dict, *engine_.header().get("tokenizer"), (int)cfg->get("default_style_token_id")->num,
                     (int)cfg->get("text_prompt_start_token_id")->num, (int)cfg->get("text_prompt_end_token_id")->num);
      if (!err.empty()) return Status::Error(MM_ERR_INVALID_REQUEST, "vieneu-cuda front end: " + err, "g2p_library");
      free_fe_.push_back(fe.get());
      fes_.push_back(std::move(fe));
    }
    const std::string pd = opt.string_or("perth_dir", env_or("VN_PERTH_DIR", ""));
    if (!pd.empty()) {
      perth_err_ = perth_.load(pd);
      if (!perth_err_.empty()) return Status::Error(MM_ERR_INVALID_REQUEST, "vieneu-cuda Perth: " + perth_err_, "perth_dir");
    }
    conductor_ = std::make_unique<vn::Conductor>(&engine_, this, (int)opt.number_or("max_admit", 8),
                                                 (int)opt.number_or("output_threads", 4),
                                                 (int)opt.number_or("codec_align", 4));
    load_s_ = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    return Status::Ok();
  }

  void info(mm_model_info* out) const override {
    out->task = MM_TASK_TTS;
    // LM rows are batch-invariant by construction; the fp32 codec GEMMs (cuBLAS) are not pinned yet, so the
    // batch-invariance capability is not claimed.
    out->caps = MM_CAP_TTS | MM_CAP_STREAM_AUDIO_OUT | MM_CAP_CROSS_REQUEST_BATCHING | MM_CAP_SEEDED_DETERMINISM;
    out->sample_rate = kRate;
  }

  std::string stats_json() const override {
    if (!conductor_) return "{}";
    const auto& s = conductor_->stats();
    char b[512];
    std::snprintf(b, sizeof b,
                  "{\"engine\":\"vieneu-cuda\",\"ticks\":%llu,\"row_frames\":%llu,\"admitted\":%llu,\"codec_calls\":%llu,"
                  "\"completed\":%llu,\"live\":%d,\"queued\":%d,\"bmax\":%d,\"load_s\":%.3f,\"watermark\":%s}",
                  (unsigned long long)s.ticks.load(), (unsigned long long)s.frames_rows.load(),
                  (unsigned long long)s.admitted.load(), (unsigned long long)s.codec_calls.load(),
                  (unsigned long long)s.completed.load(), s.live.load(), s.queued.load(), engine_.bmax(), load_s_,
                  perth_.available() ? "true" : "false");
    return b;
  }

  Status tts_submit(const vc::RequestHandle& h, const mm_tts_params& p) override {
    if (stopped_) return Status::Error(MM_ERR_NOT_READY, "model is unloading");
    if (p.format != MM_FORMAT_PCM && p.format != MM_FORMAT_F32)
      return Status::Error(MM_ERR_UNSUPPORTED, "vieneu-cuda emits pcm or f32", "response_format");
    if (p.marking == MM_MARKING_WATERMARK && !perth_.available())
      return Status::Error(MM_ERR_UNSUPPORTED, "Perth watermark not available in this build", "marking");
    if (p.control_json && *p.control_json && std::strcmp(p.control_json, "{}") != 0)
      return Status::Error(MM_ERR_UNSUPPORTED, "vieneu-cuda has no request controls", "control_json");
    if (p.speed != 0.0 && std::fabs(p.speed - 1.0) > 1e-9)
      return Status::Error(MM_ERR_UNSUPPORTED, "vieneu-cuda has no speed control", "speed");
    if (p.sampler.present & (MM_SAMPLER_HAS_MIN_P | MM_SAMPLER_HAS_CFG_SCALE))
      return Status::Error(MM_ERR_UNSUPPORTED, "vieneu-cuda has no min_p / cfg_scale", "sampler");
    auto r = std::make_shared<vn::Request>();
    r->id = h.id;
    r->voice = p.voice ? (int)p.voice - 1 : engine_.default_voice();
    if (r->voice < 0 || r->voice >= (int)engine_.voices().size())
      return Status::Error(MM_ERR_INVALID_VOICE, "unknown voice", "voice");
    r->f32 = p.format == MM_FORMAT_F32;
    vn::RowParams rp;
    if (p.sampler.present & MM_SAMPLER_HAS_TEMPERATURE) rp.temperature = (float)p.sampler.temperature;
    if (p.sampler.present & MM_SAMPLER_HAS_TOP_P) rp.top_p = (float)p.sampler.top_p;
    if (p.sampler.present & MM_SAMPLER_HAS_TOP_K) rp.top_k = (int)p.sampler.top_k;
    if (p.sampler.present & MM_SAMPLER_HAS_REPETITION_PENALTY) rp.penalty = (float)p.sampler.repetition_penalty;
    if (!(rp.temperature >= 0.f && rp.temperature <= 10.f) || !(rp.top_p > 0.f && rp.top_p <= 1.f) || rp.top_k < 0 ||
        !(rp.penalty > 0.f && rp.penalty <= 10.f))
      return Status::Error(MM_ERR_INVALID_REQUEST, "sampler value out of range", "sampler");
    const int max_new = (p.sampler.present & MM_SAMPLER_HAS_MAX_NEW_TOKENS) ? (int)p.sampler.max_new_tokens : 300;
    if (max_new < 1 || max_new > 600) return Status::Error(MM_ERR_INVALID_REQUEST, "max_new_tokens 1..600", "max_new_tokens");
    rp.seed = (p.flags & MM_REQ_SEED) ? p.seed : next_seed();
    r->params = rp;
    r->t_submit_ns = std::chrono::duration_cast<std::chrono::nanoseconds>(
                         std::chrono::steady_clock::now().time_since_epoch()).count();
    vn::FrontendResult fr;
    {
      vn::Frontend* fe = take_fe();
      const std::string err = fe->prepare(std::string(p.text, p.text_len), 256, max_new, &fr);
      give_fe(fe);
      if (!err.empty()) return Status::Error(MM_ERR_INVALID_REQUEST, "front end: " + err, "input");
    }
    if (fr.chunks.empty()) return Status::Error(MM_ERR_INVALID_REQUEST, "nothing to say", "input");
    for (const auto& c : fr.chunks)
      if ((int)c.ids.size() + engine_.voices()[r->voice].ref_frames + c.cap + 2 > engine_.maxlen())
        return Status::Error(MM_ERR_INVALID_REQUEST, "chunk too long for the KV budget", "input");
    r->chunks = std::move(fr.chunks);
    {
      std::lock_guard<std::mutex> lk(mu_);
      live_[h.id] = r;
    }
    conductor_->submit(r);
    return Status::Ok();
  }

  Status voice_lookup(const char* name, uint64_t* out) override {
    const int i = engine_.voice_index(name ? name : "");
    if (i < 0) return Status::Error(MM_ERR_INVALID_VOICE, std::string("unknown voice ") + (name ? name : ""), "voice");
    *out = (uint64_t)i + 1;
    return Status::Ok();
  }
  Status voice_info(uint64_t v, mm_voice_info* out) override {
    if (v == 0 || v > engine_.voices().size()) return Status::Error(MM_ERR_INVALID_VOICE, "unknown voice", "voice");
    out->kind = 0;
    std::snprintf(out->name, sizeof out->name, "%s", engine_.voices()[v - 1].name.c_str());
    std::snprintf(out->language, sizeof out->language, "vi");
    return Status::Ok();
  }
  Status voices_json(std::string* out) override {
    std::string o = "[";
    const auto& vs = engine_.voices();
    for (size_t k = 0; k < vs.size(); ++k) {
      o += k ? "," : "";
      o += "{\"name\":" + vc::json::quote(vs[k].name) + ",\"language\":\"vi\",\"kind\":0,\"aliases\":[";
      for (size_t a = 0; a < vs[k].aliases.size(); ++a) o += (a ? "," : "") + vc::json::quote(vs[k].aliases[a]);
      o += "]}";
    }
    *out = o + "]";
    return Status::Ok();
  }

  Status cancel(uint64_t id, int32_t) override {
    if (conductor_) conductor_->cancel(id);
    return Status::Ok();
  }
  void release(uint64_t id) override {
    std::lock_guard<std::mutex> lk(mu_);
    live_.erase(id);
  }
  Status batch_policy_get(mm_batch_policy* out) const override {
    out->max_rows = engine_.bmax();
    out->run_ahead = 1;
    out->admission_run_ahead = 1;
    out->priority_class = MM_PRIORITY_INTERACTIVE;
    return Status::Ok();
  }
  void shutdown() override {
    if (stopped_) return;
    stopped_ = true;
    if (conductor_) conductor_->stop();
  }

  // ---- OutputSink (conductor's output thread)
  void audio(vn::Request& r, std::vector<float>&& mono, int chunk, bool last_of_request) override {
    if (chunk != r.last_block_chunk && r.last_block_chunk >= 0 && !mono.empty()) {
      // vendor infer_stream: zeros so the audible pause between chunks reaches gaps_to_silence (pause_pad_samples)
      const int pad = vn::pause_pad_samples(r.last_block, mono, kRate, r.chunks[r.last_block_chunk].pause_after_s);
      if (pad > 0) emit(r, std::vector<float>((size_t)pad, 0.f), false);
    }
    if (mono.empty()) return;
    r.last_block = mono;  // pre-watermark copy, as the vendor keeps `last_out`
    r.last_block_chunk = chunk;
    if (perth_.available()) perth_.apply(mono, kRate);
    emit(r, std::move(mono), last_of_request);
  }
  void done(vn::Request& r, int32_t status, const std::string& msg) override {
    vc::EventRecord ev;
    ev.kind = MM_EVENT_DONE;
    ev.status = status;
    if (status != MM_OK) {
      vc::fill_error(Status::Error(status, msg.empty() ? "failed" : msg), &ev.error);
      ev.has_error = true;
    }
    sink_->publish(r.id, std::move(ev));
  }

 private:
  void emit(vn::Request& r, std::vector<float>&& x, bool is_final) {
    vc::EventRecord ev;
    ev.kind = MM_EVENT_AUDIO;
    ev.sample_rate = kRate;
    ev.sample_begin = r.sample_cursor;
    ev.samples = (int32_t)x.size();
    ev.chunk_index = r.chunk_index++;
    ev.is_final = is_final ? 1 : 0;
    if (r.f32) {
      ev.data.resize(x.size() * 4);
      std::memcpy(ev.data.data(), x.data(), ev.data.size());
    } else {
      // vendor _pcm16: (x * 32767).clip(-32768, 32767).astype("<i2"), i.e. truncation toward zero
      ev.data.resize(x.size() * 2);
      for (size_t i = 0; i < x.size(); ++i) {
        float v = x[i] * 32767.f;
        v = v < -32768.f ? -32768.f : (v > 32767.f ? 32767.f : v);
        const int16_t s = (int16_t)v;
        std::memcpy(ev.data.data() + i * 2, &s, 2);
      }
    }
    r.sample_cursor += (int64_t)x.size();
    sink_->publish(r.id, std::move(ev));
  }
  vn::Frontend* take_fe() {
    std::unique_lock<std::mutex> lk(fe_mu_);
    fe_cv_.wait(lk, [&] { return !free_fe_.empty(); });
    vn::Frontend* f = free_fe_.back();
    free_fe_.pop_back();
    return f;
  }
  void give_fe(vn::Frontend* f) {
    {
      std::lock_guard<std::mutex> lk(fe_mu_);
      free_fe_.push_back(f);
    }
    fe_cv_.notify_one();
  }
  uint64_t next_seed() {
    std::lock_guard<std::mutex> lk(mu_);
    if (!rng_init_) {
      rng_.seed(std::random_device{}());
      rng_init_ = true;
    }
    return rng_();
  }

  vc::EventSink* sink_;
  vn::Engine engine_;
  vn::Perth perth_;
  std::string perth_err_;
  std::vector<std::unique_ptr<vn::Frontend>> fes_;
  std::vector<vn::Frontend*> free_fe_;
  std::mutex fe_mu_;
  std::condition_variable fe_cv_;
  std::unique_ptr<vn::Conductor> conductor_;
  std::mutex mu_;
  std::unordered_map<uint64_t, std::shared_ptr<vn::Request>> live_;
  std::mt19937_64 rng_;
  bool rng_init_ = false;
  std::atomic<bool> stopped_{false};
  double load_s_ = 0;
};

}  // namespace

Status load_cuda(const LoadContext& ctx, std::unique_ptr<ModelInstance>* out) {
  auto m = std::make_unique<VieneuCuda>(ctx.sink);
  Status s = m->init(ctx);
  if (!s.ok()) return s;
  *out = std::move(m);
  return Status::Ok();
}

}  // namespace vc::vieneu

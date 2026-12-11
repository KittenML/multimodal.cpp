// models/turbo/hip: the "chatterbox-turbo" plugin's HIP backend (lanes.json backend "vck-hip", RX 7900 XTX).
//
// One process, one weight copy, no Python: text -> punc_norm + GPT-2 BPE (text.cc) -> T3 (turbo_t3.cu: continuous
// batching over up to max_slots requests, shared voice-prefix KV, graph replay per row bucket, device sampler) ->
// S3Gen render (s3gen.cu: conformer encoder, 2-step meanflow estimator, HiFT; one request per render worker, each
// worker on its own HIP stream) -> PCM. Every op is FP32 (X tier). Weights and the bundled voice come from the
// turbo.vcpack weight pack (tools/make_pack.py).
//
// Threads: the caller's thread only tokenises and queues (tts_submit never waits for the device); one T3 thread
// admits and steps; render_workers render threads. Cancellation is checked at every T3 step and before render.
#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <map>
#include <memory>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

#include "backend.h"
#include "hip/gpu_compat.h"
#include "hip/pack.h"
#include "hip/perth.h"
#include "hip/s3gen.h"
#include "hip/t3_pack.h"
#include "hip/text.h"
#include "hip/turbo_t3.h"
#include "vc/registry.h"

namespace vc::turbo {
namespace {

constexpr int kRate = 24000;
constexpr int kVS = 6563;

// Minimal reader for the flat options object ({"pack": "...", "render_workers": 3, ...}).
struct Opts {
  std::string json;
  std::string str(const char* key, const std::string& def) const {
    const std::string k = std::string("\"") + key + "\"";
    size_t p = json.find(k);
    if (p == std::string::npos) return def;
    p = json.find(':', p + k.size());
    if (p == std::string::npos) return def;
    p = json.find('"', p);
    if (p == std::string::npos) return def;
    const size_t q = json.find('"', p + 1);
    return q == std::string::npos ? def : json.substr(p + 1, q - p - 1);
  }
  double num(const char* key, double def) const {
    const std::string k = std::string("\"") + key + "\"";
    size_t p = json.find(k);
    if (p == std::string::npos) return def;
    p = json.find(':', p + k.size());
    if (p == std::string::npos) return def;
    ++p;
    while (p < json.size() && (json[p] == ' ' || json[p] == '\t')) ++p;
    if (json.compare(p, 4, "true") == 0) return 1;
    if (json.compare(p, 5, "false") == 0) return 0;
    char* end = nullptr;
    const double v = std::strtod(json.c_str() + p, &end);
    return end == json.c_str() + p ? def : v;
  }
};

EventRecord done_event(int32_t status, const std::string& message = {}) {
  EventRecord ev;
  ev.kind = MM_EVENT_DONE;
  ev.status = status;
  if (status != MM_OK) {
    fill_error(Status::Error(status, message.empty() ? "failed" : message), &ev.error);
    ev.has_error = true;
  }
  return ev;
}

struct Req {
  uint64_t id = 0;
  std::vector<int> text_tokens;
  uint64_t seed = 0;
  float temperature = 0.8f, top_p = 0.95f, rep_penalty = 1.2f;
  int top_k = 1000, max_new = 1001;
  int32_t format = MM_FORMAT_PCM;
  int32_t output = MM_OUTPUT_STREAM;
  std::vector<int> tokens;
  std::atomic<bool> cancelled{false};
  std::atomic<bool> finished{false};
  int slot = -1;
  std::chrono::steady_clock::time_point t_submit, t_t3;
};
using ReqP = std::shared_ptr<Req>;

class TurboHip final : public ModelInstance {
 public:
  explicit TurboHip(EventSink* sink) : sink_(sink) {}
  ~TurboHip() override { shutdown(); }

  Status init(const LoadContext& ctx) {
    Opts o{ctx.options_json};
    const std::string pack_path = o.str("pack", "");
    if (pack_path.empty()) return Status::Error(MM_ERR_INVALID_ARGUMENT, "options_json needs \"pack\"", "pack");
    max_slots_ = (int)o.num("max_slots", 64);
    render_workers_ = std::max(1, (int)o.num("render_workers", 3));
    max_new_ = (int)o.num("max_new", 1001);
    const double kv_mb = o.num("kv_mb", 6144);
    const bool graphs = o.num("graphs", 1) != 0;
    std::string err;
    if (hipSetDevice(ctx.device) != hipSuccess) return Status::Error(MM_ERR_SERVICE_UNAVAILABLE, "hipSetDevice failed");
    device_ = ctx.device;
    // MM_TTH_MEMLOG=1: whole-device used memory after each load stage (debug attribution only)
    const bool memlog = std::getenv("MM_TTH_MEMLOG") != nullptr;
    auto mem = [&](const char* tag) {
      size_t fr = 0, tot = 0;
      if (memlog && hipMemGetInfo(&fr, &tot) == hipSuccess)
        std::fprintf(stderr, "TTH_MEM %s used %zu MiB\n", tag, (tot - fr) >> 20);
    };
    mem("context");
    if (!pack_.open(pack_path, &err)) return Status::Error(MM_ERR_INTEGRITY, err, "pack");
    // ---- text front end ----
    if (!tok_.load(pack_.str("tok.vocab"), pack_.str("tok.merges"), pack_.str("tok.added"), &err))
      return Status::Error(MM_ERR_INTEGRITY, "tokenizer: " + err);
    // ---- T3 ----
    if (!tth::t3_from_pack(pack_, max_slots_, 1152, 256, kv_mb, graphs, &t3d_, &err))
      return Status::Error(MM_ERR_INTEGRITY, err);
    t3_ = t3d_.eng;
    device_bytes_ += t3d_.bytes;
    mem("t3");
    // ---- S3Gen ----
    if (!s3_.load(pack_, &err)) return Status::Error(MM_ERR_INTEGRITY, "s3gen: " + err);
    mem("s3gen weights");
    for (int i = 0; i < render_workers_; ++i) {
      auto r = std::make_unique<tth::Renderer>();
      if (!r->init(&s3_, max_new_, &err)) return Status::Error(MM_ERR_INTEGRITY, "renderer: " + err);
      renderers_.push_back(std::move(r));
    }
    // Perth implicit watermark, as the pinned reference applies to every output ("watermark": "perth" | "none")
    watermark_ = o.str("watermark", "perth") == "perth";
    if (watermark_) {
      if (!perth_.load(pack_, &err)) return Status::Error(MM_ERR_INTEGRITY, "perth: " + err);
      for (int i = 0; i < render_workers_; ++i) {
        auto m = std::make_unique<tth::PerthMarker>();
        if (!m->init(&perth_, 24000LL * 2 * (max_new_ + 3) / 50 + 24000, &err))
          return Status::Error(MM_ERR_INTEGRITY, "perth: " + err);
        markers_.push_back(std::move(m));
      }
    }
    mem("renderers + perth");
    sha_ = pack_.str("meta.sha256");
    // ---- threads ----
    t3_thread_ = std::thread([this] { t3_loop(); });
    for (int i = 0; i < render_workers_; ++i) render_threads_.emplace_back([this, i] { render_loop(i); });
    return Status::Ok();
  }

  void info(mm_model_info* out) const override {
    out->task = MM_TASK_TTS;
    out->caps = MM_CAP_TTS | MM_CAP_CROSS_REQUEST_BATCHING | MM_CAP_BATCH_INVARIANT | MM_CAP_SEEDED_DETERMINISM |
                (watermark_ ? MM_CAP_MARKING : 0u);
    out->sample_rate = kRate;
    out->precision_tier = MM_TIER_X;
    std::snprintf(out->name, sizeof out->name, "chatterbox-turbo");
    std::snprintf(out->backend, sizeof out->backend, "vck-hip");
    out->device_bytes = device_bytes_;
  }

  std::string stats_json() const override {
    char b[512];
    std::snprintf(b, sizeof b,
                  "{\"t3_steps\":%llu,\"t3_rows\":%llu,\"t3_ms\":%.1f,\"render_ms\":%.1f,\"rendered\":%llu,"
                  "\"preempted\":%llu,\"pool_full\":%llu,\"inflight\":%d}",
                  (unsigned long long)steps_.load(), (unsigned long long)rows_.load(), t3_ms_.load(),
                  render_ms_.load(), (unsigned long long)rendered_.load(), (unsigned long long)preempted_.load(),
                  (unsigned long long)pool_full_.load(), inflight_.load());
    return b;
  }

  Status voice_lookup(const char* name, uint64_t* out) override {
    const std::string n = name ? name : "";
    if (n.empty() || n == "default") {
      *out = 1;
      return Status::Ok();
    }
    return Status::Error(MM_ERR_INVALID_VOICE, "chatterbox-turbo serves only its bundled voice \"default\"", "voice");
  }
  Status voices_json(std::string* out) override {
    *out = "[{\"name\":\"default\",\"id\":1}]";
    return Status::Ok();
  }

  Status tts_submit(const RequestHandle& h, const mm_tts_params& p) override {
    if (p.format != MM_FORMAT_PCM && p.format != MM_FORMAT_F32)
      return Status::Error(MM_ERR_INVALID_RESPONSE_FORMAT, "chatterbox-turbo emits pcm or f32", "response_format");
    if (!p.text || p.text_len == 0) return Status::Error(MM_ERR_INVALID_INPUT, "empty input", "input");
    if (p.speed != 0 && p.speed != 1)
      return Status::Error(MM_ERR_UNSUPPORTED, "Chatterbox Turbo supports speed 1.0 only", "speed");
    if (p.voice != MM_INVALID_ID && p.voice != 1)
      return Status::Error(MM_ERR_INVALID_VOICE, "unknown voice", "voice");
    if (p.control_json && std::strlen(p.control_json) > 2)
      return Status::Error(MM_ERR_UNSUPPORTED, "chatterbox-turbo takes no control_json", "control");
    auto r = std::make_shared<Req>();
    r->id = h.id;
    r->format = p.format;
    r->output = p.output;
    r->seed = (p.flags & MM_REQ_SEED) ? p.seed : (h.id * 0x9E3779B97F4A7C15ull) ^ 0x7475726Bull;
    const mm_sampler& s = p.sampler;
    if (s.present & MM_SAMPLER_HAS_TEMPERATURE) r->temperature = (float)s.temperature;
    if (s.present & MM_SAMPLER_HAS_TOP_P) r->top_p = (float)s.top_p;
    if (s.present & MM_SAMPLER_HAS_TOP_K) r->top_k = (int)s.top_k;
    if (s.present & MM_SAMPLER_HAS_REPETITION_PENALTY) r->rep_penalty = (float)s.repetition_penalty;
    if ((s.present & MM_SAMPLER_HAS_MIN_P) && s.min_p > 0)
      return Status::Error(MM_ERR_UNSUPPORTED, "min_p is not supported by Chatterbox Turbo", "min_p");
    if ((s.present & MM_SAMPLER_HAS_CFG_SCALE) && s.cfg_scale > 0)
      return Status::Error(MM_ERR_UNSUPPORTED, "cfg is not supported by Chatterbox Turbo", "cfg_scale");
    if (!(r->temperature > 0 && r->temperature < 100) || !(r->rep_penalty > 0 && r->rep_penalty < 100) ||
        !(r->top_p > 0 && r->top_p <= 1) || r->top_k < 1 || r->top_k > kVS)
      return Status::Error(MM_ERR_INVALID_ARGUMENT, "invalid sampling setting", "sampler");
    r->max_new = max_new_;
    if ((s.present & MM_SAMPLER_HAS_MAX_NEW_TOKENS) && s.max_new_tokens > 0)
      r->max_new = (int)std::min<int64_t>(s.max_new_tokens, max_new_);
    const std::string text = tth::punc_norm(std::string(p.text, p.text_len));
    r->text_tokens = tok_.encode(text);
    if (r->text_tokens.empty()) return Status::Error(MM_ERR_INVALID_INPUT, "input has no tokens", "input");
    if ((int)r->text_tokens.size() + 1 + r->max_new > 1152)
      return Status::Error(MM_ERR_REQUEST_TOO_LARGE, "input is too long for one Turbo request", "input");
    r->t_submit = std::chrono::steady_clock::now();
    {
      std::lock_guard<std::mutex> g(mu_);
      if (stop_) return Status::Error(MM_ERR_SERVICE_UNAVAILABLE, "shutting down");
      reqs_[r->id] = r;
      incoming_.push_back(r);
    }
    inflight_++;
    cv_.notify_all();
    return Status::Ok();
  }

  Status cancel(uint64_t id, int32_t) override {
    ReqP r;
    {
      std::lock_guard<std::mutex> g(mu_);
      auto it = reqs_.find(id);
      if (it == reqs_.end()) return Status::Ok();
      r = it->second;
    }
    r->cancelled = true;
    cv_.notify_all();
    return Status::Ok();
  }

  void shutdown() override {
    {
      std::lock_guard<std::mutex> g(mu_);
      if (stop_ && !t3_thread_.joinable()) return;
      stop_ = true;
    }
    cv_.notify_all();
    rcv_.notify_all();
    if (t3_thread_.joinable()) t3_thread_.join();
    for (auto& t : render_threads_)
      if (t.joinable()) t.join();
    render_threads_.clear();
    // terminal events for anything left
    std::vector<ReqP> left;
    {
      std::lock_guard<std::mutex> g(mu_);
      for (auto& kv : reqs_) left.push_back(kv.second);
      reqs_.clear();
      incoming_.clear();
      render_q_.clear();
    }
    for (auto& r : left) finish(r, MM_ERR_CANCELLED, "shutting down");
    renderers_.clear();
    markers_.clear();
    t3_ = nullptr;  // t3d_ destroys the engine and frees the weights
  }

 private:
  void finish(const ReqP& r, int32_t status, const std::string& msg = {}) {
    bool expected = false;
    if (!r->finished.compare_exchange_strong(expected, true)) return;
    {
      std::lock_guard<std::mutex> g(mu_);
      reqs_.erase(r->id);
    }
    inflight_--;
    sink_->publish(r->id, done_event(status, msg));
  }

  void t3_loop() {
    hipSetDevice(device_);
    std::vector<int> out(3 * max_slots_);
    std::vector<int> free_slots;
    for (int s = max_slots_ - 1; s >= 0; --s) free_slots.push_back(s);
    std::map<int, ReqP> active;
    std::deque<ReqP> retry;
    while (true) {
      // admit
      {
        std::unique_lock<std::mutex> lk(mu_);
        if (active.empty() && retry.empty())
          cv_.wait(lk, [&] { return stop_ || !incoming_.empty(); });
        if (stop_) break;
      }
      while (!free_slots.empty()) {
        ReqP r;
        if (!retry.empty()) {
          r = retry.front();
          retry.pop_front();
        } else {
          std::lock_guard<std::mutex> g(mu_);
          if (incoming_.empty()) break;
          r = incoming_.front();
          incoming_.pop_front();
        }
        if (r->cancelled) {
          finish(r, MM_ERR_CANCELLED, "cancelled");
          continue;
        }
        const int slot = free_slots.back();
        const int rc = t3_admit(t3_, slot, r->text_tokens.data(), (int)r->text_tokens.size(), r->temperature,
                                r->top_k, r->top_p, r->rep_penalty, r->seed, r->max_new);
        if (rc == 1) {
          retry.push_front(r);
          pool_full_++;
          break;
        }
        if (rc < 0) {
          finish(r, MM_ERR_INTERNAL, t3_last_error());
          continue;
        }
        free_slots.pop_back();
        r->slot = slot;
        r->tokens.clear();
        active[slot] = r;
      }
      // cancellation at the step boundary
      for (auto it = active.begin(); it != active.end();) {
        if (it->second->cancelled) {
          t3_release(t3_, it->first);
          free_slots.push_back(it->first);
          finish(it->second, MM_ERR_CANCELLED, "cancelled");
          it = active.erase(it);
        } else {
          ++it;
        }
      }
      if (active.empty()) continue;
      const auto t0 = std::chrono::steady_clock::now();
      const int n = t3_step(t3_, out.data(), max_slots_);
      t3_ms_ = t3_ms_ + std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
      steps_++;
      if (n < 0) {
        const std::string e = t3_last_error();
        for (auto& kv : active) {
          t3_release(t3_, kv.first);
          free_slots.push_back(kv.first);
          finish(kv.second, MM_ERR_INTERNAL, "t3: " + e);
        }
        active.clear();
        continue;
      }
      rows_ += n;
      for (int k = 0; k < n; ++k) {
        const int slot = out[3 * k], tok = out[3 * k + 1], done = out[3 * k + 2];
        auto it = active.find(slot);
        if (it == active.end()) continue;
        ReqP r = it->second;
        if (tok == -2) {  // preempted for KV pages: recomputed later from scratch (same seed -> same tokens)
          active.erase(it);
          free_slots.push_back(slot);
          r->tokens.clear();
          retry.push_back(r);
          preempted_++;
          continue;
        }
        if (tok >= 0) r->tokens.push_back(tok);
        if (done) {
          t3_release(t3_, slot);
          active.erase(it);
          free_slots.push_back(slot);
          r->t_t3 = std::chrono::steady_clock::now();
          {
            std::lock_guard<std::mutex> g(mu_);
            render_q_.push_back(r);
          }
          rcv_.notify_one();
        }
      }
    }
    for (auto& kv : active) t3_release(t3_, kv.first);
  }

  void render_loop(int w) {
    hipSetDevice(device_);
    tth::Renderer& R = *renderers_[w];
    std::vector<float> wav;
    std::vector<int> toks;
    while (true) {
      ReqP r;
      {
        std::unique_lock<std::mutex> lk(mu_);
        rcv_.wait(lk, [&] { return stop_ || !render_q_.empty(); });
        if (stop_) return;
        r = render_q_.front();
        render_q_.pop_front();
      }
      if (r->cancelled) {
        finish(r, MM_ERR_CANCELLED, "cancelled");
        continue;
      }
      toks.clear();
      for (int t : r->tokens)
        if (t >= 0 && t < 6561) toks.push_back(t);
      std::string err;
      const auto t0 = std::chrono::steady_clock::now();
      if (!R.render(toks.data(), (int)toks.size(), r->seed, &wav, &err)) {
        finish(r, MM_ERR_INTERNAL, "render: " + err);
        continue;
      }
      if (watermark_ && !markers_[w]->apply(&wav, &err)) {
        finish(r, MM_ERR_INTERNAL, "watermark: " + err);
        continue;
      }
      render_ms_ = render_ms_ + std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
      rendered_++;
      if (r->cancelled) {
        finish(r, MM_ERR_CANCELLED, "cancelled");
        continue;
      }
      EventRecord ev;
      ev.kind = MM_EVENT_AUDIO;
      ev.sample_rate = kRate;
      ev.sample_begin = 0;
      ev.samples = (int32_t)wav.size();
      ev.chunk_index = 0;
      ev.is_final = 1;
      if (r->format == MM_FORMAT_F32) {
        ev.data.resize(wav.size() * 4);
        std::memcpy(ev.data.data(), wav.data(), ev.data.size());
      } else {  // the board's transport conversion: clip(rint(float64(x) * 32768), -32768, 32767)
        ev.data.resize(wav.size() * 2);
        for (size_t i = 0; i < wav.size(); ++i) {
          double v = std::nearbyint((double)wav[i] * 32768.0);
          v = std::min(32767.0, std::max(-32768.0, v));
          const int16_t s = (int16_t)v;
          std::memcpy(ev.data.data() + 2 * i, &s, 2);
        }
      }
      sink_->publish(r->id, std::move(ev));
      finish(r, MM_OK);
    }
  }

  EventSink* sink_;
  int device_ = 0;
  int max_slots_ = 64, render_workers_ = 3, max_new_ = 1001;
  tth::Pack pack_;
  tth::BpeTokenizer tok_;
  tth::T3Device t3d_;
  void* t3_ = nullptr;
  tth::S3GenModel s3_;
  std::vector<std::unique_ptr<tth::Renderer>> renderers_;
  bool watermark_ = true;
  tth::PerthModel perth_;
  std::vector<std::unique_ptr<tth::PerthMarker>> markers_;
  uint64_t device_bytes_ = 0;
  std::string sha_;

  std::mutex mu_;
  std::condition_variable cv_, rcv_;
  bool stop_ = false;
  std::map<uint64_t, ReqP> reqs_;
  std::deque<ReqP> incoming_, render_q_;
  std::thread t3_thread_;
  std::vector<std::thread> render_threads_;

  std::atomic<uint64_t> steps_{0}, rows_{0}, rendered_{0}, preempted_{0}, pool_full_{0};
  std::atomic<double> t3_ms_{0}, render_ms_{0};
  std::atomic<int> inflight_{0};
};

}  // namespace

Status load_hip(const LoadContext& ctx, std::unique_ptr<ModelInstance>* out) {
  auto m = std::make_unique<TurboHip>(ctx.sink);
  Status s = m->init(ctx);
  if (!s.ok()) return s;
  *out = std::move(m);
  return Status::Ok();
}

}  // namespace vc::turbo

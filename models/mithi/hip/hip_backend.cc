// HIP backend of the shared "mithi" plugin: mithi::create_hip_engine implements
// mithi::Engine (models/mithi/engine/include/mithi/engine.h) on the native HIP engine in this directory
// (mithi_engine.cpp: writer + kokoro-hip tail). Targets the RX 7900 XTX (gfx1100). No Python in this process.
//
// Request path:
//   submit -> validate -> front-end queue -> FE worker threads (one per out-of-process helper, fe_pool.h: the shared
//   models/mithi/frontend/mithi_fe_helper.py, GPL-isolated) -> pieces -> writer queue
//   -> ONE writer thread: admits pieces into free writer slots (IndicBERT + writer.read prefill, cross K/V), runs the
//      fused per-row writer step (one launch per step for every live slot), polls `done` every `steps_per_poll` steps
//   -> ONE tail thread: takes every finished piece (<= tail_batch) and runs one batched decode() + text encoder +
//      iSTFTNet pass on its own stream (overlaps the writer) -> per-request assembly (0.15 s silence between pieces,
//      clip to [-1, 1], s16le = clip(rint(x * 32768))) -> done(200, Result).
// Determinism: every kernel reduces in a fixed order per row/segment, the sampler noise is torch's Philox keyed by
// (seed, draw, class) and the SineGen noise by (seed, 4*draws+4, element): a request's bytes do not depend on its
// batch (tests/plugin_check.sh: B = 64/16 vs 1/1 identical, two fresh processes identical).
//
// Options (options_json; EngineConfig carries assets/helper_python/helper_script/helpers/default voice and language):
//   "rows": 64, "tmax": 768, "smax": 512, "steps_per_poll": 4, "max_steps_per_poll": 16, "writer_kernel": 1,
//   "graphs": false, "graph_steps": 4,
//   "tail_batch": 16, "tail_microbatch": 8, "tail_arena_mb": 4096, "conv_mode": 2, "warmup": 2,
//   "max_input_chars": 20000, "profile": 0, "timing_log": false
#include <time.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstdio>
#include <cstring>
#include <deque>
#include <future>
#include <memory>
#include <mutex>
#include <string>
#include <thread>
#include <unordered_map>
#include <vector>

#include <nlohmann/json.hpp>

#include "fe_pool.h"
#include "mithi/engine.h"
#include "mithi_engine.h"

namespace {

using json = nlohmann::json;
using namespace mithi_hip;

constexpr int kGapSamples = 3600;  // int(0.15 * 24000): silence between pieces (Mithi.synthesize gap=0.15)

int64_t now_ns() {
  timespec ts;
  clock_gettime(CLOCK_MONOTONIC, &ts);
  return int64_t(ts.tv_sec) * 1000000000LL + ts.tv_nsec;
}

struct Job {
  uint64_t id = 0;
  std::string text, lang;
  int voice = 0, lang_idx = 0;
  uint64_t seed = 0;
  mithi::DoneFn done;
  std::atomic<bool> cancelled{false};
  bool finished = false;
  bool internal = false;  // warm-up
  std::vector<Piece> pieces;
  std::vector<std::vector<float>> audio;
  int remaining = 0;
  int64_t t_submit = 0, t_fe = 0, t_first_admit = 0, t_writer_done = 0;
  int writer_steps = 0;
};

struct PieceRef {
  std::shared_ptr<Job> job;
  int index = 0;
  uint64_t tag = 0;
};

class HipEngine final : public mithi::Engine {
 public:
  HipEngine(const mithi::EngineConfig& cfg, json opt) : cfg_(cfg), opt_(std::move(opt)) {}
  ~HipEngine() override { shutdown(); }

  bool start(int device, std::string* err) {
    Options eo;
    eo.pack_dir = cfg_.pack_dir;
    eo.weights = cfg_.weights;
    eo.device = device;
    eo.rows = opt_.value("rows", 64);
    eo.tmax = opt_.value("tmax", 768);
    eo.smax = opt_.value("smax", 512);
    eo.tail_arena_mb = opt_.value("tail_arena_mb", 4096);
    eo.tail_microbatch = opt_.value("tail_microbatch", 8);
    eo.conv_mode = opt_.value("conv_mode", 2);
    eo.graphs = opt_.value("graphs", false);
    eo.graph_steps = opt_.value("graph_steps", 4);
    eo.writer_kernel = opt_.value("writer_kernel", 1);
    eo.prof = opt_.value("profile", 0);
    steps_per_poll_ = std::max(1, opt_.value("steps_per_poll", 4));
    max_steps_per_poll_ = std::max(steps_per_poll_, opt_.value("max_steps_per_poll", 16));
    tail_batch_ = std::max(1, opt_.value("tail_batch", 16));
    max_chars_ = opt_.value("max_input_chars", 20000);
    timing_log_ = cfg_.timing_log || opt_.value("timing_log", false);
    eng_ = mithi_hip::Engine::create(eo, err);
    if (!eng_) return false;
    default_lang_ = cfg_.default_lang.empty() ? "en" : cfg_.default_lang;
    default_voice_ = 0;
    for (size_t i = 0; i < eng_->voices().size(); ++i)
      if (eng_->voices()[i] == cfg_.default_voice) default_voice_ = int(i);
    FEOptions fo;
    if (opt_.contains("fe_cmd")) {
      fo.argv = opt_["fe_cmd"].get<std::vector<std::string>>();
    } else {
      fo.argv = {cfg_.helper_python, cfg_.helper_script, "--assets", cfg_.assets_dir, "--warm", default_lang_};
    }
    fo.instances = std::max(1, cfg_.helpers);
    vc::Status s = FEPool::start(fo, &fe_);
    if (!s.ok()) {
      *err = s.message;
      return false;
    }
    writer_thread_ = std::thread([this] { writer_loop(); });
    tail_thread_ = std::thread([this] { tail_loop(); });
    for (int i = 0; i < fe_->instances(); ++i) fe_threads_.emplace_back([this] { fe_loop(); });
    return warm(opt_.value("warmup", 2), err);
  }

  bool submit(const mithi::Request& r, mithi::DoneFn done, uint64_t* id, int* http, std::string* code,
              std::string* msg) override {
    auto bad = [&](int h, const char* c, const std::string& m) {
      *http = h;
      *code = c;
      *msg = m;
      return false;
    };
    if (stopping_) return bad(503, "service_unavailable", "model is unloading");
    if (r.text.find_first_not_of(" \t\r\n") == std::string::npos) return bad(400, "invalid_input", "input must not be blank");
    if (r.text.size() > size_t(max_chars_)) return bad(400, "invalid_input", "input is too long");
    if (r.writer_temp || r.top_p) return bad(400, "unsupported_parameter", "the HIP backend serves the publisher sampler settings only");
    int voice = default_voice_;
    if (!r.voice.empty()) {
      voice = -1;
      for (size_t i = 0; i < eng_->voices().size(); ++i)
        if (eng_->voices()[i] == r.voice) voice = int(i);
      if (voice < 0) return bad(400, "voice_not_found", "unknown voice " + r.voice);
    }
    const std::string lang = r.lang.empty() ? default_lang_ : r.lang;
    const int li = eng_->lang_index(lang);
    if (li < 0 || lang == "as") return bad(400, "invalid_language", "language not served by mithi: " + lang);
    auto job = std::make_shared<Job>();
    job->text = r.text;
    job->lang = lang;
    job->lang_idx = li;
    job->voice = voice;
    job->seed = r.seed ? *r.seed : 0;  // the publisher's default seed is 0 (config.json)
    job->done = std::move(done);
    job->t_submit = now_ns();
    {
      std::lock_guard<std::mutex> lk(mu_);
      job->id = next_id_++;
      jobs_[job->id] = job;
      feq_.push_back(job);
      ++requests_;
    }
    *id = job->id;
    fe_cv_.notify_one();
    return true;
  }

  void cancel(uint64_t id) override {
    std::shared_ptr<Job> job;
    bool finish_now = false;
    {
      std::lock_guard<std::mutex> lk(mu_);
      auto it = jobs_.find(id);
      if (it == jobs_.end()) return;
      job = it->second;
      job->cancelled = true;
      auto q = std::find(feq_.begin(), feq_.end(), job);
      if (q != feq_.end()) {
        feq_.erase(q);
        finish_now = true;
      } else {
        wq_.erase(std::remove_if(wq_.begin(), wq_.end(), [&](const PieceRef& p) { return p.job == job; }), wq_.end());
        cancel_jobs_.push_back(job);  // the writer thread frees its slots and finishes it
      }
    }
    wcv_.notify_one();
    if (finish_now) finish(job, 499, "cancelled", "cancelled");
  }

  std::string info_json() const override {
    json j = json::parse(eng_ ? eng_->info_json() : std::string("{}"), nullptr, false);
    if (j.is_discarded()) j = json::object();
    j["backend"] = "mithi-hip-native";
    j["lane"] = "amd-rx7900xtx";
    j["model"] = "Oomni/mithi-v1-flash";
    j["revision"] = "01716823f690fe90d986d2deeb2d52e589fbf157";
    j["voices"] = eng_ ? eng_->voices() : std::vector<std::string>{};
    j["helpers"] = fe_ ? fe_->instances() : 0;
    return j.dump();
  }

  std::string stats_json() const override {
    std::lock_guard<std::mutex> lk(mu_);
    json j;
    j["backend"] = "mithi-hip-native";
    j["requests"] = requests_;
    j["completed"] = completed_;
    j["pieces"] = pieces_;
    j["writer_steps"] = writer_steps_;
    j["writer_polls"] = writer_polls_;
    j["writer_active"] = writer_active_;
    j["writer_queue"] = wq_.size();
    j["fe_queue"] = feq_.size();
    j["tail_queue"] = tq_.size();
    j["tail_batches"] = tail_batches_;
    j["tail_pieces"] = tail_pieces_;
    j["max_tail_batch_seen"] = max_tail_batch_;
    j["writer_busy_s"] = writer_busy_ns_ / 1e9;
    j["tail_busy_s"] = tail_busy_ns_ / 1e9;
    j["fe_calls"] = fe_ ? fe_->calls() : 0;
    j["fe_respawns"] = fe_ ? fe_->respawns() : 0;
    j["stage_fe_ms_sum"] = st_fe_ns_ / 1e6;
    j["stage_wait_writer_ms_sum"] = st_wq_ns_ / 1e6;
    j["stage_writer_ms_sum"] = st_writer_ns_ / 1e6;
    j["stage_tail_ms_sum"] = st_tail_ns_ / 1e6;
    if (eng_) {
      uint64_t used = 0, total = 0, mine = 0;
      eng_->memory(&used, &total, &mine);
      j["device_used_bytes"] = used;
      j["device_total_bytes"] = total;
      j["engine_bytes"] = mine;
      j["tail_arena_peak_bytes"] = eng_->tail_arena_peak();
      j["last_profile"] = eng_->last_profile();
    }
    return j.dump();
  }

  void shutdown() override {
    if (stopping_.exchange(true)) return;
    {
      std::lock_guard<std::mutex> lk(mu_);
      for (auto& kv : jobs_) kv.second->cancelled = true;
    }
    fe_cv_.notify_all();
    wcv_.notify_all();
    tcv_.notify_all();
    if (fe_) fe_->stop();
    for (auto& t : fe_threads_)
      if (t.joinable()) t.join();
    if (writer_thread_.joinable()) writer_thread_.join();
    if (tail_thread_.joinable()) tail_thread_.join();
    fe_.reset();
    std::vector<std::shared_ptr<Job>> rest;
    {
      std::lock_guard<std::mutex> lk(mu_);
      for (auto& kv : jobs_) rest.push_back(kv.second);
    }
    for (auto& j : rest) finish(j, 499, "cancelled", "model unloaded");
    eng_.reset();
  }

 private:
  // ------------------------------------------------------------------ warm-up (runs the real pipeline)
  bool warm(int n, std::string* err) {
    for (int i = 0; i < n; ++i) {
      std::promise<std::string> p;
      auto fut = p.get_future();
      auto job = std::make_shared<Job>();
      job->internal = true;
      job->text = "Hello there. This is a short warm up sentence, with a comma.";
      job->lang = default_lang_;
      job->lang_idx = eng_->lang_index(default_lang_);
      job->voice = default_voice_;
      job->t_submit = now_ns();
      auto pp = std::make_shared<std::promise<std::string>>(std::move(p));
      job->done = [pp](int st, const std::string& c, const std::string& m, mithi::Result&&) {
        pp->set_value(st == 200 ? std::string() : c + ": " + m);
      };
      {
        std::lock_guard<std::mutex> lk(mu_);
        job->id = next_id_++;
        jobs_[job->id] = job;
        feq_.push_back(job);
      }
      fe_cv_.notify_one();
      if (fut.wait_for(std::chrono::seconds(300)) != std::future_status::ready) {
        *err = "mithi-hip: warm-up timed out";
        return false;
      }
      const std::string e = fut.get();
      if (!e.empty()) {
        *err = "mithi-hip: warm-up failed: " + e;
        return false;
      }
    }
    std::lock_guard<std::mutex> lk(mu_);
    requests_ = pieces_ = writer_steps_ = writer_polls_ = tail_batches_ = tail_pieces_ = completed_ = 0;
    writer_busy_ns_ = tail_busy_ns_ = st_fe_ns_ = st_wq_ns_ = st_writer_ns_ = st_tail_ns_ = 0;
    max_tail_batch_ = 0;
    return true;
  }

  // ------------------------------------------------------------------ completion (exactly once per job)
  void finish(const std::shared_ptr<Job>& job, int http, const std::string& code, const std::string& msg,
              mithi::Result* res = nullptr) {
    {
      std::lock_guard<std::mutex> lk(mu_);
      if (job->finished) return;
      job->finished = true;
      jobs_.erase(job->id);
    }
    mithi::Result r;
    if (res) r = std::move(*res);
    if (job->done) job->done(http, code, msg, std::move(r));
  }

  void finish_cancelled(const std::shared_ptr<Job>& job) { finish(job, 499, "cancelled", "cancelled"); }

  void complete(const std::shared_ptr<Job>& job, int64_t t_done) {
    size_t n = 0;
    for (size_t i = 0; i < job->audio.size(); ++i) n += job->audio[i].size() + (i ? kGapSamples : 0);
    std::vector<float> all;
    all.reserve(n);
    for (size_t i = 0; i < job->audio.size(); ++i) {
      if (i) all.insert(all.end(), kGapSamples, 0.f);
      all.insert(all.end(), job->audio[i].begin(), job->audio[i].end());
    }
    for (auto& v : all) v = std::min(1.f, std::max(-1.f, v));  // np.clip(..., -1, 1)
    mithi::Result res;
    std::vector<uint8_t> bytes;
    to_pcm16(all.data(), all.size(), &bytes);
    res.pcm.resize(all.size());
    std::memcpy(res.pcm.data(), bytes.data(), bytes.size());
    json t;
    t["frontend_s"] = (job->t_fe - job->t_submit) / 1e9;
    t["wait_writer_s"] = (job->t_first_admit - job->t_fe) / 1e9;
    t["writer_s"] = (job->t_writer_done - job->t_first_admit) / 1e9;
    t["tail_s"] = (t_done - job->t_writer_done) / 1e9;
    t["total_s"] = (t_done - job->t_submit) / 1e9;
    t["pieces"] = job->pieces.size();
    t["writer_steps"] = job->writer_steps;
    t["audio_s"] = all.size() / 24000.0;
    res.timing_json = t.dump();
    if (timing_log_ && !job->internal) std::fprintf(stderr, "{\"mithi_hip_request\":%s}\n", res.timing_json.c_str());
    finish(job, 200, "", "", &res);
  }

  // ------------------------------------------------------------------ front end
  void fe_loop() {
    for (;;) {
      std::shared_ptr<Job> job;
      {
        std::unique_lock<std::mutex> lk(mu_);
        fe_cv_.wait(lk, [&] { return stopping_ || !feq_.empty(); });
        if (stopping_) return;
        job = feq_.front();
        feq_.pop_front();
      }
      if (job->cancelled) {
        finish_cancelled(job);
        continue;
      }
      std::vector<Piece> pcs;
      vc::Status s = fe_ ? fe_->pieces(job->text, job->lang, &pcs) : vc::Status::Error(MM_ERR_CANCELLED, "stopping");
      if (s.ok() && pcs.empty()) s = vc::Status::Error(MM_ERR_INVALID_INPUT, "the input has no speakable text", "input");
      if (!s.ok()) {
        if (s.code == MM_ERR_INVALID_INPUT) finish(job, 400, "invalid_input", s.message);
        else if (s.code == MM_ERR_CANCELLED) finish_cancelled(job);
        else finish(job, 500, "speech_generation_failed", s.message);
        continue;
      }
      const int64_t t = now_ns();
      {
        std::lock_guard<std::mutex> lk(mu_);
        if (job->cancelled || job->finished) continue;  // cancel() queued it for the writer thread to finish
        job->pieces = std::move(pcs);
        job->audio.assign(job->pieces.size(), {});
        job->remaining = int(job->pieces.size());
        job->t_fe = t;
        st_fe_ns_ += t - job->t_submit;
        for (int i = 0; i < int(job->pieces.size()); ++i) wq_.push_back(PieceRef{job, i, next_tag_++});
        pieces_ += job->pieces.size();
      }
      wcv_.notify_one();
    }
  }

  // ------------------------------------------------------------------ writer
  void writer_loop() {
    eng_->bind_thread();
    std::unordered_map<uint64_t, PieceRef> live;  // tag -> piece in a writer slot
    std::vector<WriterOut> done;
    for (;;) {
      std::vector<PieceRef> admit;
      std::vector<std::shared_ptr<Job>> cancels;
      {
        std::unique_lock<std::mutex> lk(mu_);
        wcv_.wait(lk, [&] { return stopping_ || !wq_.empty() || !live.empty() || !cancel_jobs_.empty(); });
        if (stopping_) break;
        int free = eng_->writer_free();
        while (free > 0 && !wq_.empty()) {
          admit.push_back(wq_.front());
          wq_.pop_front();
          --free;
        }
        cancels.swap(cancel_jobs_);
      }
      const int64_t t0 = now_ns();
      for (auto it = live.begin(); it != live.end();) {
        if (it->second.job->cancelled) {
          eng_->writer_cancel(it->first);
          finish_cancelled(it->second.job);
          it = live.erase(it);
        } else {
          ++it;
        }
      }
      for (auto& j : cancels) finish_cancelled(j);  // idempotent; also covers jobs caught inside the front end
      for (auto& r : admit) {
        if (r.job->cancelled) {
          finish_cancelled(r.job);
          continue;
        }
        std::string err;
        if (!eng_->writer_admit(r.tag, r.job->pieces[size_t(r.index)], r.job->voice, r.job->lang_idx, r.job->seed, &err)) {
          r.job->cancelled = true;
          finish(r.job, 400, "invalid_input", "mithi: " + err);
          continue;
        }
        if (!r.job->t_first_admit) r.job->t_first_admit = now_ns();
        live[r.tag] = r;
      }
      {
        std::lock_guard<std::mutex> lk(mu_);
        writer_active_ = int(live.size());
      }
      if (live.empty()) continue;
      // Poll less while no row can finish yet and nothing waits for a slot (each poll is a host round trip, ~0.3 ms
      // under WSL2): up to max_steps_per_poll steps, never past the earliest possible finish.
      int nsteps = steps_per_poll_;
      {
        std::lock_guard<std::mutex> lk(mu_);
        if (wq_.empty() && cancel_jobs_.empty())
          nsteps = std::max(steps_per_poll_, std::min(max_steps_per_poll_, eng_->writer_min_remaining()));
      }
      eng_->writer_step(nsteps);
      done.clear();
      eng_->writer_poll(&done);
      const int64_t t1 = now_ns();
      std::vector<std::pair<PieceRef, WriterOut>> fin;
      for (auto& d : done) {
        auto it = live.find(d.tag);
        if (it == live.end()) continue;
        fin.push_back({it->second, std::move(d)});
        live.erase(it);
      }
      std::vector<std::shared_ptr<Job>> overflow;
      {
        std::lock_guard<std::mutex> lk(mu_);
        writer_steps_ += nsteps;
        ++writer_polls_;
        writer_busy_ns_ += t1 - t0;
        writer_active_ = int(live.size());
        for (auto& f : fin) {
          if (f.first.job->cancelled) continue;
          if (f.second.overflow) {
            f.first.job->cancelled = true;
            overflow.push_back(f.first.job);
            continue;
          }
          st_writer_ns_ += f.second.done_ns - f.second.admitted_ns;
          f.first.job->t_writer_done = std::max(f.first.job->t_writer_done, f.second.done_ns);
          f.first.job->writer_steps += f.second.steps;
          TailIn ti;
          ti.tag = f.first.tag;
          ti.dec_ids = std::move(f.second.dec_ids);
          ti.codes13 = std::move(f.second.codes13);
          ti.draws = f.second.draws;
          ti.voice = f.first.job->voice;
          ti.nps = f.first.job->pieces[size_t(f.first.index)].nps;
          ti.seed = f.first.job->seed;
          tq_.push_back({f.first, std::move(ti)});
        }
      }
      for (auto& j : overflow) finish(j, 500, "speech_generation_failed", "mithi: writer exceeded tmax tokens");
      tcv_.notify_one();
    }
  }

  // ------------------------------------------------------------------ tail
  void tail_loop() {
    eng_->bind_thread();
    for (;;) {
      std::vector<std::pair<PieceRef, TailIn>> batch;
      std::vector<std::shared_ptr<Job>> dropped;
      {
        std::unique_lock<std::mutex> lk(mu_);
        tcv_.wait(lk, [&] { return stopping_ || !tq_.empty(); });
        if (stopping_) return;
        while (!tq_.empty() && int(batch.size()) < tail_batch_) {
          if (tq_.front().first.job->cancelled) dropped.push_back(tq_.front().first.job);
          else batch.push_back(std::move(tq_.front()));
          tq_.pop_front();
        }
      }
      for (auto& j : dropped) finish_cancelled(j);
      if (batch.empty()) continue;
      std::vector<TailIn> in;
      for (auto& b : batch) in.push_back(b.second);
      std::vector<std::vector<float>> audio;
      std::string err;
      const int64_t t0 = now_ns();
      eng_->tail(in, &audio, &err);
      const int64_t t1 = now_ns();
      std::vector<std::shared_ptr<Job>> ready, failed;
      {
        std::lock_guard<std::mutex> lk(mu_);
        ++tail_batches_;
        tail_pieces_ += batch.size();
        max_tail_batch_ = std::max(max_tail_batch_, int(batch.size()));
        tail_busy_ns_ += t1 - t0;
        for (size_t i = 0; i < batch.size(); ++i) {
          auto& job = batch[i].first.job;
          if (!err.empty()) {
            failed.push_back(job);
            continue;
          }
          job->audio[size_t(batch[i].first.index)] = std::move(audio[i]);
          if (--job->remaining == 0) {
            ready.push_back(job);
            if (!job->internal) {
              st_tail_ns_ += t1 - job->t_writer_done;
              st_wq_ns_ += job->t_first_admit - job->t_fe;
              ++completed_;
            }
          }
        }
      }
      for (auto& j : failed) finish(j, 500, "speech_generation_failed", "mithi tail: " + err);
      for (auto& j : ready) {
        if (j->cancelled) finish_cancelled(j);
        else complete(j, t1);
      }
    }
  }

  mithi::EngineConfig cfg_;
  json opt_;
  std::unique_ptr<mithi_hip::Engine> eng_;
  std::unique_ptr<FEPool> fe_;
  int default_voice_ = 0, steps_per_poll_ = 4, max_steps_per_poll_ = 16, tail_batch_ = 16, max_chars_ = 20000;
  bool timing_log_ = false;
  std::string default_lang_ = "en";
  mutable std::mutex mu_;
  std::condition_variable fe_cv_, wcv_, tcv_;
  std::deque<std::shared_ptr<Job>> feq_;
  std::deque<PieceRef> wq_;
  std::deque<std::pair<PieceRef, TailIn>> tq_;
  std::vector<std::shared_ptr<Job>> cancel_jobs_;
  std::unordered_map<uint64_t, std::shared_ptr<Job>> jobs_;
  std::atomic<bool> stopping_{false};
  std::thread writer_thread_, tail_thread_;
  std::vector<std::thread> fe_threads_;
  uint64_t next_tag_ = 1, next_id_ = 1;
  // counters (mu_)
  uint64_t requests_ = 0, pieces_ = 0, writer_steps_ = 0, writer_polls_ = 0, tail_batches_ = 0, tail_pieces_ = 0, completed_ = 0;
  int writer_active_ = 0, max_tail_batch_ = 0;
  int64_t writer_busy_ns_ = 0, tail_busy_ns_ = 0, st_fe_ns_ = 0, st_wq_ns_ = 0, st_writer_ns_ = 0, st_tail_ns_ = 0;
};

}  // namespace

namespace mithi {

std::unique_ptr<Engine> create_hip_engine(const EngineConfig& cfg, const std::string& options_json, int device,
                                          std::string* err) {
  json opt = json::parse(options_json.empty() ? std::string("{}") : options_json, nullptr, false);
  if (opt.is_discarded() || !opt.is_object()) {
    *err = "options_json is not a JSON object";
    return nullptr;
  }
  auto e = std::make_unique<HipEngine>(cfg, std::move(opt));
  if (!e->start(device, err)) return nullptr;
  return e;
}

}  // namespace mithi

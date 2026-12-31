// mc_engine.cc - mithi::Engine on CUDA. One process, one weight copy:
//   front-end helpers (out of process, GPL espeak-ng stays outside) -> writer thread (batched prefill + CUDA-graph
//   writer steps for up to 64 rows) -> decoder threads (own streams) -> PCM s16le, pieces joined with 0.15 s
//   silence and clipped exactly like Mithi.synthesize().
#include <fcntl.h>
#include <signal.h>
#include <sys/wait.h>
#include <unistd.h>

extern char** environ;

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <cstdio>
#include <cstring>
#include <deque>
#include <map>
#include <mutex>
#include <set>
#include <thread>
#include <unordered_map>

#include <nlohmann/json.hpp>

#include "mc_model.h"
#include "mithi/engine.h"

namespace mithi_cuda {
using json = nlohmann::json;

// ------------------------------------------------------------------------------------------- front-end helpers
class Helper {
 public:
  bool start(const std::string& py, const std::string& script, const std::string& assets, const std::string& warm,
             std::string* err) {
    int in[2], out[2];
    if (pipe(in) || pipe(out)) {
      *err = "pipe failed";
      return false;
    }
    // everything the child needs is built before fork (only async-signal-safe calls between fork and exec)
    std::vector<std::string> env_s;
    for (char** e = environ; e && *e; ++e) {
      const std::string kv(*e);
      if (kv.rfind("OMP_NUM_THREADS=", 0) == 0 || kv.rfind("CUDA_VISIBLE_DEVICES=", 0) == 0) continue;
      env_s.push_back(kv);
    }
    env_s.push_back("OMP_NUM_THREADS=1");
    env_s.push_back("CUDA_VISIBLE_DEVICES=");
    std::vector<char*> envp;
    for (auto& kv : env_s) envp.push_back(const_cast<char*>(kv.c_str()));
    envp.push_back(nullptr);
    std::string exe = py;
    if (exe.find('/') == std::string::npos) {   // resolve on PATH in the parent
      const char* path = std::getenv("PATH");
      std::string ps = path ? path : "/usr/bin:/bin";
      size_t b = 0;
      while (b <= ps.size()) {
        const size_t e = ps.find(':', b);
        const std::string cand = ps.substr(b, e == std::string::npos ? std::string::npos : e - b) + "/" + py;
        if (access(cand.c_str(), X_OK) == 0) {
          exe = cand;
          break;
        }
        if (e == std::string::npos) break;
        b = e + 1;
      }
    }
    std::vector<std::string> args_s = {exe, "-I", script, "--assets", assets};
    if (!warm.empty()) {   // languages whose G2P the helper loads before it says ready (first-request latency)
      args_s.push_back("--warm");
      args_s.push_back(warm);
    }
    std::vector<char*> argv;
    for (auto& a : args_s) argv.push_back(const_cast<char*>(a.c_str()));
    argv.push_back(nullptr);
    pid_ = fork();
    if (pid_ == 0) {
      dup2(in[0], 0);
      dup2(out[1], 1);
      close(in[0]); close(in[1]); close(out[0]); close(out[1]);
      execve(argv[0], argv.data(), envp.data());
      _exit(127);
    }
    close(in[0]);
    close(out[1]);
    wfd_ = in[1];
    rf_ = fdopen(out[0], "r");
    std::string line;
    if (!read_line(&line)) {
      *err = "front-end helper did not start (" + script + ")";
      return false;
    }
    try {
      if (!json::parse(line).value("ready", false)) throw std::runtime_error("not ready");
    } catch (...) {
      *err = "front-end helper: bad hello line: " + line.substr(0, 200);
      return false;
    }
    return true;
  }
  ~Helper() {
    if (wfd_ >= 0) close(wfd_);
    if (rf_) fclose(rf_);
    if (pid_ > 0) {
      kill(pid_, SIGTERM);
      waitpid(pid_, nullptr, 0);
    }
  }
  bool call(const std::string& req, std::string* resp) {
    std::string l = req + "\n";
    size_t o = 0;
    while (o < l.size()) {
      const ssize_t w = write(wfd_, l.data() + o, l.size() - o);
      if (w <= 0) return false;
      o += (size_t)w;
    }
    return read_line(resp);
  }

 private:
  bool read_line(std::string* out) {
    out->clear();
    char* buf = nullptr;
    size_t cap = 0;
    const ssize_t n = getline(&buf, &cap, rf_);
    if (n > 0) out->assign(buf, (size_t)n);
    free(buf);
    return n > 0;
  }
  pid_t pid_ = -1;
  int wfd_ = -1;
  FILE* rf_ = nullptr;
};

// ------------------------------------------------------------------------------------------- engine
static const char* kLangs[] = {"hi", "en", "bn", "gu", "kn", "ml", "mr", "or", "pa", "ta", "te"};

struct Req;
struct Piece {
  Req* req = nullptr;
  int index = 0;
  PieceIn in;
  PieceCodes codes;
  int slot = -1;
};
struct Req {
  uint64_t id = 0;
  mithi::Request r;
  mithi::DoneFn done;
  int voice = 0, lang = 0;
  unsigned long long seed = 0;
  std::vector<std::unique_ptr<Piece>> pieces;
  std::vector<std::vector<float>> audio;
  int remaining = 0;
  std::atomic<bool> cancelled{false};
  bool failed = false;
  std::string fail_msg;
  bool finished = false;
  double t_submit = 0, t_fe = 0, t_wr_first = 0, t_wr_done = 0, t_dec_done = 0, fe_ms = 0;
  double dec_ms = 0, te_ms = 0;
};

static double now_ms() {
  return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now().time_since_epoch()).count();
}

struct CudaOpts {
  int decoder_threads = 2;
  int check_every = 4;
  bool graphs = true;
  int max_text_bytes = 20000;
  int max_queue = 1024;
  std::string helper_warm;   // e.g. "en,hi,bn,ta,te" (empty = the helper's default, English)
};

class CudaEngine final : public mithi::Engine {
 public:
  bool init(const mithi::EngineConfig& cfg, const CudaOpts& co, int device, std::string* err) {
    cfg_ = cfg;
    co_ = co;
    Options o;
    o.device = device;
    o.graphs = co.graphs;
    o.check_every = co.check_every;
    o.decoder_threads = co.decoder_threads;
    std::string pack = cfg.pack_dir;
    if (cfg.weights.empty() && !pack.ends_with(".vcmp")) pack += "/mithi.vcmp";
    if (!model_.load(pack, cfg.weights, o, err)) return false;
    writer_ = std::make_unique<Writer>(&model_);
    if (!writer_->init(err)) return false;
    for (int i = 0; i < co.decoder_threads; ++i) decoders_.push_back(std::make_unique<Decoder>(&model_));
    for (int i = 0; i < std::max(1, cfg.helpers); ++i) {
      auto h = std::make_unique<Helper>();
      if (!h->start(cfg.helper_python, cfg.helper_script, cfg.assets_dir, co.helper_warm, err)) return false;
      helpers_.push_back(std::move(h));
    }
    for (size_t i = 0; i < helpers_.size(); ++i) fe_threads_.emplace_back([this, i] { fe_loop((int)i); });
    writer_thread_ = std::thread([this] { writer_loop(); });
    for (size_t i = 0; i < decoders_.size(); ++i) dec_threads_.emplace_back([this, i] { dec_loop((int)i); });
    return true;
  }

  ~CudaEngine() override { shutdown(); }

  bool submit(const mithi::Request& r, mithi::DoneFn done, uint64_t* id, int* http, std::string* code,
              std::string* msg) override {
    auto q = std::make_unique<Req>();
    q->r = r;
    if (q->r.lang.empty()) q->r.lang = cfg_.default_lang;
    if (q->r.voice.empty()) q->r.voice = cfg_.default_voice;
    bool lang_ok = false;
    for (const char* l : kLangs) lang_ok |= q->r.lang == l;
    const auto& wl = model_.writer_langs();
    auto li = std::find(wl.begin(), wl.end(), q->r.lang);
    if (!lang_ok || li == wl.end()) {
      *http = 400; *code = "invalid_language"; *msg = "unknown language " + q->r.lang;
      return false;
    }
    const auto& vs = model_.voices();
    auto vi = std::find(vs.begin(), vs.end(), q->r.voice);
    if (vi == vs.end()) {
      *http = 400; *code = "voice_not_found"; *msg = "unknown voice " + q->r.voice;
      return false;
    }
    bool blank = true;
    for (char c : q->r.text) blank &= std::isspace((unsigned char)c) != 0;
    if (q->r.text.empty() || blank) {
      *http = 400; *code = "invalid_input"; *msg = "input must not be blank";
      return false;
    }
    if ((int)q->r.text.size() > co_.max_text_bytes) {
      *http = 400; *code = "request_too_large"; *msg = "input too long";
      return false;
    }
    if (q->r.writer_temp || q->r.top_p) {
      *http = 400; *code = "unsupported"; *msg = "this backend serves the shipped sampling settings only";
      return false;
    }
    q->voice = (int)(vi - vs.begin());
    q->lang = (int)(li - wl.begin());
    q->seed = r.seed ? *r.seed : model_.default_seed;
    q->done = std::move(done);
    q->t_submit = now_ms();
    {
      std::lock_guard<std::mutex> lk(mu_);
      if (!fatal_.empty()) {
        *http = 503; *code = "service_unavailable"; *msg = "engine failure: " + fatal_;
        return false;
      }
      if ((int)fe_q_.size() >= co_.max_queue) {
        *http = 503; *code = "overloaded"; *msg = "queue full";
        return false;
      }
      q->id = ++next_id_;
      *id = q->id;
      Req* raw = q.get();
      reqs_[q->id] = std::move(q);
      fe_q_.push_back(raw);
    }
    fe_cv_.notify_one();
    return true;
  }

  void cancel(uint64_t id) override {
    std::lock_guard<std::mutex> lk(mu_);
    auto it = reqs_.find(id);
    if (it != reqs_.end()) it->second->cancelled = true;
  }

  std::string info_json() const override {
    json j;
    j["voices"] = model_.voices();
    j["backend"] = "mithi-cuda-native";
    j["languages"] = std::vector<std::string>(std::begin(kLangs), std::end(kLangs));
    return j.dump();
  }
  std::string stats_json() const override {
    json j;
    j["completed"] = completed_.load();
    j["writer_steps"] = steps_.load();
    j["writer_rows_max"] = rows_max_.load();
    return j.dump();
  }

  void shutdown() override {
    {
      std::lock_guard<std::mutex> lk(mu_);
      if (stop_) return;
      stop_ = true;
    }
    fe_cv_.notify_all();
    wr_cv_.notify_all();
    dec_cv_.notify_all();
    for (auto& t : fe_threads_) t.join();
    if (writer_thread_.joinable()) writer_thread_.join();
    for (auto& t : dec_threads_) t.join();
    std::vector<Req*> left;
    {
      std::lock_guard<std::mutex> lk(mu_);
      for (auto& kv : reqs_)
        if (!kv.second->finished) left.push_back(kv.second.get());
    }
    for (Req* q : left) finish(q, 499, "cancelled", "engine shut down");
    helpers_.clear();
  }

 private:
  void finish(Req* q, int http, const std::string& code, const std::string& msg) {
    mithi::Result res;
    if (http == 200) {
      // Mithi.synthesize(): pieces joined with 0.15 s of silence, clip to [-1, 1]; board PCM: rint(x * 32768)
      size_t n = 0;
      for (size_t i = 0; i < q->audio.size(); ++i) n += q->audio[i].size() + (i ? 3600 : 0);
      res.pcm.reserve(n);
      for (size_t i = 0; i < q->audio.size(); ++i) {
        if (i) res.pcm.insert(res.pcm.end(), 3600, 0);
        for (float v : q->audio[i]) {
          const float c = v < -1.f ? -1.f : (v > 1.f ? 1.f : v);
          double d = std::nearbyint((double)c * 32768.0);
          d = d < -32768.0 ? -32768.0 : (d > 32767.0 ? 32767.0 : d);
          res.pcm.push_back((int16_t)d);
        }
      }
      json t;
      t["frontend_ms"] = q->fe_ms;
      t["queue_to_writer_ms"] = q->t_wr_first - q->t_fe;
      t["writer_ms"] = q->t_wr_done - q->t_wr_first;
      t["decoder_gpu_ms"] = q->dec_ms;
      t["total_ms"] = now_ms() - q->t_submit;
      t["pieces"] = (int)q->pieces.size();
      res.timing_json = t.dump();
      if (cfg_.trace) {
        for (auto& p : q->pieces) {
          res.dec_ids.push_back(p->codes.dec_ids);
          std::vector<std::array<int, 12>> c;
          for (auto& row : p->codes.codes) {
            std::array<int, 12> a{};
            a[0] = row[0];
            for (int j = 1; j < 12; ++j) a[j] = row[j + 1];
            c.push_back(a);
          }
          res.codes.push_back(c);
        }
      }
    }
    mithi::DoneFn done;
    {
      std::lock_guard<std::mutex> lk(mu_);
      if (q->finished) return;
      q->finished = true;
      done = std::move(q->done);
    }
    if (http == 200) completed_++;
    if (done) done(http, code, msg, std::move(res));
    std::lock_guard<std::mutex> lk(mu_);
    reqs_.erase(q->id);
  }

  void fe_loop(int hi) {
    for (;;) {
      Req* q = nullptr;
      {
        std::unique_lock<std::mutex> lk(mu_);
        fe_cv_.wait(lk, [&] { return stop_ || !fe_q_.empty(); });
        if (stop_) return;
        q = fe_q_.front();
        fe_q_.pop_front();
      }
      if (q->cancelled) {
        finish(q, 499, "cancelled", "cancelled");
        continue;
      }
      const double t0 = now_ms();
      json jr{{"id", (long long)q->id}, {"text", q->r.text}, {"lang", q->r.lang},
              {"max_phonemes", model_.max_phonemes}};
      std::string resp;
      if (!helpers_[hi]->call(jr.dump(), &resp)) {
        finish(q, 503, "service_unavailable", "front-end helper died");
        continue;
      }
      try {
        const json j = json::parse(resp);
        if (j.contains("error")) {
          finish(q, 400, "invalid_input", j["error"].get<std::string>());
          continue;
        }
        int idx = 0;
        for (auto& pj : j["pieces"]) {
          auto p = std::make_unique<Piece>();
          p->req = q;
          p->index = idx++;
          p->in.ids = pj["ids"].get<std::vector<int>>();
          p->in.tok_word = pj["tok_word"].get<std::vector<int>>();
          p->in.has_words = pj["has_words"].get<int>() != 0;
          p->in.n_words = pj["n_words"].get<int>();
          p->in.sp_ids = pj["sp_ids"].get<std::vector<int>>();
          p->in.sp_owner = pj["sp_owner"].get<std::vector<int>>();
          p->in.n_ps = pj["n_ps"].get<int>();
          if ((int)p->in.ids.size() > kEmax || (int)p->in.sp_ids.size() > 1024) {
            throw std::runtime_error("piece too long");
          }
          q->pieces.push_back(std::move(p));
        }
      } catch (const std::exception& e) {
        finish(q, 400, "invalid_input", std::string("front end: ") + e.what());
        continue;
      }
      if (q->pieces.empty()) {
        finish(q, 400, "invalid_input", "no speakable text");
        continue;
      }
      q->fe_ms = now_ms() - t0;
      q->t_fe = now_ms();
      q->audio.resize(q->pieces.size());
      q->remaining = (int)q->pieces.size();
      {
        std::lock_guard<std::mutex> lk(mu_);
        for (auto& p : q->pieces) wr_q_.push_back(p.get());
      }
      wr_cv_.notify_one();
    }
  }

  void writer_loop() {
    std::vector<Piece*> slot_piece(kSlots, nullptr);
    int active = 0;
    try {
      for (;;) {
        std::vector<Piece*> admit;
        {
          std::unique_lock<std::mutex> lk(mu_);
          if (active == 0) wr_cv_.wait(lk, [&] { return stop_ || !wr_q_.empty(); });
          if (stop_) return;
          int free_slots = kSlots - active;
          int tok = 0;
          while (!wr_q_.empty() && free_slots > 0) {
            Piece* p = wr_q_.front();
            const int n = (int)std::max(p->in.ids.size(), p->in.sp_ids.size());
            if (!admit.empty() && tok + n > 3800) break;
            wr_q_.pop_front();
            if (p->req->cancelled) {
              dec_q_.push_back(p);   // the decoder thread accounts for it and finishes the request as cancelled
              dec_cv_.notify_one();
              continue;
            }
            admit.push_back(p);
            tok += n;
            --free_slots;
          }
        }
        if (!admit.empty()) {
          std::vector<const PieceIn*> ins;
          std::vector<int> slots, spk, lang;
          std::vector<unsigned long long> seeds;
          int s = 0;
          for (Piece* p : admit) {
            while (slot_piece[s]) ++s;
            slot_piece[s] = p;
            p->slot = s;
            ins.push_back(&p->in);
            slots.push_back(s);
            spk.push_back(p->req->voice);
            lang.push_back(p->req->lang);
            seeds.push_back(p->req->seed);
            if (p->index == 0) p->req->t_wr_first = now_ms();
            ++active;
          }
          const double ta = now_ms();
          writer_->admit(ins, slots, spk, lang, seeds);
          if (wtrace_) std::fprintf(stderr, "{\"wtrace\":\"admit\",\"pieces\":%zu,\"ms\":%.3f}\n", ins.size(), now_ms() - ta);
        }
        if (active == 0) continue;
        int max_slot = 0;
        for (int s = 0; s < kSlots; ++s)
          if (slot_piece[s]) max_slot = s;
        const double ts = now_ms();
        writer_->steps(co_.check_every, max_slot);
        steps_ += co_.check_every;
        rows_max_ = std::max(rows_max_.load(), active);
        const auto fin = writer_->poll_finished();
        if (wtrace_) {
          w_steps_ms_ += now_ms() - ts;
          w_chunks_ += 1;
        }
        for (int s : fin) {
          Piece* p = slot_piece[s];
          if (!p) continue;
          writer_->read_codes(s, &p->codes);
          if (wtrace_ && active == 1) {
            std::fprintf(stderr, "{\"wtrace\":\"done\",\"tokens\":%zu,\"chunks\":%d,\"chunk_ms_sum\":%.3f,\"since_first_ms\":%.3f}\n",
                         p->codes.dec_ids.size(), w_chunks_, w_steps_ms_, now_ms() - p->req->t_wr_first);
            w_chunks_ = 0;
            w_steps_ms_ = 0;
          }
          slot_piece[s] = nullptr;
          --active;
          {
            std::lock_guard<std::mutex> lk(mu_);
            dec_q_.push_back(p);
          }
          dec_cv_.notify_one();
        }
        // cancelled rows: stop them at once
        for (int s = 0; s < kSlots; ++s) {
          Piece* p = slot_piece[s];
          if (p && p->req->cancelled) {
            writer_->deactivate(s);
            slot_piece[s] = nullptr;
            --active;
            std::lock_guard<std::mutex> lk(mu_);
            dec_q_.push_back(p);   // the decoder thread finishes the request as cancelled
            dec_cv_.notify_one();
          }
        }
      }
    } catch (const std::exception& e) {
      // Sticky device / engine error: fail everything in flight and refuse new work (the supervisor restarts us).
      std::fprintf(stderr, "mithi-cuda writer thread: %s\n", e.what());
      std::vector<Req*> all;
      {
        std::lock_guard<std::mutex> lk(mu_);
        fatal_ = e.what();
        for (auto& kv : reqs_)
          if (!kv.second->finished) all.push_back(kv.second.get());
        wr_q_.clear();
      }
      for (Req* q : all) finish(q, 503, "service_unavailable", std::string("engine failure: ") + e.what());
    }
  }

  void dec_loop(int di) {
    Decoder& D = *decoders_[di];
    for (;;) {
      Piece* p = nullptr;
      {
        std::unique_lock<std::mutex> lk(mu_);
        dec_cv_.wait(lk, [&] { return stop_ || !dec_q_.empty(); });
        if (stop_) return;
        p = dec_q_.front();
        dec_q_.pop_front();
      }
      Req* q = p->req;
      if (q->cancelled) {
        bool last;
        {
          std::lock_guard<std::mutex> lk(mu_);
          last = --q->remaining == 0;
        }
        if (last) finish(q, 499, "cancelled", "cancelled");
        continue;
      }
      if (p->index == (int)q->pieces.size() - 1) q->t_wr_done = now_ms();
      DecodeOut out;
      std::string err;
      const bool ok = D.run(p->codes, q->voice, p->in.n_ps, q->seed, &out, &err);
      bool last;
      {
        std::lock_guard<std::mutex> lk(mu_);
        q->audio[p->index] = std::move(out.audio);
        q->dec_ms += out.ms_gen + out.ms_te;
        last = --q->remaining == 0;
      }
      if (!ok) {
        std::fprintf(stderr, "mithi-cuda decoder: %s\n", err.c_str());
        std::lock_guard<std::mutex> lk(mu_);
        q->failed = true;
        q->fail_msg = err;
      }
      if (last) {
        if (q->failed) finish(q, 500, "speech_generation_failed", q->fail_msg);
        else finish(q, q->cancelled ? 499 : 200, q->cancelled ? "cancelled" : "", "");
      }
    }
  }

  mithi::EngineConfig cfg_;
  CudaOpts co_;
  Model model_;
  std::unique_ptr<Writer> writer_;
  std::vector<std::unique_ptr<Decoder>> decoders_;
  std::vector<std::unique_ptr<Helper>> helpers_;
  std::vector<std::thread> fe_threads_, dec_threads_;
  std::thread writer_thread_;
  std::mutex mu_;
  std::condition_variable fe_cv_, wr_cv_, dec_cv_;
  std::deque<Req*> fe_q_;
  std::deque<Piece*> wr_q_, dec_q_;
  std::unordered_map<uint64_t, std::unique_ptr<Req>> reqs_;
  uint64_t next_id_ = 0;
  bool stop_ = false;
  std::string fatal_;
  std::atomic<long long> completed_{0}, steps_{0};
  std::atomic<int> rows_max_{0};
  bool wtrace_ = std::getenv("MM_MITHI_WTRACE") != nullptr;   // per-piece writer timing on stderr (c1 analysis)
  int w_chunks_ = 0;
  double w_steps_ms_ = 0;
};

}  // namespace mithi_cuda

namespace mithi {
std::unique_ptr<Engine> create_cuda_engine(const EngineConfig& cfg, const std::string& options_json, int device,
                                           std::string* err) {
  mithi_cuda::CudaOpts co;
  try {
    const auto o = nlohmann::json::parse(options_json.empty() ? "{}" : options_json);
    co.decoder_threads = o.value("decoder_threads", co.decoder_threads);
    co.check_every = o.value("check_every", co.check_every);
    co.graphs = o.value("graphs", co.graphs);
    co.max_text_bytes = o.value("max_text_bytes", co.max_text_bytes);
    co.max_queue = o.value("max_queue", co.max_queue);
    co.helper_warm = o.value("helper_warm", co.helper_warm);
  } catch (const std::exception& e) {
    *err = std::string("options_json: ") + e.what();
    return nullptr;
  }
  auto e = std::make_unique<mithi_cuda::CudaEngine>();
  if (!e->init(cfg, co, device, err)) return nullptr;
  return e;
}
}  // namespace mithi

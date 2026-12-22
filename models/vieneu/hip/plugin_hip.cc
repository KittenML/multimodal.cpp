// models/vieneu/hip/plugin_hip.cc: the "vieneu-v3-turbo" HIP backend (lanes.json backend "vck-hip") on multimodal.h.
// The C++/HIP engine (vn_engine.h) does all model work in-process. Text -> prompt token ids runs in an out-of-process
// front-end helper (implementation transport: 4-byte little-endian length + JSON per frame over the helper's stdin/stdout)
// until the native VieNeu front end (models/vieneu/arm/frontend, vieneu-phone) lands; the helper is the vendor's
// own normaliser + SEA-G2P + tokenizer (models/vieneu/hip/tools/frontend_sidecar.py), so no Python runs in this process.
#include <fcntl.h>
#include <signal.h>
#include <spawn.h>
#include <sys/wait.h>
#include <unistd.h>

#include <atomic>
#include <cmath>
#include <cstdio>
#include <condition_variable>
#include <cstring>
#include <deque>
#include <map>
#include <mutex>
#include <random>
#include <thread>

#include "backend.h"
#include "vc/registry.h"
#include "vn_engine.h"
#include "vn_pack.h"
#if defined(MM_VIENEU_HAS_CPU)
// Native VieNeu frontend and Perth shared with the CPU backend: Rust vnfe (SEA-G2P, tokenizers and chunking)
// and vcvn::Perth.
#include "../cpu/frontend/vnfe.h"
#include "../cpu/vcpk.h"
#include "../cpu/perth.h"
#define VNH_NATIVE 1
#else
#define VNH_NATIVE 0
#endif

extern char** environ;

namespace vc::vieneu {
namespace {

using vnh::Json;
using vnh::json_parse;
constexpr int kRate = 48000;

// ---- front-end helper pool ----------------------------------------------------------------------------------
class Helper {
 public:
  ~Helper() { stop(); }
  bool start(const std::vector<std::string>& argv, std::string* err) {
    int in[2], out[2];
    if (pipe2(in, O_CLOEXEC) || pipe2(out, O_CLOEXEC)) {
      *err = "pipe failed";
      return false;
    }
    posix_spawn_file_actions_t fa;
    posix_spawn_file_actions_init(&fa);
    posix_spawn_file_actions_adddup2(&fa, in[0], 0);
    posix_spawn_file_actions_adddup2(&fa, out[1], 1);
    std::vector<char*> av;
    for (const auto& a : argv) av.push_back(const_cast<char*>(a.c_str()));
    av.push_back(nullptr);
    const int rc = posix_spawnp(&pid_, av[0], &fa, nullptr, av.data(), environ);
    posix_spawn_file_actions_destroy(&fa);
    ::close(in[0]);
    ::close(out[1]);
    if (rc != 0) {
      ::close(in[1]);
      ::close(out[0]);
      *err = "cannot start front-end helper " + argv[0];
      return false;
    }
    wfd_ = in[1];
    rfd_ = out[0];
    return true;
  }
  void stop() {
    if (wfd_ >= 0) ::close(wfd_);
    if (rfd_ >= 0) ::close(rfd_);
    wfd_ = rfd_ = -1;
    if (pid_ > 0) {
      kill(pid_, SIGTERM);
      int st;
      waitpid(pid_, &st, 0);
      pid_ = -1;
    }
  }
  bool call(const std::string& req, std::string* resp) {
    const uint32_t n = static_cast<uint32_t>(req.size());
    if (!write_all(&n, 4) || !write_all(req.data(), n)) return false;
    uint32_t m = 0;
    if (!read_all(&m, 4) || m > (64u << 20)) return false;
    resp->resize(m);
    return read_all(resp->data(), m);
  }

 private:
  bool write_all(const void* p, size_t n) {
    const char* c = static_cast<const char*>(p);
    while (n) {
      const ssize_t k = ::write(wfd_, c, n);
      if (k <= 0) return false;
      c += k;
      n -= static_cast<size_t>(k);
    }
    return true;
  }
  bool read_all(void* p, size_t n) {
    char* c = static_cast<char*>(p);
    while (n) {
      const ssize_t k = ::read(rfd_, c, n);
      if (k <= 0) return false;
      c += k;
      n -= static_cast<size_t>(k);
    }
    return true;
  }
  pid_t pid_ = -1;
  int wfd_ = -1, rfd_ = -1;
};

std::string json_str(const std::string& s) {
  std::string o = "\"";
  for (unsigned char c : s) {
    switch (c) {
      case '"': o += "\\\""; break;
      case '\\': o += "\\\\"; break;
      case '\n': o += "\\n"; break;
      case '\r': o += "\\r"; break;
      case '\t': o += "\\t"; break;
      default:
        if (c < 0x20) {
          char b[8];
          std::snprintf(b, sizeof b, "\\u%04x", c);
          o += b;
        } else {
          o += static_cast<char>(c);
        }
    }
  }
  return o + "\"";
}

struct Chunk {
  std::vector<int32_t> ids;  // text token ids incl. style, start and end tokens
  int cap = 300;             // frame cap (vendor max_expected_frames, capped by max_new_frames)
  float pause_before_s = 0;  // vendor gaps_to_silence of the boundary before this chunk (0 for the first)
};

// core_utils.edge_silence(wav, 48000, -45 dB, 10-ms windows) -> (lead, tail) samples, and pause_pad_samples.
std::pair<long, long> edge_silence(const std::vector<float>& w) {
  const long n = static_cast<long>(w.size()), win = 480, nw = n / win;
  if (nw == 0) return {n, 0};
  const double th = std::pow(10.0, -45.0 / 20.0);
  long first = -1, last = -1;
  for (long k = 0; k < nw; ++k) {
    double acc = 0;
    for (long i = 0; i < win; ++i) acc += std::fabs(w[k * win + i]);
    if (acc / win > th) {
      if (first < 0) first = k;
      last = k;
    }
  }
  if (first < 0) return {n, 0};
  return {first * win, n - (last + 1) * win};
}
long pause_pad_samples(const std::vector<float>& prev, const std::vector<float>& next, float pause_s) {
  auto [lead_prev, tail] = edge_silence(prev);
  if (lead_prev == static_cast<long>(prev.size())) tail = static_cast<long>(prev.size());
  const long lead = edge_silence(next).first;
  const long want = static_cast<long>(std::round(double(pause_s) * 100.0) / 100.0 * kRate);
  return std::max(0L, want - tail - lead);
}

struct Job {
  RequestHandle h;
  std::string text;
  int voice = -1;
  vnh::Sampling s;
  uint64_t seed = 0;
  int format = MM_FORMAT_PCM;
  int max_frames = 300;
  std::vector<Chunk> chunks;
  size_t next = 0;
  int64_t engine_id = 0;
  int64_t samples = 0;
  int chunk_index = 0;
  std::atomic<bool> cancelled{false};
  // output side (engine thread without Perth, one output worker with Perth; per-job order is kept either way)
  int cur_chunk = -1;                  // chunk of the next audio block
  bool chunk_started = false;          // engine side: first block of the current chunk seen
  std::vector<float> last_block;       // last emitted pre-watermark block (pause padding at the next chunk)
  bool have_last = false;
  bool done = false;
};

struct OutItem {
  std::shared_ptr<Job> j;
  int kind = 0;  // 0 audio, 1 done
  int chunk = 0;
  bool first_of_chunk = false;
  std::vector<float> pcm;
  int status = 0;
  std::string msg;
};

class HipInstance final : public ModelInstance {
 public:
  ~HipInstance() override { shutdown(); }

  Status init(const LoadContext& ctx) {
    sink_ = ctx.sink;
    Json opt;
    std::string err;
    if (!json_parse(ctx.options_json.empty() ? std::string("{}") : ctx.options_json, &opt, &err))
      return Status::Error(MM_ERR_INVALID_ARGUMENT, "options_json: " + err, "options_json");
    vnh::EngineConfig c;
    c.pack_path = opt.str("pack", ctx.desc && ctx.desc->pack ? ctx.desc->pack : "");
    if (c.pack_path.empty()) return Status::Error(MM_ERR_INVALID_ARGUMENT, "vieneu-hip: no pack path", "pack");
    c.device = ctx.device;
    c.max_rows = static_cast<int>(opt.num("max_rows", 64));
    c.max_pos = static_cast<int>(opt.num("max_pos", 1024));
    c.codec_frames = static_cast<int>(opt.num("codec_frames", 4));
    c.leadin = static_cast<int>(opt.num("leadin", 2));
    c.async_codec = opt.num("async_codec", 1) != 0;
    c.rms_mode_bb = static_cast<int>(opt.num("rms_mode_bb", 0));
    c.rms_mode_ad = static_cast<int>(opt.num("rms_mode_ad", 0));
    eng_ = vnh::Engine::create(c, &err);
    if (!eng_) return Status::Error(MM_ERR_INTERNAL, "vieneu-hip engine: " + err, "pack");
    default_voice_ = opt.str("default_voice", "");
    max_chars_ = static_cast<int>(opt.num("max_chars", 256));
    min_chunk_chars_ = static_cast<int>(opt.num("min_chunk_chars", 20));
    style_ = static_cast<int>(opt.num("style_id", 16));
    tps_ = static_cast<int>(opt.num("tps_id", 3));
    tpe_ = static_cast<int>(opt.num("tpe_id", 4));
    const std::string pdir = c.pack_path.substr(0, c.pack_path.find_last_of('/') + 1);
    const std::string fe = opt.str("frontend", VNH_NATIVE ? "native" : "sidecar");
    const int nh = static_cast<int>(opt.num("frontend_procs", 8));
    if (fe == "native") {
#if VNH_NATIVE
      fe_ = vnfe_create(opt.str("sea_g2p_bin", pdir + "sea_g2p.bin").c_str(),
                        opt.str("tokenizer_json", pdir + "tokenizer.json").c_str());
      if (!fe_) return Status::Error(MM_ERR_INTERNAL, std::string("native front end: ") + vnfe_last_error(), "options");
      frontend_name_ = "native (vnfe: SEA-G2P 0.9.1 core + tokenizers, vendor chunker port)";
#else
      return Status::Error(MM_ERR_UNSUPPORTED, "native front end not compiled in (needs the vieneu-cpu backend deps)",
                           "frontend");
#endif
    } else {
      std::vector<std::string> argv;
      if (const Json* fc = opt.get("frontend_cmd"))
        for (const Json& a : fc->a) argv.push_back(a.s);
      if (argv.empty()) return Status::Error(MM_ERR_INVALID_ARGUMENT, "vieneu-hip: frontend_cmd is required", "options");
      for (int i = 0; i < nh; ++i) {
        auto hp = std::make_unique<Helper>();
        if (!hp->start(argv, &err)) return Status::Error(MM_ERR_INTERNAL, err, "frontend_cmd");
        helpers_.push_back(std::move(hp));
      }
      frontend_name_ = "vendor Python sidecar (out of process)";
    }
    watermark_ = opt.num("watermark", 0) != 0;
    if (watermark_) {
#if VNH_NATIVE
      perth_ = vcvn::Perth::load(opt.str("perth", vcvn::vcpk_file(pdir, "perth")), &err);
      if (!perth_) return Status::Error(MM_ERR_INTERNAL, "perth: " + err, "options");
#else
      return Status::Error(MM_ERR_UNSUPPORTED, "Perth not compiled in (needs the vieneu-cpu backend deps)", "watermark");
#endif
      const int no = static_cast<int>(opt.num("perth_threads", 8));
      for (int i = 0; i < no; ++i) outq_.push_back(std::make_unique<OutQ>());
      for (int i = 0; i < no; ++i) out_workers_.emplace_back([this, i] { out_work(i); });
    }
    for (int i = 0; i < nh; ++i) workers_.emplace_back([this, i] { work(i); });
    return Status::Ok();
  }

  void info(mm_model_info* out) const override {
    out->task = MM_TASK_TTS;
    // Batch invariance and seeded determinism hold by construction (per-row fixed-order GEMMs and reductions, a
    // sampler keyed by (seed, frame, codebook), codec attention chunks at absolute positions) and are tested:
    // same text + seed -> identical PCM bytes at c1 / c16 / c64 and across fresh processes (tools/determinism_test.py).
    out->caps = MM_CAP_TTS | MM_CAP_STREAM_AUDIO_OUT | MM_CAP_CROSS_REQUEST_BATCHING | MM_CAP_SEEDED_DETERMINISM |
                MM_CAP_BATCH_INVARIANT | (watermark_ ? MM_CAP_MARKING : 0u);
    out->sample_rate = kRate;
  }
  std::string stats_json() const override {
    std::string e = eng_ ? eng_->stats_json() : "{}";
    return "{\"engine\":" + e + ",\"frontend\":" + json_str(frontend_name_) +
           ",\"watermark\":" + (watermark_ ? "\"perth-native\"" : "false") + "}";
  }

  Status voice_lookup(const char* name, uint64_t* out) override {
    const auto& vs = eng_->voices();
    for (size_t i = 0; i < vs.size(); ++i)
      if (vs[i].name == name) {
        *out = i + 1;
        return Status::Ok();
      }
    return Status::Error(MM_ERR_INVALID_VOICE, std::string("unknown voice ") + name, "voice");
  }
  Status voice_info(uint64_t id, mm_voice_info* out) override {
    const auto& vs = eng_->voices();
    if (id == 0 || id > vs.size()) return Status::Error(MM_ERR_INVALID_VOICE, "unknown voice", "voice");
    std::snprintf(out->name, sizeof out->name, "%s", vs[id - 1].name.c_str());
    std::snprintf(out->language, sizeof out->language, "vi");
    return Status::Ok();
  }
  Status voices_json(std::string* out) override {
    std::string j = "[";
    const auto& vs = eng_->voices();
    for (size_t i = 0; i < vs.size(); ++i) j += (i ? "," : "") + std::string("{\"name\":") + json_str(vs[i].name) + ",\"language\":\"vi\"}";
    *out = j + "]";
    return Status::Ok();
  }

  Status tts_submit(const RequestHandle& h, const mm_tts_params& p) override {
    if (p.format != MM_FORMAT_PCM && p.format != MM_FORMAT_F32)
      return Status::Error(MM_ERR_INVALID_REQUEST, "vieneu-hip streams pcm or f32", "response_format");
    if (!p.text || p.text_len == 0) return Status::Error(MM_ERR_INVALID_REQUEST, "empty input", "input");
    if (p.speed != 0 && p.speed != 1)
      return Status::Error(MM_ERR_UNSUPPORTED, "VieNeu supports speed 1.0 only", "speed");
    auto j = std::make_shared<Job>();
    j->h = h;
    j->text.assign(p.text, p.text_len);
    j->format = p.format;
    if (p.voice != MM_INVALID_ID) {
      j->voice = static_cast<int>(p.voice) - 1;
    } else if (!default_voice_.empty()) {
      uint64_t v = 0;
      if (voice_lookup(default_voice_.c_str(), &v).ok()) j->voice = static_cast<int>(v) - 1;
    } else if (!eng_->voices().empty()) {
      j->voice = 0;
    }
    if (j->voice >= static_cast<int>(eng_->voices().size()))
      return Status::Error(MM_ERR_INVALID_VOICE, "unknown voice", "voice");
    const mm_sampler& sm = p.sampler;
    if (sm.temperature > 0 || sm.present) {
      if (sm.temperature >= 0) j->s.temperature = static_cast<float>(sm.temperature);
      if (sm.top_p > 0) j->s.top_p = static_cast<float>(sm.top_p);
      if (sm.top_k > 0) j->s.top_k = static_cast<int>(sm.top_k);
      if (sm.repetition_penalty > 0) j->s.rep_penalty = static_cast<float>(sm.repetition_penalty);
      if (sm.max_new_tokens > 0) j->max_frames = static_cast<int>(std::min<int64_t>(sm.max_new_tokens, 300));
    }
    if (p.flags & MM_REQ_SEED) {
      j->seed = p.seed;
    } else {
      std::lock_guard<std::mutex> lk(mu_);
      j->seed = rng_();
    }
    {
      std::lock_guard<std::mutex> lk(mu_);
      if (stopping_) return Status::Error(MM_ERR_SERVICE_UNAVAILABLE, "model is shutting down");
      jobs_[h.id] = j;
      q_.push_back(j);
    }
    cv_.notify_one();
    return Status::Ok();
  }

  Status cancel(uint64_t id, int32_t) override {
    std::shared_ptr<Job> j;
    {
      std::lock_guard<std::mutex> lk(mu_);
      auto it = jobs_.find(id);
      if (it == jobs_.end()) return Status::Ok();
      j = it->second;
      j->cancelled = true;
    }
    if (j->engine_id) eng_->cancel(j->engine_id);
    return Status::Ok();
  }

  void shutdown() override {
    {
      std::lock_guard<std::mutex> lk(mu_);
      if (stopping_ && workers_.empty()) return;
      stopping_ = true;
    }
    cv_.notify_all();
    for (auto& t : workers_)
      if (t.joinable()) t.join();
    workers_.clear();
    std::vector<std::shared_ptr<Job>> left;
    {
      std::lock_guard<std::mutex> lk(mu_);
      for (auto& [id, j] : jobs_) left.push_back(j);
    }
    for (auto& j : left)
      if (j->engine_id) eng_->cancel(j->engine_id);
    eng_.reset();  // joins the engine thread; remaining requests get on_done
    for (auto& q : outq_) {
      std::lock_guard<std::mutex> lk(q->mu);
      out_stop_ = true;
    }
    for (auto& q : outq_) q->cv.notify_all();
    for (auto& t : out_workers_)
      if (t.joinable()) t.join();
    out_workers_.clear();
    for (auto& j : left) finish(j, MM_ERR_SERVICE_UNAVAILABLE, "shutdown");
    helpers_.clear();
#if VNH_NATIVE
    if (fe_) vnfe_destroy(fe_), fe_ = nullptr;
#endif
  }

 private:
  void work(int i) {
    for (;;) {
      std::shared_ptr<Job> j;
      {
        std::unique_lock<std::mutex> lk(mu_);
        cv_.wait(lk, [&] { return stopping_ || !q_.empty(); });
        if (stopping_) return;
        j = q_.front();
        q_.pop_front();
      }
      if (j->cancelled) {
        finish(j, MM_ERR_CANCELLED, "cancelled");
        continue;
      }
      std::string resp, err;
#if VNH_NATIVE
      if (fe_) {
        vnfe_result* fr = vnfe_prepare(fe_, j->text.c_str(), max_chars_, min_chunk_chars_);
        if (!fr) {
          finish(j, MM_ERR_INVALID_REQUEST, std::string("front end: ") + vnfe_last_error());
          continue;
        }
        const int nc = vnfe_result_count(fr);
        for (int ci = 0; ci < nc; ++ci) {
          vnfe_chunk ch{};
          vnfe_result_chunk(fr, ci, &ch);
          Chunk k;
          k.ids.push_back(style_);
          k.ids.push_back(tps_);
          k.ids.insert(k.ids.end(), ch.ids, ch.ids + ch.n_ids);
          k.ids.push_back(tpe_);
          k.cap = std::min(j->max_frames, static_cast<int>(ch.max_frames));
          k.pause_before_s = ci > 0 ? ch.pause_before_s : 0.f;
          j->chunks.push_back(std::move(k));
        }
        vnfe_result_free(fr);
        if (j->chunks.empty()) {
          finish(j, MM_OK, "");
          continue;
        }
        start_chunk(j);
        continue;
      }
#endif
      const std::string req = "{\"id\":" + std::to_string(j->h.id) + ",\"lang\":\"vi\",\"text\":" + json_str(j->text) +
                              ",\"max_frames\":" + std::to_string(j->max_frames) + "}";
      if (!helpers_[i]->call(req, &resp)) {
        finish(j, MM_ERR_INTERNAL, "front-end helper failed");
        continue;
      }
      Json r;
      if (!json_parse(resp, &r, &err) || (r.get("error") && r.get("error")->type == Json::Str)) {
        finish(j, MM_ERR_INVALID_REQUEST, "front end: " + (err.empty() ? r.str("error") : err));
        continue;
      }
      if (const Json* ch = r.get("chunks")) {
        float prev_pause = 0.f;
        for (const Json& c : ch->a) {
          Chunk k;
          if (const Json* ids = c.get("ids"))
            for (const Json& v : ids->a) k.ids.push_back(static_cast<int32_t>(v.n));
          k.cap = static_cast<int>(c.num("cap", 300));
          k.pause_before_s = prev_pause;
          prev_pause = static_cast<float>(c.num("pause_s", 0));
          if (!k.ids.empty()) j->chunks.push_back(std::move(k));
        }
      }
      if (j->chunks.empty()) {
        finish(j, MM_OK, "");
        continue;
      }
      start_chunk(j);
    }
  }

  // Prompt rows for one chunk: text rows [ids] (audio channels padded) + the voice's reference-code rows.
  void start_chunk(const std::shared_ptr<Job>& j) {
    const Chunk& c = j->chunks[j->next];
    vnh::Request r;
    const int pad = 1024, ref_slot = 7;
    for (int32_t id : c.ids) {
      r.rows.push_back(id);
      for (int k = 0; k < 16; ++k) r.rows.push_back(pad);
    }
    if (j->voice >= 0) {
      const auto& rc = eng_->voices()[j->voice].ref_codes;
      for (size_t f = 0; f + 16 <= rc.size(); f += 16) {
        r.rows.push_back(ref_slot);
        r.rows.insert(r.rows.end(), rc.begin() + f, rc.begin() + f + 16);
      }
    }
    r.voice = j->voice;
    r.sampling = j->s;
    r.seed = j->seed + 0x9E3779B97F4A7C15ULL * j->next;
    r.max_frames = std::min(c.cap, j->max_frames);
    std::weak_ptr<Job> wj = j;
    const int chunk = static_cast<int>(j->next);
    j->chunk_started = false;
    r.on_audio = [this, wj, chunk](const float* pcm, int n) {
      auto jj = wj.lock();
      if (!jj || n <= 0) return;
      const bool first = !jj->chunk_started;
      jj->chunk_started = true;
      if (outq_.empty()) {
        block_out(jj, std::vector<float>(pcm, pcm + n), chunk, first);  // no Perth: emit on the engine thread
      } else {
        OutItem it;
        it.j = jj;
        it.chunk = chunk;
        it.first_of_chunk = first;
        it.pcm.assign(pcm, pcm + n);
        post(std::move(it));
      }
    };
    r.on_done = [this, wj](int status, const std::string& msg, int) {
      auto jj = wj.lock();
      if (!jj) return;
      if (status != 0 || jj->cancelled) {
        done_out(jj, status == 1 || jj->cancelled ? MM_ERR_CANCELLED : MM_ERR_INTERNAL, msg);
        return;
      }
      jj->next++;
      if (jj->next < jj->chunks.size()) {
        start_chunk(jj);  // engine thread: submit only enqueues; vendor pause padding is applied at its first block
      } else {
        done_out(jj, MM_OK, "");
      }
    };
    std::string err;
    const int64_t id = eng_->submit(std::move(r), &err);
    if (!id) {
      finish(j, MM_ERR_INVALID_REQUEST, err);
      return;
    }
    j->engine_id = id;
    if (j->cancelled) eng_->cancel(id);
  }

  // One decoded block of chunk `chunk` (pre-watermark): vendor pause padding at a chunk's first block, then Perth
  // (when on), then the int16/f32 event. Runs on the engine thread (no Perth) or the job's output worker (Perth).
  void block_out(const std::shared_ptr<Job>& j, std::vector<float>&& blk, int chunk, bool first) {
    if (j->cancelled) return;
    if (first && j->have_last && chunk > 0) {
      const long pad = pause_pad_samples(j->last_block, blk, j->chunks[chunk].pause_before_s);
      if (pad > 0) {
        std::vector<float> z(static_cast<size_t>(pad), 0.f);
        emit(j, z.data(), static_cast<int>(pad));
      }
    }
    j->last_block = blk;
    j->have_last = true;
#if VNH_NATIVE
    if (perth_) {
      std::string err;
      if (!perth_->apply48k(blk, &err)) {
        j->cancelled = true;
        if (j->engine_id) eng_->cancel(j->engine_id);
        finish(j, MM_ERR_INTERNAL, "watermark: " + err);
        return;
      }
    }
#endif
    emit(j, blk.data(), static_cast<int>(blk.size()));
  }
  void done_out(const std::shared_ptr<Job>& j, int status, const std::string& msg) {
    if (outq_.empty()) {
      finish(j, status, msg);
      return;
    }
    OutItem it;
    it.j = j;
    it.kind = 1;
    it.status = status;
    it.msg = msg;
    post(std::move(it));
  }
  void post(OutItem&& it) {
    const size_t w = static_cast<size_t>(it.j->h.id % outq_.size());
    {
      std::lock_guard<std::mutex> lk(outq_[w]->mu);
      outq_[w]->q.push_back(std::move(it));
    }
    outq_[w]->cv.notify_one();
  }
  void out_work(int w) {
    auto& Q = *outq_[w];
    for (;;) {
      OutItem it;
      {
        std::unique_lock<std::mutex> lk(Q.mu);
        Q.cv.wait(lk, [&] { return out_stop_ || !Q.q.empty(); });
        if (Q.q.empty()) return;  // stopping and drained
        it = std::move(Q.q.front());
        Q.q.pop_front();
      }
      if (it.kind == 0)
        block_out(it.j, std::move(it.pcm), it.chunk, it.first_of_chunk);
      else
        finish(it.j, it.status, it.msg);
    }
  }

  void emit(const std::shared_ptr<Job>& j, const float* pcm, int n) {
    if (n <= 0 || j->cancelled) return;
    EventRecord ev;
    ev.kind = MM_EVENT_AUDIO;
    ev.sample_rate = kRate;
    ev.sample_begin = j->samples;
    ev.samples = n;
    ev.chunk_index = j->chunk_index++;
    if (j->format == MM_FORMAT_F32) {
      ev.data.resize(static_cast<size_t>(n) * 4);
      std::memcpy(ev.data.data(), pcm, ev.data.size());
    } else {
      // vendor server: (x * 32767).clip(-32768, 32767).astype('<i2') (truncation toward zero)
      ev.data.resize(static_cast<size_t>(n) * 2);
      int16_t* o = reinterpret_cast<int16_t*>(ev.data.data());
      for (int i = 0; i < n; ++i) {
        float v = pcm[i] * 32767.0f;
        if (!(v > -32768.0f)) v = -32768.0f;
        if (v > 32767.0f) v = 32767.0f;
        o[i] = static_cast<int16_t>(v);
      }
    }
    j->samples += n;
    sink_->publish(j->h.id, std::move(ev));
  }

  void finish(const std::shared_ptr<Job>& j, int status, const std::string& msg) {
    {
      std::lock_guard<std::mutex> lk(mu_);
      if (!jobs_.erase(j->h.id)) return;
    }
    EventRecord ev;
    ev.kind = MM_EVENT_DONE;
    ev.status = status;
    if (status != MM_OK) {
      ev.has_error = true;
      ev.error.status = status;
      std::snprintf(ev.error.message, sizeof ev.error.message, "%s", msg.c_str());
    }
    sink_->publish(j->h.id, std::move(ev));
  }

  EventSink* sink_ = nullptr;
  struct OutQ {
    std::mutex mu;
    std::condition_variable cv;
    std::deque<OutItem> q;
  };
  std::vector<std::unique_ptr<OutQ>> outq_;
  std::vector<std::thread> out_workers_;
  bool out_stop_ = false;
  bool watermark_ = false;
  int max_chars_ = 256, min_chunk_chars_ = 20, style_ = 16, tps_ = 3, tpe_ = 4;
  std::string frontend_name_;
#if VNH_NATIVE
  vnfe* fe_ = nullptr;
  std::unique_ptr<vcvn::Perth> perth_;
#endif
  std::unique_ptr<vnh::Engine> eng_;
  std::vector<std::unique_ptr<Helper>> helpers_;
  std::vector<std::thread> workers_;
  std::mutex mu_;
  std::condition_variable cv_;
  std::deque<std::shared_ptr<Job>> q_;
  std::map<uint64_t, std::shared_ptr<Job>> jobs_;
  std::mt19937_64 rng_{std::random_device{}()};
  std::string default_voice_;
  bool stopping_ = false;
};

}  // namespace

Status load_hip(const LoadContext& ctx, std::unique_ptr<ModelInstance>* out) {
  auto inst = std::make_unique<HipInstance>();
  Status s = inst->init(ctx);
  if (!s.ok()) return s;
  *out = std::move(inst);
  return Status::Ok();
}

}  // namespace vc::vieneu

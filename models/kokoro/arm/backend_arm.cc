// The Kokoro-82M "vcn-arm64" backend runs on Android and Linux arm64 with the tts08 executor's NEON kernels.
// It shares the CPU engine library (mm_kokoro_static) and adds the phone configuration and phoneme input.
//
// Pack: the shared Kokoro pack (config.json vocab, voices/<name>.f32, manifest.json) plus the CPU engine files the cpu/
// backend uses (cpu/kokoro_fp32_arch.json, cpu/kokoro_fp32.bin; models/kokoro/cpu/tools/make_cpu_pack.py).
//
// Input: text goes through the C++ G2P helper (kokoro-g2p, frontend/kokoro_g2p.cc: one process per instance, eSpeak-ng
// dlopen'd there) when the pack is the GGUF pack or g2p_cmd is set; the helper path defaults to kokoro-g2p next to the
// executable and can be set with the g2p_cmd option (space-separated) or MM_KOKORO_G2P_CMD (an app passes the path of
// its packaged helper). Long text is chunked (<= 510 phonemes). A request's text is
// read as a misaki phoneme string when the model was loaded with {"input":"phonemes"} or the request's control_json is
// {"input":"phonemes"}. ids and style row as kokoro 0.9.4 KModel (backend.h phonemes_to_ids).
//
// Load options (lanes.json entry options, then mm_model_desc.options_json; all optional):
//   threads (int, default 2: the lane's lead config is 2 threads on the 2 fastest cores), input ("text"|"phonemes"),
//   conv ("direct" | "winograd"), wino_block (int rows; per-thread blocked Winograd), wino_max_cin (int),
//   neon_tile (0|1|2), dyn ("auto" | int; dynamic tile split), pin_fastest (int), memory_mode ("latency"|"low"|"extreme"),
//   default_voice (default af_heart), verify_sha256 (default false on phones: hashing 330 MB costs ~1 s per load).
// One worker thread per model runs requests in order. PCM and F32 streams emit one AUDIO event per phoneme chunk.
// Buffered requests and WAV output still join the chunks and emit one AUDIO event, then DONE. Requests use the same
// seeded synthesis in both modes. Queued requests cancel at once and a streaming forward can finish its current chunk.
#include <algorithm>
#include <cctype>
#include <condition_variable>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <map>
#include <memory>
#include <mutex>
#include <string>
#include <thread>
#include <utility>
#include <vector>

#include "../backend.h"
#include "../frontend/g2p_helper.h"
#include "../prosody_only.h"
#include "vc/registry.h"
#include "mm_kokoro.h"

namespace mm_kokoro {
namespace {

// Flat JSON object reader for option objects: {"key": "string" | number | true/false, ...}.
std::map<std::string, std::string> flat_json(const std::string& s) {
  std::map<std::string, std::string> out;
  size_t i = 0;
  auto ws = [&] { while (i < s.size() && std::isspace((unsigned char)s[i])) ++i; };
  auto str = [&](std::string* v) -> bool {
    if (i >= s.size() || s[i] != '"') return false;
    ++i;
    v->clear();
    while (i < s.size() && s[i] != '"') {
      if (s[i] == '\\' && i + 1 < s.size()) { v->push_back(s[i + 1]); i += 2; continue; }
      v->push_back(s[i++]);
    }
    ++i;
    return true;
  };
  ws();
  if (i >= s.size() || s[i] != '{') return out;
  ++i;
  while (true) {
    ws();
    std::string k, v;
    if (!str(&k)) break;
    ws();
    if (i >= s.size() || s[i] != ':') break;
    ++i;
    ws();
    if (i < s.size() && s[i] == '"') {
      str(&v);
    } else {
      const size_t b = i;
      while (i < s.size() && s[i] != ',' && s[i] != '}' && !std::isspace((unsigned char)s[i])) ++i;
      v = s.substr(b, i - b);
    }
    out[k] = v;
    ws();
    if (i < s.size() && s[i] == ',') { ++i; continue; }
    break;
  }
  return out;
}

size_t codepoints(const char* p, size_t n) {
  size_t c = 0;
  for (size_t i = 0; i < n; ++i) c += ((unsigned char)p[i] & 0xC0) != 0x80;
  return c;
}

struct Job {
  vc::RequestHandle h;
  std::string text, lang;  // text input: phonemized on the worker
  std::vector<int> ids;
  int style_row = 0;
  int voice = 1;
  uint64_t seed = 0;
  float speed = 1.0f;
  int32_t format = MM_FORMAT_PCM, output = MM_OUTPUT_COMPLETE;
};

class ArmInstance final : public vc::ModelInstance {
 public:
  ArmInstance(vc::EventSink* sink, std::string lane, std::string mode)
      : sink_(sink), lane_(std::move(lane)), mode_(std::move(mode)) {}
  ~ArmInstance() override {
    shutdown();
    if (m_) vck_free_model(m_);
  }

  vc::Status init(const std::string& dir, const std::map<std::string, std::string>& opt) {
    auto get = [&](const char* k, const char* d) { auto it = opt.find(k); return it == opt.end() ? std::string(d) : it->second; };
    threads_ = std::max(1, std::atoi(get("threads", "2").c_str()));
    phoneme_input_ = get("input", "text") == "phonemes";
    for (const char* k : {"conv", "wino_block", "wino_max_cin", "neon_tile", "dyn", "pin_fastest", "memory_mode"}) {
      auto it = opt.find(k);
      if (it != opt.end() && vck_set_option(k, it->second.c_str()))
        return vc::Status::Error(MM_ERR_INVALID_ARGUMENT, std::string("bad kokoro option ") + k + "=" + it->second, "options_json");
    }
    const std::string verify = get("verify_sha256", "false");
    vc::Status s = load_pack(dir, verify == "true" || verify == "1", get("default_voice", "af_heart"), &pack_);
    if (!s.ok()) return s;
    const bool gguf = dir.size() > 5 && dir.compare(dir.size() - 5, 5, ".gguf") == 0;  // the GGUF pack (gguf_pack.h)
    const std::string arch = gguf ? dir : dir + "/cpu/kokoro_fp32_arch.json", w = gguf ? dir : dir + "/cpu/kokoro_fp32.bin";
    if (vck_load(arch.c_str(), w.c_str(), threads_, &m_))
      return vc::Status::Error(MM_ERR_INTEGRITY, std::string("kokoro load: ") + vck_last_error(), "pack");
    const std::string cmd = get("g2p_cmd", std::getenv("MM_KOKORO_G2P_CMD") ? std::getenv("MM_KOKORO_G2P_CMD") : "");
    if (!phoneme_input_ && (gguf || !cmd.empty())) {
      langs_ = get("g2p_langs", kAllLangs);
      G2PHelperOptions g;
      for (size_t a = 0, b; a < cmd.size(); a = b + 1) {
        b = cmd.find(' ', a);
        if (b == std::string::npos) b = cmd.size();
        if (b > a) g.argv.push_back(cmd.substr(a, b - a));
      }
      if (g.argv.empty()) g.argv = {g2p_helper_path(), "--pack", dir};
      g.instances = 1;
      g.env.push_back("MM_KOKORO_G2P_LANGS=" + langs_);
      s = G2PPool::start(g, &g2p_);
      if (!s.ok()) return s;
    }
    worker_ = std::thread([this] { run(); });
    return vc::Status::Ok();
  }

  void info(mm_model_info* out) const override {
    out->task = MM_TASK_TTS;
    out->caps = MM_CAP_TTS | MM_CAP_STREAM_AUDIO_OUT | MM_CAP_SEEDED_DETERMINISM | MM_CAP_BATCH_INVARIANT;
    out->sample_rate = kSampleRate;
    out->precision_tier = MM_TIER_X;
    std::snprintf(out->name, sizeof out->name, "kokoro");
    std::snprintf(out->revision, sizeof out->revision, "%s", pack_.revision.c_str());
    std::snprintf(out->backend, sizeof out->backend, "vcn-arm64");
    std::snprintf(out->lane, sizeof out->lane, "%s", lane_.c_str());
    std::snprintf(out->mode, sizeof out->mode, "%s", mode_.c_str());
  }

  std::string stats_json() const override {
    std::lock_guard<std::mutex> lk(mu_);
    return "{\"backend\":\"vcn-arm64\",\"queued\":" + std::to_string(q_.size()) + ",\"completed\":" + std::to_string(completed_) +
           ",\"threads\":" + std::to_string(threads_) + "}";
  }

  vc::Status voice_lookup(const char* name, uint64_t* out) override {
    return resolve_voice(&pack_, name ? name : "", out);
  }

  vc::Status voices_json(std::string* out) override {
    std::string j = "[";
    for (size_t i = 0; i < pack_.voice_names.size(); ++i) j += (i ? ",{\"name\":\"" : "{\"name\":\"") + pack_.voice_names[i] + "\"}";
    *out = j + "]";
    return vc::Status::Ok();
  }

  vc::Status tts_submit(const vc::RequestHandle& h, const mm_tts_params& p) override {
    bool phonemes = phoneme_input_;
    if (p.control_json && *p.control_json) {
      for (auto& kv : flat_json(p.control_json)) {
        if (kv.first != "input") return vc::Status::Error(MM_ERR_UNSUPPORTED, "unknown kokoro control " + kv.first, "control_json");
        if (kv.second == "phonemes") phonemes = true;
        else if (kv.second == "text") phonemes = false;
        else return vc::Status::Error(MM_ERR_UNSUPPORTED, "kokoro input must be phonemes or text", "control_json");
      }
    }
    if (!phonemes && !g2p_)
      return vc::Status::Error(MM_ERR_UNSUPPORTED,
                               "this kokoro model has no text front end (load the GGUF pack or set g2p_cmd), or pass "
                               "misaki phonemes with {\"input\":\"phonemes\"} in options_json or control_json", "input");
    if (p.format != MM_FORMAT_PCM && p.format != MM_FORMAT_F32 && p.format != MM_FORMAT_WAV)
      return vc::Status::Error(MM_ERR_INVALID_RESPONSE_FORMAT, "kokoro serves pcm, wav and f32", "response_format");
    const double sp = p.speed == 0.0 ? 1.0 : p.speed;
    if (!(sp >= 0.25 && sp <= 4.0)) return vc::Status::Error(MM_ERR_INVALID_REQUEST, "speed must be in [0.25, 4]", "speed");
    if (!p.text || p.text_len == 0) return vc::Status::Error(MM_ERR_INVALID_INPUT, "input must not be empty", "input");
    Job j;
    j.h = h;
    j.voice = p.voice == MM_INVALID_ID ? pack_.default_voice : int(p.voice);
    if (j.voice < 1 || j.voice > int(pack_.voices.size())) return vc::Status::Error(MM_ERR_INVALID_VOICE, "unknown voice", "voice");
    if (phonemes) {
      if (codepoints(p.text, p.text_len) > 510)
        return vc::Status::Error(MM_ERR_REQUEST_TOO_LARGE, "more than 510 phonemes in one request", "input");
      phonemes_to_ids(pack_, std::string(p.text, p.text_len), &j.ids, &j.style_row);
      if (j.ids.size() <= 2) return vc::Status::Error(MM_ERR_INVALID_INPUT, "no known phoneme in the input", "input");
    } else {
      const char code = pack_.voice_names[size_t(j.voice - 1)].front();
      j.lang = *language_label(code) && langs_.find(code) != std::string::npos ? std::string(1, code) : std::string();
      if (p.language && *p.language) j.lang = request_language(p.language, j.lang);
      if (j.lang.empty() || langs_.find(j.lang) == std::string::npos)
        return vc::Status::Error(MM_ERR_UNSUPPORTED, "Kokoro language is not loaded; see g2p_langs", "language");
      j.text.assign(p.text, p.text_len);
    }
    j.seed = (p.flags & MM_REQ_SEED) ? p.seed : 0;
    j.speed = float(sp);
    j.format = p.format;
    j.output = p.output;
    {
      std::lock_guard<std::mutex> lk(mu_);
      if (stopping_) return vc::Status::Error(MM_ERR_SERVICE_UNAVAILABLE, "model is shutting down");
      q_.push_back(std::move(j));
    }
    cv_.notify_one();
    return vc::Status::Ok();
  }

  vc::Status cancel(uint64_t id, int32_t reason) override {
    std::unique_lock<std::mutex> lk(mu_);
    for (auto it = q_.begin(); it != q_.end(); ++it) {
      if (it->h.id != id) continue;
      q_.erase(it);
      lk.unlock();
      done(id, reason == MM_CANCEL_DEADLINE ? MM_ERR_DEADLINE_EXCEEDED : MM_ERR_CANCELLED, "cancelled");
      return vc::Status::Ok();
    }
    if (running_ == id) running_cancelled_ = reason == MM_CANCEL_DEADLINE ? 2 : 1;
    return vc::Status::Ok();
  }

  void shutdown() override {
    std::deque<Job> left;
    {
      std::lock_guard<std::mutex> lk(mu_);
      if (stopping_ && !worker_.joinable()) return;
      stopping_ = true;
      left.swap(q_);
      if (running_) running_cancelled_ = 1;
    }
    if (g2p_) g2p_->stop();
    cv_.notify_all();
    if (worker_.joinable()) worker_.join();
    for (auto& j : left) done(j.h.id, MM_ERR_CANCELLED, "model unloaded");
  }

 private:
  void done(uint64_t id, int32_t status, const char* msg) {
    vc::EventRecord ev;
    ev.kind = MM_EVENT_DONE;
    ev.status = status;
    if (status != MM_OK) {
      ev.has_error = true;
      vc::fill_error(vc::Status::Error(status, msg), &ev.error);
    }
    sink_->publish(id, std::move(ev));
  }

  bool is_cancelled() const {
    std::lock_guard<std::mutex> lk(mu_);
    return running_cancelled_ != 0;
  }

  static vc::EventRecord audio_event(int32_t format, const float* audio, size_t n,
                                     int64_t sample_begin, int32_t chunk_index, bool final) {
    vc::EventRecord ev;
    ev.kind = MM_EVENT_AUDIO;
    ev.sample_begin = sample_begin;
    ev.samples = int32_t(n);
    ev.chunk_index = chunk_index;
    ev.is_final = final;
    ev.sample_rate = kSampleRate;
    if (format == MM_FORMAT_F32) {
      ev.data.resize(n * sizeof(float));
      if (n) std::memcpy(ev.data.data(), audio, n * sizeof(float));
    } else {
      to_pcm16(audio, n, &ev.data);
      if (format == MM_FORMAT_WAV) {
        const auto header = wav_header(uint32_t(ev.data.size()));
        ev.data.insert(ev.data.begin(), header.begin(), header.end());
      }
    }
    return ev;
  }

  void run() {
    while (true) {
      Job j;
      bool owned_malloc = false;
      {
        std::unique_lock<std::mutex> lk(mu_);
        cv_.wait(lk, [&] { return stopping_ || !q_.empty(); });
        if (stopping_) return;
        j = std::move(q_.front());
        q_.pop_front();
        running_ = j.h.id;
        running_cancelled_ = 0;
      }
      // Use the same phoneme chunks and RNG sequence for streamed and buffered requests.
      std::vector<std::string> chunks;
      vc::Status gs = j.text.empty() ? vc::Status::Ok() : g2p_->phonemize(j.text, j.lang, &chunks);
      if (!gs.ok()) {
        {
          std::lock_guard<std::mutex> lk(mu_);
          running_ = 0;
        }
        const int32_t status = gs.code == MM_ERR_INVALID_INPUT ? MM_ERR_INVALID_INPUT : MM_ERR_SPEECH_GENERATION_FAILED;
        done(j.h.id, status, gs.message.c_str());
        continue;
      }
      if (!j.text.empty() && reject_prosody_only(chunks, j.text)) {
        int cancelled;
        {
          std::lock_guard<std::mutex> lk(mu_);
          cancelled = running_cancelled_;
          running_ = 0;
          ++completed_;
        }
        done(j.h.id, cancelled ? (cancelled == 2 ? MM_ERR_DEADLINE_EXCEEDED : MM_ERR_CANCELLED) : MM_ERR_INVALID_INPUT,
             cancelled ? "cancelled" : "the input has no speakable text");
        continue;
      }
      std::vector<std::pair<std::vector<int>, int>> parts;  // (ids, style row)
      if (j.text.empty()) parts.push_back({j.ids, j.style_row});
      for (const auto& c : chunks) {
        std::pair<std::vector<int>, int> part;
        phonemes_to_ids(pack_, c, &part.first, &part.second);
        if (part.first.size() > 2) parts.push_back(std::move(part));
      }
      vck_rng* rng = vck_rng_new(j.seed);
      float* audio = nullptr;
      size_t n = 0;
      std::vector<float> joined;
      int rc = 0;
      const bool streaming = j.output == MM_OUTPUT_STREAM && j.format != MM_FORMAT_WAV;
      int64_t sample_begin = 0;
      for (size_t i = 0; i < parts.size(); ++i) {
        if (streaming && is_cancelled()) break;
        const auto& [pids, row] = parts[i];
        std::vector<int32_t> ids(pids.begin(), pids.end());
        const float* style = pack_.voices[size_t(j.voice - 1)].data() + size_t(row) * kStyleDim;
        float* a = nullptr;
        size_t an = 0;
        rc = vck_synthesize(m_, ids.data(), ids.size(), style, j.speed, rng, &a, &an);
        if (rc) {
          vck_free(a);
          break;
        }
        if (streaming) {
          if (is_cancelled()) {
            vck_free(a);
            break;
          }
          auto ev = audio_event(j.format, a, an, sample_begin, int32_t(i), i + 1 == parts.size());
          vck_free(a);
          sample_begin += int64_t(an);
          // The publisher queues audio for asynchronous delivery. Serialize queueing with cancel().
          std::lock_guard<std::mutex> lk(mu_);
          if (running_cancelled_) break;
          sink_->publish(j.h.id, std::move(ev));
          continue;
        }
        if (parts.size() == 1) { audio = a; n = an; break; }
        joined.insert(joined.end(), a, a + an);
        vck_free(a);
      }
      vck_rng_free(rng);
      if (!rc && parts.empty()) rc = -1;
      if (!rc && !streaming && parts.size() > 1) {
        audio = static_cast<float*>(std::malloc(joined.size() * sizeof(float) + 1));
        if (!joined.empty()) std::memcpy(audio, joined.data(), joined.size() * sizeof(float));
        n = joined.size();
        owned_malloc = true;
      }
      int cancelled;
      {
        std::lock_guard<std::mutex> lk(mu_);
        cancelled = running_cancelled_;
        running_ = 0;
        ++completed_;
      }
      if (rc) {
        done(j.h.id, MM_ERR_SPEECH_GENERATION_FAILED, parts.empty() ? "no known phoneme in the input" : vck_last_error());
        continue;
      }
      auto release = [&] { if (owned_malloc) std::free(audio); else vck_free(audio); };
      if (cancelled) {
        if (!streaming) release();
        done(j.h.id, cancelled == 2 ? MM_ERR_DEADLINE_EXCEEDED : MM_ERR_CANCELLED, "cancelled");
        continue;
      }
      if (!streaming) {
        auto ev = audio_event(j.format, audio, n, 0, 0, true);
        release();
        sink_->publish(j.h.id, std::move(ev));
      }
      done(j.h.id, MM_OK, "");
    }
  }

  vc::EventSink* sink_;
  std::string lane_, mode_;
  int threads_ = 2;
  bool phoneme_input_ = false;
  std::string langs_;                 // g2p_langs codes the helper loads
  std::unique_ptr<G2PPool> g2p_;      // text front end (null: phoneme input only)
  Pack pack_;
  vck_model* m_ = nullptr;
  mutable std::mutex mu_;
  std::condition_variable cv_;
  std::deque<Job> q_;
  bool stopping_ = false;
  uint64_t running_ = 0;
  int running_cancelled_ = 0;
  uint64_t completed_ = 0;
  std::thread worker_;
};

}  // namespace

vc::Status make_arm_instance(const vc::LoadContext& ctx, std::unique_ptr<vc::ModelInstance>* out) {
  if (ctx.device_kind != MM_DEVICE_CPU && ctx.device_kind != MM_DEVICE_AUTO)
    return vc::Status::Error(MM_ERR_NO_BACKEND, "kokoro vcn-arm64 runs on the CPU device", "lane");
  if (!ctx.desc || !ctx.desc->pack || !*ctx.desc->pack)
    return vc::Status::Error(MM_ERR_INVALID_ARGUMENT, "kokoro needs desc.pack (a pack directory)", "pack");
  std::map<std::string, std::string> opt;
  if (ctx.lane_entry) opt = flat_json(ctx.lane_entry->options_json);
  for (auto& kv : flat_json(ctx.options_json)) opt[kv.first] = kv.second;
  auto inst = std::make_unique<ArmInstance>(ctx.sink, ctx.lane, ctx.mode);
  vc::Status s = inst->init(ctx.desc->pack, opt);
  if (!s.ok()) return s;
  *out = std::move(inst);
  return vc::Status::Ok();
}

}  // namespace mm_kokoro

// models/whisper/cuda/plugin_cuda.cc: the CUDA backend ("vck-cuda") of the whisper-turbo plugin (models/whisper).
//
// A vc::ModelInstance over the Multimodal.cpp Whisper CUDA engine (engine.cu): one fp16 weight copy, one engine thread
// that stacks the encoder passes of new windows and decodes every live window's beam rows in one CUDA-graph step,
// GPU beam search / sampling. Each request is an openai-whisper transcribe() job (transcribe.cc) whose windows
// are engine requests, so long-form inputs, fallbacks and short clips share the same batched steps.
// Events: one TRANSCRIPT (is_final = 1) per segment with t0/t1 and the verbose_json fields, optional METRICS, DONE.
//
// Options (desc->options_json, flat JSON; unknown keys fail closed):
//   pack dir = desc->pack (whisper.vcw, meta.json, vocab.bin from tools/convert.py)
//   "max_slots" 32, "max_enc_batch" 4, "graphs" true, "host_threads" 4, "max_seconds" 7200,
//   "default_language" ""    (request language NULL: "" = detect, as transcribe(); e.g. "en" pins it)
//   "beam_size" 5            (request beam_size 0 -> this; 1 = greedy, 5 = beam search)
//   "fallback" true          (temperature fallback 0,0.2,..,1.0 with the compression 2.4 / logprob -1.0 /
//                             no-speech 0.6 thresholds, as transcribe() and the OpenAI API; false = the board
//                             contract: one temperature, no thresholds)
//   "condition_on_previous_text" true
//   "segment_timestamps" "decode" ("decode": MM_TIMESTAMPS_SEGMENT decodes timestamp tokens (without_timestamps
//                             False); "window": never decode timestamp tokens, segments are the 30-s windows)
// Per-request control_json keys: "temperature_fallback", "condition_on_previous_text", "without_timestamps"
// (booleans), "compression_ratio_threshold", "logprob_threshold", "no_speech_threshold" (number or null).
#include <cuda_runtime.h>
#include <sys/stat.h>

#include <atomic>
#include <cctype>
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
#include <random>
#include <string>
#include <thread>
#include <vector>

#include "backend.h"
#include "tokenizer.h"
#include "../gguf_pack.h"
#include "transcribe.h"
#include "vc/model.h"
#include "vcw.h"
#include "vcw_internal.h"

namespace {

using vc::EventRecord;
using vc::Status;

// ------------------------------------------------------------------ flat JSON (string / number / bool / null values)
struct Flat {
  std::map<std::string, std::string> v;  // raw scalar text; strings unquoted
  std::map<std::string, bool> is_str;
  static bool parse(const std::string& s, Flat* out, std::string* err) {
    size_t i = 0;
    auto ws = [&] { while (i < s.size() && std::isspace((unsigned char)s[i])) ++i; };
    auto str = [&](std::string* o) -> bool {
      if (i >= s.size() || s[i] != '"') return false;
      ++i;
      while (i < s.size() && s[i] != '"') {
        if (s[i] == '\\' && i + 1 < s.size()) ++i;
        o->push_back(s[i++]);
      }
      if (i >= s.size()) return false;
      ++i;
      return true;
    };
    ws();
    if (i >= s.size()) return true;  // "" = {}
    if (s[i] != '{') { *err = "expected a JSON object"; return false; }
    ++i;
    ws();
    if (i < s.size() && s[i] == '}') return true;
    while (i < s.size()) {
      std::string k, val;
      ws();
      if (!str(&k)) { *err = "expected a key"; return false; }
      ws();
      if (i >= s.size() || s[i] != ':') { *err = "expected ':'"; return false; }
      ++i;
      ws();
      bool q = i < s.size() && s[i] == '"';
      if (q) {
        if (!str(&val)) { *err = "bad string"; return false; }
      } else {
        while (i < s.size() && s[i] != ',' && s[i] != '}' && !std::isspace((unsigned char)s[i])) val.push_back(s[i++]);
        if (val.empty() || val[0] == '{' || val[0] == '[') { *err = "unsupported value for '" + k + "'"; return false; }
      }
      out->v[k] = val;
      out->is_str[k] = q;
      ws();
      if (i < s.size() && s[i] == ',') { ++i; continue; }
      if (i < s.size() && s[i] == '}') return true;
      *err = "expected ',' or '}'";
      return false;
    }
    *err = "unterminated object";
    return false;
  }
  bool has(const char* k) const { return v.count(k) > 0; }
  Status get_bool(const char* k, bool* out) const {
    auto it = v.find(k);
    if (it == v.end()) return Status::Ok();
    if (it->second == "true") *out = true;
    else if (it->second == "false") *out = false;
    else return Status::Error(MM_ERR_INVALID_REQUEST, std::string(k) + " must be true or false", k);
    return Status::Ok();
  }
  // number, or null -> *enabled = false
  Status get_threshold(const char* k, bool* enabled, double* out) const {
    auto it = v.find(k);
    if (it == v.end()) return Status::Ok();
    if (it->second == "null") { *enabled = false; return Status::Ok(); }
    char* end = nullptr;
    double x = std::strtod(it->second.c_str(), &end);
    if (!end || *end || !std::isfinite(x)) return Status::Error(MM_ERR_INVALID_REQUEST, std::string(k) + " must be a number or null", k);
    *enabled = true;
    *out = x;
    return Status::Ok();
  }
  long get_int(const char* k, long d, bool* ok) const {
    auto it = v.find(k);
    if (it == v.end()) return d;
    char* end = nullptr;
    long x = std::strtol(it->second.c_str(), &end, 10);
    if (!end || *end) *ok = false;
    return x;
  }
};

EventRecord done_event(int32_t status, const std::string& message = {}) {
  EventRecord ev;
  ev.kind = MM_EVENT_DONE;
  ev.status = status;
  if (status != MM_OK) {
    vc::fill_error(Status::Error(status, message.empty() ? "failed" : message), &ev.error);
    ev.has_error = true;
  }
  return ev;
}

std::string json_str(const std::string& s) {
  std::string o = "\"";
  for (unsigned char c : s) {
    if (c == '"' || c == '\\') { o.push_back('\\'); o.push_back((char)c); }
    else if (c < 0x20) { char b[8]; std::snprintf(b, sizeof b, "\\u%04x", c); o += b; }
    else o.push_back((char)c);
  }
  return o + "\"";
}
std::string num(double x) {
  if (!std::isfinite(x)) return "null";
  char b[40];
  std::snprintf(b, sizeof b, "%.17g", x);
  return b;
}

// ------------------------------------------------------------------ audio input -> 16 kHz mono float
uint16_t rd16(const uint8_t* p) { return uint16_t(p[0] | (p[1] << 8)); }
uint32_t rd32(const uint8_t* p) { return uint32_t(p[0] | (p[1] << 8) | (p[2] << 16) | (uint32_t(p[3]) << 24)); }

Status decode_wav(const uint8_t* b, size_t n, std::vector<float>* out) {
  if (n < 12 || std::memcmp(b, "RIFF", 4) || std::memcmp(b + 8, "WAVE", 4))
    return Status::Error(MM_ERR_UNSUPPORTED_AUDIO_FORMAT, "not a RIFF/WAVE file", "file");
  size_t off = 12;
  int fmt = 0, ch = 0, rate = 0, bits = 0;
  const uint8_t* data = nullptr;
  size_t data_len = 0;
  while (off + 8 <= n) {
    const uint32_t sz = rd32(b + off + 4);
    const uint8_t* c = b + off + 8;
    const size_t avail = n - off - 8;
    if (!std::memcmp(b + off, "fmt ", 4)) {
      if (sz < 16 || avail < 16) return Status::Error(MM_ERR_INVALID_AUDIO, "short fmt chunk", "file");
      fmt = rd16(c); ch = rd16(c + 2); rate = (int)rd32(c + 4); bits = rd16(c + 14);
      if (fmt == 0xFFFE && sz >= 40 && avail >= 26) fmt = rd16(c + 24);
    } else if (!std::memcmp(b + off, "data", 4)) {
      data = c;
      data_len = (sz == 0 || sz == 0xFFFFFFFFu) ? avail : std::min<size_t>(sz, avail);
      break;
    }
    if (sz > avail) break;
    off += 8 + sz + (sz & 1);
  }
  if (!data || ch <= 0) return Status::Error(MM_ERR_INVALID_AUDIO, "WAV without fmt/data chunks", "file");
  if (rate != 16000) return Status::Error(MM_ERR_UNSUPPORTED_AUDIO_FORMAT, "WAV must be 16 kHz (the server resamples)", "file");
  if (!((fmt == 1 && bits == 16) || (fmt == 3 && bits == 32)))
    return Status::Error(MM_ERR_UNSUPPORTED_AUDIO_FORMAT, "WAV must be 16-bit PCM or 32-bit float", "file");
  const size_t bps = bits / 8, frames = data_len / (bps * ch);
  out->resize(frames);
  for (size_t f = 0; f < frames; ++f) {
    float acc = 0.f;
    for (int k = 0; k < ch; ++k) {
      const uint8_t* s = data + (f * ch + k) * bps;
      float x;
      if (fmt == 1) x = int16_t(rd16(s)) / 32768.0f;
      else { uint32_t u = rd32(s); std::memcpy(&x, &u, 4); }
      acc = k == 0 ? x : acc + x;
    }
    (*out)[f] = ch == 1 ? acc : acc / ch;
  }
  return Status::Ok();
}

Status to_pcm(int32_t input, int32_t rate, const char* fmt, const uint8_t* b, size_t n, std::vector<float>* out) {
  if (input == MM_AUDIO_IN_ENCODED) {
    const bool wav = (fmt && !std::strcmp(fmt, "wav")) || (!fmt && n >= 12 && !std::memcmp(b, "RIFF", 4));
    if (!wav)
      return Status::Error(MM_ERR_UNSUPPORTED_AUDIO_FORMAT, "whisper-turbo decodes WAV in process; the server decodes other containers", "file");
    return decode_wav(b, n, out);
  }
  if (rate != 16000) return Status::Error(MM_ERR_UNSUPPORTED_AUDIO_FORMAT, "PCM input must be 16 kHz", "sample_rate");
  if (input == MM_AUDIO_IN_PCM_S16) {
    if (n % 2) return Status::Error(MM_ERR_INVALID_AUDIO, "odd byte count for s16 PCM", "audio");
    out->resize(n / 2);
    for (size_t i = 0; i < n / 2; ++i) (*out)[i] = int16_t(rd16(b + 2 * i)) / 32768.0f;
    return Status::Ok();
  }
  if (input == MM_AUDIO_IN_PCM_F32) {
    if (n % 4) return Status::Error(MM_ERR_INVALID_AUDIO, "byte count not a multiple of 4 for f32 PCM", "audio");
    out->resize(n / 4);
    if (n) std::memcpy(out->data(), b, n);
    for (float x : *out)
      if (!std::isfinite(x)) return Status::Error(MM_ERR_INVALID_AUDIO, "non-finite PCM sample", "audio");
    return Status::Ok();
  }
  return Status::Error(MM_ERR_INVALID_ARGUMENT, "unknown mm_audio_input", "input");
}

// ------------------------------------------------------------------ host worker pool (job steps, never device work)
class Pool {
 public:
  explicit Pool(int n) {
    for (int i = 0; i < n; ++i) th_.emplace_back([this] { run(); });
  }
  ~Pool() { stop(); }
  void post(std::function<void()> f) {
    { std::lock_guard<std::mutex> lk(mu_); q_.push_back(std::move(f)); }
    cv_.notify_one();
  }
  void stop() {
    { std::lock_guard<std::mutex> lk(mu_); if (stop_) return; stop_ = true; }
    cv_.notify_all();
    for (auto& t : th_) if (t.joinable()) t.join();
  }

 private:
  void run() {
    for (;;) {
      std::function<void()> f;
      {
        std::unique_lock<std::mutex> lk(mu_);
        cv_.wait(lk, [&] { return stop_ || !q_.empty(); });
        if (q_.empty()) return;
        f = std::move(q_.front());
        q_.pop_front();
      }
      try { f(); } catch (const std::exception& e) { std::fprintf(stderr, "whisper-turbo (vck-cuda) host task: %s\n", e.what()); }
    }
  }
  std::mutex mu_;
  std::condition_variable cv_;
  std::deque<std::function<void()>> q_;
  std::vector<std::thread> th_;
  bool stop_ = false;
};

struct Defaults {
  std::string language;
  int beam_size = 5;
  bool fallback = true;
  bool condition = true;
  bool window_segments = false;
  long max_seconds = 7200;
};

struct Live {
  uint64_t id = 0;
  uint32_t flags = 0;
  int32_t input = 0, rate = 16000;
  std::string format;
  vcw::TranscribeOptions opt;
  std::vector<uint8_t> buf;  // stream input until finalize
  bool streaming = false, closed = false;
  std::atomic<bool> cancel_requested{false};
  std::shared_ptr<vcw::TranscribeJob> job;
  std::chrono::steady_clock::time_point t0;
};

class WhisperCuda final : public vc::ModelInstance {
 public:
  WhisperCuda(vc::EventSink* sink, vcw_engine* eng, std::unique_ptr<vcw::Tokenizer> tok, Defaults d, int host_threads,
              bool invariant)
      : sink_(sink), eng_(eng), tok_(std::move(tok)), def_(std::move(d)), pool_(host_threads), invariant_(invariant) {}
  ~WhisperCuda() override { shutdown(); }

  void info(mm_model_info* out) const override {
    out->task = MM_TASK_ASR;
    out->caps = MM_CAP_ASR | MM_CAP_AUDIO_STREAM_IN | MM_CAP_CROSS_REQUEST_BATCHING | MM_CAP_SEGMENT_TIMESTAMPS |
                MM_CAP_LANGUAGE_DETECT | (invariant_ ? MM_CAP_BATCH_INVARIANT : 0u);
    out->sample_rate = 16000;
    out->precision_tier = MM_TIER_X;
    out->device_bytes = eng_ ? (uint64_t)vcw_device_bytes(eng_) : 0;
  }
  std::string stats_json() const override {
    return "{\"submitted\":" + std::to_string(submitted_.load()) + ",\"completed\":" + std::to_string(completed_.load()) +
           ",\"failed\":" + std::to_string(failed_.load()) + ",\"in_flight\":" + std::to_string(in_flight_.load()) + "}";
  }

  Status asr_submit(const vc::RequestHandle& h, const mm_asr_params& p) override {
    if (!p.audio && p.audio_len) return Status::Error(MM_ERR_INVALID_ARGUMENT, "audio is NULL", "audio");
    auto lv = std::make_shared<Live>();
    if (Status st = admit(h, p, lv.get()); !st.ok()) return st;
    std::vector<float> pcm;
    if (Status st = to_pcm(p.input, p.sample_rate, p.audio_format, static_cast<const uint8_t*>(p.audio), p.audio_len, &pcm); !st.ok())
      return st;
    if (pcm.empty()) return Status::Error(MM_ERR_INVALID_AUDIO, "no audio samples", "file");
    if ((long)pcm.size() > def_.max_seconds * 16000L)
      return Status::Error(MM_ERR_AUDIO_TOO_LONG, "audio longer than " + std::to_string(def_.max_seconds) + " s", "file");
    lv->closed = true;
    { std::lock_guard<std::mutex> lk(mu_); live_[lv->id] = lv; }
    start(lv, std::move(pcm));
    return Status::Ok();
  }

  Status asr_stream_open(const vc::RequestHandle& h, const mm_asr_params& p) override {
    auto lv = std::make_shared<Live>();
    if (Status st = admit(h, p, lv.get()); !st.ok()) return st;
    lv->streaming = true;
    std::lock_guard<std::mutex> lk(mu_);
    live_[lv->id] = lv;
    return Status::Ok();
  }
  Status asr_stream_feed(uint64_t id, const void* audio, size_t len) override {
    if (!audio && len) return Status::Error(MM_ERR_INVALID_ARGUMENT, "audio is NULL", "audio");
    std::lock_guard<std::mutex> lk(mu_);
    auto it = live_.find(id);
    if (it == live_.end() || !it->second->streaming) return Status::Error(MM_ERR_INVALID_HANDLE, "unknown stream");
    if (it->second->closed) return Status::Error(MM_ERR_INPUT_ALREADY_CLOSED, "stream already finalized", "audio");
    if (it->second->buf.size() + len > (size_t)def_.max_seconds * 16000 * 4 + (1 << 20))
      return Status::Error(MM_ERR_AUDIO_TOO_LONG, "stream longer than " + std::to_string(def_.max_seconds) + " s", "audio");
    const uint8_t* b = static_cast<const uint8_t*>(audio);
    it->second->buf.insert(it->second->buf.end(), b, b + len);
    return Status::Ok();
  }
  Status asr_stream_finalize(uint64_t id) override {
    std::shared_ptr<Live> lv;
    {
      std::lock_guard<std::mutex> lk(mu_);
      auto it = live_.find(id);
      if (it == live_.end() || !it->second->streaming) return Status::Error(MM_ERR_INVALID_HANDLE, "unknown stream");
      if (it->second->closed) return Status::Error(MM_ERR_INPUT_ALREADY_CLOSED, "stream already finalized");
      it->second->closed = true;
      lv = it->second;
    }
    std::vector<float> pcm;
    Status st = to_pcm(lv->input, lv->rate, lv->format.empty() ? nullptr : lv->format.c_str(), lv->buf.data(), lv->buf.size(), &pcm);
    lv->buf.clear();
    lv->buf.shrink_to_fit();
    if (st.ok() && pcm.empty()) st = Status::Error(MM_ERR_INVALID_AUDIO, "no audio samples", "audio");
    if (!st.ok()) {
      finish(lv->id, done_event(st.code, st.message));
      return Status::Ok();
    }
    start(lv, std::move(pcm));
    return Status::Ok();
  }

  Status cancel(uint64_t id, int32_t) override {
    std::shared_ptr<Live> lv;
    {
      std::lock_guard<std::mutex> lk(mu_);
      auto it = live_.find(id);
      if (it == live_.end()) return Status::Ok();  // idempotent: already done
      lv = it->second;
    }
    lv->cancel_requested = true;
    std::shared_ptr<vcw::TranscribeJob> job;
    { std::lock_guard<std::mutex> lk(mu_); job = lv->job; }
    if (job) job->cancel();
    else if (lv->streaming) finish(id, done_event(MM_ERR_CANCELLED, "cancelled"));
    return Status::Ok();
  }

  void shutdown() override {
    if (!eng_) return;
    std::map<uint64_t, std::shared_ptr<Live>> rest;
    { std::lock_guard<std::mutex> lk(mu_); stopping_ = true; rest = live_; }
    for (auto& kv : rest) {
      kv.second->cancel_requested = true;
      if (kv.second->job) kv.second->job->cancel();
      else finish(kv.first, done_event(MM_ERR_CANCELLED, "cancelled (shutdown)"));
    }
    // Running jobs end at the next step boundary (cancelled) and publish DONE through the pool.
    for (int i = 0; i < 3000 && in_flight_.load() > 0; ++i) std::this_thread::sleep_for(std::chrono::milliseconds(2));
    vcw_destroy(eng_);  // drains the engine queue (every window completes)
    eng_ = nullptr;
    pool_.stop();
    { std::lock_guard<std::mutex> lk(mu_); rest = live_; }
    for (auto& kv : rest) finish(kv.first, done_event(MM_ERR_CANCELLED, "cancelled (shutdown)"));
  }

 private:
  Status admit(const vc::RequestHandle& h, const mm_asr_params& p, Live* lv) {
    {
      std::lock_guard<std::mutex> lk(mu_);
      if (stopping_) return Status::Error(MM_ERR_SERVICE_UNAVAILABLE, "model is shutting down");
    }
    vcw::TranscribeOptions& o = lv->opt;
    if (p.task != MM_ASR_TRANSCRIBE && p.task != MM_ASR_TRANSLATE) return Status::Error(MM_ERR_INVALID_REQUEST, "unknown task", "task");
    o.translate = p.task == MM_ASR_TRANSLATE;
    o.language = p.language && *p.language ? p.language : def_.language;
    if (!o.language.empty() && tok_->language_token(o.language) < 0)
      return Status::Error(MM_ERR_INVALID_LANGUAGE, "language '" + o.language + "' is not a Whisper language", "language");
    if (p.timestamps == MM_TIMESTAMPS_WORD)
      return Status::Error(MM_ERR_UNSUPPORTED, "word timestamps are not implemented by whisper-turbo (vck-cuda) yet",
                           "timestamp_granularities");
    o.timestamps = p.timestamps == MM_TIMESTAMPS_SEGMENT && !def_.window_segments;
    const int beam = p.beam_size == 0 ? def_.beam_size : p.beam_size;
    if (beam != 1 && beam != 5)
      return Status::Error(MM_ERR_UNSUPPORTED, "whisper-turbo (vck-cuda) decodes with beam_size 5 or 1 (greedy)", "beam_size");
    o.beam_size = beam;
    if (!(p.temperature >= 0.0 && p.temperature <= 1.0))
      return Status::Error(MM_ERR_INVALID_REQUEST, "temperature must be in [0, 1]", "temperature");
    bool fallback = def_.fallback;
    o.condition_on_previous_text = def_.condition;
    // thresholds as transcribe() defaults; the board contract (fallback false) turns all three off
    bool use_cr = true, use_lp = true, use_ns = true;
    double cr = 2.4, lp = -1.0, ns = 0.6;
    if (p.control_json && *p.control_json) {
      Flat c;
      std::string err;
      if (!Flat::parse(p.control_json, &c, &err)) return Status::Error(MM_ERR_INVALID_REQUEST, "control: " + err, "control");
      static const char* known[] = {"temperature_fallback", "condition_on_previous_text", "without_timestamps",
                                    "compression_ratio_threshold", "logprob_threshold", "no_speech_threshold"};
      for (auto& kv : c.v) {
        bool ok = false;
        for (const char* k : known) ok = ok || kv.first == k;
        if (!ok) return Status::Error(MM_ERR_INVALID_REQUEST, "unknown whisper-turbo control '" + kv.first + "'", "control");
      }
      if (Status s = c.get_bool("temperature_fallback", &fallback); !s.ok()) return s;
      if (Status s = c.get_bool("condition_on_previous_text", &o.condition_on_previous_text); !s.ok()) return s;
      bool wt = !o.timestamps;
      if (Status s = c.get_bool("without_timestamps", &wt); !s.ok()) return s;
      o.timestamps = !wt;
      if (!fallback) use_cr = use_lp = use_ns = false;
      if (Status s = c.get_threshold("compression_ratio_threshold", &use_cr, &cr); !s.ok()) return s;
      if (Status s = c.get_threshold("logprob_threshold", &use_lp, &lp); !s.ok()) return s;
      if (Status s = c.get_threshold("no_speech_threshold", &use_ns, &ns); !s.ok()) return s;
    } else if (!fallback) {
      use_cr = use_lp = use_ns = false;
    }
    o.temperatures.clear();
    if (fallback) {  // np.arange(temperature, 1.0 + 1e-6, 0.2)
      for (int k = 0;; ++k) {
        double t = p.temperature + 0.2 * k;
        if (t > 1.0 + 1e-6) break;
        o.temperatures.push_back(t);
      }
    } else {
      o.temperatures.push_back(p.temperature);
    }
    o.use_compression = use_cr; o.compression_ratio_threshold = cr;
    o.use_logprob = use_lp; o.logprob_threshold = lp;
    o.use_no_speech = use_ns; o.no_speech_threshold = ns;
    if (p.prompt && *p.prompt) o.initial_prompt = p.prompt;
    if (p.flags & MM_REQ_SEED) o.seed = p.seed;
    else { std::random_device rd; o.seed = ((uint64_t)rd() << 32) ^ rd() ^ h.id; }
    lv->id = h.id;
    lv->flags = p.flags;
    lv->input = p.input;
    lv->rate = p.sample_rate;
    if (p.audio_format) lv->format = p.audio_format;
    lv->t0 = std::chrono::steady_clock::now();
    return Status::Ok();
  }

  void start(const std::shared_ptr<Live>& lv, std::vector<float> pcm) {
    const uint64_t pub = lv->id;
    const uint32_t flags = lv->flags;
    submitted_++;
    in_flight_++;
    auto post = [this](std::function<void()> f) { pool_.post(std::move(f)); };
    auto on_seg = [this, pub](const vcw::Segment& s) { publish_segment(pub, s); };
    auto on_done = [this, pub, flags, lv](int rc, const std::string& msg, vcw::TranscribeResult&& r) {
      in_flight_--;
      if (rc == 0) {
        completed_++;
        if (r.segments.empty()) {  // no speech at all: one empty final segment carries the language
          EventRecord t;
          t.kind = MM_EVENT_TRANSCRIPT;
          t.is_final = 1;
          t.segment_index = 0;
          t.t0_ms = 0;
          t.t1_ms = (int64_t)std::llround(r.stats.audio_s * 1000.0);
          t.fields_json = "{\"language\":" + json_str(r.language) + "}";
          sink_->publish(pub, std::move(t));
        }
        if (flags & MM_REQ_METRICS) {
          EventRecord m;
          m.kind = MM_EVENT_METRICS;
          m.name = "whisper";
          const double total = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - lv->t0).count();
          const auto& s = r.stats;
          m.fields_json = "{\"total_ms\":" + num(total) + ",\"audio_s\":" + num(s.audio_s) + ",\"windows\":" + std::to_string(s.windows) +
                          ",\"attempts\":" + std::to_string(s.attempts) + ",\"fallbacks\":" + std::to_string(s.fallbacks) +
                          ",\"skipped\":" + std::to_string(s.skipped) + ",\"encode_ms\":" + num(s.encode_ms) +
                          ",\"decode_ms\":" + num(s.decode_ms) + ",\"queue_ms\":" + num(s.queue_ms) +
                          ",\"steps\":" + std::to_string(s.steps) + ",\"tokens\":" + std::to_string(s.tokens) +
                          ",\"fast_path\":" + (s.fast_path ? "true" : "false") + ",\"language\":" + json_str(r.language) + "}";
          sink_->publish(pub, std::move(m));
        }
        finish(pub, done_event(MM_OK));
      } else {
        failed_++;
        const int32_t code = rc == -6 ? MM_ERR_CANCELLED : rc == -2 ? MM_ERR_INVALID_AUDIO
                             : rc == -1 || rc == -4 ? MM_ERR_INVALID_REQUEST : MM_ERR_TRANSCRIPTION_FAILED;
        finish(pub, done_event(code, msg));
      }
    };
    auto job = std::make_shared<vcw::TranscribeJob>(eng_, tok_.get(), post, lv->opt, std::move(pcm), on_seg, on_done);
    {
      std::lock_guard<std::mutex> lk(mu_);
      lv->job = job;
    }
    if (lv->cancel_requested) job->cancel();
    job->start();
  }

  void publish_segment(uint64_t pub, const vcw::Segment& s) {
    EventRecord t;
    t.kind = MM_EVENT_TRANSCRIPT;
    t.is_final = 1;
    t.segment_index = s.id;
    t.text = s.text;
    t.t0_ms = (int64_t)std::llround(s.start * 1000.0);
    t.t1_ms = (int64_t)std::llround(s.end * 1000.0);
    std::string toks = "[";
    for (size_t i = 0; i < s.tokens.size(); ++i) toks += (i ? "," : "") + std::to_string(s.tokens[i]);
    toks += "]";
    t.fields_json = "{\"language\":" + json_str(s.language) + ",\"seek\":" + std::to_string(s.seek) + ",\"tokens\":" + toks + ",\"temperature\":" + num(s.temperature) +
                    ",\"avg_logprob\":" + num(s.avg_logprob) + ",\"compression_ratio\":" + num(s.compression_ratio) +
                    ",\"no_speech_prob\":" + num(s.no_speech_prob) + "}";
    sink_->publish(pub, std::move(t));
  }

  // Exactly one DONE per public id.
  void finish(uint64_t pub, EventRecord&& done) {
    {
      std::lock_guard<std::mutex> lk(mu_);
      if (live_.erase(pub) == 0) return;
    }
    sink_->publish(pub, std::move(done));
  }

  vc::EventSink* sink_;
  vcw_engine* eng_;
  std::unique_ptr<vcw::Tokenizer> tok_;
  Defaults def_;
  Pool pool_;
  bool invariant_;
  std::mutex mu_;
  bool stopping_ = false;
  std::map<uint64_t, std::shared_ptr<Live>> live_;
  std::atomic<long> submitted_{0}, completed_{0}, failed_{0}, in_flight_{0};
};

bool is_dir(const std::string& p) { struct stat st {}; return ::stat(p.c_str(), &st) == 0 && S_ISDIR(st.st_mode); }

}  // namespace

namespace vc::whisper {

Status load_cuda(const LoadContext& ctx, std::unique_ptr<ModelInstance>* out) {
  Flat o;
  std::string err;
  if (!Flat::parse(ctx.options_json.empty() ? "{}" : ctx.options_json, &o, &err))
    return Status::Error(MM_ERR_INVALID_ARGUMENT, "options_json: " + err, "options_json");
  static const char* known[] = {"max_slots", "max_enc_batch", "graphs", "host_threads", "max_seconds", "default_language",
                                "beam_size", "fallback", "condition_on_previous_text", "segment_timestamps"};
  for (auto& kv : o.v) {
    bool ok = false;
    for (const char* k : known) ok = ok || kv.first == k;
    if (!ok) return Status::Error(MM_ERR_INVALID_ARGUMENT, "unknown whisper-turbo option '" + kv.first + "'", "options_json");
  }
  if (ctx.device_kind != MM_DEVICE_CUDA && ctx.device_kind != MM_DEVICE_AUTO)
    return Status::Error(MM_ERR_NO_BACKEND, "vck-cuda needs a CUDA device", "device");
  const std::string pack = ctx.desc && ctx.desc->pack ? ctx.desc->pack : "";
  if (pack.empty() || (!is_dir(pack) && gguf::find_pack(pack).empty()))
    return Status::Error(MM_ERR_INVALID_ARGUMENT, "whisper-turbo (vck-cuda) needs desc.pack = the Whisper GGUF or its directory", "pack");
  bool ok = true;
  vcw_config cfg{};
  cfg.max_slots = (int)o.get_int("max_slots", 32, &ok);
  cfg.max_enc_batch = (int)o.get_int("max_enc_batch", 4, &ok);
  bool graphs = true;
  if (Status s = o.get_bool("graphs", &graphs); !s.ok()) return Status::Error(MM_ERR_INVALID_ARGUMENT, s.message, "options_json");
  cfg.use_graphs = graphs ? 1 : 0;
  cfg.device = ctx.device;
  const int host_threads = (int)o.get_int("host_threads", 4, &ok);
  Defaults d;
  d.max_seconds = o.get_int("max_seconds", 7200, &ok);
  d.beam_size = (int)o.get_int("beam_size", 5, &ok);
  if (o.has("default_language")) d.language = o.v["default_language"];
  if (Status s = o.get_bool("fallback", &d.fallback); !s.ok()) return Status::Error(MM_ERR_INVALID_ARGUMENT, s.message, "options_json");
  if (Status s = o.get_bool("condition_on_previous_text", &d.condition); !s.ok())
    return Status::Error(MM_ERR_INVALID_ARGUMENT, s.message, "options_json");
  if (o.has("segment_timestamps")) {
    const std::string m = o.v["segment_timestamps"];
    if (m == "window") d.window_segments = true;
    else if (m != "decode") return Status::Error(MM_ERR_INVALID_ARGUMENT, "segment_timestamps must be decode or window", "options_json");
  }
  if (!ok || cfg.max_slots < 1 || cfg.max_slots > 64 || cfg.max_enc_batch < 1 || cfg.max_enc_batch > 8 || host_threads < 1 ||
      host_threads > 64 || d.max_seconds < 1 || (d.beam_size != 1 && d.beam_size != 5))
    return Status::Error(MM_ERR_INVALID_ARGUMENT, "whisper-turbo option out of range", "options_json");
  // FlashAttention-2 (encoder self-attention) needs sm_80+.
  cudaDeviceProp pr{};
  if (cudaGetDeviceProperties(&pr, ctx.device) != cudaSuccess)
    return Status::Error(MM_ERR_NO_BACKEND, "vck-cuda: no CUDA device " + std::to_string(ctx.device), "device");
  if (pr.major < 8)
    return Status::Error(MM_ERR_NO_BACKEND, "vck-cuda whisper needs compute capability 8.0+ (FlashAttention-2)", "device");
  auto tok = std::make_unique<vcw::Tokenizer>();
  if (!tok->load(pack, &err)) return Status::Error(MM_ERR_INVALID_ARGUMENT, "whisper-turbo tokenizer: " + err, "pack");
  if (!d.language.empty() && tok->language_token(d.language) < 0)
    return Status::Error(MM_ERR_INVALID_ARGUMENT, "default_language '" + d.language + "' is not a Whisper language", "options_json");
  char ebuf[512] = {0};
  vcw_engine* eng = vcw_create(pack.c_str(), &cfg, ebuf, sizeof ebuf);
  if (!eng) return Status::Error(MM_ERR_INTERNAL, std::string("whisper-turbo (vck-cuda) load failed: ") + ebuf, "pack");
  const char* inv = std::getenv("VCW_INVARIANT");
  const bool invariant = !(inv && inv[0] == '0');
  *out = std::make_unique<WhisperCuda>(ctx.sink, eng, std::move(tok), d, host_threads, invariant);
  return Status::Ok();
}

}  // namespace vc::whisper

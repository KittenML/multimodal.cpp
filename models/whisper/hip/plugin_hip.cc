// models/whisper/hip/plugin_hip.cc: the HIP backend ("vck-hip") of the whisper-turbo plugin (models/whisper).
//
// A vc::ModelInstance over the Whisper HIP engine (engine.cc): one fp16 weight copy, one conductor thread that
// batches the beam rows of every in-flight request into one decoder step, log-mel on a small host thread pool.
// Requests: mm_asr_submit (whole input) or mm_asr_stream_* (input buffered until finalize). Output: one final
// TRANSCRIPT event (the whole text, as openai-whisper transcribe() returns it), optional METRICS, then DONE.
//
// Decoding is the registered reference: openai-whisper transcribe(beam_size=5, temperature=0, without_timestamps=True,
// no fallback thresholds), or with beam_size 1 (option "beam_size": 1 or mm_asr_params.beam_size = 1) its greedy
// decoder (transcribe(beam_size=None), the T3 row). Requests asking for anything else fail closed (MM_ERR_UNSUPPORTED).
//
// Options (desc->options_json, flat JSON): "model" (ggml file; default: desc->pack if it is a file, else
// <pack>/ggml-large-v3-turbo.bin), "tokens" (optional JSON, checked against the built-in table), "max_active"
// (16), "mel_threads" (2), "max_seconds" (3600), "default_language" ("en"; used when the request names none),
// "beam_size" (5, or 1 = greedy; used when the request names none), "overlap" (0 default: serial encoder and decoder on
// one stream; 1: the encoder on its own thread and stream, concurrent with the decoder steps, which measured 20% slower
// at c16/c64 on one XTX node and is kept opt-in).
#include <sys/stat.h>

#include <atomic>
#include <cctype>
#include <cmath>
#include <cstdlib>
#include <cstdio>
#include <cstring>
#include <map>
#include <memory>
#include <mutex>
#include <string>
#include <vector>

#include "backend.h"
#include "engine_api.h"
#include "../gguf_pack.h"
#include "vc/model.h"

namespace {

using vc::EventRecord;
using vc::Status;

// ---------------------------------------------------------------- options (flat JSON object: strings and numbers)
struct FlatJson {
  std::map<std::string, std::string> v;
  static bool parse(const std::string& s, FlatJson* out, std::string* err) {
    size_t i = 0;
    auto ws = [&] { while (i < s.size() && std::isspace((unsigned char)s[i])) ++i; };
    auto str = [&](std::string* o) -> bool {
      if (i >= s.size() || s[i] != '"') return false;
      ++i;
      while (i < s.size() && s[i] != '"') {
        if (s[i] == '\\' && i + 1 < s.size()) { ++i; }
        o->push_back(s[i++]);
      }
      if (i >= s.size()) return false;
      ++i;
      return true;
    };
    ws();
    if (i >= s.size() || s[i] != '{') { *err = "options_json must be a JSON object"; return false; }
    ++i; ws();
    if (i < s.size() && s[i] == '}') return true;
    while (i < s.size()) {
      std::string k, val;
      ws();
      if (!str(&k)) { *err = "options_json: expected a key"; return false; }
      ws();
      if (i >= s.size() || s[i] != ':') { *err = "options_json: expected ':'"; return false; }
      ++i; ws();
      if (i < s.size() && s[i] == '"') {
        if (!str(&val)) { *err = "options_json: bad string"; return false; }
      } else {
        while (i < s.size() && s[i] != ',' && s[i] != '}' && !std::isspace((unsigned char)s[i])) val.push_back(s[i++]);
        if (val.empty()) { *err = "options_json: empty value for " + k; return false; }
      }
      out->v[k] = val;
      ws();
      if (i < s.size() && s[i] == ',') { ++i; continue; }
      if (i < s.size() && s[i] == '}') return true;
      *err = "options_json: expected ',' or '}'";
      return false;
    }
    *err = "options_json: unterminated object";
    return false;
  }
};

bool is_file(const std::string& p) { struct stat st {}; return ::stat(p.c_str(), &st) == 0 && S_ISREG(st.st_mode); }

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

// ---------------------------------------------------------------- audio input -> 16 kHz mono float
uint16_t rd16(const uint8_t* p) { return uint16_t(p[0] | (p[1] << 8)); }
uint32_t rd32(const uint8_t* p) { return uint32_t(p[0] | (p[1] << 8) | (p[2] << 16) | (uint32_t(p[3]) << 24)); }

// WAV (RIFF/WAVE): PCM 16-bit or IEEE float 32-bit, 16 kHz. Mono is exact (int16 / 32768, as the reference loader);
// several channels are averaged.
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
      if (fmt == 0xFFFE && sz >= 40 && avail >= 26) fmt = rd16(c + 24);  // WAVE_FORMAT_EXTENSIBLE subformat
    } else if (!std::memcmp(b + off, "data", 4)) {
      data = c;
      data_len = std::min<size_t>(sz, avail);  // streamed WAVs may carry a 0 / 0xFFFFFFFF size
      if (sz == 0 || sz == 0xFFFFFFFFu) data_len = avail;
      break;
    }
    if (sz > avail) break;
    off += 8 + sz + (sz & 1);
  }
  if (!data || ch <= 0) return Status::Error(MM_ERR_INVALID_AUDIO, "WAV without fmt/data chunks", "file");
  if (rate != 16000)
    return Status::Error(MM_ERR_UNSUPPORTED_AUDIO_FORMAT, "WAV must be 16 kHz (resample in the front end)", "file");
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
      return Status::Error(MM_ERR_UNSUPPORTED_AUDIO_FORMAT,
                           "whisper-turbo (vck-hip) decodes WAV in process; decode other containers in the front end",
                           "file");
    return decode_wav(b, n, out);
  }
  if (rate != 16000)
    return Status::Error(MM_ERR_UNSUPPORTED_AUDIO_FORMAT, "PCM input must be 16 kHz", "sample_rate");
  if (input == MM_AUDIO_IN_PCM_S16) {
    if (n % 2) return Status::Error(MM_ERR_INVALID_AUDIO, "odd byte count for s16 PCM", "audio");
    out->resize(n / 2);
    for (size_t i = 0; i < n / 2; ++i) (*out)[i] = int16_t(rd16(b + 2 * i)) / 32768.0f;
    return Status::Ok();
  }
  if (input == MM_AUDIO_IN_PCM_F32) {
    if (n % 4) return Status::Error(MM_ERR_INVALID_AUDIO, "byte count not a multiple of 4 for f32 PCM", "audio");
    out->resize(n / 4);
    std::memcpy(out->data(), b, n);
    for (float x : *out)
      if (!std::isfinite(x)) return Status::Error(MM_ERR_INVALID_AUDIO, "non-finite PCM sample", "audio");
    return Status::Ok();
  }
  return Status::Error(MM_ERR_INVALID_ARGUMENT, "unknown mm_audio_input", "input");
}

// ---------------------------------------------------------------- the model instance
struct Pending {  // one public request or stream
  uint64_t id = 0;
  uint32_t flags = 0;
  int32_t input = 0, rate = 16000;
  std::string format;
  vcwh::Prompt prompt;
  std::vector<uint8_t> buf;  // stream input until finalize
  bool streaming = false, closed = false, cancel_requested = false;
  uint64_t job = 0;  // engine job id once submitted
};

class WhisperHip final : public vc::ModelInstance {
 public:
  WhisperHip(vc::EventSink* sink, std::unique_ptr<vcwh::Engine> e, std::string default_language, long max_seconds,
             int default_beam)
      : sink_(sink), eng_(std::move(e)), default_language_(std::move(default_language)), max_seconds_(max_seconds),
        default_beam_(default_beam) {}
  ~WhisperHip() override { shutdown(); }

  void info(mm_model_info* out) const override {
    out->task = MM_TASK_ASR;
    out->caps = MM_CAP_ASR | MM_CAP_AUDIO_STREAM_IN | MM_CAP_CROSS_REQUEST_BATCHING;
    out->sample_rate = 16000;
    out->precision_tier = MM_TIER_X;
    out->device_bytes = eng_ ? eng_->device_bytes() : 0;
  }
  std::string stats_json() const override { return eng_ ? eng_->stats_json() : "{}"; }

  Status asr_submit(const vc::RequestHandle& h, const mm_asr_params& p) override {
    if (!p.audio && p.audio_len) return Status::Error(MM_ERR_INVALID_ARGUMENT, "audio is NULL", "audio");
    auto pd = std::make_shared<Pending>();
    if (Status st = admit(h, p, pd.get()); !st.ok()) return st;
    std::vector<float> pcm;
    if (Status st = to_pcm(p.input, p.sample_rate, p.audio_format, static_cast<const uint8_t*>(p.audio), p.audio_len,
                           &pcm); !st.ok())
      return st;
    if ((long)pcm.size() > max_seconds_ * 16000L)
      return Status::Error(MM_ERR_AUDIO_TOO_LONG, "audio longer than " + std::to_string(max_seconds_) + " s", "file");
    pd->closed = true;
    { std::lock_guard<std::mutex> lk(mu_); live_[pd->id] = pd; }
    start(pd, std::move(pcm));
    return Status::Ok();
  }

  Status asr_stream_open(const vc::RequestHandle& h, const mm_asr_params& p) override {
    auto pd = std::make_shared<Pending>();
    if (Status st = admit(h, p, pd.get()); !st.ok()) return st;
    pd->streaming = true;
    std::lock_guard<std::mutex> lk(mu_);
    live_[pd->id] = pd;
    return Status::Ok();
  }
  Status asr_stream_feed(uint64_t id, const void* audio, size_t len) override {
    if (!audio && len) return Status::Error(MM_ERR_INVALID_ARGUMENT, "audio is NULL", "audio");
    std::lock_guard<std::mutex> lk(mu_);
    auto it = live_.find(id);
    if (it == live_.end() || !it->second->streaming) return Status::Error(MM_ERR_INVALID_HANDLE, "unknown stream");
    if (it->second->closed) return Status::Error(MM_ERR_INPUT_ALREADY_CLOSED, "stream already finalized", "audio");
    if (it->second->buf.size() + len > (size_t)max_seconds_ * 16000 * 4 + (1 << 20))
      return Status::Error(MM_ERR_AUDIO_TOO_LONG, "stream longer than " + std::to_string(max_seconds_) + " s", "audio");
    const uint8_t* b = static_cast<const uint8_t*>(audio);
    it->second->buf.insert(it->second->buf.end(), b, b + len);
    return Status::Ok();
  }
  Status asr_stream_finalize(uint64_t id) override {
    std::shared_ptr<Pending> pd;
    {
      std::lock_guard<std::mutex> lk(mu_);
      auto it = live_.find(id);
      if (it == live_.end() || !it->second->streaming) return Status::Error(MM_ERR_INVALID_HANDLE, "unknown stream");
      if (it->second->closed) return Status::Error(MM_ERR_INPUT_ALREADY_CLOSED, "stream already finalized");
      it->second->closed = true;
      pd = it->second;
    }
    std::vector<float> pcm;
    Status st = to_pcm(pd->input, pd->rate, pd->format.empty() ? nullptr : pd->format.c_str(), pd->buf.data(),
                       pd->buf.size(), &pcm);
    pd->buf.clear();
    pd->buf.shrink_to_fit();
    if (!st.ok()) {  // the stream was accepted: the failure is its terminal event
      finish(pd->id, done_event(st.code, st.message));
      return Status::Ok();
    }
    start(pd, std::move(pcm));
    return Status::Ok();
  }

  Status cancel(uint64_t id, int32_t) override {
    uint64_t job = 0;
    bool unsubmitted_stream = false;
    {
      std::lock_guard<std::mutex> lk(mu_);
      auto it = live_.find(id);
      if (it == live_.end()) return Status::Ok();  // idempotent: already done
      it->second->cancel_requested = true;
      job = it->second->job;
      unsubmitted_stream = it->second->streaming && !it->second->closed;
      if (unsubmitted_stream) it->second->closed = true;
    }
    if (job) eng_->cancel(job);
    if (unsubmitted_stream) finish(id, done_event(MM_ERR_CANCELLED, "cancelled"));
    return Status::Ok();
  }

  void shutdown() override {
    if (!eng_) return;
    eng_->shutdown();  // every submitted job completes (cancelled) through its callback -> DONE
    std::map<uint64_t, std::shared_ptr<Pending>> rest;
    { std::lock_guard<std::mutex> lk(mu_); rest = live_; }
    for (auto& kv : rest) finish(kv.first, done_event(MM_ERR_CANCELLED, "cancelled (shutdown)"));
    eng_.reset();
  }

 private:
  Status admit(const vc::RequestHandle& h, const mm_asr_params& p, Pending* pd) {
    // Segment granularity is what transcribe(without_timestamps=True) returns: the decoded text as one segment per
    // request, [0, duration] (exact for inputs <= 30 s; long inputs get one segment for all windows). Word timestamps
    // need the timestamp-token decoding mode (WHISPER-26), which is not implemented: fail closed.
    if (p.timestamps != MM_TIMESTAMPS_NONE && p.timestamps != MM_TIMESTAMPS_SEGMENT)
      return Status::Error(MM_ERR_UNSUPPORTED, "word timestamps are not implemented by whisper-turbo (vck-hip) yet",
                           "timestamp_granularities");
    if (p.beam_size != 0 && p.beam_size != 5 && p.beam_size != 1)
      return Status::Error(MM_ERR_UNSUPPORTED, "whisper-turbo (vck-hip) decodes with beam_size 5 or 1 (greedy) only",
                           "beam_size");
    if (p.temperature != 0.0)
      return Status::Error(MM_ERR_UNSUPPORTED, "whisper-turbo (vck-hip) decodes at temperature 0 only", "temperature");
    if (p.prompt && *p.prompt)
      return Status::Error(MM_ERR_UNSUPPORTED, "prompt conditioning is not implemented by whisper-turbo (vck-hip)",
                           "prompt");
    if (p.control_json && *p.control_json && std::strcmp(p.control_json, "{}") != 0)
      return Status::Error(MM_ERR_INVALID_REQUEST, "whisper-turbo takes no control_json keys", "control_json");
    if (p.task != MM_ASR_TRANSCRIBE && p.task != MM_ASR_TRANSLATE)
      return Status::Error(MM_ERR_INVALID_REQUEST, "unknown task", "task");
    pd->prompt.language = p.language && *p.language ? p.language : default_language_;
    pd->prompt.translate = p.task == MM_ASR_TRANSLATE;
    pd->prompt.beam_size = p.beam_size ? p.beam_size : default_beam_;
    if (!eng_->language_known(pd->prompt.language))
      return Status::Error(MM_ERR_INVALID_LANGUAGE, "language '" + pd->prompt.language + "' is not a Whisper language",
                           "language");
    pd->id = h.id;
    pd->flags = p.flags;
    pd->input = p.input;
    pd->rate = p.sample_rate;
    if (p.audio_format) pd->format = p.audio_format;
    return Status::Ok();
  }

  void start(const std::shared_ptr<Pending>& pd, std::vector<float> pcm) {
    const uint64_t pub = pd->id;
    const uint32_t flags = pd->flags;
    const std::string lang = pd->prompt.language;
    const uint64_t job = eng_->submit(std::move(pcm), pd->prompt, [this, pub, flags, lang](uint64_t, const vcwh::Result& r) {
      on_done(pub, flags, lang, r);
    });
    bool cancel_now = false;
    {
      std::lock_guard<std::mutex> lk(mu_);
      auto it = live_.find(pub);
      if (it != live_.end()) { it->second->job = job; cancel_now = it->second->cancel_requested; }
    }
    if (cancel_now) eng_->cancel(job);
  }

  // Engine thread: publish without blocking.
  void on_done(uint64_t pub, uint32_t flags, const std::string& lang, const vcwh::Result& r) {
    if (r.status == vcwh::Result::kOk) {
      EventRecord t;
      t.kind = MM_EVENT_TRANSCRIPT;
      t.is_final = 1;
      t.segment_index = 0;
      t.text = r.text;
      t.t0_ms = 0;
      t.t1_ms = (int64_t)std::llround(r.audio_ms);
      t.fields_json = "{\"language\":\"" + lang + "\"}";  // a Whisper language code (validated at admission)
      sink_->publish(pub, std::move(t));
      if (flags & MM_REQ_METRICS) {
        EventRecord m;
        m.kind = MM_EVENT_METRICS;
        m.name = "whisper";
        char buf[320];
        std::snprintf(buf, sizeof buf,
                      "{\"queue_ms\":%.3f,\"mel_ms\":%.3f,\"encode_ms\":%.3f,\"decode_ms\":%.3f,\"total_ms\":%.3f,"
                      "\"tokens\":%.0f,\"audio_ms\":%.1f}",
                      r.timings_ms[0], r.timings_ms[1], r.timings_ms[2], r.timings_ms[3], r.timings_ms[4],
                      r.timings_ms[5], r.audio_ms);
        m.fields_json = buf;
        sink_->publish(pub, std::move(m));
      }
      finish(pub, done_event(MM_OK));
      return;
    }
    const int32_t code = r.status == vcwh::Result::kCancelled ? MM_ERR_CANCELLED
                         : r.status == vcwh::Result::kTooLong ? MM_ERR_AUDIO_TOO_LONG
                         : r.status == vcwh::Result::kInvalid ? MM_ERR_INVALID_REQUEST
                                                             : MM_ERR_TRANSCRIPTION_FAILED;
    finish(pub, done_event(code, r.text));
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
  std::unique_ptr<vcwh::Engine> eng_;
  std::string default_language_;
  long max_seconds_;
  int default_beam_;
  std::mutex mu_;
  std::map<uint64_t, std::shared_ptr<Pending>> live_;
};

}  // namespace

namespace vc::whisper {

Status load_hip(const LoadContext& ctx, std::unique_ptr<ModelInstance>* out) {
  FlatJson o;
  std::string err;
  if (!FlatJson::parse(ctx.options_json.empty() ? "{}" : ctx.options_json, &o, &err))
    return Status::Error(MM_ERR_INVALID_ARGUMENT, err, "options_json");
  auto get = [&](const char* k, const std::string& d) { auto it = o.v.find(k); return it == o.v.end() ? d : it->second; };
  auto geti = [&](const char* k, long d) -> long {
    auto it = o.v.find(k);
    if (it == o.v.end()) return d;
    char* end = nullptr;
    long x = std::strtol(it->second.c_str(), &end, 10);
    return end && *end == 0 ? x : -1;
  };
  for (auto& kv : o.v) {
    static const char* known[] = {"model", "tokens", "max_active", "mel_threads", "max_seconds", "default_language",
                                  "beam_size", "overlap"};
    bool ok = false;
    for (const char* k : known) ok = ok || kv.first == k;
    if (!ok) return Status::Error(MM_ERR_INVALID_ARGUMENT, "unknown whisper-turbo option '" + kv.first + "'", "options_json");
  }
  const std::string pack = ctx.desc && ctx.desc->pack ? ctx.desc->pack : "";
  std::string model = get("model", "");
  if (model.empty()) model = gguf::find_pack(pack);  // the Whisper GGUF file, or the default name inside the pack directory
  if (model.empty()) model = is_file(pack) ? pack : (pack.empty() ? "" : pack + "/ggml-large-v3-turbo.bin");
  if (model.empty() || !is_file(model))
    return Status::Error(MM_ERR_INVALID_ARGUMENT,
                         "whisper-turbo needs desc.pack (the Whisper GGUF or its directory) or options.model", "pack");
  vcwh::Options eo;
  eo.model_path = model;
  eo.tokens_path = get("tokens", "");
  eo.device = ctx.device;
  eo.max_active = (int)geti("max_active", 16);
  eo.mel_threads = (int)geti("mel_threads", 2);
  eo.max_seconds = geti("max_seconds", 3600);
  eo.overlap = geti("overlap", 0) != 0;
  if (eo.max_active < 1 || eo.max_active > 64 || eo.mel_threads < 1 || eo.mel_threads > 16 || eo.max_seconds < 1)
    return Status::Error(MM_ERR_INVALID_ARGUMENT, "whisper-turbo option out of range", "options_json");
  if (ctx.device_kind != MM_DEVICE_HIP && ctx.device_kind != MM_DEVICE_AUTO)
    return Status::Error(MM_ERR_NO_BACKEND, "vck-hip needs a HIP device", "device");
  std::unique_ptr<vcwh::Engine> eng;
  try {
    eng = vcwh::create(eo);
  } catch (std::exception& e) {
    return Status::Error(MM_ERR_INTERNAL, std::string("whisper-turbo (vck-hip) load failed: ") + e.what(), "pack");
  }
  const std::string lang = get("default_language", "en");
  if (!eng->language_known(lang))
    return Status::Error(MM_ERR_INVALID_ARGUMENT, "default_language '" + lang + "' is not a Whisper language", "options_json");
  const long beam = geti("beam_size", 5);
  if (beam != 5 && beam != 1)
    return Status::Error(MM_ERR_INVALID_ARGUMENT, "beam_size must be 5 (default) or 1 (greedy, T3 row)", "options_json");
  *out = std::make_unique<WhisperHip>(ctx.sink, std::move(eng), lang, eo.max_seconds, (int)beam);
  return Status::Ok();
}

}  // namespace vc::whisper

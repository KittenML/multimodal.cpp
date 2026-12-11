// models/whisper/cpu/plugin_cpu.cc: the CPU backend ("cpu-avx2") of the whisper-turbo plugin (models/whisper).
//
// A vc::ModelInstance over the Multimodal.cpp Whisper CPU engine (whisper_cpu.h): one fp16 weight copy (widened exactly to
// fp32 inside the GEMM micro-panels), one encoder conductor on a pinned pool of physical cores, and (when SMT siblings
// are available) a decoder conductor on the siblings that batches the beam rows of every in-flight window.
//
// Requests: mm_asr_submit (whole input) or mm_asr_stream_* (input buffered until finalize; partial results are out of
// scope, D13). Output: one final TRANSCRIPT event per segment (timestamps = SEGMENT: OpenAI transcribe() segments with
// t0/t1; NONE: one event with the whole text, as transcribe(without_timestamps=True) returns it), METRICS when asked
// (MM_REQ_METRICS), then DONE. Cancellation and deadlines stop a request at the next encoder layer or decoder step.
//
// Decoding = openai-whisper transcribe() @ 86098128 at temperature 0 without fallback, condition_on_previous_text
// False, beam 5 (or 1..8 on request), language given or detected (detect_language on the first 30 s). Anything else
// (temperature > 0, prompts, word timestamps) fails closed with MM_ERR_UNSUPPORTED instead of being served differently.
//
// Options (desc->options_json, flat JSON; lanes.json options_json is merged under them):
//   "model"            .vcw pack (default: desc->pack if it is a file, else <pack>/large-v3-turbo.vcw)
//   "cpus"             "a,b,c" (one pool) or "a,b,c;d,e,f" (encoder pool ; decoder pool). Default "auto": the first
//                      hardware thread of every physical core in this process's affinity mask runs the encoder, the
//                      SMT siblings run the batched decoder.
//   "max_active"       decoder windows batched at once (default 8)
//   "max_seconds"      longest accepted input (default 1800 s: ~210 MB of log-mel + PCM per request)
//   "default_language" language used when a request names none; "auto" (default) = detect, like the OpenAI API
//   "beam_size"        beam width for requests that omit it (default 5, 1 = greedy)
//   "short_audio_context" true: requests without timestamps and at most 12 s of audio encode 896 positions (17.92 s)
//                      instead of 30 s, like whisper.cpp audio_ctx and the Metal route option (approximation; default false)
#include <sched.h>
#include <sys/stat.h>
#include <unistd.h>

#include <algorithm>
#include <atomic>
#include <cctype>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <map>
#include <memory>
#include <mutex>
#include <set>
#include <string>
#include <vector>

#include "backend.h"
#include "../gguf_pack.h"
#include "vc/model.h"
#include "vc/registry.h"
#include "whisper_cpu.h"

namespace {

using vc::EventRecord;
using vc::Status;

// ---------------------------------------------------------------- options (flat JSON object: strings and numbers)
bool parse_flat_json(const std::string& s, std::map<std::string, std::string>* out, std::string* err) {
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
  if (i >= s.size() || s[i] != '{') { *err = "options_json must be a JSON object"; return false; }
  ++i;
  ws();
  if (i < s.size() && s[i] == '}') return true;
  while (i < s.size()) {
    std::string k, v;
    ws();
    if (!str(&k)) { *err = "options_json: expected a key"; return false; }
    ws();
    if (i >= s.size() || s[i] != ':') { *err = "options_json: expected ':'"; return false; }
    ++i;
    ws();
    if (i < s.size() && s[i] == '"') {
      if (!str(&v)) { *err = "options_json: bad string"; return false; }
    } else {
      while (i < s.size() && s[i] != ',' && s[i] != '}' && !std::isspace((unsigned char)s[i])) v.push_back(s[i++]);
      if (v.empty()) { *err = "options_json: empty value for " + k; return false; }
    }
    (*out)[k] = v;
    ws();
    if (i < s.size() && s[i] == ',') { ++i; continue; }
    if (i < s.size() && s[i] == '}') return true;
    *err = "options_json: expected ',' or '}'";
    return false;
  }
  *err = "options_json: unterminated object";
  return false;
}

bool is_file(const std::string& p) { struct stat st {}; return ::stat(p.c_str(), &st) == 0 && S_ISREG(st.st_mode); }

uint64_t file_size(const std::string& p) { struct stat st {}; return ::stat(p.c_str(), &st) == 0 ? (uint64_t)st.st_size : 0; }

int read_int_file(const std::string& p, int dflt) {
  std::ifstream f(p);
  int v;
  return (f >> v) ? v : dflt;
}

// "auto" CPU layout: encoder pool = first hardware thread of each physical core in the affinity mask (one thread per
// core: the FP32 FMA GEMM saturates the core's two FMA pipes with one thread), decoder pool = their SMT siblings.
std::string auto_cpus() {
  cpu_set_t set;
  CPU_ZERO(&set);
  if (sched_getaffinity(0, sizeof set, &set) != 0) return "";
  std::map<std::pair<int, int>, std::vector<int>> cores;  // (package, core) -> cpus ascending
  for (int c = 0; c < CPU_SETSIZE; ++c) {
    if (!CPU_ISSET(c, &set)) continue;
    const std::string base = "/sys/devices/system/cpu/cpu" + std::to_string(c) + "/topology/";
    const int core = read_int_file(base + "core_id", c), pkg = read_int_file(base + "physical_package_id", 0);
    cores[{pkg, core}].push_back(c);
  }
  std::vector<int> enc, dec;
  for (auto& kv : cores) {
    enc.push_back(kv.second[0]);
    if (kv.second.size() > 1) dec.push_back(kv.second[1]);
  }
  std::sort(enc.begin(), enc.end());
  std::sort(dec.begin(), dec.end());
  auto join = [](const std::vector<int>& v) {
    std::string s;
    for (int x : v) s += (s.empty() ? "" : ",") + std::to_string(x);
    return s;
  };
  if (enc.empty()) return "";
  return dec.size() == enc.size() && enc.size() >= 2 ? join(enc) + ";" + join(dec) : join(enc);
}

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

std::string json_escape(const char* s, size_t n) {
  std::string o;
  o.reserve(n + 8);
  for (size_t i = 0; i < n; ++i) {
    const unsigned char c = (unsigned char)s[i];
    if (c == '"' || c == '\\') { o += '\\'; o += (char)c; }
    else if (c < 0x20) { char b[8]; std::snprintf(b, sizeof b, "\\u%04x", c); o += b; }
    else o += (char)c;
  }
  return o;
}

// ---------------------------------------------------------------- audio input -> 16 kHz mono float
uint16_t rd16(const uint8_t* p) { return uint16_t(p[0] | (p[1] << 8)); }
uint32_t rd32(const uint8_t* p) { return uint32_t(p[0] | (p[1] << 8) | (p[2] << 16) | (uint32_t(p[3]) << 24)); }

// WAV (RIFF/WAVE): 16-bit PCM or 32-bit IEEE float at 16 kHz. Mono 16-bit is exact (int16 / 32768, as the reference's
// ffmpeg s16le path); several channels are averaged. Other rates and containers are decoded by the front end.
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
      data_len = (sz == 0 || sz == 0xFFFFFFFFu) ? avail : std::min<size_t>(sz, avail);  // streamed WAVs: 0 / ~0
      break;
    }
    if (sz > avail) break;
    off += 8 + (size_t)sz + (sz & 1);
  }
  if (!data || ch <= 0 || ch > 16) return Status::Error(MM_ERR_INVALID_AUDIO, "WAV without valid fmt/data chunks", "file");
  if (rate != 16000)
    return Status::Error(MM_ERR_UNSUPPORTED_AUDIO_FORMAT, "WAV must be 16 kHz (resample in the front end)", "file");
  if (!((fmt == 1 && bits == 16) || (fmt == 3 && bits == 32)))
    return Status::Error(MM_ERR_UNSUPPORTED_AUDIO_FORMAT, "WAV must be 16-bit PCM or 32-bit float", "file");
  const size_t bps = (size_t)bits / 8, frames = data_len / (bps * (size_t)ch);
  out->resize(frames);
  for (size_t f = 0; f < frames; ++f) {
    float acc = 0.f;
    for (int k = 0; k < ch; ++k) {
      const uint8_t* s = data + (f * ch + k) * bps;
      float x;
      if (fmt == 1) {
        x = int16_t(rd16(s)) / 32768.0f;
      } else {
        const uint32_t u = rd32(s);
        std::memcpy(&x, &u, 4);
        if (!std::isfinite(x)) return Status::Error(MM_ERR_INVALID_AUDIO, "non-finite sample in float WAV", "file");
      }
      acc = k == 0 ? x : acc + x;
    }
    (*out)[f] = ch == 1 ? acc : acc / (float)ch;
  }
  return Status::Ok();
}

Status to_pcm(int32_t input, int32_t rate, const char* fmt, const uint8_t* b, size_t n, std::vector<float>* out) {
  if (input == MM_AUDIO_IN_ENCODED) {
    const bool wav = (fmt && !std::strcmp(fmt, "wav")) || (!fmt && n >= 12 && !std::memcmp(b, "RIFF", 4));
    if (!wav)
      return Status::Error(MM_ERR_UNSUPPORTED_AUDIO_FORMAT,
                           "whisper-turbo (cpu-avx2) decodes WAV in process; decode other containers in the front end",
                           "file");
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

// ---------------------------------------------------------------- the model instance
struct Pending {  // one public request or stream
  uint64_t id = 0;
  uint32_t flags = 0;
  int32_t input = 0, rate = 16000;
  std::string format, language;  // language "" = detect
  int task = 0, timestamps = 0, beam = 0;
  int64_t deadline_ns = 0;
  std::vector<uint8_t> buf;  // stream input until finalize
  bool streaming = false, closed = false, cancel_requested = false;
  uint64_t job = 0;  // engine job id once submitted
  double audio_ms = 0;
};

class WhisperCpu;
struct CbCtx {
  WhisperCpu* self;
  uint64_t pub;
  uint32_t flags;
  int timestamps;
  double audio_ms;
};

class WhisperCpu final : public vc::ModelInstance {
 public:
  WhisperCpu(vc::EventSink* sink, vcw_engine* e, std::string default_language, long max_seconds, uint64_t host_bytes,
             std::string cpus, int default_beam)
      : sink_(sink), eng_(e), default_language_(std::move(default_language)), max_seconds_(max_seconds),
        host_bytes_(host_bytes), cpus_(std::move(cpus)), default_beam_(default_beam) {
    const std::string langs = vcw_languages(e);
    size_t s = 0;
    while (s <= langs.size()) {
      const size_t c = langs.find(',', s);
      const std::string code = langs.substr(s, c == std::string::npos ? std::string::npos : c - s);
      if (!code.empty()) languages_.insert(code);
      if (c == std::string::npos) break;
      s = c + 1;
    }
  }
  ~WhisperCpu() override { shutdown(); }

  void info(mm_model_info* out) const override {
    out->task = MM_TASK_ASR;
    out->caps = MM_CAP_ASR | MM_CAP_AUDIO_STREAM_IN | MM_CAP_SEGMENT_TIMESTAMPS | MM_CAP_CROSS_REQUEST_BATCHING |
                MM_CAP_LANGUAGE_DETECT;
    out->sample_rate = 16000;
    out->precision_tier = MM_TIER_X;
    out->device_bytes = 0;
    out->host_bytes = host_bytes_;
  }
  std::string stats_json() const override {
    char b[160];
    std::snprintf(b, sizeof b, "{\"backend\":\"cpu-avx2\",\"inflight\":%d,\"cpus\":\"%s\",\"completed\":%llu}",
                  eng_ ? vcw_inflight(eng_) : 0, cpus_.c_str(), (unsigned long long)completed_.load());
    return b;
  }

  Status asr_submit(const vc::RequestHandle& h, const mm_asr_params& p) override {
    if (!p.audio && p.audio_len) return Status::Error(MM_ERR_INVALID_ARGUMENT, "audio is NULL", "audio");
    auto pd = std::make_shared<Pending>();
    if (Status st = admit(h, p, pd.get()); !st.ok()) return st;
    std::vector<float> pcm;
    if (Status st = to_pcm(p.input, p.sample_rate, p.audio_format, static_cast<const uint8_t*>(p.audio), p.audio_len,
                           &pcm);
        !st.ok())
      return st;
    if ((long)pcm.size() > max_seconds_ * 16000L)
      return Status::Error(MM_ERR_AUDIO_TOO_LONG, "audio longer than " + std::to_string(max_seconds_) + " s", "file");
    pd->closed = true;
    {
      std::lock_guard<std::mutex> lk(mu_);
      live_[pd->id] = pd;
    }
    return start(pd, std::move(pcm), /*synchronous_error=*/true);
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
    if (st.ok() && (long)pcm.size() > max_seconds_ * 16000L)
      st = Status::Error(MM_ERR_AUDIO_TOO_LONG, "audio longer than " + std::to_string(max_seconds_) + " s", "audio");
    if (!st.ok()) {  // the stream was accepted: the failure is its terminal event
      finish(pd->id, done_event(st.code, st.message));
      return Status::Ok();
    }
    start(pd, std::move(pcm), /*synchronous_error=*/false);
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
    if (job) vcw_cancel(eng_, job);  // the engine still calls back -> DONE(CANCELLED)
    if (unsubmitted_stream) finish(id, done_event(MM_ERR_CANCELLED, "cancelled"));
    return Status::Ok();
  }

  void shutdown() override {
    if (!eng_) return;
    vcw_destroy(eng_);  // cancels every job; each completes (CANCELLED) through its callback -> DONE
    eng_ = nullptr;
    std::map<uint64_t, std::shared_ptr<Pending>> rest;
    {
      std::lock_guard<std::mutex> lk(mu_);
      rest = live_;
    }
    for (auto& kv : rest) finish(kv.first, done_event(MM_ERR_CANCELLED, "cancelled (shutdown)"));
  }

  // Engine thread: publish without blocking.
  void on_done(const CbCtx& c, const vcw_result* r) {
    completed_.fetch_add(1, std::memory_order_relaxed);
    if (r->status == VCW_OK) {
      if (r->n_segments > 0 && c.timestamps) {
        for (int i = 0; i < r->n_segments; ++i) {
          const vcw_segment& g = r->segments[i];
          EventRecord t;
          t.kind = MM_EVENT_TRANSCRIPT;
          t.is_final = 1;
          t.segment_index = i;
          t.text.assign(g.text, (size_t)g.text_len);
          t.t0_ms = (int64_t)std::llround(g.start * 1000.0);
          t.t1_ms = (int64_t)std::llround(g.end * 1000.0);
          char b[200];
          std::snprintf(b, sizeof b,
                        "{\"avg_logprob\":%.6f,\"no_speech_prob\":%.6f,\"tokens\":%d,\"window\":%d,\"language\":\"%s\"}",
                        g.avg_logprob, g.no_speech_prob, g.n_tokens, g.window, r->language ? r->language : "");
          t.fields_json = b;
          sink_->publish(c.pub, std::move(t));
        }
      } else {
        EventRecord t;
        t.kind = MM_EVENT_TRANSCRIPT;
        t.is_final = 1;
        t.segment_index = 0;
        t.text.assign(r->text ? r->text : "", (size_t)r->text_len);
        t.t0_ms = 0;
        t.t1_ms = (int64_t)std::llround(c.audio_ms);
        t.fields_json = std::string("{\"language\":\"") + json_escape(r->language ? r->language : "",
                                                                       std::strlen(r->language ? r->language : "")) +
                        "\"}";
        sink_->publish(c.pub, std::move(t));
      }
      if (c.flags & MM_REQ_METRICS) {
        EventRecord m;
        m.kind = MM_EVENT_METRICS;
        m.name = "whisper";
        const vcw_stats& s = r->stats;
        char b[400];
        std::snprintf(b, sizeof b,
                      "{\"queue_ms\":%.3f,\"mel_ms\":%.3f,\"encode_ms\":%.3f,\"decode_ms\":%.3f,\"total_ms\":%.3f,"
                      "\"windows\":%d,\"decode_steps\":%d,\"tokens\":%d,\"batch_peak\":%d,\"audio_ms\":%.1f}",
                      s.queue_ms, s.mel_ms, s.encode_ms, s.decode_ms, s.total_ms, s.segments, s.decode_steps, s.tokens,
                      s.batch_peak, c.audio_ms);
        m.fields_json = b;
        sink_->publish(c.pub, std::move(m));
      }
      finish(c.pub, done_event(MM_OK));
      return;
    }
    const int32_t code = r->status == VCW_CANCELLED  ? MM_ERR_CANCELLED
                         : r->status == VCW_DEADLINE ? MM_ERR_DEADLINE_EXCEEDED
                                                     : MM_ERR_TRANSCRIPTION_FAILED;
    finish(c.pub, done_event(code, r->error ? r->error
                                   : code == MM_ERR_CANCELLED ? "cancelled"
                                   : code == MM_ERR_DEADLINE_EXCEEDED ? "deadline exceeded"
                                                                      : "transcription failed"));
  }

 private:
  Status admit(const vc::RequestHandle& h, const mm_asr_params& p, Pending* pd) {
    if (p.timestamps == MM_TIMESTAMPS_WORD)
      return Status::Error(MM_ERR_UNSUPPORTED, "word timestamps are not implemented by whisper-turbo (cpu-avx2)",
                           "timestamp_granularities");
    if (p.timestamps != MM_TIMESTAMPS_NONE && p.timestamps != MM_TIMESTAMPS_SEGMENT)
      return Status::Error(MM_ERR_INVALID_REQUEST, "unknown timestamps mode", "timestamp_granularities");
    if (p.beam_size < 0 || p.beam_size > 8)
      return Status::Error(MM_ERR_INVALID_REQUEST, "beam_size must be 0 (default 5), 1 (greedy) or 2..8", "beam_size");
    if (!(p.temperature == 0.0))
      return Status::Error(MM_ERR_UNSUPPORTED,
                           "whisper-turbo (cpu-avx2) decodes at temperature 0 only (no sampling fallback)",
                           "temperature");
    if (p.prompt && *p.prompt)
      return Status::Error(MM_ERR_UNSUPPORTED, "prompt conditioning is not implemented by whisper-turbo (cpu-avx2)",
                           "prompt");
    if (p.control_json && *p.control_json && std::strcmp(p.control_json, "{}") != 0)
      return Status::Error(MM_ERR_INVALID_REQUEST, "whisper-turbo takes no control_json keys", "control_json");
    if (p.task != MM_ASR_TRANSCRIBE && p.task != MM_ASR_TRANSLATE)
      return Status::Error(MM_ERR_INVALID_REQUEST, "unknown task", "task");
    std::string lang = p.language && *p.language ? p.language : default_language_;
    for (auto& ch : lang) ch = (char)std::tolower((unsigned char)ch);
    if (lang == "auto") lang.clear();
    if (!lang.empty() && !languages_.count(lang))
      return Status::Error(MM_ERR_INVALID_LANGUAGE, "language '" + lang + "' is not a Whisper language", "language");
    pd->id = h.id;
    pd->flags = p.flags;
    pd->input = p.input;
    pd->rate = p.sample_rate;
    if (p.audio_format) pd->format = p.audio_format;
    pd->language = lang;
    pd->task = p.task == MM_ASR_TRANSLATE ? 1 : 0;
    pd->timestamps = p.timestamps == MM_TIMESTAMPS_SEGMENT ? 1 : 0;
    pd->beam = p.beam_size ? p.beam_size : default_beam_;
    pd->deadline_ns = p.deadline_ns;
    return Status::Ok();
  }

  Status start(const std::shared_ptr<Pending>& pd, std::vector<float> pcm, bool synchronous_error) {
    vcw_request rq{};
    rq.pcm = pcm.data();
    rq.n_samples = (int)pcm.size();
    rq.language = pd->language.empty() ? nullptr : pd->language.c_str();
    rq.task = pd->task;
    rq.timestamps = pd->timestamps;
    rq.beam_size = pd->beam;
    rq.deadline_ns = pd->deadline_ns;
    auto* ctx = new CbCtx{this, pd->id, pd->flags, pd->timestamps, pcm.size() / 16.0};
    char err[256] = {0};
    const uint64_t job = vcw_submit(
        eng_, &rq,
        [](void* user, uint64_t, const vcw_result* r) {
          std::unique_ptr<CbCtx> c(static_cast<CbCtx*>(user));
          c->self->on_done(*c, r);
        },
        ctx, err, sizeof err);
    if (!job) {
      delete ctx;
      if (synchronous_error) {
        std::lock_guard<std::mutex> lk(mu_);
        live_.erase(pd->id);
        return Status::Error(MM_ERR_INVALID_REQUEST, err);
      }
      finish(pd->id, done_event(MM_ERR_INVALID_REQUEST, err));
      return Status::Ok();
    }
    bool cancel_now = false;
    {
      std::lock_guard<std::mutex> lk(mu_);
      auto it = live_.find(pd->id);
      if (it != live_.end()) {
        it->second->job = job;
        cancel_now = it->second->cancel_requested;
      }
    }
    if (cancel_now) vcw_cancel(eng_, job);
    return Status::Ok();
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
  std::string default_language_;
  long max_seconds_;
  uint64_t host_bytes_;
  std::string cpus_;
  int default_beam_;
  std::set<std::string> languages_;
  std::atomic<uint64_t> completed_{0};
  std::mutex mu_;
  std::map<uint64_t, std::shared_ptr<Pending>> live_;
};

}  // namespace

namespace vc::whisper {

Status load_cpu(const LoadContext& ctx, std::unique_ptr<ModelInstance>* out) {
  __builtin_cpu_init();
  if (!__builtin_cpu_supports("avx2") || !__builtin_cpu_supports("fma") || !__builtin_cpu_supports("f16c"))
    return Status::Error(MM_ERR_NO_BACKEND, "whisper-turbo (cpu-avx2) needs a CPU with AVX2, FMA and F16C", "device");
  std::map<std::string, std::string> o;
  std::string err;
  if (ctx.lane_entry && !ctx.lane_entry->options_json.empty() &&
      !parse_flat_json(ctx.lane_entry->options_json, &o, &err))
    return Status::Error(MM_ERR_INVALID_ARGUMENT, "lanes.json " + err, "options_json");
  if (!parse_flat_json(ctx.options_json.empty() ? "{}" : ctx.options_json, &o, &err))
    return Status::Error(MM_ERR_INVALID_ARGUMENT, err, "options_json");
  static const char* known[] = {"model", "cpus", "max_active", "max_seconds", "default_language", "beam_size", "short_audio_context"};
  for (auto& kv : o) {
    bool ok = false;
    for (const char* k : known) ok = ok || kv.first == k;
    if (!ok) return Status::Error(MM_ERR_INVALID_ARGUMENT, "unknown whisper-turbo option '" + kv.first + "'", "options_json");
  }
  auto get = [&](const char* k, const std::string& d) { auto it = o.find(k); return it == o.end() ? d : it->second; };
  auto geti = [&](const char* k, long d) -> long {
    auto it = o.find(k);
    if (it == o.end()) return d;
    char* end = nullptr;
    const long x = std::strtol(it->second.c_str(), &end, 10);
    return end && *end == 0 ? x : -1;
  };
  const std::string pack = ctx.desc && ctx.desc->pack ? ctx.desc->pack : "";
  std::string model = get("model", "");
  if (model.empty()) model = gguf::find_pack(pack);  // the Whisper GGUF file, or the default name inside the pack directory
  if (model.empty()) model = is_file(pack) ? pack : (pack.empty() ? "" : pack + "/large-v3-turbo.vcw");
  if (model.empty() || !is_file(model))
    return Status::Error(MM_ERR_INVALID_ARGUMENT,
                         "whisper-turbo (cpu-avx2) needs desc.pack (the Whisper GGUF or its directory) or options.model",
                         "pack");
  const long max_active = geti("max_active", 8), max_seconds = geti("max_seconds", 1800);
  if (max_active < 1 || max_active > 64 || max_seconds < 1 || max_seconds > 86400)
    return Status::Error(MM_ERR_INVALID_ARGUMENT, "whisper-turbo option out of range", "options_json");
  const long beam_size = geti("beam_size", 5);
  if (beam_size < 1 || beam_size > 8)
    return Status::Error(MM_ERR_INVALID_ARGUMENT, "beam_size must be 1..8 (1 = greedy)", "options_json");
  std::string cpus = get("cpus", "auto");
  if (cpus == "auto") cpus = auto_cpus();
  for (char c : cpus)
    if (!(std::isdigit((unsigned char)c) || c == ',' || c == ';'))
      return Status::Error(MM_ERR_INVALID_ARGUMENT, "cpus must look like \"0,1,2\" or \"0,1,2;6,7,8\"", "options_json");
  std::string lang = get("default_language", "auto");
  const std::string short_ctx = get("short_audio_context", "false");
  if (short_ctx != "true" && short_ctx != "false")
    return Status::Error(MM_ERR_INVALID_ARGUMENT, "short_audio_context must be a boolean", "options_json");
  if (ctx.device_kind != MM_DEVICE_CPU && ctx.device_kind != MM_DEVICE_AUTO)
    return Status::Error(MM_ERR_NO_BACKEND, "cpu-avx2 serves CPU engines", "device");
  vcw_engine* e = vcw_create(model.c_str(), cpus.c_str());
  if (!e) return Status::Error(MM_ERR_INTEGRITY, "whisper-turbo (cpu-avx2): cannot load pack " + model, "pack");
  if (o.count("max_active")) vcw_set_max_active(e, (int)max_active);
  if (short_ctx == "true") vcw_set_short_audio_context(e, 896);  // the Metal route's kShortAudioContext
  if (lang != "auto") {
    const std::string langs = std::string(",") + vcw_languages(e) + ",";
    if (langs.find("," + lang + ",") == std::string::npos) {
      vcw_destroy(e);
      return Status::Error(MM_ERR_INVALID_ARGUMENT, "default_language '" + lang + "' is not a Whisper language",
                           "options_json");
    }
  }
  *out = std::make_unique<WhisperCpu>(ctx.sink, e, lang, max_seconds, file_size(model), cpus, static_cast<int>(beam_size));
  return Status::Ok();
}

}  // namespace vc::whisper

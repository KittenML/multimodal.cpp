// models/indic/phone/src/phone_backend.cc: the "vcn-arm64" backend of the indic-conformer plugin.
// Offline ASR (mm_asr_submit) and buffered streaming input (mm_asr_stream_*: audio is collected, transcribed at
// finalize; with the model option partial_ms > 0 the audio so far is re-transcribed every partial_ms of new audio and
// published as a partial hypothesis, whose new completed words reach clients as transcript.text.delta) on the native FastConformer encoder + CTC head (native_encoder.h).
//
// Threading: one worker thread per loaded model. It constructs the NativeAsr (so the ThreadPool pins the WORKER as
// pool thread 0, never the caller of mm_model_load), then runs requests one at a time in FIFO order on the pool.
// Cancellation: a queued request finishes with MM_ERR_CANCELLED when dequeued; a running one stops at the next
// encoder layer (about 1/24 of the encoder time).
//
// options_json (mm_model_desc.options_json, merged with the lanes.json entry's options):
//   threads   int      pool size (default: the cores with cpu_capacity >= 40% of the largest, all cores off Android)
//   cores     string   cpu list, entry 0 = the worker thread (default: by cpu_capacity, fastest first)
//   spin_us   int      pool spin before sleeping (default 300)
//   gemm      int      0 = default (8x12 on AArch64), 12 or 16 (same bits)
//   language  string   head loaded at load time (default "hi"); every language in the pack is served
// Request: language required (FLEURS/IndicConformer codes: hi, bn, ta, te, mr, ur, ...; a BCP 47 region suffix is
// ignored), control_json {"decoder": "ctc"} (unknown keys or values fail closed), PCM s16/f32 mono 16 kHz or a WAV
// container (PCM16/float32 mono 16 kHz). Other rates: MM_ERR_INVALID_AUDIO (resample before submitting).
#if defined(__ANDROID__)
#include <unistd.h>
#endif

#include <algorithm>
#include <atomic>
#include <cctype>
#include <cmath>
#include <chrono>
#include <condition_variable>
#include <cstdio>
#include <cstring>
#include <deque>
#include <fstream>
#include <future>
#include <iterator>
#include <map>
#include <memory>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

#include "../../../../core/src/registry/json_lite.h"
#include "backend.h"
#include "native_encoder.h"
#if defined(MM_INDIC_HAS_GGML)
#include "indic_ggml.h"
#endif
#include "sha256.h"
#include "vc/registry.h"
#include "vc/split_audio.h"
#include "vc/transcript.h"

namespace vc::indic {
namespace {

using indic_phone::NativeAsr;
using indic_phone::NativeError;

int64_t mono_ns() {
  return std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now().time_since_epoch())
      .count();
}

EventRecord done_event(int32_t status, const std::string& message = {}, const std::string& param = {}) {
  EventRecord ev;
  ev.kind = MM_EVENT_DONE;
  ev.status = status;
  if (status != MM_OK) {
    vc::fill_error(Status::Error(status, message.empty() ? "failed" : message, param), &ev.error);
    ev.has_error = true;
  }
  return ev;
}

// CPUs ordered fastest first (cpu_capacity, else cpuinfo_max_freq), and the default thread count.
void auto_cores(std::string* cores, int* threads) {
#if defined(__ANDROID__)
  struct C { int cpu; long cap; };
  std::vector<C> cs;
  const long n = sysconf(_SC_NPROCESSORS_CONF);
  for (int i = 0; i < n && i < 1024; ++i) {
    long cap = -1;
    for (const char* f : {"cpu_capacity", "cpufreq/cpuinfo_max_freq"}) {
      std::ifstream in("/sys/devices/system/cpu/cpu" + std::to_string(i) + "/" + f);
      if (in >> cap) break;
      cap = -1;
    }
    if (cap > 0) cs.push_back({i, cap});
  }
  if (!cs.empty()) {
    std::stable_sort(cs.begin(), cs.end(), [](const C& a, const C& b) { return a.cap != b.cap ? a.cap > b.cap : a.cpu > b.cpu; });
    const long top = cs.front().cap;
    int t = 0;
    for (const C& c : cs) t += c.cap * 10 >= top * 4 ? 1 : 0;
    std::string s;
    for (const C& c : cs) s += (s.empty() ? "" : ",") + std::to_string(c.cpu);
    *cores = s;
    *threads = std::max(1, t);
    return;
  }
#endif
  cores->clear();
  *threads = std::max(1, std::min<int>(8, int(std::thread::hardware_concurrency())));
}

std::string lang_code(const char* l) {
  if (!l) return {};
  std::string s(l);
  const size_t dash = s.find_first_of("-_");
  if (dash != std::string::npos) s = s.substr(0, dash);
  for (auto& ch : s) ch = char(std::tolower((unsigned char)ch));
  return s;
}

// Linear-phase windowed-sinc resampler to 16 kHz: the kernel of multimodal-server's util.h resample() (Hann window over
// 16 input samples each side, sinc cut at min(1, 16k/rate), normalised by the kernel sum), evaluated exactly at the
// rational positions i * M / L (rate / 16k reduced) from a per-phase table, so the cost is 32 MACs per output sample
// instead of 64 sin/cos calls. Runs on the model's worker thread (mm_asr_submit stays non-blocking).
// Deterministic per device; the table uses libm sin/cos, so it is not bit-identical across libms.
constexpr int kMinRate = 8000, kMaxRate = 192000;
std::vector<float> resample_to_16k(const std::vector<float>& in, int from) {
  const int to = 16000;
  if (from == to || in.empty()) return in;
  auto gcd = [](long a, long b) { while (b) { long t = a % b; a = b; b = t; } return a; };
  const long g = gcd(from, to), L = to / g, M = from / g;  // output i sits at input position i * M / L
  const int half = 16, taps = 2 * half;
  const double cutoff = std::min(1.0, double(to) / double(from));
  std::vector<double> tab((size_t)L * taps);  // tab[p][j]: weight of input c - half + 1 + j at phase p / L
  for (long p = 0; p < L; ++p)
    for (int j = 0; j < taps; ++j) {
      const double t = double(half - 1 - j) + double(p) / double(L);  // x - k
      const double sv = std::abs(t) < 1e-9 ? 1.0 : std::sin(M_PI * t * cutoff) / (M_PI * t * cutoff);
      tab[(size_t)p * taps + j] = sv * (0.5 + 0.5 * std::cos(M_PI * t / half));
    }
  const size_t n = size_t((unsigned long long)in.size() * (unsigned long long)L / (unsigned long long)M);
  std::vector<float> out(n);
  const long len = long(in.size());
  for (size_t i = 0; i < n; ++i) {
    const unsigned long long num = (unsigned long long)i * (unsigned long long)M;
    const long c = long(num / (unsigned long long)L), p = long(num % (unsigned long long)L);
    const double* w = &tab[(size_t)p * taps];
    double acc = 0, wsum = 0;
    for (int j = 0; j < taps; ++j) {
      const long k = c - half + 1 + j;
      if (k < 0 || k >= len) continue;
      acc += in[size_t(k)] * w[j];
      wsum += w[j];
    }
    out[i] = float(wsum != 0 ? acc / wsum : 0);
  }
  return out;
}

// Minimal RIFF/WAVE reader: PCM16 or IEEE float32, mono, 8-192 kHz (resampled to 16 kHz).
Status parse_wav(const uint8_t* p, size_t n, std::vector<float>* out, int* rate_out) {
  auto u32 = [&](size_t o) { return uint32_t(p[o]) | uint32_t(p[o + 1]) << 8 | uint32_t(p[o + 2]) << 16 | uint32_t(p[o + 3]) << 24; };
  auto u16 = [&](size_t o) { return uint16_t(p[o] | p[o + 1] << 8); };
  if (n < 12 || std::memcmp(p, "RIFF", 4) || std::memcmp(p + 8, "WAVE", 4))
    return Status::Error(MM_ERR_UNSUPPORTED_AUDIO_FORMAT, "only WAV (PCM16 / float32, mono, 16 kHz) or raw PCM is accepted by this backend", "audio_format");
  size_t o = 12;
  int fmt = 0, ch = 0, rate = 0, bits = 0;
  const uint8_t* data = nullptr;
  size_t dlen = 0;
  while (o + 8 <= n) {
    const uint32_t len = u32(o + 4);
    const size_t body = o + 8;
    if (body + len > n && std::memcmp(p + o, "data", 4)) break;
    if (!std::memcmp(p + o, "fmt ", 4) && len >= 16) {
      fmt = u16(body); ch = u16(body + 2); rate = int(u32(body + 4)); bits = u16(body + 14);
      if (fmt == 0xFFFE && len >= 26) fmt = u16(body + 24);  // WAVE_FORMAT_EXTENSIBLE: sub-format GUID head
    } else if (!std::memcmp(p + o, "data", 4)) {
      data = p + body;
      dlen = std::min<size_t>(len, n - body);
      break;
    }
    o = body + len + (len & 1);
  }
  if (!data) return Status::Error(MM_ERR_INVALID_AUDIO, "WAV has no data chunk", "audio");
  if (ch != 1) return Status::Error(MM_ERR_INVALID_AUDIO, "WAV must be mono", "audio");
  if (rate < kMinRate || rate > kMaxRate) return Status::Error(MM_ERR_INVALID_AUDIO, "WAV sample rate must be 8-192 kHz", "audio");
  if (fmt == 1 && bits == 16) {
    out->resize(dlen / 2);
    for (size_t i = 0; i < out->size(); ++i) (*out)[i] = float(int16_t(u16(2 * i + (data - p)))) / 32768.f;
  } else if (fmt == 3 && bits == 32) {
    out->resize(dlen / 4);
    std::memcpy(out->data(), data, out->size() * 4);
  } else {
    return Status::Error(MM_ERR_UNSUPPORTED_AUDIO_FORMAT, "WAV must be PCM16 or float32", "audio_format");
  }
  *rate_out = rate;
  return Status::Ok();
}

struct Job {
  uint64_t id = 0;
  std::vector<float> pcm;
  int32_t input = MM_AUDIO_IN_PCM_S16;
  int32_t rate = 16000;      // rate of `pcm` until the worker resamples it to 16 kHz
  std::vector<uint8_t> raw;  // streaming input bytes until finalize (or an encoded container)
  std::string lang, decoder = "ctc";
  int32_t timestamps = MM_TIMESTAMPS_NONE;
  bool metrics = false;
  int64_t deadline_ns = 0;
  int64_t submitted_ns = 0;
  std::atomic<bool> cancelled{false};
  bool closed = false;
  // partial hypotheses (streaming input, partial_ms > 0)
  bool partial = false;           // this job re-transcribes an open stream's audio so far
  std::weak_ptr<Job> stream;      // the open stream of a partial job
  std::weak_ptr<Job> partial_job; // stream: its queued or running partial (cancelled at finalize / cancel)
  bool partial_pending = false;   // stream: one partial job queued or running
  size_t partial_bytes = 0;       // stream: raw bytes covered by the last partial
  std::vector<std::string> prev_words, emitted_words;  // stream: last partial's words, words already sent as deltas
};

// Asr: NativeAsr (backend vcn-arm64) or indic_ggml::GgmlAsr (backend ggml); both expose the same surface.
template <class Asr>
class PhoneInstance final : public ModelInstance {
 public:
  PhoneInstance(const LoadContext& ctx, indic_phone::NativeConfig cfg, const char* backend)
      : sink_(ctx.sink), cfg_(std::move(cfg)), backend_(backend) {
    lane_ = ctx.lane;
    mode_ = ctx.mode;
    if (ctx.desc && ctx.desc->revision) revision_ = ctx.desc->revision;
    if (ctx.desc && ctx.desc->sha256) sha_ = ctx.desc->sha256;
    if (ctx.lane_entry) evidence_ = ctx.lane_entry->evidence;
  }
  ~PhoneInstance() override { shutdown(); }

  // Starts the worker and waits for it to load the weights.
  Status start() {
    std::promise<Status> loaded;
    auto fut = loaded.get_future();
    worker_ = std::thread([this, &loaded] {
      try {
        asr_ = std::make_unique<Asr>(cfg_);
        langs_ = asr_->languages();
        loaded.set_value(Status::Ok());
      } catch (const NativeError& e) {
        loaded.set_value(Status::Error(MM_ERR_MODEL_NOT_FOUND, std::string("indic-conformer pack: ") + e.what(), "pack"));
        return;
      } catch (const std::exception& e) {
        loaded.set_value(Status::Error(MM_ERR_INTERNAL, std::string("indic-conformer load: ") + e.what()));
        return;
      }
      loop();
    });
    Status s = fut.get();
    if (!s.ok()) {
      worker_.join();
      return s;
    }
    return s;
  }

  void info(mm_model_info* out) const override {
    out->task = MM_TASK_ASR;
    out->caps = MM_CAP_ASR | MM_CAP_AUDIO_STREAM_IN | MM_CAP_SEGMENT_TIMESTAMPS | MM_CAP_WORD_TIMESTAMPS |
                MM_CAP_BATCH_INVARIANT;
    out->sample_rate = 16000;
    // Decoded in one pass, long recordings lose most of their words, so the server cuts them at quiet moments.
    out->max_audio_s = std::min(25, int(kMaxSamples / 16000));
    out->precision_tier = MM_TIER_X;
    std::snprintf(out->name, sizeof out->name, "%s", "indic-conformer");
    std::snprintf(out->revision, sizeof out->revision, "%s", revision_.c_str());
    std::snprintf(out->sha256, sizeof out->sha256, "%s", sha_.c_str());
    std::snprintf(out->backend, sizeof out->backend, "%s", backend_.c_str());
    std::snprintf(out->lane, sizeof out->lane, "%s", lane_.c_str());
    std::snprintf(out->mode, sizeof out->mode, "%s", mode_.c_str());
    std::snprintf(out->evidence, sizeof out->evidence, "%s", evidence_.c_str());
    out->device_bytes = asr_ ? asr_->device_bytes() : 0;
    out->host_bytes = asr_ ? asr_->weight_bytes() : 0;
  }

  std::string stats_json() const override {
    std::lock_guard<std::mutex> lk(mu_);
    std::string langs;
    for (auto& l : langs_) langs += (langs.empty() ? "\"" : ",\"") + l + "\"";
    std::string cpus;
    if (asr_)
      for (int c : asr_->cpus()) cpus += (cpus.empty() ? "" : ",") + std::to_string(c);
    return "{\"backend\":\"" + backend_ + "\",\"threads\":" + std::to_string(asr_ ? asr_->threads() : 0) + ",\"cpus\":[" + cpus +
           "],\"gemm\":\"" + std::string(asr_ ? asr_->kernel() : "") + "\",\"languages\":[" + langs +
           "],\"queued\":" + std::to_string(queue_.size()) + ",\"completed\":" + std::to_string(completed_) + "}";
  }

  Status asr_submit(const RequestHandle& h, const mm_asr_params& p) override {
    std::shared_ptr<Job> job;
    Status s = make_job(h, p, &job);
    if (!s.ok()) return s;
    if (p.input == MM_AUDIO_IN_ENCODED) {
      s = parse_wav(static_cast<const uint8_t*>(p.audio), p.audio_len, &job->pcm, &job->rate);
    } else {
      s = to_float(static_cast<const uint8_t*>(p.audio), p.audio_len, p.input, &job->pcm);
    }
    if (!s.ok()) return s;
    if ((unsigned long long)job->pcm.size() * 16000ull > (unsigned long long)kMaxSamples * (unsigned long long)job->rate)
      return Status::Error(MM_ERR_AUDIO_TOO_LONG, "audio longer than the offline limit of this backend", "audio");
    job->closed = true;
    return enqueue(job, true);
  }

  Status asr_stream_open(const RequestHandle& h, const mm_asr_params& p) override {
    std::shared_ptr<Job> job;
    Status s = make_job(h, p, &job);
    if (!s.ok()) return s;
    if (p.input == MM_AUDIO_IN_ENCODED) return Status::Error(MM_ERR_UNSUPPORTED, "streaming input must be raw PCM", "input");
    return enqueue(job, false);
  }

  Status asr_stream_feed(uint64_t id, const void* audio, size_t len) override {
    std::lock_guard<std::mutex> lk(mu_);
    auto it = open_.find(id);
    if (it == open_.end()) return Status::Error(MM_ERR_INVALID_HANDLE, "unknown stream");
    if (it->second->closed) return Status::Error(MM_ERR_INPUT_ALREADY_CLOSED, "stream already finalized", "audio");
    if (!audio && len) return Status::Error(MM_ERR_INVALID_ARGUMENT, "audio is NULL", "audio");
    const size_t bps = it->second->input == MM_AUDIO_IN_PCM_F32 ? 4 : 2;
    if ((unsigned long long)((it->second->raw.size() + len) / bps) * 16000ull >
        (unsigned long long)kMaxSamples * (unsigned long long)it->second->rate)
      return Status::Error(MM_ERR_AUDIO_TOO_LONG, "audio longer than the offline limit of this backend", "audio");
    const uint8_t* b = static_cast<const uint8_t*>(audio);
    Job& st = *it->second;
    st.raw.insert(st.raw.end(), b, b + len);
    if (cfg_.partial_ms > 0 && !st.partial_pending &&
        (unsigned long long)(st.raw.size() - st.partial_bytes) / bps * 1000ull >= (unsigned long long)cfg_.partial_ms * st.rate) {
      auto pj = std::make_shared<Job>();
      pj->id = st.id;
      pj->input = st.input;
      pj->rate = st.rate;
      pj->lang = st.lang;
      pj->decoder = st.decoder;
      pj->partial = pj->closed = true;
      pj->stream = it->second;
      pj->submitted_ns = mono_ns();
      if (to_float(st.raw.data(), st.raw.size() / bps * bps, st.input, &pj->pcm).ok()) {
        st.partial_pending = true;
        st.partial_job = pj;
        st.partial_bytes = st.raw.size();
        queue_.push_back(std::move(pj));
        cv_.notify_one();
      }
    }
    return Status::Ok();
  }

  Status asr_stream_finalize(uint64_t id) override {
    std::shared_ptr<Job> job;
    {
      std::lock_guard<std::mutex> lk(mu_);
      auto it = open_.find(id);
      if (it == open_.end()) return Status::Error(MM_ERR_INVALID_HANDLE, "unknown stream");
      if (it->second->closed) return Status::Error(MM_ERR_INPUT_ALREADY_CLOSED, "stream already finalized");
      job = it->second;
      open_.erase(it);
      if (auto pj = job->partial_job.lock()) pj->cancelled = true;  // the final transcription supersedes it
      Status s = to_float(job->raw.data(), job->raw.size(), job->input, &job->pcm);
      std::vector<uint8_t>().swap(job->raw);
      if (!s.ok()) {
        job->closed = true;
        sink_->publish(job->id, done_event(s.code, s.message, s.param));
        return Status::Ok();
      }
      job->closed = true;
      queue_.push_back(job);
    }
    cv_.notify_one();
    return Status::Ok();
  }

  Status cancel(uint64_t id, int32_t) override {
    std::shared_ptr<Job> job;
    {
      std::lock_guard<std::mutex> lk(mu_);
      auto it = open_.find(id);
      if (it != open_.end()) {  // an open stream: finish it now (it is not queued)
        job = it->second;
        job->cancelled = true;  // under mu_: a partial of this stream checks it under mu_ before publishing
        if (auto pj = job->partial_job.lock()) pj->cancelled = true;
        open_.erase(it);
      } else {
        for (auto& q : queue_)
          if (q->id == id) q->cancelled = true;
        if (running_ && running_->id == id) running_->cancelled = true;
        return Status::Ok();
      }
    }
    job->cancelled = true;
    sink_->publish(job->id, done_event(MM_ERR_CANCELLED, "cancelled"));
    return Status::Ok();
  }

  void shutdown() override {
    std::vector<std::shared_ptr<Job>> streams;
    {
      std::lock_guard<std::mutex> lk(mu_);
      if (stop_) return;
      stop_ = true;
      for (auto& q : queue_) q->cancelled = true;
      if (running_) running_->cancelled = true;
      for (auto& kv : open_) streams.push_back(kv.second);
      open_.clear();
    }
    cv_.notify_all();
    for (auto& j : streams) sink_->publish(j->id, done_event(MM_ERR_CANCELLED, "shutdown"));
    if (worker_.joinable()) worker_.join();
  }

 private:
  static constexpr size_t kMaxSamples = size_t(160) * 8 * Asr::kMaxFrames;

  Status make_job(const RequestHandle& h, const mm_asr_params& p, std::shared_ptr<Job>* out) {
    if (p.task != MM_ASR_TRANSCRIBE) return Status::Error(MM_ERR_UNSUPPORTED, "indic-conformer only transcribes", "task");
    if (p.beam_size > 1) return Status::Error(MM_ERR_UNSUPPORTED, "greedy decoding only (beam_size 0 or 1)", "beam_size");
    if (p.temperature != 0.0) return Status::Error(MM_ERR_UNSUPPORTED, "deterministic decoding only (temperature 0)", "temperature");
    if (p.input != MM_AUDIO_IN_ENCODED && p.input != MM_AUDIO_IN_PCM_F32 && p.input != MM_AUDIO_IN_PCM_S16)
      return Status::Error(MM_ERR_INVALID_ARGUMENT, "unknown input kind", "input");
    if (p.input != MM_AUDIO_IN_ENCODED && (p.sample_rate < kMinRate || p.sample_rate > kMaxRate))
      return Status::Error(MM_ERR_INVALID_AUDIO, "PCM sample_rate must be 8000-192000 Hz (mono; resampled to 16 kHz)", "sample_rate");
    if (p.input == MM_AUDIO_IN_ENCODED && p.audio_format && std::strcmp(p.audio_format, "wav") != 0)
      return Status::Error(MM_ERR_UNSUPPORTED_AUDIO_FORMAT, "only wav containers are decoded by this backend", "audio_format");
    auto job = std::make_shared<Job>();
    job->id = h.id;
    job->input = p.input;
    job->rate = p.input == MM_AUDIO_IN_ENCODED ? 16000 : p.sample_rate;
    job->lang = lang_code(p.language);
    if (job->lang.empty()) return Status::Error(MM_ERR_INVALID_LANGUAGE, "language is required (e.g. \"hi\")", "language");
    if (!(Asr::kDetectsLanguage && job->lang == "auto") && std::find(langs_.begin(), langs_.end(), job->lang) == langs_.end())
      return Status::Error(MM_ERR_INVALID_LANGUAGE, "language '" + job->lang + "' is not served by this pack", "language");
    if (p.control_json && *p.control_json) {
      vc::json::Value v;
      std::string err;
      if (!vc::json::parse(p.control_json, &v, &err) || !v.is_object())
        return Status::Error(MM_ERR_INVALID_REQUEST, "control_json: " + (err.empty() ? std::string("not an object") : err), "control_json");
      for (const auto& m : v.obj) {
        if (m.first == "decoder" && m.second.is_string()) {
          job->decoder = m.second.str;
        } else {
          return Status::Error(MM_ERR_INVALID_REQUEST, "control_json: unknown key '" + m.first + "'", "control_json");
        }
      }
      if (job->decoder != "ctc" && job->decoder != "rnnt")
        return Status::Error(MM_ERR_INVALID_REQUEST, "decoder must be \"ctc\" or \"rnnt\"", "control_json");
      if (job->decoder == "rnnt" && !asr_->has_rnnt(job->lang))
        return Status::Error(MM_ERR_UNSUPPORTED, "decoder \"rnnt\" is not available in this pack/backend", "control_json");
    }
    job->timestamps = p.timestamps;
    job->metrics = (p.flags & MM_REQ_METRICS) != 0;
    job->deadline_ns = p.deadline_ns;
    job->submitted_ns = mono_ns();
    *out = job;
    return Status::Ok();
  }

  static Status to_float(const uint8_t* b, size_t len, int32_t input, std::vector<float>* out) {
    if (input == MM_AUDIO_IN_PCM_F32) {
      if (len % 4) return Status::Error(MM_ERR_INVALID_AUDIO, "PCM f32 length is not a multiple of 4", "audio");
      out->resize(len / 4);
      if (len) std::memcpy(out->data(), b, len);
    } else {
      if (len % 2) return Status::Error(MM_ERR_INVALID_AUDIO, "PCM s16 length is odd", "audio");
      out->resize(len / 2);
      for (size_t i = 0; i < out->size(); ++i) {
        int16_t s;
        std::memcpy(&s, b + 2 * i, 2);
        (*out)[i] = float(s) / 32768.f;  // exact; the vendor worker's waveform
      }
    }
    return Status::Ok();
  }

  Status enqueue(const std::shared_ptr<Job>& job, bool closed) {
    {
      std::lock_guard<std::mutex> lk(mu_);
      if (stop_) return Status::Error(MM_ERR_CANCELLED, "model is shutting down");
      if (closed) queue_.push_back(job);
      else open_[job->id] = job;
    }
    if (closed) cv_.notify_one();
    return Status::Ok();
  }

  void loop() {
    while (true) {
      std::shared_ptr<Job> job;
      {
        std::unique_lock<std::mutex> lk(mu_);
        cv_.wait(lk, [&] { return stop_ || !queue_.empty(); });
        if (queue_.empty()) break;  // stop_ and drained
        job = queue_.front();
        queue_.pop_front();
        running_ = job;
      }
      run(*job);
      {
        std::lock_guard<std::mutex> lk(mu_);
        running_.reset();
        ++completed_;
      }
    }
    asr_.reset();  // frees the weights on the worker (the pool's owner thread)
  }

  // Decoded in one pass, a long recording loses most of its words. A caller that hands over more than the model reports
  // as its limit (the server does not, a program on the C ABI can) gets it cut at quiet moments, as the server does.
  indic_phone::TranscribeResult decode(const std::vector<float>& pcm, const indic_phone::TranscribeOptions& o) {
    constexpr size_t kPart = 25 * 16000;
    if (pcm.size() <= kPart) return asr_->transcribe_f32(pcm.data(), pcm.size(), o);
    indic_phone::TranscribeResult all;
    for (const auto& [begin, end] : vc::split_audio(pcm, kPart, 10 * 16000)) {
      auto r = asr_->transcribe_f32(pcm.data() + begin, end - begin, o);
      (all.text += vc::joint(all.text, r.text)) += r.text;
      // A part begins a new word, so that the word list matches the joined text (\xE2\x96\x81 marks one).
      if (!r.tokens.empty() && r.tokens.front().piece.find("\xE2\x96\x81") == std::string::npos)
        r.tokens.front().piece.insert(0, "\xE2\x96\x81");
      const int64_t offset = int64_t(begin) / 1280;  // of the part, in 80 ms encoder frames
      for (auto& t : r.tokens) all.tokens.push_back({std::move(t.piece), t.f0 + offset, t.f1 + offset});
      all.frontend_ms += r.frontend_ms;
      all.encoder_ms += r.encoder_ms;
      all.decode_ms += r.decode_ms;
      all.total_ms += r.total_ms;
      all.frames += r.frames;
      all.enc_hash ^= r.enc_hash;
      if (all.language.empty()) all.language = std::move(r.language);
    }
    return all;
  }

  // Partial hypothesis of an open (or just finalized) stream. Local agreement: a word is sent (transcript event with
  // is_final = 0, append-only delta text) once two consecutive partials agree on it and on every unsent word before it.
  // shortcut: each partial re-transcribes the whole buffer (no cache-aware streaming encoder); bounded by the offline
  // limit and by one pending partial per stream.
  void run_partial(Job& j) {
    std::shared_ptr<Job> st = j.stream.lock();
    if (st && !st->cancelled && !j.cancelled) {
      if (j.rate != 16000) {
        j.pcm = resample_to_16k(j.pcm, j.rate);
        j.rate = 16000;
      }
      indic_phone::TranscribeOptions o;
      o.lang = j.lang;
      o.decoder = j.decoder;
      o.cancel = &j.cancelled;
      std::vector<std::string> words;
      bool ok = true;
      try {
        const std::string hyp = decode(j.pcm, o).text;
        for (size_t a = 0, b; a < hyp.size(); a = b + 1) {
          b = hyp.find(' ', a);
          if (b == std::string::npos) b = hyp.size();
          if (b > a) words.push_back(hyp.substr(a, b - a));
        }
      } catch (const std::exception&) {
        ok = false;  // e.g. too short so far: the next partial or the final covers it
      }
      std::lock_guard<std::mutex> lk(mu_);
      if (ok && !st->cancelled && !j.cancelled) {
        // Agreement is checked from the first unsent word on: deltas are append-only, so a later revision of an already
        // sent word (the utterance-level feature normalisation shifts as audio arrives) is left to the final text.
        const size_t sent = st->emitted_words.size();
        size_t agree = sent;
        while (agree < words.size() && agree < st->prev_words.size() && words[agree] == st->prev_words[agree]) ++agree;
        if (agree > sent) {
          EventRecord t;
          t.kind = MM_EVENT_TRANSCRIPT;
          t.is_final = 0;
          t.segment_index = 0;
          for (size_t w = sent; w < agree; ++w) t.text += (w ? " " : "") + words[w];
          t.t0_ms = 0;
          t.t1_ms = int64_t(j.pcm.size()) * 1000 / 16000;
          st->emitted_words.insert(st->emitted_words.end(), words.begin() + sent, words.begin() + agree);
          sink_->publish(j.id, std::move(t));
        }
        st->prev_words = std::move(words);
      }
    }
    if (st) {
      std::lock_guard<std::mutex> lk(mu_);
      st->partial_pending = false;
    }
  }

  void run(Job& j) {
    if (j.partial) return run_partial(j);
    if (j.cancelled) {
      sink_->publish(j.id, done_event(MM_ERR_CANCELLED, "cancelled"));
      return;
    }
    if (j.deadline_ns > 0 && mono_ns() > j.deadline_ns) {
      sink_->publish(j.id, done_event(MM_ERR_DEADLINE_EXCEEDED, "deadline exceeded before start"));
      return;
    }
    if (j.rate != 16000) {  // in-process resampling (multimodal.h: PCM inputs are resampled to the model rate)
      j.pcm = resample_to_16k(j.pcm, j.rate);
      j.rate = 16000;
    }
    indic_phone::TranscribeOptions o;
    o.lang = j.lang;
    o.decoder = j.decoder;
    o.cancel = &j.cancelled;
    o.tokens = j.timestamps == MM_TIMESTAMPS_WORD;
    const int64_t t0 = mono_ns();
    indic_phone::TranscribeResult r;
    try {
      r = decode(j.pcm, o);
    } catch (const NativeError& e) {
      int32_t code = MM_ERR_TRANSCRIPTION_FAILED;
      std::string param;
      switch (e.code) {
        case NativeError::kCancelled: code = MM_ERR_CANCELLED; break;
        case NativeError::kAudioTooLong: code = MM_ERR_AUDIO_TOO_LONG; param = "audio"; break;
        case NativeError::kAudioTooShort: code = MM_ERR_INVALID_AUDIO_DURATION; param = "audio"; break;
        case NativeError::kLanguage: code = MM_ERR_INVALID_LANGUAGE; param = "language"; break;
        case NativeError::kDecoder: code = MM_ERR_UNSUPPORTED; param = "control_json"; break;
        case NativeError::kPack: code = MM_ERR_TRANSCRIPTION_FAILED; break;
      }
      sink_->publish(j.id, done_event(code, e.what(), param));
      return;
    } catch (const std::exception& e) {
      sink_->publish(j.id, done_event(MM_ERR_TRANSCRIPTION_FAILED, e.what()));
      return;
    }
    const int64_t t1 = mono_ns();
    const int64_t dur_ms = int64_t(j.pcm.size()) * 1000 / 16000;
    EventRecord t;
    t.kind = MM_EVENT_TRANSCRIPT;
    t.is_final = 1;
    t.segment_index = 0;
    t.text = r.text;
    // Shared indic-conformer contract: one final segment [0, duration],
    // fields_json with language / decoder / encoder_frames / effective_batch_requests (+ words with WORD timestamps).
    t.t0_ms = 0;
    t.t1_ms = dur_ms;
    t.fields_json = "{\"language\":\"" + (r.language.empty() ? j.lang : r.language) + "\",\"decoder\":\"" + j.decoder + "\",\"encoder_frames\":" +
                    std::to_string(r.frames) + ",\"effective_batch_requests\":1";
    if (j.timestamps == MM_TIMESTAMPS_WORD) t.fields_json += "," + words_json(r).substr(1);
    else t.fields_json += "}";
    sink_->publish(j.id, std::move(t));
    if (j.metrics) {
      EventRecord m;
      m.kind = MM_EVENT_METRICS;
      m.name = "indic-conformer";
      char buf[512];
      std::snprintf(buf, sizeof buf,
                    "{\"backend\":\"%s\",\"language\":\"%s\",\"decoder\":\"%s\",\"audio_ms\":%lld,\"queue_ms\":%.3f,"
                    "\"compute_ms\":%.3f,\"frontend_ms\":%.3f,\"encoder_ms\":%.3f,\"decode_ms\":%.3f,\"frames\":%lld,"
                    "\"enc_hash\":\"%016llx\"}",
                    backend_.c_str(), (r.language.empty() ? j.lang : r.language).c_str(), j.decoder.c_str(), (long long)dur_ms, (t0 - j.submitted_ns) / 1e6, (t1 - t0) / 1e6,
                    r.frontend_ms, r.encoder_ms, r.decode_ms, (long long)r.frames, (unsigned long long)r.enc_hash);
      m.fields_json = buf;
      if (cfg_.profile) {  // cumulative stage timers of this model instance (lab option "profile": true)
        m.fields_json.pop_back();
        m.fields_json += ",\"profile_ms\":" + asr_->profile_json() + "}";
      }
      sink_->publish(j.id, std::move(m));
    }
    sink_->publish(j.id, done_event(MM_OK));
  }

  // {"words":[{"word":..,"start":s,"end":s},...]} from the CTC token spans, grouped at U+2581 as the vendor's
  // compute_timestamps('w'); 80 ms per encoder frame.
  static std::string words_json(const indic_phone::TranscribeResult& r) {
    static const std::string kSp = "\xE2\x96\x81";
    std::string out = "{\"words\":[";
    std::string word;
    int64_t w0 = 0, w1 = 0;
    bool first = true, have = false;
    auto flush = [&] {
      if (!have || word.empty()) return;
      out += (first ? "" : ",") + std::string("{\"word\":") + vc::json::quote(word) + ",\"start\":" +
             std::to_string(double(w0) * 0.08) + ",\"end\":" + std::to_string(double(w1) * 0.08) + "}";
      first = false;
    };
    for (const auto& tk : r.tokens) {
      const size_t sp = tk.piece.find(kSp);
      if (sp != std::string::npos) {
        flush();
        word = tk.piece;
        word.erase(sp, 3);
        w0 = tk.f0;
        have = true;
      } else {
        if (!have) { w0 = tk.f0; have = true; }
        word += tk.piece;
      }
      w1 = tk.f1;
    }
    flush();
    return out + "]}";
  }

  EventSink* sink_;
  indic_phone::NativeConfig cfg_;
  std::string backend_;
  std::string lane_, mode_, revision_, sha_, evidence_;
  std::unique_ptr<Asr> asr_;
  std::vector<std::string> langs_;
  mutable std::mutex mu_;
  std::condition_variable cv_;
  std::deque<std::shared_ptr<Job>> queue_;
  std::map<uint64_t, std::shared_ptr<Job>> open_;
  std::shared_ptr<Job> running_;
  uint64_t completed_ = 0;
  bool stop_ = false;
  std::thread worker_;
};


template <class Asr>
Status load_impl(const LoadContext& ctx, std::unique_ptr<ModelInstance>* out, const char* backend, bool ggml) {
  if (!ctx.desc || !ctx.desc->pack || !*ctx.desc->pack)
    return Status::Error(MM_ERR_INVALID_ARGUMENT, "indic-conformer needs a pack directory (mm_model_desc.pack)", "pack");
  indic_phone::NativeConfig cfg;
  cfg.assets = ctx.desc->pack;
  // Integrity: vc_pack/manifest.json lists every pack file with its size and SHA-256 (tools/make_phone_pack.py;
  // tools/verify_pack.py checks the files). desc.sha256 pins the manifest itself; desc.revision must match the
  // manifest's upstream revision when given.
  {
    const std::string man = cfg.assets + "/vc_pack/manifest.json";
    std::string hex;
    const bool have = indic_phone::Sha256::file_hex(man, &hex);
    if (ctx.desc->sha256 && *ctx.desc->sha256) {
      if (!have) return Status::Error(MM_ERR_INTEGRITY, "pack has no vc_pack/manifest.json to check", "sha256");
      if (hex != ctx.desc->sha256) return Status::Error(MM_ERR_INTEGRITY, "pack manifest SHA-256 mismatch: " + hex, "sha256");
    }
    if (ctx.desc->revision && *ctx.desc->revision) {
      std::ifstream in(man);
      std::string text((std::istreambuf_iterator<char>(in)), std::istreambuf_iterator<char>());
      vc::json::Value v;
      std::string err;
      if (!have || !vc::json::parse(text, &v, &err) || v.string_or("revision", "") != ctx.desc->revision)
        return Status::Error(MM_ERR_INTEGRITY, "pack revision does not match the request", "revision");
    }
  }
  auto_cores(&cfg.cores, &cfg.threads);
  cfg.device_kind = ctx.device_kind;
  cfg.device = ctx.device;
  // lanes.json backend options first, then the request's options (the request wins)
  for (const std::string* js : {ctx.lane_entry ? &ctx.lane_entry->options_json : nullptr, &ctx.options_json}) {
    if (!js || js->empty()) continue;
    vc::json::Value v;
    std::string err;
    if (!vc::json::parse(*js, &v, &err) || !v.is_object())
      return Status::Error(MM_ERR_INVALID_ARGUMENT, "options_json: " + (err.empty() ? std::string("not an object") : err), "options_json");
    for (const auto& m : v.obj) {
      const auto& k = m.first;
      if (k == "threads" && m.second.is_number()) cfg.threads = std::max(1, int(m.second.num));
      else if (k == "cores" && m.second.is_string()) cfg.cores = m.second.str;
      else if (k == "spin_us" && m.second.is_number()) cfg.spin_us = std::max(0, int(m.second.num));
      else if (k == "gemm" && m.second.is_number()) cfg.gemm = int(m.second.num);
#if defined(__ANDROID__)
      else if (k == "position_cache_frames" && m.second.is_number() && m.second.num >= 0 &&
               m.second.num <= NativeAsr::kMaxFrames && m.second.num == int(m.second.num))
        cfg.position_cache_frames = int(m.second.num);
#endif
      else if (k == "language" && m.second.is_string()) cfg.lang = lang_code(m.second.str.c_str());
      else if (k == "profile" && m.second.is_bool()) cfg.profile = m.second.b;
      else if (ggml && k == "gguf" && m.second.is_string() && m.second.str.find('/') == std::string::npos) cfg.gguf = m.second.str;
      else if (ggml && k == "position_frames" && m.second.is_number() && m.second.num >= 0 && m.second.num <= 4096)
        cfg.position_frames = int(m.second.num);
      else if (ggml && k == "blas" && m.second.is_bool()) cfg.blas = m.second.b;
      else if (ggml && k == "house_gemm" && m.second.is_bool()) cfg.house_gemm = m.second.b;
      else if (ggml && k == "fuse_linears" && m.second.is_bool()) cfg.fuse_linears = m.second.b;
      else if (ggml && k == "flash_attn" && m.second.is_bool()) cfg.flash_attn = m.second.b;
      else if (ggml && k == "weights" && m.second.is_string() && (m.second.str == "f32" || m.second.str == "f16"))
        cfg.f16_weights = m.second.str == "f16";
      else if (k == "partial_ms" && m.second.is_number() && m.second.num >= 0 && m.second.num <= 60000)
        cfg.partial_ms = int(m.second.num);
      else return Status::Error(MM_ERR_INVALID_ARGUMENT, "options_json: unknown or mistyped key '" + k + "'", "options_json");
    }
  }
  auto inst = std::make_unique<PhoneInstance<Asr>>(ctx, cfg, backend);
  Status s = inst->start();
  if (!s.ok()) return s;
  *out = std::move(inst);
  return Status::Ok();
}

}  // namespace

Status load_phone(const LoadContext& ctx, std::unique_ptr<ModelInstance>* out) {
  return load_impl<NativeAsr>(ctx, out, "vcn-arm64", false);
}
#if defined(MM_INDIC_HAS_GGML)
Status load_ggml(const LoadContext& ctx, std::unique_ptr<ModelInstance>* out) {
  return load_impl<indic_ggml::GgmlAsr>(ctx, out, "ggml", true);
}
#endif

}  // namespace vc::indic

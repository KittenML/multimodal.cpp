// Multimodal.cpp model plugin "zonos3": Zyphra's ZONOS3-Mini text to speech (Apache-2.0) on the shared ggml, on the
// CPU, CUDA, ROCm or Metal. desc.pack is the backbone GGUF of tools/convert_zonos3_gguf.py; options_json:
//   {"codec": "zonos3-codec-f16.gguf", "speaker": "zonos3-speaker.gguf" (both default to the files beside the pack),
//    "batch": streams decoded together (default 64 on a GPU, 8 on the CPU), "context": rows per stream (default 4096),
//    "threads": CPU threads}
// Requests: voice (a built-in speaker embedding; none = no speaker row), control_json
// {"reference_audio_b64": WAV} to speak like a clip, seed, temperature, top_k, top_p, min_p, repetition_penalty,
// max_new_tokens. Text is not normalized: line breaks collapse, everything else is read as written.
// One worker thread owns the device: it admits requests into free slots, steps every active stream's backbone in one
// batch, samples each row and decodes its audio as it arrives (chunks of 1, 2, 4, 8, then 15 frames).
#include <algorithm>
#include <atomic>
#include <bitset>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <cstring>
#include <deque>
#include <exception>
#include <fstream>
#include <mutex>
#include <numeric>
#include <random>
#include <thread>
#include <unordered_map>

#include "../cohere_asr/cpu_backend.h"
#include "../nemotron_asr/host.h"
#include "limit.h"
#include "model.h"
#include "vc/audio.h"
#include "vc/platform/thread_pool.h"
#include "../../core/src/registry/json_lite.h"
#include "vc/model.h"
#include "vc/registry.h"

namespace mm_zonos3 {
namespace {

using vc::Status;
using Row = std::array<int32_t, kColumns>;
using Codes = std::array<int32_t, kCodebooks>;

constexpr int kSilenceRows = 3;  // the publisher's default silence prefill (0.2 s), never emitted
constexpr int kDefaultFrames = 2000;
constexpr int kMaxContext = 32768;
constexpr int kEosRows = kCodebooks + 1;
constexpr int kRepetitionCodebooks = 6, kRepetitionWindow = 96;
constexpr int kMaxChunk = 15;
constexpr uint32_t kCaps = MM_CAP_TTS | MM_CAP_STREAM_AUDIO_OUT | MM_CAP_TTS_REFERENCE_AUDIO;

// RIFF/WAVE header of mono 16-bit PCM at 44.1 kHz; 0xFFFFFFFF bytes for a stream of unknown length.
std::array<uint8_t, 44> wav_header(uint32_t bytes) {
  std::array<uint8_t, 44> h{};
  const auto put = [&h](size_t at, uint32_t v, int n) {
    for (int i = 0; i < n; ++i) h[at + static_cast<size_t>(i)] = static_cast<uint8_t>(v >> (8 * i));
  };
  std::memcpy(h.data(), "RIFF", 4);
  put(4, bytes == 0xFFFFFFFFu ? bytes : bytes + 36, 4);
  std::memcpy(h.data() + 8, "WAVEfmt ", 8);
  put(16, 16, 4);
  put(20, 1, 2);
  put(22, 1, 2);
  put(24, kSampleRate, 4);
  put(28, kSampleRate * 2, 4);
  put(32, 2, 2);
  put(34, 16, 2);
  std::memcpy(h.data() + 36, "data", 4);
  put(40, bytes, 4);
  return h;
}

int64_t now_ns() {
  return std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now().time_since_epoch())
      .count();
}

struct Job {
  uint64_t id = 0;
  std::string text;
  std::vector<float> speaker;    // 192 values, or empty
  std::vector<float> reference;  // 16 kHz PCM to encode into speaker
  int format = MM_FORMAT_PCM;
  bool streaming = true, metrics = false;
  uint64_t seed = 0;
  float temperature = 0.75f, top_p = 0.69f, min_p = 0.0f, repetition = 2.4f;
  int top_k = 80;
  int max_tokens = kDefaultFrames;
  int64_t deadline_ns = 0, submitted_ns = 0;
  std::atomic<int> cancelled{0};
};

// One request being generated. Rows are delayed: codebook j of frame f is in row f + j of `rows`, which starts with
// the silence prefill.
struct Stream {
  std::shared_ptr<Job> job;
  std::shared_ptr<CodecStream> codec;
  std::mt19937_64 rng;
  std::vector<Codes> rows;
  Row last{};                        // the row the backbone reads next
  int remaining = 0, room = 0, countdown = -1;  // room: rows the context had left for speech
  int eos_row = -1;                  // generated row of the aligned end of speech
  int eos = -1;                      // the end of speech as a frame of `rows`
  int decoded = 0;                   // frames the codec has decoded, the silence prefill included
  int64_t drop = 0;                  // samples of the silence prefill still to discard
  int64_t sent = 0;
  int chunks = 0, text_tokens = 0;
  std::vector<float> held;           // audio of a buffered request
  int64_t first_audio_ns = 0;
  bool finished = false;

  int generated() const { return static_cast<int>(rows.size()) - kSilenceRows; }
};

// The CPU threads a request uses when none are asked for. ggml's threads meet at a barrier after every op, so one
// slow core holds up all of them: an ARM chip with 10 fast and 10 slow cores took 2.8 times as long with 20 threads as
// with 10. shortcut: fast cores are told apart by Linux's cpu_capacity; elsewhere it is one thread per physical core.
int default_threads() {
  std::vector<long> capacity;
  for (long value = 0;; capacity.push_back(value)) {
    std::ifstream file("/sys/devices/system/cpu/cpu" + std::to_string(capacity.size()) + "/cpu_capacity");
    if (!(file >> value)) break;
  }
  const int cores = mm_nemotron::default_threads();
  if (capacity.empty()) return cores;
  const long top = *std::max_element(capacity.begin(), capacity.end());
  const auto fast = std::count_if(capacity.begin(), capacity.end(), [top](long value) { return value * 5 >= top * 4; });
  return std::clamp(static_cast<int>(fast), 1, cores);
}

// One codebook of the publisher's sampler (zonos3.tts.sampler): the pad is never drawn, then temperature, top-k (ties
// kept), softmax, top-p and min-p. `l` holds kVocab logits, repeated codes already penalised; it is written to.
int32_t draw(float* l, const Job& job, std::mt19937_64& rng) {
  l[kAudioPad] = -std::numeric_limits<float>::infinity();
  const auto best = static_cast<int32_t>(std::max_element(l, l + kVocab) - l);
  if (job.temperature <= 1e-6f) return best;
  // the k-th largest logit, through a min-heap of the k largest: nearly every other logit costs one comparison
  const int k = job.top_k < 1 ? kCodes : std::min(job.top_k, kVocab - 1);
  std::array<float, kVocab> heap;
  const auto end = std::copy_n(l, k, heap.begin());
  std::make_heap(heap.begin(), end, std::greater<float>());
  for (int i = k; i < kVocab; ++i)
    if (l[i] > heap[0]) {
      std::pop_heap(heap.begin(), end, std::greater<float>());
      end[-1] = l[i];
      std::push_heap(heap.begin(), end, std::greater<float>());
    }
  std::vector<std::pair<float, int32_t>> kept;
  for (int i = 0; i < kVocab; ++i)
    if (l[i] >= heap[0] && std::isfinite(l[i])) kept.emplace_back(l[i] / job.temperature, i);
  if (kept.empty()) return best;
  std::stable_sort(kept.begin(), kept.end(), [](const auto& a, const auto& b) { return a.first > b.first; });
  std::vector<double> p(kept.size());
  double total = 0;
  for (size_t i = 0; i < kept.size(); ++i) total += p[i] = std::exp(static_cast<double>(kept[i].first - kept[0].first));
  size_t count = p.size();
  if (job.top_p > 0 && job.top_p < 1) {  // keep while the mass before a token is at most top_p
    double before = 0;
    for (count = 0; count < p.size() && before <= job.top_p * total; ++count) before += p[count];
  }
  const double floor = job.min_p > 0 ? job.min_p * p[0] : 0.0;
  double mass = 0;
  for (size_t i = 0; i < count; ++i)
    if (p[i] >= floor) mass += p[i];
  double u = static_cast<double>(rng() >> 11) * 0x1.0p-53 * mass;
  for (size_t i = 0; i < count; ++i) {
    if (p[i] < floor) continue;
    if ((u -= p[i]) < 0) return kept[i].second;
  }
  return best;
}

class Instance final : public vc::ModelInstance {
 public:
  Instance(const vc::LoadContext& ctx, ggml_backend_t backend, const std::filesystem::path& pack,
           const std::filesystem::path& codec, const std::filesystem::path& speaker, int slots, int context)
      : sink_(ctx.sink),
        backend_(backend),
        overlap_(ggml_backend_dev_type(ggml_backend_get_device(backend)) != GGML_BACKEND_DEVICE_TYPE_CPU),
        slots_(slots) {
    pack_ = std::make_unique<Pack>(pack, "zonos3", backend);
    codec_pack_ = std::make_unique<Pack>(codec, "zonos3-codec", backend);
    if (std::filesystem::is_regular_file(speaker))
      speaker_pack_ = std::make_unique<Pack>(speaker, "zonos3-speaker", backend);
    backbone_ = std::make_unique<Backbone>(*pack_, backend, slots, context);
    codec_ = std::make_unique<Codec>(*codec_pack_, backend);
    tokenizer_ = std::make_unique<Tokenizer>(pack_->strings("tokenizer.ggml.tokens"),
                                             pack_->strings("tokenizer.ggml.merges"));
    voices_ = pack_->strings("zonos3.voices.names");
    languages_ = pack_->strings("zonos3.voices.languages");
    if (!voices_.empty()) embeddings_ = pack_->f32("voice_embeddings");
    if (embeddings_.size() != voices_.size() * kSpeakerDim || languages_.size() != voices_.size())
      throw std::runtime_error("ZONOS3: the voices do not match their embeddings");
    if (overlap_) {
      vc::platform::PoolOptions pool;
      pool.n_threads = std::min(8, default_threads());
      pool.placement = vc::platform::Placement::kNone;
      pool.pin_caller = false;
      pool_ = std::make_unique<vc::platform::ThreadPool>(pool);
    }
    worker_ = std::thread([this] { work(); });
  }

  ~Instance() override {
    shutdown();
    // the packs, the graphs and the codec streams go before the backend
    codec_.reset();
    backbone_.reset();
    speaker_pack_.reset();
    codec_pack_.reset();
    pack_.reset();
    ggml_backend_free(backend_);
  }

  void info(mm_model_info* out) const override {
    out->task = MM_TASK_TTS;
    out->caps = kCaps;
    out->sample_rate = kSampleRate;
    out->precision_tier = MM_TIER_P;
    std::snprintf(out->revision, sizeof out->revision, "%s", "8843977b1f3340c2bd8d7082692809ad5189e33c");
  }

  Status tts_submit(const vc::RequestHandle& handle, const mm_tts_params& p) override {
    try {
      if (p.format != MM_FORMAT_PCM && p.format != MM_FORMAT_F32 && p.format != MM_FORMAT_WAV)
        return Status::Error(MM_ERR_INVALID_RESPONSE_FORMAT, "zonos3 emits pcm, f32 or wav; the server encodes others",
                             "response_format");
      if (!p.text || p.text_len == 0 || p.text_len > 65536)
        return Status::Error(MM_ERR_INVALID_INPUT, "input must be 1 to 65536 bytes", "input");
      if (p.speed != 0 && p.speed != 1) return Status::Error(MM_ERR_UNSUPPORTED, "ZONOS3 has no speed control", "speed");
      auto job = std::make_shared<Job>();
      job->id = handle.id;
      job->text = collapse_line_breaks(std::string(p.text, p.text_len));
      if (job->text.find_first_not_of(' ') == std::string::npos)
        return Status::Error(MM_ERR_INVALID_INPUT, "input must not be blank", "input");
      if (p.voice != MM_INVALID_ID) {
        if (p.voice < 1 || p.voice > voices_.size()) return Status::Error(MM_ERR_INVALID_VOICE, "unknown voice", "voice");
        const auto* e = embeddings_.data() + (p.voice - 1) * kSpeakerDim;
        job->speaker.assign(e, e + kSpeakerDim);
      }
      job->format = p.format;
      job->streaming = p.output == MM_OUTPUT_STREAM;  // a buffered file gets its true length in the header
      job->metrics = p.flags & MM_REQ_METRICS;
      job->seed = (p.flags & MM_REQ_SEED) ? p.seed : std::random_device{}();
      job->deadline_ns = p.deadline_ns;
      job->submitted_ns = now_ns();
      const Status sampled = set_sampler(p.sampler, *job);
      if (!sampled.ok()) return sampled;
      const Status controlled = set_controls(p.control_json, *job);
      if (!controlled.ok()) return controlled;
      std::lock_guard lock(mutex_);
      if (stopping_) return Status::Error(MM_ERR_CANCELLED, "model is shutting down");
      queued_.push_back(job);
      jobs_.emplace(job->id, job);
      ready_.notify_one();
      return Status::Ok();
    } catch (const std::bad_alloc&) {
      return Status::Error(MM_ERR_OVERLOADED, "ZONOS3 cannot allocate request memory");
    } catch (const std::exception& error) {
      return Status::Error(MM_ERR_INVALID_INPUT, error.what(), "input");
    }
  }

  Status voice_lookup(const char* name, uint64_t* out) override {
    for (size_t i = 0; i < voices_.size(); ++i)
      if (voices_[i] == name) {
        *out = i + 1;
        return Status::Ok();
      }
    return Status::Error(MM_ERR_INVALID_VOICE, std::string("unknown voice '") + name + "'", "voice");
  }
  Status voice_info(uint64_t v, mm_voice_info* out) override {
    if (v < 1 || v > voices_.size()) return Status::Error(MM_ERR_INVALID_HANDLE, "unknown voice");
    std::snprintf(out->name, sizeof out->name, "%s", voices_[v - 1].c_str());
    std::snprintf(out->language, sizeof out->language, "%s", languages_[v - 1].c_str());
    return Status::Ok();
  }
  Status voices_json(std::string* out) override {
    *out = "[";
    for (size_t i = 0; i < voices_.size(); ++i)  // names and languages are plain ASCII identifiers
      *out += std::string(i ? "," : "") + "{\"name\":\"" + voices_[i] + "\",\"language\":\"" + languages_[i] +
              "\",\"kind\":0}";
    *out += "]";
    return Status::Ok();
  }

  Status cancel(uint64_t id, int32_t reason) override {
    std::lock_guard lock(mutex_);
    const auto item = jobs_.find(id);
    if (item != jobs_.end()) item->second->cancelled.store(reason ? reason : MM_ERR_CANCELLED);
    return Status::Ok();
  }

  void shutdown() override {
    {
      std::lock_guard lock(mutex_);
      stopping_ = true;
      for (const auto& [id, job] : jobs_) job->cancelled.store(MM_ERR_CANCELLED);
    }
    ready_.notify_all();
    if (worker_.joinable()) worker_.join();
  }

 private:
  static std::string collapse_line_breaks(const std::string& text) {
    // one space for every whitespace run holding a line break, tab or other non-space whitespace
    std::string out;
    for (size_t i = 0; i < text.size();) {
      size_t j = i;
      bool broken = false;
      while (j < text.size() && std::strchr(" \t\n\r\f\v", text[j]) && text[j]) broken |= text[j++] != ' ';
      if (j == i) {
        out.push_back(text[i++]);
        continue;
      }
      if (broken) out.push_back(' ');
      else out.append(text, i, j - i);
      i = j;
    }
    return out;
  }

  static Status set_sampler(const mm_sampler& s, Job& job) {
    constexpr uint32_t supported = MM_SAMPLER_HAS_TEMPERATURE | MM_SAMPLER_HAS_TOP_K | MM_SAMPLER_HAS_TOP_P |
                                   MM_SAMPLER_HAS_MIN_P | MM_SAMPLER_HAS_MAX_NEW_TOKENS |
                                   MM_SAMPLER_HAS_REPETITION_PENALTY;
    if (s.present & ~supported) return Status::Error(MM_ERR_UNSUPPORTED, "unsupported sampler option", "sampler");
    const auto bad = [](const char* what) { return Status::Error(MM_ERR_INVALID_INPUT, "out of range", what); };
    if (s.present & MM_SAMPLER_HAS_TEMPERATURE) {
      if (!(s.temperature >= 0 && s.temperature <= 100)) return bad("temperature");
      job.temperature = static_cast<float>(s.temperature);
    }
    if (s.present & MM_SAMPLER_HAS_TOP_K) {
      if (s.top_k < 0 || s.top_k > kCodes) return bad("top_k");
      job.top_k = static_cast<int>(s.top_k);
    }
    if (s.present & MM_SAMPLER_HAS_TOP_P) {
      if (!(s.top_p >= 0 && s.top_p <= 1)) return bad("top_p");
      job.top_p = static_cast<float>(s.top_p);
    }
    if (s.present & MM_SAMPLER_HAS_MIN_P) {
      if (!(s.min_p >= 0 && s.min_p <= 1)) return bad("min_p");
      job.min_p = static_cast<float>(s.min_p);
    }
    if (s.present & MM_SAMPLER_HAS_REPETITION_PENALTY) {
      if (!(s.repetition_penalty >= 1 && s.repetition_penalty <= 100)) return bad("repetition_penalty");
      job.repetition = static_cast<float>(s.repetition_penalty);
    }
    if (s.present & MM_SAMPLER_HAS_MAX_NEW_TOKENS) {
      if (s.max_new_tokens < 1) return bad("max_new_tokens");
      job.max_tokens = static_cast<int>(std::min<int64_t>(s.max_new_tokens, kMaxContext));
    }
    return Status::Ok();
  }

  Status set_controls(const char* json, Job& job) const {
    if (!json || !*json) return Status::Ok();
    vc::json::Value controls;
    std::string error;
    if (!vc::json::parse(json, &controls, &error) || !controls.is_object())
      return Status::Error(MM_ERR_INVALID_REQUEST, "control_json is not a JSON object", "control_json");
    for (const auto& [key, value] : controls.obj) {
      if (key != "reference_audio_b64" || !value.is_string())
        return Status::Error(MM_ERR_UNSUPPORTED, "unknown control " + key, "control_json");
      std::string raw;
      std::vector<float> pcm;
      int rate = 0;
      if (!vc::decode_reference_base64(value.str, raw) || !vc::decode_wav(raw, &pcm, &rate, &error) || rate < 8000 ||
          rate > 192000 || pcm.size() > static_cast<size_t>(rate) * 60)
        return Status::Error(MM_ERR_INVALID_INPUT, "the reference must be a PCM WAV of at most 60 seconds and 6 MB",
                             "reference_audio_b64");
      job.reference = vc::resample(pcm, rate, 16000);
      if (job.reference.size() < 1600)
        return Status::Error(MM_ERR_INVALID_INPUT, "the reference must be at least 0.1 s", "reference_audio_b64");
      if (!speaker_pack_)
        return Status::Error(MM_ERR_UNSUPPORTED, "the speaker encoder pack is not installed", "reference_audio_b64");
    }
    return Status::Ok();
  }

  // ---- the worker ---------------------------------------------------------------------------------------------

  void done(const Job& job, const Status& status) {
    {
      std::lock_guard lock(mutex_);
      jobs_.erase(job.id);
    }
    vc::EventRecord d;
    d.kind = MM_EVENT_DONE;
    d.status = status.code;
    if (!status.ok()) {
      d.has_error = true;
      vc::fill_error(status, &d.error);
    }
    sink_->publish(job.id, std::move(d));
  }

  static Status stopped(const Job& job) {
    if (const int reason = job.cancelled.load()) return Status::Error(reason, "ZONOS3 synthesis cancelled");
    if (job.deadline_ns && now_ns() >= job.deadline_ns)
      return Status::Error(MM_ERR_DEADLINE_EXCEEDED, "ZONOS3 deadline exceeded");
    return Status::Ok();
  }

  void sample(Stream& s, float* logits) {
    const Job& job = *s.job;
    const int total = s.generated(), window = std::min(total, kRepetitionWindow);
    Row row;
    row[kCodebooks] = kTextPad;
    for (int cb = 0; cb < kCodebooks; ++cb) {
      float* l = logits + cb * kVocab;
      if (cb < kRepetitionCodebooks && window > 0 && job.repetition > 1) {  // penalise each recent code once
        std::bitset<kCodes> seen;
        for (size_t r = s.rows.size() - static_cast<size_t>(window); r < s.rows.size(); ++r) {
          const int32_t code = s.rows[r][static_cast<size_t>(cb)];
          if (code < 0 || code >= kCodes || seen[static_cast<size_t>(code)]) continue;
          seen.set(static_cast<size_t>(code));
          l[code] = l[code] > 0 ? l[code] / job.repetition : l[code] * job.repetition;
        }
      }
      row[static_cast<size_t>(cb)] = draw(l, job, s.rng);
    }
    // At the start of the delayed stream, the later codebooks are still padding. Keep the same sampler draws.
    for (int cb = kSilenceRows + total + 1; cb < kCodebooks; ++cb) row[static_cast<size_t>(cb)] = kAudioPad;
    s.last = row;
    Codes codes;
    std::copy_n(row.begin(), kCodebooks, codes.begin());
    s.rows.push_back(codes);
    s.finished = --s.remaining <= 0;
    // the first end-of-audio token aligns the end of speech and starts the flush of the delayed codebooks
    int last_column = -1;
    for (int cb = 0; cb < kCodebooks; ++cb)
      if (codes[static_cast<size_t>(cb)] == kEoa) last_column = cb;
    if (last_column >= 0) {
      if (s.eos_row < 0) {
        s.eos_row = std::max(0, total - last_column);
        s.countdown = kEosRows;
      }
      const int at = std::max(0, static_cast<int>(s.rows.size()) - 1 - last_column);
      const int candidate = std::min(at, s.eos_row + kSilenceRows);
      s.eos = s.eos < 0 ? candidate : std::min(s.eos, candidate);
    }
    if (s.countdown > 0 && --s.countdown == 0) s.finished = true;
  }

  // Frames whose ten codebooks have all arrived, before the end of speech.
  static int complete(const Stream& s) {
    int n = static_cast<int>(s.rows.size()) - (kCodebooks - 1);
    if (s.eos >= 0) n = std::min(n, s.eos);
    return std::max(n, 0);
  }

  // Why a finished stream is not all of its speech: a limit stopped it before the last frame. Empty when complete.
  static std::string cut(const Stream& s) { return cut_error(complete(s), s.eos, s.job->max_tokens, s.room); }

  // The codec network over frames [s.decoded, end). A codebook that has not arrived is left out.
  void analyze(Stream& s, int end) {
    std::vector<Codes> frames;
    for (int f = s.decoded; f < end; ++f) {
      Codes codes;
      for (int cb = 0; cb < kCodebooks; ++cb) {
        const size_t row = static_cast<size_t>(f + cb);
        codes[static_cast<size_t>(cb)] = row < s.rows.size() ? s.rows[row][static_cast<size_t>(cb)] : kAudioPad;
      }
      frames.push_back(codes);
    }
    if (frames.empty()) return;
    codec_->analyze(*s.codec, frames);
    s.decoded = end;
  }

  // Turns what was analyzed into audio (host) and sends it; `last` also flushes the codec's tail.
  void send(Stream& s, bool last) {
    std::vector<float> pcm;
    codec_->render(*s.codec, pcm);
    if (last) codec_->flush(*s.codec, pcm);
    if (last || !pcm.empty()) emit(s, pcm, last);
  }

  // Decodes what the last row made ready. On a GPU the audio is rendered and sent during the next backbone step.
  void advance(Stream& s) {
    if (s.finished) {
      analyze(s, std::max(complete(s), s.decoded));
      send(s, true);
      return;
    }
    int ready = complete(s);
    // The first streamed chunk: a frame is decodable once its first codebook arrived.
    if (s.job->streaming && s.decoded == kSilenceRows) {
      int early = static_cast<int>(s.rows.size());
      if (s.eos >= 0) early = std::min(early, s.eos);
      while (early > std::max(ready, s.decoded) && s.rows[static_cast<size_t>(early - 1)][0] >= kCodes) --early;
      ready = early;
    }
    const int need = s.job->streaming ? std::min(kMaxChunk, 1 + s.decoded - kSilenceRows) : kMaxChunk;
    if (ready - s.decoded < need) return;
    analyze(s, ready);
    if (!overlap_) send(s, false);
  }

  // Output gain (-3 dB headroom) and the soft limiter with its knee at -1 dBFS, then the event.
  void emit(Stream& s, std::vector<float>& pcm, bool last) {
    const bool cut_short = last && !cut(s).empty();  // ends in an error: no final chunk, no buffered audio
    const int64_t skip = std::min<int64_t>(s.drop, static_cast<int64_t>(pcm.size()));
    pcm.erase(pcm.begin(), pcm.begin() + skip);
    s.drop -= skip;
    const float gain = std::pow(10.0f, -3.0f / 20.0f), knee = std::pow(10.0f, -1.0f / 20.0f);
    for (float& x : pcm) {
      x *= gain;
      const float a = std::fabs(x);
      if (a > knee) x = std::copysign(knee + (1 - knee) * std::tanh((a - knee) / (1 - knee)), x);
    }
    if (!s.job->streaming) {
      s.held.insert(s.held.end(), pcm.begin(), pcm.end());
      if (!last || cut_short) return;
      pcm.swap(s.held);
    }
    if (pcm.empty()) return;
    if (!s.first_audio_ns) s.first_audio_ns = now_ns();
    vc::EventRecord ev;
    ev.kind = MM_EVENT_AUDIO;
    ev.sample_rate = kSampleRate;
    ev.sample_begin = s.sent;
    ev.samples = static_cast<int32_t>(pcm.size());
    ev.chunk_index = s.chunks++;
    ev.is_final = last && !cut_short;
    if (s.job->format == MM_FORMAT_F32) {
      ev.data.resize(pcm.size() * 4);
      std::memcpy(ev.data.data(), pcm.data(), ev.data.size());
    } else {
      ev.data.resize(pcm.size() * 2);
      for (size_t i = 0; i < pcm.size(); ++i) {
        const auto v = static_cast<int16_t>(std::clamp(std::lround(pcm[i] * 32768.0f), -32768L, 32767L));
        std::memcpy(ev.data.data() + i * 2, &v, 2);
      }
      if (s.job->format == MM_FORMAT_WAV && ev.chunk_index == 0) {
        const auto header = wav_header(s.job->streaming ? 0xFFFFFFFFu : static_cast<uint32_t>(ev.data.size()));
        ev.data.insert(ev.data.begin(), header.begin(), header.end());
      }
    }
    s.sent += static_cast<int64_t>(pcm.size());
    sink_->publish(s.job->id, std::move(ev));
  }

  // Encodes the request, prefills the backbone into `slot` and samples the first row. Null when the request was
  // cancelled or ran out of time on the way.
  std::unique_ptr<Stream> open(const std::shared_ptr<Job>& job, int slot) {
    auto s = std::make_unique<Stream>();
    s->job = job;
    s->rng.seed(job->seed);
    Prompt prompt;
    prompt.speaker = job->speaker;
    if (!job->reference.empty()) {
      prompt.speaker = speaker_embedding(*speaker_pack_, backend_, job->reference);
      if (!stopped(*job).ok()) return nullptr;
    }
    const auto ids = tokenizer_->encode(job->text);
    s->text_tokens = static_cast<int>(ids.size());
    for (int32_t id : ids) {
      Row row;
      row.fill(kAudioPad);
      row[kCodebooks] = id;
      prompt.rows.push_back(row);
    }
    for (int t = 0; t < kSilenceRows; ++t) {
      Row row;
      Codes codes;
      for (int cb = 0; cb < kCodebooks; ++cb)
        row[static_cast<size_t>(cb)] = codes[static_cast<size_t>(cb)] = t >= cb ? kSilence[cb] : kAudioPad;
      row[kCodebooks] = kTextPad;
      prompt.rows.push_back(row);
      s->rows.push_back(codes);
    }
    const int room = backbone_->context() - prompt.length();
    if (room < 1) throw std::invalid_argument("the input is longer than the model context");
    s->room = room;
    s->remaining = std::min(job->max_tokens, room);
    s->codec = codec_->open();
    Codes silence;
    std::copy_n(kSilence, kCodebooks, silence.begin());
    const std::vector<Codes> primer(kSilenceRows, silence);
    std::vector<float> primed;
    codec_->decode(*s->codec, primer, primed);
    s->decoded = kSilenceRows;
    s->drop = static_cast<int64_t>(kSilenceRows) * kSamplesPerFrame - static_cast<int64_t>(primed.size());
    std::vector<float> logits;
    if (!backbone_->prefill(slot, prompt, logits, [&] { return !stopped(*job).ok(); })) return nullptr;
    sample(*s, logits.data());
    return s;
  }

  void finish(Stream& s) {
    if (s.job->metrics) {
      const int64_t now = now_ns();
      vc::EventRecord m;
      m.kind = MM_EVENT_METRICS;
      m.name = "zonos3_request";
      m.fields_json = "{\"frames\":" + std::to_string(s.generated()) + ",\"text_tokens\":" +
                      std::to_string(s.text_tokens) + ",\"audio_seconds\":" +
                      std::to_string(static_cast<double>(s.sent) / kSampleRate) + ",\"first_audio_ms\":" +
                      std::to_string((s.first_audio_ns - s.job->submitted_ns) / 1e6) + ",\"total_ms\":" +
                      std::to_string((now - s.job->submitted_ns) / 1e6) + "}";
      sink_->publish(s.job->id, std::move(m));
    }
    // Not a server error: the same request would stop at the same place again.
    if (const std::string error = cut(s); !error.empty())
      done(*s.job, Status::Error(MM_ERR_INVALID_INPUT, error, "max_new_tokens"));
    else
      done(*s.job, s.sent ? Status::Ok()
                          : Status::Error(MM_ERR_SPEECH_GENERATION_FAILED, "ZONOS3 produced no audio"));
  }

  // Removes stream i, moving the last stream into its slot.
  void remove(std::vector<std::unique_ptr<Stream>>& streams, size_t i) {
    if (i + 1 != streams.size()) {
      backbone_->move(static_cast<int>(streams.size() - 1), static_cast<int>(i));
      streams[i] = std::move(streams.back());
    }
    streams.pop_back();
  }

  // The streams' host work (sampling; the codec's half after the network) is independent per stream: on a GPU it is
  // spread over a few threads, as one thread cannot keep up with more than about two dozen streams.
  template <class F>
  void each(size_t count, F&& fn) {
    if (!pool_) {
      for (size_t i = 0; i < count; ++i) fn(i);
      return;
    }
    std::mutex guard;
    std::exception_ptr failed;
    pool_->parallel_for(static_cast<int64_t>(count), [&](int64_t i, int) {
      try {
        fn(static_cast<size_t>(i));
      } catch (...) {
        std::lock_guard lock(guard);
        failed = std::current_exception();
      }
    });
    if (failed) std::rethrow_exception(failed);
  }

  void work() {
    std::vector<std::unique_ptr<Stream>> streams;
    std::vector<Row> rows;
    std::vector<float> logits;
    while (true) {
      std::vector<std::shared_ptr<Job>> admitted;
      {
        std::unique_lock lock(mutex_);
        if (streams.empty()) ready_.wait(lock, [this] { return stopping_ || !queued_.empty(); });
        if (streams.empty() && queued_.empty()) return;
        while (!queued_.empty() && streams.size() + admitted.size() < static_cast<size_t>(slots_)) {
          admitted.push_back(std::move(queued_.front()));
          queued_.pop_front();
        }
      }
      // shortcut: a new request's voice encoding and prefill run between two decode steps of the others, so they pause
      // for that long (bounded by 60 s of reference and `context` rows); interleave the chunks with steps if it matters.
      for (const auto& job : admitted) {
        try {
          if (const Status s = stopped(*job); !s.ok()) {
            done(*job, s);
            continue;
          }
          auto stream = open(job, static_cast<int>(streams.size()));
          if (!stream) {
            done(*job, stopped(*job));
            continue;
          }
          advance(*stream);
          if (stream->finished) finish(*stream);
          else streams.push_back(std::move(stream));
        } catch (const std::invalid_argument& error) {
          done(*job, Status::Error(MM_ERR_INVALID_INPUT, error.what(), "input"));
        } catch (const std::exception& error) {
          done(*job, Status::Error(MM_ERR_SPEECH_GENERATION_FAILED, error.what()));
        }
      }
      try {
        for (size_t i = streams.size(); i-- > 0;) {
          if (const Status s = stopped(*streams[i]->job); !s.ok()) {
            done(*streams[i]->job, s);
            remove(streams, i);
          }
        }
        if (streams.empty()) continue;
        rows.clear();
        for (const auto& s : streams) rows.push_back(s->last);
        // The host's half of the codec for the chunks analyzed after the last step runs while the device steps.
        backbone_->step(rows, logits, [&] { each(streams.size(), [&](size_t i) { send(*streams[i], false); }); });
        each(streams.size(), [&](size_t i) { sample(*streams[i], logits.data() + i * kCodebooks * kVocab); });
        // shortcut: the codec decodes one stream at a time; batch it if it limits the streams a GPU can carry.
        for (auto& s : streams) advance(*s);
        for (size_t i = streams.size(); i-- > 0;) {
          if (!streams[i]->finished) continue;
          finish(*streams[i]);
          remove(streams, i);
        }
      } catch (const std::exception& error) {  // the device failed: end every active request
        for (auto& s : streams) done(*s->job, Status::Error(MM_ERR_SPEECH_GENERATION_FAILED, error.what()));
        streams.clear();
      }
    }
  }

  vc::EventSink* sink_;
  ggml_backend_t backend_;
  const bool overlap_;  // a device that computes while the host renders audio
  std::unique_ptr<vc::platform::ThreadPool> pool_;  // with such a device only; the CPU backend has its own threads
  const int slots_;
  std::unique_ptr<Pack> pack_, codec_pack_, speaker_pack_;
  std::unique_ptr<Backbone> backbone_;
  std::unique_ptr<Codec> codec_;
  std::unique_ptr<Tokenizer> tokenizer_;
  std::vector<std::string> voices_, languages_;
  std::vector<float> embeddings_;
  std::mutex mutex_;
  std::condition_variable ready_;
  std::deque<std::shared_ptr<Job>> queued_;
  std::unordered_map<uint64_t, std::shared_ptr<Job>> jobs_;
  std::thread worker_;
  bool stopping_ = false;
};

class Plugin final : public vc::ModelPlugin {
 public:
  const char* name() const override { return "zonos3"; }
  int32_t task() const override { return MM_TASK_TTS; }
  uint32_t caps() const override { return kCaps; }
  bool supports_metal() const override { return true; }

  Status load(const vc::LoadContext& ctx, std::unique_ptr<vc::ModelInstance>* out) override {
    const char* wanted = nullptr;  // the ggml registry of the GPU asked for
    switch (ctx.device_kind) {
      case MM_DEVICE_CPU: break;
      case MM_DEVICE_CUDA: wanted = "CUDA"; break;
      case MM_DEVICE_HIP: wanted = "ROCm"; break;
      case MM_DEVICE_METAL: wanted = "MTL"; break;
      default: return Status::Error(MM_ERR_NO_BACKEND, "ZONOS3 runs on the CPU, CUDA, ROCm or Metal", "backend");
    }
    if (!ctx.desc || !ctx.desc->pack || !*ctx.desc->pack)
      return Status::Error(MM_ERR_INVALID_ARGUMENT, "A ZONOS3 backbone GGUF is required", "pack");
    vc::json::Value options;
    std::string error;
    if (!vc::json::parse(ctx.options_json.empty() ? "{}" : ctx.options_json, &options, &error) || !options.is_object())
      return Status::Error(MM_ERR_INVALID_ARGUMENT, "ZONOS3 options must be a JSON object", "options");
    const auto path = [](const std::string& s) { return std::filesystem::path(reinterpret_cast<const char8_t*>(s.c_str())); };
    const auto pack = path(ctx.desc->pack);
    auto codec = pack.parent_path() / "zonos3-codec-f16.gguf";
    auto speaker = pack.parent_path() / "zonos3-speaker.gguf";
    int slots = wanted ? 64 : 8, context = 4096, threads = 0;
    for (const auto& [key, value] : options.obj) {
      const auto whole = [&value](int low, int high) {
        return value.is_number() && value.num >= low && value.num <= high && std::floor(value.num) == value.num;
      };
      if (key == "codec" && value.is_string()) codec = path(value.str);
      else if (key == "speaker" && value.is_string()) speaker = path(value.str);
      else if (key == "batch" && whole(1, 256)) slots = static_cast<int>(value.num);
      else if (key == "context" && whole(256, kMaxContext)) context = static_cast<int>(value.num);
      else if (key == "threads" && whole(1, 512)) threads = static_cast<int>(value.num);
      else
        return Status::Error(MM_ERR_INVALID_ARGUMENT,
                             "ZONOS3 takes codec, speaker, batch (1-256), context (256-32768) and threads", "options");
    }

    mm_cohere_asr::load_backends();  // release packages build ggml with its backends as modules
    ggml_backend_t backend = nullptr;
    if (!wanted) {
      backend = mm_cohere_asr::init_cpu_backend();
      if (backend) {
        if (!threads) threads = default_threads();
        auto* device = ggml_backend_get_device(backend);
        auto* set = reinterpret_cast<ggml_backend_set_n_threads_t>(
            ggml_backend_reg_get_proc_address(ggml_backend_dev_backend_reg(device), "ggml_backend_set_n_threads"));
        if (set) set(backend, threads);
      }
    } else if (const auto registry = ggml_backend_reg_by_name(wanted);
               registry && ctx.device >= 0 && static_cast<size_t>(ctx.device) < ggml_backend_reg_dev_count(registry)) {
      backend = ggml_backend_dev_init(ggml_backend_reg_dev_get(registry, static_cast<size_t>(ctx.device)), nullptr);
    }
    if (!backend)
      return Status::Error(MM_ERR_NO_BACKEND,
                           std::string("ZONOS3 cannot use ") + (wanted ? wanted : "CPU") + " device " +
                               std::to_string(ctx.device) + ". Check the driver or run on the CPU.",
                           "backend");
    try {
      *out = std::make_unique<Instance>(ctx, backend, pack, codec, speaker, slots, context);
      return Status::Ok();
    } catch (const std::bad_alloc&) {
      return Status::Error(MM_ERR_GPU_MEMORY_LIMIT, "Not enough memory for ZONOS3", "backend");
    } catch (const std::exception& failure) {
      return Status::Error(MM_ERR_INTEGRITY, failure.what(), "pack");
    }
  }
};

}  // namespace
}  // namespace mm_zonos3

MM_DECLARE_PLUGINS(zonos3) {
  static mm_zonos3::Plugin plugin;
  registry.add(&plugin);
}

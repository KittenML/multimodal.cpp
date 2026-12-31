// SPDX-License-Identifier: Apache-2.0
// The tinyasr plugin: TinyASR recordings and live streams. `batch` workers each run one request at a time on their own
// ggml backend; the weights are shared. A live stream keeps its recognizer until it ends.
#include "engine.h"
#include "lid.h"
#include "paragraphs.h"

#include "../cohere_asr/cpu_backend.h"
#include "../../core/src/registry/json_lite.h"
#include "vc/audio.h"
#include "vc/model.h"
#include "vc/platform.h"
#include "vc/platform/usable_cpus.h"
#include "vc/registry.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <cstdio>
#include <cstring>
#include <deque>
#include <filesystem>
#include <functional>
#include <list>
#include <mutex>
#include <new>
#include <optional>
#include <stdexcept>
#include <thread>
#include <vector>

namespace {

using vc::Status;

constexpr uint32_t kCaps = MM_CAP_ASR | MM_CAP_AUDIO_STREAM_IN | MM_CAP_WORD_TIMESTAMPS | MM_CAP_SEGMENT_TIMESTAMPS;
constexpr size_t kMaxSamples = 4ull * 3600 * tinyasr::kRate;
constexpr size_t kMaxBacklog = 30ull * 60 * tinyasr::kRate;  // live audio that may wait to be transcribed
constexpr size_t kFrame = 640;                               // a live stream is processed in whole 40 ms frames
constexpr int kMaxBeam = 16;
constexpr size_t kMaxContext = 16 * 1024;  // bytes of context text or phrases

Status invalid(const std::string& what, const char* param) { return Status::Error(MM_ERR_INVALID_REQUEST, what, param); }

Status append_pcm(int32_t format, const void* audio, size_t len, std::vector<float>* out) {
  const size_t width = format == MM_AUDIO_IN_PCM_S16 ? 2 : 4;
  if (format != MM_AUDIO_IN_PCM_S16 && format != MM_AUDIO_IN_PCM_F32) {
    return Status::Error(MM_ERR_UNSUPPORTED_AUDIO_FORMAT, "TinyASR takes WAV, f32 or s16 audio", "audio");
  }
  if (len % width != 0 || (len && !audio)) return Status::Error(MM_ERR_INVALID_AUDIO, "truncated PCM audio", "audio");
  if (len / width > kMaxSamples) return Status::Error(MM_ERR_AUDIO_TOO_LONG, "audio is longer than four hours", "audio");
  const size_t n = len / width, base = out->size();
  out->resize(base + n);
  for (size_t i = 0; i < n; ++i) {
    if (width == 2) {
      int16_t v;
      std::memcpy(&v, static_cast<const char*>(audio) + 2 * i, 2);
      (*out)[base + i] = static_cast<float>(v) / 32768.f;
    } else {
      float v;
      std::memcpy(&v, static_cast<const char*>(audio) + 4 * i, 4);
      if (!std::isfinite(v)) return Status::Error(MM_ERR_INVALID_AUDIO, "audio holds a value that is not finite", "audio");
      (*out)[base + i] = v;
    }
  }
  return Status::Ok();
}

// {"word":..,"start":..,"end":..} objects, comma separated. Paragraph breaks are in the text only.
std::string words_json(const std::vector<tinyasr::Word>& words) {
  std::string out;
  for (const tinyasr::Word& w : words) {
    if (tinyasr::is_break(w)) continue;
    char times[64];
    std::snprintf(times, sizeof(times), ",\"start\":%.2f,\"end\":%.2f}", w.start, w.end);
    out += (out.empty() ? "{\"word\":" : ",{\"word\":") + vc::json::quote(w.text) + times;
  }
  return out;
}

using Backend = std::unique_ptr<ggml_backend, void (*)(ggml_backend_t)>;

// One recognizer: a backend and the encoder's graph memory on it.
struct Runner {
  Runner(const tinyasr::Model& model, Backend b) : backend(std::move(b)), engine(model, backend.get()) {}
  Backend backend;  // freed after the engine that uses it
  tinyasr::Engine engine;
  bool reserved = false;  // engine.reserve() ran
};

struct Job {
  uint64_t id = 0;
  int64_t deadline = 0;
  bool stream = false, words = false, partial = false;
  bool closed = false;  // no more audio
  bool busy = false;    // a worker has it
  int lang = 0, beam = 4;  // lang -1: to be identified from the audio
  bool low_cpu = false, paragraphs = false;
  tinyasr::ContextText context_text;
  std::optional<tinyasr::ContextGraph> context;  // built by the worker from context_text
  int32_t format = MM_AUDIO_IN_PCM_F32;
  std::vector<float> pcm;  // 16 kHz mono not yet taken by a worker
  size_t samples = 0;      // received
  int32_t cancellation = MM_OK;
  // the worker's own
  std::unique_ptr<Runner> runner;  // a live stream's
  std::unique_ptr<tinyasr::Session> session;
  std::vector<float> held;       // a live stream's audio while its language is not known
  size_t identify_at = 0, step = 0;  // the next try: when `held` has this many samples, at the publisher's step
  size_t skipped = 0;  // silent samples dropped from the start while waiting for speech
  std::string text;  // the final words so far
  std::vector<tinyasr::Word> shown;  // the words not yet final, as last shown
  // With paragraphs: a live stream's final pieces, held until its end; a recording's pieces waiting for what follows.
  std::deque<std::vector<tinyasr::Word>> pieces;
  tinyasr::ParagraphState paragraph;
  int32_t segment = 0;
};

// A file that only some requests need. multimodal downloads it for the first of them, so it is read then, not with the
// model. Any thread may ask.
template <class T>
class Extra {
 public:
  explicit Extra(std::string path) : path_(std::move(path)) {}
  bool named() const { return !path_.empty(); }
  const T* loaded() const { return value_.get(); }
  template <class Load>
  Status load(const Load& read, const char* what, const char* param, const char* setting) {  // setting: param=value
    if (!named()) return invalid(std::string(what) + " needs a TinyASR file that this server was not given", param);
    const std::lock_guard lock(mutex_);
    if (value_) return Status::Ok();
    std::error_code error;
    if (!std::filesystem::exists(std::filesystem::path(std::u8string(path_.begin(), path_.end())), error))
      return invalid(std::string(what) + " needs a file that is not downloaded: multimodal pull tinyasr --set " + setting, param);
    try {
      value_ = read(path_);
    } catch (const std::exception& failure) {
      return Status::Error(MM_ERR_INTERNAL, failure.what(), param);
    }
    return Status::Ok();
  }

 private:
  const std::string path_;
  std::mutex mutex_;
  std::unique_ptr<const T> value_;
};

class Instance final : public vc::ModelInstance {
 public:
  Instance(vc::EventSink* sink, const std::string& path, const std::string& lid, const std::string& paragraphs,
           std::function<Backend()> make, int workers)
      : sink_(sink), make_(std::move(make)), first_(make_()), model_(path, first_.get()), lid_(lid), paragraphs_(paragraphs) {
    for (int i = 0; i < workers; ++i) workers_.emplace_back([this] { work(); });
  }
  ~Instance() override { shutdown(); }

  void info(mm_model_info* out) const override {
    out->task = MM_TASK_ASR;
    out->sample_rate = tinyasr::kRate;
    out->caps = lid_.named() ? kCaps | MM_CAP_LANGUAGE_DETECT : kCaps;
  }

  Status asr_submit(const vc::RequestHandle& handle, const mm_asr_params& params) override {
    std::shared_ptr<Job> job;
    if (Status s = make_job(handle, params, &job); !s.ok()) return s;
    std::vector<float> pcm;
    int rate = params.sample_rate;
    if (params.input == MM_AUDIO_IN_ENCODED) {
      std::string error;
      if (!vc::decode_wav({static_cast<const char*>(params.audio), params.audio_len}, &pcm, &rate, &error)) {
        return Status::Error(MM_ERR_UNSUPPORTED_AUDIO_FORMAT, "TinyASR accepts PCM WAV in the native CLI", "audio");
      }
      if (!error.empty()) return Status::Error(MM_ERR_INVALID_AUDIO, error, "audio");
    } else if (Status s = append_pcm(params.input, params.audio, params.audio_len, &pcm); !s.ok()) {
      return s;
    }
    if (rate < 8000 || rate > 48000 || pcm.empty()) {
      return Status::Error(MM_ERR_INVALID_AUDIO, "TinyASR expects audio at 8 to 48 kHz", "audio");
    }
    if (pcm.size() / static_cast<size_t>(rate) >= kMaxSamples / tinyasr::kRate) {
      return Status::Error(MM_ERR_AUDIO_TOO_LONG, "audio is longer than four hours", "audio");
    }
    job->pcm = rate == tinyasr::kRate ? std::move(pcm) : vc::resample(pcm, rate, tinyasr::kRate);
    job->samples = job->pcm.size();
    job->closed = true;
    return add(std::move(job));
  }

  Status asr_stream_open(const vc::RequestHandle& handle, const mm_asr_params& params) override {
    if (params.input != MM_AUDIO_IN_PCM_F32 && params.input != MM_AUDIO_IN_PCM_S16) {
      return Status::Error(MM_ERR_UNSUPPORTED_AUDIO_FORMAT, "TinyASR streams take f32 or s16 PCM", "audio");
    }
    if (params.sample_rate != tinyasr::kRate) {
      return Status::Error(MM_ERR_INVALID_AUDIO, "TinyASR streams take 16 kHz audio", "sample_rate");
    }
    std::shared_ptr<Job> job;
    if (Status s = make_job(handle, params, &job); !s.ok()) return s;
    job->stream = job->partial = true;
    job->format = params.input;
    return add(std::move(job));
  }

  Status asr_stream_feed(uint64_t id, const void* audio, size_t len) override {
    std::lock_guard lock(mutex_);
    Job* job = open_stream(id);
    if (!job) return Status::Error(MM_ERR_INVALID_HANDLE, "unknown stream");
    if (job->closed) return Status::Error(MM_ERR_INPUT_ALREADY_CLOSED, "stream already finalized", "audio");
    std::vector<float> pcm;
    if (Status s = append_pcm(job->format, audio, len, &pcm); !s.ok()) return s;
    if (job->samples + pcm.size() > kMaxSamples) {
      return Status::Error(MM_ERR_AUDIO_TOO_LONG, "audio is longer than four hours", "audio");
    }
    if (job->pcm.size() + pcm.size() > kMaxBacklog) {
      return Status::Error(MM_ERR_AUDIO_TOO_LONG, "more than 30 minutes of audio is waiting; send it more slowly", "audio");
    }
    job->samples += pcm.size();
    job->pcm.insert(job->pcm.end(), pcm.begin(), pcm.end());
    ready_.notify_one();
    return Status::Ok();
  }

  Status asr_stream_finalize(uint64_t id) override {
    std::lock_guard lock(mutex_);
    Job* job = open_stream(id);
    if (!job) return Status::Error(MM_ERR_INVALID_HANDLE, "unknown stream");
    if (job->closed) return Status::Error(MM_ERR_INPUT_ALREADY_CLOSED, "stream already finalized");
    job->closed = true;
    ready_.notify_one();
    return Status::Ok();
  }

  Status cancel(uint64_t id, int32_t reason) override {
    std::lock_guard lock(mutex_);
    for (auto& job : jobs_) {
      if (job->id == id) job->cancellation = reason == MM_CANCEL_DEADLINE ? MM_ERR_DEADLINE_EXCEEDED : MM_ERR_CANCELLED;
    }
    ready_.notify_all();
    return Status::Ok();
  }

  void shutdown() override {
    {
      std::lock_guard lock(mutex_);
      if (stopping_) return;
      stopping_ = true;
      for (auto& job : jobs_) job->cancellation = MM_ERR_CANCELLED;
    }
    ready_.notify_all();
    for (std::thread& t : workers_) t.join();
  }

 private:
  Status add(std::shared_ptr<Job> job) {
    std::lock_guard lock(mutex_);
    if (stopping_) return Status::Error(MM_ERR_NOT_READY, "TinyASR is shutting down");
    jobs_.push_back(std::move(job));
    ready_.notify_one();
    return Status::Ok();
  }

  Job* open_stream(uint64_t id) {
    for (auto& job : jobs_) {
      if (job->id == id && job->stream) return job.get();
    }
    return nullptr;
  }

  // Options shared by recordings and streams.
  Status make_job(const vc::RequestHandle& handle, const mm_asr_params& params, std::shared_ptr<Job>* out) {
    if (params.task != MM_ASR_TRANSCRIBE || params.temperature != 0) return unsupported("TinyASR translation or sampling");
    if (params.beam_size < 0 || params.beam_size > kMaxBeam) return invalid("beam_size must be from 1 to 16", "beam_size");
    auto job = std::make_shared<Job>();
    job->id = handle.id;
    job->deadline = params.deadline_ns;
    job->words = params.timestamps == MM_TIMESTAMPS_WORD;
    job->partial = (params.flags & MM_REQ_PARTIAL_TEXT) != 0;
    if (params.beam_size) job->beam = params.beam_size;
    const std::string_view code = params.language ? params.language : "";
    if (!code.empty() && code != "auto") {
      job->lang = model_.language(code);
    } else if (model_.weights.langs.size() != 1) {
      job->lang = -1;
    }
    // A request that names no language is identified only with the file here; without it, it is told to name one.
    if (job->lang < 0) {
      const auto unknown = [this] {
        return Status::Error(MM_ERR_INVALID_LANGUAGE, "this TinyASR file needs one of the languages " + model_.languages(), "language");
      };
      if (!lid_.named() || (!code.empty() && code != "auto")) return unknown();
      const Status read = lid_.load([this](const std::string& file) {
        const Backend backend = make_();
        return std::make_unique<const tinyasr::Lid>(file, backend.get());
      }, "language identification", "language", "language=auto");
      if (!read.ok()) return code.empty() ? unknown() : read;
    }
    // prompt is free text about the recording; the controls name the publisher's other kinds of context
    if (params.prompt) job->context_text.description = params.prompt;
    if (params.control_json && *params.control_json) {
      vc::json::Value control;
      std::string error;
      if (!vc::json::parse(params.control_json, &control, &error) || !control.is_object()) {
        return invalid("control must be a JSON object", "control");
      }
      std::string hotwords;
      size_t known = 0;
      if (const auto* low = control.get("low_cpu")) {
        if (!low->is_bool()) return invalid("low_cpu must be true or false", "control");
        job->low_cpu = low->b;
        ++known;
      }
      const std::pair<const char*, std::string*> texts[] = {{"context_title", &job->context_text.title},
                                                            {"context_caption", &job->context_text.caption},
                                                            {"hotwords", &hotwords}};
      for (const auto& [name, text] : texts) {
        const auto* value = control.get(name);
        if (!value) continue;
        if (!value->is_string()) return invalid(std::string(name) + " must be text", "control");
        *text = value->str;
        ++known;
      }
      if (const auto* score = control.get("context_score")) {
        if (!score->is_number() || !(score->num > 0 && score->num <= 20)) {
          return invalid("context_score must be above 0 and at most 20", "control");
        }
        job->context_text.score = static_cast<float>(score->num);
        ++known;
      }
      if (const auto* value = control.get("paragraphs")) {
        if (!value->is_bool()) return invalid("paragraphs must be true or false", "control");
        if (value->b) {
          const Status read = paragraphs_.load(
              [](const std::string& file) { return std::make_unique<const tinyasr::ParagraphModel>(file); }, "paragraphs", "control", "paragraphs=true");
          if (!read.ok()) return read;
        }
        job->paragraphs = value->b;
        ++known;
      }
      if (control.obj.size() != known) {
        return invalid("TinyASR accepts the controls low_cpu, paragraphs, hotwords, context_title, context_caption and context_score",
                       "control");
      }
      for (size_t at = 0; at < hotwords.size();) {
        const size_t end = std::min(hotwords.find(',', at), hotwords.size());
        job->context_text.phrases.push_back(hotwords.substr(at, end - at));
        at = end + 1;
      }
    }
    const tinyasr::ContextText& c = job->context_text;
    if (c.title.size() + c.caption.size() + c.description.size() > kMaxContext) {
      return invalid("the context text is longer than 16 KiB", "prompt");
    }
    if (!c.phrases.empty() && !(c.title.empty() && c.caption.empty() && c.description.empty())) {
      return invalid("give hotwords or context text (prompt, context_title, context_caption), not both", "control");
    }
    size_t bytes = 0;
    for (const std::string& phrase : c.phrases) bytes += phrase.size() + 1;
    if (bytes > kMaxContext) return invalid("hotwords are longer than 16 KiB", "control");
    *out = std::move(job);
    return Status::Ok();
  }

  // One final segment: the words that became final.
  // A paragraph starts its own segment, so that a segment's text has a newline only at its start (a subtitle cue with
  // an empty line in it would end there).
  void segment(Job& job, const std::vector<tinyasr::Word>& words) {
    auto from = words.begin();
    for (auto it = words.begin(); it != words.end(); ++it) {
      if (it == from || !tinyasr::is_break(*it)) continue;
      one_segment(job, {from, it});
      from = it;
    }
    one_segment(job, {from, words.end()});
  }

  void one_segment(Job& job, const std::vector<tinyasr::Word>& words) {
    if (words.empty()) return;
    const size_t from = job.text.size();
    for (const tinyasr::Word& w : words) tinyasr::append(job.text, w);
    vc::EventRecord event;
    event.kind = MM_EVENT_TRANSCRIPT;
    event.text = job.text.substr(from);
    event.fields_json = "{\"language\":" + vc::json::quote(model_.weights.langs[job.lang].code) +
                        (job.words ? ",\"words\":[" + words_json(words) + "]" : std::string()) + "}";
    event.segment_index = job.segment++;
    event.is_final = 1;
    event.t0_ms = std::llround(words.front().start * 1000.0);
    event.t1_ms = std::llround(words.back().end * 1000.0);
    sink_->publish(job.id, std::move(event));
  }

  // A live stream's text so far: the final words, then the open ones and the streaming pass's tail.
  void snapshot(Job& job, std::optional<float> end_of_turn) {
    std::string text = job.text;
    for (const tinyasr::Word& w : job.shown) tinyasr::append(text, w);
    std::string fields = "{\"partial_snapshot\":{\"text\":" + vc::json::quote(text);
    if (job.words) fields += ",\"words\":[" + words_json(job.shown) + "]";
    if (end_of_turn) {  // the end-of-turn head's P(the speaker has finished)
      char p[48];
      std::snprintf(p, sizeof(p), ",\"end_of_turn\":%.3f", *end_of_turn);
      fields += p;
    }
    vc::EventRecord event;
    event.kind = MM_EVENT_TRANSCRIPT;
    event.fields_json = fields + "}}";
    event.t1_ms = static_cast<int64_t>(job.samples * 1000 / tinyasr::kRate);
    sink_->publish(job.id, std::move(event));
  }

  void publish(Job& job, std::vector<tinyasr::Event> events) {
    const float late = static_cast<float>(job.skipped) / tinyasr::kRate;  // the session did not hear the dropped audio
    for (tinyasr::Event& e : events) {
      for (auto* words : {&e.words, &e.tail}) {
        for (tinyasr::Word& w : *words) w.start += late, w.end += late;
      }
    }
    for (const tinyasr::Event& e : events) {
      if (e.kind == tinyasr::Event::kCommit) {
        segment(job, e.words);
        if (job.paragraphs && !e.words.empty()) job.pieces.push_back(e.words);  // for the breaks at the end
        job.shown.clear();
      } else if (e.kind == tinyasr::Event::kPartial) {
        job.shown = e.words;
        job.shown.insert(job.shown.end(), e.tail.begin(), e.tail.end());
        snapshot(job, std::nullopt);
      } else {
        snapshot(job, e.p);
      }
    }
  }

  // Which of the file's languages is spoken, and how sure that is. Empty without speech.
  std::optional<std::pair<int, float>> identify(const float* audio, size_t n, ggml_backend_t backend) {
    std::vector<std::string> codes;
    for (const tinyasr::Lang& l : model_.weights.langs) codes.push_back(l.code);
    const auto found = lid_.loaded()->detect(audio, n, codes, model_.weights.vad, backend);
    if (!found) return std::nullopt;
    return std::pair{model_.language(found->first), found->second};
  }

  // Identifies a live stream's language the way the publisher's page does: once 1, 2, 5, 10 and 20 s of speech are
  // heard, until the answer is sure enough; the last step, or the end of the stream, takes the likeliest. A minute
  // without any speech is dropped, and the wait goes on.
  bool decide_language(Job& job, ggml_backend_t backend, bool closed) {
    static constexpr std::pair<size_t, float> kSteps[] = {{1, .85f}, {2, .75f}, {5, .6f}, {10, .6f}, {20, .6f}};
    constexpr size_t kLast = std::size(kSteps) - 1, kWait = 60 * tinyasr::kRate;
    if (!closed && job.held.size() < job.identify_at) return false;
    const std::vector<float> speech = tinyasr::speech_only(job.held.data(), job.held.size(), model_.weights.vad, 30 * tinyasr::kRate);
    const bool forced = closed || job.held.size() >= kWait;
    const size_t need = kSteps[job.step].first * tinyasr::kRate;
    if (!forced && speech.size() < need) {
      job.identify_at = job.held.size() + tinyasr::kRate / 2;
      return false;
    }
    if (!closed && speech.empty()) {  // only after that minute
      const size_t drop = job.held.size() - tinyasr::kRate;  // speech may be starting in the last second
      job.held.erase(job.held.begin(), job.held.begin() + static_cast<std::ptrdiff_t>(drop));
      job.skipped += drop;
      job.identify_at = job.held.size() + tinyasr::kRate / 2;
      return false;
    }
    const auto found = identify(job.held.data(), job.held.size(), backend);
    if (!forced && (!found || (found->second < kSteps[job.step].second && job.step < kLast))) {
      job.step = std::min(job.step + 1, kLast);
      job.identify_at = job.held.size() + tinyasr::kRate / 2;
      return false;
    }
    job.lang = found ? found->first : 0;  // no speech: nothing will be written
    return true;
  }

  // A recording's pieces with their breaks, as the publisher writes them: a piece that needs the model waits for up to
  // four after it.
  void paragraphs(Job& job, bool all) {
    while (!job.pieces.empty() && (all || job.pieces.size() >= 5 || !job.paragraph.reads_lookahead(job.pieces.front()))) {
      const std::vector<tinyasr::Word> piece = std::move(job.pieces.front());
      job.pieces.pop_front();
      std::vector<tinyasr::Word> after;
      for (const auto& next : job.pieces) after.insert(after.end(), next.begin(), next.end());
      segment(job, job.paragraph.format(*paragraphs_.loaded(), piece, tinyasr::sentence_texts(after), model_.weights.langs[job.lang].code));
    }
  }

  // The end of a live stream: its whole text again, with the breaks the session asks for, as the publisher does.
  // The segments stay as they were sent.
  void finish_paragraphs(Job& job) {
    if (job.pieces.size() < 2) return;
    std::vector<tinyasr::Word> all;
    for (const auto& piece : job.pieces) all.insert(all.end(), piece.begin(), piece.end());
    std::string text;
    for (const tinyasr::Word& w : tinyasr::format_all(*paragraphs_.loaded(), all, model_.weights.langs[job.lang].code)) {
      tinyasr::append(text, w);
    }
    vc::EventRecord event;
    event.kind = MM_EVENT_TRANSCRIPT;  // not final: a caller that joins the final segments does not get the text twice
    event.fields_json = "{\"full_text\":" + vc::json::quote(text) + "}";
    sink_->publish(job.id, std::move(event));
  }

  // The context graph the job's text asks for, if any.
  const tinyasr::ContextGraph* context(Job& job) {
    if (!job.context_text.empty() && !job.context) job.context = model_.decoder.context(job.lang, job.context_text);
    return job.context ? &*job.context : nullptr;
  }

  void recording(Job& job, Runner& runner, const std::vector<float>& pcm, Status* status) {
    if (job.lang < 0) {
      const auto found = identify(pcm.data(), pcm.size(), runner.backend.get());
      job.lang = found ? found->first : 0;  // no speech: nothing will be written
    }
    tinyasr::transcribe(runner.engine, pcm.data(), pcm.size(), job.lang, job.beam, [&](const std::vector<tinyasr::Word>& words) {
      if (!job.paragraphs) {
        segment(job, words);
      } else {
        job.pieces.push_back(words);
        paragraphs(job, false);
      }
      std::lock_guard lock(mutex_);
      if (job.cancellation == MM_OK && job.deadline > 0 && vc::monotonic_ns() >= job.deadline) {
        job.cancellation = MM_ERR_DEADLINE_EXCEEDED;
      }
      if (job.cancellation != MM_OK) *status = Status::Error(job.cancellation, "TinyASR request cancelled");
      return job.cancellation == MM_OK;
    }, context(job));
    if (job.paragraphs && status->ok()) paragraphs(job, true);
  }

  // True when the stream has ended.
  bool stream(Job& job, const std::vector<float>& pcm, bool closed) {
    if (!job.runner) job.runner = std::make_unique<Runner>(model_, make_());
    const std::vector<float>* audio = &pcm;
    if (job.lang < 0) {  // hold the audio until the language is known
      job.held.insert(job.held.end(), pcm.begin(), pcm.end());
      if (!decide_language(job, job.runner->backend.get(), closed)) return false;
      audio = &job.held;
    }
    if (!job.session) {
      job.session = std::make_unique<tinyasr::Session>(job.runner->engine, job.lang,
                                                   tinyasr::SessionOptions{job.beam, job.low_cpu, context(job)});
    }
    publish(job, job.session->push(audio->data(), audio->size()));
    job.held = {};
    if (!closed) return false;
    publish(job, job.session->finish());
    if (job.paragraphs) finish_paragraphs(job);
    return true;
  }

  void done(const Job& job, const Status& status) {
    vc::EventRecord event;
    event.kind = MM_EVENT_DONE;
    event.status = status.code;
    if (!status.ok()) {
      event.has_error = true;
      vc::fill_error(status, &event.error);
    }
    sink_->publish(job.id, std::move(event));
  }

  // Recordings: the recognizer used last, else a new one. Requests that follow each other then use one graph memory,
  // not one for every worker that happens to take them.
  std::unique_ptr<Runner> take() {
    {
      std::lock_guard lock(mutex_);
      if (!idle_.empty()) {
        std::unique_ptr<Runner> runner = std::move(idle_.back());
        idle_.pop_back();
        return runner;
      }
    }
    return std::make_unique<Runner>(model_, make_());
  }

  // A new one is made only when none is idle, so there are never more than the workers that hold them.
  void give(std::unique_ptr<Runner> runner) {
    std::lock_guard lock(mutex_);
    idle_.push_back(std::move(runner));
  }

  // The oldest request a worker can do something for; requests past their deadline count as cancelled.
  std::list<std::shared_ptr<Job>>::iterator next() {
    const int64_t now = vc::monotonic_ns();
    return std::find_if(jobs_.begin(), jobs_.end(), [&](const std::shared_ptr<Job>& job) {
      if (job->busy) return false;
      if (job->cancellation == MM_OK && job->deadline > 0 && now >= job->deadline) job->cancellation = MM_ERR_DEADLINE_EXCEEDED;
      return job->cancellation != MM_OK || job->closed || job->pcm.size() >= kFrame;
    });
  }

  void work() {
    std::unique_lock lock(mutex_);
    for (;;) {
      const auto it = next();
      if (it == jobs_.end()) {
        if (stopping_ && jobs_.empty()) return;
        ready_.wait_for(lock, std::chrono::milliseconds(200));  // wakes for deadlines of quiet streams
        continue;
      }
      const std::shared_ptr<Job> job = *it;
      jobs_.splice(jobs_.end(), jobs_, it);  // streams take turns
      job->busy = true;
      const std::vector<float> pcm = std::move(job->pcm);
      job->pcm.clear();
      const bool closed = job->closed;
      const int32_t cancelled = job->cancellation;
      lock.unlock();
      Status status = Status::Ok();
      bool over = true;
      try {
        if (cancelled != MM_OK) {
          status = Status::Error(cancelled, "TinyASR request cancelled");
        } else if (job->stream) {
          over = stream(*job, pcm, closed);
        } else {
          std::unique_ptr<Runner> runner = take();  // not given back if the recording throws
          if (!runner->reserved) {
            runner->engine.reserve();
            runner->reserved = true;
          }
          recording(*job, *runner, pcm, &status);
          give(std::move(runner));
        }
      } catch (const std::bad_alloc&) {
        status = Status::Error(MM_ERR_GPU_MEMORY_LIMIT, "TinyASR ran out of memory");
      } catch (const std::exception& failure) {
        status = Status::Error(MM_ERR_INTERNAL, failure.what());
      }
      if (over) {
        job->session.reset();
        job->runner.reset();
      }
      lock.lock();
      job->busy = false;
      if (over) {
        jobs_.remove(job);
        lock.unlock();
        done(*job, status);
        lock.lock();
      }
      ready_.notify_one();
    }
  }

  vc::EventSink* sink_;
  const std::function<Backend()> make_;
  const Backend first_;  // holds the weights
  const tinyasr::Model model_;
  Extra<tinyasr::Lid> lid_;  // the language identification file
  Extra<tinyasr::ParagraphModel> paragraphs_;  // the paragraph file
  std::vector<std::unique_ptr<Runner>> idle_;  // under mutex_, the last used at the back
  std::mutex mutex_;
  std::condition_variable ready_;
  std::list<std::shared_ptr<Job>> jobs_;
  bool stopping_ = false;
  std::vector<std::thread> workers_;
};

class Plugin final : public vc::ModelPlugin {
 public:
  const char* name() const override { return "tinyasr"; }
  int32_t task() const override { return MM_TASK_ASR; }
  uint32_t caps() const override { return kCaps | MM_CAP_LANGUAGE_DETECT; }
  bool supports_metal() const override { return true; }  // without it the registry refuses a Metal engine

  Status load(const vc::LoadContext& ctx, std::unique_ptr<vc::ModelInstance>* out) override {
    const char* wanted = nullptr;
    switch (ctx.device_kind) {
      case MM_DEVICE_CPU: break;
      case MM_DEVICE_CUDA: wanted = "CUDA"; break;
      case MM_DEVICE_HIP: wanted = "ROCm"; break;
      case MM_DEVICE_METAL: wanted = "MTL"; break;
      default: return Status::Error(MM_ERR_NO_BACKEND, "TinyASR runs on the CPU, CUDA, ROCm and Metal", "backend");
    }
    if (!ctx.desc || !ctx.desc->pack || !*ctx.desc->pack) {
      return Status::Error(MM_ERR_INVALID_ARGUMENT, "A TinyASR GGUF file is required", "pack");
    }
    vc::json::Value options;
    std::string error;
    if (!vc::json::parse(ctx.options_json, &options, &error) || !options.is_object()) {
      return Status::Error(MM_ERR_INVALID_ARGUMENT, "TinyASR options must be a JSON object", "options");
    }
    const auto* count = options.get("threads");
    const auto* parallel = options.get("batch");
    const auto* lid = options.get("lid");            // the language identification file
    const auto* breaks = options.get("paragraphs");  // the paragraph file
    const auto whole = [](const vc::json::Value* v) { return v->is_number() && v->num >= 1 && v->num <= 1024 && std::floor(v->num) == v->num; };
    if (options.obj.size() != static_cast<size_t>((count != nullptr) + (parallel != nullptr) + (lid != nullptr) + (breaks != nullptr)) ||
        (count && !whole(count)) || (parallel && !whole(parallel)) || (lid && !lid->is_string()) || (breaks && !breaks->is_string())) {
      return Status::Error(MM_ERR_INVALID_ARGUMENT,
                           "TinyASR takes the options threads and batch (whole numbers, 1 to 1024), lid and paragraphs (files)",
                           "options");
    }
    // one thread a request, as the publisher runs; batch requests at a time
    const int threads = count ? static_cast<int>(count->num) : 1;
    const int cores = static_cast<int>(std::max(1u, vc::platform::usable_cpus()));  // a CPU set or quota counts
    const int batch = parallel ? static_cast<int>(parallel->num) : wanted ? 4 : std::max(1, cores / threads);

    mm_cohere_asr::load_backends();  // packaged builds ship each ggml backend as a module
    ggml_backend_dev_t device = nullptr;
    if (wanted) {
      const auto registry = ggml_backend_reg_by_name(wanted);
      if (registry && ctx.device >= 0 && static_cast<size_t>(ctx.device) < ggml_backend_reg_dev_count(registry)) {
        device = ggml_backend_reg_dev_get(registry, static_cast<size_t>(ctx.device));
      }
    } else {
      device = ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_CPU);
    }
    const auto make = [device, threads, cpu = !wanted]() {
      Backend backend(device ? ggml_backend_dev_init(device, nullptr) : nullptr, ggml_backend_free);
      if (!backend) throw std::runtime_error("cannot start the ggml backend");
      if (cpu) {
        const auto set = reinterpret_cast<ggml_backend_set_n_threads_t>(
            ggml_backend_reg_get_proc_address(ggml_backend_dev_backend_reg(device), "ggml_backend_set_n_threads"));
        if (set) set(backend.get(), threads);
      }
      return backend;
    };
    if (!device) {
      return Status::Error(MM_ERR_NO_BACKEND, std::string("TinyASR cannot use ") + (wanted ? wanted : "CPU") + " device " +
                                                  std::to_string(ctx.device) + ". Check the driver or run on the CPU "
                                                  "(multimodal: --device cpu).", "backend");
    }
    try {
      *out = std::make_unique<Instance>(ctx.sink, ctx.desc->pack, lid ? lid->str : std::string(),
                                        breaks ? breaks->str : std::string(), make, batch);
      return Status::Ok();
    } catch (const std::bad_alloc&) {
      return Status::Error(MM_ERR_GPU_MEMORY_LIMIT, "Not enough memory for the TinyASR weights", "backend");
    } catch (const std::exception& failure) {
      return Status::Error(MM_ERR_INTEGRITY, failure.what(), "pack");
    }
  }
};

}  // namespace

MM_DECLARE_PLUGINS(tinyasr) {
  static Plugin plugin;
  registry.add(&plugin);
}

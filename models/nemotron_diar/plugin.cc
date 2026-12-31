// The nemotron-3-diarization plugin: who speaks when, offline and streamed. Each speaker turn is one final transcript
// segment with a "speaker" field. One worker thread batches one step of every request that has audio ready.
#include "../cohere_asr/cpu_backend.h"
#include "../nemotron_asr/host.h"
#include "attention.h"
#include "model.h"
#include "turns.h"

#include "vc/audio.h"
#include "../../core/src/registry/json_lite.h"
#include "vc/model.h"
#include "vc/platform.h"
#include "vc/registry.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <cstdio>
#include <list>
#include <mutex>
#include <new>
#include <stdexcept>
#include <thread>
#include <tuple>
#include <vector>

namespace {

using vc::Status;
using mm_diar::kDim;
using mm_diar::kSpeakers;
using mm_diar::kStack;
using mm_diar::kStacked;
using mm_nemotron::kHalfWindow;
using mm_nemotron::kHop;
using mm_nemotron::kSampleRate;

constexpr uint32_t kCaps = MM_CAP_ASR | MM_CAP_AUDIO_STREAM_IN | MM_CAP_SEGMENT_TIMESTAMPS;
constexpr size_t kMaxSamples = 4ull * 3600 * kSampleRate;
constexpr size_t kMaxBacklog = 30ull * 60 * kSampleRate;  // live audio that may wait to be scored
constexpr int64_t kBatchFrames = 16384;  // 80 ms frames of all windows in one pass, which bounds the activations

// The publisher's chunk, look-ahead, FIFO and cache update sizes, in 80 ms frames. The asr_la ones are audio.cpp's:
// one Nemotron ASR chunk of 1 + N frames per step at ASR look-ahead N, and no right context.
struct Preset {
  const char* name;
  int chunk, right, fifo, update;
};
constexpr Preset kPresets[] = {{"very_high", 340, 40, 40, 300},  // the publisher's offline pass
                               {"low", 9, 4, 264, 222},          // 1.04 s of audio per step
                               {"very_low", 6, 2, 264, 222},     // 0.64 s
                               {"ultra_low", 3, 1, 264, 222},    // 0.32 s
                               {"asr_la0", 1, 0, 264, 222},      // 0.08 s, the publisher's lowest
                               {"asr_la3", 4, 0, 264, 222},      // 0.32 s
                               {"asr_la6", 7, 0, 264, 222},      // 0.56 s
                               {"asr_la13", 14, 0, 264, 222}};   // 1.12 s

struct Settings {
  mm_diar::Geometry geometry;
  mm_diar::PostProcessing post;
  bool probabilities = false;  // report the speaker probabilities of every frame
  bool embeddings = false;     // report the pre-encoded vector of every 80 ms frame
  bool exact = false;          // F32 attention (model.h); the model option until the request says otherwise
};

struct Job {
  explicit Job(const Settings& settings)
      : settings(settings), cache(settings.geometry), turns(settings.post) {}

  uint64_t id = 0;
  int64_t deadline = 0;
  bool stream = false, closed = false, partial = false;
  int32_t format = MM_AUDIO_IN_PCM_F32;
  std::vector<float> pcm;  // 16 kHz mono; a live stream drops what it has scored
  int64_t base = 0;        // samples dropped from the front of pcm
  int64_t samples() const { return base + static_cast<int64_t>(pcm.size()); }
  int32_t cancellation = MM_OK;
  // The worker's own.
  const Settings settings;
  mm_diar::SpeakerCache cache;
  mm_diar::Turns turns;
  int64_t past = 0;                  // encoder frames scored
  std::vector<mm_diar::Turn> found;  // turns held until a whole recording is scored
  std::vector<float> probabilities;  // kSpeakers per frame, when asked for
  std::vector<float> embeddings;     // kDim per 80 ms frame, when asked for
  int segments = 0;                  // turns published
};

// One forward pass of a request, in encoder frames unless said otherwise.
struct Step {
  int fresh = 0, chunk = 0, pad = 0;  // new frames, of which chunk are scored; the last pad frames are padding
  int64_t mel = 0, emit = 0;          // 10 ms frames that have audio, and that are reported
  bool last = false;                  // nothing follows, so the speaker cache need not be updated
};

// The next pass the request's audio allows. False while it waits for audio, or when all of it is scored.
bool next_step(const Job& job, Step* step) {
  const mm_diar::Geometry& g = job.settings.geometry;
  const int64_t n = job.samples(), at = job.past * kStack, valid = n / kHop;
  *step = {};
  if (!job.stream) {
    if (at >= valid) return false;
    // The publisher encodes 1 + valid mel frames, the last one zeroed, and nothing attends to a stacked frame that
    // starts with it.
    const int64_t total = valid / kStack + 1;
    step->chunk = static_cast<int>(std::min<int64_t>(g.chunk, total - job.past));
    step->fresh = static_cast<int>(std::min<int64_t>(g.chunk + g.right, total - job.past));
    step->pad = job.past + step->fresh == total && valid % kStack == 0 ? 1 : 0;
    step->mel = std::min<int64_t>(int64_t{step->fresh} * kStack, valid - at);
    step->emit = std::min<int64_t>(int64_t{step->chunk} * kStack, valid - at);
    step->last = at + int64_t{step->chunk} * kStack >= valid;
    return true;
  }
  // A live stream cuts its audio where the publisher's processor does: a chunk and its look-ahead, or at the end of
  // the stream all that is left.
  const int64_t frames = int64_t{g.chunk + g.right} * kStack;
  const int64_t needed = at == 0 ? (frames - 1) * kHop + kHalfWindow : (at + frames) * kHop + 144;
  if (n >= needed) {
    step->chunk = g.chunk;
    step->fresh = g.chunk + g.right;
    step->mel = frames;
    step->emit = int64_t{g.chunk} * kStack;
    return true;
  }
  if (!job.closed || at >= valid) return false;
  step->chunk = step->fresh = static_cast<int>((valid - at + kStack - 1) / kStack);
  step->mel = step->emit = valid - at;
  step->last = true;
  return true;
}

Status invalid_control(const std::string& what) { return Status::Error(MM_ERR_INVALID_REQUEST, what, "control"); }

Status read_controls(const char* text, bool stream, Settings* out) {
  vc::json::Value control;
  control.type = vc::json::Value::Type::Object;
  std::string error;
  if (text && *text && (!vc::json::parse(text, &control, &error) || !control.is_object())) {
    return invalid_control("control must be a JSON object");
  }
  const Preset* preset = &kPresets[stream ? 1 : 0];
  if (const auto* latency = control.get("latency")) {
    preset = nullptr;
    for (const Preset& p : kPresets) {
      if (latency->is_string() && latency->str == p.name) preset = &p;
    }
    if (!preset) {
      return invalid_control("latency must be very_high, low, very_low, ultra_low, asr_la0, asr_la3, asr_la6 or asr_la13");
    }
  }
  mm_diar::Geometry& g = out->geometry;
  g = {preset->chunk, preset->right, preset->fifo, preset->update, g.cache};
  mm_diar::PostProcessing& post = out->post;
  struct Whole {
    const char* key;
    int* value;
    int low, high;
  };
  const Whole whole[] = {{"chunk_length", &g.chunk, 1, 2048},      {"right_context", &g.right, 0, 2048},
                         {"fifo_length", &g.fifo, 0, 2048},        {"update_period", &g.update, 1, 2048},
                         {"cache_length", &g.cache, 16, 2048},     {"frame_ms", &post.frame_ms, 10, 1000}};
  struct Real {
    const char* key;
    double* value;
    double low, high;
  };
  const Real real[] = {{"onset", &post.onset, 0, 1},
                       {"offset", &post.offset, 0, 1},
                       {"pad_onset", &post.pad_onset, -10, 10},
                       {"pad_offset", &post.pad_offset, -10, 10},
                       {"min_duration_on", &post.min_duration_on, 0, 600},
                       {"min_duration_off", &post.min_duration_off, 0, 600}};
  for (const auto& [key, value] : control.obj) {
    if (key == "latency") continue;
    if (key == "attention") {
      if (!value.is_string() || (value.str != "flash" && value.str != "exact")) {
        return invalid_control("attention must be flash or exact");
      }
      out->exact = value.str == "exact";
      continue;
    }
    if (key == "frame_probabilities") {
      if (!value.is_bool()) return invalid_control("frame_probabilities must be true or false");
      out->probabilities = value.b;
      continue;
    }
    if (key == "frame_embeddings") {
      if (!value.is_bool()) return invalid_control("frame_embeddings must be true or false");
      if (value.b && stream) return invalid_control("frame_embeddings needs a whole recording, not a live stream");
      out->embeddings = value.b;
      continue;
    }
    if (key == "filter_speech_first") {
      if (!value.is_bool()) return invalid_control("filter_speech_first must be true or false");
      post.speech_first = value.b;
      continue;
    }
    bool known = false;
    for (const Whole& w : whole) {
      if (key != w.key) continue;
      known = true;
      if (!value.is_number() || value.num < w.low || value.num > w.high || std::floor(value.num) != value.num) {
        return invalid_control(key + " must be a whole number from " + std::to_string(w.low) + " to " +
                               std::to_string(w.high));
      }
      *w.value = static_cast<int>(value.num);
    }
    for (const Real& r : real) {
      if (key != r.key) continue;
      known = true;
      if (!value.is_number() || !(value.num >= r.low && value.num <= r.high)) {
        return invalid_control(key + " must be a number from " + std::to_string(static_cast<int>(r.low)) + " to " +
                               std::to_string(static_cast<int>(r.high)));
      }
      *r.value = value.num;
    }
    if (!known) return invalid_control("unknown control '" + key + "'");
  }
  if (post.frame_ms % 10) return invalid_control("frame_ms must be a multiple of 10");
  return Status::Ok();
}

// One request's part in a pass: what it computes and the audio that needs.
struct Work {
  std::shared_ptr<Job> job;
  Step step;
  std::vector<float> audio;
  int64_t first_sample = 0;
};

class Instance final : public vc::ModelInstance {
 public:
  Instance(vc::EventSink* sink, const std::filesystem::path& path, int threads, int batch, bool exact,
           ggml_backend_t backend)
      : sink_(sink), model_(path, threads, backend),
        cpu_(ggml_backend_dev_type(ggml_backend_get_device(backend)) == GGML_BACKEND_DEVICE_TYPE_CPU), exact_(exact),
        // Four requests a pass (batch 0: not set). A larger GPU batch spills the activations out of the L2 cache, and on
        // a CPU four give the worker's threads enough work in each graph node (short uploads only, see work()).
        // Exact attention by separate matrix multiplies gains nothing.
        batch_(batch ? batch : 4), exact_batch_(batch ? batch : !cpu_ && mm_diar::kFusedF32 ? 4 : 1),
        worker_([this] { work(); }) {}
  ~Instance() override { shutdown(); }

  void info(mm_model_info* out) const override {
    out->task = MM_TASK_ASR;
    out->sample_rate = kSampleRate;
    out->caps = kCaps;
  }

  Status asr_submit(const vc::RequestHandle& handle, const mm_asr_params& params) override {
    std::shared_ptr<Job> job;
    if (Status s = make_job(handle, params, false, &job); !s.ok()) return s;
    std::vector<float> pcm;
    int rate = params.sample_rate;
    if (params.input == MM_AUDIO_IN_ENCODED) {
      std::string error;
      if (!vc::decode_wav({static_cast<const char*>(params.audio), params.audio_len}, &pcm, &rate, &error)) {
        return Status::Error(MM_ERR_UNSUPPORTED_AUDIO_FORMAT, "Nemotron accepts PCM WAV in the native CLI", "audio");
      }
      if (!error.empty()) return Status::Error(MM_ERR_INVALID_AUDIO, error, "audio");
    } else if (Status s = mm_nemotron::append_pcm(params.input, params.audio, params.audio_len, &pcm); !s.ok()) {
      return s;
    }
    if (rate < 8000 || rate > 48000 || pcm.size() * 40 < static_cast<size_t>(rate)) {
      return Status::Error(MM_ERR_INVALID_AUDIO, "Nemotron expects at least 25 milliseconds at 8 to 48 kHz", "audio");
    }
    if (pcm.size() / static_cast<size_t>(rate) >= kMaxSamples / kSampleRate) {
      return Status::Error(MM_ERR_AUDIO_TOO_LONG, "audio is longer than four hours", "audio");
    }
    job->pcm = rate == kSampleRate ? std::move(pcm) : vc::resample(pcm, rate, kSampleRate);
    job->closed = true;
    return enqueue(std::move(job));
  }

  Status asr_stream_open(const vc::RequestHandle& handle, const mm_asr_params& params) override {
    if (params.input != MM_AUDIO_IN_PCM_F32 && params.input != MM_AUDIO_IN_PCM_S16) {
      return Status::Error(MM_ERR_UNSUPPORTED_AUDIO_FORMAT, "Nemotron streams take f32 or s16 PCM", "audio");
    }
    if (params.sample_rate != kSampleRate) {
      return Status::Error(MM_ERR_INVALID_AUDIO, "Nemotron streams take 16 kHz audio", "sample_rate");
    }
    std::shared_ptr<Job> job;
    if (Status s = make_job(handle, params, true, &job); !s.ok()) return s;
    job->format = params.input;
    return enqueue(std::move(job));
  }

  Status asr_stream_feed(uint64_t id, const void* audio, size_t len) override {
    std::lock_guard lock(mutex_);
    Job* job = open_stream(id);
    if (!job) return Status::Error(MM_ERR_INVALID_HANDLE, "unknown stream");
    if (job->closed) return Status::Error(MM_ERR_INPUT_ALREADY_CLOSED, "stream already finalized", "audio");
    std::vector<float> pcm;
    if (Status s = mm_nemotron::append_pcm(job->format, audio, len, &pcm); !s.ok()) return s;
    if (static_cast<size_t>(job->samples()) + pcm.size() > kMaxSamples) {
      return Status::Error(MM_ERR_AUDIO_TOO_LONG, "audio is longer than four hours", "audio");
    }
    if (job->pcm.size() + pcm.size() > kMaxBacklog) {
      return Status::Error(MM_ERR_AUDIO_TOO_LONG, "more than 30 minutes of audio is waiting; send it more slowly", "audio");
    }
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
    ready_.notify_one();
    return Status::Ok();
  }

  void shutdown() override {
    {
      std::lock_guard lock(mutex_);
      if (stopping_) return;
      stopping_ = true;
      for (auto& job : jobs_) job->cancellation = MM_ERR_CANCELLED;
    }
    ready_.notify_one();
    worker_.join();
  }

 private:
  Job* open_stream(uint64_t id) {
    for (auto& job : jobs_) {
      if (job->id == id && job->stream) return job.get();
    }
    return nullptr;
  }

  Status make_job(const vc::RequestHandle& handle, const mm_asr_params& params, bool stream, std::shared_ptr<Job>* out) {
    if (params.task != MM_ASR_TRANSCRIBE || params.temperature != 0 || (params.prompt && *params.prompt) ||
        (params.language && *params.language) || params.beam_size > 1 || params.timestamps == MM_TIMESTAMPS_WORD) {
      return unsupported("Diarization with a language, prompt, translation, sampling, beam search or word timestamps");
    }
    Settings settings;
    settings.exact = exact_;
    if (Status s = read_controls(params.control_json, stream, &settings); !s.ok()) return s;
    auto job = std::make_shared<Job>(settings);
    job->id = handle.id;
    job->deadline = params.deadline_ns;
    job->stream = stream;
    job->partial = stream || (params.flags & MM_REQ_PARTIAL_TEXT) != 0;
    *out = std::move(job);
    return Status::Ok();
  }

  Status enqueue(std::shared_ptr<Job> job) {
    std::lock_guard lock(mutex_);
    if (stopping_) return Status::Error(MM_ERR_NOT_READY, "Nemotron is shutting down");
    jobs_.push_back(std::move(job));
    ready_.notify_one();
    return Status::Ok();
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

  void work() {
    std::unique_lock lock(mutex_);
    std::vector<std::pair<std::shared_ptr<Job>, Status>> finished;
    std::vector<Work> batch;
    for (;;) {
      const int64_t now = vc::monotonic_ns();
      batch.clear();
      int64_t widest = 0, narrowest = 0;
      for (auto it = jobs_.begin(); it != jobs_.end();) {
        Job& each = **it;
        if (each.cancellation == MM_OK && each.deadline > 0 && now >= each.deadline) {
          each.cancellation = MM_ERR_DEADLINE_EXCEEDED;
        }
        Step next;
        const bool ready = next_step(each, &next);
        if (each.cancellation != MM_OK || (each.closed && !ready)) {
          finished.emplace_back(*it, each.cancellation != MM_OK
                                         ? Status::Error(each.cancellation, "Nemotron request cancelled")
                                         : Status::Ok());
          it = jobs_.erase(it);
          continue;
        }
        // The first request with work is always taken; others join while the padded windows stay in the budget.
        const auto count = static_cast<int64_t>(batch.size());
        const int64_t own = int64_t{each.cache.frames()} + next.fresh;
        const int64_t window = std::max(widest, own), narrow = count ? std::min(narrowest, own) : own;
        // A pass has one kind of attention. On a CPU only uploads with short windows of one size share one: past 256
        // frames (20 s), or with more than an eighth of padding, sharing is slower than one by one, and a live stream
        // that waits for a shared pass lags more without the box holding more streams.
        const bool exact = each.settings.exact;
        const bool fits = count == 0 || (batch.front().job->settings.exact == exact &&
                                         (!cpu_ || (!each.stream && !batch.front().job->stream && window <= 256 &&
                                                    narrow * 8 >= window * 7)));
        if (ready && count < (exact ? exact_batch_ : batch_) &&
            (count == 0 || (fits && window * (count + 1) <= kBatchFrames))) {
          batch.push_back({*it, next, {}, 0});
          widest = window;
          narrowest = narrow;
        }
        ++it;
      }
      if (finished.empty() && batch.empty()) {
        if (stopping_ && jobs_.empty()) return;
        ready_.wait_for(lock, std::chrono::milliseconds(200));  // wakes for deadlines of quiet streams
        continue;
      }
      for (Work& item : batch) {
        Job& job = *item.job;
        // A served request goes to the back of the line.
        jobs_.splice(jobs_.end(), jobs_, std::find(jobs_.begin(), jobs_.end(), item.job));
        // The samples the step's mel frames read, and one before them for the pre-emphasis.
        const int64_t at = job.past * kStack;
        item.first_sample = std::clamp<int64_t>(at * kHop - kHalfWindow - 1, 0, job.samples());
        const int64_t end =
            std::clamp<int64_t>((at + item.step.mel - 1) * kHop + kHalfWindow, item.first_sample, job.samples());
        item.audio.assign(job.pcm.begin() + (item.first_sample - job.base), job.pcm.begin() + (end - job.base));
        if (job.stream) {  // no later window starts before this one
          job.pcm.erase(job.pcm.begin(), job.pcm.begin() + (item.first_sample - job.base));
          job.base = item.first_sample;
        }
      }
      lock.unlock();
      for (const auto& [each, status] : finished) finish(*each, status);
      finished.clear();
      if (!batch.empty()) {
        try {
          forward(batch);
        } catch (const std::exception& error) {
          const auto status = Status::Error(MM_ERR_TRANSCRIPTION_FAILED, error.what());
          lock.lock();
          for (const Work& item : batch) {
            jobs_.remove(item.job);
            done(*item.job, status);
          }
          continue;
        }
      }
      lock.lock();
    }
  }

  // One forward pass over one step of each request in the batch.
  void forward(std::vector<Work>& batch) {
    std::vector<std::vector<float>> mel(batch.size()), cached(batch.size());
    std::vector<mm_diar::Model::Pass> passes(batch.size());
    {
      // std::jthread, which Xcode 16.4's libc++ lacks.
      struct Joined : std::thread {
        using std::thread::thread;
        Joined(Joined&&) = default;
        ~Joined() {
          if (joinable()) join();
        }
      };
      std::vector<Joined> front;  // one per further request: the model waits for the slowest, not for the sum
      for (size_t b = 0; b < batch.size(); ++b) {
        const Work& item = batch[b];
        mel[b].assign(static_cast<size_t>(item.step.fresh) * kStacked, 0.f);
        cached[b] = item.job->cache.state();
        const auto mel_of = [&item, to = mel[b].data()] {
          mm_nemotron::log_mel(item.audio.data(), item.first_sample, static_cast<int64_t>(item.audio.size()),
                               item.job->past * kStack, item.step.mel, to);
        };
        if (b + 1 < batch.size()) front.emplace_back(mel_of);
        else mel_of();
        passes[b] = {cached[b], mel[b], item.step.pad};
      }
    }  // waits for them
    model_.run(passes, batch.front().job->settings.exact);
    for (size_t b = 0; b < batch.size(); ++b) {
      score(*batch[b].job, batch[b].step, cached[b].size() / kDim, passes[b]);
    }
  }

  // Updates a request's speaker cache and turns from the model's answer for its step.
  void score(Job& job, const Step& step, size_t old, mm_diar::Model::Pass& pass) {
    std::vector<float>& probs = pass.logits;
    for (float& p : probs) p = 1.f / (1.f + std::exp(-p));

    if (job.settings.embeddings) {  // the frames this step scored; the look-ahead comes again in the next
      job.embeddings.insert(job.embeddings.end(), pass.embeds.begin(),
                            pass.embeds.begin() + static_cast<std::ptrdiff_t>(step.chunk) * kDim);
    }
    const size_t scored = old + static_cast<size_t>(step.chunk);
    if (!step.last) {
      // The cache scores frames by the mean probability of their 10 ms frames.
      std::vector<float> pooled(scored * kSpeakers, 0.f);
      for (size_t t = 0; t < scored * kStack; ++t) {
        for (int k = 0; k < kSpeakers; ++k) pooled[t / kStack * kSpeakers + k] += probs[t * kSpeakers + k];
      }
      for (float& p : pooled) p /= kStack;
      job.cache.update({pass.embeds.data(), static_cast<size_t>(step.chunk) * kDim}, pooled, model_.silence());
    }
    std::vector<mm_diar::Turn> closed;
    job.turns.add({probs.data() + old * kStack * kSpeakers, static_cast<size_t>(step.emit) * kSpeakers}, &closed,
                  job.settings.probabilities ? &job.probabilities : nullptr);
    job.past += step.chunk;
    if (!job.partial) {
      job.found.insert(job.found.end(), closed.begin(), closed.end());
      return;
    }
    for (const auto& turn : closed) publish(job, turn, true);
    if (job.stream) {
      for (const auto& turn : job.turns.open()) publish(job, turn, false);
      vc::EventRecord known;  // also while nobody talks: no turn that ends before this comes any more
      known.kind = MM_EVENT_TRANSCRIPT;
      known.fields_json = "{\"turns_known\":true}";
      known.t1_ms = job.past * kStack * 10;
      sink_->publish(job.id, std::move(known));
    }
  }

  // A final segment, or what a live stream knows so far about a speaker who is still talking: the latter has no text,
  // which would be taken for a transcript delta.
  void publish(Job& job, const mm_diar::Turn& turn, bool final) {
    const std::string speaker = "speaker_" + std::to_string(turn.speaker);
    vc::EventRecord event;
    event.kind = MM_EVENT_TRANSCRIPT;
    event.fields_json = "{\"speaker\":\"" + speaker + "\"}";
    event.t0_ms = turn.start_ms;
    event.t1_ms = turn.end_ms;
    if (final) {
      event.text = speaker;
      event.is_final = 1;
      event.segment_index = job.segments++;
    }
    sink_->publish(job.id, std::move(event));
  }

  void finish(Job& job, const Status& status) {
    if (status.ok()) {
      job.turns.finish(&job.found, job.settings.probabilities ? &job.probabilities : nullptr);
      std::sort(job.found.begin(), job.found.end(), [](const mm_diar::Turn& a, const mm_diar::Turn& b) {
        return std::tie(a.start_ms, a.speaker) < std::tie(b.start_ms, b.speaker);
      });
      for (const auto& turn : job.found) publish(job, turn, true);
      if (job.settings.probabilities) publish_probabilities(job);
      if (job.settings.embeddings) publish_embeddings(job);
    }
    done(job, status);
  }

  // What the pre-encoder made of each 80 ms of audio, the input of the transformer and of the speaker cache: the
  // model's internal features, not a voice's identity. The values go as bytes, little-endian float32, frames x kDim.
  void publish_embeddings(const Job& job) {
    // As audio.cpp counts them: a last part shorter than 80 ms has no vector.
    const size_t frames = std::min(job.embeddings.size() / kDim, static_cast<size_t>(job.samples() / (kStack * kHop)));
    vc::EventRecord event;
    event.kind = MM_EVENT_TRANSCRIPT;
    event.fields_json = "{\"frame_embeddings\":{\"frames\":" + std::to_string(frames) + ",\"dim\":" + std::to_string(kDim) +
                        ",\"frame_ms\":" + std::to_string(kStack * 10) + "}}";
    const auto* bytes = reinterpret_cast<const uint8_t*>(job.embeddings.data());
    event.data.assign(bytes, bytes + frames * kDim * sizeof(float));
    event.is_final = 1;
    sink_->publish(job.id, std::move(event));
  }

  // One row per frame_ms, speaker_0 first. It is not a segment: it has no text.
  void publish_probabilities(const Job& job) {
    std::string rows = "{\"frame_probabilities\":[";
    for (size_t i = 0; i < job.probabilities.size(); ++i) {
      char number[16];
      std::snprintf(number, sizeof(number), "%.4f", job.probabilities[i]);
      if (i % kSpeakers == 0) rows += i ? ",[" : "[";
      else rows += ',';
      rows += number;
      if (i % kSpeakers == kSpeakers - 1) rows += ']';
    }
    vc::EventRecord event;
    event.kind = MM_EVENT_TRANSCRIPT;
    event.fields_json = rows + "]}";
    event.is_final = 1;
    sink_->publish(job.id, std::move(event));
  }

  vc::EventSink* sink_;
  mm_diar::Model model_;
  const bool cpu_, exact_;
  const int batch_, exact_batch_;  // requests a pass may hold, with flash and with exact attention
  std::mutex mutex_;
  std::condition_variable ready_;
  std::list<std::shared_ptr<Job>> jobs_;
  bool stopping_ = false;
  std::thread worker_;
};

class Plugin final : public vc::ModelPlugin {
 public:
  const char* name() const override { return "nemotron-3-diarization"; }
  int32_t task() const override { return MM_TASK_ASR; }
  uint32_t caps() const override { return kCaps; }
  bool supports_metal() const override { return true; }

  Status load(const vc::LoadContext& ctx, std::unique_ptr<vc::ModelInstance>* out) override {
    const char* wanted = nullptr;  // the ggml registry of the GPU asked for
    switch (ctx.device_kind) {
      case MM_DEVICE_CPU: break;
      case MM_DEVICE_CUDA: wanted = "CUDA"; break;
      case MM_DEVICE_HIP: wanted = "ROCm"; break;
      case MM_DEVICE_METAL: wanted = "MTL"; break;
      default:
        return Status::Error(MM_ERR_NO_BACKEND, "Nemotron diarization runs on the CPU, CUDA, ROCm or Metal", "backend");
    }
    if (!ctx.desc || !ctx.desc->pack || !*ctx.desc->pack) {
      return Status::Error(MM_ERR_INVALID_ARGUMENT, "A Nemotron GGUF pack is required", "pack");
    }
    vc::json::Value options;
    std::string error;
    if (!vc::json::parse(ctx.options_json, &options, &error) || !options.is_object()) {
      return Status::Error(MM_ERR_INVALID_ARGUMENT, "Nemotron options must be a JSON object", "options");
    }
    int threads = mm_nemotron::default_threads();
    int batch = 0;  // 0: the default below
    bool exact = false;
    const auto whole = [](const vc::json::Value& v) {
      return v.is_number() && v.num >= 1 && v.num <= 256 && std::floor(v.num) == v.num;
    };
    for (const auto& [key, value] : options.obj) {
      if (key == "threads" && whole(value)) {
        threads = static_cast<int>(value.num);
      } else if (key == "batch" && whole(value)) {
        batch = static_cast<int>(value.num);
      } else if (key == "attention" && value.is_string() && (value.str == "flash" || value.str == "exact")) {
        exact = value.str == "exact";
      } else {
        return Status::Error(MM_ERR_INVALID_ARGUMENT,
                             "Nemotron diarization takes threads and batch (1 to 256) and attention (flash or exact)",
                             "options");
      }
    }

    // Release packages build ggml with its backends as modules: load them before looking one up.
    mm_cohere_asr::load_backends();
    ggml_backend_t backend = nullptr;
    if (!wanted) {
      backend = mm_cohere_asr::init_cpu_backend();
    } else if (const auto registry = ggml_backend_reg_by_name(wanted);
               registry && ctx.device >= 0 && static_cast<size_t>(ctx.device) < ggml_backend_reg_dev_count(registry)) {
      backend = ggml_backend_dev_init(ggml_backend_reg_dev_get(registry, static_cast<size_t>(ctx.device)), nullptr);
    }
    if (!backend) {
      return Status::Error(MM_ERR_NO_BACKEND,
                           std::string("Nemotron cannot use ") + (wanted ? wanted : "CPU") + " device " +
                               std::to_string(ctx.device) + ". Check the driver or "
                               "run on the CPU (multimodal: --device cpu).",
                           "backend");
    }
    try {
      *out = std::make_unique<Instance>(ctx.sink, std::filesystem::path(reinterpret_cast<const char8_t*>(ctx.desc->pack)),
                                        threads, batch, exact, backend);
      return Status::Ok();
    } catch (const std::bad_alloc&) {
      return Status::Error(MM_ERR_GPU_MEMORY_LIMIT, "Not enough memory for the Nemotron weights", "backend");
    } catch (const std::exception& failure) {
      return Status::Error(MM_ERR_INTEGRITY, failure.what(), "pack");
    }
  }
};

}  // namespace

MM_DECLARE_PLUGINS(nemotron_diar) {
  static Plugin plugin;
  registry.add(&plugin);
}

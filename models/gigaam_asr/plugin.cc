// The GigaAM plugins. One thread batches the recordings that are waiting, of similar length, through the encoder; a
// second one runs the greedy search of the batch before, so a GPU does not wait for it. Recordings longer than the
// encoder takes are first cut at pauses by the publisher's speech detector. Recordings that go on are heard in chunks, all
// that have one waiting at once, between the batches of the others.
#include "model.h"
#include "script.h"
#include "segments.h"
#include "../cohere_asr/cpu_backend.h"
#include "../nemotron_asr/host.h"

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
#include <cstdlib>
#include <cstring>
#include <exception>
#include <future>
#include <list>
#include <mutex>
#include <new>
#include <optional>
#include <span>
#include <stdexcept>
#include <thread>
#include <tuple>
#include <vector>

#ifdef __linux__
#include <sched.h>
#endif

namespace {

using vc::Status;
using namespace mm_gigaam;

constexpr uint32_t kCaps = MM_CAP_ASR | MM_CAP_CROSS_REQUEST_BATCHING;
constexpr size_t kMaxSamples = 4ull * 3600 * kSampleRate;
constexpr int kGpuBatch = 64, kCpuBatch = 1;  // recordings encoded together
// Encoder frames of a batch, padding included. More of them no longer fit a GPU's cache and take longer each.
constexpr int kBatchFrames = 2048;
constexpr int kDetectorBatch = 32;            // windows of 10 seconds
constexpr int kLiveBatch = 64, kLiveFrames = 128;  // recordings that go on: how many at once, and encoder frames of each
constexpr int64_t kBacklog = 30 * 60 * 100;        // mel frames that may wait to be heard
constexpr double kFrame = 0.04, kPause = 1;        // seconds: an encoder frame, and a silence that ends a passage

// A part of a recording that the encoder takes at once.
struct Part {
  double start, end;  // seconds
  int64_t first, samples;
  std::vector<float> mel{};
  int frames = 0;
  std::string text{}, words{};  // words: JSON objects, comma separated
  bool done = false;
};

struct Request {
  uint64_t id = 0;
  int64_t deadline = 0;
  int32_t cancellation = MM_OK;
  bool words = false;
  int head = 0;                 // of the model's writers
  int chunk = 0;                // encoder frames that are heard together, or 0 for all
  std::string spoken;           // the language that was asked for
  std::vector<float> language;  // and its embedding
};

// A whole recording.
struct Job : Request {
  Segmentation cuts;
  std::vector<float> pcm;  // 16 kHz mono; freed once every part's features are taken
  size_t unread = 0;       // the parts whose features are not
  double seconds = 0;
  bool listening = false;  // the detector has not heard it all
  std::vector<float> speech;
  std::vector<Part> parts;
  size_t published = 0;
  bool over = false;
};

// A recording that goes on.
struct Live : Request {
  int32_t format = MM_AUDIO_IN_PCM_F32;
  bool closed = false;
  int64_t samples = 0;     // of all that came
  std::vector<float> pcm;  // the last of them, which no mel frame begins after
  std::vector<float> mel;  // from frame `first` on
  int64_t first = 0;
  int64_t ready() const {  // encoder frames that can be heard
    const int64_t frames = first + static_cast<int64_t>(mel.size()) / kMels;
    return (closed ? encoder_frames(static_cast<int>(frames)) : frames / 4) - past;
  }
  // The worker's own.
  int64_t past = 0;  // encoder frames that were heard
  Stream stream;
  Transducer::State state;
  int label = -1;  // a CTC head's last one
  std::optional<Script> script;
  size_t sent = 0;  // bytes of its text
  int passage = 0;
};

// What a step hears of one of them, copied so that audio can keep coming.
struct Heard {
  std::shared_ptr<Live> live;
  std::vector<float> mel{};  // kEarlier frames before those that are new, as far as there are
  int before = 0, frames = 0;
};

struct Item {
  std::shared_ptr<Job> job;
  size_t part;
  int64_t turn;  // the lowest is next, then the oldest: the parts of long recordings take turns with whole short ones
  Part& get() const { return job->parts[part]; }
};

struct Batch {
  std::vector<Item> items;
  std::vector<float> frames[2];  // for each head
  int stride = 0;
};

// How many go through the encoder at once: half as many after the device, which others use too, had no memory for them, and
// more again while there is enough.
struct Limit {
  explicit Limit(int count) : most(count), now(count) {}
  void failed(size_t count) {
    now = std::max(1, static_cast<int>(count) / 2);
    worked_ = 0;
  }
  void worked() {
    if (now == most || ++worked_ < 16) return;
    now = std::min(most, 2 * now);
    worked_ = 0;
  }
  const int most;
  int now;

 private:
  int worked_ = 0;
};

// One row of what the encoder gave, and what a head reads there.
struct Reading {
  int head, count;                      // encoder frames
  Transducer::State* state = nullptr;  // of a recording that goes on, or its last label
  int* label = nullptr;
  std::vector<Token> tokens{};
};

class Instance final : public vc::ModelInstance {
 public:
  Instance(vc::EventSink* sink, const std::string& name, const std::filesystem::path& path, const std::vector<std::string>& languages,
           int threads, int batch, std::future<ggml_backend_t> device, bool blas)
      : sink_(sink), languages_(languages), model_(name, path, threads, std::move(device), blas), batch_(batch),
        encoder_([this] { encode(); }) {
    if (pipelined()) searcher_ = std::thread([this] { search(); });
  }
  ~Instance() override { shutdown(); }

  void info(mm_model_info* out) const override {
    out->task = MM_TASK_ASR;
    out->sample_rate = kSampleRate;
    out->caps = kCaps | (model_.live() ? MM_CAP_AUDIO_STREAM_IN : 0);
  }

  Status asr_submit(const vc::RequestHandle& handle, const mm_asr_params& params) override {
    auto job = std::make_shared<Job>();
    if (Status s = read(handle, params, job.get(), &job->cuts); !s.ok()) return s;
    std::vector<float> pcm;
    std::span<const float> samples = in_place(params);
    int rate = params.sample_rate;
    if (samples.empty()) {
      if (Status s = decode(params, &pcm, &rate); !s.ok()) return s;
      samples = pcm;
    }
    if (rate < 8000 || rate > 48000 || samples.size() * 40 < static_cast<size_t>(rate)) {
      return Status::Error(MM_ERR_INVALID_AUDIO, "GigaAM expects at least 25 milliseconds at 8 to 48 kHz", "audio");
    }
    if (samples.size() / static_cast<size_t>(rate) >= kMaxSamples / kSampleRate) {
      return Status::Error(MM_ERR_AUDIO_TOO_LONG, "audio is longer than four hours", "audio");
    }
    if (rate != kSampleRate) samples = pcm = vc::resample(pcm, rate, kSampleRate);
    job->seconds = static_cast<double>(samples.size()) / kSampleRate;
    if (job->seconds > kLongest) {
      job->listening = true;
      if (pcm.empty()) pcm.assign(samples.begin(), samples.end());
      job->pcm = std::move(pcm);
    } else {
      job->parts.push_back({0, job->seconds, 0, static_cast<int64_t>(samples.size())});
      take_features(samples, job->parts[0]);  // here, on the caller's thread, so that requests share the work among theirs
    }
    {
      std::lock_guard lock(mutex_);
      if (stopping_) return Status::Error(MM_ERR_NOT_READY, "GigaAM is shutting down");
      if (!job->listening) waiting_.push_back({job, 0, turn_});
      jobs_.push_back(std::move(job));
    }
    ready_.notify_one();
    return Status::Ok();
  }

  Status asr_stream_open(const vc::RequestHandle& handle, const mm_asr_params& params) override {
    if (!model_.live()) return unsupported("live audio with this GigaAM model");
    if (params.input != MM_AUDIO_IN_PCM_F32 && params.input != MM_AUDIO_IN_PCM_S16) {
      return Status::Error(MM_ERR_UNSUPPORTED_AUDIO_FORMAT, "GigaAM hears live audio as f32 or s16 PCM", "audio");
    }
    if (params.sample_rate != kSampleRate) {
      return Status::Error(MM_ERR_INVALID_AUDIO, "GigaAM hears live audio at 16 kHz", "sample_rate");
    }
    auto live = std::make_shared<Live>();
    live->chunk = kChunks[2];
    if (Status s = read(handle, params, live.get(), nullptr); !s.ok()) return s;
    live->format = params.input;
    live->script.emplace(model_.writers()[live->head].pieces, model_.characters(), live->words);
    std::lock_guard lock(mutex_);
    if (stopping_) return Status::Error(MM_ERR_NOT_READY, "GigaAM is shutting down");
    lives_.push_back(std::move(live));
    return Status::Ok();
  }

  Status asr_stream_feed(uint64_t id, const void* audio, size_t len) override {
    {
      std::lock_guard lock(mutex_);
      const auto live = find_live(id);
      if (!live) return Status::Error(MM_ERR_INVALID_HANDLE, "unknown stream");
      if (live->closed) return Status::Error(MM_ERR_INPUT_ALREADY_CLOSED, "stream already finalized", "audio");
      std::vector<float> pcm;
      if (Status s = take_samples(live->format, audio, len, &pcm); !s.ok()) return s;
      if (static_cast<size_t>(live->samples) + pcm.size() > kMaxSamples) {
        return Status::Error(MM_ERR_AUDIO_TOO_LONG, "audio is longer than four hours", "audio");
      }
      const int64_t frames = mel_frames(static_cast<int64_t>(live->pcm.size() + pcm.size()));
      if (4 * live->ready() + frames > kBacklog) {
        return Status::Error(MM_ERR_AUDIO_TOO_LONG, "more than 30 minutes of audio is waiting; send it more slowly", "audio");
      }
      live->samples += static_cast<int64_t>(pcm.size());
      live->pcm.insert(live->pcm.end(), pcm.begin(), pcm.end());
      const size_t had = live->mel.size();
      live->mel.resize(had + static_cast<size_t>(frames) * kMels);
      model_.frontend().features(live->pcm.data(), 0, frames, live->mel.data() + had);
      live->pcm.erase(live->pcm.begin(), live->pcm.begin() + static_cast<std::ptrdiff_t>(frames * kHop));
      if (live->ready() < live->chunk) return Status::Ok();
    }
    ready_.notify_one();
    return Status::Ok();
  }

  Status asr_stream_finalize(uint64_t id) override {
    {
      std::lock_guard lock(mutex_);
      const auto live = find_live(id);
      if (!live) return Status::Error(MM_ERR_INVALID_HANDLE, "unknown stream");
      if (live->closed) return Status::Error(MM_ERR_INPUT_ALREADY_CLOSED, "stream already finalized");
      live->closed = true;
    }
    ready_.notify_one();
    return Status::Ok();
  }

  Status cancel(uint64_t id, int32_t reason) override {
    {
      std::lock_guard lock(mutex_);
      const int32_t why = reason == MM_CANCEL_DEADLINE ? MM_ERR_DEADLINE_EXCEEDED : MM_ERR_CANCELLED;
      for (auto& job : jobs_) {
        if (job->id == id) job->cancellation = why;
      }
      if (const auto live = find_live(id)) live->cancellation = why;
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
      for (auto& live : lives_) live->cancellation = MM_ERR_CANCELLED;
    }
    ready_.notify_one();
    encoder_.join();
    {
      std::lock_guard lock(mutex_);
      drained_ = true;
    }
    encoded_ready_.notify_all();
    if (searcher_.joinable()) searcher_.join();
  }

 private:
  static constexpr int kChunks[] = {4, 8, 16};  // the encoder frames of 160, 320 and 640 ms

  bool pipelined() const { return model_.gpu() && model_.transducer(); }

  std::shared_ptr<Live> find_live(uint64_t id) const {
    const auto found = std::find_if(lives_.begin(), lives_.end(), [&](const auto& live) { return live->id == id; });
    return found == lives_.end() ? nullptr : *found;
  }

  static Status decode(const mm_asr_params& params, std::vector<float>* pcm, int* rate) {
    if (params.input != MM_AUDIO_IN_ENCODED) return take_samples(params.input, params.audio, params.audio_len, pcm);
    std::string error;
    if (!vc::decode_wav({static_cast<const char*>(params.audio), params.audio_len}, pcm, rate, &error)) {
      return Status::Error(MM_ERR_UNSUPPORTED_AUDIO_FORMAT, "GigaAM accepts PCM WAV in the native CLI", "audio");
    }
    if (!error.empty()) return Status::Error(MM_ERR_INVALID_AUDIO, error, "audio");
    if (!std::all_of(pcm->begin(), pcm->end(), [](float x) { return std::isfinite(x); })) {
      return Status::Error(MM_ERR_INVALID_AUDIO, "the audio contains nonfinite samples", "audio");
    }
    return Status::Ok();
  }

  // The caller's samples, when they can be read where they are.
  static std::span<const float> in_place(const mm_asr_params& params) {
    if (params.input != MM_AUDIO_IN_PCM_F32 || params.sample_rate != kSampleRate || !params.audio || params.audio_len % sizeof(float) ||
        reinterpret_cast<uintptr_t>(params.audio) % alignof(float)) {
      return {};
    }
    const std::span samples{static_cast<const float*>(params.audio), params.audio_len / sizeof(float)};
    return std::all_of(samples.begin(), samples.end(), [](float x) { return std::isfinite(x); }) ? samples : std::span<const float>{};
  }

  static Status take_samples(int32_t format, const void* audio, size_t len, std::vector<float>* pcm) {
    if (mm_nemotron::append_pcm(format, audio, len, pcm).ok()) return Status::Ok();
    return Status::Error(MM_ERR_INVALID_AUDIO, "GigaAM expects whole, finite samples of mono PCM", "audio");
  }

  // What whole recordings and those that go on have in common. cuts: of whole ones.
  Status read(const vc::RequestHandle& handle, const mm_asr_params& params, Request* request, Segmentation* cuts) const {
    if (params.task != MM_ASR_TRANSCRIBE || params.temperature != 0 || (params.prompt && *params.prompt) ||
        params.beam_size > 1) {
      return unsupported("GigaAM translation, a text prompt, sampling or beam search");
    }
    request->id = handle.id;
    request->deadline = params.deadline_ns;
    request->words = params.timestamps == MM_TIMESTAMPS_WORD;
    if (Status s = choose_language(params.language ? params.language : "", request); !s.ok()) return s;
    return read_controls(params.control_json, request, cuts);
  }

  Status choose_language(const std::string& asked, Request* job) const {
    const bool conditioned = !model_.languages().empty();
    const bool open = asked.empty() || asked == "auto";
    const bool known = conditioned ? model_.language(open ? "auto" : asked, &job->language)
                                   : open || std::find(languages_.begin(), languages_.end(), asked) != languages_.end();
    if (!known) {
      std::string list;
      for (const auto& code : conditioned ? model_.languages() : languages_) list += (list.empty() ? "" : ", ") + code;
      return Status::Error(MM_ERR_INVALID_LANGUAGE, "GigaAM's languages here are " + list, "language");
    }
    job->spoken = languages_.size() == 1 ? languages_[0] : asked == "auto" ? "" : asked;
    return Status::Ok();
  }

  // Which head writes, how far the encoder hears ahead, and how a long recording is cut, by the publisher's names.
  Status read_controls(const char* text, Request* job, Segmentation* cuts) const {
    if (!text || !*text) return Status::Ok();
    vc::json::Value control;
    std::string error;
    if (!vc::json::parse(text, &control, &error) || !control.is_object()) {
      return Status::Error(MM_ERR_INVALID_REQUEST, "control must be a JSON object", "control");
    }
    Segmentation none;
    if (!cuts) cuts = &none;
    const struct {
      const char* name;
      double* value;
      double low, high;
    } known[] = {{"merge_gap", &cuts->merge_gap, 0, 5},          {"pad", &cuts->pad, 0, 2},
                 {"strict_limit_duration", &cuts->longest, 12, kLongest},
                 {"threshold", &cuts->threshold, 0, 1},          {"neg_threshold", &cuts->neg_threshold, 0, 1},
                 {"min_speech_duration", &cuts->min_speech, 0, 5}, {"min_silence_duration", &cuts->min_silence, 0, 5}};
    for (const auto& [name, value] : control.obj) {
      if (name == "head" && model_.writers().size() > 1) {
        const auto& writers = model_.writers();
        const auto chosen = std::find_if(writers.begin(), writers.end(), [&](const auto& w) { return value.is_string() && value.str == w.name; });
        if (chosen == writers.end()) return Status::Error(MM_ERR_INVALID_REQUEST, "head must be e2e or raw", name);
        job->head = static_cast<int>(chosen - writers.begin());
        continue;
      }
      if (name == "future_context_ms" && model_.live()) {
        const double wanted = value.is_number() ? value.num : value.is_string() ? std::atof(value.str.c_str()) : 0;
        const auto* chosen = std::find(std::begin(kChunks), std::end(kChunks), wanted / 40);
        if (chosen == std::end(kChunks)) {
          return Status::Error(MM_ERR_INVALID_REQUEST, "future_context_ms must be 160, 320 or 640", name);
        }
        job->chunk = *chosen;
        continue;
      }
      const auto* entry = std::find_if(std::begin(known), std::end(known), [&](const auto& k) { return name == k.name; });
      if (entry == std::end(known) || cuts == &none) return Status::Error(MM_ERR_INVALID_REQUEST, "GigaAM has no control " + name, name);
      if (!value.is_number() || !(value.num >= entry->low && value.num <= entry->high)) {
        char range[96];
        std::snprintf(range, sizeof(range), "%s must be a number from %g to %g", entry->name, entry->low, entry->high);
        return Status::Error(MM_ERR_INVALID_REQUEST, range, name);
      }
      *entry->value = value.num;
    }
    return Status::Ok();
  }

  void take_features(std::span<const float> pcm, Part& part) const {
    part.frames = static_cast<int>(mel_frames(part.samples));
    part.mel.resize(static_cast<size_t>(part.frames) * kMels);
    model_.frontend().features(pcm.data() + part.first, 0, part.frames, part.mel.data());
  }

  // Ends cancelled and late requests. With the lock held; `ended` are to be told after it is released.
  void sweep(std::vector<std::shared_ptr<Request>>* ended) {
    const int64_t now = vc::monotonic_ns();
    const auto over = [&](Request& request) {
      if (request.cancellation == MM_OK && request.deadline > 0 && now >= request.deadline) {
        request.cancellation = MM_ERR_DEADLINE_EXCEEDED;
      }
      return request.cancellation != MM_OK;
    };
    for (auto it = lives_.begin(); it != lives_.end();) {
      if (!over(**it)) {
        ++it;
        continue;
      }
      model_.close(&(*it)->stream);
      ended->push_back(*it);
      it = lives_.erase(it);
    }
    bool jobs = false;
    for (auto it = jobs_.begin(); it != jobs_.end();) {
      if (!over(**it)) {
        ++it;
        continue;
      }
      jobs = (*it)->over = true;
      ended->push_back(*it);
      it = jobs_.erase(it);
    }
    if (jobs) std::erase_if(waiting_, [](const Item& item) { return item.job->over; });
  }

  // The part whose turn it is and those closest to it in length: the less padding, the less wasted work.
  std::vector<Item> next_batch() {
    std::vector<Item> items;
    if (waiting_.empty()) return items;
    std::sort(waiting_.begin(), waiting_.end(), [](const Item& a, const Item& b) {
      return std::tuple(a.turn, a.job->id, a.part) < std::tuple(b.turn, b.job->id, b.part);
    });
    turn_ = waiting_.front().turn;
    const int oldest = waiting_.front().get().frames;
    std::stable_sort(waiting_.begin() + 1, waiting_.end(), [&](const Item& a, const Item& b) {
      const int chunk = waiting_.front().job->chunk;
      return std::pair(a.job->chunk != chunk, std::abs(a.get().frames - oldest)) <
             std::pair(b.job->chunk != chunk, std::abs(b.get().frames - oldest));
    });
    int longest = 0;
    size_t count = 0;
    const int chunk = waiting_.front().job->chunk;
    for (; count < waiting_.size() && static_cast<int>(count) < batch_.now && waiting_[count].job->chunk == chunk; ++count) {
      longest = std::max(longest, encoder_frames(waiting_[count].get().frames));
      if (count > 0 && static_cast<int>(count + 1) * longest > kBatchFrames) break;
    }
    const auto end = waiting_.begin() + static_cast<std::ptrdiff_t>(count);
    items.assign(waiting_.begin(), end);
    waiting_.erase(waiting_.begin(), end);
    return items;
  }

  void encode() {
    try {
      model_.rehearse();
    } catch (const std::exception&) {  // it was to save time, and what is wrong will show again when it counts
    }
    std::unique_lock lock(mutex_);
    std::vector<std::shared_ptr<Request>> ended;
    Batch batch;
    for (;;) {
      sweep(&ended);
      if (!ended.empty()) {
        lock.unlock();
        for (const auto& job : ended) {
          std::lock_guard guard(publishing_);
          done(*job, Status::Error(job->cancellation, "GigaAM request cancelled"));
        }
        ended.clear();
        lock.lock();
        continue;
      }
      std::vector<std::shared_ptr<Job>> long_jobs;
      for (const auto& job : jobs_) {
        if (job->listening) long_jobs.push_back(job);
      }
      std::vector<Heard> heard = next_heard();
      batch.items = next_batch();
      if (heard.empty() && long_jobs.empty() && batch.items.empty()) {
        if (stopping_) return;
        ready_.wait_for(lock, std::chrono::milliseconds(200));  // wakes for deadlines
        continue;
      }
      lock.unlock();
      if (!heard.empty()) hear(heard);
      if (!long_jobs.empty()) listen(long_jobs);
      if (!batch.items.empty()) transcribe(batch);
      lock.lock();
    }
  }

  // The recordings that go on and have a chunk waiting, or have ended, of one chunk size, and what they are to hear next.
  std::vector<Heard> next_heard() {
    std::vector<Heard> heard;
    int chunk = 0;
    int64_t open = kLiveFrames, closed = 0;
    for (const auto& live : lives_) {
      const int64_t ready = live->ready();
      if ((!live->closed && ready < live->chunk) || (chunk && live->chunk != chunk)) continue;
      if (static_cast<int>(heard.size()) >= lives_at_once_.now) break;
      chunk = live->chunk;
      if (live->closed) closed = std::max(closed, ready);
      else open = std::min(open, ready);
      heard.push_back({live});
    }
    if (heard.empty()) return heard;
    // As many chunks as all have that go on, and few different numbers of them: a GPU needs a graph for each.
    const bool all_closed = std::all_of(heard.begin(), heard.end(), [](const Heard& h) { return h.live->closed; });
    const int64_t most = std::min<int64_t>(all_closed ? std::min<int64_t>(closed, kLiveFrames) : open,
                                           kBatchFrames / static_cast<int64_t>(heard.size()));
    int64_t frames = chunk;
    while (2 * frames <= most) frames *= 2;
    for (Heard& h : heard) {
      Live& live = *h.live;
      const int64_t from = 4 * live.past - live.first, there = static_cast<int64_t>(live.mel.size()) / kMels;
      h.before = static_cast<int>(std::min<int64_t>(from, kEarlier));
      h.frames = static_cast<int>(std::min(there - from, 4 * frames));
      h.mel.assign(live.mel.begin() + (from - h.before) * kMels, live.mel.begin() + (from + h.frames) * kMels);
      const int64_t done = std::max<int64_t>(from + h.frames - kEarlier, 0);
      live.mel.erase(live.mel.begin(), live.mel.begin() + done * kMels);
      live.first += done;
      lives_.splice(lives_.end(), lives_, std::find(lives_.begin(), lives_.end(), h.live));  // the others are next
    }
    return heard;
  }

  void end(const std::shared_ptr<Live>& live, const Status& status) {
    model_.close(&live->stream);
    {
      std::lock_guard lock(mutex_);
      lives_.remove(live);
    }
    done(*live, status);
  }

  void hear(std::vector<Heard>& heard) {
    std::erase_if(heard, [&](const Heard& h) {
      if (h.frames == 0 || h.live->stream.position || h.live->stream.place >= 0) return false;
      try {
        model_.open(&h.live->stream);
        return false;
      } catch (const std::bad_alloc&) {
        end(h.live, Status::Error(MM_ERR_TRANSCRIPTION_FAILED, "not enough memory for one more live recording"));
        return true;
      }
    });
    if (!heard.empty()) hear(std::span(heard));
  }

  void hear(std::span<Heard> heard) {
    const auto fail = [&](const char* why) {
      for (const Heard& h : heard) end(h.live, Status::Error(MM_ERR_TRANSCRIPTION_FAILED, why));
    };
    std::vector<Reading> readings;
    std::vector<float> frames[2];
    std::vector<int32_t> labels[2];
    int stride = 0;
    try {
      std::vector<Features> features;
      unsigned heads = 0;
      for (Heard& h : heard) {
        if (h.frames == 0) continue;
        Live& live = *h.live;
        features.push_back({h.mel.data() + h.before * kMels, h.frames, live.language.data(), live.chunk, &live.stream});
        readings.push_back({live.head, encoder_frames(h.frames), &live.state, &live.label});
        heads |= 1u << live.head;
      }
      if (!features.empty()) {
        stride = model_.transducer() ? model_.encode(features, heads, frames) : model_.labels(features, heads, labels);
      }
    } catch (const std::bad_alloc&) {
      if (heard.size() < 2 || !model_.gpu()) return fail("not enough memory for live audio");
      // A GPU has heard none of it: its graph did not fit.
      lives_at_once_.failed(heard.size());
      hear(heard.first(heard.size() / 2));
      return hear(heard.subspan(heard.size() / 2));
    } catch (const std::exception& error) {
      return fail(error.what());
    }
    lives_at_once_.worked();
    try {
      if (!readings.empty()) read(frames, labels, stride, readings);
      size_t next = 0;
      for (Heard& h : heard) {
        Live& live = *h.live;
        const int64_t past = live.past;
        std::vector<Token> tokens;
        bool over;
        {
          std::lock_guard lock(mutex_);
          if (h.frames > 0) {
            live.past += readings[next].count;
            tokens = std::move(readings[next++].tokens);
          }
          over = live.closed && live.ready() <= 0;
        }
        write(live, tokens, past, over);
        if (over) end(h.live, Status::Ok());
      }
    } catch (const std::exception& error) {
      fail(error.what());
    }
  }

  // Sends what was heard as it comes, and a passage, with its words, when its sentence ends or a pause follows it.
  void write(Live& live, const std::vector<Token>& tokens, int64_t past, bool over) {
    Script& script = *live.script;
    const auto delta = [&] {
      if (script.text.size() == live.sent) return;
      vc::EventRecord event;
      event.kind = MM_EVENT_TRANSCRIPT;
      event.text = (live.sent == 0 && live.passage > 0 ? " " : "") + script.text.substr(live.sent);
      event.segment_index = live.passage;
      live.sent = script.text.size();
      sink_->publish(live.id, std::move(event));
    };
    const auto passage = [&] {
      script.end_word();
      delta();
      if (script.text.empty()) return;
      vc::EventRecord event = segment(live, std::move(script.text), script.words);
      event.segment_index = live.passage++;
      event.t0_ms = std::llround(script.begin * 1000);
      event.t1_ms = std::llround(std::min(script.end, script.limit) * 1000);
      sink_->publish(live.id, std::move(event));
      script.clear();
      live.sent = 0;
    };
    if (over) script.limit = static_cast<double>(live.samples) / kSampleRate;
    const double start = static_cast<double>(past) * kFrame;
    for (const Token& token : tokens) {
      const char last = script.text.empty() ? 0 : script.text.back();
      if (last && script.starts_word(token) &&
          (last == '.' || last == '?' || last == '!' || start + token.frame * kFrame - script.end >= kPause)) {
        passage();
      }
      script.add(token, start, kFrame);
    }
    if (over) passage();
    else delta();
  }

  static vc::EventRecord segment(const Request& request, std::string text, const std::string& words) {
    vc::EventRecord event;
    event.kind = MM_EVENT_TRANSCRIPT;
    event.text = std::move(text);
    event.fields_json = request.spoken.empty() ? "{" : "{\"language\":" + vc::json::quote(request.spoken);
    if (request.words) event.fields_json += (request.spoken.empty() ? "\"words\":[" : ",\"words\":[") + words + "]";
    event.fields_json += "}";
    event.is_final = 1;
    return event;
  }

  // The next windows of the long recordings through the detector, and the cuts of those it has heard to the end.
  void listen(const std::vector<std::shared_ptr<Job>>& jobs) {
    std::vector<std::shared_ptr<Job>> heard;
    std::vector<std::vector<float>> mels;
    std::vector<Features> windows;
    try {
      const size_t limit = model_.gpu() ? static_cast<size_t>(windows_.now) : 1;
      for (const auto& job : jobs) {
        const int64_t frames = mel_frames(static_cast<int64_t>(job->pcm.size()));
        for (int64_t at = static_cast<int64_t>(job->speech.size()) * 4; at < frames && windows.size() < limit;
             at += kDetectorMel) {
          const int count = static_cast<int>(std::min<int64_t>(kDetectorMel, frames - at));
          mels.emplace_back(static_cast<size_t>(count) * kMels);
          model_.detector_frontend().features(job->pcm.data(), at, count, mels.back().data());
          windows.push_back({mels.back().data(), count});
          heard.push_back(job);
        }
      }
      std::vector<float> speech;
      const int stride = model_.speech(windows, &speech);
      windows_.worked();
      for (size_t i = 0; i < windows.size(); ++i) {
        const float* from = speech.data() + i * stride;
        heard[i]->speech.insert(heard[i]->speech.end(), from, from + encoder_frames(windows[i].frames));
      }
      heard.erase(std::unique(heard.begin(), heard.end()), heard.end());
      for (const auto& job : heard) {
        if (static_cast<int64_t>(job->speech.size()) * 4 < mel_frames(static_cast<int64_t>(job->pcm.size()))) continue;
        for (const auto& [start, end] : segments(job->speech, job->seconds, job->cuts)) {
          const int64_t first = std::llrint(start * kSampleRate), last = std::llrint(end * kSampleRate);
          Part part{start, end, first, last - first};
          part.frames = static_cast<int>(mel_frames(part.samples));
          job->parts.push_back(std::move(part));
        }
        job->unread = job->parts.size();
        std::lock_guard lock(mutex_);
        job->listening = false;
        for (size_t i = 0; i < job->parts.size(); ++i) waiting_.push_back({job, i, turn_ + static_cast<int64_t>(i)});
      }
      for (const auto& job : heard) {
        if (!job->listening && job->parts.empty()) publish({{job, 0, 0}});  // nobody spoke
      }
    } catch (const std::bad_alloc&) {
      if (windows.size() < 2) return fail(heard.empty() ? jobs : heard, "not enough memory for this recording");
      windows_.failed(windows.size());  // and the next step hears them again
    } catch (const std::exception& error) {
      fail(heard.empty() ? jobs : heard, error.what());
    }
  }

  void transcribe(Batch& batch) {
    try {
      std::vector<Features> features;
      unsigned heads = 0;
      for (const Item& item : batch.items) {
        Part& part = item.get();
        if (part.mel.empty()) {
          take_features(item.job->pcm, part);
          if (--item.job->unread == 0) std::vector<float>().swap(item.job->pcm);
        }
        features.push_back({part.mel.data(), part.frames, item.job->language.data(), item.job->chunk});
        heads |= 1u << item.job->head;
      }
      if (!model_.transducer()) {
        std::vector<int32_t> labels[2];
        batch.stride = model_.labels(features, heads, labels);
        batch_.worked();
        return write(batch, labels);
      }
      batch.stride = model_.encode(features, heads, batch.frames);
      batch_.worked();
      if (!pipelined()) return write(batch);
      std::unique_lock lock(mutex_);
      encoded_ready_.wait(lock, [&] { return !encoded_; });
      encoded_.emplace(std::move(batch));
      batch = std::move(spare_);
      lock.unlock();
      encoded_ready_.notify_all();
    } catch (const std::bad_alloc&) {
      if (batch.items.size() < 2) return fail(jobs_of(batch.items), "not enough memory for this recording");
      batch_.failed(batch.items.size());
      std::lock_guard lock(mutex_);
      waiting_.insert(waiting_.begin(), batch.items.begin(), batch.items.end());
    } catch (const std::exception& error) {
      fail(jobs_of(batch.items), error.what());
    }
  }

  void search() {
    std::unique_lock lock(mutex_);
    for (;;) {
      encoded_ready_.wait(lock, [&] { return encoded_ || drained_; });
      if (!encoded_) return;
      Batch batch = std::move(*encoded_);
      encoded_.reset();
      lock.unlock();
      encoded_ready_.notify_all();
      try {
        write(batch);
      } catch (const std::exception& error) {
        fail(jobs_of(batch.items), error.what());
      }
      batch.items.clear();
      lock.lock();
      spare_ = std::move(batch);  // its memory serves the next one
    }
  }

  // The tokens of every row of a batch, of the frames for a transducer or of the labels.
  void read(const std::vector<float>* frames, const std::vector<int32_t>* labels, int stride, std::vector<Reading>& readings) {
    for (size_t head = 0; head < model_.writers().size(); ++head) {
      const Writer& writer = model_.writers()[head];
      std::vector<Transducer::Clip> clips;
      for (size_t i = 0; i < readings.size(); ++i) {
        Reading& row = readings[i];
        if (row.head != static_cast<int>(head)) continue;
        if (model_.transducer()) {
          clips.push_back({frames[head].data() + i * stride * kState, row.count, &row.tokens, row.state});
          continue;
        }
        const int blank = static_cast<int>(writer.pieces.size());
        int last = row.label ? *row.label : -1;
        for (int t = 0; t < row.count; ++t) {
          const int label = labels[head][i * stride + t];
          if (label != blank && label != last) row.tokens.push_back({label, t});
          last = label;
        }
        if (row.label) *row.label = last;
      }
      if (!clips.empty()) model_.search(head, clips);
    }
  }

  void write(Batch& batch, const std::vector<int32_t>* labels = nullptr) {
    std::vector<Reading> readings;
    for (const Item& item : batch.items) readings.push_back({item.job->head, encoder_frames(item.get().frames)});
    read(batch.frames, labels, batch.stride, readings);
    for (size_t i = 0; i < batch.items.size(); ++i) {
      const Job& job = *batch.items[i].job;
      Part& part = batch.items[i].get();
      Script script(model_.writers()[job.head].pieces, model_.characters(), job.words);
      const double frame = static_cast<double>(part.samples) / kSampleRate / std::max(1, readings[i].count);
      for (const Token& token : readings[i].tokens) script.add(token, part.start, frame);
      script.end_word();
      part.text = std::move(script.text);
      part.words = std::move(script.words);
    }
    publish(batch.items);
  }

  static std::vector<std::shared_ptr<Job>> jobs_of(const std::vector<Item>& items) {
    std::vector<std::shared_ptr<Job>> jobs;
    for (const Item& item : items) {
      if (std::find(jobs.begin(), jobs.end(), item.job) == jobs.end()) jobs.push_back(item.job);
    }
    return jobs;
  }

  // Sends the parts that are written, in order, and ends the requests that have them all.
  void publish(const std::vector<Item>& items) {
    std::lock_guard guard(publishing_);
    {
      std::lock_guard lock(mutex_);
      for (const Item& item : items) {
        if (item.part < item.job->parts.size()) {
          item.get().done = true;
          item.get().mel = {};
        }
      }
    }
    for (const auto& job : jobs_of(items)) {
      {
        std::lock_guard lock(mutex_);
        if (job->over) continue;
      }
      for (; job->published < job->parts.size() && job->parts[job->published].done; ++job->published) {
        Part& part = job->parts[job->published];
        if (part.text.empty()) continue;
        vc::EventRecord event = segment(*job, std::move(part.text), part.words);
        event.segment_index = static_cast<int32_t>(job->published);
        event.t0_ms = std::llround(part.start * 1000);
        event.t1_ms = std::llround(part.end * 1000);
        sink_->publish(job->id, std::move(event));
      }
      if (job->published < job->parts.size()) continue;
      {
        std::lock_guard lock(mutex_);
        job->over = true;
        jobs_.remove(job);
      }
      done(*job, Status::Ok());
    }
  }

  void fail(const std::vector<std::shared_ptr<Job>>& jobs, const std::string& why) {
    std::lock_guard guard(publishing_);
    for (const auto& job : jobs) {
      {
        std::lock_guard lock(mutex_);
        if (std::exchange(job->over, true)) continue;
        jobs_.remove(job);
        std::erase_if(waiting_, [](const Item& item) { return item.job->over; });
      }
      done(*job, Status::Error(MM_ERR_TRANSCRIPTION_FAILED, why));
    }
  }

  void done(const Request& job, const Status& status) {
    vc::EventRecord event;
    event.kind = MM_EVENT_DONE;
    event.status = status.code;
    if (!status.ok()) {
      event.has_error = true;
      vc::fill_error(status, &event.error);
    }
    sink_->publish(job.id, std::move(event));
  }

  vc::EventSink* sink_;
  const std::vector<std::string> languages_;
  Model model_;
  // The encoder's thread alone uses these.
  Limit batch_, windows_{kDetectorBatch}, lives_at_once_{kLiveBatch};
  std::mutex publishing_;  // taken before mutex_
  std::mutex mutex_;
  std::condition_variable ready_, encoded_ready_;
  std::list<std::shared_ptr<Job>> jobs_;
  std::list<std::shared_ptr<Live>> lives_;
  std::vector<Item> waiting_;
  int64_t turn_ = 0;  // of what was encoded last
  std::optional<Batch> encoded_;
  Batch spare_;
  bool stopping_ = false, drained_ = false;
  std::thread encoder_, searcher_;
};

struct NoDevice : std::exception {};

class Plugin final : public vc::ModelPlugin {
 public:
  Plugin(const char* name, std::vector<std::string> languages, bool live = false)
      : name_(name), languages_(std::move(languages)), live_(live) {}
  const char* name() const override { return name_; }
  int32_t task() const override { return MM_TASK_ASR; }
  uint32_t caps() const override { return kCaps | (live_ ? MM_CAP_AUDIO_STREAM_IN : 0); }
  bool supports_metal() const override { return true; }

  Status load(const vc::LoadContext& ctx, std::unique_ptr<vc::ModelInstance>* out) override {
    const char* wanted = nullptr;
    switch (ctx.device_kind) {
      case MM_DEVICE_CPU: break;
      case MM_DEVICE_CUDA: wanted = "CUDA"; break;
      case MM_DEVICE_HIP: wanted = "ROCm"; break;
      case MM_DEVICE_METAL: wanted = "MTL"; break;
      case MM_DEVICE_VULKAN: wanted = "Vulkan"; break;
      default: return Status::Error(MM_ERR_NO_BACKEND, "Unsupported GigaAM device kind", "backend");
    }
    if (!ctx.desc || !ctx.desc->pack || !*ctx.desc->pack) {
      return Status::Error(MM_ERR_INVALID_ARGUMENT, "A GigaAM GGUF pack is required", "pack");
    }
    vc::json::Value options;
    std::string error;
    if (!vc::json::parse(ctx.options_json, &options, &error) || !options.is_object()) {
      return Status::Error(MM_ERR_INVALID_ARGUMENT, "GigaAM options must be a JSON object", "options");
    }
    const bool blas = ctx.device_kind == MM_DEVICE_CUDA || ctx.device_kind == MM_DEVICE_HIP;
    int threads = std::min(8, mm_nemotron::default_threads()), batch = wanted ? kGpuBatch : kCpuBatch;
#ifdef _WIN32
    // 8 logical CPUs are 25% faster than their 4 cores.
    threads = std::clamp(static_cast<int>(std::thread::hardware_concurrency()), 1, 8);
#elif defined(__linux__)
    // The card's driver keeps CPUs busy as well: on 8 CPUs a recording took 48 ms with 8 threads and 13 ms with 6 (ROCm).
    cpu_set_t cpus;
    if (blas && sched_getaffinity(0, sizeof(cpus), &cpus) == 0) {
      threads = std::clamp(CPU_COUNT(&cpus) - 2, 1, threads);
    }
#endif
    for (const auto& [name, value] : options.obj) {
      int* option = name == "threads" ? &threads : name == "batch" ? &batch : nullptr;
      if (!option) return Status::Error(MM_ERR_INVALID_ARGUMENT, "GigaAM supports the options threads and batch", "options");
      if (!value.is_number() || value.num < 1 || value.num > 256 || std::floor(value.num) != value.num) {
        return Status::Error(MM_ERR_INVALID_ARGUMENT, "GigaAM " + name + " must be a whole number from 1 to 256", name);
      }
      *option = static_cast<int>(value.num);
    }

#ifndef _WIN32
    // One queue of commands is all this uses, and each of ROCm's takes about 45 MB of the card. Read when HIP starts.
    if (ctx.device_kind == MM_DEVICE_HIP) setenv("GPU_MAX_HW_QUEUES", "1", 0);
#endif
    // A GPU's driver takes 0.1 to 0.3 seconds to start. Meanwhile the model reads its pack.
    std::future<ggml_backend_t> device;
    if (wanted) device = std::async(std::launch::async, [wanted, index = ctx.device] {
      mm_cohere_asr::load_backends();  // packaged builds ship each ggml backend, CUDA too, as a module
      const auto registry = ggml_backend_reg_by_name(wanted);
      if (!registry || index < 0 || static_cast<size_t>(index) >= ggml_backend_reg_dev_count(registry)) throw NoDevice();
      auto* backend = ggml_backend_dev_init(ggml_backend_reg_dev_get(registry, static_cast<size_t>(index)), nullptr);
      if (!backend) throw NoDevice();
      ggml_backend_buffer_free(ggml_backend_alloc_buffer(backend, 1));  // CUDA and ROCm set the card up at the first use
      return backend;
    });
    try {
      *out = std::make_unique<Instance>(ctx.sink, name_, std::filesystem::path(reinterpret_cast<const char8_t*>(ctx.desc->pack)),
                                        languages_, threads, batch, std::move(device), blas);
      return Status::Ok();
    } catch (const NoDevice&) {
      return Status::Error(MM_ERR_NO_BACKEND,
                           std::string("GigaAM cannot use ") + wanted + " device " + std::to_string(ctx.device) +
                               ". Check the driver or use --device-kind cpu.",
                           "backend");
    } catch (const std::bad_alloc&) {
      return Status::Error(MM_ERR_GPU_MEMORY_LIMIT, "Not enough memory for the GigaAM weights", "backend");
    } catch (const std::exception& failure) {
      return Status::Error(MM_ERR_INTEGRITY, failure.what(), "pack");
    }
  }

 private:
  const char* name_;
  const std::vector<std::string> languages_;
  const bool live_;
};

}  // namespace

MM_DECLARE_PLUGINS(gigaam_asr) {
  static Plugin plugins[] = {{"gigaam-v3-e2e-rnnt", {"ru"}}, {"gigaam-v3-e2e-ctc", {"ru"}},
                             {"gigaam-v3-rnnt", {"ru"}},     {"gigaam-v3-ctc", {"ru"}},
                             {"gigaam-v4-rnnt", {"ru", "en"}, true},
                             {"gigaam-v4-ctc", {"ru", "en"}, true}, {"gigaam-multilingual-v2-rnnt", {}, true}};
  for (Plugin& plugin : plugins) registry.add(&plugin);
}

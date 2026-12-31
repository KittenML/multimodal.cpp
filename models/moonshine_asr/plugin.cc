// The Moonshine Streaming plugins (tiny, small, medium). A worker encodes the recordings that have arrived and decodes
// all of them together, one token per step, so a new request joins while others are being written.
// A CPU has a worker for each of its threads (Linux x86-64; the lanes option sets the number), over the same weights:
// threads that share one graph wait for each other, so under load workers that share the threads get more done. A
// recording that is alone keeps them all. To hold memory down, the workers share a limit on the encoder states they
// hold, a busy one frees its encoder's buffer after each encode, and glibc maps large blocks, which it returns.
#include "model.h"
#include "repeat.h"
#include "../cohere_asr/cpu_backend.h"
#ifdef __GLIBC__
#include <malloc.h>
#endif

#include "vc/audio.h"
#include "../../core/src/registry/json_lite.h"
#include "vc/model.h"
#include "vc/platform.h"
#include "vc/platform/cpu_features.h"
#include "vc/platform/usable_cpus.h"
#include "vc/registry.h"
#include "vc/split_audio.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <cstring>
#include <list>
#include <mutex>
#include <new>
#include <set>
#include <stdexcept>
#include <system_error>
#include <thread>
#include <vector>

#ifdef __linux__
#include <sched.h>
#endif

namespace {

using vc::Status;
using mm_moonshine::kSampleRate;

constexpr uint32_t kCaps = MM_CAP_ASR | MM_CAP_AUDIO_STREAM_IN | MM_CAP_CROSS_REQUEST_BATCHING;
constexpr int kMaxPartSeconds = 30;                        // longest piece; past about 40 s the model stops writing
constexpr size_t kMaxSamples = 4ull * 3600 * kSampleRate;
constexpr size_t kMaxBacklog = 30ull * 60 * kSampleRate;   // live audio that may wait to be transcribed
constexpr size_t kMinSamples = kSampleRate / 40;           // 25 ms
constexpr int kGather = 4, kPatience = 4;

constexpr size_t kContext = 2 * kSampleRate;  // each side of a possible repeated word

struct Job {
  uint64_t id = 0;
  int64_t deadline = 0;
  bool stream = false, closed = false, partial = false;
  int32_t format = MM_AUDIO_IN_PCM_F32;
  std::vector<float> pcm;  // 16 kHz mono that is not transcribed yet
  int64_t base = 0;        // samples transcribed and dropped from the front of pcm
  size_t pieces[4] = {};  // a part that gave no text, in reverse order so the next piece is last
  int retry = 0;
  size_t scanned = 0;      // samples already searched for a pause
  double quiet = 0;        // less power than this is a pause next to the last part
  int32_t cancellation = MM_OK;
  // The worker's own.
  int slot = -1;
  int lane = -1;      // the worker that holds the slot
  size_t part = 0;    // samples of pcm the slot is transcribing
  int limit = 0;      // tokens the part may still take
  std::string text;   // of this part
  size_t sent = 0;    // its bytes already published
  int max_tokens = 0;     // the request's own cap on the tokens of a part; 0 = none
  int max_part_s = kMaxPartSeconds;  // the request's longest part
  int segments = 0;
  mm_moonshine::Boundary boundary;
  std::vector<float> tail;  // end of the preceding part, for checking an ambiguous cut
  bool checking = false;
  std::string check;
};

double power(const float* pcm, size_t n) {
  double total = 0;
  for (size_t i = 0; i < n; ++i) total += pcm[i] * pcm[i];
  return total / static_cast<double>(n);
}

// Whether no 200 ms of what is left of a stream rises out of the pause that its last part ended in: nothing to write.
// The model writes a filler word for such a rest. Before the first part there is nothing to compare with.
bool all_pause(const std::vector<float>& pcm, double quiet) {
  constexpr size_t kWindow = kSampleRate / 5, kStep = kSampleRate / 50;
  for (size_t i = 0;; i += kStep) {
    const size_t n = std::min(kWindow, pcm.size() - i);
    if (power(pcm.data() + i, n) >= quiet) return false;
    if (i + n == pcm.size()) return true;
  }
}

// The middle of the quietest 200 ms between `from` and `to`, and its level against the whole range.
size_t quietest(const std::vector<float>& pcm, size_t from, size_t to, float* ratio) {
  constexpr size_t kWindow = kSampleRate / 5, kStep = kSampleRate / 50;
  double best = -1, total = 0;
  size_t at = to;
  int windows = 0;
  for (size_t i = from; i + kWindow <= to; i += kStep) {
    double energy = 0;
    for (size_t j = i; j < i + kWindow; ++j) energy += pcm[j] * pcm[j];
    total += energy;
    ++windows;
    if (best < 0 || energy < best) {
      best = energy;
      at = i + kWindow / 2;
    }
  }
  *ratio = windows && total > 0 ? static_cast<float>(best * windows / total) : 1.f;
  return at;
}

// The encoder reads whole frames. Leave a partial frame only at the original end.
size_t pause_in(const Job& job, size_t begin, size_t end) {
  const size_t quarter = (end - begin) / 4;
  const size_t from = begin + quarter / mm_moonshine::kFrame * mm_moonshine::kFrame;
  float ratio;
  const size_t at = quietest(job.pcm, from, end - quarter, &ratio);
  if (ratio >= 0.02f || power(job.pcm.data() + begin, at - begin) < job.quiet ||
      power(job.pcm.data() + at, end - at) < job.quiet) return 0;
  return at;
}

// A long part can yield just the end token. Try shorter phrases once, without moving the
// original end or multiplying an explicit token budget.
bool retry_at_pause(Job& job) {
  if (job.retry || job.max_tokens || job.part < 4 * kSampleRate) return false;
  const size_t mid = pause_in(job, 0, job.part);
  if (!mid) return false;
  const auto push = [&](size_t begin, size_t end) {
    // Even half a long passage can come back empty. Use another pause if it is still over 10 s.
    const size_t split = end - begin > 10 * kSampleRate ? pause_in(job, begin, end) : 0;
    if (split) job.pieces[job.retry++] = end - split;
    job.pieces[job.retry++] = (split ? split : end) - begin;
  };
  push(mid, job.part);
  push(0, mid);
  return true;
}

// How many samples of the job's audio to transcribe now; 0 = wait. A live stream is written part by part. A part ends in
// a pause, so that no word is cut: at first the pause has to last 0.4 s, and the longer the part gets, the shorter.
size_t ready_part(Job& job) {
  if (job.retry) return job.pieces[job.retry - 1];
  const size_t n = job.pcm.size(), longest = static_cast<size_t>(job.max_part_s) * kSampleRate;
  if (job.closed ? n < kMinSamples : !job.stream || n < kSampleRate || n < job.scanned + kSampleRate / 5) return 0;
  job.scanned = n;
  const size_t limit = job.closed ? longest : std::min<size_t>(20u * kSampleRate, longest), heard = std::min(n, limit);
  const vc::Pauses pauses({job.pcm.data(), heard});
  size_t at = 0;
  if (!job.closed) {
    // After a long silence the model can miss the words, so a second or more of it is a part of its own.
    const size_t silence = pauses.before_sound();
    const double pause = 0.4 - 0.34 * static_cast<double>(heard) / static_cast<double>(limit);
    at = silence >= kSampleRate ? silence - kSampleRate / 2
                                : pauses.longest(0, heard, static_cast<size_t>(pause * kSampleRate));
    if (!at && n < limit) return 0;
  } else if (n <= limit) {
    at = n;
  }
  // It has to end now: in the longest pause of its second half, else where that is quietest.
  float ratio;
  if (!at) at = pauses.longest(limit / 2, limit, 0);
  if (!at) at = quietest(job.pcm, limit / 2, limit, &ratio);
  job.quiet = pauses.quiet();
  return at;
}

// Whether a job that no worker holds may have a part to transcribe (ready_part decides).
bool due(const std::shared_ptr<Job>& job) {
  return job->slot < 0 &&
         (job->closed || job->retry || job->pcm.size() >= std::max<size_t>(kSampleRate, job->scanned + kSampleRate / 5));
}

// Bytes of `text` that end on a whole UTF-8 character.
size_t whole_characters(const std::string& text) {
  size_t at = text.size();
  while (at > 0 && text.size() - at < 4) {
    const auto c = static_cast<unsigned char>(text[--at]);
    if ((c & 0xc0) == 0x80) continue;
    const size_t length = c < 0x80 ? 1 : (c >> 5) == 6 ? 2 : (c >> 4) == 14 ? 3 : 4;
    return at + length <= text.size() ? text.size() : at;
  }
  return text.size();
}

class Instance final : public vc::ModelInstance {
 public:
  Instance(vc::EventSink* sink, const std::filesystem::path& path, int threads, int batch, int lanes,
           ggml_backend_t backend, bool gpu)
      : sink_(sink), lanes_(lanes), threads_(threads), batch_(batch), states_budget_(gpu ? 8192 : 2048),
        busy_(lanes_.size()), alive_(lanes_.size()), workers_(lanes_.size()) {
    lanes_[0] = std::make_unique<mm_moonshine::Model>(path, threads, batch, backend);
    alive_[0] = true;
    workers_[0] = std::thread([this] { work(0); });
  }
  ~Instance() override { shutdown(); }

  void info(mm_model_info* out) const override {
    out->task = MM_TASK_ASR;
    out->sample_rate = kSampleRate;
    out->caps = kCaps;
    out->max_audio_s = kMaxPartSeconds;
  }

  Status asr_submit(const vc::RequestHandle& handle, const mm_asr_params& params) override {
    std::shared_ptr<Job> job;
    if (Status s = make_job(handle, params, &job); !s.ok()) return s;
    std::vector<float> pcm;
    int rate = params.sample_rate;
    if (params.input == MM_AUDIO_IN_ENCODED) {
      std::string error;
      if (!vc::decode_wav({static_cast<const char*>(params.audio), params.audio_len}, &pcm, &rate, &error)) {
        return Status::Error(MM_ERR_UNSUPPORTED_AUDIO_FORMAT, "Moonshine accepts PCM WAV in the native CLI", "audio");
      }
      if (!error.empty()) return Status::Error(MM_ERR_INVALID_AUDIO, error, "audio");
      if (Status s = finite(pcm); !s.ok()) return s;
    } else if (Status s = append(params.input, params.audio, params.audio_len, &pcm); !s.ok()) {
      return s;
    }
    if (rate < 8000 || rate > 48000 || pcm.size() * 40 < static_cast<size_t>(rate)) {
      return Status::Error(MM_ERR_INVALID_AUDIO, "Moonshine expects at least 25 milliseconds at 8 to 48 kHz", "audio");
    }
    if (pcm.size() / static_cast<size_t>(rate) >= kMaxSamples / kSampleRate) {
      return Status::Error(MM_ERR_AUDIO_TOO_LONG, "audio is longer than four hours", "audio");
    }
    job->pcm = rate == kSampleRate ? std::move(pcm) : vc::resample(pcm, rate, kSampleRate);
    job->closed = true;
    return add(std::move(job));
  }

  Status asr_stream_open(const vc::RequestHandle& handle, const mm_asr_params& params) override {
    if (params.input != MM_AUDIO_IN_PCM_F32 && params.input != MM_AUDIO_IN_PCM_S16) {
      return Status::Error(MM_ERR_UNSUPPORTED_AUDIO_FORMAT, "Moonshine streams take f32 or s16 PCM", "audio");
    }
    if (params.sample_rate != kSampleRate) {
      return Status::Error(MM_ERR_INVALID_AUDIO, "Moonshine streams take 16 kHz audio", "sample_rate");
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
    if (Status s = append(job->format, audio, len, &pcm); !s.ok()) return s;
    // A live stream has no total length limit; only the audio waiting to be read is bounded.
    if (job->pcm.size() + pcm.size() > kMaxBacklog) {
      return Status::Error(MM_ERR_AUDIO_TOO_LONG, "more than 30 minutes of audio is waiting; send it more slowly", "audio");
    }
    job->pcm.insert(job->pcm.end(), pcm.begin(), pcm.end());
    dispatch();
    return Status::Ok();
  }

  Status asr_stream_finalize(uint64_t id) override {
    std::lock_guard lock(mutex_);
    Job* job = open_stream(id);
    if (!job) return Status::Error(MM_ERR_INVALID_HANDLE, "unknown stream");
    if (job->closed) return Status::Error(MM_ERR_INPUT_ALREADY_CLOSED, "stream already finalized");
    job->closed = true;
    dispatch();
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
    for (std::thread& worker : workers_) {
      if (worker.joinable()) worker.join();
    }
  }

 private:
  Status add(std::shared_ptr<Job> job) {
    std::lock_guard lock(mutex_);
    if (stopping_) return Status::Error(MM_ERR_NOT_READY, "Moonshine is shutting down");
    jobs_.push_back(std::move(job));
    dispatch();
    return Status::Ok();
  }

  // Under the lock: wakes the workers and, while a recording is due, starts the first idle one if it is not running.
  void dispatch() {
    ready_.notify_all();
    if (stopping_ || std::none_of(jobs_.begin(), jobs_.end(), due)) return;
    const auto lane = static_cast<size_t>(std::find(busy_.begin(), busy_.end(), false) - busy_.begin());
    if (lane == busy_.size() || alive_[lane]) return;
    if (workers_[lane].joinable()) workers_[lane].join();  // it has returned
    try {
      workers_[lane] = std::thread([this, lane] { work(static_cast<int>(lane)); });
      alive_[lane] = true;
    } catch (const std::system_error&) {  // out of threads: the other workers take the recording
      busy_[lane] = true;  // shortcut: not tried again until the model loads again
      dispatch();          // the turn is the next idle worker's
    }
  }

  Job* open_stream(uint64_t id) {
    for (auto& job : jobs_) {
      if (job->id == id && job->stream) return job.get();
    }
    return nullptr;
  }

  static Status append(int32_t format, const void* audio, size_t len, std::vector<float>* out) {
    const bool f32 = format == MM_AUDIO_IN_PCM_F32;
    const size_t bytes = f32 ? sizeof(float) : sizeof(int16_t);
    if ((!audio && len) || len % bytes) {
      return Status::Error(MM_ERR_INVALID_AUDIO, "Moonshine expects whole mono PCM samples", "audio");
    }
    out->resize(len / bytes);
    if (f32) {
      if (len) std::memcpy(out->data(), audio, len);
    } else {
      const auto* data = static_cast<const uint8_t*>(audio);
      for (size_t i = 0; i < out->size(); ++i) {
        (*out)[i] = static_cast<float>(static_cast<int16_t>(data[2 * i] | (data[2 * i + 1] << 8))) / 32768.f;
      }
    }
    return finite(*out);
  }

  static Status finite(const std::vector<float>& pcm) {
    if (!std::all_of(pcm.begin(), pcm.end(), [](float x) { return std::isfinite(x); })) {
      return Status::Error(MM_ERR_INVALID_AUDIO, "Moonshine audio contains nonfinite samples", "audio");
    }
    return Status::Ok();
  }

  static Status make_job(const vc::RequestHandle& handle, const mm_asr_params& params, std::shared_ptr<Job>* out) {
    if (params.task != MM_ASR_TRANSCRIBE || params.temperature != 0 || (params.prompt && *params.prompt) ||
        params.beam_size > 1) {
      return unsupported("Moonshine translation, a text prompt, sampling or beam search");
    }
    if (params.timestamps == MM_TIMESTAMPS_WORD) return unsupported("Moonshine word timestamps");
    if (params.language && *params.language && std::strcmp(params.language, "en") != 0) {
      return Status::Error(MM_ERR_INVALID_LANGUAGE, "Moonshine Streaming transcribes English (en) only", "language");
    }
    auto job = std::make_shared<Job>();
    if (params.control_json && *params.control_json) {
      vc::json::Value control;
      std::string error;
      if (!vc::json::parse(params.control_json, &control, &error) || !control.is_object()) {
        return Status::Error(MM_ERR_INVALID_REQUEST, "Moonshine control must be a JSON object", "control");
      }
      for (const auto& [key, value] : control.obj) {
        const bool whole = value.is_number() && std::floor(value.num) == value.num;
        if (key == "max_tokens" && whole && value.num >= 1 && value.num <= 1000) {
          job->max_tokens = static_cast<int>(value.num);
        } else if (key == "max_chunk_sec" && whole && value.num >= 1 && value.num <= kMaxPartSeconds) {
          job->max_part_s = static_cast<int>(value.num);
        } else {
          return Status::Error(MM_ERR_INVALID_REQUEST,
                               "Moonshine takes the controls max_tokens (1 to 1000) and max_chunk_sec (1 to 30), "
                               "whole numbers",
                               "control");
        }
      }
    }
    job->id = handle.id;
    job->deadline = params.deadline_ns;
    job->partial = (params.flags & MM_REQ_PARTIAL_TEXT) != 0;
    *out = std::move(job);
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

  void transcript(const Job& job, std::string text, bool final) {
    if (text.empty()) return;
    vc::EventRecord event;
    event.kind = MM_EVENT_TRANSCRIPT;
    event.text = std::move(text);
    event.segment_index = job.segments;
    if (final) {
      event.is_final = 1;
      event.fields_json = "{\"language\":\"en\"}";
      event.t0_ms = job.base * 1000 / kSampleRate;
      event.t1_ms = (job.base + static_cast<int64_t>(job.part)) * 1000 / kSampleRate;
    }
    sink_->publish(job.id, std::move(event));
  }

  void add_token(Job& job, int token) {
    std::string piece = lanes_[0]->piece(token);  // reads the pack's tokens only
    // Each part's first space goes, as the publisher's decoder strips it; a space joins it to the part before.
    if (job.text.empty() && !piece.empty()) {
      if (piece.front() == ' ') piece.erase(0, 1);
      if (job.segments && !piece.empty()) piece.insert(0, 1, ' ');
    }
    job.text += piece;
    if (!job.sent && job.boundary.possible(job.text)) return;
    publish_partial(job);
  }

  void publish_partial(Job& job) {
    if (!job.partial) return;
    const size_t whole = whole_characters(job.text);
    if (whole <= job.sent) return;
    transcript(job, job.text.substr(job.sent, whole - job.sent), false);
    job.sent = whole;
  }

  // Reuse the slot after the original part ends. Regular batch steps still check
  // cancellation and deadlines, but no text from this second decode is published.
  bool check_boundary(mm_moonshine::Model& model, Job& job) {
    if (job.sent || job.boundary.next(job.text).empty()) return false;
    const size_t n = job.tail.size() + std::min(job.part, kContext);
    const int limit = static_cast<int>(n * mm_moonshine::kTokensPerSecondX10 / (10 * kSampleRate)) - 1;
    if (limit < 3) return false;
    try {
      job.tail.reserve(n);
      {
        std::lock_guard guard(mutex_);
        job.tail.insert(job.tail.end(), job.pcm.begin(), job.pcm.begin() + std::min(job.part, kContext));
      }
      model.release(job.slot);
      const mm_moonshine::Model::Audio audio{job.slot, job.tail.data(), static_cast<int64_t>(n)};
      model.encode({&audio, 1});
    } catch (const std::exception&) {
      return false;  // This optional encode only writes the finished slot. Keep the original text.
    }
    job.limit = limit;
    job.checking = true;
    job.check.clear();
    return true;
  }

  // The caller then takes the job out of its slot, under the lock and together with the audio that was transcribed.
  void finish_part(mm_moonshine::Model& model, Job& job) {
    publish_partial(job);
    transcript(job, job.text, true);
    if (!job.text.empty()) ++job.segments;
    job.text.clear();
    job.sent = 0;
    model.release(job.slot);
  }

  // Workers that run side by side allocate and free buffers of many sizes, which glibc's arenas keep. From then on,
  // blocks over 1 MiB are mapped instead, and so go back to the system when freed. This holds for the whole process,
  // a runner of this model. A recording that has always been alone leaves the allocator as it was.
  static void map_large_blocks() {
#ifdef __GLIBC__
    static const bool set = mallopt(M_MMAP_THRESHOLD, 1 << 20) && mallopt(M_TRIM_THRESHOLD, 128 << 10);
    static_cast<void>(set);
#endif
  }

  // A CPU worker after the first gets its backend and caches when it first starts, and keeps them.
  bool equip(int lane) noexcept {
    try {
      if (!lanes_[lane]) {
        const ggml_backend_t backend = mm_cohere_asr::init_cpu_backend();
        if (backend) lanes_[lane] = std::make_unique<mm_moonshine::Model>(*lanes_[0], backend);
      }
    } catch (const std::exception&) {  // out of memory: the other workers take the recordings
    }
    return lanes_[lane] != nullptr;
  }

  void work(int lane) {
    const bool equipped = equip(lane);
    std::unique_lock lock(mutex_);
    if (!equipped) {
      alive_[lane] = false;
      busy_[lane] = true;  // never idle, so the turn passes to another worker
      dispatch();          // for the recordings it was started for
      return;
    }
    mm_moonshine::Model& model = *lanes_[lane];
    std::vector<std::shared_ptr<Job>> active, admitted;
    std::vector<std::pair<std::shared_ptr<Job>, Status>> finished;
    std::vector<mm_moonshine::Model::Audio> audio;
    std::vector<std::vector<float>> copies;
    std::vector<int> slots;
    std::vector<int32_t> tokens;
    std::vector<bool> used(batch_, false);
    int held = 0;  // steps that recordings have waited to be encoded together
    bool freed = false;  // a slot since the others were woken
    int64_t worked = vc::monotonic_ns();
    for (;;) {
      // Cancelled, expired and fully transcribed requests end here.
      const int64_t now = vc::monotonic_ns();
      for (auto it = jobs_.begin(); it != jobs_.end();) {
        Job& job = **it;
        if (job.slot >= 0 && job.lane != lane) {  // another worker's
          ++it;
          continue;
        }
        if (job.cancellation == MM_OK && job.deadline > 0 && now >= job.deadline) {
          job.cancellation = MM_ERR_DEADLINE_EXCEEDED;
        }
        const bool over = job.closed && job.slot < 0 && !job.retry &&
                          (job.pcm.size() < kMinSamples || all_pause(job.pcm, job.quiet));
        if (job.cancellation != MM_OK || over) {
          if (job.slot >= 0) {
            used[job.slot] = false;
            model.release(job.slot);
            std::erase(active, *it);
            freed = true;
          }
          finished.emplace_back(*it, job.cancellation != MM_OK
                                         ? Status::Error(job.cancellation, "Moonshine request cancelled")
                                         : Status::Ok());
          it = jobs_.erase(it);
        } else {
          ++it;
        }
      }
      // Recordings that have audio ready take free slots, oldest first. An encode costs about as much for several as
      // for one, so while others are being decoded, wait for a few arrivals, at most kPatience tokens.
      const auto waiting = std::count_if(jobs_.begin(), jobs_.end(), [](const auto& job) { return job->slot < 0; });
      const bool gather = !active.empty() && waiting < kGather && held < kPatience;
      held = gather && waiting ? held + 1 : 0;
      admitted.clear();
      audio.clear();
      copies.clear();
      int64_t longest = 0;
      int free = 0;
      // Several workers hold at most two full encodes' states between them (two of the longest parts, or about a
      // dozen recordings of a few seconds), so that their caches stay below what one worker's can come to.
      const bool shared = lanes_.size() > 1;
      int64_t held_states = 0;
      if (shared) {
        for (const auto& job : jobs_) {
          if (job->slot >= 0) held_states += static_cast<int64_t>(job->part) / mm_moonshine::kSamplesPerState + 1;
        }
      }
      // New recordings go to idle workers, the first of them first (a lone user stays on one, and so does its memory),
      // spread evenly over them. Once every worker is busy, each fills its free slots.
      const auto arrived = std::count_if(jobs_.begin(), jobs_.end(), due);
      busy_[lane] = !active.empty();
      const auto idle = std::count(busy_.begin(), busy_.end(), false);
      const bool turn = idle == 0 || std::find(busy_.begin(), busy_.end(), false) - busy_.begin() == lane;
      const auto most = idle == 0 ? batch_ : (arrived + idle - 1) / idle;
      for (auto& job : jobs_) {
        if (gather || !turn || static_cast<int64_t>(admitted.size()) >= most) break;
        if (job->slot >= 0) continue;
        while (free < batch_ && used[free]) ++free;
        if (free >= batch_) break;
        const size_t part = ready_part(*job);
        if (!part) continue;
        const int64_t states = std::max<int64_t>(longest, static_cast<int64_t>(part) / mm_moonshine::kSamplesPerState + 1);
        if (!admitted.empty() && states * static_cast<int64_t>(admitted.size() + 1) > states_budget_) break;
        const int64_t own = static_cast<int64_t>(part) / mm_moonshine::kSamplesPerState + 1;
        if (shared && held_states && held_states + own > 2 * states_budget_) break;
        held_states += own;
        longest = states;
        job->slot = free;
        job->lane = lane;
        job->part = part;
        job->limit = std::max<int>(1, static_cast<int>(static_cast<int64_t>(part) * mm_moonshine::kTokensPerSecondX10 /
                                                       (10 * kSampleRate)) - 1);
        if (job->max_tokens) job->limit = std::min(job->limit, job->max_tokens);
        used[free] = true;
        copies.emplace_back(job->pcm.begin(), job->pcm.begin() + part);
        admitted.push_back(job);
      }
      busy_[lane] = !active.empty() || !admitted.empty();
      // Wake the others: after taking recordings it is another worker's turn, and after a slot came free it may be.
      if (!admitted.empty() || freed) dispatch();
      freed = false;
      if (finished.empty() && admitted.empty() && active.empty()) {
        if (stopping_ && jobs_.empty()) return;
        // A worker after the first returns when idle for a second, and its OpenMP threads with it: while there are
        // more of those than CPUs, libgomp hardly spins, which would slow a lone user.
        if (lane && now - worked > 1'000'000'000) {
          model.trim();  // it holds no recording; the model itself stays
          alive_[lane] = false;
          return;
        }
        ready_.wait_for(lock, std::chrono::milliseconds(200));  // wakes for deadlines of quiet streams
        continue;
      }
      worked = now;
      // The workers that have recordings share the threads; the first of them take what does not divide.
      int running = 0, before = 0;
      for (size_t i = 0; i < busy_.size(); ++i) {
        if (!busy_[i] || !alive_[i]) continue;
        ++running;
        before += static_cast<int>(i) < lane;
      }
      running = std::max(running, 1);
      lock.unlock();
      model.set_threads(std::max(1, threads_ / running + (before < threads_ % running)));
      // Beside other busy workers, size this one's buffers for the recordings it is about to take, not for the longest
      // it has ever had. A worker that is alone keeps its buffers.
      if (running > 1 && active.empty() && !admitted.empty()) {
        model.trim();
        map_large_blocks();
      }
      for (const auto& [job, status] : finished) done(*job, status);
      finished.clear();
      try {
        if (!admitted.empty()) {
          for (size_t i = 0; i < admitted.size(); ++i) {
            audio.push_back({admitted[i]->slot, copies[i].data(), static_cast<int64_t>(copies[i].size())});
          }
          model.encode(audio);
          if (running > 1) model.drop_encoder();  // decoding does not use it, and the other workers need theirs
          active.insert(active.end(), admitted.begin(), admitted.end());
        }
        if (!active.empty()) {
          slots.clear();
          for (const auto& job : active) slots.push_back(job->slot);
          tokens.resize(slots.size());
          model.step(slots, tokens.data());
          for (size_t i = 0; i < active.size(); ++i) {
            Job& job = *active[i];
            if (tokens[i] < 0 && !job.checking) {  // finite but extreme samples can overflow the model: only this request fails
              used[job.slot] = false;
              model.release(job.slot);
              {
                std::lock_guard guard(mutex_);
                jobs_.remove(active[i]);
              }
              done(job, Status::Error(MM_ERR_TRANSCRIPTION_FAILED, "Moonshine got no result from this audio"));
              active[i].reset();
              freed = true;
              continue;
            }
            const bool end = tokens[i] == model.eos();
            const bool complete = job.checking || end;  // the original part reached EOS
            if (job.checking) {
              if (!end && tokens[i] >= 0) {
                job.check += model.piece(tokens[i]);
                if (--job.limit > 0) continue;
              }
              if (end && job.boundary.confirms(job.text, job.check)) job.text.erase(0, 1 + job.boundary.word.size());
              job.checking = false;
            } else {
              if (!end) add_token(job, tokens[i]);
              if (!end && --job.limit > 0) continue;
              if (end && check_boundary(model, job)) continue;
            }
            const bool empty = end && job.text.empty();
            if (!empty) {
              job.boundary.word.clear();
              if (complete && job.stream && !job.max_tokens && job.max_part_s >= 4) {
                try {
                  job.boundary.remember(job.text);
                  if (!job.boundary.word.empty()) job.tail.reserve(std::min(job.part, kContext));
                } catch (const std::bad_alloc&) {
                  job.boundary.word.clear();
                }
              }
            }
            used[job.slot] = false;
            finish_part(model, job);
            std::lock_guard guard(mutex_);
            job.slot = -1;
            if (!empty || !retry_at_pause(job)) {
              if (empty) job.boundary.word.clear();
              if (!job.boundary.word.empty()) {
                auto last = job.pcm.begin() + static_cast<std::ptrdiff_t>(job.part);
                job.tail.assign(last - std::min(job.part, kContext), last);
              }
              if (job.retry) --job.retry;
              job.base += static_cast<int64_t>(job.part);
              job.pcm.erase(job.pcm.begin(), job.pcm.begin() + static_cast<std::ptrdiff_t>(job.part));
              job.scanned = 0;
            }
            active[i].reset();
            freed = true;
          }
          std::erase(active, nullptr);
        }
        lock.lock();
      } catch (const std::exception& error) {
        const auto status = Status::Error(MM_ERR_TRANSCRIPTION_FAILED, error.what());
        lock.lock();
        active.insert(active.end(), admitted.begin(), admitted.end());
        for (const auto& job : active) {
          if (!job || job->slot < 0 || job->lane != lane) continue;  // ended, listed twice, or another worker's by now
          used[job->slot] = false;
          model.release(job->slot);
          job->slot = -1;
          jobs_.remove(job);
          done(*job, status);
        }
        active.clear();
        freed = true;
      }
    }
  }

  vc::EventSink* sink_;
  std::vector<std::unique_ptr<mm_moonshine::Model>> lanes_;  // one a worker, over the same weights
  const int threads_, batch_;
  const int64_t states_budget_;  // encoder states of one encode call, padding included
  std::mutex mutex_;
  std::condition_variable ready_;
  std::list<std::shared_ptr<Job>> jobs_;
  std::vector<bool> busy_, alive_;  // which workers have a recording; which are running
  bool stopping_ = false;
  std::vector<std::thread> workers_;
};

class Plugin final : public vc::ModelPlugin {
 public:
  explicit Plugin(const char* name) : name_(name) {}
  const char* name() const override { return name_; }
  int32_t task() const override { return MM_TASK_ASR; }
  uint32_t caps() const override { return kCaps; }
  bool supports_metal() const override { return true; }

  Status load(const vc::LoadContext& ctx, std::unique_ptr<vc::ModelInstance>* out) override {
    const char* wanted = nullptr;
    switch (ctx.device_kind) {
      case MM_DEVICE_CPU: break;
      case MM_DEVICE_CUDA: wanted = "CUDA"; break;
      case MM_DEVICE_HIP: wanted = "ROCm"; break;
      case MM_DEVICE_METAL: wanted = "MTL"; break;
      case MM_DEVICE_VULKAN: wanted = "Vulkan"; break;
      default: return Status::Error(MM_ERR_NO_BACKEND, "Unsupported Moonshine device kind", "backend");
    }
    if (!ctx.desc || !ctx.desc->pack || !*ctx.desc->pack) {
      return Status::Error(MM_ERR_INVALID_ARGUMENT, "A Moonshine GGUF pack is required", "pack");
    }
    vc::json::Value options;
    std::string error;
    if (!vc::json::parse(ctx.options_json, &options, &error) || !options.is_object()) {
      return Status::Error(MM_ERR_INVALID_ARGUMENT, "Moonshine options must be a JSON object", "options");
    }
    // One thread per physical core this process may run on, within a CPU quota.
    int threads = static_cast<int>(std::thread::hardware_concurrency() / 2);
#ifdef __linux__
    cpu_set_t cpus;
    if (sched_getaffinity(0, sizeof(cpus), &cpus) == 0) {
      const std::vector<int>& core_of = vc::platform::cpu_topology().core_of;
      std::set<int> cores;
      int listed = 0;
      for (int cpu = 0; cpu < static_cast<int>(core_of.size()); ++cpu) {
        if (!CPU_ISSET(cpu, &cpus)) continue;
        cores.insert(core_of[cpu]);
        ++listed;
      }
      threads = listed == CPU_COUNT(&cpus) ? static_cast<int>(cores.size()) : std::min(threads, CPU_COUNT(&cpus));
    }
#endif
    threads = std::clamp(vc::platform::within_cpu_limit(threads), 1, 8);
    int batch = wanted ? 16 : 4;
    const auto* count = options.get("threads");
    const auto* streams = options.get("batch");
    const auto* workers = options.get("lanes");
    if (options.obj.size() != static_cast<size_t>((count != nullptr) + (streams != nullptr) + (workers != nullptr))) {
      return Status::Error(MM_ERR_INVALID_ARGUMENT, "Moonshine supports the options threads, batch and lanes", "options");
    }
    const auto whole = [](const vc::json::Value* v, int low, int high) {
      return v->is_number() && v->num >= low && v->num <= high && std::floor(v->num) == v->num;
    };
    if (count && !whole(count, 1, 256)) {
      return Status::Error(MM_ERR_INVALID_ARGUMENT, "Moonshine threads must be a whole number from 1 to 256", "threads");
    }
    if (streams && !whole(streams, 1, 256)) {
      return Status::Error(MM_ERR_INVALID_ARGUMENT, "Moonshine batch must be a whole number from 1 to 256", "batch");
    }
    if (workers && !whole(workers, 1, 256)) {
      return Status::Error(MM_ERR_INVALID_ARGUMENT, "Moonshine lanes must be a whole number from 1 to 256", "lanes");
    }
    if (count) threads = static_cast<int>(count->num);
    if (streams) batch = static_cast<int>(streams->num);
    // CPU only, and no more workers than threads to give them. By default one for each thread, up to the catalog's 8,
    // where it has been measured.
#if defined(__linux__) && defined(__x86_64__)
    const int usual = std::min(threads, 8);
#else
    const int usual = 1;
#endif
    const int lanes = wanted ? 1 : std::min(workers ? static_cast<int>(workers->num) : usual, threads);

    ggml_backend_t backend = nullptr;
    mm_cohere_asr::load_backends();  // packaged builds ship each ggml backend, CUDA too, as a module
    if (!wanted) {
      backend = mm_cohere_asr::init_cpu_backend();
    } else if (const auto registry = ggml_backend_reg_by_name(wanted);
               registry && ctx.device >= 0 && static_cast<size_t>(ctx.device) < ggml_backend_reg_dev_count(registry)) {
      backend = ggml_backend_dev_init(ggml_backend_reg_dev_get(registry, static_cast<size_t>(ctx.device)), nullptr);
    }
    if (!backend) {
      return Status::Error(MM_ERR_NO_BACKEND,
                           std::string("Moonshine cannot use ") + (wanted ? wanted : "CPU") + " device " +
                               std::to_string(ctx.device) + ". Check the driver or "
                               "run on the CPU (multimodal: --device cpu).",
                           "backend");
    }
    try {
      *out = std::make_unique<Instance>(ctx.sink, std::filesystem::path(reinterpret_cast<const char8_t*>(ctx.desc->pack)),
                                        threads, batch, lanes, backend, wanted != nullptr);
      return Status::Ok();
    } catch (const std::bad_alloc&) {
      return Status::Error(MM_ERR_GPU_MEMORY_LIMIT, "Not enough memory for the Moonshine weights", "backend");
    } catch (const std::exception& failure) {
      return Status::Error(MM_ERR_INTEGRITY, failure.what(), "pack");
    }
  }

 private:
  const char* name_;
};

}  // namespace

MM_DECLARE_PLUGINS(moonshine_asr) {
  // Not "small": the Windows headers define it as a macro.
  static Plugin tiny{"moonshine-streaming-tiny"}, mid{"moonshine-streaming-small"}, medium{"moonshine-streaming-medium"};
  registry.add(&tiny);
  registry.add(&mid);
  registry.add(&medium);
}

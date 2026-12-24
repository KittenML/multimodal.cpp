// The nemotron-3.5-asr-streaming plugin: Nemotron 3.5 ASR streaming, offline and streamed. One worker thread batches the next
// block of every request that has audio ready through the encoder, then runs their greedy searches together.
#include "frontend.h"
#include "model.h"
#include "../cohere_asr/cpu_backend.h"

#include "vc/audio.h"
#include "../../core/src/registry/json_lite.h"
#include "vc/model.h"
#include "vc/platform.h"
#include "vc/platform/cpu_features.h"
#include "vc/registry.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <iterator>
#include <limits>
#include <list>
#include <mutex>
#include <new>
#include <optional>
#include <set>
#include <stdexcept>
#include <thread>
#include <vector>

#ifdef __linux__
#include <sched.h>
#endif

namespace {

using vc::Status;
using mm_nemotron::kBlank;
using mm_nemotron::kFrameMs;
using mm_nemotron::kHalfWindow;
using mm_nemotron::kHop;
using mm_nemotron::kMels;
using mm_nemotron::kSampleRate;
using mm_nemotron::kState;

constexpr uint32_t kCaps = MM_CAP_ASR | MM_CAP_AUDIO_STREAM_IN | MM_CAP_WORD_TIMESTAMPS |
                           MM_CAP_SEGMENT_TIMESTAMPS | MM_CAP_LANGUAGE_DETECT | MM_CAP_CROSS_REQUEST_BATCHING;
constexpr size_t kMaxSamples = 4ull * 3600 * kSampleRate;
constexpr size_t kMaxBacklog = 30ull * 60 * kSampleRate;  // live audio that may wait to be transcribed
constexpr int kBlockFrames = 256;    // encoder frames (20 s) one request computes in one step
constexpr int kBatchFrames = 2048;   // and all requests of a step together, which bounds the activations
constexpr int kLiveBlockFrames = 64;  // recordings take shorter steps (5 s) beside a live stream

struct Token {
  int id;
  int64_t frame;
};

// A sentence of the transcript.
struct Segment {
  size_t begin = 0;             // its first byte of the text
  int64_t first = -1, last = 0;  // frames of its first and last word
  std::string words{};          // JSON objects, comma separated
};

struct Transcript {
  std::string text, language;
  std::vector<Segment> segments{Segment{}};  // never empty; the last one may still grow
  // The word and sentence being read.
  std::string word{};
  int64_t begin = 0, end = 0;
  int closed = 0;  // 1: the sentence ends at the next word, 2: at the next piece
  bool spaced = false, first = true;
};

struct Job {
  uint64_t id = 0;
  int64_t deadline = 0;
  bool stream = false, closed = false, words = false, partial = false;
  std::chrono::steady_clock::time_point fed{};  // when a stream last sent audio
  bool tags = false;  // keep the language tags the model writes in auto mode (strip_lang_tags false)
  int chunk = 4;  // encoder frames per chunk: the lookahead plus one
  int prompt = mm_nemotron::kDefaultPrompt;
  std::string language;  // as requested; empty = auto
  int32_t format = MM_AUDIO_IN_PCM_F32;
  std::vector<float> pcm;  // 16 kHz mono; a live stream drops what it has transcribed
  int64_t base = 0;        // samples dropped from the front of pcm
  int64_t samples() const { return base + static_cast<int64_t>(pcm.size()); }
  int32_t cancellation = MM_OK;
  // The worker's own.
  int slot = -1;
  int64_t past = 0;  // encoder frames computed
  mm_nemotron::DecoderState state;
  std::vector<Token> tokens;  // decoded and not yet read into the transcript
  Transcript heard{};
  size_t sent = 0;       // bytes of the transcript already published as deltas
  size_t published = 0;  // sentences already published as segments
};

// What one step computes for one request, copied out so that audio can keep arriving.
struct Work {
  std::shared_ptr<Job> job;
  std::vector<float> audio{};  // the samples the block's mel frames read
  int64_t first_sample = 0, samples = 0;
  bool closed = false;
  int64_t valid = 0;  // encoder frames of this block that the request has
};

// Mel frames that are complete for a stream of n samples.
int64_t complete_frames(int64_t n) { return n < kHalfWindow ? 0 : (n - kHalfWindow) / kHop + 1; }

// Encoder frames a request can compute now, beyond those it has.
int64_t ready_frames(const Job& job) {
  const int64_t n = job.samples();
  if (job.closed) return n < kHop ? 0 : mm_nemotron::encoder_frames(n / kHop) - job.past;
  const int64_t mel = complete_frames(n);
  // Encoder frame f reads mel frames up to 8 f.
  return mel == 0 ? 0 : (mel - 1) / 8 + 1 - job.past;
}

class Instance final : public vc::ModelInstance {
 public:
  Instance(vc::EventSink* sink, const std::filesystem::path& path, int threads, int batch, ggml_backend_t backend)
      : sink_(sink), model_(path, threads, backend), batch_(batch), worker_([this] { work(); }) {}
  ~Instance() override { shutdown(); }

  void info(mm_model_info* out) const override {
    out->task = MM_TASK_ASR;
    out->sample_rate = kSampleRate;
    out->caps = kCaps;
  }

  Status asr_submit(const vc::RequestHandle& handle, const mm_asr_params& params) override {
    std::shared_ptr<Job> job;
    if (Status s = make_job(handle, params, &job); !s.ok()) return s;
    std::vector<float> pcm;
    int rate = params.sample_rate;
    if (params.input == MM_AUDIO_IN_ENCODED) {
      std::string error;
      if (!vc::decode_wav({static_cast<const char*>(params.audio), params.audio_len}, &pcm, &rate, &error)) {
        return Status::Error(MM_ERR_UNSUPPORTED_AUDIO_FORMAT, "Nemotron accepts PCM WAV in the native CLI", "audio");
      }
      if (!error.empty()) return Status::Error(MM_ERR_INVALID_AUDIO, error, "audio");
    } else if (Status s = append(params.input, params.audio, params.audio_len, &pcm); !s.ok()) {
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
    std::lock_guard lock(mutex_);
    if (stopping_) return Status::Error(MM_ERR_NOT_READY, "Nemotron is shutting down");
    jobs_.push_back(std::move(job));
    ready_.notify_one();
    return Status::Ok();
  }

  Status asr_stream_open(const vc::RequestHandle& handle, const mm_asr_params& params) override {
    if (params.input != MM_AUDIO_IN_PCM_F32 && params.input != MM_AUDIO_IN_PCM_S16) {
      return Status::Error(MM_ERR_UNSUPPORTED_AUDIO_FORMAT, "Nemotron streams take f32 or s16 PCM", "audio");
    }
    if (params.sample_rate != kSampleRate) {
      return Status::Error(MM_ERR_INVALID_AUDIO, "Nemotron streams take 16 kHz audio", "sample_rate");
    }
    std::shared_ptr<Job> job;
    if (Status s = make_job(handle, params, &job); !s.ok()) return s;
    job->stream = job->partial = true;
    job->format = params.input;
    std::lock_guard lock(mutex_);
    if (stopping_) return Status::Error(MM_ERR_NOT_READY, "Nemotron is shutting down");
    jobs_.push_back(std::move(job));
    return Status::Ok();
  }

  Status asr_stream_feed(uint64_t id, const void* audio, size_t len) override {
    std::lock_guard lock(mutex_);
    Job* job = open_stream(id);
    if (!job) return Status::Error(MM_ERR_INVALID_HANDLE, "unknown stream");
    if (job->closed) return Status::Error(MM_ERR_INPUT_ALREADY_CLOSED, "stream already finalized", "audio");
    std::vector<float> pcm;
    if (Status s = append(job->format, audio, len, &pcm); !s.ok()) return s;
    if (static_cast<size_t>(job->samples()) + pcm.size() > kMaxSamples) {
      return Status::Error(MM_ERR_AUDIO_TOO_LONG, "audio is longer than four hours", "audio");
    }
    if (job->pcm.size() + pcm.size() > kMaxBacklog) {
      return Status::Error(MM_ERR_AUDIO_TOO_LONG, "more than 30 minutes of audio is waiting; send it more slowly", "audio");
    }
    job->pcm.insert(job->pcm.end(), pcm.begin(), pcm.end());
    job->fed = std::chrono::steady_clock::now();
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

  static Status append(int32_t format, const void* audio, size_t len, std::vector<float>* out) {
    const bool f32 = format == MM_AUDIO_IN_PCM_F32;
    const size_t bytes = f32 ? sizeof(float) : sizeof(int16_t);
    if ((!audio && len) || len % bytes) {
      return Status::Error(MM_ERR_INVALID_AUDIO, "Nemotron expects whole mono PCM samples", "audio");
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
    if (!std::all_of(out->begin(), out->end(), [](float x) { return std::isfinite(x); })) {
      return Status::Error(MM_ERR_INVALID_AUDIO, "Nemotron audio contains nonfinite samples", "audio");
    }
    return Status::Ok();
  }

  // Options shared by offline and streamed requests.
  Status make_job(const vc::RequestHandle& handle, const mm_asr_params& params, std::shared_ptr<Job>* out) {
    if (params.task != MM_ASR_TRANSCRIBE || params.temperature != 0 || (params.prompt && *params.prompt) ||
        params.beam_size > 1) {
      return unsupported("Nemotron translation, a text prompt, sampling or beam search");
    }
    auto job = std::make_shared<Job>();
    job->id = handle.id;
    job->deadline = params.deadline_ns;
    job->words = params.timestamps == MM_TIMESTAMPS_WORD;
    job->partial = (params.flags & MM_REQ_PARTIAL_TEXT) != 0;
    if (params.language && *params.language) {
      const auto found = model_.languages().find(params.language);
      if (found == model_.languages().end()) {
        return Status::Error(MM_ERR_INVALID_LANGUAGE,
                             "Nemotron does not know the language '" + std::string(params.language) + "'", "language");
      }
      job->prompt = found->second;
      if (found->second != mm_nemotron::kDefaultPrompt) job->language = found->first;
    }
    job->heard.language = job->language;
    if (params.control_json && *params.control_json) {
      vc::json::Value control;
      std::string error;
      if (!vc::json::parse(params.control_json, &control, &error) || !control.is_object()) {
        return Status::Error(MM_ERR_INVALID_REQUEST, "control must be a JSON object", "control");
      }
      const auto* value = control.get("num_lookahead_tokens");
      const auto* strip = control.get("strip_lang_tags");
      if (control.obj.size() != static_cast<size_t>((value != nullptr) + (strip != nullptr))) {
        return Status::Error(MM_ERR_INVALID_REQUEST, "Nemotron accepts the controls num_lookahead_tokens and strip_lang_tags",
                             "control");
      }
      if (value) {
        double n = -1;
        if (value->is_number()) n = value->num;
        else if (value->is_string()) {
          for (const char* allowed : {"0", "1", "3", "6", "13"}) {
            if (value->str == allowed) n = std::atoi(allowed);
          }
        }
        if (n != 0 && n != 1 && n != 3 && n != 6 && n != 13) {
          return Status::Error(MM_ERR_INVALID_REQUEST, "num_lookahead_tokens must be 0, 1, 3, 6 or 13", "control");
        }
        job->chunk = static_cast<int>(n) + 1;
      }
      if (strip) {
        if (!(strip->is_bool() || (strip->is_string() && (strip->str == "true" || strip->str == "false")))) {
          return Status::Error(MM_ERR_INVALID_REQUEST, "strip_lang_tags must be true or false", "control");
        }
        job->tags = strip->is_bool() ? !strip->b : strip->str == "false";
      }
    }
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

  void work() {
    std::unique_lock lock(mutex_);
    std::vector<std::pair<std::shared_ptr<Job>, Status>> finished;
    std::vector<Work> batch;
    bool recordings_turn = false;  // the last step served live audio while a recording waited
    for (;;) {
      // Cancelled, expired and fully transcribed requests end here.
      const int64_t now = vc::monotonic_ns();
      for (auto it = jobs_.begin(); it != jobs_.end();) {
        Job& job = **it;
        if (job.cancellation == MM_OK && job.deadline > 0 && now >= job.deadline) {
          job.cancellation = MM_ERR_DEADLINE_EXCEEDED;
        }
        if (job.cancellation != MM_OK || (job.closed && ready_frames(job) <= 0)) {
          finished.emplace_back(*it, job.cancellation != MM_OK
                                         ? Status::Error(job.cancellation, "Nemotron request cancelled")
                                         : Status::Ok());
          it = jobs_.erase(it);
        } else {
          ++it;
        }
      }
      // The first request with work picks the chunk size; others with the same one may join its step. Live streams
      // pick first, and every other step is the recordings' own while they wait, so neither can starve the other.
      int chunk = 0;
      batch.clear();
      // A request keeps its place in the caches until it ends, so a recording starts only while fewer than a full batch
      // have one. The first recording always may.
      int places = 0, recordings = 0;
      for (const auto& job : jobs_) {
        places += job->slot >= 0;
        recordings += job->slot >= 0 && !job->stream;
      }
      std::optional<bool> room;  // asked once a pass: the driver is too slow to ask for every request that waits
      for (const bool live : {!recordings_turn, recordings_turn}) {
        if (recordings_turn && live && !batch.empty()) break;
        for (const auto& job : jobs_) {
          const int64_t ready = ready_frames(*job);
          if (job->stream != live || ready < (job->closed ? 1 : job->chunk)) continue;
          // The card had no memory for more places than this: wait until a request ends or the card has room again.
          if (job->slot < 0 && places > 0 && places >= most_places_ && !(room ? *room : *(room = model_.has_room()))) continue;
          // Before the chunk check: a recording that cannot join this step keeps its place from younger ones.
          if (!live && job->slot < 0) {
            if (recordings > 0 && places >= batch_) continue;
            ++places;
            ++recordings;
          }
          if (chunk && job->chunk != chunk) continue;
          chunk = job->chunk;
          batch.push_back({job});
        }
      }
      if (finished.empty() && batch.empty()) {
        if (stopping_ && jobs_.empty()) return;
        ready_.wait_for(lock, std::chrono::milliseconds(200));  // wakes for deadlines of quiet streams
        continue;
      }
      int chunks = 0;
      if (!batch.empty()) {
        // A step pads every request to its longest one, so after the first take those nearest its length. The first
        // is always taken, so none waits for ever.
        // Someone is waiting on a stream that is still sending, or has finished and wants its transcript. One that has
        // paused does not slow the uploads.
        const auto quiet = std::chrono::steady_clock::now() - std::chrono::seconds(10);
        const bool listening = std::any_of(jobs_.begin(), jobs_.end(), [quiet](const auto& job) {
          return job->stream && (job->closed || job->fed > quiet);
        });
        const int64_t block = std::max(1, (listening ? kLiveBlockFrames : kBlockFrames) / chunk);
        const int64_t budget = listening ? kBatchFrames / 4 : kBatchFrames;
        const auto length = [](const Work& item) { return std::min<int64_t>(ready_frames(*item.job), kBlockFrames); };
        const int64_t first = length(batch[0]);
        std::stable_sort(batch.begin() + 1, batch.end(), [&](const Work& a, const Work& b) {
          return std::pair(!a.job->stream, std::abs(length(a) - first)) <
                 std::pair(!b.job->stream, std::abs(length(b) - first));
        });
        int64_t open = std::numeric_limits<int64_t>::max(), closed = 0;  // chunks the step may or must cover
        size_t taken = 0;
        // A step is tried at its full width. Once one got no memory, a step grows past the widest since only while the
        // card has the room of a full batch.
        const size_t limit = batch.size() > widest_ && !model_.has_room() ? widest_ : static_cast<size_t>(batch_);
        for (; taken < std::min(batch.size(), limit); ++taken) {
          const Job& job = *batch[taken].job;
          const int64_t ready = ready_frames(job);
          const int64_t least = job.closed ? open : std::min(open, ready / chunk);
          const int64_t most = job.closed ? std::max(closed, (ready + chunk - 1) / chunk) : closed;
          const int64_t next = std::min(least < std::numeric_limits<int64_t>::max() ? least : most, block);
          if (taken > 0 && static_cast<int64_t>(taken + 1) * chunk * next > budget) break;
          open = least;
          closed = most;
          chunks = static_cast<int>(next);
        }
        batch.resize(taken);
        recordings_turn = batch[0].job->stream && std::any_of(jobs_.begin(), jobs_.end(), [](const auto& job) {
          return !job->stream && ready_frames(*job) > 0;
        });
        // A served stream goes to the back of the line; recordings finish in the order they came.
        for (const auto& item : batch) {
          if (item.job->stream) jobs_.splice(jobs_.end(), jobs_, std::find(jobs_.begin(), jobs_.end(), item.job));
        }
        const int64_t frames = static_cast<int64_t>(chunk) * chunks;
        for (auto& item : batch) {
          Job& job = *item.job;
          item.samples = job.samples();
          item.closed = job.closed;
          item.valid = std::min(frames, ready_frames(job));
          // Mel frames 8 past - 14 to 8 (past + frames) - 8, their windows and one sample for pre-emphasis.
          item.first_sample = std::clamp<int64_t>((8 * job.past - 14) * kHop - kHalfWindow - 1, 0, item.samples);
          const int64_t end =
              std::clamp<int64_t>((8 * (job.past + frames) - 8) * kHop + kHalfWindow, item.first_sample, item.samples);
          item.audio.assign(job.pcm.begin() + (item.first_sample - job.base), job.pcm.begin() + (end - job.base));
          if (job.stream) {  // no later window starts before this one
            job.pcm.erase(job.pcm.begin(), job.pcm.begin() + (item.first_sample - job.base));
            job.base = item.first_sample;
          }
        }
      }
      lock.unlock();
      for (const auto& [job, status] : finished) finish(*job, status);
      finished.clear();
      if (!batch.empty()) {
        try {
          step(batch, chunk, chunks);
          widest_ = std::max(widest_, batch.size());
        } catch (const std::exception& error) {
          const auto status = Status::Error(MM_ERR_TRANSCRIPTION_FAILED, error.what());
          lock.lock();
          for (const auto& item : batch) {
            jobs_.remove(item.job);
            if (item.job->slot >= 0) model_.release_slot(item.job->slot);
            done(*item.job, status);
          }
          continue;
        }
      }
      lock.lock();
    }
  }

  // Encodes and decodes one block of each request in the batch.
  void step(std::vector<Work>& batch, int chunk, int chunks) {
    // A request that cannot get a cache slot waits for one of the others', and fails only when nobody has one.
    std::erase_if(batch, [this](const Work& item) {
      Job& job = *item.job;
      if (job.slot >= 0) return false;
      try {
        job.slot = model_.acquire_slot();
        return false;
      } catch (const std::exception& error) {
        std::lock_guard lock(mutex_);
        most_places_ = static_cast<int>(
            std::count_if(jobs_.begin(), jobs_.end(), [](const auto& other) { return other->slot >= 0; }));
        if (most_places_ > 0) return true;
        jobs_.remove(item.job);
        done(job, Status::Error(MM_ERR_TRANSCRIPTION_FAILED, error.what()));
        return true;
      }
    });
    if (batch.empty()) return;
    const int streams = static_cast<int>(batch.size());
    const int64_t frames = static_cast<int64_t>(chunk) * chunks, mel_frames = 8 * frames + 7;
    std::vector<float> mel(static_cast<size_t>(mel_frames * kMels) * streams, 0.f);
    std::vector<mm_nemotron::EncoderInput> inputs(streams);
    // std::jthread, which Xcode 16.4's libc++ lacks.
    struct Joined : std::thread {
      using std::thread::thread;
      Joined(Joined&&) = default;
      ~Joined() {
        if (joinable()) join();
      }
    };
    std::vector<Joined> front;  // one for each further request: the GPU waits for the slowest, not for the sum
    for (int b = 0; b < streams; ++b) {
      Work& item = batch[b];
      Job& job = *item.job;
      float* out = mel.data() + static_cast<size_t>(mel_frames * kMels) * b;
      // Mel frames of this window the stream has: all complete ones, or those of the whole recording once it ended.
      const int64_t first = 8 * job.past - 14, available = item.closed ? item.samples / kHop : complete_frames(item.samples);
      const int64_t begin = std::max<int64_t>(first, 0), end = std::min(first + mel_frames, available);
      if (end > begin) {
        const auto mel_of = [&item, begin, count = end - begin, to = out + (begin - first) * kMels] {
          mm_nemotron::log_mel(item.audio.data(), item.first_sample, static_cast<int64_t>(item.audio.size()), begin,
                               count, to);
        };
        if (b + 1 < streams) front.emplace_back(mel_of);
        else mel_of();
      }
      inputs[b] = {job.slot, job.past, item.closed ? item.samples / kHop : -1, out, job.prompt};
    }
    front.clear();  // waits for them
    std::vector<float> encoded(static_cast<size_t>(kState * frames) * streams);
    try {
      model_.encode(inputs, chunk, chunks, encoded.data());
    } catch (const std::bad_alloc&) {
      // The card has no memory for this step. Nothing has changed yet, so the first request runs alone and the others
      // wait for a later step.
      if (streams == 1) throw;
      widest_ = 1;
      batch.resize(1);
      inputs.resize(1);
      model_.encode(inputs, chunk, chunks, encoded.data());
    }
    search(batch, encoded, frames);
    for (auto& item : batch) {
      Job& job = *item.job;
      job.past += item.valid;
      if (job.partial) publish(job, false);
    }
  }

  // Greedy transducer search over each request's valid frames of the block, all requests at once. One run of the
  // prediction network and joint scores a window of frames, so runs of blanks cost one run, not one per frame.
  // Finished requests stay in the run (their state does not change): dropping them would rebuild the graph each time.
  void search(std::vector<Work>& batch, const std::vector<float>& encoded, int64_t frames) {
    const int streams = static_cast<int>(batch.size());
    // ggml's CUDA multiply for 4 to 16 columns is fixed at TF32, which can change a word: give the joint 17 or more.
    const int window = model_.gpu() ? std::max(8, 16 / streams + 1) : 2;
    std::vector<int64_t> at(streams, 0);
    std::vector<int> symbols(streams, 0);
    std::vector<float> scored(static_cast<size_t>(kState) * window * streams);
    std::vector<int32_t> ids(static_cast<size_t>(window) * streams);
    std::vector<mm_nemotron::DecoderState*> states;
    for (auto& item : batch) states.push_back(&item.job->state);
    for (;;) {
      bool left = false;
      std::fill(scored.begin(), scored.end(), 0.f);
      for (int b = 0; b < streams; ++b) {
        const int64_t count = std::min<int64_t>(window, batch[b].valid - at[b]);
        if (count <= 0) continue;
        left = true;
        std::copy_n(encoded.data() + static_cast<size_t>((b * frames + at[b]) * kState), count * kState,
                    scored.data() + static_cast<size_t>(b) * window * kState);
      }
      if (!left) return;
      model_.decode(states, scored.data(), window, ids.data());
      for (int b = 0; b < streams; ++b) {
        const int64_t count = std::min<int64_t>(window, batch[b].valid - at[b]);
        if (count <= 0) continue;
        Job& job = *batch[b].job;
        int64_t w = 0;
        while (w < count && ids[b * window + w] == kBlank) ++w;
        if (w > 0) symbols[b] = 0;
        at[b] += w;
        if (w == count) continue;
        const int token = ids[b * window + w];
        job.tokens.push_back({token, job.past + at[b]});
        job.state.token = token;
        job.state.update = true;
        if (++symbols[b] == mm_nemotron::kMaxSymbols) {
          ++at[b];
          symbols[b] = 0;
        }
      }
    }
  }

  // In auto mode the model writes the language it hears as a tag such as <en-US>.
  static bool language_tag(const std::string& piece) {
    return piece.size() > 2 && piece.front() == '<' && piece.back() == '>' && piece != "<unk>";
  }

  // Reads the new tokens into the transcript. A word starts where a piece carries the word mark, and a sentence
  // ends after a word ending in . ? or ! (as NeMo cuts its segment timestamps) or after a full-width one.
  // With `all`, the word still open ends too.
  void read(Job& job, bool all) const {
    static const std::string mark = "\xe2\x96\x81";  // U+2581
    static const char* const kEnds[] = {".", "?", "!", "\xe3\x80\x82", "\xef\xbc\x9f", "\xef\xbc\x81"};
    Transcript& out = job.heard;
    const auto flush = [&] {
      if (out.word.empty()) return;
      Segment& segment = out.segments.back();
      if (job.words) {
        char times[64];
        std::snprintf(times, sizeof(times), ",\"start\":%.2f,\"end\":%.2f}", out.begin * kFrameMs / 1000.0,
                      (out.end + 1) * kFrameMs / 1000.0);
        segment.words += (segment.words.empty() ? "{\"word\":" : ",{\"word\":") + vc::json::quote(out.word) + times;
      }
      if (segment.first < 0) segment.first = out.begin;
      segment.last = out.end;
      out.word.clear();
    };
    for (const auto& token : job.tokens) {
      std::string piece = model_.pieces()[token.id];
      if (model_.special(token.id)) {
        if (!language_tag(piece)) continue;
        if (out.language.empty()) out.language = piece.substr(1, piece.size() - 2);
        if (job.tags) out.text += piece;
        continue;
      }
      if (piece.rfind(mark, 0) == 0) {
        flush();
        piece.erase(0, mark.size());
        if (!out.first) out.text += ' ';  // the tokenizer drops the mark of the first piece
        out.spaced = true;
      }
      out.first = false;
      if (piece.empty()) continue;
      if (out.closed == 2 || (out.closed == 1 && out.spaced)) {
        flush();
        out.segments.push_back(Segment{out.text.size()});
      }
      out.closed = 0;
      for (size_t i = 0; i < std::size(kEnds); ++i) {
        const size_t n = std::strlen(kEnds[i]);
        if (piece.size() >= n && piece.compare(piece.size() - n, n, kEnds[i]) == 0) out.closed = i < 3 ? 1 : 2;
      }
      out.spaced = false;
      if (out.word.empty()) out.begin = token.frame;
      out.word += piece;
      out.end = token.frame;
      out.text += piece;
    }
    job.tokens.clear();
    if (all) flush();
  }

  // Publishes the text not sent yet and the sentences that are complete; with `all`, the last sentence too.
  void publish(Job& job, bool all) {
    read(job, all);
    const Transcript& heard = job.heard;
    const auto delta = [&](size_t upto) {
      if (!job.partial || upto <= job.sent) return;
      vc::EventRecord event;
      event.kind = MM_EVENT_TRANSCRIPT;
      event.text = heard.text.substr(job.sent, upto - job.sent);
      event.segment_index = static_cast<int32_t>(job.published);
      job.sent = upto;
      sink_->publish(job.id, std::move(event));
    };
    const size_t complete = heard.segments.size() - (all ? 0 : 1);
    for (; job.published < complete; ++job.published) {
      const size_t i = job.published;
      const Segment& segment = heard.segments[i];
      const size_t upto = i + 1 < heard.segments.size() ? heard.segments[i + 1].begin : heard.text.size();
      // The server adds a segment's text to the stream unless deltas came before it.
      delta(upto);
      if (upto == segment.begin) continue;  // silence: no words, so no segment
      std::string fields = "{";
      if (!heard.language.empty()) fields += "\"language\":" + vc::json::quote(heard.language);
      if (job.words) fields += std::string(fields.size() > 1 ? "," : "") + "\"words\":[" + segment.words + "]";
      vc::EventRecord event;
      event.kind = MM_EVENT_TRANSCRIPT;
      event.text = heard.text.substr(segment.begin, upto - segment.begin);
      event.fields_json = fields + "}";
      event.segment_index = static_cast<int32_t>(i);
      event.is_final = 1;
      event.t0_ms = segment.first < 0 ? 0 : segment.first * kFrameMs;
      event.t1_ms = segment.first < 0 ? job.samples() * 1000 / kSampleRate
                                      : (segment.last + 1) * kFrameMs;
      sink_->publish(job.id, std::move(event));
    }
    delta(heard.text.size());
  }

  void finish(Job& job, const Status& status) {
    if (job.slot >= 0) model_.release_slot(job.slot);
    if (status.ok()) publish(job, true);
    done(job, status);
  }

  vc::EventSink* sink_;
  mm_nemotron::Model model_;
  const int batch_;
  size_t widest_ = std::numeric_limits<size_t>::max();  // requests a step may have on a full card: 1 once a step got no memory
  int most_places_ = std::numeric_limits<int>::max();  // places in the caches when the card had no memory for one more
  std::mutex mutex_;
  std::condition_variable ready_;
  std::list<std::shared_ptr<Job>> jobs_;
  bool stopping_ = false;
  std::thread worker_;
};

class Plugin final : public vc::ModelPlugin {
 public:
  const char* name() const override { return "nemotron-3.5-asr-streaming"; }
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
      default: return Status::Error(MM_ERR_NO_BACKEND, "Unsupported Nemotron device kind", "backend");
    }
    if (!ctx.desc || !ctx.desc->pack || !*ctx.desc->pack) {
      return Status::Error(MM_ERR_INVALID_ARGUMENT, "A Nemotron GGUF pack is required", "pack");
    }
    vc::json::Value options;
    std::string error;
    if (!vc::json::parse(ctx.options_json, &options, &error) || !options.is_object()) {
      return Status::Error(MM_ERR_INVALID_ARGUMENT, "Nemotron options must be a JSON object", "options");
    }
    // One thread per physical core this process may run on. Many cloud and ARM CPUs have one thread per core, where
    // half the logical count would leave half of them idle. shortcut: a cgroup CPU quota without a CPU set is not
    // read; set the threads option there.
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
      // A container that reports its own CPU count can allow CPUs the topology does not list.
      threads = listed == CPU_COUNT(&cpus) ? static_cast<int>(cores.size()) : std::min(threads, CPU_COUNT(&cpus));
    }
#endif
    threads = std::clamp(threads, 1, 16);
    int batch = wanted ? 32 : 4;
    const auto* count = options.get("threads");
    const auto* streams = options.get("batch");
    if (options.obj.size() != static_cast<size_t>((count != nullptr) + (streams != nullptr))) {
      return Status::Error(MM_ERR_INVALID_ARGUMENT, "Nemotron supports the options threads and batch", "options");
    }
    const auto whole = [](const vc::json::Value* v, int low, int high) {
      return v->is_number() && v->num >= low && v->num <= high && std::floor(v->num) == v->num;
    };
    if (count && !whole(count, 1, 256)) {
      return Status::Error(MM_ERR_INVALID_ARGUMENT, "Nemotron threads must be a whole number from 1 to 256", "threads");
    }
    if (streams && !whole(streams, 1, 256)) {
      return Status::Error(MM_ERR_INVALID_ARGUMENT, "Nemotron batch must be a whole number from 1 to 256", "batch");
    }
    if (count) threads = static_cast<int>(count->num);
    if (streams) batch = static_cast<int>(streams->num);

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
                           std::string("Nemotron cannot use ") + (wanted ? wanted : "CPU") + " device " +
                               std::to_string(ctx.device) + ". Check the driver or use --device-kind cpu.",
                           "backend");
    }
    try {
      *out = std::make_unique<Instance>(ctx.sink, std::filesystem::path(reinterpret_cast<const char8_t*>(ctx.desc->pack)),
                                        threads, batch, backend);
      return Status::Ok();
    } catch (const std::bad_alloc&) {
      return Status::Error(MM_ERR_GPU_MEMORY_LIMIT, "Not enough memory for the Nemotron weights", "backend");
    } catch (const std::exception& failure) {
      return Status::Error(MM_ERR_INTEGRITY, failure.what(), "pack");
    }
  }
};

}  // namespace

MM_DECLARE_PLUGINS(nemotron_asr) {
  static Plugin plugin;
  registry.add(&plugin);
}

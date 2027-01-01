// Multimodal.cpp model plugin "voxcpm2": openbmb's VoxCPM2 text to speech (Apache-2.0) on the shared ggml, on the CPU,
// CUDA, ROCm or Metal. desc.pack is the model GGUF of tools/convert_voxcpm2_gguf.py; options_json:
//   {"vae": "voxcpm2-vae-f32.gguf" (default: that file beside the pack), "batch": streams made together (default 32 on
//    a GPU, 4 on the CPU), "context": positions per stream (default 8192), "threads": CPU threads,
//    "kv": "f16" (default) or "f32"}
// Requests: text (a "(description)" in front designs the voice or style), seed, cfg_scale (default 2), max_new_tokens
// (patches of 160 ms, default 4096), control_json
//   reference_audio_b64  WAV to clone                    reference_text  its transcript: "ultimate" cloning
//   clone_mode           reference | ultimate | continuation (default: ultimate with a transcript, else reference)
//   instructions         the voice or style description  inference_timesteps (10), min_len (2)
//   retry_badcase (true), retry_badcase_max_times (3), retry_badcase_ratio_threshold (6)
//   chunk_chars (240)    longer text is read in parts of whole sentences; 0: in one piece, as the publisher does
// One worker thread owns the device: it admits requests into free slots, makes one patch of every active stream per
// step in one batch and decodes it at once, so streamed audio arrives 160 ms of speech at a time.
#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <cstring>
#include <deque>
#include <fstream>
#include <mutex>
#include <random>
#include <thread>
#include <unordered_map>

#include "../cohere_asr/cpu_backend.h"
#include "../nemotron_asr/host.h"
#include "chunk.h"
#include "limit.h"
#include "model.h"
#include "vc/audio.h"
#include "../../core/src/registry/json_lite.h"
#include "vc/model.h"
#include "vc/registry.h"

namespace mm_voxcpm2 {
namespace {

using vc::Status;

constexpr uint32_t kCaps = MM_CAP_TTS | MM_CAP_STREAM_AUDIO_OUT | MM_CAP_TTS_REFERENCE_AUDIO;
constexpr int kMaxPatches = 4096;      // the publisher's max_len
constexpr int kContextPatches = 3;     // prompt patches that prime the decoder when it continues a clip
constexpr int kChunkChars = 240;       // shorter parts reduce repeated and omitted sentences (chunk.h)
constexpr int kMaxReferenceSeconds = 60;  // shortcut: the encoder runs a clip in one pass; chunk it to lift this

// RIFF/WAVE header of mono 16-bit PCM at 48 kHz; 0xFFFFFFFF bytes for a stream of unknown length.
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

// The noise of the flow-matching solve: splitmix64 and Box-Muller, the same on every platform (the standard library's
// normal distribution is not). A patch takes 256 normals in [latent, frame] order, as torch.randn fills the publisher's.
struct Noise {
  uint64_t state = 0;
  uint64_t next() {
    uint64_t z = (state += 0x9E3779B97F4A7C15ull);
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ull;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBull;
    return z ^ (z >> 31);
  }
  void patch(std::vector<float>& out) {
    out.resize(kPatchValues);
    for (int i = 0; i < kPatchValues; i += 2) {
      const double u = 1.0 - static_cast<double>(next() >> 11) * 0x1.0p-53;
      const double v = static_cast<double>(next() >> 11) * 0x1.0p-53;
      const double r = std::sqrt(-2 * std::log(u)), a = 2 * 3.14159265358979323846 * v;
      const double pair[2] = {r * std::cos(a), r * std::sin(a)};
      for (int k = 0; k < 2; ++k) {
        const int latent = (i + k) / kPatch, frame = (i + k) % kPatch;
        out[static_cast<size_t>(frame * kLatent + latent)] = static_cast<float>(pair[k]);
      }
    }
  }
};

// The publisher's text cleanup: every run of (Python's Unicode) whitespace becomes one space.
std::string collapse_spaces(const std::string& text) {
  std::string out;
  bool space = false;
  for (size_t i = 0; i < text.size();) {
    const auto b = static_cast<unsigned char>(text[i]);
    size_t n = b < 0x80 ? 1 : (b & 0xE0) == 0xC0 ? 2 : (b & 0xF0) == 0xE0 ? 3 : (b & 0xF8) == 0xF0 ? 4 : 1;
    n = std::min(n, text.size() - i);
    char32_t c = n == 1 ? b : b & (0x7F >> n);
    for (size_t k = 1; k < n; ++k) c = (c << 6) | (static_cast<unsigned char>(text[i + k]) & 0x3F);
    const bool white = (c >= 9 && c <= 13) || (c >= 0x1C && c <= 0x20) || c == 0x85 || c == 0xA0 || c == 0x1680 ||
                       (c >= 0x2000 && c <= 0x200A) || c == 0x2028 || c == 0x2029 || c == 0x202F || c == 0x205F ||
                       c == 0x3000;
    if (!white) out.append(text, i, n);
    else if (!space) out.push_back(' ');
    space = white;
    i += n;
  }
  return out;
}

enum class Mode { kZeroShot, kReference, kUltimate, kContinuation };

struct Job {
  uint64_t id = 0;
  std::string text, prompt_text, style;  // style: "(description)" in front of the text
  Mode mode = Mode::kZeroShot;
  std::vector<float> reference;  // 16 kHz PCM
  int format = MM_FORMAT_PCM;
  bool streaming = true, metrics = false, retry = true, capped = false;  // capped: max_new_tokens was given
  uint64_t seed = 0;
  float cfg = 2.0f;
  int steps = 10, min_len = 2, max_len = kMaxPatches, max_retries = 3, chunk = kChunkChars;
  double ratio = 6.0;
  int64_t deadline_ns = 0, submitted_ns = 0;
  std::atomic<int> cancelled{0};
};

struct Stream {
  std::shared_ptr<Job> job;
  StepStream step;
  Head first;                  // the head of the first patch, for a retry
  Schedule schedule;
  Noise noise;
  std::vector<float> context;  // prompt patches that prime the decoder
  std::vector<float> held;     // audio of a buffered request
  std::vector<std::string> parts;        // the text, read one part after another
  std::vector<float> reference, spoken;  // the reference as latent patches: padded as a voice, and as speech to continue
  std::vector<float> opening, tail;      // patches: the first part's (its voice), and the last ones made
  size_t part = 0, held_mark = 0;        // held_mark: audio held before this part
  int prompt_length = 0, text_tokens = 0, max_patches = 0, patches = 0, attempt = 0, chunks = 0;
  int64_t sent = 0, first_audio_ns = 0;
  int room = 0, budget = 0, before = 0, retries = 0;  // of this part: positions left, patches left; patches before it
  bool finished = false, ended = false;  // ended: the model ended its speech
};

// The CPU threads a request uses when none are asked for: fast cores only, as ggml's threads meet at a barrier after
// every op. shortcut: fast cores are told apart by Linux's cpu_capacity; elsewhere it is one thread per physical core.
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

class Instance final : public vc::ModelInstance {
 public:
  Instance(const vc::LoadContext& ctx, ggml_backend_t backend, const std::filesystem::path& pack,
           const std::filesystem::path& vae, int slots, int context, ggml_type kv)
      : sink_(ctx.sink), backend_(backend), slots_(slots) {
    pack_ = std::make_unique<Pack>(pack, "voxcpm2", backend);
    vae_pack_ = std::make_unique<Pack>(vae, "voxcpm2-vae", backend);
    model_ = std::make_unique<Model>(*pack_, backend, slots, context, kv);
    vae_ = std::make_unique<Vae>(*vae_pack_, backend, slots);
    tokenizer_ = std::make_unique<Tokenizer>(pack_->strings("tokenizer.ggml.tokens"),
                                             pack_->strings("tokenizer.ggml.merges"),
                                             pack_->ints("voxcpm2.added_tokens"));
    worker_ = std::thread([this] { work(); });
  }

  ~Instance() override {
    shutdown();
    vae_.reset();  // the state and the packs go before the backend
    model_.reset();
    vae_pack_.reset();
    pack_.reset();
    ggml_backend_free(backend_);
  }

  void info(mm_model_info* out) const override {
    out->task = MM_TASK_TTS;
    out->caps = kCaps;
    out->sample_rate = kSampleRate;
    out->precision_tier = MM_TIER_P;
    std::snprintf(out->revision, sizeof out->revision, "%s", "7936080b41163874f38610f46f438e2c0757f9fd");
  }

  Status tts_submit(const vc::RequestHandle& handle, const mm_tts_params& p) override {
    try {
      if (p.format != MM_FORMAT_PCM && p.format != MM_FORMAT_F32 && p.format != MM_FORMAT_WAV)
        return Status::Error(MM_ERR_INVALID_RESPONSE_FORMAT, "voxcpm2 emits pcm, f32 or wav; the server encodes others",
                             "response_format");
      if (!p.text || p.text_len == 0 || p.text_len > 65536)
        return Status::Error(MM_ERR_INVALID_INPUT, "input must be 1 to 65536 bytes", "input");
      if (p.speed != 0 && p.speed != 1) return Status::Error(MM_ERR_UNSUPPORTED, "VoxCPM2 has no speed control", "speed");
      if (p.language && *p.language)
        return Status::Error(MM_ERR_UNSUPPORTED, "VoxCPM2 takes the language from the text", "language");
      if (p.voice != MM_INVALID_ID) return Status::Error(MM_ERR_INVALID_VOICE, "VoxCPM2 has no preset voices", "voice");
      auto job = std::make_shared<Job>();
      job->id = handle.id;
      job->format = p.format;
      job->streaming = p.output != MM_OUTPUT_COMPLETE;
      job->metrics = p.flags & MM_REQ_METRICS;
      job->seed = (p.flags & MM_REQ_SEED) ? p.seed : std::random_device{}();
      job->deadline_ns = p.deadline_ns;
      job->submitted_ns = now_ns();
      const Status sampled = set_sampler(p.sampler, *job);
      if (!sampled.ok()) return sampled;
      std::string instructions;
      const Status controlled = set_controls(p.control_json, *job, instructions);
      if (!controlled.ok()) return controlled;
      if (!instructions.empty()) job->style = collapse_spaces("(" + instructions + ")");
      job->text = collapse_spaces(std::string(p.text, p.text_len));
      if ((job->style + job->text).find_first_not_of(' ') == std::string::npos)
        return Status::Error(MM_ERR_INVALID_INPUT, "input must not be blank", "input");
      std::lock_guard lock(mutex_);
      if (stopping_) return Status::Error(MM_ERR_CANCELLED, "model is shutting down");
      queued_.push_back(job);
      jobs_.emplace(job->id, job);
      ready_.notify_one();
      return Status::Ok();
    } catch (const std::bad_alloc&) {
      return Status::Error(MM_ERR_OVERLOADED, "VoxCPM2 cannot allocate request memory");
    } catch (const std::exception& error) {
      return Status::Error(MM_ERR_INVALID_INPUT, error.what(), "input");
    }
  }

  Status voice_lookup(const char* name, uint64_t*) override {
    return Status::Error(MM_ERR_INVALID_VOICE, std::string("unknown voice '") + name + "'", "voice");
  }
  Status voice_info(uint64_t, mm_voice_info*) override {
    return Status::Error(MM_ERR_INVALID_HANDLE, "unknown voice");
  }
  Status voices_json(std::string* out) override {
    *out = "[]";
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
  static Status set_sampler(const mm_sampler& s, Job& job) {
    if (s.present & ~uint32_t(MM_SAMPLER_HAS_CFG_SCALE | MM_SAMPLER_HAS_MAX_NEW_TOKENS))
      return Status::Error(MM_ERR_UNSUPPORTED, "VoxCPM2 takes cfg_scale and max_new_tokens", "sampler");
    if (s.present & MM_SAMPLER_HAS_CFG_SCALE) {
      if (!(s.cfg_scale >= 0 && s.cfg_scale <= 20)) return Status::Error(MM_ERR_INVALID_INPUT, "out of range", "cfg_scale");
      job.cfg = static_cast<float>(s.cfg_scale);
    }
    if (s.present & MM_SAMPLER_HAS_MAX_NEW_TOKENS) {
      if (s.max_new_tokens < 1) return Status::Error(MM_ERR_INVALID_INPUT, "out of range", "max_new_tokens");
      job.max_len = static_cast<int>(std::min<int64_t>(s.max_new_tokens, kMaxPatches));
      job.capped = true;
    }
    return Status::Ok();
  }

  static Status set_controls(const char* json, Job& job, std::string& instructions) {
    if (!json || !*json) return Status::Ok();
    vc::json::Value controls;
    std::string error, clone_mode;
    bool audio = false;
    if (!vc::json::parse(json, &controls, &error) || !controls.is_object())
      return Status::Error(MM_ERR_INVALID_REQUEST, "control_json is not a JSON object", "control_json");
    for (const auto& [key, value] : controls.obj) {
      const auto whole = [&value](int low, int high) {
        return value.is_number() && value.num >= low && value.num <= high && std::floor(value.num) == value.num;
      };
      if (key == "reference_audio_b64" && value.is_string()) {
        std::string raw;
        std::vector<float> pcm;
        int rate = 0;
        if (!vc::decode_reference_base64(value.str, raw) || !vc::decode_wav(raw, &pcm, &rate, &error) || rate < 8000 ||
            rate > 192000 || pcm.size() > static_cast<size_t>(rate) * kMaxReferenceSeconds)
          return Status::Error(MM_ERR_INVALID_INPUT, "the reference must be a PCM WAV of at most 60 seconds and 6 MB",
                               "reference_audio_b64");
        job.reference = vc::resample_hq(pcm, rate, kEncodeRate);
        if (job.reference.size() < kEncodeRate / 10)
          return Status::Error(MM_ERR_INVALID_INPUT, "the reference must be at least 0.1 s", "reference_audio_b64");
        audio = true;
      } else if (key == "reference_text" && value.is_string()) {
        job.prompt_text = value.str;
      } else if (key == "clone_mode" && value.is_string()) {
        clone_mode = value.str;
      } else if (key == "instructions" && value.is_string()) {
        instructions = value.str;
      } else if (key == "inference_timesteps" && whole(1, 100)) {
        job.steps = static_cast<int>(value.num);
      } else if (key == "chunk_chars" && whole(0, 65536)) {
        job.chunk = static_cast<int>(value.num);
      } else if (key == "min_len" && whole(0, kMaxPatches)) {
        job.min_len = static_cast<int>(value.num);
      } else if (key == "retry_badcase" && value.is_bool()) {
        job.retry = value.b;
      } else if (key == "retry_badcase_max_times" && whole(1, 10)) {
        job.max_retries = static_cast<int>(value.num);
      } else if (key == "retry_badcase_ratio_threshold" && value.is_number() && value.num > 0 && value.num <= 100) {
        job.ratio = value.num;
      } else {
        return Status::Error(MM_ERR_UNSUPPORTED, "unknown control or value out of range: " + key, "control_json");
      }
    }
    if (clone_mode.empty()) clone_mode = !audio ? "" : job.prompt_text.empty() ? "reference" : "ultimate";
    if (clone_mode.empty()) {
      if (!job.prompt_text.empty())
        return Status::Error(MM_ERR_INVALID_INPUT, "reference_text requires reference_audio_b64", "reference_text");
      return Status::Ok();
    }
    if (clone_mode == "reference") job.mode = Mode::kReference;
    else if (clone_mode == "ultimate") job.mode = Mode::kUltimate;
    else if (clone_mode == "continuation") job.mode = Mode::kContinuation;
    else return Status::Error(MM_ERR_INVALID_INPUT, "reference, ultimate or continuation", "clone_mode");
    if (!audio) return Status::Error(MM_ERR_INVALID_INPUT, "clone_mode requires reference_audio_b64", "clone_mode");
    if (job.mode != Mode::kReference && job.prompt_text.empty())
      return Status::Error(MM_ERR_INVALID_INPUT, clone_mode + " cloning requires reference_text", "reference_text");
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
    if (const int reason = job.cancelled.load()) return Status::Error(reason, "VoxCPM2 synthesis cancelled");
    if (job.deadline_ns && now_ns() >= job.deadline_ns)
      return Status::Error(MM_ERR_DEADLINE_EXCEEDED, "VoxCPM2 deadline exceeded");
    return Status::Ok();
  }

  // The reference clip as latent patches. The publisher pads a reference at its end and a prompt at its start.
  std::vector<float> encode(std::vector<float> pcm, bool pad_left) {
    const size_t rest = pcm.size() % kEncodePatchSamples;
    if (rest) pcm.insert(pad_left ? pcm.begin() : pcm.end(), kEncodePatchSamples - rest, 0.0f);
    return vae_->encode(pcm);
  }

  // A fresh decoder history for the slot, primed with the end of the prompt it continues.
  void prime(const Stream& s, int slot) {
    vae_->reset(slot);
    if (s.context.empty()) return;
    std::vector<float> unused;
    vae_->decode(slot, 1, static_cast<int>(s.context.size() / kPatchValues), s.context, unused);
  }

  // A new stream with its first part in `slot`. Null when the request was stopped on the way.
  std::unique_ptr<Stream> open(const std::shared_ptr<Job>& job, int slot) {
    auto s = std::make_unique<Stream>();
    s->job = job;
    s->noise.state = job->seed;
    s->schedule = make_schedule(job->steps);
    s->step.schedule = &s->schedule;
    s->step.cfg = job->cfg;
    s->parts = split_text(job->text, static_cast<size_t>(job->chunk));
    if (s->parts.empty()) s->parts.push_back("");  // only a description
    if (job->mode == Mode::kUltimate || job->mode == Mode::kReference) s->reference = encode(job->reference, false);
    if (job->mode == Mode::kUltimate || job->mode == Mode::kContinuation) {
      s->spoken = encode(job->reference, true);
      std::vector<float> audio = s->reference;  // every audio patch of the prompt, in order
      audio.insert(audio.end(), s->spoken.begin(), s->spoken.end());
      const size_t keep = std::min<size_t>(audio.size(), kContextPatches * kPatchValues);
      s->context.assign(audio.end() - static_cast<std::ptrdiff_t>(keep), audio.end());
    }
    if (!start(*s, slot)) return nullptr;
    prime(*s, slot);
    return s;
  }

  // Tokenizes the current part and prefills both LMs into `slot`. A later part without a reference continues the
  // first one, which keeps its voice. False when the request was stopped on the way.
  bool start(Stream& s, int slot) {
    const Job& job = *s.job;
    const bool continues = job.mode == Mode::kUltimate || job.mode == Mode::kContinuation;
    const bool clones = job.mode == Mode::kReference || job.mode == Mode::kUltimate;
    const bool carries = s.part > 0 && job.mode == Mode::kZeroShot;
    const std::string said = carries ? s.parts[s.part] : job.style + s.parts[s.part];
    std::string before = continues ? job.prompt_text : "";
    if (carries) before = s.parts[0] + (static_cast<unsigned char>(s.parts[0].back()) < 0x80 ? " " : "");

    std::vector<int32_t> ids = tokenizer_->encode(before + said);
    ids.push_back(kAudioStart);
    const int target = continues || carries ? static_cast<int>(tokenizer_->encode(said).size())
                                            : static_cast<int>(ids.size()) - 1;
    s.text_tokens = target;
    std::vector<Segment> prompt;
    if (clones) {
      ids.insert(ids.begin(), kRefEnd);
      prompt.push_back({{kRefStart}, {}});
      prompt.push_back({{}, s.reference});
    }
    prompt.push_back({ids, {}});
    if (continues) prompt.push_back({{}, s.spoken});
    if (carries) prompt.push_back({{}, s.opening});
    if (!stopped(job).ok()) return false;

    s.prompt_length = 0;
    for (const Segment& segment : prompt) s.prompt_length += segment.length();
    s.room = model_->context() - s.prompt_length;
    if (s.room < 1) throw std::invalid_argument("the input and reference are longer than the model context");
    s.budget = job.capped ? job.max_len - s.before : job.max_len;
    const auto wanted = static_cast<int64_t>(target * job.ratio + 10);
    s.max_patches = static_cast<int>(std::max<int64_t>(1, std::min<int64_t>({wanted, s.budget, s.room})));
    if (!model_->prefill(slot, prompt, s.prompt_length + s.max_patches, s.first,
                         [&] { return !stopped(job).ok(); }))
      return false;
    s.step.head = s.first;
    return true;
  }

  // The next part of a long text, in the same slot: the decoder goes on from the audio it has.
  bool next_part(Stream& s, int slot) {
    s.before += s.patches;
    ++s.part;
    s.patches = 0;
    s.attempt = 0;
    s.finished = s.ended = false;
    s.held_mark = s.held.size();
    s.context = s.tail;
    return start(s, slot);
  }

  // Why a finished stream is not all of its speech. Empty when it may be returned.
  static std::string cut(const Stream& s) {
    return cut_error(s.ended, s.patches, s.budget, s.room, s.job->max_len, s.job->ratio);
  }
  static bool more(const Stream& s) { return s.part + 1 < s.parts.size() && cut(s).empty(); }

  void emit(Stream& s, const float* pcm, size_t count, bool last) {
    const bool cut_short = last && !cut(s).empty();  // ends in an error: no final chunk, no buffered audio
    std::vector<float> samples;
    if (!s.job->streaming) {
      s.held.insert(s.held.end(), pcm, pcm + count);
      if (!last || cut_short) return;
      samples.swap(s.held);
    } else {
      samples.assign(pcm, pcm + count);
    }
    if (samples.empty()) return;
    if (!s.first_audio_ns) s.first_audio_ns = now_ns();
    vc::EventRecord ev;
    ev.kind = MM_EVENT_AUDIO;
    ev.sample_rate = kSampleRate;
    ev.sample_begin = s.sent;
    ev.samples = static_cast<int32_t>(samples.size());
    ev.chunk_index = s.chunks++;
    ev.is_final = last && !cut_short;
    if (s.job->format == MM_FORMAT_F32) {
      ev.data.resize(samples.size() * 4);
      std::memcpy(ev.data.data(), samples.data(), ev.data.size());
    } else {
      ev.data.resize(samples.size() * 2);
      for (size_t i = 0; i < samples.size(); ++i) {
        const auto v = static_cast<int16_t>(std::clamp(std::lround(samples[i] * 32768.0f), -32768L, 32767L));
        std::memcpy(ev.data.data() + i * 2, &v, 2);
      }
      if (s.job->format == MM_FORMAT_WAV && ev.chunk_index == 0) {
        const auto header = wav_header(s.job->streaming ? 0xFFFFFFFFu : static_cast<uint32_t>(ev.data.size()));
        ev.data.insert(ev.data.begin(), header.begin(), header.end());
      }
    }
    s.sent += static_cast<int64_t>(samples.size());
    sink_->publish(s.job->id, std::move(ev));
  }

  // One step's patch and audio of the stream in `slot`: stop, retry or go on.
  void advance(Stream& s, int slot, const float* audio) {
    const Job& job = *s.job;
    const int index = s.patches++;  // this patch's index, from 0
    s.ended = index > job.min_len && s.step.stop;
    s.finished = s.ended || s.patches >= s.max_patches;
    s.tail.insert(s.tail.end(), s.step.patch.begin(), s.step.patch.end());
    if (s.tail.size() > kContextPatches * kPatchValues) s.tail.erase(s.tail.begin(), s.tail.end() - kContextPatches * kPatchValues);
    if (s.part == 0 && s.parts.size() > 1 && job.mode == Mode::kZeroShot)
      s.opening.insert(s.opening.end(), s.step.patch.begin(), s.step.patch.end());
    // A runaway: more audio than the text can be. A buffered request starts over with the next seed.
    if (s.finished && !job.streaming && job.retry && s.patches >= s.text_tokens * job.ratio &&
        s.attempt + 1 < job.max_retries) {
      ++s.attempt;
      s.noise.state = job.seed + static_cast<uint64_t>(++s.retries);
      s.patches = 0;
      s.finished = false;
      s.held.resize(s.held_mark);
      s.tail = s.context;
      if (s.part == 0) s.opening.clear();
      s.step.head = s.first;
      model_->rewind(slot, s.prompt_length);
      prime(s, slot);
      return;
    }
    emit(s, audio, kPatchSamples, s.finished && !more(s));
  }

  void finish(Stream& s) {
    if (s.job->metrics) {
      const int64_t now = now_ns();
      vc::EventRecord m;
      m.kind = MM_EVENT_METRICS;
      m.name = "voxcpm2_request";
      m.fields_json = "{\"patches\":" + std::to_string(s.before + s.patches) + ",\"retries\":" + std::to_string(s.retries) +
                      ",\"text_tokens\":" + std::to_string(s.text_tokens) + ",\"prompt_length\":" +
                      std::to_string(s.prompt_length) + ",\"audio_seconds\":" +
                      std::to_string(static_cast<double>(s.sent) / kSampleRate) + ",\"first_audio_ms\":" +
                      std::to_string((s.first_audio_ns - s.job->submitted_ns) / 1e6) + ",\"total_ms\":" +
                      std::to_string((now - s.job->submitted_ns) / 1e6) + "}";
      sink_->publish(s.job->id, std::move(m));
    }
    // Not a server error: the same request would stop at the same place again.
    if (const std::string error = cut(s); !error.empty())
      done(*s.job, Status::Error(MM_ERR_INVALID_INPUT, error,
                                 error.find("ratio_threshold") != std::string::npos ? "retry_badcase_ratio_threshold"
                                 : error.find("model context") != std::string::npos ? "input" : "max_new_tokens"));
    else
      done(*s.job, Status::Ok());
  }

  // Removes stream i, moving the last stream into its slot.
  void remove(std::vector<std::unique_ptr<Stream>>& streams, size_t i) {
    if (i + 1 != streams.size()) {
      const int from = static_cast<int>(streams.size() - 1), to = static_cast<int>(i);
      model_->move(from, to);
      vae_->move(from, to);
      streams[i] = std::move(streams.back());
    }
    streams.pop_back();
  }

  void work() {
    std::vector<std::unique_ptr<Stream>> streams;
    std::vector<StepStream*> steps;
    std::vector<float> latents, audio;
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
      // shortcut: a new request's encoding and prefill run between two steps of the others, so they pause for that
      // long (bounded by 60 s of reference and `context` positions); interleave the chunks with steps if it matters.
      for (const auto& job : admitted) {
        try {
          if (const Status s = stopped(*job); !s.ok()) {
            done(*job, s);
            continue;
          }
          auto stream = open(job, static_cast<int>(streams.size()));
          if (stream) streams.push_back(std::move(stream));
          else done(*job, stopped(*job));
        } catch (const std::invalid_argument& error) {
          done(*job, Status::Error(MM_ERR_INVALID_INPUT, error.what(), "input"));
        } catch (const std::bad_alloc&) {
          done(*job, Status::Error(MM_ERR_GPU_MEMORY_LIMIT, "Not enough memory for this VoxCPM2 request"));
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
        steps.clear();
        for (auto& s : streams) {
          s->noise.patch(s->step.noise);
          steps.push_back(&s->step);
        }
        model_->step(steps);
        latents.clear();
        for (const auto& s : streams) latents.insert(latents.end(), s->step.patch.begin(), s->step.patch.end());
        vae_->decode(0, static_cast<int>(streams.size()), 1, latents, audio);
        for (size_t i = 0; i < streams.size(); ++i)
          advance(*streams[i], static_cast<int>(i), audio.data() + i * kPatchSamples);
        for (size_t i = streams.size(); i-- > 0;) {
          if (!streams[i]->finished) continue;
          Stream& s = *streams[i];
          if (more(s)) {
            try {
              if (!next_part(s, static_cast<int>(i))) done(*s.job, stopped(*s.job));
              else continue;
            } catch (const std::invalid_argument& error) {
              done(*s.job, Status::Error(MM_ERR_INVALID_INPUT, error.what(), "input"));
            } catch (const std::bad_alloc&) {
              done(*s.job, Status::Error(MM_ERR_GPU_MEMORY_LIMIT, "Not enough memory for this VoxCPM2 request"));
            }
          } else {
            finish(s);
          }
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
  const int slots_;
  std::unique_ptr<Pack> pack_, vae_pack_;
  std::unique_ptr<Model> model_;
  std::unique_ptr<Vae> vae_;
  std::unique_ptr<Tokenizer> tokenizer_;
  std::mutex mutex_;
  std::condition_variable ready_;
  std::deque<std::shared_ptr<Job>> queued_;
  std::unordered_map<uint64_t, std::shared_ptr<Job>> jobs_;
  std::thread worker_;
  bool stopping_ = false;
};

class Plugin final : public vc::ModelPlugin {
 public:
  const char* name() const override { return "voxcpm2"; }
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
      default: return Status::Error(MM_ERR_NO_BACKEND, "VoxCPM2 runs on the CPU, CUDA, ROCm or Metal", "backend");
    }
    if (!ctx.desc || !ctx.desc->pack || !*ctx.desc->pack)
      return Status::Error(MM_ERR_INVALID_ARGUMENT, "A VoxCPM2 model GGUF is required", "pack");
    vc::json::Value options;
    std::string error;
    if (!vc::json::parse(ctx.options_json.empty() ? "{}" : ctx.options_json, &options, &error) || !options.is_object())
      return Status::Error(MM_ERR_INVALID_ARGUMENT, "VoxCPM2 options must be a JSON object", "options");
    const auto path = [](const std::string& s) { return std::filesystem::path(reinterpret_cast<const char8_t*>(s.c_str())); };
    const auto pack = path(ctx.desc->pack);
    auto vae = pack.parent_path() / "voxcpm2-vae-f32.gguf";
    int slots = wanted ? 32 : 4, context = 8192, threads = 0;
    ggml_type kv = GGML_TYPE_F16;
    for (const auto& [key, value] : options.obj) {
      const auto whole = [&value](int low, int high) {
        return value.is_number() && value.num >= low && value.num <= high && std::floor(value.num) == value.num;
      };
      if (key == "vae" && value.is_string()) vae = path(value.str);
      else if (key == "batch" && whole(1, 256)) slots = static_cast<int>(value.num);
      else if (key == "context" && whole(256, 32768)) context = static_cast<int>(value.num);
      else if (key == "threads" && whole(1, 512)) threads = static_cast<int>(value.num);
      else if (key == "kv" && value.is_string() && (value.str == "f16" || value.str == "f32"))
        kv = value.str == "f32" ? GGML_TYPE_F32 : GGML_TYPE_F16;
      else
        return Status::Error(MM_ERR_INVALID_ARGUMENT,
                             "VoxCPM2 takes vae, batch (1-256), context (256-32768), threads and kv (f16, f32)",
                             "options");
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
                           std::string("VoxCPM2 cannot use ") + (wanted ? wanted : "CPU") + " device " +
                               std::to_string(ctx.device) + ". Check the driver or run on the CPU.",
                           "backend");
    try {
      *out = std::make_unique<Instance>(ctx, backend, pack, vae, slots, context, kv);
      return Status::Ok();
    } catch (const std::bad_alloc&) {
      return Status::Error(MM_ERR_GPU_MEMORY_LIMIT, "Not enough memory for VoxCPM2", "backend");
    } catch (const std::exception& failure) {
      return Status::Error(MM_ERR_INTEGRITY, failure.what(), "pack");
    }
  }
};

}  // namespace
}  // namespace mm_voxcpm2

MM_DECLARE_PLUGINS(voxcpm2) {
  static mm_voxcpm2::Plugin plugin;
  registry.add(&plugin);
}

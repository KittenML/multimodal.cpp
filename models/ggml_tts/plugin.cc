#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <cstdio>
#include <cstring>
#include <cstdlib>
#include <deque>
#include <exception>
#include <filesystem>
#include <fstream>
#include <memory>
#include <mutex>
#include <random>
#include <stdexcept>
#include <span>
#include <string>
#include <string_view>
#include <utility>
#include <thread>
#include <unordered_set>
#include <vector>

#if defined(__APPLE__)
#include <TargetConditionals.h>
#endif
#include <cstdlib>

#include <audiocpp.h>
#if defined(MM_GGML_TTS_SPEECH_CPP)
#include <speech.h>
#endif

#include "../../core/src/registry/json_lite.h"
#include "../kokoro/spoken_text.h"
#include "clone.h"
#include "perth.h"
#include "refusals.h"
#include "sampling.h"
#include "stream_limits.h"
#include "vc/audio.h"
#include "vc/model.h"
#include "vc/platform.h"
#include "vc/registry.h"
#include "vc/transcript.h"
#include "vc/words.h"

namespace {
using vc::Status;
namespace fs = std::filesystem;
using Registry = std::unique_ptr<audiocpp_registry, decltype(&audiocpp_registry_free)>;
using Model = std::unique_ptr<audiocpp_model, decltype(&audiocpp_model_free)>;
using Session = std::unique_ptr<audiocpp_session, decltype(&audiocpp_session_free)>;
using Request = std::unique_ptr<audiocpp_request, decltype(&audiocpp_request_free)>;
using Result = std::unique_ptr<audiocpp_result, decltype(&audiocpp_result_free)>;
// The most audio one request returns: 50,000 characters of text are a few hours of speech.
constexpr size_t kMaxAudioSeconds = 6 * 3600;

struct Family {
  const char* id;
  const char* runtime_id;
  int rate;
  bool custom_voices = false;
  bool needs_reference = false;
  const char* default_voice = nullptr;
  bool optional_reference = false;  // accepts a per-request clone reference but does not require one
};
constexpr Family families[] = {
    {"qwen3-tts-base", "qwen3_tts", 24000, false, true},
    {"qwen3-tts-custom", "qwen3_tts", 24000, true},
    {"omnivoice", "omnivoice", 24000, false, false, nullptr, true},
    {"breeze", "breeze_tts", 24000, false, false, nullptr, true},
    {"drama", "fish_drama3", 44100, false, false, nullptr, true},
    {"kitten-tts-2-gguf", "kitten_tts2", 24000, false, false, "Bruno", true},
    {"chatterbox-turbo-ggml", "chatterbox_turbo", 24000},
    {"kokoro-ggml", "kokoro_tts", 24000, false, false, "af_heart"},
};
constexpr std::array<std::string_view, 9> speakers{
    "vivian", "serena", "uncle_fu", "dylan", "eric", "ryan", "aiden", "ono_anna", "sohee"};
// The presets of KittenTTS 2, the default first; the catalog lists the same names. The GGUF also holds child voices and
// PreparedBruno, which are not offered: a name that is not here is refused.
constexpr std::array<std::string_view, 115> kitten_voices{
    "Bruno", "AirportAnnouncer", "Alfred", "Arabic", "ArabicFalconer", "ArabicMother", "ArabicNews",
    "AudiobookNarratorFemale", "Bella", "BoredTeenager", "CalmHostageNegotiator", "Chinese", "ChineseLivestreamSeller",
    "ChineseNewsCctv", "ChineseXianxiaMaster", "Claire", "Dante", "Diana", "Dolores", "DutchBaker", "DutchGrandpaStory",
    "DutchWeatherPresenter", "Edith", "Eleanor", "Elliot", "FairytaleNarratorWhimsical", "Frank", "French",
    "FrenchDocumentary", "FrenchGrandmereRecette", "FrenchTeacher", "FrenchWaiter", "German", "GermanKneipe",
    "GermanProfessor", "GermanTrainAnnouncement", "Grace", "GrandmaBedtimeStory", "GriefEulogy", "Herbert", "Hindi",
    "HindiBollywoodDrama", "HindiCollegeFriends", "HindiDadiKahani", "HindiYogaTeacher", "Hugo", "IndonesianNewsAnchor",
    "IndonesianTourGuide", "Iris", "Italian", "ItalianFashionDesigner", "ItalianFootballFan", "ItalianGondolier",
    "ItalianNonnaKitchen", "ItalianOperaTenor", "JapaneseAnimeHeroine", "JapaneseGrandma", "JapaneseSalarymanApology",
    "JapaneseTrainConductor", "Jasper", "Julian", "Kiki", "KoreanGrandpaAdvice", "KoreanKdramaConfession",
    "KoreanNewsAnchor", "Laurence", "Leo", "Luna", "Maeve", "Marcus", "Martha", "Matthew", "Miles", "NervousFirstDate",
    "NewsAnchorFemale", "Otis", "PilotCabinAnnouncement", "PolishBabciaPierogi", "PolishMountainGuide",
    "PolishNewsAnchor", "PolishPoetryStudent", "Portuguese", "PortugueseBeach", "PortugueseBusiness", "PortugueseFado",
    "PortugueseGrandpaFarm", "PortugueseNewsAnchor", "Raven", "Reginald", "Rosie", "Russian", "RussianBabushka",
    "RussianFairyTale", "RussianHockeyCheer", "RussianLiteratureTeacher", "RussianSpaceControl", "RussianTaxiDriver",
    "Sable", "Saoirse", "SarcasticCoworker", "Serena", "Spanish", "SpanishAbuela", "SpanishBreakupSad", "SpanishNews",
    "SpanishTango", "TurkishFisherman", "TurkishGrandmaCooking", "TurkishNewsAnchor", "Victor", "Victoria", "Vincent",
    "Walter", "WeatherPresenterCheerful", "Willow"};

void check(audiocpp_status status) {
  if (status != AUDIOCPP_OK) throw std::runtime_error(audiocpp_last_error());
}

#if defined(MM_GGML_TTS_SPEECH_CPP)
using SpeechModel = std::unique_ptr<speech_model, decltype(&speech_model_free)>;
using SpeechInfo = std::unique_ptr<speech_model_info, decltype(&speech_model_info_free)>;
using SpeechRequest = std::unique_ptr<speech_request, decltype(&speech_request_free)>;

void check_speech(speech_status status) {
  if (status == SPEECH_OK) return;
  const char* error = speech_last_error();
  throw std::runtime_error(error && *error ? error : speech_status_name(status));
}

SpeechModel open_speech(const vc::LoadContext& ctx, int threads, int rate) {
  const std::string device = "ROCm" + std::to_string(ctx.device);
  constexpr std::string_view expected = "https://huggingface.co/Qwen/Qwen3-TTS-12Hz-0.6B-CustomVoice";
  speech_model_info* raw_info = nullptr;
  check_speech(speech_model_info_open(ctx.desc->pack, &raw_info));
  SpeechInfo info(raw_info, speech_model_info_free);
  const char* repo = nullptr;
  const char* revision = nullptr;
  check_speech(speech_model_info_source(info.get(), &repo, &revision));
  if (!repo || repo != expected || speech_model_info_task(info.get()) != SPEECH_TASK_SYNTHESIS ||
      speech_model_info_sample_rate(info.get()) != rate)
    throw std::invalid_argument("expected the matching speech.cpp 0.6B CustomVoice pack and output rate");
  speech_load_params* raw_params = nullptr;
  check_speech(speech_load_params_new(&raw_params));
  const std::unique_ptr<speech_load_params, decltype(&speech_load_params_free)>
      params(raw_params, speech_load_params_free);
  check_speech(speech_load_params_set_device(params.get(), device.c_str()));
  check_speech(speech_load_params_set_threads(params.get(), threads));
  check_speech(speech_load_params_set_warmup(params.get(), 1));
  speech_model* raw_model = nullptr;
  check_speech(speech_model_load(ctx.desc->pack, params.get(), &raw_model));
  SpeechModel model(raw_model, speech_model_free);
  raw_info = nullptr;
  check_speech(speech_model_get_info(model.get(), &raw_info));
  info.reset(raw_info);
  const char* actual = speech_model_info_device(info.get());
  if (!actual || device != actual)
    throw std::runtime_error("speech.cpp did not select the configured device " + device);
  return model;
}
#endif
vc::json::Value object(const std::string& json) {
  vc::json::Value data;
  std::string error;
  if (!vc::json::parse(json, &data, &error) || !data.is_object())
    throw std::invalid_argument("expected a JSON object: " + error);
  return data;
}
// Kokoro voice ids embedded in an audio.cpp kokoro_tts GGUF ("voices/<id>.bin" in audiocpp.embedded_files.names), sorted.
std::vector<std::string> kokoro_gguf_voices(const std::string& path) {
  std::ifstream in(path, std::ios::binary);
  const auto u32 = [&] { uint32_t v = 0; in.read(reinterpret_cast<char*>(&v), 4); return v; };
  const auto u64 = [&] { uint64_t v = 0; in.read(reinterpret_cast<char*>(&v), 8); return v; };
  const auto str = [&] {
    const uint64_t n = u64();
    if (!in || n > (uint64_t{1} << 30)) throw std::runtime_error("malformed GGUF string");
    std::string v(n, '\0');
    in.read(v.data(), std::streamsize(n));
    return v;
  };
  constexpr int kSize[] = {1, 1, 2, 2, 4, 4, 4, 1, 0, 0, 8, 8, 8};  // GGUF value types 0..12 (8 string, 9 array)
  const auto skip = [&](auto& self, uint32_t type) -> void {
    if (type == 8) { str(); return; }
    if (type == 9) {
      const uint32_t sub = u32();
      const uint64_t n = u64();
      if (sub != 8 && sub != 9 && sub < 13) { in.seekg(std::streamoff(n * kSize[sub]), std::ios::cur); return; }
      for (uint64_t i = 0; i < n && in; ++i) self(self, sub);
      return;
    }
    if (type >= 13) throw std::runtime_error("malformed GGUF value");
    in.seekg(kSize[type], std::ios::cur);
  };
  char magic[4] = {};
  in.read(magic, 4);
  if (!in || std::memcmp(magic, "GGUF", 4) != 0 || u32() != 3) return {};
  u64();  // tensors
  const uint64_t kvs = u64();
  std::vector<std::string> voices;
  for (uint64_t k = 0; k < kvs && in; ++k) {
    const std::string key = str();
    const uint32_t type = u32();
    if (key != "audiocpp.embedded_files.names" || type != 9) { skip(skip, type); continue; }
    const uint32_t sub = u32();
    const uint64_t n = u64();
    if (sub != 8) throw std::runtime_error("malformed GGUF embedded file names");
    for (uint64_t i = 0; i < n && in; ++i) {
      const std::string name = str();
      if (name.size() > 11 && name.rfind("voices/", 0) == 0 && name.compare(name.size() - 4, 4, ".bin") == 0)
        voices.push_back(name.substr(7, name.size() - 11));
    }
    break;
  }
  std::sort(voices.begin(), voices.end());
  return voices;
}

constexpr std::pair<char, const char*> kKokoroLanguages[] = {
    {'a', "en-us"}, {'b', "en-gb"}, {'e', "es"}, {'f', "fr-fr"}, {'h', "hi"},
    {'i', "it"}, {'j', "ja"}, {'p', "pt-br"}, {'z', "zh"},
};

std::string lower(std::string name) {
  for (char& c : name) if (c >= 'A' && c <= 'Z') c = static_cast<char>(c + 'a' - 'A');
  return name;
}
const char* backend(int32_t device) {
  switch (device) {
    case MM_DEVICE_CPU: return "cpu";
    case MM_DEVICE_CUDA: return "cuda";
    case MM_DEVICE_HIP: return "hip";
    case MM_DEVICE_METAL: return "metal";
    default: throw std::invalid_argument("GGML TTS requires a CPU, CUDA, HIP, or Metal device");
  }
}

constexpr int kReferenceAsrRate = 16000;

class ReferenceTranscriber final : public vc::EventSink {
 public:
  ReferenceTranscriber(const vc::LoadContext& ctx, const std::string& pack, int threads) {
    if (!fs::is_regular_file(pack))
      throw std::invalid_argument("reference_transcriber_pack must be a local Whisper large-v3-turbo GGUF");
    auto* plugin = vc::ModelRegistry::instance().find("whisper-turbo");
    if (!plugin) throw std::invalid_argument("automatic OmniVoice reference transcription requires the Whisper plugin");
    mm_model_desc desc{};
    desc.struct_size = sizeof(desc);
    desc.name = "whisper-turbo";
    desc.pack = pack.c_str();
    auto load = ctx;
    load.desc = &desc;
    load.lane_entry = nullptr;
    load.mode = "default";
    load.options_json = "{\"threads\":" + std::to_string(threads) + "}";
    load.sink = this;
    const auto status = plugin->load(load, &model_);
    if (!status.ok()) throw std::invalid_argument("could not load the OmniVoice reference transcriber: " + status.message);
  }

  ~ReferenceTranscriber() override { model_->shutdown(); }

  Status start(uint64_t id, const std::vector<float>& audio, int64_t deadline) {
    {
      std::lock_guard lock(mutex_);
      id_ = id;
      transcript_.clear();
      status_ = Status::Ok();
      finished_ = false;
    }
    mm_asr_params params{};
    params.struct_size = sizeof(params);
    params.audio = audio.data();
    params.audio_len = audio.size() * sizeof(float);
    params.input = MM_AUDIO_IN_PCM_F32;
    params.sample_rate = kReferenceAsrRate;
    params.deadline_ns = deadline;
    return model_->asr_submit(vc::RequestHandle{.id = id}, params);
  }

  Status finish(uint64_t id, std::string* text) {
    std::unique_lock lock(mutex_);
    ready_.wait(lock, [this] { return finished_; });
    const size_t first = transcript_.find_first_not_of(" \t\r\n");
    if (status_.ok() && first == std::string::npos)
      status_ = Status::Error(MM_ERR_INVALID_REFERENCE_TRANSCRIPT, "Whisper found no text in the reference audio",
                              "reference_audio_b64");
    if (status_.ok()) *text = transcript_.substr(first, transcript_.find_last_not_of(" \t\r\n") - first + 1);
    auto status = std::move(status_);
    lock.unlock();
    model_->release(id);
    return status;
  }

  void cancel(uint64_t id, int32_t reason) { model_->cancel(id, reason); }

  void publish(uint64_t id, vc::EventRecord&& event) override {
    std::lock_guard lock(mutex_);
    if (id != id_) return;
    if (event.kind == MM_EVENT_TRANSCRIPT && event.is_final && !event.text.empty()) {
      transcript_ += vc::joint(transcript_, event.text);
      transcript_ += event.text;
    } else if (event.kind == MM_EVENT_DONE) {
      if (event.status != MM_OK)
        status_ = Status::Error(event.status, event.has_error ? event.error.message : "Whisper reference transcription failed",
                                "reference_audio_b64");
      finished_ = true;
      ready_.notify_one();
    }
  }

 private:
  std::mutex mutex_;
  std::condition_variable ready_;
  std::string transcript_;
  Status status_;
  uint64_t id_ = MM_INVALID_ID;
  bool finished_ = false;
  std::unique_ptr<vc::ModelInstance> model_;
};

struct Job {
  uint64_t id;
  int64_t deadline;
  int32_t format;
  bool streaming;
  Request request;
  int cancellation = MM_OK;
  bool client_reference = false;
  bool watermark = false;
  std::vector<float> reference_to_transcribe;
  int reference_rate = 0;
  std::string text;  // sentence streaming only: synthesized one sentence at a time, sentence i with seed + i
  uint32_t seed = 0;
  bool batchable = false;  // may share a batch with other requests
  std::vector<std::string> fields;  // the engine options that the request set
#if defined(MM_GGML_TTS_SPEECH_CPP)
  SpeechRequest speech{nullptr, speech_request_free};
#endif
};

struct Worker {
  Session offline{nullptr, audiocpp_session_free};  // BreezeTTS with streaming on: one streaming session for both modes
#if defined(MM_GGML_TTS_STREAMING)
  Session streaming{nullptr, audiocpp_session_free};
#endif
  std::vector<Job> running;  // one job, or the batch the SDK speaks together
  std::thread thread;
};

class Instance final : public vc::ModelInstance {
 public:
  Instance(const vc::LoadContext& ctx, const Family& family)
      : sink_(ctx.sink), family_(family), rate_(family.rate),
        registry_(nullptr, audiocpp_registry_free), model_(nullptr, audiocpp_model_free) {
    const auto options = object(ctx.options_json);
    const double threads = options.number_or("threads", 2);
    const double rate = options.number_or("sample_rate", rate_);
    if (threads < 1 || threads > 128 || threads != std::floor(threads) ||
        rate < 8000 || rate > 48000 || rate != std::floor(rate))
      throw std::invalid_argument("invalid thread count or output sample rate");
    rate_ = static_cast<int>(rate);
    if (const auto* streaming = options.get("streaming")) {
      if (!streaming->is_bool()) throw std::invalid_argument("streaming must be a boolean");
      streaming_ = options.bool_or("streaming", false);
    }
#if defined(MM_GGML_TTS_STREAMING)
    // A build with the audio callback streams BreezeTTS on NVIDIA unless the options say otherwise.
    else
      streaming_ = std::string_view(family_.runtime_id) == "breeze_tts" && ctx.device_kind == MM_DEVICE_CUDA;
#endif
#if !defined(MM_GGML_TTS_STREAMING)
    if (streaming_) throw std::invalid_argument("this GGML TTS build lacks the audio callback extension");
#endif
    bool qwen_fp32 = false;
    if (const auto* fp32 = options.get("qwen_fp32")) {
      if (!fp32->is_bool()) throw std::invalid_argument("qwen_fp32 must be a boolean");
      qwen_fp32 = options.bool_or("qwen_fp32", false);
      if (qwen_fp32 && (std::string_view(family_.runtime_id) != "qwen3_tts" || streaming_ ||
                        ctx.device_kind == MM_DEVICE_METAL || options.bool_or("speech_cpp", false) ||
                        !fs::is_directory(ctx.desc->pack)))
        throw std::invalid_argument("qwen_fp32 requires buffered GGML Qwen3-TTS and a publisher checkpoint directory on CPU, CUDA, or ROCm");
    }
    size_t worker_count = 1;
    if (const auto* n = options.get("synthesis_workers")) {
      const std::string_view family_id = family_.id;
      const bool cuda = (ctx.device_kind == MM_DEVICE_CUDA &&
                         ((family_id == "qwen3-tts-custom" && streaming_) ||
                          (family_id == "qwen3-tts-base" && !streaming_) || family_id == "breeze")) ||
                        (ctx.device_kind == MM_DEVICE_HIP && family_id == "breeze");
      const bool cpu = ctx.device_kind == MM_DEVICE_CPU && !streaming_ &&
                       (family_id == "qwen3-tts-custom" || family_id == "qwen3-tts-base");
      // Kokoro: one session per worker on the shared model; on Metal a second request's CPU-side work (G2P,
      // graph build, host syncs) overlaps the first one's GPU work, which raises sustained throughput.
      const bool kokoro_buffered = family_id == "kokoro-ggml" && !streaming_ && ctx.device_kind == MM_DEVICE_METAL;
      if (!n->is_number() || n->num < 1 || n->num > 4 || n->num != std::floor(n->num) ||
          (!cuda && !cpu && !kokoro_buffered))
        throw std::invalid_argument("synthesis_workers requires supported buffered Qwen3-TTS on CPU or CUDA, "
                                    "streaming CustomVoice or BreezeTTS on CUDA, BreezeTTS on ROCm, or buffered Kokoro on Metal, "
                                    "and an integer between 1 and 4");
      worker_count = static_cast<size_t>(n->num);
    }
    load_reference(options);
    if (const auto* asr = options.get("reference_transcriber_pack")) {
      if (std::string_view(family_.runtime_id) != "omnivoice" || !asr->is_string() || asr->str.empty())
        throw std::invalid_argument("reference_transcriber_pack requires OmniVoice and a local Whisper pack path");
      reference_transcriber_ = std::make_unique<ReferenceTranscriber>(ctx, asr->str, static_cast<int>(threads));
    }
    if (const auto* native = options.get("speech_cpp")) {
      if (!native->is_bool()) throw std::invalid_argument("speech_cpp must be a boolean");
      if (options.bool_or("speech_cpp", false)) {
#if defined(MM_GGML_TTS_SPEECH_CPP)
        if (ctx.device_kind != MM_DEVICE_HIP || !family_.custom_voices || streaming_)
          throw std::invalid_argument("speech_cpp requires buffered Qwen3-TTS CustomVoice on ROCm");
        speech_model_ = open_speech(ctx, static_cast<int>(threads), rate_);
        workers_.resize(1);
        workers_.front().thread = std::thread([this] { work(workers_.front()); });
        return;
#else
        throw std::invalid_argument("this GGML TTS build lacks the speech.cpp SDK");
#endif
      }
    }
#if defined(__APPLE__) && TARGET_OS_IPHONE
    // BreezeTTS 2 (5.1 GB Q8_0 / 3.8 GB Q4_0) loads on iPhone only with private Metal buffers: shared ones are
    // posix_memalign host memory and exhaust the app's address space (stock audio.cpp fails the same way). The
    // setting is process-wide and read when Metal first starts, so an app that already chose either way keeps it.
    if (std::string_view(family_.runtime_id) == "breeze_tts" && ctx.device_kind == MM_DEVICE_METAL &&
        std::getenv("GGML_METAL_SHARED_BUFFERS_ENABLE") == nullptr)
      setenv("GGML_METAL_SHARED_BUFFERS_DISABLE", "1", 0);
#endif
    audiocpp_registry* registry = nullptr;
    check(audiocpp_registry_create(nullptr, &registry));
    registry_.reset(registry);
    audiocpp_model_config config{};
    config.family_hint = family_.runtime_id;
    audiocpp_model* model = nullptr;
    check(audiocpp_model_load(registry_.get(), ctx.desc->pack, &config, nullptr, &model));
    model_.reset(model);
    threads_ = static_cast<int>(threads);
    if (std::string_view(family_.runtime_id) == "chatterbox_turbo") {
      // Publisher parity: Chatterbox Turbo output carries the Perth watermark when the GGUF has the Perth tensors.
      std::string perth_error;
      if (!perth_.load(ctx.desc->pack, &perth_error) && !perth_error.empty()) throw std::invalid_argument(perth_error);
    }
    if (const auto* mark = options.get("watermark")) {
      if (!mark->is_bool()) throw std::invalid_argument("watermark must be a boolean");
      watermark_ = mark->b;
      if (watermark_ && !perth_.loaded()) throw std::invalid_argument("watermark needs a GGUF with the Perth tensors");
      if (!watermark_ && perth_.loaded() && !(ctx.engine_flags & MM_CFG_LAB))
        throw std::invalid_argument("watermark off is a lab-only setting");
    } else {
      watermark_ = perth_.loaded();
    }
    if (kokoro()) {
      if (fs::is_regular_file(ctx.desc->pack)) voices_ = kokoro_gguf_voices(ctx.desc->pack);
      if (voices_.empty()) voices_ = {family_.default_voice};
      voices_.reserve(voices_.size() + kMaxBlends);
    }
    breeze_ = std::string_view(family_.runtime_id) == "breeze_tts";
    const auto runtime = std::string_view(family_.runtime_id);
    if (streaming_ && ((runtime != "qwen3_tts" && runtime != "fish_drama3" && !breeze_ && !kokoro()) ||
                       !audiocpp_model_supports(model_.get(), "tts", "streaming")))
      throw std::invalid_argument("streaming is unavailable for this model");
    const auto count = audiocpp_model_option_count(model_.get(), AUDIOCPP_OPTION_SCOPE_REQUEST);
    for (size_t i = 0; i < count; ++i) {
      const char* name = nullptr;
      check(audiocpp_model_option(model_.get(), AUDIOCPP_OPTION_SCOPE_REQUEST, i, &name,
                                  nullptr, nullptr, nullptr, nullptr, nullptr, nullptr));
      request_options_.insert(name);
    }
    // Added by sdk-drama-long-text.patch, so the option list embedded in a pack does not name them.
    if (runtime == "fish_drama3") request_options_.insert({"max_pause_frames", "long_take_retries"});
    if (runtime == "kitten_tts2") request_options_.insert("emotion");  // sdk-kitten2-expression.patch
    std::unique_ptr<audiocpp_options, decltype(&audiocpp_options_free)> session_options(nullptr, audiocpp_options_free);
    const auto set_session_option = [&](const char* key, const char* value) {
      if (!session_options) {
        session_options.reset(audiocpp_options_create());
        if (!session_options) throw std::bad_alloc();
      }
      check(audiocpp_options_set(session_options.get(), key, value));
    };
    // Fewer kernel launches per decode round; SDK documents it as bit-identical. A session_options entry below overrides it.
    // ROCm needs sdk-breeze-hip-perf.patch for the fused kernels; without it the option is a no-op there.
    if (breeze_ && (ctx.device_kind == MM_DEVICE_CUDA || ctx.device_kind == MM_DEVICE_HIP))
      set_session_option("breeze_tts.round_bf16_fusion", "true");
    // CFG pair as one batch-2 backbone step: one weight read per frame instead of two (needs sdk-breeze-metal.patch).
    if (breeze_ && ctx.device_kind == MM_DEVICE_METAL) set_session_option("breeze_tts.batched_cfg", "true");
    if (runtime == "omnivoice" && (ctx.device_kind == MM_DEVICE_CUDA || ctx.device_kind == MM_DEVICE_HIP)) {
      // The SDK refuses flash attention together with its mem_saver, so a session_options request for that wins.
      // Such a session also speaks one request at a time: a batch takes memory.
      const auto* extra = options.get("session_options");
      if (!extra || !(extra->get("mem_saver") || extra->get("omnivoice.mem_saver"))) {
        set_session_option("omnivoice.perf_mode", "flash_attention");
#if defined(AUDIOCPP_HAS_RUN_BATCH)
        batch_ = 8;  // at most: how many are taken depends on how fast this card speaks them (kBatchSeconds)
#endif
      }
    }
    if (qwen_fp32) {
      set_session_option("qwen3_tts.talker_weight_type", "f32");
      set_session_option("qwen3_tts.speech_encoder_weight_type", "f32");
      set_session_option("qwen3_tts.speech_decoder_weight_type", "f32");
      set_session_option("qwen3_tts.conv_weight_type", "f32");
      set_session_option("qwen3_tts.kv_cache_type", "f32");
      set_session_option("qwen3_tts.activation_type", "f32");
      set_session_option("qwen3_tts.attention", "eager");
      set_session_option("qwen3_tts.voice_prompt_cache_slots", "1");
    }
    if (const auto* cache = options.get("drama_disk_expert_cache_size")) {
      if (std::string_view(family_.id) != "drama" || !cache->is_number() ||
          cache->num < 8 || cache->num > 256 || cache->num != std::floor(cache->num))
        throw std::invalid_argument("drama_disk_expert_cache_size requires a Drama3 integer between 8 and 256");
      set_session_option("fish_drama3.disk_experts", "true");
      const auto slots = std::to_string(static_cast<int>(cache->num));
      set_session_option("fish_drama3.expert_cache_size", slots.c_str());
    }
    // Layers of Drama3 whose experts run on the CPU (the first N). A session_options entry below overrides it.
    if (const auto* layers = options.get("cpu_expert_layers")) {
      if (std::string_view(family_.id) != "drama" || !layers->is_number() || layers->num < 0 || layers->num > 40 ||
          layers->num != std::floor(layers->num))
        throw std::invalid_argument("cpu_expert_layers requires a Drama3 integer between 0 and 40");
      const auto count = std::to_string(static_cast<int>(layers->num));
      set_session_option("fish_drama3.cpu_expert_layers", count.c_str());
    }
    if (const auto* clone = options.get("clone_gguf")) {
      if (runtime != "chatterbox_turbo" || !clone->is_string() || !fs::is_regular_file(clone->str))
        throw std::invalid_argument("clone_gguf requires Chatterbox Turbo and a local clone encoder GGUF");
      set_session_option("chatterbox_turbo.clone_gguf", clone->str.c_str());
      clone_ = true;
    }
    if (const auto* sentence = options.get("sentence_streaming")) {
      if (!sentence->is_bool() || !clone_) throw std::invalid_argument("sentence_streaming is a boolean that needs clone_gguf");
      sentence_streaming_ = sentence->b;
    }
    const auto* sgemm = options.get("apple_cpu_sgemm");
    const auto* decoder_threads = options.get("speech_decoder_threads");
    if (sgemm && !decoder_threads && std::string_view(family_.runtime_id) == "chatterbox_turbo") {
      if (!sgemm->is_bool()) throw std::invalid_argument("apple_cpu_sgemm must be a boolean");
      if (ctx.device_kind != MM_DEVICE_CPU) throw std::invalid_argument("apple_cpu_sgemm requires the CPU device");
      if (options.bool_or("apple_cpu_sgemm", false)) {
#if !defined(__APPLE__) || !defined(__aarch64__)
        throw std::invalid_argument("apple_cpu_sgemm requires Apple silicon CPU");
#endif
        set_session_option("chatterbox_turbo.apple_cpu_sgemm", "true");
      }
    } else if (sgemm || decoder_threads) {
      if (std::string_view(family_.runtime_id) != "qwen3_tts" || streaming_ || ctx.device_kind != MM_DEVICE_CPU)
        throw std::invalid_argument("speech decoder CPU options require buffered Qwen3-TTS on CPU");
      if (sgemm) {
        if (!sgemm->is_bool()) throw std::invalid_argument("apple_cpu_sgemm must be a boolean");
        if (options.bool_or("apple_cpu_sgemm", false)) {
#if !defined(__APPLE__) || !defined(__aarch64__)
          throw std::invalid_argument("apple_cpu_sgemm requires Apple silicon CPU");
#endif
          set_session_option("qwen3_tts.apple_cpu_sgemm", "true");
        }
      }
      if (decoder_threads) {
        if (!decoder_threads->is_number() || decoder_threads->num < 1 || decoder_threads->num > 128 ||
            decoder_threads->num != std::floor(decoder_threads->num))
          throw std::invalid_argument("speech_decoder_threads must be an integer between 1 and 128");
        const auto count = std::to_string(static_cast<int>(decoder_threads->num));
        set_session_option("qwen3_tts.speech_decoder_threads", count.c_str());
      }
    }
    if (const auto* extra = options.get("session_options")) {
      if (!extra->is_object()) throw std::invalid_argument("session_options must be an object");
      const std::string prefix = std::string(family_.runtime_id) + ".";
      for (const auto& [name, value] : extra->obj) {
        if (name.empty() || (name.find('.') != std::string::npos && !name.starts_with(prefix)))
          throw std::invalid_argument("session_options keys must belong to " + std::string(family_.runtime_id));
        if (!(value.is_string() || value.is_bool()))
          throw std::invalid_argument("session_options values must be strings or booleans");
        const auto key = name.starts_with(prefix) ? name : prefix + name;
        set_session_option(key.c_str(), value.is_bool() ? (value.b ? "true" : "false") : value.str.c_str());
      }
    }
    device_ = {backend(ctx.device_kind), ctx.device, static_cast<int>(threads)};
    workers_.resize(worker_count);
    // A second BreezeTTS session would load the weights again (Q8_0: +4.4 GiB), so its streaming session also runs
    // buffered requests (sdk-streaming.patch allows that).
    const char* mode = streaming_ && breeze_ ? "streaming" : "offline";
    for (auto& worker : workers_) {
      audiocpp_session* session = nullptr;
      check(audiocpp_session_create(model_.get(), "tts", mode, &device_, session_options.get(), &session));
      worker.offline.reset(session);
    }
    if (streaming_ && runtime == "fish_drama3") drama_session_options_ = std::move(session_options);
    try {
      for (auto& worker : workers_) worker.thread = std::thread([this, worker = &worker] { work(*worker); });
    } catch (...) {
      shutdown();
      throw;
    }
  }
  ~Instance() override { shutdown(); }
  void info(mm_model_info* out) const override {
    out->task = MM_TASK_TTS;
    out->caps = MM_CAP_TTS;
    if (watermark_) out->caps |= MM_CAP_MARKING;
    if (streaming_ || sentence_streaming_) out->caps |= MM_CAP_STREAM_AUDIO_OUT;
    if (family_.needs_reference || family_.optional_reference || clone_) out->caps |= MM_CAP_TTS_REFERENCE_AUDIO;
    out->sample_rate = rate_;
  }
  Status voice_lookup(const char* name, uint64_t* id) override {
    if (kokoro()) return kokoro_voice(name ? name : "", id);
    const auto wanted = lower(name ? name : "");
    if (wanted.empty() || (!family_.custom_voices && wanted == "default") ||
        (family_.default_voice && wanted == lower(family_.default_voice))) {
      *id = 1;
      return Status::Ok();
    }
    const auto names = presets();
    for (size_t i = 0; i < names.size(); ++i)
      if (lower(std::string(names[i])) == wanted) {
        *id = i + 1;
        return Status::Ok();
      }
    return Status::Error(MM_ERR_INVALID_VOICE, "unknown voice", "voice");
  }
  Status voice_info(uint64_t id, mm_voice_info* out) override {
    if (kokoro()) {
      std::lock_guard lock(voices_mutex_);
      if (!id || id > voices_.size()) return Status::Error(MM_ERR_INVALID_VOICE, "unknown voice", "voice");
      std::snprintf(out->name, sizeof(out->name), "%s", voices_[id - 1].c_str());
      std::snprintf(out->language, sizeof(out->language), "%s", kokoro_language(voices_[id - 1]));
      return Status::Ok();
    }
    if (!id || id > std::max<size_t>(presets().size(), 1))
      return Status::Error(MM_ERR_INVALID_VOICE, "unknown voice", "voice");
    const char* name = presets().empty() ? family_.default_voice : presets()[id - 1].data();
    std::snprintf(out->name, sizeof(out->name), "%s", name ? name : "default");
    if (clone_) std::snprintf(out->language, sizeof(out->language), "en");
    return Status::Ok();
  }
  Status voices_json(std::string* out) override {
    if (!kokoro()) return Status::Error(MM_ERR_UNSUPPORTED, "voices", "voices");
    std::lock_guard lock(voices_mutex_);
    std::string o = "[";
    for (const auto& v : voices_) {
      if (v.find('+') != std::string::npos) continue;  // blends are request-made, not listed
      o += (o.size() > 1 ? "," : "") + std::string("{\"name\":\"") + v + "\",\"language\":\"" + kokoro_language(v) +
           "\",\"kind\":0}";
    }
    *out = o + "]";
    return Status::Ok();
  }
  Status tts_submit(const vc::RequestHandle& handle, const mm_tts_params& params) override {
    if (params.format != MM_FORMAT_PCM && params.format != MM_FORMAT_F32)
      return Status::Error(MM_ERR_INVALID_RESPONSE_FORMAT, "GGML TTS returns PCM or float32", "response_format");
    if (!params.text || !params.text_len || std::memchr(params.text, '\0', params.text_len))
      return Status::Error(MM_ERR_INVALID_INPUT, "expected nonempty text without NUL", "input");
    // Given only punctuation, BreezeTTS invents up to a minute of speech.
    if (breeze_ && !vc::has_words({params.text, params.text_len}))
      return Status::Error(MM_ERR_INVALID_REQUEST, "BreezeTTS has no text to speak", "input");
    const bool speed = params.speed != 0 && params.speed != 1;
    const bool omni = std::string_view(family_.runtime_id) == "omnivoice";
    const bool kitten = std::string_view(family_.runtime_id) == "kitten_tts2";
    if (speed && !((kokoro() || omni) && request_options_.contains("speed")))
      return Status::Error(MM_ERR_UNSUPPORTED, "this model supports speed 1.0 only", "speed");
    if (params.marking == MM_MARKING_WATERMARK && !watermark_) return unsupported("watermark without the Perth tensors");
    if (speed && !(params.speed >= 0.5 && params.speed <= 2.0))
      return Status::Error(MM_ERR_INVALID_REQUEST, "speed must be between 0.5 and 2", "speed");
    // BreezeTTS sizes its KV cache by max_tokens before it generates (about 0.1 MiB of GPU and 0.2 MiB of host memory
    // each, twice that with cfg_scale). 16384 frames are 20 minutes of speech.
    const int64_t token_limit = breeze_ ? 16384 : 100000;
    const auto token_error = [token_limit] {
      return Status::Error(MM_ERR_INVALID_REQUEST, "max_tokens must be a whole number from 1 to " + std::to_string(token_limit),
                           "max_tokens");
    };
    if ((params.sampler.present & MM_SAMPLER_HAS_MAX_NEW_TOKENS) &&
        !(params.sampler.max_new_tokens > 0 && params.sampler.max_new_tokens <= token_limit))
      return token_error();
    // BreezeTTS maps the OpenAI-style sampler fields itself (cfg_scale is the publisher's name for guidance_scale).
    constexpr uint32_t breeze_sampler = MM_SAMPLER_HAS_TEMPERATURE | MM_SAMPLER_HAS_TOP_P | MM_SAMPLER_HAS_TOP_K |
                                        MM_SAMPLER_HAS_MAX_NEW_TOKENS | MM_SAMPLER_HAS_CFG_SCALE;
    if (breeze_ && (params.sampler.present & ~breeze_sampler))
      return refuse(vc::ggml_tts::sampler_name(params.sampler.present & ~breeze_sampler));
    // Sampler fields map to the model's request options of the same meaning; anything the model does not list fails closed.
    std::vector<std::pair<const char*, std::string>> sampling;
    if (!breeze_) {
      auto fields = vc::ggml_tts::sampling_options(params.sampler,
                                                   [this](const char* option) { return request_options_.contains(option); });
      if (fields.field) return Status::Error(MM_ERR_INVALID_REQUEST, fields.error, fields.field);
      if (fields.unsupported) return refuse(fields.unsupported);
      sampling = std::move(fields.options);
    }
    if (clone_) {
      const std::string_view language = params.language ? params.language : "";
      if (!language.empty() && language != "en" && !language.starts_with("en-"))
        return Status::Error(MM_ERR_INVALID_LANGUAGE, "Chatterbox Turbo expects English", "language");
      if (params.flags & MM_REQ_NORMALIZE_OFF) return unsupported("text normalization override");
      if (params.marking == MM_MARKING_NONE && watermark_) return unsupported("unmarked cloned speech");
    }
    const auto voice = params.voice ? params.voice : 1;
    std::string kokoro_voice_id;
    if (kokoro()) {
      std::lock_guard lock(voices_mutex_);
      if (voice > voices_.size()) return Status::Error(MM_ERR_INVALID_VOICE, "unknown voice", "voice");
      kokoro_voice_id = voices_[voice - 1];
    } else if (voice > std::max<size_t>(presets().size(), 1)) {
      return Status::Error(MM_ERR_INVALID_VOICE, "unknown voice", "voice");
    }
    try {
      std::string text(params.text, params.text_len);
      // eSpeak would read "$5.99" as "dollar five point nine nine".
      if (kokoro() && std::string_view(kokoro_language(kokoro_voice_id)).starts_with("en"))
        text = mm_kokoro::spoken_english(text);
      Job job{handle.id, params.deadline_ns, params.format,
              (streaming_ || sentence_streaming_) && params.output == MM_OUTPUT_STREAM,
              Request(nullptr, audiocpp_request_free)};
      job.watermark = watermark_ && params.marking != MM_MARKING_NONE;
      // A batch answers when its longest text is done, so only texts up to about 20 s of speech join one. A speed
      // below 1 stretches them; duration_sec (below) sets the length whatever the text.
      job.batchable = !job.streaming && text.size() <= 300 * (speed ? std::min<double>(params.speed, 1) : 1);
      if (job.watermark && job.streaming && !sentence_streaming_) return unsupported("watermarked streaming");
#if defined(MM_GGML_TTS_SPEECH_CPP)
      if (speech_model_) {
        const auto controls = object(params.control_json ? params.control_json : "{}");
        if (controls.get("instruct"))
          return Status::Error(MM_ERR_UNSUPPORTED,
                               "instructions are unavailable with speech.cpp. "
                               "Omit the field or use the native Qwen3-TTS runtime",
                               "instructions");
        if (params.output == MM_OUTPUT_STREAM) return unsupported("streaming speech.cpp WAV");
        if (!sampling.empty()) return unsupported("speech.cpp sampler");
        if (!controls.obj.empty()) return unsupported("speech.cpp synthesis controls");
        speech_request* raw = nullptr;
        check_speech(speech_request_new(speech_model_.get(), &raw));
        job.speech.reset(raw);
        check_speech(speech_request_set_text(raw, text.c_str()));
        check_speech(speech_request_set_string(raw, SPEECH_OPT_VOICE, speakers[voice - 1].data()));
        if (params.language && *params.language)
          check_speech(speech_request_set_string(raw, SPEECH_OPT_LANGUAGE, params.language));
        if (params.flags & MM_REQ_SEED) {
          if (params.seed >= (uint64_t{1} << 53))
            return Status::Error(MM_ERR_INVALID_REQUEST, "seed exceeds the speech.cpp range", "seed");
          check_speech(speech_request_set_int(raw, SPEECH_OPT_SEED, static_cast<int64_t>(params.seed)));
        }
      } else
#endif
      {
        job.request.reset(audiocpp_request_create());
        if (!job.request) throw std::bad_alloc();
        auto& request = job.request;
        if (request_options_.contains("language")) {
          check(audiocpp_request_set_text(request.get(), text.c_str(), params.language));
        } else {
          if (params.language && *params.language && !clone_) return refuse("language");
          check(audiocpp_request_set_text(request.get(), text.c_str(), nullptr));
        }
        if (family_.custom_voices)
          check(audiocpp_request_set_option(request.get(), "voice_id", speakers[voice - 1].data()));
        if (!kokoro_voice_id.empty())
          check(audiocpp_request_set_voice_id(request.get(), kokoro_voice_id.c_str()));
        else if (family_.default_voice && reference_.empty())
          check(audiocpp_request_set_voice_id(request.get(), presets()[voice - 1].data()));
        if (speed) check(audiocpp_request_set_option(request.get(), "speed", std::to_string(params.speed).c_str()));
        for (const auto& [option, value] : sampling) {
          check(audiocpp_request_set_option(request.get(), option, value.c_str()));
          job.fields.emplace_back(option);
        }
        if (clone_) {
          // The SDK takes 32 bits and reads 0 as one fixed seed, so an unseeded request draws its own.
          job.seed = params.flags & MM_REQ_SEED ? static_cast<uint32_t>(params.seed) : std::random_device{}() | 1u;
          check(audiocpp_request_set_option(request.get(), "seed", std::to_string(job.seed).c_str()));
          if (job.streaming) job.text = text;
        } else if ((params.flags & MM_REQ_SEED) && request_options_.contains("seed"))
          check(audiocpp_request_set_option(request.get(), "seed", std::to_string(params.seed).c_str()));
        else if (params.flags & MM_REQ_SEED)
          return refuse("seed");
        if (job.streaming && breeze_)
          check(audiocpp_request_set_option(request.get(), "stream_frames_per_event", "5"));  // a client control below overrides it
        if (breeze_) {
          const auto set_number = [&](const char* key, double value) {
            if (!std::isfinite(value)) throw std::invalid_argument(std::string(key) + " must be finite");
            char number[40];
            std::snprintf(number, sizeof(number), "%.9g", value);
            check(audiocpp_request_set_option(request.get(), key, number));
            job.fields.emplace_back(key);
          };
          const auto& sampler = params.sampler;
          if (sampler.present & MM_SAMPLER_HAS_TEMPERATURE) set_number("temperature", sampler.temperature);
          if (sampler.present & MM_SAMPLER_HAS_TOP_P) set_number("top_p", sampler.top_p);
          if (sampler.present & MM_SAMPLER_HAS_TOP_K) set_number("top_k", static_cast<double>(sampler.top_k));
          if (sampler.present & MM_SAMPLER_HAS_MAX_NEW_TOKENS) set_number("max_tokens", static_cast<double>(sampler.max_new_tokens));
          if (sampler.present & MM_SAMPLER_HAS_CFG_SCALE) set_number("guidance_scale", sampler.cfg_scale);
        }
        const auto controls = object(params.control_json ? params.control_json : "{}");
        if (family_.custom_voices && controls.get("instruct") && !request_options_.contains("instruct"))
          return Status::Error(MM_ERR_UNSUPPORTED,
                               "instructions are unavailable for this runtime. "
                               "Omit the field or use the native Qwen3-TTS runtime",
                               "instructions");
        const auto* ref_audio = controls.get("reference_audio_b64");
        const auto* ref_text = controls.get("reference_text");
        const auto* embedding_only = controls.get("x_vector_only_mode");
        if (embedding_only && (!family_.needs_reference || !request_options_.contains("x_vector_only_mode")))
          return refuse("x_vector_only_mode");
        if (embedding_only && !embedding_only->is_bool())
          return Status::Error(MM_ERR_INVALID_REQUEST, "x_vector_only_mode must be a boolean", "x_vector_only_mode");
        const bool use_embedding = embedding_only && embedding_only->b;
        const auto* norm_loudness = controls.get("norm_loudness");
        if (norm_loudness && !clone_) return refuse("norm_loudness");
        if (norm_loudness && !norm_loudness->is_bool())
          return Status::Error(MM_ERR_INVALID_REQUEST, "norm_loudness must be a boolean", "norm_loudness");
        if (clone_ && ref_text) return refuse("reference_text");
        if (clone_ && ref_audio) {
          std::string wav, message;
          std::vector<float> pcm;
          int rate = 0;
          // tts_turbo.py needs more than 5 s of reference and normalizes its loudness before anything else.
          if (!ref_audio->is_string() || !vc::decode_reference_base64(ref_audio->str, wav) ||
              !vc::decode_wav(wav, &pcm, &rate, &message) || !message.empty() || rate < 8000 || rate > 192000 ||
              pcm.size() <= size_t(rate) * 5 || pcm.size() > size_t(rate) * 60 ||
              !std::all_of(pcm.begin(), pcm.end(), [](float value) { return std::isfinite(value); }))
            return Status::Error(MM_ERR_INVALID_REQUEST, "reference must be a PCM WAV longer than 5 and at most 60 seconds",
                                 "reference_audio_b64");
          if (!norm_loudness || norm_loudness->b) vc::ggml_tts::normalize_loudness(pcm, rate);
          check(audiocpp_request_set_voice_audio(request.get(), pcm.data(), pcm.size(), rate, 1));
          job.client_reference = true;
        } else if (ref_audio || ref_text) {
          if (!family_.needs_reference && !family_.optional_reference) return refuse("reference_audio_b64");
          if (!ref_audio || !ref_audio->is_string() ||
              (ref_text && (!ref_text->is_string() || ref_text->str.find('\0') != std::string::npos)) ||
              (!omni && !use_embedding && (!ref_text || ref_text->str.empty())))
            return Status::Error(MM_ERR_INVALID_REQUEST,
                                 family_.needs_reference
                                     ? "Qwen3-TTS Base requires a WAV reference and a transcript unless x_vector_only_mode is set"
                                     : "cloning requires a WAV reference with a valid transcript",
                                 "reference_audio_b64");
          std::string wav, message;
          std::vector<float> pcm;
          int rate = 0;
          if (!vc::decode_reference_base64(ref_audio->str, wav) || !vc::decode_wav(wav, &pcm, &rate, &message) ||
              !message.empty() || pcm.empty() || rate < 8000 || rate > 48000 || pcm.size() > size_t(rate) * 60 ||
              !std::all_of(pcm.begin(), pcm.end(), [](float value) { return std::isfinite(value); }))
            return Status::Error(MM_ERR_INVALID_REQUEST, "reference must be a valid PCM WAV of at most 60 seconds",
                                 "reference_audio_b64");
          std::string words = ref_text ? ref_text->str : "";
          if (kitten) {
            if (pcm.size() < size_t(rate) || pcm.size() > size_t(rate) * 30)
              return Status::Error(MM_ERR_INVALID_REQUEST, "reference must be a PCM WAV of 1 to 30 seconds", "reference_audio_b64");
            // The publisher strips the transcript: a line end after it would become part of the prompt.
            words.erase(words.find_last_not_of(" \t\r\n") + 1);
            words.erase(0, words.find_first_not_of(" \t\r\n"));
            if (words.empty())
              return Status::Error(MM_ERR_INVALID_REQUEST, "cloning requires the words spoken in the reference", "reference_text");
          }
          if (omni && reference_transcriber_ && (!ref_text || ref_text->str.empty())) {
            job.reference_to_transcribe = std::move(pcm);
            job.reference_rate = rate;
          } else {
            check(audiocpp_request_set_voice_audio(request.get(), pcm.data(), pcm.size(), rate, 1));
            if (ref_text) check(audiocpp_request_set_option(request.get(), "reference_text", words.c_str()));
          }
          job.client_reference = true;
        } else if (family_.needs_reference && reference_.empty()) {
          return Status::Error(MM_ERR_INVALID_REQUEST,
                               "Qwen3-TTS Base needs a configured or per-request reference",
                               "reference_audio_b64");
        }
        if (embedding_only)
          check(audiocpp_request_set_option(request.get(), "x_vector_only_mode", use_embedding ? "true" : "false"));
        for (const auto& field : controls.obj) {
          if (field.first == "reference_audio_b64" || field.first == "reference_text" ||
              field.first == "x_vector_only_mode" || field.first == "norm_loudness") continue;
          if (!request_options_.contains(field.first)) return refuse(field.first);
          if (const char* why = vc::ggml_tts::stream_control_error(field.first, field.second.is_number(), field.second.num))
            return Status::Error(MM_ERR_INVALID_REQUEST, why, field.first);
          if (kokoro() && field.first == "phonemes") {
            if (!field.second.is_array() || field.second.arr.empty())
              return Status::Error(MM_ERR_INVALID_REQUEST, "phonemes must contain at least one chunk", "phonemes");
            std::vector<const char*> chunks;
            chunks.reserve(field.second.arr.size());
            for (const auto& chunk : field.second.arr) {
              if (!chunk.is_string() || chunk.str.empty() || chunk.str.find('\0') != std::string::npos)
                return Status::Error(MM_ERR_INVALID_REQUEST, "phoneme chunks must be nonempty strings", "phonemes");
              chunks.push_back(chunk.str.c_str());
            }
            check(audiocpp_request_set_option_array(request.get(), "phonemes", chunks.data(), chunks.size()));
            continue;
          }
          std::string value;
          if (field.first == "instruct" && field.second.is_string()) {
            value = field.second.str;
          } else if (omni && field.first == "duration_sec" && field.second.is_number() &&
                     field.second.num > 0 && field.second.num <= 600) {
            value = std::to_string(field.second.num);
            job.batchable = false;  // up to 10 minutes of speech: no short request should wait for it
          } else if (field.first == "max_tokens") {  // never through to the Breeze branches below, which take any value
            if (!field.second.is_number() || !(field.second.num > 0 && field.second.num <= token_limit) ||
                field.second.num != std::floor(field.second.num))
              return token_error();
            value = std::to_string(static_cast<int>(field.second.num));
          } else if (((field.first == "max_pause_frames" && field.second.num <= 100000) ||
                      (field.first == "long_take_retries" && field.second.num <= 10)) && field.second.is_number() &&
                     field.second.num >= 0 && field.second.num == std::floor(field.second.num)) {
            value = std::to_string(static_cast<int>(field.second.num));
          } else if (kitten && field.first == "emotion" && field.second.is_bool()) {
            value = field.second.b ? "true" : "false";
          } else if (field.first == "text_chunk_mode" && std::string_view(family_.runtime_id) == "fish_drama3" &&
                     field.second.is_string() && (field.second.str == "sentence" || field.second.str == "tag_aware")) {
            value = field.second.str;
          } else if (breeze_ && vc::ggml_tts::is_text_control(field.first)) {
            if (!field.second.is_string())
              return Status::Error(MM_ERR_INVALID_REQUEST, field.first + " must be text", field.first);
            value = field.second.str;
          } else if (breeze_ && field.second.is_string() && vc::ggml_tts::is_number_text(field.second.str)) {
            value = field.second.str;
          } else if (breeze_ && field.second.is_number() && std::isfinite(field.second.num)) {
            char number[40];  // guidance_scale, temperature, top_p, top_k, text_chunk_size, stream_*
            std::snprintf(number, sizeof(number), "%.9g", field.second.num);
            value = number;
          } else {
            return Status::Error(MM_ERR_INVALID_REQUEST, vc::ggml_tts::control_error(field.first, breeze_), field.first);
          }
          check(audiocpp_request_set_option(request.get(), field.first.c_str(), value.c_str()));
          job.fields.push_back(field.first);
        }
      }
      std::lock_guard lock(mutex_);
      if (stopping_) return Status::Error(MM_ERR_NOT_READY, "model is unloading");
      queue_.push_back(std::move(job));
      ready_.notify_one();
      return Status::Ok();
    } catch (const std::exception& error) {
      return Status::Error(MM_ERR_INVALID_REQUEST, error.what());
    }
  }
  Status cancel(uint64_t id, int32_t reason) override {
    const int status = reason == MM_CANCEL_DEADLINE ? MM_ERR_DEADLINE_EXCEEDED : MM_ERR_CANCELLED;
    std::lock_guard lock(mutex_);
    for (auto& worker : workers_)
      for (auto& job : worker.running) if (job.id == id) cancel_job(job, status);
    for (auto& job : queue_) if (job.id == id) job.cancellation = status;
    return Status::Ok();
  }
  void shutdown() override {
    {
      std::lock_guard lock(mutex_);
      stopping_ = true;
      for (auto& worker : workers_)
        for (auto& job : worker.running) cancel_job(job, MM_ERR_CANCELLED);
      for (auto& job : queue_) job.cancellation = MM_ERR_CANCELLED;
    }
    ready_.notify_all();
    for (auto& worker : workers_)
      if (worker.thread.joinable()) worker.thread.join();
  }

 private:
  // The named voices of the family, in the order of their ids.
  std::span<const std::string_view> presets() const {
    if (family_.custom_voices) return speakers;
    if (std::string_view(family_.runtime_id) == "kitten_tts2") return kitten_voices;
    return {};
  }
  static constexpr size_t kMaxBlends = 256;  // blended voices one loaded model keeps (capacity reserved at load)
  bool kokoro() const { return std::string_view(family_.runtime_id) == "kokoro_tts"; }
  static const char* kokoro_language(const std::string& voice) {
    for (const auto& [prefix, label] : kKokoroLanguages)
      if (!voice.empty() && voice.front() == prefix) return label;
    return "";
  }
  // A pack voice, or a blend "af_heart+af_bella" / "af_heart(1)+jf_alpha(0.5)" of pack voices (the SDK mixes it;
  // the first voice picks the language). Blends are kept so later requests reuse the id.
  Status kokoro_voice(const std::string& name, uint64_t* id) {
    std::lock_guard lock(voices_mutex_);
    const std::string wanted = name.empty() || lower(name) == "default" ? std::string(family_.default_voice) : name;
    if (auto it = std::find(voices_.begin(), voices_.end(), wanted); it != voices_.end()) {
      *id = uint64_t(it - voices_.begin()) + 1;
      return Status::Ok();
    }
    size_t start = 0;
    bool any = false;
    while (start <= wanted.size() && wanted.find('+') != std::string::npos) {
      const size_t end = std::min(wanted.find('+', start), wanted.size());
      std::string part = wanted.substr(start, end - start);
      if (const size_t paren = part.find('('); paren != std::string::npos) {
        char* stop = nullptr;
        const double weight = std::strtod(part.c_str() + paren + 1, &stop);
        if (part.back() != ')' || stop != part.c_str() + part.size() - 1 || !(weight > 0) || !std::isfinite(weight))
          return Status::Error(MM_ERR_INVALID_VOICE, "invalid voice blend weight", "voice");
        part.resize(paren);
      }
      if (std::find(voices_.begin(), voices_.end(), part) == voices_.end())
        return Status::Error(MM_ERR_INVALID_VOICE, "unknown voice in blend: " + part, "voice");
      any = true;
      start = end + 1;
    }
    if (!any) return Status::Error(MM_ERR_INVALID_VOICE, "unknown voice", "voice");
    if (voices_.size() == voices_.capacity()) return Status::Error(MM_ERR_INVALID_VOICE, "too many voice blends", "voice");
    voices_.push_back(wanted);
    *id = voices_.size();
    return Status::Ok();
  }
  void cancel_job(Job& job, int status) {
    job.cancellation = status;
    if (!job.reference_to_transcribe.empty())
      reference_transcriber_->cancel(job.id, status == MM_ERR_DEADLINE_EXCEEDED ? MM_CANCEL_DEADLINE : MM_CANCEL_REQUEST);
#if defined(MM_GGML_TTS_SPEECH_CPP)
    if (job.speech) speech_request_cancel(job.speech.get());
#endif
  }
  void load_reference(const vc::json::Value& options) {
    const auto path = options.string_or("reference_pcm", "");
    if (path.empty()) return;
    if (family_.custom_voices) throw std::invalid_argument("CustomVoice uses built-in speakers");
    double rate = options.number_or("reference_sample_rate", 24000);
    if (rate < 8000 || rate > 48000 || rate != std::floor(rate))
      throw std::invalid_argument("invalid reference sample rate");
    reference_rate_ = static_cast<int>(rate);
    reference_text_ = options.string_or("reference_text", "");
    if (family_.needs_reference && reference_text_.empty())
      throw std::invalid_argument("reference_text is required for Qwen3-TTS Base");
    const auto bytes = fs::file_size(path);
    if (!bytes || bytes % sizeof(float) || bytes > sizeof(float) * 60 * reference_rate_)
      throw std::invalid_argument("reference_pcm must be mono float32 PCM of at most 60 seconds");
    reference_.resize(bytes / sizeof(float));
    if (!std::ifstream(path, std::ios::binary).read(reinterpret_cast<char*>(reference_.data()), bytes))
      throw std::invalid_argument("could not read reference_pcm");
    for (float sample : reference_) if (!std::isfinite(sample)) throw std::invalid_argument("nonfinite reference PCM");
  }
  Status attach_reference(const Job& job) {
    if (!job.reference_to_transcribe.empty()) {
      std::vector<float> resampled;
      const auto* asr_audio = &job.reference_to_transcribe;
      if (job.reference_rate != kReferenceAsrRate) {
        resampled = vc::resample(job.reference_to_transcribe, job.reference_rate, kReferenceAsrRate);
        asr_audio = &resampled;
      }
      {
        std::lock_guard lock(mutex_);
        if (job.cancellation) return Status::Error(job.cancellation, "synthesis cancelled");
        const auto status = reference_transcriber_->start(job.id, *asr_audio, job.deadline);
        if (!status.ok()) return status;
      }
      std::string transcript;
      const auto status = reference_transcriber_->finish(job.id, &transcript);
      if (!status.ok()) return status;
      check(audiocpp_request_set_voice_audio(job.request.get(), job.reference_to_transcribe.data(),
                                            job.reference_to_transcribe.size(), job.reference_rate, 1));
      check(audiocpp_request_set_option(job.request.get(), "reference_text", transcript.c_str()));
    }
    // The SDK copies reference PCM into the request. Attach it only when the
    // worker starts, so queued requests share the model's immutable reference.
    if (!job.client_reference && !reference_.empty()) {
      check(audiocpp_request_set_voice_audio(job.request.get(), reference_.data(), reference_.size(), reference_rate_, 1));
      if (!reference_text_.empty())
        check(audiocpp_request_set_option(job.request.get(), "reference_text", reference_text_.c_str()));
    }
    return Status::Ok();
  }
  static Status refuse(const std::string& field) {
    return Status::Error(MM_ERR_UNSUPPORTED, field + " is not supported by this model: leave it out", field);
  }
  static Status failure(const Job& job, const std::exception& error) {
    const auto field = vc::ggml_tts::refused_field(error.what(), job.fields);
    if (field.empty()) return Status::Error(MM_ERR_SPEECH_GENERATION_FAILED, error.what());
    return Status::Error(MM_ERR_INVALID_REQUEST, error.what(), field);
  }
  vc::EventRecord synthesize(const Job& job, Worker& worker, size_t offset = 0, int index = 0, int final = 1) {
#if defined(MM_GGML_TTS_SPEECH_CPP)
    if (job.speech) {
      struct Output {
        std::vector<float> pcm;
        std::exception_ptr error;
        size_t limit;
      } output{{}, {}, static_cast<size_t>(rate_) * kMaxAudioSeconds};
      const auto capture = [](const float* pcm, size_t samples, void* opaque) noexcept -> int {
        auto& out = *static_cast<Output*>(opaque);
        try {
          if (samples > out.limit - out.pcm.size()) throw std::runtime_error("speech.cpp output exceeds 6 hours");
          out.pcm.insert(out.pcm.end(), pcm, pcm + samples);
          return 0;
        } catch (...) {
          out.error = std::current_exception();
          return 1;
        }
      };
      const auto status = speech_synthesize(job.speech.get(), capture, &output);
      if (output.error) std::rethrow_exception(output.error);
      check_speech(status);
      return encode_audio(job, output.pcm.data(), output.pcm.size(), rate_, 1, 0, 0, 1);
    }
#endif
    audiocpp_result* output = nullptr;
    check(audiocpp_session_run(worker.offline.get(), job.request.get(), &output));
    Result result(output, audiocpp_result_free);
    return result_audio(job, result.get(), offset, index, final);
  }
#if defined(AUDIOCPP_HAS_RUN_BATCH)
  // False when the batch as a whole failed (one bad request, or no memory for it): each job then runs alone.
  bool synthesize_batch(Worker& worker, const std::vector<size_t>& ready, std::vector<vc::EventRecord>& audio,
                        std::vector<Status>& status) {
    std::vector<const audiocpp_request*> requests;
    for (const auto i : ready) requests.push_back(worker.running[i].request.get());
    std::vector<audiocpp_result*> outputs(ready.size(), nullptr);
    std::vector<Result> results;
    results.reserve(ready.size());
    if (audiocpp_session_run_batch(worker.offline.get(), requests.data(), requests.size(), outputs.data()) != AUDIOCPP_OK)
      return false;
    for (auto* output : outputs) results.emplace_back(output, audiocpp_result_free);
    for (size_t k = 0; k < ready.size(); ++k) {
      try { audio[ready[k]] = result_audio(worker.running[ready[k]], results[k].get(), 0, 0, 1); }
      catch (const std::exception& error) { status[ready[k]] = failure(worker.running[ready[k]], error); }
    }
    return true;
  }
#endif
  vc::EventRecord result_audio(const Job& job, const audiocpp_result* result, size_t offset, int index, int final) {
    const float* wave = nullptr;
    size_t frames = 0;
    int rate = 0, channels = 0;
    check(audiocpp_result_audio(result, &wave, &frames, &rate, &channels));
    if (job.watermark && wave && channels == 1) {
      std::vector<float> marked;
      perth_.apply(std::vector<float>(wave, wave + frames), &marked, threads_);
      return encode_audio(job, marked.data(), marked.size(), rate, channels, offset, index, final);
    }
    return encode_audio(job, wave, frames, rate, channels, offset, index, final);
  }
  vc::EventRecord encode_audio(const Job& job, const float* wave, size_t frames, int rate, int channels,
                               size_t offset, int index, int final) const {
    if (!wave || !frames || frames > static_cast<size_t>(rate_) * kMaxAudioSeconds - offset || channels != 1 || rate != rate_)
      throw std::runtime_error("unexpected waveform size, channel count or sample rate");

    vc::EventRecord audio;
    audio.kind = MM_EVENT_AUDIO;
    audio.sample_rate = rate;
    audio.samples = static_cast<int32_t>(frames);
    audio.sample_begin = offset;
    audio.is_final = final;
    audio.chunk_index = index;
    const int stride = job.format == MM_FORMAT_F32 ? 4 : 2;
    audio.data.resize(frames * stride);
    for (size_t frame = 0; frame < frames; ++frame) {
      const float sample = wave[frame];
      if (!std::isfinite(sample)) throw std::runtime_error("nonfinite audio sample");
      uint32_t bits;
      if (stride == 4) {
        std::memcpy(&bits, &sample, sizeof(bits));
      } else {
        const auto pcm = std::lround(std::clamp(sample, -1.0f, 1.0f) * 32768);
        bits = static_cast<uint16_t>(std::clamp(pcm, -32768L, 32767L));
      }
      for (int b = 0; b < stride; ++b) audio.data[frame * stride + b] = static_cast<uint8_t>(bits >> (8 * b));
    }
    return audio;
  }
  static bool expired(const Job& job) {
    return job.deadline > 0 && vc::monotonic_ns() >= job.deadline;
  }
  // Cloned speech streams one watermarked sentence at a time; the SDK keeps the reference's conditioning between runs.
  void synthesize_sentences(const Job& job, Worker& worker) {
    const auto parts = vc::ggml_tts::sentences(job.text);
    size_t offset = 0;
    for (size_t i = 0; i < parts.size(); ++i) {
      {
        std::lock_guard lock(mutex_);
        if (job.cancellation || expired(job)) return;
      }
      check(audiocpp_request_set_text(job.request.get(), std::string(parts[i]).c_str(), nullptr));
      check(audiocpp_request_set_option(job.request.get(), "seed",
                                        std::to_string(static_cast<uint32_t>(job.seed + i)).c_str()));
      auto audio = synthesize(job, worker, offset, static_cast<int>(i), i + 1 == parts.size());
      offset += audio.samples;
      sink_->publish(job.id, std::move(audio));
    }
  }
#if defined(MM_GGML_TTS_STREAMING)
  void synthesize_stream(const Job& job, Worker& worker) {
    if (!breeze_ && !worker.streaming) {
      const std::unique_ptr<audiocpp_options, decltype(&audiocpp_options_free)>
          options(audiocpp_options_create(), audiocpp_options_free);
      if (!options) throw std::bad_alloc();
      const auto runtime = std::string_view(family_.runtime_id);
      if (runtime == "qwen3_tts") check(audiocpp_options_set(options.get(), "qwen3_tts.stream_decoder", "stateful"));
      const auto* configured = runtime == "fish_drama3" ? drama_session_options_.get() : options.get();
      audiocpp_session* session = nullptr;
      check(audiocpp_session_create(model_.get(), "tts", "streaming", &device_, configured, &session));
      worker.streaming.reset(session);
    }
    struct StreamState {
      Instance& instance;
      const Job& job;
      size_t offset = 0;
      int index = 0;
      std::exception_ptr error;
    } state{*this, job, 0, 0, {}};
    const auto publish = [](void* context, const float* wave, size_t frames, int rate, int channels,
                            int final) noexcept -> int {
      auto& state = *static_cast<StreamState*>(context);
      try {
        {
          const std::lock_guard lock(state.instance.mutex_);
          if (state.job.cancellation || expired(state.job)) return 1;
        }
        auto audio = state.instance.encode_audio(state.job, wave, frames, rate, channels,
                                                  state.offset, state.index, final);
        state.instance.sink_->publish(state.job.id, std::move(audio));
        state.offset += frames;
        ++state.index;
        return 0;
      } catch (...) {
        state.error = std::current_exception();
        return 1;
      }
    };
    auto* session = breeze_ ? worker.offline.get() : worker.streaming.get();
    const auto status = audiocpp_stream_run_audio(session, job.request.get(), publish, &state);
    if (state.error) std::rethrow_exception(state.error);
    check(status);
    if (state.offset == 0) throw std::runtime_error("streaming synthesis produced no audio chunks");
  }
#endif
  void work(Worker& worker) {
    auto& jobs = worker.running;
    while (true) {
      std::unique_lock lock(mutex_);
      ready_.wait(lock, [this] { return stopping_ || !queue_.empty(); });
      if (queue_.empty()) return;
      // Short requests waiting behind a short one are spoken with it, in arrival order. A batch answers when all of
      // it is done, so it takes as many as this card speaks in about kBatchSeconds.
      const size_t room = std::clamp<size_t>(static_cast<size_t>(kBatchSeconds / seconds_per_job_), 1, batch_);
      do {
        jobs.push_back(std::move(queue_.front()));
        queue_.pop_front();
      } while (jobs.size() < room && jobs.front().batchable && !queue_.empty() && queue_.front().batchable);
      std::vector<int> cancelled;
      for (const auto& job : jobs) cancelled.push_back(job.cancellation);
      lock.unlock();

      std::vector<Status> status(jobs.size());
      std::vector<vc::EventRecord> audio(jobs.size());
      std::vector<size_t> ready;
      for (size_t i = 0; i < jobs.size(); ++i) {
        if (cancelled[i] || expired(jobs[i])) continue;
        try {
          status[i] = attach_reference(jobs[i]);
          if (status[i].ok()) ready.push_back(i);
        }
        catch (const std::exception& error) { status[i] = failure(jobs[i], error); }
      }
      const auto started = std::chrono::steady_clock::now();
      bool spoken = false;
#if defined(AUDIOCPP_HAS_RUN_BATCH)
      if (ready.size() > 1) spoken = synthesize_batch(worker, ready, audio, status);
#endif
      if (!spoken) {
        for (const auto i : ready) {
          Job& job = jobs[i];
          try {
            if (job.streaming && sentence_streaming_) synthesize_sentences(job, worker);
#if defined(MM_GGML_TTS_STREAMING)
            else if (job.streaming) synthesize_stream(job, worker);
#endif
            else audio[i] = synthesize(job, worker);
          }
          catch (const std::exception& error) { status[i] = failure(job, error); }
        }
      }
      const double seconds = std::chrono::duration<double>(std::chrono::steady_clock::now() - started).count();
      lock.lock();
      // A failure returns early and says nothing about how fast the card is.
      if (!ready.empty() && jobs.front().batchable &&
          std::all_of(ready.begin(), ready.end(), [&](size_t i) { return status[i].ok(); }))
        seconds_per_job_ = (seconds_per_job_ + seconds / ready.size()) / 2;
      for (size_t i = 0; i < jobs.size(); ++i) cancelled[i] = jobs[i].cancellation;
      const auto finished = std::move(jobs);
      jobs.clear();
      lock.unlock();

      for (size_t i = 0; i < finished.size(); ++i) {
        const Job& job = finished[i];
        if (cancelled[i]) status[i] = Status::Error(cancelled[i], "synthesis cancelled");
        else if (expired(job)) status[i] = Status::Error(MM_ERR_DEADLINE_EXCEEDED, "synthesis deadline exceeded");
        if (status[i].ok() && !job.streaming) sink_->publish(job.id, std::move(audio[i]));
        vc::EventRecord done;
        done.kind = MM_EVENT_DONE;
        done.status = status[i].code;
        if (!status[i].ok()) {
          done.has_error = true;
          vc::fill_error(status[i], &done.error);
        }
        sink_->publish(job.id, std::move(done));
      }
    }
  }

  vc::EventSink* sink_;
  const Family& family_;
  int rate_;
  bool streaming_ = false;
  bool clone_ = false;               // Chatterbox Turbo with the clone encoders
  bool sentence_streaming_ = false;  // streams by running one sentence at a time
  bool watermark_ = false;
  int threads_ = 2;
  static constexpr double kBatchSeconds = 1.0;  // a short answer plays for about 2 s: one batch ahead and our own
  size_t batch_ = 1;  // most requests one worker speaks together
  double seconds_per_job_ = 0.5;  // of the recent short requests; guarded by mutex_
  vc::ggml_tts::Perth perth_;
  bool breeze_ = false;
  audiocpp_backend_config device_{};
  Registry registry_;
  Model model_;
  std::unique_ptr<audiocpp_options, decltype(&audiocpp_options_free)>
      drama_session_options_{nullptr, audiocpp_options_free};
  std::vector<Worker> workers_;
#if defined(MM_GGML_TTS_SPEECH_CPP)
  SpeechModel speech_model_{nullptr, speech_model_free};
#endif
  std::unordered_set<std::string> request_options_;
  std::vector<std::string> voices_;  // Kokoro: pack voice ids, then blends
  std::mutex voices_mutex_;
  std::vector<float> reference_;
  int reference_rate_ = 24000;
  std::string reference_text_;
  std::unique_ptr<ReferenceTranscriber> reference_transcriber_;
  std::mutex mutex_;
  std::condition_variable ready_;
  std::deque<Job> queue_;
  bool stopping_ = false;
};

class Plugin final : public vc::ModelPlugin {
 public:
  explicit Plugin(const Family& family) : family_(family) {}
  const char* name() const override { return family_.id; }
  int32_t task() const override { return MM_TASK_TTS; }
  uint32_t caps() const override { return MM_CAP_TTS; }
  bool supports_metal() const override {
    const std::string_view family = family_.runtime_id;
    return family == "kitten_tts2" || family == "qwen3_tts" || family == "omnivoice" ||
           family == "breeze_tts" || family == "fish_drama3" || family == "chatterbox_turbo" ||
           family == "kokoro_tts";
  }
  Status load(const vc::LoadContext& ctx, std::unique_ptr<vc::ModelInstance>* out) override {
    if (!ctx.desc->pack || !*ctx.desc->pack) return Status::Error(MM_ERR_INVALID_ARGUMENT, "model pack is required");
    try { *out = std::make_unique<Instance>(ctx, family_); }
    catch (const std::exception& error) { return Status::Error(MM_ERR_INTEGRITY, error.what(), "pack"); }
    return Status::Ok();
  }

 private:
  const Family& family_;
};
}  // namespace

MM_DECLARE_PLUGINS(ggml_tts) {
  static Plugin plugins[]{Plugin(families[0]), Plugin(families[1]), Plugin(families[2]),
                          Plugin(families[3]), Plugin(families[4]), Plugin(families[5]),
                          Plugin(families[6]), Plugin(families[7])};
  for (auto& plugin : plugins) registry.add(&plugin);
}

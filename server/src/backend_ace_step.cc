// ACE-Step 1.5 turbo behind POST /v1/audio/music: the publisher's GenerationParams as settings, a 48 kHz stereo WAV back.
#include "ace_step.h"
#include "buffered_media_queue.h"
#include "image_backend.h"
#include "util.h"

#include <algorithm>
#include <atomic>
#include <cmath>
#include <fstream>
#include <random>
#include <regex>
#include <stdexcept>

namespace vc {
namespace {

Error invalid(std::string field, std::string detail) {
  return Error::make(MM_ERR_INVALID_REQUEST, 400, "invalid_music_request", std::move(detail), std::move(field));
}

// The publisher's parameter names and defaults for the turbo checkpoint; null: the planner decides, or unused.
json ace_step_defaults() {
  return {{"lyrics", ""}, {"vocal_language", "unknown"}, {"bpm", nullptr}, {"keyscale", ""}, {"timesignature", ""},
          {"duration", nullptr}, {"steps", 8}, {"shift", 3.0}, {"timesteps", nullptr}, {"sampler_mode", "euler"},
          {"infer_method", "ode"}, {"dcw_enabled", true}, {"dcw_mode", "double"}, {"dcw_scaler", 0.05},
          {"dcw_high_scaler", 0.02}, {"velocity_norm_threshold", 0.0}, {"velocity_ema_factor", 0.0}, {"latent_shift", 0.0},
          {"latent_rescale", 1.0}, {"thinking", true}, {"use_cot_metas", true}, {"use_cot_caption", true},
          {"use_cot_language", true}, {"use_constrained_decoding", true}, {"lm_temperature", 0.85}, {"lm_cfg_scale", 2.0},
          {"lm_top_k", 0}, {"lm_top_p", 0.9}, {"lm_repetition_penalty", 1.0}, {"lm_negative_prompt", "NO USER INPUT"},
          {"audio_codes", nullptr}, {"enable_normalization", true}, {"normalization_db", -1.0}, {"fade_in_duration", 0.0},
          {"fade_out_duration", 0.0}, {"seed", 42}};
}

// Audio codes as a list, or as the publisher writes them: <|audio_code_N|>...
std::vector<int> codes_of(const json& value) {
  std::vector<int> codes;
  if (value.is_string()) {
    const auto& text = value.get_ref<const std::string&>();
    static const std::regex code("<\\|audio_code_([0-9]{1,5})\\|>");
    for (std::sregex_iterator it(text.begin(), text.end(), code), end; it != end && codes.size() <= 3000; ++it)
      codes.push_back(std::stoi((*it)[1]));
  } else if (value.is_array() && value.size() <= 3000) {
    for (const auto& item : value) {
      if (!item.is_number_integer()) return {};
      codes.push_back(int(std::clamp<int64_t>(item.get<int64_t>(), -1, 64000)));
    }
  }
  if (codes.size() > 3000 || std::any_of(codes.begin(), codes.end(), [](int c) { return c < 0 || c >= 64000; })) return {};
  return codes;
}

Error validate(const json& settings) {
  struct Number {
    const char* name;
    double low, high;
    bool integer;
  };
  static const Number numbers[] = {
      {"bpm", 30, 300, true}, {"duration", 10, 600, false}, {"steps", 1, 20, true}, {"shift", 0.01, 20, false},
      {"dcw_scaler", 0, 10, false}, {"dcw_high_scaler", 0, 10, false}, {"velocity_norm_threshold", 0, 1000, false},
      {"velocity_ema_factor", 0, 1, false}, {"latent_shift", -10, 10, false}, {"latent_rescale", 0.01, 10, false},
      {"lm_temperature", 0, 2, false}, {"lm_cfg_scale", 0, 20, false}, {"lm_top_k", 0, 1000000, true},
      {"lm_top_p", 0, 1, false}, {"lm_repetition_penalty", 0.01, 10, false}, {"normalization_db", -60, 0, false},
      {"fade_in_duration", 0, 600, false}, {"fade_out_duration", 0, 600, false}};
  for (const auto& n : numbers) {
    const auto& value = settings.at(n.name);
    if (value.is_null() && (std::string_view(n.name) == "bpm" || std::string_view(n.name) == "duration")) continue;
    if (!(n.integer ? value.is_number_integer() : value.is_number()) || !(value.get<double>() >= n.low && value.get<double>() <= n.high))
      return invalid(n.name, std::string("expected ") + (n.integer ? "an integer" : "a number") + " from " +
                                 json(n.low).dump() + " to " + json(n.high).dump());
  }
  if (!settings.at("seed").is_number_integer()) return invalid("seed", "expected an integer");
  for (const char* name : {"dcw_enabled", "thinking", "use_cot_metas", "use_cot_caption", "use_cot_language",
                           "use_constrained_decoding", "enable_normalization"})
    if (!settings.at(name).is_boolean()) return invalid(name, "expected true or false");
  for (const char* name : {"lyrics", "vocal_language", "keyscale", "timesignature", "lm_negative_prompt"}) {
    const auto& value = settings.at(name);
    if (!value.is_string() || value.get_ref<const std::string&>().find('\0') != std::string::npos)
      return invalid(name, "expected text");
  }
  const auto one_of = [&](const char* name, std::initializer_list<const char*> choices) {
    return std::any_of(choices.begin(), choices.end(), [&](const char* c) { return settings.at(name) == c; });
  };
  if (!one_of("sampler_mode", {"euler", "heun"})) return invalid("sampler_mode", "use euler or heun");
  if (!one_of("infer_method", {"ode", "sde"})) return invalid("infer_method", "use ode or sde");
  if (!one_of("dcw_mode", {"low", "high", "double", "pix"})) return invalid("dcw_mode", "use low, high, double or pix");
  if (const auto& t = settings.at("timesteps"); !t.is_null() &&
      !(t.is_array() && !t.empty() && t.size() <= 64 && std::all_of(t.begin(), t.end(), [](const json& v) {
          return v.is_number() && v.get<double>() >= 0 && v.get<double>() <= 1;
        })))
    return invalid("timesteps", "expected 1 to 64 numbers from 0 to 1");
  if (const auto& codes = settings.at("audio_codes"); !codes.is_null() && codes_of(codes).empty())
    return invalid("audio_codes", "expected 1 to 3000 codes from 0 to 63999");
  return {};
}

std::string wav(const std::vector<float>& samples) {
  std::string out = wav_header(48000, uint32_t(samples.size() * 2), 2);
  out.reserve(out.size() + samples.size() * 2);
  for (float value : samples) {
    const auto level = int16_t(std::lround(std::clamp(value, -1.0f, 1.0f) * 32767.0f));
    out += char(uint16_t(level) & 0xff);
    out += char(uint16_t(level) >> 8);
  }
  return out;
}

class AceStepBackend final : public Backend {
 public:
  AceStepBackend(const std::string& name, const json& config)
      : name_(name), identity_(config.value("identity", json::object())), options_(config.value("options", json::object())),
        device_(options_.value("device", "CUDA0")), backend_(open_device(device_, options_.value("threads", 6), "ACE-Step")),
        runtime_(config.at("assets").at("transformer").get<std::string>(), config.at("assets").at("lm").get<std::string>(),
                 config.at("assets").at("text_encoder").get<std::string>(), config.at("assets").at("vae").get<std::string>(),
                 backend_.get()),
        queue_([this] { cancelled_.store(true); }) {
    defaults_.update(config.value("defaults", json::object()));
    if (auto error = validate(defaults_)) throw std::invalid_argument(error.message);
    queue_.start();
  }

  ~AceStepBackend() override { shutdown(); }
  std::string kind() const override { return "music"; }
  json info() const override { return {{"backend", "ace-step"}, {"task", "music"}, {"device", device_}}; }
  json stats() override { return json::object(); }

  Error start_media(MediaParams&& request, std::shared_ptr<Sink> sink, uint64_t* handle) override {
    auto settings = defaults_;
    for (const auto& [key, value] : request.settings.items()) {
      if (identity_.contains(key)) {
        if (identity_.at(key) != value) return invalid(key, "requested identity differs from the loaded pack");
      } else if (settings.contains(key)) {
        settings[key] = value;
      } else {
        return invalid(key, "ACE-Step does not accept this setting");
      }
    }
    if (auto error = validate(settings)) return error;
    if (settings.at("seed").get<int64_t>() < 0) settings["seed"] = int64_t(std::random_device{}());
    return queue_.submit(request.deadline_ns, std::move(sink),
                         [this, prompt = std::move(request.prompt), settings = std::move(settings)] {
                           return generate(prompt, settings);
                         }, handle);
  }

  void cancel(uint64_t handle, int reason) override { queue_.cancel(handle, reason); }
  void shutdown() override { queue_.stop(); }

 private:
  json generate(const std::string& prompt, const json& s) {
    cancelled_.store(false);
    queue_.interrupt_if_cancelled();
    media::AceStepRequest r;
    r.caption = prompt;
    r.lyrics = s.at("lyrics");
    r.vocal_language = s.at("vocal_language");
    r.bpm = s.at("bpm").is_null() ? 0 : s.at("bpm").get<int>();
    r.keyscale = s.at("keyscale");
    r.timesignature = s.at("timesignature");
    r.duration = s.at("duration").is_null() ? 0 : s.at("duration").get<double>();
    r.steps = s.at("steps");
    r.shift = s.at("shift");
    if (!s.at("timesteps").is_null()) r.timesteps = s.at("timesteps").get<std::vector<float>>();
    r.sampler = s.at("sampler_mode");
    r.method = s.at("infer_method");
    r.dcw = s.at("dcw_enabled");
    r.dcw_mode = s.at("dcw_mode");
    r.dcw_scaler = s.at("dcw_scaler");
    r.dcw_high_scaler = s.at("dcw_high_scaler");
    r.velocity_norm_threshold = s.at("velocity_norm_threshold");
    r.velocity_ema_factor = s.at("velocity_ema_factor");
    r.latent_shift = s.at("latent_shift");
    r.latent_rescale = s.at("latent_rescale");
    r.thinking = s.at("thinking");
    r.use_cot_metas = s.at("use_cot_metas");
    r.use_cot_caption = s.at("use_cot_caption");
    r.use_cot_language = s.at("use_cot_language");
    r.constrained = s.at("use_constrained_decoding");
    r.lm_temperature = s.at("lm_temperature");
    r.lm_cfg_scale = s.at("lm_cfg_scale");
    r.lm_top_k = s.at("lm_top_k");
    r.lm_top_p = s.at("lm_top_p");
    r.lm_repetition_penalty = s.at("lm_repetition_penalty");
    r.lm_negative_prompt = s.at("lm_negative_prompt");
    if (!s.at("audio_codes").is_null()) r.audio_codes = codes_of(s.at("audio_codes"));
    r.normalize = s.at("enable_normalization");
    r.normalization_db = s.at("normalization_db");
    r.fade_in = s.at("fade_in_duration");
    r.fade_out = s.at("fade_out_duration");
    r.seed = s.at("seed").get<uint64_t>();
    // Comparisons with other engines start from the same latent: a raw FP32 [frames, 64] file.
    if (const auto path = options_.value("benchmark_noise", ""); !path.empty()) {
      std::ifstream input(path, std::ios::binary);
      for (float value; input.read(reinterpret_cast<char*>(&value), sizeof value);) r.noise.push_back(value);
    }
    const auto output = runtime_.generate(
        r,
        [this] {
          if (cancelled_.load()) throw std::runtime_error("ACE-Step generation cancelled");
        },
        [this](int done, int total) {
          if (total > 0) queue_.progress(done, total);
        });
    if (const auto path = options_.value("benchmark_latent", ""); !path.empty())
      std::ofstream(path, std::ios::binary)
          .write(reinterpret_cast<const char*>(output.latent.data()), std::streamsize(output.latent.size() * sizeof(float)));
    auto effective = identity_;
    effective.update(s);
    effective["model"] = name_;
    effective["caption"] = output.caption;
    effective["vocal_language"] = output.language;
    effective["keyscale"] = output.keyscale;
    effective["timesignature"] = output.timesignature;
    effective["bpm"] = output.bpm > 0 ? json(output.bpm) : json(nullptr);
    effective["duration"] = output.duration;
    effective["audio_codes"] = output.codes;
    return {{"audio_b64", base64(wav(output.samples))}, {"format", "wav"}, {"sample_rate", output.sample_rate},
            {"effective", std::move(effective)}, {"cache", json::array()}};
  }

  std::string name_;
  json identity_;
  json options_;
  std::string device_;
  json defaults_ = ace_step_defaults();
  Device backend_;
  media::AceStep runtime_;
  std::atomic<bool> cancelled_{false};
  BufferedMediaQueue queue_;
};

}  // namespace

std::unique_ptr<Backend> make_ace_step_backend(const std::string& name, const json& config, std::string* err) {
  try {
    return std::make_unique<AceStepBackend>(name, config);
  } catch (const std::exception& error) {
    *err = error.what();
    return nullptr;
  }
}

}  // namespace vc

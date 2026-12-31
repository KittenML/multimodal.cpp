#pragma once

// The OpenAI Realtime API, transcription sessions only. It turns the client's session settings and audio into those of
// a live transcription, and the events of that transcription into the Realtime API's events.

#include <algorithm>
#include <cstring>
#include <deque>
#include <string>
#include <string_view>
#include <vector>

#include "host.h"
#include "vc/audio.h"
#include "voice_detector.h"

namespace vc {

class Realtime {
 public:
  Realtime(std::string id, std::string url_model) : id_(std::move(id)), url_model_(std::move(url_model)) {}

  bool has_model() const { return !url_model_.empty() || !model_.empty(); }
  bool server_vad() const { return vad_; }

  // The settings of the live transcription. A model in the URL is the name the server knows it by.
  json config() const {
    json settings = {{"model", url_model_.empty() ? model_ : url_model_}, {"language", language_}, {"prompt", prompt_},
                     {"vad", vad_}, {"silence_ms", silence_ms_}};
    if (vad_ && threshold_) settings["vad_threshold"] = *threshold_;
    return settings;
  }

  json session() const {
    json transcription = nullptr, turns = nullptr;
    if (!model_.empty()) {
      transcription = {{"model", model_}};
      if (!language_.empty()) transcription["language"] = language_;
      if (!prompt_.empty()) transcription["prompt"] = prompt_;
    }
    if (vad_) {
      turns = {{"type", "server_vad"}, {"silence_duration_ms", silence_ms_}};
      if (threshold_) turns["threshold"] = *threshold_;
    }
    return {{"type", "transcription"}, {"object", "realtime.transcription_session"}, {"id", "sess_" + id_},
            {"audio", {{"input", {{"format", {{"type", "audio/pcm"}, {"rate", kRate}}},
                                  {"transcription", transcription}, {"turn_detection", turns}}}}}};
  }

  // Takes the `session` of a session.update. Omitted settings stay, except that a new turn_detection object resets its
  // omitted options to defaults. Nothing changes if one is wrong.
  // Other settings (noise_reduction, prefix_padding_ms, include, keywords, delay) have no effect.
  Error update(const json& session) {
    const auto wrong = [](const std::string& message, const std::string& param) {
      return Error::make(MM_ERR_INVALID_REQUEST, 400, "invalid_value", message, param);
    };
    const auto member = [](const json* from, const char* key) -> const json* {
      if (!from || !from->is_object()) return nullptr;
      const auto found = from->find(key);
      return found == from->end() ? nullptr : &*found;
    };
    if (!session.is_object()) return wrong("session.update needs a session object", "session");
    if (const json* type = member(&session, "type"); type && *type != "transcription")
      return wrong("this server has transcription sessions only: send session.type \"transcription\"", "session.type");
    const json* input = member(member(&session, "audio"), "input");

    if (const json* format = member(input, "format"); format && !format->is_null()) {
      const json *type = member(format, "type"), *rate = member(format, "rate");
      if (!format->is_object() || (type && *type != "audio/pcm") || (rate && *rate != kRate))
        return wrong("the audio must be {\"type\":\"audio/pcm\",\"rate\":24000}", "session.audio.input.format");
    }

    std::string model = model_, language = language_, prompt = prompt_;
    if (const json* transcription = member(input, "transcription"); transcription && !transcription->is_null()) {
      if (!transcription->is_object()) return wrong("transcription must be an object", "session.audio.input.transcription");
      for (auto [key, value] : {std::pair{"model", &model}, std::pair{"language", &language}, std::pair{"prompt", &prompt}}) {
        const json* given = member(transcription, key);
        if (!given) continue;
        if (!given->is_string()) return wrong(std::string(key) + " must be a string", "session.audio.input.transcription");
        *value = given->get<std::string>();
      }
      // gpt-transcribe clients name languages in a list. One is a hint; with more, the model finds the language.
      if (const json* list = member(transcription, "languages"); list && list->is_array() && !member(transcription, "language"))
        language = list->size() == 1 && (*list)[0].is_string() ? (*list)[0].get<std::string>() : std::string();
    }
    if (!model_.empty() && model != model_)
      return wrong("a session keeps its model: connect again to use another", "session.audio.input.transcription.model");

    bool vad = vad_;
    int silence_ms = silence_ms_;
    std::optional<double> threshold = threshold_;
    if (const json* turns = member(input, "turn_detection")) {
      vad = !turns->is_null();
      if (vad) {
        if (const json* type = member(turns, "type"); !turns->is_object() || (type && *type != "server_vad"))
          return wrong("turn_detection must be null or server_vad", "session.audio.input.turn_detection");
        const json* silence = member(turns, "silence_duration_ms");
        if (silence && (!silence->is_number_integer() || *silence < 200 || *silence > 5000))
          return wrong("silence_duration_ms must be a whole number from 200 to 5000",
                       "session.audio.input.turn_detection.silence_duration_ms");
        silence_ms = silence ? silence->get<int>() : kSilenceMs;
        const json* level = member(turns, "threshold");
        if (level && (!level->is_number() || !SpeechFinder::valid_threshold(level->get<double>())))
          return wrong("threshold must be a finite number from 0 to 1", "session.audio.input.turn_detection.threshold");
        threshold = level ? std::optional<double>(level->get<double>()) : std::nullopt;
      } else {
        threshold.reset();
      }
    }
    model_ = std::move(model), language_ = std::move(language), prompt_ = std::move(prompt);
    vad_ = vad, silence_ms_ = silence_ms, threshold_ = threshold;
    return {};
  }

  // Takes PCM16 mono at 24 kHz and gives the live transcription's float32 at 16 kHz. A sample needs the 16 that follow
  // it, so the last few wait for more audio, or for `last`.
  std::string resample(std::string_view pcm16, bool last = false) {
    for (size_t i = 0; i + 1 < pcm16.size(); i += 2)
      in_.push_back(float(int16_t(uint16_t(uint8_t(pcm16[i])) | uint16_t(uint8_t(pcm16[i + 1])) << 8)) / 32768.f);
    std::vector<float> out;
    for (;; ++next_) {
      const double x = double(next_) * 1.5 - double(dropped_);  // 24 kHz samples from the start of in_
      if (x + (last ? 0 : kResampleHalf) >= double(in_.size())) break;
      out.push_back(resample_at(in_, x, 16000. / kRate));
    }
    const long unused = long(double(next_) * 1.5) - long(dropped_) - kResampleHalf;
    if (unused > 0) {
      in_.erase(in_.begin(), in_.begin() + unused);
      dropped_ += size_t(unused);
    }
    if (last) in_.clear(), next_ = dropped_ = 0;
    samples_ += out.size();
    return std::string(reinterpret_cast<const char*>(out.data()), out.size() * sizeof(float));
  }

  json event(const char* type, json fields = json::object()) {
    fields["type"] = type;
    fields["event_id"] = "event_" + id_ + "_" + std::to_string(++events_);
    return fields;
  }

  // An error leaves the session open. `cause` is the event_id of the client's event, if it has one.
  json error(const Error& e, const std::string& cause = {}) {
    json body = e.to_json()["error"];
    if (!cause.empty()) body["event_id"] = cause;
    return event("error", {{"error", std::move(body)}});
  }

  // The client ends a turn itself (no turn detection).
  std::vector<json> commit() {
    std::vector<json> out;
    committed_ = true;
    if (vad_) return out;  // the detector says where the turns are
    if (turns_.empty()) turns_.push_back(new_item());
    commit_item(turns_.front(), out);
    return out;
  }

  // What an event of the live transcription means to the client.
  std::vector<json> events(const json& ev) {
    std::vector<json> out;
    const std::string type = ev.value("type", "");
    if (type == "input_audio.speech_started") {
      turns_.push_back(new_item());
      out.push_back(event("input_audio_buffer.speech_started",
                          {{"audio_start_ms", begun_ / 16 + ev.value("audio_start_ms", size_t(0))}, {"item_id", turns_.back()}}));
    } else if (type == "input_audio.speech_stopped" && !turns_.empty()) {
      out.push_back(event("input_audio_buffer.speech_stopped",
                          {{"audio_end_ms", begun_ / 16 + ev.value("audio_end_ms", size_t(0))}, {"item_id", turns_.back()}}));
      commit_item(turns_.back(), out);
    } else if (type == "transcript.text.delta") {
      text_ += ev.value("delta", "");
      tell(turn_text(), out);
    } else if (type == "transcript.text.snapshot") {
      text_ = ev.value("text", "");
      // The first text after a turn is the text of all turns before the next one.
      if (std::exchange(next_turn_, false)) turn_begin_ = text_.size();
      if (!ev.contains("snapshot")) {
        tell(turn_text(), out);
      } else {
        // A guess that the model may still revise. Deltas cannot take text back, so only what two guesses share goes.
        const std::string now(turn_text());
        tell(shared(seen_, now), out);
        seen_ = now;
      }
    } else if (type == "transcript.text.turn") {
      complete(ev.value("text", ""), ev.value("end", 0.0) - ev.value("start", 0.0), out);
      next_turn_ = true;
    }
    return out;
  }

  // The live transcription is over: after a commit or a clear, or because it failed.
  std::vector<json> done(int status, const json& info) {
    std::vector<json> out;
    if (status == MM_ERR_CANCELLED) {
      out.push_back(event("input_audio_buffer.cleared"));
    } else if (status != MM_OK) {
      json body = info.value("error", json::object());
      if (committed_ && !turns_.empty())
        out.push_back(event("conversation.item.input_audio_transcription.failed",
                            {{"item_id", turns_.front()}, {"content_index", 0}, {"error", std::move(body)}}));
      else
        out.push_back(event("error", {{"error", std::move(body)}}));
    } else if (!vad_) {
      complete(info.value("text", ""), double(samples_ - begun_) / 16000, out);
    } else if (committed_) {
      out.push_back(error(Error::make(MM_ERR_INVALID_REQUEST, 400, "input_audio_buffer_commit_empty",
                                      "there was no speech to commit")));
    }
    turns_.clear(), text_.clear(), seen_.clear(), sent_.clear(), in_.clear();
    turn_begin_ = next_ = dropped_ = 0;
    next_turn_ = committed_ = false;
    begun_ = samples_;
    return out;
  }

 private:
  static constexpr int kRate = 24000;
  static constexpr int kSilenceMs = 500;  // the Realtime API's default pause that ends a turn

  std::string new_item() { return "item_" + id_ + "_" + std::to_string(++items_); }

  void commit_item(const std::string& item, std::vector<json>& out) {
    out.push_back(event("input_audio_buffer.committed",
                        {{"item_id", item}, {"previous_item_id", previous_.empty() ? json(nullptr) : json(previous_)}}));
    previous_ = item;
  }

  // The text of the first turn that has no transcript yet.
  std::string_view turn_text() const {
    std::string_view text = text_;
    text.remove_prefix(std::min(turn_begin_, text.size()));
    const auto first = text.find_first_not_of(' ');
    return first == text.npos ? std::string_view() : text.substr(first);
  }

  // The start that two texts share, cut between characters.
  static std::string_view shared(std::string_view a, std::string_view b) {
    size_t n = size_t(std::mismatch(a.begin(), a.end(), b.begin(), b.end()).first - a.begin());
    while (n && n < b.size() && (b[n] & 0xC0) == 0x80) --n;
    return b.substr(0, n);
  }

  // Sends what `text` adds to the deltas of the turn so far.
  void tell(std::string_view text, std::vector<json>& out) {
    if (text.size() <= sent_.size() || !text.starts_with(sent_)) return;
    if (turns_.empty()) turns_.push_back(new_item());
    out.push_back(event("conversation.item.input_audio_transcription.delta",
                        {{"item_id", turns_.front()}, {"content_index", 0},
                         {"delta", std::string(text.substr(sent_.size()))}}));
    sent_ = text;
  }

  void complete(const std::string& transcript, double seconds, std::vector<json>& out) {
    tell(transcript, out);
    if (turns_.empty()) turns_.push_back(new_item());
    out.push_back(event("conversation.item.input_audio_transcription.completed",
                        {{"item_id", turns_.front()}, {"content_index", 0}, {"transcript", transcript},
                         {"usage", {{"type", "duration"}, {"seconds", seconds}}}}));
    turns_.pop_front();
    sent_.clear(), seen_.clear();
    committed_ = false;
  }

  std::string id_, url_model_, model_, language_, prompt_;
  bool vad_ = true;  // the Realtime API's default for models that can find turns
  int silence_ms_ = kSilenceMs;
  std::optional<double> threshold_;  // absent uses the detector's exact existing default
  std::vector<float> in_;              // 24 kHz audio that later output samples still need
  size_t next_ = 0, dropped_ = 0;      // the next 16 kHz sample, and the 24 kHz samples gone from in_
  size_t samples_ = 0, begun_ = 0;     // 16 kHz samples of the session, and before the running transcription
  std::deque<std::string> turns_;      // items without a transcript; the model works on the first
  std::string previous_;               // the item committed last
  std::string text_, seen_, sent_;     // the running transcription's text, the last guess, the deltas of the turn
  size_t turn_begin_ = 0;              // where the turn begins in text_
  bool next_turn_ = false, committed_ = false;
  size_t events_ = 0, items_ = 0;
};

}  // namespace vc

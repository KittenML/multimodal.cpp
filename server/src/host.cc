#include "host.h"

#include "speech_input.h"

#include "vc/words.h"

#include <algorithm>
#include <cctype>
#include <chrono>
#include <cmath>
#include <regex>
#include <utility>

namespace vc {

std::optional<bool> edge_ltx_retake_capability() {
#ifdef MM_EDGE_WAN
  return edge_ltx_retake_compiled();
#else
  return std::nullopt;
#endif
}

int64_t now_ns() {
  using namespace std::chrono;
  return duration_cast<nanoseconds>(steady_clock::now().time_since_epoch()).count();
}

json Error::to_json() const {
  json e = {{"message", message}, {"type", type.empty() ? "invalid_request_error" : type},
            {"param", param.empty() ? json(nullptr) : json(param)}, {"code", code.empty() ? json(nullptr) : json(code)}};
  return json{{"error", e}};
}

Error Error::make(int status, int http, std::string code, std::string message, std::string param) {
  Error e;
  e.status = status;
  e.http = http;
  e.code = std::move(code);
  e.message = std::move(message);
  e.param = std::move(param);
  e.type = http == 429   ? "rate_limit_error"
           : http == 401 ? "authentication_error"
           : http >= 500 ? "server_error"
                         : "invalid_request_error";
  return e;
}

Error busy_error(const std::string& model) {
  return Error::make(MM_ERR_OVERLOADED, 429, "server_overloaded",
                     "model " + model + " is at capacity (concurrency and queue full); retry later");
}

Error unavailable_error(const std::string& why) {
  return Error::make(MM_ERR_SERVICE_UNAVAILABLE, 503, "service_unavailable", why);
}

// ------------------------------------------------------------------------------------ TtsParams
Error split_marks(const std::string& text, std::string voice, std::vector<AudioPiece>* parts, std::vector<double>* pauses,
                  std::vector<std::string>* voices, bool feelings) {
  static const std::regex mark(R"(\[(?:pause: ?([0-9]{1,6}(?:\.[0-9]{1,6})?) ?(ms|s)? ?|voice: ?([^\[\]\n]{1,100}?) ?)\])",
                               std::regex::icase);
  const auto refuse = [](const char* message) {
    return Error::make(MM_ERR_INVALID_REQUEST, 400, "invalid_input", message, "input");
  };
  size_t from = 0;
  double pause = 0, all = 0;
  static const std::regex feeling(kFeelings, std::regex::icase);
  const auto part = [&](size_t to) {
    if (!has_words(std::string_view(text).substr(from, to - from))) return;
    if (feelings && !has_words(std::regex_replace(text.substr(from, to - from), feeling, " "))) return;
    const auto space = [&](size_t at) { return text[at] == ' ' || text[at] == '\n' || text[at] == '\r' || text[at] == '\t'; };
    while (space(from)) ++from;
    while (space(to - 1)) --to;
    parts->push_back({from, to});
    pauses->push_back(std::exchange(pause, 0));
    voices->push_back(voice);
  };
  if (text.find('[') == std::string::npos) return {};
  for (std::sregex_iterator found(text.begin(), text.end(), mark), end; found != end; ++found) {
    part(size_t(found->position()));
    from = size_t(found->position() + found->length());
    if ((*found)[3].matched) {
      voice = (*found)[3];
      continue;
    }
    const double seconds = std::stod((*found)[1]) / (std::tolower((*found)[2].str()[0]) == 'm' ? 1000 : 1);
    pause += seconds;
    all += seconds;
    if (pause > 60 || all > 600) return refuse("a pause can be at most 60 seconds long, and all pauses of a text at most 10 minutes");
  }
  if (from == 0) return {};
  part(text.size());
  if (parts->empty()) return refuse("input has no words between its marks");
  pauses->push_back(pause);
  return {};
}

bool has_expression(const std::string& text) {
  // The rule of both KittenTTS 2 engines: a feeling, a sound, or (((emphasis))) of 1 to 80 characters that are not all blank.
  static const std::regex tag(std::string(kFeelings) + "|<(?:pause|sigh|gasp|laugh|giggle|sob|scoff|growl|um|gulp)>", std::regex::icase);
  if (std::regex_search(text, tag)) return true;
  for (size_t open = text.find("((("); open != std::string::npos; open = text.find("(((", open + 1)) {
    const size_t end = text.find_first_of("()\n", open + 3);
    if (end == std::string::npos) break;
    const auto characters = std::count_if(text.begin() + open + 3, text.begin() + end, [](char c) { return (c & 0xC0) != 0x80; });
    if (characters >= 1 && characters <= 80 && text.find_first_not_of(" \t\r\f\v", open + 3) < end &&
        text.compare(end, 3, ")))") == 0)
      return true;
  }
  return false;
}

void split_long(const std::string& text, size_t limit, const std::string& voice, std::vector<AudioPiece>* parts,
                std::vector<double>* pauses, std::vector<std::string>* voices) {
  const auto space = [&](size_t at) { return std::isspace(static_cast<unsigned char>(text[at])) != 0; };
  if (parts->empty()) {
    size_t from = 0, to = text.size();
    while (from < to && space(from)) ++from;
    while (to > from && space(to - 1)) --to;
    if (to - from <= limit) return;
    *parts = {{from, to}};
    *pauses = {0, 0};
    *voices = {voice};
  }
  const auto in = [](std::string_view signs, char c) { return signs.find(c) != std::string_view::npos; };
  // Chinese and Japanese put no space after a mark: a sentence or clause ends at the mark, or at what closes it.
  static constexpr std::string_view kStops[] = {"。", "！", "？", "…"}, kPauses[] = {"，", "、", "；", "："},
                                    kClosers[] = {"」", "』", "）", "”", "’", "》", "】"};
  const auto one_of = [](const auto& marks, std::string_view head) -> size_t {
    for (const auto mark : marks)
      if (head.ends_with(mark)) return mark.size();
    return 0;
  };
  const auto starts = [](const auto& marks, std::string_view tail) {
    return std::any_of(std::begin(marks), std::end(marks), [&](std::string_view mark) { return tail.starts_with(mark); });
  };
  for (size_t i = 0; i < parts->size(); ++i) {
    const auto [begin, end] = (*parts)[i];
    if (end - begin <= limit) continue;
    size_t sentence = 0, comma = 0, word = 0;
    for (size_t at = begin + 1; at <= begin + limit; ++at) {
      const auto tail = std::string_view(text).substr(at);
      if (starts(kStops, tail) || starts(kPauses, tail) || starts(kClosers, tail)) continue;  // not before a mark
      auto head = std::string_view(text).substr(0, at);
      while (const size_t closer = one_of(kClosers, head)) head.remove_suffix(closer);
      if (one_of(kStops, head)) sentence = at;
      else if (one_of(kPauses, head)) comma = at;
      if (!space(at) || one_of(kStops, head) || one_of(kPauses, head)) continue;
      const char last = in("\"')", text[at - 1]) && at > begin + 1 ? text[at - 2] : text[at - 1];
      (in(".!?", last) || text[at] == '\n' ? sentence : in(",;:", last) ? comma : word) = at;
    }
    size_t cut = sentence ? sentence : comma ? comma : word;
    if (!cut)  // one very long word: between two characters
      for (cut = begin + limit; cut > begin + 1 && (static_cast<unsigned char>(text[cut]) & 0xC0) == 0x80;) --cut;
    size_t next = cut;
    while (next < end && space(next)) ++next;
    while (cut > begin && space(cut - 1)) --cut;
    (*parts)[i] = {begin, cut};
    if (next == end || !has_words(std::string_view(text).substr(next, end - next))) continue;
    parts->insert(parts->begin() + i + 1, {next, end});
    pauses->insert(pauses->begin() + i + 1, 0);
    voices->insert(voices->begin() + i + 1, std::string((*voices)[i]));
  }
}

Error TtsParams::parse(const json& b, TtsParams* p, size_t max_input_chars) {
  auto bad = [](const std::string& param, const std::string& msg) {
    return Error::make(MM_ERR_INVALID_REQUEST, 400, "invalid_request_error", msg, param);
  };
  if (!b.is_object()) return bad("", "the request body must be a JSON object");
  auto it = b.find("model");
  if (it == b.end() || !it->is_string() || it->get<std::string>().empty()) return bad("model", "model is required");
  p->model = it->get<std::string>();
  if (const auto invalid = validate_speech_input(b))
    return Error::make(MM_ERR_INVALID_REQUEST, 400, invalid->code, invalid->message, "input");
  p->input = b.at("input").get<std::string>();
  if (vc::utf8_chars(p->input) > max_input_chars)
    return Error::make(MM_ERR_INVALID_REQUEST, 413, "request_too_large",
                       "input is longer than " + std::to_string(max_input_chars) + " characters", "input");
  if ((it = b.find("voice")) != b.end() && !it->is_null()) {
    if (it->is_string()) p->voice = it->get<std::string>();
    else if (it->is_object() && it->contains("id") && (*it)["id"].is_string()) p->voice = (*it)["id"];
    else return bad("voice", "voice must be a string");
  }
  if ((it = b.find("response_format")) != b.end() && !it->is_null()) {
    if (!it->is_string()) return bad("response_format", "response_format must be a string");
    p->response_format = it->get<std::string>();
  } else {
    p->response_format = "mp3";  // OpenAI default
  }
  static const char* kFormats[] = {"pcm", "wav", "mp3", "opus", "aac", "flac"};
  if (std::find_if(std::begin(kFormats), std::end(kFormats), [&](const char* f) { return p->response_format == f; }) ==
      std::end(kFormats))
    return Error::make(MM_ERR_INVALID_REQUEST, 400, "invalid_response_format",
                       "response_format must be one of pcm, wav, mp3, opus, aac, flac", "response_format");
  if ((it = b.find("stream_format")) != b.end() && !it->is_null()) {
    if (!it->is_string() || (*it != "audio" && *it != "sse"))
      return Error::make(MM_ERR_INVALID_REQUEST, 400, "invalid_stream_format", "stream_format must be audio or sse",
                         "stream_format");
    p->stream_format = it->get<std::string>();
  }
  if ((it = b.find("stream")) != b.end() && !it->is_null()) {
    if (!it->is_boolean()) return bad("stream", "stream must be a boolean");
    p->stream = p->stream_asked = it->get<bool>();
  }
  if ((it = b.find("speed")) != b.end() && !it->is_null()) {
    if (!it->is_number()) return bad("speed", "speed must be a number");
    p->speed = it->get<double>();
    p->speed_provided = true;
    if (!(p->speed >= 0.25 && p->speed <= 4.0)) return bad("speed", "speed must be between 0.25 and 4.0");
  }
  if ((it = b.find("seed")) != b.end() && !it->is_null()) {
    if (!it->is_number_integer() || it->get<int64_t>() < 0) return bad("seed", "seed must be a non-negative integer");
    p->seed = it->get<uint64_t>();
  }
  if ((it = b.find("instructions")) != b.end() && !it->is_null()) {
    if (!it->is_string() || it->get_ref<const std::string&>().find('\0') != std::string::npos)
      return bad("instructions", "instructions must be a string without NUL characters");
    p->instructions = it->get<std::string>();
  }
  for (const char* k : {"temperature", "top_p", "min_p"})
    if ((it = b.find(k)) != b.end() && !it->is_null()) {
      if (!it->is_number()) return bad(k, std::string(k) + " must be a number");
      p->sampler[k] = it->get<double>();
    }
  for (const char* k : {"top_k", "max_tokens", "max_new_tokens"})
    if ((it = b.find(k)) != b.end() && !it->is_null()) {
      if (!it->is_number_integer()) return bad(k, std::string(k) + " must be an integer");
      p->sampler[std::string(k) == "max_new_tokens" ? "max_tokens" : k] = it->get<int64_t>();
    }
  for (const char* k : {"repetition_penalty", "cfg_scale"})
    if ((it = b.find(k)) != b.end() && !it->is_null()) {
      if (!it->is_number()) return bad(k, std::string(k) + " must be a number");
      p->sampler[k] = it->get<double>();
    }
  if ((it = b.find("language")) != b.end() && !it->is_null()) {
    if (!it->is_string() || it->get<std::string>().size() > 32) return bad("language", "language must be a short string");
    p->language = it->get<std::string>();
  }
  if ((it = b.find("control")) != b.end() && !it->is_null()) {
    if (!it->is_object() || it->dump().size() > 4096) return bad("control", "control must be a JSON object (<= 4 KiB)");
    p->control = *it;
  }
  if ((it = b.find("voice_style")) != b.end()) {
    if (p->model != "supertonic-3") return bad("voice_style", "this model does not accept a Supertonic voice style");
    if (!it->is_object()) return bad("voice_style", "voice_style must contain style_dp and style_ttl tensors");
    if (p->control.contains("voice_style")) return bad("voice_style", "send voice_style at the top level");
    p->control["voice_style"] = *it;
  }
  if ((it = b.find("x_vector_only")) != b.end()) {
    if (!it->is_boolean()) return bad("x_vector_only", "x_vector_only must be a boolean");
    if (p->control.contains("x_vector_only_mode") && p->control["x_vector_only_mode"] != *it)
      return bad("x_vector_only", "x_vector_only and control.x_vector_only_mode must agree");
    p->control["x_vector_only_mode"] = *it;
  }
  for (const char* key : {"reference_audio_b64", "reference_text"}) {
    if (p->control.contains(key)) return bad(key, "send this reference field at the top level");
    if ((it = b.find(key)) != b.end()) {
      if (!it->is_string() || it->get_ref<const std::string&>().empty())
        return bad(key, "reference fields must be nonempty strings");
      p->control[key] = *it;
    }
  }
  if (p->control.contains("reference_text") && !p->control.contains("reference_audio_b64"))
    return bad("reference_audio_b64", "reference_text requires reference_audio_b64");
  for (const char* k : {"preset", "sampler_mode"})
    if ((it = b.find(k)) != b.end() && !it->is_null()) {
      if (!it->is_string()) return bad(k, std::string(k) + " must be a string");
      p->sampler["preset"] = it->get<std::string>();
    }
  return {};
}

// ------------------------------------------------------------------------------------ Backend defaults
Error Backend::start_tts(const TtsParams& p, std::shared_ptr<Sink>, uint64_t*) {
  return Error::make(MM_ERR_INVALID_REQUEST, 400, "model_not_supported", "model " + p.model + " is not a speech model",
                     "model");
}
Error Backend::start_asr(AsrParams&& p, std::shared_ptr<Sink>, uint64_t*) {
  return Error::make(MM_ERR_INVALID_REQUEST, 400, "model_not_supported",
                     "model " + p.model + " is not a transcription model", "model");
}
static Error no_asr_stream() {
  return Error::make(MM_ERR_INVALID_REQUEST, 400, "streaming_input_not_supported",
                     "this model does not support incremental audio input", "model");
}
Error Backend::start_asr_stream(AsrParams&&, std::shared_ptr<Sink>, uint64_t*) { return no_asr_stream(); }
Error Backend::feed_asr_stream(uint64_t, const void*, size_t) { return no_asr_stream(); }
Error Backend::finalize_asr_stream(uint64_t) { return no_asr_stream(); }
static Error no_sessions() {
  return Error::make(MM_ERR_INVALID_REQUEST, 400, "sessions_not_supported",
                     "this model does not support incremental text sessions", "model");
}
Error Backend::session_open(const TtsParams&, std::shared_ptr<Sink>, uint64_t*) { return no_sessions(); }
Error Backend::session_append(uint64_t, const std::string&) { return no_sessions(); }
Error Backend::session_commit(uint64_t) { return no_sessions(); }
Error Backend::session_done(uint64_t) { return no_sessions(); }

// ------------------------------------------------------------------------------------ Tickets
struct Host::Ticket {
  enum State { kQueued, kStarting, kRunning, kDone };
  uint64_t id = 0;
  Model* m = nullptr;
  std::function<Error(std::shared_ptr<Sink>, uint64_t*)> start;
  std::shared_ptr<Sink> user;
  int64_t enq_ns = 0, queue_deadline_ns = 0, seat_ns = 0;  // seat_ns: when it took an engine seat
  State state = kQueued;
  uint64_t handle = 0;
  bool cancel_req = false, silent = false, session = false;
  bool alone = false;  // takes no seat beside another request
  int cancel_reason = 0;
};

static bool has_seat(const Host::Model& m, const Host::Ticket& t) {
  return m.inflight < m.max_inflight && !m.alone && (!t.alone || m.inflight == 0);
}

// Gives the free seats to the first in line. The caller holds m.mu, and starts what it gets after releasing it.
static std::vector<std::shared_ptr<Host::Ticket>> seat_waiting(Host::Model& m) {
  std::vector<std::shared_ptr<Host::Ticket>> next;
  const int64_t seat_now = now_ns();
  while (!m.queue.empty() && has_seat(m, *m.queue.front())) {
    auto n = m.queue.front();
    m.queue.pop_front();
    n->seat_ns = seat_now;
    n->state = Host::Ticket::kStarting;
    m.inflight += 1;
    m.alone = n->alone;
    next.push_back(n);
  }
  return next;
}

// Wraps the caller's sink: releases the admission slot before the caller sees on_done.
struct TicketSink final : Sink {
  Host* h;
  std::shared_ptr<Host::Ticket> t;
  TicketSink(Host* host, std::shared_ptr<Host::Ticket> ticket) : h(host), t(std::move(ticket)) {}
  void on_headers(const json& j) override { t->user->on_headers(j); }
  void on_audio(std::string&& b, bool fin, int64_t at) override { t->user->on_audio(std::move(b), fin, at); }
  void on_event(const json& ev) override { t->user->on_event(ev); }
  void on_done(int status, json info) override {
    auto& c = t->m->c;
    // mm_status classes: 100-299 public 4xx (client errors; MM_ERR_OVERLOADED = engine byte admission, a 429),
    // 300+ public 5xx and < 100 internal: server failures (the alerting signal).
    (status == MM_OK                 ? c.completed
     : status == MM_ERR_CANCELLED    ? c.cancelled
     : status == MM_ERR_OVERLOADED   ? c.rejected_busy
     : status >= 100 && status < 300 ? c.client_errors
                                     : c.failed)
        .fetch_add(1);
    const bool silent = t->silent;
    h->finish_ticket(t.get());
    if (!silent) t->user->on_done(status, std::move(info));
  }
};

std::unique_ptr<Host> Host::create(const json& config, std::string* err) {
  std::unique_ptr<Host> h(new Host());
  if (!config.is_object() || !config.contains("models") || !config["models"].is_array() || config["models"].empty()) {
    *err = "config needs a non-empty \"models\" array";
    return nullptr;
  }
  set_engine_configs(config.value("engines", json::object()));
  for (const json& mc : config["models"]) {
    if (!mc.is_object() || !mc.contains("name") || !mc["name"].is_string()) {
      *err = "every model needs a \"name\"";
      return nullptr;
    }
    auto m = std::make_unique<Model>();
    m->name = mc["name"].get<std::string>();
    if (h->models_.count(m->name)) {
      *err = "duplicate model name " + m->name;
      return nullptr;
    }
    m->max_inflight = std::max(1, mc.value("max_inflight", 16));
    m->max_queue = std::max(0, mc.value("max_queue", 64));
    m->queue_timeout_ns = int64_t(std::max(1, mc.value("queue_timeout_ms", 10000))) * 1000000LL;
    m->max_queue_wait_ns = int64_t(std::max(0, mc.value("max_queue_wait_ms", 0))) * 1000000LL;
    std::string berr;
    m->backend = make_backend(m->name, mc, &berr);
    if (!m->backend) {
      *err = "model " + m->name + ": " + berr;
      h->shutdown();
      return nullptr;
    }
    h->models_[m->name] = std::move(m);
  }
  h->reaper_ = std::thread([p = h.get()] { p->reaper_loop(); });
  return h;
}

Host::~Host() { shutdown(); }

void Host::share_device(bool shared) {
  for (auto& [name, model] : models_) model->backend->share_device(shared);
}

void Host::shutdown() {
  if (stop_.exchange(true)) return;
  draining_ = true;
  {
    std::lock_guard<std::mutex> lk(reaper_mu_);
    reaper_cv_.notify_all();
  }
  if (reaper_.joinable()) reaper_.join();
  // Queued tickets never reached a backend: finish them here.
  std::vector<std::shared_ptr<Ticket>> queued;
  for (auto& [name, m] : models_) {
    std::lock_guard<std::mutex> lk(m->mu);
    for (auto& t : m->queue) {
      t->state = Ticket::kDone;
      queued.push_back(t);
    }
    m->queue.clear();
  }
  for (auto& t : queued) {
    {
      std::lock_guard<std::mutex> lk(tickets_mu_);
      tickets_.erase(t->id);
    }
    t->m->c.cancelled.fetch_add(1);
    t->user->on_done(MM_ERR_CANCELLED, Error::make(MM_ERR_CANCELLED, 503, "shutdown", "server shutting down").to_json());
  }
  for (auto& [name, m] : models_)
    if (m->backend) m->backend->shutdown();
}

std::shared_ptr<Host::Ticket> Host::find(uint64_t id) {
  std::lock_guard<std::mutex> lk(tickets_mu_);
  auto it = tickets_.find(id);
  return it == tickets_.end() ? nullptr : it->second;
}

Error Host::admit(const std::string& model, std::function<Error(std::shared_ptr<Sink>, uint64_t*)> start,
                  std::shared_ptr<Sink> sink, int64_t deadline_ns, uint64_t* id, bool session, bool alone) {
  auto mit = models_.find(model);
  if (mit == models_.end())
    return Error::make(MM_ERR_MODEL_NOT_FOUND, 404, "model_not_found", "model " + model + " is not served here", "model");
  Model* m = mit->second.get();
  if (draining_) {
    m->c.rejected_draining.fetch_add(1);
    return unavailable_error("server is draining; retry on another instance");
  }
  auto t = std::make_shared<Ticket>();
  t->id = next_id_.fetch_add(1);
  t->m = m;
  t->start = std::move(start);
  t->user = std::move(sink);
  t->session = session;
  t->alone = alone;
  t->enq_ns = now_ns();
  t->queue_deadline_ns = t->enq_ns + m->queue_timeout_ns;
  t->user->on_admitted(t->id);
  if (deadline_ns > 0) t->queue_deadline_ns = std::min(t->queue_deadline_ns, deadline_ns);
  bool run_now = false;
  {
    std::lock_guard<std::mutex> lk(m->mu);
    if (has_seat(*m, *t) && m->queue.empty()) {
      m->inflight += 1;
      m->alone = t->alone;
      t->state = Ticket::kStarting;
      t->seat_ns = t->enq_ns;
      run_now = true;
    } else if (!session && m->max_queue_wait_ns > 0 && m->service_ewma_ns > 0 &&
               double(m->queue.size() + 1) * m->service_ewma_ns / double(m->max_inflight) >
                   double(m->max_queue_wait_ns)) {
      m->c.rejected_wait.fetch_add(1);
      m->c.rejected_busy.fetch_add(1);
      return busy_error(model);
    } else if (!session && int(m->queue.size()) < m->max_queue) {
      m->queue.push_back(t);
      t->state = Ticket::kQueued;
    } else {
      m->c.rejected_busy.fetch_add(1);
      return busy_error(model);
    }
    std::lock_guard<std::mutex> lk2(tickets_mu_);
    tickets_[t->id] = t;
  }
  m->c.admitted.fetch_add(1);
  *id = t->id;
  if (!run_now) return {};
  // Started synchronously: a validation error from the engine goes back to the caller directly.
  auto wrap = std::make_shared<TicketSink>(this, t);
  uint64_t handle = 0;
  Error e = t->start(wrap, &handle);
  if (e) {
    t->silent = true;
    (e.http == 429 ? m->c.rejected_busy : e.http < 500 ? m->c.client_errors : m->c.failed).fetch_add(1);
    finish_ticket(t.get());
    *id = 0;
    return e;
  }
  bool cancel = false;
  {
    std::lock_guard<std::mutex> lk(m->mu);
    t->handle = handle;
    if (t->state == Ticket::kStarting) t->state = Ticket::kRunning;
    cancel = t->cancel_req && t->state == Ticket::kRunning;
  }
  if (cancel) m->backend->cancel(handle, t->cancel_reason);
  return {};
}

// Starts a ticket popped from the queue (its slot is already counted). Errors go to its sink.
void Host::start_ticket(std::shared_ptr<Ticket> t) {
  Model* m = t->m;
  m->c.queue_wait_ns_total.fetch_add(uint64_t(now_ns() - t->enq_ns));
  auto wrap = std::make_shared<TicketSink>(this, t);
  uint64_t handle = 0;
  Error e = t->start(wrap, &handle);
  if (e) {
    wrap->on_done(e.status, e.to_json());
    return;
  }
  bool cancel = false;
  {
    std::lock_guard<std::mutex> lk(m->mu);
    t->handle = handle;
    if (t->state == Ticket::kStarting) t->state = Ticket::kRunning;
    cancel = t->cancel_req && t->state == Ticket::kRunning;
  }
  if (cancel) m->backend->cancel(handle, t->cancel_reason);
}

void Host::finish_ticket(Ticket* t) {
  Model* m = t->m;
  std::vector<std::shared_ptr<Ticket>> next;
  {
    std::lock_guard<std::mutex> lk(m->mu);
    if (t->state == Ticket::kDone) return;
    if (t->state == Ticket::kStarting || t->state == Ticket::kRunning) {
      m->inflight -= 1;
      if (t->alone) m->alone = false;
      if (t->seat_ns > 0 && !t->silent && !t->session) {  // seat-hold time of a request that ran
        const double svc = double(now_ns() - t->seat_ns);
        m->service_ewma_ns = m->service_ewma_ns <= 0 ? svc : 0.9 * m->service_ewma_ns + 0.1 * svc;
      }
    }
    t->state = Ticket::kDone;
    next = seat_waiting(*m);
  }
  {
    std::lock_guard<std::mutex> lk(tickets_mu_);
    tickets_.erase(t->id);
  }
  for (auto& n : next) start_ticket(n);
  {
    std::lock_guard<std::mutex> lk(idle_mu_);
    idle_cv_.notify_all();
  }
}

void Host::cancel(uint64_t id, int reason) {
  auto t = find(id);
  if (!t) return;
  Model* m = t->m;
  bool was_queued = false, running = false;
  uint64_t handle = 0;
  std::vector<std::shared_ptr<Ticket>> next;
  {
    std::lock_guard<std::mutex> lk(m->mu);
    switch (t->state) {
      case Ticket::kQueued: {
        auto it = std::find(m->queue.begin(), m->queue.end(), t);
        if (it != m->queue.end()) m->queue.erase(it);
        t->state = Ticket::kDone;
        was_queued = true;
        next = seat_waiting(*m);  // a video that leaves the head of the line frees a seat for a picture
        break;
      }
      case Ticket::kStarting:
        t->cancel_req = true;
        t->cancel_reason = reason;
        break;
      case Ticket::kRunning:
        running = true;
        handle = t->handle;
        break;
      case Ticket::kDone:
        break;
    }
  }
  if (was_queued) {
    {
      std::lock_guard<std::mutex> lk(tickets_mu_);
      tickets_.erase(t->id);
    }
    m->c.cancelled.fetch_add(1);
    t->user->on_done(MM_ERR_CANCELLED, Error::make(MM_ERR_CANCELLED, 499, "request_cancelled", "cancelled").to_json());
    for (auto& n : next) start_ticket(n);
    std::lock_guard<std::mutex> lk(idle_mu_);
    idle_cv_.notify_all();
  } else if (running) {
    m->backend->cancel(handle, reason);
  }
}

Error Host::submit_tts(const TtsParams& p, std::shared_ptr<Sink> sink, uint64_t* id) {
  auto mit = models_.find(p.model);
  if (mit != models_.end() && mit->second->backend->kind() != "tts")
    return Error::make(MM_ERR_INVALID_REQUEST, 400, "model_not_supported", "model " + p.model + " is not a speech model",
                       "model");
  Backend* b = mit == models_.end() ? nullptr : mit->second->backend.get();
  return admit(
      p.model, [b, p](std::shared_ptr<Sink> s, uint64_t* h) { return b->start_tts(p, std::move(s), h); },
      std::move(sink), p.deadline_ns, id, false);
}

Error Host::submit_asr(AsrParams&& p, std::shared_ptr<Sink> sink, uint64_t* id, bool stream) {
  auto mit = models_.find(p.model);
  if (mit != models_.end() && mit->second->backend->kind() != "asr")
    return Error::make(MM_ERR_INVALID_REQUEST, 400, "model_not_supported",
                       "model " + p.model + " is not a transcription model", "model");
  Backend* b = mit == models_.end() ? nullptr : mit->second->backend.get();
  auto shared = std::make_shared<AsrParams>(std::move(p));
  const std::string model = shared->model;
  const int64_t dl = shared->deadline_ns;
  return admit(
      model, [b, shared, stream](std::shared_ptr<Sink> s, uint64_t* h) {
        return stream ? b->start_asr_stream(std::move(*shared), std::move(s), h)
                      : b->start_asr(std::move(*shared), std::move(s), h);
      },
      std::move(sink), dl, id, stream);
}

#ifdef MM_GGML_MEDIA
Error Backend::start_media(MediaParams&&, std::shared_ptr<Sink>, uint64_t*) {
  return Error::make(MM_ERR_UNSUPPORTED, 400, "model_not_supported", "the model has no image or video generator", "model");
}

std::string Host::sole_media_model(std::string_view task) const {
  std::string name;
  for (const auto& [id, model] : models_) {
    if (model->backend->kind() != task) continue;
    if (!name.empty()) return {};
    name = id;
  }
  return name;
}

std::string Host::media_device(const std::string& model) const {
  const auto it = models_.find(model);
  if (it == models_.end()) return {};
  const auto info = it->second->backend->info();
  return info.value("device", std::string{});
}

bool Host::takes_prompt(const std::string& model) const {
  const auto it = models_.find(model);
  return it == models_.end() || it->second->backend->takes_prompt();
}

bool Host::keeps_picture(const std::string& model) const {
  const auto it = models_.find(model);
  return it != models_.end() && it->second->backend->keeps_picture();
}

Error Host::submit_media(MediaParams&& p, std::string_view task, std::shared_ptr<Sink> sink, uint64_t* id) {
  auto it = models_.find(p.model);
  if (it != models_.end() && it->second->backend->kind() != task)
    return Error::make(MM_ERR_INVALID_REQUEST, 400, "model_not_supported", "model does not support this media task", "model");
  Backend* backend = it == models_.end() ? nullptr : it->second->backend.get();
  if (backend && p.preview && !backend->takes_preview())
    return Error::make(MM_ERR_INVALID_REQUEST, 400, "invalid_media_request", "this model does not support previews", "preview");
  if (backend && !p.mask.empty() && !backend->takes_mask())  // it would otherwise go unused without a word
    return Error::make(MM_ERR_INVALID_REQUEST, 400, "invalid_media_request", "this model takes no mask", "mask");
  auto shared = std::make_shared<MediaParams>(std::move(p));
  // A video to upscale takes minutes on the model's one worker: a picture admitted beside it would only wait behind it,
  // past its queue timeout, and keep its seat when cancelled.
  return admit(shared->model, [backend, shared](std::shared_ptr<Sink> s, uint64_t* h) {
    return backend->start_media(std::move(*shared), std::move(s), h);
  }, std::move(sink), shared->deadline_ns, id, false, !shared->video.empty());
}
#endif

Error Host::open_session(const TtsParams& p, std::shared_ptr<Sink> sink, uint64_t* id) {
  auto mit = models_.find(p.model);
  Backend* b = mit == models_.end() ? nullptr : mit->second->backend.get();
  if (b && !b->supports_sessions()) return no_sessions();
  return admit(
      p.model, [b, p](std::shared_ptr<Sink> s, uint64_t* h) { return b->session_open(p, std::move(s), h); },
      std::move(sink), 0, id, true);
}

static Error no_session() {
  return Error::make(MM_ERR_MODEL_NOT_FOUND, 404, "session_not_found", "the session is not open");
}
// Session calls go to the backend only for a running ticket (state read under the model lock).
#define MM_RUNNING_HANDLE(id, b, h)                     \
  auto t = find(id);                                    \
  if (!t) return no_session();                          \
  Backend* b;                                           \
  uint64_t h;                                           \
  {                                                     \
    std::lock_guard<std::mutex> lk(t->m->mu);           \
    if (t->state != Ticket::kRunning) return no_session(); \
    b = t->m->backend.get();                            \
    h = t->handle;                                      \
  }
Error Host::session_append(uint64_t id, const std::string& text) {
  MM_RUNNING_HANDLE(id, b, h)
  return b->session_append(h, text);
}
Error Host::session_commit(uint64_t id) {
  MM_RUNNING_HANDLE(id, b, h)
  return b->session_commit(h);
}
Error Host::session_done(uint64_t id) {
  MM_RUNNING_HANDLE(id, b, h)
  return b->session_done(h);
}
Error Host::feed_asr_stream(uint64_t id, const void* pcm, size_t bytes) {
  MM_RUNNING_HANDLE(id, b, h)
  return b->feed_asr_stream(h, pcm, bytes);
}
Error Host::finalize_asr_stream(uint64_t id) {
  MM_RUNNING_HANDLE(id, b, h)
  return b->finalize_asr_stream(h);
}
#undef MM_RUNNING_HANDLE

void Host::reaper_loop() {
  std::unique_lock<std::mutex> lk(reaper_mu_);
  while (!stop_) {
    reaper_cv_.wait_for(lk, std::chrono::milliseconds(20));
    if (stop_) break;
    const int64_t now = now_ns();
    for (auto& [name, m] : models_) {
      std::vector<std::shared_ptr<Ticket>> expired, next;
      {
        std::lock_guard<std::mutex> mlk(m->mu);
        for (auto it = m->queue.begin(); it != m->queue.end();) {
          if ((*it)->queue_deadline_ns <= now) {
            (*it)->state = Ticket::kDone;
            expired.push_back(*it);
            it = m->queue.erase(it);
          } else {
            ++it;
          }
        }
        next = seat_waiting(*m);
      }
      for (auto& t : expired) {
        {
          std::lock_guard<std::mutex> tlk(tickets_mu_);
          tickets_.erase(t->id);
        }
        m->c.queue_timeouts.fetch_add(1);
        Error e = Error::make(MM_ERR_OVERLOADED, 429, "queue_timeout",
                              "the request waited longer than the queue timeout for a free slot; retry later");
        t->user->on_done(MM_ERR_OVERLOADED, e.to_json());
      }
      for (auto& n : next) start_ticket(n);
    }
  }
}

int Host::inflight_total() {
  int n = 0;
  for (auto& [name, m] : models_) {
    std::lock_guard<std::mutex> lk(m->mu);
    n += m->inflight + int(m->queue.size());
  }
  return n;
}

int Host::drain(int timeout_ms, const std::atomic<bool>& stop) {
  draining_ = true;
  const auto until = std::chrono::steady_clock::now() + std::chrono::milliseconds(std::max(0, timeout_ms));
  {
    std::unique_lock<std::mutex> lk(idle_mu_);
    while (!stop && inflight_total() > 0 && std::chrono::steady_clock::now() < until)
      idle_cv_.wait_until(lk, std::min(until, std::chrono::steady_clock::now() + std::chrono::milliseconds(50)));
  }
  std::vector<uint64_t> ids;
  {
    std::lock_guard<std::mutex> lk(tickets_mu_);
    for (auto& [id, t] : tickets_) ids.push_back(id);
  }
  for (uint64_t id : ids) cancel(id, 2);
  const auto until2 = std::chrono::steady_clock::now() + std::chrono::seconds(5);
  std::unique_lock<std::mutex> lk(idle_mu_);
  while (!stop && inflight_total() > 0 && std::chrono::steady_clock::now() < until2)
    idle_cv_.wait_for(lk, std::chrono::milliseconds(20));
  return int(ids.size());
}

std::vector<std::string> Host::model_names() const {
  std::vector<std::string> v;
  for (auto& [n, m] : models_) v.push_back(n);
  return v;
}

std::string Host::model_kind(const std::string& name) const {
  auto it = models_.find(name);
  return it == models_.end() ? "" : it->second->backend->kind();
}

json Host::models_json() const {
  json arr = json::array();
  for (auto& [n, m] : models_) {
    json j = m->backend->info();
    j["id"] = n;
    j["object"] = "model";
    j["owned_by"] = "multimodal";
    j["kind"] = m->backend->kind();
    j["max_inflight"] = m->max_inflight;
    j["max_queue"] = m->max_queue;
    j["max_queue_wait_ms"] = m->max_queue_wait_ns / 1000000;
    arr.push_back(j);
  }
  return arr;
}

json Host::stats_json() {
  json out = json::object();
  for (auto& [n, m] : models_) {
    json j;
    {
      std::lock_guard<std::mutex> lk(m->mu);
      j["inflight"] = m->inflight;
      j["queue_depth"] = m->queue.size();
      j["service_ewma_seconds"] = m->service_ewma_ns / 1e9;
    }
    j["max_queue_wait_seconds"] = double(m->max_queue_wait_ns) / 1e9;
    j["rejected_wait"] = m->c.rejected_wait.load();
    j["max_inflight"] = m->max_inflight;
    j["max_queue"] = m->max_queue;
    j["admitted"] = m->c.admitted.load();
    j["rejected_busy"] = m->c.rejected_busy.load();
    j["rejected_draining"] = m->c.rejected_draining.load();
    j["queue_timeouts"] = m->c.queue_timeouts.load();
    j["completed"] = m->c.completed.load();
    j["failed"] = m->c.failed.load();
    j["client_errors"] = m->c.client_errors.load();
    j["cancelled"] = m->c.cancelled.load();
    j["queue_wait_seconds_total"] = double(m->c.queue_wait_ns_total.load()) / 1e9;
    j["engine"] = m->backend->stats();
    out[n] = j;
  }
  return out;
}

}  // namespace vc

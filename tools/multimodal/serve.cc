#include "serve.h"

#include "catalog.h"
#include "cli_options.h"
#include "download.h"
#include "end_wait.h"
#include "iphone.h"
#include "local_weights.h"
#include "request.h"
#include "request_timeout.h"
#include "runner.h"
#include "ui.h"
#include "voices.h"

#include <httplib.h>

#include "../../server/src/speakers.h"
#include "../../server/src/speech_input.h"
#include "../../server/src/util.h"
#include "vc/audio.h"
#include "vc/platform/usable_cpus.h"
#include "vc/voice_alias.h"
#ifndef CPPHTTPLIB_OPENSSL_SUPPORT
#ifdef _WIN32
#include "vc/windows_process.h"
#else
#include "vc/posix_process.h"
#include <sys/wait.h>
#endif
#endif
#ifndef _WIN32
extern char** environ;  // macOS declares it in no header
#endif

#include <algorithm>
#include <array>
#include <bit>
#include <atomic>
#include <chrono>
#include <cctype>
#include <charconv>
#include <cmath>
#include <condition_variable>
#include <csignal>
#include <cstdio>
#include <cstdint>
#include <cstdlib>
#include <ctime>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <iterator>
#include <list>
#include <map>
#include <memory>
#include <mutex>
#include <optional>
#include <random>
#include <set>
#include <sstream>
#include <thread>
#include <tuple>
#include <vector>

#include "stop_thread.h"

namespace mm {
namespace {

namespace fs = std::filesystem;
namespace wire = httplib::detail;
using Clock = std::chrono::steady_clock;
using Seconds = std::chrono::duration<double>;
using namespace std::chrono_literals;

constexpr size_t max_request_body = max_request_mb << 20;
constexpr double unestimated_runner_gib = 1.0 / gib_in_gb;
constexpr double runner_extra_gib = 5;  // what a runner that is alone may hold beyond its estimate (FLUX: 26 text layers)
constexpr size_t max_waiters = 512;
constexpr auto kMemoryHint = "Unload idle models (Memory on the page), or choose a smaller precision, size or length.";
constexpr auto disconnect_poll_interval = 50ms;
constexpr std::chrono::seconds max_memory_wait = 5min;  // many HTTP clients give up then too
constexpr auto next_request_pause = 250ms;  // how long a model that has its turn waits for a client's next request
constexpr auto event_interval = 250ms;
constexpr int max_event_streams = 32;  // each one holds a thread
constexpr int http_workers = 16;

size_t queue_limit() {
#ifdef MM_TEST_QUEUE_LIMIT
  if (const char* value = std::getenv("MULTIMODAL_TEST_QUEUE_LIMIT")) {
    const std::string_view text(value);
    size_t limit = 0;
    const auto end = text.data() + text.size();
    const auto result = std::from_chars(text.data(), end, limit);
    if (result.ec == std::errc{} && result.ptr == end && limit > 0 && limit <= max_waiters) return limit;
  }
#endif
  return max_waiters;
}

// How long an upload may stand still. cpp-httplib's 5 s, which still covers the headers, loses a large file on a
// connection that only pauses.
time_t upload_pause_limit() {
#ifdef MM_TEST_QUEUE_LIMIT
  if (const char* value = std::getenv("MULTIMODAL_TEST_UPLOAD_PAUSE")) return std::atoi(value);
#endif
  return 60;
}

// The address of KittenML Cloud from MULTIMODAL_CLOUD_URL, or "" for none, which is the default until Cloud is live.
// The page sends the user's API key there, so plain http is taken for this computer only.
std::string cloud_url() {
  const char* set = std::getenv("MULTIMODAL_CLOUD_URL");
  const std::string url = set ? set : "";
  for (const std::string_view start : {"https://", "http://127.0.0.1:", "http://localhost:"}) {
    if (url.rfind(start, 0) == 0 && url.size() > start.size() &&
        url.find_first_not_of("abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789.-:",
                              url.find("//") + 2) == std::string::npos) {
      return url;
    }
  }
  if (!url.empty()) std::fputs("warning: MULTIMODAL_CLOUD_URL is not used: give https://HOST without a path\n", stderr);
  return "";
}

// How long a request waits for memory that other models use.
std::chrono::seconds memory_wait_limit() {
#ifdef MM_TEST_QUEUE_LIMIT
  if (const char* value = std::getenv("MULTIMODAL_TEST_MEMORY_WAIT")) return std::chrono::seconds(std::atoi(value));
#endif
  return max_memory_wait;
}

struct ServeError {
  int status;
  std::string message, hint, code;
  std::string param = {};
};

[[noreturn]] void overloaded() {
  throw ServeError{429, "the inference queue is busy", "retry in 1 second", "server_overloaded"};
}

std::string json_text(const json& value) {
  return value.dump(-1, ' ', false, json::error_handler_t::replace);
}

void json_response(httplib::Response& response, int status, const json& value) {
  response.status = status;
  response.set_content(json_text(value), "application/json");
}

void error_response(httplib::Response& response, int status, std::string message,
                    std::string hint, std::string code, const std::string& param = {}) {
  json error{{"message", std::move(message)}, {"hint", std::move(hint)}, {"code", std::move(code)}};
  if (!param.empty()) error["param"] = param;
  json_response(response, status, {{"error", std::move(error)}});
}

double quantity(const std::string& text, const std::string& flag,
                const std::map<std::string, double>& units, const std::string& example) {
  try {
    std::size_t end = 0;
    const double value = std::stod(text, &end);
    std::string unit = text.substr(end);
    for (char& ch : unit) ch = static_cast<char>(std::toupper(static_cast<unsigned char>(ch)));
    if (auto scale = units.find(unit); scale != units.end() && value >= 0 &&
                                     std::isfinite(value * scale->second)) {
      return value * scale->second;
    }
  } catch (const std::logic_error&) {
    // Report all invalid values using the flag and its accepted units.
  }
  throw CliError(1, "invalid value '" + text + "' for " + flag, "example: " + flag + " " + example);
}

// The files that an answer has looked for so far. Precisions and text encoders share many, and each is looked up once.
using SeenFiles = std::map<std::string, bool>;

bool have_file(const std::string& file, const fs::path& files_dir, SeenFiles& seen) {
  const auto [entry, first] = seen.try_emplace(file);
  if (first) entry->second = files_cached(files_dir, {file});
  return entry->second;
}

bool cached(const Precision& precision, const fs::path& files_dir, SeenFiles& seen) {
  return !precision.files.empty() &&
         std::all_of(precision.files.begin(), precision.files.end(),
                     [&](const auto& file) { return have_file(file, files_dir, seen); }) &&
         std::all_of(precision.sha256_sidecars.begin(), precision.sha256_sidecars.end(),
                     [&](const auto& file) {
                       std::error_code ec;
                       return fs::is_regular_file(files_dir / (file + ".sha256"), ec);
                     });
}

std::string pull_hint(const Model& model, const Precision& precision, const Device& device) {
  if (!precision.convert_command.empty()) return precision.convert_command;
  return "run multimodal pull " + model.id + ":" + precision.tag + " --device " + device.backend +
         (precision.text_encoder.empty() ? "" : " --text-encoder " + precision.text_encoder) +
         (precision.voice.empty() ? "" : " --voice " + precision.voice);
}

class RunnerPool {
 public:
  struct Lease;
  using Connected = std::function<bool()>;  // whether the client of a request is still there

 private:
  struct Slot {
    std::string id, device;  // model:precision, and the device that this copy of it is on
    std::string voice;
    fs::path weights;  // a file chosen from the server's addons directory
    std::string offload;  // what a request chose instead of the server's own
    int threads = 0;      // and its CPU threads
    std::string config_suffix;
    std::optional<RunnerHandle> runner;
    Clock::time_point last_used;
    double memory_gb = 0;
    struct Waiter {
      bool talk;
      std::condition_variable turn;
      explicit Waiter(bool talk) : talk(talk) {}
    };
    std::list<Waiter> waiters;  // one each: with hundreds waiting, waking all of them costs more than the answer
    bool busy = false;
    std::set<Lease*> requests;      // admitted to the runner; busy also covers an unload
    int seats = 1;                  // requests the runner takes at once
    int talks = 0;                  // live transcriptions it takes beside those; 0: each takes a seat
    bool held = false;              // takes no more requests: another model waits for its memory
    Clock::time_point turn_ends;    // until then it is not held
    Clock::time_point short_since;  // since when requests for it wait for memory; zero when none does
    bool loading = false;
    bool unloading = false;  // the runner is being stopped; busy alone does not tell that from a request
    bool phone = false;
    std::string shared_on;  // the device whose memory it shares; empty for a phone, which holds one runner
    bool shared = false;  // whether the runner was told to keep to its estimate
    bool spent = false;  // it works no more or is about to end: it takes no more requests, and the next one gets a new runner
    bool out_of_memory = false;  // the next runner loads after the idle ones have made way
    int telling = 0;      // /v1/device calls to the runner that it has not answered
  };

 public:
  struct Lease {
    explicit Lease(RunnerPool& owner) : owner_(owner) {}
    ~Lease() { owner_.release(*this); }
    Lease(const Lease&) = delete;
    Lease& operator=(const Lease&) = delete;
    RunnerPool& owner_;
    Slot* slot = nullptr;
    std::optional<std::list<Slot::Waiter>::iterator> waiter;
    bool selecting = false;
    bool live = false;  // nobody knows when it ends: a WebSocket session, or a request that outlasted one in line
    bool alone = false;  // a video to upscale: no other request goes to its runner until it ends
    bool talk = false;  // a live transcription
    bool waits = true;  // for memory that others use; one that does not is refused at once
    std::function<void()> waiting;  // called once, without the lock, when it has to wait for others
    Clock::time_point arrived;
    double memory_gb = 0;  // what it stands in line for
    Clock::time_point began;  // when it got that memory
    Seconds load{0};          // from then until its runner was ready
    int port = 0;
    fs::path log_path;
  };

  // `limited`: the user gave the limit. Then it also holds for what a runner keeps beyond its estimate.
  // `load_settings`: `serve --set`, by model id.
  RunnerPool(RunOptions options, fs::path files_dir, double limit, bool limited, Seconds keep_alive,
             std::string config_prefix, std::map<std::string, json> load_settings)
      : options_(std::move(options)), files_dir_(std::move(files_dir)), limit_(limit), limited_(limited),
        keep_alive_(keep_alive), config_prefix_(std::move(config_prefix)), load_settings_(std::move(load_settings)) {
    options_.cancelled = [this] { return closing_.load(); };
  }

  std::shared_ptr<Lease> admit_session() {
    auto lease = std::make_shared<Lease>(*this);
    std::lock_guard lock(mutex_);
    check_open();
    if (waiting_ >= queue_limit_) overloaded();
    ++waiting_;
    lease->selecting = true;
    return lease;
  }

  std::shared_ptr<Lease> admit(const Model& model, const Precision& precision, const Device& device, bool live,
                               std::shared_ptr<Lease> lease, const fs::path& weights, const std::string& offload, int threads,
                               bool alone = false) {
    if (!lease) lease = std::make_shared<Lease>(*this);
    lease->live = live;
    lease->alone = alone;
    lease->talk = live && model.kind == "transcription";
    lease->arrived = Clock::now();
    const std::string id = model.id + ":" + precision.tag;
    std::lock_guard lock(mutex_);
    check_open();
    if (lease->selecting) {
      --waiting_;
      lease->selecting = false;
    }
    // shortcut: --max-memory stays one total, so a processor copy takes room from a card's; split it per device
    // when that unloads models that would have fitted.
    auto key = id + ' ' + precision.text_encoder + ' ' + precision.voice + ' ' + device.name + ' ' + device.visible + ' ' + offload;
    if (!weights.empty()) key += ' ' + utf8(weights.filename());
    if (threads == options_.threads) threads = 0;  // the server's own: the copy that it has serves
    if (threads) key += " threads " + std::to_string(threads);
    Slot& slot = slots_[key];
    if (slot.id.empty() && (!weights.empty() || !offload.empty() || threads)) {
      slot.weights = weights;
      slot.offload = offload;
      slot.threads = threads;
      // Concurrent loads use separate configs. Never put a client's file name in the config path.
      slot.config_suffix = "-" + std::to_string(slots_.size());
    }
    slot.id = id;
    slot.device = device.name;
    slot.voice = precision.voice;
    if (!open(slot, lease->talk, alone) || !next(slot, lease->talk, slot.waiters.end())) {
      if (waiting_ >= queue_limit_) overloaded();
      lease->waiter = slot.waiters.emplace(slot.waiters.end(), lease->talk);
      ++waiting_;
#ifdef MM_TEST_QUEUE_LIMIT
      if (std::getenv("MULTIMODAL_TEST_QUEUE_LIMIT")) std::fputs("test: model request queued\n", stderr);
#endif
    } else {
      slot.busy = true;
      slot.requests.insert(lease.get());
    }
    lease->slot = &slot;
    return lease;
  }

  void acquire(Lease& lease, const Model& model, const Precision& listed, const Device& device,
               const json& offload, const json& load, const Connected& connected, std::string_view& start, bool stuck = false) {
    const auto& precision = installed_form(options_.home, model, listed, device.backend);
    const std::string key = model.id + ":" + precision.tag;
    std::unique_lock lock(mutex_);
    Slot& slot = *lease.slot;
    check_open();
    const bool waited = stuck || lease.waiter;
    if (lease.waiter) {
      const auto ready = [&] { return open(slot, lease.talk, lease.alone) && next(slot, lease.talk, *lease.waiter); };
      if (!ready()) tell_waiting(lease, lock);
      while (!closing_ && !ready() && connected()) (*lease.waiter)->turn.wait_for(lock, disconnect_poll_interval);
      check_open();
      if (!connected()) throw client_gone();
      remove_waiter(lease);
      slot.busy = true;
      slot.requests.insert(&lease);
      wake();  // the next waiter may fit too
    } else {  // `retire` may have dropped it since it was admitted, and the engine may be ending
      while (slot.unloading) wait_for_change(lock, connected);
      slot.busy = true;
      slot.requests.insert(&lease);
    }

    // Two requests can find that the runner has died. Files that are being deleted load on no device.
    while (slot.loading || removing_.contains(slot.id)) wait_for_change(lock, connected);
    if (slot.runner && runner_alive(*slot.runner) && !slot.spent) {
      start = "warm";
    } else {
      start = "cold";
      slot.loading = true;
      struct Loaded {
        RunnerPool& pool;
        Slot& slot;
        std::unique_lock<std::mutex>& lock;
        ~Loaded() {
          if (!lock.owns_lock()) lock.lock();
          slot.loading = false;
          pool.wake();
        }
      } const loaded{*this, slot, lock};
      if (slot.runner) unload(slot, lock);
      check_open();
      const bool convert = needs_conversion(model, precision);
      const auto files = convert ? converted_dir(options_.home, model, precision) : files_dir_;
      if (convert && !converted(precision, device.backend, files)) {
        throw ServeError{503, key + " is not converted", conversion_hint(precision, device.backend, files), "model_not_pulled"};
      }
      if (SeenFiles seen; slot.weights.empty() && !convert && !cached(precision, files_dir_, seen)) {
        const bool part = std::ranges::any_of(precision.files, [&](const auto& file) { return fs::exists(files_dir_ / file); });
        throw ServeError{503, key + (part ? " is incomplete" : " is not pulled"), pull_hint(model, precision, device), "model_not_pulled"};
      }
      // `run` has compared these files with their last check already. A server does it here, before an engine that does
      // not check them itself.
      bool engine_checks = !device.phone.empty();  // the phone's copy has no record of a check
      if (slot.weights.empty() && !convert && !engine_checks &&
          !runner_config(model, precision, device.backend, files, gpu_kind(device)).at("models").at(0)
               .value("options", json::object()).value("verify_sha256", true)) {
        lock.unlock();  // a changed file is read whole
        DownloadOptions check;
        check.label = key;
        check.interrupted = [this] { return bool(closing_); };
        try {
          engine_checks = !recheck_changed(files, precision.files, check);
        } catch (const std::exception& ex) {
          throw ServeError{503, ex.what(), pull_hint(model, precision, device), "model_not_pulled"};
        }
        lock.lock();
        check_open();
      }
      // Make room for a new configuration of this voice on the same device.
      unload_idle(lock, [&](const Slot& other) {
        return other.id == slot.id && other.device == slot.device && other.voice == slot.voice;
      });
      check_open();
      // A precision without a figure counts as the size of its files.
      double estimate = memory_gb(precision, device.backend);
      const bool known = estimate > 0;
      if (!known) estimate = std::max(unestimated_runner_gib, download_size(precision.files) / double(1 << 30));
#ifdef __APPLE__
      if (device.backend == "cpu") warn_low_memory(model, precision, device, "", model.id, true);
#endif
      // The iPhone runner app hosts one runner at a time (a new launch replaces the old one), so a phone model
      // claims the whole budget: an idle model is unloaded first and a busy one makes the request wait.
      const bool turn = reserve(
          lease, !device.phone.empty() ? limit_ : estimate + runner_context_gib,
          key, lock, connected, waited, !device.phone.empty());
      slot.shared_on = device.phone.empty() ? device.name : "";
      slot.shared = false;
      tell_shared(lock);
      // Another load may have told a runner on this device just before: it gives memory back until it answers.
      changed_.wait(lock, [&] {
        return std::none_of(slots_.begin(), slots_.end(), [&](const auto& entry) {
          return entry.second.telling && entry.second.shared_on == slot.shared_on;
        });
      });
      if (slot.out_of_memory) unload_idle(lock, [&](const Slot& other) { return other.device == slot.device; });
      lock.unlock();
      try {
        // No failed load unloads idle models for such a runner, so they make room before it starts.
        if (streams_on_a_full_card(model, precision, device)) {
          lock.lock();
          unload_idle(lock, [&](const Slot& other) { return other.device == slot.device; });
          lock.unlock();
        }
        const auto dir = options_.home / "runners";
        fs::create_directories(dir);
        const auto te = precision.text_encoder.empty() ? "" : "-te-" + precision.text_encoder;
        const auto voice = precision.voice.empty() ? "" : "-voice-" + precision.voice;
        const auto path = dir / (config_prefix_ + model.id + "-" + precision.tag + te + voice + slot.config_suffix + "-" + device.backend +
                                 std::to_string(device.index) + (device.visible.empty() ? "" : "-only") + ".json");
        auto config = runner_config(model, precision, device.backend, files, gpu_kind(device));
        const int index = device.visible.empty() ? device.index : 0;  // a runner that sees one GPU counts it as 0
        select_gpu(config, device.backend, index);
        auto& entry = config["models"].at(0);
        if (model.kind == "transcription") entry["precision_selector"] = model.id + ":" + precision.tag;
        if (engine_checks) keep_engine_check(entry);
        if (!slot.weights.empty()) {
          entry["pack"] = utf8(slot.weights);
          for (const char* field : {"revision", "dtype", "quant"}) entry.erase(field);
        }
        // A GPU runner that takes several requests computes them together, or encodes the next prompt while it computes an
        // image. On a CPU a speech model works on one request at a time, unless the catalog's cpu_max_inflight says how many
        // its runner takes there.
        const bool cpu_seats = model.kind != "image" && device.backend == "cpu" && entry.contains("cpu_max_inflight");
        if (cpu_seats) entry["max_inflight"] = entry["cpu_max_inflight"];
        entry.erase("cpu_max_inflight");
        // This router sends a runner no more than it takes, so a request waits there only for one that was cancelled and has
        // not ended yet. On an NVIDIA or AMD card that finishes its step first, in a minute at most.
        entry["queue_timeout_ms"] = 600'000;
        slot.seats = model.kind == "image" || device.backend != "cpu" || cpu_seats ? entry.value("max_inflight", 1) : 1;
        // A model that hears each stretch of speech by itself has nothing to do for a talk in between, so other requests
        // and talks take turns with it.
        slot.talks = entry.value("live_max_inflight", 0);
        entry.erase("live_max_inflight");
        // A talk waits for the part of an upload that the model has, so those parts are short: 5 minutes of audio.
        if (slot.talks) entry["upload_part_s"] = 300;
        // The runner counts recordings, and one request brings up to 16. One more request may still be ending there.
        if (model.kind == "transcription" && (slot.talks || entry.contains("max_inflight")))
          entry["max_inflight"] = 16 * (slot.seats + 1) + slot.talks;
        if (const int threads = slot.threads ? slot.threads : options_.threads) set_threads(entry, threads);
        const auto wanted = slot.offload.empty() ? offload : offload_value(slot.offload);
        set_offload(entry, wanted, device);
        if (const auto set = load_settings_.find(model.id); set != load_settings_.end()) entry["options"].update(set->second);
        if (!load.empty()) entry["options"].update(load);  // after `serve --set`, so the request wins
        // A model loaded for `max_batch` requests at once is sent as many. One seat in the catalog means requests were never
        // run together there (NVIDIA under Windows), so a larger setting does not reach the engine.
        if (model.params.contains("max_batch") && entry.contains("max_inflight")) {
          if (entry.at("max_inflight") == 1) entry["options"]["max_batch"] = 1;
          else slot.seats = entry["max_inflight"] = entry.at("options").value("max_batch", slot.seats);
        }
        // MiniMax-H3 fills the free memory of its device, and takes a budget. `--offload auto` keeps to the limit too: the
        // video models have a limit of their own to lower, and the others take a budget when they need more or nobody knows.
        // Not operator[] on a model without options: it would add "options": null, which runners refuse.
        if (const auto settings = entry.find("options"); limited_ && settings != entry.end() &&
            settings->value("offload", json()).is_string()) {
          const auto runner = entry.value("backend", "");
          if (wanted == "auto" && (runner == "edge-ltx" || runner == "edge-wan")) {
            const double own = settings->value("max_vram_gb", 21.0);  // 0: all that is free
            (*settings)["max_vram_gb"] = own > 0 ? std::min(own, limit_) : limit_;
          } else if (runner == "minimax-h3-image" ||
                     (runner != "wan" && wanted == "auto" && (!known || slot.memory_gb >= limit_))) {
            if (settings->at("offload") == "none") (*settings)["resident_denoising_layers"] = 50;
            (*settings)["offload"] = {{"device_budget_mib", std::max<int64_t>(1, int64_t(limit_ * 1024))}};
          }
        }
        std::ofstream output(path);
        output << config.dump(2) << '\n';
        output.close();
        if (!output) throw RunnerError("could not write " + path.string());
        auto options = options_;
        options.backend = device.backend;
        options.model = model.id;
        options.environment = runner_environment(precision, device.backend, files);
        // A runner with several places gets more network threads. A transcription runner does not: ffmpeg reads its uploads
        // on threads of its own, and more network threads make a single request slower.
        if (slot.seats > 1 && model.kind != "transcription")
          options.threads = std::max(options.threads, slot.seats > 3 ? slot.seats + 4 : 4);
        // On a large card LTX keeps every part loaded, far more than memory_gb says. That is for a model that runs alone:
        // when the limit lets another one in beside it, both have to fit.
        if (slot.memory_gb < limit_ && options.environment.contains("ED_LTX_KEEP_LOADED") && !std::getenv("ED_LTX_KEEP_LOADED"))
          options.environment["ED_LTX_KEEP_LOADED"] = "0";
        if (stuck) options.environment["ED_LTX_FUSED_DIT"] = "next";
        // --device iphone: the runner runs in the phone's runner app (one model at a time); this router forwards to it.
        options.phone = device.phone;
        options.files_dir = files_dir_;
        options.files = precision.files;
        for (const auto& extra : extra_files(model, precision, json()))  // and what was downloaded for settings
          if (fs::exists(files_dir_ / extra.file)) options.files.push_back(extra.file);
        // Without its client a load ends early only when another model waits for the memory: the next request is often for
        // the same model.
        options.cancelled = [&] {
          if (closing_) return true;
          if (connected()) return false;
          const std::lock_guard others(mutex_);
          return !line_.empty() && slot.waiters.empty() && slot.requests.size() == 1;
        };
        const auto backend = entry.value("backend", "");
        if (backend == "edge-wan" || backend == "edge-ltx") {
          options.environment["ED_BACKEND"] = device.backend == "rocm"
              ? "ROCm" + std::to_string(index) : device.backend;
        }
        if (!device.visible.empty())
          options.environment[device.backend == "cuda" ? "CUDA_VISIBLE_DEVICES" : "HIP_VISIBLE_DEVICES"] = device.visible;
        for (bool retried = false;; retried = true) {
          try {
            auto runner = start_runner(precision.runner, path, options);
            lock.lock();
            slot.runner.emplace(std::move(runner));
            slot.spent = slot.out_of_memory = false;
            slot.phone = !device.phone.empty();
            slot.turn_ends = Clock::now();
            lease.load = slot.turn_ends - lease.began;
            if (turn) slot.turn_ends += slot.turn_ends - lease.began;
            tell_shared(lock);
            break;
          } catch (const RunnerError& ex) {
            using LoadFailure = RunnerError::LoadFailure;
            if (retried || ex.load_failure == LoadFailure::none || ex.load_failure == LoadFailure::port_taken) throw;
            lock.lock();
            if (closing_) throw;
            const bool evicted = evict_idle(lock);
            if (closing_ || (!evicted && ex.load_failure != LoadFailure::out_of_memory)) throw;
            lock.unlock();
          }
        }
      } catch (const std::exception& ex) {
        if (!lock.owns_lock()) lock.lock();
        slot.memory_gb = 0;
        if (!closing_ && !connected()) throw client_gone();
        if (const auto* runner_error = dynamic_cast<const RunnerError*>(&ex)) {
          if (!device.phone.empty())
            if (auto memory = phone_memory_error(*runner_error, model, precision, files_dir_, model.id)) throw *memory;
          throw;
        }
        throw RunnerError("could not prepare " + key + " for loading: " + ex.what());
      }
      check_open();
      if (!connected()) throw client_gone();  // the model stays loaded for the next request
    }
    lease.port = slot.runner->port;
    lease.log_path = slot.runner->log_path;
  }

  // Whether the process of this lease's runner still runs.
  bool alive(const Lease& lease) {
    std::lock_guard lock(mutex_);
    const Slot& slot = *lease.slot;
    return slot.runner && slot.runner->port == lease.port && runner_alive(*slot.runner);
  }

  // The runner of this lease takes no more requests, because nothing works in it any more or because it is about to end.
  // The next request stops it, without waiting for the others that it has: one of them can be a live session.
  void retire(const Lease& lease, bool out_of_memory) {
    std::lock_guard lock(mutex_);
    Slot& slot = *lease.slot;
    if (!slot.runner || slot.runner->port != lease.port || slot.spent) return;  // another request was first
    slot.spent = true;
    slot.out_of_memory = out_of_memory;
    std::erase_if(slot.requests, [&](const Lease* other) { return other != &lease; });
  }

  void expire() {
    std::unique_lock lock(mutex_);
    for (auto& [key, slot] : slots_) {
      if (closing_) return;
      if (idle(slot) && (slot.spent || Clock::now() - slot.last_used >= keep_alive_)) {
        slot.busy = true;
        unload(slot, lock);
        slot.busy = false;
        wake();
      }
    }
    tell_shared(lock);
  }

  // The runners the router holds now, for `multimodal ps`.
  json loaded() {
    std::lock_guard lock(mutex_);
    json listing = json::array();
    for (const auto& [_, slot] : slots_) {
      // Memory is reserved from the start of a load to the end of an unload.
      if (!slot.runner && !(slot.memory_gb > 0)) continue;
      const char* state = slot.unloading ? "unloading" : !slot.runner ? "loading"
                          : !slot.phone && !runner_alive(*slot.runner) ? "exited" : idle(slot) ? "idle" : "busy";
      json entry = {{"id", slot.id}, {"object", "model"}, {"device", slot.device},
                    {"memory_gb", std::round(slot.memory_gb * gib_in_gb * 100) / 100},
                    {"state", state}};
      if (!slot.voice.empty()) entry["voice"] = slot.voice;
      if (!slot.weights.empty()) entry["weights"] = utf8(slot.weights.filename());
      if (!slot.offload.empty()) entry["offload"] = slot.offload;
      if (slot.threads) entry["threads"] = slot.threads;
      if (const auto ram = slot.runner ? runner_ram(*slot.runner) : 0) entry["ram_gb"] = std::round(ram / 1e6) / 1e3;
      if (std::string_view(state) == "idle") {
        const auto left = keep_alive_ - Seconds(Clock::now() - slot.last_used);
        entry["expires_in"] = std::max(0.0, std::ceil(left.count()));
      }
      listing.push_back(std::move(entry));
    }
    return listing;
  }

  // Unloads the idle runners of `model` or `model:precision`, or only the one on `device`. A busy runner is left alone
  // and reported.
  json stop(const std::string& selector, const std::string& device = {}) {
    std::unique_lock lock(mutex_);
    const auto wanted = [&](const Slot& slot) {
      return (slot.id == selector || slot.id.starts_with(selector + ':')) && (device.empty() || slot.device == device);
    };
    // A runner on its way out (expiry, eviction, --keep-alive 0) is not answering anything: let it finish first.
    changed_.wait(lock, [&] {
      return std::none_of(slots_.begin(), slots_.end(),
                          [&](const auto& entry) { return entry.second.unloading && wanted(entry.second); });
    });
    check_open();
    std::set<std::string> busy;
    for (const auto& [_, slot] : slots_) {
      if (wanted(slot) && !idle(slot) && (slot.busy || !slot.waiters.empty())) busy.insert(slot.id);
    }
    return {{"unloaded", unload_idle(lock, wanted)}, {"busy", std::move(busy)}};
  }

  // Runs `action` while this model has no runner on any device. Requests for it wait until the action is done.
  template <typename Action>
  void while_unloaded(const std::string& key, const Action& action) {
    std::unique_lock lock(mutex_);
    check_open();
    const bool loaded = std::any_of(slots_.begin(), slots_.end(), [&](const auto& entry) {
      const Slot& slot = entry.second;
      return slot.id == key && (slot.runner || slot.busy || !slot.waiters.empty() || slot.memory_gb > 0);
    });
    if (loaded || !removing_.insert(key).second)
      throw ServeError{409, key + " is loaded", "unload it first: multimodal stop " + key, "model_loaded"};
    lock.unlock();
    const auto release = wire::scope_exit([&] {
      lock.lock();
      removing_.erase(key);
      wake();
    });
    action();
  }

  void close() {
    {
      std::lock_guard lock(mutex_);
      closing_ = true;
    }
    changed_.notify_all();
  }

 private:
  // Whether the runner can take one more request now, or one more live transcription. A request that is
  // alone takes an empty runner, and nothing joins it.
  static bool open(const Slot& slot, bool talk, bool alone) {
    if (slot.held || !slot.busy) return !slot.held;
    if (!slot.runner || slot.loading || slot.unloading || slot.spent || !runner_alive(*slot.runner)) return false;
    if ((alone && !slot.requests.empty()) ||
        std::any_of(slot.requests.begin(), slot.requests.end(), [](const Lease* other) { return other->alone; }))
      return false;
    if (!slot.talks) return slot.requests.size() < size_t(slot.seats);
    const auto same = std::count_if(slot.requests.begin(), slot.requests.end(), [&](const Lease* one) { return one->talk == talk; });
    return same < (talk ? slot.talks : slot.seats);
  }

  // Whether nobody before this place in the line waits for the same.
  static bool next(const Slot& slot, bool talk, std::list<Slot::Waiter>::const_iterator place) {
    return std::none_of(slot.waiters.begin(), place, [&](const Slot::Waiter& one) { return !slot.talks || one.talk == talk; });
  }

  // Lets a request know that it has to wait. Without the lock: its client may be slow to take the news.
  static void tell_waiting(Lease& lease, std::unique_lock<std::mutex>& lock) {
    if (!lease.waiting) return;
    lock.unlock();
    std::exchange(lease.waiting, {})();
    lock.lock();
  }

  static bool idle(const Slot& slot) {
    return slot.runner && !slot.busy && slot.waiters.empty();
  }

  static ServeError client_gone() { return {499, "the client disconnected", "", "client_disconnected"}; }

  // Tells the runners whether they must keep to their estimate: another model is, or is being loaded, on their device, or
  // the user's --max-memory has no room for more. A runner that holds more gives it back before it answers here.
  void tell_shared(std::unique_lock<std::mutex>& lock) {
    for (auto& [key, slot] : slots_) {
      const bool shared = !slot.shared_on.empty() && ((limited_ && slot.memory_gb + runner_extra_gib > limit_) ||
          std::any_of(slots_.begin(), slots_.end(), [&](const auto& entry) {
            return &entry.second != &slot && entry.second.shared_on == slot.shared_on && entry.second.memory_gb > 0;
          }));
      if (closing_ || !slot.runner || slot.shared == shared || !runner_alive(*slot.runner)) continue;
      // shortcut: a runner that does not answer counts as told and is not told again. A model then loads beside what it
      // still holds, and that load is tried once more.
      slot.shared = shared;
      httplib::Client runner("127.0.0.1", slot.runner->port);
      runner.set_connection_timeout(1s);
      runner.set_read_timeout(65s);  // a busy speech runner first finishes the requests it has started
      ++slot.telling;
      lock.unlock();
      runner.Post("/v1/device", json({{"shared", shared}}).dump(), "application/json");
      lock.lock();
      --slot.telling;
      wake();
    }
  }

  void unload(Slot& slot, std::unique_lock<std::mutex>& lock) {
    auto runner = std::move(*slot.runner);
    slot.runner.reset();
    slot.unloading = true;
    ++stopping_;
    lock.unlock();
    stop_runner(runner);
    lock.lock();
    --stopping_;
    slot.unloading = false;
    slot.memory_gb = 0;
    wake();
  }

  // Unloads every idle runner whose slot passes `wanted` and returns their models.
  template <typename Wanted>
  std::set<std::string> unload_idle(std::unique_lock<std::mutex>& lock, const Wanted& wanted) {
    std::set<std::string> ids;
    std::vector<Slot*> victims;
    for (auto& [_, slot] : slots_) {
      if (!idle(slot) || !wanted(slot)) continue;
      ids.insert(slot.id);
      victims.push_back(&slot);
    }
    // Claim the idle runners before unload releases the mutex to stop each process.
    for (auto* slot : victims) slot->busy = slot->unloading = true;
    for (auto* slot : victims) {
      unload(*slot, lock);
      slot->busy = false;
      wake();
    }
    return ids;
  }

  bool evict_idle(std::unique_lock<std::mutex>& lock) {
    return !unload_idle(lock, [](const Slot&) { return true; }).empty();
  }

  // Gives the slot of this request its part of the limit. Idle runners make room at once. While others are at work, the
  // requests that need memory stand in one line. The first one gets the room as soon as there is enough, and the others
  // may use what it cannot use yet. Returns whether this one was the first.
  bool reserve(Lease& lease, double memory, const std::string& key, std::unique_lock<std::mutex>& lock,
               const Connected& connected, bool waited, bool phone) {
    if (memory > limit_ + 1e-9) {
      // Estimates are per model, not per request shape, so a larger estimate is a warning, as in `run`: the model
      // loads alone, with every idle runner unloaded first.
      std::cerr << "warning: " << key << " needs about " << format_memory_gb(memory) << "; the router limit is "
                << format_memory_gb(limit_) << ", so it runs alone (raise --max-memory to keep other models loaded)\n";
      memory = limit_;
    }
    Slot& slot = *lease.slot;
    lease.memory_gb = memory;
    const auto place = line_.insert(line_.end(), &lease);
    bool counted = false;
    const auto leave = wire::scope_exit([&] {
      if (counted) --waiting_;
      if (slot.memory_gb > 0 || slot.waiters.empty()) slot.short_since = {};
      if (line_.front() == &lease) hold_none();  // the next in line may need others
      line_.erase(place);
      wake();
    });
    for (;;) {
      const bool first = line_.front() == &lease;
      const auto idle = making_room_ ? std::nullopt : room_for(lease);
      if (idle && (first || !room_for(*line_.front())) && std::none_of(idle->begin(), idle->end(), between_requests)) {
        // Claim them all before unload releases the mutex, and let nobody else take what they leave.
        making_room_ = true;
        lease.began = Clock::now();
        for (Slot* other : *idle) other->busy = other->unloading = true;
        for (Slot* other : *idle) {
          unload(*other, lock);
          other->busy = false;
        }
        making_room_ = false;
        check_open();
        slot.memory_gb = memory;
#ifdef MM_TEST_QUEUE_LIMIT
        if (std::getenv("MULTIMODAL_TEST_QUEUE_LIMIT"))
          std::fputs(("test: model reserved memory " + key + "\n").c_str(), stderr);
#endif
        return first;
      }
      if (!idle && !making_room_ && !stopping_) {  // a runner that is being stopped may leave enough
        const auto users = [&] {
          std::set<std::string> ids;
          for (const auto& [_, other] : slots_)
            if (other.memory_gb > 0 && !can_unload(other, first)) ids.insert(other.id);
          std::string names;
          for (const auto& id : ids) names += (names.empty() ? "" : ", ") + id;
          return names;
        };
        if (!lease.waits)
          throw ServeError{503, "not enough free memory for " + key + " beside " + users(),
                           "free some memory, or raise --max-memory", "memory_busy"};
        if (lease.waiting) {
          tell_waiting(lease, lock);
          continue;  // others may have made room
        }
        if (!counted) {
          if (!waited && waiting_ >= queue_limit_) overloaded();
          ++waiting_;
          counted = true;
          if (slot.short_since == Clock::time_point{}) slot.short_since = Clock::now();
          // In one write, or the line that another request logs can land inside this one.
          std::cerr << "waiting  " + key + " for the memory of " + users() + '\n';
        }
        if (Clock::now() - std::max(lease.arrived, slot.short_since) >= memory_wait_) {
          for (auto& [_, other] : slots_)
            if (other.held) for (Lease* one : other.requests) one->live = true;
          throw ServeError{503, "not enough free runner memory for " + key + ": " + users() + " still working",
                           phone ? "retry later: the iPhone runs one model at a time" : "retry later, or raise --max-memory",
                           "memory_busy"};
        }
        if (first) hold_next(lease);
      }
      wait_for_change(lock, connected);
    }
  }

  // Whether the runner can make room now. The first in line may also unload one that is held, whose other requests wait.
  static bool can_unload(const Slot& slot, bool first) {
    return slot.runner && !slot.busy && (slot.held ? first : slot.waiters.empty());
  }

  // Whether the model still has its turn and its last answer has only just ended. The next request of a client that sends
  // them one after the other would come too late, and each of its answers would cost a load.
  static bool between_requests(const Slot* slot) {
    return Clock::now() < std::min(slot->turn_ends, slot->last_used + next_request_pause);
  }

  // The idle runners to unload for this request, the least recently used first. Nothing while others use too much.
  std::optional<std::vector<Slot*>> room_for(const Lease& lease) {
    double missing = lease.memory_gb - limit_ - 1e-9;
    std::vector<Slot*> idle;
    for (auto& [_, slot] : slots_) {
      missing += slot.memory_gb;
      if (can_unload(slot, line_.front() == &lease)) idle.push_back(&slot);
    }
    std::sort(idle.begin(), idle.end(), [](const Slot* a, const Slot* b) { return a->last_used < b->last_used; });
    size_t count = 0;
    for (; count < idle.size() && missing > 0; ++count) missing -= idle[count]->memory_gb;
    if (missing > 0) return std::nullopt;
    idle.resize(count);
    return idle;
  }

  // Brings the first in line nearer to its memory: a runner that it needs gets no new requests, so that it becomes idle.
  // A runner whose model had its turn in this line first works for as long as it took to load, or models that take turns
  // would spend most of the time on loading. When some of the runners are enough, those with the newest requests are taken,
  // because old requests tell of long ones. Of these, one is held at a time, the one with the oldest request first: the
  // others would only stand idle until that one is done.
  void hold_next(const Lease& lease) {
    const auto live = [](const Slot* slot) {
      return std::any_of(slot->requests.begin(), slot->requests.end(), [](const Lease* one) { return one->live; });
    };
    const auto oldest = [](const Slot* slot) {
      auto time = Clock::time_point::max();
      for (const auto* one : slot->requests) time = std::min(time, one->arrived);
      return time;
    };
    double missing = lease.memory_gb - limit_ - 1e-9;
    std::vector<Slot*> working;
    for (auto& [_, slot] : slots_) {
      if (can_unload(slot, true) || !(slot.memory_gb > 0)) continue;
      missing += slot.memory_gb;
      working.push_back(&slot);
    }
    std::sort(working.begin(), working.end(), [&](const Slot* a, const Slot* b) {
      return std::tuple(!a->held, live(a), oldest(b)) < std::tuple(!b->held, live(b), oldest(a));
    });
    Slot* last = nullptr;
    for (Slot* slot : working) {
      if (missing <= 0) break;
      missing -= slot->memory_gb;
      last = slot;
    }
    if (!last) return;
    // Nobody knows when a live session ends, so nobody else has to wait for it.
    if (live(last)) return hold_none();
    if (!working.front()->held && !last->loading && Clock::now() >= last->turn_ends) {
      last->held = true;
#ifdef MM_TEST_QUEUE_LIMIT
      if (std::getenv("MULTIMODAL_TEST_QUEUE_LIMIT"))
        std::fputs(("test: model held for memory " + last->id + "\n").c_str(), stderr);
#endif
    }
  }

  void hold_none() {
    for (auto& [_, slot] : slots_) slot.held = false;
  }

  // Call it with the mutex held. It returns now and then, because it also looks whether the client is still there.
  void wait_for_change(std::unique_lock<std::mutex>& lock, const Connected& connected) {
    changed_.wait_for(lock, disconnect_poll_interval);
    check_open();
    if (!connected()) throw client_gone();
  }

  // Call it with the mutex held. The others in a queue only look every now and then whether their client is still there.
  void wake() {
    changed_.notify_all();
    for (auto& [_, slot] : slots_)
      for (const bool talk : {false, true}) {
        const auto first = std::find_if(slot.waiters.begin(), slot.waiters.end(), [&](const auto& one) { return one.talk == talk; });
        if (first != slot.waiters.end()) first->turn.notify_one();
      }
  }

  void remove_waiter(Lease& lease) {
    lease.slot->waiters.erase(*lease.waiter);
    lease.waiter.reset();
    --waiting_;
  }

  void release(Lease& lease) {
    std::unique_lock lock(mutex_);
    if (lease.selecting) --waiting_;
    if (!lease.slot) return;
    Slot& slot = *lease.slot;
    if (lease.waiter) {
      remove_waiter(lease);
    } else {
      slot.last_used = Clock::now();
      if (slot.requests.erase(&lease) && slot.requests.empty()) slot.busy = false;  // `retire` may have dropped it
    }
    wake();
  }

  void check_open() const {
    if (closing_) throw ServeError{503, "the router is shutting down", "retry after restart", "shutting_down"};
  }

  RunOptions options_;
  fs::path files_dir_;
  double limit_;
  bool limited_;
  Seconds keep_alive_;
  std::string config_prefix_;
  std::map<std::string, json> load_settings_;
  std::mutex mutex_;
  std::condition_variable changed_;
  std::map<std::string, Slot> slots_;
  std::set<std::string> removing_;  // models whose files are being deleted
  std::atomic<bool> closing_{false};
  const size_t queue_limit_ = queue_limit();
  const std::chrono::seconds memory_wait_ = memory_wait_limit();
  size_t waiting_ = 0;
  std::list<const Lease*> line_;  // requests whose model needs memory, in the order in which they get it
  bool making_room_ = false;      // runners are being stopped for one of them
  int stopping_ = 0;
};

// Downloads asked for over HTTP. They belong to the server, not to a connection, and run one at a time in order.
class PullQueue {
  struct Job {
    std::string_view state = "queued";
    int attempt = 0;
    std::uint64_t total = 0;
    std::atomic<std::uint64_t> done{0};  // kept when a cancelled or failed pull is asked for again: it resumes there
    std::atomic<bool> cancel{false};
    std::atomic<bool> retrying{false};  // no connection: it is tried again until bytes arrive
    json extras = false;  // also extra files: true for all of them, or the settings whose files
    const Model* model = nullptr;
    const Precision* precision = nullptr;
    json error;
  };

 public:
  PullQueue(fs::path files_dir, std::string encoder)
      : files_dir_(std::move(files_dir)), encoder_(std::move(encoder)), worker_([this](StopToken stop) { work(stop); }) {}

  // The selector reported to clients, with the requested voice and any nondefault text encoder.
  std::string logical_key(const Model& model, const Precision& precision) const {
    const auto& name = precision.text_encoder.empty() ? precision.default_encoder : precision.text_encoder;
    const bool has = std::find(model.text_encoders.begin(), model.text_encoders.end(), encoder_) != model.text_encoders.end();
    const bool usual = name.empty() || name == (has ? encoder_ : precision.default_encoder);
    return model.id + ":" + precision.tag + (usual ? "" : "+" + name) +
           (precision.voice.empty() ? "" : " --voice " + precision.voice);
  }

  std::string job_key(const Model& model, const Precision& precision, const json& extras = false) const {
    auto key = logical_key(model, precision);
    if (!precision.backend_file_set.empty()) key += " --file-set " + precision.backend_file_set;
    return key + extras_suffix(extras);
  }

  static std::string extras_suffix(const json& extras) {
    return extras.is_object() ? " --extras " + extras.dump() : extras == true ? " --extras" : "";
  }

  static std::vector<Extra> wanted_files(const Model& model, const Precision& precision, const json& extras) {
    if (extras == false) return {};
    return extra_files(model, precision, extras.is_object() ? extras : json());
  }

  // Starts a download, or joins the one already waiting or running. With extra files, which only some settings need, it
  // is a download of its own.
  json start(const Model& model, const Precision& precision, const json& extras) {
    const auto key = job_key(model, precision, extras);
    auto total = download_size(precision.files);
    for (const auto& extra : wanted_files(model, precision, extras)) total += download_size({extra.file});
    std::lock_guard lock(mutex_);
    Job& job = jobs_[key];
    if (!waiting(key) && (key != running_ || job.cancel)) {
      if (key != running_) {
        job.state = "queued";
        job.total = total;
        job.model = &model;
        job.precision = &precision;
        job.extras = extras;
        job.error = nullptr;
      }
      ++job.attempt;
      queue_.push_back(key);
    }
    return describe(key, job);
  }

  // The part already downloaded stays, so the next pull resumes.
  json cancel(const std::string& key, const Model* model = nullptr, std::string_view tag = {}) {
    std::lock_guard lock(mutex_);
    const auto found = jobs_.find(key);
    if (found == jobs_.end() || (model && (found->second.model != model ||
        (!tag.empty() && found->second.precision->tag != tag) || found->second.precision->backend_file_set.empty())))
      throw ServeError{404, key + " is not downloading", "start it with POST /v1/models/pull", "download_not_found"};
    const bool waited = std::erase(queue_, key) > 0;
    if (!waited && key != running_)
      throw ServeError{404, key + " is not downloading", "start it with POST /v1/models/pull", "download_not_found"};
    Job& job = found->second;
    if (key == running_) job.cancel = true;
    else job.state = "cancelled";
    return describe(key, job);
  }

  // Before the files are deleted: the downloads of this precision with every text encoder.
  void forget(const Model& model, const Precision& precision) {
    std::vector<std::string> keys{job_key(model, precision)};
    for (const auto& [name, other] : precision.other_encoders) keys.push_back(job_key(model, *other));
    for (const auto& [name, other] : precision.voice_packs) keys.push_back(job_key(model, *other));
    for (const auto& [backend, variant] : precision.backend_file_variants) {
      auto key = job_key(model, *variant);
      if (std::ranges::find(keys, key) == keys.end()) keys.push_back(std::move(key));
    }
    std::lock_guard lock(mutex_);
    for (const auto packs = keys.size(); const auto& [key, job] : jobs_)
      for (size_t i = 0; i < packs; ++i)
        if (key.starts_with(keys[i] + " --extras")) keys.push_back(key);
    for (const auto& key : keys)
      if (waiting(key) || key == running_)
        throw ServeError{409, key + " is downloading", "cancel it first with POST /v1/models/pull/cancel", "model_downloading"};
    for (const auto& key : keys) jobs_.erase(key);
  }

  std::vector<json> status() {
    std::lock_guard lock(mutex_);
    std::vector<json> jobs;
    for (const auto& [key, job] : jobs_) jobs.push_back(describe(key, job));
    return jobs;
  }

  bool busy() {
    std::lock_guard lock(mutex_);
    return !running_.empty() || !queue_.empty();
  }

 private:
  bool waiting(const std::string& key) const { return std::find(queue_.begin(), queue_.end(), key) != queue_.end(); }

  json describe(const std::string& key, const Job& job) const {
    // `attempt` makes a retry that fails the same way at once a new event.
    json entry = {{"type", "pull"}, {"model", key}, {"attempt", job.attempt},
                  {"state", key == running_ && job.cancel ? "cancelling" : job.state},
                  {"done", job.done.load()}, {"total", job.total}};
    if (!job.precision->backend_file_set.empty()) {
      entry["model"] = logical_key(*job.model, *job.precision) + extras_suffix(job.extras);
      entry["download_id"] = key;
    }
    if (key == running_ && job.retrying) entry["retrying"] = true;
    if (!job.error.is_null()) entry["error"] = job.error;
    return entry;
  }

  void work(StopToken stop) {
    while (!stop.sleep_for(50ms)) {
      std::unique_lock lock(mutex_);
      if (queue_.empty()) continue;
      const auto key = running_ = queue_.front();
      queue_.pop_front();
      Job& job = jobs_.at(key);
      job.state = "downloading";
      job.cancel = false;
      job.retrying = false;
      job.error = nullptr;
      const auto files = job.precision->files;
      const auto extras = wanted_files(*job.model, *job.precision, job.extras);
      auto options = download_options(*job.model, *job.precision);
      // Files that were verified count at once, so the progress shows what is here and not a second check of all of it.
      options.reuse_verification = true;
      lock.unlock();
      options.interrupted = [&] { return job.cancel || stop.stop_requested(); };
      options.on_bytes = [&](std::uint64_t bytes) {
        if (job.done.exchange(bytes) != bytes) job.retrying = false;
      };
      options.on_retry = [&] { job.retrying = true; };
      std::string_view state = "done";
      json error;
      const auto started = Clock::now();
      try {
        pull_files(files_dir_, files, options);
        std::uint64_t before = download_size(files);
        for (const auto& extra : extras) {
          auto more = extra_options(*job.model, extra, options);
          more.on_bytes = [&, before](std::uint64_t bytes) { options.on_bytes(before + bytes); };
          pull_files(files_dir_, {extra.file}, more);
          before += download_size({extra.file});
        }
      } catch (const DownloadError& ex) {
        state = ex.interrupted ? "cancelled" : "failed";
        if (!ex.interrupted) error = {{"message", ex.what()}, {"hint", ex.hint}};
        if (ex.offline) error["code"] = "no_connection";
      } catch (const std::exception& ex) {
        state = "failed";
        error = {{"message", ex.what()}, {"hint", "check the router log and MULTIMODAL_HOME"}};
      }
      std::ostringstream line;
      line << "pull  model=" << key << "  state=" << state << "  time=" << std::fixed << std::setprecision(1)
           << Seconds(Clock::now() - started).count() << " s";
      if (!error.is_null()) line << "  " << error.at("message").get<std::string>();
      std::cerr << line.str() + '\n';
      lock.lock();
      if (state == "done" && job.total) job.done = job.total;  // a model that was ready reports no bytes
      job.state = waiting(key) ? "queued" : state;  // asked for again while it was being cancelled
      job.error = std::move(error);
      running_.clear();
    }
  }

  fs::path files_dir_;
  std::string encoder_;  // serve --text-encoder
  std::mutex mutex_;
  std::map<std::string, Job> jobs_;
  std::list<std::string> queue_;
  std::string running_;
  StopThread worker_;  // last: it uses the members above
};

struct RequestLog {
  Clock::time_point started = Clock::now();
  std::string model;
  std::string_view start = "-";
  fs::path runner_log;
  std::uintmax_t runner_log_start = 0;  // where the lines of this request begin
  std::string cut;  // why an answer that began with status 200 is not whole
  std::string hint, code;  // what to do about it, and which failure it was
  bool resizes_pictures = false;  // an edit by a model that gives every picture the side `output_resolution`
  std::function<std::string(bool loaded)> smaller_precision;  // for an out-of-memory hint, see smaller_precision_hint
  std::function<std::optional<bool>(bool gone)> ended;  // see runner_ended
  std::function<bool()> alive;  // whether the process of its runner is still there
};
thread_local RequestLog request_log;

// Whether this request's runner got no more memory, which often stands only in its log.
bool out_of_memory() { return runner_out_of_memory(request_log.runner_log, request_log.runner_log_start); }

// Whether this request, which failed, has a runner that is no good any more, so that the next request gets a new one.
// `cut`: its connection ended early. A runner that crashed can take connections for a moment longer.
// `gone`: a connection to it has just shown that, so it is not asked again. A runner that runs and does not answer,
// as on a busy computer, has not ended.
bool runner_ended(bool cut = false, bool gone = false) {
  if (!request_log.ended) return false;
  for (int attempt = 0; attempt < (cut ? 10 : 0); ++attempt, std::this_thread::sleep_for(20ms)) {
    const auto ended = request_log.ended(gone);
    if (!ended || *ended) return ended.value_or(false);
  }
  return request_log.ended(gone).value_or(false);
}

// The code of a failure. The first two promise that the next request gets a new runner.
std::string failure_code(bool ended, bool full) {
  return !ended ? "runner_error" : full ? "runner_out_of_memory" : "runner_unavailable";
}

// `hint`, and the smaller precision of this request's model that would fit, if there is one.
std::string memory_hint(std::string hint, bool loaded) {
  const auto named = request_log.smaller_precision ? request_log.smaller_precision(loaded) : "";
  if (named.empty()) return hint;
  return hint + (hint.ends_with('.') ? " " + named + "." : "; " + named);
}

std::string log_field(std::string_view value, size_t limit = 160) {
  std::string out(value.substr(0, limit));
  for (char& ch : out) {
    if (static_cast<unsigned char>(ch) < 32 || ch == 127) ch = '?';
  }
  return out.empty() ? "-" : out;
}

// The last requests that used a model or were refused, for GET /v1/requests. Never their text, sound or pictures.
struct RecentRequests {
  std::mutex mutex;
  std::list<json> list;
} recent;

void log_request(const httplib::Request& req, const httplib::Response& res, bool only_failures) {
  const auto elapsed = std::chrono::duration<double, std::milli>(Clock::now() - request_log.started);
  if (request_log.start != "-" || !request_log.cut.empty() || (res.status >= 400 && req.path.starts_with("/v1/"))) {
    const auto now = std::chrono::system_clock::now().time_since_epoch();
    json entry = {{"time", std::chrono::duration_cast<std::chrono::milliseconds>(now - elapsed).count()},
                  {"method", log_field(req.method)}, {"path", log_field(req.path)}, {"status", res.status},
                  {"ms", std::round(elapsed.count() * 10) / 10}};
    if (!request_log.model.empty()) entry["model"] = log_field(request_log.model);
    if (request_log.start != "-" && res.status < 400) entry["loaded"] = request_log.start == "cold";
    if (!request_log.cut.empty()) {
      entry["error"] = log_field(request_log.cut, 1000);  // an engine's message says what to change
      if (!request_log.hint.empty()) entry["hint"] = request_log.hint;
      if (!request_log.code.empty()) entry["code"] = request_log.code;
    } else if (res.status >= 400) {
      const auto body = json::parse(res.body, nullptr, false);
      if (body.is_object() && body.contains("error") && body["error"].is_object() && body["error"].value("message", json()).is_string())
        entry["error"] = log_field(body["error"]["message"].get<std::string>());
    }
    const std::lock_guard lock(recent.mutex);
    recent.list.push_front(std::move(entry));
    if (recent.list.size() > 100) recent.list.pop_back();
  }
  // The page asks for these by itself: an open list every two seconds, and a hidden tab every minute.
  if ((req.path == "/v1/requests" || req.path == "/health") && res.status == 200) return;
  if (only_failures && res.status < 400 && request_log.cut.empty()) {
    request_log = {};
    return;
  }
  std::ostringstream out;
  out << log_field(req.method) << ' ' << log_field(req.path)
      << "  model=" << log_field(request_log.model) << "  runner=" << request_log.start
      << "  status=" << res.status << "  time=" << std::fixed << std::setprecision(1) << elapsed.count() << " ms";
  if (!request_log.runner_log.empty() && res.status >= 500)
    out << "  log=" << log_field(request_log.runner_log.string());
  out << '\n';
  static std::mutex log_mutex;
  std::lock_guard lock(log_mutex);
  std::cerr << out.str();
  request_log = {};
}

// A note about how this server is used, which holds for many requests and is said for the first.
void say_once(const std::string& note) {
  static std::mutex mutex;
  static std::set<std::string> said;
  const std::lock_guard lock(mutex);
  if (said.insert(note).second) std::cerr << "note     " + note + '\n';
}

std::atomic_flag interrupted;

void on_signal(int) { interrupted.test_and_set(std::memory_order_relaxed); }


struct ForwardRequest {
    std::string target, body, content_type;
    // iPhone speech: the phone has no ffmpeg, so it returns PCM at `sample_rate` and the router encodes `encode`.
    std::string encode{};
    int sample_rate = 0;
    fs::path encoder_log{};
    json load{};  // load_options()
};


[[noreturn]] void invalid_proxy_input(std::string message, std::string hint, std::string param = {}) {
    throw ServeError{400, std::move(message), std::move(hint), "invalid_request", std::move(param)};
}

// validate_request speaks of the command line's flags. An API client set a param.
std::string api_words(std::string error) {
    for (const auto& [from, to] : {std::pair<std::string_view, std::string_view>{"unknown --set key", "unknown param"},
                                   {"Valid keys:", "Valid params:"}, {"--set ", ""}, {"--", ""}})
        if (const auto at = error.find(from); at != error.npos && (from != "--" || at == 0)) error.replace(at, from.size(), to);
    return error;
}

// A speech request may call a setting what the catalog calls it ("instructions"), and the runner reads it where the
// catalog's "server" says ("control.instruct"). A value of the wrong kind is refused here: some engines fail on it, and
// others drop it without a word.
void speech_params(const Model& model, std::string_view backend, json& body) {
    const auto see = "see accepted params at GET /v1/models/" + model.id;
    for (const auto& [name, param] : model.params) {
        const std::string server = param.server.empty() ? name : param.server;
        const bool inside = server.starts_with("control.");
        const auto field = inside ? server.substr(8) : server;
        // A name that the engine for this hardware does not take stays as it was sent: an OpenAI client's top_p for
        // Mithi on a graphics card has never been a reason to refuse.
        if (const auto own = body.find(name); server != name && own != body.end() && !own->is_null() && *own != "" &&
                                             param_on(param, backend).status != "unsupported") {
            auto value = *own;
            body.erase(name);
            auto& place = inside ? body["control"] : body;
            if (place.is_null()) place = json::object();
            if (!place.is_object()) continue;  // the server says what "control" must be
            if (place.contains(field) && place[field] != value)
                invalid_proxy_input(name + " and " + server + " are both set, to different values", "send one of the two", name);
            place[field] = std::move(value);
        }
        if (name == "voice") continue;  // also {"id": ...}, a saved voice or one of OpenAI's names
        const json* place = &body;
        if (inside) {
            const auto control = body.find("control");
            if (control == body.end()) continue;
            place = &*control;
        }
        if (!place->is_object() || !place->contains(field) || place->at(field).is_null()) continue;
        const auto& value = place->at(field);
        std::string wanted;
        if (param.type == "float" && !value.is_number()) wanted = "a number";
        else if (param.type == "int" && !value.is_number_integer()) wanted = "a whole number";
        else if (param.type == "bool" && !value.is_boolean()) wanted = "true or false";
        else if ((param.type == "string" || param.type == "enum") && !value.is_string()) wanted = "text";
        // Engines know more spellings of a language than an entry lists ("en-GB" for "en"), and answer for the rest.
        else if (param.type == "enum" && name != "language" && std::none_of(param.values.begin(), param.values.end(), [&](const std::string& known) {
                     return wire::case_ignore::equal(known, value.get_ref<const std::string&>());
                 })) {
            wanted = "one of ";
            for (const auto& known : param.values) wanted += (wanted.ends_with(' ') ? "" : ", ") + known;
        }
        if (!wanted.empty()) invalid_proxy_input(name + " must be " + wanted, see, name);
    }
}

// The iPhone runner app has no ffmpeg: ask it for PCM and encode mp3, opus, aac or flac on this computer.
void encode_on_host(ForwardRequest& forward, const Model& model, const httplib::Request& request) {
    if (model.kind != "speech" || forward.content_type != "application/json") return;
    // Accept: application/x-ndjson asks the speech route for its PCM event stream (server/src/server.cc), which
    // the phone already returns as is.
    if (request.get_header_value("Accept") == "application/x-ndjson") return;
    auto body = json::parse(forward.body, nullptr, false);
    if (!body.is_object()) return;
    std::string format;
    if (const auto value = body.find("response_format"); value == body.end() || value->is_null()) {
        // The speech route's own default (server/src/host.cc, as OpenAI's) is mp3; /v1/generate always names one.
        if (forward.target.starts_with("/v1/audio/speech")) format = "mp3";
    } else if (value->is_string()) {
        format = value->get<std::string>();
    }
    if (format != "mp3" && format != "opus" && format != "aac" && format != "flac") return;
    // A null stream_format keeps the server's default (audio), as server/src/host.cc accepts it.
    if (const auto stream_format = body.find("stream_format");
        stream_format != body.end() && stream_format->is_string() && *stream_format == "sse")
        invalid_proxy_input("server-sent events from the iPhone carry pcm or wav audio",
                            "use response_format pcm or wav with stream_format sse, or stream_format audio");
    body["response_format"] = "pcm";
    forward.body = body.dump();
    forward.encode = format;
    forward.sample_rate = model.outputs.value("sample_rate", 24000);
}

// Any audio that ffmpeg on this computer can read, as mono 16-bit WAV.
std::string wav_from(std::string_view bytes, int rate) {
    if (!ffmpeg_available(runner_ffmpeg_path()))
        throw ServeError{503, "ffmpeg was not found at " + runner_ffmpeg_path().string(),
                         "reinstall multimodal, or send 16-bit mono WAV", "decoder_unavailable"};
    static thread_local std::mt19937_64 rng(std::random_device{}());
    const auto stem = fs::temp_directory_path() / ("multimodal-upload-" + std::to_string(rng()));
    const fs::path input = stem.string() + ".in", output = stem.string() + ".wav";
    struct Cleanup {
        fs::path a, b;
        ~Cleanup() { std::error_code ignored; fs::remove(a, ignored); fs::remove(b, ignored); }
    } cleanup{input, output};
    {
        std::ofstream out(input, std::ios::binary);
        out.write(bytes.data(), static_cast<std::streamsize>(bytes.size()));
        if (!out) throw ServeError{500, "could not write the audio upload to " + input.string(), "check free disk space", "server_error"};
    }
    const auto result = run_tool({runner_ffmpeg_path().string(), "-nostdin", "-hide_banner", "-loglevel", "error", "-y",
                                  "-i", input.string(), "-ac", "1", "-ar", std::to_string(rate), "-c:a", "pcm_s16le", output.string()},
                                 std::chrono::seconds(600));
    std::ifstream in(output, std::ios::binary);
    if (result.code != 0 || !in) {
        auto detail = result.output.substr(0, result.output.find_last_not_of(" \r\n") + 1);
        throw ServeError{400, "could not decode the audio upload" + (detail.empty() ? std::string() : ": " + detail),
                         "send WAV, or audio that ffmpeg on this computer can read", "invalid_audio"};
    }
    return {std::istreambuf_iterator<char>(in), std::istreambuf_iterator<char>()};
}

// The iPhone runner app has no ffmpeg either for uploads: decode non-WAV audio to 16 kHz WAV (the rate speech
// recognition uses) on this computer.
void wav_file_for_phone(httplib::MultipartFormData& file) {
    const std::string_view bytes = file.content;
    if (bytes.size() >= 12 && bytes.substr(0, 4) == "RIFF" && bytes.substr(8, 4) == "WAVE") return;
    file.content = wav_from(bytes, 16000);
    if (file.content.size() > ((iphone::max_body_mb - 1) << 20))
        throw ServeError{413, "the audio is too long for the iPhone (" + std::to_string(file.content.size() >> 20) +
                                  " MiB as 16 kHz WAV; the limit is " + std::to_string(iphone::max_body_mb - 1) + " MiB, about 34 minutes)",
                         "send a shorter recording or split it", "request_too_large"};
    // Keeps the upload's name, which labels its transcript when a request has several files.
    file.filename = file.filename.empty() ? "audio.wav" : file.filename.substr(0, file.filename.rfind('.')) + ".wav";
    file.content_type = "audio/wav";
}

// Each audio upload of a transcription request, decoded to WAV for the iPhone.
void wav_upload_for_phone(httplib::MultipartFormDataItems& form) {
    for (auto& field : form) {
        if (field.name == "file") wav_file_for_phone(field);
    }
}

json proxy_json(const httplib::Request& request) {
    auto body = vc::parse_client_json(request.body);
    if (body.is_discarded()) {  // nested deeper than the engines read, or not JSON
        if (vc::json_deeper_than(request.body, 64))
            invalid_proxy_input("the JSON body is nested too deeply", "send at most 64 nested levels");
        invalid_proxy_input("the body is not valid JSON", "send a JSON object as the body");
    }
    if (!body.is_object()) invalid_proxy_input("expected a JSON object", "send a JSON object as the body");
    return body;
}

// "auto" is the same as naming no device.
std::string device_value(std::string value) { return value == "auto" ? std::string() : value; }

// The "device" that a request names, in its JSON body, its form or the first message of a WebSocket.
std::string named_device(const json& fields) {
    const auto found = fields.find("device");
    if (found == fields.end() || found->is_null()) return {};
    if (!found->is_string()) invalid_proxy_input("device must be a string", "see the devices at GET /v1/models", "device");
    return device_value(found->get<std::string>());
}

// The model that a request names, and in `device` the hardware, or "".
// Which files that only some settings need a download request also asks for: false, true for all of them, or the
// settings, such as {"language": "de"}.
json wants_extras(const httplib::Request& request) {
    if (request.is_multipart_form_data()) return false;
    const auto body = proxy_json(request);
    const auto value = body.find("extras");
    if (value == body.end() || value->is_null()) return false;
    if (value->is_boolean() || (value->is_object() && !value->empty() &&
                                std::ranges::all_of(*value, [](const json& setting) { return setting.is_primitive(); })))
      return *value;
    invalid_proxy_input("extras must be true, false or an object of settings", "send true, such as {\"language\": \"de\"}, or leave it out");
}

// A setting that selects no file, such as a misspelt name or "true" for true, would start a download that adds nothing.
void check_extras(const Model& model, const Precision& precision, const json& extras) {
    if (!extras.is_object()) return;
    for (const auto& [name, value] : extras.items())
        if (extra_files(model, precision, json{{name, value}}).empty())
            invalid_proxy_input(model.id + ":" + precision.tag + " has no file for " + name + " = " + value.dump(),
                                "see extras at GET /v1/models, or send true for all of them", "extras");
}

std::string request_model(const httplib::Request& request, std::string* device = nullptr) {
    if (request.method == "GET") {
        if (request.get_param_value_count("model") > 1)
            invalid_proxy_input("multiple model query parameters", "send exactly one model parameter");
        if (device) *device = device_value(request.get_param_value("device"));
        return request.get_param_value("model");
    }
    std::string model;
    if (request.is_multipart_form_data()) {
        const auto [begin, end] = request.files.equal_range("model");
        if (begin != end && std::next(begin) == end && begin->second.filename.empty())
            model = begin->second.content;
        if (device && request.has_file("device")) *device = device_value(request.get_file_value("device").content);
    } else {
        const auto body = proxy_json(request);
        if (const auto value = body.find("model"); value != body.end() && value->is_string())
            model = value->get<std::string>();
        if (device) *device = named_device(body);
    }
    if (model.empty())
        invalid_proxy_input("a single model ID is required", "choose a model from GET /v1/models");
    return model;
}

// `multimodal run` fills catalog defaults for the parameters a request leaves out (e.g. indic-conformer's language "hi");
// requests for speech and transcripts get the same, keyed by each parameter's server field. A size given in one form
// (size, or width/height) skips the defaults of the other, as in the CLI. control.* knobs keep the runner's own default
// (the same value), since OpenAI clients may set them through top-level aliases such as x_vector_only. Pictures and video
// get none: their backends derive missing dimensions from the request (output_resolution, the reference image), which a
// catalog default would override.
template <typename Has, typename Set>
void apply_param_defaults(const Model& model, const Has& has, const Set& set, const Precision* precision = nullptr) {
  const bool size = has("size"), axes = has("width") || has("height");
  for (const auto& [name, param] : model.params) {
    if (param.def.is_null()) continue;
    const auto field = param.server.empty() ? name : param.server;
    if (field.starts_with("control.")) continue;
    if ((size && (field == "width" || field == "height")) || (axes && field == "size")) continue;
    if (!has(field)) set(field, param_default(param, {}, precision));
  }
}

// The load_options() of a form or a query, where every value is text. `get` gives the text of a field that is there.
template <class Get>
json text_load_options(const Model& model, const Get& get) {
    auto fields = json::object();
    for (const auto& [name, param] : model.params)
        if (const std::optional<std::string> text = param.load ? get(param.server) : std::nullopt) {
            auto value = vc::parse_client_json(*text);
            if (value.is_discarded()) value = *text;
            if (const auto error = validate_request(model, json{{name, value}}, nullptr, {}); !error.empty())
                invalid_proxy_input(error, "see accepted params at GET /v1/models/" + model.id);
            fields[param.server] = std::move(value);
        }
    return fields;
}

// `recording` is a field of the request itself. It can be large, so it is copied once, into the finished body.
ForwardRequest multipart_proxy(std::string target, const httplib::MultipartFormDataItems& form,
                               const httplib::MultipartFormData* recording = nullptr) {
    std::vector<const httplib::MultipartFormData*> fields;
    if (recording) fields.push_back(recording);
    for (const auto& field : form) fields.push_back(&field);
    for (const auto* field : fields) {
        // A runner reads names between quotes and takes no escapes. A quote in a file name is sent on as %22, below.
        if (field->name.empty() || field->name.find_first_of("\r\n\"\\;") != std::string::npos ||
            field->filename.find_first_of("\r\n\\") != std::string::npos ||
            field->content_type.find_first_of("\r\n") != std::string::npos)
            invalid_proxy_input("invalid multipart metadata", "use valid form field names and filenames");
    }
    // cpp-httplib's boundary generator uses a shared random engine.
    static thread_local std::mt19937_64 rng(std::random_device{}());
    std::string boundary;
    do {
        boundary = "multimodal-" + std::to_string(rng());
    } while (std::any_of(fields.begin(), fields.end(), [&](const auto* field) {
        return field->content.find(boundary) != std::string::npos;
    }));
    std::string body;
    if (recording) body.reserve(recording->content.size() + 4096);
    for (const auto* field : fields) {
        auto filename = field->filename;
        for (auto at = filename.find('"'); at != std::string::npos; at = filename.find('"', at + 3))
            filename.replace(at, 1, "%22");  // as browsers write it
        body += httplib::detail::serialize_multipart_formdata_item_begin(
            httplib::MultipartFormData{field->name, {}, std::move(filename), field->content_type}, boundary);
        body += field->content;
        body += httplib::detail::serialize_multipart_formdata_item_end();
    }
    body += httplib::detail::serialize_multipart_formdata_finish(boundary);
    return {std::move(target), std::move(body), httplib::detail::serialize_multipart_formdata_get_content_type(boundary)};
}

constexpr size_t max_reference_bytes = (18u << 20) * 3 / 4;

// The OpenAI SDK and Open WebUI upload image edits as a form. The runner takes JSON with base64 images. `masks`: the
// model repaints only where a mask says.
json image_form(const httplib::Request& request, bool masks) {
    constexpr std::string_view typed[] = {"n", "width", "height", "steps", "seed", "noise_seed", "guidance_scale",
                                          "min_generation_area", "output_resolution", "prompt_upsampling", "boxes",
                                          "flow_shift", "sigmas", "stream", "output_compression",
                                          "max_sequence_length", "embed_settings", "strength",
                                          "mu", "std", "alpha", "snapback", "mask_only"};
    json body = json::object(), images = json::array();
    for (const auto& [name, field] : request.files) {
        if (name == "image" || name == "image[]") {
            images.push_back(httplib::detail::base64_encode(field.content));
        } else if (name == "device") {
            continue;  // the router's own field
        } else if (name == "mask") {
            if (!masks) invalid_proxy_input("masks are not supported", "describe the change in the prompt");
            body["mask"] = httplib::detail::base64_encode(field.content);
        } else if (!field.filename.empty()) {
            invalid_proxy_input("unexpected file field '" + name + "'", "send images in the image field");
        } else if (std::find(std::begin(typed), std::end(typed), name) != std::end(typed)) {
            auto value = vc::parse_client_json(field.content);
            body[name] = value.is_discarded() ? json(field.content) : std::move(value);
        } else {
            body[name] = field.content;
        }
    }
    if (!images.empty()) body["image"] = images.size() == 1 ? std::move(images[0]) : std::move(images);
    return body;
}

bool public_input_address(const std::string& address) {
    std::array<unsigned char, 16> bytes{};
    if (inet_pton(AF_INET, address.c_str(), bytes.data()) == 1) {
        const auto a = bytes[0], b = bytes[1], c = bytes[2];
        return a != 0 && a != 10 && a != 127 && a < 224 &&
               !(a == 100 && b >= 64 && b <= 127) && !(a == 169 && b == 254) &&
               !(a == 172 && b >= 16 && b <= 31) &&
               !(a == 192 && (b == 168 || (b == 0 && (c == 0 || c == 2)) || (b == 88 && c == 99))) &&
               !(a == 198 && (b == 18 || b == 19 || (b == 51 && c == 100))) &&
               !(a == 203 && b == 0 && c == 113) && address != "168.63.129.16";
    }
    // Global IPv6 unicast, excluding special-purpose, documentation and 6to4 ranges.
    return inet_pton(AF_INET6, address.c_str(), bytes.data()) == 1 && (bytes[0] & 0xe0) == 0x20 &&
           !(bytes[0] == 0x20 && (bytes[1] == 2 || (bytes[1] == 1 &&
             (bytes[2] <= 1 || (bytes[2] == 0x0d && bytes[3] == 0xb8))))) &&
           !(bytes[0] == 0x3f && bytes[1] == 0xff);
}

#ifndef CPPHTTPLIB_OPENSSL_SUPPORT
std::string curl_input_reference(const std::string& url, const std::string& pin, size_t limit) {
    // The parent also caps the pipe for curl versions that only check known content lengths.
    std::vector<std::string> args{"curl", "-q", "--silent", "--fail", "--globoff", "--noproxy", "*",
        "--proto", "=https", "--path-as-is", "--connect-timeout", "4", "--max-time", "10",
        "--max-filesize", std::to_string(limit), "--write-out", "%{http_code}", "--url", url};
    if (!pin.empty()) args.insert(args.end(), {"--resolve", pin});
    std::array<char, 16 * 1024> chunk{};
    std::string bytes;
#ifdef _WIN32
    vc::win::Child child;
    std::string error;
    if (!vc::win::spawn(args, &child, &error))
        invalid_proxy_input("could not start curl for this HTTPS input", "install curl or send base64");
    child.input.reset();
    bool ok = false;
    while (bytes.size() <= limit + 3) {
        DWORD count = 0;
        const auto status = vc::win::transfer(child.output.get(), chunk.data(), DWORD(chunk.size()), false, 12000, &count);
        if (status == ERROR_BROKEN_PIPE) {
            ok = true;
            break;
        }
        if (status != ERROR_SUCCESS || count == 0) break;
        bytes.append(chunk.data(), count);
    }
    child.output.reset();
    DWORD status = 1;
    if (!ok || WaitForSingleObject(child.process.get(), 12000) != WAIT_OBJECT_0) {
        TerminateProcess(child.process.get(), 1);
    } else {
        GetExitCodeProcess(child.process.get(), &status);
    }
#else
    int pipe[2];
    if (vc::pipe_cloexec(pipe) != 0)
        invalid_proxy_input("could not open curl output", "retry or send base64");
    posix_spawn_file_actions_t actions;
    int rc = posix_spawn_file_actions_init(&actions);
    const bool initialized = rc == 0;
    if (!rc) rc = posix_spawn_file_actions_addopen(&actions, STDIN_FILENO, "/dev/null", O_RDONLY, 0);
    if (!rc) rc = posix_spawn_file_actions_addopen(&actions, STDERR_FILENO, "/dev/null", O_WRONLY, 0);
    if (!rc) rc = posix_spawn_file_actions_adddup2(&actions, pipe[1], STDOUT_FILENO);
    std::vector<char*> argv;
    for (auto& arg : args) argv.push_back(arg.data());
    argv.push_back(nullptr);
    pid_t pid{};
    if (!rc) rc = vc::spawn_with_pipes(&pid, argv[0], &actions, argv.data(), environ, true);
    if (initialized) posix_spawn_file_actions_destroy(&actions);
    close(pipe[1]);
    if (rc != 0) {
        close(pipe[0]);
        invalid_proxy_input("could not start curl for this HTTPS input", "install curl or send base64");
    }
    ssize_t count = -1;
    while (bytes.size() <= limit + 3) {
        count = read(pipe[0], chunk.data(), chunk.size());
        if (count < 0 && errno == EINTR) continue;
        if (count <= 0) break;
        bytes.append(chunk.data(), size_t(count));
    }
    close(pipe[0]);
    if (count != 0) kill(pid, SIGKILL);
    int status{};
    pid_t waited;
    do { waited = waitpid(pid, &status, 0); } while (waited < 0 && errno == EINTR);
    if (waited != pid || !WIFEXITED(status)) status = 1;
#endif
    if (status != 0 || bytes.size() < 4 || bytes.size() > limit + 3 || bytes[bytes.size() - 3] != '2')
        invalid_proxy_input("could not download URL input", "use a direct public URL or send base64");
    bytes.resize(bytes.size() - 3);
    return bytes;
}
#endif

std::string fetch_input_reference(std::string_view url, size_t limit) {
    const bool tls = url.starts_with("https://");
    const auto invalid_url = [] {
        invalid_proxy_input("input URL must name a public HTTP or HTTPS resource", "use a direct URL without credentials or send base64");
    };
    if (url.size() > 16384 || !std::all_of(url.begin(), url.end(), [](unsigned char ch) {
        return ch > ' ' && ch < 127 && ch != '#' && ch != '\\';
    })) invalid_url();

    auto address = url.substr(tls ? 8 : 7);
    const auto path_at = address.find_first_of("/?");
    auto authority = address.substr(0, path_at);
    std::string target = path_at == address.npos ? "/" : std::string(address.substr(path_at));
    if (target.starts_with('?')) target.insert(0, "/");

    auto host = authority;
    std::string_view port;
    if (host.starts_with('[')) {
        const auto end = host.find(']');
        if (end == host.npos || (end + 1 < host.size() && host[end + 1] != ':')) invalid_url();
        if (end + 1 < host.size()) port = host.substr(end + 2);
        host = host.substr(1, end - 1);
        std::array<unsigned char, 16> ip{};
        if (inet_pton(AF_INET6, std::string(host).c_str(), ip.data()) != 1) invalid_url();
    } else {
        if (const auto colon = host.find(':'); colon != host.npos) {
            port = host.substr(colon + 1);
            host = host.substr(0, colon);
        }
        if (host.empty() || !std::all_of(host.begin(), host.end(), [](unsigned char c) {
            return (c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z') || (c >= '0' && c <= '9') || c == '.' || c == '-';
        })) invalid_url();
    }
    int port_number = tls ? 443 : 80;
    if (authority.ends_with(':')) invalid_url();
    if (!port.empty()) {
        const auto [end, error] = std::from_chars(port.data(), port.data() + port.size(), port_number);
        if (error != std::errc{} || end != port.data() + port.size() || port_number <= 0 || port_number > 65535)
            invalid_url();
    }

    const std::string hostname(host);
    std::vector<std::string> addresses;
    httplib::hosted_at(hostname, addresses);
    const auto ip = std::find_if(addresses.begin(), addresses.end(), public_input_address);
    if (ip == addresses.end()) invalid_url();
#ifndef CPPHTTPLIB_OPENSSL_SUPPORT
    if (tls) {
        const auto pinned = ip->find(':') == std::string::npos ? *ip : "[" + *ip + "]";
        // An IPv6 literal already fixes the connection address.
        const auto pin = hostname.find(':') == std::string::npos ? hostname + ":" + std::to_string(port_number) + ":" + pinned : "";
        return curl_input_reference(std::string(url), pin, limit);
    }
#endif
    const auto connect_host = hostname.find(':') == std::string::npos ? hostname : "[" + hostname + "]";
    httplib::Client client(std::string(tls ? "https://" : "http://") + connect_host + ":" + std::to_string(port_number));
    if (!client.is_valid())
        invalid_proxy_input("could not open a client for this input URL", "use a direct public URL or send base64");
    client.set_hostname_addr_map({{hostname, *ip}});
    client.set_follow_location(false);
    client.set_url_encode(false);
    client.set_connection_timeout(4);
    client.set_read_timeout(6);
    client.set_decompress(false);
    ConnectionDeadline deadline(client, 10s);
    std::string result;
    const auto response = client.Get(target, httplib::Headers{},
        [](const httplib::Response& head) { return head.status >= 200 && head.status < 300; },
        [&](const char* data, size_t size) {
            if (deadline.passed() || size > limit - result.size()) return false;
            result.append(data, size);
            return true;
        });
    if (!response || deadline.passed() || result.empty())
        invalid_proxy_input("could not download URL input", "use a direct public URL or send base64");
    return result;
}

std::string reference_bytes(const json& input, size_t& budget, size_t most = max_reference_bytes) {
    if (!input.is_string() || input.get_ref<const std::string&>().empty())
        invalid_proxy_input("input must be a nonempty base64 string or URL", "send base64 data or a public HTTP or HTTPS URL");
    std::string_view value = input.get_ref<const std::string&>();
    const auto limit = std::min(budget, most);
    std::string result;
    if (value.starts_with("http://") || value.starts_with("https://")) {
        result = fetch_input_reference(value, limit);
    } else {
        if (value.starts_with("data:")) {
            const auto comma = value.find(',');
            if (comma != value.npos && value.substr(0, comma).ends_with(";base64")) value.remove_prefix(comma + 1);
        }
        constexpr size_t piece = 8u << 20; // Limit of the native audio base64 decoder.
        if (value.size() > ((limit + 2) / 3) * 4)
            invalid_proxy_input("input exceeds the reference size limit", "send a smaller input");
        result.reserve(value.size() / 4 * 3);
        while (value.size() > piece) {
            const auto part = value.substr(0, piece);
            if (part.find('=') != part.npos || !vc::decode_reference_base64(part, result))
                invalid_proxy_input("invalid base64 input", "send standard padded base64 or a public HTTP or HTTPS URL");
            value.remove_prefix(piece);
        }
        if (!vc::decode_reference_base64(value, result))
            invalid_proxy_input("invalid base64 input", "send standard padded base64 or a public HTTP or HTTPS URL");
    }
    if (result.size() > limit)
        invalid_proxy_input("input exceeds the reference size limit", "send a smaller input");
    budget -= result.size();
    return result;
}

std::string proxy_input_field(const Model& model, const std::string& role) {
    const auto& description = model.inputs.at(role);
    if (description.contains("server")) return description.at("server").get<std::string>();
    if (description.value("main", false)) {
        if (model.kind == "speech") return "input";
        if (model.kind == "transcription") return "file";
        return "prompt";
    }
    if (role == "ref_audio" || role == "reference_audio")
        return model.kind == "speech" ? "reference_audio_b64" : "audio_reference";
    if (role == "ref_text") return "reference_text";
    if (role == "first_frame" || role == "ref_image" || role == "reference_image") return "image";
    if (role == "last_frame") return "end_image";
    return role;
}

std::string proxy_text(const json& value) {
    return value.is_string() ? value.get<std::string>() : value.dump();
}

// A recording to save as a voice, in the form every model that copies a voice takes: mono 16-bit WAV, up to a minute.
std::string voice_recording(const std::string& bytes) {
    std::vector<float> sound;
    std::string error;
    int rate = 0;
    if (!vc::decode_wav(bytes, &sound, &rate, &error) || !error.empty() || rate < 8000 || rate > 48000)
        vc::decode_wav(wav_from(bytes, 24000), &sound, &rate, &error);
    const double seconds = rate > 0 ? static_cast<double>(sound.size()) / rate : 0;
    if (seconds < 1 || seconds > 60)
        invalid_proxy_input("the recording must be 1 to 60 seconds long", "5 to 30 seconds of one person works best");
    std::string wav = vc::wav_header(rate, static_cast<std::uint32_t>(sound.size() * 2));
    for (const float value : sound) {
        const auto sample = static_cast<std::uint16_t>(std::clamp(std::lround(value * 32768.0f), -32768l, 32767l));
        wav += {static_cast<char>(sample & 0xff), static_cast<char>(sample >> 8)};
    }
    return wav;
}

bool loopback_origin(std::string_view origin);
std::string_view authority_host(std::string_view authority);

// Docker Desktop gives containers this name for the computer that runs them.
bool from_container(const httplib::Request& request) {
    return wire::case_ignore::equal(std::string(authority_host(request.get_header_value("Host"))), "host.docker.internal");
}

// A page named with --allow-origin or an app in a container, rather than this computer itself.
bool named_page(const httplib::Request& request) {
    return from_container(request) ||
           (request.has_header("Origin") && !loopback_origin(request.get_header_value("Origin")));
}

// A voice belongs to a person. A server on a network address does not list saved voices or speak with them, and
// neither does it for a page named with --allow-origin.
bool saved_voices_on = true;

bool precision_voices(const Model& model) {
    return std::any_of(model.precisions.begin(), model.precisions.end(),
                       [](const auto& entry) { return !entry.second.voices.empty(); });
}

// The recording and the words of the saved voice that `fields` names, for a model that copies voices.
std::optional<std::pair<std::string, std::string>> saved_for(const httplib::Request& request, const Model& model,
                                                             const json& fields) {
    auto voice = fields.find("voice");
    if (!saved_voices_on || named_page(request) || voice == fields.end() || voice_fields(model).audio.empty()) return std::nullopt;
    const auto& id = voice->is_object() && voice->contains("id") ? voice->at("id") : *voice;
    const auto name = id.is_string() ? id.get<std::string>() : "";
    if (built_in_voice(model, name)) return std::nullopt;
    const auto saved = saved_voice(name);
    if (!saved) return std::nullopt;
    std::ifstream file(saved->audio, std::ios::binary);
    return std::pair{std::string(std::istreambuf_iterator<char>(file), {}), saved->words};
}

bool video_bytes(const std::string& encoded);

// Refuses a recording that this model cannot copy, before the model is loaded.
void check_recording(const Model& model, const Precision& precision, const json& fields) {
    const auto recording = fields.find("reference_audio_b64");
    if (recording == fields.end() || !recording->is_string()) return;
    std::string wav;
    if (!vc::decode_reference_base64(recording->get_ref<const std::string&>(), wav)) wav.clear();
    const auto words = fields.find("reference_text");
    if (const auto problem = recording_problem(model, precision, wav, words != fields.end() && words->is_string() &&
            words->get_ref<const std::string&>().find_first_not_of(" \t\r\n") != std::string::npos))
        invalid_proxy_input(problem->error, problem->hint);
}

// Whether a speech request brings a recording to copy, or names a saved voice.
bool copies_voice(const httplib::Request& request, const Model& model) {
    const bool generic = request.path == "/v1/generate";
    if (request.method != "POST" || (!generic && request.path != "/v1/audio/speech")) return false;
    const auto body = proxy_json(request);
    const auto inputs = generic ? body.value("inputs", json()) : body;
    const auto fields = generic ? body.value("params", json()) : body;
    return inputs.contains(generic ? voice_fields(model).audio : "reference_audio_b64") ||
           (fields.is_object() && saved_for(request, model, fields));
}

ForwardRequest generic_request(const httplib::Request& request, const Model& model, const Precision& precision,
                               std::string_view backend, bool phone) {
    const auto body = proxy_json(request);
    auto inputs = body.value("inputs", json::object());
    const auto given = body.value("params", json::object());
    if (!inputs.is_object() || !given.is_object())
        invalid_proxy_input("inputs and params must be JSON objects", "send inputs by role and params by name",
                            inputs.is_object() ? "params" : "inputs");
    if (model.kind == "image" || model.kind == "video" || model.kind == "upscale") {
        static constexpr std::array accepted{"model", "task", "prompt", "inputs", "params", "device", "offload", "threads", "preview"};
        for (const auto& [key, value] : body.items()) {
            const bool no_effect = value.is_null() || key == "user" || (key == "stream" && value == false) ||
                                   (key == "n" && value == 1) || (key == "response_format" && value == "b64_json") ||
                                   (key == "text_encoder" && model.kind == "image" && !model.text_encoders.empty());
            if (!no_effect && std::find(accepted.begin(), accepted.end(), key) == accepted.end())
                invalid_proxy_input("'" + key + "' is not a field of this request",
                                    "send settings in params and files in inputs; see GET /v1/models/" + model.id, key);
        }
    }
    if (body.contains("preview") && !body["preview"].is_null() && !body["preview"].is_boolean())
        invalid_proxy_input("preview must be a boolean", "use preview: true or leave preview out", "preview");
    const bool preview = body.contains("preview") && !body["preview"].is_null() && body["preview"].get<bool>();
    auto params = json::object();
    for (const auto& [key, value] : given.items()) {
        if (!params.emplace(param_name(model, key), value).second)
            invalid_proxy_input("'" + key + "' sets a param that is already set under its other name", "send one of the two", key);
    }
    if (model.manifest.contains("voice_catalog")) use_listed_voice(model, params, &precision);

    for (auto field : {"task", "prompt"}) {
        if (body.contains(field) && !body.at(field).is_string())
            invalid_proxy_input(std::string(field) + " must be a string", "see GET /v1/models/" + model.id, field);
    }
    std::string task = body.value("task", "");
    const auto prompt = body.value("prompt", "");
    const bool speech = model.kind == "speech";
    const bool asr = model.kind == "transcription";
    std::string target = model.route;
    json fields = {{"model", model.server_model}};

    const auto copied = voice_fields(model);
    if (const auto voice = saved_for(request, model, params)) {
        params.erase("voice");
        if (!inputs.contains(copied.audio)) {  // else the recording of this request comes first
            inputs[copied.audio] = httplib::detail::base64_encode(voice->first);
            const bool words = params.contains(copied.words) || inputs.contains(copied.words_input);
            if (!words && !voice->second.empty() && !copied.words.empty()) params[copied.words] = voice->second;
            if (!words && voice->second.empty() && !copied.sound_only.empty()) params.emplace(copied.sound_only, true);
        }
    }

    // These go to the runner as they are. So do the names that OpenAI's speech clients send, where the model's catalog
    // entry does not list them: the runner answers for them as on POST /v1/audio/speech.
    for (const std::string_view key : {"stream", "response_format", "stream_format", "voice", "speed", "instructions", "language"}) {
        const bool openai = key == "voice" || key == "speed" || key == "instructions" || key == "language";
        if (openai && (!speech || model.params.contains(std::string(key)))) continue;
        if (auto found = params.find(key); found != params.end()) {
            fields[key] = std::move(*found);
            params.erase(found);
        }
    }
    if (fields.contains("stream") && !fields["stream"].is_boolean())
        invalid_proxy_input("stream must be true or false", "use a boolean stream", "stream");
    for (const auto* key : {"response_format", "stream_format"})
        if (fields.contains(key) && !fields[key].is_string())
            invalid_proxy_input(std::string(key) + " must be a string", "use a format's name", key);
    const bool streaming = fields.value("stream", false);
    // Every image and video model can stream its progress.
    if (streaming && !precision.stream && (speech || asr))
        invalid_proxy_input("this model does not support streamed output", "omit stream for a buffered response", "stream");
    if (fields.contains("stream_format") && (!speech || (fields["stream_format"] != "audio" && fields["stream_format"] != "sse")))
        invalid_proxy_input("unsupported stream_format: use audio or sse", "speech accepts audio or sse", "stream_format");

    if (task.empty() && !model.tasks.empty()) {
        task = model.tasks.front();
        if (model.kind == "video") {
            bool image = false, end_image = false, audio = false, source = false;
            for (const auto& [role, value] : inputs.items()) {
                if (!model.inputs.contains(role)) continue;
                const auto field = proxy_input_field(model, role);
                image |= field == "image";
                end_image |= field == "end_image";
                audio |= field == "audio_reference";
                source |= field == "video_reference";
            }
            task = source ? "retake" : audio ? "a2v" : end_image ? (image ? "flf2v" : "e2v") : image ? "i2v" : "t2v";
        } else {
            // A task-specific input implies its first supported task when omitted.
            for (const auto& [role, value] : inputs.items()) {
                const auto descriptor = model.inputs.find(role);
                if (descriptor == model.inputs.end() || !descriptor->contains("tasks")) continue;
                const auto& tasks = descriptor->at("tasks");
                if (tasks.is_array() && !tasks.empty() && std::find(tasks.begin(), tasks.end(), task) == tasks.end()) {
                    task = tasks.front().get<std::string>();
                    break;
                }
            }
        }
    }

    if (preview) {
        const bool picture = model.kind == "image" && task == "t2i" && target == "/v1/images/generations" &&
                             (model.server_model == "flux-2-klein-4b" || model.server_model == "flux-3-image-klein" ||
                              model.server_model == "z-image-turbo" || model.server_model == "qwen-image-2.1" ||
                              model.server_model == "qwen-image-2.1-turbo");
        const bool clip = model.kind == "video" && task == "t2v" && target == "/v1/clips" &&
                          (model.server_model == "wan2.2-ti2v-5b" || model.server_model == "ltx-2.5-dev" ||
                           model.server_model == "ltx-2.5-distilled");
        if (!streaming || (!picture && !clip) || (!inputs.empty() && (inputs.size() != 1 || !inputs.contains("prompt"))))
            invalid_proxy_input("previews require streamed text to image with FLUX.2 Klein 4B, FLUX.3 Image Klein, Z-Image Turbo, "
                                "Qwen Image 2.1 or Qwen Image 2.1 Turbo, "
                                "or text to video with Wan2.2 TI2V-5B or LTX-2.5",
                                "set params.stream to true and leave out references and masks", "preview");
        fields["preview"] = true;
    }

    // The catalog accepts local paths too. Preserve input cardinality without
    // passing untrusted URL or base64 strings to its local file check.
    json present = json::object();
    for (const auto& [role, value] : inputs.items()) {
        if (value.is_array()) present[role] = std::vector<std::string>(value.size(), ".");
        else present[role] = ".";
    }
    for (const auto& [role, info] : model.inputs.items()) {
        if (!asr && !prompt.empty() && info.value("main", false)) present[role] = ".";
        const auto required_on = info.value("required_on", std::vector<std::string>{});
        if (!present.contains(role) && std::find(required_on.begin(), required_on.end(), task) != required_on.end())
            invalid_proxy_input("missing required input '" + role + "'", "send inputs." + role + " as base64 or a public URL",
                                role);
    }
    std::string refused_field;
    if (const auto error = validate_request(model, params, present, task, &precision, backend, &refused_field); !error.empty())
        invalid_proxy_input(api_words(error), "see accepted tasks, inputs and params at GET /v1/models/" + model.id, refused_field);
    for (const auto& [key, value] : params.items()) {
        const auto& param = model.params.at(key);
        const auto& field = param.server.empty() ? key : param.server;
        if (field.starts_with("control.")) fields["control"][field.substr(8)] = value;
        else fields[field] = value;
    }

    const auto formats = model.outputs.value("formats", json::array());
    if (speech || asr) {
        auto format = fields.value("response_format",
            speech && streaming ? "pcm" : model.outputs.value("default", speech ? "wav" : "json"));
        if (asr && format == "txt") format = "text";
        if (!formats.empty() && std::find(formats.begin(), formats.end(), format) == formats.end() &&
            !(asr && format == "text" && std::find(formats.begin(), formats.end(), "txt") != formats.end())) {
            std::string known;
            for (const auto& listed : formats) known += (known.empty() ? "" : ", ") + proxy_text(listed);
            invalid_proxy_input("unsupported response_format: use one of " + known,
                                "see supported formats at GET /v1/models/" + model.id, "response_format");
        }
        fields["response_format"] = std::move(format);
    } else if (fields.contains("response_format") && fields["response_format"] != "b64_json") {
        invalid_proxy_input("unsupported response_format: use b64_json", "image and video routes return b64_json",
                            "response_format");
    }

    std::string audio;
    const std::string text_field = speech ? "input" : "prompt";
    if (!prompt.empty()) fields[asr ? "prompt" : text_field] = prompt;
    size_t budget = 18u << 20;
    std::string reading;  // the input that a refusal here is about
    try {
        for (const auto& [role, value] : inputs.items()) {
            reading = role;
            const auto field = proxy_input_field(model, role);
            if (fields.contains(field) || (field == "file" && !audio.empty()))
                invalid_proxy_input("multiple values for '" + field + "'", "send the value once in prompt, inputs, or params", field);
            if (asr && field == "file") {
                audio = reference_bytes(value, budget);
            } else if (field == "input" || field == "prompt" || field == "reference_text") {
                auto text = reference_bytes(value, budget);
                if (text.find('\0') != std::string::npos)
                    invalid_proxy_input("invalid text input", "encode UTF-8 text as base64 or provide a text URL", role);
                fields[field] = std::move(text);
            } else if (model.kind == "image" && field == "image" && value.is_array()) {
                if (value.empty()) invalid_proxy_input("at least one reference image is required", "send base64 reference images", role);
                fields[field] = json::array();
                for (const auto& item : value) fields[field].push_back(httplib::detail::base64_encode(reference_bytes(item, budget, budget)));
            } else {
                const bool picture = field == "image" || field == "end_image" || field == "mask" ||
                                     field == "video_reference";  // the large ones
                fields[field] = httplib::detail::base64_encode(reference_bytes(value, budget, picture ? budget : max_reference_bytes));
            }
        }
    } catch (ServeError& ex) {
        if (ex.param.empty()) ex.param = reading;
        throw;
    }
    if (speech || asr)
        apply_param_defaults(model, [&](const std::string& field) { return fields.contains(field); },
            [&](const std::string& field, const json& value) { fields[field] = value; }, &precision);
    if (asr) {
        if (fields.contains("diarizer"))
            invalid_proxy_input("speaker labels need the transcription route", "send diarizer to POST /v1/audio/transcriptions",
                                "diarizer");
        if (audio.empty())
            invalid_proxy_input("an audio input is required", "send inputs.audio as base64 or a public URL", "audio");
        if (task == "translate" || task == "translation") target = "/v1/audio/translations";
        httplib::MultipartFormDataItems form{{"file", std::move(audio), "audio", "application/octet-stream"}};
        for (const auto& [key, value] : fields.items()) {
            if (key == "timestamp_granularities" || key == "timestamp_granularities[]") {
                for (const auto& timestamp : value) form.push_back({"timestamp_granularities[]", proxy_text(timestamp), {}, {}});
            } else {
                form.push_back({key, proxy_text(value), {}, {}});
            }
        }
        if (phone) wav_upload_for_phone(form);
        auto forward = multipart_proxy(std::move(target), form);
        forward.load = load_options(model, fields);
        return forward;
    }
    const bool wordless = model.kind == "image" && !model.inputs.contains("prompt");
    if (model.kind == "upscale") {  // a picture or a video, and no prompt
        if (!fields.contains("image")) invalid_proxy_input("a picture or video is required", "send inputs.image", "inputs");
        if (video_bytes(fields["image"].get_ref<const std::string&>())) {
            fields["video"] = std::move(fields["image"]);
            fields.erase("image");
            fields.erase("prompt");
            target = "/v1/videos/upscale";
        }
    }
    else if (!wordless && (!fields.contains(text_field) || fields[text_field] == ""))
        invalid_proxy_input("a prompt is required", "send a nonempty prompt or the model's main text input", "prompt");
    if (model.kind == "image" && fields.contains("image")) target = "/v1/images/edits";
    if (model.kind == "video" && !task.empty()) fields["task"] = task;
    if (speech) check_recording(model, precision, fields);
    try {
        ForwardRequest forward{std::move(target), fields.dump(), "application/json"};
        forward.load = load_options(model, fields);
        return forward;
    } catch (const json::type_error&) {
        invalid_proxy_input("invalid text input", "encode UTF-8 text as base64 or provide a text URL");
    }
}

// Whether base64 data starts as a video container does: MP4 or MOV, Matroska or WebM, AVI, FLV or GIF.
bool video_bytes(const std::string& encoded) {
    const auto start = httplib::detail::base64_encode("\x1a\x45\xdf");
    if (encoded.starts_with(start) || encoded.starts_with("R0lGOD") || encoded.starts_with("RkxW")) return true;  // Matroska, GIF, FLV
    if (encoded.size() < 16) return false;
    if (encoded.compare(6, 4, "Z0eX") == 0) return true;  // "ftyp" at byte 4
    return encoded.starts_with("UklGR") && encoded.compare(11, 5, "BVkkg") == 0;  // RIFF....AVI
}

// One more field in a forwarded multipart body.
void add_form_field(ForwardRequest& forward, const std::string& name, const std::string& value) {
    const auto boundary = forward.content_type.substr(forward.content_type.find("boundary=") + 9);
    const auto finish = httplib::detail::serialize_multipart_formdata_finish(boundary);
    forward.body.resize(forward.body.size() - finish.size());
    forward.body += httplib::detail::serialize_multipart_formdata_item_begin(httplib::MultipartFormData{name, "", "", ""}, boundary) + value +
                    httplib::detail::serialize_multipart_formdata_item_end() + finish;
}

// Select a regular file placed there by the operator. Only use paths from
// the directory itself, never a path constructed from the request.
fs::path whisper_weights(const httplib::Request& request, const Model& model, std::string& declared) {
    const auto field = request.files.find("weights");
    if (field == request.files.end()) return {};
    if (model.id != "whisper-turbo" ||
        (request.path != "/v1/audio/transcriptions" && request.path != "/v1/audio/translations"))
        invalid_proxy_input("weights requires a Whisper Turbo recording", "use whisper-turbo on /v1/audio/transcriptions");
    const auto& name = field->second.content;
    if (request.files.count("weights") != 1 || !field->second.filename.empty() ||
        !name.ends_with(".gguf") || !valid_voice_name(name))
        invalid_proxy_input("weights must name one GGUF file", "give a file name from addons, without a path");
    const auto dir = user_data_dir() / "addons";
    std::error_code error;
    if (fs::is_directory(fs::symlink_status(dir, error))) {
        for (fs::directory_iterator it(dir, error), end; !error && it != end; it.increment(error)) {
            if (utf8(it->path().filename()) != name || !fs::is_regular_file(it->symlink_status(error))) continue;
            std::ifstream file(it->path(), std::ios::binary);
            if (!file) break;
            auto metadata = local_metadata(file, "whisper");
            if (!metadata.other_architecture.empty())
                invalid_proxy_input("the GGUF declares a different model architecture", "choose a Whisper Turbo GGUF");
            declared = std::move(metadata.precision);
            return it->path();
        }
    }
    invalid_proxy_input("cannot read the requested Whisper weights", "put a regular GGUF file in the server's addons directory");
}

// The most CPU threads that a request may ask for: what the server may use, up to what every runner takes.
int max_threads() { return static_cast<int>(std::min(vc::platform::usable_cpus(), 128u)); }

// "threads" of a request, as `multimodal run --threads`: in the query (a talk names it there), a form or a JSON body.
int thread_field(const httplib::Request& request) {
    std::string text;
    if (request.has_param("threads")) {
        text = request.get_param_value("threads");
    } else if (request.is_multipart_form_data()) {
        if (request.has_file("threads")) text = request.get_file_value("threads").content;
    } else {
        const auto body = json::parse(request.body, nullptr, false);
        const auto found = body.is_object() ? body.find("threads") : body.end();
        if (!body.is_object() || found == body.end() || found->is_null()) return 0;
        text = found->is_string() ? found->get<std::string>() : found->dump();
    }
    if (text.empty()) return 0;
    int count = 0;
    const auto [end, error] = std::from_chars(text.data(), text.data() + text.size(), count);
    if (error != std::errc() || end != text.data() + text.size() || count < 1 || count > max_threads())
        invalid_proxy_input("threads must be a whole number from 1 to " + std::to_string(max_threads()),
                            "leave it out for the model's own count", "threads");
    return count;
}

// A field that chooses the runner, text_encoder or offload, in a form or a JSON body.
std::string runner_field(const httplib::Request& request, const std::string& name) {
    if (request.is_multipart_form_data())
        return request.has_file(name) ? request.get_file_value(name).content : std::string();
    const auto body = json::parse(request.body, nullptr, false);
    const auto found = body.is_object() ? body.find(name) : body.end();
    if (!body.is_object() || found == body.end() || found->is_null()) return {};
    if (!found->is_string()) invalid_proxy_input(name + " must be a string", name == "offload" ? "use auto or a size such as 8GB" : "see the model at multimodal show");
    return found->get<std::string>();
}

std::string speech_catalog_voice(const httplib::Request& request, const json* session) {
    if (request.method == "GET" && (!session || !session->contains("voice"))) return request.get_param_value("voice");
    const auto body = session ? *session : proxy_json(request);
    const auto fields = request.path == "/v1/generate" ? body.value("params", json::object()) : body;
    const auto voice = fields.is_object() ? fields.find("voice") : fields.end();
    if (voice == fields.end() || voice->is_null()) return {};
    if (voice->is_string()) return voice->get<std::string>();
    if (request.path != "/v1/generate" && voice->is_object() && voice->contains("id") && voice->at("id").is_string())
        return voice->at("id").get<std::string>();
    invalid_proxy_input("voice must name a voice ID", "see GET /v1/audio/voices", "voice");
}

ForwardRequest map_request(const httplib::Request& request, const Model& model, const Precision& precision,
                           std::string_view backend, bool phone, size_t max_body) {
    if (request.path == "/v1/generate") return generic_request(request, model, precision, backend, phone);
    const std::string_view path = request.path;
    const auto query_at = request.target.find('?');
    const std::string_view parameters = query_at == request.target.npos
        ? std::string_view{} : std::string_view(request.target).substr(query_at + 1);
    std::string target(path);
    if (!parameters.empty()) {
        target += '?';
        target += parameters;
    }
    const bool speech = path == "/v1/audio/speech" || path == "/v1/audio/speech/stream";
    const bool asr = path == "/v1/audio/transcriptions" || path == "/v1/audio/translations" ||
                     path == "/v1/audio/alignments" || path == "/v1/audio/transcriptions/stream" || path == "/v1/realtime";
    const bool image = path == "/v1/images/generations" || path == "/v1/images/edits";
    const bool music = path == "/v1/audio/music";
    const bool upscale = path == "/v1/images/upscale" || path == "/v1/videos/upscale";
    if ((speech && model.kind != "speech") || (asr && model.kind != "transcription") ||
        (image && model.kind != "image") || (music && model.kind != "music") || (upscale && model.kind != "upscale") ||
        (!speech && !asr && !image && !music && !upscale && model.kind != "video"))
        invalid_proxy_input("model '" + model.id + "' cannot serve this route", "see the model's route at GET /v1/models/" + model.id,
                            "model");

    if (request.method == "GET") {
        std::string upstream = std::string(path) + "?model=" + model.server_model;
        if (!parameters.empty()) {
            auto query = parameters;
            while (!query.empty()) {
                const auto amp = query.find('&');
                const auto part = query.substr(0, amp);
                const auto key = part.substr(0, part.find('='));
                const auto decoded = httplib::detail::decode_url(std::string(key), true);
                if (!part.empty() && decoded != "model" && decoded != "device") {
                    upstream += '&';
                    upstream += part;
                }
                if (amp == query.npos) break;
                query.remove_prefix(amp + 1);
            }
        }
        ForwardRequest forward{std::move(upstream), {}, {}};
        forward.load = text_load_options(model, [&](const std::string& field) {
            return request.has_param(field) ? std::optional(request.get_param_value(field)) : std::nullopt;
        });
        return forward;
    }
    if (path == "/v1/videos") target.replace(0, path.size(), "/v1/clips");
    if (asr) {
        if (!request.is_multipart_form_data())
            invalid_proxy_input("transcription requires multipart/form-data", "send model and file as form fields");
        const auto file = request.files.find("file");
        if (file == request.files.end())
            invalid_proxy_input("an audio file is required", "send the audio upload in the file form field");
        if (file->second.content.empty())
            invalid_proxy_input("the audio file is empty", "send the audio upload in the file form field");
        httplib::MultipartFormDataItems form;
        const httplib::MultipartFormData* recording = nullptr;
        for (const auto& [key, field] : request.files) {
            // speaker_turns is what this router adds after running the diarizer; a client names the diarizer instead.
            if (key == "device" || key == "offload" || key == "threads" || key == "diarizer" || key == "speaker_turns" ||
                key == "weights" || key == "precision_selector") continue;
            if (key == "file" && !phone && !recording) { recording = &field; continue; }
            form.push_back(field);
            if (key == "model") form.back().content = model.server_model;
        }
        if (request.get_file_value("model").content.find(':') != std::string::npos)
            form.push_back({"precision_selector", model.id + ":" + precision.tag, "", ""});
        apply_param_defaults(model, [&](const std::string& field) { return request.files.count(field) > 0; },
            [&](const std::string& field, const json& value) {
                form.push_back({field, value.is_string() ? value.get<std::string>() : value.dump(), "", ""});
            });
        if (phone) wav_upload_for_phone(form);
        auto forward = multipart_proxy(std::move(target), form, recording);
        forward.load = text_load_options(model, [&](const std::string& field) {
            return request.has_file(field) ? std::optional(request.get_file_value(field).content) : std::nullopt;
        });
        return forward;
    }
    auto body = image && request.is_multipart_form_data() ? image_form(request, model.inputs.contains("mask"))
                                                           : proxy_json(request);
    body["model"] = model.server_model;
    body.erase("device");
    body.erase("text_encoder");  // these two chose the runner
    body.erase("offload");
    body.erase("threads");
    if (speech) {
        speech_params(model, backend, body);
        if (!precision.voice.empty()) body["voice"] = precision.voice;
    }
    if (const auto voice = speech ? saved_for(request, model, body) : std::nullopt) {
        const auto copied = voice_fields(model);
        body.erase("voice");
        if (!body.contains("reference_audio_b64")) {  // else the recording of this request comes first
            body["reference_audio_b64"] = httplib::detail::base64_encode(voice->first);
            if (!voice->second.empty() && !copied.words.empty()) body.emplace("reference_text", voice->second);
            else if (voice->second.empty() && !copied.sound_only.empty() && !body.contains("reference_text") &&
                     body.value("control", json::object()).is_object())
                body["control"].emplace("x_vector_only_mode", true);
        }
    }
    if (speech && precision_voices(model) && body.contains("voice")) {
        const auto& voice = body.at("voice");
        const auto& id = voice.is_object() && voice.contains("id") ? voice.at("id") : voice;
        if (id.is_string()) {
            const auto& name = id.get_ref<const std::string&>();
            const auto& preset = model.params.at("voice").def;
            // The GGUF runner accepts "default" and its preset names in any case. Keep the client's spelling
            // on this route. Ternary preset names are exact.
            const bool any_case = precision.tag != "ternary";
            auto known = name;
            if (any_case)
                for (const auto& listed : precision.voices)
                    if (wire::case_ignore::equal(name, listed)) known = listed;
            const bool use_default = any_case && (wire::case_ignore::equal(name, "default") ||
                (preset.is_string() && wire::case_ignore::equal(name, preset.get_ref<const std::string&>())));
            if (!name.empty() && !use_default && !vc::openai_voice(name)) {
                if (const auto error = validate_request(model, json{{"voice", known}}, nullptr, {}, &precision); !error.empty())
                    invalid_proxy_input(api_words(error), "see GET /v1/audio/voices?model=" + model.id + ":" + precision.tag, "voice");
            }
        }
    }
    if (speech) {
        check_recording(model, precision, body);
        // Some engines answer a value that they refuse as if they had failed. Every other number goes to the engine,
        // also one that /v1/generate does not take: programs that speak OpenAI's language send what they always sent.
        for (const auto& [name, param] : model.params) {
            const bool inside = param.server.starts_with("control.");
            if (inside && !body.contains("control")) continue;  // beside "control" the engine ignores it
            const auto& given = inside ? body["control"] : body;
            const auto value = given.is_object() ? given.find(inside ? param.server.substr(8) : param.server) : given.end();
            if (!given.is_object() || value == given.end() || !value->is_number()) continue;
            if (param.type == "int" && !value->is_number_integer()) continue;  // the engine's to judge
            auto error = engine_error(model, param, *value, backend);
            if (error.starts_with("--set ")) error.erase(0, 6);
            if (!error.empty()) {
                throw ServeError{400, std::move(error), "see accepted params at GET /v1/models/" + model.id,
                                 "invalid_request", inside ? param.server.substr(8) : param.server};
            }
        }
        apply_param_defaults(model, [&](const std::string& field) { return body.contains(field); },
            [&](const std::string& field, const json& value) { body[field] = value; }, &precision);
    }
    // OpenAI's "auto" size leaves the choice to the model, as omitting it does.
    if (const auto size = body.find("size"); image && size != body.end() && *size == "auto") body.erase(size);
    if (const auto error = video_size_error(model, body, backend); !error.empty())
        invalid_proxy_input(error, "see accepted params at GET /v1/models/" + model.id);
    std::string content;
    try {
        content = body.dump();
    } catch (const json::type_error&) {
        invalid_proxy_input("form fields must be UTF-8 text", "encode the prompt as UTF-8");
    }
    if (content.size() > max_body)
        throw ServeError{413, "images are too large to forward", "send smaller images", "request_too_large"};
    ForwardRequest forward{std::move(target), std::move(content), "application/json"};
    forward.load = load_options(model, body);
    if (path == "/v1/audio/speech" && request.method == "POST") {
        if (const auto invalid = vc::validate_speech_input(body))
            throw ServeError{400, invalid->message, "Check the value of 'input'.", invalid->code, "input"};
    }
    return forward;
}

std::string_view authority_host(std::string_view authority) {
    const auto end = authority.starts_with('[') ? authority.find(']') + 1 : authority.find(':');
    if (end == 0) return {};
    const auto host = authority.substr(0, end);
    if (end < authority.size()) {
        if (authority[end] != ':') return {};
        const auto port = authority.substr(end + 1);
        unsigned number = 0;
        const auto parsed = std::from_chars(port.data(), port.data() + port.size(), number);
        if (parsed.ec != std::errc{} || parsed.ptr != port.data() + port.size() ||
            number == 0 || number > 65535) return {};
    }
    return host;
}

bool loopback_host(std::string_view host) {
    return wire::case_ignore::equal(std::string(host), "localhost") || host == "127.0.0.1" || host == "[::1]";
}

bool loopback_address(std::string_view host) {
    if (loopback_host(host)) return true;
    if (host.starts_with('[') && host.ends_with(']')) host = host.substr(1, host.size() - 2);
    const std::string address(host);
    std::array<unsigned char, 16> bytes{};
    if (inet_pton(AF_INET, address.c_str(), bytes.data()) == 1) return bytes[0] == 127;
    if (inet_pton(AF_INET6, address.c_str(), bytes.data()) != 1) return false;
    if (std::any_of(bytes.begin(), bytes.begin() + 10, [](unsigned char byte) { return byte != 0; })) return false;
    if (bytes[10] == 255 && bytes[11] == 255) return bytes[12] == 127;
    return std::all_of(bytes.begin() + 10, bytes.end() - 1, [](unsigned char byte) { return byte == 0; }) &&
           bytes[15] == 1;
}

bool loopback_origin(std::string_view origin) {
    if (origin.starts_with("http://")) origin.remove_prefix(7);
    else if (origin.starts_with("https://")) origin.remove_prefix(8);
    else return false;
    return loopback_address(authority_host(origin));
}

// cpp-httplib's socket stream hides bytes read ahead of the HTTP header.
// Keep them accessible so the tunnel can forward the runner's first WebSocket frame.
class ProxyStream final : public httplib::Stream, public std::enable_shared_from_this<ProxyStream> {
public:
    ProxyStream(socket_t socket, time_t read_s, time_t read_us, time_t write_s, time_t write_us,
                const std::atomic<socket_t>& listener, socket_t peer = INVALID_SOCKET)
        : socket_(socket, read_s, read_us, write_s, write_us), listener_(listener), peer_(peer) {}

    bool pending() const { return offset_ != end_ || !ahead_.empty(); }

    // Whether the client is still there. A live session may send audio while it waits for its model, and only what comes
    // after that audio tells that the client has left. So this reads some of it each time and keeps it for the runner.
    bool connected() {
        if (ahead_.size() >= max_request_body) return wire::is_socket_alive(socket());  // 5 minutes of audio are less
        if (wire::select_read(socket(), 0, 0) != 0) {
            std::array<char, 65536> data;
            const auto n = socket_.read(data.data(), data.size());
            if (n <= 0) return false;
            ahead_.append(data.data(), static_cast<size_t>(n));
        }
        if (answer_pings) pong();
        return true;
    }

    // Set while a WebSocket session waits for its model: nothing else reads its frames, and a client whose pings get no
    // answer gives up.
    bool answer_pings = false;

    void begin_http_request() {
        read_budget_ = 256u << 10;
        close_after_response = false;
        upload_pause = 0;
        upload_stalled = false;
    }
    void allow_http_body(size_t limit) { read_budget_ += limit; }
    void allow_stream() { read_budget_ = std::numeric_limits<size_t>::max(); }
    bool exceeded_budget() const { return read_budget_ == 0; }
    bool close_after_response = false;
    bool unread_body = false;  // the client may still send bytes that nothing reads
    time_t upload_pause = 0;  // set while an upload is read; 0 keeps cpp-httplib's read timeout
    bool upload_stalled = false;
    httplib::Server::Handler deferred;
    bool listening() const { return listener_ != INVALID_SOCKET; }
    const std::atomic<socket_t>& listener() const { return listener_; }

    bool is_readable() const override {
        if (pending()) return true;
        if (peer_ == INVALID_SOCKET) return socket_.is_readable();
        // As long as a runner that serve started may work on a recording.
        const auto deadline = std::chrono::steady_clock::now() + reply_wait(request_timeout(), true, 1);
        while (listening() && wire::is_socket_alive(peer_)) {
            const auto ready = wire::select_read(socket(), 0, 200000);
            if (ready != 0) return ready > 0;
            if (std::chrono::steady_clock::now() >= deadline) break;
        }
        return false;
    }

    bool is_writable() const override { return socket_.is_writable(); }

    ssize_t read(char* data, size_t size) override {
        if (!size) return 0;
        if (exceeded_budget()) return -1;
        const auto n = read_buffered(data, std::min(size, read_budget_));
        if (n > 0) read_budget_ -= static_cast<size_t>(n);
        return n;
    }

    ssize_t write(const char* data, size_t size) override { return socket_.write(data, size); }
    void get_remote_ip_and_port(std::string& ip, int& port) const override { socket_.get_remote_ip_and_port(ip, port); }
    void get_local_ip_and_port(std::string& ip, int& port) const override { socket_.get_local_ip_and_port(ip, port); }
    socket_t socket() const override { return socket_.socket(); }

private:
    // Answers the pings among the frames read ahead, and takes them out so that the runner does not answer them again.
    // The first call comes where a frame begins.
    void pong() {
        if (offset_ != end_) {
            ahead_.insert(ahead_read_, buffer_.data() + offset_, end_ - offset_);
            offset_ = end_ = 0;
        }
        for (;;) {
            const size_t at = ahead_read_ + framed_, left = ahead_.size() - std::min(ahead_.size(), at);
            if (left < 2) return;
            const auto byte = [&](size_t i) { return static_cast<unsigned char>(ahead_[at + i]); };
            uint64_t length = byte(1) & 0x7f;
            const size_t extra = length == 126 ? 2 : length == 127 ? 8 : 0;
            const size_t header = 2 + extra + (byte(1) & 0x80 ? 4 : 0);
            if (left < header) return;
            if (extra) length = 0;
            for (size_t i = 0; i < extra; ++i) length = (length << 8) | byte(2 + i);
            if (length > left - header) return;
            const auto size = header + static_cast<size_t>(length);
            // A final, masked ping. The socket takes it without blocking, as the caller may hold the lock of the pool.
            if (byte(0) != 0x89 || !(byte(1) & 0x80) || length > 125 || wire::select_write(socket(), 0, 0) <= 0) {
                framed_ += size;
                continue;
            }
            std::string frame{static_cast<char>(0x8a), static_cast<char>(length)};
            for (size_t i = 0; i < length; ++i) frame += static_cast<char>(byte(header + i) ^ byte(2 + i % 4));
            ahead_.erase(at, size);
            wire::write_data(*this, frame.data(), frame.size());
        }
    }

    ssize_t read_buffered(char* data, size_t size) {
        if (offset_ == end_ && !ahead_.empty()) {
            const auto n = ahead_.copy(data, size, ahead_read_);
            ahead_read_ += n;
            if (ahead_read_ == ahead_.size()) {
                std::string().swap(ahead_);
                ahead_read_ = 0;
            }
            return static_cast<ssize_t>(n);
        }
        if (!pending()) {
            if (upload_pause) {
                const auto ready = wire::select_read(socket(), upload_pause, 0);
                upload_stalled = ready == 0;
                if (ready <= 0) return -1;
            } else if (!is_readable()) {
                return -1;
            }
            if (size >= buffer_.size()) return socket_.read(data, size);
            const auto n = socket_.read(buffer_.data(), buffer_.size());
            if (n <= 0) return n;
            offset_ = 0;
            end_ = static_cast<size_t>(n);
        }
        const auto n = std::min(size, end_ - offset_);
        std::memcpy(data, buffer_.data() + offset_, n);
        offset_ += n;
        return static_cast<ssize_t>(n);
    }

    size_t read_budget_ = std::numeric_limits<size_t>::max();
    wire::SocketStream socket_;
    const std::atomic<socket_t>& listener_;
    socket_t peer_;
    std::array<char, 4096> buffer_{};
    size_t offset_ = 0, end_ = 0;
    std::string ahead_;  // what connected() has read; it comes after buffer_
    size_t ahead_read_ = 0;
    size_t framed_ = 0;  // of it, the whole frames that pong() has passed
};

thread_local ProxyStream* downstream_stream = nullptr;

class InferencePool {
public:
    ~InferencePool() { finish(); }

    void enqueue(std::function<void()> task) {
        std::lock_guard lock(mutex_);
        // Every submitted action already holds a model lease or a queue place.
        if (workers_.size() == running_ + jobs_.size())
            workers_.emplace_back([this] { work(); });
        jobs_.push_back(std::move(task));
        changed_.notify_one();
    }

    void finish() {
        {
            std::lock_guard lock(mutex_);
            closing_ = true;
        }
        changed_.notify_all();
        for (auto& worker : workers_) worker.join();
        workers_.clear();
    }

private:
    void work() {
        std::unique_lock lock(mutex_);
        for (;;) {
            changed_.wait(lock, [&] { return closing_ || !jobs_.empty(); });
            if (jobs_.empty()) return;
            auto job = std::move(jobs_.front());
            jobs_.pop_front();
            ++running_;
            lock.unlock();
            job();
            job = {};
            lock.lock();
            --running_;
        }
    }

    std::mutex mutex_;
    std::condition_variable changed_;
    std::list<std::function<void()>> jobs_;
    std::vector<std::thread> workers_;
    size_t running_ = 0;
    bool closing_ = false;
};

class ProxyServer final : public httplib::Server {
public:
    std::vector<std::string> allowed_origins;  // --allow-origin, set before the server listens

    bool origin_allowed(const std::string& origin) const {
        return loopback_origin(origin) ||
               std::find(allowed_origins.begin(), allowed_origins.end(), origin) != allowed_origins.end();
    }

    ProxyServer() {
        new_task_queue = [] { return new httplib::ThreadPool(http_workers); };
        set_tcp_nodelay(true);
        set_socket_options([](socket_t socket) {
            const int enabled = 1;
#ifdef _WIN32
            setsockopt(socket, SOL_SOCKET, SO_EXCLUSIVEADDRUSE,
                       reinterpret_cast<const char*>(&enabled), sizeof(enabled));
#else
            setsockopt(socket, SOL_SOCKET, SO_REUSEADDR, &enabled, sizeof(enabled));
#endif
        });
        set_post_routing_handler([this](const httplib::Request& request, httplib::Response& response) {
            // Added here because proxied responses replace the headers set during routing.
            const auto origin = request.get_header_value("Origin");
            if (request.get_header_value_count("Origin") == 1 && origin_allowed(origin)) {
                response.headers.erase("Access-Control-Allow-Origin");
                response.set_header("Access-Control-Allow-Origin", origin);
                response.set_header("Access-Control-Expose-Headers", "Retry-After");
                response.set_header("Vary", "Origin");
            }
            if (downstream_stream->close_after_response) {
                response.headers.erase("Connection");
                response.headers.erase("Keep-Alive");
                response.set_header("Connection", "close");
            }
            if (response.status != 101) return;
            response.headers.erase("Connection");
            response.headers.erase("Keep-Alive");
            response.headers.erase("Content-Type");
            response.set_header("Connection", "Upgrade");
        });
    }

    void finish_inference() { inference_.finish(); }

    bool loopback_listener() const {
        std::string address;
        int port = 0;
        wire::get_local_ip_and_port(svr_sock_, address, port);
        return address.empty() || loopback_address(address);
    }

    // `run` connects to 127.0.0.1: at [::1] alone, another program could hold the same port there.
    bool ipv4_loopback_listener() const {
        std::string address;
        int port = 0;
        wire::get_local_ip_and_port(svr_sock_, address, port);
        return address == "127.0.0.1";
    }

    void stop() {
        std::lock_guard lock(mutex_);
        if (svr_sock_ != INVALID_SOCKET) httplib::Server::stop();
        for (auto socket : active_) end_wait(socket);
    }

    // An open page holds an event stream. Deferred inference keeps its client until the response is finished too.
    bool stop_if_idle(Clock::time_point before) {
        std::lock_guard lock(mutex_);
        if (!active_.empty() || last_disconnect_ > before) return false;
        httplib::Server::stop();
        return true;
    }

private:
    bool defer_response(httplib::Stream& wire_stream, httplib::Request& request, httplib::Response& response) override {
        auto& stream = static_cast<ProxyStream&>(wire_stream);
        if (!stream.deferred) return false;
        auto client = stream.shared_from_this();
        auto action = std::exchange(stream.deferred, {});
        auto saved_request = std::make_shared<httplib::Request>(std::move(request));
        try {
            inference_.enqueue([this, client, saved_request, response = std::move(response),
                                action = std::move(action), log = std::move(request_log)]() mutable {
                downstream_stream = client.get();
                request_log = std::move(log);
                const auto reset = wire::scope_exit([] { downstream_stream = nullptr; });
                try {
                    action(*saved_request, response);
                    write_deferred_response(*client, *saved_request, response);
                } catch (const std::exception&) {
                    // A connection that fails after its headers were sent must be closed.
                }
            });
            return true;
        } catch (const std::exception&) {
            request = std::move(*saved_request);
            response = httplib::Response{};
            response.set_header("Retry-After", "1");
            error_response(response, 503, "could not start an inference worker", "retry in 1 second", "worker_unavailable");
            return false;
        }
    }

    // Closing a socket with unread bytes resets the connection, and the client can lose an answer it has not read yet.
    // So end our side, then read what the client still sends until it closes. This stops after one to two seconds, so
    // a client that uploads longer than that can still lose the answer.
    static void drain(socket_t socket) {
#ifdef _WIN32
        ::shutdown(socket, SD_SEND);
#else
        ::shutdown(socket, SHUT_WR);
#endif
        std::array<char, 16384> unread;
        const auto deadline = Clock::now() + 1s;
        while (Clock::now() < deadline && wire::select_read(socket, 1, 0) > 0 &&
               wire::read_socket(socket, unread.data(), unread.size(), 0) > 0) {
        }
    }

    bool process_and_close_socket(socket_t socket) override {
        auto stream = std::shared_ptr<ProxyStream>(
            new ProxyStream(socket, read_timeout_sec_, read_timeout_usec_, write_timeout_sec_,
                            write_timeout_usec_, svr_sock_),
            [this, socket](ProxyStream* client) {
            if (client->unread_body) drain(socket);
            delete client;
            std::lock_guard lock(mutex_);
            active_.erase(socket);
            if (active_.empty()) last_disconnect_ = Clock::now();
            wire::shutdown_socket(socket);
            wire::close_socket(socket);
        });
        {
            std::lock_guard lock(mutex_);
            active_.insert(socket);
        }
        downstream_stream = stream.get();
        const auto reset = wire::scope_exit([] { downstream_stream = nullptr; });
        std::string remote, local;
        int remote_port = 0, local_port = 0;
        stream->get_remote_ip_and_port(remote, remote_port);
        stream->get_local_ip_and_port(local, local_port);
        bool handled = false;
        for (size_t remaining = keep_alive_max_count_;
             remaining > 0 && stream->listening() &&
                 (stream->pending() || wire::keep_alive(svr_sock_, socket, keep_alive_timeout_sec_));
             --remaining) {
            bool closed = false;
            stream->begin_http_request();
            handled = process_request(*stream, remote, remote_port, local, local_port,
                                      remaining == 1, closed, nullptr);
            // At the size limit the end of the request may be unread, and it is not the next request.
            if (!handled || closed || stream->close_after_response || stream->exceeded_budget()) break;
        }
        return handled;
    }

    std::mutex mutex_;
    std::unordered_set<socket_t> active_;
    Clock::time_point last_disconnect_{};
    InferencePool inference_;
};

using HeaderNames = std::unordered_set<std::string, wire::case_ignore::hash, wire::case_ignore::equal_to>;

// The values of a header that is a comma-separated list.
HeaderNames connection_fields(const httplib::Headers& headers, const char* name = "Connection") {
    HeaderNames fields;
    const auto [first, last] = headers.equal_range(name);
    for (auto it = first; it != last; ++it) {
        const auto& value = it->second;
        wire::split(value.data(), value.data() + value.size(), ',', [&](const char* start, const char* end) {
            fields.insert(wire::trim_copy(std::string(start, end)));
        });
    }
    return fields;
}

bool is_websocket_upgrade(const httplib::Request& request) {
    return request.method == "GET" &&
           wire::case_ignore::equal(request.get_header_value("Upgrade"), "websocket") &&
           connection_fields(request.headers).contains("upgrade");
}

httplib::Headers end_to_end_headers(const httplib::Headers& headers) {
    static const HeaderNames hop_by_hop{
        "Connection", "Keep-Alive", "Proxy-Authenticate", "Proxy-Authorization", "Proxy-Connection",
        "TE", "Trailer", "Transfer-Encoding", "Upgrade", "Content-Length",
        "REMOTE_ADDR", "REMOTE_PORT", "LOCAL_ADDR", "LOCAL_PORT"
    };
    const auto connection = connection_fields(headers);
    httplib::Headers forwarded;
    for (const auto& [name, value] : headers) {
        if (hop_by_hop.contains(name) || connection.contains(name)) continue;
        if (name.find_first_not_of("!#$%&'*+-.^`_|~0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz") !=
            std::string::npos) continue;
        forwarded.emplace(name, value);
    }
    return forwarded;
}

class RunnerConnection {
public:
    RunnerConnection(socket_t socket, ProxyStream& downstream)
        : stream(socket, 30, 0, 30, 0, downstream.listener(), downstream.socket()) {}
    ~RunnerConnection() {
        wire::shutdown_socket(stream.socket());
        wire::close_socket(stream.socket());
    }
    RunnerConnection(const RunnerConnection&) = delete;

    ProxyStream stream;
    httplib::Response response;
    std::shared_ptr<void> lease;
};

// One connection to a runner, given up after `limit_us`. `refused`: nothing listens on its port.
#ifdef _WIN32
// cpp-httplib waits for a connection in WSAPoll, which in the router reports it only at a later clock tick: about 10 ms
// a request. This waits in select().
socket_t connect_local(int port, int limit_us, bool& refused) {
    const socket_t socket = WSASocketW(AF_INET, SOCK_STREAM, IPPROTO_TCP, nullptr, 0,
                                       WSA_FLAG_OVERLAPPED | WSA_FLAG_NO_HANDLE_INHERIT);
    if (socket == INVALID_SOCKET) return socket;
    const int on = 1;
    const DWORD wait_ms = 30000;  // cpp-httplib's read and write timeouts, as open_runner gave it before
    setsockopt(socket, IPPROTO_TCP, TCP_NODELAY, reinterpret_cast<const char*>(&on), sizeof(on));
    setsockopt(socket, SOL_SOCKET, SO_RCVTIMEO, reinterpret_cast<const char*>(&wait_ms), sizeof(wait_ms));
    setsockopt(socket, SOL_SOCKET, SO_SNDTIMEO, reinterpret_cast<const char*>(&wait_ms), sizeof(wait_ms));
    sockaddr_in to{};
    to.sin_family = AF_INET;
    to.sin_port = htons(static_cast<u_short>(port));
    to.sin_addr.s_addr = htonl(INADDR_LOOPBACK);
    wire::set_nonblocking(socket, true);
    if (::connect(socket, reinterpret_cast<const sockaddr*>(&to), sizeof(to)) != 0) {
        const int error = WSAGetLastError();
        fd_set open, failed;
        FD_ZERO(&open);
        FD_ZERO(&failed);
        FD_SET(socket, &open);
        FD_SET(socket, &failed);
        timeval limit{limit_us / 1'000'000, limit_us % 1'000'000};
        const bool waits = error == WSAEWOULDBLOCK;
        const bool answered = waits && select(0, nullptr, &open, &failed, &limit) > 0;
        if (!answered || !FD_ISSET(socket, &open)) {
            refused = answered || error == WSAECONNREFUSED;
            closesocket(socket);
            return INVALID_SOCKET;
        }
    }
    wire::set_nonblocking(socket, false);
    return socket;
}
#else
socket_t connect_local(int port, int limit_us, bool& refused) {
    auto error = httplib::Error::Unknown;
    const auto socket = wire::create_client_socket("127.0.0.1", "", port, AF_INET, true, false, nullptr,
                                                   limit_us / 1'000'000, limit_us % 1'000'000, 30, 0, 30, 0, "", error);
    refused = socket == INVALID_SOCKET && error == httplib::Error::Connection;
    return socket;
}
#endif

struct RunnerSocket {
    socket_t socket = INVALID_SOCKET;
    bool gone = false;  // with no socket: the runner has ended, not only kept us waiting
};

// A runner listens on this machine, where an open port answers in a few milliseconds. One whose process is gone is not
// tried, which Windows would do for 2 seconds. One that runs and does not answer at once, as on a busy computer, gets
// those 2 seconds.
RunnerSocket connect_runner(int port, const std::function<bool()>& alive) {
    const auto gone = [&] { return alive && !alive(); };
    if (gone()) return {INVALID_SOCKET, true};
    bool refused = false;
    if (const auto socket = connect_local(port, 300'000, refused); socket != INVALID_SOCKET) return {socket};
    if (refused || gone()) return {INVALID_SOCKET, true};
    if (const auto socket = connect_local(port, 2'000'000, refused); socket != INVALID_SOCKET) return {socket};
    return {INVALID_SOCKET, gone()};
}

std::shared_ptr<RunnerConnection> open_runner(const httplib::Request& request, const ForwardRequest& forward,
                                              int port, httplib::Response& response, bool websocket) {
    if (!forward.target.starts_with("/") || std::any_of(forward.target.begin(), forward.target.end(),
            [](unsigned char c) { return c <= ' ' || c == 127; })) {
        error_response(response, 400, "Invalid request URL.", "Send a valid route and query string.", "invalid_request");
        return {};
    }
    const auto [socket, gone] = connect_runner(port, request_log.alive);
    if (socket == INVALID_SOCKET) {
        error_response(response, 503, "Could not connect to the model runner.",
                       "Check the runner log and retry.", failure_code(gone && runner_ended(false, true), false));
        return {};
    }
    auto upstream = std::make_shared<RunnerConnection>(socket, *downstream_stream);
    auto headers = end_to_end_headers(request.headers);
    for (const auto* name : {"Accept-Encoding", "Content-Encoding", "Expect", "Host", "Range"}) headers.erase(name);
    headers.emplace("Host", "127.0.0.1:" + std::to_string(port));
    headers.emplace("Connection", websocket ? "Upgrade" : "close");
    if (websocket) {
        headers.emplace("Upgrade", "websocket");
    } else {
        headers.emplace("Content-Length", std::to_string(forward.body.size()));
        headers.emplace("TE", vc::kStreamError);
        if (!forward.content_type.empty()) {
            headers.erase("Content-Type");
            headers.emplace("Content-Type", forward.content_type);
        }
    }

    wire::BufferStream head;
    wire::write_request_line(head, request.method, forward.target);
    wire::write_headers(head, headers);
    const auto& bytes = head.get_buffer();
    if (wire::write_data(upstream->stream, bytes.data(), bytes.size()) &&
        wire::write_data(upstream->stream, forward.body.data(), forward.body.size())) {
        std::array<char, 2048> line{};
        wire::stream_line_reader reader(upstream->stream, line.data(), line.size());
        while (reader.getline() && reader.end_with_crlf()) {
            const std::string_view status(reader.ptr(), reader.size());
            if (status.size() < 14 || status.size() > line.size() ||
                (!status.starts_with("HTTP/1.1 ") && !status.starts_with("HTTP/1.0 ")) ||
                status[9] < '1' || status[9] > '5' || status[10] < '0' || status[10] > '9' ||
                status[11] < '0' || status[11] > '9' || (status[12] != ' ' && status[12] != '\r')) break;
            upstream->response.status = (status[9] - '0') * 100 + (status[10] - '0') * 10 + status[11] - '0';
            upstream->response.headers.clear();
            if (!wire::read_headers(upstream->stream, upstream->response.headers)) break;
            if (upstream->response.status >= 200 || upstream->response.status == 101) return upstream;
        }
    }

    // The read above gives up when the client leaves, which says nothing about the runner.
    // A router that is shutting down closes the client sockets itself, so that is not the client leaving.
    if (downstream_stream->listening() && !wire::is_socket_alive(downstream_stream->socket())) {
        error_response(response, 499, "the client disconnected", "", "client_disconnected");
        return {};
    }
    const bool full = out_of_memory();
    error_response(response, 503,
                   full ? "The model runner stopped: out of memory." : "The model runner did not return a valid HTTP response.",
                   full ? memory_hint(kMemoryHint, false) : "Check the runner log and retry.",
                   failure_code(runner_ended(true), full));
    return {};
}

bool read_runner_body(RunnerConnection& runner, const httplib::ContentReceiverWithProgress& receive) {
    int status = runner.response.status;
    return wire::read_content(runner.stream, runner.response, std::numeric_limits<size_t>::max(),
                              status, nullptr, receive, false);
}

// Says in a runner's error that memory ran out, which often stands only in the runner's log.
bool explain_memory(json& answer) {
    if (!answer.is_object() || !answer.contains("error") || !answer["error"].is_object()) return false;
    auto& error = answer["error"];
    if (!error.value("message", json()).is_string() || !out_of_memory()) return false;
    auto message = error["message"].get<std::string>();
    if (message.find("memory") == std::string::npos) error["message"] = message + ": out of memory";
    // Neither the size asked for nor the length changes what resized pictures need.
    error["hint"] = memory_hint(request_log.resizes_pictures
        ? "Use fewer pictures, or set output_resolution (Side of an added picture) to 768 or less."
        : kMemoryHint, true);
    return true;
}

// Says in a runner's error why it failed, when that is not the request's fault: memory ran out, or the runner has ended.
bool explain_error(json& answer) {
    const bool full = explain_memory(answer);
    if (!answer.is_object() || !answer.contains("error") || !answer["error"].is_object() || !runner_ended()) return full;
    auto& error = answer["error"];
    if (!full) error.update({{"message", "The model runner stopped."}, {"hint", "Retry: the next request starts it again."}});
    error["code"] = failure_code(true, full);
    return true;
}

struct ErrorText {
    std::string message, hint, code, param;
};

// What the router says of a runner's error: its own words, with a code and a hint where it gave none.
ErrorText error_text(const json& parsed, int status) {
    const auto lookup = [&](const char* field, std::string fallback) {
        if (!parsed.is_object()) return fallback;
        const auto error = parsed.find("error");
        if (error == parsed.end() || !error->is_object()) return fallback;
        const auto value = error->find(field);
        return value != error->end() && value->is_string() ? value->get<std::string>() : fallback;
    };
    const auto param = lookup("param", "");
    const auto message = lookup("message", "The model runner returned HTTP " + std::to_string(status) + ".");
    const auto attributes = instructions_hint(message);
    return {message,
            !attributes.empty() ? attributes
                : lookup("hint", status >= 500 ? "Check the runner log and retry."
                                 : param == "voice" ? "GET /v1/audio/voices lists the voices."
                                 : param.empty() ? "Check the request and model parameters."
                                                 : "Check the value of '" + param + "'."),
            lookup("code", "runner_error"), param};
}

void runner_error(RunnerConnection& runner, httplib::Response& response) {
    std::string body;
    read_runner_body(runner, [&](const char* data, size_t n, uint64_t, uint64_t) {
        if (n > 65536 - body.size()) return false;
        body.append(data, n);
        return true;
    });
    auto parsed = json::parse(body, nullptr, false);
    if (runner.response.status >= 500) explain_error(parsed);
    response.headers = end_to_end_headers(runner.response.headers);
    response.headers.erase("Content-Encoding");
    const int status = runner.response.status;
    const auto text = error_text(parsed, status);
    error_response(response, status, text.message, text.hint, text.code, text.param);
}

// Ends an answer whose runner has sent all of it. When the engine failed after the audio had started, the runner says so
// in a trailer: it goes on to a client that asked for it, and any other sees the transfer cut off.
bool end_answer(const httplib::Response& upstream, httplib::DataSink& sink, bool tells) {
    auto failed = json::parse(upstream.get_header_value(vc::kStreamErrorTrailer), nullptr, false);
    if (!failed.is_object() || !failed.contains("error") || !failed["error"].is_object()) {
        sink.done();
        return true;
    }
    const int status = failed.value("status", 500);
    if (status >= 500) explain_error(failed);
    const auto text = error_text(failed, status);
    // The answer has begun, so the page asks /v1/requests for the reason.
    request_log.cut = text.message;
    request_log.hint = text.hint;
    request_log.code = text.code;
    if (!tells) return false;
    // As without a stream, a refused request gets no hint of the router's: `multimodal run` has its own.
    if (status >= 500) failed["error"]["hint"] = text.hint;
    sink.done_with_trailer({{vc::kStreamErrorTrailer, vc::stream_error_value(std::move(failed))}});
    return true;
}

// Sends the request once more, to a new runner, if the last one ended because the GPU got stuck. Otherwise returns null.
using OpenAgain = std::function<std::shared_ptr<RunnerConnection>(httplib::Response&)>;

constexpr std::string_view kErrorEvent = "data: {\"error\":{";  // how a runner ends an event stream that failed

void proxy_http(const httplib::Request& request, httplib::Response& response, const ForwardRequest& forward,
                int port, std::shared_ptr<void> lease, const OpenAgain& again = {}) {
    auto runner = open_runner(request, forward, port, response, false);
    if (!runner && again) runner = again(response);
    if (!runner) return;
    // The client may ask for the next thing as soon as it has the last byte, so the lease ends before that byte is sent.
    runner->lease = std::move(lease);
    const auto& upstream = runner->response;
    if (upstream.status >= 400) return runner_error(*runner, response);
    if (upstream.status == 101) {
        return error_response(response, 502, "The model runner unexpectedly upgraded the connection.",
                              "Use the WebSocket streaming route for an upgrade.", "unexpected_upgrade");
    }

    response.status = upstream.status;
    response.headers = end_to_end_headers(upstream.headers);
    const bool tells = request.get_header_value("TE").find(vc::kStreamError) != std::string::npos;
    if (!forward.encode.empty() && request.method != "HEAD") {
        // PCM from the phone goes through this computer's ffmpeg as it arrives; encoded bytes stream back.
        response.headers.erase("Content-Type");
        response.headers.erase("Content-Length");
        auto args = pcm_encoder_args(forward.encode, forward.sample_rate, "pipe:1");
        response.set_chunked_content_provider(audio_content_type(forward.encode),
            [runner, tells, args = std::move(args), log = forward.encoder_log](size_t, httplib::DataSink& sink) {
                ToolInput encoder(args, log, true);
                std::atomic<bool> stop{false};
                bool fed = false;
                std::thread feeder([&] {
                    fed = read_runner_body(*runner, [&](const char* bytes, size_t n, uint64_t, uint64_t) {
                        return !stop.load() && encoder.write({bytes, n});
                    });
                    encoder.close_input();
                });
                std::array<char, 1 << 16> buffer{};
                bool delivered = true;
                // Drain ffmpeg to the end even after the client left, so it can exit and the feeder can finish.
                while (const auto n = encoder.read(buffer.data(), buffer.size())) {
                    if (delivered && !sink.write(buffer.data(), n)) {
                        delivered = false;
                        stop = true;
                    }
                }
                feeder.join();
                const int code = encoder.finish();
                if (!delivered || !fed || code != 0) {
                    if (delivered) std::cerr << "error    ffmpeg could not encode the iPhone's audio (exit " << code
                                             << "); see " << log.string() << '\n';
                    return false;
                }
                runner->lease.reset();
                return end_answer(runner->response, sink, tells);
            });
        return;
    }
    const auto length = upstream.get_header_value_u64("Content-Length");
    const bool chunked = wire::is_chunked_transfer_encoding(upstream.headers);
    if (upstream.status == 204 || upstream.status == 304 || request.method == "HEAD" ||
        (!chunked && upstream.has_header("Content-Length") && length == 0)) {
        if (request.method == "HEAD" && upstream.has_header("Content-Length"))
            response.set_header("Content-Length", std::to_string(length));
        return;
    }

    const auto type = upstream.get_header_value("Content-Type", "application/octet-stream");
    response.headers.erase("Content-Type");
    auto deliver = [runner, again, size = chunked ? 0 : length, events = type.starts_with("text/event-stream")](httplib::DataSink& sink) {
        std::string last;
        uint64_t passed = 0;
        bool taken = true;
        std::string explained;
        const auto pass = [&](RunnerConnection& from) {
            return read_runner_body(from, [&](const char* bytes, size_t n, uint64_t, uint64_t) {
                const std::string_view part(bytes, n);
                if (const auto event = events ? part.rfind(kErrorEvent) : part.npos; event != part.npos) {
                    const auto end = std::min(part.find('\n', event), n);
                    auto failed = json::parse(part.substr(event + 6, end - event - 6), nullptr, false);
                    if (explain_error(failed)) {
                        explained.assign(part.substr(0, event + 6)).append(json_text(failed)).append(part.substr(end));
                        last.append(explained);
                        return taken = sink.write(explained.data(), explained.size());
                    }
                }
                if (events) last.append(bytes, n);
                if (last.size() > 4096) last.erase(0, last.size() - 4096);
                if ((passed += n) == size) runner->lease.reset();
                return taken = sink.write(bytes, n);
            });
        };
        bool whole = pass(*runner);
        if (!whole && taken && again && events) {  // so far the client only has the steps of a video
            httplib::Response failed;
            const auto next = again(failed);
            if (next && next->response.status == 200) {
                whole = pass(*next);
            } else {
                if (next) runner_error(*next, failed);
                // The answer has begun, so its last event says why there is no clip.
                if (auto error = json::parse(failed.body, nullptr, false); error.is_object()) {
                    error["type"] = "error";
                    last = "data: " + json_text(error) + "\n\n";
                    whole = taken = sink.write(last.data(), last.size());
                }
            }
        }
        if (whole) runner->lease.reset();
        if (!whole) {
            request_log.cut = !wire::is_socket_alive(downstream_stream->socket()) ? "the client left during the answer"
                              : taken ? "the model runner stopped during the answer" : "the client stopped reading the answer";
            if (taken) {  // the answer has begun, so the page asks /v1/requests for the reason
                const bool full = out_of_memory();
                if (full) request_log.cut = "the model runner stopped: out of memory";
                if (full) request_log.hint = memory_hint(kMemoryHint, true);
                request_log.code = failure_code(runner_ended(true), full);
            }
        } else if (const auto event = last.rfind(kErrorEvent); event != last.npos) {
            // An event stream names a failure in its last event.
            const auto failed = json::parse(last.substr(event + 6), nullptr, false);
            if (failed.is_object()) request_log.cut = failed["error"].value("message", "the request failed");
        }
        return whole;
    };
    if (!chunked && length > 0 && length <= std::numeric_limits<size_t>::max()) {
        response.set_content_provider(static_cast<size_t>(length), type,
            [deliver](size_t, size_t, httplib::DataSink& sink) { return deliver(sink); });
    } else {
        response.set_chunked_content_provider(type, [deliver, runner, tells](size_t, httplib::DataSink& sink) {
            return deliver(sink) && end_answer(runner->response, sink, tells);
        });
    }
}

// Which of the streams have something to read, after a wait of at most 0.2 seconds. Nothing when the wait failed.
template <size_t N>
std::optional<std::array<bool, N>> readable(const std::array<ProxyStream*, N>& streams) {
    std::array<bool, N> ready{};
    int wait_ms = 200;
    for (size_t i = 0; i < N; ++i)
        if (streams[i] && streams[i]->pending()) ready[i] = true, wait_ms = 0;
#ifdef CPPHTTPLIB_USE_POLL
    std::array<pollfd, N> sockets;
    // poll skips a negative socket.
    for (size_t i = 0; i < N; ++i) sockets[i] = {streams[i] ? streams[i]->socket() : INVALID_SOCKET, POLLIN, 0};
    if (wire::handle_EINTR([&] { return poll(sockets.data(), N, wait_ms); }) < 0) return {};
    for (size_t i = 0; i < N; ++i) ready[i] |= streams[i] && sockets[i].revents != 0;
#else
    fd_set sockets;
    FD_ZERO(&sockets);
    socket_t last = 0;
    for (const auto* stream : streams) {
        if (!stream) continue;
#ifndef _WIN32
        if (stream->socket() >= FD_SETSIZE) return {};
#endif
        FD_SET(stream->socket(), &sockets);
        last = std::max(last, stream->socket());
    }
    timeval timeout{0, wait_ms * 1000};
    if (select(static_cast<int>(last + 1), &sockets, nullptr, nullptr, &timeout) < 0) return {};
    for (size_t i = 0; i < N; ++i) ready[i] |= streams[i] && FD_ISSET(streams[i]->socket(), &sockets);
#endif
    return ready;
}

void relay_websocket(ProxyStream& client, ProxyStream& runner) {
    std::array<char, 16384> buffer{};
    auto transfer = [&](ProxyStream& from, ProxyStream& to) {
        const auto n = from.read(buffer.data(), buffer.size());
        return n > 0 && wire::write_data(to, buffer.data(), static_cast<size_t>(n));
    };
    while (client.listening()) {
        const auto ready = readable<2>({&client, &runner});
        if (!ready) return;
        if ((*ready)[0] && !transfer(client, runner)) return;
        if ((*ready)[1] && !transfer(runner, client)) return;
    }
}

bool websocket_accepted(const httplib::Response& upstream) {
    return upstream.status == 101 && upstream.has_header("Sec-WebSocket-Accept") &&
           wire::case_ignore::equal(upstream.get_header_value("Upgrade"), "websocket") &&
           connection_fields(upstream.headers).contains("upgrade");
}

void proxy_websocket(const httplib::Request& request, httplib::Response& response, const ForwardRequest& forward,
                     int port, std::shared_ptr<void> lease) {
    auto runner = open_runner(request, forward, port, response, true);
    if (!runner) return;
    const auto& upstream = runner->response;
    if (upstream.status >= 400) return runner_error(*runner, response);
    if (!websocket_accepted(upstream)) {
        return error_response(response, 502, "The model runner did not accept the WebSocket upgrade.",
                              "Check that this runner supports the WebSocket route.", "upgrade_failed");
    }

    response.status = 101;
    response.headers = end_to_end_headers(upstream.headers);
    response.set_header("Upgrade", "websocket");
    auto* client = downstream_stream;
    response.set_content_provider("application/octet-stream",
        [runner, client, lease = std::move(lease)](size_t, httplib::DataSink&) {
            client->allow_stream();
            relay_websocket(*client, runner->stream);
            runner_ended();  // the session's messages passed unread
            return false;
        });
}

struct SelectedRequest {
    ForwardRequest forward;
    int port;
    std::shared_ptr<void> lease;
    std::string server_model;
    json language;  // that the catalog names for a request without one, or null
    const Model* model = nullptr;
    std::string backend;
    std::string voice;
};

struct WebsocketSelector {
    // The model named by the first message, on the device that it names. The function is called if it is busy.
    std::function<std::optional<SelectedRequest>(const std::string&, const std::string&, const json&, const std::function<void()>&,
                                                 httplib::Response&)> model;
    // The diarization model that names the speakers of a session with that model. A status of 500 or more says why
    // there is none for now.
    std::function<std::optional<SelectedRequest>(const std::string&, const SelectedRequest&, const std::string&,
                                                 const std::string&, httplib::Response&)> diarizer;
};
using FrameMask = std::array<unsigned char, 4>;

std::string websocket_accept(std::string_view key) {
    // RFC 6455 always hashes the 24-byte key and 36-byte GUID in two SHA-1 blocks.
    std::array<unsigned char, 128> data{};
    constexpr std::string_view guid = "258EAFA5-E914-47DA-95CA-C5AB0DC85B11";
    std::copy(key.begin(), key.end(), data.begin());
    std::copy(guid.begin(), guid.end(), data.begin() + key.size());
    data[60] = 0x80;
    data[126] = 0x01;
    data[127] = 0xe0;

    std::array<uint32_t, 5> digest{0x67452301, 0xefcdab89, 0x98badcfe, 0x10325476, 0xc3d2e1f0};
    for (size_t block = 0; block < data.size(); block += 64) {
        std::array<uint32_t, 80> words{};
        for (size_t i = 0; i < 64; ++i)
            words[i / 4] = (words[i / 4] << 8) | data[block + i];
        for (size_t i = 16; i < words.size(); ++i)
            words[i] = std::rotl(words[i - 3] ^ words[i - 8] ^ words[i - 14] ^ words[i - 16], 1);
        auto [a, b, c, d, e] = digest;
        for (size_t i = 0; i < words.size(); ++i) {
            uint32_t f, k;
            if (i < 20) {
                f = (b & c) | (~b & d);
                k = 0x5a827999;
            } else if (i < 40) {
                f = b ^ c ^ d;
                k = 0x6ed9eba1;
            } else if (i < 60) {
                f = (b & c) | (b & d) | (c & d);
                k = 0x8f1bbcdc;
            } else {
                f = b ^ c ^ d;
                k = 0xca62c1d6;
            }
            const auto next = std::rotl(a, 5) + f + e + k + words[i];
            e = d;
            d = c;
            c = std::rotl(b, 30);
            b = a;
            a = next;
        }
        digest[0] += a;
        digest[1] += b;
        digest[2] += c;
        digest[3] += d;
        digest[4] += e;
    }
    std::string bytes;
    for (auto word : digest)
        for (int shift = 24; shift >= 0; shift -= 8)
            bytes.push_back(static_cast<char>(word >> shift));
    return wire::base64_encode(bytes);
}

bool write_websocket_frame(ProxyStream& stream, unsigned char opcode, std::string payload,
                           const FrameMask* mask = nullptr) {
    std::string header(1, static_cast<char>(0x80 | opcode));
    const unsigned char flag = mask ? 0x80 : 0;
    const uint64_t size = payload.size();
    if (size <= 125) {
        header.push_back(static_cast<char>(flag | size));
    } else {
        const bool extended = size > 65535;
        header.push_back(static_cast<char>(flag | (extended ? 127 : 126)));
        for (int shift = extended ? 56 : 8; shift >= 0; shift -= 8)
            header.push_back(static_cast<char>(size >> shift));
    }
    if (mask) {
        for (auto byte : *mask) header.push_back(static_cast<char>(byte));
        for (size_t i = 0; i < payload.size(); ++i) payload[i] ^= (*mask)[i % mask->size()];
    }
    return wire::write_data(stream, header.data(), header.size()) &&
           wire::write_data(stream, payload.data(), payload.size());
}

enum class WebsocketRead { complete, closed, invalid, control };

// When the other side closes, `text` is what its close frame says. A runner's ping or pong goes to `pass`. It returns
// `control` then, since the next text may be far away.
WebsocketRead read_websocket_text(ProxyStream& stream, bool masked, std::string& text, FrameMask& first_mask,
                                  const std::function<bool(unsigned char, std::string)>& pass = {}) {
    using Clock = std::chrono::steady_clock;
    const auto deadline = Clock::now() + std::chrono::seconds(30);
    const auto read_exact = [&](void* bytes, size_t size) {
        auto* data = static_cast<char*>(bytes);
        while (size && stream.listening() && Clock::now() < deadline) {
            if (!stream.pending()) {
                const auto ready = wire::select_read(stream.socket(), 0, 200000);
                if (ready < 0) return false;
                if (ready == 0) continue;
            }
            const auto n = stream.read(data, size);
            if (n <= 0) return false;
            data += n;
            size -= static_cast<size_t>(n);
        }
        return size == 0;
    };
    bool fragmented = false;
    for (;;) {
        std::array<unsigned char, 2> header{};
        if (!read_exact(header.data(), header.size())) return WebsocketRead::closed;
        const bool final = (header[0] & 0x80) != 0;
        const auto opcode = header[0] & 0x0f;
        const bool control = opcode >= 8;
        uint64_t length = header[1] & 0x7f;
        if ((header[0] & 0x70) != 0 || ((header[1] & 0x80) != 0) != masked ||
            (control && (!final || length > 125 || opcode > 10)))
            return WebsocketRead::invalid;
        if (length >= 126) {
            std::array<unsigned char, 8> size{};
            const auto count = length == 126 ? 2u : 8u;
            if (!read_exact(size.data(), count)) return WebsocketRead::closed;
            length = 0;
            for (size_t i = 0; i < count; ++i) length = (length << 8) | size[i];
            if (length < (count == 2 ? 126u : 65536u)) return WebsocketRead::invalid;
        }

        const size_t max_message = masked ? 1 << 20 : 64 << 20;  // a runner's last event can hold hours of words
        if (!control && (opcode != (fragmented ? 0 : 1) || length > max_message - text.size()))
            return WebsocketRead::invalid;
        FrameMask mask{};
        if (masked && !read_exact(mask.data(), mask.size())) return WebsocketRead::closed;
        std::string payload(static_cast<size_t>(length), '\0');
        if (!read_exact(payload.data(), payload.size())) return WebsocketRead::closed;
        if (masked) {
            for (size_t i = 0; i < payload.size(); ++i) payload[i] ^= mask[i % mask.size()];
        }

        if (control) {
            if (opcode == 8) {
                text = payload;
                if (masked) write_websocket_frame(stream, 8, std::move(payload));
                return WebsocketRead::closed;
            }
            if (masked ? opcode == 9 && !write_websocket_frame(stream, 10, std::move(payload))
                       : !pass || !pass(static_cast<unsigned char>(opcode), std::move(payload)))
                return WebsocketRead::invalid;
            if (!masked && !fragmented) return WebsocketRead::control;
            continue;
        }
        if (!fragmented) first_mask = mask;
        text += payload;
        if (final) return WebsocketRead::complete;
        fragmented = true;
    }
}

void websocket_error(ProxyStream& client, const httplib::Response& error) {
    auto event = json::parse(error.body, nullptr, false);
    if (!event.is_object()) {
        event = {{"error", {{"message", "Unable to route the WebSocket session."},
                            {"hint", "Check that the model is available and retry."},
                            {"code", "websocket_routing_failed"}}}};
    }
    request_log.cut = event["error"].value("message", "");
    event["type"] = "error";
    if (!event["error"].contains("type"))  // OpenAI clients expect one
        event["error"]["type"] = error.status >= 500 ? "server_error" : "invalid_request_error";
    const std::string close = error.status >= 500 ? "\x03\xf3" : "\x03\xf0";
    if (write_websocket_frame(client, 1, event.dump())) write_websocket_frame(client, 8, close);
    // The client's close frame is still on its way. Closing before reading it resets the connection, and the client can
    // lose the error.
    client.unread_body = true;
}

// Opens a live session of the selected runner and reads its greeting. Nothing, with the reason in `error`, if it fails.
std::shared_ptr<RunnerConnection> open_session(const httplib::Request& request, const SelectedRequest& selection,
                                               httplib::Response& error) {
    auto runner = open_runner(request, selection.forward, selection.port, error, true);
    if (!runner) return {};
    if (runner->response.status >= 400) {
        runner_error(*runner, error);
        return {};
    }
    std::string welcome;
    FrameMask ignored{};
    json event;
    if (websocket_accepted(runner->response) &&
        !runner->response.has_header("Sec-WebSocket-Extensions") &&
        !runner->response.has_header("Sec-WebSocket-Protocol") &&
        read_websocket_text(runner->stream, false, welcome, ignored) == WebsocketRead::complete)
        event = json::parse(welcome, nullptr, false);
    if (!event.is_object() || !event.contains("type") || event["type"] != "session.created") {
        error_response(error, 502, "The model runner did not initialize the WebSocket session.",
                       "Check that this runner supports the WebSocket route.", "upgrade_failed");
        return {};
    }
    return runner;
}

// Why the words of a live session have no speakers. The session goes on without them.
std::string speakers_unavailable(const httplib::Response& error) {
    auto event = json::parse(error.body, nullptr, false);
    if (!event.is_object() || !event.contains("error") || !event["error"].is_object())
        event = {{"error", {{"message", "The diarization model stopped."}, {"code", "runner_error"}}}};
    event["type"] = "speakers.unavailable";
    return event.dump(-1, ' ', false, json::error_handler_t::replace);
}

// A live transcription beside a diarization model that hears the same sound. What the client sends goes to both. The
// speech model's words go on to the client at once, and each finished segment as soon as its speakers are known.
void relay_with_speakers(ProxyStream& client, ProxyStream& speech, std::shared_ptr<RunnerConnection> diarizer,
                         bool word_times) {
    using Clock = std::chrono::steady_clock;
    std::array<char, 16384> buffer{};
    vc::LiveSpeakers speakers(word_times);
    bool speaking = true, complete = false;  // the speech model's session is open; it has sent its last event
    std::string bye;
    auto heard = Clock::now();  // when a model last said something
    const auto pass = [&](unsigned char opcode, std::string payload) {
        return write_websocket_frame(client, opcode, std::move(payload));
    };
    const auto lose = [&](std::string why) {
        diarizer.reset();
        speakers.lost();
        httplib::Response error;
        error.body = std::move(why);
        return pass(1, speakers_unavailable(error));
    };
    while (client.listening()) {
        const auto ready = readable<3>({&client, speaking ? &speech : nullptr, diarizer ? &diarizer->stream : nullptr});
        if (!ready) return;
        if ((*ready)[1] || (*ready)[2]) heard = Clock::now();
        if ((*ready)[0]) {
            const auto n = client.read(buffer.data(), buffer.size());
            if (n <= 0 || (speaking && !wire::write_data(speech, buffer.data(), static_cast<size_t>(n)))) return;
            if (diarizer && !wire::write_data(diarizer->stream, buffer.data(), static_cast<size_t>(n)) && !lose("")) return;
        }
        if ((*ready)[1]) {
            std::string text;
            FrameMask ignored{};
            const auto read = read_websocket_text(speech, false, text, ignored, pass);
            if (read == WebsocketRead::complete) {
                auto event = json::parse(text, nullptr, false);
                const auto type = event.is_object() ? event.value("type", "") : "";
                complete = type == "transcript.text.done";
                if (complete && !word_times) event.erase("words");
                if (complete || type == "transcript.text.segment") speakers.add(std::move(event));
                else if (!pass(1, std::move(text))) return;
            } else if (read != WebsocketRead::control) {
                speaking = false;
                bye = text;
            }
        }
        if ((*ready)[2] && diarizer) {
            std::string text;
            FrameMask ignored{};
            // The client gets one answer to its ping, the speech model's.
            const auto read = read_websocket_text(diarizer->stream, false, text, ignored,
                [&](unsigned char opcode, std::string payload) { return opcode != 9 || pass(9, std::move(payload)); });
            const auto event = read == WebsocketRead::complete ? json::parse(text, nullptr, false) : json();
            const auto type = event.is_object() ? event.value("type", "") : "";
            if (!type.empty() && type != "error") {
                speakers.turn(event);
                if (type == "transcript.text.done" || type == "transcript.cancelled") diarizer.reset();
            } else if (read != WebsocketRead::control && !lose(std::move(text))) {
                return;
            }
        }
        if (diarizer && complete && Clock::now() - heard > std::chrono::seconds(30) && !lose("")) return;
        for (const auto& event : speakers.take())
            if (!pass(1, event.dump(-1, ' ', false, json::error_handler_t::replace))) return;
        if (!speaking && !(diarizer && complete)) {
            pass(8, std::move(bye));
            client.unread_body = true;  // its own close frame is still on its way, see websocket_error
            return;
        }
    }
}

// An OpenAI Realtime API transcription session. Its events are in the runner; only the model is chosen here.
constexpr std::string_view kRealtime = "/v1/realtime";
constexpr std::string_view kLiveTranscription = "/v1/audio/transcriptions/stream";

void relay_selected_websocket(ProxyStream& client, httplib::Request request, const WebsocketSelector& select) {
    static std::atomic<uint64_t> next_session{0};
    const bool realtime = request.path == kRealtime;
    const auto id = "serve-" + std::to_string(++next_session);
    const json welcomed = realtime
        ? json{{"type", "session.created"}, {"event_id", "event_" + id},
               {"session", {{"type", "transcription"}, {"object", "realtime.transcription_session"}, {"id", "sess_" + id}}}}
        : json{{"type", "session.created"}, {"id", id}};
    if (!write_websocket_frame(client, 1, welcomed.dump())) return;
    httplib::Response error;
    std::string text;
    FrameMask mask{};
    const auto first = read_websocket_text(client, true, text, mask);
    if (first == WebsocketRead::closed) return;
    auto message = vc::parse_client_json(text);
    json* options = nullptr;
    json named;  // of a Realtime session: the model in its settings, or in the URL
    if (realtime && first == WebsocketRead::complete) {
        const json::json_pointer at("/session/audio/input/transcription/model");
        if (message.is_object() && message.contains(at)) named["model"] = message.at(at);
        else if (request.has_param("model")) named["model"] = request.get_param_value("model");
        options = &named;
    } else if (first == WebsocketRead::complete && message.is_object()) {
        const auto type = message.find("type");
        if (type != message.end() && type->is_string()) {
            if (*type == "speech.create") options = &message;
            if (*type == "session.config" || *type == "session.update") {
                const auto session = message.find("session");
                options = session == message.end() ? &message : &*session;
            }
        }
    }
    if (!options || !options->is_object() || !options->contains("model") ||
        !(*options)["model"].is_string() || (*options)["model"].get_ref<const std::string&>().empty()) {
        error_response(error, 400, "The WebSocket session needs a model.",
                       realtime ? "Send session.update with session.audio.input.transcription.model first."
                                : "Send the model in speech.create or session.config.",
                       "invalid_websocket_model");
        return websocket_error(client, error);
    }

    std::string device;
    try {
        device = named_device(*options);
    } catch (const ServeError& ex) {
        error_response(error, ex.status, ex.message, ex.hint, ex.code);
        return websocket_error(client, error);
    }
    options->erase("device");
    const auto model = (*options)["model"].get<std::string>();
    std::string diarizer;
    if (const auto named = options->find("diarizer"); named != options->end() && request.path == kLiveTranscription) {
        if (!named->is_string()) {
            error_response(error, 400, "diarizer must be the name of a model.", "", "invalid_request");
            return websocket_error(client, error);
        }
        diarizer = *named;
        options->erase(named);
    }
    // Without this a client could not tell a model that is busy from one that hears nothing.
    const auto waiting = [&] {
        json event{{"type", "session.waiting"}, {"message", "The model is busy. The session goes on when it is free."}};
        if (realtime) event["event_id"] = "event_" + id + "_waiting";
        write_websocket_frame(client, 1, event.dump());
    };
    client.answer_pings = true;
    auto selection = select.model(model, device, *options, waiting, error);
    if (!selection) return websocket_error(client, error);
    request.headers.erase("Sec-WebSocket-Extensions");
    request.headers.erase("Sec-WebSocket-Protocol");
    // Both models are loaded before the first word, so neither runs out of memory during a talk.
    std::shared_ptr<RunnerConnection> speakers;
    std::optional<SelectedRequest> turns;
    std::string unavailable;
    if (!diarizer.empty()) {
        turns = select.diarizer(model, *selection, diarizer, device, error);
        if (turns) speakers = open_session(request, *turns, error);
        if (!speakers) {
            if (error.status < 500) return websocket_error(client, error);
            unavailable = speakers_unavailable(error);
            error = {};
        }
    }
    client.answer_pings = false;  // from here on the frames go to the runner, which answers them
    (*options)["model"] = selection->server_model;
    if (!selection->voice.empty()) (*options)["voice"] = selection->voice;
    if (const auto type = message.find("type"); !realtime && type != message.end() && *type == "speech.create") {
        try {  // the body of POST /v1/audio/speech
            speech_params(*selection->model, selection->backend, *options);
        } catch (const ServeError& ex) {
            error_response(error, ex.status, ex.message, ex.hint, ex.code, ex.param);
            return websocket_error(client, error);
        }
    }
    // As for a recording: some models need to be told their language.
    if (!realtime && !selection->language.is_null()) options->emplace("language", selection->language);
    const auto runner = open_session(request, *selection, error);
    if (!runner) return websocket_error(client, error);
    if (!unavailable.empty() && !write_websocket_frame(client, 1, unavailable)) return;
    if (!speakers) {
        // A Realtime message goes on as it came: its runner has the model from the URL.
        if (write_websocket_frame(runner->stream, 1, realtime ? text : message.dump(), &mask)) {
            relay_websocket(client, runner->stream);
            runner_ended();
        }
        return;
    }
    const auto times = options->find("timestamp_granularities");
    const bool word_times = times != options->end() && times->is_array() &&
                            std::find(times->begin(), times->end(), "word") != times->end();
    (*options)["timestamp_granularities"] = json::array({"word"});
    const json session = {{"type", "session.config"}, {"session", speakers_session(turns->server_model)}};
    if (write_websocket_frame(runner->stream, 1, message.dump(), &mask) &&
        write_websocket_frame(speakers->stream, 1, session.dump(), &mask)) {
        relay_with_speakers(client, runner->stream, std::move(speakers), word_times);
        runner_ended();
    }
}

void proxy_deferred_websocket(const httplib::Request& request, httplib::Response& response,
                              WebsocketSelector select) {
    const auto key = request.get_header_value("Sec-WebSocket-Key");
    constexpr std::string_view alphabet = "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
    if (request.version != "HTTP/1.1" || request.get_header_value("Sec-WebSocket-Version") != "13" ||
        request.get_header_value_count("Sec-WebSocket-Key") != 1 || key.size() != 24 ||
        !key.ends_with("==") || key.substr(0, 22).find_first_not_of(alphabet) != std::string::npos) {
        return error_response(response, 400, "Invalid WebSocket handshake.",
                              "Use a WebSocket client with protocol version 13.", "invalid_upgrade");
    }

    response.status = 101;
    response.set_header("Upgrade", "websocket");
    response.set_header("Sec-WebSocket-Accept", websocket_accept(key));
    // A browser gives up unless the server picks one of the protocols that it offers.
    if (request.path == kRealtime && connection_fields(request.headers, "Sec-WebSocket-Protocol").contains("realtime"))
        response.set_header("Sec-WebSocket-Protocol", "realtime");
    auto* client = downstream_stream;
    response.set_content_provider("application/octet-stream",
        [client, request, select = std::move(select)](size_t, httplib::DataSink&) {
            client->allow_stream();
            relay_selected_websocket(*client, request, select);
            return false;
        });
}

std::set<std::string> allowed_models(const Catalog& catalog, std::string_view requested) {
  std::set<std::string> allowed;
  if (requested.empty()) return allowed;
  for (;;) {
    const auto comma = requested.find(',');
    const auto id = requested.substr(0, comma);
    const auto* model = catalog.find(id);
    if (!model) {
      const auto name = id.substr(0, id.find(':'));
      if (name != id && catalog.find(name))
        throw CliError(2, "--models takes names without a precision",
                       "use --models " + std::string(name) + "; a request picks the precision, as " + std::string(id));
      throw CliError(2, "no model named '" + std::string(id) + "'", model_hint(catalog, id));
    }
    allowed.insert(model->id);
    if (comma == std::string_view::npos) return allowed;
    requested.remove_prefix(comma + 1);
  }
}

// The environment variables that can change what a model does, or which graphics card it gets.
std::size_t environment_digest() {
#ifdef _WIN32
  char** variable = _environ;
#else
  char** variable = environ;
#endif
  // shortcut: a list of name prefixes; a runner that reads a variable with another prefix has to add it here.
  constexpr std::string_view read[] = {
      "CUDA_VISIBLE_DEVICES=", "CUDA_DEVICE_", "HIP_VISIBLE_DEVICES=", "ROCR_VISIBLE_DEVICES=", "GPU_DEVICE_ORDINAL=",
      "HSA_OVERRIDE_", "NVIDIA_TF32_OVERRIDE=", "OMP_", "GOMP_", "KMP_", "GGML_", "MM_", "MULTIMODAL_", "ED_", "AUDIOCPP_",
      "KITTEN_", "KT08_", "KT2N_", "KK_", "KYH_", "SANO_", "MITHI_", "TURBO_", "VCK_", "VCI_", "VCN_", "VCW_", "VCVN_",
      "VN_", "VNC_", "VNH_"};
  // Not a model's: where this file is found, and what `mcp` tells the command that it starts.
  constexpr std::string_view ignored[] = {"MULTIMODAL_HOME=", "MULTIMODAL_MCP_CALL=", "MM_API_KEYS="};
  std::set<std::string_view> found;
  for (; variable && *variable; ++variable) {
    const std::string_view entry(*variable);
    const auto starts = [&](std::string_view prefix) { return entry.starts_with(prefix); };
    if (std::any_of(std::begin(read), std::end(read), starts) &&
        std::none_of(std::begin(ignored), std::end(ignored), starts)) found.insert(entry);
  }
  std::string all;
  for (const auto entry : found) (all += entry) += '\n';
  return std::hash<std::string>{}(all);
}

// What a `run` and a server have to share for the server to give that command's own result.
json run_settings(const CliOptions& options) {
  const auto program = frontend_binary();
  std::error_code unknown;
  // The time of the file tells a new build of the same version from the server's.
  const auto built = static_cast<std::int64_t>(fs::last_write_time(program, unknown).time_since_epoch().count());
  return {{"version", MM_VERSION}, {"program", utf8(program)}, {"built", built},
          {"offload", offload_value(options.offload)}, {"threads", options.threads}, {"text_encoder", options.text_encoder},
          {"environment", environment_digest()}};
}

}  // namespace

std::optional<int> local_server(const CliOptions& options, const fs::path& home, const Model& model,
                                std::string_view tag, const Device& device, std::string& why) {
  std::error_code none;
  for (const auto& file : fs::directory_iterator(home / "serve", none)) {
    if (file.path().extension() != ".json") continue;
    try {
      try {
        DownloadOptions at_once;
        at_once.interrupted = [] { return true; };
        lock_file(fs::path(file.path()).replace_extension(".lock"), at_once);
        continue;  // nothing holds the lock: that server is gone
      } catch (const DownloadError&) {
      }
      std::ifstream input(file.path());
      const auto server = json::parse(input);
      const int port = server.at("port").get<int>();
      const auto mine = run_settings(options);
      const auto differs = [&](const char* key) { return server.value(key, json()) != mine.at(key); };
      why = "multimodal serve on port " + std::to_string(port);
      if (differs("version") || differs("program") || differs("built")) {
        why += " is another version";
        continue;
      }
      const auto held = server.value("device", std::string());
      // An iPhone is left out first: select_device() would set up this command for the phone.
      // A text encoder that the command names goes with its request. So does an --offload that lowers the memory, to a server
      // that has none of its own.
      const bool lowers = !options.offload.empty() && options.offload != "none" && server.value("offload", json()).is_null();
      if ((!lowers && differs("offload")) || differs("threads") || (options.text_encoder.empty() && differs("text_encoder")) || differs("environment") ||
          (!held.empty() && (iphone::requested(held) || select_device(held, &model, tag).name != device.name))) {
        why += " was started with other settings";
        continue;
      }
      return port;
    } catch (const std::exception&) {
      // A file that cannot be read names no server.
    }
  }
  return std::nullopt;
}

int router_command(const CliOptions& args) {
  const auto address = args.host + ':' + std::to_string(args.port);
  const bool stop = args.command == "stop";
  httplib::Client client(args.host, args.port);
  client.set_connection_timeout(5);
  client.set_read_timeout(60);
  const auto response = stop
      ? client.Post("/v1/models/unload", json_text({{"model", args.model}}), "application/json")
      : client.Get("/v1/models/loaded");
  if (!response) {
    throw CliError(1, "no multimodal server answers at " + address,
                   "start one with multimodal serve, or pass its --host and --port");
  }
  const CliError unexpected(1, "unexpected reply from " + address,
                            "check that a current multimodal serve is listening there");
  try {
    const auto body = json::parse(response->body, nullptr, false);
    const auto field = [&](const char* name) { return body.is_object() ? body.value(name, json()) : json(); };
    if (response->status != 200 || !field(stop ? "unloaded" : "data").is_array()) {
      const auto error = field("error").is_object() ? field("error") : json::object();
      const auto code = error.value("code", "");
      // Before ps and stop existed, /v1/models/{id} answered for "loaded" and unload was an unknown route.
      if (code == "route_not_found" || (!stop && code == "model_not_found")) {
        throw CliError(1, "the server at " + address + " is older than this command", "restart multimodal serve");
      }
      if (!error.contains("message")) throw unexpected;
      throw CliError(code == "model_not_found" ? 2 : 1, error.value("message", ""), error.value("hint", ""));
    }
    if (args.json) std::cout << json_text(body) << '\n';
    if (!stop) {
      if (!args.json) std::cout << render_loaded(body["data"]);
      return 0;
    }
    if (!args.json && !args.quiet) {
      for (const auto& model : body["unloaded"]) std::cout << "Stopped " << model.get<std::string>() << ".\n";
      if (body["unloaded"].empty() && field("busy").empty()) std::cout << args.model << " is not loaded.\n";
    }
    if (!field("busy").empty()) {
      throw CliError(1, field("busy").at(0).get<std::string>() + " is answering a request",
                     "run multimodal stop again when it finishes");
    }
    return 0;
  } catch (const json::exception&) {
    throw unexpected;
  }
}

template <std::size_t N>
std::string_view embedded(const unsigned char (&bytes)[N]) {
  return {reinterpret_cast<const char*>(bytes), N};
}

int serve_main(CliOptions args, const Catalog& catalog, Playground playground) {
  const bool background = playground == Playground::background;
  std::chrono::seconds playground_idle = 5min;
#ifdef MM_TEST_QUEUE_LIMIT
  if (playground != Playground::off) {
    if (const char* port = std::getenv("MULTIMODAL_TEST_PLAYGROUND_PORT")) {
      args.port = std::atoi(port);
      playground_idle = 1s;
    }
  }
#endif
  // The default precision follows the memory that is free now, before this server's own models take some.
  const auto usual = select_device(args.device);
  note_free_memory(usual);
  if (!usual.cpu_reason.empty()) std::cerr << "note     models run on the CPU: " << usual.cpu_reason << '\n';
  if (args.device.empty()) {
    for (const auto& choice : device_choices()) note_free_memory(chosen_device(choice.id));
    if (const auto note = gpu_note(); !note.empty()) std::cerr << "note     " << note << '\n';
    if (unusable_virtual_gpu())
      std::cerr << "note     models run on the CPU: this virtual machine's GPU cannot run them\n";
  }
  const Seconds idle_time(quantity(args.keep_alive, "--keep-alive",
      {{"", 1}, {"MS", 0.001}, {"S", 1}, {"M", 60}, {"H", 3600}}, "5m"));
  const double max_memory = args.max_memory.empty() ? default_max_memory(args.device) :
      quantity(args.max_memory, "--max-memory",
               {{"", 1}, {"GB", 1 / gib_in_gb}, {"GIB", 1}, {"MB", 0.001 / gib_in_gb}, {"MIB", 1.0 / 1024}}, "24GB");
  const auto allowed = allowed_models(catalog, args.models);
  if (const auto models = catalog.all(); !args.text_encoder.empty() && std::none_of(models.begin(), models.end(), [&](const Model* model) {
        return (allowed.empty() || allowed.contains(model->id)) &&
               std::ranges::find(model->text_encoders, args.text_encoder) != model->text_encoders.end();
      }))
    throw CliError(1, "no served model has the text encoder '" + args.text_encoder + "'", "see: multimodal show <model>");
  // --set: what every served model with that load setting starts with, by model id.
  std::map<std::string, json> load_settings;
  for (const auto& set : args.params) {
    bool known = false;
    for (const Model* model : catalog.all()) {
      if (!allowed.empty() && !allowed.contains(model->id)) continue;
      for (const auto& [name, param] : model->params) {
        if (!param.load || (set.name != name && set.name != param.server)) continue;
        const auto value = parse_params(*model, {{name, set.value, set.flag}});
        if (const auto error = validate_request(*model, value, nullptr, {}); !error.empty())
          throw CliError(1, error, "see: multimodal show " + model->id);
        load_settings[model->id][param.server] = value[name];
        known = true;
      }
    }
    if (!known) throw CliError(1, "no served model has the load setting '" + set.name + "'", "see: multimodal show <model>");
  }
  const auto offload = offload_value(args.offload);
  const auto home = multimodal_home();
  const auto files_dir = release_files_dir(home);
  const auto timestamp = std::chrono::system_clock::now().time_since_epoch().count();
  const auto config_prefix = "serve-" + std::to_string(args.port) + "-" + std::to_string(timestamp) + "-";
  RunOptions options;
  options.home = home;
  options.threads = args.threads;
  options.verbose = args.verbose;
  RunnerPool runners(std::move(options), files_dir, max_memory, !args.max_memory.empty(), idle_time, config_prefix,
                     std::move(load_settings));
  PullQueue pulls(files_dir, args.text_encoder);
  ProxyServer server;
  server.set_payload_max_length(max_recording_mb << 20);
  server.allowed_origins = args.allow_origins;
  const auto bound_host = args.host.find(':') == std::string::npos ? args.host : "[" + args.host + "]";
  auto bound_authority = bound_host + ':' + std::to_string(args.port);
  std::atomic<int> other_server{0};  // the port that `multimodal run` wanted, when another multimodal server has it
  bool local_only = true;
  server.set_pre_routing_handler([&](const httplib::Request& req, httplib::Response& res) {
    request_log = {};
    const auto reject = [&](int status, std::string message, std::string hint, std::string code) {
      downstream_stream->close_after_response = downstream_stream->unread_body = true;
      error_response(res, status, std::move(message), std::move(hint), std::move(code));
      return httplib::Server::HandlerResponse::Handled;
    };
    const auto host_header = req.get_header_value("Host");
    const auto host = authority_host(host_header);
    const auto origin_headers = req.get_header_value_count("Origin");
    if (req.get_header_value_count("Host") != 1 || host.empty() ||
        (local_only && !loopback_host(host) && !from_container(req) &&
         !wire::case_ignore::equal(host_header, bound_host) && !wire::case_ignore::equal(host_header, bound_authority)) ||
        origin_headers > 1 || (origin_headers && !server.origin_allowed(req.get_header_value("Origin")))) {
      return reject(403, "request Host or Origin is forbidden",
                    "use the loopback server address, and a loopback Origin or one named with --allow-origin",
                    "forbidden_origin_or_host");
    }
    const auto lengths = req.get_header_value_count("Content-Length");
    const auto encodings = req.get_header_value_count("Transfer-Encoding");
    const auto content_length = req.get_header_value("Content-Length");
    const auto transfer_encoding = req.get_header_value("Transfer-Encoding");
    if (lengths > 1 || encodings > 1 || (lengths && encodings) ||
        (lengths && (content_length.empty() || content_length.find_first_not_of("0123456789") != std::string::npos)) ||
        (encodings && !wire::case_ignore::equal(transfer_encoding, "chunked")) ||
        (req.method != "POST" && (encodings || (lengths && content_length != "0")))) {
      return reject(400, "invalid HTTP request framing", "check Content-Length and Transfer-Encoding",
                    "invalid_request");
    }
    // A server that anyone on the network can use keeps the smaller limit, because an upload is held in memory.
    const bool uploads = req.path == "/v1/audio/transcriptions" || req.path == "/v1/audio/translations" || req.path == "/v1/audio/alignments";
    const bool recording = local_only && (uploads || req.path == "/v1/videos/upscale");
    const auto limit = (recording ? max_recording_mb : max_request_mb) << 20;
    if (lengths && req.get_header_value_u64("Content-Length", limit + 1) > limit) {
      return reject(413, "request body exceeds " + std::to_string(limit >> 20) + " MiB",
                    recording ? "send an MP3, which is about ten times smaller than a WAV file" : "send a smaller body", "request_too_large");
    }
    if (req.method == "POST" && !lengths && !encodings) {
      return reject(411, "missing request length", "send Content-Length or Transfer-Encoding: chunked",
                    "length_required");
    }
    if (req.has_header("Range")) {
      return reject(416, "byte ranges are unavailable on this route",
                    "retry without the Range header", "range_not_supported");
    }
    if (req.method == "POST") {
      const bool multipart = uploads || req.path == "/v1/audio/voices";
      auto type = req.get_header_value("Content-Type");
      if (const auto semicolon = type.find(';'); semicolon != type.npos) type.resize(semicolon);
      type.resize(type.find_last_not_of(" \t") + 1);
      const bool form = multipart || (req.path == "/v1/images/edits" &&
                                      wire::case_ignore::equal(type, "multipart/form-data"));
      const auto expected = form ? "multipart/form-data" : "application/json";
      if (req.get_header_value_count("Content-Type") != 1 || !wire::case_ignore::equal(type, expected)) {
        return reject(415, "unsupported Content-Type", std::string("send Content-Type: ") + expected,
                      "unsupported_media_type");
      }
    }
    // A browser page on another local port preflights JSON requests. Its Origin was checked above.
    if (req.method == "OPTIONS" && origin_headers && req.has_header("Access-Control-Request-Method")) {
      res.status = 204;
      res.set_header("Access-Control-Allow-Methods", "GET, POST");
      if (req.has_header("Access-Control-Request-Headers"))
        res.set_header("Access-Control-Allow-Headers", req.get_header_value("Access-Control-Request-Headers"));
      return httplib::Server::HandlerResponse::Handled;
    }
    downstream_stream->allow_http_body(limit);
    if (req.method == "POST") downstream_stream->upload_pause = upload_pause_limit();
    return httplib::Server::HandlerResponse::Unhandled;
  });
  // `multimodal run` is for a person who looks at the page: a line for every file of it would push its address off the
  // terminal. `-v` shows them all.
  const bool only_failures = playground == Playground::foreground && !args.no_ui && !args.verbose;
  server.set_logger([only_failures](const auto& req, const auto& res) { log_request(req, res, only_failures); });
  server.set_exception_handler([](const auto&, auto& res, std::exception_ptr) {
    error_response(res, 500, "could not process the request",
                   "check the router configuration and logs", "router_error");
  });
  server.set_error_handler([](const httplib::Request& req, httplib::Response& response) {
    if (!response.body.empty()) return;
    downstream_stream->close_after_response = downstream_stream->unread_body = true;
    if (downstream_stream->exceeded_budget()) {
      error_response(response, 413, "request exceeds the router's size limit",
                     "send a smaller request", "request_too_large");
    } else if (downstream_stream->upload_stalled) {
      error_response(response, 408,
                     "the upload stopped: no data arrived for " +
                         std::to_string(downstream_stream->upload_pause) + " seconds",
                     "send the request again without long pauses in the upload", "upload_timeout");
    } else if (response.status == 404) {
      error_response(response, 404, "unknown route " + req.path,
                     "see GET /v1/models or POST /v1/generate", "route_not_found");
    } else {
      error_response(response, response.status, "could not read the HTTP request",
                     "check the request headers and body size", "invalid_request");
    }
  });

  // The page has no more rights than any other client: it uses the routes below. Without a loopback address there is
  // no page, because the router has no authentication.
  const std::string cloud = cloud_url();
  // Only the invite form can contact this first-party endpoint. No requests are made on page load.
  std::string waitlist = "https://api.kittenml.com/v1/waitlist";
  if (const char* set = std::getenv("MULTIMODAL_CLOUD_WAITLIST"); set && std::string_view(set) == "0") waitlist.clear();
#ifdef MM_TEST_QUEUE_LIMIT
  if (const char* port = std::getenv("MULTIMODAL_TEST_WAITLIST_PORT"); port && *port &&
      std::string_view(port).find_first_not_of("0123456789") == std::string_view::npos)
    waitlist = "http://127.0.0.1:" + std::string(port) + "/v1/waitlist";
#endif
  const std::string policy = "default-src 'self'; connect-src 'self' ws://127.0.0.1:* ws://localhost:*" +
                             (cloud.empty() ? "" : " " + cloud) +
                             (waitlist.empty() ? "" : " " + waitlist) +
                             "; img-src 'self' data: blob:; media-src 'self' data: blob:; base-uri 'none'; "
                             "form-action 'none'; frame-ancestors 'none'";
  const auto page = [&](std::string_view bytes, const char* type) {
    return [&, bytes, type](const httplib::Request&, httplib::Response& res) {
      if (!local_only) {
        res.status = 404;
        return;
      }
      res.set_header("Content-Security-Policy", policy);
      res.set_header("X-Content-Type-Options", "nosniff");
      res.set_header("Cross-Origin-Resource-Policy", "same-origin");
      res.set_header("Cache-Control", "no-cache");
      res.set_content(bytes.data(), bytes.size(), type);
    };
  };
  if (!args.no_ui) {
    server.Get("/", page(embedded(mm_ui_html), "text/html; charset=utf-8"));
    server.Get("/ui/style.css", page(embedded(mm_ui_css), "text/css; charset=utf-8"));
    server.Get("/ui/app.js", page(embedded(mm_ui_js), "text/javascript; charset=utf-8"));
    server.Get("/ui/i18n.js", page(embedded(mm_ui_i18n), "text/javascript; charset=utf-8"));
    server.Get("/ui/transcribe.js", page(embedded(mm_ui_transcribe), "text/javascript; charset=utf-8"));
    server.Get("/ui/voices.js", page(embedded(mm_ui_voices), "text/javascript; charset=utf-8"));
    server.Get("/ui/pictures.js", page(embedded(mm_ui_pictures), "text/javascript; charset=utf-8"));
    server.Get("/ui/library.js", page(embedded(mm_ui_library), "text/javascript; charset=utf-8"));
    server.Get("/ui/cast.js", page(embedded(mm_ui_cast), "text/javascript; charset=utf-8"));
    server.Get("/ui/music.js", page(embedded(mm_ui_music), "text/javascript; charset=utf-8"));
    server.Get("/ui/upscale.js", page(embedded(mm_ui_upscale), "text/javascript; charset=utf-8"));
    server.Get("/ui/design.js", page(embedded(mm_ui_design), "text/javascript; charset=utf-8"));
    server.Get("/ui/stream.js", page(embedded(mm_ui_stream), "text/javascript; charset=utf-8"));
    server.Get("/ui/cloud.js", page(embedded(mm_ui_cloud), "text/javascript; charset=utf-8"));
    server.Get("/ui/examples/lake.webp", page(embedded(mm_ui_lake_webp), "image/webp"));
    server.Get("/ui/examples/sign.webp", page(embedded(mm_ui_sign_webp), "image/webp"));
    server.Get("/ui/examples/breezy-kite.webp", page(embedded(mm_ui_breezy_kite_webp), "image/webp"));
    server.Get("/ui/examples/flight.webp", page(embedded(mm_ui_flight_webp), "image/webp"));
    server.Get("/ui/examples/flight.webm", page(embedded(mm_ui_flight_webm), "video/webm"));
    server.Get("/ui/examples/orchard.webp", page(embedded(mm_ui_orchard_webp), "image/webp"));
    server.Get("/ui/examples/orchard.webm", page(embedded(mm_ui_orchard_webm), "video/webm"));
    server.Get("/ui/mic.js", page(embedded(mm_ui_mic), "text/javascript; charset=utf-8"));
    server.Get("/ui/microphone.js", page(embedded(mm_ui_microphone), "text/javascript; charset=utf-8"));
    server.Get("/ui/textfile.js", page(embedded(mm_ui_textfile), "text/javascript; charset=utf-8"));
    server.Get("/ui/dictate.js", page(embedded(mm_ui_dictate), "text/javascript; charset=utf-8"));
    server.Get("/ui/figtree.woff2", page(embedded(mm_ui_font), "font/woff2"));
    server.Get("/ui/kitten.svg", page(embedded(mm_ui_kitten), "image/svg+xml"));
  }
  server.Get("/health", [](const auto&, auto& res) {
    json_response(res, 200, {{"status", "ok"}});
  });
  // A precision as this server runs it: with its --text-encoder, where the precision has it.
  const auto served = [&](const Precision& listed) -> const Precision& {
    const auto* own = with_text_encoder(listed, args.text_encoder);
    return own ? *own : listed;
  };
  const auto is_pulled = [&](const Model& model, const Precision& precision, SeenFiles& seen) {
    return needs_conversion(model, precision) ? converted_any(precision, converted_dir(home, model, precision))
                                              : cached(precision, files_dir, seen);
  };
  // Where a request runs: the device it names, or the one that serve was started with. An explicit --device is a hard
  // limit, and naming the device that is used anyway means the same copy of the model.
  const bool offloading = !args.offload.empty() && args.offload != "none";
  const auto lowered = [&, limited = !args.max_memory.empty()](const std::string& asked, const Model& model, const Precision& precision,
                                                               const Device& on) {
    return request_offload(asked, offload, max_memory, limited, model, precision, on);
  };
  const auto device_for = [&](const std::string& asked, const Model* model, std::string_view tag = {},
                              std::string_view encoder = {}) {
    auto usual = select_device(args.device, model, tag, encoder);
    usual.keep_default = offloading;
    if (asked.empty()) return usual;
    try {
      // select_device() must not see an iPhone that a request names: it sets the target platform of the process.
      if (asked == args.device || (!iphone::requested(asked) && select_device(asked).name == usual.name)) return usual;
      if (!args.device.empty())
        throw CliError(2, "this server was started with --device " + args.device, "leave out device");
      auto other = chosen_device(asked);
      other.keep_default = offloading;
      return other;
    } catch (const CliError& error) {
      throw ServeError{400, error.what(), error.hint, "invalid_request", "device"};
    }
  };
  const auto voice_device_for = [&](const std::string& asked, const Model& model, std::string_view tag,
                                    std::string_view encoder, std::string_view voice) {
    auto device = device_for(asked, &model, tag, encoder);
    if (!asked.empty() || !args.device.empty() || voice.empty() || device.backend == "cpu") return device;
    const auto found = model.precisions.find(tag.empty() ? default_precision(model, device.backend) : std::string(tag));
    if (found != model.precisions.end()) {
      if (const auto* pack = select_voice_pack(model, found->second, voice);
          pack && !pack->voice.empty() && std::ranges::find(pack->backends, device.backend) == pack->backends.end() &&
          std::ranges::find(pack->backends, "cpu") != pack->backends.end())
        return device_for("cpu", &model, tag, encoder);
    }
    return device;
  };
  const auto request_voice_pack = [&](const Model& model, const Precision& precision, const Device& device,
                                      std::string_view voice) -> const Precision& {
    if (const auto* pack = select_voice_pack(model, precision, voice)) {
      if (pack->voice.empty() || std::ranges::find(pack->backends, device.backend) != pack->backends.end()) return *pack;
      throw ServeError{400, "voice '" + pack->voice + "' is unavailable on " + device.name,
                       "see devices at GET /v1/audio/voices?model=" + model.id, "voice_device_unavailable", "device"};
    }
    throw ServeError{400, voice_blocker(model, voice), "see GET /v1/audio/voices?model=" + model.id,
                     catalog_voice(model, voice) ? "voice_pending" : "invalid_request", "voice"};
  };
  const auto request_backend_files = [](const Model& model, const Precision& precision, const Device& device) -> const Precision& {
    if (const auto* selected = with_backend_files(precision, device.backend)) return *selected;
    throw ServeError{400, model.id + ":" + precision.tag + " is unavailable on " + device.name,
                     "choose a supported device", "precision_unavailable", "device"};
  };
  const auto backend_files_pulled = [&](const Model& model, const Precision& precision, SeenFiles& seen) {
    return std::ranges::any_of(precision.backend_file_variants, [&](const auto& variant) {
      return is_pulled(model, *variant.second, seen);
    });
  };
  const auto pulled_precisions = [&](const Model& model, const std::string& asked, SeenFiles& seen) {
    std::vector<std::string> pulled;
    for (const auto& [tag, listed] : model.precisions) {
      const auto& precision = served(listed);
      // An earlier pack was converted for one device: on another one, the model is still to be downloaded.
      const bool earlier = precision.earlier && &installed_form(home, model, precision, device_for(asked, &model, tag,
                                                                    args.text_encoder).backend) != &precision;
      const auto* selected = &precision;
      if (!precision.backend_file_variants.empty())
        selected = with_backend_files(precision, device_for(asked, &model, tag, args.text_encoder).backend);
      if (earlier || (selected && is_pulled(model, *selected, seen))) pulled.push_back(tag);
    }
    return pulled;
  };
  const auto respond = [](httplib::Response& res, const auto& action) {
    try {
      action();
    } catch (const ServeError& ex) {
      if (ex.code == "server_overloaded" || ex.code == "memory_busy") res.set_header("Retry-After", "1");
      error_response(res, ex.status, ex.message, ex.hint, ex.code, ex.param);
    } catch (const CliError& ex) {
      error_response(res, 400, ex.what(), ex.hint, ex.code == 2 ? "precision_unavailable" : "invalid_request");
    } catch (const RunnerError& ex) {
      request_log.runner_log = ex.log_path;
      error_response(res, 503, ex.what(), ex.hint.empty() ? "check the runner installation and its log on the router host" : ex.hint,
                     "runner_load_failed");
    } catch (const std::exception& ex) {
      error_response(res, 500, ex.what(), "check the router configuration and logs", "router_error");
    }
  };
  // What a precision needs of the disk and of the memory, with the text encoder that it has here.
  const auto measure = [&](json& entry, const Model& model, const Precision& listed, const std::string& backend,
                           SeenFiles& seen) {
    const auto* selected = with_backend_files(listed, backend);
    if (!selected) return;
    const auto& precision = *selected;
    if (!precision.backend_file_set.empty()) entry["download_id"] = pulls.job_key(model, precision);
    if (const auto bytes = needs_conversion(model, precision) ? 0 : download_size(precision.files)) {
      const auto& own = installed_form(home, model, precision, backend);
      auto missing = own.files;  // precisions share files
      std::erase_if(missing, [&](const auto& file) { return have_file(file, files_dir, seen); });
      entry["download_bytes"] = bytes;
      entry["missing_bytes"] = download_size(missing);
      if (&own == &precision && !cached(precision, files_dir, seen))
        if (const auto left = unfinished_bytes(files_dir, precision.files, download_options(model, precision).cache_key))
          entry["partial_bytes"] = left;
    }
    if (const auto memory = memory_gb(precision, backend); memory > 0) {
      entry["memory_gb"] = std::round(memory * gib_in_gb * 100) / 100;
      if (const auto least = minimum_memory_gb(precision, backend); least < memory)
        entry["minimum_memory_gb"] = std::round(least * gib_in_gb * 100) / 100;
    }
  };
  // The files that only some settings need, and what of each is still to be downloaded.
  const auto listed_extras = [&](const std::vector<Extra>& extras, SeenFiles& seen) {
    json result = json::array();
    for (const auto& extra : extras)
      result.push_back({{"param", extra.param}, {"value", extra.value},
                        {"missing_bytes", have_file(extra.file, files_dir, seen) ? 0 : download_size({extra.file})}});
    return result;
  };
  // A request's thread count makes another copy of a model only where its engine has one. Turbo's native runner has none.
  const auto counts_threads = [&](const Model& model, const Precision& precision, const Device& device) {
    return model.server_model != "chatterbox-turbo" ||
           takes_threads(runner_config(model, precision, device.backend, files_dir, gpu_kind(device)).at("models").at(0));
  };
  // With ?device= the models are listed as that device sees them.
  server.Get("/v1/models", [&](const auto& req, auto& res) { respond(res, [&] {
    const auto asked = device_value(req.get_param_value("device"));
    std::vector<Device> choices;
    if (!iphone::requested(args.device))
      for (const auto& choice : device_choices()) {
        auto device = select_device(choice.id);
        if (args.device.empty() || device.name == select_device(args.device).name) choices.push_back(std::move(device));
      }
    json listing = json::array();
    SeenFiles seen;
    for (const auto* model : catalog.all()) {
      auto pulled = pulled_precisions(*model, asked, seen);
      const auto device = device_for(asked, model, {}, args.text_encoder);
      json precisions = json::array(), devices = json::array();
      for (const auto& choice : choices) {
        if (std::any_of(model->precisions.begin(), model->precisions.end(),
                        [&](const auto& entry) { return runs_on(entry.second, choice); }))
          devices.push_back(choice.name);
      }
      for (const auto& [tag, listed] : model->precisions) {
        const auto& precision = served(listed);
        // A request that names a precision this GPU cannot run goes to the CPU, if select_device() finds room for it,
        // and one that the GPU has room for stays on it when the model's default goes to the CPU.
        // Available: pull and run accept it on the device that they take for it.
        const auto named = asked.empty() ? device_for(asked, model, tag, args.text_encoder) : device;
        bool missing_runner = false;
        const bool available = runs_on(precision, named, &missing_runner);
        json entry = {{"id", tag}, {"available", available}};
        if (missing_runner) entry["missing_runner"] = true;
        if (const auto size = offloading ? "" : lowered(saving_offload(*model, precision, named), *model, precision, named); !size.empty())
          entry["offload"] = size;
        if (named.name != device.name) entry["device"] = named.name;
        if (available && !counts_threads(*model, precision, named)) entry["threads"] = false;
#ifdef __linux__
        // Only the NVIDIA build of the video engine for Linux can change a part of a video.
        if (available && named.backend == "cuda" && std::ranges::find(model->tasks, "retake") != model->tasks.end()) entry["changes_video"] = true;
#endif
        if (needs_conversion(*model, precision)) {
          entry["needs_conversion"] = true;
          // Inventory includes packs prepared for another device. Only offer to run a matching pack.
          entry["prepared"] = available && converted(precision, named.backend, converted_dir(home, *model, precision));
        }
        measure(entry, *model, precision, named.backend, seen);
        if (!listed.other_encoders.empty()) {
          entry["text_encoder"] = precision.text_encoder.empty() ? precision.default_encoder : precision.text_encoder;
          for (const auto& name : model->text_encoders) {
            const auto* choice = with_text_encoder(listed, name);
            if (!choice) continue;
            auto& one = entry["text_encoders"][name] = {{"pulled", is_pulled(*model, *choice, seen)},
                {"file_bytes", download_size({model->manifest.at("text_encoders").at(name).at("file").get<std::string>()})}};
            measure(one, *model, *choice, named.backend, seen);
          }
        }
        // The page names a precision with a larger download only if it streams or both figures were measured.
        if (measured_on(precision, named.backend)) entry["memory_measured"] = true;
        if (available && !needs_conversion(*model, precision) && streams_by_default(precision, named.backend))
          entry["streams"] = true;
        if (!precision.extras.empty()) entry["extras"] = listed_extras(precision.extras, seen);
        precisions.push_back(std::move(entry));
      }
      const bool voice_packs_pulled = pulled.empty() && std::ranges::any_of(model->precisions, [&](const auto& item) {
        return std::ranges::any_of(item.second.voice_packs, [&](const auto& voice) {
          return is_pulled(*model, *voice.second, seen);
        });
      });
      const bool cached_backend = pulled.empty() && std::ranges::any_of(model->precisions, [&](const auto& item) {
        return backend_files_pulled(*model, item.second, seen);
      });
      json entry = {{"id", model->id}, {"object", "model"}, {"kind", model->kind},
                    {"name", model->name}, {"tasks", model->tasks}, {"pulled", !pulled.empty()},
                    {"pulled_precisions", std::move(pulled)}, {"precisions", std::move(precisions)},
                    {"device", device.name}, {"devices", std::move(devices)},
                    {"license", model->license}, {"gated", model->gated}};
      if (voice_packs_pulled) entry["voice_packs_pulled"] = true;
      if (cached_backend) entry["backend_files_pulled"] = true;
      if (const auto* use = license_use(model->license))
        entry.update({{"license_terms", use->terms}, {"license_use", use->use}});
      if (model->kind == "video") entry["generates_audio"] = model->params.contains("audio");
      if (!model->text_encoders.empty()) entry["text_encoders"] = model->text_encoders;
      if (!model->extras.empty()) entry["extras"] = listed_extras(model->extras, seen);
      try {
        entry["default_precision"] = select_precision(*model, "", device).tag;
        entry["precision"] = precision_to_run(*model, "", device, args.text_encoder).tag;
      } catch (const CliError&) {
        // No precision of this model runs on this device.
      }
      listing.push_back(std::move(entry));
    }
    json_response(res, 200, {{"object", "list"}, {"data", std::move(listing)}});
  }); });
  server.Get("/v1/audio/models", [&](const auto&, auto& res) {
    json models = json::array();
    for (const auto* model : catalog.all())
      if (model->kind == "speech" && (allowed.empty() || allowed.contains(model->id)))
        models.push_back({{"id", model->id}});
    json_response(res, 200, {{"models", std::move(models)}});
  });
  // Open WebUI and other OpenAI-style clients fill their voice picker from this route.
  server.Get("/v1/audio/voices", [&](const auto& req, auto& res) { respond(res, [&] {
    const auto wanted = req.get_param_value("model");
    const Model* only = nullptr;
    std::string tag;
    if (!wanted.empty()) {
      request_log.model = wanted;
      const auto colon = wanted.find(':');
      const auto id = wanted.substr(0, colon);
      only = catalog.find(id);
      if (!only) return error_response(res, 404, "no model named '" + id + "'", model_hint(catalog, id), "model_not_found");
      if (!allowed.empty() && !allowed.contains(only->id)) {
        return error_response(res, 404, "model '" + only->id + "' is unavailable on this router",
                              "ask the operator to include it in --models", "model_disabled");
      }
      tag = colon == wanted.npos ? std::string(catalog.alias_precision(id)) : wanted.substr(colon + 1);
      if (colon != wanted.npos && !only->precisions.contains(tag)) {
        return error_response(res, 400, "invalid model selector '" + wanted + "'", "use model[:precision]", "invalid_model");
      }
      if (const auto entries = only->manifest.find("voice_catalog"); entries != only->manifest.end()) {
        const auto device = device_for(device_value(req.get_param_value("device")), only, tag);
        if (tag.empty()) tag = default_precision(*only, device.backend);
        const auto found = only->precisions.find(tag);
        const auto& precision = found == only->precisions.end() ? only->precisions.begin()->second : found->second;
        json voices = *entries;
        SeenFiles seen;
        std::optional<std::set<std::string>> on_phone;
        for (auto& entry : voices) {
          const auto* pack = with_voice(precision, entry.at("canonical_id").get<std::string>());
          entry["devices"] = pack ? json(pack->backends) : json::array();
          const auto* selected = pack ? with_backend_files(*pack, device.backend) : nullptr;
          const bool available = selected && runs_on(*selected, device);
          entry["status"] = available ? "available" : "pending";
          if (available && !device.phone.empty() && !on_phone) {
            const auto files = iphone::phone_files(device.phone, home);
            on_phone.emplace(files.begin(), files.end());
          }
          entry["pulled"] = available && (on_phone ? phone_precision_cached(*selected, *on_phone) : is_pulled(*only, *selected, seen));
          if (available && device.phone.empty() && !selected->backend_file_set.empty())
            entry["download_id"] = pulls.job_key(*only, *selected);
          if (available) entry.erase("blocker");
          else if (pack) entry["blocker"] = "This installation cannot run this voice on " + device.name;
        }
        return json_response(res, 200, {{"voices", std::move(voices)}, {"default_voice", "amy"}});
      }
      if (tag.empty() && precision_voices(*only)) {
        const auto device = device_for(device_value(req.get_param_value("device")), only);
        tag = precision_to_run(*only, "", device).tag;
      }
    }
    std::set<std::string> names;
    SeenFiles seen;
    bool copies = only && !voice_fields(*only).audio.empty();
    for (const auto* model : catalog.all()) {
      if (model->kind != "speech" || (only ? model != only : !allowed.empty() && !allowed.contains(model->id))) continue;
      if (!only && model->manifest.contains("voice_catalog")) {
        for (const auto& [tag, precision] : model->precisions) {
          if (precision.backend_file_variants.empty() ? is_pulled(*model, precision, seen)
              : backend_files_pulled(*model, precision, seen)) {
            names.insert("amy");
            names.insert("default");
          }
          for (const auto& [voice, pack] : precision.voice_packs)
            if (is_pulled(*model, *pack, seen)) names.insert(voice);
        }
        continue;
      }
      // A named model can be inspected before download. Without a selector, combine installed packs only.
      const auto tags = only ? std::vector{tag} : pulled_precisions(*model, {}, seen);
      if (tags.empty()) continue;
      if (const auto voice = model->params.find("voice"); voice != model->params.end()) {
        for (const auto& key : tags) {
          const auto* pack = key.empty() ? nullptr : &model->precisions.at(key);
          const auto& values = pack && !pack->voices.empty() ? pack->voices : voice->second.values;
          names.insert(values.begin(), values.end());
        }
      }
      copies |= !voice_fields(*model).audio.empty();
    }
    json voices = json::array();
    for (const auto& name : names) voices.push_back({{"id", name}, {"name", name}});
    if (copies && saved_voices_on && !named_page(req))
      for (const auto& name : saved_voices())
        if (!names.contains(name)) voices.push_back({{"id", name}, {"name", name}, {"saved", true}});
    json_response(res, 200, {{"voices", std::move(voices)}});
  }); });
  server.Get("/v1/models/loaded", [&](const auto&, auto& res) {
    json_response(res, 200, {{"object", "list"}, {"data", runners.loaded()}});
  });
  server.Get(R"(/v1/models/([^/]+))", [&](const auto& req, auto& res) {
    request_log.model = req.matches[1].str();
    const auto* model = catalog.find(request_log.model);
    if (model) return json_response(res, 200, model->manifest);
    error_response(res, 404, "no model named '" + request_log.model + "'",
                   model_hint(catalog, request_log.model), "model_not_found");
  });

  struct PendingRequest {
    const Model* model;
    const Precision* precision;
    Device device;
    ForwardRequest forward;
    std::shared_ptr<RunnerPool::Lease> lease;
  };
  // The catalog model named by `model[:precision]`, if this router serves it, and the precision tag.
  const auto named = [&](std::string_view selector) -> std::pair<const Model*, std::string_view> {
    request_log.model = selector;
    const auto colon = selector.find(':');
    const auto id = selector.substr(0, colon);
    const auto tag = colon == selector.npos ? catalog.alias_precision(id) : selector.substr(colon + 1);
    if (id.empty() || (colon != selector.npos && (tag.empty() || tag.find(':') != tag.npos))) {
      throw ServeError{400, "invalid model selector '" + std::string(selector) + "'",
                       "use model[:precision]", "invalid_model", "model"};
    }
    const auto* model = catalog.find(id);
    if (!model) {
      throw ServeError{404, "no model named '" + std::string(id) + "'",
                       model_hint(catalog, id), "model_not_found"};
    }
    if (!allowed.empty() && !allowed.contains(model->id)) {
      throw ServeError{404, "model '" + model->id + "' is unavailable on this router",
                       "ask the operator to include it in --models", "model_disabled"};
    }
    return {model, tag};
  };
  const auto select = [&](const httplib::Request& req, std::string_view selector, const std::string& asked,
                          std::shared_ptr<RunnerPool::Lease> session = {}, const json* session_options = nullptr) -> PendingRequest {
    auto [model, tag] = named(selector);
    std::string declared;
    const auto weights = whisper_weights(req, *model, declared);
    if (!declared.empty() && selector.find(':') == selector.npos) tag = declared;
    // One precision of the model copies voices: a request that names no precision gets that one.
    if (const auto copying = copying_precision(*model); tag.empty() && !copying.empty() && copies_voice(req, *model)) tag = copying;
    auto encoder = model->kind == "image" ? runner_field(req, "text_encoder") : std::string();
    if (encoder.empty() && !model->text_encoders.empty()) encoder = args.text_encoder;  // the server's own
    const auto wanted_voice = model->manifest.contains("voice_catalog") ? speech_catalog_voice(req, session_options) : std::string();
    const auto voice = req.path != "/v1/generate" && vc::openai_voice(wanted_voice) && !catalog_voice(*model, wanted_voice)
        ? std::string() : wanted_voice;
    auto device = voice_device_for(asked, *model, tag, encoder, voice);
    const auto asked_offload = runner_field(req, "offload");
    if (!asked_offload.empty()) device.keep_default = true;  // as `run --offload` does
    if (!weights.empty()) {
      if (!device.phone.empty()) invalid_proxy_input("local weights cannot be used on a phone", "choose a local device");
      device.keep_default = true;
    }
    std::string why;
    const auto& listed = weights.empty() ? precision_to_run(*model, tag, device, encoder, {}, &why)
                                         : select_precision(*model, tag, device);
    const auto& pack = request_voice_pack(*model, select_text_encoder(*model, listed, encoder), device, voice);
    const auto& precision = request_backend_files(*model, pack, device);
    if (!why.empty()) say_once(why.starts_with("picked ") ? why : model->id + ": " + why);
    if (!declared.empty() && declared != precision.tag)
      invalid_proxy_input("local Whisper weights declare " + declared + ", but you selected " + precision.tag,
                          "use whisper-turbo:" + declared + " or provide a " + precision.tag + " file");
    const bool offloads = check_offload(*model, precision, device, asked_offload, model->id, "offload");
    // On a server that others reach, one of them could slow every model for the rest.
    const int threads = thread_field(req);
    if (threads && !local_only)
      throw ServeError{403, "threads cannot be set over the network", "leave it out, or start the server with --threads",
                       "management_disabled", "threads"};
    check_phone_precision(*model, precision, device, model->id);
    // A runner this CPU cannot run is refused with that reason, not as a model to pull.
    if (!asked.empty() || !cpu_can_run(precision.runner, device.backend) || !driver_fix(device.backend).empty())
      check_architecture(*model, precision, device, model->id);
    request_log.model = model->id + ":" + precision.tag;
    check_offload(*model, precision, device, offload);
    check_offload(*model, precision, device, offload_value(asked_offload));
    // A video to upscale is as large as a recording, and the runner takes it (see --max-body-mb).
    const size_t max_body = local_only && req.path == "/v1/videos/upscale" ? (max_recording_mb + 1) << 20 : max_request_body;
    auto forward = map_request(req, *model, precision, device.backend, !device.phone.empty(), max_body);
    request_log.resizes_pictures = model->params.contains("output_resolution") && forward.target.starts_with("/v1/images/edits");
    if (!device.phone.empty()) encode_on_host(forward, *model, req);
    auto lease = runners.admit(*model, precision, device, is_websocket_upgrade(req), std::move(session), weights,
                                lowered(offloads ? asked_offload : "", *model, precision, device),
                                threads && counts_threads(*model, precision, device) ? threads : 0,
                                forward.target.starts_with("/v1/videos/upscale"));
    return {model, &precision, std::move(device), std::move(forward), std::move(lease)};
  };
  const auto log_from_here = [](const fs::path& log) {
    std::error_code no_log;
    const auto written = fs::file_size(log, no_log);
    request_log.runner_log = log;
    request_log.runner_log_start = no_log ? 0 : written;
  };

  const auto acquire = [&](PendingRequest& pending) -> SelectedRequest {
    auto& lease = pending.lease;
    request_log.smaller_precision = [model = pending.model, precision = pending.precision,
                                     device = pending.device](bool loaded) {
      return smaller_precision_hint(*model, *precision, device, loaded);
    };
    request_log.alive = [&runners, held = std::weak_ptr(lease), phone = !pending.device.phone.empty()] {
      const auto still = held.lock();
      return phone || !still || runners.alive(*still);
    };
    request_log.ended = [&runners, held = std::weak_ptr(lease), metal = pending.device.backend == "metal",
                         phone = !pending.device.phone.empty()](bool gone) -> std::optional<bool> {
      const auto still = held.lock();
      if (!still || phone) return false;  // a phone is reached through a port that stays open
      if (!gone && (!metal || !runner_metal_failed(request_log.runner_log, request_log.runner_log_start))) {
        // One that is ending takes no more connections, but its process can run on for seconds.
        const auto [socket, ended] = connect_runner(still->port, request_log.alive);
        if (socket != INVALID_SOCKET) {
          wire::close_socket(socket);
          return false;
        }
        if (!ended) return std::nullopt;
      }
      runners.retire(*still, out_of_memory());
      return true;
    };
    try {
      runners.acquire(*lease, *pending.model, *pending.precision, pending.device, offload, pending.forward.load,
                      [stream = downstream_stream] { return stream->connected(); }, request_log.start);
    } catch (RunnerError& error) {
      if (error.load_failure == RunnerError::LoadFailure::out_of_memory) error.hint = memory_hint(error.hint, false);
      throw;
    }
    log_from_here(lease->log_path);
    if (!pending.forward.encode.empty()) {
      static std::atomic<unsigned> encoders{0};
      const auto dir = lease->log_path.empty() ? fs::temp_directory_path() : lease->log_path.parent_path();
      pending.forward.encoder_log = dir /
          ("iphone-ffmpeg-" + std::to_string(encoders.fetch_add(1) % 16) + ".log");
    }
    const auto language = pending.model->params.find("language");
    return {std::move(pending.forward), lease->port, std::move(lease), pending.model->server_model,
            language == pending.model->params.end() ? json() : param_default(language->second, {}, pending.precision),
            pending.model, pending.device.backend, pending.precision->voice};
  };

  // The speech model's and the diarization model's names, when the one takes speaker labels from the other.
  const auto speakers_for = [&](const std::string& selector, const std::string& diarizer) {
    const auto speech = named(selector), turns = named(diarizer);
    const auto labels = speech.first->params.find("diarizer");
    if (labels == speech.first->params.end())
      throw ServeError{400, "model '" + speech.first->id + "' does not time its words, so it cannot say who spoke",
                       "use a model whose params list diarizer, such as whisper-turbo or parakeet", "invalid_request"};
    const auto& diarizers = labels->second.values;
    if (std::find(diarizers.begin(), diarizers.end(), turns.first->id) == diarizers.end())
      throw ServeError{400, "model '" + turns.first->id + "' is not a diarization model",
                       "set diarizer to " + diarizers.front(), "invalid_request"};
    return std::pair(speech, turns);
  };

  // Runs the diarization model and returns its turns as the speech model's runner takes them, or "" after writing what
  // went wrong into `res`.
  const auto speaker_turns = [&](PendingRequest& pending, const httplib::Request& turns_request, bool words,
                                 httplib::Response& res) -> std::string {
    const auto upstream = std::make_shared<SelectedRequest>(acquire(pending));
    const auto runner = open_runner(turns_request, upstream->forward, upstream->port, res, false);
    if (!runner) return {};
    runner->lease = std::move(upstream->lease);
    if (runner->response.status >= 400) {
      runner_error(*runner, res);
      return {};
    }
    std::string body;
    read_runner_body(*runner, [&](const char* data, size_t n, uint64_t, uint64_t) {
      body.append(data, n);
      return body.size() <= (16u << 20);
    });
    const auto answer = json::parse(body, nullptr, false);
    if (downstream_stream->listening() && !wire::is_socket_alive(downstream_stream->socket())) {
      error_response(res, 499, "the client disconnected", "", "client_disconnected");
      return {};
    }
    if (!answer.is_object() || !answer.contains("segments") || !answer["segments"].is_array()) {
      error_response(res, 502, "the diarization model gave no speaker turns", "Check the runner log and retry.",
                     "runner_error");
      return {};
    }
    json turns = json::array();
    for (const auto& segment : answer["segments"])
      turns.push_back({{"speaker", segment.value("speaker", "")},
                       {"start", segment.value("start", 0.0)},
                       {"end", segment.value("end", 0.0)}});
    return json{{"words", words}, {"turns", std::move(turns)}}.dump();
  };

  // A transcription that asks for speaker labels: the diarization model first, then the speech model with its turns.
  // Loading one must not wait for the other, so the second is admitted only once the first has answered.
  const auto labelled = [&](const httplib::Request& req, const std::string& selector, const std::string& asked) {
    const auto diarizer = req.get_file_value("diarizer").content;
    const auto [speech_name, turns_name] = speakers_for(selector, diarizer);
    const auto [speech, speech_tag] = speech_name;
    const auto [turns_model, turns_tag] = turns_name;
    select_precision(*speech, speech_tag, device_for(asked, speech, speech_tag));  // refused before any work
    select_precision(*turns_model, turns_tag, device_for(asked, turns_model, turns_tag));
    const auto stream = req.has_file("stream") ? req.get_file_value("stream").content : std::string();
    if (stream == "true" || stream == "1" || req.files.count("file") > 1)
      throw ServeError{400, "speaker labels need one whole recording", "send one file and leave out stream",
                       "invalid_request"};
    const auto timestamps = speech->params.find("timestamps");
    const bool words = timestamps != speech->params.end() &&
                       std::find(timestamps->second.values.begin(), timestamps->second.values.end(), "word") !=
                           timestamps->second.values.end();
    auto turns_request = std::make_shared<httplib::Request>();
    turns_request->method = "POST";
    turns_request->path = turns_request->target = "/v1/audio/transcriptions";
    turns_request->headers = req.headers;
    turns_request->files.emplace("file", req.get_file_value("file"));
    turns_request->files.emplace("model", httplib::MultipartFormData{"model", diarizer, "", ""});
    turns_request->files.emplace("response_format", httplib::MultipartFormData{"response_format", "verbose_json", "", ""});
    // pyannote's one-speaker-at-a-time turns are the ones its publisher gives for matching words to speakers.
    if (turns_model->params.count("exclusive"))
      turns_request->files.emplace("control", httplib::MultipartFormData{"control", "{\"exclusive\":true}", "", ""});
    // Admitted here, before the work is handed to a pool thread, as every other request is.
    auto turns_pending = select(*turns_request, diarizer, asked);
    downstream_stream->deferred = [&, selector, asked, words, turns_request,
                                   turns_pending = std::move(turns_pending)](const auto& request, auto& response) mutable {
      respond(response, [&] {
        const auto turns = speaker_turns(turns_pending, *turns_request, words, response);
        if (turns.empty()) return;  // answered above
        auto pending = select(request, selector, asked);
        add_form_field(pending.forward, "speaker_turns", turns);
        const auto upstream = std::make_shared<SelectedRequest>(acquire(pending));
        proxy_http(request, response, upstream->forward, upstream->port, std::move(upstream->lease));
      });
    };
  };

  const auto route = [&](const httplib::Request& req, httplib::Response& res) {
    respond(res, [&] {
      if (downstream_stream->exceeded_budget()) {
        downstream_stream->close_after_response = downstream_stream->unread_body = true;
        throw ServeError{413, "request exceeds the router's size limit", "send a smaller request", "request_too_large"};
      }
      const bool websocket = is_websocket_upgrade(req);
      if (req.method == "GET" && !websocket) {
        throw ServeError{426, "this route requires a WebSocket upgrade",
                         "connect with a WebSocket client", "upgrade_required"};
      }
      downstream_stream->close_after_response = true;
      std::string device;
      const auto model = request_model(req, &device);
      // A Realtime session names its model in its first message, whatever the URL says.
      if (websocket && (model.empty() || req.path == kRealtime)) {
        auto session = runners.admit_session();
        downstream_stream->deferred = [&, session = std::move(session)](const auto& request, auto& response) {
          respond(response, [&] {
            const auto on = [](const httplib::Request& request, const std::string& asked) {
              return asked.empty() ? device_value(request.get_param_value("device")) : asked;
            };
            const auto model = [&, request, session, on](const std::string& id, const std::string& asked,
                                                         const json& options, const std::function<void()>& waiting,
                                                         httplib::Response& error) {
              std::optional<SelectedRequest> upstream;
              respond(error, [&] {
                auto pending = select(request, id, on(request, asked), session, &options);
                pending.lease->waiting = waiting;
                upstream = acquire(pending);
              });
              return upstream;
            };
            const auto diarizer = [&, request, on](const std::string& id, const SelectedRequest& speech,
                                                   const std::string& name, const std::string& asked,
                                                   httplib::Response& error) {
              std::optional<SelectedRequest> upstream;
              const auto log = request_log;  // the request is the speech model's
              respond(error, [&] {
                const auto spoken = speakers_for(id, name).first.first;
                auto pending = select(request, name, on(request, asked));
                for (const auto& backend : {speech.backend, pending.device.backend})
                  if (const auto why = no_live_speakers(*spoken, backend); !why.empty())
                    throw ServeError{501, why, "speaker labels come with the whole recording", "no_live_speakers"};
                if (const auto why = no_live_turns(*named(name).first); !why.empty())
                  throw ServeError{501, why, "speaker labels come with the whole recording", "no_live_speakers"};
                pending.lease->waits = false;
                upstream = acquire(pending);
              });
              request_log = log;
              return upstream;
            };
            proxy_deferred_websocket(request, response, {model, diarizer});
          });
        };
        return;
      }
      if (req.method == "POST" && req.has_file("diarizer") && req.has_file("file") &&
          (req.path == "/v1/audio/transcriptions" || req.path == "/v1/audio/translations")) {
        return labelled(req, model, device);
      }
      downstream_stream->deferred = [&, pending = select(req, model, device), websocket](const auto& request, auto& response) mutable {
        respond(response, [&] {
          auto* lease = pending.lease.get();  // acquire moves the pointer; the lease lasts until the last byte
          const auto upstream = std::make_shared<SelectedRequest>(acquire(pending));
          const std::chrono::duration<double, std::milli> load = lease->load;
          const bool cold = request_log.start == "cold";  // a retry below may change it
          if (websocket) {
            return proxy_websocket(request, response, upstream->forward, upstream->port, std::move(upstream->lease));
          }
          OpenAgain again;
          if (pending.model->kind == "video") {
            again = [&, lease, upstream](httplib::Response& failed) -> std::shared_ptr<RunnerConnection> {
              const auto client = downstream_stream->socket();
              if (!wire::is_socket_alive(client) || !lease->slot->runner || !runner_stuck(*lease->slot->runner) ||
                  !wire::is_socket_alive(client)) return {};
              std::cerr << runner_stuck_warning;
              failed = httplib::Response{};
              std::shared_ptr<RunnerConnection> next;
              respond(failed, [&] {  // nothing may be thrown out of an answer that has begun
                runners.acquire(*lease, *pending.model, *pending.precision, pending.device, offload, upstream->forward.load,
                                [stream = downstream_stream] { return stream->connected(); }, request_log.start, true);
                log_from_here(lease->log_path);
                next = open_runner(request, upstream->forward, lease->port, failed, false);
              });
              return next;
            };
          }
          proxy_http(request, response, upstream->forward, upstream->port, std::move(upstream->lease), again);
          // An answer whose model had to load says how long that took, which `multimodal run` shows.
          if (cold) response.set_header("Server-Timing", "load;dur=" + std::to_string(load.count()));
        });
      };
    });
  };
  server.Post("/v1/models/unload", [&](const httplib::Request& req, httplib::Response& res) {
    respond(res, [&] {
      // Not allow_management: `multimodal stop` unloads over the network too.
      if ((local_only && from_container(req)) ||
          (req.has_header("Origin") && !loopback_origin(req.get_header_value("Origin"))))
        throw ServeError{403, "a page from another address cannot unload models", "run multimodal stop on the server",
                         "forbidden_origin_or_host"};
      std::string device;
      const auto selector = request_model(req, &device);
      const auto [model, tag] = named(selector);
      if (!tag.empty() && !model->precisions.contains(std::string(tag))) {
        throw ServeError{400, "invalid model selector '" + selector + "'", "use model[:precision]", "invalid_model", "model"};
      }
      if (!device.empty()) device = device_for(device, model, tag).name;  // as a request that runs the model reads it
      json_response(res, 200, runners.stop(tag.empty() ? model->id : model->id + ":" + std::string(tag), device));
    });
  });
  // Routes that change what is installed are for this server's own page, whose requests carry its own Origin, and for
  // command-line clients, which send neither header. The router has no authentication, so a network address has none.
  const auto allow_management = [&](const httplib::Request& req, std::string_view what = "models cannot be managed",
                                    std::string_view instead = "run multimodal pull or multimodal rm on the server") {
    if (!local_only) {
      throw ServeError{403, std::string(what) + " over the network", std::string(instead), "management_disabled"};
    }
    const auto site = req.get_header_value("Sec-Fetch-Site");
    if (from_container(req) || (req.has_header("Origin") &&
         !wire::case_ignore::equal(req.get_header_value("Origin"), "http://" + req.get_header_value("Host"))) ||
        (!site.empty() && site != "same-origin" && site != "none")) {
      throw ServeError{403, "a page from another address cannot manage this server", "open this server's own address",
                       "forbidden_origin_or_host"};
    }
  };
  // Like the CLI: `rm` takes any precision that is named, `pull` only one that runs on this device.
  const auto managed = [&](const std::string& selector, bool pull,
                           const std::string& asked = {},
                           const httplib::Request* download = nullptr) -> std::pair<const Model*, const Precision*> {
    const auto [model, tag] = named(selector);
    auto encoder = download ? runner_field(*download, "text_encoder") : std::string();
    if (download && encoder.empty() && !model->text_encoders.empty()) encoder = args.text_encoder;  // the server's own
    const auto voice = download && model->manifest.contains("voice_catalog") ? runner_field(*download, "voice") : std::string();
    auto device = voice_device_for(asked, *model, tag, encoder, voice);
    device.keep_default |= !download;  // DELETE only: it names the published default. Cancel names what pull started
    if (!device.phone.empty()) {
      throw ServeError{400, "models on the iPhone cannot be managed over HTTP",
                       "run multimodal pull or multimodal rm with --device iphone", "management_disabled"};
    }
    const auto found = model->precisions.find(std::string(tag));
    const auto& listed = !pull && found != model->precisions.end() ? found->second : select_precision(*model, tag, device);
    const auto& pack = request_voice_pack(*model, select_text_encoder(*model, listed, encoder), device, voice);
    const auto& precision = download ? request_backend_files(*model, pack, device) : pack;
    request_log.model = model->id + ":" + precision.tag;
    if (pull) {
      check_architecture(*model, precision, device, model->id, false);
      if (needs_conversion(*model, precision)) {
        throw ServeError{400, request_log.model + " needs conversion",
                         conversion_hint(precision, device.backend, converted_dir(home, *model, precision)),
                         "needs_conversion"};
      }
    }
    return {model, &precision};
  };
  server.Get("/v1/system", [&](const httplib::Request& req, httplib::Response& res) {
    respond(res, [&] {
      allow_management(req, "this computer cannot be described", "ask on the server's own computer");
      auto info = system_info(select_device(args.device), home);
      if (!args.device.empty() && info.contains("devices"))  // a request can name the --device only
        std::erase_if(info["devices"].get_ref<json::array_t&>(),
                      [&](const json& one) { return one["id"] != info["device"]["id"]; });
      if (!args.offload.empty() && args.offload != "none") info["offload"] = args.offload;
      info["max_threads"] = max_threads();
      if (args.threads) info["threads"] = args.threads;
      if (const int port = other_server) {  // the history is there only if it has a page
        httplib::Client other("127.0.0.1", port);
        other.set_connection_timeout(200ms);
        other.set_read_timeout(200ms);
        const auto page = other.Get("/");
        if (page && page->status == 200 && page->body.find("<title>Multimodal.cpp</title>") != std::string::npos)
          info["other_server"] = port;
        else if (page || page.error() == httplib::Error::Connection)
          other_server = 0;  // another program can take the port of one that has ended
      }
      info["version"] = MM_VERSION;
      info["repository"] = "https://github.com/KittenML/multimodal.cpp";  // for the links under Settings, About
      // What loaded models may take together (--max-memory); one that needs more runs alone.
      if (info.contains("ram_gb")) info["max_memory_gb"] = std::round(max_memory * gib_in_gb * 100) / 100;
      if (!waitlist.empty()) info["waitlist"] = waitlist;
      if (!cloud.empty()) info["cloud"] = cloud;
      json_response(res, 200, info);
    });
  });
  server.Get("/v1/requests", [&](const httplib::Request& req, httplib::Response& res) {
    respond(res, [&] {
      allow_management(req, "requests cannot be listed", "read the server's log");
      const std::lock_guard lock(recent.mutex);
      json_response(res, 200, {{"object", "list"}, {"data", recent.list}});
    });
  });
  server.Post("/v1/models/pull", [&](const httplib::Request& req, httplib::Response& res) {
    respond(res, [&] {
      allow_management(req);
      std::string device;
      const auto selector = request_model(req, &device);
      const auto [model, precision] = managed(selector, true, device, &req);
      const auto extras = wants_extras(req);
      check_extras(*model, *precision, extras);
      json_response(res, 202, pulls.start(*model, *precision, extras));
    });
  });
  server.Post("/v1/models/pull/cancel", [&](const httplib::Request& req, httplib::Response& res) {
    respond(res, [&] {
      allow_management(req);
      std::string device;
      const auto selector = request_model(req, &device);
      if (const auto download_id = runner_field(req, "download_id"); !download_id.empty()) {
        const auto [model, tag] = named(selector);
        json_response(res, 202, pulls.cancel(download_id, model, tag));
        return;
      }
      const auto [model, precision] = managed(selector, false, device, &req);
      json_response(res, 202, pulls.cancel(pulls.job_key(*model, *precision, wants_extras(req))));
    });
  });
  // The CPU threads that the model takes here when a request names none, for the page's setting.
  server.Get(R"(/v1/models/([^/]+)/threads)", [&](const httplib::Request& req, httplib::Response& res) {
    respond(res, [&] {
      allow_management(req, "threads cannot be set", "start the server with --threads");
      const std::string selector = req.matches[1].str();  // tag points into it
      const auto [model, tag] = named(selector);
      const auto device = device_for(device_value(req.get_param_value("device")), model, tag, args.text_encoder);
      const auto& precision = precision_to_run(*model, tag, device, args.text_encoder);
      const auto config = runner_config(*model, precision, device.backend, files_dir, gpu_kind(device));
      json info{{"max", max_threads()}};
      const auto& options = config.at("models").at(0).value("options", json::object());
      if (args.threads) info["default"] = args.threads;
      else if (options.contains("threads")) info["default"] = options.at("threads");
      json_response(res, 200, info);
    });
  });
  server.Delete(R"(/v1/models/([^/]+))", [&](const httplib::Request& req, httplib::Response& res) {
    respond(res, [&] {
      allow_management(req);
      const auto [model, precision] = managed(req.matches[1].str(), false);
      const auto key = model->id + ":" + precision->tag;
      std::size_t removed = 0;
      runners.while_unloaded(key, [&] {
        pulls.forget(*model, *precision);
        DownloadOptions wait;
        wait.interrupted = [give_up = Clock::now() + 1s] { return Clock::now() > give_up; };
        try {
          removed = remove_weights(home, files_dir, *model, *precision, wait);
        } catch (const DownloadError& ex) {
          if (!ex.interrupted) throw ServeError{500, ex.what(), ex.hint, "remove_failed"};
          throw ServeError{409, key + " is being downloaded by another multimodal command", "wait for it or stop it",
                           "model_downloading"};
        }
      });
      json_response(res, 200, {{"id", key}, {"object", "model"}, {"deleted", true}, {"removed_files", removed}});
    });
  });
  std::mutex saving;  // one save or delete at a time, so that a recording never gets another request's words
  // Saved voices, with the fields of OpenAI's route for custom voices and `text` for the recording's words.
  server.Post("/v1/audio/voices", [&](const httplib::Request& req, httplib::Response& res) {
    respond(res, [&] {
      allow_management(req, "voices cannot be managed", "change the files in the server's voices folder");
      const auto name = req.get_file_value("name").content, text = req.get_file_value("text").content;
      const auto audio = req.get_file_value("audio_sample").content;
      if (!valid_voice_name(name))
        invalid_proxy_input("invalid voice name", "use up to 100 characters, without / \\ : * ? \" < > |");
      for (const auto* model : catalog.all())
        if (built_in_voice(*model, name)) invalid_proxy_input("'" + name + "' is a voice of " + model->id, "choose another name");
      if (audio.empty()) invalid_proxy_input("a recording is required", "send it in the audio_sample form field");
      try {
        (void)json(text).dump();
      } catch (const json::type_error&) {
        invalid_proxy_input("form fields must be UTF-8 text", "encode the words as UTF-8");
      }
      const auto wav = voice_recording(audio);
      std::lock_guard lock(saving);
      if (saved_voice(name))
        throw ServeError{409, "a voice named '" + name + "' exists", "choose another name, or delete it first", "voice_exists"};
      try {
        save_voice(name, wav, text);
      } catch (const fs::filesystem_error& ex) {
        throw ServeError{500, ex.what(), "check the folder and free disk space", "save_failed"};
      }
      json_response(res, 200, {{"id", name}, {"object", "audio.voice"}, {"name", name}, {"created_at", std::time(nullptr)}});
    });
  });
  // The words of one voice, which the list leaves out, so that a client can copy the whole voice.
  server.Get(R"(/v1/audio/voices/([^/]+))", [&](const httplib::Request& req, httplib::Response& res) {
    respond(res, [&] {
      allow_management(req, "voices cannot be managed", "change the files in the server's voices folder");
      const auto name = req.matches[1].str();
      const auto voice = saved_voice(name);
      if (!voice) throw ServeError{404, "no saved voice '" + name + "'", "see GET /v1/audio/voices", "voice_not_found"};
      try {
        (void)json(voice->words).dump();  // a copy with replaced characters would not be the same voice
      } catch (const json::type_error&) {
        throw ServeError{500, "the words of '" + name + "' are not UTF-8 text", "save its .txt file as UTF-8", "invalid_voice"};
      }
      json_response(res, 200, {{"id", name}, {"object", "audio.voice"}, {"name", name}, {"text", voice->words}});
    });
  });
  server.Get(R"(/v1/audio/voices/([^/]+)/audio)", [&](const httplib::Request& req, httplib::Response& res) {
    respond(res, [&] {
      allow_management(req, "voices cannot be managed", "change the files in the server's voices folder");
      const auto voice = saved_voice(req.matches[1].str());
      if (!voice) throw ServeError{404, "no saved voice '" + req.matches[1].str() + "'", "see GET /v1/audio/voices", "voice_not_found"};
      std::ifstream file(voice->audio, std::ios::binary);
      res.set_content(std::string(std::istreambuf_iterator<char>(file), {}), "audio/wav");
    });
  });
  server.Delete(R"(/v1/audio/voices/([^/]+))", [&](const httplib::Request& req, httplib::Response& res) {
    respond(res, [&] {
      allow_management(req, "voices cannot be managed", "change the files in the server's voices folder");
      const auto name = req.matches[1].str();
      std::lock_guard lock(saving);
      if (!remove_voice(name)) throw ServeError{404, "no saved voice '" + name + "'", "see GET /v1/audio/voices", "voice_not_found"};
      json_response(res, 200, {{"id", name}, {"object", "audio.voice"}, {"deleted", true}});
    });
  });
  // What the server is doing, as server-sent events. A new stream starts with the loaded models and every download.
  std::atomic<int> streams{0};
  server.Get("/v1/events", [&](const httplib::Request& req, httplib::Response& res) {
    respond(res, [&] {
      allow_management(req);
      const std::shared_ptr<void> place(nullptr, [&](void*) { --streams; });
      if (++streams > max_event_streams)
        throw ServeError{429, "too many event streams are open", "close one and retry", "server_overloaded"};
      downstream_stream->close_after_response = true;
      downstream_stream->deferred = [&, place](const auto&, auto& response) {
        response.status = 200;
        response.set_header("Cache-Control", "no-store");
        response.set_chunked_content_provider("text/event-stream",
            [&, place, socket = downstream_stream->socket(), sent = std::map<std::string, json>{}, first = true](
                size_t, httplib::DataSink& sink) mutable {
          if (!std::exchange(first, false)) std::this_thread::sleep_for(event_interval);
          if (!wire::is_socket_alive(socket)) return false;
          std::string events;
          const auto send = [&](const std::string& key, json event) {
            auto& last = sent[key];
            if (last == event) return;
            events += "data: " + json_text(event) + "\n\n";
            last = std::move(event);
          };
          if (background) send("temporary", {{"type", "temporary"}});  // its page has to say that it is open, also when hidden
          json loaded = runners.loaded();
          for (auto& model : loaded) {  // leave out what changes all the time
            model.erase("expires_in");
            if (model.contains("ram_gb")) model["ram_gb"] = std::ceil(model["ram_gb"].template get<double>() * 100) / 100;
          }
          send("", {{"type", "loaded"}, {"models", std::move(loaded)}});
          for (auto& job : pulls.status()) send(job.value("download_id", job.at("model").template get<std::string>()), job);
          return events.empty() || sink.write(events.data(), events.size());
        });
      };
    });
  });
  server.Get(R"(/v1/(realtime|audio/(speech|transcriptions)/stream))", route);
  server.Post(R"(/v1/(generate|audio/(speech|music|transcriptions|translations|alignments)|images/(generations|edits|upscale)|clips|videos|videos/upscale))", route);

  interrupted.clear(std::memory_order_relaxed);
  std::signal(SIGINT, on_signal);
  std::signal(SIGTERM, on_signal);
#ifdef SIGHUP
  // Close the runner stdin pipes immediately when the controlling terminal disappears.
  std::signal(SIGHUP, [](int) { std::_Exit(130); });
#endif
#ifdef SIGBREAK
  std::signal(SIGBREAK, on_signal);
#endif
#ifdef SIGPIPE
  std::signal(SIGPIPE, SIG_IGN);
#endif
  bool bound = server.bind_to_port(args.host, args.port);
  if (!bound && playground == Playground::foreground && !args.no_ui) {
    // `multimodal run` is for the page: take a free port, such as when the page of an earlier run still has this one.
    // The next ones first: the browser keeps results and settings by address, so the page should not move about.
    int port = args.port;
    while (!bound && ++port <= args.port + 10 && port < 65536) {
      server.httplib::Server::stop();  // a failed bind leaves it unusable until this
      bound = server.bind_to_port(args.host, port);
    }
    if (!bound) {
      server.httplib::Server::stop();
      bound = (port = server.bind_to_any_port(args.host)) > 0;
    }
    if (bound) {
      std::cerr << "note: port " << args.port << " is in use\n";
      for (const char* held : {".lock", ".page.lock"}) {  // servers before 0.1.7 hold only the first
        try {
          DownloadOptions at_once;
          at_once.interrupted = [] { return true; };
          lock_file(home / "serve" / (std::to_string(args.port) + held), at_once, true);
        } catch (const DownloadError&) {
          other_server = args.port;
        } catch (const std::exception&) {
          // The page then does not say so.
        }
      }
      args.port = port;
      bound_authority = bound_host + ':' + std::to_string(port);
    }
  }
  // Held while a server on this computer shows the page at a port, so a later run can open that page again.
  // A run that only looks shares the lock, so that two of them never take each other for that server.
  const auto page_lock = [&](bool look) {
    DownloadOptions wait;
    wait.interrupted = [look, give_up = Clock::now() + 1s] { return look || Clock::now() > give_up; };
    return lock_file(home / "serve" / (std::to_string(args.port) + ".page.lock"), wait, look);
  };
  if (!bound && background) {
    try {
      page_lock(true);
    } catch (const DownloadError&) {
      open_playground(args.port);
      return 0;
    }
  }
  if (!bound) {
    throw CliError(1, "could not listen on " + args.host + ":" + std::to_string(args.port),
                   playground == Playground::off ? "another program may be using this port: try a different --port, or check --host" :
                   "another program may be using this port: try multimodal serve --port 8001");
  }
  local_only = saved_voices_on = server.loopback_listener();
  const bool ipv4_local = server.ipv4_loopback_listener();
  std::shared_ptr<void> shows_page;
  if (!args.no_ui && ipv4_local) {
    try {
      shows_page = page_lock(false);
    } catch (const std::exception&) {
      // Without the lock, a later run does not open this page.
    }
  }
  // The temporary Playground must never intercept later CLI jobs. Only advertise an explicit foreground server.
  std::shared_ptr<void> running;
  fs::path listing;
  if (!background && ipv4_local) {
    try {
      const auto stem = home / "serve" / std::to_string(args.port);
      DownloadOptions wait;
      wait.interrupted = [give_up = Clock::now() + 1s] { return Clock::now() > give_up; };
      running = lock_file(fs::path(stem).concat(".lock"), wait);
      auto entry = run_settings(args);
      entry["port"] = args.port;
      entry["device"] = args.device;
      listing = fs::path(stem).concat(".json");
      std::ofstream(listing) << entry.dump() << '\n';
    } catch (const std::exception&) {
      // Without the file, `run` works by itself.
    }
  }
  const auto unlist = wire::scope_exit([&] {
    std::error_code ignored;
    if (!listing.empty()) fs::remove(listing, ignored);
  });
  if (!args.quiet) {
    std::cerr << "serving  " << args.host << ':' << args.port << "   idle " << args.keep_alive
              << "   runner memory " << format_memory_gb(max_memory) << '\n';
    if (!args.no_ui && local_only) std::cerr << "open     http://" << bound_authority << '\n';
    if (playground == Playground::foreground) std::cerr << "Press Ctrl+C to stop.\n";
  }
  StopThread watcher([&](StopToken stop) {
    while (!server.is_running() && !stop.stop_requested()) std::this_thread::sleep_for(2ms);
    if (stop.stop_requested()) return;
    if (playground != Playground::off && !args.no_ui && !interrupted.test(std::memory_order_relaxed)) {
      // Open only a socket this process bound. Never probe or navigate to an occupied port.
      const bool opened = ipv4_local && open_playground(args.port);
      if (background && !opened) {
        server.stop();
        return;
      }
    }
    auto last_busy = Clock::now(), looked = last_busy;
    while (!stop.stop_requested()) {
      if (interrupted.test(std::memory_order_relaxed)) {
        runners.close();
        server.stop();
        return;
      }
      if (background) {
        const auto now = Clock::now();
        // After a sleep of the computer, a hidden tab needs up to a minute to say that it is open.
        if (pulls.busy() || (now - looked) * 5 > playground_idle) last_busy = now;
        else if (now - last_busy >= playground_idle && server.stop_if_idle(now - playground_idle)) return;
        looked = now;
      }
      runners.expire();
      std::this_thread::sleep_for(50ms);
    }
  });
  const bool listened = server.listen_after_bind();
  watcher.request_stop();
  runners.close();
  server.stop();
  server.finish_inference();
  if (interrupted.test(std::memory_order_relaxed)) return 130;
  if (!listened) {
    throw CliError(1, "the router stopped accepting connections", "check the listen address and network");
  }
  return 0;
}

}  // namespace mm

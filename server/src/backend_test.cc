// Deterministic test backends (no GPU): "tone" (TTS) streams a sine tone whose length follows the input,
// with a configurable first-audio delay and real-time factor; "echo-asr" (ASR) answers with the audio's
// duration. Used by the server's protocol, admission, cancellation and drain tests on any host.
#include <cmath>
#include <condition_variable>
#include <cstring>
#include <map>
#include <mutex>
#include <thread>

#include "host.h"
#ifdef MM_GGML_MEDIA
#include "buffered_media_queue.h"
#include "util.h"
#endif

namespace vc {

#ifdef MM_WITH_WHISPER
std::unique_ptr<Backend> make_whisper_backend(const std::string& name, const json& cfg, std::string* err);
#endif

namespace {

class ToneBackend final : public Backend {
 public:
  explicit ToneBackend(const json& cfg) {
    ttfa_ns_ = int64_t(cfg.value("ttfa_ms", 20.0) * 1e6);
    rtf_ = cfg.value("rtf", 0.1);
    chunk_ms_ = cfg.value("chunk_ms", 200);
    ms_per_char_ = cfg.value("ms_per_char", 60.0);
    max_concurrent_ = cfg.value("engine_rows", 1000000);
    worker_ = std::thread([this] { loop(); });
  }
  ~ToneBackend() override { shutdown(); }
  std::string kind() const override { return "tts"; }
  json info() const override {
    return json{{"sample_rate", 24000}, {"response_formats", {"pcm", "wav"}}, {"backend", "tone"}, {"sessions", false}};
  }
  json stats() override {
    std::lock_guard<std::mutex> lk(mu_);
    return json{{"active_requests", int(reqs_.size())}, {"requests_done", done_}};
  }
  Error start_tts(const TtsParams& p, std::shared_ptr<Sink> sink, uint64_t* handle) override {
    if (p.response_format != "pcm" && p.response_format != "wav")
      return Error::make(MM_ERR_INVALID_REQUEST, 400, "invalid_response_format", "tone supports pcm and wav",
                         "response_format");
    if (p.input == "__fail__")
      return Error::make(MM_ERR_INVALID_REQUEST, 400, "invalid_input", "test backend rejects __fail__", "input");
    if (!p.instructions.empty())
      return Error::make(MM_ERR_UNSUPPORTED, 400, "unsupported_parameter",
                         "instructions are unavailable for this model. Omit the field", "instructions");
    if (p.control.contains("x_vector_only_mode"))
      return Error::make(MM_ERR_UNSUPPORTED, 400, "unsupported_parameter",
                         "x_vector_only requires Qwen3-TTS Base", "x_vector_only");
    auto r = std::make_shared<Req>();
    r->sink = std::move(sink);
    r->total = int64_t(std::max(1.0, ms_per_char_ * double(p.input.size()) / p.speed)) * 24;  // samples
    r->wav = p.response_format == "wav";
    r->sse = p.stream_format == "sse";
    r->complete = !p.stream || r->wav;
    r->seed = p.seed.value_or(7);
    std::lock_guard<std::mutex> lk(mu_);
    const uint64_t id = next_++;
    r->due = now_ns() + ttfa_ns_ + (r->complete ? int64_t(double(r->total) / 24000.0 * rtf_ * 1e9) : 0);
    reqs_[id] = r;
    *handle = id;
    cv_.notify_all();
    return {};
  }
  void cancel(uint64_t h, int) override {
    std::shared_ptr<Req> r;
    {
      std::lock_guard<std::mutex> lk(mu_);
      auto it = reqs_.find(h);
      if (it == reqs_.end()) return;
      r = it->second;
      reqs_.erase(it);
    }
    r->sink->on_done(MM_ERR_CANCELLED, Error::make(MM_ERR_CANCELLED, 499, "request_cancelled", "cancelled").to_json());
  }
  void shutdown() override {
    {
      std::lock_guard<std::mutex> lk(mu_);
      if (stop_) return;
      stop_ = true;
      cv_.notify_all();
    }
    if (worker_.joinable()) worker_.join();
    std::map<uint64_t, std::shared_ptr<Req>> left;
    {
      std::lock_guard<std::mutex> lk(mu_);
      left.swap(reqs_);
    }
    for (auto& [id, r] : left)
      r->sink->on_done(MM_ERR_CANCELLED, Error::make(MM_ERR_CANCELLED, 503, "shutdown", "shutting down").to_json());
  }

 private:
  struct Req {
    std::shared_ptr<Sink> sink;
    int64_t total = 0, sent = 0, due = 0;
    bool wav = false, sse = false, complete = false, headers = false;
    uint64_t seed = 7;
  };
  static std::string pcm(int64_t from, int64_t n, uint64_t seed) {
    std::string out(size_t(n) * 2, '\0');
    const double f = 220.0 + double(seed % 200);
    for (int64_t i = 0; i < n; ++i) {
      constexpr double pi = 3.14159265358979323846;
      int16_t s = int16_t(8000.0 * std::sin(2.0 * pi * f * double(from + i) / 24000.0));
      std::memcpy(&out[size_t(i) * 2], &s, 2);
    }
    return out;
  }
  static std::string wav_header(int64_t samples) {
    std::string h(44, '\0');
    auto put32 = [&](size_t o, uint32_t v) { std::memcpy(&h[o], &v, 4); };
    auto put16 = [&](size_t o, uint16_t v) { std::memcpy(&h[o], &v, 2); };
    std::memcpy(&h[0], "RIFF", 4);
    put32(4, uint32_t(36 + samples * 2));
    std::memcpy(&h[8], "WAVEfmt ", 8);
    put32(16, 16);
    put16(20, 1);
    put16(22, 1);
    put32(24, 24000);
    put32(28, 48000);
    put16(32, 2);
    put16(34, 16);
    std::memcpy(&h[36], "data", 4);
    put32(40, uint32_t(samples * 2));
    return h;
  }
  void loop() {
    std::unique_lock<std::mutex> lk(mu_);
    while (!stop_) {
      int64_t next_due = INT64_MAX;
      for (auto& [id, r] : reqs_) next_due = std::min(next_due, r->due);
      const int64_t now = now_ns();
      if (next_due > now) {
        if (next_due == INT64_MAX) cv_.wait(lk);
        else cv_.wait_for(lk, std::chrono::nanoseconds(next_due - now));
        continue;
      }
      // Emit one step for every due request (outside the lock).
      std::vector<std::pair<uint64_t, std::shared_ptr<Req>>> due;
      for (auto& [id, r] : reqs_)
        if (r->due <= now) due.emplace_back(id, r);
      lk.unlock();
      for (auto& [id, r] : due) {
        if (!r->headers) {
          r->headers = true;
          r->sink->on_headers(json{{"content_type", r->sse ? "text/event-stream" : r->wav ? "audio/wav" : "audio/pcm"},
                                   {"sample_rate", 24000}});
        }
        int64_t n = r->complete ? r->total : std::min<int64_t>(r->total - r->sent, int64_t(chunk_ms_) * 24);
        std::string bytes = pcm(r->sent, n, r->seed);
        if (r->wav) bytes = wav_header(r->total) + bytes;
        r->sent += n;
        const bool fin = r->sent >= r->total;
        r->sink->on_audio(std::move(bytes), fin, now_ns());
        if (fin) {
          bool mine = false;
          {
            std::lock_guard<std::mutex> g(mu_);
            mine = reqs_.erase(id) > 0;
            done_ += mine;
          }
          if (mine)
            r->sink->on_done(MM_OK, json{{"usage", {{"audio_samples", r->total}, {"audio_seconds", r->total / 24000.0}}}});
        } else {
          r->due = now_ns() + int64_t(double(n) / 24000.0 * rtf_ * 1e9);
        }
      }
      lk.lock();
    }
  }
  int64_t ttfa_ns_;
  double rtf_, ms_per_char_;
  int chunk_ms_, max_concurrent_;
  std::mutex mu_;
  std::condition_variable cv_;
  std::map<uint64_t, std::shared_ptr<Req>> reqs_;
  uint64_t next_ = 1, done_ = 0;
  bool stop_ = false;
  std::thread worker_;
};

class EchoAsrBackend final : public Backend {
 public:
  std::string kind() const override { return "asr"; }
  json info() const override { return json{{"backend", "echo-asr"}, {"sample_rate", 16000}}; }
  json stats() override { return json::object(); }
  Error start_asr(AsrParams&& p, std::shared_ptr<Sink> sink, uint64_t* handle) override {
    if (p.beam_size != 0 || p.vad)
      return Error::make(MM_ERR_UNSUPPORTED, 400, "unsupported_parameter",
                         "echo-asr does not support Whisper decoding options", p.vad ? "vad" : "beam_size");
    const double dur = double(p.pcm.size()) / double(p.sample_rate);
    double energy = 0;
    for (float s : p.pcm) energy += double(s) * s;
    char text[160];
    std::snprintf(text, sizeof(text), "audio of %.2f seconds", dur);
    json seg = {{"id", 0}, {"start", 0.0}, {"end", dur}, {"text", text}};
    sink->on_event(json{{"type", "segment"}, {"segment", seg}});
    sink->on_done(MM_OK, json{{"text", text}, {"language", p.language.empty() ? "en" : p.language},
                              {"duration", dur}, {"segments", json::array({seg})},
                              {"rms", p.pcm.empty() ? 0.0 : std::sqrt(energy / double(p.pcm.size()))}});
    *handle = ++next_;
    return {};
  }
  void cancel(uint64_t, int) override {}
  void shutdown() override {}

 private:
  std::atomic<uint64_t> next_{0};
};

#ifdef MM_GGML_MEDIA
// "test-image" waits step_ms for each step and answers with the prompt's bytes, followed by the seed for each of several
// images. "fail N" fails after N steps, "big" gives 3 MiB.
class TestImageBackend final : public Backend {
 public:
  explicit TestImageBackend(const json& cfg) : step_(cfg.value("step_ms", 10)), queue_([this] { cancelled_ = true; }) {
    queue_.start();
  }
  ~TestImageBackend() override { shutdown(); }
  std::string kind() const override { return "image"; }
  bool takes_preview() const override { return true; }
  json info() const override { return {{"backend", "test-image"}, {"task", "image"}, {"device", "CPU"}}; }
  json stats() override { return json::object(); }
  Error start_media(MediaParams&& p, std::shared_ptr<Sink> sink, uint64_t* handle) override {
    const int steps = p.settings.value("steps", 4);
    json settings = {{"seed", p.settings.value("seed", int64_t{417})}};
    return queue_.submit(p.deadline_ns, std::move(sink), [this, steps, count = p.count, preview = p.preview, settings, prompt = std::move(p.prompt)]() mutable {
      return queue_.images(count, settings, [&] {
        cancelled_ = false;
        queue_.interrupt_if_cancelled();
        for (int step = 0; step < steps; ++step) {
          if (prompt == "fail " + std::to_string(step)) throw std::runtime_error("the test image failed");
          if (cancelled_) throw std::runtime_error("cancelled");
          if (step == 0) queue_.progress(0, steps);
          std::this_thread::sleep_for(step_);
          queue_.progress(step + 1, steps, preview ? base64("test preview") : "");
        }
        const auto picture = prompt == "big" ? std::string(3 << 20, 'x')
                             : count > 1     ? prompt + " " + settings.at("seed").dump()
                                             : prompt;
        return json{{"image_b64", base64(picture)}, {"format", "png"},
                    {"effective", {{"steps_run", steps}, {"seed", settings.at("seed")}}}};
      });
    }, handle);
  }
  void cancel(uint64_t handle, int reason) override { queue_.cancel(handle, reason); }
  void shutdown() override { queue_.stop(); }

 private:
  std::chrono::milliseconds step_;
  std::atomic<bool> cancelled_{false};
  BufferedMediaQueue queue_;
};
#endif

}  // namespace

std::unique_ptr<Backend> make_backend(const std::string& name, const json& cfg, std::string* err) {
  const std::string b = cfg.value("backend", "");
  if (b == "multimodal") return make_vc_backend(name, cfg, err);
  if (b == "tone") return std::make_unique<ToneBackend>(cfg);
  if (b == "echo-asr") return std::make_unique<EchoAsrBackend>();
#ifdef MM_GGML_MEDIA
  if (b == "test-image") return std::make_unique<TestImageBackend>(cfg);
#endif
#ifdef MM_EDGE_WAN
  if (b == "edge-wan" || b == "edge-ltx") return make_edge_wan_backend(name, cfg, err);
#endif
#ifdef MM_QWEN_IMAGE_21
  if (b == "qwen-image-21") return make_qwen_image_21_backend(name, cfg, err);
#endif
#ifdef MM_REAL_ESRGAN
  if (b == "real-esrgan") return make_real_esrgan_backend(name, cfg, err);
#endif
#ifdef MM_FLUX_IMAGE_3
  if (b == "flux-image-3") return make_flux_image_3_backend(name, cfg, err);
  if (b == "flux2-klein") return make_flux2_klein_backend(name, cfg, err);
  if (b == "z-image") return make_z_image_backend(name, cfg, err);
  if (b == "moss-image") return make_moss_image_backend(name, cfg, err);
  if (b == "ideogram4") return make_ideogram4_backend(name, cfg, err);
  if (b == "birefnet") return make_birefnet_backend(name, cfg, err);
#endif
#ifdef MM_WAN
  if (b == "wan") return make_wan_backend(name, cfg, err);
#endif
#ifdef MM_MINIMAX_H3_IMAGE
  if (b == "minimax-h3-image") return make_minimax_h3_backend(name, cfg, err);
#endif
#ifdef MM_ACE_STEP
  if (b == "ace-step") return make_ace_step_backend(name, cfg, err);
#endif
#ifdef MM_WITH_WHISPER
  if (b == "whisper") return make_whisper_backend(name, cfg, err);
#endif
  *err = "unknown backend \"" + b + "\" (built: multimodal, tone, echo-asr"
#ifdef MM_EDGE_WAN
         ", edge-wan, edge-ltx"
#endif
#ifdef MM_QWEN_IMAGE_21
         ", qwen-image-21"
#endif
#ifdef MM_REAL_ESRGAN
         ", real-esrgan"
#endif
#ifdef MM_FLUX_IMAGE_3
         ", flux-image-3, flux2-klein, z-image, moss-image, ideogram4, birefnet"
#endif
#ifdef MM_WAN
         ", wan"
#endif
#ifdef MM_MINIMAX_H3_IMAGE
         ", minimax-h3-image"
#endif
#ifdef MM_WITH_WHISPER
         ", whisper"
#endif
         ")";
  return nullptr;
}

}  // namespace vc

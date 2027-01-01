// multimodal-server: OpenAI-compatible speech and transcription API over vc::Host.
//   POST /v1/audio/speech          (stream_format audio: chunked bytes; sse: speech.audio.delta/done events)
//   POST /v1/audio/transcriptions  (multipart; json | text | verbose_json | srt | vtt; stream=true -> SSE;
//                                   several file fields -> one transcript per file, json or text)
//   POST /v1/audio/translations    (the same, task translate-to-English, for models that support it)
//   POST /v1/audio/alignments      (multipart with the recording's transcript as text; when every word of it is said)
//   GET  /v1/audio/speech/stream   (WebSocket: incremental text in, PCM frames out)
//   GET  /v1/audio/transcriptions/stream (WebSocket: PCM frames in, transcript events out)
//   GET  /v1/realtime              (WebSocket: an OpenAI Realtime API transcription session)
//   GET  /v1/models, /health, /ready, /metrics
// Production behaviour: API keys, body/input limits, bounded admission (429 + Retry-After), graceful drain
// on SIGTERM (503 + /ready false, then cancel at the deadline), cancellation when the client goes away,
// slow-reader limits, JSON logs without request content.

// Boost 1.74 (Debian 12) uses std::exchange in asio/awaitable.hpp without including it; GCC 14 rejects that.
#include <utility>

#include <boost/asio.hpp>
#include <boost/beast/core.hpp>
#include <boost/beast/http.hpp>
#include <boost/beast/websocket.hpp>
#if defined(_WIN32)
#include <boost/asio/windows/stream_handle.hpp>
#else
#include <boost/asio/posix/stream_descriptor.hpp>
#include <unistd.h>
#if defined(__ANDROID__)
#include <dlfcn.h>
#endif
#endif

#include <algorithm>
#include <array>
#include <atomic>
#include <charconv>
#include <limits>
#include <cmath>
#include <csignal>
#include <cstdio>
#include <cstdlib>
#include <ctime>
#include <deque>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <memory>
#include <random>
#include <set>
#include <string>
#include <thread>
#include <vector>

#if defined(__APPLE__)
#include <dlfcn.h>
#include <fcntl.h>
#include <mach-o/dyld.h>
#include <TargetConditionals.h>
#endif
#if defined(_WIN32)
#include <io.h>
#else
#include <unistd.h>
#endif

#include "host.h"
#include "media_fields.h"
#include "metrics.h"
#ifdef MM_GGML_MEDIA
#include "photo_input.h"
#include "png_encode.h"
#endif
#include "util.h"
#include "speakers.h"
#include "subtitles.h"
#include "upload_resample.h"
#include "voice_detector.h"
#include "realtime.h"
#include "video_input.h"
#include "vc/ready.h"
#include "vc/words.h"

namespace beast = boost::beast;
namespace http = beast::http;
namespace websocket = beast::websocket;
namespace net = boost::asio;
using tcp = net::ip::tcp;
using vc::json;

namespace {

#ifdef MM_GGML_MEDIA
bool decode_media_reference(std::string_view input, std::string& output, size_t most = 18u << 20) {
  static constexpr std::string_view alphabet = "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
  if (input.empty() || input.size() % 4 || input.size() > most) return false;
  // A table, not a search of the alphabet: a 4 MB reference took 20 ms.
  static constexpr auto values = [] {
    std::array<uint8_t, 256> table{};
    table.fill(64);  // not a base64 letter
    for (size_t i = 0; i < alphabet.size(); ++i) table[static_cast<unsigned char>(alphabet[i])] = static_cast<uint8_t>(i);
    return table;
  }();
  const auto value = [](char letter) { return values[static_cast<unsigned char>(letter)]; };
  output.reserve(input.size() / 4 * 3);
  for (size_t at = 0; at < input.size(); at += 4) {
    const auto a = value(input[at]), b = value(input[at + 1]);
    const auto c = value(input[at + 2]), d = value(input[at + 3]);
    if (a == 64 || b == 64) return false;
    output.push_back(static_cast<char>((a << 2) | (b >> 4)));
    if (c == 64)
      return at + 4 == input.size() && input[at + 2] == '=' && input[at + 3] == '=' && !(b & 15);
    output.push_back(static_cast<char>((b << 4) | (c >> 2)));
    if (d == 64) return at + 4 == input.size() && input[at + 3] == '=' && !(c & 3);
    output.push_back(static_cast<char>((c << 6) | d));
  }
  return true;
}
#endif

struct Options {
  std::string config_path, model, backend, host = "127.0.0.1";
#if defined(_WIN32)
  std::string ffmpeg = "ffmpeg.exe";
#else
  std::string ffmpeg = "/usr/bin/ffmpeg";
#endif
  int port = 8000, threads = 4;
  std::vector<std::string> api_keys;
  bool allow_no_auth = false, metrics_auth = false;
  size_t max_body = 25u << 20, max_speech_body = 1u << 20, max_input_chars = 50000;
  size_t max_buffered = 32u << 20;  // per-connection unsent bytes before a slow reader is dropped
  int request_timeout_s = 600, drain_timeout_s = 30, idle_timeout_s = 75, write_stall_s = 30;
  bool request_timeout_explicit = false;
  int retry_after_s = 1;
  bool check_config = false;      // load every model, print /v1/models, exit (0 = the config is deployable)
  bool exit_on_device_lost = true;  // sticky device error -> unhealthy, drain, exit 75 (the supervisor restarts us)
  std::string lanes_json;           // default lanes.json for engines without one; "auto" = next to the binary
  std::string voice_detector;       // the packaged weights for vad
};

struct Metrics {
  vc::Family<vc::Counter> http_requests{"mm_http_requests_total", "HTTP requests by route and status code", "counter"};
  vc::Family<vc::Counter> cancels{"mm_requests_cancelled_total", "Requests cancelled, by reason", "counter"};
  vc::Family<vc::Counter> audio_seconds{"mm_audio_seconds_total", "Seconds of audio produced", "counter"};
  vc::Family<vc::Counter> bytes_out{"mm_response_bytes_total", "Response body bytes sent", "counter"};
  vc::Family<vc::Histogram> ttfb{"mm_time_to_first_audio_seconds", "Request arrival to first audio byte written",
                                 "histogram", {.005, .01, .02, .05, .1, .2, .3, .5, .75, 1, 2, 5, 10, 30}};
  vc::Family<vc::Histogram> duration{"mm_request_duration_seconds", "Request arrival to last byte",
                                     "histogram", {.01, .05, .1, .2, .5, 1, 2, 5, 10, 20, 30, 60, 120, 300}};
  vc::Family<vc::Histogram> rtf{"mm_request_rtf", "Request duration / audio duration", "histogram",
                                {.01, .02, .05, .1, .2, .3, .5, .75, 1, 1.5, 2, 5}};
  vc::Family<vc::Histogram> reject_latency{"mm_reject_latency_seconds", "Arrival to 429/503 response written",
                                           "histogram", {.0005, .001, .002, .005, .01, .02, .05, .1}};
  std::atomic<int64_t> connections{0}, ws_sessions{0}, active_http_audio{0};
};

// Give long text more time when the server is using its default deadline.
int64_t speech_deadline(int64_t from_ns, const Options& opt, std::string_view input) {
  int64_t seconds = opt.request_timeout_s;
  if (!opt.request_timeout_explicit) seconds = std::max(seconds, int64_t(vc::utf8_chars(input) / 10));
  return from_ns + seconds * 1000000000LL;
}

class Server;

// ===================================================================================================== HTTP
class HttpSession : public std::enable_shared_from_this<HttpSession> {
 public:
  HttpSession(tcp::socket&& s, Server& srv);
  ~HttpSession();
  void run();
  void deliver_headers(const json& h);
  void deliver_audio(std::string&& b, bool fin);
  void deliver_event(const json& ev);
  void deliver_done(int status, json info);
  void deliver_file_done(uint64_t batch, size_t index, int status, json info);

 private:
  void do_read();
  void on_read(beast::error_code ec, size_t);
  void route();
  void send_simple(http::status st, std::string ctype, std::string body, bool close = false,
                   std::vector<std::pair<std::string, std::string>> extra = {});
  void send_error(const vc::Error& e, bool log = true);
  bool authorized();
  void speech();
  void transcriptions();
  void transcribe(vc::AsrParams p);
  void transcribe_files(std::vector<vc::AsrParams> requests, const std::vector<vc::Part>& files);
  vc::Error decode_upload(const vc::Part& file, vc::AsrParams* p);
  void cancel_backend(int reason);
#ifdef MM_GGML_MEDIA
  void generate_media(std::string_view task, bool requires_reference);
  void generate_music();
  void upscale(bool video);
  void submit_media(vc::MediaParams&& p, std::string_view task);
#endif
  void begin_stream(const std::string& ctype);
  void emit_audio(std::string&& b);           // one chunk of the response's audio (raw or SSE delta)
  void finish_tts_ok(const json& info);       // the success tail of a speech response
  void fail_after_done(int status, const json& info);
  bool start_encoder(const json& h);          // server-side encoding (the plugin emits PCM only)
  void enc_write_next();
  void enc_read();
  void stop_encoder(bool kill);
  void enqueue(std::string s);
  void write_next();
  void start_watch();
  void start_deadline(int64_t deadline_ns);
  void end_request(bool keep);
  void abort_connection();
  void log_done(int http_status, const std::string& outcome, const json& extra = {});

  beast::tcp_stream stream_;
  Server& srv_;
  beast::flat_buffer buf_;
  std::optional<http::request_parser<http::string_body>> parser_;
  http::request<http::string_body> req_;
  // per-request state
  std::string rid_, route_, model_, ctype_, voice_, format_;
  bool keep_alive_ = true, active_ = false, done_ = false, headers_sent_ = false, sse_ = false;
  bool writing_ = false, watching_ = false, finish_after_write_ = false, closed_ = false, read_next_ = false;
  bool asr_ = false, asr_stream_ = false, asr_partial_ = false, counted_ = false;
  bool media_ = false;
  std::string media_event_;  // the name of a streamed media request's events, as in OpenAI's image API
  std::string image_device_;
  json picture_;             // the model and prompt to keep inside this request's picture; null for none
  int benchmark_rate_ = 0;
  std::string asr_format_;
  json asr_segments_ = json::array();
  std::vector<vc::AudioPiece> asr_pauses_;  // for srt and vtt
  bool want_words_ = false, want_segments_ = false;
  // Speaker turns that came with a recording: the transcript says who said what.
  bool labelled_ = false, label_words_ = false;  // label_words_: the model times words, so use them
  bool speaker_ = false;  // the model is WeSpeaker, whose vad follows its own publisher
  std::string rttm_name_;  // of the recording, for response_format rttm
  std::vector<vc::SpeakerTurn> turns_;
  // A transcription request with several files runs one backend request per file.
  struct FileRequest {
    uint64_t id = 0;
    std::string name, text;
    json more = json::object();  // a diarizer's turns, and the frame values that were asked for
  };
  std::vector<FileRequest> files_;
  size_t files_left_ = 0;
  uint64_t file_batch_ = 0;  // numbers each several-file request, so late events of an earlier one are ignored
  bool similarity_ = false;  // several-file requests: score every later file's embedding against the first one's
  uint64_t id_ = 0;
  int64_t t0_ = 0, t_first_ = 0, bytes_ = 0, chars_ = 0;
  double audio_s_ = 0;
  std::deque<std::string> outq_;
  size_t outq_bytes_ = 0;
  // Positions in outq_ (in bytes) of the one large audio callback exempt from the slow-reader limit.
  size_t large_audio_start_ = 0, large_audio_end_ = 0;
  std::array<char, 1024> watch_buf_{};
  net::steady_timer stall_;
  net::steady_timer deadline_;
  // Server-side encoding: "" (the engine encoded), "wav" (PCM buffered, header at the end) or an ffmpeg child.
  std::string encode_;
  int enc_rate_ = 24000;
  std::string wav_pcm_;
  // A FLAC that was not asked for as a stream is held, so that its header can say how long it is.
  bool whole_ = false;
  std::string flac_;
  uint64_t flac_samples_ = 0;
  vc::EncoderProc enc_;
#if defined(_WIN32)
  std::optional<net::windows::stream_handle> enc_in_, enc_out_;
#else
  std::optional<net::posix::stream_descriptor> enc_in_, enc_out_;
#endif
  std::deque<std::string> enc_q_;
  bool enc_writing_ = false, enc_input_done_ = false, enc_have_done_ = false;
  json enc_done_info_;
  std::array<char, 16384> enc_buf_{};
};

// The sink handed to the host: hops onto the session's strand. Safe after the session is gone.
struct HttpSink final : vc::Sink {
  std::weak_ptr<HttpSession> s;
  net::any_io_executor ex;
  HttpSink(std::weak_ptr<HttpSession> w, net::any_io_executor e) : s(std::move(w)), ex(std::move(e)) {}
  void on_headers(const json& h) override {
    net::post(ex, [w = s, h] {
      if (auto p = w.lock()) p->deliver_headers(h);
    });
  }
  void on_audio(std::string&& b, bool fin, int64_t) override {
    net::post(ex, [w = s, b = std::move(b), fin]() mutable {
      if (auto p = w.lock()) p->deliver_audio(std::move(b), fin);
    });
  }
  void on_event(const json& ev) override {
    net::post(ex, [w = s, ev] {
      if (auto p = w.lock()) p->deliver_event(ev);
    });
  }
  void on_done(int status, json info) override {
    net::post(ex, [w = s, status, info = std::move(info)]() mutable {
      if (auto p = w.lock()) p->deliver_done(status, std::move(info));
    });
  }
};

// The sink of one file in a several-file transcription. Only the final text is used.
struct FileSink final : vc::Sink {
  std::weak_ptr<HttpSession> s;
  net::any_io_executor ex;
  uint64_t batch;
  size_t index;
  FileSink(std::weak_ptr<HttpSession> w, net::any_io_executor e, uint64_t b, size_t i)
      : s(std::move(w)), ex(std::move(e)), batch(b), index(i) {}
  void on_headers(const json&) override {}
  void on_audio(std::string&&, bool, int64_t) override {}
  void on_event(const json&) override {}
  void on_done(int status, json info) override {
    net::post(ex, [w = s, b = batch, i = index, status, info = std::move(info)]() mutable {
      if (auto p = w.lock()) p->deliver_file_done(b, i, status, std::move(info));
    });
  }
};

// ===================================================================================================== WS
class WsSession : public std::enable_shared_from_this<WsSession> {
 public:
  WsSession(beast::tcp_stream&& s, Server& srv, bool asr, bool realtime)
      : ws_(std::move(s)), asr_deadline_(ws_.get_executor()), srv_(srv), asr_(asr), realtime_(realtime) {}
  ~WsSession();
  void start(http::request<http::string_body> req);
  void deliver_audio(std::string&& b);
  void deliver_event(const json& ev);
  void deliver_done(int status, json info);
  void server_close();  // drain: going away
  net::any_io_executor executor() { return ws_.get_executor(); }

 private:
  void do_read();
  void on_message();
  void on_audio_frame();
  void feed_audio(const std::string& pcm);
  void on_realtime(const std::string& data, bool text);
  void end_turn(int status, const json& info);
  void send_transcript(const json& j);
  void await_audio();
  void send_text(const json& j);
  void push(std::string data, bool text);
  void write_next();
  void close(websocket::close_code code, const std::string& reason);
  void fail(const vc::Error& e, websocket::close_code code);
  bool apply_config(const json& j, std::string* why);
  const char* route_name() const { return realtime_ ? "ws_realtime" : asr_ ? "ws_transcriptions" : "ws_speech"; }

  websocket::stream<beast::tcp_stream> ws_;
  net::steady_timer asr_deadline_;
  Server& srv_;
  const bool asr_, realtime_;
  std::unique_ptr<vc::Realtime> rt_;               // /v1/realtime speaks the Realtime API's events
  std::deque<std::pair<std::string, bool>> held_;  // its messages that came after a commit or a clear
  size_t held_bytes_ = 0;                          // and wait for the end of that turn
  bool finishing_ = false;
  beast::flat_buffer in_;
  struct Out {
    std::string data;
    bool text;
  };
  std::deque<Out> outq_;
  size_t outq_bytes_ = 0;
  bool writing_ = false, closing_ = false, closed_ = false, input_done_ = false, oneshot_ = false;
  json cfg_ = json::object();
  uint64_t id_ = 0;
  bool session_open_ = false, finished_ = false;
  std::string rid_;
  int64_t t0_ = 0, t_first_ = 0, bytes_ = 0;
  std::optional<websocket::close_reason> pending_close_;
  http::request<http::string_body> up_;
};

struct WsSink final : vc::Sink {
  std::weak_ptr<WsSession> s;
  net::any_io_executor ex;
  WsSink(std::weak_ptr<WsSession> w, net::any_io_executor e) : s(std::move(w)), ex(std::move(e)) {}
  void on_headers(const json&) override {}
  void on_audio(std::string&& b, bool, int64_t) override {
    net::post(ex, [w = s, b = std::move(b)]() mutable {
      if (auto p = w.lock()) p->deliver_audio(std::move(b));
    });
  }
  void on_event(const json& ev) override {
    net::post(ex, [w = s, ev] {
      if (auto p = w.lock()) p->deliver_event(ev);
    });
  }
  void on_done(int st, json info) override {
    net::post(ex, [w = s, st, info = std::move(info)]() mutable {
      if (auto p = w.lock()) p->deliver_done(st, std::move(info));
    });
  }
};

// ===================================================================================================== Server
class Server {
 public:
  Server(Options o, std::unique_ptr<vc::Host> h)
      : opt(std::move(o)), host(std::move(h)), acceptor_(net::make_strand(ioc)) {}
  ~Server() { finish_drain(); }
  Options opt;
  std::unique_ptr<vc::Host> host;
  Metrics m;
  net::io_context ioc;
  net::thread_pool decoders{16};  // these wait for ffmpeg, so that no network thread has to
  std::atomic<bool> draining{false};
  std::atomic<bool> unhealthy{false};  // a sticky device error was seen: /health 503, drain, exit 75
  std::mutex ws_mu;
  std::set<std::weak_ptr<WsSession>, std::owner_less<std::weak_ptr<WsSession>>> ws_live;

  bool listen(std::string* err) {
    beast::error_code ec;
    auto addr = net::ip::make_address(opt.host, ec);
    if (ec) {
      *err = "bad --host: " + ec.message();
      return false;
    }
    tcp::endpoint ep{addr, static_cast<unsigned short>(opt.port)};
    acceptor_.open(ep.protocol(), ec);
#if !defined(_WIN32)  // there it would open a port that another program listens on
    if (!ec) acceptor_.set_option(net::socket_base::reuse_address(true), ec);
#endif
    if (!ec) acceptor_.bind(ep, ec);
    if (!ec) acceptor_.listen(net::socket_base::max_listen_connections, ec);
    if (ec) {
      *err = "listen on " + opt.host + ":" + std::to_string(opt.port) + ": " + ec.message();
      return false;
    }
    accept();
    return true;
  }
  void accept() {
    acceptor_.async_accept(net::make_strand(ioc), [this](beast::error_code ec, tcp::socket s) {
      if (ec) {
        if (ec != net::error::operation_aborted && acceptor_.is_open()) accept();
        return;
      }
      if (draining) {  // the acceptor closes at drain start; a connection that raced in is closed
        beast::error_code ig;
        s.close(ig);
        return;
      }
      s.set_option(tcp::no_delay(true));
      std::make_shared<HttpSession>(std::move(s), *this)->run();
      accept();
    });
  }
  void begin_drain() {
    std::lock_guard<std::mutex> lk(drain_mu_);
    if (stop_drain_) return;
    if (draining.exchange(true)) return;
    vc::log_json({{"event", "drain_start"}, {"timeout_s", opt.drain_timeout_s}, {"inflight", host->inflight_total()}});
    net::post(acceptor_.get_executor(), [this] {
      beast::error_code ec;
      acceptor_.close(ec);
    });
    drain_worker_ = std::thread([this] {
      const int64_t t0 = vc::now_ns();
      const int cancelled = host->drain(opt.drain_timeout_s * 1000, stop_drain_);
      vc::log_json({{"event", "drain_done"}, {"cancelled", cancelled}, {"ms", (vc::now_ns() - t0) / 1e6}});
      // Responses already admitted finish writing (bounded), then WebSockets get 1001 on their own strands.
      for (int i = 0; i < 500 && !stop_drain_ && m.active_http_audio.load() > 0; ++i)
        std::this_thread::sleep_for(std::chrono::milliseconds(10));
      if (stop_drain_) return;
      {
        std::lock_guard<std::mutex> lk(ws_mu);
        for (auto& w : ws_live)
          if (auto p = w.lock()) net::post(p->executor(), [p] { p->server_close(); });
      }
      for (int i = 0; i < 200 && !stop_drain_ && m.ws_sessions.load() > 0; ++i)
        std::this_thread::sleep_for(std::chrono::milliseconds(10));
      if (!stop_drain_) std::this_thread::sleep_for(std::chrono::milliseconds(100));
      if (stop_drain_) return;
      vc::log_json({{"event", "drain_flushed"}, {"open_streams", m.active_http_audio.load()}, {"ws", m.ws_sessions.load()}});
      ioc.stop();
    });
  }
  void finish_drain() {
    std::thread worker;
    {
      std::lock_guard<std::mutex> lk(drain_mu_);
      stop_drain_ = true;
      worker = std::move(drain_worker_);
    }
    if (worker.joinable()) worker.join();
  }
  std::string metrics_text() {
    std::ostringstream o;
    m.http_requests.render(o);
    m.cancels.render(o);
    m.audio_seconds.render(o);
    m.bytes_out.render(o);
    m.ttfb.render(o);
    m.duration.render(o);
    m.rtf.render(o);
    m.reject_latency.render(o);
    o << "# TYPE mm_http_connections gauge\nmm_http_connections " << m.connections.load() << "\n";
    o << "# TYPE mm_ws_sessions gauge\nmm_ws_sessions " << m.ws_sessions.load() << "\n";
    o << "# TYPE mm_ready gauge\nmm_ready " << (draining ? 0 : 1) << "\n";
    o << "# TYPE mm_draining gauge\nmm_draining " << (draining ? 1 : 0) << "\n";
    json st = host->stats_json();
    auto gauge = [&](const char* name, const char* help, auto get) {
      o << "# HELP " << name << " " << help << "\n# TYPE " << name << " gauge\n";
      for (auto& [model, j] : st.items()) o << name << "{model=\"" << model << "\"} " << get(j) << "\n";
    };
    auto counter = [&](const char* name, const char* help, const char* key) {
      o << "# HELP " << name << " " << help << "\n# TYPE " << name << " counter\n";
      for (auto& [model, j] : st.items()) o << name << "{model=\"" << model << "\"} " << j.value(key, 0.0) << "\n";
    };
    gauge("mm_requests_inflight", "Requests running in the engine", [](const json& j) { return j.value("inflight", 0); });
    gauge("mm_queue_depth", "Requests waiting for a slot", [](const json& j) { return j.value("queue_depth", 0); });
    gauge("mm_max_inflight", "Configured concurrency", [](const json& j) { return j.value("max_inflight", 0); });
    counter("mm_admitted_total", "Requests admitted (run or queued)", "admitted");
    counter("mm_rejected_busy_total", "Requests rejected with 429 at admission", "rejected_busy");
    counter("mm_rejected_draining_total", "Requests rejected with 503 while draining", "rejected_draining");
    counter("mm_queue_timeouts_total", "Queued requests that timed out (429)", "queue_timeouts");
    counter("mm_rejected_wait_total", "429s because the estimated queue wait exceeded max_queue_wait_ms (subset of rejected_busy)", "rejected_wait");
    gauge("mm_service_ewma_seconds", "Seat-hold time per finished request (EWMA) used by deadline-aware admission",
          [](const json& j) { return j.value("service_ewma_seconds", 0.0); });
    counter("mm_completed_total", "Requests finished OK", "completed");
    counter("mm_failed_total", "Requests failed on the server side (5xx / internal): alert on this", "failed");
    counter("mm_client_errors_total", "Requests the plugin refused as invalid (4xx after admission)", "client_errors");
    counter("mm_engine_cancelled_total", "Requests cancelled (any reason)", "cancelled");
    counter("mm_queue_wait_seconds_total", "Total time spent queued", "queue_wait_seconds_total");
    // Engine gauges (kt2n_stats): one family per numeric key.
    std::map<std::string, std::vector<std::pair<std::string, double>>> eng;
    for (auto& [model, j] : st.items())
      if (j.contains("engine"))
        for (auto& [k, v] : j["engine"].items())
          if (v.is_number()) eng[k].emplace_back(model, v.get<double>());
    for (auto& [k, rows] : eng) {
      o << "# TYPE mm_engine_" << k << " gauge\n";
      for (auto& [model, v] : rows) o << "mm_engine_" << k << "{model=\"" << model << "\"} " << v << "\n";
    }
    o << vc::engine_metrics_text();  // the core's own exposition (mm_metrics_text), one block per engine
    return o.str();
  }

 private:
  tcp::acceptor acceptor_;
  std::mutex drain_mu_;
  std::atomic<bool> stop_drain_{false};
  std::thread drain_worker_;
};

// ===================================================================================================== HttpSession impl
HttpSession::HttpSession(tcp::socket&& s, Server& srv)
    : stream_(std::move(s)), srv_(srv), stall_(stream_.get_executor()), deadline_(stream_.get_executor()) {
  srv_.m.connections.fetch_add(1);
}
HttpSession::~HttpSession() {
  srv_.m.connections.fetch_sub(1);
  if (counted_) srv_.m.active_http_audio.fetch_sub(1);
  if (active_ && !done_ && id_) cancel_backend(0);  // last-resort: never leave engine work behind
  vc::reap_child(enc_.pid, true);
}

void HttpSession::run() {
  net::dispatch(stream_.get_executor(), beast::bind_front_handler(&HttpSession::do_read, shared_from_this()));
}

void HttpSession::do_read() {
  if (closed_) return;
  read_next_ = false;
  parser_.emplace();
  // Beast reads max(512, capacity - size) bytes per read_some: a flat_buffer that never grows reads a 445 KB upload
  // in ~870 tiny reads (~6 ms on an RTX 3060 host). 64 KiB of capacity makes it ~7 reads (core/RFC/indic-cuda-0001).
  buf_.reserve(1 << 16);
  parser_->body_limit(srv_.opt.max_body);
  parser_->header_limit(16 * 1024);
  stream_.expires_after(std::chrono::seconds(srv_.opt.idle_timeout_s));
  http::async_read(stream_, buf_, *parser_, beast::bind_front_handler(&HttpSession::on_read, shared_from_this()));
}

void HttpSession::on_read(beast::error_code ec, size_t) {
  if (ec == http::error::end_of_stream || ec == beast::error::timeout || ec == net::error::operation_aborted) {
    abort_connection();
    return;
  }
  if (ec == http::error::body_limit) {
    keep_alive_ = false;
    t0_ = vc::now_ns();
    route_ = "other";
    send_error(vc::Error::make(MM_ERR_INVALID_REQUEST, 413, "request_too_large", "request body too large"));
    return;
  }
  if (ec) {
    abort_connection();
    return;
  }
  req_ = parser_->release();
  t0_ = vc::now_ns();
  keep_alive_ = req_.keep_alive();
  rid_.clear();
  if (auto h = req_.find("X-Request-Id"); h != req_.end() && vc::valid_request_id(std::string(h->value())))
    rid_ = std::string(h->value());
  if (rid_.empty()) rid_ = vc::new_request_id();
  stream_.expires_never();
  if (websocket::is_upgrade(req_)) {
    const auto target = req_.target();
    const auto path = target.substr(0, target.find('?'));
    const bool realtime = path == "/v1/realtime";
    const bool asr = realtime || path == "/v1/audio/transcriptions/stream";
    route_ = realtime ? "ws_realtime" : asr ? "ws_transcriptions" : "ws_speech";
    if (!asr && target.rfind("/v1/audio/speech/stream", 0) != 0) {
      send_error(vc::Error::make(MM_ERR_MODEL_NOT_FOUND, 404, "not_found", "no WebSocket route at this path"));
      return;
    }
    if (!authorized()) return;
    if (srv_.draining) {
      send_error(vc::unavailable_error("server is draining"));
      return;
    }
    auto ws = std::make_shared<WsSession>(std::move(stream_), srv_, asr, realtime);
    closed_ = true;  // the socket now belongs to the WebSocket session
    ws->start(std::move(req_));
    return;
  }
  route();
}

bool HttpSession::authorized() {
  if (srv_.opt.api_keys.empty()) return true;
  auto h = req_.find(http::field::authorization);
  std::string v = h == req_.end() ? "" : std::string(h->value());
  bool ok = false;
  if (v.rfind("Bearer ", 0) == 0) {
    const std::string key = v.substr(7);
    for (auto& k : srv_.opt.api_keys) ok |= vc::ct_equal(key, k);
  }
  if (!ok)
    send_error(vc::Error::make(MM_ERR_INVALID_REQUEST, 401, "invalid_api_key",
                               "missing or invalid API key (Authorization: Bearer <key>)"));
  return ok;
}

void HttpSession::route() {
  const std::string target(req_.target());
  const std::string path = target.substr(0, target.find('?'));
  const auto method = req_.method();
  media_ = false;
  if (path == "/health" && method == http::verb::get) {
    route_ = "health";
    if (srv_.unhealthy)
      send_simple(http::status::service_unavailable, "application/json", R"({"status":"device_lost"})");
    else
      send_simple(http::status::ok, "application/json", R"({"status":"ok"})");
  } else if (path == "/ready" && method == http::verb::get) {
    route_ = "ready";
    const bool ready = srv_.host->ready() && !srv_.draining && !srv_.unhealthy;
    send_simple(ready ? http::status::ok : http::status::service_unavailable, "application/json",
                ready ? R"({"status":"ready"})" : R"({"status":"draining"})");
  } else if (path == "/metrics" && method == http::verb::get) {
    route_ = "metrics";
    if (srv_.opt.metrics_auth && !authorized()) return;
    send_simple(http::status::ok, "text/plain; version=0.0.4", srv_.metrics_text());
  } else if (path == "/v1/models" && method == http::verb::get) {
    route_ = "models";
    if (!authorized()) return;
    send_simple(http::status::ok, "application/json",
                json{{"object", "list"}, {"data", srv_.host->models_json()}}.dump());
  } else if (path.rfind("/v1/models/", 0) == 0 && method == http::verb::get) {
    route_ = "models";
    if (!authorized()) return;
    const std::string id = path.substr(11);
    for (auto& m : srv_.host->models_json())
      if (m["id"] == id) return send_simple(http::status::ok, "application/json", m.dump());
    send_error(vc::Error::make(MM_ERR_MODEL_NOT_FOUND, 404, "model_not_found", "model " + id + " is not served here", "model"));
  } else if (path == "/v1/audio/speech" && method == http::verb::post) {
    route_ = "speech";
    if (!authorized()) return;
    speech();
  } else if ((path == "/v1/audio/transcriptions" || path == "/v1/audio/translations" || path == "/v1/audio/alignments") &&
             method == http::verb::post) {
    route_ = path.substr(std::string_view("/v1/audio/").size());
    if (!authorized()) return;
    transcriptions();
#ifdef MM_GGML_MEDIA
  } else if ((path == "/v1/images/generations" || path == "/v1/images/edits" || path == "/v1/clips") && method == http::verb::post) {
    route_ = path == "/v1/clips" ? "clips" : "images";
    if (!authorized()) return;
    generate_media(path == "/v1/clips" ? "video" : "image", path == "/v1/images/edits");
  } else if (path == "/v1/audio/music" && method == http::verb::post) {
    route_ = "music";
    if (!authorized()) return;
    generate_music();
  } else if ((path == "/v1/images/upscale" || path == "/v1/videos/upscale") && method == http::verb::post) {
    route_ = "upscale";
    if (!authorized()) return;
    upscale(path == "/v1/videos/upscale");
#endif
  } else if (path == "/v1/device" && method == http::verb::post) {  // from `multimodal serve`: Backend::share_device
    route_ = "device";
    if (!authorized()) return;
    const auto body = vc::parse_client_json(req_.body());
    const auto shared = body.is_object() ? body.find("shared") : body.end();
    if (shared == body.end() || !shared->is_boolean())
      return send_error(vc::Error::make(MM_ERR_INVALID_REQUEST, 400, "invalid_request", "expected {\"shared\": true or false}", "shared"));
    srv_.host->share_device(shared->get<bool>());
    send_simple(http::status::ok, "application/json", R"({"status":"ok"})");
  } else {
    route_ = "other";
    send_error(vc::Error::make(MM_ERR_MODEL_NOT_FOUND, 404, "not_found", "unknown route " + path));
  }
}

#ifdef MM_GGML_MEDIA
void HttpSession::generate_media(std::string_view task, bool requires_reference) {
  const auto invalid = [](std::string field, std::string reason) {
    return vc::Error::make(MM_ERR_INVALID_REQUEST, 400, "invalid_media_request", std::move(reason), std::move(field));
  };
  vc::MediaParams p;
  p.settings = json::object();
  picture_ = nullptr;
  bool stream = false, embed = true;
  try {
    const auto body = vc::parse_client_json(req_.body());
    if (!body.is_object()) return send_error(invalid("body", "expected a JSON object"));
    if (const auto refused = vc::refused_media_field(body, task)) return send_error(invalid(refused->first, refused->second));
    if (const auto value = body.find("stream"); value != body.end() && !value->is_null()) stream = value->get<bool>();
    if (const auto value = body.find("preview"); value != body.end() && !value->is_null()) {
      p.preview = value->get<bool>();
      if (p.preview && (requires_reference || !stream))
        return send_error(invalid("preview", "previews require streamed text to image or text to video"));
    }
    if (const auto value = body.find("embed_settings"); value != body.end() && !value->is_null()) {
      if (!value->is_boolean()) return send_error(invalid("embed_settings", "expected true or false"));
      embed = value->get<bool>();
    }
    p.model = body.value("model", srv_.host->sole_media_model(task));
    p.prompt = body.value("prompt", "");
    if (p.model.empty()) return send_error(invalid("model", "select a model for this media request"));
    if ((p.prompt.empty() && srv_.host->takes_prompt(p.model)) || p.prompt.size() > srv_.opt.max_input_chars || p.prompt.find('\0') != std::string::npos)
      return send_error(invalid("prompt", "expected nonempty text within the prompt limit"));
    // The engines decode PNG.
    // shortcut: converts on the request thread (seconds for a 64 megapixel image); move it to the worker
    // if the runner ever faces untrusted clients.
    const auto picture = [whole = srv_.host->keeps_picture(p.model)](const std::string& text, std::string& out) {
      return decode_media_reference(text, out, 34u << 20) && vc::photo_to_png(out, whole);  // 25 MiB, all a request may hold
    };
    if (const auto ref = body.find("image"); ref != body.end()) {
      if (p.preview && ((ref->is_string() && !ref->get_ref<const std::string&>().empty()) ||
                        (ref->is_array() && !ref->empty())))
        return send_error(invalid("preview", "previews require generation without reference images"));
      if (task == "image" && ref->is_array()) {
        if (ref->size() > 10) return send_error(invalid("image", "at most 10 reference images"));
        for (const auto& item : *ref) {
          std::string image;
          if (!item.is_string() || !picture(item.get_ref<const std::string&>(), image))
            return send_error(invalid("image", "expected base64-encoded PNG or JPEG images of at most 25 MiB and 64 megapixels, in request order"));
          p.image_references.push_back(std::move(image));
        }
      } else if (!ref->is_string() || !picture(ref->get_ref<const std::string&>(), p.reference)) {
        return send_error(invalid("image", "expected a base64-encoded PNG or JPEG image of at most 25 MiB and 64 megapixels"));
      }
    }
    if (const auto mask = body.find("mask"); task == "image" && mask != body.end() && !mask->is_null()) {
      if (!mask->is_string() || !picture(mask->get_ref<const std::string&>(), p.mask))
        return send_error(invalid("mask", "expected a base64-encoded PNG or JPEG mask of at most 25 MiB and 64 megapixels"));
    }
    if (const auto ref = body.find("end_image"); task == "video" && ref != body.end()) {
      if (!ref->is_string() || !picture(ref->get_ref<const std::string&>(), p.end_reference)) {
        return send_error(invalid("end_image", "expected a base64-encoded PNG or JPEG end image of at most 25 MiB and 64 megapixels for a video request"));
      }
    }
    if (const auto ref = body.find("audio_reference"); task == "video" && ref != body.end()) {
      if (!ref->is_string() || !decode_media_reference(ref->get_ref<const std::string&>(), p.audio_reference))
        return send_error(invalid("audio_reference", "expected a base64-encoded WAV for a video request"));
    }
    if (body.contains("audio_start_time")) {
      const auto& value = body["audio_start_time"];
      if (p.audio_reference.empty() || !value.is_number() || !(value.get<double>() >= 0 && value.get<double>() <= 3600))
        return send_error(invalid("audio_start_time", "expected seconds from 0 to 3600 with an audio_reference"));
      p.audio_start_time = value.get<double>();
    }
    // Video editing: redo a time range of a video. The source replaces the images and audio a new clip may take.
    if (const auto ref = body.find("video_reference"); task == "video" && ref != body.end() && !ref->is_null()) {
      if (!p.reference.empty() || !p.end_reference.empty() || !p.audio_reference.empty())
        return send_error(invalid("video_reference", "video_reference cannot be combined with image, end_image or audio_reference"));
      if (!ref->is_string() || !decode_media_reference(ref->get_ref<const std::string&>(), p.video_reference, 34u << 20))
        return send_error(invalid("video_reference", "expected a base64-encoded MP4, MOV, MKV or WebM video of at most 25 MiB"));
    }
    for (const auto& [field, target] : {std::pair{"retake_start_time", &p.retake_start_time},
                                        std::pair{"retake_end_time", &p.retake_end_time}}) {
      if (task != "video" || (p.video_reference.empty() && !body.contains(field))) continue;
      if (p.video_reference.empty() || !body.contains(field) || !body.at(field).is_number() ||
          !(body.at(field).get<double>() >= 0 && body.at(field).get<double>() <= 3600))
        return send_error(invalid(field, "expected seconds from 0 to 3600, with a video_reference"));
      *target = body.at(field).get<double>();
    }
    for (const auto& [field, target] : {std::pair{"retake_video", &p.retake_video}, std::pair{"retake_audio", &p.retake_audio},
                                        std::pair{"retake_keep_source", &p.retake_keep_source}}) {
      if (task != "video" || !body.contains(field) || body.at(field).is_null()) continue;
      if (p.video_reference.empty() || !body.at(field).is_boolean())
        return send_error(invalid(field, "expected true or false, with a video_reference"));
      *target = body.at(field).get<bool>();
    }
    if (!p.video_reference.empty()) {
      if (float from = 0, to = 0; !vc::retake_range(p.retake_start_time, p.retake_end_time, std::numeric_limits<double>::infinity(), from, to))
        return send_error(invalid("retake_end_time", "expected a time after retake_start_time"));
      if (!p.retake_video && !p.retake_audio)
        return send_error(invalid("retake_video", "retake_video and retake_audio cannot both be false"));
    }
    const char* expected = p.reference.empty() ? "t2v" : "i2v";
    if (!p.end_reference.empty()) expected = p.reference.empty() ? "e2v" : "flf2v";
    if (!p.audio_reference.empty()) expected = "a2v";
    if (!p.video_reference.empty()) expected = "retake";
    if (p.preview && task == "video" && std::string_view(expected) != "t2v")
      return send_error(invalid("preview", "previews require text to video without references"));
    const auto clip_kind = body.value("task", expected);
    if (task == "video" && clip_kind != expected)
      return send_error(invalid("task", std::string("use ") + expected + " with the supplied reference images"));
    if (requires_reference && p.reference.empty() && p.image_references.empty())
      return send_error(invalid("image", "a reference image is required"));

    // One video in a request, or up to 10 images, the limit of the OpenAI API.
    if (const auto n = body.find("n"); n != body.end() && !n->is_null() && *n != 1) {
      if (task == "video") return send_error(invalid("n", "one output per request is supported"));
      if (!n->is_number_integer() || *n < 1 || *n > 10) return send_error(invalid("n", "expected 1 to 10 images"));
      p.count = n->get<int>();
    }
    if (body.contains("response_format") && body["response_format"] != "b64_json")
      return send_error(invalid("response_format", "use b64_json for a buffered response"));

    const auto numeric = [&](const char* key, int64_t min, int64_t max) -> vc::Error {
      if (!body.contains(key)) return {};
      const auto& value = body[key];
      if (!value.is_number_integer() || (value.is_number_unsigned() && value.get<uint64_t>() > uint64_t(max)))
        return invalid(key, "expected an integer within the supported range");
      const auto number = value.get<int64_t>();
      if (number < min || number > max) return invalid(key, "value lies outside the supported range");
      p.settings[key] = number;
      return {};
    };
    for (const auto* axis : {"width", "height"})
      if (const auto error = numeric(axis, 32, 4096)) return send_error(error);
    // "auto" leaves the size to the model, as no size does.
    if (body.contains("size") && !(task == "image" && body.at("size") == "auto")) {
      const auto size = body.at("size").get<std::string>();
      const auto split = size.find('x');
      if (split == std::string::npos) return send_error(invalid("size", "expected width and height separated by x"));
      const std::array<std::pair<const char*, std::string_view>, 2> axes{{
          {"width", std::string_view(size).substr(0, split)}, {"height", std::string_view(size).substr(split + 1)}}};
      for (const auto& [axis, token] : axes) {
        int dimension = 0;
        const auto [end, error] = std::from_chars(token.data(), token.data() + token.size(), dimension);
        if (error != std::errc{} || end != token.data() + token.size() || dimension < 32 || dimension > 4096)
          return send_error(invalid("size", "width and height must be integers between 32 and 4096"));
        if (p.settings.contains(axis) && p.settings[axis] != dimension)
          return send_error(invalid("size", "size conflicts with the width or height"));
        p.settings[axis] = dimension;
      }
    }
    if (const auto error = numeric("steps", 1, 250)) return send_error(error);
    if (const auto error = numeric("seed", -1, INT64_MAX)) return send_error(error);
    if (task == "image") {
      if (const auto error = numeric("min_generation_area", 1024, 4096 * 4096)) return send_error(error);
      if (const auto error = numeric("output_resolution", 32, 4096)) return send_error(error);
      if (const auto error = numeric("max_sequence_length", 1, 4096)) return send_error(error);
    }
    if (const auto error = numeric("num_frames", 1, 625)) return send_error(error);
    if (const auto error = numeric("noise_seed", 0, INT64_MAX)) return send_error(error);
    // -1 draws a seed, unless noise_seed already names one. The reply's "effective" block reports it.
    if (const auto seed = p.settings.find("seed"); seed != p.settings.end() && *seed == -1) {
      if (p.settings.contains("noise_seed")) p.settings.erase(seed);
      else *seed = int64_t(std::random_device{}());
    }
    for (const auto& [key, max] : std::array<std::pair<const char*, double>, 3>{{{"guidance_scale", 100}, {"guidance_scale_2", 100}, {"fps", 120}}}) {
      if (!body.contains(key)) continue;
      const auto& value = body[key];
      // An image's guidance 0 turns guidance off (distilled models' own default); backends that need guidance refuse it.
      const bool off = task == "image" && std::string_view(key) == "guidance_scale" && value == 0;
      if (!value.is_number() || !(off || (value.get<double>() > 0 && value.get<double>() <= max)))
        return send_error(invalid(key, "expected a supported positive number"));
      p.settings[key] = value.get<double>();
    }
    if (body.contains("flow_shift")) {  // below 0.01 every step moves to the end of the schedule, and the smallest divide by zero
      const auto& value = body["flow_shift"];
      if (!value.is_number() || !(value.get<double>() >= 0.01 && value.get<double>() <= 20))
        return send_error(invalid("flow_shift", "expected a number from 0.01 to 20"));
      p.settings["flow_shift"] = value.get<double>();
    }
    if (body.contains("boundary_ratio")) {  // Wan2.2: the share of the schedule's time the high-noise expert takes
      const auto& value = body["boundary_ratio"];
      if (!value.is_number() || !(value.get<double>() >= 0 && value.get<double>() <= 1))
        return send_error(invalid("boundary_ratio", "expected a number from 0 to 1"));
      p.settings["boundary_ratio"] = value.get<double>();
    }
    if (body.contains("strength")) {  // how closely a clip keeps its reference images
      const auto& value = body["strength"];
      if (!value.is_number() || !(value.get<double>() >= 0 && value.get<double>() <= 1))
        return send_error(invalid("strength", "expected a number from 0 to 1"));
      p.settings["strength"] = value.get<double>();
    }
    if (body.contains("audio")) p.settings["audio"] = body.at("audio").get<bool>();
    if (task == "image" && body.contains("boxes")) {  // layout boxes; the backend validates their fields
      const auto& boxes = body.at("boxes");
      if (!boxes.is_array() || boxes.size() > 64) return send_error(invalid("boxes", "expected a list of at most 64 boxes"));
      p.settings["boxes"] = boxes;
    }
    if (task == "image" && body.contains("sigmas") && !body.at("sigmas").is_null()) p.settings["sigmas"] = body.at("sigmas");  // checked by the backend
    for (const char* field : {"cfg_normalization", "cfg_truncation", "max_sequence_length", "publisher_precision", "pack_weights",
                              "mu", "std", "alpha", "snapback", "mask_only", "uncond_skip_layers", "slg_layers", "slg_scale", "slg_start",
                              "slg_stop"})  // checked by the backend
      if (task == "image" && body.contains(field) && !body.at(field).is_null()) p.settings[field] = body.at(field);
    if (task == "image" && body.contains("prompt_upsampling")) {
      if (!body.at("prompt_upsampling").is_boolean()) return send_error(invalid("prompt_upsampling", "expected true or false"));
      p.settings["prompt_upsampling"] = body.at("prompt_upsampling");
    }
    for (const char* field : {"negative_prompt", "sampler", "model_revision", "dtype", "quant"}) {
      if (!body.contains(field)) continue;
      auto value = body.at(field).get<std::string>();
      if (value.find('\0') != std::string::npos || value.size() > srv_.opt.max_input_chars)
        return send_error(invalid(field, "expected a text value within the request limit"));
      p.settings[field] = std::move(value);
    }
  } catch (const json::exception&) {
    return send_error(invalid("body", "invalid media request JSON"));
  }
  if (embed && task == "image") {
    picture_ = {{"model", p.model}, {"prompt", p.prompt}};
    if (const auto from = p.image_references.size() + !p.reference.empty(); from) picture_["images"] = from;
  }
  sse_ = stream;
  media_event_ = task == "video" ? "video_generation" : requires_reference ? "image_edit" : "image_generation";
  submit_media(std::move(p), task);
}

// Text (and lyrics) to music: every other field is a setting of the model, which checks each one and refuses the rest.
void HttpSession::generate_music() {
  const auto invalid = [](std::string field, std::string reason) {
    return vc::Error::make(MM_ERR_INVALID_REQUEST, 400, "invalid_media_request", std::move(reason), std::move(field));
  };
  vc::MediaParams p;
  p.settings = json::object();
  picture_ = nullptr;
  bool stream = false;
  try {
    const auto body = vc::parse_client_json(req_.body());
    if (!body.is_object()) return send_error(invalid("body", "expected a JSON object"));
    if (const auto value = body.find("stream"); value != body.end() && !value->is_null()) stream = value->get<bool>();
    p.model = body.value("model", srv_.host->sole_media_model("music"));
    p.prompt = body.value("prompt", "");
    if (p.model.empty()) return send_error(invalid("model", "select a model for this media request"));
    if (p.prompt.empty() || p.prompt.size() > srv_.opt.max_input_chars || p.prompt.find('\0') != std::string::npos)
      return send_error(invalid("prompt", "expected nonempty text within the prompt limit"));
    if (const auto value = body.find("response_format"); value != body.end() && *value != "b64_json")
      return send_error(invalid("response_format", "use b64_json"));
    for (const auto& [key, value] : body.items()) {
      if (value.is_null() || key == "model" || key == "prompt" || key == "stream" || key == "response_format" || key == "user")
        continue;
      if (value.is_string() && value.get_ref<const std::string&>().size() > srv_.opt.max_input_chars && key != "audio_codes")
        return send_error(invalid(key, "expected a text value within the request limit"));
      p.settings[key] = value;
    }
  } catch (const json::exception&) {
    return send_error(invalid("body", "invalid media request JSON"));
  }
  sse_ = stream;
  media_event_ = "music_generation";
  submit_media(std::move(p), "music");
}

// POST /v1/images/upscale: {"model", "image": base64 of a picture file, the upscaler's settings}, and
// /v1/videos/upscale with "video". The file reaches the model as it was sent: its depth, grey and alpha channels are
// part of the result.
void HttpSession::upscale(bool video) {
  const auto invalid = [](std::string field, std::string reason) {
    return vc::Error::make(MM_ERR_INVALID_REQUEST, 400, "invalid_upscale_request", std::move(reason), std::move(field));
  };
  const std::string input = video ? "video" : "image";
  vc::MediaParams p;
  p.settings = json::object();
  p.ffmpeg = srv_.opt.ffmpeg;
  picture_ = nullptr;
  bool stream = false;
  try {
    const auto body = vc::parse_client_json(req_.body());
    if (!body.is_object()) return send_error(invalid("body", "expected a JSON object"));
    p.model = body.value("model", srv_.host->sole_media_model("upscale"));
    if (p.model.empty()) return send_error(invalid("model", "select a model for this upscale request"));
    for (const auto& [key, value] : body.items()) {
      if (key == "model" || value.is_null() || key == "user") continue;
      if (key == input) {
        auto& bytes = video ? p.video : p.reference;
        if (!value.is_string() || !decode_media_reference(value.get_ref<const std::string&>(), bytes, (video ? 256u : 64u) << 20))
          return send_error(invalid(input, "expected a base64-encoded " + input + " file"));
      } else if (key == "stream") {
        if (!value.is_boolean()) return send_error(invalid("stream", "expected true or false"));
        stream = value.get<bool>();
      } else if (key == "response_format") {
        if (value != "b64_json") return send_error(invalid("response_format", "use b64_json"));
      } else {
        p.settings[key] = value;  // checked by the model
      }
    }
  } catch (const json::exception&) {
    return send_error(invalid("body", "invalid upscale request JSON"));
  }
  if (p.reference.empty() && p.video.empty()) return send_error(invalid(input, "a " + input + " to upscale is required"));
  sse_ = stream;
  media_event_ = video ? "video_upscale" : "image_upscale";
  submit_media(std::move(p), "upscale");
}

void HttpSession::submit_media(vc::MediaParams&& p, std::string_view task) {
  image_device_ = media_event_.starts_with("image_") ? srv_.host->media_device(p.model) : std::string{};
  model_ = p.model;
  chars_ = static_cast<int64_t>(p.prompt.size());
  const int64_t deadline = t0_ + int64_t(srv_.opt.request_timeout_s) * p.count * 1000000000LL;  // each image has a request's time
  p.deadline_ns = deadline;
  active_ = media_ = true;
  asr_ = done_ = headers_sent_ = finish_after_write_ = false;
  bytes_ = t_first_ = 0;
  audio_s_ = 0;
  auto sink = std::make_shared<HttpSink>(weak_from_this(), stream_.get_executor());
  if (const auto error = srv_.host->submit_media(std::move(p), task, sink, &id_)) {
    active_ = false;
    return send_error(error);
  }
  srv_.m.active_http_audio.fetch_add(1);
  counted_ = true;
  start_watch();
  start_deadline(deadline);
}
#endif

void HttpSession::send_simple(http::status st, std::string ctype, std::string body, bool close,
                              std::vector<std::pair<std::string, std::string>> extra) {
  auto res = std::make_shared<http::response<http::string_body>>(st, req_.version());
  res->set(http::field::server, "multimodal");
  res->set(http::field::content_type, ctype);
  res->set("X-Request-Id", rid_);
  for (auto& [k, v] : extra) res->set(k, v);
  res->keep_alive(keep_alive_ && !close && !srv_.draining);
  res->body() = std::move(body);
  res->prepare_payload();
  const int code = int(st);
  srv_.m.http_requests.at(vc::lbl({{"route", route_}, {"code", std::to_string(code)}})).fetch_add(1);
  http::async_write(stream_, *res, [self = shared_from_this(), res, code](beast::error_code ec, size_t) {
    if (code == 429 || code == 503)
      self->srv_.m.reject_latency.at(vc::lbl({{"route", self->route_}})).observe((vc::now_ns() - self->t0_) / 1e9);
    if (ec || !res->keep_alive()) return self->abort_connection();
    // A buffered answer to a running request (ASR result, queue timeout, late engine error) may still have the
    // disconnect watcher pending: end_request stops it before the next read starts.
    self->end_request(true);
  });
}

void HttpSession::send_error(const vc::Error& e, bool log) {
  std::vector<std::pair<std::string, std::string>> extra;
  if (e.http == 429 || e.http == 503) extra.emplace_back("Retry-After", std::to_string(srv_.opt.retry_after_s));
  if (e.http == 401) extra.emplace_back("WWW-Authenticate", "Bearer");
  if (!log) {
  } else if (e.http != 429 && e.http != 503 && route_ != "health" && route_ != "metrics")
    vc::log_json({{"event", "request"}, {"rid", rid_}, {"route", route_}, {"status", e.http}, {"code", e.code},
                  {"outcome", "error"}, {"dur_ms", (vc::now_ns() - t0_) / 1e6}});
  else if (e.http == 429 || e.http == 503)
    vc::log_json({{"event", "request"}, {"rid", rid_}, {"route", route_}, {"model", model_}, {"status", e.http},
                  {"code", e.code}, {"outcome", "rejected"}, {"dur_ms", (vc::now_ns() - t0_) / 1e6}});
  send_simple(http::status(e.http ? e.http : 500), "application/json", vc::dump_text(e.to_json()), e.http == 413, extra);
}

void HttpSession::speech() {
  if (req_.body().size() > srv_.opt.max_speech_body) {
    keep_alive_ = false;
    return send_error(vc::Error::make(MM_ERR_INVALID_REQUEST, 413, "request_too_large", "request body too large"));
  }
  json body = vc::parse_client_json(req_.body());
  if (body.is_discarded())
    return send_error(vc::Error::make(MM_ERR_INVALID_REQUEST, 400, "invalid_json", "the body is not valid JSON, or has more than 64 nested levels"));
  vc::TtsParams p;
  const auto accept = req_.find(http::field::accept);
  if (accept != req_.end() && accept->value() == "application/x-ndjson") {
    if (!body.is_object() || !body.contains("sample_rate") || !body["sample_rate"].is_number_integer() ||
        body["sample_rate"] < 8000 || body["sample_rate"] > 192000 ||
        !body.contains("channels") || !body["channels"].is_number_integer() || body["channels"] != 1 ||
        !body.contains("encoding") || body["encoding"] != "pcm_s16le" ||
        !body.contains("stream") || body["stream"] != true ||
        !body.contains("settings") || !body["settings"].is_object() ||
        !body.contains("seed") || !body["seed"].is_number_integer()) {
      return send_error(vc::Error::make(MM_ERR_INVALID_REQUEST, 400, "invalid_pcm_stream",
                                        "NDJSON requires sample_rate, mono pcm_s16le, stream, settings and seed"));
    }
    if (body.contains("reference_audio_b64") || body.contains("reference_text"))
      return send_error(vc::Error::make(MM_ERR_INVALID_REQUEST, 400, "unsupported_parameter",
                                        "NDJSON reference audio is unsupported", "reference_audio_b64"));
    p.benchmark_settings = body["settings"];
    p.benchmark_rate = body["sample_rate"].get<int>();
    if (p.benchmark_settings.contains("voice")) {
      if (body.contains("voice") && body["voice"] != p.benchmark_settings["voice"])
        return send_error(vc::Error::make(MM_ERR_INVALID_REQUEST, 400, "invalid_setting",
                                          "voice and settings.voice must agree", "voice"));
      body["voice"] = p.benchmark_settings["voice"];
    }
    body["response_format"] = "pcm";
    body["stream_format"] = "audio";
  }
  if (vc::Error e = vc::TtsParams::parse(body, &p, srv_.opt.max_input_chars)) return send_error(e);
  if (p.benchmark_rate != 0 && !p.seed)
    return send_error(vc::Error::make(MM_ERR_INVALID_REQUEST, 400, "invalid_pcm_stream",
                                      "NDJSON requires a seed", "seed"));
  model_ = p.model;
  if (!srv_.host->has_model(p.model))
    return send_error(vc::Error::make(MM_ERR_MODEL_NOT_FOUND, 404, "model_not_found", "model " + p.model + " is not served here", "model"));
  p.request_id = rid_;
  p.deadline_ns = speech_deadline(t0_, srv_.opt, p.input);
  voice_ = p.voice;
  format_ = p.response_format;
  sse_ = p.stream_format == "sse";
  benchmark_rate_ = p.benchmark_rate;
  encode_.clear();
  wav_pcm_.clear();
  whole_ = !sse_ && body.value("stream", json()) != true;
  chars_ = int64_t(p.input.size());
  active_ = true;
  done_ = headers_sent_ = finish_after_write_ = false;
  bytes_ = 0;
  audio_s_ = 0;
  t_first_ = 0;
  asr_ = false;
  auto sink = std::make_shared<HttpSink>(weak_from_this(), stream_.get_executor());
  vc::Error e = srv_.host->submit_tts(p, sink, &id_);
  if (e) {
    active_ = false;
    return send_error(e);
  }
  srv_.m.active_http_audio.fetch_add(1);
  counted_ = true;
  start_watch();
  start_deadline(p.deadline_ns);
}

// Whether the plugin behind the model has a name that starts so.
bool plugin_is(const vc::Host& host, const std::string& id, std::string_view prefix) {
  const json models = host.models_json();
  return std::any_of(models.begin(), models.end(), [&](const json& m) {
    return m.value("id", "") == id && m.value("plugin", "").starts_with(prefix);
  });
}

// A FLAC stream of 16-bit samples: its STREAMINFO block comes first and gives the sample size.
bool flac16(std::string_view d) {
  return d.size() > 21 && d.substr(0, 4) == "fLaC" && !(d[4] & 0x7f) &&
         (((uint8_t(d[20]) & 1) << 4) | (uint8_t(d[21]) >> 4)) == 15;  // one less than the bits
}

// WeSpeaker's diarization, which needs to know where the speech is.
bool diarizes(const json& control) {
  const auto asked = control.find("diarization");
  return asked != control.end() && *asked == true;
}

// A 16 kHz WAV of at most two minutes or so: read in milliseconds, without ffmpeg.
bool quick_wav(std::string_view d) {
  return d.size() > 28 && d.size() <= (4u << 20) && d.substr(0, 4) == "RIFF" && d.substr(8, 8) == "WAVEfmt " &&
         d.substr(24, 4) == std::string_view("\x80\x3e\0\0", 4);
}

void HttpSession::transcriptions() {
  auto ct = req_.find(http::field::content_type);
  if (ct == req_.end() || std::string(ct->value()).find("multipart/form-data") == std::string::npos)
    return send_error(vc::Error::make(MM_ERR_INVALID_REQUEST, 400, "invalid_request_error",
                                      "transcriptions need multipart/form-data"));
  std::vector<vc::Part> parts;
  std::string err;
  if (!vc::parse_multipart(std::string(ct->value()), req_.body(), &parts, &err))
    return send_error(vc::Error::make(MM_ERR_INVALID_REQUEST, 400, "invalid_request_error", err));
  // Each part owns its data. Release the original upload before decoding the files.
  std::string{}.swap(req_.body());
  vc::AsrParams p;
  std::vector<vc::Part> files;
  files_.clear();
  asr_format_ = "json";
  asr_pauses_.clear();
  asr_stream_ = false;
  want_words_ = false;
  want_segments_ = false;
  labelled_ = label_words_ = false;
  speaker_ = false;
  turns_.clear();
  const bool aligning = route_ == "alignments";
  std::string transcript;
  for (auto& part : parts) {
    // These go into the JSON of the controls, and a plugin may put them into its reply.
    if (((part.name == "text" && aligning) || part.name == "model" || part.name == "language" || part.name == "prompt" ||
         part.name == "response_format") && !vc::is_utf8(part.data))
      return send_error(vc::Error::make(MM_ERR_INVALID_REQUEST, 400, "invalid_request_error",
                                        part.name + " must be UTF-8 text", part.name));
    if (part.name == "file") files.push_back(std::move(part));
    else if (part.name == "text" && aligning) transcript = std::move(part.data);
    else if (part.name == "model") p.model = part.data;
    else if (part.name == "precision_selector") p.precision_selector = std::move(part.data);
    else if (part.name == "language") p.language = part.data;
    else if (part.name == "prompt") p.prompt = part.data;
    else if (part.name == "response_format") asr_format_ = part.data;
    else if (part.name == "temperature") {
      char* end = nullptr;
      p.temperature = std::strtod(part.data.c_str(), &end);
      if (end == part.data.c_str() || end != part.data.c_str() + part.data.size() ||
          !std::isfinite(p.temperature) || p.temperature < 0.0 || p.temperature > 1.0)
        return send_error(vc::Error::make(MM_ERR_INVALID_REQUEST, 400, "invalid_temperature",
                                          "temperature must be between zero and one", "temperature"));
    }
    else if (part.name == "beam_size") {
      const auto* end = part.data.data() + part.data.size();
      const auto parsed = std::from_chars(part.data.data(), end, p.beam_size);
      // TinyASR takes a beam of up to 16; the other models' backends refuse more than 8.
      if (parsed.ec != std::errc{} || parsed.ptr != end || p.beam_size < 0 || p.beam_size > 16)
        return send_error(vc::Error::make(MM_ERR_INVALID_REQUEST, 400, "invalid_beam_size",
                                          "beam_size must be an integer from 0 (default) to 8, or to 16 for TinyASR (1 is greedy)",
                                          "beam_size"));
    }
    else if (part.name == "vad_threshold") {
      char* end = nullptr;
      const double threshold = std::strtod(part.data.c_str(), &end);
      if (end == part.data.c_str() || end != part.data.c_str() + part.data.size() ||
          !vc::SpeechFinder::valid_threshold(threshold))
        return send_error(vc::Error::make(MM_ERR_INVALID_REQUEST, 400, "invalid_vad_threshold",
                                          "vad_threshold must be between 0 and 1", "vad_threshold"));
      p.vad_threshold = static_cast<float>(threshold);
    }
    else if (part.name == "vad") {
      if (part.data == "true" || part.data == "1") p.vad = true;
      else if (part.data == "false" || part.data == "0") p.vad = false;
      else return send_error(vc::Error::make(MM_ERR_INVALID_REQUEST, 400, "invalid_vad",
                                             "vad must be true or false (1 or 0)", "vad"));
    }
    else if (part.name == "stream") asr_stream_ = part.data == "true" || part.data == "1";
    else if (part.name == "speaker_turns") {  // {"words": bool, "turns": [{"speaker", "start", "end"}]}, from the router
      const auto given = vc::parse_client_json(part.data);
      // Each word is matched against each turn, so the count is bounded: far above a turn a second for four hours.
      bool valid = given.is_object() && given.contains("turns") && given["turns"].is_array() &&
                   given["turns"].size() <= 50000 &&
                   (!given.contains("words") || given["words"].is_boolean());
      for (size_t i = 0; valid && i < given["turns"].size(); ++i) {
        const auto& turn = given["turns"][i];
        valid = turn.is_object() && turn.contains("speaker") && turn["speaker"].is_string() && turn.contains("start") &&
                turn["start"].is_number() && turn.contains("end") && turn["end"].is_number() &&
                turn["end"].get<double>() >= turn["start"].get<double>();
        if (valid) turns_.push_back({turn["start"].get<double>(), turn["end"].get<double>(), turn["speaker"].get<std::string>()});
      }
      if (!valid)
        return send_error(vc::Error::make(MM_ERR_INVALID_REQUEST, 400, "invalid_request_error",
                                          "speaker_turns must list each turn's speaker, start and end", "speaker_turns"));
      labelled_ = true;
      label_words_ = given.value("words", false);
    }
    else if (part.name == "timestamp_granularities[]" || part.name == "timestamp_granularities") {
      want_words_ |= part.data == "word";
      want_segments_ |= part.data == "segment";
    }
    else if (part.name == "control") {  // KittenML extension: model-specific controls as one JSON object
      // Controls can carry a transcript to align, so they share the server's text input limit.
      p.control = vc::parse_client_json(part.data);
      const size_t limit = std::max<size_t>(4096, srv_.opt.max_input_chars);
      if (!p.control.is_object() || part.data.size() > limit)
        return send_error(vc::Error::make(MM_ERR_INVALID_REQUEST, 400, "invalid_request_error",
                                          "control must be a JSON object of at most " + std::to_string(limit) +
                                              " bytes (the server's --max-input-chars)", "control"));
    }
  }
  p.translate = route_ == "translations";
  if (aligning) {
    if (transcript.empty() || transcript.size() > srv_.opt.max_input_chars)
      return send_error(vc::Error::make(MM_ERR_INVALID_REQUEST, 400, "invalid_request_error",
                                        "text must be the transcript to align, at most " + std::to_string(srv_.opt.max_input_chars) +
                                            " bytes (the server's --max-input-chars)", "text"));
    p.control["align_text"] = std::move(transcript);
    want_words_ = true;
  }
  if (p.model.empty()) return send_error(vc::Error::make(MM_ERR_INVALID_REQUEST, 400, "invalid_request_error", "model is required", "model"));
  model_ = p.model;
  if (files.empty())
    return send_error(vc::Error::make(MM_ERR_INVALID_REQUEST, 400, "invalid_request_error", "file is required", "file"));
  if (std::any_of(files.begin(), files.end(), [](const vc::Part& f) { return f.data.empty(); }))
    return send_error(vc::Error::make(MM_ERR_INVALID_REQUEST, 400, "invalid_request_error", "the audio file is empty", "file"));
  static const std::set<std::string> kFormats = {"json", "text", "verbose_json", "srt", "vtt", "rttm"};
  if (!kFormats.count(asr_format_))
    return send_error(vc::Error::make(MM_ERR_INVALID_REQUEST, 400, "invalid_response_format",
                                      "response_format must be json, text, verbose_json, srt, vtt or rttm",
                                      "response_format"));
  if (!srv_.host->has_model(p.model))
    return send_error(vc::Error::make(MM_ERR_MODEL_NOT_FOUND, 404, "model_not_found", "model " + p.model + " is not served here", "model"));
  if (labelled_ && (asr_stream_ || files.size() > 1))
    return send_error(vc::Error::make(MM_ERR_INVALID_REQUEST, 400, "invalid_request_error",
                                      "speaker labels need one whole recording, without stream", "speaker_turns"));
  // Only these need to know the model, and finding out lists every model: other requests pay nothing.
  speaker_ = (p.vad.value_or(false) || p.control.contains("speech") || p.control.contains("diarization")) &&
             plugin_is(*srv_.host, p.model, "wespeaker-");
  if (p.vad_threshold && (!p.vad.value_or(false) || speaker_))
    return send_error(vc::Error::make(MM_ERR_INVALID_REQUEST, 400, "unsupported_parameter",
                                      "vad_threshold requires vad=true with a speech recognition model", "vad_threshold"));
  if (speaker_ && p.control.contains("speech"))
    return send_error(vc::Error::make(MM_ERR_INVALID_REQUEST, 400, "invalid_request_error",
                                      "speech is not a control: the server finds the speech with vad", "control"));
  if (asr_format_ == "rttm") {  // who speaks when, one line for each turn, as diarization tools read it
    // Nemotron's turns name their speaker, and so do pyannote's, WeSpeaker's and a transcript that came with turns.
    if (asr_stream_ || !(labelled_ || (speaker_ && diarizes(p.control)) ||
                         plugin_is(*srv_.host, p.model, "nemotron-3-diarization") ||
                         plugin_is(*srv_.host, p.model, "pyannote-")))
      return send_error(vc::Error::make(MM_ERR_INVALID_REQUEST, 400, "invalid_response_format",
                                        "rttm needs speaker turns, without stream", "response_format"));
    // The recording's name is the second field of every line, which spaces would split.
    rttm_name_ = files[0].filename.substr(files[0].filename.find_last_of("/\\") + 1);
    rttm_name_ = rttm_name_.substr(0, rttm_name_.find_last_of('.'));
    for (char& c : rttm_name_)
      if (static_cast<unsigned char>(c) <= ' ') c = '_';
    if (rttm_name_.empty()) rttm_name_ = "audio";
  }
  if (files.size() > 1) {
    if (asr_stream_ || want_words_ || want_segments_ || (asr_format_ != "json" && asr_format_ != "text"))
      return send_error(vc::Error::make(MM_ERR_INVALID_REQUEST, 400, "invalid_request_error",
                                        "several files need response_format json or text, without stream or timestamps",
                                        "file"));
    // The same as a model's default number of requests in flight, so one request's files run together.
    constexpr size_t kMaxFiles = 16;
    if (files.size() > kMaxFiles)
      return send_error(vc::Error::make(MM_ERR_INVALID_REQUEST, 400, "invalid_request_error",
                                        "send at most " + std::to_string(kMaxFiles) + " files in one request", "file"));
    if (diarizes(p.control))
      return send_error(vc::Error::make(MM_ERR_INVALID_REQUEST, 400, "invalid_request_error",
                                        "diarization takes one recording per request", "file"));
    if (p.control.contains("align_text"))
      return send_error(vc::Error::make(MM_ERR_INVALID_REQUEST, 400, "invalid_request_error",
                                        "align_text takes one recording per request", "align_text"));
    similarity_ = false;
    if (const auto it = p.control.find("similarity"); it != p.control.end()) {
      if (!it->is_boolean() || (it->get<bool>() && asr_format_ != "json"))
        return send_error(vc::Error::make(MM_ERR_INVALID_REQUEST, 400, "invalid_request_error",
                                          "similarity must be true or false and needs response_format json", "control"));
      similarity_ = it->get<bool>();
      p.control.erase("similarity");  // the models do not see it: each embeds one file
      if (similarity_) {  // refused here, before any file is decoded or transcribed
        if (!plugin_is(*srv_.host, p.model, "wespeaker-"))
          return send_error(vc::Error::make(MM_ERR_INVALID_REQUEST, 400, "invalid_request_error",
                                            "similarity needs a speaker embedding model", "control"));
      }
    }
  }
  const bool quick = !p.vad.value_or(false) && !(speaker_ && diarizes(p.control)) && asr_format_ != "srt" && asr_format_ != "vtt" &&
                     std::all_of(files.begin(), files.end(), [](const vc::Part& f) { return quick_wav(f.data); });
  auto decode = [self = shared_from_this(), p = std::move(p), files = std::move(files)]() mutable {
    std::vector<vc::AsrParams> requests(files.size(), p);
    vc::Error error;
    for (size_t i = 0; i < files.size() && !error; ++i) {
      error = self->decode_upload(files[i], &requests[i]);
      if (error && files.size() > 1) {
        // Names the upload that failed, so a client can tell which of its files to fix.
        const std::string name = files[i].filename.empty() ? "" : " (" + files[i].filename + ")";
        error.message = "file " + std::to_string(i + 1) + name + ": " + error.message;
      }
    }
    net::dispatch(self->stream_.get_executor(),
                  [self, error, requests = std::move(requests), files = std::move(files)]() mutable {
      if (error) return self->send_error(error);
      if (files.size() > 1) return self->transcribe_files(std::move(requests), files);
      self->transcribe(std::move(requests.front()));
    });
  };
  // Many compressed uploads at once would hold every network thread, and then nobody reads the live audio.
  if (quick) decode();
  else net::post(srv_.decoders, std::move(decode));
}

void HttpSession::transcribe(vc::AsrParams p) {
  p.sample_rate = 16000;
  p.request_id = rid_;
  // A text to align comes back with the times of its words, which is all that the model adds to it.
  want_words_ |= p.control.contains("align_text");
  p.word_timestamps = want_words_ || label_words_;
  p.segment_timestamps = want_words_ || want_segments_ || labelled_ || asr_format_ == "verbose_json" ||
                         asr_format_ == "srt" || asr_format_ == "vtt" || asr_format_ == "rttm";
  p.partial_text = asr_stream_;
  audio_s_ = double(p.pcm.size()) / p.sample_rate;
  // A long recording gets at least its own length.
  const int64_t deadline_ns = t0_ + int64_t(std::max<double>(srv_.opt.request_timeout_s, audio_s_) * 1e9);
  p.deadline_ns = deadline_ns;
  asr_ = true;
  benchmark_rate_ = 0;
  sse_ = asr_stream_;
  asr_segments_ = json::array();
  asr_partial_ = false;
  active_ = true;
  done_ = headers_sent_ = finish_after_write_ = false;
  bytes_ = 0;
  t_first_ = 0;
  auto sink = std::make_shared<HttpSink>(weak_from_this(), stream_.get_executor());
  vc::Error e = srv_.host->submit_asr(std::move(p), sink, &id_);
  if (e) {
    active_ = false;
    return send_error(e);
  }
  start_watch();
  start_deadline(deadline_ns);
}

const std::shared_ptr<const vc::VoiceDetector>& voice_detector(const Options& opt) {
  static const auto detector = vc::VoiceDetector::load(opt.voice_detector);
  return detector;
}

vc::Error need_detector(const Options& opt, vc::AsrParams* p) {
  if (!voice_detector(opt))
    return vc::Error::make(MM_ERR_UNSUPPORTED, 400, "unsupported_parameter",
                           "vad needs share/multimodal/silero_vad_16k.safetensors, which is missing or damaged", "vad");
  p->detector = voice_detector(opt);
  return {};
}

// Decodes an uploaded file to 16 kHz mono samples. Finds the speech in it for vad, and the pauses for subtitles.
vc::Error HttpSession::decode_upload(const vc::Part& file, vc::AsrParams* p) {
  auto* pcm = &p->pcm;
  auto* source_s = &p->source_duration_s;  // the upload's own duration
  int rate = 0;
  std::string err;
  bool pcm16 = false;
  const bool is_wav = vc::decode_wav(file.data, pcm, &rate, &err, nullptr, &pcm16);
  if (is_wav && !err.empty()) return vc::Error::make(MM_ERR_INVALID_REQUEST, 400, "invalid_audio", err, "file");
  if (is_wav) *source_s = double(pcm->size()) / rate;
  if (is_wav && *source_s > vc::kMaxDecodeSeconds)
    return vc::Error::make(MM_ERR_INVALID_REQUEST, 400, "invalid_audio", vc::kTooLong, "file");
  if (!is_wav || rate != 16000) {
    // A plain WAV at a common rate is resampled here. Non-WAV containers and the other WAVs go through ffmpeg in a
    // child process (time-limited).
    std::vector<float> dec;
    std::string ferr;
    if ((is_wav && vc::resample_upload(file.data, &dec)) ||
        vc::ffmpeg_decode(srv_.opt.ffmpeg, file.data, 16000, &dec, &ferr)) {
      pcm->swap(dec);
    } else if (is_wav) {
      *pcm = vc::resample(*pcm, rate, 16000);
    } else {
      return vc::Error::make(MM_ERR_INVALID_REQUEST, 400, "invalid_audio", ferr, "file");
    }
  }
  if (pcm->empty()) return vc::Error::make(MM_ERR_INVALID_REQUEST, 400, "invalid_audio", "no audio samples", "file");
  if (!is_wav) *source_s = double(pcm->size()) / 16000;
  const bool turns = speaker_ && diarizes(p->control);
  if (turns || p->vad.value_or(false)) {
    if (vc::Error e = need_detector(srv_.opt, p)) return e;
    if (speaker_) {
      // WeSpeaker finds the speech here, and the model takes its times as a control: its diarization hears each stretch,
      // its --vad the stretches joined. The publisher hands Silero values in [-1, 1] for diarization. For --vad, with
      // torchaudio 2.8 and older, it hands over the 16-bit values of a 16-bit WAV or FLAC, which finds more of a quiet
      // voice; other files go in [-1, 1] here, which is what the publisher gives for float WAV and MP3.
      const float gain = !turns && (pcm16 || flac16(file.data)) ? 32768.f : 1.f;
      json speech = json::array();
      for (const auto& [from, to] : p->detector->timestamps(*pcm, gain)) speech.push_back({from, to});
      if (speech.empty() && !turns)
        return vc::Error::make(MM_ERR_INVALID_REQUEST, 400, "invalid_audio", "no speech found in the recording", "file");
      p->control["speech"] = std::move(speech);
    } else {
      p->speech = p->detector->speech(*pcm, &asr_pauses_, p->vad_threshold);  // 2 ms for each second of audio
    }
  } else if (const auto& detector = voice_detector(srv_.opt); detector && !asr_stream_ && (asr_format_ == "srt" || asr_format_ == "vtt")) {
    detector->speech(*pcm, &asr_pauses_);
  }
  return {};
}

// Several files in one request. Each runs as its own backend request, so they share the model like
// concurrent requests do and a model that batches decodes them together. The response lists the
// transcripts in upload order: {"transcripts": [{"file": ..., "text": ...}, ...]} for json, one line each
// for text.
void HttpSession::transcribe_files(std::vector<vc::AsrParams> requests, const std::vector<vc::Part>& files) {
  double seconds = 0;
  for (const auto& request : requests) seconds += double(request.pcm.size()) / 16000;
  const int64_t deadline_ns = t0_ + int64_t(std::max<double>(srv_.opt.request_timeout_s, seconds) * 1e9);
  audio_s_ = seconds;
  asr_ = true;
  benchmark_rate_ = 0;
  sse_ = false;
  asr_segments_ = json::array();
  active_ = true;
  done_ = headers_sent_ = finish_after_write_ = false;
  bytes_ = 0;
  t_first_ = 0;
  ++file_batch_;
  files_.assign(files.size(), {});
  files_left_ = files.size();
  for (size_t i = 0; i < files.size(); ++i) {
    auto& request = requests[i];
    files_[i].name = files[i].filename;
    request.sample_rate = 16000;
    request.request_id = rid_ + "." + std::to_string(i);
    request.word_timestamps = request.segment_timestamps = false;
    request.deadline_ns = deadline_ns;
    auto sink = std::make_shared<FileSink>(weak_from_this(), stream_.get_executor(), file_batch_, i);
    if (vc::Error e = srv_.host->submit_asr(std::move(request), sink, &files_[i].id)) {
      files_.resize(i);
      if (i) cancel_backend(0);
      files_.clear();
      active_ = false;
      return send_error(e);
    }
  }
  id_ = files_.front().id;
  start_watch();
  start_deadline(deadline_ns);
}

// The WeSpeaker publisher's score, (cosine + 1) / 2, of each later file's embedding against the first file's.
// False unless every transcript is an array of numbers of one length.
static bool add_similarity(json& transcripts) {
  std::vector<double> first;
  for (size_t i = 0; i < transcripts.size(); ++i) {
    const json values = json::parse(transcripts[i]["text"].get<std::string>(), nullptr, false);
    if (!values.is_array() || values.empty() ||
        !std::all_of(values.begin(), values.end(), [](const json& v) { return v.is_number(); }))
      return false;
    const auto embedding = values.get<std::vector<double>>();
    if (!i) first = embedding;
    if (embedding.size() != first.size()) return false;
    if (!i) continue;
    double dot = 0, a = 0, b = 0;
    for (size_t j = 0; j < first.size(); ++j) {
      dot += first[j] * embedding[j];
      a += first[j] * first[j];
      b += embedding[j] * embedding[j];
    }
    transcripts[i]["similarity"] = (dot / std::max(std::sqrt(a * b), 1e-12) + 1) / 2;
  }
  return true;
}

void HttpSession::deliver_file_done(uint64_t batch, size_t index, int status, json info) {
  if (batch != file_batch_ || files_.empty() || done_ || closed_ || !active_) return;
  if (status != MM_OK) {
    cancel_backend(0);
    files_.clear();
    return deliver_done(status, std::move(info));
  }
  files_[index].text = info.value("text", "");
  // A diarizer's text holds the speakers' names alone: who spoke when is in its segments.
  if (const auto segments = info.find("segments"); segments != info.end() && !segments->empty() && (*segments)[0].contains("speaker"))
    files_[index].more["segments"] = std::move(*segments);
  for (const char* key : {"frame_probabilities", "frame_embeddings"})
    if (info.contains(key)) files_[index].more[key] = std::move(info[key]);
  if (--files_left_) return;
  json transcripts = json::array();
  std::string lines;
  const bool turns = std::any_of(files_.begin(), files_.end(), [](const auto& file) { return file.more.contains("segments"); });
  for (auto& file : files_) {
    json transcript = std::move(file.more);
    transcript["file"] = file.name;
    transcript["text"] = file.text;
    if (turns && !transcript.contains("segments")) transcript["segments"] = json::array();  // a file with no speech
    transcripts.push_back(std::move(transcript));
    lines += file.text + "\n";
  }
  if (similarity_ && !add_similarity(transcripts)) {
    files_.clear();
    return deliver_done(MM_ERR_INVALID_REQUEST,
                        vc::Error::make(MM_ERR_INVALID_REQUEST, 400, "invalid_request_error",
                                        "similarity needs a speaker embedding model", "control").to_json());
  }
  files_.clear();
  done_ = true;
  deadline_.cancel();
  active_ = false;
  log_done(200, "ok");
  if (asr_format_ == "text") return send_simple(http::status::ok, "text/plain; charset=utf-8", std::move(lines));
  send_simple(http::status::ok, "application/json", vc::dump_text(json{{"transcripts", transcripts}}));
}

// Cancels the backend work of the current request: one request, or one per file.
void HttpSession::cancel_backend(int reason) {
  if (files_.empty()) return srv_.host->cancel(id_, reason);
  for (const auto& file : files_) srv_.host->cancel(file.id, reason);
}

void HttpSession::start_deadline(int64_t deadline_ns) {
  deadline_.expires_after(std::chrono::nanoseconds(std::max<int64_t>(0, deadline_ns - vc::now_ns())));
  deadline_.async_wait([w = weak_from_this(), id = id_](beast::error_code ec) {
    if (ec) return;
    auto self = w.lock();
    if (!self || self->closed_ || !self->active_ || self->done_ || self->id_ != id) return;
    // Close after the deadline response because the backend can still post events for this request.
    self->keep_alive_ = false;
    self->cancel_backend(1);
    const auto error = vc::Error::make(MM_ERR_DEADLINE_EXCEEDED, 504, "deadline_exceeded", "request deadline exceeded");
    self->deliver_done(error.status, error.to_json());
  });
}

// Watches the idle socket while a request runs: EOF or a reset means the client is gone -> cancel.
void HttpSession::start_watch() {
  if (watching_ || closed_) return;
  watching_ = true;
  stream_.socket().async_read_some(
      net::buffer(watch_buf_), [self = shared_from_this()](beast::error_code ec, size_t n) {
        self->watching_ = false;
        if (ec == net::error::operation_aborted) {
          if (self->read_next_) self->do_read();
          return;
        }
        if (ec) {  // client went away
          if (self->active_ && !self->done_) {
            self->srv_.m.cancels.at(vc::lbl({{"reason", "client_disconnect"}})).fetch_add(1);
            self->cancel_backend(0);
            self->log_done(499, "client_disconnect");
            self->done_ = true;  // a write failing on the same socket later must not log/count it again
          }
          self->closed_ = true;
          beast::error_code ig;
          self->stream_.socket().close(ig);
          return;
        }
        // Pipelined bytes of the next request: keep them for the parser, keep watching.
        auto mb = self->buf_.prepare(n);
        std::memcpy(mb.data(), self->watch_buf_.data(), n);
        self->buf_.commit(n);
        if (self->active_) self->start_watch();
        else if (self->read_next_) self->do_read();
      });
}

void HttpSession::begin_stream(const std::string& ctype) {
  headers_sent_ = true;
  std::string h = "HTTP/1.1 200 OK\r\nServer: multimodal\r\nContent-Type: " + ctype +
                  "\r\nTransfer-Encoding: chunked\r\nX-Request-Id: " + rid_ + "\r\nCache-Control: no-cache\r\n";
  if (!keep_alive_) h += "Connection: close\r\n";
  h += "\r\n";
  enqueue(std::move(h));
}

static std::string chunk(const std::string& data) {
  char hex[24];
  std::snprintf(hex, sizeof(hex), "%zx\r\n", data.size());
  std::string out;
  out.reserve(data.size() + 32);
  out += hex;
  out += data;
  out += "\r\n";
  return out;
}

void HttpSession::deliver_headers(const json& h) {
  if (done_ || closed_ || !active_ || headers_sent_ || asr_) return;
  if (benchmark_rate_ != 0) {
    if (h.value("sample_rate", 0) != benchmark_rate_) {
      cancel_backend(0);
      return deliver_done(MM_ERR_INTERNAL, vc::Error::make(MM_ERR_INTERNAL, 500, "pcm_rate_mismatch",
                                                           "backend PCM rate changed").to_json());
    }
    begin_stream("application/x-ndjson");
    enqueue(chunk(json{{"type", "metadata"}, {"sample_rate", benchmark_rate_}, {"channels", 1},
                       {"encoding", "pcm_s16le"}}.dump() + "\n"));
    return;
  }
  ctype_ = h.value("content_type", vc::content_type_for(format_, sse_));
  encode_ = h.value("encode", "");
  if (!encode_.empty() && !start_encoder(h)) {
    // No encoder: fail the request before any byte is sent (the engine work is cancelled).
    cancel_backend(0);
    done_ = true;
    active_ = false;
    log_done(500, "error", json{{"code", "encoder_unavailable"}});
    return send_error(vc::Error::make(MM_ERR_INTERNAL, 500, "encoder_unavailable",
                                      "response_format " + format_ + " needs FFmpeg, which failed; install it on the server or use wav"),
                      false);
  }
  // The WAV header needs the final sample count, and no audio is sent before it is ready.
  if (encode_ != "wav" || sse_) begin_stream(ctype_);
}

bool HttpSession::start_encoder(const json& h) {
  enc_rate_ = h.value("sample_rate", 24000);
  wav_pcm_.clear();
  flac_.clear();
  flac_samples_ = 0;
  enc_q_.clear();
  enc_writing_ = enc_input_done_ = enc_have_done_ = false;
  if (encode_ == "wav") return true;
  std::string err;
  if (!vc::spawn_encoder(srv_.opt.ffmpeg, encode_, enc_rate_, &enc_, &err)) {
    vc::log_json({{"event", "encoder_error"}, {"rid", rid_}, {"format", encode_}, {"error", err}});
    return false;
  }
  enc_in_.emplace(stream_.get_executor(), enc_.in);
  enc_out_.emplace(stream_.get_executor(), enc_.out);
  enc_read();
  return true;
}

void HttpSession::enc_read() {
  enc_out_->async_read_some(net::buffer(enc_buf_), [self = shared_from_this()](beast::error_code ec, size_t n) {
    if (!self->enc_out_) return;
    if (n > 0 && self->whole_ && self->encode_ == "flac") self->flac_.append(self->enc_buf_.data(), n);
    else if (n > 0 && !self->closed_) self->emit_audio(std::string(self->enc_buf_.data(), n));
    if (!self->enc_out_) return;  // a client that reads too slowly was dropped
    if (!ec) return self->enc_read();
    // EOF (or a pipe error): the encoder is finished.
    bool eof = ec == net::error::eof;
#if defined(_WIN32)
    eof = eof || (ec.category() == boost::system::system_category() && ec.value() == ERROR_BROKEN_PIPE);
#endif
    const bool ok = eof && self->enc_have_done_;
    self->stop_encoder(!ok);
    if (self->closed_ || !self->active_) return;
    if (ok) {
      if (!self->flac_.empty()) {
        vc::set_flac_samples(self->flac_, self->flac_samples_);
        self->emit_audio(std::exchange(self->flac_, {}));
      }
      return self->finish_tts_ok(self->enc_done_info_);
    }
    self->log_done(500, "error_mid_stream", json{{"code", "encoder_failed"}});
    self->abort_connection();
  });
}

void HttpSession::enc_write_next() {
  if (enc_writing_ || !enc_in_) return;
  if (enc_q_.empty()) {
    if (enc_input_done_) {  // all PCM written: EOF lets ffmpeg flush its last frames
      beast::error_code ig;
      enc_in_->close(ig);
      enc_in_.reset();
    }
    return;
  }
  enc_writing_ = true;
  net::async_write(*enc_in_, net::buffer(enc_q_.front()), [self = shared_from_this()](beast::error_code ec, size_t) {
    self->enc_writing_ = false;
    if (ec) return;  // the read side reports the failure
    self->enc_q_.pop_front();
    self->enc_write_next();
  });
}

void HttpSession::stop_encoder(bool kill) {
  beast::error_code ig;
  if (enc_in_) enc_in_->close(ig);
  if (enc_out_) enc_out_->close(ig);
  enc_in_.reset();
  enc_out_.reset();
  vc::reap_child(enc_.pid, kill);
  enc_ = vc::EncoderProc{};
}

void HttpSession::deliver_audio(std::string&& b, bool) {
  if (done_ || closed_ || !active_ || asr_) return;
  if (b.empty()) return;  // an encoder flush with no bytes: a zero-length chunk would end the HTTP response
  if (encode_ == "wav") {
    wav_pcm_ += b;
    return;
  }
  if (!encode_.empty()) {
    flac_samples_ += b.size() / 2;
    enc_q_.push_back(std::move(b));  // no limit: a fast model can be done before FFmpeg is, as with WAV above
    return enc_write_next();
  }
  emit_audio(std::move(b));
}

void HttpSession::emit_audio(std::string&& b) {
  if (b.empty() || closed_) return;
  if (benchmark_rate_ != 0 && (!headers_sent_ || b.size() % 2 != 0)) {
    cancel_backend(0);
    return deliver_done(MM_ERR_INTERNAL, vc::Error::make(MM_ERR_INTERNAL, 500, "invalid_pcm",
                                                         "backend PCM framing is invalid").to_json());
  }
  // One audio callback can exceed the limit, so count only the other queued bytes while it drains.
  const size_t large_audio_bytes = large_audio_end_ - large_audio_start_;
  if (outq_bytes_ - large_audio_bytes > srv_.opt.max_buffered) {
    srv_.m.cancels.at(vc::lbl({{"reason", "slow_reader"}})).fetch_add(1);
    cancel_backend(0);
    log_done(499, "slow_reader");
    done_ = true;
    return abort_connection();
  }
  if (!headers_sent_) begin_stream(sse_ ? "text/event-stream" : ctype_.empty() ? "application/octet-stream" : ctype_);
  if (!t_first_) {
    t_first_ = vc::now_ns();
    srv_.m.ttfb.at(vc::lbl({{"model", model_}, {"route", route_}})).observe((t_first_ - t0_) / 1e9);
  }
  const size_t queued_before_audio = outq_bytes_;
  bytes_ += int64_t(b.size());
  if (benchmark_rate_ != 0) {
    // A non-streaming model may deliver hours of PCM in one callback. Keep NDJSON lines bounded for clients.
    constexpr size_t event_bytes = 256 * 1024;
    const std::string_view pcm(b);
    for (size_t at = 0; at < pcm.size(); at += event_bytes)
      enqueue(chunk(json{{"type", "audio"}, {"pcm_b64", vc::base64(pcm.substr(at, event_bytes))}}.dump() + "\n"));
  } else if (sse_)
    enqueue(chunk("data: " + json{{"type", "speech.audio.delta"}, {"audio", vc::base64(b)}}.dump() + "\n\n"));
  else  // one write may take write_stall_s, so a slow reader gets a large answer in pieces
    for (size_t at = 0; at < b.size(); at += 1 << 20) enqueue(chunk(b.substr(at, 1 << 20)));
  if (!large_audio_end_ && outq_bytes_ - queued_before_audio > srv_.opt.max_buffered) {
    large_audio_start_ = queued_before_audio;
    large_audio_end_ = outq_bytes_;
  }
}

void HttpSession::deliver_event(const json& ev) {
  if (done_ || closed_ || !active_) return;
  if (media_ && sse_) {
    if (!headers_sent_) begin_stream("text/event-stream");
    json event = ev;
    event["type"] = media_event_ + ".progress";
    return enqueue(chunk("data: " + event.dump() + "\n\n"));
  }
  if (!asr_) return;
  const auto type = ev.value("type", "");
  const auto send_delta = [&](const std::string& text) {
    if (!headers_sent_) begin_stream("text/event-stream");
    if (!t_first_) t_first_ = vc::now_ns();
    enqueue(chunk("data: " + vc::dump_text(json{{"type", "transcript.text.delta"}, {"delta", text}}) + "\n\n"));
  };
  if (type == "transcript.text.delta" && sse_) {
    // A model that streams a segment's text as it decodes sends all of it this way, so its segment adds nothing.
    asr_partial_ = true;
    send_delta(ev.value("delta", ""));
  } else if (type == "transcript.text.snapshot" && sse_) {
    asr_partial_ = true;
    if (!headers_sent_) begin_stream("text/event-stream");
    if (!t_first_) t_first_ = vc::now_ns();
    enqueue(chunk("data: " + vc::dump_text(ev) + "\n\n"));
  } else if (type == "segment") {
    asr_segments_.push_back(ev["segment"]);
    if (sse_ && ev["segment"].contains("speaker")) {
      // A speaker turn: a text delta would lose who spoke and when.
      if (!headers_sent_) begin_stream("text/event-stream");
      if (!t_first_) t_first_ = vc::now_ns();
      json segment = ev["segment"];
      segment["type"] = "transcript.text.segment";
      segment["id"] = std::to_string(asr_segments_.size() - 1);
      enqueue(chunk("data: " + vc::dump_text(segment) + "\n\n"));
    } else if (sse_ && !std::exchange(asr_partial_, false)) send_delta(ev.value("delta", ev["segment"].value("text", "")));
  }
  if (outq_bytes_ > srv_.opt.max_buffered) {
    srv_.m.cancels.at(vc::lbl({{"reason", "slow_reader"}})).fetch_add(1);
    cancel_backend(0);
    log_done(499, "slow_reader");
    done_ = true;
    abort_connection();
  }
}

void HttpSession::deliver_done(int status, json info) {
  if (done_ || closed_ || !active_) return;
  done_ = true;
  deadline_.cancel();
  if (status == MM_OK) {
#ifdef MM_GGML_MEDIA
    if (media_ && !image_device_.empty()) info["device"] = image_device_;
    if (const auto image = info.find("image_b64"); image != info.end() && !picture_.is_null()) {
      picture_["settings"] = info.value("effective", json::object());
      const auto keep = [&](json& png) { vc::add_png_text(png.get_ref<std::string&>(), "multimodal", vc::dump_text(picture_)); };
      keep(*image);
      if (const auto data = info.find("data"); data != info.end())  // several images of one request, each with its seed
        for (auto& one : *data) {
          picture_["settings"]["seed"] = one["seed"];
          keep(one["b64_json"]);
        }
    }
#endif
    if (media_ && sse_) {
      if (!headers_sent_) begin_stream("text/event-stream");
      const auto* output = info.contains("image_b64") ? "image_b64" : info.contains("audio_b64") ? "audio_b64" : "video_b64";
      // As in the OpenAI API, each image has a completed event of its own.
      auto results = info.contains("data") ? std::move(info["data"]) : json::array({{{"b64_json", std::move(info[output])}}});
      info.erase("data");
      info.erase(output);
      info["type"] = media_event_ + ".completed";
      info["created_at"] = std::time(nullptr);
      bytes_ = 0;
      for (auto& result : results) {
        auto completed = info;
        if (result.contains("seed") && completed.contains("effective")) completed["effective"]["seed"] = result["seed"];
        completed.update(result);
        const auto event = "data: " + vc::dump_media(completed) + "\n\n";
        bytes_ += event.size();
        // One write may take write_stall_s, so a slow reader gets a large result in pieces.
        for (size_t at = 0; at < event.size(); at += 1 << 20) enqueue(chunk(event.substr(at, 1 << 20)));
      }
      enqueue("0\r\n\r\n");
      finish_after_write_ = true;
      log_done(200, "ok");
      return write_next();
    }
    if (media_) {
      active_ = false;
      // OpenAI image clients (the SDK, Open WebUI) read data[0].b64_json.
      if (const auto image = info.find("image_b64"); image != info.end()) {
        if (!info.contains("data")) info["data"] = json::array({{{"b64_json", *image}}});
        info["created"] = std::time(nullptr);
      }
      auto body = vc::dump_media(info);
      bytes_ = body.size();
      log_done(200, "ok");
      return send_simple(http::status::ok, "application/json", std::move(body));
    }
    if (asr_) {
      const std::string text = info.value("text", "");
      std::string body, ctype = "application/json";
      json segs = info.contains("segments") ? info["segments"] : asr_segments_;
      if (labelled_) {
        json words = info.value("words", json::array());
        vc::label_speakers(segs, words, turns_, info.value("segment_words", json()));
        if (!words.empty()) info["words"] = std::move(words);
      }
      // A speaker embedding has no subtitles; WeSpeaker's diarization does.
      if ((asr_format_ == "srt" || asr_format_ == "vtt") && !segs.empty() && segs[0].contains("embedding")) {
        active_ = false;
        return send_error(vc::Error::make(MM_ERR_INVALID_REQUEST, 400, "invalid_response_format",
                                          "srt and vtt need diarization", "response_format"));
      }
      if (sse_) {
        if (!headers_sent_) begin_stream("text/event-stream");
        json event = {{"type", "transcript.text.done"}, {"text", text}};
        if (info.contains("effective")) event["effective"] = info["effective"];
        for (const char* key : {"frame_probabilities", "frame_embeddings"})
          if (info.contains(key)) event[key] = std::move(info[key]);
        if (want_words_ || want_segments_) event["segments"] = std::move(segs);
        if (want_words_ && info.contains("words")) event["words"] = std::move(info["words"]);
        enqueue(chunk("data: " + vc::dump_text(event) + "\n\n"));
        enqueue("0\r\n\r\n");
        finish_after_write_ = true;
        log_done(200, "ok");
        write_next();
        return;
      }
      if (asr_format_ == "text") {
        ctype = "text/plain; charset=utf-8";
        body = (turns_.empty() ? text : vc::speaker_lines(segs)) + "\n";
      } else if (asr_format_ == "verbose_json") {
        json out = {{"task", "transcribe"}, {"language", info.value("language", "")},
                    {"duration", info.value("duration", audio_s_)}, {"text", text}, {"segments", segs}};
        if (want_words_ && info.contains("words")) out["words"] = info["words"];
        for (const char* key : {"frame_probabilities", "frame_embeddings"})
          if (info.contains(key)) out[key] = std::move(info[key]);
        if (info.contains("effective")) out["effective"] = info["effective"];
        body = vc::dump_text(out);
      } else if (asr_format_ == "srt" || asr_format_ == "vtt") {
        ctype = "text/plain; charset=utf-8";
        const bool vtt = asr_format_ == "vtt";
        if (vtt) body = "WEBVTT\n\n";
        int i = 1;
        std::vector<vc::SubtitleLine> lines;
        // Word times asked for: one cue per word. A backend that returned none keeps the segment lines.
        if (const auto words = info.value("words", json::array()); want_words_ && !words.empty())
          for (size_t k = 0; k < words.size(); ++k) {
            const double start = words[k].value("start", 0.0), next = k + 1 < words.size() ? words[k + 1].value("start", 0.0) : 0.0;
            double end = words[k].value("end", 0.0);
            // A word that ends where it starts would never show.
            if (end <= start) end = next > start ? std::min(start + 0.2, next) : start + 0.2;
            const auto who = words[k].value("speaker", "");
            lines.push_back({start, end, (who.empty() ? "" : who + ": ") + words[k].value("word", "")});
          }
        else if (segs.empty() || !segs[0].contains("speaker"))
          lines = vc::subtitle_lines(segs, asr_pauses_);
        else
          // Segment by segment, so that one subtitle never holds two speakers. A diarizer's text is the name already.
          for (const auto& segment : segs)
            for (auto& line : vc::subtitle_lines(json::array({segment}), asr_pauses_)) {
              if (!turns_.empty()) line.text = segment.value("speaker", "") + ": " + line.text;
              lines.push_back(std::move(line));
            }
        for (const auto& line : lines) {
          if (!vtt) body += std::to_string(i++) + "\n";
          body += vc::fmt_ts(line.start, vtt ? '.' : ',') + " --> " + vc::fmt_ts(line.end, vtt ? '.' : ',') + "\n";
          for (const char c : line.text) {
            if (vtt && c == '&') body += "&amp;";
            else if (vtt && c == '<') body += "&lt;";
            else if (vtt && c == '>') body += "&gt;";
            else body += c;
          }
          body += "\n\n";
        }
      } else if (asr_format_ == "rttm") {
        ctype = "text/plain; charset=utf-8";
        for (const auto& segment : segs) {
          const auto who = segment.value("speaker", "");
          if (who.empty()) continue;
          const double start = segment.value("start", 0.0);
          char times[64];
          std::snprintf(times, sizeof(times), "%.3f %.3f", start, segment.value("end", start) - start);
          body += "SPEAKER " + rttm_name_ + " 1 " + times + " <NA> <NA> " + who + " <NA> <NA>\n";
        }
      } else {
        json out = {{"text", text}};
        // A diarization's text holds the speakers' names alone: the times are in its segments.
        if (labelled_ || (!segs.empty() && segs[0].contains("speaker"))) out["segments"] = segs;
        for (const char* key : {"frame_probabilities", "frame_embeddings"})
          if (info.contains(key)) out[key] = std::move(info[key]);
        if (route_ == "alignments") out["words"] = info.value("words", json::array());
        if (info.contains("effective")) out["effective"] = info["effective"];
        body = vc::dump_text(out);
      }
      active_ = false;
      log_done(200, "ok");
      return send_simple(http::status::ok, ctype, std::move(body));
    }
    if (encode_ == "wav") {
      std::string all = vc::wav_header(enc_rate_, uint32_t(wav_pcm_.size())) + wav_pcm_;
      wav_pcm_.clear();
      emit_audio(std::move(all));
    } else if (!encode_.empty() && enc_out_) {
      enc_have_done_ = true;  // finish when the encoder reaches EOF (enc_read)
      enc_done_info_ = std::move(info);
      enc_input_done_ = true;
      enc_write_next();
      return;
    }
    finish_tts_ok(info);
    return;
  }
  // Failure.
  if (status == MM_ERR_CANCELLED && closed_) return;
  if (encode_ == "wav") std::exchange(wav_pcm_, {});
  stop_encoder(true);
  fail_after_done(status, info);
}

void HttpSession::finish_tts_ok(const json& info) {
  {
    if (benchmark_rate_ != 0) {
      if (!headers_sent_ || bytes_ == 0 || !info.contains("effective"))
        return fail_after_done(MM_ERR_INTERNAL, vc::Error::make(MM_ERR_INTERNAL, 500, "incomplete_pcm_stream",
                                                                 "backend omitted audio or settings").to_json());
      enqueue(chunk(json{{"type", "final"}, {"sample_count", bytes_ / 2}, {"effective", info["effective"]}}.dump() + "\n"));
    } else if (!headers_sent_) {
      begin_stream(sse_ ? "text/event-stream" : ctype_.empty() ? "application/octet-stream" : ctype_);
    }
    if (info.contains("usage")) audio_s_ = info["usage"].value("audio_seconds", 0.0);
    if (sse_) {
      json usage = info.value("usage", json::object());
      usage["input_tokens"] = chars_;
      usage["output_tokens"] = usage.value("audio_samples", 0);
      usage["total_tokens"] = chars_ + usage.value("audio_samples", int64_t(0));
      enqueue(chunk("data: " + json{{"type", "speech.audio.done"}, {"usage", usage}}.dump() + "\n\n"));
    }
    enqueue("0\r\n\r\n");
    finish_after_write_ = true;
    log_done(200, "ok");
    write_next();
    return;
  }
}

void HttpSession::fail_after_done(int status, const json& info) {
  vc::Error e;
  if (info.contains("error")) {
    const json& j = info["error"];
    e.message = j.value("message", "");
    e.type = j.value("type", "server_error");
    e.code = j["code"].is_string() ? j["code"].get<std::string>() : "";
    e.param = j["param"].is_string() ? j["param"].get<std::string>() : "";
  }
  e.status = status;
  e.http = status == MM_ERR_OVERLOADED ? 429 : status == MM_ERR_INVALID_REQUEST ? 400 : status == MM_ERR_DEADLINE_EXCEEDED ? 504
           : status == MM_ERR_CANCELLED ? 503 : 500;
  if (info.contains("http") && info["http"].is_number_integer() && status != MM_ERR_CANCELLED)
    e.http = info["http"].get<int>();  // the backend's own HTTP status (core mm_error.http_status)
  else if (status == MM_ERR_INVALID_REQUEST && info.contains("error")) {
    // public 4xx carry their own status (404 voice_not_found, 413 too large, ...)
    const std::string c = e.code;
    if (c == "voice_not_found" || c == "model_not_found") e.http = 404;
    else if (c == "request_too_large" || c == "gpu_memory_limit_exceeded") e.http = 413;
  }
  if (!headers_sent_) {
    active_ = false;
    if (status == MM_ERR_CANCELLED) srv_.m.cancels.at(vc::lbl({{"reason", "shutdown"}})).fetch_add(1);
    log_done(e.http, status == MM_ERR_OVERLOADED ? "rejected" : "error", json{{"code", e.code}});
    return send_error(e, false);
  }
  // Mid-stream failure: SSE gets an error event and a clean end; raw audio is aborted (truncated transfer), unless the
  // client asked for the error as a trailer.
  log_done(e.http, "error_mid_stream", json{{"code", e.code}});
  if (sse_) {
    enqueue(chunk("data: " + vc::dump_text(json{{"type", "error"}, {"error", e.to_json()["error"]}, {"status", e.http}}) +
                  "\n\n"));
    enqueue("0\r\n\r\n");
    finish_after_write_ = true;
    keep_alive_ = false;
    write_next();
  } else if (http::token_list(req_[http::field::te]).exists(vc::kStreamError)) {
    auto failed = e.to_json();
    failed["status"] = e.http;
    enqueue(std::string("0\r\n") + vc::kStreamErrorTrailer + ": " + vc::stream_error_value(std::move(failed)) + "\r\n\r\n");
    finish_after_write_ = true;
    keep_alive_ = false;
    write_next();
  } else {
    abort_connection();
  }
}

void HttpSession::enqueue(std::string s) {
  outq_bytes_ += s.size();
  outq_.push_back(std::move(s));
  write_next();
}

void HttpSession::write_next() {
  if (writing_ || closed_) return;
  if (outq_.empty()) {
    if (finish_after_write_) {
      finish_after_write_ = false;
      end_request(keep_alive_);
    }
    return;
  }
  writing_ = true;
  stall_.expires_after(std::chrono::seconds(srv_.opt.write_stall_s));
  stall_.async_wait([w = weak_from_this()](beast::error_code ec) {
    if (ec) return;
    if (auto self = w.lock(); self && self->writing_) {  // a single write stalled: the reader stopped reading
      self->srv_.m.cancels.at(vc::lbl({{"reason", "write_stall"}})).fetch_add(1);
      if (self->active_ && !self->done_) self->cancel_backend(0);
      self->abort_connection();
    }
  });
  net::async_write(stream_, net::buffer(outq_.front()), [self = shared_from_this()](beast::error_code ec, size_t n) {
    self->writing_ = false;
    self->stall_.cancel();
    if (ec) {
      if (self->active_ && !self->done_) {
        self->srv_.m.cancels.at(vc::lbl({{"reason", "client_disconnect"}})).fetch_add(1);
        self->cancel_backend(0);
        self->log_done(499, "client_disconnect");
        self->done_ = true;
      }
      return self->abort_connection();
    }
    self->bytes_ += 0;
    self->srv_.m.bytes_out.at(vc::lbl({{"route", self->route_}})).fetch_add(n);
    self->outq_bytes_ -= self->outq_.front().size();
    self->large_audio_start_ -= std::min(self->large_audio_start_, n);
    self->large_audio_end_ -= std::min(self->large_audio_end_, n);
    self->outq_.pop_front();
    self->write_next();
  });
}

void HttpSession::end_request(bool keep) {
  active_ = false;
  if (counted_) {
    counted_ = false;
    srv_.m.active_http_audio.fetch_sub(1);
  }
  if (srv_.draining) keep = false;
  if (!keep) return abort_connection();
  read_next_ = true;
  if (watching_) {
    beast::error_code ig;
    stream_.socket().cancel(ig);  // the watcher completes with operation_aborted and starts the next read
  } else {
    do_read();
  }
}

void HttpSession::abort_connection() {
  if (counted_) {
    counted_ = false;
    srv_.m.active_http_audio.fetch_sub(1);
  }
  if (closed_) return;
  closed_ = true;
  if (active_ && !done_ && id_) {
    cancel_backend(0);
    done_ = true;
  }
  stall_.cancel();
  deadline_.cancel();
  if (enc_in_ || enc_out_) stop_encoder(true);
  beast::error_code ig;
  stream_.socket().shutdown(tcp::socket::shutdown_both, ig);
  stream_.socket().close(ig);
}

void HttpSession::log_done(int http_status, const std::string& outcome, const json& extra) {
  const int64_t now = vc::now_ns();
  const double dur = (now - t0_) / 1e9;
  json j = {{"event", "request"}, {"rid", rid_}, {"route", route_}, {"model", model_}, {"status", http_status},
            {"outcome", outcome}, {"dur_ms", dur * 1e3}, {"bytes", bytes_}};
  if (media_) {
    j["input_chars"] = chars_;
  } else if (!asr_) {
    j["voice"] = voice_;
    j["format"] = format_;
    j["input_chars"] = chars_;
    j["sse"] = sse_;
  }
  if (t_first_) j["ttfb_ms"] = (t_first_ - t0_) / 1e6;
  if (audio_s_ > 0) j["audio_s"] = audio_s_;
  for (auto& [k, v] : extra.items()) j[k] = v;
  vc::log_json(j);
  // Streamed responses are counted here; buffered ones (send_simple) count themselves.
  if (headers_sent_ || outcome == "client_disconnect" || outcome == "slow_reader")
    srv_.m.http_requests.at(vc::lbl({{"route", route_}, {"code", std::to_string(http_status)}})).fetch_add(1);
  if (outcome == "ok") {
    srv_.m.duration.at(vc::lbl({{"model", model_}, {"route", route_}})).observe(dur);
    if (audio_s_ > 0) {
      srv_.m.rtf.at(vc::lbl({{"model", model_}})).observe(dur / audio_s_);
      srv_.m.audio_seconds.at(vc::lbl({{"model", model_}})).fetch_add(uint64_t(audio_s_));
    }
  }
}

// ===================================================================================================== WsSession impl
WsSession::~WsSession() {
  srv_.m.ws_sessions.fetch_sub(1);
  if (id_ && !finished_) srv_.host->cancel(id_, 0);
}

void WsSession::start(http::request<http::string_body> req_in) {
  up_ = std::move(req_in);
  const auto& req = up_;
  srv_.m.ws_sessions.fetch_add(1);
  t0_ = vc::now_ns();
  rid_ = vc::new_request_id();
  // Query string -> initial config (model, voice, response_format, speed, seed).
  const std::string target(req.target());
  if (auto q = target.find('?'); q != std::string::npos) {
    std::string qs = target.substr(q + 1);
    size_t p = 0;
    while (p <= qs.size()) {
      size_t e = qs.find('&', p);
      std::string kv = qs.substr(p, e == std::string::npos ? std::string::npos : e - p);
      if (auto eq = kv.find('='); eq != std::string::npos) {
        std::string k = kv.substr(0, eq), v = kv.substr(eq + 1);
        if (k == "speed") cfg_[k] = std::atof(v.c_str());
        else if (k == "seed") cfg_[k] = std::strtoull(v.c_str(), nullptr, 10);
        else cfg_[k] = v;
      }
      if (e == std::string::npos) break;
      p = e + 1;
    }
  }
  {
    std::lock_guard<std::mutex> lk(srv_.ws_mu);
    std::erase_if(srv_.ws_live, [](const auto& w) { return w.expired(); });
    srv_.ws_live.insert(weak_from_this());
  }
  beast::get_lowest_layer(ws_).expires_never();
  auto limits = websocket::stream_base::timeout::suggested(beast::role_type::server);
  limits.handshake_timeout = std::chrono::seconds(asr_ ? 5 : 30);  // also for the answer to a close, after audio that waits
  ws_.set_option(limits);
  // A browser gives up unless the server picks one of the protocols that it offers.
  const bool protocol = realtime_ && http::token_list(req[http::field::sec_websocket_protocol]).exists("realtime");
  ws_.set_option(websocket::stream_base::decorator([protocol](websocket::response_type& r) {
    r.set(http::field::server, "multimodal");
    if (protocol) r.set(http::field::sec_websocket_protocol, "realtime");
  }));
  // One input_audio_buffer.append holds up to 8 MiB of base64.
  ws_.read_message_max(realtime_ ? (8 << 20) + 1024 : 1 << 20);
  if (realtime_) rt_ = std::make_unique<vc::Realtime>(rid_, cfg_.value("model", ""));
  ws_.async_accept(up_, [self = shared_from_this()](beast::error_code ec) {
    if (ec) return;
    if (!self->rt_) {
      self->send_text({{"type", "session.created"}, {"id", self->rid_}});
    } else {
      self->send_text(self->rt_->event("session.created", {{"session", self->rt_->session()}}));
      if (self->cfg_.value("intent", "transcription") != "transcription")
        self->fail(vc::Error::make(MM_ERR_INVALID_REQUEST, 400, "invalid_value",
                                   "this server has transcription sessions only", "intent"),
                   websocket::close_code::policy_error);
    }
    self->do_read();
  });
}

void WsSession::do_read() {
  ws_.async_read(in_, [self = shared_from_this()](beast::error_code ec, size_t) {
    if (ec) {  // closed by the client (1000/1001 or abrupt): stop any engine work
      self->asr_deadline_.cancel();
      if (self->id_ && !self->finished_) {
        self->srv_.m.cancels.at(vc::lbl({{"reason", "client_disconnect"}})).fetch_add(1);
        self->srv_.host->cancel(self->id_, 0);
      }
      self->closed_ = true;
      return;
    }
    self->on_message();
    if (!self->closed_) self->do_read();
  });
}

bool WsSession::apply_config(const json& j, std::string* why) {
  for (auto& [k, v] : j.items()) {
    if (k == "type") continue;
    cfg_[k] = v;
  }
  if (!asr_ && !cfg_.contains("response_format")) cfg_["response_format"] = "pcm";
  (void)why;
  return true;
}

void WsSession::on_message() {
  if (pending_close_ || closing_) return in_.consume(in_.size());  // the session is over
  if (rt_) {
    std::string data = beast::buffers_to_string(in_.data());
    in_.consume(in_.size());
    if (!finishing_) return on_realtime(data, ws_.got_text());
    held_bytes_ += data.size();
    if (held_bytes_ > srv_.opt.max_buffered)
      return fail(vc::Error::make(MM_ERR_AUDIO_TOO_LONG, 400, "audio_too_long",
                                  "too much audio came while the last turn was transcribed; send it more slowly", "audio"),
                  websocket::close_code::policy_error);
    held_.emplace_back(std::move(data), ws_.got_text());
    return;
  }
  if (!ws_.got_text()) {
    if (asr_) return on_audio_frame();
    in_.consume(in_.size());
    return fail(vc::Error::make(MM_ERR_INVALID_REQUEST, 400, "invalid_message", "send JSON text frames"),
                websocket::close_code::bad_payload);
  }
  json m = vc::parse_client_json(beast::buffers_to_string(in_.data()));
  in_.consume(in_.size());
  if (m.is_discarded())
    return fail(vc::Error::make(MM_ERR_INVALID_REQUEST, 400, "invalid_json", "message is not valid JSON, or has more than 64 nested levels"),
                websocket::close_code::bad_payload);
  if (!m.is_object() || !m.contains("type") || !m["type"].is_string())
    return fail(vc::Error::make(MM_ERR_INVALID_REQUEST, 400, "invalid_message", "message needs a string type"),
                websocket::close_code::bad_payload);
  const std::string type = m.value("type", "");
  std::string why;
  if (type == "session.update" || type == "session.config") {
    if (session_open_) return send_text({{"type", "error"}, {"error", {{"code", "session_already_started"}, {"message", "config must come before input"}}}});
    const auto& config = m.contains("session") ? m["session"] : m;
    if (!config.is_object())
      return fail(vc::Error::make(MM_ERR_INVALID_REQUEST, 400, "invalid_message", "session needs a JSON object"),
                  websocket::close_code::bad_payload);
    apply_config(config, &why);
    send_text({{"type", "session.updated"}});
    return;
  }
  if (type == "cancel") {
    if (id_ && !finished_) {
      srv_.m.cancels.at(vc::lbl({{"reason", "client_cancel"}})).fetch_add(1);
      srv_.host->cancel(id_, 0);
    }
    return;
  }
  if (asr_) {
    if (type != "input_audio.done" || !session_open_ || input_done_)
      return fail(vc::Error::make(MM_ERR_INVALID_REQUEST, 400, "invalid_message",
                                  "send audio frames followed by one input_audio.done"),
                  websocket::close_code::policy_error);
    input_done_ = true;
    if (vc::Error e = srv_.host->finalize_asr_stream(id_); e && e.code != "session_not_found")
      return fail(e, websocket::close_code::policy_error);
    return;
  }
  if (type == "speech.create") {  // one-shot: the HTTP body, streamed back as binary frames
    if (id_) return fail(vc::Error::make(MM_ERR_INVALID_REQUEST, 400, "busy", "a request is already running"),
                         websocket::close_code::policy_error);
    json body = cfg_;
    for (auto& [k, v] : m.items())
      if (k != "type") body[k] = v;
    if (!body.contains("response_format")) body["response_format"] = "pcm";
    vc::TtsParams p;
    if (vc::Error e = vc::TtsParams::parse(body, &p, srv_.opt.max_input_chars))
      return fail(e, websocket::close_code::policy_error);
    p.stream_asked = p.stream;  // a socket takes the audio as it comes unless told otherwise
    p.request_id = rid_;
    p.deadline_ns = speech_deadline(vc::now_ns(), srv_.opt, p.input);
    oneshot_ = true;
    auto sink = std::make_shared<WsSink>(weak_from_this(), ws_.get_executor());
    vc::Error e = srv_.host->submit_tts(p, sink, &id_);
    if (e) return fail(e, e.http == 429 || e.http == 503 ? websocket::close_code::try_again_later
                                                         : websocket::close_code::policy_error);
    return;
  }
  if (type == "input_text.append" || type == "input.text" || type == "input_text.commit" || type == "input.commit" ||
      type == "input_text.done" || type == "input.done") {
    if (input_done_)
      return fail(vc::Error::make(MM_ERR_INVALID_REQUEST, 400, "input_already_closed", "input is already closed"),
                  websocket::close_code::policy_error);
    if (!session_open_) {
      json body = cfg_;
      body["input"] = "-";  // sessions take text incrementally; parse() needs a non-blank placeholder
      if (!body.contains("response_format")) body["response_format"] = "pcm";
      vc::TtsParams p;
      if (vc::Error e = vc::TtsParams::parse(body, &p, srv_.opt.max_input_chars))
        return fail(e, websocket::close_code::policy_error);
      p.input.clear();
      p.request_id = rid_;
      p.deadline_ns = vc::now_ns() + int64_t(srv_.opt.request_timeout_s) * 1000000000LL;
      auto sink = std::make_shared<WsSink>(weak_from_this(), ws_.get_executor());
      vc::Error e = srv_.host->open_session(p, sink, &id_);
      if (e) return fail(e, e.http == 429 || e.http == 503 ? websocket::close_code::try_again_later
                                                           : websocket::close_code::policy_error);
      session_open_ = true;
    }
    vc::Error e;
    if (type == "input_text.append" || type == "input.text") {
      const std::string text = m.value("text", m.value("delta", ""));
      e = srv_.host->session_append(id_, text);
    } else if (type == "input_text.commit" || type == "input.commit") {
      e = srv_.host->session_commit(id_);
    } else {
      input_done_ = true;
      e = srv_.host->session_done(id_);
    }
    if (e) return fail(e, websocket::close_code::policy_error);
    return;
  }
  fail(vc::Error::make(MM_ERR_INVALID_REQUEST, 400, "unknown_message_type", "unknown message type: " + type),
       websocket::close_code::policy_error);
}

void WsSession::on_audio_frame() {
  std::string pcm = beast::buffers_to_string(in_.data());
  in_.consume(in_.size());
  if (input_done_ || pcm.empty() || pcm.size() % sizeof(float))
    return fail(vc::Error::make(MM_ERR_INVALID_AUDIO, 400, "invalid_audio",
                                "send nonempty mono f32le audio frames before input_audio.done", "audio"),
                websocket::close_code::bad_payload);
  feed_audio(pcm);
}

// Gives 16 kHz float32 audio to the live transcription, and starts that with the first of it.
void WsSession::feed_audio(const std::string& pcm) {
  if (!session_open_) {
    for (const char* key : {"model", "language", "prompt"}) {
      if (cfg_.contains(key) && !cfg_[key].is_string())
        return fail(vc::Error::make(MM_ERR_INVALID_REQUEST, 400, "invalid_message", "expected a string", key),
                    websocket::close_code::bad_payload);
    }
    vc::AsrParams p;
    p.model = cfg_.value("model", "");
    if (p.model.empty())
      return fail(vc::Error::make(MM_ERR_INVALID_REQUEST, 400, "invalid_request", "model is required", "model"),
                  websocket::close_code::policy_error);
    p.language = cfg_.value("language", "");
    p.prompt = cfg_.value("prompt", "");
    p.segment_timestamps = false;
    if (auto timestamps = cfg_.find("timestamp_granularities"); timestamps != cfg_.end()) {
      if (!timestamps->is_array())
        return fail(vc::Error::make(MM_ERR_INVALID_REQUEST, 400, "invalid_message",
                                    "expected an array of timestamp granularities", "timestamp_granularities"),
                    websocket::close_code::bad_payload);
      for (const auto& value : *timestamps) {
        if (value == "word") p.word_timestamps = true;
        else if (value != "segment")
          return fail(vc::Error::make(MM_ERR_INVALID_REQUEST, 400, "invalid_message",
                                      "timestamp granularity must be word or segment", "timestamp_granularities"),
                      websocket::close_code::bad_payload);
        p.segment_timestamps = true;
      }
    }
    if (auto control = cfg_.find("control"); control != cfg_.end() && !control->is_null()) {
      const size_t limit = std::max<size_t>(4096, srv_.opt.max_input_chars);
      if (!control->is_object() || control->dump().size() > limit)
        return fail(vc::Error::make(MM_ERR_INVALID_REQUEST, 400, "invalid_message",
                                    "control must be a JSON object of at most " + std::to_string(limit) + " bytes", "control"),
                    websocket::close_code::bad_payload);
      p.control = *control;
    }
    if (const auto vad = cfg_.find("vad"); vad != cfg_.end()) {
      if (!vad->is_boolean())
        return fail(vc::Error::make(MM_ERR_INVALID_REQUEST, 400, "invalid_vad", "vad must be true or false", "vad"),
                    websocket::close_code::bad_payload);
      p.vad = vad->get<bool>();
    }
    if (const auto threshold = cfg_.find("vad_threshold"); threshold != cfg_.end()) {
      if (!threshold->is_number() || !vc::SpeechFinder::valid_threshold(threshold->get<double>()))
        return fail(vc::Error::make(MM_ERR_INVALID_REQUEST, 400, "invalid_vad_threshold",
                                    "vad_threshold must be between 0 and 1", "vad_threshold"),
                    websocket::close_code::bad_payload);
      if (!p.vad.value_or(false))
        return fail(vc::Error::make(MM_ERR_INVALID_REQUEST, 400, "unsupported_parameter",
                                    "vad_threshold needs vad=true", "vad_threshold"), websocket::close_code::bad_payload);
      p.vad_threshold = threshold->get<float>();
    }
    if (p.vad.value_or(false)) {
      const auto silence = cfg_.value("silence_ms", json(700));
      if (!silence.is_number_integer() || silence < 200 || silence > 5000)
        return fail(vc::Error::make(MM_ERR_INVALID_REQUEST, 400, "invalid_silence_ms",
                                    "silence_ms must be a whole number from 200 to 5000", "silence_ms"),
                    websocket::close_code::bad_payload);
      p.pause = silence.get<size_t>() * 16;
      if (vc::Error e = need_detector(srv_.opt, &p)) return fail(e, websocket::close_code::policy_error);
    }
    p.request_id = rid_;
    t0_ = vc::now_ns();
    p.deadline_ns = t0_ + int64_t(srv_.opt.request_timeout_s) * 1000000000LL;
    auto sink = std::make_shared<WsSink>(weak_from_this(), ws_.get_executor());
    if (vc::Error e = srv_.host->submit_asr(std::move(p), sink, &id_, true))
      return fail(e, e.http == 429 || e.http == 503 ? websocket::close_code::try_again_later
                                                   : websocket::close_code::policy_error);
    session_open_ = true;
  }
  await_audio();
  // A session that ended by itself is not found any more. What ended it is on its way to the client.
  if (vc::Error e = srv_.host->feed_asr_stream(id_, pcm.data(), pcm.size()); e && e.code != "session_not_found")
    fail(e, websocket::close_code::policy_error);
}

// One message of the Realtime API. An event that cannot be used gets an `error`, and the session goes on.
void WsSession::on_realtime(const std::string& data, bool text) {
  const json m = text ? vc::parse_client_json(data) : json();
  const auto field = [&](const char* key) {
    const auto found = m.is_object() ? m.find(key) : m.end();
    return found != m.end() && found->is_string() ? found->get_ref<const std::string&>() : std::string();
  };
  const std::string type = field("type"), cause = field("event_id");
  const auto refuse = [&](const char* code, const std::string& message, const std::string& param = {}) {
    send_text(rt_->error(vc::Error::make(MM_ERR_INVALID_REQUEST, 400, code, message, param), cause));
  };
  if (type.empty()) return refuse("invalid_event", "send JSON text messages with a type");
  if (type == "session.update") {
    if (id_) return refuse("session_busy", "audio is being transcribed; change the session after a commit", "session");
    if (vc::Error e = rt_->update(m.value("session", json()))) return send_text(rt_->error(e, cause));
    send_text(rt_->event("session.updated", {{"session", rt_->session()}}));
  } else if (type == "input_audio_buffer.append") {
    std::string pcm;
    if (!vc::decode_reference_base64(field("audio"), pcm) || pcm.size() % 2)
      return refuse("invalid_value", "audio must be base64 of 16-bit PCM, at most 8 MiB", "audio");
    if (!rt_->has_model())
      return refuse("missing_model", "send session.update with session.audio.input.transcription.model first",
                    "session.audio.input.transcription.model");
    if (!id_) cfg_ = rt_->config();
    if (const std::string samples = rt_->resample(pcm); !samples.empty()) feed_audio(samples);
  } else if (type == "input_audio_buffer.commit" || type == "input_audio_buffer.clear") {
    const bool commit = type.ends_with("commit");
    const std::string rest = rt_->resample({}, true);
    if (commit && id_ && !rest.empty()) feed_audio(rest);
    if (pending_close_ || closing_) return;  // the model refused the audio
    if (!id_) {
      if (commit) return refuse("input_audio_buffer_commit_empty", "there is no audio to commit");
      return send_text(rt_->event("input_audio_buffer.cleared"));
    }
    finishing_ = true;  // what comes next waits for the end of this turn
    if (!commit) {
      srv_.m.cancels.at(vc::lbl({{"reason", "client_cancel"}})).fetch_add(1);
      srv_.host->cancel(id_, 0);
      return;
    }
    for (const json& out : rt_->commit()) send_text(out);
    if (vc::Error e = srv_.host->finalize_asr_stream(id_); e && e.code != "session_not_found")
      fail(e, websocket::close_code::policy_error);
  } else {
    refuse("unsupported_event",
           "this server takes session.update and input_audio_buffer.append, commit and clear, not " + type.substr(0, 80),
           "type");
  }
}

// A transcription of a Realtime session is over. The next audio starts another one.
void WsSession::end_turn(int status, const json& info) {
  asr_deadline_.cancel();
  id_ = 0;
  session_open_ = finished_ = finishing_ = false;
  t_first_ = bytes_ = 0;
  for (const json& out : rt_->done(status, info)) send_transcript(out);
  while (!held_.empty() && !finishing_ && !finished_ && !pending_close_ && !closing_ && !closed_) {
    const auto [data, text] = std::move(held_.front());
    held_.pop_front();
    held_bytes_ -= data.size();
    on_realtime(data, text);
  }
}

// The request timeout of a live session starts again with every audio frame.
void WsSession::await_audio() {
  asr_deadline_.expires_after(std::chrono::seconds(srv_.opt.request_timeout_s));
  asr_deadline_.async_wait([w = weak_from_this()](beast::error_code ec) {
    if (ec) return;
    auto self = w.lock();
    if (!self || self->closed_ || self->finished_) return;
    self->srv_.host->cancel(self->id_, MM_CANCEL_DEADLINE);
    const auto error = vc::Error::make(MM_ERR_DEADLINE_EXCEEDED, 504, "deadline_exceeded", "request deadline exceeded");
    // A Realtime session ends too: the cancelled transcription's last event must not end the next turn.
    if (self->rt_) return self->fail(error, websocket::close_code::policy_error);
    self->deliver_done(error.status, error.to_json());
  });
}

void WsSession::deliver_audio(std::string&& b) {
  if (closed_ || finished_ || b.empty()) return;
  if (!t_first_) {
    t_first_ = vc::now_ns();
    srv_.m.ttfb.at(vc::lbl({{"model", cfg_.value("model", "")}, {"route", "ws_speech"}})).observe((t_first_ - t0_) / 1e9);
  }
  bytes_ += int64_t(b.size());
  push(std::move(b), false);
  if (outq_bytes_ > srv_.opt.max_buffered) {
    srv_.m.cancels.at(vc::lbl({{"reason", "slow_reader"}})).fetch_add(1);
    srv_.host->cancel(id_, 0);
    finished_ = true;
    outq_.resize(1);  // the first one is being sent
    outq_bytes_ = outq_.front().data.size();
    close(websocket::close_code::policy_error, "slow reader");
  }
}

void WsSession::deliver_event(const json& ev) {
  if (closed_ || finished_) return;
  if (!asr_) return send_text(ev);
  if (!rt_) return send_transcript(ev);
  for (const json& out : rt_->events(ev)) send_transcript(out);
}

// A client that reads too slowly loses its transcription.
void WsSession::send_transcript(const json& ev) {
  if (closed_ || finished_) return;
  std::string data = vc::dump_text(ev);
  if (outq_bytes_ + data.size() > srv_.opt.max_buffered) {
    srv_.m.cancels.at(vc::lbl({{"reason", "slow_reader"}})).fetch_add(1);
    srv_.host->cancel(id_, 0);
    finished_ = true;
    close(websocket::close_code::policy_error, "slow reader");
    return;
  }
  if (!t_first_) {
    t_first_ = vc::now_ns();
    srv_.m.ttfb.at(vc::lbl({{"model", cfg_.value("model", "")}, {"route", route_name()}})).observe((t_first_ - t0_) / 1e9);
  }
  bytes_ += int64_t(data.size());
  push(std::move(data), true);
}

void WsSession::deliver_done(int status, json info) {
  if (closed_ || finished_) return;
  finished_ = true;
  const double dur = (vc::now_ns() - t0_) / 1e9;
  vc::log_json({{"event", "request"}, {"rid", rid_}, {"route", route_name()}, {"model", cfg_.value("model", "")},
                {"status", status == MM_OK ? 200 : 500}, {"outcome", status == MM_OK ? "ok" : "error"},
                {"dur_ms", dur * 1e3}, {"bytes", bytes_}});
  srv_.m.http_requests.at(vc::lbl({{"route", route_name()}, {"code", status == MM_OK ? "200" : "500"}})).fetch_add(1);
  if (rt_) return end_turn(status, info);
  if (status == MM_OK) {
    json done = {{"type", asr_ ? "transcript.text.done" : "speech.done"}};
    if (asr_) {
      done["text"] = info.value("text", "");
      if (info.contains("effective")) done["effective"] = info["effective"];
      if (auto timestamps = cfg_.find("timestamp_granularities"); timestamps != cfg_.end() && !timestamps->empty()) {
        if (info.contains("segments")) done["segments"] = std::move(info["segments"]);
        if (info.contains("words")) done["words"] = std::move(info["words"]);
      }
      if (info.contains("frame_probabilities")) done["frame_probabilities"] = std::move(info["frame_probabilities"]);
    } else if (info.contains("usage")) {
      done["usage"] = info["usage"];
    }
    send_text(done);
    close(websocket::close_code::normal, "done");
    return;
  }
  if (status == MM_ERR_CANCELLED) {
    send_text({{"type", asr_ ? "transcript.cancelled" : "speech.cancelled"}});
    close(srv_.draining ? websocket::close_code::going_away : websocket::close_code::normal, "cancelled");
    return;
  }
  send_text({{"type", "error"}, {"error", info.value("error", json::object())}});
  close(status == MM_ERR_INVALID_REQUEST ? websocket::close_code::policy_error : websocket::close_code::internal_error,
        "error");
}

void WsSession::server_close() {
  if (closed_ || closing_) return;
  if (id_ && !finished_) srv_.host->cancel(id_, 2);
  close(websocket::close_code::going_away, "server shutting down");
}

void WsSession::fail(const vc::Error& e, websocket::close_code code) {
  send_text({{"type", "error"}, {"error", e.to_json()["error"]}});
  if (id_ && !finished_) {
    srv_.host->cancel(id_, 0);
    finished_ = true;
  }
  close(code, e.code);
}

void WsSession::send_text(const json& j) { push(vc::dump_text(j), true); }

void WsSession::push(std::string data, bool text) {
  if (closed_ || closing_) return;
  outq_bytes_ += data.size();
  outq_.push_back({std::move(data), text});
  write_next();
}

void WsSession::write_next() {
  if (writing_ || closed_) return;
  if (outq_.empty()) {
    if (pending_close_) {
      auto cr = *pending_close_;
      pending_close_.reset();
      closing_ = true;
      writing_ = true;
      ws_.async_close(cr, [self = shared_from_this()](beast::error_code) {
        self->writing_ = false;
        self->closed_ = true;
      });
    }
    return;
  }
  writing_ = true;
  ws_.text(outq_.front().text);
  ws_.async_write(net::buffer(outq_.front().data), [self = shared_from_this()](beast::error_code ec, size_t n) {
    self->writing_ = false;
    if (ec) {
      if (self->id_ && !self->finished_) self->srv_.host->cancel(self->id_, 0);
      self->closed_ = true;
      return;
    }
    self->srv_.m.bytes_out.at(vc::lbl({{"route", self->route_name()}})).fetch_add(n);
    self->outq_bytes_ -= self->outq_.front().data.size();
    self->outq_.pop_front();
    self->write_next();
  });
}

void WsSession::close(websocket::close_code code, const std::string& reason) {
  if (closed_ || closing_ || pending_close_) return;
  asr_deadline_.cancel();
  pending_close_ = websocket::close_reason(code, reason.substr(0, 120));
  write_next();
}

// ===================================================================================================== main
std::string read_file(const std::string& p) {
  std::ifstream f(p, std::ios::binary);
  if (!f) throw std::runtime_error("cannot read " + p);
  return std::string(std::istreambuf_iterator<char>(f), {});
}

#if defined(__APPLE__)
// Starting a model waits for macOS to open the GPU (28 ms on an M6), then for the disk if its file is not in memory.
// Begin both here, so that they run while the engine's libraries load. Nothing depends on them: without them the engine
// does the same work later. Join the thread it returns, if there is one, before the process ends.
std::thread begin_model_start(const json& config) {
  bool metal = false;
  for (const auto& engine : config.value("engines", json::object()))
    metal |= engine.is_object() && engine.value("device_kind", json()) == "metal";
  std::thread gpu;
  if (metal) {
    gpu = std::thread([] {
      void* framework = dlopen("/System/Library/Frameworks/Metal.framework/Metal", RTLD_LAZY);
      void* open_gpu = framework ? dlsym(framework, "MTLCreateSystemDefaultDevice") : nullptr;
      if (open_gpu) reinterpret_cast<void* (*)()>(open_gpu)();  // one object for the whole process, never released
    });
  }
  for (const auto& model : config.value("models", json::array())) {
    const auto pack = model.is_object() ? model.value("pack", json()) : json();
    std::error_code error;
    if (!pack.is_string() || !std::filesystem::is_regular_file(pack.get<std::string>(), error)) continue;
    const auto size = std::filesystem::file_size(pack.get<std::string>(), error);
    const int file = open(pack.get<std::string>().c_str(), O_RDONLY | O_CLOEXEC);
    if (file < 0) continue;
    radvisory ahead{0, static_cast<int>(std::min<std::uintmax_t>(size, 256 << 20))};
    fcntl(file, F_RDADVISE, &ahead);
    close(file);
  }
  return gpu;
}
#endif

int usage() {
  std::cerr << "usage: multimodal-server (--config models.json | --model NAME [--backend cpu|cuda|rocm|metal|vulkan])\n"
               "  [--check-config] [--host 127.0.0.1] [--port 8000] [--threads 4]\n"
               "  [--api-keys-file FILE | env MM_API_KEYS=k1,k2] [--allow-no-auth] [--metrics-auth]\n"
               "  [--max-body-mb 25] [--max-speech-body-mb 1] [--max-input-chars 50000] [--request-timeout-s 600] [--drain-timeout-s 30]\n"
               "  [--max-buffered-mb 32] [--ffmpeg /usr/bin/ffmpeg] [--no-exit-on-device-lost] [--lanes-json PATH|none]\n"
               "  --lanes-json: lanes.json for engines whose config has none; default: <bin>/../share/multimodal/lanes.json\n"
               "    or <bin>/../../config/lanes.json (source tree) when present, else the core's built-in table\n"
               "  --check-config: load every model of the config, print the model list as JSON, exit 0 (deployable) or 1\n"
               "  exit codes: 0 stopped by a signal after drain; 1 start failed; 2 usage/config; 75 sticky device error\n";
  return 2;
}

}  // namespace

#ifdef MM_RUNNER_LIBRARY
// iPhone runner: the server is linked into an app framework and started from the app's own thread.
extern "C" __attribute__((visibility("default"))) int mm_runner_main(int argc, char** argv) {
#else
int main(int argc, char** argv) {
#endif
#if !defined(_WIN32)
  std::signal(SIGPIPE, SIG_IGN);
#endif
#ifdef MM_EDGE_WAN
  // A video to edit is decoded by a second copy of this program, before any server, model or device starts.
  if (argc == 2 && std::string_view(argv[1]) == vc::video_decoder_flag) return vc::video_decoder_child();
#endif
  Options o;
  bool exit_on_stdin_eof = false;
  std::string keys_file;
  for (int i = 1; i < argc; ++i) {
    std::string a = argv[i];
    auto next = [&]() -> std::string {
      if (i + 1 >= argc) throw std::runtime_error("missing value for " + a);
      return argv[++i];
    };
    try {
      if (a == "--edge-ltx-retake-capability") {
        const auto supported = vc::edge_ltx_retake_capability();
        if (supported) std::cout << "{\"schema\":\"multimodal.edge-ltx-retake.v1\",\"supported\":"
                                 << (*supported ? "true" : "false") << "}\n";
        return supported ? 0 : 2;  // unknown: a different or absent backend may have its own capability
      }
      if (a == "--config") o.config_path = next();
      else if (a == "--model") o.model = next();
      else if (a == "--backend") o.backend = next();
      else if (a == "--host") o.host = next();
      else if (a == "--port") o.port = std::stoi(next());
      else if (a == "--threads") o.threads = std::max(1, std::stoi(next()));
      else if (a == "--api-keys-file") keys_file = next();
      else if (a == "--allow-no-auth") o.allow_no_auth = true;
      else if (a == "--exit-on-stdin-eof") exit_on_stdin_eof = true;
      else if (a == "--metrics-auth") o.metrics_auth = true;
      else if (a == "--max-body-mb") o.max_body = size_t(std::stoul(next())) << 20;
      else if (a == "--max-speech-body-mb") {
        constexpr size_t mib = 1u << 20;
        const auto argument = next();
        const auto end = argument.data() + argument.size();
        size_t amount = 0;
        const auto parsed = std::from_chars(argument.data(), end, amount);
        if (parsed.ec != std::errc{} || parsed.ptr != end || amount == 0 ||
            amount > std::numeric_limits<size_t>::max() / mib)
          throw std::runtime_error("--max-speech-body-mb expects a positive integer in range");
        o.max_speech_body = amount * mib;
      } else if (a == "--max-input-chars") o.max_input_chars = std::stoul(next());
      else if (a == "--request-timeout-s") {
        o.request_timeout_s = std::stoi(next());
        o.request_timeout_explicit = true;
      } else if (a == "--drain-timeout-s") o.drain_timeout_s = std::stoi(next());
      else if (a == "--max-buffered-mb") o.max_buffered = size_t(std::stoul(next())) << 20;
      else if (a == "--ffmpeg") o.ffmpeg = next();
      else if (a == "--check-config") o.check_config = true;
      else if (a == "--lanes-json") o.lanes_json = next();
      else if (a == "--no-exit-on-device-lost") o.exit_on_device_lost = false;
      else if (a == "-h" || a == "--help") return usage();
      else {
        std::cerr << "unknown option " << a << "\n";
        return usage();
      }
    } catch (const std::exception& e) {
      std::cerr << e.what() << "\n";
      return usage();
    }
  }
  if (o.config_path.empty() == o.model.empty()) return usage();
  if (!o.config_path.empty() && !o.backend.empty()) return usage();
  if (!o.model.empty()) {
    if (o.backend.empty()) o.backend = "cpu";
    if (o.model == "." || o.model == ".." ||
        o.model.find_first_not_of("abcdefghijklmnopqrstuvwxyz0123456789-_.") != std::string::npos ||
        (o.backend != "cpu" && o.backend != "cuda" && o.backend != "rocm" && o.backend != "metal" && o.backend != "vulkan"))
      return usage();
    o.config_path = (std::filesystem::path("packs") / o.model / o.backend / "server.json").string();
  }
  if (exit_on_stdin_eof) {
    std::thread([] {
      // Not stdio: exit() after a failed start would deadlock on the FILE lock a blocked fgetc(stdin) holds.
      char byte;
#if defined(_WIN32)
      while (_read(0, &byte, 1) > 0) {}
#else
      while (read(0, &byte, 1) > 0) {}
#endif
      // The frontend puts the runner and its helpers in a dedicated process group.
#if !defined(_WIN32)
      if (getpgrp() == getpid()) kill(0, SIGKILL);
#endif
      std::_Exit(0);
    }).detach();
  }
  auto add_keys = [&](const std::string& s) {
    size_t p = 0;
    while (p <= s.size()) {
      size_t e = s.find_first_of(",\n", p);
      std::string k = s.substr(p, e == std::string::npos ? std::string::npos : e - p);
      while (!k.empty() && (k.back() == '\r' || k.back() == ' ')) k.pop_back();
      while (!k.empty() && k.front() == ' ') k.erase(0, 1);
      if (!k.empty()) o.api_keys.push_back(k);
      if (e == std::string::npos) break;
      p = e + 1;
    }
  };
  if (const char* env = std::getenv("MM_API_KEYS")) add_keys(env);
  try {
    if (!keys_file.empty()) add_keys(read_file(keys_file));
  } catch (const std::exception& e) {
    std::cerr << e.what() << "\n";
    return 2;
  }
  const bool local = o.host == "127.0.0.1" || o.host == "::1" || o.host == "localhost";
  if (o.api_keys.empty() && !local && !o.allow_no_auth) {
    std::cerr << "refusing to serve on " << o.host << " without API keys (set MM_API_KEYS or --api-keys-file, "
              << "or pass --allow-no-auth)\n";
    return 2;
  }
  json cfg;
  try {
    cfg = json::parse(read_file(o.config_path));
  } catch (const std::exception& e) {
    std::cerr << "config: " << e.what() << "\n";
    return 2;
  }
#if defined(__APPLE__)
  std::thread opening_gpu;
  if (cfg.is_object()) opening_gpu = begin_model_start(cfg);
#endif
  // A file of the package, or of the source tree, next to the binary.
  const auto packaged = [](const std::string& name) -> std::string {
    std::error_code fec;
#if defined(_WIN32)
    const auto exe = vc::win::executable_path();
#elif defined(__APPLE__)
    std::vector<char> path(1024);
    uint32_t size = static_cast<uint32_t>(path.size());
    if (_NSGetExecutablePath(path.data(), &size) != 0) path.resize(size);
    std::filesystem::path exe;
    if (_NSGetExecutablePath(path.data(), &size) == 0) exe = std::filesystem::weakly_canonical(path.data(), fec);
#else
    std::filesystem::path exe = std::filesystem::read_symlink("/proc/self/exe", fec);
#if defined(__ANDROID__)
    // Termux's termux-exec starts programs as `linker64 PROGRAM`, so /proc/self/exe names the system linker.
    // dladdr reports the absolute path the linker loaded this program from.
    if (const auto name = exe.filename(); name == "linker64" || name == "linker") {
      static const int anchor = 0;
      Dl_info info{};
      if (dladdr(&anchor, &info) && info.dli_fname) exe = info.dli_fname;
    }
#endif
#endif
    if (!fec && !exe.empty())
      for (const char* folder : {
#if defined(__APPLE__) && defined(TARGET_OS_IOS) && TARGET_OS_IOS
               // The runner app embeds these files beside its executable.
               ".",
#endif
               "../share/multimodal", "../../../config", "../../config", "../../../../config"}) {
        const auto p = exe.parent_path() / folder / name;
        if (std::filesystem::exists(p, fec)) return std::filesystem::weakly_canonical(p, fec).string();
      }
    return {};
  };
  if (o.lanes_json.empty()) o.lanes_json = packaged("lanes.json");
  else if (o.lanes_json == "none") o.lanes_json.clear();
  vc::set_default_lanes_json(o.lanes_json);
  o.voice_detector = packaged("silero_vad_16k.safetensors");
  if (!o.voice_detector.empty() && cfg.contains("models"))
    for (auto& model : cfg["models"])
      if (model.value("plugin", model.value("name", std::string())).starts_with("kitten-asr-"))
        model["options"]["voice_detector"] = o.voice_detector;
  vc::log_json({{"event", "starting"}, {"models", cfg.value("models", json::array()).size()}, {"host", o.host},
                {"lanes_json", o.lanes_json.empty() ? std::string("builtin") : o.lanes_json},
                {"port", o.port}, {"auth", !o.api_keys.empty()}});
  const int64_t t0 = vc::now_ns();
  std::string err;
  auto host = vc::Host::create(cfg, &err);
#if defined(__APPLE__)
  if (opening_gpu.joinable()) opening_gpu.join();  // a start that failed at once would end the process under it
#endif
  if (!host) {
    vc::log_json({{"level", "error"}, {"event", "start_failed"}, {"error", err}});
    return 1;
  }
  vc::log_json({{"event", "models_loaded"}, {"ms", (vc::now_ns() - t0) / 1e6}, {"models", host->model_names()}});
  if (o.check_config) {
    std::cout << host->models_json().dump(2) << std::endl;
    host->shutdown();
    vc::log_json({{"event", "check_config_ok"}, {"ms", (vc::now_ns() - t0) / 1e6}});
    return 0;
  }
  Server srv(o, std::move(host));
  vc::set_device_lost_hook([&srv](const std::string& engine, const std::string& model) {
    if (srv.unhealthy.exchange(true)) return;
    vc::log_json({{"level", "error"}, {"event", "device_lost"}, {"engine", engine}, {"model", model},
                  {"action", srv.opt.exit_on_device_lost ? "drain_and_exit_75" : "unhealthy_only"}});
    if (srv.opt.exit_on_device_lost) srv.begin_drain();
  });
  // Test hook for the supervisor drill (fault injection): MM_FAULT_DEVICE_LOST_AFTER_S=N reports a sticky device
  // error N seconds after start, exactly as a real MM_ERR_DEVICE_LOST would.
  if (const char* f = std::getenv("MM_FAULT_DEVICE_LOST_AFTER_S")) {
    const double after = std::atof(f);
    std::thread([after] {
      std::this_thread::sleep_for(std::chrono::milliseconds(int64_t(after * 1000)));
      vc::report_device_lost("fault-injection", "MM_FAULT_DEVICE_LOST_AFTER_S");
    }).detach();
  }
  if (!srv.listen(&err)) {
    vc::log_json({{"level", "error"}, {"event", "listen_failed"}, {"error", err}});
    return 1;
  }
  net::signal_set signals(srv.ioc, SIGINT, SIGTERM);
#ifdef SIGHUP
  signals.add(SIGHUP);
#endif
#ifdef SIGBREAK
  signals.add(SIGBREAK);
#endif
  std::function<void(beast::error_code, int)> on_signal = [&](beast::error_code ec, int sig) {
    if (ec) return;
    if (srv.draining) {  // second signal: stop now
      vc::log_json({{"event", "forced_stop"}, {"signal", sig}});
      srv.ioc.stop();
      return;
    }
    vc::log_json({{"event", "signal"}, {"signal", sig}});
    srv.begin_drain();
    signals.async_wait(on_signal);
  };
  signals.async_wait(on_signal);
  vc::log_json({{"event", "ready"}, {"host", o.host}, {"port", o.port}, {"threads", o.threads}});
  if (exit_on_stdin_eof) vc::say_ready();
  std::vector<std::thread> pool;
  for (int i = 1; i < o.threads; ++i) pool.emplace_back([&] { srv.ioc.run(); });
  srv.ioc.run();
  for (auto& t : pool) t.join();
  vc::set_device_lost_hook({});
  srv.finish_drain();
  srv.host->shutdown();
  vc::log_json({{"event", "stopped"}, {"exit_code", srv.unhealthy ? 75 : 0}});
  return srv.unhealthy ? 75 : 0;
}

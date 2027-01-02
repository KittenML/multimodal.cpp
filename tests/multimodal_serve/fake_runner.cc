#include <utility>

#include <boost/asio/ip/tcp.hpp>
#include <boost/asio/write.hpp>
#include <boost/beast/core.hpp>
#include <boost/beast/http.hpp>
#include <boost/beast/websocket.hpp>
#include <nlohmann/json.hpp>

#include "vc/ready.h"

#include <atomic>
#include <chrono>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <stdexcept>
#include <string>
#include <string_view>
#include <thread>

namespace {

namespace net = boost::asio;
namespace beast = boost::beast;
namespace http = beast::http;
namespace websocket = beast::websocket;
namespace fs = std::filesystem;
using nlohmann::json;
using net::ip::tcp;
using namespace std::chrono_literals;
using Clock = std::chrono::steady_clock;

void wait_for_release(const fs::path& state, std::chrono::seconds limit = 5s) {
  const auto deadline = Clock::now() + limit;
  while (!fs::exists(state / "release") && Clock::now() < deadline)
    std::this_thread::sleep_for(10ms);
}

std::atomic<bool> draining{false};
std::atomic<bool> metal_failed{false};

// As ggml does on a Mac: after one command of the GPU has failed, nothing works in this process any more.
void fail_on_metal(bool memory = true) {
  std::cerr << (metal_failed.exchange(true) ? "backend is in error state from a previous command buffer failure"
                : memory ? "error: Insufficient Memory (00000008:kIOGPUCommandBufferCallbackErrorOutOfMemory)"
                         : "error: Caused GPU Hang Error (00000003:kIOGPUCommandBufferCallbackErrorHang)") << std::endl;
}

// Like a runner that was asked to end: it takes no more connections at once, and its process ends later.
void drain(int port) {
  draining = true;
  net::io_context context;
  boost::system::error_code ignored;
  tcp::socket(context).connect({net::ip::address_v4::loopback(), static_cast<unsigned short>(port)}, ignored);  // wakes accept()
  std::thread([] {
    std::this_thread::sleep_for(2s);
    std::_Exit(0);
  }).detach();
  std::this_thread::sleep_for(100ms);  // the port is closed by then
}

void stream(tcp::socket& socket, const std::string& kind, const fs::path& state, int port) {
  const bool sse = kind != "pcm" && kind != "pcm-queue";
  const std::string first = kind == "sse-die" ? "data: {\"step\":1,\"steps\":4}\n\n" : sse ? "data: first\n\n" : "first";
  if (kind == "sse-memory" || kind == "sse-full") std::cerr << "cudaMalloc failed: out of memory\n";
  if (kind == "sse-metal") fail_on_metal();
  const std::string last = kind == "sse-error" ? "data: {\"error\":{\"message\":\"no memory left\"},\"type\":\"error\"}\n\n"
                           : kind == "sse-memory" || kind == "sse-metal" ? "data: {\"error\":{\"message\":\"decode failed\"},\"type\":\"error\"}\n\n"
                           : sse ? "data: last\n\n" : "last";
  http::response<http::empty_body> res{http::status::ok, 11};
  res.set(http::field::content_type, sse ? "text/event-stream" : "audio/pcm");
  res.set("X-Fake-Runner", "streaming");
  res.keep_alive(false);
  res.chunked(true);
  http::response_serializer<http::empty_body> headers(res);
  http::write_header(socket, headers);
  net::write(socket, http::make_chunk(net::buffer(first)));
  if (kind == "sse-stuck") return;

  wait_for_release(state, kind == "pcm-queue" ? 60s : 5s);

  if (kind == "sse-stop") return;
  if (kind == "sse-die" || kind == "sse-full") std::_Exit(42);
  if (kind == "sse-drain") return drain(port);
  // The blank line after the event may come in the next read.
  const auto split = last.size() - (kind == "sse-memory");
  net::write(socket, http::make_chunk(net::buffer(last.data(), split)));
  if (split < last.size()) {
    std::this_thread::sleep_for(100ms);
    net::write(socket, http::make_chunk(net::buffer(last.data() + split, 1)));
  }
  net::write(socket, http::make_chunk_last());
}

// Sends each line that the test adds to the file "events", and ends with the one that has the picture.
void follow(tcp::socket& socket, const fs::path& state) {
  http::response<http::empty_body> res{http::status::ok, 11};
  res.set(http::field::content_type, "text/event-stream");
  res.keep_alive(false);
  res.chunked(true);
  http::response_serializer<http::empty_body> headers(res);
  std::ifstream events;
  const auto deadline = Clock::now() + 30s;
  for (std::string line; Clock::now() < deadline && line.find("b64_json") == line.npos;) {
    if (!events.is_open()) events.open(state / "events");
    if (!std::getline(events, line)) {
      events.clear();
      std::this_thread::sleep_for(10ms);
      continue;
    }
    if (!headers.is_header_done()) http::write_header(socket, headers);
    net::write(socket, http::make_chunk(net::buffer("data: " + line + "\n\n")));
  }
  net::write(socket, http::make_chunk_last());
}

// What a speaker model answers. Several recordings come in one request, and only then can they be compared.
json speakers(const std::string& form) {
  size_t files = 0;
  for (size_t at = 0; (at = form.find("name=\"file\"", at)) != form.npos; ++at) ++files;
  if (form.find("\"similarity\":true") != form.npos) {
    json transcripts = json::array();
    for (size_t i = 0; i < files; ++i) {
      transcripts.push_back({{"file", std::to_string(i)}, {"text", "[0.5,-0.25]"}});
      if (i) transcripts.back()["similarity"] = 0.75 - 0.125 * static_cast<double>(i - 1);
    }
    return {{"transcripts", transcripts}};
  }
  json reply = {{"text", "[0.5,-0.25]"}, {"duration", 0.2}, 
                {"segments", json::array({{{"start", 0}, {"end", 0.2}, {"text", "[0.5,-0.25]"}, {"embedding", {0.5, -0.25}}}})}};
  if (form.find("nemotron") != std::string::npos)
    reply["text"] = "speaker_0", reply["segments"] = json::array({{{"start", 0}, {"end", 0.2}, {"text", "speaker_0"}, {"speaker", "speaker_0"}}});
  if (form.find("\"frame_probabilities\":true") != std::string::npos) reply["frame_probabilities"] = json(20, json(8, 0.5));
  return reply;
}

void serve(tcp::socket socket, const std::string& id, int port, const fs::path& state) {
  try {
    beast::flat_buffer buffer;
    http::request_parser<http::string_body> parser;
    parser.body_limit(257u << 20);
    http::read(socket, buffer, parser);
    const auto req = parser.release();
    const std::string target(req.target());
    if (target == "/v1/audio/transcriptions") {
      const auto mode = req["X-Serve-Test-Upload"];
      if (mode == "hold" || mode == "cancelled" || mode == "close" || mode == "sse") {
        const auto path = state / ("upload-" + std::string(mode));
        std::ofstream(path, std::ios::binary) << req.body();
        std::ofstream(path.string() + ".headers") << json({
          {"content_length", std::string(req[http::field::content_length])},
          {"origin", std::string(req["Origin"])},
          {"request_id", std::string(req["X-Request-ID"])},
          {"te", std::string(req["TE"])},
        }).dump();
        if (mode == "hold") wait_for_release(state, 15s);
        if (mode == "close") return;
        if (mode == "sse") return stream(socket, "sse", state, port);
      }
    }
    if (websocket::is_upgrade(req)) {
      websocket::stream<tcp::socket> ws(std::move(socket));
      ws.accept(req);
      ws.auto_fragment(false);  // the tests read one frame for each message
      const std::string created = json({{"type", "session.created"}, {"target", target}, {"runner", id}}).dump();
      ws.write(net::buffer(created));
      std::string model;  // of a session that asked for times: a test then says who answers what
      size_t sound = 0;
      for (;;) {
        ws.read(buffer);
        json message = ws.got_text() ? json::parse(beast::buffers_to_string(buffer.data()), nullptr, false) : json();
        const json session = message.is_object() ? message.value("session", json()) : json();
        if (session.is_object() && session.contains("timestamp_granularities")) model = session.value("model", "");
        if (!model.empty() && !ws.got_text()) {
          sound += buffer.size();
        } else if (!model.empty() && message.is_object() && message.contains("to")) {
          for (auto& event : message["to"] == model ? message["say"] : json::array()) {
            if (event == "close") return ws.close(websocket::close_reason(websocket::close_code::normal, "done"));
            if (event.value("end", json()) == "heard") event["end"] = double(sound) / (16000 * sizeof(float));
            ws.text(true);
            ws.write(net::buffer(event.dump()));
          }
        } else {
          if (beast::buffers_to_string(buffer.data()).find("fail on Metal") != std::string::npos) fail_on_metal();
          ws.text(ws.got_text());
          ws.write(buffer.data());
        }
        buffer.consume(buffer.size());
      }
    }

    json body = json::parse(req.body(), nullptr, false);
    const auto text = [&](const char* key) {
      return body.is_object() && body.contains(key) && body[key].is_string() ? body[key].get<std::string>() : std::string();
    };
    const auto input = text("input").empty() ? text("prompt") : text("input");
    const char* denoiser = std::getenv("ED_LTX_FUSED_DIT");
    const bool repeats = denoiser && std::string_view(denoiser) == "next";
    if (input.starts_with("stuck") && !(repeats && (input == "stuck once" || input == "stuck stream"))) {
      std::ofstream(state / ("request-" + id), std::ios::app) << target << '\t' << input << '\n';
      if (input == "stuck later")
        while (!fs::exists(state / "release")) std::this_thread::sleep_for(10ms);
      if (input == "stuck stream") stream(socket, "sse-stuck", state, port);
      if (input == "stuck once" || input == "stuck stream") {
        socket.close();  // like a runner with 20 GB of GPU memory: its connections end seconds before it does
        std::this_thread::sleep_for(1500ms);
      }
      std::_Exit(input == "stuck otherwise" ? 42 : std::atoi(std::getenv("ED_LTX_STUCK_EXIT")));
    }
    if (input == "pcm" || input == "pcm-queue" || input.starts_with("sse") || input == "stuck stream") {
      stream(socket, input == "stuck stream" ? "sse" : input, state, port);
      return;
    }
    if (input == "follow") {
      std::ofstream(state / "bodies", std::ios::app) << body.dump() << '\n';
      return follow(socket, state);
    }
    if (body.is_object() && body.value("prompt", json()) == "hold") wait_for_release(state);

    if (input.starts_with("work ")) std::this_thread::sleep_for(std::chrono::milliseconds(std::stoi(input.substr(5))));
    if (input.starts_with("until ")) {
      const auto deadline = Clock::now() + 20s;
      while (!fs::exists(state / input.substr(6)) && Clock::now() < deadline) std::this_thread::sleep_for(10ms);
    }

    if (input == "slow") {
      std::ofstream(state / "slow");
      const auto deadline = Clock::now() + 5s;
      while (!fs::exists(state / "release") && Clock::now() < deadline)
        std::this_thread::sleep_for(10ms);
    }

    if (input == "die") {  // gone without an answer, and only the log says why
      std::cerr << "ggml: the resource allocation failed" << std::endl;
      std::_Exit(42);
    }

    http::response<http::string_body> res{http::status::ok, 11};
    res.set(http::field::content_type, "application/json");
    res.set("Access-Control-Allow-Origin", "*");  // the router must replace it, not add a second one
    res.keep_alive(false);
    if (target == "/health") {
      res.body() = json({{"status", "ok"}, {"runner", id}, {"state", state.filename().string()}}).dump();
    } else if (target == "/v1/device") {
      std::ofstream(state / ("device-" + id), std::ios::app) << req.body() << '\n';
      if (fs::exists(state / ("device-hold-" + id))) wait_for_release(state);
    } else if (input == "reject") {
      res.result(http::status::unprocessable_entity);
      res.body() = R"({"error":{"message":"fake runner rejected input","code":"fake_rejection","param":"input"}})";
    } else if (input == "instruct") {
      res.result(http::status::bad_request);
      res.body() = R"({"error":{"message":"unsupported OmniVoice instruct items: sad","code":"invalid_request","param":"instructions"}})";
    } else if (input == "drain") {
      drain(port);
      res.result(http::status::service_unavailable);
      res.body() = R"({"error":{"message":"cancelled","code":"request_cancelled"}})";
    } else if (input.starts_with("metal") || metal_failed) {
      fail_on_metal(input != "metal hang");
      res.result(http::status::internal_server_error);
      res.body() = R"({"error":{"message":"GGML graph compute failed on MTL0","code":"media_generation_failed"}})";
    } else if (input == "fail" || input == "memory" || (body.is_object() && body.value("prompt", json()) == "memory")) {
      if (input != "fail") std::cerr << "cudaMalloc failed: out of memory\n";
      res.result(http::status::internal_server_error);
      res.body() = R"({"error":{"message":"decode failed","code":"media_generation_failed"}})";
    } else if (req.body().find("fake-speakers") != std::string::npos) {
      std::ofstream(state / ("request-" + id), std::ios::app) << target << '\t' << input << '\n';
      const auto answer = speakers(req.body());
      const auto compared = answer.find("transcripts");
      if (compared != answer.end() && compared->size() < 2) {
        res.result(http::status::bad_request);
        res.body() = R"({"error":{"message":"similarity compares two or more files","code":"invalid_request_error"}})";
      } else {
        res.body() = answer.dump();
      }
    } else {
      std::ofstream(state / ("request-" + id), std::ios::app) << target << '\t' << input << '\n';
      res.body() = json({
        {"runner", id},
        {"port", port},
        {"route", target},
        {"request", body.is_discarded() ? json() : body},
        {"multipart", std::string(req[http::field::content_type]).starts_with("multipart/form-data")},
        {"contents", body.is_discarded() ? req.body() : ""},
      }).dump(-1, ' ', false, json::error_handler_t::replace);
    }
    res.prepare_payload();
    http::write(socket, res);
  } catch (const boost::system::system_error& e) {
    if (e.code() != websocket::error::closed && e.code() != http::error::end_of_stream)
      std::cerr << "fake runner connection closed: " << e.what() << '\n';
  }
}

bool voice_runner_is_loaded(const fs::path& state) {
  std::ifstream starts(state / "start-fake-tts");
  unsigned short port = 0;
  for (unsigned short started; starts >> started;) port = started;
  if (!port) return false;
  net::io_context context;
  tcp::socket socket(context);
  boost::system::error_code error;
  socket.connect({net::ip::address_v4::loopback(), port}, error);
  if (error) return false;
  // Another test's program can have the port of a runner that has ended.
  http::write(socket, http::request<http::empty_body>{http::verb::get, "/health", 11}, error);
  beast::flat_buffer buffer;
  http::response<http::string_body> res;
  http::read(socket, buffer, res, error);
  const auto answer = json::parse(res.body(), nullptr, false);
  return answer.is_object() && answer.value("state", "") == state.filename().string();
}

}  // namespace

int main(int argc, char** argv) {
  try {
    std::string config, host = "127.0.0.1";
    int port = 0, threads = 4;
    for (int i = 1; i < argc; ++i) {
      const std::string arg = argv[i];
      if (arg == "--config" && i + 1 < argc) config = argv[++i];
      else if (arg == "--host" && i + 1 < argc) host = argv[++i];
      else if (arg == "--port" && i + 1 < argc) port = std::stoi(argv[++i]);
      else if (arg == "--threads" && i + 1 < argc) threads = std::stoi(argv[++i]);
      else if ((arg == "--drain-timeout-s" || arg == "--request-timeout-s" ||
                arg == "--max-body-mb" || arg == "--max-speech-body-mb" || arg == "--ffmpeg") && i + 1 < argc) ++i;
      else if (arg != "--allow-no-auth" && arg != "--exit-on-stdin-eof")
        throw std::runtime_error("unexpected argument " + arg);
    }
    std::ifstream file(config);
    const auto model = json::parse(file).at("models").at(0);
    if (model.contains("options") && !model["options"].is_object()) throw std::runtime_error("options is not a JSON object");  // as in runners
    const std::string id = model.at("name").get<std::string>();
    const char* dir = std::getenv("MM_SERVE_TEST_STATE");
    if (!dir) throw std::runtime_error("missing MM_SERVE_TEST_STATE");
    const fs::path state(dir);
    std::ofstream(state / ("start-" + id), std::ios::app) << port << '\n';
    std::ofstream(state / ("threads-" + id)) << threads;
#ifndef _WIN32
    std::ofstream(state / ("pid-" + id)) << getpid();
#endif
    if (const char* keep = std::getenv("ED_LTX_KEEP_LOADED")) std::ofstream(state / "keep-loaded") << keep;
    if (const char* visible = std::getenv("CUDA_VISIBLE_DEVICES")) std::ofstream(state / ("visible-" + id), std::ios::app) << visible << '\n';
    while (fs::exists(state / "hold-start") && !fs::exists(state / "stop"))
      std::this_thread::sleep_for(std::chrono::milliseconds(10));
    if (const char* load = std::getenv("MM_SERVE_TEST_LOAD_MS"))
      std::this_thread::sleep_for(std::chrono::milliseconds(std::atoi(load)));
    const char* crash = std::getenv("MM_SERVE_TEST_CRASH");
    if (crash && id == crash) {
      std::cerr << "fake runner failed while loading " << id << std::endl;
      std::_Exit(42);
    }
    if (const char* pressure = std::getenv("MM_SERVE_TEST_PRESSURE");
        pressure && *pressure && id == "fake-video" && voice_runner_is_loaded(state)) {
      if (std::string_view(pressure) == "oom") std::cerr << "cudaMalloc failed: out of memory" << std::endl;
      std::_Exit(42);
    }

    if (const char* pressure = std::getenv("MM_SERVE_TEST_PRESSURE"); pressure && std::string_view(pressure) == "full") {
      std::cerr << "cudaMalloc failed: out of memory\n{\"event\":\"start_failed\",\"error\":\"pipeline load failed\"}" << std::endl;
      std::_Exit(42);
    }

    net::io_context context;
    tcp::acceptor acceptor(context);
    try {
#if defined(_WIN32)
      constexpr bool reuse = false;
#else
      constexpr bool reuse = true;
#endif
      if (fs::exists(state / "no-port")) throw boost::system::system_error(net::error::address_in_use);
      const tcp::endpoint endpoint(net::ip::make_address(host), static_cast<unsigned short>(port));
      acceptor = tcp::acceptor(context, endpoint, reuse);
      if (const char* backlog = std::getenv("MM_SERVE_TEST_BACKLOG")) acceptor.listen(std::atoi(backlog));
    } catch (const boost::system::system_error& e) {  // as the runners say it
      // Lines that alone would name another cause must not hide this one.
      std::cerr << "failed to allocate a scratch buffer, trying a smaller one\nunsupported type combination" << std::endl;
      const auto error = "listen on " + host + ":" + std::to_string(port) + ": " + e.code().message();
      std::cerr << json({{"event", "listen_failed"}, {"error", error}}) << std::endl;
      return 1;
    }
    // Runners up to 0.1.7 only write the line, and on a full disk only the sign arrives.
    if (!fs::exists(state / "no-ready-line")) std::cout << R"(loading ... {"event": "ready", "model": ")" << id << "\"}" << std::endl;
    if (!fs::exists(state / "no-ready-sign")) vc::say_ready();
    std::thread([state] {
      while (fs::exists(state) && !fs::exists(state / "stop")) std::this_thread::sleep_for(20ms);
      std::_Exit(0);
    }).detach();
    for (;;) {
      auto socket = acceptor.accept();
      if (draining) break;
      std::thread(serve, std::move(socket), id, port, state).detach();
    }
    acceptor.close();
    std::this_thread::sleep_for(1min);
  } catch (const std::exception& e) {
    std::cerr << "fake runner startup error: " << e.what() << '\n';
    return 1;
  }
}

#include <utility>

#include <boost/asio/ip/tcp.hpp>
#include <boost/asio/write.hpp>
#include <boost/beast/core.hpp>
#include <boost/beast/http.hpp>
#include <boost/beast/websocket.hpp>
#include <nlohmann/json.hpp>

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

void wait_for_release(const fs::path& state) {
  const auto deadline = Clock::now() + 5s;
  while (!fs::exists(state / "release") && Clock::now() < deadline)
    std::this_thread::sleep_for(10ms);
}

void stream(tcp::socket& socket, bool sse, const fs::path& state, bool stuck = false) {
  const std::string first = sse ? "data: first\n\n" : "first";
  const std::string last = sse ? "data: last\n\n" : "last";
  http::response<http::empty_body> res{http::status::ok, 11};
  res.set(http::field::content_type, sse ? "text/event-stream" : "audio/pcm");
  res.set("X-Fake-Runner", "streaming");
  res.keep_alive(false);
  res.chunked(true);
  http::response_serializer<http::empty_body> headers(res);
  http::write_header(socket, headers);
  net::write(socket, http::make_chunk(net::buffer(first)));
  if (stuck) return;

  wait_for_release(state);

  net::write(socket, http::make_chunk(net::buffer(last)));
  net::write(socket, http::make_chunk_last());
}

void serve(tcp::socket socket, const std::string& id, int port, const fs::path& state) {
  try {
    beast::flat_buffer buffer;
    http::request<http::string_body> req;
    http::read(socket, buffer, req);
    const std::string target(req.target());
    if (websocket::is_upgrade(req)) {
      websocket::stream<tcp::socket> ws(std::move(socket));
      ws.accept(req);
      const std::string created = json({{"type", "session.created"}, {"target", target}, {"runner", id}}).dump();
      ws.write(net::buffer(created));
      for (;;) {
        ws.read(buffer);
        ws.text(ws.got_text());
        ws.write(buffer.data());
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
      if (input == "stuck stream") stream(socket, true, state, true);
      if (input == "stuck once" || input == "stuck stream") {
        socket.close();  // like a runner with 20 GB of GPU memory: its connections end seconds before it does
        std::this_thread::sleep_for(1500ms);
      }
      std::_Exit(input == "stuck otherwise" ? 42 : std::atoi(std::getenv("ED_LTX_STUCK_EXIT")));
    }
    if (input == "sse" || input == "pcm" || input == "stuck stream") {
      stream(socket, input != "pcm", state);
      return;
    }
    if (body.is_object() && body.value("prompt", json()) == "hold") wait_for_release(state);

    if (input == "slow") {
      const auto deadline = Clock::now() + 5s;
      while (!fs::exists(state / "release") && Clock::now() < deadline)
        std::this_thread::sleep_for(10ms);
    }

    http::response<http::string_body> res{http::status::ok, 11};
    res.set(http::field::content_type, "application/json");
    res.set("Access-Control-Allow-Origin", "*");  // the router must replace it, not add a second one
    res.keep_alive(false);
    if (target == "/health") {
      res.body() = R"({"status":"ok"})";
    } else if (input == "reject") {
      res.result(http::status::unprocessable_entity);
      res.body() = R"({"error":{"message":"fake runner rejected input","code":"fake_rejection","param":"input"}})";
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
  return !error;
}

}  // namespace

int main(int argc, char** argv) {
  try {
    std::string config, host = "127.0.0.1";
    int port = 0;
    for (int i = 1; i < argc; ++i) {
      const std::string arg = argv[i];
      if (arg == "--config" && i + 1 < argc) config = argv[++i];
      else if (arg == "--host" && i + 1 < argc) host = argv[++i];
      else if (arg == "--port" && i + 1 < argc) port = std::stoi(argv[++i]);
      else if ((arg == "--threads" || arg == "--drain-timeout-s" || arg == "--request-timeout-s" ||
                arg == "--max-speech-body-mb" || arg == "--ffmpeg") && i + 1 < argc) ++i;
      else if (arg != "--allow-no-auth" && arg != "--exit-on-stdin-eof")
        throw std::runtime_error("unexpected argument " + arg);
    }
    std::ifstream file(config);
    const std::string id = json::parse(file).at("models").at(0).at("name").get<std::string>();
    const char* dir = std::getenv("MM_SERVE_TEST_STATE");
    if (!dir) throw std::runtime_error("missing MM_SERVE_TEST_STATE");
    const fs::path state(dir);
    std::ofstream(state / ("start-" + id), std::ios::app) << port << '\n';
    if (const char* keep = std::getenv("ED_LTX_KEEP_LOADED")) std::ofstream(state / "keep-loaded") << keep;
    while (fs::exists(state / "hold-start") && !fs::exists(state / "stop"))
      std::this_thread::sleep_for(std::chrono::milliseconds(10));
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

    std::cout << "fake runner ready for " << id << " on port " << port << std::endl;
    net::io_context context;
    tcp::acceptor acceptor(context, {net::ip::make_address(host), static_cast<unsigned short>(port)});
    std::thread([state] {
      while (fs::exists(state) && !fs::exists(state / "stop")) std::this_thread::sleep_for(20ms);
      std::_Exit(0);
    }).detach();
    for (;;) std::thread(serve, acceptor.accept(), id, port, state).detach();
  } catch (const std::exception& e) {
    std::cerr << "fake runner startup error: " << e.what() << '\n';
    return 1;
  }
}

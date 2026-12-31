// A reply that comes a byte at a time ends at the deadline, also inside a TLS handshake; an ordinary one is left alone.
#include "end_wait.h"

#include <cstdio>
#include <string>
#include <thread>

using namespace std::chrono_literals;

static int failures = 0;

// One request to a server that takes it and sends `reply`, `piece` bytes every 20 ms, until the client leaves.
static void check(const char* name, const std::string& scheme, const std::string& reply, size_t piece, bool answered) {
  // A loaded CI machine can take most of 500 ms for an ordinary reply, so only the slow replies get that deadline.
  const std::chrono::milliseconds limit = answered ? 5000ms : 500ms;
  httplib::Server signals;  // its constructor turns SIGPIPE off
  const socket_t listener = socket(AF_INET, SOCK_STREAM, 0);
  sockaddr_in address{};
  address.sin_family = AF_INET;
  address.sin_addr.s_addr = htonl(INADDR_LOOPBACK);
  socklen_t size = sizeof address;
  if (bind(listener, reinterpret_cast<sockaddr*>(&address), size) || listen(listener, 1) ||
      getsockname(listener, reinterpret_cast<sockaddr*>(&address), &size)) {
    std::printf("FAIL %s: no server\n", name);
    ++failures;
    return;
  }
  std::thread server([&] {
    const socket_t peer = accept(listener, nullptr, nullptr);
    char request[4096];
    (void)recv(peer, request, sizeof request, 0);
    for (size_t at = 0; at < reply.size(); at += piece) {
      if (send(peer, reply.data() + at, static_cast<int>(std::min(piece, reply.size() - at)), 0) <= 0) break;
      if (piece < reply.size()) std::this_thread::sleep_for(20ms);
    }
    httplib::detail::shutdown_socket(peer);
    httplib::detail::close_socket(peer);
  });
  const auto start = std::chrono::steady_clock::now();
  bool got = false, passed = false;
  {
    httplib::Client client(scheme + "://127.0.0.1:" + std::to_string(ntohs(address.sin_port)));
    mm::ConnectionDeadline deadline(client, limit);
    const auto response = client.Get("/");
    got = response && response->body == "abcd";
    passed = deadline.passed();
  }
  const std::chrono::duration<double> took = std::chrono::steady_clock::now() - start;
  server.join();
  httplib::detail::close_socket(listener);
  const bool ok = got == answered && passed != answered && (answered ? took < limit : took >= limit && took < 5s);
  std::printf("%s %s: %.2f s\n", ok ? "PASS" : "FAIL", name, took.count());
  failures += !ok;
}

int main() {
  const std::string head = "HTTP/1.1 200 OK\r\n", slow(4000, 'a');
  check("ordinary reply", "http", head + "Content-Length: 4\r\n\r\nabcd", 1000, true);
  check("slow header line", "http", head + "X-A: " + slow, 1, false);
  check("slow body that ends with the connection", "http", head + "\r\n" + slow, 1, false);
#ifdef CPPHTTPLIB_OPENSSL_SUPPORT
  check("slow TLS handshake", "https", std::string("\x16\x03\x03\x3e\x80\x02\x00\x3e\x7c", 9) + slow, 1, false);
#endif
  return failures ? 1 : 0;
}

#pragma once

#include <httplib.h>

#include <atomic>
#include <chrono>
#include <mutex>

#include "stop_thread.h"

#ifndef _WIN32
#include <fcntl.h>
#endif

namespace mm {

// Both shut a connection down to end the read that another thread waits in. On Windows such a read keeps waiting after
// its own side has shut the connection down, so it is cancelled too.
inline void cancel_read([[maybe_unused]] socket_t socket) {
#ifdef _WIN32
  if (socket != INVALID_SOCKET) CancelIoEx(reinterpret_cast<HANDLE>(socket), nullptr);
#endif
}

inline void end_wait(httplib::Client& client) {
  client.stop();
  cancel_read(client.socket());
}

inline void end_wait(socket_t socket) {
  httplib::detail::shutdown_socket(socket);
  cancel_read(socket);
}

// Ends the connection of `client` once the time is up, also during a TLS handshake: Client::stop() waits for that to
// finish. So this shuts down a second descriptor of the connection, which needs none of the client's locks and stays
// valid when the client closes its own. It must outlive the request.
class ConnectionDeadline {
 public:
  ConnectionDeadline(httplib::Client& client, std::chrono::milliseconds limit)
      : watch_([this, limit](StopToken done) {
          if (done.sleep_for(limit)) return;
          passed_ = true;
          do {
            std::lock_guard lock(mutex_);
            httplib::detail::shutdown_socket(copy_);
          } while (!done.sleep_for(std::chrono::milliseconds(100)));
        }) {
    client.set_socket_options([this](socket_t socket) {
      std::lock_guard lock(mutex_);
      httplib::detail::close_socket(copy_);
      copy_ = duplicate(socket);
    });
  }
  ~ConnectionDeadline() {
    watch_ = {};
    httplib::detail::close_socket(copy_);
  }
  ConnectionDeadline(const ConnectionDeadline&) = delete;
  ConnectionDeadline& operator=(const ConnectionDeadline&) = delete;

  // A reply that ends with its connection may then be cut short.
  bool passed() const { return passed_; }

 private:
  static socket_t duplicate(socket_t socket) {
#ifdef _WIN32
    WSAPROTOCOL_INFOW info;
    if (WSADuplicateSocketW(socket, GetCurrentProcessId(), &info) != 0) return INVALID_SOCKET;
    return WSASocketW(FROM_PROTOCOL_INFO, FROM_PROTOCOL_INFO, FROM_PROTOCOL_INFO, &info, 0,
                      WSA_FLAG_OVERLAPPED | WSA_FLAG_NO_HANDLE_INHERIT);
#else
    return fcntl(socket, F_DUPFD_CLOEXEC, 0);
#endif
  }

  std::mutex mutex_;
  socket_t copy_ = INVALID_SOCKET;
  std::atomic<bool> passed_{false};
  StopThread watch_;  // last: it uses the others
};

}  // namespace mm

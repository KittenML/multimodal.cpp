#pragma once

#include <httplib.h>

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

}  // namespace mm

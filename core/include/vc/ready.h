// How a runner tells the program that started it that it listens on its port. Its log says so too, but a full disk keeps
// no log. Its standard input is one end of a socket pair, which takes a byte back. Windows has an event for this: there
// a thread that waits for input blocks one that writes to the same pipe.
#pragma once

#if defined(_WIN32)
#include <windows.h>

#include <cstdlib>
#else
#include <sys/socket.h>
#include <unistd.h>
#endif

namespace vc {

#if defined(_WIN32)
inline constexpr char ready_event[] = "MM_READY_EVENT";  // the variable that holds the handle of the event

inline void say_ready() {
  if (const char* event = std::getenv(ready_event)) SetEvent(reinterpret_cast<HANDLE>(std::strtoull(event, nullptr, 10)));
}
#else
inline void say_ready() {
  // Fails, and nothing is lost, when a person or an older program started the runner: then the input is not a socket.
  if (send(STDIN_FILENO, "1", 1, 0) < 0) return;
}
#endif

}  // namespace vc

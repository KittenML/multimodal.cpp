// Optional legacy KittenTTS phonemizer transport: no eSpeak code is linked here.
#pragma once

#include <algorithm>
#include <chrono>
#include <cstdint>
#include <functional>
#include <optional>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include "../../core/src/registry/json_lite.h"
#if defined(_WIN32)
#include "vc/windows_process.h"
#elif !defined(__ANDROID__) || __ANDROID_API__ >= 28
#include "vc/posix_process.h"
#include <cerrno>
#include <poll.h>
#include <pthread.h>
#include <signal.h>
#include <sys/wait.h>
extern char** environ;
#endif

namespace mm_kitten {

// TextFrontend serializes calls. Each frontend owns one helper, including its
// voice state, and never shares it with another engine or a request in flight.
class LegacyEspeakHelper {
 public:
  using Stopped = std::function<bool()>;
  LegacyEspeakHelper(std::string executable, std::string data)
      : argv_{std::move(executable), "--data", std::move(data), "--voice", "en-us", "--legacy-kitten-tts08"} {
    if (!start([] { return false; }, Clock::now() + kTimeout))
      throw std::runtime_error("legacy eSpeak helper startup was cancelled");
  }
  ~LegacyEspeakHelper() { reset(); }
  LegacyEspeakHelper(const LegacyEspeakHelper&) = delete;
  LegacyEspeakHelper& operator=(const LegacyEspeakHelper&) = delete;

  // Cancellation/deadline aborts the transaction and discards the process so
  // a late response cannot be confused with a subsequent request. A broken
  // helper is never retried within a user request or silently replaced by CE.
  std::optional<std::string> phonemize(const std::string& text, const Stopped& stopped) {
    if (stopped()) return std::nullopt;
    const auto deadline = Clock::now() + kTimeout;
    try {
      if (!start(stopped, deadline)) return std::nullopt;
      const uint32_t id = ++next_id_;
      const auto request = "{\"id\":" + std::to_string(id) + ",\"text\":" + vc::json::quote(text) + "}";
      if (!write_frame(request, stopped, deadline)) return cancelled();
      auto response = read_frame(stopped, deadline);
      if (!response) return cancelled();
      vc::json::Value doc;
      std::string error;
      const auto parsed = vc::json::parse(*response, &doc, &error);
      const auto* reply_id = parsed ? doc.get("id") : nullptr;
      const auto* reply_error = parsed ? doc.get("error") : nullptr;
      const auto* lines = parsed ? doc.get("lines") : nullptr;
      if (!reply_id || !reply_id->is_number() || reply_id->num != id || !reply_error || !reply_error->is_null() ||
          !lines || !lines->is_array() || lines->arr.size() != 1 || !lines->arr.front().is_string())
        throw std::runtime_error("legacy eSpeak helper returned an invalid response");
      if (stopped()) return cancelled();
      return lines->arr.front().str;
    } catch (...) {
      reset();
      throw;
    }
  }

 private:
  using Clock = std::chrono::steady_clock;
  using Deadline = Clock::time_point;
  static constexpr auto kTimeout = std::chrono::seconds(2);
  static constexpr size_t kFrameLimit = 64u << 20;  // same existing helper protocol limit
  std::vector<std::string> argv_;
  uint32_t next_id_ = 0;
#if defined(_WIN32)
  vc::win::Child child_;
#elif !defined(__ANDROID__) || __ANDROID_API__ >= 28
  pid_t pid_ = -1;
  int input_ = -1;
  int output_ = -1;
#endif

  std::optional<std::string> cancelled() {
    reset();
    return std::nullopt;
  }

  bool running() const {
#if defined(_WIN32)
    return bool(child_.process);
#elif !defined(__ANDROID__) || __ANDROID_API__ >= 28
    return pid_ >= 0;
#else
    return false;
#endif
  }

  void reset() noexcept {
#if defined(_WIN32)
    child_.input.reset();
    child_.output.reset();
    if (child_.process) {
      TerminateProcess(child_.process.get(), 1);
      WaitForSingleObject(child_.process.get(), INFINITE);
      child_.process.reset();
    }
#elif !defined(__ANDROID__) || __ANDROID_API__ >= 28
    if (input_ >= 0) close(std::exchange(input_, -1));
    if (output_ >= 0) close(std::exchange(output_, -1));
    if (pid_ >= 0) {
      kill(pid_, SIGKILL);
      while (waitpid(pid_, nullptr, 0) < 0 && errno == EINTR) {}
      pid_ = -1;
    }
#endif
  }

  void spawn() {
#if defined(_WIN32)
    std::string error;
    if (!vc::win::spawn(argv_, &child_, &error))
      throw std::runtime_error("legacy eSpeak helper spawn failed: " + error);
#elif defined(__ANDROID__) && __ANDROID_API__ < 28
    throw std::runtime_error("legacy eSpeak helper requires process support on this platform");
#else
    int input[2], output[2];
    if (vc::pipe_cloexec(input) != 0) throw std::runtime_error("legacy eSpeak helper input pipe failed");
    if (vc::pipe_cloexec(output) != 0) {
      close(input[0]); close(input[1]);
      throw std::runtime_error("legacy eSpeak helper output pipe failed");
    }
    posix_spawn_file_actions_t actions;
    int rc = posix_spawn_file_actions_init(&actions);
    if (rc == 0) {
      rc = posix_spawn_file_actions_adddup2(&actions, input[0], STDIN_FILENO);
      if (rc == 0) rc = posix_spawn_file_actions_adddup2(&actions, output[1], STDOUT_FILENO);
      std::vector<char*> args;
      for (auto& arg : argv_) args.push_back(arg.data());
      args.push_back(nullptr);
      if (rc == 0) rc = vc::spawn_with_pipes(&pid_, args[0], &actions, args.data(), environ);
      posix_spawn_file_actions_destroy(&actions);
    }
    close(input[0]); close(output[1]);
    if (rc != 0) {
      close(input[1]); close(output[0]); pid_ = -1;
      throw std::runtime_error("legacy eSpeak helper spawn failed: " + std::to_string(rc));
    }
    input_ = input[1]; output_ = output[0];
    if (fcntl(input_, F_SETFL, O_NONBLOCK) < 0 || fcntl(output_, F_SETFL, O_NONBLOCK) < 0)
      throw std::runtime_error("legacy eSpeak helper nonblocking pipe setup failed");
#endif
  }

  bool start(const Stopped& stopped, Deadline deadline) {
    if (running()) return true;
    if (stopped()) return false;
    try {
      spawn();
      auto ready = read_frame(stopped, deadline);
      if (!ready) { reset(); return false; }
      vc::json::Value doc;
      std::string error;
      if (!vc::json::parse(*ready, &doc, &error) || !doc.bool_or("ready", false) ||
          doc.string_or("mode", "") != "legacy-kitten-tts08" || doc.string_or("version", "") != "1.52.0")
        throw std::runtime_error("legacy eSpeak helper mode/version startup mismatch");
      return true;
    } catch (...) {
      reset();
      throw;
    }
  }

#if !defined(_WIN32) && (!defined(__ANDROID__) || __ANDROID_API__ >= 28)
  static ssize_t write_nosigpipe(int fd, char* bytes, size_t size) {
    sigset_t signals, old, pending;
    sigemptyset(&signals); sigaddset(&signals, SIGPIPE);
    if (pthread_sigmask(SIG_BLOCK, &signals, &old) != 0) { errno = EIO; return -1; }
    bool previously_pending = sigpending(&pending) == 0 && sigismember(&pending, SIGPIPE) == 1;
    const ssize_t count = ::write(fd, bytes, size);
    const int err = errno;
    if (count < 0 && err == EPIPE && !previously_pending && sigpending(&pending) == 0 && sigismember(&pending, SIGPIPE) == 1) {
      int received;
      sigwait(&signals, &received);
    }
    pthread_sigmask(SIG_SETMASK, &old, nullptr);
    errno = err;
    return count;
  }
#endif

  bool transfer(char* bytes, size_t size, bool writing, const Stopped& stopped, Deadline deadline) {
    while (size) {
      if (stopped()) return false;
      const auto remaining = std::chrono::duration_cast<std::chrono::milliseconds>(deadline - Clock::now()).count();
      if (remaining <= 0) throw std::runtime_error("legacy eSpeak helper transaction timed out");
      const auto slice = static_cast<int>(std::min<int64_t>(remaining, 5));
      size_t count = 0;
#if defined(_WIN32)
      DWORD done = 0;
      const auto status = vc::win::transfer((writing ? child_.input : child_.output).get(), bytes,
          static_cast<DWORD>(std::min<size_t>(size, 65536)), writing, static_cast<DWORD>(slice), &done);
      if (status == ERROR_TIMEOUT && done == 0) continue;
      if (status != ERROR_SUCCESS || done == 0) throw std::runtime_error("legacy eSpeak helper pipe failed");
      count = done;
#elif defined(__ANDROID__) && __ANDROID_API__ < 28
      throw std::runtime_error("legacy eSpeak helper process unavailable");
#else
      const int fd = writing ? input_ : output_;
      pollfd event{fd, static_cast<short>(writing ? POLLOUT : POLLIN), 0};
      const int ready = poll(&event, 1, slice);
      if (ready == 0 || (ready < 0 && errno == EINTR)) continue;
      if (ready < 0 || event.revents & (POLLERR | POLLNVAL))
        throw std::runtime_error("legacy eSpeak helper poll failed");
      const ssize_t done = writing ? write_nosigpipe(fd, bytes, size) : ::read(fd, bytes, size);
      if (done < 0 && (errno == EINTR || errno == EAGAIN || errno == EWOULDBLOCK)) continue;
      if (done <= 0) throw std::runtime_error("legacy eSpeak helper pipe closed");
      count = static_cast<size_t>(done);
#endif
      bytes += count;
      size -= count;
    }
    return true;
  }

  bool write_frame(const std::string& body, const Stopped& stopped, Deadline deadline) {
    if (body.size() > kFrameLimit) throw std::invalid_argument("legacy eSpeak helper frame too large");
    const uint32_t size = static_cast<uint32_t>(body.size());
    std::string frame(4, '\0');
    for (unsigned shift = 0; shift < 32; shift += 8) frame[shift / 8] = static_cast<char>(size >> shift);
    frame += body;
    return transfer(frame.data(), frame.size(), true, stopped, deadline);
  }

  std::optional<std::string> read_frame(const Stopped& stopped, Deadline deadline) {
    unsigned char header[4];
    if (!transfer(reinterpret_cast<char*>(header), sizeof(header), false, stopped, deadline)) return std::nullopt;
    const uint32_t size = uint32_t(header[0]) | (uint32_t(header[1]) << 8) |
                          (uint32_t(header[2]) << 16) | (uint32_t(header[3]) << 24);
    if (!size || size > kFrameLimit) throw std::runtime_error("legacy eSpeak helper invalid frame size");
    std::string body(size, '\0');
    if (!transfer(body.data(), body.size(), false, stopped, deadline)) return std::nullopt;
    return body;
  }
};

}  // namespace mm_kitten

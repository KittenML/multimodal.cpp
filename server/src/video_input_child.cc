// Video decoding in a child process of the server's own executable. The kernel holds its memory limit and the parent its
// time limit, so both hold wherever FFmpeg spends them, and a decoder that stops or crashes leaves the server running.
#include "video_input.h"

#if defined(__linux__) && !defined(__ANDROID__)
#include "util.h"
#include "vc/posix_process.h"

#include <poll.h>
#include <signal.h>
#include <sys/mman.h>
#include <sys/prctl.h>
#include <sys/resource.h>
#include <sys/socket.h>
#include <sys/wait.h>

#include <algorithm>
#include <cerrno>
#include <chrono>
#include <csignal>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <new>
#include <stdexcept>
#include <type_traits>

extern char** environ;
#endif

namespace vc {

#if defined(__linux__) && !defined(__ANDROID__)
namespace {

// The socket carries an Ask and the upload one way; a Reply and then the error, or the frames and the sound, the other way.
// Both ends are the same executable on the same machine, so the structs cross as they are.
struct Ask {
  VideoRequest request;
  uint64_t bytes;
};
struct Reply {
  int width, height, fps, frames, rate, channels;
  uint64_t error, rgb, pcm;  // bytes, bytes, samples
};
static_assert(std::is_trivially_copyable_v<Ask> && std::is_trivially_copyable_v<Reply>);

constexpr double grace_seconds = 5;  // over the decode time: the child's start and the transfer; its own check comes first
constexpr uint64_t max_error = 4096;
constexpr size_t chunk = 32 << 20;  // the frames and sound cross in these pieces
constexpr uint64_t max_samples = uint64_t{127} * 192000 * 2;  // 120 s of sound, and the padded frames after them

// Frames collect in a vector that doubles, so for a moment three times their size is held, beside the sound and FFmpeg's
// buffers. The child adds twice the upload, which it holds.
uint64_t decode_memory(int64_t max_pixels) {
  return (uint64_t{2} << 30) + 9 * std::min<uint64_t>(uint64_t(max_pixels), uint64_t{4096} * 4096 * 625);
}

bool read_all(int fd, void* data, size_t size) {
  for (auto* at = static_cast<char*>(data); size;) {
    const ssize_t n = read(fd, at, size);
    if (n > 0) at += n, size -= size_t(n);
    else if (n == 0 || errno != EINTR) return false;
  }
  return true;
}

bool write_all(int fd, const void* data, size_t size) {
  for (auto* at = static_cast<const char*>(data); size;) {
    const ssize_t n = write(fd, at, size);
    if (n > 0) at += n, size -= size_t(n);
    else if (errno != EINTR) return false;
  }
  return true;
}

// For the frames and sound: what has been sent is given back to the system, so the server's copy grows as this one
// shrinks. In whole huge pages: of a partly freed one the kernel keeps all until it runs short.
// shortcut: sent once decoding has ended; send during the decode if the transfer's time matters.
bool send_and_release(int fd, void* data, size_t size) {
  constexpr uintptr_t huge = 2 << 20;
  auto* at = static_cast<char*>(data);
  uintptr_t released = (reinterpret_cast<uintptr_t>(at) + huge - 1) & ~(huge - 1);
  while (size) {
    const size_t part = std::min(size, chunk);
    if (!write_all(fd, at, part)) return false;
    at += part, size -= part;
    const uintptr_t sent = reinterpret_cast<uintptr_t>(at) & ~(huge - 1);
    if (sent > released) {
      madvise(reinterpret_cast<void*>(released), sent - released, MADV_DONTNEED);
      released = sent;
    }
  }
  return true;
}

uint64_t peak_address_space() {  // the most this process has mapped, in bytes
  std::ifstream status("/proc/self/status");
  for (std::string word; status >> word;)
    if (uint64_t kib = 0; word == "VmPeak:" && status >> kib) return kib << 10;
  return 0;
}

// The child and the socket that is its stdin and stdout; a socket carries the frames about twice as fast as a pipe. It is
// killed and reaped once, at the latest when this goes away.
struct Child {
  int ends[2] = {-1, -1};  // ours, the child's
  pid_t pid = -1;
  int status = 0;

  static void shut(int& fd) {
    if (fd >= 0) close(fd);
    fd = -1;
  }
  void end() {
    if (pid > 0) kill(pid, SIGKILL);  // first; does nothing to one that already exited: its status stays
    shut(ends[0]);
    shut(ends[1]);
    if (pid <= 0) return;
    while (waitpid(pid, &status, 0) < 0 && errno == EINTR) {}
    pid = -1;
  }
  ~Child() { end(); }

  void start(const char* program) {
    const auto fail = [](int why) { throw std::runtime_error(std::string("cannot start the video decoder: ") + std::strerror(why)); };
    if (socketpair(AF_UNIX, SOCK_STREAM | SOCK_CLOEXEC, 0, ends) != 0) fail(errno);
    if (fcntl(ends[0], F_SETFL, O_NONBLOCK) != 0) fail(errno);
    posix_spawn_file_actions_t actions;
    posix_spawn_file_actions_init(&actions);
    posix_spawn_file_actions_adddup2(&actions, ends[1], STDIN_FILENO);
    posix_spawn_file_actions_adddup2(&actions, ends[1], STDOUT_FILENO);
    char* argv[] = {const_cast<char*>(program), const_cast<char*>(video_decoder_flag), nullptr};
    // The child inherits these as blocked, so a stop that reaches it before it has ignored them waits instead of ending it.
    sigset_t stops, before;
    sigemptyset(&stops);
    for (const int stop : {SIGINT, SIGTERM, SIGHUP}) sigaddset(&stops, stop);
    pthread_sigmask(SIG_BLOCK, &stops, &before);
    const int why = spawn_with_pipes(&pid, program, &actions, argv, environ);
    pthread_sigmask(SIG_SETMASK, &before, nullptr);
    posix_spawn_file_actions_destroy(&actions);
    shut(ends[1]);
    if (why != 0) {
      pid = -1;
      fail(why);
    }
  }
};

}  // namespace

std::string decode_source_video_isolated(std::string_view bytes, VideoRequest request, SourceVideo& out,
                                         const std::function<bool()>& cancelled, const char* program) {
  using Clock = std::chrono::steady_clock;
  out = {};
  if (!request.max_decode_memory) request.max_decode_memory = decode_memory(request.max_pixels);
  const auto give_up = Clock::now() + std::chrono::duration_cast<Clock::duration>(
                                          std::chrono::duration<double>(std::max(0.0, request.max_decode_seconds) + grace_seconds));
  Child child;
  child.start(program);

  bool late = false;
  const auto move = [&](short events, void* data, size_t size) {
    const int fd = child.ends[0];
    for (auto* at = static_cast<char*>(data); size;) {
      if (cancelled && cancelled()) return false;
      if (Clock::now() >= give_up) {
        late = true;
        return false;
      }
      pollfd ready{fd, events, 0};
      if (poll(&ready, 1, 10) <= 0) continue;
      const ssize_t n = events == POLLOUT ? write(fd, at, size) : read(fd, at, size);  // the server ignores SIGPIPE
      if (n > 0) at += n, size -= size_t(n);
      else if (n == 0 || (errno != EAGAIN && errno != EINTR)) return false;
    }
    return true;
  };
  const auto failed = [&]() -> std::string {
    child.end();
    if (cancelled && cancelled()) return "cancelled";  // the queue answers for a cancelled request
    const bool killed = WIFSIGNALED(child.status);  // by us, at the time limit; else a crash or the system out of memory
    log_json({{"level", "warn"}, {"event", "video_decoder_failed"}, {"time_limit", late},
              {killed ? "signal" : "exit_status", killed ? WTERMSIG(child.status) : WEXITSTATUS(child.status)}});
    if (late) return "the video takes too long to decode: use a shorter or smaller one";
    if (WIFEXITED(child.status) && WEXITSTATUS(child.status) != 0)  // it reports the video's faults and exits with 0
      throw std::runtime_error("the video decoder could not run: exit status " + std::to_string(WEXITSTATUS(child.status)));
    return "decoding the video failed: it may need too much memory; choose a smaller or shorter one";
  };

  Ask ask{request, bytes.size()};
  if (!move(POLLOUT, &ask, sizeof(ask)) ||
      !move(POLLOUT, const_cast<char*>(bytes.data()), bytes.size()))
    return failed();
  Reply reply{};
  if (!move(POLLIN, &reply, sizeof(reply))) return failed();
  if (reply.error) {
    if (reply.error > max_error) return failed();
    std::string why(reply.error, '\0');
    return move(POLLIN, why.data(), why.size()) ? why : failed();
  }
  // The child has read a stranger's file: its numbers are checked before anything is taken for them.
  if (reply.width < 32 || reply.width > 4096 || reply.height < 32 || reply.height > 4096 || reply.fps < 1 ||
      reply.frames < 9 || reply.frames > 625)
    return failed();
  const uint64_t frame = uint64_t(reply.width) * reply.height * 3;
  if (reply.rgb % frame || reply.rgb / frame < uint64_t(reply.frames) || reply.rgb / 3 > uint64_t(request.max_pixels) ||
      reply.pcm > max_samples || (reply.pcm && (reply.rate < 4000 || reply.rate > 192000 || reply.channels < 1 ||
                                                reply.channels > 2 || reply.pcm % reply.channels)))
    return failed();
  SourceVideo video;
  video.width = reply.width, video.height = reply.height, video.fps = reply.fps;
  video.frames = reply.frames, video.rate = reply.rate, video.channels = reply.channels;
  const auto receive = [&](auto& into, size_t count) {  // grows as the child lets its copy go
    into.reserve(count);
    for (size_t at = 0; at < count; at = into.size()) {
      into.resize(std::min(count, at + chunk / sizeof(into[0])));
      if (!move(POLLIN, into.data() + at, (into.size() - at) * sizeof(into[0]))) return false;
    }
    return true;
  };
  try {
    if (!receive(video.rgb, reply.rgb) || !receive(video.pcm, reply.pcm)) return failed();
  } catch (const std::bad_alloc&) {
    return video_too_big;
  }
  out = std::move(video);
  return {};
}

int video_decoder_child() {
  // A stop signals the server's whole process group. The server ends this process itself, when its request is over.
  for (const int stop : {SIGINT, SIGTERM, SIGHUP}) std::signal(stop, SIG_IGN);
  prctl(PR_SET_PDEATHSIG, SIGKILL);  // ends with the server
  std::ofstream("/proc/self/oom_score_adj") << 1000;  // with the machine out of memory, the system ends this one first
  // The server's sockets and files came along; this process uses only its own.
  std::vector<int> inherited;
  for (const auto& entry : std::filesystem::directory_iterator("/proc/self/fd"))
    inherited.push_back(std::atoi(entry.path().filename().c_str()));
  for (const int fd : inherited)
    if (fd > STDERR_FILENO) close(fd);

  Ask ask{};
  if (!read_all(STDIN_FILENO, &ask, sizeof(ask))) return 2;
  // The limit is what this process maps now and max_decode_memory more. Past it FFmpeg and the frames get no memory.
  uint64_t pages = 0;
  std::ifstream("/proc/self/statm") >> pages;
  rlimit limit{};
  if (!pages || getrlimit(RLIMIT_AS, &limit) != 0) return 3;
  limit.rlim_cur = std::min<uint64_t>(
      limit.rlim_max, pages * uint64_t(sysconf(_SC_PAGESIZE)) + ask.request.max_decode_memory + 2 * ask.bytes);
  if (setrlimit(RLIMIT_AS, &limit) != 0) return 3;

  std::string bytes(ask.bytes, '\0');
  if (!read_all(STDIN_FILENO, bytes.data(), bytes.size())) return 2;
  SourceVideo video;
  std::string error = decode_source_video(bytes, ask.request, video);
  if (!error.empty()) {
    video = {};
    // FFmpeg does not always say that it got no memory (a decoder that cannot start reads as a damaged file). So a
    // failure with less address space left than a thread's arena and a frame take is reported as that.
    if (getrlimit(RLIMIT_AS, &limit) == 0 && peak_address_space() + (128 << 20) >= limit.rlim_cur) error = video_too_big;
  }
  const Reply reply{video.width, video.height, video.fps,   video.frames,     video.rate,
                    video.channels, error.size(), video.rgb.size(), video.pcm.size()};
  const bool sent = write_all(STDOUT_FILENO, &reply, sizeof(reply)) && write_all(STDOUT_FILENO, error.data(), error.size()) &&
                    send_and_release(STDOUT_FILENO, video.rgb.data(), video.rgb.size()) &&
                    send_and_release(STDOUT_FILENO, video.pcm.data(), video.pcm.size() * sizeof(float));
  _exit(sent ? 0 : 2);  // nothing to tear down: the parent has all it needs
}
#else
// Video editing is built for Linux CUDA only: elsewhere nothing changes.
std::string decode_source_video_isolated(std::string_view bytes, VideoRequest request, SourceVideo& out,
                                         const std::function<bool()>&, const char*) {
  return decode_source_video(bytes, request, out);
}
int video_decoder_child() { return 2; }
#endif

}  // namespace vc

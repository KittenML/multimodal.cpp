#include "g2p_helper.h"

#if !defined(_WIN32)
#include "vc/posix_process.h"
#include <dlfcn.h>
#include <poll.h>
#include <signal.h>
#include <sys/wait.h>
#include <time.h>
#endif
#if defined(__APPLE__)
#include <mach-o/dyld.h>
#endif

#include <algorithm>
#include <cerrno>
#include <chrono>
#include <cstring>
#include <filesystem>

#include "../../../core/src/registry/json_lite.h"

#if !defined(_WIN32)
extern char** environ;
#endif

namespace mm_kokoro {

std::string g2p_helper_path() {
#if defined(_WIN32)
  const auto file = vc::win::executable_path().parent_path() / L"kokoro-g2p.exe";
  const auto utf8 = file.u8string();
  return std::string(utf8.begin(), utf8.end());
#else
  std::string exe;
#if defined(__APPLE__)
  uint32_t size = 0;
  _NSGetExecutablePath(nullptr, &size);
  exe.resize(size);
  if (_NSGetExecutablePath(exe.data(), &size) != 0) exe.clear();
  exe.resize(std::strlen(exe.c_str()));
#else
  char buf[4096];
  const ssize_t n = readlink("/proc/self/exe", buf, sizeof buf - 1);
  if (n > 0) exe.assign(buf, size_t(n));
#endif
  const auto adjacent = std::filesystem::path(exe).parent_path() / "kokoro-g2p";
  if (access(adjacent.c_str(), X_OK) == 0) return adjacent.string();
  // Embedding clients can run outside the installation's bin directory.
  static const int anchor = 0;
  Dl_info module{};
  if (dladdr(&anchor, &module) != 0 && module.dli_fname) {
    // Packaged runners keep the helper beside libmultimodal, which still finds it when /proc/self/exe names the
    // system linker (Termux's termux-exec starts programs as `linker64 PROGRAM`).
    const auto beside = std::filesystem::path(module.dli_fname).parent_path() / "kokoro-g2p";
    if (access(beside.c_str(), X_OK) == 0) return beside.string();
    const auto install = std::filesystem::path(module.dli_fname).parent_path().parent_path();
    const auto helper = install / "bin/kokoro-g2p";
    if (access(helper.c_str(), X_OK) == 0) return helper.string();
  }
  return adjacent.string();
#endif
}

namespace {

int64_t mono_ms() {
  return std::chrono::duration_cast<std::chrono::milliseconds>(
             std::chrono::steady_clock::now().time_since_epoch()).count();
}

#if defined(_WIN32)
using Pipe = const vc::win::Handle&;

bool transfer_all(Pipe fd, char* p, size_t n, int64_t deadline, bool write) {
  while (n > 0) {
    const auto remaining = deadline - mono_ms();
    if (remaining <= 0) return false;
    DWORD transferred = 0;
    if (vc::win::transfer(fd.get(), p, static_cast<DWORD>(std::min<size_t>(n, 65536)), write,
                          static_cast<DWORD>(remaining), &transferred) != ERROR_SUCCESS || !transferred)
      return false;
    p += transferred;
    n -= transferred;
  }
  return true;
}
bool write_all(Pipe fd, const char* p, size_t n) {
  return transfer_all(fd, const_cast<char*>(p), n, mono_ms() + 10000, true);
}
bool read_all(Pipe fd, char* p, size_t n, int64_t deadline) {
  return transfer_all(fd, p, n, deadline, false);
}
#else
using Pipe = int;

// Writes all bytes (EINTR-safe). A dead helper must not kill the server with SIGPIPE: the signal is blocked around
// the write (a pending one is consumed), so the failure surfaces as EPIPE.
bool write_all(int fd, const char* p, size_t n) {
  sigset_t block, old;
  sigemptyset(&block);
  sigaddset(&block, SIGPIPE);
  pthread_sigmask(SIG_BLOCK, &block, &old);
  bool ok = true;
  while (n > 0) {
    ssize_t w = ::write(fd, p, n);
    if (w < 0) {
      if (errno == EINTR) continue;
      ok = false;
      break;
    }
    p += w;
    n -= size_t(w);
  }
  if (!ok) {  // Consume a pending SIGPIPE before restoring the signal mask.
#if defined(__APPLE__)
    // Darwin lacks sigtimedwait. Use sigwait only when SIGPIPE is pending.
    if (errno == EPIPE && !sigismember(&old, SIGPIPE)) {
      sigset_t pending;
      if (sigpending(&pending) == 0 && sigismember(&pending, SIGPIPE) == 1) {
        int received;
        sigwait(&block, &received);
      }
    }
#else
    timespec zero{0, 0};
    sigtimedwait(&block, nullptr, &zero);
#endif
  }
  pthread_sigmask(SIG_SETMASK, &old, nullptr);
  return ok;
}

// Reads exactly n bytes before the deadline; false on EOF, error or timeout.
bool read_all(int fd, char* p, size_t n, int64_t deadline_ms) {
  while (n > 0) {
    const int64_t left = deadline_ms - mono_ms();
    if (left <= 0) return false;
    pollfd pf{fd, POLLIN, 0};
    const int r = ::poll(&pf, 1, int(left));
    if (r < 0) {
      if (errno == EINTR) continue;
      return false;
    }
    if (r == 0) return false;
    ssize_t got = ::read(fd, p, n);
    if (got < 0) {
      if (errno == EINTR || errno == EAGAIN) continue;
      return false;
    }
    if (got == 0) return false;
    p += got;
    n -= size_t(got);
  }
  return true;
}
#endif

bool read_frame(Pipe fd, std::string* out, int64_t deadline_ms) {
  unsigned char h[4];
  if (!read_all(fd, reinterpret_cast<char*>(h), 4, deadline_ms)) return false;
  const uint32_t n = uint32_t(h[0]) | uint32_t(h[1]) << 8 | uint32_t(h[2]) << 16 | uint32_t(h[3]) << 24;
  if (n > (64u << 20)) return false;
  out->assign(n, '\0');
  return read_all(fd, out->data(), n, deadline_ms);
}

bool write_frame(Pipe fd, const std::string& body) {
  const uint32_t n = uint32_t(body.size());
  std::string f(4, '\0');
  f[0] = char(n & 0xff);
  f[1] = char((n >> 8) & 0xff);
  f[2] = char((n >> 16) & 0xff);
  f[3] = char((n >> 24) & 0xff);
  f += body;
  return write_all(fd, f.data(), f.size());
}

}  // namespace

vc::Status G2PPool::start(const G2PHelperOptions& opt, std::unique_ptr<G2PPool>* out) {
  if (opt.argv.empty()) return vc::Status::Error(MM_ERR_INVALID_ARGUMENT, "g2p helper: empty command", "options_json");
  std::unique_ptr<G2PPool> pool(new G2PPool());
  pool->opt_ = opt;
  pool->procs_.resize(size_t(std::max(1, opt.instances)));
  // Spawn all first (they import in parallel), then wait for every ready frame.
  for (auto& p : pool->procs_) {
    vc::Status s = pool->spawn(&p);
    if (!s.ok()) return s;
  }
  const int64_t deadline = mono_ms() + opt.start_timeout_ms;
  for (auto& p : pool->procs_) {
    std::string ready;
    if (!read_frame(p.from_child, &ready, deadline))
      return vc::Status::Error(MM_ERR_INTERNAL, "g2p helper did not become ready (see its stderr)", "options_json");
    vc::json::Value v;
    std::string perr;
    if (!vc::json::parse(ready, &v, &perr) || !v.bool_or("ready", false))
      return vc::Status::Error(MM_ERR_INTERNAL, "g2p helper: bad ready frame: " + ready.substr(0, 200));
    if (const vc::json::Value* ver = v.get("versions")) pool->versions_ = vc::json::dump(*ver);
  }
  for (int i = 0; i < int(pool->procs_.size()); ++i) pool->idle_.push_back(i);
  *out = std::move(pool);
  return vc::Status::Ok();
}

vc::Status G2PPool::spawn(Proc* p) {
#if defined(_WIN32)
  vc::win::Child child;
  std::string error;
  if (!vc::win::spawn(opt_.argv, &child, &error, opt_.env))
    return vc::Status::Error(MM_ERR_INTERNAL, error, "options_json");
  p->pid = std::move(child.process);
  p->to_child = std::move(child.input);
  p->from_child = std::move(child.output);
  return vc::Status::Ok();
#elif defined(__ANDROID__) && __ANDROID_API__ < 28
  // Android below API 28 has no posix_spawn (bionic); the helper is a desktop/server component (a phone has no Python),
  // so the android-24 preset fails closed here instead of not compiling (kokoro-phone, KOKORO-PLUGIN-LAYOUT log).
  (void)p;
  return vc::Status::Error(MM_ERR_UNSUPPORTED, "g2p helper processes are not available on Android below API 28", "input");
#else
  int in_pipe[2], out_pipe[2];
  if (vc::pipe_cloexec(in_pipe) != 0) return vc::Status::Error(MM_ERR_INTERNAL, "g2p helper: pipe failed");
  if (vc::pipe_cloexec(out_pipe) != 0) {
    close(in_pipe[0]);
    close(in_pipe[1]);
    return vc::Status::Error(MM_ERR_INTERNAL, "g2p helper: pipe failed");
  }
  posix_spawn_file_actions_t fa;
  posix_spawn_file_actions_init(&fa);
  posix_spawn_file_actions_adddup2(&fa, in_pipe[0], 0);   // dup2 clears CLOEXEC on the target fd
  posix_spawn_file_actions_adddup2(&fa, out_pipe[1], 1);
  std::vector<char*> argv;
  for (auto& a : opt_.argv) argv.push_back(const_cast<char*>(a.c_str()));
  argv.push_back(nullptr);
  std::vector<std::string> envs;
  for (char** e = environ; e && *e; ++e) envs.emplace_back(*e);
  for (auto& e : opt_.env) envs.push_back(e);
  std::vector<char*> envp;
  for (auto& e : envs) envp.push_back(const_cast<char*>(e.c_str()));
  envp.push_back(nullptr);
  pid_t pid = -1;
  // posix_spawn (vfork + exec): safe in a process that already initialised the GPU runtime, unlike a plain fork.
  const int rc = vc::spawn_with_pipes(&pid, argv[0], &fa, argv.data(), envp.data(), true);
  posix_spawn_file_actions_destroy(&fa);
  close(in_pipe[0]);
  close(out_pipe[1]);
  if (rc != 0) {
    close(in_pipe[1]);
    close(out_pipe[0]);
    return vc::Status::Error(MM_ERR_INTERNAL, std::string("g2p helper: spawn failed: ") + std::strerror(rc), "options_json");
  }
  p->pid = pid;
  p->to_child = in_pipe[1];
  p->from_child = out_pipe[0];
  return vc::Status::Ok();
#endif
}

void G2PPool::kill_proc(Proc* p) {
#if defined(_WIN32)
  p->to_child.reset();
  p->from_child.reset();
  if (p->pid && WaitForSingleObject(p->pid.get(), 500) == WAIT_TIMEOUT) {
    TerminateProcess(p->pid.get(), 1);
    WaitForSingleObject(p->pid.get(), INFINITE);
  }
  p->pid.reset();
#else
  if (p->to_child >= 0) close(p->to_child);
  if (p->from_child >= 0) close(p->from_child);
  p->to_child = p->from_child = -1;
  if (p->pid > 0) {
    // Closed stdin ends the helper; give it a moment, then SIGKILL.
    for (int i = 0; i < 50; ++i) {
      if (waitpid(p->pid, nullptr, WNOHANG) == p->pid) {
        p->pid = -1;
        return;
      }
      usleep(10000);
    }
    ::kill(p->pid, SIGKILL);
    waitpid(p->pid, nullptr, 0);
  }
  p->pid = -1;
#endif
}

void G2PPool::stop() {
  {
    std::lock_guard<std::mutex> lk(mu_);
    stopping_ = true;
  }
  cv_.notify_all();
}

G2PPool::~G2PPool() {
  stop();
  for (auto& p : procs_) kill_proc(&p);
}

vc::Status G2PPool::call(Proc* p, const std::string& req, std::string* resp, int timeout_ms) {
  if (!write_frame(p->to_child, req)) return vc::Status::Error(MM_ERR_INTERNAL, "g2p helper: write failed");
  if (!read_frame(p->from_child, resp, mono_ms() + timeout_ms))
    return vc::Status::Error(MM_ERR_INTERNAL, "g2p helper: no response (timeout or exit)");
  return vc::Status::Ok();
}

vc::Status G2PPool::phonemize(const std::string& text, const std::string& lang, std::vector<std::string>* chunks) {
  int idx = -1;
  uint64_t id = 0;
  {
    std::unique_lock<std::mutex> lk(mu_);
    cv_.wait(lk, [&] { return stopping_ || !idle_.empty(); });
    if (stopping_) return vc::Status::Error(MM_ERR_CANCELLED, "g2p pool stopping");
    idx = idle_.back();
    idle_.pop_back();
    id = next_id_++;
    ++calls_;
  }
  Proc& p = procs_[size_t(idx)];
  const std::string req = "{\"id\":" + std::to_string(id) + ",\"lang\":" + vc::json::quote(lang) +
                          ",\"text\":" + vc::json::quote(text) + "}";
  std::string resp;
  vc::Status s = call(&p, req, &resp, opt_.call_timeout_ms + int(text.size()));
  vc::json::Value v;
  std::string perr;
  if (s.ok() && (!vc::json::parse(resp, &v, &perr) || uint64_t(v.number_or("id", -1)) != id))
    s = vc::Status::Error(MM_ERR_INTERNAL, "g2p helper: malformed or out-of-order response");
  if (!s.ok()) {  // the helper state is unknown: replace it
    kill_proc(&p);
    vc::Status rs = spawn(&p);
    std::string ready;
    if (rs.ok() && !read_frame(p.from_child, &ready, mono_ms() + opt_.start_timeout_ms)) kill_proc(&p);
    std::lock_guard<std::mutex> lk(mu_);
    ++respawns_;
#ifdef _WIN32
    if (p.pid) idle_.push_back(idx);
#else
    if (p.pid > 0) idle_.push_back(idx);
#endif
    cv_.notify_one();
    return s;
  }
  {
    std::lock_guard<std::mutex> lk(mu_);
    idle_.push_back(idx);
  }
  cv_.notify_one();
  if (const vc::json::Value* e = v.get("error"); e && e->is_string())
    return vc::Status::Error(MM_ERR_INVALID_INPUT, "front end: " + e->str, "input");
  chunks->clear();
  if (const vc::json::Value* c = v.get("chunks"); c && c->is_array())
    for (const auto& x : c->arr)
      if (x.is_string()) chunks->push_back(x.str);
  return vc::Status::Ok();
}

}  // namespace mm_kokoro

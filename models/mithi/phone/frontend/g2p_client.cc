// g2p_client.cc: starts multimodal-gpl-g2p (fork/exec, or CreateProcess on Windows) and exchanges length-prefixed
// JSON frames with it over pipes.
#include "g2p_client.h"

#if defined(_WIN32)
#include "vc/windows_process.h"
#else
#include <fcntl.h>
#include <signal.h>
#include <sys/wait.h>
#include <unistd.h>
#endif

#include <cerrno>
#include <cstdint>
#include <cstring>

#include "nlohmann/json.hpp"

namespace mfe {

#if defined(_WIN32)
struct G2PHelperProcess::Child {
  vc::win::Child process;
  ~Child() {
    if (!process.process) return;
    process.input.reset();  // end of input: the helper exits by itself
    if (WaitForSingleObject(process.process.get(), 1000) != WAIT_OBJECT_0) TerminateProcess(process.process.get(), 1);
  }
  bool transfer(void* p, size_t n, bool out) {
    char* c = static_cast<char*>(p);
    const HANDLE pipe = out ? process.input.get() : process.output.get();
    while (n) {
      DWORD k = 0;
      if (vc::win::transfer(pipe, c, static_cast<DWORD>(n), out, INFINITE, &k) != ERROR_SUCCESS || !k) return false;
      c += k;
      n -= k;
    }
    return true;
  }
};

bool G2PHelperProcess::start(std::string* err) {
  std::vector<std::string> args = {exe_, "--data", data_, "--voice", voice_};
  if (keep_flags_) args.push_back("--keep-flags");
  auto child = std::make_unique<Child>();
  if (!vc::win::spawn(args, &child->process, err)) return false;
  child_ = std::move(child);
  return true;
}
#else
struct G2PHelperProcess::Child {
  pid_t pid = -1;
  int to = -1, from = -1;
  ~Child() {
    if (to >= 0) close(to);
    if (from >= 0) close(from);
    if (pid > 0) {
      int st = 0;
      if (waitpid(pid, &st, WNOHANG) == 0) {
        kill(pid, SIGTERM);
        waitpid(pid, &st, 0);
      }
    }
  }
  bool transfer(void* p, size_t n, bool out) {
    char* c = static_cast<char*>(p);
    while (n) {
      ssize_t k = out ? write(to, c, n) : read(from, c, n);
      if (k < 0 && errno == EINTR) continue;
      if (k <= 0) return false;
      c += k;
      n -= static_cast<size_t>(k);
    }
    return true;
  }
};

bool G2PHelperProcess::start(std::string* err) {
  int in_pipe[2], out_pipe[2];
  if (pipe(in_pipe) != 0 || pipe(out_pipe) != 0) {
    *err = std::string("pipe: ") + std::strerror(errno);
    return false;
  }
  pid_t pid = fork();
  if (pid < 0) {
    *err = std::string("fork: ") + std::strerror(errno);
    return false;
  }
  if (pid == 0) {  // child: only async-signal-safe calls until exec
    dup2(in_pipe[0], 0);
    dup2(out_pipe[1], 1);
    close(in_pipe[0]); close(in_pipe[1]); close(out_pipe[0]); close(out_pipe[1]);
    const char* argv[] = {exe_.c_str(), "--data", data_.c_str(), "--voice", voice_.c_str(),
                          keep_flags_ ? "--keep-flags" : nullptr, nullptr};
    execv(exe_.c_str(), const_cast<char* const*>(argv));
    _exit(127);
  }
  close(in_pipe[0]);
  close(out_pipe[1]);
  fcntl(in_pipe[1], F_SETFD, FD_CLOEXEC);
  fcntl(out_pipe[0], F_SETFD, FD_CLOEXEC);
  child_ = std::make_unique<Child>();
  child_->pid = pid;
  child_->to = in_pipe[1];
  child_->from = out_pipe[0];
  return true;
}
#endif

G2PHelperProcess::G2PHelperProcess(std::string exe, std::string data, std::string voice, bool keep_flags)
    : exe_(std::move(exe)), data_(std::move(data)), voice_(std::move(voice)), keep_flags_(keep_flags) {}

G2PHelperProcess::~G2PHelperProcess() = default;

bool G2PHelperProcess::phonemize(const std::string& text, std::vector<std::string>* lines, std::string* err) {
  std::lock_guard<std::mutex> lk(mu_);
  for (int attempt = 0; attempt < 2; ++attempt) {
    if (!child_ && !start(err)) return false;
    nlohmann::json req = {{"id", next_id_++}, {"text", text}};
    std::string s = req.dump(-1, ' ', false, nlohmann::json::error_handler_t::replace);
    uint32_t n = static_cast<uint32_t>(s.size());
    unsigned char h[4] = {static_cast<unsigned char>(n), static_cast<unsigned char>(n >> 8),
                          static_cast<unsigned char>(n >> 16), static_cast<unsigned char>(n >> 24)};
    if (!child_->transfer(h, 4, true) || !child_->transfer(s.data(), s.size(), true) || !child_->transfer(h, 4, false)) {
      child_.reset();  // helper died: restart once (fresh espeak state, like a new reference process)
      *err = "g2p helper transport failed (voice " + voice_ + ")";
      continue;
    }
    uint32_t m = h[0] | (h[1] << 8) | (h[2] << 16) | (static_cast<uint32_t>(h[3]) << 24);
    std::string r(m, '\0');
    if (m && !child_->transfer(r.data(), m, false)) {
      child_.reset();
      *err = "g2p helper short read";
      continue;
    }
    auto j = nlohmann::json::parse(r, nullptr, false);
    if (j.is_discarded() || !j.contains("lines")) {
      *err = "g2p helper bad response";
      return false;
    }
    if (!j["error"].is_null()) {
      *err = j["error"].get<std::string>();
      return false;
    }
    lines->clear();
    for (auto& l : j["lines"]) lines->push_back(l.get<std::string>());
    return true;
  }
  return false;
}

G2PHelperProcess* G2PHelpers::get(const std::string& voice, bool keep_flags) {
  std::lock_guard<std::mutex> lk(mu_);
  auto& p = procs_[voice + (keep_flags ? "+keep" : "")];
  if (!p) p = std::make_unique<G2PHelperProcess>(exe_, data_, voice, keep_flags);
  return p.get();
}

}  // namespace mfe

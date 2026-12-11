// g2p_client.cc: fork/exec of multimodal-gpl-g2p and length-prefixed JSON frames over pipes.
#include "g2p_client.h"

#include <fcntl.h>
#include <signal.h>
#include <sys/wait.h>
#include <unistd.h>

#include <cerrno>
#include <cstring>

#include "nlohmann/json.hpp"

namespace mfe {

G2PHelperProcess::G2PHelperProcess(std::string exe, std::string data, std::string voice, bool keep_flags)
    : exe_(std::move(exe)), data_(std::move(data)), voice_(std::move(voice)), keep_flags_(keep_flags) {}

G2PHelperProcess::~G2PHelperProcess() { stop(); }

void G2PHelperProcess::stop() {
  if (to_ >= 0) close(to_);
  if (from_ >= 0) close(from_);
  to_ = from_ = -1;
  if (pid_ > 0) {
    int st = 0;
    if (waitpid(pid_, &st, WNOHANG) == 0) {
      kill(pid_, SIGTERM);
      waitpid(pid_, &st, 0);
    }
  }
  pid_ = -1;
}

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
  pid_ = pid;
  to_ = in_pipe[1];
  from_ = out_pipe[0];
  return true;
}

static bool write_all(int fd, const void* p, size_t n) {
  const char* c = static_cast<const char*>(p);
  while (n) {
    ssize_t k = write(fd, c, n);
    if (k < 0 && errno == EINTR) continue;
    if (k <= 0) return false;
    c += k;
    n -= static_cast<size_t>(k);
  }
  return true;
}
static bool read_all(int fd, void* p, size_t n) {
  char* c = static_cast<char*>(p);
  while (n) {
    ssize_t k = read(fd, c, n);
    if (k < 0 && errno == EINTR) continue;
    if (k <= 0) return false;
    c += k;
    n -= static_cast<size_t>(k);
  }
  return true;
}

bool G2PHelperProcess::phonemize(const std::string& text, std::vector<std::string>* lines, std::string* err) {
  std::lock_guard<std::mutex> lk(mu_);
  for (int attempt = 0; attempt < 2; ++attempt) {
    if (pid_ < 0 && !start(err)) return false;
    nlohmann::json req = {{"id", next_id_++}, {"text", text}};
    std::string s = req.dump(-1, ' ', false, nlohmann::json::error_handler_t::replace);
    uint32_t n = static_cast<uint32_t>(s.size());
    unsigned char h[4] = {static_cast<unsigned char>(n), static_cast<unsigned char>(n >> 8),
                          static_cast<unsigned char>(n >> 16), static_cast<unsigned char>(n >> 24)};
    if (!write_all(to_, h, 4) || !write_all(to_, s.data(), s.size()) || !read_all(from_, h, 4)) {
      stop();  // helper died: restart once (fresh espeak state, like a new reference process)
      *err = "g2p helper transport failed (voice " + voice_ + ")";
      continue;
    }
    uint32_t m = h[0] | (h[1] << 8) | (h[2] << 16) | (static_cast<uint32_t>(h[3]) << 24);
    std::string r(m, '\0');
    if (m && !read_all(from_, &r[0], m)) {
      stop();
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

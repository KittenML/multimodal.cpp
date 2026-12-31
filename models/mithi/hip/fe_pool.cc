#include "fe_pool.h"

#include <fcntl.h>
#include <poll.h>
#include <signal.h>
#include <spawn.h>
#include <sys/wait.h>
#include <time.h>
#include <unistd.h>

#include <algorithm>
#include <cerrno>
#include <cstring>

#include <nlohmann/json.hpp>

extern char** environ;

namespace mithi_hip {

namespace {

using json = nlohmann::json;

int64_t mono_ms() {
  timespec ts;
  clock_gettime(CLOCK_MONOTONIC, &ts);
  return int64_t(ts.tv_sec) * 1000 + ts.tv_nsec / 1000000;
}

// EINTR-safe; SIGPIPE blocked around the write so a dead helper surfaces as EPIPE, not a process kill.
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
  if (!ok) {
    timespec zero{0, 0};
    sigtimedwait(&block, nullptr, &zero);
  }
  pthread_sigmask(SIG_SETMASK, &old, nullptr);
  return ok;
}

// JSON-lines transport (models/mithi/frontend/mithi_fe_helper.py, the shared Mithi helper protocol): one UTF-8 JSON
// object per line each way. `buf` keeps bytes read past the current line.
bool read_line(int fd, std::string* buf, std::string* out, int64_t deadline_ms) {
  for (;;) {
    const size_t nl = buf->find('\n');
    if (nl != std::string::npos) {
      out->assign(*buf, 0, nl);
      buf->erase(0, nl + 1);
      return true;
    }
    if (buf->size() > (64u << 20)) return false;
    char tmp[65536];
    const int64_t left = deadline_ms - mono_ms();
    if (left <= 0) return false;
    pollfd pf{fd, POLLIN, 0};
    const int r = ::poll(&pf, 1, int(left));
    if (r < 0) {
      if (errno == EINTR) continue;
      return false;
    }
    if (r == 0) return false;
    ssize_t got = ::read(fd, tmp, sizeof tmp);
    if (got < 0) {
      if (errno == EINTR || errno == EAGAIN) continue;
      return false;
    }
    if (got == 0) return false;
    buf->append(tmp, size_t(got));
  }
}

bool write_line(int fd, const std::string& body) {
  std::string f = body;
  f += '\n';
  return write_all(fd, f.data(), f.size());
}

}  // namespace

vc::Status FEPool::start(const FEOptions& opt, std::unique_ptr<FEPool>* out) {
  if (opt.argv.empty()) return vc::Status::Error(MM_ERR_INVALID_ARGUMENT, "mithi front end: empty helper command", "options_json");
  std::unique_ptr<FEPool> pool(new FEPool());
  pool->opt_ = opt;
  pool->procs_.resize(size_t(std::max(1, opt.instances)));
  for (auto& p : pool->procs_) {
    vc::Status s = pool->spawn(&p);
    if (!s.ok()) return s;
  }
  const int64_t deadline = mono_ms() + opt.start_timeout_ms;
  for (auto& p : pool->procs_) {
    std::string ready;
    if (!read_line(p.from_child, &p.buf, &ready, deadline))
      return vc::Status::Error(MM_ERR_INTERNAL, "mithi front-end helper did not become ready (see its stderr)", "options_json");
    json v = json::parse(ready, nullptr, false);
    if (v.is_discarded() || !v.value("ready", false))
      return vc::Status::Error(MM_ERR_INTERNAL, "mithi front-end helper: bad ready frame: " + ready.substr(0, 200));
  }
  for (int i = 0; i < int(pool->procs_.size()); ++i) pool->idle_.push_back(i);
  *out = std::move(pool);
  return vc::Status::Ok();
}

vc::Status FEPool::spawn(Proc* p) {
  int in_pipe[2], out_pipe[2];
  if (pipe2(in_pipe, O_CLOEXEC) != 0) return vc::Status::Error(MM_ERR_INTERNAL, "mithi front end: pipe failed");
  if (pipe2(out_pipe, O_CLOEXEC) != 0) {
    close(in_pipe[0]);
    close(in_pipe[1]);
    return vc::Status::Error(MM_ERR_INTERNAL, "mithi front end: pipe failed");
  }
  posix_spawn_file_actions_t fa;
  posix_spawn_file_actions_init(&fa);
  posix_spawn_file_actions_adddup2(&fa, in_pipe[0], 0);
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
  // posix_spawn (vfork + exec): safe after the GPU runtime is initialised, unlike fork.
  const int rc = posix_spawnp(&pid, argv[0], &fa, nullptr, argv.data(), envp.data());
  posix_spawn_file_actions_destroy(&fa);
  close(in_pipe[0]);
  close(out_pipe[1]);
  if (rc != 0) {
    close(in_pipe[1]);
    close(out_pipe[0]);
    return vc::Status::Error(MM_ERR_INTERNAL, std::string("mithi front end: spawn failed: ") + std::strerror(rc), "options_json");
  }
  p->pid = pid;
  p->to_child = in_pipe[1];
  p->from_child = out_pipe[0];
  p->buf.clear();
  return vc::Status::Ok();
}

void FEPool::kill_proc(Proc* p) {
  if (p->to_child >= 0) close(p->to_child);
  if (p->from_child >= 0) close(p->from_child);
  p->to_child = p->from_child = -1;
  if (p->pid > 0) {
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
}

void FEPool::stop() {
  {
    std::lock_guard<std::mutex> lk(mu_);
    stopping_ = true;
  }
  cv_.notify_all();
}

FEPool::~FEPool() {
  stop();
  for (auto& p : procs_) kill_proc(&p);
}

vc::Status FEPool::pieces(const std::string& text, const std::string& lang, std::vector<Piece>* out) {
  int idx = -1;
  uint64_t id = 0;
  {
    std::unique_lock<std::mutex> lk(mu_);
    cv_.wait(lk, [&] { return stopping_ || !idle_.empty(); });
    if (stopping_) return vc::Status::Error(MM_ERR_CANCELLED, "front-end pool stopping");
    idx = idle_.back();
    idle_.pop_back();
    id = next_id_++;
    ++calls_;
  }
  Proc& p = procs_[size_t(idx)];
  json req = {{"id", id}, {"text", text}, {"lang", lang}, {"max_phonemes", opt_.max_phonemes}};
  std::string resp;
  vc::Status s = vc::Status::Ok();
  if (!write_line(p.to_child, req.dump())) s = vc::Status::Error(MM_ERR_INTERNAL, "mithi front end: write failed");
  else if (!read_line(p.from_child, &p.buf, &resp, mono_ms() + opt_.call_timeout_ms + int64_t(text.size())))
    s = vc::Status::Error(MM_ERR_INTERNAL, "mithi front end: no response (timeout or exit)");
  json v;
  if (s.ok()) {
    v = json::parse(resp, nullptr, false);
    if (v.is_discarded() || v.value("id", uint64_t(0)) != id)
      s = vc::Status::Error(MM_ERR_INTERNAL, "mithi front end: malformed or out-of-order response");
  }
  if (!s.ok()) {
    kill_proc(&p);
    vc::Status rs = spawn(&p);
    std::string ready;
    if (rs.ok() && !read_line(p.from_child, &p.buf, &ready, mono_ms() + opt_.start_timeout_ms)) kill_proc(&p);
    std::lock_guard<std::mutex> lk(mu_);
    ++respawns_;
    if (p.pid > 0) idle_.push_back(idx);
    cv_.notify_one();
    return s;
  }
  {
    std::lock_guard<std::mutex> lk(mu_);
    idle_.push_back(idx);
  }
  cv_.notify_one();
  if (v.contains("error") && v["error"].is_string())
    return vc::Status::Error(MM_ERR_INVALID_INPUT, "front end: " + v["error"].get<std::string>(), "input");
  out->clear();
  try {
    for (const auto& x : v.at("pieces")) {  // fields of the shared helper (mithi_fe_helper.py docstring)
      Piece pc;
      pc.ids = x.at("ids").get<std::vector<int>>();
      pc.nps = x.at("n_ps").get<int>();
      pc.tok_word = x.at("tok_word").get<std::vector<int>>();
      pc.words_ok = x.at("has_words").get<int>() != 0;
      if (pc.words_ok) {
        pc.bert_ids = x.at("sp_ids").get<std::vector<int>>();
        pc.bert_owner = x.at("sp_owner").get<std::vector<int>>();
        pc.n_words = x.at("n_words").get<int>();
      }
      out->push_back(std::move(pc));
    }
  } catch (const std::exception& e) {
    return vc::Status::Error(MM_ERR_INTERNAL, std::string("mithi front end: bad pieces: ") + e.what());
  }
  return vc::Status::Ok();
}

}  // namespace mithi_hip

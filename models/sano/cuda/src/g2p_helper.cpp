// SPDX-License-Identifier: GPL-3.0-only (Multimodal.cpp GPL build; Sano plugin)
#include "g2p_helper.h"

#include "frontend.h"

#include <fcntl.h>
#include <signal.h>
#include <spawn.h>
#include <sys/wait.h>
#include <unistd.h>

#include <cerrno>
#include <cstring>
#include <stdexcept>

extern char ** environ;

namespace sano {

namespace {
bool write_all(int fd, const void * p, size_t n) {
    auto * c = static_cast<const char *>(p);
    while (n) {
        const ssize_t w = ::write(fd, c, n);
        if (w < 0 && errno == EINTR) continue;
        if (w <= 0) return false;
        c += w;
        n -= static_cast<size_t>(w);
    }
    return true;
}
bool read_all(int fd, void * p, size_t n) {
    auto * c = static_cast<char *>(p);
    while (n) {
        const ssize_t r = ::read(fd, c, n);
        if (r < 0 && errno == EINTR) continue;
        if (r <= 0) return false;
        c += r;
        n -= static_cast<size_t>(r);
    }
    return true;
}
}  // namespace

G2PPool::G2PPool(const std::string & helper, const std::vector<std::string> & args, int n)
    : helper_(helper), args_(args), procs_(static_cast<size_t>(n)) {
    if (n < 1) throw std::invalid_argument("g2p pool needs >= 1 helper");
    ::signal(SIGPIPE, SIG_IGN);
    for (auto & p : procs_) spawn(p);
    for (auto & p : procs_) (void)encode("Warm up.", nullptr, false);  // every helper loaded and answering
}

void G2PPool::spawn(Proc & p) const {
    int to[2], from[2];
    if (::pipe2(to, O_CLOEXEC) != 0 || ::pipe2(from, O_CLOEXEC) != 0) throw std::runtime_error("g2p: pipe failed");
    posix_spawn_file_actions_t fa;
    posix_spawn_file_actions_init(&fa);
    posix_spawn_file_actions_adddup2(&fa, to[0], 0);
    posix_spawn_file_actions_adddup2(&fa, from[1], 1);
    std::vector<char *> argv;
    argv.push_back(const_cast<char *>(helper_.c_str()));
    for (auto & a : args_) argv.push_back(const_cast<char *>(a.c_str()));
    argv.push_back(nullptr);
    int pid = -1;
    const int rc = posix_spawn(&pid, helper_.c_str(), &fa, nullptr, argv.data(), environ);
    posix_spawn_file_actions_destroy(&fa);
    ::close(to[0]);
    ::close(from[1]);
    if (rc != 0) {
        ::close(to[1]);
        ::close(from[0]);
        throw std::runtime_error("g2p: cannot spawn " + helper_ + ": " + std::strerror(rc));
    }
    p.pid = pid;
    p.in = to[1];
    p.out = from[0];
    p.busy = false;
    p.dead = false;
}

G2PPool::~G2PPool() {
    for (auto & p : procs_) {
        if (p.in >= 0) ::close(p.in);
        if (p.out >= 0) ::close(p.out);
        if (p.pid > 0) {
            ::kill(p.pid, SIGTERM);
            ::waitpid(p.pid, nullptr, 0);
        }
    }
}

std::vector<int32_t> G2PPool::encode(const std::string & text, std::string * dropped, bool enforce_limit) const {
    // G2P is idempotent: a request whose helper died (crash, OOM kill) is retried once on a respawned helper.
    try {
        return encode_once(text, enforce_limit);
    } catch (const HelperDied &) {
        return encode_once(text, enforce_limit);
    }
    (void)dropped;
}

std::vector<int32_t> G2PPool::encode_once(const std::string & text, bool enforce_limit) const {
    Proc * p = nullptr;
    {
        std::unique_lock<std::mutex> lk(mu_);
        cv_.wait(lk, [&] {
            for (auto & q : procs_)
                if (!q.busy) return true;
            return false;
        });
        for (auto & q : procs_)
            if (!q.busy) { p = &q; break; }
        p->busy = true;
        if (p->dead) {  // restart a helper that died (crash, kill): the request is retried on the new one
            if (p->in >= 0) ::close(p->in);
            if (p->out >= 0) ::close(p->out);
            if (p->pid > 0) ::waitpid(p->pid, nullptr, WNOHANG);
            try { spawn(*p); } catch (...) { p->busy = false; cv_.notify_one(); throw; }
        }
    }
    auto release = [&](bool dead) {
        std::lock_guard<std::mutex> lk(mu_);
        p->busy = false;
        p->dead = dead;
        cv_.notify_one();
    };
    const uint32_t len = static_cast<uint32_t>(text.size());
    const uint8_t flags = enforce_limit ? 1 : 0;
    int32_t status = 0;
    uint32_t n = 0;
    if (!write_all(p->in, &len, 4) || !write_all(p->in, &flags, 1) || !write_all(p->in, text.data(), len) ||
        !read_all(p->out, &status, 4) || !read_all(p->out, &n, 4)) {
        release(true);
        throw HelperDied("g2p helper died");
    }
    if (status == 0) {
        std::vector<int32_t> ids(n);
        if (n && !read_all(p->out, ids.data(), static_cast<size_t>(n) * 4)) { release(true); throw HelperDied("g2p helper died"); }
        release(false);
        return ids;
    }
    std::string msg(n, '\0');
    if (n && !read_all(p->out, msg.data(), n)) { release(true); throw HelperDied("g2p helper died"); }
    release(false);
    if (status == 1) throw TooLong(msg);
    throw std::runtime_error(msg);
}

}  // namespace sano

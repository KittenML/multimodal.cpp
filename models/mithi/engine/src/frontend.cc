// frontend.cc - see frontend.h. The helpers are separate processes (GPL espeak-ng and the publisher's Python front end
// never load into the engine process); a dead or hung helper is killed and respawned, the request gets an error.
#include "frontend.h"

#if !defined(_WIN32)
#include "vc/posix_process.h"

#include <fcntl.h>
#include <poll.h>
#if defined(__linux__)
#include <sched.h>
#endif
#include <signal.h>
#include <spawn.h>
#include <sys/wait.h>
#include <unistd.h>
#endif

#include <chrono>
#include <cstring>

#include <nlohmann/json.hpp>

#if !defined(_WIN32)
extern char** environ;
#endif

namespace mithi {

FrontEndPool::FrontEndPool(std::string python, std::string script, std::string assets, int n, std::vector<int> cpus)
    : python_(std::move(python)), script_(std::move(script)), assets_(std::move(assets)), cpus_(std::move(cpus)) {
    helpers_.resize(std::max(1, n));
}

FrontEndPool::~FrontEndPool() { stop(); }

bool FrontEndPool::spawn(Helper& h, std::string* err) { return launch(h, err) && await_ready(h, err); }

bool FrontEndPool::launch(Helper& h, std::string* err) {
    const std::vector<std::string> overrides = {
        "OMP_NUM_THREADS=1", "OPENBLAS_NUM_THREADS=1", "MKL_NUM_THREADS=1", "BLIS_NUM_THREADS=1",
        "PYTHONNOUSERSITE=1", "PYTHONDONTWRITEBYTECODE=1", "HF_HUB_OFFLINE=1", "TOKENIZERS_PARALLELISM=false"};
    // Without -X utf8, Python on Windows reads the pipe in the ANSI code page and garbles non-English text.
    std::vector<std::string> args_s = {python_, "-I", "-X", "utf8", script_, "--assets", assets_};
#if defined(_WIN32)
    vc::win::Child child;
    if (!vc::win::spawn(args_s, &child, err, overrides)) return false;
    h.child = std::move(child);
#else
    int pin[2], pout[2];
    if (vc::pipe_cloexec(pin) != 0) { *err = "pipe failed"; return false; }
    if (vc::pipe_cloexec(pout) != 0) {
        close(pin[0]);
        close(pin[1]);
        *err = "pipe failed";
        return false;
    }
    posix_spawn_file_actions_t fa;
    posix_spawn_file_actions_init(&fa);
    posix_spawn_file_actions_adddup2(&fa, pin[0], 0);
    posix_spawn_file_actions_adddup2(&fa, pout[1], 1);
    posix_spawnattr_t at;
    posix_spawnattr_init(&at);
    sigset_t def;
    sigemptyset(&def);
    sigaddset(&def, SIGPIPE);
    posix_spawnattr_setsigdefault(&at, &def);
    short spawn_flags = POSIX_SPAWN_SETSIGDEF;
#if defined(__APPLE__)
    // Other helpers may be marking newly opened pipes close-on-exec at the same time.
    spawn_flags |= POSIX_SPAWN_CLOEXEC_DEFAULT;
    const int stderr_flags = fcntl(STDERR_FILENO, F_GETFD);
    if (stderr_flags != -1 && !(stderr_flags & FD_CLOEXEC))
        posix_spawn_file_actions_addinherit_np(&fa, STDERR_FILENO);
#endif
    posix_spawnattr_setflags(&at, spawn_flags);
    std::vector<std::string> env_s;
    for (char** e = environ; *e; ++e) {
        const std::string s(*e);
        if (s.rfind("OMP_", 0) == 0 || s.rfind("GOMP_", 0) == 0) continue;
        env_s.push_back(s);
    }
    env_s.insert(env_s.end(), overrides.begin(), overrides.end());
    std::vector<char*> envp;
    for (auto& s : env_s) envp.push_back(s.data());
    envp.push_back(nullptr);
    std::vector<char*> argv;
    for (auto& s : args_s) argv.push_back(s.data());
    argv.push_back(nullptr);
    pid_t pid;
    const int rc = posix_spawnp(&pid, python_.c_str(), &fa, &at, argv.data(), envp.data());
    posix_spawn_file_actions_destroy(&fa);
    posix_spawnattr_destroy(&at);
    close(pin[0]);
    close(pout[1]);
    if (rc != 0) {
        close(pin[1]);
        close(pout[0]);
        *err = std::string("cannot start the front-end helper: ") + std::strerror(rc);
        return false;
    }
#if defined(__linux__)
    if (!cpus_.empty()) {
        cpu_set_t set;
        CPU_ZERO(&set);
        for (int c : cpus_) CPU_SET(c, &set);
        sched_setaffinity(pid, sizeof(set), &set);
    }
#endif
    h.pid = pid;
    h.in = pin[1];
    h.out = pout[0];
#endif
    h.buf.clear();
    return true;
}

bool FrontEndPool::await_ready(Helper& h, std::string* err) {
    std::string line;
    if (!read_line(h, &line, 300000)) {
        kill_helper(h);
        *err = "front-end helper did not become ready";
        return false;
    }
    try {
        if (!nlohmann::json::parse(line).value("ready", false)) throw std::runtime_error("not ready");
    } catch (...) {
        kill_helper(h);
        *err = "front-end helper sent a bad ready line";
        return false;
    }
    return true;
}

void FrontEndPool::kill_helper(Helper& h) {
#if defined(_WIN32)
    h.child.input.reset();
    h.child.output.reset();
    if (h.child.process) {
        TerminateProcess(h.child.process.get(), 1);
        WaitForSingleObject(h.child.process.get(), 5000);
        h.child.process.reset();
    }
#else
    if (h.in >= 0) close(h.in);
    if (h.out >= 0) close(h.out);
    if (h.pid > 0) {
        kill(h.pid, SIGKILL);
        waitpid(h.pid, nullptr, 0);
    }
    h.pid = -1;
    h.in = h.out = -1;
#endif
    h.buf.clear();
}

bool FrontEndPool::read_line(Helper& h, std::string* line, int timeout_ms) {
    const auto deadline = std::chrono::steady_clock::now() + std::chrono::milliseconds(timeout_ms);
    for (;;) {
        const size_t nl = h.buf.find('\n');
        if (nl != std::string::npos) {
            *line = h.buf.substr(0, nl);
            h.buf.erase(0, nl + 1);
            return true;
        }
        const int left = (int)std::chrono::duration_cast<std::chrono::milliseconds>(deadline - std::chrono::steady_clock::now()).count();
        if (left <= 0) return false;
        char tmp[65536];
#if defined(_WIN32)
        DWORD n = 0;
        if (vc::win::transfer(h.child.output.get(), tmp, sizeof(tmp), false, static_cast<DWORD>(left), &n) != ERROR_SUCCESS)
            return false;
#else
        pollfd p{h.out, POLLIN, 0};
        const int r = poll(&p, 1, left);
        if (r < 0 && errno == EINTR) continue;
        if (r <= 0) return false;
        const ssize_t n = read(h.out, tmp, sizeof(tmp));
#endif
        if (n <= 0) return false;
        h.buf.append(tmp, (size_t)n);
    }
}

bool FrontEndPool::start(std::string* err) {
    // Every helper is launched before any is waited for: each spends seconds importing Python on its own.
    for (auto& h : helpers_)
        if (!launch(h, err)) return false;
    for (auto& h : helpers_)
        if (!await_ready(h, err)) return false;
    return true;
}

bool FrontEndPool::run(const std::string& text, const std::string& lang, int max_phonemes, std::vector<Piece>* out,
                       std::string* err, bool* user_error) {
    *user_error = false;
    Helper* h = nullptr;
    long id;
    {
        std::unique_lock<std::mutex> lk(mu_);
        cv_.wait(lk, [&] {
            if (stopped_) return true;
            for (auto& x : helpers_) if (!x.busy) return true;
            return false;
        });
        if (stopped_) { *err = "shutting down"; return false; }
        for (auto& x : helpers_) if (!x.busy) { h = &x; break; }
        h->busy = true;
        id = next_id_++;
    }
    auto release = [&] {
        std::lock_guard<std::mutex> lk(mu_);
        h->busy = false;
        cv_.notify_one();
    };
    bool ok = false;
    std::string line;
    if (h->running()) {
        const std::string req = nlohmann::json{{"id", id}, {"text", text}, {"lang", lang}, {"max_phonemes", max_phonemes}}.dump() + "\n";
        size_t off = 0;
        ok = true;
        while (off < req.size()) {
#if defined(_WIN32)
            DWORD n = 0;
            const auto chunk = static_cast<DWORD>(std::min<size_t>(req.size() - off, 65536));
            if (vc::win::transfer(h->child.input.get(), const_cast<char*>(req.data() + off), chunk, true, 120000, &n) != ERROR_SUCCESS) {
                ok = false;
                break;
            }
#else
            const ssize_t n = write(h->in, req.data() + off, req.size() - off);
            if (n < 0 && errno == EINTR) continue;
#endif
            if (n <= 0) { ok = false; break; }
            off += (size_t)n;
        }
        // the limit grows with the text: a long text takes longer on a busy computer (1 ms for each byte)
        ok = ok && read_line(*h, &line, 120000 + int(text.size()));
    }
    if (!ok) {   // dead or hung helper: replace it
        kill_helper(*h);
        std::string e2;
        ++restarts_;
        spawn(*h, &e2);
        release();
        *err = "front-end helper failed";
        return false;
    }
    release();
    try {
        auto j = nlohmann::json::parse(line);
        if (j.contains("error")) {
            *err = j["error"].get<std::string>();
            *user_error = true;
            return false;
        }
        if (j.value("id", -1L) != id) { *err = "front-end helper reply out of order"; return false; }
        out->clear();
        for (const auto& p : j.at("pieces")) {
            Piece x;
            x.ids = p.at("ids").get<std::vector<int>>();
            x.tok_word = p.at("tok_word").get<std::vector<int>>();
            x.sp_ids = p.at("sp_ids").get<std::vector<int>>();
            x.sp_owner = p.at("sp_owner").get<std::vector<int>>();
            x.has_words = p.at("has_words").get<int>();
            x.n_words = p.at("n_words").get<int>();
            x.n_ps = p.at("n_ps").get<int>();
            out->push_back(std::move(x));
        }
        return true;
    } catch (const std::exception& e) {
        *err = std::string("bad front-end reply: ") + e.what();
        return false;
    }
}

void FrontEndPool::stop() {
    {
        std::lock_guard<std::mutex> lk(mu_);
        if (stopped_) return;
        stopped_ = true;
        cv_.notify_all();
    }
    for (auto& h : helpers_) kill_helper(h);
}

}  // namespace mithi

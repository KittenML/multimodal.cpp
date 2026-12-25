// frontend.h - pool of out-of-process text front-end helpers (frontend/mithi_fe_helper.py), JSON lines over pipes.
#pragma once

#if defined(_WIN32)
#include "vc/windows_process.h"
#else
#include <sys/types.h>
#endif

#include <condition_variable>
#include <mutex>
#include <string>
#include <vector>

#include "model.h"

namespace mithi {

class FrontEndPool {
 public:
    FrontEndPool(std::string python, std::string script, std::string assets, int n, std::vector<int> cpus);
    ~FrontEndPool();
    bool start(std::string* err);   // spawns the helpers and waits for {"ready":true}
    // text -> pieces; false + err on a helper error (bad text) or a dead helper (respawned)
    bool run(const std::string& text, const std::string& lang, int max_phonemes, std::vector<Piece>* out, std::string* err,
             bool* user_error);
    void stop();
    int size() const { return (int)helpers_.size(); }
    long restarts() const { return restarts_; }

 private:
    struct Helper {
#if defined(_WIN32)
        vc::win::Child child;
        bool running() const { return bool(child.process); }
#else
        pid_t pid = -1;
        int in = -1, out = -1;
        bool running() const { return pid > 0; }
#endif
        std::string buf;
        bool busy = false;
    };
    bool spawn(Helper& h, std::string* err);        // launch + await_ready
    bool launch(Helper& h, std::string* err);       // starts the process
    bool await_ready(Helper& h, std::string* err);  // waits for its {"ready":true}
    void kill_helper(Helper& h);
    bool read_line(Helper& h, std::string* line, int timeout_ms);
    std::string python_, script_, assets_;
    std::vector<int> cpus_;
    std::vector<Helper> helpers_;
    std::mutex mu_;
    std::condition_variable cv_;
    long next_id_ = 1, restarts_ = 0;
    bool stopped_ = false;
};

}  // namespace mithi

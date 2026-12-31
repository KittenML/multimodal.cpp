// Out-of-process G2P helper pool for the kokoro plugin (implementation frame protocol, vc/frontend.h G2PHelperSpec):
// N helper processes, each spoken to over its stdin/stdout with 4-byte little-endian length + JSON frames. One call
// borrows one idle helper (no process-wide mutex around the G2P itself), so N calls run in parallel.
// The helper is GPL-isolated (misaki -> eSpeak-ng); this library links none of it.
#pragma once

#if defined(_WIN32)
#include "vc/windows_process.h"
#else
#include <sys/types.h>
#endif

#include <condition_variable>
#include <cstdint>
#include <memory>
#include <mutex>
#include <string>
#include <vector>

#include "vc/status.h"

namespace mm_kokoro {

// Kokoro language codes the C++ helper (kokoro-g2p) serves: a en-us, b en-gb, e es, f fr, h hi, i it, j ja, p pt-br, z zh.
constexpr const char* kAllLangs = "a,b,e,f,h,i,j,p,z";
// Resolve the C++ helper next to the executable or under the library's install prefix.
std::string g2p_helper_path();

struct G2PHelperOptions {
  std::vector<std::string> argv;  // executable + arguments (argv[0] is resolved with PATH)
  std::vector<std::string> env;   // extra "K=V" entries appended to the inherited environment
  int instances = 4;
  int start_timeout_ms = 180000;  // import + warm-up of the Python front end
  int call_timeout_ms = 10000;    // and 1 ms more for each byte of text: a long text on a busy computer takes longer
};

class G2PPool {
 public:
  static vc::Status start(const G2PHelperOptions& opt, std::unique_ptr<G2PPool>* out);
  ~G2PPool();

  // Blocking and thread-safe: text -> phoneme chunks (KPipeline chunking). A helper that fails (EOF, timeout, bad
  // frame) is killed and respawned; the call returns MM_ERR_INTERNAL.
  vc::Status phonemize(const std::string& text, const std::string& lang, std::vector<std::string>* chunks);

  // Fails every waiting and future call with MM_ERR_CANCELLED (calls already talking to a helper complete).
  void stop();

  std::string versions_json() const { return versions_; }
  int instances() const { return int(procs_.size()); }
  uint64_t calls() const { return calls_; }
  uint64_t respawns() const { return respawns_; }

 private:
  struct Proc {
#if defined(_WIN32)
    vc::win::Handle pid;
    vc::win::Handle to_child;
    vc::win::Handle from_child;
#else
    pid_t pid = -1;
    int to_child = -1;    // child's stdin
    int from_child = -1;  // child's stdout
#endif
  };
  G2PPool() = default;
  vc::Status spawn(Proc* p);
  void kill_proc(Proc* p);
  vc::Status call(Proc* p, const std::string& req, std::string* resp, int timeout_ms);

  G2PHelperOptions opt_;
  std::vector<Proc> procs_;
  std::vector<int> idle_;
  std::mutex mu_;
  std::condition_variable cv_;
  bool stopping_ = false;
  uint64_t next_id_ = 1, calls_ = 0, respawns_ = 0;
  std::string versions_ = "{}";
};

}  // namespace mm_kokoro

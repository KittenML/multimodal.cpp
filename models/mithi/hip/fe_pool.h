// Out-of-process front-end helper pool for the HIP backend of the Mithi plugin: N processes of the shared helper
// (models/mithi/frontend/mithi_fe_helper.py, JSON lines: the publisher's Maya normaliser + misaki/espeak-ng G2P +
// SentencePiece; or mithi-phone's native mithi_fe_native, same protocol); one call borrows one idle helper.
// GPL espeak-ng only ever runs inside the helpers; this library links none of it, and no Python runs in-process.
#pragma once

#include <sys/types.h>

#include <condition_variable>
#include <cstdint>
#include <memory>
#include <mutex>
#include <string>
#include <vector>

#include "mithi_engine.h"
#include "vc/status.h"

namespace mithi_hip {

struct FEOptions {
  std::vector<std::string> argv;  // executable + arguments (argv[0] resolved with PATH)
  std::vector<std::string> env;   // extra "K=V" entries
  int instances = 4;
  int start_timeout_ms = 300000;  // import + warm-up of the Python front end (spaCy, espeak)
  int call_timeout_ms = 30000;    // and 1 ms more for each byte of text: a long text takes longer
  int max_phonemes = 400;         // config.json inference.max_phonemes_per_piece
};

class FEPool {
 public:
  static vc::Status start(const FEOptions& opt, std::unique_ptr<FEPool>* out);
  ~FEPool();
  // Blocking, thread-safe: text -> pieces (split_text + per-piece G2P/words/SentencePiece). A failed helper is
  // replaced; the call then returns MM_ERR_INTERNAL. A front-end error on the text returns MM_ERR_INVALID_INPUT.
  vc::Status pieces(const std::string& text, const std::string& lang, std::vector<Piece>* out);
  void stop();
  int instances() const { return int(procs_.size()); }
  uint64_t calls() const { return calls_; }
  uint64_t respawns() const { return respawns_; }

 private:
  struct Proc {
    pid_t pid = -1;
    int to_child = -1;
    int from_child = -1;
    std::string buf;  // bytes read past the last line
  };
  FEPool() = default;
  vc::Status spawn(Proc* p);
  void kill_proc(Proc* p);
  FEOptions opt_;
  std::vector<Proc> procs_;
  std::vector<int> idle_;
  std::mutex mu_;
  std::condition_variable cv_;
  bool stopping_ = false;
  uint64_t next_id_ = 1, calls_ = 0, respawns_ = 0;
};

}  // namespace mithi_hip

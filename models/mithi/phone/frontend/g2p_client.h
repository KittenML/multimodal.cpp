// g2p_client.h: client of the out-of-process GPL G2P helper (multimodal-gpl-g2p, implementation frames).
// One helper process per espeak voice, started lazily, reused for every call (the reference keeps one espeak
// backend per language for the life of the process). Thread-safety: one caller at a time per client (mutex).
#pragma once

#include <sys/types.h>

#include <map>
#include <memory>
#include <mutex>
#include <string>
#include <vector>

namespace mfe {

class G2PHelperProcess {
 public:
  G2PHelperProcess(std::string exe, std::string data, std::string voice, bool keep_flags);
  ~G2PHelperProcess();
  // phonemizer EspeakBackend.phonemize([text]) -> list of lines; false on transport failure
  bool phonemize(const std::string& text, std::vector<std::string>* lines, std::string* err);

 private:
  bool start(std::string* err);
  void stop();
  std::string exe_, data_, voice_;
  bool keep_flags_ = false;
  pid_t pid_ = -1;
  int to_ = -1, from_ = -1;
  long long next_id_ = 1;
  std::mutex mu_;
};

class G2PHelpers {
 public:
  G2PHelpers(std::string exe, std::string data) : exe_(std::move(exe)), data_(std::move(data)) {}
  G2PHelperProcess* get(const std::string& voice, bool keep_flags);

 private:
  std::string exe_, data_;
  std::mutex mu_;
  std::map<std::string, std::unique_ptr<G2PHelperProcess>> procs_;
};

}  // namespace mfe

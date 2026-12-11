// Multimodal.cpp Kyutai TTS 1.6B CPU engine: no torch, no Python.
// One process-wide engine: continuous batching over up to max_batch rows (slots). Each row owns a torch-exact
// CPU generator seeded with its request seed, so it draws exactly the random numbers the batch-1 reference draws;
// the kernels are batch-invariant, so a row's tokens and PCM do not depend on the other rows.
// Threads: the scheduler thread drives the LM pool (backbone + depformer); the Mimi thread drives the Mimi pool and
// decodes all rows of a step in one batched call while the LM computes the next step.
#pragma once
#include <atomic>
#include <condition_variable>
#include <cstdio>
#include <cstdint>
#include <deque>
#include <functional>
#include <map>
#include <memory>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

#include "lm.h"
#include "mimi.h"
#include "sampler.h"
#include "st.h"
#include "text.h"
#include "util.h"

namespace mm_kyutai {

struct EngineConfig {
  std::string pack_dir;      // kyutai_pack.json, kyutai_aux.safetensors, voices/
  std::string assets_dir;    // vendor checkpoint files (pack "files" are relative to it)
  int64_t max_batch = 4;
  int lm_threads = 4;
  std::string lm_cpus;       // "1,2,3,4"
  int mimi_threads = 1;
  std::string mimi_cpus;     // "5"
  int64_t max_pending = 1024;
  int64_t mimi_queue_max = 2;
  std::string quant = "none";  // P tier only: "q8", "q4", "bb8-dep4" (backbone q8, depformer q4); "none" = X tier  // scheduler waits while more decode jobs are queued (keeps the pipeline balanced)
};

struct Request {
  uint64_t id = 0;
  std::string text;
  uint64_t seed = 0;
  std::string voice;  // alias or id; empty = default
  // Called from the Mimi thread, in order. on_audio gets int16 PCM (24 kHz mono); on_done exactly once.
  std::function<void(const int16_t*, size_t)> on_audio;
  std::function<void(int code, const std::string& msg)> on_done;  // code 0 = ok, 1 = cancelled, 2 = error
  std::atomic<bool> cancelled{false};
  int64_t t_submit_ns = 0;
};

struct EngineStats {
  std::atomic<int64_t> steps{0}, rows_steps{0}, done{0}, errors{0}, cancelled{0}, frames{0};
  std::atomic<int64_t> lm_ns{0}, mimi_ns{0}, mimi_calls{0}, embed_ns{0}, backbone_ns{0}, text_ns{0}, dep_ns{0}, dep_steps{0};
};

class Engine {
 public:
  explicit Engine(const EngineConfig& cfg);
  ~Engine();
  // Validates and queues. Returns false (with *err) for invalid requests (unknown voice, bad text, queue full).
  bool submit(std::shared_ptr<Request> r, std::string* err);
  void cancel(uint64_t id);
  void shutdown();
  int64_t in_flight() const;
  std::vector<std::string> voices() const;
  std::string default_voice() const { return default_voice_; }
  bool has_voice(const std::string& v) const;
  std::string resolve_voice(const std::string& v) const;  // id or alias -> id; "" if unknown
  const EngineStats& stats() const { return stats_; }
  std::string identity_json() const;

 private:
  struct Row {
    int64_t slot = 0;
    std::shared_ptr<Request> req;
    const Voice* voice = nullptr;
    MachineState state;
    TorchCpuGenerator gen;
    int64_t offset = 0, frames = 0;
    std::vector<int64_t> cache;  // [n_streams][ct]
  };
  struct MimiJob {
    int kind = 0;  // 0 decode, 1 reset slot, 2 finish
    std::vector<int64_t> codes, slots;
    std::vector<std::shared_ptr<Request>> targets;
    int64_t slot = -1;
    std::shared_ptr<Request> req;
    int code = 0;
    std::string msg;
  };
  void load_pack();
  void sched_loop();
  void mimi_loop();
  void admit(bool block);
  void step();
  void finish(size_t idx, int code, const std::string& msg);
  void push_mimi(MimiJob&& j);
  void depformer_frame(const float* hid, const std::vector<int64_t>& text, std::vector<Row*>& rows,
                       std::vector<int64_t>& codes);

  EngineConfig cfg_;
  std::unique_ptr<SafeTensors> lm_st_, mimi_st_, aux_st_;
  std::unique_ptr<Pool> lm_pool_, mimi_pool_;
  std::unique_ptr<Lm> lm_;
  std::unique_ptr<Mimi> mimi_;
  std::unique_ptr<Tokenizer> tok_;
  TokenIds ids_;
  StateMachine machine_;
  std::map<std::string, std::unique_ptr<Voice>> voices_;  // by id
  std::map<std::string, std::string> alias_;              // alias -> id
  std::string default_voice_;
  // recipe
  std::vector<int64_t> delays_, initial_;
  int64_t n_streams_ = 33, dep_q_ = 32, max_delay_ = 0, ct_ = 0, delay_steps_ = 16, final_padding_ = 4,
          max_gen_length_ = 0, padding_between_ = 1, top_k_text_ = 25, top_k_audio_ = 250, zero_ = -1;
  float temp_ = 0.6f;
  double frame_rate_ = 12.5;
  bool multi_speaker_ = true;
  std::string identity_;
  // scheduling
  std::mutex mu_;
  std::condition_variable cv_;
  std::deque<std::shared_ptr<Request>> pending_;
  std::vector<std::unique_ptr<Row>> rows_;
  std::vector<int64_t> free_;
  std::atomic<int64_t> in_flight_{0};
  std::mutex mmu_;
  std::condition_variable mcv_, mcv_space_;
  std::deque<MimiJob> mq_;
  int64_t mq_decodes_ = 0;
  std::atomic<bool> stop_{false};
  std::thread sched_th_, mimi_th_;
  EngineStats stats_;
  std::FILE* trace_ = nullptr;
  std::vector<float> sample_work_;
  std::vector<int32_t> sample_idx_;
};

}  // namespace mm_kyutai

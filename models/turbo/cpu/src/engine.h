// Chatterbox Turbo CPU engine (Multimodal.cpp plugin "chatterbox-turbo", backend cpu-avx2), FP32 X tier, no Python.
//
// Pipeline per request: punc_norm + GPT-2 BPE (tokenizer.cc) -> T3 GPT-2 medium AR decode with the fused HF
// sampler (t3_cpu.cc, continuous batching over request slots on the T3 team) -> S3Gen flow encoder + 2-step
// meanflow (flow.cc) -> HiFT vocoder (hift.cc) -> Perth watermark (perth.cc), all on pinned CPU thread teams.
// Threads: one T3 scheduler thread (admits and steps every in-flight request together, so each step reads the
// 1.24 GB of FP32 weights once for all of them) and one render thread (flow + HiFT + Perth, one request at a time
// on the render team). Outputs are a function of (text, seed) only: batch- and thread-invariant.
#pragma once

#include <atomic>
#include <condition_variable>
#include <cstdint>
#include <deque>
#include <functional>
#include <memory>
#include <mutex>
#include <optional>
#include <string>
#include <thread>
#include <vector>

#include "flow.h"
#include "hift.h"
#include "pack.h"
#include "perth.h"
#include "t3_cpu.h"
#include "tokenizer.h"

namespace vc::turbo_cpu {

struct EngineOptions {
  std::string pack;               // path of the .vcpack file
  std::vector<int> t3_cpus;       // T3 team (one thread per entry)
  std::vector<int> render_cpus;   // render team while T3 is idle (c1: the whole server CPU set)
  std::vector<int> render_cpus_busy;  // render team while T3 is decoding (CPUs not shared with the T3 team);
                                      // empty = always render_cpus. Outputs do not depend on the team size.
  int slots = 16;                 // T3 request slots (max requests decoding together)
  int cap = 1600;                 // positions per slot after the shared prefix (text + 1 + generated)
  std::string t3_gguf;            // optional: take every T3 tensor from this Chatterbox Turbo GGUF (matrices stay Q8_0)
  bool render_bf16 = false;        // approximation: render linears + attention on BF16 BFMMLA, FP32 accumulate (aarch64)
  bool t3_int8 = false;            // approximation: T3 GEMVs with int8 activations (SDOT, aarch64; vct3_enable_int8)
#if defined(__ANDROID__)
  bool thp_off = true;            // prctl(PR_SET_THP_DISABLE) before loading (process-wide; see backend_cpu.cc)
#else
  bool thp_off = false;
#endif
};

struct Job {
  uint64_t id = 0;
  std::vector<int32_t> text_tokens;
  uint64_t seed = 0;
  std::optional<vct3_sampling> sampling_override;
  bool watermark = true;
  std::atomic<bool> cancelled{false};
  // results / callbacks (called on engine threads)
  std::function<void(std::vector<float>&& wav)> on_audio;
  std::function<void(int32_t status, const std::string& msg)> on_done;
  // internal
  std::vector<int32_t> speech;
  int slot = -1;
  bool t3_failed = false;
  double t_submit = 0, t_t3_start = 0, t_t3_end = 0, t_render_start = 0, t_render_end = 0;
};

class Engine {
 public:
  Engine() = default;
  ~Engine();
  void load(const EngineOptions& opt);  // throws std::runtime_error
  // Front end on the caller's thread. Returns false (and a message) on invalid input.
  bool prepare(const std::string& text, std::vector<int32_t>* tokens, std::string* err) const;
  void submit(const std::shared_ptr<Job>& job);
  void cancel(uint64_t id);
  void shutdown();
  std::string stats_json() const;
  int max_text_tokens() const { return opt_.cap - 1 - max_gen_; }

  // stage access for tests and tools
  const Tokenizer& tokenizer() const { return tok_; }
  Flow& flow() { return flow_; }
  Hift& hift() { return hift_; }
  Perth& perth() { return perth_; }
  vcr* render_team() { return r_; }
  vct3* t3() { return t3_; }
  // T3 rows for a request (text embeddings + start-token embedding), as the reference's prepare_input_embeds
  void rows(const std::vector<int32_t>& text, std::vector<float>* out) const;
  vct3_sampling sampling(uint64_t seed) const;
  // speech tokens -> flow tokens (drop >= OOV, append 3 silence tokens)
  std::vector<int32_t> flow_tokens(const std::vector<int32_t>& speech) const;
  // Render one request synchronously on the render team (tests and tools).
  void render(const std::vector<int32_t>& speech, uint64_t seed, bool watermark, std::vector<float>* wav,
              vcr* team = nullptr);
  const std::string& pack_sha256() const { return pack_->sha256(); }
  bool marks() const { return marks_; }  // the pack carries the Perth watermarker

 private:
  void t3_loop();
  void render_loop();
  void finish(const std::shared_ptr<Job>& j, int32_t status, const std::string& msg);

  EngineOptions opt_;
  std::unique_ptr<Pack> pack_;
  Tokenizer tok_;
  vct3* t3_ = nullptr;
  vcr* r_ = nullptr;
  vcr* r_busy_ = nullptr;
  Flow flow_;
  Hift hift_;
  Perth perth_;
  bool marks_ = false;
  const float* text_emb_ = nullptr;
  const float* speech_emb_ = nullptr;
  // t3_gguf: the mapped GGUF (text_emb rows are dequantised per request from its Q8_0 blocks)
  void* gguf_map_ = nullptr;
  size_t gguf_len_ = 0;
  const uint8_t* text_q8_ = nullptr;
  std::vector<float> speech_emb_own_;
  std::vector<float> start_row_;  // GGUF route: speech_emb row of the start token
  void load_t3_gguf(int L, int ff, int prefix_rows);
  int d_ = 1024, n_text_vocab_ = 0, start_ = 6561, stop_tok_ = 6562, oov_ = 6561, sil_ = 4299, max_gen_ = 1000;

  mutable std::mutex mu_;
  std::condition_variable cv_, rcv_;
  std::deque<std::shared_ptr<Job>> pending_, render_q_;
  std::vector<std::shared_ptr<Job>> active_;
  std::vector<int> free_slots_;
  bool stop_ = false;
  std::thread t3_th_, render_th_;
  // stats
  std::atomic<uint64_t> n_done_{0}, n_cancel_{0}, n_steps_{0}, n_rows_{0}, n_render_busy_{0};
  std::atomic<int> inflight_{0};
};

double now_s();

}  // namespace vc::turbo_cpu

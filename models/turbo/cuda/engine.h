// Turbo CUDA engine: the whole Chatterbox Turbo pipeline in C++ (no Python): punc_norm + GPT-2 BPE ->
// continuous-batching fp32 T3 (native, CUDA graphs per row bucket, device sampler) -> batched fp32 S3Gen render
// (encoder + 2-step meanflow estimator) + per-row HiFT -> Perth watermark -> PCM.
// Three threads: decode (T3 steps), render (S3Gen), post (Perth, PCM, completion callback).
#pragma once
#include <atomic>
#include <condition_variable>
#include <cstdint>
#include <deque>
#include <functional>
#include <memory>
#include <mutex>
#include <string>
#include <thread>
#include <unordered_map>
#include <vector>

namespace turbo {

struct EngineConfig {
  std::string pack_dir;    // turbo-x-f32.safetensors + tokenizer/tokenizer.json
  int device = 0;
  int max_slots = 64;      // concurrent T3 requests
  int max_rows = 192;      // rows per T3 step (prefill text rows + one decode row per slot)
  double kv_gib = 3.5;     // paged KV pool
  int render_batch = 8;    // max rows per S3Gen flow batch
  int render_min = 1;      // coalesce: wait for this many rows (while T3 still has rows decoding) ...
  int render_wait_ms = 0;  // ... at most this long
  int max_new = 1001;      // reference cap: first sample + 1000-step loop
  int max_queue = 512;     // admitted but not yet decoding; beyond -> overloaded
  bool watermark = true;   // Perth (reference behaviour)
  bool graphs = true;
  // T3 GEMMs on cuBLAS fp32 for large row counts (per-shape thresholds; +4% c16, +11% c64 on the dev screen).
  // Rows are then not batch-invariant. Deterministic profile: t3_cublas 0 + render_batch 1.
  int t3_cublas = 1;
  // GGUF pack: T3 layer matrices stay Q8_0 on the device (k_gemm_q8, bit-identical to the dequantised FP32 path).
  // Used only with t3_cublas 0 (cuBLAS needs FP32 weights).
  bool t3_q8 = true;
};

struct Sampling {
  float temperature = 0.8f;
  int top_k = 1000;
  float top_p = 0.95f;
  float repetition_penalty = 1.2f;
  uint64_t seed = 0;
  bool watermark = true;  // per request (marking none = lab only)
};

struct Result {
  int status = 0;            // 0 ok, else a mm_status code
  std::string error;
  std::vector<int16_t> pcm;  // 24 kHz mono
  std::vector<float> wav;    // pre-PCM float (watermarked when watermark on)
  int n_text_tokens = 0, n_speech_tokens = 0;
  double t_admit_ms = 0, t_decode_done_ms = 0, t_render_done_ms = 0, t_post_done_ms = 0;  // since submit
};

using DoneFn = std::function<void(uint64_t id, Result&& r)>;

class Engine {
 public:
  explicit Engine(const EngineConfig& cfg);  // loads everything, warms graphs; throws turbo::Error
  ~Engine();
  // Validates and queues. Returns 0, or a mm_status error (sync) with *err set. Never waits for the device.
  int submit(uint64_t id, const std::string& text, const Sampling& s, DoneFn done, std::string* err);
  void cancel(uint64_t id);
  int sample_rate() const { return 24000; }
  std::string stats_json() const;
  size_t device_bytes() const;
  int64_t inflight() const { return inflight_.load(); }
  // Text -> token ids exactly as the reference (punc_norm + tokenizer), for tests.
  std::vector<int32_t> tokenize(const std::string& text) const;
  // Lab: T3 eager step attribution for n rows (t3_profile); empty on error.
  std::vector<float> t3_profile(int n, int iters);

 private:
  struct Impl;
  std::unique_ptr<Impl> p_;
  std::atomic<int64_t> inflight_{0};
};

}  // namespace turbo

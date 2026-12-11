// Kyutai TTS 1.6B serving engine (C++/CUDA, bf16 X tier): the native port of the initial step program
// (models/kyutai/mm_kyutai/engine.py, kept as the parity reference).
//
// One engine thread drives one GPU: per-row state lives in slot-indexed device buffers (backbone ring K/V, depformer
// K/V, token delay cache, Mimi streaming state); rows join and leave between steps (continuous batching over row
// buckets, one CUDA graph per bucket and program); the voice cross-attention K/V is computed once per voice and
// shared by every row that uses it; Mimi decodes on a second stream overlapped with the next LM step.
#pragma once

#include <cstdint>
#include <functional>
#include <memory>
#include <string>
#include <vector>

namespace kyutai {

struct EngineOptions {
  std::string pack_dir;
  int device = 0;
  int max_rows = 64;
  std::vector<int> buckets = {1, 2, 4, 8, 16, 32, 64};
  bool graphs = true;
  bool overlap_mimi = true;
  bool lead_policy = true;
  double lead_slack_s = 0.4;
  int lead_max_k = 4;
  bool lead_rowmap = true;       // lead-only steps compute only the new rows (row map), not the whole bucket
  bool lead_latency = false;     // latency mode: back-to-back lead steps for small batches, buffer-guarded
  int lead_latency_max_k = 16;
  int lead_latency_max_rows = 8;
  double lead_rtf_cap = 0.7;
  int max_steps = 30000;  // 40 min of audio per request (safety bound; the state machine always ends)
  int max_queue = 1024;
  bool gemv = true;          // small-M GEMV kernel for rows <= 4 (else cuBLAS)
  // Paged self-attention K/V: 0 = dense (every row reserves the 500-position ring, 4.2 GB at 64 rows); N > 0 = a
  // pool of N pages of 64 positions (8.4 MB each over 16 layers), allocated lazily per row and returned at the end.
  // A row that needs a page when none is free waits (its step is masked) until one frees; admission keeps
  // kv_admit_pages free pages per newly admitted row.
  int kv_pages = 0;
  bool cross_splitk = true;  // split-K voice cross attention for buckets <= 32
  int kv_admit_pages = 2;
  bool keep_logits = false;  // parity runs: keep every sub-step's audio logits (debug buffers)
};

// Called on the engine thread. Must not block for long (copy and return).
class RequestSink {
 public:
  virtual ~RequestSink() = default;
  // One Mimi frame (frame_size samples, s16le). Return false to cancel the request.
  virtual bool on_audio(const int16_t* pcm, int samples, int64_t sample_begin) = 0;
  // Terminal. status 0 = ok; otherwise an error with a message ("cancelled", "max_steps", ...).
  virtual void on_done(int status, const std::string& message, int64_t samples, const std::string& stats_json) = 0;
};

struct SubmitParams {
  std::string text;
  int voice = -1;        // index into voices(); -1 = default
  uint64_t seed = 0;
  bool has_seed = false;  // false: the engine draws one (reported in stats)
};

struct EngineInfo {
  int sample_rate = 24000;
  int frame_size = 1920;
  std::vector<std::string> voices;
  int default_voice = 0;
  size_t device_bytes = 0;
  std::string pack_sha256;
};

class Engine {
 public:
  static std::unique_ptr<Engine> create(const EngineOptions& opt, std::string* err);
  virtual ~Engine() = default;
  virtual const EngineInfo& info() const = 0;
  // Validates + queues; returns a request id > 0, or 0 with *err set (queue full, empty text, unknown voice).
  virtual uint64_t submit(const SubmitParams& p, std::shared_ptr<RequestSink> sink, std::string* err, int* code) = 0;
  virtual void cancel(uint64_t rid) = 0;
  virtual void start() = 0;  // starts the engine thread
  virtual void stop() = 0;   // cancels everything (sinks get on_done) and joins
  virtual std::string stats_json() const = 0;

  // ---- tools (single-threaded use, engine thread not started)
  // Token entries of a text as JSON (parity with moshi prepare_script).
  virtual std::string entries_json(const std::string& text) const = 0;
  // Teacher-forced parity against a parity_dump.py directory at `rows` rows (row 0 is the probe).
  virtual std::string parity(const std::string& dump_dir, int rows, std::string* err) = 0;
  // Mimi parity: decode the dump's codes frame by frame on `rows` rows, compare with the reference PCM.
  virtual std::string mimi_parity(const std::string& dump_dir, int rows, std::string* err) = 0;
  // Engine-timed microbenchmarks of the step programs (graphs) per bucket.
  virtual std::string microbench(int iters) = 0;
};

}  // namespace kyutai

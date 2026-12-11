// openai-whisper transcribe() for the CUDA backend (WHISPER-26): seek loop over 30-s windows with
// condition_on_previous_text, ApplyTimestampRules segments, temperature fallback (compression-ratio, log-prob and
// no-speech thresholds), language identification and initial prompts. Every window is one engine request
// (vcw_decode_window_async), so the windows of all jobs are batched together on the GPU.
//
// Exactness: the T=0 beam (and greedy) path follows the reference token rules exactly (same filters, ranker and
// seek arithmetic); sampling at T > 0 uses a per-request Philox stream and is distribution-equivalent to the
// reference's torch Categorical, not stream-identical (WHISPER-26 label).
#pragma once

#include <atomic>
#include <cstdint>
#include <functional>
#include <memory>
#include <string>
#include <vector>

#include "tokenizer.h"
#include "vcw_internal.h"

namespace vcw {

struct TranscribeOptions {
  std::string language;              // "" = detect (detect_language on the first 30 s, as transcribe())
  bool translate = false;
  bool timestamps = false;           // false = without_timestamps=True (one segment per window)
  int beam_size = 5;                 // 5 = beam search at T=0; 1 = greedy at T=0
  std::vector<double> temperatures{0.0};
  bool use_compression = false; double compression_ratio_threshold = 2.4;
  bool use_logprob = false;     double logprob_threshold = -1.0;
  bool use_no_speech = false;   double no_speech_threshold = 0.6;
  bool condition_on_previous_text = false;
  std::string initial_prompt;
  uint64_t seed = 0;
};

struct Segment {
  int id = 0;
  long seek = 0;
  double start = 0, end = 0;
  std::string text;
  std::vector<int> tokens;
  double temperature = 0, avg_logprob = 0, compression_ratio = 0, no_speech_prob = 0;
  std::string language;
};

struct TranscribeStats {
  int windows = 0, attempts = 0, fallbacks = 0, skipped = 0;
  double audio_s = 0, encode_ms = 0, decode_ms = 0, queue_ms = 0;
  int steps = 0, tokens = 0;
  bool fast_path = false;
};

struct TranscribeResult {
  std::string text, language;
  std::vector<Segment> segments;
  TranscribeStats stats;
};

class TranscribeJob : public std::enable_shared_from_this<TranscribeJob> {
 public:
  using Post = std::function<void(std::function<void()>)>;          // run on a host worker thread
  using OnSegment = std::function<void(const Segment&)>;            // in order, as windows complete
  using OnDone = std::function<void(int rc, const std::string& message, TranscribeResult&& result)>;

  // pcm: mono float32 at 16 kHz (int16-exact samples take the GPU-mel fast path when <= 30 s).
  TranscribeJob(vcw_engine* engine, const Tokenizer* tok, Post post, TranscribeOptions opt, std::vector<float> pcm,
                OnSegment on_segment, OnDone on_done);
  void start();    // returns at once; on_done is called exactly once
  void cancel() { cancel_.store(1, std::memory_order_relaxed); }

 private:
  void prepare();
  void ensure_mel();
  void detect_done(int rc, VcwWindowOut&& out);
  void next_window();
  void attempt(size_t ti);
  void on_attempt(size_t ti, int rc, VcwWindowOut&& out);
  void accept(size_t ti, const VcwWindowOut& out, const std::string& text, double avg_lp, double cr);
  void finish(int rc, const std::string& message);
  std::vector<uint16_t> window_mel(long seek, long frames, bool padded) const;

  vcw_engine* eng_;
  const Tokenizer* tok_;
  Post post_;
  TranscribeOptions opt_;
  std::vector<float> pcm_;
  std::vector<int16_t> pcm16_;     // fast path
  OnSegment on_segment_;
  OnDone on_done_;
  std::atomic<int> cancel_{0};
  bool done_ = false;

  // log-mel of the whole input (normalized, frame-major [frames][128]); built when needed
  std::vector<float> mel_;
  long mel_frames_ = 0;
  long content_ = 0;               // content frames (n / 160)
  bool have_mel_ = false;
  float pad_value_ = 0.f;          // normalized log-mel of the zero padding (detect_language window)

  int lang_token_ = -1;
  std::vector<int> initial_prompt_;
  std::vector<int> all_tokens_;
  size_t prompt_reset_since_ = 0;
  long seek_ = 0, segment_size_ = 0;
  TranscribeResult res_;
};

}  // namespace vcw

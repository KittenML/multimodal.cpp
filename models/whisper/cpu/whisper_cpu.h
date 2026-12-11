// Multimodal.cpp Whisper CPU engine (T0: FP32 math on exactly widened fp16 weights).
// Decoding contract: OpenAI whisper transcribe() @ 86098128 with temperature=0 (no fallback),
// condition_on_previous_text=False, no VAD, no compression/logprob/no-speech thresholds, and
//  - timestamps = 0 (the board ASR registration): without_timestamps=True; windows are independent and decoded in
//    parallel (the seek loop advances by the full window);
//  - timestamps = 1 (OpenAI verbose_json segments): ApplyTimestampRules + the seek loop that resumes at the last
//    timestamp (windows are sequential);
//  - language NULL/"" = detect_language() on the first 30 s of the padded mel (an extra encoder pass, as upstream).
// beam_size 0/5 = BeamSearchDecoder(5) + MaximumLikelihoodRanker; 1 = GreedyDecoder(temperature 0); 2..8 = beam.
#pragma once
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef struct vcw_engine vcw_engine;

typedef struct vcw_stats {
  double mel_ms, encode_ms, decode_ms, total_ms, queue_ms;
  int segments, decode_steps, tokens, batch_peak;
} vcw_stats;

// cpus: comma list of logical CPUs for the compute pool (first = conductor), optionally "enc;dec" for the two-pool
// pipeline. NULL/"" = 1 thread unpinned.
vcw_engine* vcw_create(const char* model_path, const char* cpus);

// ---- asynchronous API (the Multimodal.cpp plugin uses this) ----
enum { VCW_OK = 0, VCW_CANCELLED = 1, VCW_DEADLINE = 2, VCW_ERROR = 3 };

typedef struct vcw_request {
  const float* pcm;      // 16 kHz mono float32 in [-1, 1]; copied by vcw_submit
  int n_samples;
  const char* language;  // ISO 639-1 code known to the model ("en", ...); NULL or "" = detect
  int task;              // 0 = transcribe, 1 = translate
  int timestamps;        // 0 = without timestamps (board contract), 1 = segment timestamps
  int beam_size;         // 0 = 5; 1 = greedy; 2..8
  int64_t deadline_ns;   // CLOCK_MONOTONIC deadline; 0 = none
} vcw_request;

typedef struct vcw_segment {
  double start, end;     // seconds in the input
  const char* text;      // UTF-8 bytes of the segment's text tokens (not NUL-terminated beyond text_len)
  int text_len;
  int n_tokens;          // tokens incl. timestamp tokens
  double avg_logprob;    // DecodingResult.avg_logprob of the window that produced it
  double no_speech_prob; // DecodingResult.no_speech_prob of that window
  int window;            // decode window index
} vcw_segment;

typedef struct vcw_result {
  int status;            // VCW_*
  const char* text;      // the full transcript = tokenizer.decode(all tokens) (raw bytes, usually a leading space)
  int text_len;
  const char* language;  // the language code used (requested or detected)
  int n_segments;
  const vcw_segment* segments;
  vcw_stats stats;
  const char* error;     // VCW_ERROR only
} vcw_result;

// Called exactly once per accepted request, on an engine thread (or on the vcw_cancel caller's thread for a request
// still in the queue). The result and everything it points to are valid only during the call.
typedef void (*vcw_done_cb)(void* user, uint64_t id, const vcw_result* result);

// Returns the request id (> 0), or 0 with a message in err (invalid language, beam size, ...).
uint64_t vcw_submit(vcw_engine* e, const vcw_request* req, vcw_done_cb cb, void* user, char* err, int errcap);
// Idempotent. A queued request completes immediately (VCW_CANCELLED); a running one stops at the next encoder
// layer or decoder step. Returns 0 if the id was live, -1 if unknown/finished.
int vcw_cancel(vcw_engine* e, uint64_t id);
// Language codes the model knows, comma separated (static storage).
const char* vcw_languages(vcw_engine* e);
// Requests admitted and not yet finished.
int vcw_inflight(vcw_engine* e);
// Decoder windows batched at once (default 8, or VCW_MAX_ACTIVE). Call before the first request.
void vcw_set_max_active(vcw_engine* e, int n);
// Opt-in approximation (whisper.cpp audio_ctx): requests without timestamps and at most 12 s of audio encode only
// n_ctx positions (the first 2*n_ctx mel frames) instead of the full 30-s window. 0 = off (default). Call before the
// first request.
void vcw_set_short_audio_context(vcw_engine* e, int n_ctx);

// ---- blocking API (CLI, board server; = vcw_submit with language "en", timestamps 0, beam 5) ----
// Thread-safe. Writes UTF-8 bytes (not NUL-terminated beyond cap) and returns the byte length, or -1 on error.
// If the text needs more than cap bytes, returns the needed length.
int vcw_transcribe(vcw_engine* e, const float* pcm, int n_samples, char* out, int cap, vcw_stats* stats);

// Debug hooks for correctness tests (single-threaded use only). Return 0 on success.
int vcw_debug_mel(vcw_engine* e, const float* pcm, int n_samples, float* out_128x3000);
int vcw_debug_encode(vcw_engine* e, const float* mel_128x3000, float* out_1500x1280);
// logits after the 4-token prompt for the given mel (n_vocab floats)
int vcw_debug_first_logits(vcw_engine* e, const float* mel_128x3000, float* out_logits);
const char* vcw_profile_json(vcw_engine* e);  // accumulated stage timers when VCW_PROFILE=1
void vcw_destroy(vcw_engine* e);

#ifdef __cplusplus
}
#endif

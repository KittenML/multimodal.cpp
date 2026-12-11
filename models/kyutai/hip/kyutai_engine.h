// kyutai_engine.h: native Kyutai TTS 1.6B engine for AMD RDNA3 (HIP), the core of the Multimodal.cpp `kyutai` plugin
// on the amd-rx7900xtx lane. Plain C interface so the Multimodal.cpp plugin (kyutai_plugin.cc), the parity tests
// (ctypes) and tools share one implementation. No Python, no PyTorch: weights come from a model pack written once
// by tools/export_pack.py.
//
// Threading: kyh_create starts one engine thread that owns the device stream and runs the step loop. Every other
// function is thread-safe and never waits for the device. Events are delivered on the engine thread through the
// callback given at submit; the callback must not block (copy and return).
#pragma once

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef struct kyh_engine kyh_engine;

enum kyh_event_kind { KYH_AUDIO = 1, KYH_DONE = 2, KYH_ERROR = 3 };

// kind KYH_AUDIO: data = int16 PCM (24 kHz mono), n = samples. KYH_DONE: n = total samples. KYH_ERROR: data = message.
typedef void (*kyh_event_cb)(void* user, int kind, const void* data, size_t n);

typedef struct kyh_options {
  int max_rows;            // slots (continuous-batching rows), <= 64; 0 = 64
  int use_graphs;          // 1 = HIP graphs per bucket (default), 0 = eager launches
  int max_steps;           // per-request step cap (80 ms each); 0 = 3000
  int device;              // HIP device ordinal
  int mimi_overlap;        // 1 = Mimi of step t on a second stream while step t+1 runs (from 4 active rows; env KYH_MIMI_OVERLAP)
  int verbose;
} kyh_options;

// Returns 1 for a device that can run the Kyutai HIP kernels.
int kyh_check_device(int device, char* err, size_t errlen);
kyh_engine* kyh_create(const char* pack_dir, const char* voice, const kyh_options* opt, char* err, size_t errlen);
void kyh_destroy(kyh_engine* e);

// Returns a request id > 0, or 0 on error (message in err). seed: per-request sampler seed (has_seed = 0: random).
uint64_t kyh_submit(kyh_engine* e, const char* text, size_t len, int has_seed, uint64_t seed, kyh_event_cb cb,
                    void* user, char* err, size_t errlen);
// Same with a voice name from the pack (NULL or "" = the pack's default voice).
uint64_t kyh_submit_voice(kyh_engine* e, const char* text, size_t len, const char* voice, int has_seed, uint64_t seed,
                          kyh_event_cb cb, void* user, char* err, size_t errlen);
// Idempotent; the request still gets exactly one terminal event (KYH_ERROR "cancelled" or KYH_DONE).
void kyh_cancel(kyh_engine* e, uint64_t rid);
// JSON object with counters (steps, rows, buckets, queue). Returns bytes written (truncated to cap).
size_t kyh_stats(kyh_engine* e, char* buf, size_t cap);
// Number of admitted + queued requests.
int kyh_inflight(kyh_engine* e);
// JSON object: revision, max_rows, delay_steps, final_padding, temperature, cross_len, device_bytes, voices.
size_t kyh_info(kyh_engine* e, char* buf, size_t cap);
const char* kyh_last_error(kyh_engine* e);

// ---- parity / test entry points (synchronous; only while no request is in flight) ----
// Teacher-forced backbone: rows = 1..max_rows, steps T. inp: [T][rows][33] input tokens (text, 32 audio) exactly as
// the reference feeds LMModel.forward_text. Resets the rows' state first. x_out: [T][rows][2048] fp32 (bf16 values),
// logits: [T][rows][8000] fp32.
int kyh_test_backbone(kyh_engine* e, int rows, int T, const int32_t* inp, float* x_out, float* logits);
// Mimi decode of T frames for `rows` fresh streams. codes: [T][rows][32]; pcm: [T][rows][1920] fp32.
int kyh_test_mimi(kyh_engine* e, int rows, int T, const int32_t* codes, float* pcm);
// Text tokenisation + script_to_entries (padding_between from the pack): writes a JSON array of entries.
size_t kyh_test_entries(kyh_engine* e, const char* text, char* buf, size_t cap);
// State machine over a given sampled-token sequence; out[t] = text input fed at step t + 1. Returns end_step or -1.
int kyh_test_fsm(kyh_engine* e, const char* text, int T, const int32_t* sampled, int32_t* out);
// n draws of the text sampler from one logit row (draw j: step j, given seed). Distribution test.
int kyh_test_sample(kyh_engine* e, const float* logits, int n, uint64_t seed, float temp, int topk, int32_t* out);

#ifdef __cplusplus
}
#endif

/* VieNeu-TTS v3 Turbo CPU LM engine. C ABI, version 0 (internal).
 *
 * Scope: the autoregressive LM only (12-layer Qwen3-style backbone + 1-layer acoustic decoder,
 * tied heads, sampler) with continuous batching across requests. Text frontend, prompt rows,
 * MOSS codec and Perth stay in the caller (Python server, initial).
 *
 * Numerics (X tier vs the vendor CPU reference `onnx_update`):
 *   backbone  fp32 compute, weights stored bf16 (the fp32 ONNX initialisers are all bf16-exact),
 *   acoustic  ONNX DynamicQuantizeLinear(u8, per row-call) + MatMulInteger(s8 per-column) as in the
 *             vendor graph, exact int32 accumulation,
 *   heads     fp32 compute on bf16-exact tied embeddings, sampler = vendor_offline rule.
 */
#ifndef VIENEU_CPU_H
#define VIENEU_CPU_H
#include <stdint.h>
#ifdef __cplusplus
extern "C" {
#endif

typedef struct vcvn_engine vcvn_engine;

/* cpus: logical CPU ids for the LM worker pool (thread 0 = scheduler thread). max_rows: batch cap.
 * max_pos: KV positions per row. Returns NULL on failure (message in vcvn_last_error()). */
vcvn_engine* vcvn_create(const char* pack_path, const int* cpus, int n_cpus, int max_rows, int max_pos);
/* Run the acoustic decoder in BF16, with the weights of the CUDA pack, instead of the CPU pack's int8 ones. Call once,
 * before the first vcvn_submit. 0, or -1 (message in vcvn_last_error()). */
int vcvn_load_acoustic(vcvn_engine* e, const char* cuda_pack_path);
void vcvn_destroy(vcvn_engine* e);
const char* vcvn_last_error(void);

/* Submit one generation. prompt: [T][768] fp32 embeddings (vendor _embed_rows incl. anchor).
 * anchor: [768] speaker anchor added to every generated slot embedding (may be NULL).
 * Returns request id > 0, or < 0 on error. */
int64_t vcvn_submit(vcvn_engine* e, const float* prompt, int T, const float* anchor, float temperature,
                    int top_k, float top_p, float rep_pen, int rep_window, int max_frames, uint64_t seed);

/* Wait up to timeout_ms for new frames. Copies up to max_frames frames (16 int32 codes each) into out.
 * *done = 1 once the request has finished (EOS frame or frame cap) and every frame was returned.
 * Returns number of frames copied, or < 0 for an unknown id. */
int vcvn_poll(vcvn_engine* e, int64_t id, int32_t* out, int max_frames, int* done, int timeout_ms);

/* Cancel and free a request (also required after done). */
void vcvn_release(vcvn_engine* e, int64_t id);

/* Stats: cumulative seconds in prefill, backbone step, acoustic+heads+sampling; ticks; frames. */
void vcvn_stats(vcvn_engine* e, double* out8);

/* Phase timers (needs env VCVN_PROFILE=1): out64[0..31] seconds, [32..63] calls. */
void vcvn_phase_stats(vcvn_engine* e, double* out64);
/* Synthetic timing on an idle engine (no requests in flight). */
int vcvn_bench(vcvn_engine* e, int B, int pos, int iters, double* out3);

/* ---- parity hooks (single row, synchronous, not thread-safe with the scheduler running) ---- */
/* Prefill prompt into test row; writes last hidden [768]. */
int vcvn_test_prefill(vcvn_engine* e, const float* prompt, int T, float* hidden_out);
/* One backbone decode step on the test row at position pos with input embedding x [768]. */
int vcvn_test_step(vcvn_engine* e, const float* x, int pos, float* hidden_out);
/* Acoustic frame teacher-forced: given h [768] and forced codes [16], returns per-codebook logits [16][1024]
 * (before penalty/temperature) and text logits [419]. */
int vcvn_test_acoustic(vcvn_engine* e, const float* h, const int32_t* codes, float* logits_out, float* text_logits_out);

#ifdef __cplusplus
}
#endif
#endif

// Chatterbox Turbo T3 (GPT-2 medium backbone) on x86-64 CPU, FP32 (X tier).
// C ABI so the Python serving shim (ctypes) and later the core conductor can
// both drive it. All weights are FP32 copies packed into 16-column panels
// (kernels/cpu/turbo/f32_panel.h); KV cache is FP32 like the reference.
#pragma once

#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef struct vct3 vct3;

// n_ctx: KV capacity in positions (prefix + text + generated). cpus: logical
// CPU ids for the worker threads (thread i pinned to cpus[i]); n_threads > 0.
vct3* vct3_create(int n_layer, int d_model, int n_head, int d_ff, int n_ctx, int n_threads,
                  const int* cpus);
void vct3_destroy(vct3*);

// GPT-2 Conv1D weights are (in, out) row-major ("x @ W"). Copied and packed.
int vct3_set_layer(vct3*, int layer, const float* ln1_w, const float* ln1_b,
                   const float* attn_w, const float* attn_b,      // [d][3d], [3d]
                   const float* aproj_w, const float* aproj_b,    // [d][d], [d]
                   const float* ln2_w, const float* ln2_b,
                   const float* fc_w, const float* fc_b,          // [d][ff], [ff]
                   const float* mproj_w, const float* mproj_b);   // [ff][d], [d]
// Same, with the four matrices as GGUF Q8_0 tensors [out][in] (blocks of {f16 d; int8 q[32]} along in), kept in
// Q8_0 (kernels/cpu/turbo/q8_panel.h): outputs are bit-identical to vct3_set_layer on the dequantised matrices.
int vct3_set_layer_q8(vct3*, int layer, const float* ln1_w, const float* ln1_b,
                      const uint8_t* attn_q8, const float* attn_b,    // [3d][d] Q8_0
                      const uint8_t* aproj_q8, const float* aproj_b,  // [d][d] Q8_0
                      const float* ln2_w, const float* ln2_b,
                      const uint8_t* fc_q8, const float* fc_b,        // [ff][d] Q8_0
                      const uint8_t* mproj_q8, const float* mproj_b); // [d][ff] Q8_0
// Speech head as a GGUF Q8_0 [n_vocab][d] tensor (after vct3_set_globals with head_w = NULL).
int vct3_set_head_q8(vct3*, const uint8_t* head_q8, const float* head_b, int n_vocab);
// wpe [n_pos][d]; speech_emb [n_semb][d]; head = torch Linear weight [n_vocab][d] + bias (head_w NULL: Q8 head).
int vct3_set_globals(vct3*, const float* wpe, int n_pos, const float* lnf_w, const float* lnf_b,
                     const float* speech_emb, int n_semb, const float* head_w, const float* head_b,
                     int n_vocab);

// Run the constant conditioning prefix once and keep its K/V (exact: causal
// attention means prefix K/V never depends on later positions).
int vct3_set_prefix(vct3*, const float* embeds, int n);
// Optional approximation (aarch64 with dotprod): after set_prefix, switch every Q8_0 matrix to int8-activation SDOT
// GEMVs (q8_panel.h gemv_q8_sdot; activations quantised per 32-block like ggml). Returns -1 when unsupported.
int vct3_enable_int8(vct3*);

// Sampling configuration (HF semantics: temperature -> top-k -> top-p ->
// repetition penalty on the processed scores -> softmax -> multinomial).
typedef struct {
  float temperature;
  int top_k;
  float top_p;
  float repetition_penalty;
  int max_new_tokens;      // loop iterations after the first sampled token (reference: 1000)
  int start_token;         // 6561: history for the first step's repetition penalty
  int stop_token;          // 6562
  uint64_t seed;
} vct3_sampling;

// embeds: per-request rows after the prefix (text embeddings + start-token
// embedding, exactly what the reference's prepare_input_embeds produces).
// Returns the number of generated tokens written to out (EOS included if hit),
// or < 0 on error. timings_ms (may be NULL): [prefill, decode_total, n_steps].
int vct3_generate(vct3*, const float* embeds, int n, const vct3_sampling* s, int* out, int out_cap,
                  double* timings_ms);

// Teacher-forced logits for parity tests: prefill `embeds` (after the prefix),
// write logits of the last prefill position to logits[0], then feed tokens[i]
// one decode step at a time and write logits[i+1]. logits: [(n_tok+1)][n_vocab].
int vct3_teacher_force(vct3*, const float* embeds, int n, const int* tokens, int n_tok,
                       float* logits);

// Prefill-only logits for every position of `embeds` (rows after the prefix): [n][n_vocab].
int vct3_prefill_logits(vct3*, const float* embeds, int n, float* logits);

// ---- Continuous batching. The caller (scheduler) owns slot ids. ----
// Allocate n_slots request slots with `cap` positions each after the shared
// prefix (K/V of the prefix is shared, never copied).
int vct3_slots_init(vct3*, int n_slots, int cap);
// Prefill a request into `slot` and sample its first token. Returns 1 if the
// request already finished, 0 if it needs decode steps, < 0 on error.
int vct3_slot_admit(vct3*, int slot, const float* embeds, int n, const vct3_sampling* s);
// One decode step for n active slots, batched: every weight panel is read once
// for all rows. A row's bits do not depend on the batch (same FMA order).
int vct3_slots_step(vct3*, const int* slot_ids, int n, int* done_out);
// Copy out a finished slot's tokens (EOS included if sampled) and free the slot.
int vct3_slot_tokens(vct3*, int slot, int* out, int cap);
// Free a slot without reading its tokens (cancellation).
int vct3_slot_free(vct3*, int slot);

#ifdef __cplusplus
}
#endif

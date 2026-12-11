// Chatterbox Turbo T3 engine, C ABI (initial lane interface; not a frozen core header).
//
// Weight pointer order for t3_create (device pointers, fp32, contiguous):
//   0 wpe [8196][1024]            1 text_emb [50276][1024]      2 speech_emb [6563][1024]
//   3 ln_f.weight [1024]          4 ln_f.bias [1024]
//   5 speech_head weight, transposed and zero-padded: [1024][6592]   6 speech_head bias padded [6592]
//   then per layer l = 0..23 (12 each, HF GPT2 Conv1D layout W[in][out]):
//     ln_1.w, ln_1.b, attn.c_attn.w [1024][3072], attn.c_attn.b, attn.c_proj.w [1024][1024], attn.c_proj.b,
//     ln_2.w, ln_2.b, mlp.c_fc.w [1024][4096], mlp.c_fc.b, mlp.c_proj.w [4096][1024], mlp.c_proj.b
#pragma once
#include <stdint.h>

#define T3_NUM_PTRS (7 + 24 * 12)

#ifdef __cplusplus
extern "C" {
#endif

const char* t3_last_error(void);
void* t3_create(const uint64_t* ptrs, int nptrs, int max_slots, int max_suffix, int max_rows, int kv_pages);
void t3_destroy(void* engine);
void t3_set_graphs(void* engine, int on);
int t3_set_prefix(void* engine, const float* emb_host, int prefix_len);
int t3_admit(void* engine, int slot, const int* text, int n_text, float temperature, int top_k, float top_p,
             float rep_penalty, uint64_t seed, int max_new);
void t3_release(void* engine, int slot);
int t3_step(void* engine, int* out_triples, int out_cap);
int t3_forward_logits(void* engine, const int* rows4, int n, const int* samp, int ns, float* logits_host);
int t3_prefix_len(void* engine);
int t3_free_pages(void* engine);
// 1 when t3_create made its own tile-contiguous copies of the matrices (head and the 4 per-layer GEMM weights):
// the caller may then free its copies of those (pointer indices 5 and 7 + 12*l + {2, 4, 8, 10}).
int t3_weights_copied(void* engine);
// t3_admit returns 1 when the KV pool cannot take the request yet (retry after a release).
// Optional, before t3_set_prefix: GGUF Q8_0 weights retiled for k_gemm's Q8 mode (t3_pack.cc tile_q8), in the order
// speech_head (padded to 6592 rows), then per layer l: c_attn, c_proj, mlp c_fc, mlp c_proj (1 + 4 * 24 pointers; 0 keeps
// the fp32 matrix). The matching fp32 pointers given to t3_create may be 0.
int t3_set_q8(void* engine, const uint64_t* ptrs, int n);
// Optional: text_emb / speech_emb / wpe as GGUF Q8_0 rows on the device (0 keeps that fp32 table, whose t3_create
// pointer may otherwise be 0).
int t3_set_emb_q8(void* engine, const void* text_q8, const void* speech_q8, const void* wpe_q8);

#ifdef __cplusplus
}
#endif

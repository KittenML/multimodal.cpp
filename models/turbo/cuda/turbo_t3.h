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
// Optional: per layer l, Q8_0 device copies (GGUF [out][in] layout) of c_attn, c_proj, c_fc, mlp c_proj, in that order
// (4 * 24 pointers). The matching fp32 pointers given to t3_create may then be 0. Needs TURBO_T3_CUBLAS 0.
int t3_set_q8(void* engine, const uint64_t* ptrs, int n);
// Optional: text_emb as a Q8_0 device copy (GGUF [vocab][1024] layout); the fp32 text_emb pointer may then be 0.
int t3_set_text_q8(void* engine, const void* text_q8);
void t3_set_graphs(void* engine, int on);
int t3_set_prefix(void* engine, const float* emb_host, int prefix_len);
int t3_admit(void* engine, int slot, const int* text, int n_text, float temperature, int top_k, float top_p,
             float rep_penalty, uint64_t seed, int max_new);
void t3_release(void* engine, int slot);
int t3_step(void* engine, int* out_triples, int out_cap);
int t3_forward_logits(void* engine, const int* rows4, int n, const int* samp, int ns, float* logits_host);
// Debug attribution (eager, events): ms per phase for n decode-like rows over about P+n positions:
// [embed, ln, qkv, attn, proj, fc, fcp, head+sample]
int t3_profile(void* engine, int n, int iters, float* ms_out);
int t3_prefix_len(void* engine);
int t3_free_pages(void* engine);
// t3_admit returns 1 when the KV pool cannot take the request yet (retry after a release).

#ifdef __cplusplus
}
#endif

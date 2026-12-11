/* Multimodal.cpp Whisper (large-v3-turbo) plugin: C ABI used by the board adapter and tools.
 * One engine owns one GPU stream and a scheduler thread; vcw_transcribe is blocking and thread-safe.
 * Numerics (T0): fp16 weights, fp16 GEMM inputs with fp32 accumulation, fp32 LayerNorm/softmax,
 * OpenAI transcribe() beam search (beam 5, temperature 0, no timestamps) ported to the GPU. */
#pragma once
#include <stdint.h>

/* The integrated library also contains the Whisper CPU backend. Keep the
 * standalone CUDA entry points stable and prefix them in combined builds. */
#ifdef VCW_EMBEDDED_CUDA
#define vcw_engine vcw_cuda_engine
#define vcw_config vcw_cuda_config
#define vcw_stats vcw_cuda_stats
#define vcw_create vcw_cuda_create
#define vcw_transcribe vcw_cuda_transcribe
#define vcw_debug_mel vcw_cuda_debug_mel
#define vcw_debug_encoder vcw_cuda_debug_encoder
#define vcw_bench vcw_cuda_bench
#define vcw_destroy vcw_cuda_destroy
#endif

#ifdef __cplusplus
extern "C" {
#endif

typedef struct vcw_engine vcw_engine;

typedef struct {
  int max_slots;      /* concurrent decoding requests (each owns 5 beam rows); <= 64 */
  int max_enc_batch;  /* requests stacked in one encoder pass; <= 8 */
  int use_graphs;     /* 1: one CUDA graph per decode row bucket */
  int device;
} vcw_config;

typedef struct {
  double queue_ms, encode_ms, decode_ms, total_ms;
  int enc_batch, steps, n_tokens, slot;
} vcw_stats;

vcw_engine* vcw_create(const char* model_dir, const vcw_config* cfg, char* err, int err_cap);
/* Returns number of output token ids (text tokens, eot excluded) or a negative error code.
 * Tokens are the selected beam's sampled tokens (sample_begin .. first eot), as transcribe() keeps them. */
int vcw_transcribe(vcw_engine* e, const int16_t* pcm, int n_samples, int32_t* out_tokens, int tok_cap, vcw_stats* st);
/* Component probes for golden checks (synchronous; do not call while serving). */
int vcw_debug_mel(vcw_engine* e, const int16_t* pcm, int n_samples, uint16_t* out_f16_3000x128);
int vcw_debug_encoder(vcw_engine* e, const int16_t* pcm, int n_samples, uint16_t* out_f16_1500x1280);
int vcw_bench(vcw_engine* e, int what, int arg, int iters, float* out);
void vcw_destroy(vcw_engine* e);

#ifdef __cplusplus
}
#endif

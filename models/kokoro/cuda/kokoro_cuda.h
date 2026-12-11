// C interface of the Kokoro-82M CUDA forward (kokoro_cuda.cu). The plugin (backend_cuda.cc) calls it
// from ONE engine thread: kk_create on that thread makes the device current there.
#pragma once

#include <stddef.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef struct kk_engine kk_engine;

// weights: path prefix of <prefix>.bin + <prefix>.idx (export_weights.py). arena_mb: device activation arena.
kk_engine* kk_create(const char* weights, int device, int arena_mb);
const char* kk_last_error(void);
void kk_set_microbatch(kk_engine* h, int mb);
// n requests: token ids concatenated (counts in ntok, each with the 0 ... 0 BOS/EOS), ref = n x 256 voice rows,
// speed, seeds. ext_noise / forced_dur: debug hooks (NULL). Outputs: out_audio[i] malloc'ed (kk_free), out_len[i]
// samples at 24 kHz, out_frames[i] predicted frames. Returns 0, or -1 with kk_last_error().
int kk_synth(kk_engine* h, int n, const int* ntok, const int* tokens, const float* ref, const float* speed,
             const unsigned long long* seeds, const float* ext_noise, const int* forced_dur, float** out_audio, int* out_len,
             int* out_frames);
// Streaming variant used by the plugin: skip(user, i) != 0 drops request i before its generator (cancellation);
// ready(user, i, audio, n, frames) is called on this thread as soon as request i's audio is complete (the pointer is
// valid only during the call). Requests that were skipped never get ready(). Returns 0, or -1 with kk_last_error()
// (requests already handed to ready() are complete and valid).
typedef int (*kk_skip_fn)(void* user, int i);
typedef void (*kk_ready_fn)(void* user, int i, const float* audio, int n, int frames);
int kk_synth2(kk_engine* h, int n, const int* ntok, const int* tokens, const float* ref, const float* speed,
              const unsigned long long* seeds, kk_skip_fn skip, kk_ready_fn ready, void* user, int* out_frames);
void kk_free(float* p);
void kk_destroy(kk_engine* h);
// A second execution context (own stream, arena, cuBLAS handle) sharing base's device weights; base outlives it.
kk_engine* kk_clone(kk_engine* base, int arena_mb);
// Grow the time-major activation arena to mb MiB (between kk_synth calls; never shrinks). 0 or -1.
int kk_grow_arena(kk_engine* h, int mb);
// Peak activation-arena bytes used by kk_synth on this context.
size_t kk_arena_peak(kk_engine* h);
// Stage timings of the last kk_synth when KK_PROFILE=1 ("name=ms ..."), else "".
const char* kk_last_profile(kk_engine* h);

#ifdef __cplusplus
}
#endif

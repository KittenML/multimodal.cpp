// C interface of the Kokoro-82M HIP forward (kokoro_hip.cpp, compiled as HIP). One call at a time per engine, from any
// thread: kk_synth and kk_synth_cb make the engine's card current on the calling thread (the plugin uses one thread;
// python/server.py creates on one and synthesizes on another).
#pragma once

#ifdef __cplusplus
extern "C" {
#endif

typedef struct kk_engine kk_engine;

// weights: path prefix of <prefix>.bin + <prefix>.idx (export_weights.py). arena_mb: the activation arena at start; it grows to what the batches need.
kk_engine* kk_create(const char* weights, int device, int arena_mb);
const char* kk_last_error(void);
void kk_set_microbatch(kk_engine* h, int mb);
// n requests: token ids concatenated (counts in ntok, each with the 0 ... 0 BOS/EOS), ref = n x 256 voice rows,
// speed, seeds. ext_noise / forced_dur: debug hooks (NULL). Outputs: out_audio[i] malloc'ed (kk_free), out_len[i]
// samples at 24 kHz, out_frames[i] predicted frames. Returns 0, or -1 with kk_last_error().
int kk_synth(kk_engine* h, int n, const int* ntok, const int* tokens, const float* ref, const float* speed,
             const unsigned long long* seeds, const float* ext_noise, const int* forced_dur, float** out_audio, int* out_len,
             int* out_frames);
// Same forward; each request's audio is handed to cb(ctx, i, audio, len, frames) as soon as its stage-B micro-batch is
// on the host (on the calling thread, in request order). audio is valid only during the call. Returns 0, or -1 with
// kk_last_error() (requests delivered before the failure stay delivered).
typedef void (*kk_ready_fn)(void* ctx, int i, const float* audio, int len, int frames);
int kk_synth_cb(kk_engine* h, int n, const int* ntok, const int* tokens, const float* ref, const float* speed,
                const unsigned long long* seeds, kk_ready_fn cb, void* ctx);
void kk_free(float* p);
void kk_destroy(kk_engine* h);
// Stage timings of the last kk_synth when KK_PROFILE=1 ("name=ms ..."), else "".
const char* kk_last_profile(kk_engine* h);

#ifdef __cplusplus
}
#endif

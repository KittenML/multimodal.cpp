/* mm_kokoro.h - Multimodal.cpp Kokoro-82M CPU plugin (initial: runs on the tts08 graph executor).
 * One vck_model per worker thread. Each request owns a vck_rng (torch-compatible seeded stream) that persists
 * across the request's text segments, as torch.manual_seed(seed) once per request does in the reference. */
#ifndef MM_KOKORO_H
#define MM_KOKORO_H
#include <stddef.h>
#include <stdint.h>
#if defined(_WIN32)
#define VCK_EXPORT
#else
#define VCK_EXPORT __attribute__((visibility("default")))
#endif
#ifdef __cplusplus
extern "C" {
#endif
typedef struct vck_model vck_model;
typedef struct vck_rng vck_rng;
VCK_EXPORT int vck_load(const char* arch_json, const char* weights, int threads, vck_model** out);
VCK_EXPORT void vck_free_model(vck_model* m);
/* updated: loads another instance whose packed weights are views of `donor`'s (one weight copy per process;
 * byte-identical buffers only, so outputs do not change). `donor` must outlive it. *shared_bytes (may be NULL) = bytes
 * this instance did not have to keep. */
VCK_EXPORT int vck_load_shared(const char* arch_json, const char* weights, int threads,
                                                            vck_model* donor, vck_model** out, size_t* shared_bytes);
/* updated: cooperative cancellation. While *flag != 0, vck_synthesize stops before the next graph node and returns
 * VCK_CANCELLED (no output). flag may be NULL (default: never cancelled). The flag is read with relaxed atomic loads
 * (it must be a std::atomic<int> / _Atomic int). */
#define VCK_CANCELLED 2
VCK_EXPORT void vck_set_cancel_flag(vck_model* m, const void* flag);
/* Process RSS-relevant bytes this instance holds for activations/scratch after its last call (diagnostic). */
VCK_EXPORT size_t vck_activation_bytes(vck_model* m);
/* Memory breakdown of this instance as JSON (bytes): weights_own (packed weights it owns), activations, scratch,
 * layer_local (per-layer persistent scratch), state, staging. Returns bytes needed incl. NUL. */
VCK_EXPORT size_t vck_memory_json(vck_model* m, char* buf, size_t cap);
/* OpenMP threads for this instance's next calls (the caller owns the instance for the call). */
VCK_EXPORT void vck_set_threads(vck_model* m, int threads);
VCK_EXPORT vck_rng* vck_rng_new(uint64_t seed);
VCK_EXPORT void vck_rng_free(vck_rng* r);
/* ids: token ids incl. the leading/trailing 0; style: 256 floats (pack[len(phonemes)-1]); rng may be NULL
 * (then rng-mode models fail). Output: *out_samples floats at 24 kHz, free with vck_free. */
VCK_EXPORT int vck_synthesize(vck_model* m, const int32_t* ids, size_t n_ids, const float* style,
                                                           float speed, vck_rng* rng, float** out_audio, size_t* out_samples);
VCK_EXPORT void vck_free(void* p);
VCK_EXPORT int vck_forward_named(vck_model* m, const int32_t* ids, size_t n_ids, const float* style,
    float speed, vck_rng* rng, const char* name, float** out, size_t* n_out, int* shape3);
VCK_EXPORT int vck_debug_sine_gen(const float* f0, int T, uint64_t seed, float* out);
VCK_EXPORT const char* vck_last_error(void);
/* Profiling: enable per-layer timers; dump "layer\top\tms" lines into buf (returns bytes needed). */
VCK_EXPORT void vck_set_profile(vck_model* m, int enabled);
VCK_EXPORT size_t vck_profile_dump(vck_model* m, char* buf, size_t cap, int reset);
VCK_EXPORT const char* vck_build_info(void);
/* Process-wide engine switches (keys conv=direct|winograd, wino_block, wino_max_cin, neon_tile, dyn=auto|N,
 * pin_fastest, memory_mode=latency|low|extreme; same as the VCK_* environment variables). Call before vck_load.
 * Returns 0, or 1 for an unknown key or value. */
VCK_EXPORT int vck_set_option(const char* key, const char* value);
#ifdef __cplusplus
}
#endif
#endif

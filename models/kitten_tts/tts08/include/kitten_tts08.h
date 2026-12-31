/*
 * kitten_tts08.h - C API of the Kitten TTS 0.8 engine, for apps on Android, iOS and other platforms
 * that do not use the Python package.
 *
 * The library turns phonemes into 24 kHz mono float audio. Text normalisation and phonemisation
 * (espeak-ng, "en-us", stress marks and punctuation kept, as the Python package does) are left to the
 * calling application.
 *
 * Thread safety: one kt08_model may be used by one thread at a time. Different models may run at the
 * same time on different threads. Loading is serialised inside the library.
 *
 * All functions return KT08_OK (0) on success. On failure, kt08_last_error() gives a message for the
 * calling thread.
 */
#ifndef KITTEN_TTS08_H
#define KITTEN_TTS08_H

#include <stddef.h>
#include <stdint.h>

#if defined(_WIN32)
#  if defined(KT08_BUILD_SHARED)
#    define KT08_API __declspec(dllexport)
#  elif defined(KT08_USE_SHARED)
#    define KT08_API __declspec(dllimport)
#  else
#    define KT08_API
#  endif
#else
#  define KT08_API __attribute__((visibility("default")))
#endif

#ifdef __cplusplus
extern "C" {
#endif

/* Version of this header. The library reports its own with kt08_api_version(). */
#define KT08_API_VERSION 1

/* Output sample rate in Hz. */
#define KT08_SAMPLE_RATE 24000

/* Floats per voice style row (128 for the decoder, then 128 for the duration predictor). */
#define KT08_STYLE_DIM 256

typedef enum kt08_status {
    KT08_OK = 0,
    KT08_ERR_ARGUMENT = 1,  /* a NULL pointer, empty input or value out of range */
    KT08_ERR_IO = 2,        /* a file could not be opened or read, or has the wrong format */
    KT08_ERR_TOO_LONG = 3,  /* more phoneme tokens than the model's position table holds: split the text */
    KT08_ERR_RUNTIME = 4,   /* the engine reported an error (message in kt08_last_error) */
    KT08_ERR_MEMORY = 5     /* out of memory */
} kt08_status;

typedef enum kt08_memory_mode {
    KT08_MEMORY_LATENCY = 0,     /* fastest; keeps buffers between calls (default on desktop and server builds) */
    KT08_MEMORY_LOW = 1,         /* frees working buffers after each call; on ARM also skips Winograd copies */
    KT08_MEMORY_EXTREME_LOW = 2  /* also frees per-layer scratch (default on Android and iOS) */
} kt08_memory_mode;

typedef struct kt08_options {
    /* sizeof(kt08_options), set by kt08_options_init. Lets older apps run with newer libraries. */
    uint32_t struct_size;
    /* CPU threads per synthesis call. 0 (default): chosen by the library.
     *   Android: the fast cores, at most 2, on phones with fast and slow cores; every core, up to 8, on phones whose
     *   cores are all the same design (for example only Cortex-A53). Each call then runs on those cores; the calling
     *   thread gets its own CPU set back when the call returns.
     *   iOS: the performance cores, at most 2.
     *   Other platforms: the OpenMP default (OMP_NUM_THREADS, else one per CPU).
     * Any other value is used as given. */
    int32_t threads;
    kt08_memory_mode memory_mode;
    /* LOSSY, off by default (0). 1: store weights in 16-bit floats where that is exact, and widen them per layer.
     * With stock weights this has little effect. A pack with weights rounded to float16 uses less memory and changes the audio. */
    int32_t fp16_weights;
    /* LOSSY, off by default (0). 1: run most convolutions in 16-bit float arithmetic (Android arm64 with
     * FEAT_FP16 only, for example Cortex-A55/A76/A78; ignored elsewhere). About 1.3x faster than low-memory
     * mode on those phones; the audio changes. */
    int32_t fp16_compute;
} kt08_options;

typedef struct kt08_model kt08_model;

/* Fills *options with the defaults: threads 0 (chosen by the library), no lossy options, and the memory mode
 * KT08_MEMORY_EXTREME_LOW on Android and iOS, KT08_MEMORY_LATENCY elsewhere. */
KT08_API void kt08_options_init(kt08_options* options);

/* Loads a model from its architecture file (model_defs/kitten_*_arch.json) and weights file (W1X1 .bin).
 * options may be NULL (defaults). On success *out_model must be freed with kt08_model_free.
 * On Android and Linux the weights file is memory-mapped while loading (elsewhere it is read with stdio) and closed
 * before the call returns; the model keeps its own copy of the weights. */
KT08_API kt08_status kt08_model_load(const char* arch_json_path, const char* weights_path,
                                     const kt08_options* options, kt08_model** out_model);

KT08_API void kt08_model_free(kt08_model* model);

/* Most phoneme tokens (including the start and end tokens) one kt08_synthesize call accepts, or 0 if unknown. */
KT08_API size_t kt08_model_max_tokens(const kt08_model* model);

/* Converts a UTF-8 phoneme string into the model's token ids, exactly as the Python package does: the string is
 * split into words and punctuation marks, joined with single spaces, mapped to symbol ids (unknown symbols are
 * dropped), and wrapped in the start token 0 and the end tokens 10, 0.
 * Writes at most capacity ids. *out_count receives the number needed; if it is larger than capacity, the call
 * returns KT08_ERR_ARGUMENT and writes nothing, so a first call with capacity 0 gives the size. */
KT08_API kt08_status kt08_phonemes_to_ids(const char* phonemes_utf8, int32_t* ids, size_t capacity,
                                          size_t* out_count);

/* Loads a voice file (raw little-endian float32, rows of KT08_STYLE_DIM floats, as the files in voices_kitten_80m/ on the
 * model's Hugging Face page). Free *out_voice with kt08_free. */
KT08_API kt08_status kt08_voice_load(const char* path, float** out_voice, size_t* out_rows);

/* Voice style row the Python package uses for a chunk: the chunk's text length in characters (Unicode code points,
 * after the package's text normalisation), capped at voice_rows - 1. Pass the result to kt08_synthesize. */
KT08_API size_t kt08_style_row_for_text(const char* chunk_text_utf8, size_t voice_rows);

/* Synthesises one chunk (one or a few sentences) from token ids.
 * voice: voice_rows rows of KT08_STYLE_DIM floats; style_row picks the row (capped at voice_rows - 1): use
 * kt08_style_row_for_text() to match the Python package.
 * speed: 1.0 is normal; nano models have a per-voice speed factor the app multiplies in (see the mobile README).
 * On success *out_audio holds *out_samples floats at KT08_SAMPLE_RATE; free it with kt08_free. */
KT08_API kt08_status kt08_synthesize(kt08_model* model, const int32_t* ids, size_t n_ids, const float* voice,
                                     size_t voice_rows, size_t style_row, float speed, float** out_audio,
                                     size_t* out_samples);

/* Frees memory returned by this library (audio, voices). NULL is ignored. */
KT08_API void kt08_free(void* p);

/* Restricts the calling thread, and threads it creates later, to the n fastest CPU cores (Android/Linux; uses
 * cpu_capacity). Call it once, before the first kt08_model_load, from the thread that will run synthesis.
 * On phones with 2 fast and 6 slow cores, n = 2 is usually fastest. Returns the number of cores picked, or 0 when
 * the platform does not support it (iOS, macOS, Windows). Off unless called. */
KT08_API int kt08_pin_fastest_cores(int n);

/* Message for the last failed call on this thread ("" if none). Valid until the next call on this thread. */
KT08_API const char* kt08_last_error(void);

KT08_API int kt08_api_version(void);

/* Build summary, for logs: version, CPU instruction-set level in use, OpenMP runtime. */
KT08_API const char* kt08_build_info(void);

#ifdef __cplusplus
}
#endif

#endif /* KITTEN_TTS08_H */

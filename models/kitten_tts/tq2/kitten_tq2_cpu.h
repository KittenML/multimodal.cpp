#pragma once

#include <stddef.h>
#include <stdint.h>

#if defined(_WIN32)
#define KT2CPU_API __declspec(dllexport)
#else
#define KT2CPU_API __attribute__((visibility("default")))
#endif

#ifdef __cplusplus
extern "C" {
#endif

typedef struct kt2cpu_model kt2cpu_model;
typedef int (*kt2cpu_cancel)(void *data);

typedef struct kt2cpu_audio {
    float *samples;
    size_t frames;
} kt2cpu_audio;

#define KT2CPU_ABI_VERSION 2
KT2CPU_API unsigned kt2cpu_abi_version(void);
KT2CPU_API const char *kt2cpu_last_error(void);
KT2CPU_API int kt2cpu_open(const char *assets, const char *text_data, const char *decoder,
                         int threads, int decoder_threads,
                         kt2cpu_model **model);
KT2CPU_API void kt2cpu_close(kt2cpu_model *model);
KT2CPU_API const char *kt2cpu_default_voice(const kt2cpu_model *model);
KT2CPU_API size_t kt2cpu_voice_count(const kt2cpu_model *model);
KT2CPU_API const char *kt2cpu_voice_name(const kt2cpu_model *model, size_t index);
KT2CPU_API int kt2cpu_speak(kt2cpu_model *model, const char *text, const char *voice, int32_t seed,
                          kt2cpu_cancel cancel, void *cancel_data, kt2cpu_audio *output);
KT2CPU_API void kt2cpu_audio_free(kt2cpu_audio *output);

#ifdef __cplusplus
}
#endif

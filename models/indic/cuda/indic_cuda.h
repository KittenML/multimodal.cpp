// models/indic/cuda/indic_cuda.h: C API of the IndicConformer CUDA engine (mm_indic.cu), used by the vck-cuda backend
// (cuda_backend.cc) and, through ctypes, by the parity tools (python/).
#pragma once

#include <stddef.h>

#ifdef __cplusplus
extern "C" {
#endif

void* vci_open(const char* pack, int math_mode, const char* algo_cache, int fixed_rows, int rnnt_w, int gemm_search,
               char* err, int errlen);
int vci_pretune(void* h, int max_rows, char* err, int errlen);
int vci_transcribe(void* h, int decoding, int n, const float* const* pcm, const int* ns, const char* const* langs,
                   int* out, int cap, int* counts, int* steps, char* err, int errlen);
int vci_features(void* h, const float* pcm, int n, float* out, int cap, char* err, int errlen);
int vci_vocab(void* h, const char* lang, const char** data, size_t* len);
int vci_has_lang(void* h, const char* lang);
const char* vci_meta(void* h, const char* key);
int vci_stats(void* h, char* buf, int len);
void vci_destroy(void* h);

#ifdef __cplusplus
}
#endif

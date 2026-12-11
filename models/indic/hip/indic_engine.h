// C ABI of the Multimodal.cpp IndicConformer HIP engine (initial lane prototype; not the frozen core ABI).
#pragma once
#ifdef __cplusplus
extern "C" {
#endif
const char* vci_error(void);
void* vci_create(const char* pack, const char* lang, int n3max, int bmax, int tmax);
int vci_set_options(void* e, int use_graph, int timing);
/* pcm[r]: float samples (PCM16 / 32768), nsamp[r] samples at 16 kHz. ids_out: sum(t_out) CTC frame ids (local 0..256). */
int vci_run(void* e, int B, const float* const* pcm, const int* nsamp, int* ids_out, int* t_out);
int vci_stage_ms(void* e, float* out4);
long vci_copy_buffer(void* e, const char* name, float* host, long n);
void vci_destroy(void* e);
/* updated (plugin path): every language head of the pack in one engine, language chosen per request */
void* vci_create_all(const char* pack, int n3max, int bmax, int tmax);
int vci_num_langs(void* e);
const char* vci_lang_name(void* e, int i);
const char* vci_header(void* e); /* pack header JSON (meta.vocab, meta.languages, ...) */
int vci_run_lang(void* e, int B, const float* const* pcm, const int* nsamp, const int* lang, int* ids_out, int* t_out);
int vci_frames_for(int nsamp); /* encoder frames for n samples; 0 if n < 512 */
int vci_set_device(int dev);   /* hipSetDevice for the calling thread */
/* dec[r]: 0 CTC (ids_out/t_out), 1 RNNT (tok_out[r*tok_cap..], tok_n[r]; -1 for CTC requests) */
int vci_run_dec(void* e, int B, const float* const* pcm, const int* nsamp, const int* lang, const int* dec, int* ids_out,
                int* t_out, int* tok_out, int tok_cap, int* tok_n);
int vci_has_rnnt(void* e);
int vci_rnnt_cap(void* e);   /* max tokens per request (10 x tmax) */
int vci_set_blas_tune(void* e, int on);
int vci_set_blas_table(void* e, const char* path, int frozen); /* returns table rows */
int vci_set_attn(void* e, int v2);
int vci_set_gemm(void* e, int mode, int split_down, int split_1024, int hybrid_max_m);
long vci_vram_bytes(void* e);
/* pinned (batch-invariant) rocBLAS: one solution per GEMM shape for every M */
int vci_blas_pin_tune(void* e, int reps, char* report, int cap);
int vci_blas_pin_save(void* e, const char* path);
int vci_set_blas_pinned(void* e, int on);
long vci_blas_pin_misses(void* e);
#ifdef __cplusplus
}
#endif
